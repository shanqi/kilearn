"""LoRA adapters as a `params` choice (the adapters spec). Base names never change; adapters ship unmerged."""

from __future__ import annotations

import contextlib
import json
import math
import re
import zlib
from collections import Counter
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Mapping

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch import nn

from kilearn import checkpoint as ck
from kilearn import fingerprint as fp
from kilearn import manifest as mf
from kilearn import model as km
from kilearn import params as kp
from kilearn import w2

__all__ = ["Bank", "BankLinear", "LoRA", "LoRALinear", "Override", "PEFT_PREFIX", "Slot", "adapted_modules",
           "adapter_state", "at", "attach", "disabled", "export", "load_bank", "load_train_state", "save", "save_bank",
           "snapshot", "soup", "verify"]


WEIGHTS_FILE = "adapter_model.safetensors"
CONFIG_FILE = "adapter_config.json"
# A resume state saved on a held base: the exact masters of each A and B the adapter file holds narrower, so a resume
# continues from them and not from their rounding (the adapters spec, "Resuming an adapter or a bank").
MASTERS_FILE = "kiln_masters.safetensors"
PEFT_PREFIX = "base_model.model."
BANK_WEIGHTS_FILE = "kiln_bank.safetensors"  # every slot, under the bank's own parameter names
BANK_CONFIG_FILE = "kiln_bank.json"  # the bank's specification: targets and slots


class LoRALinear(nn.Module):
    """A Linear with a low-rank update. `weight` and `bias` are the original tensors, so their names are unchanged."""

    adapter_off = False  # set only inside `disabled`: the forward is the base's alone

    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.in_features, self.out_features = base.in_features, base.out_features
        self.weight, self.bias = base.weight, base.bias
        self.rank, self.alpha, self.scale = rank, alpha, alpha / rank
        kwargs = {"device": base.weight.device, "dtype": base.weight.dtype}
        self.lora_A = nn.Linear(self.in_features, rank, bias=False, **kwargs)
        self.lora_B = nn.Linear(rank, self.out_features, bias=False, **kwargs)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))  # as PEFT
        nn.init.zeros_(self.lora_B.weight)  # a fresh adapter is exactly the base

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.adapter_off:
            return F.linear(x, self.weight, self.bias)
        return F.linear(x, self.weight, self.bias) + self.lora_B(self.lora_A(x)) * self.scale


def _targets(model: nn.Module, targets: tuple[str, ...], kind: str) -> dict[str, nn.Module]:
    """Resolve the complete requested target set before constructing or replacing any module."""
    if not targets or any(not isinstance(t, str) or not t for t in targets) or len(set(targets)) != len(targets):
        raise ValueError("adapter targets must be nonempty, unique module names")
    two_bit = sorted(n for n in w2.linears(model) if n.split(".")[-1] in targets)
    if two_bit:  # not an nn.Linear: it would be skipped without a word, and the adapter would miss a target
        raise ValueError(f"{kind} targets name two-bit linears {two_bit}: an adapter on a two-bit projection has to "
                         "act in that projection's input basis, which is not built yet")
    selected = {n: m for n, m in model.named_modules()
                if isinstance(m, (nn.Linear, LoRALinear, BankLinear)) and n.split(".")[-1] in targets}
    unmatched = sorted(set(targets) - {n.split(".")[-1] for n in selected})
    if unmatched:
        raise KeyError(f"{kind} targets match no nn.Linear in the model: {unmatched} — refusing to ignore them")
    return selected


def _rank_alpha(rank: int, alpha: float) -> None:
    if type(rank) is not int or rank < 1 or isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
        raise ValueError("adapter rank must be a positive integer and alpha a finite number")
    if not math.isfinite(alpha):
        raise ValueError("adapter alpha must be finite")


@dataclass(frozen=True)
class Override:
    """Another rank and alpha for the targeted modules a glob `pattern` selects: those whose name, or its end from
    a dot on, matches it. "gate_proj" is every gate_proj, "layers.0.*" every target in layer 0, and a module's full
    name is that module (the adapters spec, "Mixed ranks")."""

    pattern: str
    rank: int
    alpha: float


def _selected(pattern: str, names) -> list[str]:
    return [n for n in names if fnmatchcase(n, pattern) or fnmatchcase(n, "*." + pattern)]


def _ranks(names, rank: int, alpha: float, overrides) -> dict[str, tuple[int, float]]:
    """Each targeted module's rank and alpha: the adapter's own, or those of the one override that selects it."""
    ranks, chosen = {n: (rank, alpha) for n in names}, {}
    for o in overrides:
        if not isinstance(o, Override) or not isinstance(o.pattern, str) or not o.pattern:
            raise ValueError("an adapter override is an Override with a nonempty pattern")
        _rank_alpha(o.rank, o.alpha)
        hits = _selected(o.pattern, names)
        if not hits:
            raise KeyError(f"override {o.pattern!r} selects no targeted module — refusing to ignore it")
        for n in hits:
            if n in chosen:
                raise ValueError(f"overrides {chosen[n]!r} and {o.pattern!r} both select {n}: which applies?")
            chosen[n], ranks[n] = o.pattern, (o.rank, o.alpha)
    return ranks


def _lora_targets(model: nn.Module, targets: tuple[str, ...], rank: int, alpha: float,
                  overrides: tuple[Override, ...] = ()) -> tuple[dict[str, nn.Module], dict[str, tuple[int, float]]]:
    """The targeted modules and the rank and alpha each one takes, resolved in full before anything changes."""
    _rank_alpha(rank, alpha)
    if bank_modules(model):
        raise ValueError("standalone LoRA and adapter banks cannot be mixed")
    selected = _targets(model, targets, "LoRA")
    ranks = _ranks(selected, rank, alpha, overrides)
    existing = adapted_modules(model)
    if existing and (selected.keys() != existing.keys()
                     or any((m.rank, m.alpha) != ranks[n] for n, m in existing.items())):
        raise ValueError("model already carries an adapter with a different specification (targets, rank or alpha)")
    return selected, ranks


def _specification(modules: Mapping[str, LoRALinear]) -> tuple[int, float, tuple[Override, ...]]:
    """An adapter as its artifact records it: the rank and alpha most of its modules have (of equals, the smaller),
    and an override naming in full every module that has another."""
    counts = Counter((m.rank, m.alpha) for m in modules.values())
    rank, alpha = min(counts, key=lambda pair: (-counts[pair], pair))
    overrides = tuple(Override(n, m.rank, m.alpha) for n, m in sorted(modules.items())
                      if (m.rank, m.alpha) != (rank, alpha))
    _named_in_full(overrides, modules)
    return rank, alpha, overrides


def _named_in_full(overrides: tuple[Override, ...], names) -> None:
    """An artifact's override is one module's full name: PEFT reads it as that module's own key, and a name that
    also ends another module's name would give that module its rank too."""
    for o in overrides:
        if _selected(o.pattern, names) != [o.pattern]:
            raise ValueError(f"an adapter artifact names each overridden module in full, and {o.pattern!r} "
                             "does not select exactly the module of that name")


def _bank_targets(model: nn.Module, targets: tuple[str, ...], slots: tuple[Slot, ...]) -> dict[str, nn.Module]:
    Bank._check_standalone(model)
    if not slots:
        raise ValueError("an adapter bank needs at least one slot")
    for slot in slots:
        _rank_alpha(slot.rank, slot.alpha)
        if type(slot.seed) is not int:
            raise ValueError("adapter slot seeds must be integers")
    selected = _targets(model, targets, "bank")
    existing = bank_modules(model)
    if existing and (selected.keys() != existing.keys() or any(m.slots != slots for m in existing.values())):
        raise ValueError("model already carries a bank with a different specification (targets or slots)")
    return selected


@contextlib.contextmanager
def _rng_guard(model: nn.Module, *, always: bool = False):
    """Failed preparation must not consume the caller's initialization or sampling RNG state."""
    cpu = torch.get_rng_state()
    devices = {p.device.index for p in model.parameters() if p.device.type == "cuda"}
    cuda = {d: torch.cuda.get_rng_state(d) for d in devices}
    mps = torch.mps.get_rng_state() if any(p.device.type == "mps" for p in model.parameters()) else None
    failed = False
    try:
        yield
    except BaseException:
        failed = True
        raise
    finally:
        if always or failed:
            torch.set_rng_state(cpu)
            for device, state in cuda.items():
                torch.cuda.set_rng_state(state, device)
            if mps is not None:
                torch.mps.set_rng_state(mps)


def _set_module(model: nn.Module, name: str, module: nn.Module) -> None:
    parent, attr = name.rsplit(".", 1) if "." in name else ("", name)
    owner = model.get_submodule(parent)
    setattr(owner, attr, module)
    if owner._modules.get(attr) is not module:
        raise RuntimeError(f"module registration changed the prepared adapter at {name}")


def _module_registrations(model: nn.Module, names) -> list[tuple[nn.Module, str, nn.Module]]:
    """Capture parent objects before replacements can change how a module path resolves."""
    registrations = []
    for name in names:
        parent, attr = name.rsplit(".", 1) if "." in name else ("", name)
        owner = model.get_submodule(parent)
        registrations.append((owner, attr, owner._modules[attr]))
    return registrations


def _restore_registrations(registrations: list[tuple[nn.Module, str, nn.Module]]) -> None:
    # Re-registering through setattr would rerun the user hook that may have caused the commit failure.
    # These are the exact objects already registered before the transaction; restoration needs no new hooks.
    for owner, name, original in registrations:
        owner._modules[name] = original


def _install(model: nn.Module, prepared: Mapping[str, nn.Module]) -> list[str]:
    """Commit already-validated modules; retain original objects and flags if installation fails."""
    registrations = _module_registrations(model, prepared)
    originals = {name: model.get_submodule(name) for name in prepared}
    trainable = [(p, p.requires_grad) for p in model.parameters()]
    try:
        for name, module in prepared.items():
            module.train(originals[name].training)
            _set_module(model, name, module)
        return _train_only_adapters(model)
    except BaseException:
        _restore_registrations(registrations)
        for parameter, enabled in trainable:
            parameter.requires_grad_(enabled)
        raise


def _commit_existing(model: nn.Module, selected: Mapping[str, LoRALinear], prepared: Mapping[str, LoRALinear]) -> None:
    """Keep live optimizer references intact; rollback stores only adapter tensors, never the full base."""
    updates = [(getattr(selected[name], ab).weight, getattr(module, ab).weight)
               for name, module in prepared.items() for ab in ("lora_A", "lora_B")]
    originals = [(parameter, parameter.detach().clone()) for parameter, _ in updates]
    trainable = [(parameter, parameter.requires_grad) for parameter in model.parameters()]
    datas = [(parameter, parameter.data) for parameter, _ in updates]
    with torch.no_grad():
        try:
            for parameter, value in updates:
                if _wider(value, parameter):  # a saved master onto a live A or B drawn narrower: an exact upcast
                    parameter.data = value.detach().clone()
                else:
                    parameter.copy_(value)
            _train_only_adapters(model)
        except BaseException:
            for (parameter, data), (_, value) in zip(datas, originals):
                parameter.data = data
                parameter.copy_(value)
            for parameter, enabled in trainable:
                parameter.requires_grad_(enabled)
            raise


def _wider(value: torch.Tensor, parameter: torch.Tensor) -> bool:
    return (value.dtype != parameter.dtype and value.is_floating_point() and parameter.is_floating_point()
            and torch.finfo(value.dtype).bits > torch.finfo(parameter.dtype).bits)


def _peft_config(targets, rank, alpha, overrides: tuple[Override, ...] = ()) -> dict:
    config = {"peft_type": "LORA", "task_type": "CAUSAL_LM", "r": rank, "lora_alpha": alpha,
              "target_modules": sorted(targets), "lora_dropout": 0.0, "bias": "none", "fan_in_fan_out": False,
              "use_rslora": False, "base_model_name_or_path": None}
    if overrides:  # full module names; PEFT matches a key as a regular expression against the end of a name
        config["rank_pattern"] = {re.escape(o.pattern): o.rank for o in overrides}
        config["alpha_pattern"] = {re.escape(o.pattern): o.alpha for o in overrides}
    return config


def _overrides_info(overrides: tuple[Override, ...]) -> dict:
    """The manifest's record of a mixed-rank adapter; an adapter of one rank records nothing more than before."""
    return {"overrides": [{"pattern": o.pattern, "rank": o.rank, "alpha": o.alpha} for o in overrides]} if overrides else {}


def _train_only_adapters(model: nn.Module) -> list[str]:
    """Freeze every base parameter; return the names of the adapter parameters, which train."""
    names = []
    for name, p in model.named_parameters():
        is_adapter = ".lora_A." in name or ".lora_B." in name
        p.requires_grad_(is_adapter)
        if is_adapter:
            names.append(name)
    return sorted(names)


def adapted_modules(model: nn.Module) -> dict[str, LoRALinear]:
    return {n: m for n, m in model.named_modules() if isinstance(m, LoRALinear)}


def adapter_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {n: t for n, t in model.state_dict().items() if ".lora_A." in n or ".lora_B." in n}


@dataclass(frozen=True)
class LoRA(kp.Whole):
    """Train a LoRA adapter; freeze every base parameter. Every targeted module takes `rank` and `alpha` unless
    one of `overrides` selects it, so one adapter can hold different ranks at different modules."""

    targets: tuple[str, ...]
    rank: int
    alpha: float
    overrides: tuple[Override, ...] = ()

    def apply(self, model: nn.Module) -> list[str]:
        selected, ranks = _lora_targets(model, self.targets, self.rank, self.alpha, self.overrides)
        with _rng_guard(model):
            prepared = {n: LoRALinear(m, *ranks[n]) for n, m in selected.items()
                        if not isinstance(m, LoRALinear)}
            return _install(model, prepared)

    def bind(self, model: nn.Module, batch):
        if bank_modules(model):
            raise ValueError("standalone LoRA and adapter banks cannot be mixed")
        return super().bind(model, batch)


def save(model: nn.Module, out_dir: str | Path, *, base_manifest: Mapping, precision: str, step: int = 0,
         data_sha256: str | None = None, parent: str | None = None, codec: Mapping[str, str] | None = None,
         train_state: Mapping | None = None) -> dict:
    """Write the adapter in PEFT's layout, with a Kilearn manifest that pins it to its base.

    `parent` is the digest of the adapter this one continued from (a warm start); None means it started fresh.
    `train_state` is the resume state, exactly as for checkpoint.save: written beside the adapter as a declared,
    hashed file, its step the artifact's, the global RNG captured unless supplied, so the run resumes bit for bit.
    Resume with attach(), then load_train_state().

    On a base held in its stored dtype (params.hold_base) the adapter is written as it serves: each A and B in the
    dtype of the layer it adapts, the dtype attach() creates them in, with the fingerprint of exactly those bytes.
    The masters are put back afterwards (_as_served). With a `train_state` the manifest records which A and B are
    training (lineage "trained": those that require grad, what a resumed run trains), and the masters of each of
    those written narrower are saved too, exactly (MASTERS_FILE, declared and hashed); attach() requires and restores
    them: a resume continues from the masters, not from their rounding. An A or B that is not training (frozen, or
    quarantined) has no master saved, and resumes as it serves.
    """
    return _save(model, out_dir, base_manifest=base_manifest, precision=precision, step=step, data_sha256=data_sha256,
                 parent=parent, codec=codec, train_state=train_state)


def _save(model: nn.Module, out_dir: str | Path, *, base_manifest: Mapping, precision: str, step: int,
          data_sha256: str | None, parent: str | None, codec: Mapping[str, str] | None, train_state: Mapping | None,
          soup: list[dict] | None = None, soup_form: str | None = None) -> dict:
    """save(); for soup(), also the record of the adapters the soup holds (lineage "soup") and how ("soup_form")."""
    if parent is not None and not isinstance(parent, str):
        raise ValueError("an adapter's parent is the digest of the adapter it continued from, or None")
    codec = ck._codec_identity(codec)
    state = ck.train_state_for(train_state, step)
    modules = adapted_modules(model)
    if not modules:
        raise ValueError("model has no adapter to save")
    targets = sorted({n.rsplit(".", 1)[-1] for n in modules})
    rank, alpha, overrides = _specification(modules)
    _lora_targets(model, tuple(targets), rank, alpha, overrides)
    km.verify_base(model, base_manifest)
    rng_before = ck.capture_rng_state() if state is not None else None
    if state is not None:
        state.setdefault("rng", rng_before)
    # The A and B a resume of this state trains, read before _as_served freezes them for the write: a resume state on
    # a held base records them, and keeps the masters of exactly those (attach requires them, and only them).
    trained = sorted(f"{n}.{ab}.weight" for n, m in modules.items() for ab in ("lora_A", "lora_B")
                     if getattr(m, ab).weight.requires_grad)
    resumes_held = state is not None and kp.base_dtype(model) is not None

    def write(tmp: Path) -> dict:
        tensors = {PEFT_PREFIX + n: t.detach().contiguous() for n, t in adapter_state(model).items()}
        save_file(tensors, str(tmp / WEIGHTS_FILE))
        peft_config = _peft_config(targets, rank, alpha, overrides)
        (tmp / CONFIG_FILE).write_text(json.dumps(peft_config, indent=1, sort_keys=True), encoding="utf-8")
        fingerprint = fp.write(model, tmp, precision=precision)
        files = {ck.TRAIN_STATE_FILE: ck.write_train_state(tmp, state)} if state is not None else {}
        kept = {n: t for n, t in masters.items() if n in trained}  # an A or B not training resumes as it serves
        if state is not None and kept:  # what resumes is the masters, not what serves
            save_file({PEFT_PREFIX + n: t.detach().contiguous() for n, t in kept.items()}, str(tmp / MASTERS_FILE))
            files[MASTERS_FILE] = mf.file_entry(tmp / MASTERS_FILE)
        written = load_file(str(tmp / WEIGHTS_FILE))
        return mf.build(
            written, kind="adapter", architecture=km.architecture(model),
            config=json.loads((tmp / CONFIG_FILE).read_text(encoding="utf-8")), precision=precision,
            lineage={"parent": parent, "base": base_manifest["digest"], "code_sha256": mf.code_sha256(),
                     "data_sha256": data_sha256, "step": step, "trainable": sorted(adapter_state(model)),
                     **({"soup": soup, "soup_form": soup_form} if soup is not None else {}),
                     **({"trained": trained} if resumes_held else {})},
            adapter={"rank": rank, "alpha": alpha, "targets": targets, "moe_layout": "none",
                     "base_compat_key": base_manifest["digest"], **_overrides_info(overrides)},
            fingerprint=fingerprint,
            model_config_sha256=km.config_sha256(model.config),
            tokenizer_sha256=codec["tokenizer_sha256"], chat_codec_sha256=codec["chat_codec_sha256"],
            files=files,
        )

    try:
        with _as_served(model) as masters:
            return ck.write_atomically(out_dir, write)
    finally:
        if rng_before is not None:
            ck.restore_rng_state(rng_before)


@contextlib.contextmanager
def _as_served(model: nn.Module):
    """On a base held in its stored dtype (params.hold_base), for the duration: each LoRA layer's A and B in the
    dtype of the layer it adapts, and frozen, since nothing trains during a write. That is the adapter attach()
    makes on the same base and the one that serves. The masters and their trainability are put back afterwards.
    Yields the masters of the A and B it narrowed, by parameter name, for a resume state to keep exactly.
    On any other model nothing changes: its A and B are the layers' dtype already, and it yields none."""
    kept, masters = [], {}
    if kp.base_dtype(model) is not None:
        for name, module in adapted_modules(model).items():
            for ab in ("lora_A", "lora_B"):
                p = getattr(module, ab).weight
                if p.dtype != module.weight.dtype:
                    kept.append((p, p.data, p.requires_grad))
                    masters[f"{name}.{ab}.weight"] = p.data
                    p.requires_grad_(False)
                    p.data = p.data.to(module.weight.dtype)
    try:
        yield masters
    finally:
        for p, data, trains in kept:
            p.data = data
            p.requires_grad_(trains)


def verify(artifact_dir: str | Path) -> tuple[dict, dict[str, torch.Tensor]]:
    """An adapter or bank artifact checked against its manifest without a model: every declared file, the config's
    content hash and every tensor, and an adapter's fingerprint identity. Returns the manifest and the tensors.

    For a caller that reads a saved adapter's tensors itself (to copy them into an adapter it already made, say):
    these are the checks `load_train_state` and `load_bank` make before anything else. Base identity is not checked,
    since there is no model: compare `manifest["adapter"]["base_compat_key"]` with the base's digest, or use `attach`.
    """
    artifact_dir = Path(artifact_dir)
    manifest = mf.read(artifact_dir)
    if manifest["kind"] not in ("adapter", "bank"):
        raise ValueError(f"{artifact_dir} is a {manifest['kind']}, not an adapter or an adapter bank")
    weights, config_file = (WEIGHTS_FILE, CONFIG_FILE) if manifest["kind"] == "adapter" else (BANK_WEIGHTS_FILE,
                                                                                          BANK_CONFIG_FILE)
    mf.verify_files(artifact_dir, manifest["files"])
    config = json.loads((artifact_dir / config_file).read_text(encoding="utf-8"))
    if mf.sha256_bytes(mf.canonical_json(config)) != manifest["model"]["config_sha256"]:
        raise ValueError(f"{config_file} canonical content hash disagrees with the manifest")
    stored = load_file(str(artifact_dir / weights))
    mismatches = mf.diff_tensors(manifest["tensors"], {n: mf.tensor_entry(t) for n, t in stored.items()})
    if mismatches:
        raise km.StrictLoadError(mismatches)
    if manifest["kind"] == "adapter":
        fp.verify(artifact_dir, manifest.get("fingerprint"))
    return manifest, stored


_verified = verify  # the name before verify() was public


def load_train_state(artifact_dir: str | Path, *, restore_rng: bool = False) -> dict:
    """The resume state saved with an adapter (save) or a bank (save_bank), after the whole artifact verifies; restore
    the global RNG only after the model, its adapters and the optimizer exist, as for checkpoint.load_train_state."""
    artifact_dir = Path(artifact_dir)
    manifest, _ = _verified(artifact_dir)
    return ck.read_train_state(artifact_dir, manifest, restore_rng=restore_rng)


def _masters(adapter_dir: Path, manifest: Mapping, stored: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The exact masters an adapter saved with a resume state on a held base carries (MASTERS_FILE), by parameter
    name; none for any other adapter. Its bytes were verified with the manifest's files. Each is in the precision
    contract's master dtype and rounds to exactly the A or B the adapter file holds, so attaching them serves what
    the adapter served; anything else is refused.

    Such a resume state records the A and B that were training when it was saved (lineage "trained"), and those are
    the ones checked: each of them the adapter file holds narrower than the master dtype must have its master, and an
    A or B that was not training needs none (a frozen A held in the base's dtype has none, by design). A master the
    file holds for one is neither compared nor attached: that A or B attaches as it serves. A resume state saved
    before the record (until 2026-12-06) has every master it holds checked and attached, and none required."""
    master = kp.contract(manifest["precision"]).master
    masters = load_file(str(adapter_dir / MASTERS_FILE)) if MASTERS_FILE in manifest["files"] else {}
    if "trained" in manifest["lineage"]:
        names = manifest["lineage"]["trained"]
        trained = {PEFT_PREFIX + n for n in names} if isinstance(names, list) and all(
            isinstance(n, str) for n in names) else None
        if trained is None or not trained <= stored.keys():
            raise ValueError("the adapter's record of the A and B that trained (lineage \"trained\") does not name "
                             "tensors of the adapter file")
        missing = sorted(n for n in trained if stored[n].dtype != master and n not in masters)
        if missing:
            raise ValueError(f"{MASTERS_FILE} lacks the {master} master of {len(missing)} A or B that trained and "
                             f"that the adapter file holds narrower, e.g. {missing[:3]}")
        masters = {n: m for n, m in masters.items() if n in trained}
    for n, m in masters.items():
        served = stored.get(n)
        if (served is None or m.dtype != master or served.dtype == master or m.shape != served.shape
                or not torch.equal(m.to(served.dtype), served)):
            raise ValueError(f"{MASTERS_FILE}: {n} is not the {master} master of the adapter as written")
    return {n.removeprefix(PEFT_PREFIX): m for n, m in masters.items()}


def attach(model: nn.Module, adapter_dir: str | Path, *, base_manifest: Mapping) -> dict:
    """Attach a saved adapter to `model`, which must be exactly the base the adapter was trained on.

    An adapter saved with a resume state on a held base carries the masters of the A and B that were training
    (MASTERS_FILE, checked by _masters): those A and B are attached as the masters, exactly, in the master dtype, and
    a live A or B drawn narrower is upcast to them. Every other A and B attaches as it serves."""
    adapter_dir = Path(adapter_dir)
    manifest = mf.read(adapter_dir)
    if manifest["kind"] != "adapter":
        raise ValueError(f"{adapter_dir} is a {manifest['kind']}, not an adapter")
    km.verify_base(model, base_manifest)
    info = manifest["adapter"]
    if info["base_compat_key"] != base_manifest["digest"]:
        raise ValueError(f"adapter was trained on base {info['base_compat_key'][:12]}, not {base_manifest['digest'][:12]}")
    if manifest["lineage"]["base"] != info["base_compat_key"]:
        raise ValueError("adapter lineage disagrees with its base compatibility identity")
    for name in ("architecture", "runtime_config_sha256"):
        if manifest["model"].get(name) != base_manifest["model"][name]:
            raise ValueError(f"adapter model.{name} disagrees with its verified base")
    peft_config = json.loads((adapter_dir / CONFIG_FILE).read_text(encoding="utf-8"))
    overrides = tuple(Override(o["pattern"], o["rank"], o["alpha"]) for o in info.get("overrides", ()))
    if (peft_config["r"], peft_config["lora_alpha"]) != (info["rank"], info["alpha"]):
        raise ValueError("adapter_config.json disagrees with the manifest on rank or alpha")
    if mf.sha256_bytes(mf.canonical_json(peft_config)) != manifest["model"]["config_sha256"]:
        raise ValueError("adapter_config.json canonical content hash disagrees with the manifest")
    if info["moe_layout"] != "none" or peft_config != _peft_config(info["targets"], info["rank"], info["alpha"], overrides):
        raise ValueError("adapter_config.json contains unsupported settings or disagrees with the adapter specification")
    mf.verify_files(adapter_dir, manifest["files"])
    descriptor = manifest.get("fingerprint")
    fp.verify(adapter_dir, descriptor)
    if (descriptor["precision"] != manifest["precision"]
            or descriptor["probes"]["vocab_size"] != model.config.vocab_size):
        raise ValueError("adapter fingerprint disagrees with its precision or model vocabulary")
    stored = load_file(str(adapter_dir / WEIGHTS_FILE))
    mismatches = mf.diff_tensors(manifest["tensors"], {n: mf.tensor_entry(t) for n, t in stored.items()})
    if mismatches:
        raise km.StrictLoadError(mismatches)
    masters = _masters(adapter_dir, manifest, stored)
    selected, ranks = _lora_targets(model, tuple(info["targets"]), info["rank"], info["alpha"], overrides)
    _named_in_full(overrides, selected)
    tensors = {n.removeprefix(PEFT_PREFIX): t for n, t in stored.items()}
    # Stage only adapter modules, sharing the already-verified base tensors. Shape checks and device copies can
    # fail here without replacing any module or changing an existing adapter, its trainability, or the caller RNG.
    with _rng_guard(model, always=True):
        prepared = {n: LoRALinear(m, *ranks[n]) for n, m in selected.items()}
        state = {f"{n}.{ab}.weight": getattr(m, ab).weight for n, m in prepared.items()
                 for ab in ("lora_A", "lora_B")}
        expected = {n: mf.tensor_entry(t) for n, t in state.items()}
        mismatches = mf.diff_tensors(expected, {n: mf.tensor_entry(t) for n, t in tensors.items()}, content=False)
        if mismatches:
            raise km.StrictLoadError(mismatches)
        with torch.no_grad():
            for n, t in tensors.items():
                if n in masters:  # a resume state on a held base: the exact master, which rounds to `t`
                    state[n].data = masters[n].to(state[n].device)
                else:
                    state[n].copy_(t)
        if adapted_modules(model):
            _commit_existing(model, selected, prepared)
        else:
            _install(model, prepared)
    return manifest


# ---------------------------------------------------------------------------------------------------------------
# The adapter bank: K adapters trained in one loop, each row routed to one by `batch.fields["adapter_id"]`.


@dataclass(frozen=True)
class Slot:
    rank: int
    alpha: float
    seed: int  # a slot's initial weights depend only on this and the module name — never on K or its position


class BankLinear(nn.Module):
    """A Linear carrying K adapters as separate parameters, so each has its own optimizer state and a slot absent
    from a step gets no gradient at all. Token (b, t) uses slot `adapter_id[b, t]`; 0 is the bare base."""

    def __init__(self, base: nn.Linear, slots: tuple[Slot, ...], name: str):
        super().__init__()
        self.in_features, self.out_features = base.in_features, base.out_features
        self.weight, self.bias = base.weight, base.bias
        self.slots, self.scales = slots, [s.alpha / s.rank for s in slots]
        kwargs = {"device": base.weight.device, "dtype": base.weight.dtype}
        self.lora_A = nn.ParameterList()
        self.lora_B = nn.ParameterList()
        for s in slots:
            # Drawn on the CPU from the slot's own generator, then moved: the same seed gives the same bytes on every
            # device, so a bank started on an accelerator is the bank started on the CPU.
            a = torch.empty(s.rank, self.in_features, dtype=base.weight.dtype)
            g = torch.Generator().manual_seed(s.seed * 1_000_003 + zlib.crc32(name.encode()))
            nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=g)
            self.lora_A.append(nn.Parameter(a.to(base.weight.device)))
            self.lora_B.append(nn.Parameter(torch.zeros(self.out_features, s.rank, **kwargs)))
        self.adapter_id: torch.Tensor | None = None  # set by Bank.bind for one forward pass

    adapter_off = False  # set only inside `disabled`: the forward is the base's alone, whatever the routing

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.adapter_off:
            return F.linear(x, self.weight, self.bias)
        if self.adapter_id is None:
            raise RuntimeError("an adapter bank was called without routing — wrap the forward in params.bind(model, batch)")
        out = F.linear(x, self.weight, self.bias)
        flat_x, flat_out, ids = x.reshape(-1, x.shape[-1]), out.reshape(-1, out.shape[-1]), self.adapter_id.flatten()
        # The reference routing: one matmul per slot over its own tokens. A grouped-GEMM kernel must match it (T1).
        for k, (a, b) in enumerate(zip(self.lora_A, self.lora_B)):
            rows = (ids == k + 1).nonzero().squeeze(1)
            if rows.numel():
                flat_out = flat_out.index_add(0, rows, F.linear(F.linear(flat_x.index_select(0, rows), a), b) * self.scales[k])
        return flat_out.reshape(out.shape)


@contextlib.contextmanager
def disabled(model: nn.Module):
    """The base model inside: every adapter's update (LoRA and bank slots alike) switched off for the forward passes
    run in the block, and restored on the way out, an exception included. A KL to the reference policy reads the base
    this way: the same weights, the same precision and the same forward as the policy, with no second copy."""
    modules = [m for m in model.modules() if isinstance(m, (LoRALinear, BankLinear))]
    before = [m.__dict__.get("adapter_off") for m in modules]
    for m in modules:
        m.adapter_off = True
    try:
        yield model
    finally:
        for m, was in zip(modules, before):
            if was is None:
                del m.adapter_off  # back to the class default, as it was
            else:
                m.adapter_off = was


def _lora_tensors(model: nn.Module) -> dict[str, torch.Tensor]:
    return {f"{n}.{part}.weight": getattr(m, part).weight for n, m in adapted_modules(model).items()
            for part in ("lora_A", "lora_B")}


def snapshot(model: nn.Module) -> dict[str, torch.Tensor]:
    """A frozen copy of every LoRA adapter's tensors (lora_A and lora_B), keyed as the parameters are named: the policy
    as it is now. A KL reference that stays where a run started reads it through `at`. An adapter bank is refused: its
    slots are separate policies, each with its own start."""
    if any(isinstance(m, BankLinear) for m in model.modules()):
        raise ValueError("an adapter bank has no single start to snapshot: export the slot and attach it")
    tensors = _lora_tensors(model)
    if not tensors:
        raise ValueError("the model has no LoRA adapter to snapshot")
    return {n: t.detach().clone() for n, t in tensors.items()}


@contextlib.contextmanager
def at(model: nn.Module, frozen: dict[str, torch.Tensor]):
    """The model with its LoRA tensors set to `frozen` (a `snapshot`) for the forward passes in the block, and set
    back to the bit on the way out, an exception included. The same modules, precision and forward as the policy's,
    so a snapshot of the policy as it is gives the policy exactly. The tensors are written in place, without gradient:
    run only gradient-free passes inside."""
    live = _lora_tensors(model)
    if set(frozen) != set(live):
        missing, extra = sorted(set(live) - set(frozen)), sorted(set(frozen) - set(live))
        raise ValueError(f"the snapshot does not match the model's adapter: missing {missing[:3]}, extra {extra[:3]}")
    for n, t in frozen.items():
        if t.shape != live[n].shape or t.dtype != live[n].dtype:
            raise ValueError(f"{n}: snapshot {tuple(t.shape)} {t.dtype} against the adapter's "
                             f"{tuple(live[n].shape)} {live[n].dtype}")
    saved = {n: t.detach().clone() for n, t in live.items()}
    with torch.no_grad():
        for n, t in frozen.items():
            live[n].copy_(t)
    try:
        yield model
    finally:
        with torch.no_grad():
            for n, t in saved.items():
                live[n].copy_(t)


def bank_modules(model: nn.Module) -> dict[str, BankLinear]:
    return {n: m for n, m in model.named_modules() if isinstance(m, BankLinear)}


@dataclass(frozen=True)
class Bank:
    """Train K adapters at once; freeze every base parameter. Each slot is its own normalisation group and its own
    partition, so an adapter trained in a bank is exactly the adapter trained alone (the adapters spec)."""

    targets: tuple[str, ...]
    slots: tuple[Slot, ...]

    def apply(self, model: nn.Module) -> list[str]:
        selected = _bank_targets(model, self.targets, self.slots)
        with _rng_guard(model):
            prepared = {n: BankLinear(m, self.slots, n) for n, m in selected.items() if not isinstance(m, BankLinear)}
            return _install(model, prepared)

    @staticmethod
    def _check_standalone(model: nn.Module) -> None:
        if adapted_modules(model):
            raise ValueError("standalone LoRA and adapter banks cannot be mixed")

    def _ids(self, batch) -> torch.Tensor:
        if "adapter_id" not in batch.fields:
            raise KeyError("an adapter bank requires batch field 'adapter_id'; refusing to guess a slot")
        ids = batch.fields["adapter_id"]
        integer_dtypes = (torch.uint8, torch.uint16, torch.uint32, torch.uint64,
                          torch.int8, torch.int16, torch.int32, torch.int64)
        if not isinstance(ids, torch.Tensor) or ids.dtype not in integer_dtypes:
            raise ValueError("adapter_id must have an integer dtype; refusing to coerce routing identities")
        ids = ids.long()
        if ids.shape == batch.input_ids.shape[:1]:  # one slot per row
            ids = ids[:, None].expand_as(batch.input_ids)
        if (ids.shape != batch.input_ids.shape or not ids.numel()
                or int(ids.min()) < 0 or int(ids.max()) > len(self.slots)):
            raise ValueError(f"adapter_id must be [B] or [B, T] in 0..{len(self.slots)}, got shape {list(ids.shape)}")
        segments = batch.fields.get("segment_ids")
        if segments is None:
            if bool((ids != ids[:, :1]).any()):
                raise ValueError("adapter_id must be constant within each row unless segment_ids isolate packed sequences")
        else:  # a packed row: one person's segment trains one adapter
            if not isinstance(segments, torch.Tensor) or segments.shape != ids.shape:
                raise ValueError("segment_ids must have the same [B, T] shape as adapter_id")
            if any(ids[r][segments[r] == segment].unique().numel() != 1
                   for r in range(len(ids)) for segment in segments[r].unique()):
                raise ValueError("adapter_id must be constant within each segment")
        return ids

    def groups(self, batch) -> torch.Tensor:
        return self._ids(batch)  # slot k normalises alone; group 0 is bare-base tokens

    @contextlib.contextmanager
    def bind(self, model: nn.Module, batch):
        self._check_standalone(model)
        modules = list(bank_modules(model).values())
        if not modules:
            raise ValueError("the model carries no adapter bank to route; call params.apply(model) first")
        ids = self._ids(batch).to(modules[0].weight.device)  # routing lives with the weights, wherever the batch is
        for m in modules:
            m.adapter_id = ids
        try:
            yield
        finally:
            for m in modules:
                m.adapter_id = None

    def partitions(self, model: nn.Module) -> dict[str, list[nn.Parameter]]:
        self._check_standalone(model)
        modules = bank_modules(model).values()
        return {f"slot{k + 1}": [p for m in modules for p in (m.lora_A[k], m.lora_B[k])] for k in range(len(self.slots))}

    def partition_groups(self, model: nn.Module) -> dict[str, int]:
        """The loss normalisation group that can update each adapter partition; group 0 is the frozen base."""
        self._check_standalone(model)
        return {f"slot{k + 1}": k + 1 for k in range(len(self.slots))}


def _bank_config(targets: tuple[str, ...], slots: tuple[Slot, ...]) -> dict:
    return {"kind": "kiln.bank/1", "targets": sorted(targets), "moe_layout": "none",
            "slots": [{"rank": s.rank, "alpha": s.alpha, "seed": s.seed} for s in slots]}


def save_bank(model: nn.Module, out_dir: str | Path, *, base_manifest: Mapping, precision: str, step: int = 0,
              data_sha256: str | None = None, parent: str | None = None, codec: Mapping[str, str] | None = None,
              train_state: Mapping | None = None) -> dict:
    """Write every slot of the model's adapter bank as one artifact, so the bank resumes bit for bit.

    One optimizer holds all K slots, so its state is saved once, with the bank, in `train_state` (as for
    checkpoint.save). Pinned to its base like an adapter. A bank artifact is a training state, not a servable one: it
    carries no behavioural fingerprint, because the bank computes nothing without routing; export(slot) is the
    servable form of each slot, with its fingerprint. Resume with load_bank(), then load_train_state().
    """
    if parent is not None and not isinstance(parent, str):
        raise ValueError("a bank's parent is the digest of the bank it continued from, or None")
    codec = ck._codec_identity(codec)
    state = ck.train_state_for(train_state, step)
    modules = bank_modules(model)
    if not modules:
        raise ValueError("model has no adapter bank to save")
    slots = next(iter(modules.values())).slots
    targets = tuple(sorted({n.rsplit(".", 1)[-1] for n in modules}))
    _bank_targets(model, targets, slots)
    km.verify_base(model, base_manifest)
    tensors = {n: t.detach().contiguous() for n, t in adapter_state(model).items()}
    rng_before = ck.capture_rng_state() if state is not None else None
    if state is not None:
        state.setdefault("rng", rng_before)

    def write(tmp: Path) -> dict:
        save_file(tensors, str(tmp / BANK_WEIGHTS_FILE))
        specification = json.dumps(_bank_config(targets, slots), indent=1, sort_keys=True)
        (tmp / BANK_CONFIG_FILE).write_text(specification, encoding="utf-8")
        files = {ck.TRAIN_STATE_FILE: ck.write_train_state(tmp, state)} if state is not None else {}
        written = load_file(str(tmp / BANK_WEIGHTS_FILE))
        config = json.loads((tmp / BANK_CONFIG_FILE).read_text(encoding="utf-8"))
        return mf.build(
            written, kind="bank", architecture=km.architecture(model), config=config, precision=precision,
            lineage={"base": base_manifest["digest"], "parent": parent, "code_sha256": mf.code_sha256(),
                     "data_sha256": data_sha256, "step": step, "trainable": sorted(tensors)},
            adapter={"slots": config["slots"], "targets": config["targets"], "moe_layout": "none",
                     "base_compat_key": base_manifest["digest"]},
            model_config_sha256=km.config_sha256(model.config),
            tokenizer_sha256=codec["tokenizer_sha256"], chat_codec_sha256=codec["chat_codec_sha256"], files=files,
        )

    try:
        return ck.write_atomically(out_dir, write)
    finally:
        if rng_before is not None:
            ck.restore_rng_state(rng_before)


def load_bank(model: nn.Module, bank_dir: str | Path, *, base_manifest: Mapping) -> dict:
    """Put every slot of a saved bank back into `model`, which must be exactly the base it was trained on.

    A model without a bank gets one built from the artifact's specification; a model that already carries the same
    bank keeps its modules and parameters (and so an optimizer's references), with the saved values copied in. The
    bank's targets and slots then answer Bank(targets, slots).apply(model) without changing a weight.
    """
    bank_dir = Path(bank_dir)
    manifest, stored = _verified(bank_dir)
    if manifest["kind"] != "bank":
        raise ValueError(f"{bank_dir} is a {manifest['kind']}, not an adapter bank")
    km.verify_base(model, base_manifest)
    info = manifest["adapter"]
    if base_manifest["digest"] != info["base_compat_key"]:
        raise ValueError(f"bank was trained on base {info['base_compat_key'][:12]}, not {base_manifest['digest'][:12]}")
    if manifest["lineage"]["base"] != info["base_compat_key"]:
        raise ValueError("bank lineage disagrees with its base compatibility identity")
    for name in ("architecture", "runtime_config_sha256"):
        if manifest["model"].get(name) != base_manifest["model"][name]:
            raise ValueError(f"bank model.{name} disagrees with its verified base")
    config = json.loads((bank_dir / BANK_CONFIG_FILE).read_text(encoding="utf-8"))
    slots = tuple(Slot(**s) for s in config["slots"])
    targets = tuple(config["targets"])
    if config != _bank_config(targets, slots) or info["slots"] != config["slots"] or info["targets"] != config["targets"]:
        raise ValueError("kiln_bank.json disagrees with the manifest or holds unsupported settings")
    selected = _bank_targets(model, targets, slots)
    existing = bank_modules(model)
    with _rng_guard(model, always=True):  # staging draws initial weights; the caller's RNG must not move
        prepared = {n: BankLinear(m, slots, n) for n, m in selected.items()}
        state = {f"{n}.{ab}.{k}": getattr(m, ab)[k] for n, m in prepared.items() for ab in ("lora_A", "lora_B")
                 for k in range(len(slots))}
        mismatches = mf.diff_tensors({n: mf.tensor_entry(t) for n, t in state.items()},
                                     {n: mf.tensor_entry(t) for n, t in stored.items()}, content=False)
        if mismatches:
            raise km.StrictLoadError(mismatches)
        with torch.no_grad():
            for n, t in stored.items():
                state[n].copy_(t)
        if existing:
            live = [(getattr(selected[n], ab)[k], getattr(m, ab)[k]) for n, m in prepared.items()
                    for ab in ("lora_A", "lora_B") for k in range(len(slots))]
            originals = [(p, p.detach().clone()) for p, _ in live]
            with torch.no_grad():
                try:
                    for parameter, value in live:
                        parameter.copy_(value)
                    _train_only_adapters(model)
                except BaseException:
                    for parameter, value in originals:
                        parameter.copy_(value)
                    raise
        else:
            _install(model, prepared)
    return manifest


def export(model: nn.Module, slot: int, out_dir: str | Path, *, base_manifest: Mapping, precision: str,
           step: int = 0, data_sha256: str | None = None, parent: str | None = None,
           codec: Mapping[str, str] | None = None) -> dict:
    """Write bank slot `slot` (1..K) as an ordinary single adapter: same layout, same manifest, same `attach`."""
    modules = bank_modules(model)
    if not modules or not 1 <= slot <= len(next(iter(modules.values())).slots):
        raise ValueError(f"model has no bank slot {slot}")
    targets = tuple(sorted({n.rsplit(".", 1)[-1] for n in modules}))
    _bank_targets(model, targets, next(iter(modules.values())).slots)
    with _rng_guard(model, always=True):  # save() below verifies the base; doing it here too hashed it twice
        prepared = {}
        for name, module in modules.items():
            s = module.slots[slot - 1]
            lora = LoRALinear(module, s.rank, s.alpha)
            lora.train(module.training)
            with torch.no_grad():
                lora.lora_A.weight.copy_(module.lora_A[slot - 1])
                lora.lora_B.weight.copy_(module.lora_B[slot - 1])
            prepared[name] = lora
        registrations = _module_registrations(model, prepared)
        try:
            for name, module in prepared.items():
                _set_module(model, name, module)
            return save(model, out_dir, base_manifest=base_manifest, precision=precision, step=step,
                        data_sha256=data_sha256, parent=parent, codec=codec)
        finally:
            _restore_registrations(registrations)


# ---------------------------------------------------------------------------------------------------------------
# The soup: one adapter whose update is the weighted mean of several adapters' updates, exactly, or (at the rank they
# have) the weighted mean of their factors.

SOUP_WEIGHT_SUM = 1e-6  # how far from 1 the weights may sum
SOUP_FORMS = ("exact", "factors")


def _soup_source(adapter_dir: Path, base_manifest: Mapping) -> tuple[dict, dict[str, torch.Tensor], tuple]:
    """A soup's source verified in full and checked against the base as attach() checks it, with its tensors and
    its specification (targets, rank, alpha, overrides)."""
    manifest, stored = verify(adapter_dir)
    if manifest["kind"] != "adapter":
        raise ValueError(f"{adapter_dir} is a {manifest['kind']}, not an adapter: export the bank's slot to soup it")
    info = manifest["adapter"]
    if info["base_compat_key"] != base_manifest["digest"] or manifest["lineage"]["base"] != info["base_compat_key"]:
        raise ValueError(f"{adapter_dir} was trained on base {info['base_compat_key'][:12]}, "
                         f"not {base_manifest['digest'][:12]}")
    for name in ("architecture", "runtime_config_sha256"):
        if manifest["model"].get(name) != base_manifest["model"][name]:
            raise ValueError(f"{adapter_dir}: model.{name} disagrees with the base")
    overrides = tuple(Override(o["pattern"], o["rank"], o["alpha"]) for o in info.get("overrides", ()))
    config = json.loads((adapter_dir / CONFIG_FILE).read_text(encoding="utf-8"))
    if info["moe_layout"] != "none" or config != _peft_config(info["targets"], info["rank"], info["alpha"], overrides):
        raise ValueError(f"{adapter_dir}: adapter_config.json contains unsupported settings or disagrees with the "
                         "adapter specification")
    return manifest, stored, (tuple(info["targets"]), info["rank"], info["alpha"], overrides)


def _weighted(tensors, weights) -> torch.Tensor:
    """sum_i w_i t_i in fp32, added in the sources' order: the first times its weight, then each next added at its
    weight (one fused add each), the arithmetic every A and B of a "factors" soup is made by."""
    total = tensors[0].float() * weights[0]
    for t, w in zip(tensors[1:], weights[1:]):
        total.add_(t.float(), alpha=w)
    return total


def soup(model: nn.Module, sources, weights, out_dir: str | Path, *, base_manifest: Mapping, precision: str,
         codec: Mapping[str, str] | None = None, form: str = "exact") -> dict:
    """Write one adapter whose update is the weighted mean of the sources' updates, exactly: sum_i w_i B_i A_i.

    The sources are adapter artifacts on this base, all of one specification (targets, rank, alpha, overrides), each
    read as it serves (its adapter file, not a resume state's masters). At a module of rank r the soup holds them side
    by side: its A is the sources' A stacked (k r rows), its B the sources' B each times its weight, side by side
    (k r columns), and its alpha k times theirs, so the scale alpha / rank is theirs. Then B A = sum_i w_i B_i A_i, for
    any sources: checkpoints of one run or separate runs. The price is the rank, k times the sources'.

    `form` "factors" keeps the rank instead: A = sum_i w_i A_i and B = sum_i w_i B_i, each summed in fp32 in the
    sources' order (_weighted), alpha theirs. Its update (sum_i w_i B_i)(sum_j w_j A_j) is the mean of theirs less
    (1/2) sum_{i<j} w_i w_j (B_i - B_j)(A_i - A_j): close to it only for checkpoints close together on one run, whose
    factors share a basis. For separate runs it is not a mean of anything (a LoRA's factors are defined only up to an
    invertible r x r change of basis); use "exact".

    `weights`, one per source, are finite and positive and sum to 1. Each source is verified in full and must be on
    this base; no adapter may appear twice. The model must be exactly that base (save checks it), with no adapter bank
    and no LoRA outside the sources' targets; an adapter it carries on them is back in place once the soup is written.
    The soup is written as save() writes an adapter (step 0, no parent), its lineage naming each source's digest, step
    and weight ("soup") and its form ("soup_form"), and attaches like any adapter. On a base held in its stored dtype it
    is written in that dtype, as every adapter on it is: each weighted B (each A and B of "factors") is rounded once.
    Returns its manifest.
    """
    if form not in SOUP_FORMS:
        raise ValueError(f"a soup's form is one of {SOUP_FORMS}, not {form!r}")
    sources, weights = [Path(s) for s in sources], list(weights)
    if any(isinstance(w, bool) or not isinstance(w, (int, float)) for w in weights):
        raise ValueError("soup weights are numbers")
    weights = [float(w) for w in weights]
    if len(sources) < 2:
        raise ValueError("a soup is of two adapters or more")
    if len(weights) != len(sources):
        raise ValueError(f"{len(sources)} adapters and {len(weights)} weights: one weight per adapter")
    if any(not math.isfinite(w) or w <= 0 for w in weights) or abs(math.fsum(weights) - 1.0) > SOUP_WEIGHT_SUM:
        raise ValueError(f"soup weights are finite and positive and sum to 1, not {weights}")
    read = [_soup_source(s, base_manifest) for s in sources]
    digests = [m["digest"] for m, _, _ in read]
    if len(set(digests)) != len(digests):
        raise ValueError("an adapter appears twice in the soup: give it one weight")
    spec = read[0][2]
    for s, (_, _, other) in zip(sources[1:], read[1:]):
        if other != spec:
            raise ValueError(f"{s} is not of {sources[0]}'s specification (targets, rank, alpha, overrides): a soup is "
                             "of adapters of one specification")
    targets, rank, alpha, overrides = spec
    if bank_modules(model):
        raise ValueError("standalone LoRA and adapter banks cannot be mixed")
    selected = _targets(model, targets, "LoRA")
    outside = sorted(set(adapted_modules(model)) - set(selected))
    if outside:
        raise ValueError(f"the model carries LoRA outside the soup's targets, e.g. {outside[:3]}: the soup's "
                         "fingerprint would run it")
    ranks = _ranks(selected, rank, alpha, overrides)
    _named_in_full(overrides, selected)
    k = len(sources)
    with _rng_guard(model, always=True):  # each new module draws its initial A, overwritten here
        prepared = {}
        for name, module in selected.items():
            r, a = ranks[name]
            parts = {}
            for ab, shape in (("lora_A", (r, module.in_features)), ("lora_B", (module.out_features, r))):
                key = f"{PEFT_PREFIX}{name}.{ab}.weight"
                for s, (_, stored, _) in zip(sources, read):
                    if key not in stored or tuple(stored[key].shape) != shape:
                        raise ValueError(f"{s}: {key} is not a {shape} tensor")
                parts[ab] = [stored[key] for _, stored, _ in read]
            lora = LoRALinear(module, k * r, k * a) if form == "exact" else LoRALinear(module, r, a)
            lora.train(module.training)
            with torch.no_grad():
                if form == "exact":
                    lora.lora_A.weight.copy_(torch.cat([t.float() for t in parts["lora_A"]], dim=0))
                    lora.lora_B.weight.copy_(torch.cat([w * t.float() for w, t in zip(weights, parts["lora_B"])],
                                                       dim=1))
                else:
                    lora.lora_A.weight.copy_(_weighted(parts["lora_A"], weights))
                    lora.lora_B.weight.copy_(_weighted(parts["lora_B"], weights))
            for ab in ("lora_A", "lora_B"):
                getattr(lora, ab).weight.requires_grad_(False)  # nothing trains a soup; written as it serves
            prepared[name] = lora
        registrations = _module_registrations(model, prepared)
        record = [{"digest": m["digest"], "step": m["lineage"]["step"], "weight": w}
                  for (m, _, _), w in zip(read, weights)]
        try:
            for name, module in prepared.items():
                _set_module(model, name, module)
            return _save(model, out_dir, base_manifest=base_manifest, precision=precision, step=0, data_sha256=None,
                         parent=None, codec=codec, train_state=None, soup=record, soup_form=form)
        finally:
            _restore_registrations(registrations)
