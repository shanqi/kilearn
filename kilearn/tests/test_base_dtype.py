"""A frozen base held in its stored dtype (the precision spec, "A base held in its stored dtype").

`assert_realized` demands the contract's fp32 masters of every weight, and kilearn checks that again inside its own
writers: `checkpoint.save` and `adapters.save` fingerprint the model, and the fingerprint checks the masters. A caller
that trains an adapter on a base stored in bf16 therefore switched the master check off for the whole process around
every save, which relaxed it for every other model too. These tests hold the replacement to its rules: the
declaration belongs to one model (`params.hold_base`), what trains keeps its masters, a frozen weight is in the held
dtype or the master one, the fp32 islands stay fp32, `trainable_only` checks only what trains, a stored-dtype load
(`checkpoint.load(stored_dtypes=True, device=...)`) gives back the saved model bit for bit, and an adapter on a held
base is written as it serves. Where the old way and the new one both write an artifact, the bytes are the same."""

from __future__ import annotations

import contextlib
import json
import shutil

import pytest
import torch
from safetensors.torch import load_file, save_file

from kilearn import adapters as ka
from kilearn import checkpoint as ck
from kilearn import fingerprint as fp
from kilearn import manifest as mf
from kilearn import model as km
from kilearn import onboard
from kilearn import params as kp
from kilearn.testing import isolated_onboarding, tiny_config

pytestmark = pytest.mark.t0

PRECISION = "bf16"
TARGETS = ("q_proj", "v_proj", "in_proj_qkv", "out_proj")  # two outside the fp32 islands, two inside them


def _bf16_base() -> torch.nn.Module:
    """A frozen base built and stored in bf16, its declared fp32 islands in fp32: a released bf16 model as imported."""
    model = km.build(tiny_config(), dtype=torch.bfloat16, seed=0)
    for module in model.modules():
        if type(module).__name__ in onboard.fp32_modules(model, PRECISION):
            module.float()
    return model.requires_grad_(False)


def _in_islands(model: torch.nn.Module) -> set[str]:
    classes = set(onboard.fp32_modules(model, PRECISION))
    ids = {id(p) for m in model.modules() if type(m).__name__ in classes for p in m.parameters()}
    return {n for n, p in model.named_parameters() if id(p) in ids}


def _outside_islands(model: torch.nn.Module) -> list[str]:
    islands = _in_islands(model)
    return [n for n, p in model.named_parameters() if n not in islands and p.dim() == 1]  # norm weights


@contextlib.contextmanager
def _master_check_off(monkeypatch):
    """The old way: the master check replaced, for the whole process, by one that only looks the contract up."""
    with monkeypatch.context() as patch:
        patch.setattr(kp, "assert_realized", lambda model, name, **_: kp.contract(name))
        yield


@pytest.fixture(scope="module")
def held_base(tmp_path_factory):
    """A held bf16 base saved by kilearn with no check switched off: its directory and manifest."""
    model = _bf16_base()
    kp.hold_base(model, torch.bfloat16)
    path = tmp_path_factory.mktemp("held") / "base"
    return path, ck.save(model, path, precision=PRECISION)


def _adapted(model: torch.nn.Module) -> torch.nn.Module:
    """A LoRA on `model` with fp32 masters (an exact upcast of what LoRALinear draws in the layer's dtype), and B
    moved off zero so the adapter changes what the model computes."""
    torch.manual_seed(1)
    ka.LoRA(TARGETS, rank=4, alpha=8.0).apply(model)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    g = torch.Generator().manual_seed(2)
    with torch.no_grad():
        for module in ka.adapted_modules(model).values():
            module.lora_B.weight.copy_(torch.randn(module.lora_B.weight.shape, generator=g))
    return model


# --- assert_realized(trainable_only=True) -------------------------------------------------------------------------


def test_trainable_only_checks_the_weights_that_train_and_nothing_else():
    model = km.build(tiny_config(), seed=0).requires_grad_(False)
    model.model.embed_tokens.weight.data = model.model.embed_tokens.weight.data.bfloat16()  # a frozen bf16 weight
    with pytest.raises(ValueError, match="master weights"):  # the default holds every weight to the masters
        kp.assert_realized(model, PRECISION)
    kp.assert_realized(model, PRECISION, trainable_only=True)

    model.lm_head.weight.requires_grad_(True)
    kp.assert_realized(model, PRECISION, trainable_only=True)  # an fp32 weight trains
    model.lm_head.weight.data = model.lm_head.weight.data.bfloat16()
    with pytest.raises(ValueError, match="masters for the weights that train.*lm_head.weight"):
        kp.assert_realized(model, PRECISION, trainable_only=True)


def test_trainable_only_still_checks_the_two_bit_linears():
    model = km.build(tiny_config(), seed=0).requires_grad_(False)
    kp.assert_realized(model, "fp32", trainable_only=True)
    with pytest.raises(ValueError, match="holds two-bit linears"):  # a w2 contract on a model without any
        kp.assert_realized(model, "w2-fp32", trainable_only=True)


# --- hold_base ----------------------------------------------------------------------------------------------------


def test_a_held_base_is_checked_by_the_held_rule():
    model = _bf16_base()
    with pytest.raises(ValueError, match="master weights"):  # not held: today's rule
        kp.assert_realized(model, PRECISION)
    kp.hold_base(model, torch.bfloat16)
    kp.assert_realized(model, PRECISION)

    norm = _outside_islands(model)[0]
    weight = model.get_parameter(norm)
    weight.data = weight.data.float()  # a frozen weight in the master dtype: a quarantined adapter is one
    kp.assert_realized(model, PRECISION)
    weight.data = weight.data.half()  # neither the held dtype nor the master one
    with pytest.raises(ValueError, match=f"held in torch.bfloat16.*{norm}"):
        kp.assert_realized(model, PRECISION)
    weight.data = weight.data.bfloat16()

    island = sorted(_in_islands(model))[0]
    inside = model.get_parameter(island)
    inside.data = inside.data.bfloat16()  # an fp32 island's weight in the held dtype
    with pytest.raises(ValueError, match=f"inside the fp32 islands.*{island}"):
        kp.assert_realized(model, PRECISION)
    kp.assert_realized(model, PRECISION, trainable_only=True)  # which checks what trains and nothing else
    inside.data = inside.data.float()

    weight.requires_grad_(True)  # a weight in the held dtype that trains
    with pytest.raises(ValueError, match=f"masters for the weights that train.*{norm}"):
        kp.assert_realized(model, PRECISION)
    with pytest.raises(ValueError, match=f"masters for the weights that train.*{norm}"):
        kp.assert_realized(model, PRECISION, trainable_only=True)


def test_a_held_base_of_an_undeclared_architecture_is_refused_where_its_islands_matter():
    model = _bf16_base()
    kp.hold_base(model, torch.bfloat16)
    with isolated_onboarding():
        onboard.DECLARATIONS.clear()  # no architecture is declared
        with pytest.raises(onboard.NotOnboarded, match="fp32 islands"):
            kp.assert_realized(model, PRECISION)


def test_hold_base_declares_one_floating_dtype_for_one_model():
    model, other = _bf16_base(), _bf16_base()
    assert kp.base_dtype(model) is None
    for wrong in (torch.int8, "bf16", None):
        with pytest.raises(ValueError, match="floating dtype"):
            kp.hold_base(model, wrong)
    assert kp.base_dtype(model) is None
    kp.hold_base(model, torch.bfloat16)
    kp.hold_base(model, torch.bfloat16)  # the same declaration again changes nothing
    assert kp.base_dtype(model) == torch.bfloat16
    with pytest.raises(ValueError, match="held in one dtype"):
        kp.hold_base(model, torch.float16)
    assert kp.base_dtype(model) == torch.bfloat16
    assert kp.base_dtype(other) is None  # the declaration belongs to the model it was made on
    with pytest.raises(ValueError, match="master weights"):
        kp.assert_realized(other, PRECISION)


def test_kilearn_saves_a_held_base_as_the_master_check_switched_off_did(tmp_path, monkeypatch, held_base):
    path, manifest = held_base
    with pytest.raises(ValueError, match="master weights"):  # not held, nothing switched off: the save refuses
        ck.save(_bf16_base(), tmp_path / "refused", precision=PRECISION)
    assert not (tmp_path / "refused").exists()
    with _master_check_off(monkeypatch):
        old = ck.save(_bf16_base(), tmp_path / "old", precision=PRECISION)
    assert manifest == old  # same tensors, config, fingerprint and lineage: the same digest
    assert (path / ck.WEIGHTS_FILE).read_bytes() == (tmp_path / "old" / ck.WEIGHTS_FILE).read_bytes()
    assert (path / fp.FILE).read_bytes() == (tmp_path / "old" / fp.FILE).read_bytes()
    stored = {e["dtype"] for e in manifest["tensors"].values()}
    assert stored == {"bfloat16", "float32"}  # the manifest names each tensor's stored dtype


def test_holding_one_model_leaves_every_other_model_checked(tmp_path):
    held, other = _bf16_base(), _bf16_base()
    kp.hold_base(held, torch.bfloat16)
    ck.save(held, tmp_path / "held", precision=PRECISION)
    with pytest.raises(ValueError, match="master weights"):
        ck.save(other, tmp_path / "other", precision=PRECISION)


# --- checkpoint.load(stored_dtypes=True, device=...) ---------------------------------------------------------------


def test_a_stored_dtype_load_gives_back_the_saved_model_bit_for_bit(held_base):
    path, manifest = held_base
    with pytest.raises(km.StrictLoadError, match="dtype"):  # the default builds in the masters and refuses
        ck.load(path)
    model, loaded = ck.load(path, stored_dtypes=True)
    assert loaded == manifest
    saved, back = km.stored_state(_bf16_base()), km.stored_state(model)
    assert saved.keys() == back.keys()
    for name in saved:
        assert back[name].dtype == saved[name].dtype and torch.equal(back[name], saved[name]), name
    islands = _in_islands(model)
    assert {model.get_parameter(n).dtype for n in islands} == {torch.float32}
    assert {p.dtype for n, p in model.named_parameters() if n not in islands} == {torch.bfloat16}
    assert km.config_sha256(model.config) == manifest["model"]["runtime_config_sha256"]
    assert kp.base_dtype(model) == torch.bfloat16
    assert not any(p.requires_grad for p in model.parameters())  # a held base comes back frozen
    reference = fp.verify(path, manifest["fingerprint"])
    assert torch.equal(fp.compute(model, fp.probe_ids(path, manifest["fingerprint"]), precision=PRECISION), reference)


def test_a_stored_dtype_load_of_a_master_artifact_is_the_default_load(tmp_path):
    ck.save(km.build(tiny_config(), seed=0), tmp_path / "fp32", precision="fp32")
    default, _ = ck.load(tmp_path / "fp32")
    stored, _ = ck.load(tmp_path / "fp32", stored_dtypes=True)
    a, b = km.stored_state(default), km.stored_state(stored)
    assert a.keys() == b.keys() and all(a[n].dtype == b[n].dtype and torch.equal(a[n], b[n]) for n in a)
    assert kp.base_dtype(stored) is None  # stored in the master dtype: nothing is held
    assert [p.requires_grad for p in stored.parameters()] == [p.requires_grad for p in default.parameters()]


def test_a_stored_dtype_load_refuses_a_model_whose_realized_config_is_not_the_bases(monkeypatch, held_base):
    path, _ = held_base
    build = km.build

    def another_config(config, **kwargs):
        model = build(config, **kwargs)
        model.config.rms_norm_eps = 1e-3  # as a library that realizes the config differently would
        return model

    monkeypatch.setattr(km, "build", another_config)
    with pytest.raises(km.StrictLoadError, match="runtime_config_sha256"):
        ck.load(path, stored_dtypes=True)


@pytest.mark.parametrize("device", ["cpu", "cuda", "mps"])
def test_a_load_onto_a_device_places_every_tensor_there(device, held_base):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA hardware unavailable")
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS hardware unavailable")
    path, manifest = held_base
    on_host, _ = ck.load(path, stored_dtypes=True)
    model, _ = ck.load(path, stored_dtypes=True, device=device)
    assert {t.device.type for t in (*model.parameters(), *model.buffers())} == {device}
    a, b = km.stored_state(on_host), km.stored_state(model)
    assert a.keys() == b.keys() and all(a[n].dtype == b[n].dtype and torch.equal(a[n], b[n].cpu()) for n in a)
    assert kp.base_dtype(model) == torch.bfloat16 and not any(p.requires_grad for p in model.parameters())


def test_a_load_onto_a_device_is_strict(tmp_path):
    model = km.build(tiny_config(), seed=0)
    model.register_buffer("unexpected_state", torch.zeros(2))  # a tensor the class built from config.json lacks
    ck.save(model, tmp_path / "extra", precision="fp32")
    with pytest.raises(km.StrictLoadError, match="unexpected: unexpected_state"):
        ck.load(tmp_path / "extra")
    with pytest.raises(km.StrictLoadError, match="unexpected: unexpected_state"):
        ck.load(tmp_path / "extra", device="cpu")


# --- adapters.save on a held base ---------------------------------------------------------------------------------


def test_an_adapter_on_a_held_base_is_saved_as_it_serves(tmp_path, held_base):
    path, manifest = held_base
    model, base = ck.load(path, stored_dtypes=True)
    _adapted(model)
    kp.assert_realized(model, PRECISION)  # fp32 masters train; the base is held
    masters = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    trains = {n: p for n, p in model.named_parameters() if p.requires_grad}

    written = ka.save(model, tmp_path / "adapter", base_manifest=base, precision=PRECISION)
    stored = load_file(str(tmp_path / "adapter" / ka.WEIGHTS_FILE))
    layers = {f"{ka.PEFT_PREFIX}{n}.{ab}.weight": m.weight.dtype
              for n, m in ka.adapted_modules(model).items() for ab in ("lora_A", "lora_B")}
    assert {n: t.dtype for n, t in stored.items()} == layers  # each A and B in the dtype of the layer it adapts
    assert set(layers.values()) == {torch.bfloat16, torch.float32}  # outside the islands, and inside them
    for n, t in stored.items():
        assert torch.equal(t, masters[n.removeprefix(ka.PEFT_PREFIX)].to(t.dtype)), n

    # The masters are back, the same parameters, training, in fp32, with the values they had.
    now = {n: p for n, p in model.named_parameters() if p.requires_grad}
    assert now.keys() == trains.keys() and all(now[n] is trains[n] for n in now)
    assert all(p.dtype == torch.float32 and torch.equal(p, masters[n]) for n, p in now.items())

    # Served: attached to the reloaded base, the adapter computes exactly the fingerprint it was saved with.
    served, base_again = ck.load(path, stored_dtypes=True)
    ka.attach(served, tmp_path / "adapter", base_manifest=base_again)
    served.requires_grad_(False)
    reference = fp.verify(tmp_path / "adapter", written["fingerprint"])
    assert not torch.equal(reference, fp.verify(path, manifest["fingerprint"]))  # the adapter changes the model
    ids = fp.probe_ids(tmp_path / "adapter", written["fingerprint"])
    assert torch.equal(fp.compute(served, ids, precision=PRECISION), reference)


def test_an_adapter_on_a_held_base_is_saved_as_the_master_check_switched_off_did(tmp_path, monkeypatch, held_base):
    path, manifest = held_base
    held, base = ck.load(path, stored_dtypes=True)
    new = ka.save(_adapted(held), tmp_path / "new", base_manifest=base, precision=PRECISION)

    old_model = _adapted(_bf16_base())
    with pytest.raises(ValueError, match="master weights"):  # not held, nothing switched off: the save refuses
        ka.save(old_model, tmp_path / "refused", base_manifest=base, precision=PRECISION)
    kept = []
    for module in ka.adapted_modules(old_model).values():  # the old way: cast A and B by hand for the write
        for p in (module.lora_A.weight, module.lora_B.weight):
            if p.dtype != module.weight.dtype:
                kept.append((p, p.data))
                p.data = p.data.to(module.weight.dtype)
    with _master_check_off(monkeypatch):
        old = ka.save(old_model, tmp_path / "old", base_manifest=base, precision=PRECISION)
    for p, data in kept:
        p.data = data

    assert new == old
    for name in (ka.WEIGHTS_FILE, fp.FILE):
        assert (tmp_path / "new" / name).read_bytes() == (tmp_path / "old" / name).read_bytes(), name


def test_a_frozen_adapter_on_a_held_base_keeps_its_masters_and_stays_frozen(tmp_path, held_base):
    path, _ = held_base
    model, base = ck.load(path, stored_dtypes=True)
    _adapted(model)
    frozen = [m.lora_A.weight for m in ka.adapted_modules(model).values()][:2]  # quarantined: frozen, still fp32
    for p in frozen:
        p.requires_grad_(False)
    kp.assert_realized(model, PRECISION)
    ka.save(model, tmp_path / "adapter", base_manifest=base, precision=PRECISION)
    assert all(not p.requires_grad and p.dtype == torch.float32 for p in frozen)


# --- resuming an adapter on a held base (review 2026-12-05) ---------------------------------------------------------
# The adapter file holds A and B as they serve, in the adapted layer's dtype. Until 2026-12-05 that was all a resume
# state on a held base kept of them, so a resume continued from the fp32 masters rounded to bf16, silently, against
# the adapters spec's "bit for bit in fp32". A resume state now keeps the masters exactly (ka.MASTERS_FILE).


def _resume_artifact(path, out, held=True, **save):
    model, base = ck.load(path, stored_dtypes=True) if held else ck.load(path)
    _adapted(model.requires_grad_(False))
    masters = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    written = ka.save(model, out, base_manifest=base, precision=PRECISION, step=1, **save)
    return masters, written


def _attached(path, adapter, held=True):
    model, base = ck.load(path, stored_dtypes=True) if held else ck.load(path)
    ka.attach(model, adapter, base_manifest=base)
    return model


def test_an_adapter_saved_to_resume_on_a_held_base_attaches_its_exact_masters(tmp_path, held_base):
    path, _ = held_base
    masters, written = _resume_artifact(path, tmp_path / "resume", train_state={"step": 1})
    assert ka.MASTERS_FILE in written["files"]
    narrowed = {n.removeprefix(ka.PEFT_PREFIX) for n in load_file(str(tmp_path / "resume" / ka.MASTERS_FILE))}
    stored = load_file(str(tmp_path / "resume" / ka.WEIGHTS_FILE))
    assert narrowed == {n.removeprefix(ka.PEFT_PREFIX) for n, t in stored.items() if t.dtype == torch.bfloat16}
    assert narrowed and len(narrowed) < len(masters)  # outside the fp32 islands only: inside, A and B are fp32
    resumed = dict(_attached(path, tmp_path / "resume").named_parameters())
    assert all(resumed[n].dtype == torch.float32 and torch.equal(resumed[n], m) for n, m in masters.items())
    # Negative control: the same adapter saved to serve (no resume state) attaches as it serves, rounded. A is drawn
    # in bf16, so its masters round to themselves; the trained B are what a resume used to lose.
    _resume_artifact(path, tmp_path / "serve")
    served = dict(_attached(path, tmp_path / "serve").named_parameters())
    assert all(served[n].dtype == torch.bfloat16 for n in narrowed)
    lost = sorted(n for n in narrowed if not torch.equal(served[n].float(), masters[n]))
    assert lost and all(n.endswith("lora_B.weight") for n in lost)


def test_the_masters_change_nothing_that_serves(tmp_path, held_base):
    """The adapter file and the fingerprint are the same bytes with a resume state or without, and the adapter
    attached with its masters computes exactly the fingerprint it was saved with."""
    path, _ = held_base
    _, with_state = _resume_artifact(path, tmp_path / "resume", train_state={"step": 1})
    _, without = _resume_artifact(path, tmp_path / "serve")
    for name in (ka.WEIGHTS_FILE, fp.FILE):
        assert (tmp_path / "resume" / name).read_bytes() == (tmp_path / "serve" / name).read_bytes(), name
    assert with_state["fingerprint"] == without["fingerprint"] and ka.MASTERS_FILE not in without["files"]
    served = _attached(path, tmp_path / "resume").requires_grad_(False)
    reference = fp.verify(tmp_path / "resume", with_state["fingerprint"])
    ids = fp.probe_ids(tmp_path / "resume", with_state["fingerprint"])
    assert torch.equal(fp.compute(served, ids, precision=PRECISION), reference)


def test_a_base_that_is_not_held_saves_no_masters(tmp_path):
    ck.save(km.build(tiny_config(), seed=0).requires_grad_(False), tmp_path / "base", precision=PRECISION)
    masters, written = _resume_artifact(tmp_path / "base", tmp_path / "resume", held=False, train_state={"step": 1})
    assert ka.MASTERS_FILE not in written["files"]  # A and B are the masters' dtype already: the file holds them
    resumed = dict(_attached(tmp_path / "base", tmp_path / "resume", held=False).named_parameters())
    assert all(torch.equal(resumed[n], m) for n, m in masters.items())


def test_a_live_adapter_drawn_narrower_takes_the_exact_masters(tmp_path, held_base):
    """attach() onto a model that already carries the adapter keeps its parameters (an optimizer's references) and
    upcasts an A or B drawn in the layer's dtype to its master, exactly."""
    path, _ = held_base
    masters, _ = _resume_artifact(path, tmp_path / "resume", train_state={"step": 1})
    model, base = ck.load(path, stored_dtypes=True)
    torch.manual_seed(1)
    ka.LoRA(TARGETS, rank=4, alpha=8.0).apply(model)  # drawn in each layer's dtype, not yet upcast
    live = dict(model.named_parameters())
    assert {live[n].dtype for n in masters} == {torch.bfloat16, torch.float32}
    ka.attach(model, tmp_path / "resume", base_manifest=base)
    now = dict(model.named_parameters())
    assert all(now[n] is live[n] and now[n].dtype == torch.float32 and torch.equal(now[n], m) for n, m in masters.items())


@pytest.mark.parametrize("other", [lambda t: t + 1e-3, lambda t: t.double()], ids=["values", "dtype"])
def test_masters_that_are_not_the_adapter_as_written_are_refused(tmp_path, held_base, monkeypatch, other):
    """Masters that do not round to the adapter file, or are not in the contract's master dtype (though they round
    to it), are what a writer that saved something else would leave: attach refuses them."""
    path, _ = held_base
    served = ka._as_served

    @contextlib.contextmanager
    def nudged(model):
        with served(model) as masters:
            yield {n: other(t) for n, t in masters.items()}

    _resume_artifact(path, tmp_path / "good", train_state={"step": 1})
    _attached(path, tmp_path / "good")  # negative control
    monkeypatch.setattr(ka, "_as_served", nudged)
    _resume_artifact(path, tmp_path / "bad", train_state={"step": 1})
    with pytest.raises(ValueError, match="is not the torch.float32 master of the adapter as written"):
        _attached(path, tmp_path / "bad")


# --- the masters attach checks are those of the A and B that trained (2026-12-06) ----------------------------------
# Until 2026-12-06 a resume state's masters file was checked entry by entry, so one that left out a trained B was
# accepted and that B resumed rounded. Requiring a master for every A and B stored narrower instead (tried, and
# withdrawn) refused what kilearn's own save writes: a frozen A held in the base's dtype has no master. The save now
# records which A and B were training, and attach requires, compares and attaches the masters of exactly those.


@pytest.fixture(scope="module")
def plain_base(tmp_path_factory):
    """A base that is not held: every weight in the masters' dtype, fp32."""
    path = tmp_path_factory.mktemp("plain") / "base"
    return path, ck.save(km.build(tiny_config(), seed=0).requires_grad_(False), path, precision=PRECISION)


def _adapter_of_kind(model, kind):
    """`model` with an adapter as a run leaves it at a save. Every A and B that trains is in the masters' dtype;
    "frozen A" leaves each A frozen in the layer's dtype (LoRA with A held: no master, by design); "quarantined A" freezes
    each A after it moved in fp32 (as a quarantined partition stays); "served" freezes them all."""
    torch.manual_seed(1)
    overrides = (ka.Override("q_proj", 2, 4.0),) if kind == "mixed ranks" else ()
    ka.LoRA(TARGETS, rank=4, alpha=8.0, overrides=overrides).apply(model)
    modules = ka.adapted_modules(model).values()
    if kind == "frozen A":
        for module in modules:
            module.lora_A.weight.requires_grad_(False)
    g = torch.Generator().manual_seed(2)
    for module in modules:
        for p in (module.lora_A.weight, module.lora_B.weight):
            if p.requires_grad:
                p.data = (p.data.float() + 1e-3 * torch.randn(p.shape, generator=g)).contiguous()
    if kind in ("quarantined A", "served"):
        for module in modules:
            module.lora_A.weight.requires_grad_(False)
            if kind == "served":
                module.lora_B.weight.requires_grad_(False)
    return model


def _rewritten(adapter, masters=None, lineage=None):
    """The artifact as a writer other than kilearn's save would leave it: its masters file and its lineage changed,
    the manifest's file entry and digest made to match."""
    manifest = mf.read(adapter)
    if masters is not None:
        held = load_file(str(adapter / ka.MASTERS_FILE)) if ka.MASTERS_FILE in manifest["files"] else {}
        save_file(masters(held), str(adapter / ka.MASTERS_FILE))
        manifest["files"][ka.MASTERS_FILE] = mf.file_entry(adapter / ka.MASTERS_FILE)
    if lineage is not None:
        lineage(manifest["lineage"])
    manifest["digest"] = mf.digest(manifest)
    (adapter / mf.MANIFEST_FILE).write_text(json.dumps(manifest, indent=1, sort_keys=True), encoding="utf-8")


KINDS = ("lora", "mixed ranks", "frozen A", "quarantined A", "served")


@pytest.mark.parametrize("resume", [False, True], ids=["to serve", "to resume"])
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("held,precision", [(True, "bf16"), (True, "bf16-narrow"), (False, "fp32"),
                                            (False, "bf16"), (False, "bf16-narrow")])
def test_every_adapter_kilearn_saves_attaches(tmp_path, held_base, plain_base, held, precision, kind, resume):
    """Each kind of adapter kilearn's save writes, under each contract it saves under, on a held base and on one that
    is not: it attaches. What trained comes back as its masters, exactly, from a resume state on a held base, and as it
    was saved otherwise; what did not train comes back as it serves. The masters kept are exactly those of what trained
    and was written narrower, and only a resume state on a held base records what trained."""
    path, _ = held_base if held else plain_base
    model, base = ck.load(path, stored_dtypes=True) if held else ck.load(path)
    _adapter_of_kind(model, kind)
    live = {n: p.detach().clone() for n, p in ka.adapter_state(model).items()}
    trained = sorted(n for n, p in model.named_parameters() if p.requires_grad)
    written = ka.save(model, tmp_path / "adapter", base_manifest=base, precision=precision, step=1,
                      train_state={"step": 1} if resume else None)
    stored = {n.removeprefix(ka.PEFT_PREFIX): t for n, t in load_file(str(tmp_path / "adapter" / ka.WEIGHTS_FILE)).items()}
    narrower = {n for n, t in stored.items() if t.dtype != torch.float32}
    assert bool(narrower) is held
    exact = set(trained) & narrower if held and resume else set()
    assert written["lineage"].get("trained") == (trained if held and resume else None)
    assert ({n.removeprefix(ka.PEFT_PREFIX) for n in load_file(str(tmp_path / "adapter" / ka.MASTERS_FILE))}
            if ka.MASTERS_FILE in written["files"] else set()) == exact

    attached = ka.adapter_state(_attached(path, tmp_path / "adapter", held=held))
    assert attached.keys() == live.keys()
    for n, t in attached.items():
        want = live[n] if n in exact else stored[n]
        assert t.dtype == want.dtype and torch.equal(t, want), n
    if kind == "quarantined A" and held:  # the negative control: a frozen A's master is not what it serves
        assert any(not torch.equal(live[n], stored[n].float()) for n in narrower if ".lora_A." in n)


def test_masters_that_leave_out_a_trained_a_or_b_are_refused(tmp_path, held_base, monkeypatch):
    """A masters file without the master of one B that trained (what a writer other than kilearn's save could leave):
    attached, that B would resume rounded to bf16 while the rest resume exact. attach refuses it."""
    path, _ = held_base
    served = ka._as_served

    @contextlib.contextmanager
    def one_short(model):
        with served(model) as masters:
            left_out = sorted(n for n in masters if n.endswith("lora_B.weight"))[0]
            yield {n: t for n, t in masters.items() if n != left_out}

    monkeypatch.setattr(ka, "_as_served", one_short)
    _resume_artifact(path, tmp_path / "short", train_state={"step": 1})
    with pytest.raises(ValueError, match="lacks the torch.float32 master of 1 A or B that trained"):
        _attached(path, tmp_path / "short")
    _rewritten(tmp_path / "short", masters=lambda held: {})  # none at all
    with pytest.raises(ValueError, match=r"lacks the torch.float32 master of \d+ A or B that trained"):
        _attached(path, tmp_path / "short")


def test_a_tampered_master_of_a_trained_a_or_b_is_refused(tmp_path, held_base):
    path, _ = held_base
    _resume_artifact(path, tmp_path / "resume", train_state={"step": 1})
    _attached(path, tmp_path / "resume")  # negative control
    first = sorted(load_file(str(tmp_path / "resume" / ka.MASTERS_FILE)))[0]
    _rewritten(tmp_path / "resume", masters=lambda held: {**held, first: held[first] + 1e-3})
    with pytest.raises(ValueError, match=f"{first} is not the torch.float32 master of the adapter as written"):
        _attached(path, tmp_path / "resume")


def test_a_master_for_an_a_or_b_that_did_not_train_is_neither_required_nor_compared(tmp_path, held_base):
    """A frozen A held in the base's dtype has no master and needs none. A master a file holds for an A that did not
    train, even one that is not the A as written, is not compared, and not attached: that A attaches as it serves."""
    path, _ = held_base
    model, base = ck.load(path, stored_dtypes=True)
    _adapter_of_kind(model, "frozen A")
    ka.save(model, tmp_path / "adapter", base_manifest=base, precision=PRECISION, step=1, train_state={"step": 1})
    stored = load_file(str(tmp_path / "adapter" / ka.WEIGHTS_FILE))
    frozen = sorted(n for n, t in stored.items() if ".lora_A." in n and t.dtype == torch.bfloat16)
    assert frozen and not set(frozen) & set(load_file(str(tmp_path / "adapter" / ka.MASTERS_FILE)))
    _attached(path, tmp_path / "adapter")  # not required

    _rewritten(tmp_path / "adapter", masters=lambda held: {**held, frozen[0]: stored[frozen[0]].float() + 1.0})
    attached = ka.adapter_state(_attached(path, tmp_path / "adapter"))  # not compared
    name = frozen[0].removeprefix(ka.PEFT_PREFIX)
    assert attached[name].dtype == torch.bfloat16 and torch.equal(attached[name], stored[frozen[0]])  # not attached


def test_the_record_of_what_trained_names_tensors_of_the_adapter(tmp_path, held_base):
    path, _ = held_base
    for bad in (lambda lineage: lineage["trained"].append("model.embed_tokens.weight"),
                lambda lineage: lineage.update(trained="all")):
        _resume_artifact(path, tmp_path / "bad", train_state={"step": 1})
        _rewritten(tmp_path / "bad", lineage=bad)
        with pytest.raises(ValueError, match="record of the A and B that trained"):
            _attached(path, tmp_path / "bad")
        shutil.rmtree(tmp_path / "bad")


def test_a_resume_state_saved_before_the_record_attaches_its_masters_as_before(tmp_path, held_base):
    """A resume state written until 2026-12-06 has masters and no record of what trained: each master it holds is
    checked and attached, as then, so a run interrupted then still resumes exactly."""
    path, _ = held_base
    masters, _ = _resume_artifact(path, tmp_path / "resume", train_state={"step": 1})
    _rewritten(tmp_path / "resume", lineage=lambda lineage: lineage.pop("trained"))
    resumed = dict(_attached(path, tmp_path / "resume").named_parameters())
    assert all(resumed[n].dtype == torch.float32 and torch.equal(resumed[n], m) for n, m in masters.items())
    first = sorted(load_file(str(tmp_path / "resume" / ka.MASTERS_FILE)))[0]
    _rewritten(tmp_path / "resume", masters=lambda held: {**held, first: held[first] + 1e-3})
    with pytest.raises(ValueError, match="is not the torch.float32 master of the adapter as written"):
        _attached(path, tmp_path / "resume")


def _held_run(path, restore=None):
    from kilearn import loop

    model, base = ck.load(path, stored_dtypes=True)
    if restore is not None:
        ka.attach(model, restore, base_manifest=base)
    params = ka.LoRA(TARGETS, rank=4, alpha=8.0)
    params.apply(model)
    for p in model.parameters():  # the caller's exact upcast to the masters (the precision spec), as before
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.float()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2, weight_decay=0.1)
    return model, base, params, optimizer, loop


def _held_steps(model, run, optimizer, loop, n, start=0):
    from kilearn import data as kd
    from kilearn import signals as ks
    from kilearn.testing import sequences

    stream = kd.TokenStream(sequences(32), seq_len=16, batch_size=2, seed=5, start=start)
    batches = iter(stream)
    for _ in range(n):
        loop.step(model, run, [next(batches)], [ks.CrossEntropy()], optimizer, max_grad_norm=1.0)
    return stream.position


@pytest.mark.parametrize("rounded", [False, True])
def test_a_lora_run_on_a_held_base_resumes_bit_for_bit(tmp_path, held_base, rounded):
    """The public resume path (the adapters spec) on a held bf16 base: four steps straight, against two, a save
    with the resume state, everything again from disk, and two more. `rounded` is the negative control: the masters
    rounded to the layer's dtype, as a resume state held them before, and the run diverges."""
    path, _ = held_base
    torch.manual_seed(0)
    model, _, params, optimizer, loop = _held_run(path)
    _held_steps(model, loop.start(model, params, PRECISION, optimizer), optimizer, loop, 4)
    whole = {n: t.detach().clone() for n, t in ka.adapter_state(model).items()}

    torch.manual_seed(0)
    model, base, params, optimizer, loop = _held_run(path)
    run = loop.start(model, params, PRECISION, optimizer)
    position = _held_steps(model, run, optimizer, loop, 2)
    ka.save(model, tmp_path / "step2", base_manifest=base, precision=PRECISION, step=run.next_step,
            train_state={"optimizer": optimizer.state_dict(), "data_position": position, "quarantined": [],
                         "step": run.next_step})
    model, _, params, optimizer, loop = _held_run(path, restore=tmp_path / "step2")
    if rounded:
        for module in ka.adapted_modules(model).values():
            for p in (module.lora_A.weight, module.lora_B.weight):
                p.data = p.data.to(module.weight.dtype).float()
    state = ka.load_train_state(tmp_path / "step2", restore_rng=True)
    optimizer.load_state_dict(state["optimizer"])
    run = loop.start(model, params, PRECISION, optimizer, start_step=state["step"], quarantined=state["quarantined"])
    _held_steps(model, run, optimizer, loop, 2, start=state["data_position"])
    resumed = {n: t.detach() for n, t in ka.adapter_state(model).items()}
    assert whole.keys() == resumed.keys()
    assert all(torch.equal(whole[n], resumed[n]) for n in whole) is not rounded
