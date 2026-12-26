"""Artifacts on disk: HF layout plus a manifest written last (spec F2)."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import random
import shutil
import tempfile
from pathlib import Path
from typing import Any, Callable, Mapping

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn

from kilearn import fingerprint as fp
from kilearn import manifest as mf
from kilearn import model as km
from kilearn import onboard
from kilearn import params as kp
from kilearn import w2
from kilearn.w2 import vq

__all__ = ["WEIGHTS_FILE", "as_stored", "capture_rng_state", "load", "load_as_saved", "load_train_state",
           "restore_rng_state", "save", "stored_as_masters", "verify", "write_atomically"]


WEIGHTS_FILE = "model.safetensors"
TRAIN_STATE_FILE = "kiln_train_state.pt"
FROZEN_CODES_FILE = "kiln_frozen_codes.json"  # the site map of a model held on frozen-code grids (vq.SiteMap.to_record)
HELD_DTYPES_FILE = "kiln_held_dtypes.json"  # beside it: each held parameter's dtype (vq.held_dtypes)


def capture_rng_state() -> dict:
    """Capture global Python, optional NumPy, and available torch CPU/CUDA/MPS RNGs in weights-only-safe data.

    Caller-owned generators and data-stream positions still belong in the caller's train_state.
    """
    state = {"schema": "kiln.rng/1", "python": random.getstate(), "torch_cpu": torch.get_rng_state(),
             "numpy": None, "cuda": [], "mps": None}
    try:
        import numpy as np
    except ImportError:
        pass
    else:
        algorithm, keys, position, has_gauss, cached_gaussian = np.random.get_state()
        state["numpy"] = (algorithm, keys.tolist(), position, has_gauss, cached_gaussian)
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    if torch.backends.mps.is_available():
        state["mps"] = torch.mps.get_rng_state()
    return state


def restore_rng_state(state: Mapping[str, Any]) -> None:
    """Restore a captured global RNG state after reconstructing the model and other stochastic objects."""
    if state.get("schema") != "kiln.rng/1":
        raise ValueError("a captured kiln.rng/1 RNG state is required")
    if state["cuda"] and (not torch.cuda.is_available() or len(state["cuda"]) != torch.cuda.device_count()):
        raise ValueError("saved CUDA RNG state requires the same available CUDA device count")
    if state["mps"] is not None and not torch.backends.mps.is_available():
        raise ValueError("saved MPS RNG state requires an available MPS device")
    if state["numpy"] is not None:
        import numpy as np
        algorithm, keys, position, has_gauss, cached_gaussian = state["numpy"]
        np.random.set_state((algorithm, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached_gaussian))
    random.setstate(state["python"])
    torch.set_rng_state(state["torch_cpu"].cpu())
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])
    if state["mps"] is not None:
        torch.mps.set_rng_state(state["mps"])


@contextlib.contextmanager
def _preserving_rng():
    """Building a model seeds every global generator; a load must not move the caller's training stream."""
    state = capture_rng_state()
    try:
        yield
    finally:
        restore_rng_state(state)


def _durable(path: Path) -> None:
    """fsync a file or directory: the rename that publishes an artifact must never outlive its contents."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_atomically(out_dir: str | Path, write: Callable[[Path], dict], *, manifest_file: str = mf.MANIFEST_FILE) -> dict:
    """Run `write(tmp_dir) -> manifest`, then write the manifest last and rename the directory into place.

    A manifest therefore exists only if every file it describes is complete (F1 rule 5): every byte is fsynced
    before the rename, and the rename itself before returning, so a power loss cannot leave a published manifest
    over unwritten data. Artifacts are immutable.
    """
    out_dir = Path(out_dir)
    if out_dir.exists():
        raise FileExistsError(f"{out_dir} exists; artifacts are immutable")
    tmp = Path(tempfile.mkdtemp(prefix=".kilearn-", dir=out_dir.parent))
    try:
        # mkdtemp makes a private directory. An artifact is read by other processes and users, so it takes the
        # mode an ordinary mkdir gets under the caller's umask, measured rather than assumed.
        probe = tmp / ".mode"
        os.mkdir(probe)
        os.chmod(tmp, os.stat(probe).st_mode & 0o777)
        os.rmdir(probe)
        manifest = write(tmp)
        (tmp / manifest_file).write_text(json.dumps(manifest, indent=1, sort_keys=True), encoding="utf-8")
        for path in sorted(tmp.rglob("*"), key=lambda p: (p.is_dir(), str(p))):  # files, then their directories
            _durable(path)
        _durable(tmp)
        os.replace(tmp, out_dir)
        _durable(out_dir.parent)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return manifest


def save(
    model: nn.Module,
    out_dir: str | Path,
    *,
    precision: str,
    parent: str | None = None,
    base: str | None = None,
    step: int = 0,
    trainable: list[str] | None = None,
    data_sha256: str | None = None,
    train_state: Mapping[str, Any] | None = None,
    codec: Mapping[str, str] | None = None,
    frozen_codes: Mapping[str, Any] | None = None,
) -> dict:
    """Write tensors, config, precision-bound fingerprint and optional verified resume state, manifest last.

    Resume state receives the artifact step and a global RNG snapshot unless the caller supplies one. Saving
    preserves the caller's global RNG state; opt into restoring it with load_train_state(..., restore_rng=True).
    `codec` is the identity of the tokenizer and template the model was trained with (kilearn.codec.Codec.identity):
    recorded on every kind, so a compiled set and the artifact it trains can be checked to agree.
    `frozen_codes` is the site map of a model held on frozen-code grids, as `vq.SiteMap.to_record()` writes it:
    required for such a model and checked against it, it is written as a declared file of the artifact
    (FROZEN_CODES_FILE), and `load` installs the same structure from it. A model that holds nothing takes none,
    and its artifact is what it was before these grids existed. Beside the record goes each held parameter's dtype
    (HELD_DTYPES_FILE, `vq.held_dtypes`), which a load in the stored dtypes holds it in.
    """
    codec = _codec_identity(codec)
    sites = _frozen_code_sites(model, frozen_codes)
    state = train_state_for(train_state, step)
    tensors = {n: t.detach().contiguous() for n, t in km.stored_state(model).items()}
    if any(".lora_A." in n or ".lora_B." in n for n in tensors):
        raise ValueError("model has an adapter attached; save the adapter with kilearn.adapters.save, or a bank with "
                         "kilearn.adapters.save_bank — each takes train_state to resume — adapters are never merged into a "
                         "base checkpoint")
    rng_before = capture_rng_state() if state is not None else None
    if state is not None:
        state.setdefault("rng", rng_before)

    def write(tmp: Path) -> dict:
        save_file(tensors, str(tmp / WEIGHTS_FILE))
        saved_config = copy.deepcopy(model.config)
        saved_config.architectures = [km.architecture(model)]
        saved_config.save_pretrained(tmp)
        fingerprint = fp.write(model, tmp, precision=precision)
        files = {"config.json": mf.file_entry(tmp / "config.json")}
        if state is not None:
            files[TRAIN_STATE_FILE] = write_train_state(tmp, state)
        if sites is not None:
            record = json.dumps(sites.to_record(), indent=1, sort_keys=True)
            (tmp / FROZEN_CODES_FILE).write_text(record, encoding="utf-8")
            files[FROZEN_CODES_FILE] = mf.file_entry(tmp / FROZEN_CODES_FILE)
            dtypes = json.dumps(vq.held_dtypes(model), indent=1, sort_keys=True)
            (tmp / HELD_DTYPES_FILE).write_text(dtypes, encoding="utf-8")
            files[HELD_DTYPES_FILE] = mf.file_entry(tmp / HELD_DTYPES_FILE)
        config = json.loads((tmp / "config.json").read_text(encoding="utf-8"))
        written = load_file(str(tmp / WEIGHTS_FILE))  # hash the tensors as written, not as held in memory
        return mf.build(
            written, kind="checkpoint", architecture=km.architecture(model), config=config, precision=precision,
            lineage={"parent": parent, "base": base, "code_sha256": mf.code_sha256(), "data_sha256": data_sha256,
                     "step": step, "trainable": sorted(trainable) if trainable is not None else None},
            fingerprint=fingerprint, files=files, model_config_sha256=km.config_sha256(model.config),
            tokenizer_sha256=codec["tokenizer_sha256"], chat_codec_sha256=codec["chat_codec_sha256"],
        )

    try:
        return write_atomically(out_dir, write)
    finally:
        if rng_before is not None:
            restore_rng_state(rng_before)


def train_state_for(train_state: Mapping[str, Any] | None, step: int) -> dict | None:
    """The resume state an artifact will carry: the caller's, with the artifact's step, which it must not contradict.
    The global RNG is captured by the writer (checkpoint.save, adapters.save, adapters.save_bank) unless supplied."""
    if type(step) is not int or step < 0:
        raise ValueError("artifact step must be a nonnegative integer")
    state = dict(train_state) if train_state is not None else None
    if state is not None and (type(state.get("step", step)) is not int or state.get("step", step) != step):
        raise ValueError("train state step must match the artifact lineage step")
    if state is not None:
        state.setdefault("step", step)
    return state


def write_train_state(directory: Path, state: Mapping[str, Any]) -> dict:
    """Write the resume state beside an artifact's tensors and return its file entry for the manifest."""
    torch.save(dict(state), directory / TRAIN_STATE_FILE)
    return mf.file_entry(directory / TRAIN_STATE_FILE)


def read_train_state(artifact_dir: str | Path, manifest: Mapping, *, restore_rng: bool = False) -> dict:
    """The declared resume state of an artifact whose manifest the caller has verified: the bytes are checked against
    the manifest before they are deserialized, and the step against the lineage step."""
    artifact_dir = Path(artifact_dir)
    if TRAIN_STATE_FILE not in manifest["files"]:
        raise ValueError(f"no declared {TRAIN_STATE_FILE}; this artifact cannot resume training")
    payload = (artifact_dir / TRAIN_STATE_FILE).read_bytes()
    if {"sha256": mf.sha256_bytes(payload), "bytes": len(payload)} != manifest["files"][TRAIN_STATE_FILE]:
        raise ValueError(f"artifact file content mismatch before deserialization: {TRAIN_STATE_FILE}")
    state = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    if (not isinstance(state, dict) or type(state.get("step")) is not int
            or state["step"] != manifest["lineage"]["step"]):
        raise ValueError("train state step does not match the artifact lineage step")
    if restore_rng:
        if "rng" not in state:
            raise ValueError("train state has no captured RNG state")
        restore_rng_state(state["rng"])
    return state


def _frozen_code_sites(model: nn.Module, record: Mapping[str, Any] | None) -> vq.SiteMap | None:
    """The site map an artifact of `model` will carry, or None for a model that holds nothing. A held model without
    a record, a record for a model that holds nothing, and a record that is not the model's are each refused: the
    artifact would not load, or would load as another format."""
    held = vq.frozen(model)
    if record is None:
        if held:
            raise ValueError(f"the model holds {len(held)} parameters on frozen-code grids, e.g. {sorted(held)[:3]}; "
                             "save it with frozen_codes=<its site map>.to_record(), which a load installs from")
        return None
    sites = vq.SiteMap.from_record(record)
    if not held:
        raise ValueError("frozen_codes describes held parameters and the model holds none (vq.install)")
    vq.check(model, sites)
    return sites


def read_held_dtypes(artifact_dir: str | Path, manifest: Mapping) -> dict | None:
    """Each held parameter's dtype as the artifact records it, or None for one that records none (saved before the
    record existed, or holding nothing), for a manifest the caller has verified; the bytes are checked first."""
    if HELD_DTYPES_FILE not in manifest["files"]:
        return None
    payload = (Path(artifact_dir) / HELD_DTYPES_FILE).read_bytes()
    if {"sha256": mf.sha256_bytes(payload), "bytes": len(payload)} != manifest["files"][HELD_DTYPES_FILE]:
        raise ValueError(f"artifact file content mismatch before parsing: {HELD_DTYPES_FILE}")
    return json.loads(payload.decode("utf-8"))


def as_stored(model: nn.Module, tensors: Mapping[str, torch.Tensor], held: Mapping[str, str] | None) -> None:
    """Before a strict load in the stored dtypes: each of the model's tensors that `tensors` holds takes that tensor's
    dtype (an empty tensor the load fills, so nothing is converted), and each held parameter the dtype `held` records
    (`vq.hold_in`). A model holding parameters on frozen-code grids with no record of their dtypes is refused: built
    in one dtype, a held parameter inside an fp32 island would decode to the wrong one."""
    owners = {**dict(model.named_buffers()), **dict(model.named_parameters())}
    for name, t in tensors.items():
        owner = owners.get(name)
        if owner is not None and t.is_floating_point() and owner.dtype != t.dtype:
            owner.data = torch.empty(owner.shape, dtype=t.dtype)  # the strict load fills it: nothing is converted
    if vq.frozen(model):
        if held is None:
            raise ValueError("a model held on frozen-code grids loads in its stored dtypes only with a record of each "
                             "held parameter's dtype (vq.held_dtypes); this one carries none")
        vq.hold_in(model, held)


def stored_as_masters(precision: str, tensors: Mapping[str, Mapping]) -> bool:
    """Whether every floating tensor of a manifest's (or a gathered record's) entries is stored in the precision
    contract's master dtype: the default load's case. A base stored in bf16 with its fp32 islands is not."""
    master = str(kp.contract(precision).master).removeprefix("torch.")
    return all(e["dtype"] == master for e in tensors.values() if e["dtype"] in _BUILD_DTYPES)


def load_as_saved(artifact_dir: str | Path, *, device: str | torch.device | None = None) -> tuple[nn.Module, dict]:
    """`load` in the master dtype where the artifact stores every floating tensor in it, else in the stored dtypes
    (`stored_dtypes=True`): what a stage loads a student or a teacher with, so a base kept in bf16 (its fp32 islands in
    fp32) and a student saved from it load as they were saved, and every artifact the default load took loads as
    before."""
    manifest = verify(artifact_dir, mode="header")
    return load(artifact_dir, stored_dtypes=not stored_as_masters(manifest["precision"], manifest["tensors"]),
                device=device)


def read_frozen_codes(artifact_dir: str | Path, manifest: Mapping) -> vq.SiteMap | None:
    """The site map an artifact carries, or None when it carries none, for a manifest the caller has verified. The
    bytes are checked against the manifest before they are parsed, and the record against this code's site classes
    (vq.SiteMap.from_record): one written by code whose formats were described otherwise is refused."""
    if FROZEN_CODES_FILE not in manifest["files"]:
        return None
    payload = (Path(artifact_dir) / FROZEN_CODES_FILE).read_bytes()
    if {"sha256": mf.sha256_bytes(payload), "bytes": len(payload)} != manifest["files"][FROZEN_CODES_FILE]:
        raise ValueError(f"artifact file content mismatch before parsing: {FROZEN_CODES_FILE}")
    return vq.SiteMap.from_record(json.loads(payload.decode("utf-8")))


def _codec_identity(codec: Mapping[str, str] | None) -> dict[str, str | None]:
    """Both hashes or neither: an artifact that records half a codec would compare as a different one later."""
    if codec is None:
        return {"tokenizer_sha256": None, "chat_codec_sha256": None}
    keys = ("tokenizer_sha256", "chat_codec_sha256")
    if set(codec) < set(keys) or any(not isinstance(codec.get(k), str) or len(codec[k]) != 64 for k in keys):
        raise ValueError("codec must carry tokenizer_sha256 and chat_codec_sha256 (kilearn.codec.Codec.identity)")
    return {k: codec[k] for k in keys}


def _config_mismatches(manifest: Mapping, config: Mapping) -> list[mf.Mismatch]:
    mismatches = []
    if mf.sha256_bytes(mf.canonical_json(config)) != manifest["model"]["config_sha256"]:
        mismatches.append(mf.Mismatch("field", "model.config_sha256"))
    if km.config_sha256(config) != manifest["model"].get("runtime_config_sha256"):
        mismatches.append(mf.Mismatch("field", "model.runtime_config_sha256"))
    return mismatches


def verify(artifact_dir: str | Path, *, mode: str = "full") -> dict:
    """Check the files against the manifest. `full` re-hashes every tensor; `header` checks names, shapes and dtypes."""
    artifact_dir = Path(artifact_dir)
    manifest = mf.read(artifact_dir)
    files = manifest.get("files")
    if not isinstance(files, dict) or "config.json" not in files:
        raise ValueError("checkpoint files must declare config.json")
    mf.verify_files(artifact_dir, files)
    if mode == "full":
        actual = {n: mf.tensor_entry(t) for n, t in load_file(str(artifact_dir / WEIGHTS_FILE)).items()}
        content = True
    elif mode == "header":
        with safe_open(str(artifact_dir / WEIGHTS_FILE), framework="pt") as f:
            actual = {
                n: {"dtype": str(f.get_slice(n).get_dtype()), "shape": list(f.get_slice(n).get_shape()), "sha256": None}
                for n in f.keys()
            }
        actual = {n: {**e, "dtype": _safetensors_dtype(e["dtype"])} for n, e in actual.items()}
        content = False
    else:
        raise ValueError(f"mode must be 'full' or 'header', got {mode!r}")
    mismatches = mf.diff_tensors(manifest["tensors"], actual, content=content)
    config = json.loads((artifact_dir / "config.json").read_text(encoding="utf-8"))
    mismatches.extend(_config_mismatches(manifest, config))
    descriptor = manifest.get("fingerprint")
    fp.verify(artifact_dir, descriptor)
    if descriptor["precision"] != manifest["precision"]:
        mismatches.append(mf.Mismatch("field", "fingerprint.precision"))
    if descriptor["probes"]["vocab_size"] != config["vocab_size"]:
        mismatches.append(mf.Mismatch("field", "fingerprint.probes.vocab_size"))
    if mismatches:
        raise km.StrictLoadError(mismatches)
    return manifest


# The dtypes a config.json names as the one its model was built in.
_BUILD_DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}


def _build_dtype(config: Mapping) -> torch.dtype:
    """The dtype the artifact's model was built in, as its config.json records it. Building in any other changes the
    realized config, which is the base's identity (`runtime_config_sha256`)."""
    declared = config.get("dtype", config.get("torch_dtype"))
    if declared not in _BUILD_DTYPES:
        raise ValueError(f"the artifact's config.json declares dtype {declared!r}; a load in the stored dtypes builds "
                         f"in the declared one, one of {sorted(_BUILD_DTYPES)}")
    return _BUILD_DTYPES[declared]


def _place_strict(model: nn.Module, tensors: Mapping[str, torch.Tensor], device: torch.device) -> None:
    """The strict load, onto `device`: names, shapes and dtypes must match exactly, never partial, never cast. Each
    tensor goes to the device and its parameter or buffer takes it as its data, so the built model's host memory is
    never written; what an artifact does not store (non-persistent buffers) follows with the module. A table the
    architecture keeps in host memory (onboard.HOST_RESIDENT) keeps its tensors there."""
    def described(state: Mapping[str, torch.Tensor]) -> dict[str, dict]:
        return {n: {"dtype": str(t.dtype).removeprefix("torch."), "shape": list(t.shape)} for n, t in state.items()}

    mismatches = mf.diff_tensors(described(km.stored_state(model)), described(tensors), content=False)
    if mismatches:
        raise km.StrictLoadError(mismatches)
    owners = {**dict(model.named_buffers()), **dict(model.named_parameters())}
    host = onboard.host_resident(model)
    with torch.no_grad():
        for name, t in tensors.items():  # a tied weight is one parameter under two names: both follow
            owners[name].data = t if any(name.startswith(h + ".") for h in host) else t.to(device)
    km.place(model, device, host=host)


def load(artifact_dir: str | Path, *, stored_dtypes: bool = False,
         device: str | torch.device | None = None) -> tuple[nn.Module, dict]:
    """Verify the manifest, config and declared files, build the HF class from config.json in the master dtype of
    the artifact's precision contract, rebuild the contract's two-bit linears, hold the parameters the artifact's
    frozen-code record names (FROZEN_CODES_FILE) on their grids, strict-load the weights.

    The weights are hashed once, as the mapping that is copied into the model: `verify(mode="header")` checks their
    names, shapes and dtypes, and the content check below covers the bytes actually loaded — so a file replaced
    between the two reads is still caught, and a 27B master is not read three times.

    `stored_dtypes=True` loads every tensor in the dtype it is stored in: a base stored in bf16, its fp32 islands in
    fp32, comes back exactly as stored, where the default refuses it. The model is built in the dtype its config
    declares, so its realized config is the base's identity, which is checked; each parameter takes its stored
    tensor's dtype before the strict load, so no value is converted. When that dtype is not the contract's master,
    the model's base is held in it (params.hold_base) and comes back frozen: a params choice says what trains, in
    masters. `device` puts each tensor on that device as it is loaded, and the rest of the model after it.
    """
    artifact_dir = Path(artifact_dir)
    manifest = verify(artifact_dir, mode="header")
    config = json.loads((artifact_dir / "config.json").read_text(encoding="utf-8"))
    mismatches = _config_mismatches(manifest, config)
    if mismatches:
        raise km.StrictLoadError(mismatches)
    tensors = load_file(str(artifact_dir / WEIGHTS_FILE))
    mismatches = mf.diff_tensors(manifest["tensors"], mf.tensor_entries(tensors))  # hashed on several threads
    if mismatches:
        raise km.StrictLoadError(mismatches)
    contract = kp.contract(manifest["precision"])
    build = _build_dtype(config) if stored_dtypes else contract.master
    with _preserving_rng():
        model = km.build(config, dtype=build, init=False)  # the strict load below writes every tensor
    if km.architecture(model) != manifest["model"]["architecture"]:
        raise km.StrictLoadError([mf.Mismatch("field", "model.architecture")])
    # The graph the artifact was saved from, before the strict load: its own scale tensors name the two-bit
    # linears, and its contract their input basis. Any other difference is the strict load's to refuse.
    sites = sorted(n.removesuffix(".w2_rho") for n in tensors if n.endswith(".w2_rho"))
    frozen = [n for n in sites if f"{n}.w2_codes" in tensors]
    if contract.tables is not None:  # the vocabulary tables first: they are not among the two-bit linears
        embedding, head = onboard.tables(model, manifest["precision"])
        w2.rebuild_tables(model, embedding, head, contract.tables, frozen=frozen)
        sites = [n for n in sites if n not in (embedding, head)]
    if sites and contract.w2 is None:
        raise km.StrictLoadError([mf.Mismatch("unexpected", f"{n}.w2_rho") for n in sites])
    if sites:
        w2.rebuild(model, sites, contract.w2, frozen=[n for n in sites if n in frozen])
    if any(n.endswith(".w2_sign_latent") or n.startswith(f"{w2.SHARED_SIGNS}.") for n in tensors):
        w2.train_signs(model)  # a run saved while its signs trained: the latents are tensors of the artifact
    if sites:
        w2.rebuild_rotation(model, tensors)  # stored angles, and trainable ones where a rotation was training
    # The frozen-code grids' counterpart of the rebuild above: the artifact's own record says which parameters are
    # held and on what; the structure alone is installed, and the strict load puts every held tensor in place. A
    # model saved held otherwise than its record says is the strict load's to refuse, by name or by shape.
    held = read_frozen_codes(artifact_dir, manifest)
    if held is not None:
        vq.install(model, held, fit=False)
    if stored_dtypes:
        as_stored(model, tensors, read_held_dtypes(artifact_dir, manifest))
    if device is None:
        km.load_state_strict(model, tensors)
    else:
        _place_strict(model, tensors, torch.device(device))
    if stored_dtypes:
        realized = km.config_sha256(model.config)
        if realized != manifest["model"]["runtime_config_sha256"]:
            raise km.StrictLoadError([mf.Mismatch("field", "model.runtime_config_sha256",
                                                  manifest["model"]["runtime_config_sha256"], realized)])
        if build != contract.master:
            kp.hold_base(model, build)
            model.requires_grad_(False)
    return model, manifest


def load_train_state(artifact_dir: str | Path, *, restore_rng: bool = False) -> dict:
    """Verify the whole artifact before deserializing its declared state; optionally restore RNG after model load."""
    artifact_dir = Path(artifact_dir)
    manifest = verify(artifact_dir, mode="full")
    return read_train_state(artifact_dir, manifest, restore_rng=restore_rng)


_SAFETENSORS_TO_TORCH = {"F32": "float32", "F16": "float16", "BF16": "bfloat16", "I64": "int64", "I32": "int32",
                         "I16": "int16", "I8": "int8", "U8": "uint8", "U16": "uint16", "U32": "uint32",
                         "U64": "uint64", "BOOL": "bool", "F64": "float64", "F8_E4M3": "float8_e4m3fn",
                         "F8_E5M2": "float8_e5m2"}


def _safetensors_dtype(code: str) -> str:
    return _SAFETENSORS_TO_TORCH.get(code, code)
