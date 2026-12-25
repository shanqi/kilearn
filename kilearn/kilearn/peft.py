"""PEFT folders: an adapter in the plain layout an inference server loads, adapter_config.json beside
adapter_model.safetensors, under the server's module names, in the dtype it serves.

kilearn writes every adapter in PEFT's layout already (adapters.save), with its own manifest pinning it to its base.
A server takes a plainer folder, and a model it serves may name its modules differently from the model kilearn
trains (a multimodal release puts the text layers one level deeper, say). This module moves adapters across:

  write    tensors -> one safetensors file, each rounded once to the dtype (round to nearest even), names sorted;
           refused if a value is not finite. The file is the one safetensors itself writes.
  save     tensors and a config -> a PEFT folder, replaced whole or not at all: a server that reloads it mid-write
           sees the old folder or the new one, never a mix.
  export   a kilearn adapter artifact, verified in full -> a PEFT folder, under the server's names
  load     a PEFT folder -> a model's live adapter, in place, refused unless it is a plain LoRA of exactly that
           adapter's rank, alpha, modules and shapes
  same     whether a PEFT folder holds exactly an adapter artifact's tensors as it serves
  deltas   a PEFT folder -> each module's change to its weight, alpha/r · B·A in float32 (what a merge adds; no
           model needed)
  soup     PEFT folders of one run -> one folder, each A and B the weighted mean of theirs (adapters.soup's "factors"
           arithmetic, on what the server serves; no model needed)
  digest   a safetensors file's tensors (names, dtypes, shapes, bytes) hashed without its metadata, so two writes of
           the same tensors with different notes in the header digest alike (kilearn.tensorfile's, which needs no
           torch; `header` too)

`Names` maps kilearn's module names to the server's by a prefix swap; `Names()` maps every name to itself.
"""

from __future__ import annotations

import errno
import json
import os
import re
import shutil
import sys
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from kilearn import manifest as mf
from kilearn.tensorfile import digest, header  # torch-free, so a sampling process reads digests without torch

__all__ = ["CONFIG_FILE", "DTYPES", "Names", "SOUP_FILE", "WEIGHTS_FILE", "deltas", "digest", "export", "header",
           "load", "modules", "same", "save", "soup", "write"]

PEFT_PREFIX = "base_model.model."  # adapters.PEFT_PREFIX: PEFT's own, before every module name
CONFIG_FILE = "adapter_config.json"
SOUP_FILE = "soup.json"
WEIGHTS_FILE = "adapter_model.safetensors"
DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
_STORED = {"bf16": "BF16", "fp16": "F16", "fp32": "F32"}  # safetensors' names for them


@dataclass(frozen=True)
class Names:
    """kilearn's module names -> the server's: a module under `ours` is under `theirs` on the server, the rest of
    its name the same. A name outside the prefix has no counterpart and is refused, both ways."""
    ours: str = ""
    theirs: str = ""

    def served(self, name: str) -> str:
        """A kilearn adapter tensor's name (PEFT's prefix first) -> the server's."""
        return self._swap(name, self.ours, self.theirs)

    def trained(self, name: str) -> str:
        """A served adapter tensor's name -> kilearn's."""
        return self._swap(name, self.theirs, self.ours)

    @staticmethod
    def _swap(name: str, src: str, dst: str) -> str:
        src, dst = PEFT_PREFIX + src, PEFT_PREFIX + dst
        if not name.startswith(src):
            raise ValueError(f"{name!r} is not under {src!r}: it has no counterpart")
        return dst + name[len(src):]


# ---------------------------------------------------------------------------------------------- safetensors files


def _dtype(dtype: str) -> torch.dtype:
    if dtype not in DTYPES:
        raise ValueError(f"a PEFT folder's dtype is one of {sorted(DTYPES)}, not {dtype!r}")
    return DTYPES[dtype]


def write(tensors: Mapping[str, torch.Tensor], path: str | Path, *, dtype: str = "bf16",
          metadata: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Write `tensors` to one safetensors file in `dtype`: each read as fp32 and rounded once (round to nearest even),
    in name order, with `metadata` (strings) and safetensors' own "format": "pt" in its header. Refused if a value is
    not finite. Written beside the path and moved into place. Returns the count, the largest rounding (from fp32),
    the size, the file's sha256 and the tensors' digest."""
    path, target = Path(path), _dtype(dtype)
    if not tensors:
        raise ValueError("no tensors to write")
    meta = {"format": "pt", **{str(k): str(v) for k, v in (metadata or {}).items()}}
    out, largest = {}, 0.0
    for name in sorted(tensors):
        t = tensors[name].detach().to(device="cpu", dtype=torch.float32)
        if not torch.isfinite(t).all():
            raise ValueError(f"{name!r} has a value that is not finite")
        rounded = t.to(target).contiguous()
        if t.numel():
            largest = max(largest, float((t - rounded.float()).abs().max()))
        out[name] = rounded
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    save_file(out, str(tmp), metadata=meta)
    os.replace(tmp, path)
    return {"tensor_count": len(out), "max_abs_delta_from_fp32": round(largest, 8), "size_bytes": path.stat().st_size,
            "sha256": mf.file_entry(path)["sha256"], "tensor_sha256": digest(path)}


def _check_dtype(path: Path, dtype: str, expected: int | None) -> dict[str, int]:
    head, _ = header(path)
    counts: dict[str, int] = {}
    for name, info in head.items():
        if name != "__metadata__":
            counts[str(info.get("dtype"))] = counts.get(str(info.get("dtype")), 0) + 1
    other = {d: n for d, n in counts.items() if d != _STORED[dtype]}
    if other:
        raise ValueError(f"{path}: tensors not in {dtype}: {other}")
    if expected is not None and sum(counts.values()) != expected:
        raise ValueError(f"{path}: {sum(counts.values())} tensors, {expected} expected")
    return counts


def _exchange(a: Path, b: Path) -> bool:
    """Exchange paths `a` and `b` in one step: renameat2's RENAME_EXCHANGE on Linux, renamex_np's RENAME_SWAP on
    macOS (both flag 2). False, with nothing moved, where the C library or the file system has no such call."""
    import ctypes

    try:
        libc = ctypes.CDLL(None, use_errno=True)
        if sys.platform == "darwin":
            call, args = libc.renamex_np, (os.fsencode(a), os.fsencode(b), ctypes.c_uint(2))
        elif sys.platform.startswith("linux"):  # -100: AT_FDCWD
            call, args = libc.renameat2, (-100, os.fsencode(a), -100, os.fsencode(b), ctypes.c_uint(2))
        else:
            return False
    except (OSError, AttributeError):
        return False
    if call(*args) == 0:
        return True
    err = ctypes.get_errno()
    if err in (errno.EINVAL, errno.ENOSYS, errno.ENOTSUP, errno.EOPNOTSUPP):
        return False
    raise OSError(err, os.strerror(err), str(a), None, str(b))


def save(tensors: Mapping[str, torch.Tensor], config: Mapping[str, Any], out_dir: str | Path, *,
         dtype: str = "bf16", metadata: Mapping[str, str] | None = None,
         expected_tensors: int | None = None) -> dict[str, Any]:
    """Write a PEFT folder: `tensors` (write) and `config` as adapter_config.json (indented, keys sorted), built in a
    folder beside `out_dir` and swapped in whole: in one step where the system and the file system exchange two paths
    (Linux, macOS), else by two renames, between which `out_dir` is briefly absent. `expected_tensors`, when given, is
    the count the file must hold. Returns where it went with write's record and the file's tensors by stored dtype."""
    out_dir = Path(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{out_dir.name}.tmp.", dir=str(out_dir.parent)))
    try:
        written = write(tensors, tmp / WEIGHTS_FILE, dtype=dtype, metadata=metadata)
        dtypes = _check_dtype(tmp / WEIGHTS_FILE, dtype, expected_tensors)
        (tmp / CONFIG_FILE).write_text(json.dumps(dict(config), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        if out_dir.exists() and _exchange(tmp, out_dir):  # the new folder in and the old one at tmp, in one step
            shutil.rmtree(tmp, ignore_errors=True)
        elif out_dir.exists():
            old = Path(tempfile.mkdtemp(prefix=f".{out_dir.name}.old.", dir=str(out_dir.parent)))
            old.rmdir()
            os.replace(out_dir, old)
            try:
                os.replace(tmp, out_dir)
            finally:
                shutil.rmtree(old, ignore_errors=True)
        else:
            os.replace(tmp, out_dir)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return {"out_dir": str(out_dir), "safetensors_path": str(out_dir / WEIGHTS_FILE),
            "tensor_count": written["tensor_count"], "dtypes": dtypes, "size_bytes": written["size_bytes"],
            "sha256": written["sha256"], "tensor_sha256": written["tensor_sha256"],
            "max_abs_delta_from_fp32": written["max_abs_delta_from_fp32"]}


# ------------------------------------------------------------------------------------------------- adapters <-> PEFT


def _module(name: str) -> str:
    m = re.fullmatch(re.escape(PEFT_PREFIX) + r"(.+)\.lora_[AB]\.weight", name)
    if not m:
        raise ValueError(f"{name!r} is not a LoRA tensor name (...lora_A.weight or ...lora_B.weight after "
                         f"{PEFT_PREFIX!r})")
    return m.group(1)


def modules(names, targets: str | None = None) -> int:
    """How many modules the LoRA tensor `names` adapt, each with an A and a B; with `targets` (a regular expression),
    each module's whole name must match it (as PEFT matches a string target_modules). Refused otherwise."""
    found: dict[str, set[str]] = {}
    for n in names:
        found.setdefault(_module(n), set()).add(n.rsplit(".", 2)[-2])
    if targets is not None:
        off = sorted(m for m in found if not re.fullmatch(targets, m))
        if off:
            raise ValueError(f"{len(off)} modules outside the target pattern, e.g. {off[:3]}")
    half = sorted(m for m, ab in found.items() if ab != {"lora_A", "lora_B"})
    if half:
        raise ValueError(f"{len(half)} modules without both lora_A and lora_B, e.g. {half[:3]}")
    return len(found)


def export(adapter_dir: str | Path, out_dir: str | Path, *, names: Names = Names(),
           template: Mapping[str, Any] | None = None, targets: str | None = None, dtype: str = "bf16",
           metadata: Mapping[str, str] | None = None, expected: set[str] | None = None) -> dict[str, Any]:
    """A kilearn adapter artifact -> a PEFT folder a server loads. The artifact is verified in full (adapters.verify:
    files, config, every tensor, fingerprint); its tensors as it serves take the server's `names` and are written in
    `dtype` (save). The config is `template` (the server's config for this adapter, as its start adapter had it) with
    this adapter's rank and alpha, or else the artifact's own. `targets`, when given, is the pattern every module's
    served name matches; `expected`, the exact set of served tensor names (the start adapter's). An adapter with
    per-module ranks is refused: its patterns name kilearn's modules. Returns save's record with the module count,
    rank and alpha."""
    from kilearn import adapters as ka

    manifest, stored = ka.verify(adapter_dir)
    if manifest["kind"] != "adapter":
        raise ValueError(f"{adapter_dir} is a {manifest['kind']}, not an adapter")
    info = manifest["adapter"]
    if info.get("overrides"):
        raise ValueError(f"{adapter_dir} has per-module ranks; a PEFT folder here has one rank")
    tensors = {names.served(n): t for n, t in stored.items()}
    count = modules(tensors, targets)
    if expected is not None and set(tensors) != set(expected):
        raise ValueError(f"the served names differ from those expected: missing {sorted(set(expected) - set(tensors))[:3]}, "
                         f"unexpected {sorted(set(tensors) - set(expected))[:3]}")
    if template is not None and (template.get("rank_pattern") or template.get("alpha_pattern")):
        raise ValueError("the template config has per-module ranks; this adapter has one rank")
    own = json.loads((Path(adapter_dir) / CONFIG_FILE).read_text(encoding="utf-8"))
    config = {**(own if template is None else template), "r": int(info["rank"]), "lora_alpha": float(info["alpha"])}
    meta = {"adapter_step": str(manifest["lineage"].get("step")), **(metadata or {})}
    out = save(tensors, config, out_dir, dtype=dtype, metadata=meta, expected_tensors=2 * count)
    return {**out, "modules": count, "rank": int(info["rank"]), "alpha": float(info["alpha"]),
            "source": str(adapter_dir)}


def _plain(config: Mapping[str, Any], where) -> tuple[int, float]:
    if config.get("peft_type", "LORA") != "LORA" or config.get("use_rslora") or config.get("use_dora"):
        raise ValueError(f"{where} is not a plain LoRA (peft_type, use_rslora, use_dora)")
    if config.get("rank_pattern") or config.get("alpha_pattern"):
        raise ValueError(f"{where} has per-module ranks")
    return int(config["r"]), float(config["lora_alpha"])


def load(model: torch.nn.Module, peft_dir: str | Path, *, names: Names = Names(),
         targets: str | None = None) -> dict[str, Any]:
    """Copy a PEFT folder's adapter into `model`'s live adapter (adapters.LoRA applied), in place, each tensor cast to
    the live one's dtype. Refused, before anything is copied, unless the folder is a plain LoRA of the live adapter's
    one rank and alpha, every module's served name matches `targets` (when given), and its tensors under kilearn's
    names are exactly the live adapter's, name for name and shape for shape. Returns a short record."""
    from kilearn import adapters as ka

    peft_dir = Path(peft_dir)
    got = _plain(json.loads((peft_dir / CONFIG_FILE).read_text(encoding="utf-8")), peft_dir)
    live_modules = ka.adapted_modules(model)
    if not live_modules:
        raise ValueError("the model has no adapter to load into")
    rank, alpha, overrides = ka._specification(live_modules)
    if overrides:
        raise ValueError("the live adapter has per-module ranks; a PEFT folder here has one rank")
    if got != (rank, float(alpha)):
        raise ValueError(f"{peft_dir}: rank/alpha {got} differ from the live adapter's {(rank, float(alpha))}")
    stored = load_file(str(peft_dir / WEIGHTS_FILE))
    modules(stored, targets)
    tensors = {names.trained(n).removeprefix(PEFT_PREFIX): t for n, t in stored.items()}
    live = ka.adapter_state(model)
    if set(tensors) != set(live):
        raise ValueError(f"{peft_dir}: tensors differ from the live adapter's: missing "
                         f"{sorted(set(live) - set(tensors))[:3]}, unexpected {sorted(set(tensors) - set(live))[:3]}")
    for n, t in tensors.items():
        if tuple(t.shape) != tuple(live[n].shape):
            raise ValueError(f"{n}: shape {tuple(t.shape)}, the live adapter's {tuple(live[n].shape)}")
    with torch.no_grad():
        for n, t in tensors.items():
            live[n].copy_(t.to(device=live[n].device, dtype=live[n].dtype))
    return {"peft": str(peft_dir), "tensors": len(tensors), "rank": got[0], "alpha": got[1],
            "dtypes": sorted({str(t.dtype).removeprefix("torch.") for t in stored.values()})}


def same(peft_dir: str | Path, adapter_dir: str | Path, *, names: Names = Names()) -> dict[str, Any]:
    """Whether a kilearn adapter artifact, as it serves, holds a PEFT folder's tensors exactly, each compared in the
    artifact's dtype: the check that an adapter loaded from a folder is the one the server was given."""
    from kilearn import adapters as ka

    _, stored = ka.verify(adapter_dir)
    theirs = load_file(str(Path(peft_dir) / WEIGHTS_FILE))
    ours = {names.served(n): t for n, t in stored.items()}
    if set(ours) != set(theirs):
        return {"exact": False, "why": "names differ"}
    differ = sorted(n for n in ours if not torch.equal(ours[n], theirs[n].to(ours[n].dtype)))
    return {"exact": not differ, "tensors": len(ours), "differ": len(differ), "examples": differ[:3]}


def deltas(peft_dir: str | Path) -> dict[str, torch.Tensor]:
    """Each module's change to its weight in a PEFT folder: (lora_alpha / r) · B·A, in float32 from the stored
    tensors, by the module's name as the folder has it (PEFT's prefix and the .lora_A/.lora_B part taken off). Refused
    unless the folder is a plain LoRA (_plain: no rsLoRA, no DoRA, one rank) whose every module has an A of r rows and a
    B of r columns."""
    peft_dir = Path(peft_dir)
    rank, alpha = _plain(json.loads((peft_dir / CONFIG_FILE).read_text(encoding="utf-8")), peft_dir)
    tensors = load_file(str(peft_dir / WEIGHTS_FILE))
    modules(tensors)
    out = {}
    for name in sorted(tensors):
        if not name.endswith(".lora_A.weight"):
            continue
        a = tensors[name].to(torch.float32)
        b = tensors[name[: -len("lora_A.weight")] + "lora_B.weight"].to(torch.float32)
        if a.dim() != 2 or b.dim() != 2 or a.shape[0] != rank or b.shape[1] != rank:
            raise ValueError(f"{name}: A {tuple(a.shape)} and B {tuple(b.shape)} are not a rank-{rank} pair")
        out[_module(name)] = (alpha / rank) * (b @ a)
    return out


SOUP_CONFIG_KEYS = ("peft_type", "r", "lora_alpha", "target_modules")  # what the folders of one soup must share


def soup(sources, weights, out_dir: str | Path, *, dtype: str = "bf16", metadata: Mapping[str, str] | None = None,
         expected_tensors: int | None = None) -> dict[str, Any]:
    """One PEFT folder whose every A and B is the weighted mean of the `sources`' (PEFT folders, such as the
    checkpoints of one run as a server served them): sum_i w_i t_i in fp32 in the sources' order, as adapters.soup's
    "factors" form sums, rounded once to `dtype`. The rank stays; the update is close to the mean of theirs only for
    checkpoints close together on one run (adapters.soup says why); for separate runs, souping kilearn artifacts with
    form "exact" is the mean. The sources share their config's peft_type, r, lora_alpha and target_modules and their
    tensor names and shapes; `weights`, one each, are finite and positive and sum to 1. The first source's config is
    the soup's; soup.json beside it names the sources, their tensors' digests and the weights. Returns save's record
    with the soup's."""
    import math

    from kilearn.adapters import SOUP_WEIGHT_SUM, _weighted

    sources, weights = [Path(s) for s in sources], [float(w) for w in weights]
    if len(sources) < 2 or len(weights) != len(sources):
        raise ValueError(f"a soup is of two folders or more, one weight each: {len(sources)} folders, "
                         f"{len(weights)} weights")
    if any(not math.isfinite(w) or w <= 0 for w in weights) or abs(math.fsum(weights) - 1.0) > SOUP_WEIGHT_SUM:
        raise ValueError(f"soup weights are finite and positive and sum to 1, not {weights}")
    configs = [json.loads((s / CONFIG_FILE).read_text(encoding="utf-8")) for s in sources]
    for s, c in zip(sources[1:], configs[1:]):
        differ = [k for k in SOUP_CONFIG_KEYS if c.get(k) != configs[0].get(k)]
        if differ:
            raise ValueError(f"{s}: {differ} differ from {sources[0]}'s: a soup is of folders of one configuration")
    digests = [digest(s / WEIGHTS_FILE) for s in sources]
    if len(set(digests)) != len(digests):
        raise ValueError("a folder appears twice in the soup: give it one weight")
    parts = [load_file(str(s / WEIGHTS_FILE)) for s in sources]
    for s, p in zip(sources[1:], parts[1:]):
        if set(p) != set(parts[0]):
            raise ValueError(f"{s}: tensor names differ from {sources[0]}'s")
        bad = sorted(n for n in p if p[n].shape != parts[0][n].shape)
        if bad:
            raise ValueError(f"{s}: shapes differ from {sources[0]}'s, e.g. {bad[:3]}")
    modules(parts[0])
    tensors = {n: _weighted([p[n] for p in parts], weights) for n in sorted(parts[0])}
    out = save(tensors, configs[0], out_dir, dtype=dtype, metadata=metadata, expected_tensors=expected_tensors)
    record = {"form": "factors", "dtype": dtype, "weights": weights,
              "sources": [{"dir": str(s), "tensor_sha256": d} for s, d in zip(sources, digests)],
              "tensor_sha256": out["tensor_sha256"]}
    (Path(out_dir) / SOUP_FILE).write_text(json.dumps(record, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return {**out, "soup": record}
