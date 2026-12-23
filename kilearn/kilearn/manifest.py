"""The manifest: every artifact's identity, lineage, and reference (spec F1)."""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

if TYPE_CHECKING:
    import torch

# torch is imported where tensors are hashed, not here: the codec and the records, which import this module, then do
# not start torch for a command line that only parses its arguments.

__all__ = ["Mismatch", "build", "canonical_json", "diff", "digest", "file_entry", "read", "sha256_bytes"]


SCHEMA = "kiln.manifest/2"
MANIFEST_FILE = "kiln_manifest.json"
KINDS = ("checkpoint", "adapter", "export", "bank")
# Fields compared by the differ as whole values, besides the tensor table.
COMPARED_FIELDS = ("schema", "kind", "model", "tokenizer_sha256", "chat_codec_sha256", "precision", "lineage",
                   "adapter", "fingerprint", "files")


def canonical_json(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def tensor_sha256(t: torch.Tensor) -> str:
    """Hash of the raw bytes: contiguous, on CPU, in the stored dtype (little-endian on every supported platform).

    hashlib reads the tensor's own memory through a memoryview: the same bytes as a bytes() copy, without making the
    copy, and without holding the interpreter lock while it hashes, so tensor_entries can hash on several threads."""
    import torch

    t = t.detach().to("cpu").contiguous().reshape(-1)  # a 0-dim tensor has bytes too; view() refuses to retype it
    return hashlib.sha256(memoryview(t.view(torch.uint8).numpy())).hexdigest() if t.numel() else sha256_bytes(b"")


def tensor_entry(t: torch.Tensor) -> dict:
    return {"dtype": str(t.dtype).removeprefix("torch."), "shape": list(t.shape), "sha256": tensor_sha256(t)}


def tensor_entries(tensors: Mapping[str, torch.Tensor], *, workers: int | None = None) -> dict[str, dict]:
    """tensor_entry of every tensor, computed on several threads: torch's thread count (it follows the CPUs a pod
    was given), at most 32, when `workers` is not set. The largest tensors are handed out first so no thread ends
    with the embedding alone. One thread took about 97 s over a 27B base's 54 GB at every adapter save, before and
    after training; a downstream loader hashes the same bytes this way in about 5 s. The entries are
    tensor_entry's, so a manifest built or checked with them is unchanged."""
    import torch

    names = sorted(tensors, key=lambda n: tensors[n].numel(), reverse=True)
    workers = max(1, min(32, torch.get_num_threads())) if workers is None else max(1, workers)
    if workers == 1 or len(names) < 2:
        return {n: tensor_entry(tensors[n]) for n in names}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return dict(zip(names, pool.map(lambda n: tensor_entry(tensors[n]), names)))


def file_entry(path: str | Path) -> dict:
    """Hash an auxiliary file as written, streaming so a resume state need not fit in memory twice."""
    h, size = hashlib.sha256(), 0
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
            size += len(chunk)
    return {"sha256": h.hexdigest(), "bytes": size}


def verify_files(artifact_dir: str | Path, files: Mapping[str, Mapping]) -> None:
    """Verify every declared auxiliary file before consuming it. Paths must stay inside the artifact."""
    root = Path(artifact_dir).resolve()
    if not isinstance(files, Mapping):
        raise ValueError("artifact files must be a declared mapping")
    for name, expected in files.items():
        path = Path(name)
        if path.is_absolute() or not path.parts or ".." in path.parts or not (root / path).resolve().is_relative_to(root):
            raise ValueError(f"unsafe artifact file path {name!r}")
        actual = file_entry(root / path)
        if actual != expected:
            raise ValueError(f"artifact file content mismatch: {name}")


def code_sha256() -> str:
    """Hash of the kilearn package source, standing in for a commit id."""
    root = Path(__file__).parent
    h = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        h.update(path.relative_to(root).as_posix().encode())
        h.update(path.read_bytes())
    return h.hexdigest()


def build(
    tensors: Mapping[str, torch.Tensor],
    *,
    kind: str,
    architecture: str,
    config: Mapping[str, Any],
    precision: str,
    lineage: Mapping[str, Any],
    tokenizer_sha256: str | None = None,
    chat_codec_sha256: str | None = None,
    adapter: Mapping[str, Any] | None = None,
    fingerprint: Mapping[str, Any] | None = None,
    model_config_sha256: str | None = None,
    files: Mapping[str, Mapping] | None = None,
) -> dict:
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    if kind == "export" and (tokenizer_sha256 is None or chat_codec_sha256 is None):
        raise ValueError("an export must record its tokenizer and chat codec hashes")
    if kind == "adapter":
        missing = {"rank", "alpha", "targets", "moe_layout", "base_compat_key"} - set(adapter or {})
        if missing:
            raise ValueError(f"an adapter manifest must record {sorted(missing)}")
    if kind == "bank":  # every slot of an adapter bank, saved to resume it (kilearn.adapters.save_bank)
        missing = {"slots", "targets", "moe_layout", "base_compat_key"} - set(adapter or {})
        if missing:
            raise ValueError(f"a bank manifest must record {sorted(missing)}")
    manifest = {
        "schema": SCHEMA,
        "kind": kind,
        "tensors": dict(sorted(tensor_entries(tensors).items())),
        "model": {"architecture": architecture, "config_sha256": sha256_bytes(canonical_json(dict(config))),
                  "runtime_config_sha256": model_config_sha256},
        "tokenizer_sha256": tokenizer_sha256,
        "chat_codec_sha256": chat_codec_sha256,
        "precision": precision,
        "lineage": dict(lineage),
        "adapter": dict(adapter) if adapter is not None else None,
        "fingerprint": dict(fingerprint) if fingerprint is not None else None,
        "files": dict(files or {}),
    }
    manifest["digest"] = digest(manifest)
    return manifest


def digest(manifest: Mapping[str, Any]) -> str:
    return sha256_bytes(canonical_json({k: v for k, v in manifest.items() if k != "digest"}))


def read(artifact_dir: str | Path) -> dict:
    path = Path(artifact_dir) / MANIFEST_FILE
    if not path.exists():
        raise FileNotFoundError(f"no {MANIFEST_FILE} in {artifact_dir}: refusing to load an artifact without a manifest")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    validate(manifest)
    return manifest


def validate(manifest: Mapping[str, Any]) -> None:
    """Check a supplied manifest too: a caller-provided digest is not proof of its contents."""
    if manifest.get("schema") != SCHEMA:
        raise ValueError(f"unsupported manifest schema {manifest.get('schema')!r}; re-export with {SCHEMA}")
    if digest(manifest) != manifest.get("digest"):
        raise ValueError("manifest digest mismatch: the manifest was edited or corrupted")


@dataclass(frozen=True)
class Mismatch:
    kind: str  # missing | unexpected | shape | dtype | content | field
    name: str
    expected: Any = None
    actual: Any = None

    def __str__(self) -> str:
        return f"{self.kind}: {self.name} (expected {self.expected!r}, got {self.actual!r})"


def diff_tensors(expected: Mapping[str, dict], actual: Mapping[str, dict], *, content: bool = True) -> list[Mismatch]:
    out = [Mismatch("missing", n) for n in sorted(expected.keys() - actual.keys())]
    out += [Mismatch("unexpected", n) for n in sorted(actual.keys() - expected.keys())]
    for name in sorted(expected.keys() & actual.keys()):
        e, a = expected[name], actual[name]
        if e["shape"] != a["shape"]:
            out.append(Mismatch("shape", name, e["shape"], a["shape"]))
        elif e["dtype"] != a["dtype"]:
            out.append(Mismatch("dtype", name, e["dtype"], a["dtype"]))
        elif content and e["sha256"] != a["sha256"]:
            out.append(Mismatch("content", name, e["sha256"][:12], a["sha256"][:12]))
    return out


def diff(expected: Mapping[str, Any], actual: Mapping[str, Any]) -> list[Mismatch]:
    """Every difference between two manifests. An empty list is the only pass."""
    out = diff_tensors(expected["tensors"], actual["tensors"])
    out += [Mismatch("field", f, expected.get(f), actual.get(f)) for f in COMPARED_FIELDS if expected.get(f) != actual.get(f)]
    return out
