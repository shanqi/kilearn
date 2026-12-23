"""A compiled set: token shards per split plus a content-addressed manifest, `dataset.json`.

    <set>/
      dataset.json                 schema kiln.dataset/1, written last (kilearn's write-then-rename, fsynced)
      <split>-00000.safetensors    input_ids [N, T] int32, target_mask [N, T] bool, lengths [N] int32
      <split>-00000.json           one meta record per row (id, source, split, ...)

The manifest names the codec (tokenizer and template by hash, with the options that change rendering), the source
(repository, revision, file hashes), every shard's hash and counts, and the drops by reason. `read()` verifies the
digest and every shard's bytes before anything is used; a shard rewritten after compilation is refused.

Where things were on the machine that compiled the set (the tokenizer's folder, the records file, the source folder)
is kept in `location`, which the digest leaves out: the same data compiled from another folder or another machine
has the same digest.

Other names a set was written under are aliases (`register_alias`): a project whose sets predate this schema registers
its own names, each with its own digest rule (which fields the digest leaves out) and, where its paths sat elsewhere,
a function that finds them. Such a set is read and verified as it was written; only `kiln.dataset/1` is written.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable, Mapping, Sequence

from kilearn_run.hashing import sha256_file, sha256_json

if TYPE_CHECKING:
    import torch

# torch, safetensors and kilearn.checkpoint are imported where shards are written or read, not here: the commands
# that import this module at start (a project's command line, `--help`) then do not start torch.

__all__ = ["DatasetError", "Example", "LOCATION", "MANIFEST", "SCHEMA", "codec_of", "digest_of", "draw",
           "examples_of", "location_of", "metas_of", "read", "register_alias", "write"]


SCHEMA = "kiln.dataset/1"
MANIFEST = "dataset.json"
LOCATION = "location"


@dataclass(frozen=True)
class Alias:
    """Another name a compiled set was written under: read and verified, never written."""

    name: str
    leaves_out: tuple[str, ...]  # what its digest leaves out besides the digest itself
    location: Callable[[Mapping], dict] | None  # where its paths sat, when not in `location`
    codec_paths: tuple[str, ...]  # codec keys that held a path, left out when a set built from it records the codec
    by: str


ALIASES: dict[str, Alias] = {}


def register_alias(name: str, *, leaves_out: tuple[str, ...] = (LOCATION,),
                   location: Callable[[Mapping], dict] | None = None, codec_paths: tuple[str, ...] = (),
                   by: str) -> None:
    """Read sets written as `name` as compiled sets of this format: their digest is the manifest without `digest` and
    without `leaves_out`; `location(manifest)` (when given) finds the paths a set of that name kept outside
    `location`; `codec_paths` are codec keys that held a path. The same registration again changes nothing; another
    one for a name already taken, or the native name, is refused."""
    if not isinstance(name, str) or not name or name == SCHEMA:
        raise ValueError(f"an alias is another schema name than {SCHEMA!r}, got {name!r}")
    if not isinstance(by, str) or not by:
        raise ValueError("register_alias needs `by`, the project whose sets carry the name")
    if isinstance(leaves_out, str) or isinstance(codec_paths, str):
        raise ValueError(f"register_alias: leaves_out and codec_paths are sequences of manifest keys, not one string: "
                         f"{leaves_out!r}, {codec_paths!r}")
    leaves_out, codec_paths = tuple(leaves_out), tuple(codec_paths)  # read once: a generator is not read twice
    for field, keys in (("leaves_out", leaves_out), ("codec_paths", codec_paths)):
        if not all(isinstance(k, str) for k in keys):
            raise ValueError(f"register_alias: {field} is a sequence of manifest keys, got {keys!r}")
    if location is not None and not callable(location):
        raise ValueError(f"register_alias: location is a function of the manifest or None, got {location!r}")
    alias = Alias(name, leaves_out, location, codec_paths, by)
    held = ALIASES.get(name)
    if held is not None and held != alias:
        raise ValueError(f"schema alias {name!r} is already registered by {held.by}")
    ALIASES[name] = alias


class DatasetError(ValueError):
    def __init__(self, code: str, detail: str):
        self.code = code
        super().__init__(f"{code}: {detail}")


@dataclass(frozen=True)
class Example:
    ids: tuple[int, ...]  # the full rendered sequence
    target_mask: tuple[bool, ...]  # True on tokens that carry loss: the target text plus the end of turn
    meta: dict  # id, source, split, and whatever the source knows (a person, an item)

    def __post_init__(self):
        if len(self.ids) != len(self.target_mask):
            raise DatasetError("example.shape", "ids and target_mask must have one length")
        if len(self.ids) < 2:
            raise DatasetError("example.short", "an example needs at least two tokens")
        if not any(self.target_mask):
            raise DatasetError("example.no_target", "an example needs at least one target token")


def _alias(manifest: Mapping) -> Alias | None:
    """The alias a manifest's schema names; None for the native name, an unregistered one, or what is not a name (a
    corrupted manifest: `read` refuses it as `dataset.schema`)."""
    schema = manifest.get("schema")
    return ALIASES.get(schema) if isinstance(schema, str) else None


def digest_of(manifest: Mapping) -> str:
    """A set's content address: the manifest without its digest and `location`, or what its alias leaves out."""
    alias = _alias(manifest)
    left_out = {"digest", *(alias.leaves_out if alias else (LOCATION,))}
    return sha256_json({k: v for k, v in manifest.items() if k not in left_out})


def location_of(manifest: Mapping) -> dict:
    """Where the compiling machine found the tokenizer, the records and the source, by name. A set written under an
    alias that kept them elsewhere is read through its alias, so readers need not know the name."""
    alias = _alias(manifest)
    if alias is not None and alias.location is not None:
        return dict(alias.location(manifest))
    return dict(manifest.get(LOCATION) or {})


def codec_of(manifest: Mapping) -> dict:
    """A set's codec record without a path an alias kept in it: what a set built from this one (a mixture) records
    as its codec."""
    alias = _alias(manifest)
    drop = set(alias.codec_paths) if alias else set()
    return {k: v for k, v in manifest["codec"].items() if k not in drop}


def write(out_dir: str | Path, *, splits: Mapping[str, Iterable[Example]], codec: Mapping, source: Mapping,
          compiler: Mapping, counts: Mapping, shard_rows: int = 1024, location: Mapping | None = None) -> dict:
    """Write every split's shards and the manifest last. Rows keep the order they are given (canonical: by id).

    `location` names where things were on this machine (paths as strings); it is kept and left out of the digest."""
    import torch
    from kilearn import checkpoint as ck
    from safetensors.torch import save_file

    splits = {k: list(v) for k, v in splits.items()}
    if "directory" in codec:
        raise DatasetError("codec.directory", "the tokenizer's folder is a location, not part of the codec: pass it "
                                              "as location['tokenizer'] (compiled.codec_of drops a path an alias kept in its codec)")
    if location is not None and (not isinstance(location, Mapping) or any(
            not isinstance(k, str) or not (isinstance(v, str) or (isinstance(v, list) and all(isinstance(x, str)
                                                                                                 for x in v)))
            for k, v in location.items())):
        raise DatasetError("location", "location maps names to a path or a list of paths, as strings")
    if not splits or any(not isinstance(k, str) or not k or "-" in k for k in splits):
        raise DatasetError("splits.names", "split names are nonempty strings without '-'")
    if type(shard_rows) is not int or shard_rows < 1:
        raise DatasetError("shard_rows", "shard_rows must be a positive integer")

    def body(tmp: Path) -> dict:
        manifest_splits = {}
        for split, examples in splits.items():
            shards = []
            for k in range(0, max(len(examples), 1), shard_rows):
                rows = examples[k:k + shard_rows]
                if not rows:
                    break
                width = max(len(e.ids) for e in rows)
                ids = torch.zeros(len(rows), width, dtype=torch.int32)
                mask = torch.zeros(len(rows), width, dtype=torch.bool)
                lengths = torch.zeros(len(rows), dtype=torch.int32)
                for i, e in enumerate(rows):
                    ids[i, : len(e.ids)] = torch.tensor(e.ids, dtype=torch.int32)
                    mask[i, : len(e.ids)] = torch.tensor(e.target_mask, dtype=torch.bool)
                    lengths[i] = len(e.ids)
                name = f"{split}-{k // shard_rows:05d}"
                save_file({"input_ids": ids, "target_mask": mask, "lengths": lengths}, str(tmp / f"{name}.safetensors"))
                (tmp / f"{name}.json").write_text(json.dumps([e.meta for e in rows], ensure_ascii=False),
                                                  encoding="utf-8")
                shards.append({"file": f"{name}.safetensors", **sha256_file(tmp / f"{name}.safetensors"),
                               "sidecar": {"file": f"{name}.json", **sha256_file(tmp / f"{name}.json")},
                               "examples": len(rows), "tokens": int(lengths.sum()),
                               "target_tokens": int(mask.sum())})
            manifest_splits[split] = {"shards": shards, "examples": len(examples),
                                      "tokens": sum(s["tokens"] for s in shards),
                                      "target_tokens": sum(s["target_tokens"] for s in shards)}
        manifest = {"schema": SCHEMA, "codec": dict(codec), "source": dict(source), "compiler": dict(compiler),
                    "counts": dict(counts), "splits": manifest_splits}
        if location:
            manifest[LOCATION] = dict(location)
        manifest["digest"] = digest_of(manifest)
        return manifest

    return ck.write_atomically(out_dir, body, manifest_file=MANIFEST)


def read(set_dir: str | Path, *, verify_shards: bool = True) -> dict:
    """The manifest, after its digest and (by default) every shard's bytes are verified."""
    set_dir = Path(set_dir)
    path = set_dir / MANIFEST
    if not path.exists():
        raise DatasetError("dataset.manifest", f"no {MANIFEST} in {set_dir}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise DatasetError("dataset.manifest", f"{path} holds no manifest")
    if manifest.get("schema") != SCHEMA and _alias(manifest) is None:
        raise DatasetError("dataset.schema", f"unsupported schema {manifest.get('schema')!r}")
    if digest_of(manifest) != manifest.get("digest"):
        raise DatasetError("dataset.digest", "the manifest was edited or corrupted")
    if verify_shards:
        for split in manifest["splits"].values():
            for shard in split["shards"]:
                for entry, name in ((shard, shard["file"]), (shard["sidecar"], shard["sidecar"]["file"])):
                    actual = sha256_file(set_dir / name)
                    if actual != {"sha256": entry["sha256"], "bytes": entry["bytes"]}:
                        raise DatasetError("dataset.shard", f"{name} differs from the manifest")
    return manifest


def load_shard(set_dir: str | Path, shard: Mapping) -> tuple[dict[str, torch.Tensor], list[dict]]:
    from safetensors.torch import load_file

    set_dir = Path(set_dir)
    tensors = load_file(str(set_dir / shard["file"]))
    meta = json.loads((set_dir / shard["sidecar"]["file"]).read_text(encoding="utf-8"))
    return tensors, meta


def examples_of(set_dir: str | Path, manifest: Mapping, split: str) -> Iterable[Example]:
    """Every example of a split in canonical order; shards are read one at a time."""
    if split not in manifest["splits"]:
        raise DatasetError("dataset.split", f"no split {split!r}; have {sorted(manifest['splits'])}")
    for shard in manifest["splits"][split]["shards"]:
        tensors, meta = load_shard(set_dir, shard)
        for r in range(shard["examples"]):
            n = int(tensors["lengths"][r])
            yield Example(tuple(tensors["input_ids"][r, :n].tolist()), tuple(tensors["target_mask"][r, :n].tolist()),
                          dict(meta[r]))


def metas_of(set_dir: str | Path, manifest: Mapping, split: str) -> list[dict]:
    """Every example's meta record of a split in canonical order, read from the sidecars alone."""
    if split not in manifest["splits"]:
        raise DatasetError("dataset.split", f"no split {split!r}; have {sorted(manifest['splits'])}")
    return [dict(meta) for shard in manifest["splits"][split]["shards"]
            for meta in json.loads((Path(set_dir) / shard["sidecar"]["file"]).read_text(encoding="utf-8"))]


def draw(metas: Sequence[Mapping], n: int, *, by: str | None = None, seed: int = 0) -> tuple[list[int], dict]:
    """Which `n` of a split's examples (their metas in canonical order) a measurement takes, as positions in that
    order, and the record of how they were drawn.

    Without `by`, the first `n`: {"kind": "first"}. A split compiled in the order of its ids is then whatever sorts
    first: MATH's test split by id is algebra for its first 1,187 problems. With `by` (a meta key, MATH's `subject`)
    the draw is stratified: each value of the key gets its share of `n` in proportion to its examples (whole numbers
    by the largest remainder, a tie to the value met first), and takes its examples with the smallest SHA-256 of
    `seed` and id. The record is {"kind": "stratified", "by", "seed", "strata": examples taken per value}. Both are
    pure functions of the metas, `n`, `by` and `seed`: the same on any machine and in any release of Python."""
    if not by:
        return list(range(min(max(n, 0), len(metas)))), {"kind": "first"}
    if type(seed) is not int:
        raise ValueError(f"a draw's seed is an integer, got {seed!r}")
    strata: dict[Any, list[int]] = {}
    for position, meta in enumerate(metas):
        if by not in meta:
            raise DatasetError("draw.by", f"{meta.get('id', f'example {position}')} has no {by!r} to be drawn by")
        strata.setdefault(meta[by], []).append(position)
    if len({str(v) for v in strata}) < len(strata):  # the record names a stratum by its text
        raise DatasetError("draw.by", f"{by!r} has values that read alike as text: {sorted(map(repr, strata))}")
    total, n = len(metas), min(max(n, 0), len(metas))
    shares = {value: n * len(members) // total for value, members in strata.items()} if total else {}
    left = n - sum(shares.values())
    order = sorted(strata, key=lambda v: -(n * len(strata[v]) % total))  # stable: a tie keeps the first value met
    for value in order[:left]:
        shares[value] += 1

    def rank(position: int) -> str:
        return hashlib.sha256(f"{seed}\0{metas[position]['id']}".encode()).hexdigest()

    taken = sorted(p for value, members in strata.items() for p in sorted(members, key=rank)[:shares[value]])
    return taken, {"kind": "stratified", "by": by, "seed": seed, "strata": {str(v): shares[v] for v in strata}}


def codec_matches(manifest: Mapping, model_manifest: Mapping | None) -> None:
    """Refuse a set whose codec is not the one the artifact records (a model trains with its own tokenizer)."""
    if model_manifest is None:
        return
    for key in ("tokenizer_sha256", "chat_codec_sha256"):
        recorded = model_manifest.get(key)
        if recorded is not None and recorded != manifest["codec"][key]:
            raise DatasetError("codec.mismatch", f"the artifact records {key} {recorded[:12]}…, the compiled set "
                                                 f"{manifest['codec'][key][:12]}…")


def plain(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [plain(v) for v in obj]
    return obj
