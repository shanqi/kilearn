"""Fetch a Hugging Face release at a pinned revision and prove what arrived.

The repository's file list and sizes come from the Hub API at the revision; every file is downloaded, its size
checked against the API's, its SHA-256 computed and written to `release-files.json` beside the files. A client that
returns without an error is not proof that every shard exists; the record is. Public models need no token.

The record's schema is `kiln.release-files/1`. `verify_release` re-hashes the files against any fetch record and does
not read the schema name, so a record a project wrote under its own name verifies the same.
"""

from __future__ import annotations

import json
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

from kilearn_run.files import write_json
from kilearn_run.hashing import sha256_file
from kilearn_run.run.folder import now_iso

__all__ = ["fetch_release", "verify_release"]


RECORD = "release-files.json"
SCHEMA = "kiln.release-files/1"


def fetch_release(repo: str, revision: str, out_dir: str | Path, *, include_prefixes: tuple[str, ...] = (),
                  exclude_suffixes: tuple[str, ...] = (".gitattributes",)) -> dict:
    out_dir = Path(out_dir)
    api = HfApi()
    info = api.model_info(repo, revision=revision, files_metadata=True)
    if info.sha != revision:
        raise ValueError(f"{repo}@{revision} resolves to commit {info.sha}; pin the commit, not a branch")
    wanted = [s for s in info.siblings
              if not any(s.rfilename.endswith(x) for x in exclude_suffixes)
              and (not include_prefixes or any(s.rfilename.startswith(p) for p in include_prefixes))]
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    for sibling in sorted(wanted, key=lambda s: s.rfilename):
        path = hf_hub_download(repo, sibling.rfilename, revision=revision, local_dir=str(out_dir))
        entry = sha256_file(path)
        expected = sibling.size
        if expected is not None and entry["bytes"] != expected:
            raise ValueError(f"{sibling.rfilename}: {entry['bytes']} bytes on disk, the Hub says {expected}")
        lfs = getattr(sibling, "lfs", None)
        if lfs and getattr(lfs, "sha256", None) and lfs.sha256 != entry["sha256"]:
            raise ValueError(f"{sibling.rfilename}: SHA-256 differs from the Hub's LFS record")
        files[sibling.rfilename] = {**entry, "hub_bytes": expected,
                                    "lfs_sha256": getattr(lfs, "sha256", None) if lfs else None}
    record = {"schema": SCHEMA, "repo": repo, "revision": revision, "files": files,
              "total_bytes": sum(f["bytes"] for f in files.values()), "fetched": now_iso()}
    write_json(out_dir / RECORD, record, indent=1, sort_keys=True, newline=False)
    return record


def verify_release(out_dir: str | Path) -> dict:
    """Re-hash every file against the record written at fetch time."""
    out_dir = Path(out_dir)
    record = json.loads((out_dir / RECORD).read_text(encoding="utf-8"))
    for name, entry in record["files"].items():
        actual = sha256_file(out_dir / name)
        if actual != {"sha256": entry["sha256"], "bytes": entry["bytes"]}:
            raise ValueError(f"{name} differs from the fetch record")
    return record
