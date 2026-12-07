"""Content hashes: SHA-256 over text, canonical JSON and files, built on kilearn's own.

Canonical JSON is kilearn's (`kilearn.manifest.canonical_json`: sorted keys, compact separators, UTF-8, no NaN or
Infinity), so a digest computed here of a kilearn document equals kilearn's own. `kilearn.manifest` is imported when a digest
is first computed, not with this module: it imports torch, and importing kilearn_run.recipe or reading a run folder needs none.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

__all__ = ["sha256_file", "sha256_json", "sha256_text"]


def sha256_text(text: str) -> str:
    from kilearn.manifest import sha256_bytes

    return sha256_bytes(text.encode("utf-8"))


def sha256_json(obj: Any) -> str:
    from kilearn.manifest import canonical_json, sha256_bytes

    return sha256_bytes(canonical_json(obj))


def sha256_file(path: str | Path) -> dict[str, int | str]:
    """The SHA-256 and byte count of a file, streamed, so a 55 GB shard need not fit in memory."""
    h, size = hashlib.sha256(), 0
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
            size += len(chunk)
    return {"sha256": h.hexdigest(), "bytes": size}
