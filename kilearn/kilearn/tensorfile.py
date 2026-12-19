"""safetensors files read without torch: a file's header, and the digest of its tensors.

kilearn.peft writes and loads adapters with torch; a process that only needs to tell two adapter files apart (a
sampling side that serves each round's adapter, say) reads their digests here, with the standard library alone.

  header   a safetensors file's header (each tensor's dtype, shape and offsets, and `__metadata__`) and where its data
           starts, without reading the data
  digest   the sha256 of a file's tensors in name order (names, dtypes, shapes, bytes), its metadata left out
"""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path
from typing import Any

__all__ = ["digest", "header"]


def header(path: str | Path) -> tuple[dict[str, Any], int]:
    """A safetensors file's header (its tensors' dtypes, shapes and offsets, and `__metadata__`) and where its data
    starts, without reading the data."""
    path = Path(path)
    with path.open("rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError(f"{path}: truncated header length")
        size = struct.unpack("<Q", raw)[0]
        text = f.read(size)
        if len(text) != size:
            raise ValueError(f"{path}: truncated header")
    return json.loads(text.decode("utf-8")), 8 + size


def digest(path: str | Path) -> str:
    """The sha256 of a safetensors file's tensors in name order: for each, its name, dtype and shape (compact JSON,
    length first) and then its bytes. The metadata is left out, so it changes when and only when a tensor does."""
    path = Path(path)
    head, start = header(path)
    h = hashlib.sha256()
    with path.open("rb") as f:
        for name in sorted(n for n in head if n != "__metadata__"):
            info = head[name]
            tag = json.dumps([name, str(info["dtype"]), [int(d) for d in info["shape"]]],
                             separators=(",", ":")).encode("utf-8")
            h.update(struct.pack("<I", len(tag)))
            h.update(tag)
            lo, hi = (int(x) for x in info["data_offsets"])
            f.seek(start + lo)
            left = hi - lo
            while left > 0:
                chunk = f.read(min(left, 1 << 20))
                if not chunk:
                    raise ValueError(f"{path}: {name!r} is truncated")
                h.update(chunk)
                left -= len(chunk)
    return h.hexdigest()
