"""Whole-file writes: a file is written under a temporary name beside it (`<name>.tmp`) and renamed over its target,
so a reader sees the old file or the new one, never part of one. Each caller keeps its own JSON format (`indent`,
`sort_keys`, `default`, a closing newline or none), so the bytes a file holds are the caller's."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

__all__ = ["write_json", "write_text"]


def write_text(path: str | Path, text: str) -> Path:
    """`text` as `path`'s whole content (UTF-8), through `<name>.tmp`."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
    return path


def write_json(path: str | Path, obj: Any, *, indent: int | None = None, sort_keys: bool = False,
               default: Callable[[Any], Any] | None = None, newline: bool = True) -> Path:
    """`obj` as JSON (`json.dumps` with these arguments, then a newline unless `newline` is False), written whole."""
    return write_text(path, json.dumps(obj, indent=indent, sort_keys=sort_keys, default=default)
                      + ("\n" if newline else ""))
