"""The experts a mixture-of-experts server chose, as it sends them: vLLM's `routed_experts`, a base64 `.npy` array of
integers [positions, layers, k], one row per position it ran forward (asked for with `--enable-return-routed-experts`).

`decode` reads it into a NumPy array, `encode` writes one back in the smallest integer type that holds it (a call's
routing is the largest part of a stored episode), and `distinct` is the check that a capture was really written: every
(position, layer) row names k different, non-negative experts. An unwritten capture is all zeros, which a replay would
otherwise take for a routing. A training step turns these arrays into `kilearn.routing`'s tensors.
"""

from __future__ import annotations

import base64
import io
from typing import Any

import numpy as np

__all__ = ["decode", "distinct", "encode"]


def decode(raw: Any) -> np.ndarray | None:
    """A server's routing (base64 text, `.npy` bytes, a nested list or an array) as a [positions, layers, k] integer
    array; None for None. Anything else, or any other shape or type, is refused."""
    if raw is None:
        return None
    if isinstance(raw, str):
        raw = base64.b64decode(raw, validate=True)
    if isinstance(raw, (bytes, bytearray, memoryview)):
        arr = np.load(io.BytesIO(bytes(raw)), allow_pickle=False)
    elif isinstance(raw, (list, np.ndarray)):
        arr = np.asarray(raw)
    else:
        raise TypeError(f"routed experts as {type(raw).__name__} are not read")
    if arr.ndim != 3 or not np.issubdtype(arr.dtype, np.integer) or 0 in arr.shape:
        raise ValueError(f"routed experts are a non-empty [positions, layers, k] integer array, got shape "
                         f"{arr.shape} dtype {arr.dtype}")
    return np.ascontiguousarray(arr)


def encode(raw: Any) -> str:
    """Routing as base64 `.npy` in the smallest unsigned type that holds its experts (uint8 for up to 256)."""
    arr = decode(raw)
    if arr is None:
        raise ValueError("no routing to encode")
    if int(arr.min()) < 0:
        raise ValueError("routed experts are non-negative")
    top = int(arr.max())
    dtype = np.uint8 if top < 2**8 else np.uint16 if top < 2**16 else np.uint32
    out = io.BytesIO()
    np.save(out, arr.astype(dtype), allow_pickle=False)
    return base64.b64encode(out.getvalue()).decode("ascii")


def distinct(arr: Any) -> bool:
    """Whether every (position, layer) row names k different non-negative experts, as a written capture does. With
    k = 1 there is nothing to compare, and only the sign is checked."""
    try:
        arr = decode(arr)
    except (TypeError, ValueError):
        return False
    if arr is None or int(arr.min()) < 0:
        return False
    ordered = np.sort(arr, axis=-1)
    return bool((ordered[..., 1:] != ordered[..., :-1]).all())
