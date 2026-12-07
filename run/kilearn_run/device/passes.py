"""How a step's forward passes are shared out between devices that run at once. The data layer packs a step for
this rule and a replicated backend runs it, so both read it from here."""

from __future__ import annotations

from typing import Sequence

__all__ = ["spread"]


def spread(sizes: Sequence[int], shares: int) -> list[list[int]]:
    """Forward passes of these sizes over `shares` devices that run at once: the largest first, each to the share
    with the least so far. Indices into `sizes`; a share with nothing to run is an empty list."""
    load, out = [0] * shares, [[] for _ in range(shares)]
    for i in sorted(range(len(sizes)), key=lambda i: (-sizes[i], i)):
        s = min(range(shares), key=lambda s: (load[s], s))
        out[s].append(i)
        load[s] += sizes[i]
    return out
