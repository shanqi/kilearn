"""The reference: one group, plain Python, standard library only. What every other implementation is checked
against: the batched codec (`kilearn.w2.codec`), and later a decoder on a serving machine.

Part of `kilearn.w2`, which exports its names; this module exports none of its own."""

from __future__ import annotations

import math
from bisect import bisect_right
from struct import pack, unpack
from typing import Sequence

from kilearn.w2.grid import FP16_MAX, GROUP

__all__: list[str] = []


def pack_group(weights: Sequence[float], live: int = GROUP) -> bytes:
    """Two little-endian code words and an FP16 scale: ten bytes, lane j in bits 2(j mod 16) of word j // 16.

    The scale is the best of the least-squares candidates: with the k largest magnitudes on ±3 and the rest on ±1 the
    fitted scale is (A + 2·P_k) / (live + 8k), for k = 0 … live. Each candidate is rounded to FP16, the codes are
    reassigned against the rounded value (thresholds −2s, 0, +2s; a tie goes to the upper level) and the smallest
    squared error wins, the first on a tie. An all-zero group is scale 0 and code 2 in every lane.

    `live` is the padding rule (see `padded_width`): only the first `live` lanes are weights. The rest are the zero
    extension of a row whose width is not a multiple of 32; they are left out of the fit and carry code 2.
    """
    if len(weights) != GROUP or not all(math.isfinite(w) for w in weights):
        raise ValueError("expected 32 finite weights")
    if type(live) is not int or not 1 <= live <= GROUP or any(w != 0 for w in weights[live:]):
        raise ValueError("live must be 1..32, and the lanes after it the zero extension")
    magnitudes = sorted(map(abs, weights[:live]), reverse=True)
    total = sum(magnitudes)
    prefix = 0.0
    best_error = float("inf")
    for k in range(live + 1):
        real_scale = (total + 2 * prefix) / (live + 8 * k)
        scale = unpack("<e", pack("<e", min(real_scale, FP16_MAX)))[0]
        bounds = (-2 * scale, 0.0, 2 * scale)
        codes = [bisect_right(bounds, w) if scale and i < live else 2 for i, w in enumerate(weights)]
        error = sum((w - scale * (2 * u - 3)) ** 2 for w, u in zip(weights[:live], codes))
        if error < best_error:
            best_error, best_codes, best_scale = error, codes, scale
        if k < live:
            prefix += magnitudes[k]
    words = [sum(best_codes[start + i] << (2 * i) for i in range(16)) for start in (0, 16)]
    return pack("<IIe", words[0], words[1], best_scale)


def unpack_group(payload: bytes) -> list[float]:
    """Decode the ten bytes of one group: 32 values, each scale × (2·code − 3)."""
    if len(payload) != 10:
        raise ValueError("expected two uint32 words and one float16 scalar")
    word0, word1, scale = unpack("<IIe", payload)
    if not math.isfinite(scale) or scale < 0:
        raise ValueError("expected a finite, nonnegative scale")
    words = (word0, word1)
    codes = [(words[i // 16] >> (2 * (i % 16))) & 3 for i in range(GROUP)]
    return [scale * (2 * code - 3) for code in codes]


def fwht_block(values: Sequence[float]) -> list[float]:
    """The normalized Hadamard transform of one power-of-two block, natural (Sylvester) order. Its own inverse."""
    result = list(values)
    n = len(result)
    if n == 0 or n & (n - 1):
        raise ValueError("expected a nonempty power-of-two block")
    stride = 1
    while stride < n:
        for start in range(0, n, 2 * stride):
            for offset in range(stride):
                i = start + offset
                a, b = result[i], result[i + stride]
                result[i], result[i + stride] = a + b, a - b
        stride *= 2
    return [value / n ** 0.5 for value in result]


def _hard_signs(values: Sequence[float], signs: Sequence[int]) -> None:
    if len(values) != len(signs) or any(s not in (-1, 1) for s in signs):
        raise ValueError("expected one hard sign per input coordinate")


def transform(values: Sequence[float], signs: Sequence[int]) -> list[float]:
    """x → (x·D)·H: the signs first, then the mixing. A sign applied after the last mixing stage would only flip
    output coordinates, which a symmetric grid cancels against the matching activation sign: it would do nothing."""
    _hard_signs(values, signs)
    return fwht_block([v * s for v, s in zip(values, signs)])


def inverse_transform(values: Sequence[float], signs: Sequence[int]) -> list[float]:
    """y → (y·H)·D: the mixing first, then the signs."""
    _hard_signs(values, signs)
    return [v * s for v, s in zip(fwht_block(values), signs)]
