"""GPTQ onto a given affine grid (Frantar et al., 2022), with what it needs around it: the codes packed into 32-bit
words and back, and how much of an update a set of codes keeps.

An affine grid holds, per group of `group` weights along the input, a scale s and a minimum m: code q in
0 … 2^bits − 1 decodes to s·q + m (the format of `kilearn.w2.vq.Affine`). Here the grid is given and stays: only the
codes are chosen, so a file that holds them can stand in for a quantized model's codes and keep its scales and
minimums.

  factors(h)              the column order and the upper Cholesky factor U of the inverse of H = XᵀX / rows (the
                          layer's input statistics), damped: `damp` times the mean of H's diagonal added to the
                          diagonal, the columns ordered by the damped diagonal, largest first ("act order")
  quantize(w, ...)        the codes of `w` on the grid: `block` columns at a time in that order, each column rounded
                          to its nearest code (ties to even, clamped to the grid), its error over U's diagonal carried
                          into the block's later columns along U's row, and the block's errors into every later column
                          through U; in full float32
  dequantize(codes, ...)  codes·scale + minimum per group, in float32
  nearest(w, ...)         each value's nearest code (ties to even, clamped to the grid), the codes of a weight that
                          lies on the grid up to its storage's rounding
  pack(codes, bits)       each row's codes as one little-endian bit stream in uint32 words, code i at bits
                          [bits·i, bits·(i+1)) (the layout MLX stores 2- to 8-bit affine weights in); `unpack` reads
                          a row back
  kept(fused, target, update, h)
                          how far a fused weight is from its target, and how much of the update it lost along the
                          update's own direction, both on the inputs H describes

Folding an update (a low-rank adapter's change, `kilearn.peft.deltas`) into a quantized model is a choice of the weight
to give `quantize`. The model's own decoded weight plus the update already lies on the grid but for the update, so an
update under half a step rounds back to it wherever the error feedback does not carry it across a boundary: much of a
small update is lost. The higher-precision weight the grid was fitted to plus the update sits anywhere inside its
step, so its own place acts as dither and the update crosses boundaries in proportion to its size: kept on average.
`kept` tells the two apart.
"""

from __future__ import annotations

import contextlib
import math

import torch

__all__ = ["BLOCK", "DAMP", "dequantize", "factors", "kept", "nearest", "pack", "quantize", "unpack"]

DAMP = 0.01
BLOCK = 128


def factors(h: torch.Tensor, damp: float = DAMP) -> tuple[torch.Tensor, torch.Tensor]:
    """(order, U) for the input whose statistics are `h` (cols x cols): the column order and the upper Cholesky factor
    of the damped, reordered H's inverse, in float32 on h's device."""
    h = h.to(torch.float32)
    cols = h.shape[0]
    damped = h + damp * torch.diagonal(h).mean() * torch.eye(cols, dtype=h.dtype, device=h.device)
    order = torch.argsort(-torch.diagonal(damped), stable=True)
    damped = damped[order][:, order]
    inverse = torch.cholesky_inverse(torch.linalg.cholesky(damped))
    return order, torch.linalg.cholesky(inverse, upper=True)


@contextlib.contextmanager
def _full_float32():
    """Matrix products in full float32 for the duration (no TF32)."""
    before = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(before)


def quantize(w: torch.Tensor, scales: torch.Tensor, mins: torch.Tensor, order: torch.Tensor, u: torch.Tensor, *,
             group: int, bits: int, block: int = BLOCK) -> torch.Tensor:
    """The codes (float32 whole numbers in [0, 2**bits - 1], w's shape) GPTQ gives `w` ([..., rows, cols]) on the grid
    of `scales` and `mins` ([..., rows, cols/group]), with `order` ([..., cols]) and `u` ([..., cols, cols]) from
    `factors`. A leading dimension is weights quantized at once, each with its own factors; rows are independent, so
    weights that read one input may also be stacked along rows."""
    if w.dim() == 2:
        return quantize(w[None], scales[None], mins[None], order[None], u[None], group=group, bits=bits,
                        block=block)[0]
    n, rows, cols = w.shape
    if cols % block or cols % group or scales.shape != (n, rows, cols // group) or mins.shape != scales.shape \
            or order.shape != (n, cols) or u.shape != (n, cols, cols):
        raise ValueError(f"{n} weights {rows}x{cols} with {tuple(scales.shape)} scales, {tuple(order.shape)} orders "
                         f"and {tuple(u.shape)} factors do not fit blocks of {block} and groups of {group}")
    top = float(2 ** bits - 1)
    at = order[:, None, :].expand(n, rows, cols)
    grp = (order // group)[:, None, :].expand(n, rows, cols)
    with _full_float32():
        rest = torch.gather(w.to(torch.float32), 2, at)
        s_all = torch.gather(scales.to(torch.float32), 2, grp)
        b_all = torch.gather(mins.to(torch.float32), 2, grp)
        u = u.to(torch.float32)
        codes = torch.empty_like(rest)
        for i in range(0, cols, block):
            j = i + block
            v = rest[..., :block].clone()
            s, b, ub = s_all[..., i:j], b_all[..., i:j], u[:, i:j, i:j]
            err = torch.empty_like(v)
            for c in range(block):
                q = torch.clamp(torch.round((v[..., c] - b[..., c]) / s[..., c]), 0.0, top)
                e = (v[..., c] - (q * s[..., c] + b[..., c])) / ub[:, None, c, c]
                codes[..., i + c] = q
                err[..., c] = e
                if c + 1 < block:
                    v[..., c + 1:] -= e[..., None] * ub[:, None, c, c + 1:]
            rest = rest[..., block:] - torch.bmm(err, u[:, i:j, j:])
    return torch.empty_like(codes).scatter_(2, at, codes)


def dequantize(codes: torch.Tensor, scales: torch.Tensor, mins: torch.Tensor, *, group: int) -> torch.Tensor:
    """codes * scale + minimum per group of `group` inputs, in float32."""
    s = scales.to(torch.float32).repeat_interleave(group, dim=-1)
    b = mins.to(torch.float32).repeat_interleave(group, dim=-1)
    return codes.to(torch.float32) * s + b


def nearest(w: torch.Tensor, scales: torch.Tensor, mins: torch.Tensor, *, group: int, bits: int) -> torch.Tensor:
    """Each value's nearest code on the grid (ties to even, clamped), float32: the stored codes of a weight that lies on
    the grid up to its storage's rounding, as long as that rounding is under half a step."""
    s = scales.to(torch.float32).repeat_interleave(group, dim=-1)
    b = mins.to(torch.float32).repeat_interleave(group, dim=-1)
    return torch.clamp(torch.round((w.to(torch.float32) - b) / s), 0.0, float(2 ** bits - 1))


def _period(bits: int) -> tuple[int, int]:
    """(codes, words) of the bit stream's period: that many codes fill that many words exactly."""
    if not 1 <= bits <= 8:
        raise ValueError(f"codes of 1 to 8 bits, got {bits}")
    g = math.gcd(bits, 32)
    return 32 // g, bits // g


def pack(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """[..., cols] codes (whole numbers in [0, 2**bits - 1], any dtype) -> [..., cols*bits/32] uint32 words: each
    row's codes as one little-endian bit stream, code i at bits [bits*i, bits*(i+1)). cols must fill whole words."""
    per, words = _period(bits)
    cols = codes.shape[-1]
    whole = not codes.is_floating_point() or bool((codes == codes.round()).all())
    if not whole or cols % per or bool(((codes < 0) | (codes >= 2 ** bits)).any()):
        raise ValueError(f"expected whole codes 0..{2 ** bits - 1} in rows of a multiple of {per}")
    c = codes.to(torch.int64).unflatten(-1, (cols // per, per))
    out = torch.zeros((*c.shape[:-1], words), dtype=torch.int64, device=c.device)
    for v in range(per):
        word, offset = divmod(v * bits, 32)
        out[..., word] |= (c[..., v] << offset) & 0xFFFFFFFF
        if offset + bits > 32:
            out[..., word + 1] |= c[..., v] >> (32 - offset)
    return out.flatten(-2).to(torch.uint32)


def unpack(words: torch.Tensor, bits: int, cols: int) -> torch.Tensor:
    """[..., cols*bits/32] uint32 words -> [..., cols] codes, uint8 (pack read back)."""
    per, n = _period(bits)
    if words.dtype != torch.uint32 or cols % per or words.shape[-1] != cols // per * n:
        raise ValueError(f"expected {cols // per * n} uint32 words a row for {cols} codes of {bits} bits")
    w = words.to(torch.int64).unflatten(-1, (cols // per, n))
    out = torch.empty((*w.shape[:-1], per), dtype=torch.int64, device=w.device)
    mask = (1 << bits) - 1
    for v in range(per):
        word, offset = divmod(v * bits, 32)
        q = w[..., word] >> offset
        if offset + bits > 32:
            q = q | (w[..., word + 1] << (32 - offset))
        out[..., v] = q & mask
    return out.flatten(-2).to(torch.uint8)


def kept(fused: torch.Tensor, target: torch.Tensor, update: torch.Tensor, h: torch.Tensor) -> dict[str, float]:
    """How well `fused` ([rows, cols]) stands for `target` = a reference weight plus `update`, on the inputs whose
    statistics are `h`: err = |(F - T) X|² / |U X|² (its whole error, in units of the update's own size) and
    lost = -<F - T, U>_H / |U X|² (the share of the update missing along its direction: 0 all kept, 1 none). In full
    float32; |W X|² is tr(W H Wᵀ) times the rows of X."""
    h = h.to(torch.float32)
    e = fused.to(torch.float32) - target.to(torch.float32)
    d = update.to(torch.float32)
    with _full_float32():
        size = float(((d @ h) * d).sum())
        if not size > 0:
            raise ValueError("the update has no size on these inputs")
        return {"err": float(((e @ h) * e).sum()) / size, "lost": -float(((e @ h) * d).sum()) / size}
