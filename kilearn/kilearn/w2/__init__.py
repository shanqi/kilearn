"""Two-bit weights: the codec, the input basis and the hard forward (the precision spec, "Two-bit weights").

A weight matrix W[out, in] is cut along its input dimension into row-local groups of 32. A group stores 32 two-bit
codes u and one nonnegative FP16 scale s, and decodes to s·(2u − 3): one of s × {−3, −1, +1, +3}. Ten bytes a group,
2.5 bits a weight.

The file has three parts. The reference is plain Python on one group, standard library only: what every other
implementation — the batched one below, and later a decoder on a serving machine — is checked against. The batched
codec does the same on tensors. The training part is the hard forward: the fp32 master is put on the grid in every
forward, with one trainable scale per group, and what it computes is exactly what the codec exports.
"""

from __future__ import annotations

import hashlib
import math
import zlib
from bisect import bisect_right
from dataclasses import dataclass, field
from struct import pack, unpack
from typing import Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import nn

__all__ = ["ANGLES", "DENSE_BLOCK", "Grid", "GridEmbedding", "OFFSETS", "Scheme", "SharedAngles", "TiedEmbedding", "V4",
           "W2Linear", "angle_names", "angle_shape", "butterfly", "check_shared_signs", "decode", "dense_weight",
           "export", "fix_rotation", "fix_signs", "hold_rotation", "install", "latent_names", "levels", "linears",
           "offset_names", "offset_value", "offsets_in_use", "quantize", "rebuild", "rotation_moved", "round_to_fp16",
           "scale_names", "seeded_signs", "sign_latent_names", "signed_fwht", "signs_flipped", "table_latent_names",
           "table_scale_names", "tables", "to_bytes", "to_plain", "train_rotation", "train_signs"]


GROUP = 32  # weights per scale, along the input dimension; also the width of the Hadamard block
FP16_MAX = 65504.0  # the largest finite FP16
FP16_TINY = 2.0 ** -24  # the smallest positive FP16: an active group's scale never rounds to zero


@dataclass(frozen=True)
class Grid:
    """The levels a group's weights are held to, in units of the group's scale: ±inner and ±outer. Two grids fit a
    two-bit code. On the four-level grid codes 0..3 are −3, −1, +1, +3, the thresholds −2s, 0, +2s. On the ternary
    grid codes 0..2 are −1, 0, +1, the thresholds ∓s/2. The sixteen-level grid is the four-level one continued:
    codes 0..15 are the odd integers −15 … +15, the thresholds the even multiples of s between them, four bits a
    weight; it is the vocabulary tables'. A tie goes to the upper level on all three."""

    name: str
    group: int  # weights per scale, along the input dimension
    inner: int  # the smaller magnitude: 1, or 0 for a grid with a zero level
    outer: int  # the largest magnitude, and the clipping boundary of the surrogate gradient

    @property
    def codes(self) -> int:
        """How many codes the grid uses: the odd integers up to ±outer, or −1, 0, +1."""
        return self.outer + 1 if self.inner else 3

    @property
    def bits(self) -> int:
        return 2 if self.codes <= 4 else 4


W2 = Grid("w2", 32, 1, 3)
T128 = Grid("t128", 128, 0, 1)
W4 = Grid("w4", 32, 1, 15)
GRIDS = {grid.name: grid for grid in (W2, T128, W4)}


@dataclass(frozen=True)
class Scheme:
    """What a precision contract says about its two-bit linears: the grid, the input basis, and whose signs.

    `transform` is "identity" or "signed-fwht<B>": signs, then a normalized Hadamard block of width B (a power of
    two) along the input. With `shared_signs` every linear of one input width uses one sign vector, so that the
    rotation is one change of basis of an activation however many projections read it; without, each linear has
    its own, drawn from the seed and its name.

    `dense_block` is how a trained rotation is computed, not what: up to that block width as one matrix product,
    wider blocks stage by stage. None leaves it to `DENSE_BLOCK`, read when the rotation is taken. The two ways sum
    a block's terms in another order and agree to fp32 rounding, so the field is no part of the scheme's identity:
    it is left out of equality and the hash, and a model whose linears set it is still its contract's."""

    grid: str = "w2"
    transform: str = "identity"
    shared_signs: bool = False
    offset_bits: int = 0  # the width of each group's offset, its "minimum": 0 is none (`OFFSETS`)
    dense_block: int | None = field(default=None, compare=False)  # see `products_to`; None = `DENSE_BLOCK`

    def __post_init__(self):
        if self.grid not in GRIDS:
            raise ValueError(f"unknown grid {self.grid!r}; known: {sorted(GRIDS)}")
        if self.offset_bits not in OFFSETS:
            raise ValueError(f"a group's offset is {sorted(OFFSETS)} bits wide, got {self.offset_bits!r}")
        if self.offset_bits and (self.grid != "w2" or self.transform == "identity"):
            # The ternary grid has its zero already. And without a transform the zero extension of a padded row
            # must decode to zero, which a group with an offset does not.
            raise ValueError("a group's offset belongs to the four-level grid in a rotated basis")
        block = self.block
        if block is not None and (block < 2 or block & (block - 1)):
            raise ValueError("a Hadamard block width is a power of two")
        if self.shared_signs and block is None:
            raise ValueError("shared signs belong to a transform; identity has none")
        if self.dense_block is not None and (type(self.dense_block) is not int or self.dense_block < 0):
            raise ValueError(f"a dense block is a width of 0 or more, or None for DENSE_BLOCK; got {self.dense_block!r}")

    @property
    def products_to(self) -> int:
        """The widest block whose trained rotation is one matrix product: `dense_block`, or `DENSE_BLOCK` now."""
        return DENSE_BLOCK if self.dense_block is None else self.dense_block

    @property
    def block(self) -> int | None:
        """The Hadamard block width, or None without a transform."""
        if self.transform == "identity":
            return None
        if not self.transform.startswith("signed-fwht") or not self.transform[11:].isdigit():
            raise ValueError(f"unknown transform {self.transform!r}: identity, or signed-fwht<B>")
        return int(self.transform[11:])

    def layout(self, in_features: int) -> tuple[int, int | None]:
        """The stored width of an input of `in_features`, and the Hadamard block it is rotated in.

        The width is a multiple of the scale group and of the block (`padded_width`). An input narrower than the
        block is not stretched to it: it is rotated as one block of its own padded width, the next power of two
        the group divides. So `signed-fwht4096` means blocks of 4096 wherever the input has them."""
        group = GRIDS[self.grid].group
        if self.block is None:
            return padded_width(in_features, group), None
        if padded_width(in_features, group) >= self.block:
            return padded_width(in_features, math.lcm(group, self.block)), self.block
        narrow = 1 << (padded_width(in_features, group) - 1).bit_length()
        return narrow, narrow


# A group's offset by its width in bits: the fraction bits f of its steps, and the smallest and largest step count
# k. The group decodes to s × (level + k / 2^f): the four levels moved by a multiple of 2^-f of the group's scale.
# One bit is whole scales, k = 0 or 1: today's grid, or s × (−2, 0, +2, +4), the grid with a zero. Four bits are
# quarter scales, k = −8 … 7, and eight are 32nds, k = −128 … 127. They are nested: every 1-bit grid is a 4-bit
# grid and every 4-bit grid an 8-bit one.
OFFSETS = {0: None, 1: (0, 0, 1), 4: (2, -8, 7), 8: (5, -128, 127)}

IDENTITY, H32 = Scheme(), Scheme(transform="signed-fwht32")
V4 = Scheme(grid="w4")  # the vocabulary tables: sixteen levels, one scale per 32 along a row, no transform


# --- the reference: one group, plain Python --------------------------------------------------------------------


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


# --- the batched codec -----------------------------------------------------------------------------------------


def padded_width(in_features: int, multiple: int = GROUP) -> int:
    """The padding rule: an input width that is not a multiple of the scale group — and of the Hadamard block, where
    there is one — is zero-extended to the next one.

    The weight row and the activation are both extended with zeros, before any transform, so the product is
    unchanged. Without a transform the extension lanes stay zero: they are left out of the scale fit (`live`), carry
    the grid's zero-scale code and meet a zero activation. Under a transform they are mixed into the block like any
    other lane, are stored like any other lane and take part in the product. Storage is counted on the padded
    width: on the four-level grid, out × padded/16 code words and out × padded/32 scales.
    """
    if type(in_features) is not int or in_features < 1:
        raise ValueError("an input width is a positive integer")
    return -(-in_features // multiple) * multiple


def zero_extend(x: torch.Tensor, multiple: int = GROUP) -> torch.Tensor:
    """`x` with its last dimension zero-extended to the padded width."""
    return F.pad(x, (0, padded_width(x.shape[-1], multiple) - x.shape[-1]))


def _fwht(x: torch.Tensor, block: int = GROUP, *, owned: bool = False) -> torch.Tensor:
    """`fwht_block` on every block of `block` along the last dimension, in the same order of additions. Outside
    autograd: the stages overwrite one buffer (`x` itself when the caller says it owns it)."""
    if x.shape[-1] % block:
        raise ValueError(f"the transform needs a width that is a multiple of {block}: zero-extend first")
    y = (x if owned else x.clone()).contiguous()
    stride = 1
    while stride < block:
        pairs = y.view(*y.shape[:-1], -1, 2, stride)
        a, b = pairs[..., 0, :], pairs[..., 1, :]
        difference = a - b
        a.add_(b)
        b.copy_(difference)
        stride *= 2
    return y.div_(block ** 0.5)


def _signs_for(x: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    if signs.shape != x.shape[-1:] or signs.is_floating_point() or bool((signs.abs() != 1).any()):
        raise ValueError("expected one hard sign, +1 or -1, per input coordinate")
    return signs.to(x.dtype)


class _Rotate(torch.autograd.Function):
    """x → (x·D)·H, and y → (y·H)·D with `inverse`. Linear, and each is the other's transpose, so the backward of
    one is the other applied to the gradient: nothing of the forward is kept. Written as stages in the graph, a
    block of 4096 would hold twelve copies of every activation it rotates until the backward pass."""

    @staticmethod
    def forward(ctx, x, signs, block, inverse):
        ctx.signs, ctx.block, ctx.inverse = signs, block, inverse
        return _fwht(x, block) * signs if inverse else _fwht(x * signs, block, owned=True)

    @staticmethod
    def backward(ctx, gradient):
        back = _fwht(gradient * ctx.signs, ctx.block, owned=True) if ctx.inverse else _fwht(gradient, ctx.block) * ctx.signs
        return back, None, None, None


def signed_fwht(x: torch.Tensor, signs: torch.Tensor, block: int = GROUP) -> torch.Tensor:
    """`transform` along the last dimension, block by block: activations and weight rows take the same one, so
    X·Wᵀ = (X·R)·(W·R)ᵀ with R = D·blockdiag(H, …)."""
    return _Rotate.apply(x, _signs_for(x, signs), block, False)


def signed_fwht_inverse(y: torch.Tensor, signs: torch.Tensor, block: int = GROUP) -> torch.Tensor:
    """`inverse_transform` along the last dimension. Also what takes a table whose rows were stored rotated — a
    token embedding kept in the rotated basis — back to the rows a lookup should return."""
    return _Rotate.apply(y, _signs_for(y, signs), block, True)


def _reflect(t: torch.Tensor, flips: torch.Tensor, block: int) -> torch.Tensor:
    """t·H·F·H along the last dimension, block by block, F the diagonal of `flips` (+1 or −1 per coordinate): what
    a tensor held in the basis of signs D becomes in the basis of the signs D·F, since (t·H·D)·(D·F)·H = t·H·F·H.
    Its own inverse and its own transpose. A block that holds no flip is returned as it is, to the bit, and so is
    `t` itself when no block holds one. Outside autograd."""
    held = (flips < 0).unflatten(0, (-1, block)).any(1)
    if not bool(held.any()):
        return t
    index = held.nonzero().flatten()
    blocks = t.unflatten(-1, (-1, block))
    part = _fwht(blocks[..., index, :].flatten(-2), block, owned=True)
    part = _fwht(part.mul_(flips.unflatten(0, (-1, block))[index].flatten()), block, owned=True)
    out = blocks.clone()
    out[..., index, :] = part.unflatten(-1, (-1, block))
    return out.flatten(-2)


class _Reflect(torch.autograd.Function):
    """`_reflect` in a graph: linear and its own transpose, so the backward is the same map on the gradient."""

    @staticmethod
    def forward(ctx, t, flips, block):
        ctx.flips, ctx.block = flips, block
        return _reflect(t, flips, block).clone()

    @staticmethod
    def backward(ctx, gradient):
        return _reflect(gradient, ctx.flips, ctx.block), None, None


SIGN_BOUND = 1.0  # a sign's latent starts here and is held inside it: see `_sign_gradient`
# A trained rotation's angles, by what training them means (`train_rotation`): the parameter's name says which.
ANGLES = {"basis": "w2_basis_angles", "layer": "w2_layer_angles"}
# The root module that holds a shared-sign scheme's trainable angles, one set per input width, by reading.
SHARED_ANGLES = {"basis": "w2_shared_basis_angles", "layer": "w2_shared_layer_angles"}


def _hard_flips(latent: torch.Tensor) -> torch.Tensor:
    """+1 or −1 per coordinate, fp32, no graph: the sign of each latent, zero taken as plus."""
    return torch.where(latent.detach() < 0, -1.0, 1.0)


def _sign_gradient(hard: torch.Tensor, master: torch.Tensor, to_hard: torch.Tensor, passes: torch.Tensor,
                   flips: torch.Tensor, block: int) -> torch.Tensor:
    """dL/df, one value per sign, of a two-bit linear in the basis of the signs D·F.

    With W the weight in the original basis, M = W·D·F·H the master in the current one and E = ŵ − M the
    quantization error, the linear computes y = ŵ·H·D·F·x = W·x + E·H·D·F·x: the signs enter through the error
    term alone, and without quantization they do not enter at all. (Autograd through a straight-through sign
    would not say so: relaxing F leaves W·F²·x, whose derivative 2·W·F·dF·x is not zero.) E depends on F twice.
    Through the activation it meets: dy = E·H·D·dF·x. And through M, by the weight's own surrogate: dŵ = dM
    where the surrogate passes (`passes`), so dE = 0 there and dE = −dM where it does not — the clipped weights
    and the structurally zero groups — with dM = (M·H)·F·dF·H. On weight-shaped tensors, with A = dL/dŵ
    (`to_hard`) and c the complement of `passes`:

        dL/df_i = f_i · Σ_rows [ (E·H) ∘ (A·H) − (M·H) ∘ ((A∘c)·H) ]_i

    Four transforms of the weight, no product with the activations. All arguments are [out, width] in the
    current basis but `flips`, [width]. A test holds this to autograd on y = W·x + E·H·D·F·x."""
    spectrum = _fwht(to_hard, block)
    gradient = (_fwht(hard - master, block, owned=True) * spectrum).sum(0)
    gradient -= (_fwht(master, block) * _fwht(to_hard * ~passes, block, owned=True)).sum(0)
    return gradient.mul_(flips)


def angle_shape(block: int) -> tuple[int, int]:
    """The shape of a block's butterfly angles: one row per stage of the transform, one angle per pair it mixes."""
    return block.bit_length() - 1, block // 2


def butterfly(angles: torch.Tensor, block: int) -> torch.Tensor:
    """[block, block], the rotation B a row vector is multiplied by on its right, in place of the Hadamard matrix.

    The Hadamard transform of a block is log2(block) stages, each mixing block/2 pairs (a, b) into (a + b, a − b).
    Here every pair is first turned by its own angle θ — (a, b) → (a·cos θ − b·sin θ, a·sin θ + b·cos θ) — so the
    two-by-two mix of a pair is the Hadamard's own, 45 degrees, turned by θ. Stage k pairs coordinate i with
    i + 2^k, and `angles[k]` holds its pairs in the order of their first coordinate. A product of rotations and
    reflections: orthogonal whatever the angles are. With every angle zero each turn is exact (a·1 − b·0) and the
    result is `_fwht` of the identity, the normalized Hadamard matrix, to the bit. Differentiable; in the dtype
    of `angles`."""
    if tuple(angles.shape) != angle_shape(block):
        raise ValueError(f"a block of {block} takes angles {list(angle_shape(block))}, got {list(angles.shape)}")
    y = torch.eye(block, dtype=angles.dtype, device=angles.device)
    stride = 1
    for theta in angles:
        pairs = y.unflatten(-1, (-1, 2, stride))
        a, b = pairs[..., 0, :], pairs[..., 1, :]
        c, s = theta.cos().unflatten(0, (-1, stride)), theta.sin().unflatten(0, (-1, stride))
        a, b = c * a - s * b, s * a + c * b
        y = torch.stack((a + b, a - b), dim=-2).flatten(-3)
        stride *= 2
    return y / block ** 0.5


_butterfly = butterfly  # the earlier, private name: kept for the code that calls it


class _Turn(torch.autograd.Function):
    """x → (x·D)·B, block by block: `_Rotate` with the rotation `matrix` in place of the Hadamard matrix, and with
    the matrix's gradient, Σ (x·D)ᵀ·g over every block of every row. The product is fp32. `hadamard` says every
    angle is zero: then the values and the input's gradient are `_Rotate`'s, to the bit, and the matrix still
    gets its gradient.

    Like `_Rotate` it keeps no activation. The matrix's gradient is taken from the rotated activation, since
    (x·D)ᵀ·g = B·outᵀ·g, and the product that follows keeps that one already: its backward pass leaves it in
    `box` for this one, which runs next. Alone (`box` None) it keeps its own output where the matrix needs a
    gradient. Under 16-bit compute the kept activation is the rounded one the product took."""

    @staticmethod
    def forward(ctx, x, signs, matrix, block, hadamard, box):
        if not hadamard:
            _full_fp32()
        ctx.signs, ctx.block, ctx.hadamard, ctx.box, ctx.dtype = signs, block, hadamard, box, x.dtype
        signed = x.float() * signs
        out = _fwht(signed, block, owned=True) if hadamard else _turned(signed, matrix, block)
        ctx.save_for_backward(matrix, *((out,) if box is None and ctx.needs_input_grad[2] else ()))
        return out

    @staticmethod
    @torch.no_grad()
    def backward(ctx, gradient):
        matrix, *own = ctx.saved_tensors
        rotated = own[0] if own else None if ctx.box is None else ctx.box.pop("rotated", None)
        flat = gradient.reshape(-1, ctx.block)
        to_x = to_matrix = None
        if ctx.needs_input_grad[0]:
            back = _fwht(gradient, ctx.block) if ctx.hadamard else (flat @ matrix.T).view_as(gradient)
            to_x = (back * ctx.signs).to(ctx.dtype)
        if ctx.needs_input_grad[2]:
            to_matrix = matrix @ (rotated.float().reshape(-1, ctx.block).T @ flat)
        return to_x, None, to_matrix, None, None, None


class _TurnStaged(torch.autograd.Function):
    """`_Turn` for a wide block: x → (x·D)·B(θ) stage by stage, the angles themselves an input with a gradient.
    The backward pass goes back through the stages from the rotated activation (`_staged_back`), which it takes
    from `box` or, alone, from its own kept output, as `_Turn` does: no activation is kept for the rotation.
    `hadamard` says every angle is zero: then the values and the input's gradient are `_Rotate`'s, to the bit,
    and the angles still get their gradient."""

    @staticmethod
    def forward(ctx, x, signs, angles, block, hadamard, box):
        ctx.signs, ctx.block, ctx.hadamard, ctx.box, ctx.dtype = signs, block, hadamard, box, x.dtype
        ctx.angles = angles.detach().clone()
        signed = x.float() * signs
        out = _fwht(signed, block, owned=True) if hadamard else _staged(signed, ctx.angles, block, owned=True)
        if box is None and ctx.needs_input_grad[2]:
            ctx.save_for_backward(out)
        return out

    @staticmethod
    @torch.no_grad()
    def backward(ctx, gradient):
        own, block, angles = ctx.saved_tensors, ctx.block, ctx.angles
        rotated = own[0] if own else None if ctx.box is None else ctx.box.pop("rotated", None)
        needs_x, needs_angles = ctx.needs_input_grad[0], ctx.needs_input_grad[2]
        to_x = to_angles = back = None
        if needs_angles:  # on copies: the kept activation is not this function's to overwrite
            to_angles, back = _staged_back(rotated.to(torch.float32, copy=True), gradient.clone(), angles, block)
        if needs_x:
            if ctx.hadamard:
                back = _fwht(gradient, block)
            elif back is None:
                back = _staged(gradient, angles, block, reverse=True)
            to_x = (back * ctx.signs).to(ctx.dtype)
        return to_x, None, to_angles, None, None, None


def _turned(t: torch.Tensor, turn: torch.Tensor, block: int) -> torch.Tensor:
    """t·T along the last dimension, block by block, T one [block, block] matrix for every block. In the dtype of
    its arguments under any compute contract: a rotation taken in bf16 would round what it turns."""
    with torch.autocast(t.device.type, enabled=False):
        return (t.reshape(-1, block) @ turn).view_as(t)


# Up to this width a trained block's rotation is one matrix product (`_Turn`, `_turned`); wider blocks go stage by
# stage (`_TurnStaged`). 1,024: on a 27B's linears (block 1,024, fp32 products on a GB200) a
# pass of forward and backward over 400 linears took about 28 s by stages and 15 s as products: ten stages of a dozen
# small operations each, in every linear, cost more than one product with a 4 MB matrix. The two sum a block's terms
# in another order, so they agree to fp32 rounding, not to the bit (tests/test_w2_rotation.py runs its claims both
# ways). The stages stay for wider blocks, and are what a test reaches by setting this lower. This is the default: a
# scheme's own `dense_block` sets the line for the linears made with it (`Scheme.products_to`).
DENSE_BLOCK = 1024


def _full_fp32() -> None:
    """Refuse a product of fp32 matrices where the backend may take it in less: TF32 keeps ten bits of mantissa,
    far more than any reordering of a sum, and a rotation taken so would round every activation it turns."""
    if torch.backends.cuda.matmul.allow_tf32 or torch.get_float32_matmul_precision() != "highest":
        raise ValueError("fp32 matrix products are allowed reduced precision here (TF32): a rotation taken as a "
                         "product would be rounded to it. Set torch.set_float32_matmul_precision('highest') and "
                         "torch.backends.cuda.matmul.allow_tf32 = False")


def _rebased(t: torch.Tensor, turn, block: int, *, back: bool = False) -> torch.Tensor:
    """t·T along the last dimension, block by block, or t·Tᵀ with `back`: T = B_sᵀ·B takes a tensor held in the
    basis of the stored rotation to the basis of the one in use. `turn` is T itself, for a block narrow enough
    for a matrix, or the pair (stored angles or None, angles in use) for a wide one, taken stage by stage."""
    if isinstance(turn, torch.Tensor):
        return _turned(t, turn.T if back else turn, block)
    stored, angles = turn
    if back:
        t = _staged(t, angles, block, reverse=True)
        return _fwht(t, block, owned=True) if stored is None else _staged(t, stored, block, owned=True)
    t = _fwht(t, block) if stored is None else _staged(t, stored, block, reverse=True)
    return _staged(t, angles, block, owned=True)


def _mix_stage(y: torch.Tensor, theta: torch.Tensor, block: int, stride: int) -> None:
    """One stage of the butterfly on `y`, in place: the pairs `stride` apart, each turned by its angle and mixed.
    The turn and the Hadamard mix are one two-by-two mix: with p = cos θ + sin θ and m = cos θ − sin θ,
    (a, b) → (p·a + m·b, m·a − p·b). It is symmetric and its own inverse up to a factor 2. With θ = 0 it is
    (a + b, a − b), exactly: `_fwht`'s stage."""
    pairs = y.view(*y.shape[:-1], -1, block // (2 * stride), 2, stride)
    a, b = pairs[..., 0, :], pairs[..., 1, :]
    theta = theta.view(-1, stride)
    cos, sin = theta.cos(), theta.sin()
    p, m = cos + sin, cos - sin
    mixed = (a * p).addcmul_(b, m)
    b.mul_(-p).addcmul_(a, m)
    a.copy_(mixed)


@torch.no_grad()
def _staged(t: torch.Tensor, angles: torch.Tensor, block: int, *, reverse: bool = False,
            owned: bool = False) -> torch.Tensor:
    """t·B(θ) along the last dimension, block by block, or t·B(θ)ᵀ with `reverse`: what the product with
    `_butterfly`'s matrix is, taken stage by stage, so that a block of 1,024 never needs its million-entry
    matrix. Every stage is symmetric, so the transpose is the same stages in the other order. Outside autograd;
    the stages overwrite one buffer (`t` itself when the caller says it owns it)."""
    if tuple(angles.shape) != angle_shape(block) or t.shape[-1] % block:
        raise ValueError(f"a block of {block} takes angles {list(angle_shape(block))} and a width that is a multiple of it")
    y = (t if owned else t.clone()).contiguous()
    stages = range(len(angles))
    for k in (reversed(stages) if reverse else stages):
        _mix_stage(y, angles[k], block, 1 << k)
    scale = block ** 0.5  # divided, as `_fwht` divides: with every angle zero the two agree to the bit
    return y.div_(scale)


@torch.no_grad()
def _staged_back(value: torch.Tensor, gradient: torch.Tensor, angles: torch.Tensor,
                 block: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The backward pass of `value = t·B(θ)`: dL/dθ, summed over every block of every row, and dL/dt, from the
    output and its gradient alone. Nothing of the forward is kept: going back through the stages, the output of
    a stage gives its input by the same mix, and the angle of a pair's mix has the gradient
    Σ (g_a·v_b − g_b·v_a) on that stage's output v and its gradient g. Both arguments are overwritten."""
    root, last = block ** 0.5, len(angles) - 1
    v, g = value.contiguous().mul_(root), gradient.contiguous().div_(root)
    to_angles = torch.empty_like(angles)
    for k in range(last, -1, -1):
        stride = 1 << k
        shape = (*v.shape[:-1], -1, block // (2 * stride), 2, stride)
        vp, gp = v.view(shape), g.view(shape)
        cross = (gp[..., 0, :] * vp[..., 1, :]).addcmul_(gp[..., 1, :], vp[..., 0, :], value=-1.0)
        # `v` is this stage's output times 2 for every stage already undone: the halving is taken here, not on `v`
        to_angles[k] = cross.reshape(-1, block // (2 * stride), stride).sum(0).flatten() * 0.5 ** (last - k)
        _mix_stage(v, angles[k], block, stride)
        _mix_stage(g, angles[k], block, stride)
    return to_angles, g


def seeded_signs(width: int, seed: int) -> torch.Tensor:
    """One fixed sign per input coordinate, int8, from `seed` alone. The bits are stored with the weights they
    rotated: a random-number library that changes cannot change a deployed transform."""
    g = torch.Generator().manual_seed(seed)
    return (1 - 2 * torch.randint(0, 2, (width,), generator=g)).to(torch.int8)


def pack_signs(signs: torch.Tensor) -> bytes:
    """Sign bits, low bit first within a byte; 0 is plus and 1 is minus."""
    if signs.ndim != 1 or signs.shape[0] % 8 or signs.is_floating_point() or bool((signs.abs() != 1).any()):
        raise ValueError("expected hard signs over a width that is a multiple of 8")
    bits = (signs.to(torch.int64) < 0).to(torch.int64).unflatten(0, (-1, 8))
    return bytes((bits << torch.arange(8)).sum(1).tolist())


def unpack_signs(payload: bytes, width: int) -> torch.Tensor:
    if len(payload) * 8 != width:
        raise ValueError(f"expected {width // 8} bytes of sign bits for a width of {width}, got {len(payload)}")
    octets = torch.tensor(list(payload), dtype=torch.int64)
    return (1 - 2 * ((octets[:, None] >> torch.arange(8)) & 1)).flatten().to(torch.int8)


def _ids(w: torch.Tensor, s: torch.Tensor, grid: Grid = W2) -> torch.Tensor:
    """The code of each weight against the grid's thresholds; a tie goes to the upper level. Scale 0 is the code
    whose value is zero on the ternary grid, and the first positive level's on the others (2, or 8 of sixteen)."""
    if grid.outer > 3:  # levels s·(2u − outer): w/(2s) is exact enough that its floor is the comparison's answer
        half = (grid.outer + 1) // 2
        ids = (torch.floor(w / (2.0 * torch.where(s > 0, s, 1.0))) + half).clamp(0, grid.outer).to(torch.int64)
        return torch.where(s > 0, ids, half)
    if grid.inner:
        ids = (w >= -2.0 * s).to(torch.int64) + (w >= 0.0).to(torch.int64) + (w >= 2.0 * s).to(torch.int64)
        return torch.where(s > 0, ids, 2)
    return torch.where(s > 0, (w >= -0.5 * s).to(torch.int64) + (w >= 0.5 * s).to(torch.int64), 1)


def _value(ids: torch.Tensor, grid: Grid = W2) -> torch.Tensor:
    """A code's level in units of the scale: 2u − 3 on the four-level grid, 2u − 15 on the sixteen-level one,
    u − 1 on the ternary one."""
    return 2.0 * ids - float(grid.outer) if grid.inner else ids - 1.0


def quantize(groups: torch.Tensor, scales: torch.Tensor, grid: Grid = W2) -> torch.Tensor:
    """[..., group] weights and their [...] scales → [..., group] codes, uint8. The one decision rule: the hard
    forward and the export both call it, so an export never quantizes differently from the training it follows."""
    if groups.shape[-1] != grid.group or scales.shape != groups.shape[:-1]:
        raise ValueError(f"expected groups [..., {grid.group}] and one scale per group")
    return _ids(groups, scales.to(groups.dtype)[..., None], grid).to(torch.uint8)


def dequantize(ids: torch.Tensor, scales: torch.Tensor, grid: Grid = W2) -> torch.Tensor:
    """[..., group] codes and their [...] scales → fp32 values scale × level: exact, an FP16 times a small integer."""
    return scales.to(torch.float32)[..., None] * _value(ids.to(torch.float32), grid)


_QUANTA = torch.tensor([math.ldexp(1.0, k) for k in range(-24, 6)], dtype=torch.float64)  # FP16 steps: 2^-24 … 2^5


def round_to_fp16(x: torch.Tensor) -> torch.Tensor:
    """float64 in [0, 65504] → the nearest FP16 value, a tie to the even one, still as float64: what struct's "<e"
    stores. Done in float64 arithmetic, where every step is exact, because a cast is not the same on every machine:
    on x86-64 Linux torch takes float64 to FP16 through fp32, and the two roundings land on the other neighbour
    near a midpoint (110 of 2,000,000 uniform values; the first CI run of this file failed on it).

    x = m·2^e with 0.5 ≤ m < 1, and FP16 keeps 11 significant bits, so its step at x is 2^(e−11), and never below
    2^-24, the step of the subnormals. Dividing by a power of two is exact, round() is half-to-even, and the
    product is an FP16 value, which any later cast keeps."""
    if x.dtype != torch.float64 or not bool(((x >= 0) & (x <= FP16_MAX)).all()):
        raise ValueError("expected float64 values in the FP16 range [0, 65504]")
    quantum = _QUANTA[(torch.frexp(x).exponent.to(torch.int64) - 11).clamp(min=-24) + 24]
    return torch.round(x / quantum) * quantum


_SHRINK = torch.linspace(1.0, 0.5, 11, dtype=torch.float64)


def _many_level_candidates(x: torch.Tensor, alive: torch.Tensor, grid: Grid) -> torch.Tensor:
    """[n, 11] candidate scales for a grid of many levels, in float64. With sixteen levels the split "k weights on
    the outer level" no longer lists the candidates, so they are found by descent: start with the largest
    magnitude on the outer level, and the same shrunk by ten fixed factors down to a half (clipping the largest
    weights often pays); from each, twice assign every weight its nearest level and solve the least-squares scale
    for that assignment. `fit_scales` rounds each to FP16, reassigns and keeps the best, the first on a tie."""
    real = (x.abs() * alive).amax(1, keepdim=True) / grid.outer * _SHRINK
    for _ in range(2):
        q = _value(_ids(x[:, None, :], real[:, :, None], grid), grid) * alive[:, None, :]
        real = (x[:, None, :] * q).sum(-1) / (q * q).sum(-1)  # every live lane is on a nonzero level
    return real.clamp_min(0.0)


def fit_scales(groups: torch.Tensor, live: torch.Tensor | None = None, *, grid: Grid = W2,
               chunk: int = 4096) -> torch.Tensor:
    """[N, group] finite weights → [N] FP16 scales, by `pack_group`'s rule: the same candidates, in float64, the same
    FP16 rounding, the same reassignment of codes and the same first-on-a-tie choice. `live` is [N] lane counts.
    On any grid: with the k largest magnitudes on ±outer and the rest on ±inner the least-squares scale is
    (inner·A + (outer − inner)·P_k) / (inner²·live + (outer² − inner²)·k), and 0 where that is 0/0.

    It agrees with the reference to the byte except where two candidates with different scales have squared errors
    equal to float64 rounding: the two sum 32 terms in different orders. On the CPU, in chunks of `chunk` groups
    (a chunk holds 33 candidates × 32 lanes in float64 for each)."""
    group, inner, outer = grid.group, grid.inner, grid.outer
    if groups.ndim != 2 or groups.shape[1] != group:
        raise ValueError(f"expected groups [N, {group}]")
    w = groups.detach().to("cpu", torch.float64)
    if not bool(torch.isfinite(w).all()):
        raise ValueError("expected finite weights")
    live = torch.full((len(w),), group) if live is None else live.to("cpu", torch.int64)
    lanes, k = torch.arange(group), torch.arange(group + 1)
    if live.shape != (len(w),) or bool(((live < 1) | (live > group)).any()) or bool(
            (w * (lanes >= live[:, None])).count_nonzero()):
        raise ValueError(f"live must be 1..{group} per group, and the lanes after it the zero extension")
    out = torch.empty(len(w), dtype=torch.float16)
    chunk = max(1, chunk * GROUP * (GROUP + 1) // (group * (group + 1)))  # the same memory a chunk, on any grid
    for start in range(0, len(w), chunk):
        x, n = w[start:start + chunk], live[start:start + chunk, None]
        alive = lanes < n
        prefix = F.pad(x.abs().sort(dim=1, descending=True).values.cumsum(1), (1, 0))  # [n, group + 1]: the k largest
        if outer > 3:
            real = _many_level_candidates(x, alive, grid)
            valid = torch.ones_like(real, dtype=torch.bool)
        else:
            denominator = inner * inner * n + (outer * outer - inner * inner) * k
            real = (inner * prefix[:, -1:] + (outer - inner) * prefix) / denominator
            real = torch.where(denominator > 0, real, 0.0)  # no lane on a nonzero level: the all-zero candidate
            valid = k <= n
        scale = round_to_fp16(real.clamp(max=FP16_MAX))[:, :, None]  # one rounding, as struct's "<e" does
        residual = x[:, None, :] - scale * _value(_ids(x[:, None, :], scale, grid), grid)
        error = torch.where(alive[:, None, :], residual ** 2, 0.0).sum(-1)
        best = torch.where(valid, error, math.inf).argmin(dim=1)  # the first minimum, as the reference's `<`
        out[start:start + chunk] = scale.squeeze(-1).gather(1, best[:, None]).squeeze(1).to(torch.float16)
    return out


@torch.no_grad()
def fit_offsets(groups: torch.Tensor, scales: torch.Tensor, spec: tuple[int, int, int], *, rounds: int = 3,
                chunk: int = 1 << 16) -> tuple[torch.Tensor, torch.Tensor]:
    """[N, 32] weights and their fitted [N] scales → ([N] FP16 scales as fp32, [N] offsets in scales) for the
    four-level grid with group offsets of width `spec`.

    Started from the scale without an offset, a few rounds of: give every weight its nearest level; take the
    offset that is best for those levels, the mean of w/s − q, held to the width's steps and range; take the
    least-squares scale for the levels with that offset, rounded to FP16. A group keeps the result only where its
    squared error is lower than without an offset — so the fit never starts a group worse than the grid without
    offsets, and a group already at its best keeps offset 0 and its scale to the bit. The caller holds the master
    relative to the fitted grid: the weight less s·o. In float64, on the CPU."""
    fraction, low, high = spec
    out_scale, out_offset = scales.detach().to("cpu", torch.float32).clone(), torch.zeros(len(groups))
    for start in range(0, len(groups), chunk):
        w = groups[start:start + chunk].detach().to("cpu", torch.float64)
        s0 = out_scale[start:start + chunk].double()[:, None]
        live = s0 > 0
        s, o = torch.where(live, s0, 1.0), torch.zeros_like(s0)
        level = lambda scale, offset: _value(_ids(w - scale * offset, scale, W2), W2).double()
        error = lambda scale, offset: ((w - scale * (level(scale, offset) + offset)) ** 2).sum(1, keepdim=True)
        for _ in range(rounds):
            q = level(s, o)
            o = torch.round((w / s - q).mean(1, keepdim=True) * 2.0 ** fraction).clamp_(low, high) / 2.0 ** fraction
            total = q + o
            fitted = (w * total).sum(1, keepdim=True) / (total * total).sum(1, keepdim=True).clamp_min(1e-300)
            s = round_to_fp16(fitted.clamp(FP16_TINY, FP16_MAX).flatten())[:, None]
        better = live & (error(s, o) < error(torch.where(live, s0, 1.0), torch.zeros_like(o)))
        out_scale[start:start + chunk] = torch.where(better, s, s0).flatten().float()
        out_offset[start:start + chunk] = torch.where(better, o, 0.0).flatten().float()
    return out_scale, out_offset


_LANE_SHIFTS = 2 * torch.arange(16)


def pack_codes(ids: torch.Tensor) -> torch.Tensor:
    """[..., 32] codes → [..., 2] uint32 words: lane j in bits 2(j mod 16) of word j // 16."""
    if ids.shape[-1] != GROUP or ids.is_floating_point() or bool(((ids < 0) | (ids > 3)).any()):
        raise ValueError("expected codes 0..3 in groups of 32")
    return (ids.to(torch.int64).unflatten(-1, (2, 16)) << _LANE_SHIFTS.to(ids.device)).sum(-1).to(torch.uint32)


def unpack_codes(words: torch.Tensor) -> torch.Tensor:
    """[..., 2] uint32 words → [..., 32] codes, uint8."""
    if words.shape[-1] != 2 or words.dtype != torch.uint32:
        raise ValueError("expected two uint32 code words per group")
    return ((words.to(torch.int64)[..., None] >> _LANE_SHIFTS.to(words.device)) & 3).flatten(-2).to(torch.uint8)


@dataclass(frozen=True)
class Packed:
    """One weight matrix on the grid, as it is stored: the code words and the scales, each a dense array."""

    codes: torch.Tensor  # uint32 [out, padded/16]
    scales: torch.Tensor  # float16 [out, padded/32]
    in_features: int  # the logical input width; the stored width is padded_width(in_features)

    def __post_init__(self):
        width = padded_width(self.in_features)
        out = self.codes.shape[0] if self.codes.ndim == 2 else -1
        if (self.codes.dtype != torch.uint32 or self.scales.dtype != torch.float16
                or tuple(self.codes.shape) != (out, width // 16) or tuple(self.scales.shape) != (out, width // GROUP)):
            raise ValueError("a packed matrix is uint32 codes [out, padded/16] and float16 scales [out, padded/32]")
        if not bool((torch.isfinite(self.scales) & (self.scales >= 0)).all()):
            raise ValueError("expected finite, nonnegative scales")


def live_lanes(out_features: int, in_features: int, group: int = GROUP) -> torch.Tensor:
    """[out × groups] lane counts of a matrix stored without a transform: the group size, and the remainder in a
    row's last group."""
    groups = padded_width(in_features, group) // group
    live = torch.full((out_features, groups), group)
    live[:, -1] = in_features - group * (groups - 1)
    return live.flatten()


def encode(weight: torch.Tensor) -> Packed:
    """Nearest codes under fitted scales for W[out, in], in the basis it is given in: zero-extended to the padded
    width, the extension left out of the fit. A weight already rotated has the padded width and no extension."""
    if weight.ndim != 2:
        raise ValueError("expected a weight matrix [out, in]")
    out, in_features = weight.shape
    groups = zero_extend(weight.detach()).to("cpu").unflatten(1, (-1, GROUP))
    scales = fit_scales(groups.flatten(0, 1), live_lanes(out, in_features)).unflatten(0, (out, -1))
    return Packed(pack_codes(quantize(groups, scales)).flatten(1), scales, in_features)


def decode(packed: Packed) -> torch.Tensor:
    """The fp32 weight [out, padded] a packed matrix stands for."""
    return dequantize(unpack_codes(packed.codes.unflatten(1, (-1, 2))), packed.scales).flatten(1)


_BYTE_SHIFTS = 8 * torch.arange(4)


def to_bytes(packed: Packed) -> bytes:
    """The portable reference order: for each row, for each group, word, word, scale — `pack_group`'s ten bytes,
    little-endian whatever the machine."""
    words = packed.codes.to("cpu", torch.int64).unflatten(1, (-1, 2))
    scale_bits = packed.scales.to("cpu").contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
    octets = torch.cat([((words[..., None] >> _BYTE_SHIFTS) & 255).flatten(-2),
                        (scale_bits[..., None] >> _BYTE_SHIFTS[:2]) & 255], dim=-1)
    return octets.to(torch.uint8).contiguous().numpy().tobytes()


def from_bytes(payload: bytes, out_features: int, in_features: int) -> Packed:
    """Read `to_bytes` back. The length must be exactly out × groups × 10, and every scale finite and nonnegative."""
    groups = padded_width(in_features) // GROUP
    if len(payload) != out_features * groups * 10:
        raise ValueError(f"expected {out_features * groups * 10} bytes for [{out_features}, {in_features}] in groups "
                         f"of {GROUP}, got {len(payload)}")
    octets = torch.frombuffer(bytearray(payload), dtype=torch.uint8).to(torch.int64).reshape(out_features, groups, 10)
    words = (octets[..., :8].unflatten(-1, (2, 4)) << _BYTE_SHIFTS).sum(-1)
    bits = (octets[..., 8:] << _BYTE_SHIFTS[:2]).sum(-1)
    scales = torch.where(bits >= 0x8000, bits - 0x10000, bits).to(torch.int16).view(torch.float16)
    return Packed(words.to(torch.uint32).flatten(1), scales, in_features)


def linear(x: torch.Tensor, packed: Packed, signs: torch.Tensor | None = None,
           bias: torch.Tensor | None = None) -> torch.Tensor:
    """What a loader that holds only the stored arrays computes: zero-extend the activation, apply the transform
    the weight was stored under, multiply by the decoded weight. Reference dequantization, not a packed kernel."""
    x = zero_extend(x)
    return F.linear(x if signs is None else signed_fwht(x, signs), decode(packed).to(x.device), bias)


# --- the hard forward ------------------------------------------------------------------------------------------

_LOG_RANGE = (math.log(FP16_TINY), math.log(FP16_MAX))


def _scale(init_scale: torch.Tensor, rho: torch.Tensor) -> torch.Tensor:
    """The scale a forward uses: s_init·exp(ρ), held to the FP16 range and cast to FP16 — the exact deployed value —
    with the cast an identity in the backward pass."""
    real = (init_scale.detach().log() + rho).clamp(*_LOG_RANGE).exp()
    return real.to(torch.float16).to(real.dtype).detach() + (real - real.detach())


def _levels(master: torch.Tensor, s: torch.Tensor, grid: Grid = W2) -> torch.Tensor:
    """The signed level q of each weight, with the surrogate gradient of z = w/s inside the grid's outer level and
    none at or beyond it. The forward thresholds do not move: the clipping boundary is a backward-pass choice only."""
    q = _value(_ids(master, s, grid), grid).detach()
    z = master / s
    inside = (z.detach().abs() < grid.outer).to(master.dtype)
    return q + inside * (z - z.detach())  # the second term is exactly zero in the forward


class _Offset(torch.autograd.Function):
    """A group's offset from its latent: the latent held to the width's range and rounded to its steps, in scales.
    Backward, the rounding is an identity, and at or beyond an end of the range a gradient whose descent step
    leads further out is dropped while one that leads back passes — so a latent that starts on an end, as a
    1-bit offset does, is never stuck there."""

    @staticmethod
    def forward(ctx, latent, spec):
        ctx.save_for_backward(latent)
        ctx.spec = spec
        return _offset_value(latent, spec)

    @staticmethod
    def backward(ctx, gradient):
        (latent,) = ctx.saved_tensors
        return _offset_held(latent, gradient, ctx.spec), None


def offset_value(latent: torch.Tensor, spec: tuple[int, int, int]) -> torch.Tensor:
    """A group's offset in scales from its latent: k / 2^f for the nearest step count k in the range, a tie to the
    even one; no graph. `spec` is (f, lowest k, highest k), an entry of `OFFSETS`; a linear's is `offset_spec`."""
    fraction, low, high = spec
    return torch.round(latent.detach() * 2.0 ** fraction).clamp_(low, high).div_(2.0 ** fraction)


_offset_value = offset_value  # the earlier, private name: kept for the code that calls it


def _offset_held(latent: torch.Tensor, gradient: torch.Tensor, spec: tuple[int, int, int]) -> torch.Tensor:
    """`gradient` with the part dropped that would push a latent at or beyond an end of its range further out."""
    fraction, low, high = spec
    outward = ((latent <= low / 2.0 ** fraction) & (gradient > 0)) | ((latent >= high / 2.0 ** fraction) & (gradient < 0))
    return gradient.masked_fill(outward, 0.0)


def hard_w2(master: torch.Tensor, init_scale: torch.Tensor, rho: torch.Tensor,
            frozen_ids: torch.Tensor | None = None, grid: Grid = W2) -> torch.Tensor:
    """The hard forward of active groups: master [groups, group], init_scale and rho [groups, 1], all fp32.

    Forward: s·q, with s the FP16 cast of s_init·exp(ρ) and q the level nearest the master. Backward, with m the
    grid's outer level (3, or 1 on the ternary grid): ∂ŵ/∂w = 1[|w/s| < m], ∂ŵ/∂s = q − (w/s)·1[|w/s| < m], and
    ∂s/∂ρ = s before the cast. With `frozen_ids` the codes are given, the master gets no gradient and ∂ŵ/∂s is
    exactly q.
    """
    if master.ndim != 2 or master.shape[1] != grid.group:
        raise ValueError(f"group size must be {grid.group}")
    if init_scale.shape != (master.shape[0], 1) or rho.shape != init_scale.shape:
        raise ValueError("one scale and log-delta per group")
    if any(t.dtype != torch.float32 for t in (master, init_scale, rho)):
        raise ValueError("the hard forward keeps fp32 masters and scale state")
    if not bool((torch.isfinite(init_scale) & (init_scale > 0)).all()):
        raise ValueError("an active group has a finite positive initial scale; a structurally zero group is not "
                         "passed here")
    s = _scale(init_scale, rho)
    if frozen_ids is None:
        return s * _levels(master, s, grid)
    if frozen_ids.shape != master.shape or frozen_ids.dtype not in (torch.uint8, torch.int32, torch.int64):
        raise ValueError("expected integer codes of the same shape as the groups")
    if bool(((frozen_ids < 0) | (frozen_ids >= grid.codes)).any()):
        raise ValueError(f"codes on the {grid.name} grid are 0 through {grid.codes - 1}")
    return s * _value(frozen_ids.to(torch.float32), grid)


def levels(w: torch.Tensor, s: torch.Tensor, grid: Grid) -> torch.Tensor:
    """The level of each weight on `grid`, in units of its scale (−3, −1, +1, +3 on the four-level grid), as the
    hard forward decides it (`_levels`, which adds the surrogate gradient), for a positive scale `s` that
    broadcasts against `w`: no graph, and floats throughout — the codes as int64 were a third of the time of a
    step on a model of billions of weights."""
    if grid.outer > 3:
        half = (grid.outer + 1) // 2
        return torch.floor(w / (2.0 * s)).add_(half).clamp_(0, grid.outer).mul_(2.0).sub_(grid.outer)
    if grid.inner:
        q = (w >= -2.0 * s).to(w.dtype)
        q += w >= 0.0
        q += w >= 2.0 * s
        return q.mul_(2.0).sub_(3.0)
    q = (w >= -0.5 * s).to(w.dtype)
    q += w >= 0.5 * s
    return q.sub_(1.0)


_fast_levels = levels  # the earlier, private name: kept for the code that calls it


class _HardLinear(torch.autograd.Function):
    """F.linear(x, ŵ, bias), ŵ the module's hard weight, as one operation that keeps the activation and nothing
    of how ŵ was made. The backward pass makes ŵ again from the master and the scales, which have not moved, and
    writes out the gradients that the graph of `hard_weight` defines: ∂ŵ/∂w = 1[|w/s| < m], ∂ŵ/∂s = q − (w/s)·1[…]
    (exactly q while the codes are held) and ∂s/∂ρ = s before its cast, where the range does not hold it. Left in
    the forward's graph, every two-bit linear would hold several tensors the size of its weight from its forward to
    its backward: on a model of billions of weights, a few times the model. A test holds these gradients to the
    graph's."""

    @staticmethod
    def forward(ctx, x, master, rho, bias, latent, turn, offset, flips, moved, box, module):
        ctx.module, ctx.versions, ctx.box = module, _HardLinear._versions(module), box
        # Trained signs: the flips this forward used, and the latents they were read from, kept as values — a few
        # numbers per input coordinate — so the backward pass does not depend on where the parameter is by then.
        ctx.flips, ctx.latent = flips, None if latent is None else latent.detach().clone()
        # A trained rotation, read as a choice of basis: what takes the stored master to the basis in use — the
        # matrix, or for a wide block the angles — kept as a value for the same reason. None while the rotation
        # is where the master was stored; the angles of a wide block are kept either way, for their gradient.
        ctx.turn = module._turn_value(turn) if moved else None
        ctx.angles = None if turn is None or module.block <= module.scheme.products_to else turn.detach().clone()
        ctx.save_for_backward(x)
        # The hard weight is made in fp32, exactly; the product is taken in the activation's dtype. Under a
        # 16-bit compute contract that rounds each operand to bf16, the weight's values among them.
        return F.linear(x, module.fast_weight(flips, ctx.turn).to(x.dtype), None if bias is None else bias.to(x.dtype))

    @staticmethod
    def _versions(module) -> tuple[int, ...]:
        """The in-place version of every tensor the hard weight is made from. The backward pass makes it again
        from the module rather than from saved copies, so it must find them as the forward left them."""
        return tuple(t._version for t in (module.weight, module.w2_rho, module.w2_init_scale,
                                          *((module.w2_codes,) if module.frozen else ()),
                                          *((module.w2_offset,) if module.offset_spec else ())))

    @staticmethod
    @torch.no_grad()
    def backward(ctx, gradient):
        (x,), module = ctx.saved_tensors, ctx.module
        if ctx.box is not None:  # trained angles: the rotation's backward runs next and reads its gradient off this
            ctx.box["rotated"] = x
        if _HardLinear._versions(module) != ctx.versions:
            raise RuntimeError("a two-bit linear's master, scales or held codes were modified in place between its "
                               "forward and its backward: the gradient would be that of another weight")
        needs_x, needs_master, needs_rho, needs_bias, needs_latent, needs_turn, needs_offset = ctx.needs_input_grad[:7]
        flat, group, flips, turn = gradient.flatten(0, -2), module.grid.group, ctx.flips, ctx.turn
        active, s, real, moving = module._scale_state()
        offset = module._offset_now()  # each group's offset in scales, or None on a grid without one
        master = None if module.frozen else module._master(flips, turn)  # in the basis the forward used
        q = module._fast_levels(s, master, offset)  # the level of every weight, its group's offset included
        to_master = to_rho = to_latent = to_turn = to_offset = None
        if needs_master or needs_rho or needs_latent or needs_turn or needs_offset:
            # dL/dŵ: the product in the activation's dtype, as the forward's was; the rest in fp32, on the master
            to_hard = (flat.T @ x.flatten(0, -2)).float().unflatten(1, (-1, group))
            if needs_offset:  # ∂ŵ/∂o = s, exactly: every weight of a group moves with its offset
                to_offset = to_hard.sum(-1)
            if module.frozen:
                to_scale = (to_hard * q).sum(-1)
            else:
                z = master.unflatten(1, (-1, group)) / s[..., None]
                inside = z.abs() < module.grid.outer
                to_scale = (to_hard * (q - z.mul_(inside))).sum(-1)
                passes = inside & active[..., None]
                if needs_latent:
                    hard = (q * torch.where(active, s, 0.0)[..., None]).flatten(1)
                    to_latent = _sign_gradient(hard, master, to_hard.flatten(1), passes.flatten(1), flips, module.block)
                    # Held inside the bound: at or beyond it, a gradient whose descent step leads further out is dropped.
                    outward = (ctx.latent.abs() >= SIGN_BOUND) & (to_latent * ctx.latent < 0)
                    to_latent = to_latent.masked_fill_(outward, 0.0)
                # On a grid with offsets the rotation re-expresses the weight itself, the master plus s·o, and
                # measures it from the grid again: once it has moved, the master in use depends on s and o too.
                shift = module._offset_shift() if needs_turn or turn is not None else None
                recentred = turn is not None and shift is not None and (needs_rho or needs_offset)
                if needs_master or needs_turn or recentred:
                    to_master, back = to_hard.mul_(passes).flatten(1), None  # dL/d(the master in the basis in use)
                    if needs_turn and ctx.angles is None:
                        # that master is the stored weight times the matrix: dL/dT = Σ Wᵀ·(dL/dM·T)
                        stored = module.weight if shift is None else module.weight + shift
                        to_turn = stored.reshape(-1, module.block).T @ to_master.reshape(-1, module.block)
                    elif needs_turn:  # a wide block: the angles' own gradient, back through the stages
                        value = master if shift is None else master + shift  # the weight in the basis in use
                        value = value.clone() if value is module.weight else value  # the stored tensor is not overwritten
                        to_turn, back = _staged_back(value, to_master.clone(), ctx.angles, module.block)
                    in_use = to_master
                    if not (needs_master or recentred):
                        to_master = None
                    elif flips is not None:  # the stored master is in the basis of the stored signs
                        to_master = _reflect(to_master, flips, module.block)
                    elif turn is not None and back is not None:  # in the stored rotation's: the stages are undone
                        stored = turn[0]
                        to_master = (_fwht(back, module.block, owned=True) if stored is None else
                                     _staged(back, stored, module.block, owned=True))
                    elif turn is not None:
                        to_master = _rebased(to_master, turn, module.block, back=True)
                    if recentred:
                        # c' = (c + s·o)·T − s·o: per group, s and o each take the summed difference between the
                        # master's gradient in the stored basis and in the basis in use, times o and times s.
                        moved_by = (to_master - in_use).unflatten(1, (-1, group)).sum(-1)
                        to_scale = to_scale + offset * moved_by
                        if needs_offset:
                            to_offset = to_offset + moved_by
                    if not needs_master:
                        to_master = None
            if needs_rho:
                to_rho = torch.where(active & moving, to_scale * real, 0.0)
            if needs_offset:
                to_offset = _offset_held(module.w2_offset, torch.where(active, to_offset * s, 0.0), module.offset_spec)
        hard = q.mul_(torch.where(active, s, 0.0)[..., None]).flatten(1)
        to_x = gradient @ hard.to(gradient.dtype) if needs_x else None
        return (to_x, to_master, to_rho, flat.sum(0).float() if needs_bias else None, to_latent, to_turn, to_offset,
                None, None, None, None)


class W2Linear(nn.Module):
    """A Linear whose weight is on a two-bit grid in every forward.

    `weight` is the fp32 master (the latent weight), [out, padded width], in the module's input basis: the original
    weight without a transform, and W·R under one, rotated once when the module is made — the forward rotates the
    activation, never the weight. `w2_rho` [out, groups] is the trainable log-change of each group's scale from
    `w2_init_scale`, a buffer; a group whose initial scale is 0 was all zero when the module was made and is
    structurally zero: it decodes to zero and its scale does not train. `w2_signs` holds the transform's signs.

    On a grid with group offsets (`Scheme.offset_bits`) a group decodes to s × (level + o), and the master is the
    weight less s·o: each latent is held relative to its group's grid, and its code is decided on it with the
    plain thresholds. `w2_offset` [out, groups] is the offsets' latent, in scales, rounded to the width's steps in
    every forward. So an offset moves every weight of its group — ∂ŵ/∂o = s, exactly, whether the codes are
    decided or held — and a master is carried through a change of its offset by nothing at all.

    The signs are fixed unless `train_signs(model)` gave them latents. Then each sign is `w2_signs` times the sign
    of its latent, and the master stays stored in the basis of `w2_signs`: a forward takes it to the basis of the
    signs in use (`_reflect`), block by block, and leaves a block without a flip untouched. Nothing is rewritten
    while the signs train; `fix_signs(model)` writes them into the stored form and removes the latents.

    The mixing after the signs is the Hadamard matrix unless the linear has butterfly angles (`_butterfly`): stored
    ones, the buffer `w2_angles`, that a trained rotation left, or trained ones, a parameter `train_rotation(model)`
    made. The trained angles have two readings, told apart by the parameter's name (`ANGLES`). As a choice of
    basis, the master stays stored in the basis of the stored rotation and each forward takes it to the one in
    use, so without rounding the angles change nothing. As a layer, the master stays where it is and the rotation
    turns under it. `fix_rotation(model)` writes the angles in use into the stored form.

    Two stages. Latent (the default): the codes are decided from the master in every forward, and both the master
    and the scales can train. Frozen (`freeze()`): the codes are a buffer, `w2_codes`, the master is out of the
    graph and only the scales train, with their exact derivative. `thaw()` goes back, keeping every code.
    """

    table = False  # a vocabulary table (`install_tables`): kept apart from the model's two-bit linears

    def __init__(self, base: nn.Linear, scheme: Scheme, signs: torch.Tensor | None = None, *, fit: bool = True,
                 frozen: bool = False, offsets: str = "zero"):
        super().__init__()
        if type(base) is not nn.Linear:
            raise TypeError(f"a two-bit linear replaces an nn.Linear, got {type(base).__name__}")
        if not isinstance(scheme, Scheme):
            raise TypeError("a two-bit linear takes a w2.Scheme: its grid and its input basis")
        if base.weight.dtype != torch.float32:
            raise ValueError("a two-bit linear keeps an fp32 master weight")
        self.in_features, self.out_features, self.scheme = base.in_features, base.out_features, scheme
        self.grid = GRIDS[scheme.grid]
        self.width, self.block = scheme.layout(base.in_features)
        self.bias = base.bias
        rotated = self.block is not None
        if rotated != (signs is not None) or (rotated and tuple(signs.shape) != (self.width,)):
            raise ValueError("a transform takes one sign per padded input coordinate; identity takes none")
        device, shape = base.weight.device, (self.out_features, self.width // self.grid.group)
        if rotated:
            self.register_buffer("w2_signs", signs.to(device, torch.int8).clone())
        with torch.no_grad():
            if not fit:  # the shapes alone: a strict load fills every tensor (checkpoint.load)
                master, init_scale = torch.zeros(self.out_features, self.width, device=device), torch.zeros(shape)
            else:
                master = F.pad(base.weight.detach(), (0, self.width - self.in_features))
                master = signed_fwht(master, self.w2_signs, self.block) if rotated else master
                live = None if rotated else live_lanes(self.out_features, self.in_features, self.grid.group)
                init_scale = fit_scales(master.unflatten(1, (-1, self.grid.group)).flatten(0, 1), live,
                                        grid=self.grid).to(torch.float32)
                if scheme.offset_bits and offsets == "fit":
                    init_scale, offset = fit_offsets(master.unflatten(1, (-1, self.grid.group)).flatten(0, 1),
                                                     init_scale, OFFSETS[scheme.offset_bits])
                    # the master is held relative to its group's grid: the weight less s·o
                    master = master - (init_scale * offset).to(master.device).reshape(shape).repeat_interleave(
                        self.grid.group, dim=1)
        # Without a transform, at an unpadded width, the master is the original parameter itself, its name unchanged.
        keep = fit and not rotated and self.width == self.in_features
        self.weight = base.weight if keep else nn.Parameter(master.clone(), requires_grad=base.weight.requires_grad)
        self.register_buffer("w2_init_scale", init_scale.reshape(shape).to(device))
        self.w2_rho = nn.Parameter(torch.zeros(shape, device=device))
        if offsets not in ("zero", "fit"):
            raise ValueError(f'offsets start at "zero" or are "fit" to the weight, got {offsets!r}')
        if scheme.offset_bits:  # each group's offset, in scales: a latent, rounded to the width's steps in a forward
            start = offset.reshape(shape).to(device) if fit and offsets == "fit" else torch.zeros(shape, device=device)
            self.w2_offset = nn.Parameter(start.to(torch.float32))
        if frozen:
            self.register_buffer("w2_codes", torch.zeros(self.out_features, self.width, dtype=torch.uint8, device=device))
            self.register_buffer("w2_frozen_scale", torch.zeros(shape, device=device))

    @property
    def frozen(self) -> bool:
        return "w2_codes" in self._buffers

    @property
    def offset_spec(self) -> tuple[int, int, int] | None:
        """The width of the groups' offsets as (fraction bits, smallest and largest step count); None without."""
        return OFFSETS[self.scheme.offset_bits]

    @torch.no_grad()
    def weight_in_basis(self) -> torch.Tensor:
        """[out, padded width] fp32: the latent weight itself in the module's basis — the master, and on a grid
        with offsets the master plus its group's s·o, since the master is held relative to the grid."""
        offset = self._offset_now()
        if offset is None:
            return self.weight.detach().clone()
        return self.weight.detach() + (self.scales() * offset).repeat_interleave(self.grid.group, dim=1)

    @torch.no_grad()
    def _offset_shift(self) -> torch.Tensor | None:
        """[out, padded width] fp32: s·o for every weight, what the master is held relative to; None on a grid
        without offsets."""
        offset = self._offset_now()
        return None if offset is None else (self.scales() * offset).repeat_interleave(self.grid.group, dim=1)

    @torch.no_grad()
    def _offset_now(self) -> torch.Tensor | None:
        """[out, groups] fp32: each group's offset as the forward uses it, in scales; None on a grid without."""
        return None if self.offset_spec is None else _offset_value(self.w2_offset, self.offset_spec)

    def offsets(self) -> torch.Tensor | None:
        """`_offset_now()` with the gradient of the latent (`_Offset`); None on a grid without offsets."""
        return None if self.offset_spec is None else _Offset.apply(self.w2_offset, self.offset_spec)

    def _active_scales(self, rho: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Which groups are active, and every group's scale — a placeholder 1 where the group is not, so that
        nothing divides by zero before the mask is applied."""
        active = self.w2_init_scale > 0
        return active, _scale(torch.where(active, self.w2_init_scale, 1.0), self.w2_rho if rho is None else rho)

    @torch.no_grad()
    def _scale_state(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """For the forward and backward that build no graph: which groups are active, each group's scale as the
        forward uses it (a placeholder where the group is not active), the scale before its cast, and whether the
        FP16 range leaves it free to move."""
        active = self.w2_init_scale > 0
        log_s = torch.where(active, self.w2_init_scale, 1.0).log() + self.w2_rho
        real = log_s.clamp(*_LOG_RANGE).exp()
        return active, real.to(torch.float16).to(real.dtype), real, (log_s >= _LOG_RANGE[0]) & (log_s <= _LOG_RANGE[1])

    def sign_latent(self) -> nn.Parameter | None:
        """The trainable latent of each sign, [padded width]: this linear's own, or the one every linear of its
        input width shares. None while the signs are fixed."""
        own = self._parameters.get("w2_sign_latent")
        if own is not None:
            return own
        shared = self.__dict__.get("_shared_signs")
        return None if shared is None else shared.latent(self.width)

    def _flips(self) -> torch.Tensor | None:
        latent = self.sign_latent()
        return None if latent is None else _hard_flips(latent)

    def trained_angles(self) -> tuple[nn.Parameter | None, str | None]:
        """The rotation's trainable angles and their reading, "basis" or "layer": this linear's own, or the ones
        every linear of its input width shares. (None, None) while the rotation is fixed."""
        for reading, name in ANGLES.items():
            if name in self._parameters:
                return self._parameters[name], reading
        shared = self.__dict__.get("_shared_angles")
        return (None, None) if shared is None else (shared.angles(self.width), shared.reading)

    def angles(self) -> torch.Tensor | None:
        """The butterfly angles the forward rotates by now, [stages, block/2]: the trained ones, else the stored
        ones, else None — the Hadamard matrix."""
        trained, _ = self.trained_angles()
        return self._buffers.get("w2_angles") if trained is None else trained

    def _turn_matrix(self, matrix: torch.Tensor | None = None) -> tuple[torch.Tensor | None, bool]:
        """The matrix T that takes the stored master to the basis in use, and whether the rotation has moved from
        where the master was stored: with B_s the stored rotation and B the trained one (`matrix`, where the
        caller has it), the master in use is M·B_sᵀ·B, block by block. In the graph of the angles. (None, False)
        unless the angles train as a basis."""
        trained, reading = self.trained_angles()
        if reading != "basis":
            return None, False
        stored = self._buffers.get("w2_angles")
        stored = torch.zeros_like(trained) if stored is None else stored
        moved = bool((trained.detach() != stored).any())
        matrix = _butterfly(trained, self.block) if matrix is None else matrix
        with torch.autocast(matrix.device.type, enabled=False):  # fp32 under any compute contract
            return _butterfly(stored, self.block).T @ matrix, moved

    def _turn(self, matrix: torch.Tensor | None = None) -> tuple[torch.Tensor | None, bool]:
        """What the hard forward takes as the rotation of its master, in the graph of the angles, and whether
        the rotation has moved: the matrix T for a block narrow enough for one (`_turn_matrix`), the trained
        angles themselves for a wide block. (None, False) unless the angles train as a basis."""
        trained, reading = self.trained_angles()
        if reading != "basis":
            return None, False
        if self.block <= self.scheme.products_to:
            return self._turn_matrix(matrix)
        stored = self._buffers.get("w2_angles")
        return trained, bool((trained.detach() != (0.0 if stored is None else stored)).any())

    @torch.no_grad()
    def _turn_value(self, turn: torch.Tensor):
        """`_turn`'s first result as what `_rebased` takes, a value: the matrix, or for a wide block the pair
        (stored angles or None, angles in use)."""
        if self.block <= self.scheme.products_to:
            return turn.detach().clone()
        return self._buffers.get("w2_angles"), turn.detach().clone()

    @torch.no_grad()
    def _turn_now(self):
        """What takes the stored master to the basis in use, as a value for `_rebased`; None while the master is
        stored in that basis."""
        turn, moved = self._turn()
        return self._turn_value(turn) if moved else None

    @torch.no_grad()
    def signs(self) -> torch.Tensor:
        """int8, +1 or −1 per padded input coordinate: the signs the forward rotates by now."""
        flips = self._flips()
        return self.w2_signs if flips is None else self.w2_signs * flips.to(torch.int8)

    @torch.no_grad()
    def _master(self, flips: torch.Tensor | None = ..., turn: torch.Tensor | None = ...) -> torch.Tensor:
        """The master in the basis in use: `weight` itself while no sign has flipped and the rotation is where the
        master was stored. `flips` and `turn` are what a forward read; left out, they are read now."""
        flips = self._flips() if flips is ... else flips
        turn = self._turn_now() if turn is ... else turn
        if turn is not None:  # signs and angles do not train together (`train_rotation`)
            shift = self._offset_shift()
            if shift is None:
                return _rebased(self.weight, turn, self.block)
            # A grid with offsets: the weight itself changes basis, and is measured from its group's grid again.
            return _rebased(self.weight + shift, turn, self.block).sub_(shift)
        return self.weight if flips is None else _reflect(self.weight, flips, self.block)

    @torch.no_grad()
    def _fast_levels(self, s: torch.Tensor, master: torch.Tensor | None = None,
                     offset: torch.Tensor | None = ...) -> torch.Tensor:
        """[out, groups, group] fp32: the level of every weight in units of its scale, held or decided now (from
        `master`, the master in the basis in use, where the caller has it). On a grid with offsets it is the code's
        level plus the group's offset."""
        offset = self._offset_now() if offset is ... else offset
        if self.frozen:
            q = _value(self.w2_codes.unflatten(1, (-1, self.grid.group)).to(s.dtype), self.grid)
            return q if offset is None else q.add_(offset[..., None])
        groups = (self._master() if master is None else master).unflatten(1, (-1, self.grid.group))
        q = _fast_levels(groups, s[..., None], self.grid)
        return q if offset is None else q.add_(offset[..., None])

    @torch.no_grad()
    def fast_weight(self, flips: torch.Tensor | None = ..., turn: torch.Tensor | None = ...) -> torch.Tensor:
        """`hard_weight()` without its graph: the same values, for the forward."""
        active, s, _, _ = self._scale_state()
        master = None if self.frozen else self._master(flips, turn)
        return self._fast_levels(s, master).mul_(torch.where(active, s, 0.0)[..., None]).flatten(1)

    def scales(self) -> torch.Tensor:
        """[out, groups] fp32 holding each group's scale as the forward uses it: an FP16 value, 0 where the group
        is structurally zero. With the gradient of the scale parameter."""
        active, s = self._active_scales()
        return torch.where(active, s, 0.0)

    def codes(self) -> torch.Tensor:
        """[out, padded width] uint8: the code of every weight as this forward decides it, or holds it frozen."""
        if self.frozen:
            return self.w2_codes
        return quantize(self._master().detach().unflatten(1, (-1, self.grid.group)), self.scales().detach(),
                        self.grid).flatten(1)

    def hard_weight(self, master: torch.Tensor | None = None, rho: torch.Tensor | None = None) -> torch.Tensor:
        """[out, padded width] fp32: the weight this forward multiplies by, every value on its group's grid. As a
        graph it is the definition of the gradients: of the master (`self.weight`, or `master`) and of the scales
        (`self.w2_rho`, or `rho`). The signs' gradient is not in this graph (`_sign_gradient`). Of angles that
        train as a basis it holds the part that comes through the master in use; the other part is the rotation
        of the activation's."""
        active, s = self._active_scales(rho)
        offset = self.offsets()
        if self.frozen:
            hard = _value(self.w2_codes.unflatten(1, (-1, self.grid.group)).to(s.dtype), self.grid)
        else:
            master, flips = self.weight if master is None else master, self._flips()
            turn, moved = self._turn_matrix()  # the matrix whatever the block: the graph is the definition
            if flips is not None and bool((flips < 0).any()):
                master = _Reflect.apply(master, flips, self.block)
            if turn is not None and offset is not None:  # the weight itself is turned, and measured from the grid again
                shift = (torch.where(active, s, 0.0) * offset).repeat_interleave(self.grid.group, dim=1)
                turned = _turned(master + shift, turn, self.block) - shift
            elif turn is not None:
                turned = _turned(master, turn, self.block)
            if turn is not None:
                # Where the rotation has not moved the matrix is the identity up to rounding: the values are the
                # stored master's, exactly, and the graph is the product's.
                master = turned if moved else master.detach() + (turned - turned.detach())
            groups = master.unflatten(1, (-1, self.grid.group))
            hard = _levels(groups, s[..., None], self.grid)
        hard = s[..., None] * (hard if offset is None else hard + offset[..., None])  # a group's levels, moved by its offset
        return torch.where(active[..., None], hard, 0.0).flatten(1)

    @torch.no_grad()
    def freeze(self) -> None:
        """Hold the codes this forward decides now. From here the master is out of the graph and a scale's
        derivative is exactly its codes' levels."""
        if self.frozen:
            raise ValueError("the codes are already frozen")
        if self.sign_latent() is not None:
            raise ValueError("the signs are training, and held codes are codes in the basis of fixed signs: "
                             "fix them first (w2.fix_signs)")
        if self.trained_angles()[0] is not None:
            raise ValueError("the rotation is training, and held codes are codes under a fixed rotation: "
                             "fix it first (w2.fix_rotation)")
        codes, scales = self.codes(), self.scales()
        self.register_buffer("w2_codes", codes)
        self.register_buffer("w2_frozen_scale", scales.clone())

    @torch.no_grad()
    def thaw(self) -> None:
        """Back to codes decided from the master. The scales moved while the codes were held, and the thresholds
        with them, so the master is carried along — each group multiplied by its scale now over its scale at the
        freeze — and decides the codes that were held."""
        if not self.frozen:
            raise ValueError("the codes are not frozen")
        was, now = self.w2_frozen_scale, self.scales()
        ratio = torch.where(was > 0, now / torch.where(was > 0, was, 1.0), 1.0)
        self.weight.copy_((self.weight.unflatten(1, (-1, self.grid.group)) * ratio[..., None]).flatten(1))
        del self._buffers["w2_codes"], self._buffers["w2_frozen_scale"]

    @torch.no_grad()
    def thaw_part(self, weight: torch.Tensor, rho: torch.Tensor, rows: slice) -> None:
        """`thaw` on one rank of a sharded model, which holds `rows` of the master and of the scale parameter
        (`weight`, `rho`: its parts, as plain tensors): its rows of the master are carried by its rows' scales, the
        same arithmetic row by row. The held codes and the scales at the freeze are buffers, whole on every rank,
        and are let go here as `thaw` lets them go."""
        if not self.frozen:
            raise ValueError("the codes are not frozen")
        init, was = self.w2_init_scale[rows], self.w2_frozen_scale[rows]
        if weight.shape[0] != init.shape[0] or rho.shape != init.shape:
            raise ValueError(f"rows {rows} of a master of {tuple(self.weight.shape)} are not a part of {tuple(weight.shape)} "
                             f"with scales {tuple(rho.shape)}")
        active = init > 0
        now = torch.where(active, _scale(torch.where(active, init, 1.0), rho), 0.0)
        ratio = torch.where(was > 0, now / torch.where(was > 0, was, 1.0), 1.0)
        weight.copy_((weight.unflatten(1, (-1, self.grid.group)) * ratio[..., None]).flatten(1))
        del self._buffers["w2_codes"], self._buffers["w2_frozen_scale"]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # The product's dtype: autocast's where a contract turned it on, the activation's own otherwise.
        kind = x.device.type
        compute = torch.get_autocast_dtype(kind) if torch.is_autocast_enabled(kind) else x.dtype
        x = F.pad(x, (0, self.width - self.in_features))
        latent = flips = turn = box = None
        moved = False
        if self.block is not None:
            # Rotated in fp32 whatever the compute dtype: the stages are additions, and five to twelve of them in
            # bf16 would each round. The signs were checked when they were installed or loaded.
            signs, latent, angles = self.w2_signs.to(torch.float32), self.sign_latent(), self.angles()
            held = self.__dict__.get(HELD_ROTATION)
            if held is not None:
                if torch.is_grad_enabled() or latent is not None:
                    raise ValueError("a held rotation is a reader's: this forward would train (w2.release_rotation)")
                if _angles_mark(angles) != held[3]:
                    raise ValueError("the angles changed under a held rotation: its matrix is no longer theirs "
                                     "(w2.hold_rotation again)")
                return self._read(x, signs, compute, *held[:3])
            if latent is not None:  # read once: the activation and the weight take the same flips
                flips = _hard_flips(latent)
                signs = signs * flips
            # Angles, read once: the activation and the weight take the same rotation. `learn`: they take a gradient.
            learn, matrix = angles is not None and angles.requires_grad, None
            hadamard = angles is None or not bool(angles.detach().any())
            if hadamard and not learn:
                # The Hadamard matrix and no gradient for it — no angles, or angles held at their start, as before
                # a run's window opens: the fixed rotation's own pass, which keeps nothing.
                x = _Rotate.apply(x.float(), signs, self.block, False)
            elif self.block <= self.scheme.products_to:
                matrix, box = _butterfly(angles, self.block), ({} if learn else None)
                x = _Turn.apply(x, signs, matrix, self.block, hadamard, box)
            else:  # a wide block: stage by stage, no matrix
                box = {} if learn else None
                x = _TurnStaged.apply(x, signs, angles, self.block, hadamard, box)
            if angles is not None and (learn or not hadamard or "w2_angles" in self._buffers):
                turn, moved = self._turn(matrix)
        offset = self._parameters.get("w2_offset")
        return _HardLinear.apply(x.to(compute), self.weight, self.w2_rho, self.bias, latent, turn, offset, flips, moved,
                                 box, self)

    def _read(self, x: torch.Tensor, signs: torch.Tensor, compute: torch.dtype, matrix: torch.Tensor, turn, moved: bool):
        """A reader's forward (`hold_rotation`), from the padded activation: the block's rotation as one product
        with its matrix, in fp32, then the hard product in `compute`, its master taken to the basis in use by what
        was read when the rotation was held (`turn`, `moved`). A reader that asked for the product on the tensor
        cores (`HELD_PRODUCT`) gets it in TF32, or in bf16 with the matrix held in bf16."""
        product = self.__dict__.get(HELD_PRODUCT)
        if product is None:
            turned = _turned(x.float() * signs, matrix, self.block).to(compute)
        elif product == "bf16":
            turned = _turned((x.float() * signs).to(torch.bfloat16), matrix, self.block).to(compute)
        else:  # tf32: for this product only, the process's own setting put back after it
            before = torch.backends.cuda.matmul.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = True
            try:
                turned = _turned(x.float() * signs, matrix, self.block).to(compute)
            finally:
                torch.backends.cuda.matmul.allow_tf32 = before
        return _HardLinear.apply(turned, self.weight, self.w2_rho, self.bias, None, turn,
                                 self._parameters.get("w2_offset"), None, moved, None, self)

    def extra_repr(self) -> str:
        return (f"in_features={self.in_features}, out_features={self.out_features}, grid={self.grid.name!r}, "
                f"transform={self.scheme.transform!r}, offset_bits={self.scheme.offset_bits}, frozen={self.frozen}, "
                f"signs={'fixed' if self.sign_latent() is None else 'trained'}, "
                f"rotation={self.trained_angles()[1] or ('hadamard' if self.angles() is None else 'stored')!r}")


def linears(model: nn.Module) -> dict[str, W2Linear]:
    """The model's two-bit linears by name. The vocabulary tables are not among them (`tables`)."""
    return {n: m for n, m in model.named_modules() if isinstance(m, W2Linear) and not m.table}


def tables(model: nn.Module) -> dict[str, W2Linear]:
    """The vocabulary tables held on a grid, by name: the output head and, unless it is tied to the head, the
    input embedding. A tied embedding has no state of its own and is not listed."""
    return {n: m for n, m in model.named_modules() if isinstance(m, W2Linear) and m.table}


def table_scale_names(model: nn.Module) -> tuple[str, ...]:
    return tuple(sorted(f"{n}.w2_rho" for n in tables(model)))


def table_latent_names(model: nn.Module) -> tuple[str, ...]:
    """The tables' latent weights, by the name `named_parameters` gives each: a tied table is one parameter, under
    the embedding's name."""
    first = {id(p): n for n, p in reversed(list(model.named_parameters(remove_duplicate=False)))}
    return tuple(sorted({first[id(m.weight)] for m in tables(model).values()}))


def scale_names(model: nn.Module) -> tuple[str, ...]:
    """The names of the trainable scales, for `params.Subset`: the frozen-code stage trains these alone."""
    return tuple(sorted(f"{n}.w2_rho" for n in linears(model)))


def offset_names(model: nn.Module) -> tuple[str, ...]:
    """The names of the groups' offset latents, for `params.Subset`; empty on a grid without offsets. They are
    parameters of every linear of such a grid from the start, and train only where a run gives them a rate."""
    return tuple(sorted(f"{n}.w2_offset" for n, m in linears(model).items() if m.offset_spec is not None))


@torch.no_grad()
def offsets_in_use(model: nn.Module) -> tuple[float, float]:
    """Of the model's active groups on a grid with offsets: the share whose offset is not zero, and the share
    whose grid holds a zero level (an offset that is an odd number of scales). (0.0, 0.0) with no such group."""
    moved = zero = total = 0
    for module in linears(model).values():
        offset = module._offset_now()
        if offset is None:
            continue
        active = module.w2_init_scale > 0
        moved += int(((offset != 0) & active).sum())
        zero += int(((offset.abs() % 2 == 1) & active).sum())
        total += int(active.sum())
    return (moved / total, zero / total) if total else (0.0, 0.0)


def latent_names(model: nn.Module) -> tuple[str, ...]:
    """The names of the latent weights, for `params.Subset`: the latent stage trains these and the scales."""
    return tuple(sorted(f"{n}.weight" for n in linears(model)))


def check_shared_signs(model: nn.Module) -> None:
    """Every sign of every two-bit linear is +1 or −1, and under a scheme with shared signs every linear of one
    padded input width holds one sign vector. Checked when a run starts; the forward takes the signs as they are."""
    by_width: dict[int, tuple[str, torch.Tensor]] = {}
    for name, module in linears(model).items():
        if module.block is not None and bool((module.w2_signs.abs() != 1).any()):
            raise ValueError(f"{name}: expected one hard sign, +1 or -1, per input coordinate")
        if not module.scheme.shared_signs:
            continue
        first = by_width.setdefault(module.width, (name, module.w2_signs, module.sign_latent(), module))
        if not torch.equal(first[1], module.w2_signs) or first[2] is not module.sign_latent():
            raise ValueError(f"{name} and {first[0]} read an input of width {module.width} with different signs: the "
                             "scheme shares one sign vector per input width")
        mine, theirs = module._buffers.get("w2_angles"), first[3]._buffers.get("w2_angles")
        if ((mine is None) != (theirs is None) or (mine is not None and not torch.equal(mine, theirs))
                or module.trained_angles()[0] is not first[3].trained_angles()[0]):
            raise ValueError(f"{name} and {first[0]} read an input of width {module.width} with different rotations: "
                             "the scheme shares one basis per input width")


SHARED_SIGNS = "w2_shared_signs"  # the root module that holds a shared-sign scheme's latents, one vector per width


class SharedSigns(nn.Module):
    """The sign latents of a scheme that shares its signs: one trainable vector per padded input width, named by
    the width, read by every two-bit linear of that width. It is a child of the model's root, outside every layer:
    the linears hold a reference to it, not a copy, and its gradient is the sum of theirs."""

    def add(self, width: int, device: torch.device) -> None:
        self.register_parameter(str(width), nn.Parameter(torch.full((width,), SIGN_BOUND, device=device)))

    def latent(self, width: int) -> nn.Parameter:
        return self._parameters[str(width)]


def sign_latent_names(model: nn.Module) -> tuple[str, ...]:
    """The names of the sign latents, for `params.Subset`; empty while the signs are fixed."""
    names = []
    for name, module in model.named_modules():
        if isinstance(module, SharedSigns):
            names += [f"{name}.{width}" for width in module._parameters]
        elif isinstance(module, W2Linear) and "w2_sign_latent" in module._parameters:
            names.append(f"{name}.w2_sign_latent")
    return tuple(sorted(names))


def _sign_latents(model: nn.Module) -> list[nn.Parameter]:
    return [model.get_parameter(name) for name in sign_latent_names(model)]


def train_signs(model: nn.Module) -> tuple[str, ...]:
    """Give every sign of the model's rotated two-bit linears a trainable latent, and return the latents' names.

    A latent starts at +1, the stored sign unflipped; its sign is the flip. A scheme with its own signs per linear
    gets `w2_sign_latent` on each; a scheme with shared signs gets one vector per input width in `w2_shared_signs`
    at the model's root. Until a latent crosses zero the model's forward and every other gradient are what they
    were, to the bit. The latents' gradient is `_sign_gradient`. Do it before the optimizer is built, and in the
    latent stage: with held codes a flipped sign would be a change of basis under codes that do not follow."""
    sites = {name: module for name, module in linears(model).items() if module.block is not None}
    if not sites:
        raise ValueError("no two-bit linear in a rotated basis: there are no signs to train")
    if sign_latent_names(model):
        raise ValueError("the signs are already training")
    if any(module.offset_spec is not None for module in sites.values()):
        raise ValueError("trained signs on a grid with group offsets are not tested together: not built")
    turned = sorted(name for name, module in sites.items() if module.angles() is not None)
    if turned:
        raise ValueError(f"the signs' gradient is written for the Hadamard matrix, and {len(turned)} linears rotate "
                         f"by trained or stored angles (first: {turned[0]})")
    held = sorted(name for name, module in sites.items() if module.frozen)
    if held:
        raise ValueError(f"signs train with codes decided from the master, and {len(held)} linears hold theirs "
                         f"(first: {held[0]}): thaw first")
    check_shared_signs(model)
    holder = SharedSigns()
    for module in sites.values():
        if module.scheme.shared_signs:
            if str(module.width) not in holder._parameters:
                holder.add(module.width, module.weight.device)
            object.__setattr__(module, "_shared_signs", holder)  # not a child: one holder, at the root
        else:
            module.w2_sign_latent = nn.Parameter(torch.full((module.width,), SIGN_BOUND, device=module.weight.device))
    if holder._parameters:
        if hasattr(model, SHARED_SIGNS):
            raise ValueError(f"the model already has an attribute {SHARED_SIGNS!r}")
        model.add_module(SHARED_SIGNS, holder)
    return sign_latent_names(model)


@torch.no_grad()
def signs_flipped(model: nn.Module) -> tuple[int, int]:
    """How many signs differ from the stored ones, and how many are training (a shared vector counted once)."""
    latents = _sign_latents(model)
    return sum(int((latent < 0).sum()) for latent in latents), sum(latent.numel() for latent in latents)


@torch.no_grad()
def fix_signs(model: nn.Module) -> int:
    """Write the trained signs into the stored form and remove their latents: each master becomes the master in
    the basis of the signs in use, `w2_signs` those signs. Returns how many signs had flipped. The forward does
    not change by a bit — the stored master is the tensor the forward was already making — and the model is an
    ordinary two-bit model again, for `freeze`, an export or a saved student. An optimizer's moments for a master
    whose block held a flip are in the basis it left: this ends the signs' training, it is not a step of it."""
    flipped, _ = signs_flipped(model)
    for module in linears(model).values():
        flips = module._flips() if module.block is not None else None
        if flips is None:
            continue
        master = module._master(flips)
        if master is not module.weight:
            module.weight.copy_(master)
            module.w2_signs.mul_(flips.to(torch.int8))
        module._parameters.pop("w2_sign_latent", None)
        module.__dict__.pop("_shared_signs", None)
    for name, module in list(model.named_modules()):
        if isinstance(module, SharedSigns):
            parent, _, attr = name.rpartition(".")
            delattr(model.get_submodule(parent), attr)
    return flipped


class SharedAngles(nn.Module):
    """The trainable angles of a scheme that shares its signs: one set per padded input width, named by the
    width, read by every two-bit linear of that width, so that the rotation stays one change of basis of an
    activation however many projections read it. As `SharedSigns`, a child of the model's root that the linears
    refer to; its gradient is the sum of theirs. `reading` is what training the angles means."""

    def __init__(self, reading: str):
        super().__init__()
        self.reading = reading

    def add(self, width: int, start: torch.Tensor) -> None:
        self.register_parameter(str(width), nn.Parameter(start))

    def angles(self, width: int) -> nn.Parameter:
        return self._parameters[str(width)]


def angle_names(model: nn.Module) -> tuple[str, ...]:
    """The names of the rotations' trainable angles, for `params.Subset`; empty while the rotations are fixed."""
    names = []
    for name, module in model.named_modules():
        if isinstance(module, SharedAngles):
            names += [f"{name}.{width}" for width in module._parameters]
        elif isinstance(module, W2Linear):
            names += [f"{name}.{leaf}" for leaf in ANGLES.values() if leaf in module._parameters]
    return tuple(sorted(names))


def train_rotation(model: nn.Module, reading: str = "basis") -> tuple[str, ...]:
    """Give every rotated two-bit linear trainable butterfly angles (`_butterfly`), one set for the linear — every
    block of its input turns by the same matrix — and return their names. A scheme with its own signs per linear
    gets the angles on each linear; a scheme with shared signs gets one set per input width in a `SharedAngles`
    at the model's root (`SHARED_ANGLES`), which every linear of that width reads.

    The angles start where the linear's rotation is: at zero, the Hadamard matrix, or at its stored angles. Until
    an angle moves, the model's forward and every other gradient are what they were, to the bit. `reading` says
    what training them means:

      "basis"  The rotation chooses the basis the weight is rounded in. The master stays stored in the basis of
               the stored rotation and every forward takes it to the one in use, so the weight before rounding is
               the same function whatever the angles are: they enter through the rounding error alone. Their
               gradient is autograd's through that product and the weight's own surrogate, and it is zero where
               nothing is rounded.
      "layer"  The rotation is one more trained layer. The master stays where it is and the rotation turns under
               it, y = ŵ·R(θ)·x: a full-precision orthogonal mixing in front of the two-bit weight, which moves
               the function whether or not anything is rounded.

    Do it before the optimizer is built, and in the latent stage. Not together with trained signs."""
    if reading not in ANGLES:
        raise ValueError(f"unknown reading {reading!r} of a trained rotation; known: {sorted(ANGLES)}")
    sites = {name: module for name, module in linears(model).items() if module.block is not None}
    if not sites:
        raise ValueError("no two-bit linear in a rotated basis: there is no rotation to train")
    if angle_names(model):
        raise ValueError("the rotation is already training")
    if sign_latent_names(model):
        raise ValueError("the signs are training: fix them first (w2.fix_signs)")
    held = sorted(name for name, module in sites.items() if module.frozen)
    if held:
        raise ValueError(f"a rotation trains with codes decided from the master, and {len(held)} linears hold "
                         f"theirs (first: {held[0]}): thaw first")
    check_shared_signs(model)  # under shared signs, the linears of one width hold one set of stored angles
    holder = SharedAngles(reading)
    for module in sites.values():
        stored = module._buffers.get("w2_angles")
        start = torch.zeros(angle_shape(module.block), device=module.weight.device) if stored is None else stored.clone()
        if not module.scheme.shared_signs:
            module.register_parameter(ANGLES[reading], nn.Parameter(start))
            continue
        if str(module.width) not in holder._parameters:
            holder.add(module.width, start)
        object.__setattr__(module, "_shared_angles", holder)  # not a child: one holder, at the root
    if holder._parameters:
        if hasattr(model, SHARED_ANGLES[reading]):
            raise ValueError(f"the model already has an attribute {SHARED_ANGLES[reading]!r}")
        model.add_module(SHARED_ANGLES[reading], holder)
    return angle_names(model)


@torch.no_grad()
def rotation_moved(model: nn.Module) -> tuple[float, float]:
    """How far the rotations in use are from the Hadamard matrix, in radians: the largest angle in magnitude and
    the root mean square, over every angle of every two-bit linear that has angles — a set that the linears of
    one input width share counted once. (0.0, 0.0) with none."""
    angles = {(module.width if module.scheme.shared_signs else name): module.angles()
              for name, module in linears(model).items() if module.block is not None}
    angles = [a.detach().flatten().double().cpu() for a in angles.values() if a is not None]
    if not angles:
        return 0.0, 0.0
    every = torch.cat(angles)
    return float(every.abs().max()), float(every.square().mean().sqrt())


HELD_ROTATION = "w2_held_rotation"  # on a linear's instance, not in its state: see `hold_rotation`
HELD_PRODUCT = "w2_held_product"  # how a held rotation's product is taken, where not in full fp32: see `hold_rotation`
# A held rotation's product: in full fp32 (the default, the rotation to fp32 rounding), or, by a reader's choice, on
# the tensor cores: "tf32" (fp32 operands, ten bits of mantissa in the product) or "bf16" (operands and matrix in bf16).
# Either rounds every activation it turns by far more than fp32 does: the text drawn is another sample.
ROTATION_PRODUCTS = ("fp32", "tf32", "bf16")


def _angles_mark(angles: torch.Tensor | None):
    """What tells one state of a set of angles from the next without reading them: where their numbers are and how
    often they were written in place. A load into the same tensor, an optimizer's step and a new tensor all change it."""
    return None if angles is None else (angles.data_ptr(), angles._version)


@torch.no_grad()
def hold_rotation(model: nn.Module, product: str = "fp32") -> int:
    """For a model that only reads from here on (a writer's copy of a student; never a trainer's): every rotated
    two-bit linear keeps its block's rotation as one matrix, `_butterfly` of the angles in use (the Hadamard matrix
    where there are none), and its forward turns the activation by one product with it (`_turned`) in place of
    the transform's stages. A block of 1,024 goes through ten stages of a dozen small operations each, in every
    linear, at every token a model writes: on a model of hundreds of linears, tens of thousands of operations on
    a few numbers each, which is most of the time of a forward that reads one position.

    What takes the stored master to the basis in use is read once here too, so the weight the forward makes, or
    holds, is the weight it made before. For a block narrow enough that a trained rotation is a matrix product
    already (`Scheme.products_to`) the rotated activation is that product's own, to the bit. For a wider block, and for
    the fixed Hadamard rotation of any block, the product sums a block's terms in another order than the stages
    do: the rotated activation is the staged one to fp32 rounding, not to the bit. That is why this is a reader's
    choice and not the forward's own.

    The matrix is that of the angles as they are now. A forward that finds them changed since (written in place,
    loaded again, replaced) refuses: hold again. Refused while signs train, and where fp32 matrix products are
    allowed less than fp32's own precision (TF32 keeps ten bits of mantissa: far more than a reordering).
    Returns the number of matrices made: linears whose angles hold the same numbers share one (a block of 1,024
    is 4 MB). `release_rotation` undoes it.

    `product` (ROTATION_PRODUCTS) is a reader's choice of how the product is taken: "fp32" as above; "tf32" or
    "bf16" on the tensor cores, rounding each turned activation to that precision. The process's own fp32 products
    stay at full precision either way: only this product is taken in less."""
    if product not in ROTATION_PRODUCTS:
        raise ValueError(f"a held rotation's product is one of {ROTATION_PRODUCTS}, not {product!r}")
    _full_fp32()
    made: dict = {}
    for module in linears(model).values():
        if module.block is None or module.table:
            continue
        if module.sign_latent() is not None:
            raise ValueError("the signs are training, and a held rotation is one with fixed signs (w2.fix_signs first)")
        angles = module.angles()
        # Shared by their numbers, not by the tensor that holds them: stored angles are a buffer on every linear.
        digest = None if angles is None else hashlib.sha256(angles.detach().float().cpu().numpy().tobytes()).hexdigest()
        key = (module.block, module.w2_signs.device, digest)
        if key not in made:
            start = (torch.zeros(angle_shape(module.block), device=module.w2_signs.device) if angles is None
                     else angles.detach().float())
            with torch.autocast(start.device.type, enabled=False):  # fp32 under any compute contract
                made[key] = _butterfly(start, module.block)
        turn, moved = module._turn()
        matrix = made[key].to(torch.bfloat16) if product == "bf16" else made[key]
        module.__dict__[HELD_ROTATION] = (matrix, None if turn is None else turn.detach(), moved, _angles_mark(angles))
        if product == "fp32":
            module.__dict__.pop(HELD_PRODUCT, None)
        else:
            module.__dict__[HELD_PRODUCT] = product
    return len(made)


def release_rotation(model: nn.Module) -> None:
    """Back to the rotation the forward takes itself, stage by stage (`hold_rotation`)."""
    for module in linears(model).values():
        module.__dict__.pop(HELD_ROTATION, None)
        module.__dict__.pop(HELD_PRODUCT, None)


@torch.no_grad()
def fix_rotation(model: nn.Module) -> int:
    """Write the trained rotations into the stored form and remove the trainable angles: where they trained as a
    basis each master becomes the master in the basis in use, and `w2_angles` holds the angles — no buffer where
    every angle is zero, the Hadamard matrix; shared angles are stored on every linear that read them, as shared
    signs are. Returns how many linears keep stored angles. The forward does not
    change by a bit: the stored master is the tensor the forward was already making. As `fix_signs`, this ends
    the rotation's training: an optimizer's moments for a moved master are in the basis it left."""
    for module in linears(model).values():
        trained, reading = module.trained_angles()
        if trained is None:
            continue
        turn = module._turn_now()
        if turn is not None:  # as a basis, and moved: the master goes to the basis in use
            module.weight.copy_(module._master(None, turn))
        module._parameters.pop(ANGLES[reading], None)
        module.__dict__.pop("_shared_angles", None)
        module._buffers.pop("w2_angles", None)
        if bool(trained.any()):
            module.register_buffer("w2_angles", trained.detach().clone())
    for name, module in list(model.named_modules()):
        if isinstance(module, SharedAngles):
            parent, _, attr = name.rpartition(".")
            delattr(model.get_submodule(parent), attr)
    return sum("w2_angles" in module._buffers for module in linears(model).values())


def rebuild_rotation(model: nn.Module, names: Sequence[str]) -> None:
    """The rotation tensors an artifact carries, as placeholders for a strict load to fill (checkpoint.load): the
    stored angles of the linears that have them and, where the artifact was saved while a rotation trained, the
    trainable angles in the reading their name says."""
    names, sites = set(names), linears(model)
    for site, module in sites.items():
        if f"{site}.w2_angles" in names:
            module.register_buffer("w2_angles", torch.zeros(angle_shape(module.block), device=module.weight.device))
    readings = {reading for reading, leaf in ANGLES.items() if any(name.endswith(f".{leaf}") for name in names)}
    readings |= {reading for reading, root in SHARED_ANGLES.items() if any(name.startswith(f"{root}.") for name in names)}
    if len(readings) > 1:
        raise ValueError(f"an artifact's rotation trains in one reading, and this one names {sorted(readings)}")
    if readings:
        train_rotation(model, readings.pop())


def _replace(model: nn.Module, names: Sequence[str], scheme: Scheme, seed: int, fit: bool,
             signs: Mapping[int, torch.Tensor] | None = None, frozen: Sequence[str] = (),
             offsets: str = "zero") -> tuple[str, ...]:
    """Resolve and build every replacement before the model changes: a name that fails leaves it as it was."""
    names = tuple(names)
    if not names or any(not isinstance(n, str) or not n for n in names) or len(set(names)) != len(names):
        raise ValueError("two-bit linears are named by nonempty, unique module names")
    modules = dict(model.named_modules())
    wrong = sorted(n for n in names if type(modules.get(n)) is not nn.Linear)
    if wrong:
        raise KeyError(f"not an nn.Linear in the model (missing, or already replaced): {wrong}")
    if not isinstance(scheme, Scheme):
        raise TypeError("install takes a w2.Scheme: the contract's (params.contract(name).w2)")
    if signs is not None and not scheme.shared_signs:
        raise ValueError("explicit signs are one vector per input width: a scheme with shared signs")
    prepared = {}
    for name in names:
        base = modules[name]
        width = scheme.layout(base.in_features)[0]
        if scheme.block is None:
            site_signs = None
        elif signs is not None:
            if width not in signs:
                raise KeyError(f"no sign vector for input width {width} ({name}); given: {sorted(signs)}")
            site_signs = signs[width]
        else:  # from the seed and the width, or the seed and the site's name: independent of which other sites exist
            salt = width if scheme.shared_signs else zlib.crc32(name.encode())
            site_signs = seeded_signs(width, seed * 1_000_003 + salt)
        prepared[name] = W2Linear(base, scheme, site_signs, fit=fit, frozen=name in frozen,
                                  offsets=offsets).train(base.training)
    for name, module in prepared.items():
        parent, _, attr = name.rpartition(".")
        setattr(model.get_submodule(parent), attr, module)
    return scale_names(model)


def install(model: nn.Module, names: Sequence[str], scheme: Scheme, *, seed: int = 0,
            signs: Mapping[int, torch.Tensor] | None = None, offsets: str = "zero") -> tuple[str, ...]:
    """Replace each named nn.Linear by a W2Linear on `scheme`'s grid and in its basis, its scales fitted to its
    weight, and return the names of the scale parameters. Do it before the optimizer is built: the scales are new
    parameters, and under a transform so is the master. A linear with a bias keeps it, in fp32. `signs` gives a
    shared-sign scheme its vectors, by padded input width, instead of drawing them from the seed. On a grid with
    group offsets they start at "zero" — the grid without offsets, to the bit — or are "fit" to the weight
    (`fit_offsets`)."""
    return _replace(model, names, scheme, seed, True, signs, offsets=offsets)


def rebuild(model: nn.Module, names: Sequence[str], scheme: Scheme, *, frozen: Sequence[str] = ()) -> tuple[str, ...]:
    """The same graph with nothing fitted, for a strict load to fill: an artifact carries the master in its basis,
    the scales, the signs and, for the linears named in `frozen`, the held codes (checkpoint.load)."""
    widths = {scheme.layout(m.in_features)[0] for n, m in model.named_modules()
              if n in set(names) and isinstance(m, nn.Linear)}
    placeholder = {width: torch.ones(width, dtype=torch.int8) for width in widths}
    return _replace(model, names, scheme, 0, False, placeholder if scheme.shared_signs else None, frozen)


def _lookup(table: W2Linear, ids: torch.Tensor, padding_idx: int | None) -> torch.Tensor:
    """Rows `ids` of the table's hard weight, [..., in_features], made for those rows alone: what
    `table.hard_weight()[ids]` is, value and gradient, without the table-sized weight in between."""
    rows, group, grid = ids.reshape(-1), table.grid.group, table.grid
    init, rho = table.w2_init_scale[rows], table.w2_rho[rows]
    active = init > 0
    s = _scale(torch.where(active, init, 1.0), rho)[..., None]
    if table.frozen:
        q = _value(table.w2_codes[rows].unflatten(1, (-1, group)).to(s.dtype), grid)
    else:
        q = _levels(table.weight[rows].unflatten(1, (-1, group)), s, grid)
    hard = torch.where(active[..., None], s * q, 0.0).flatten(1)[:, :table.in_features]
    if padding_idx is not None:  # as nn.Embedding: the padding row is looked up and never trained
        hard = torch.where((rows == padding_idx)[:, None], hard.detach(), hard)
    return hard.reshape(*ids.shape, table.in_features)


class GridEmbedding(W2Linear):
    """An Embedding whose rows are on a grid in every lookup. It is a W2Linear in everything but its forward: the
    table is [rows, width], a master with one scale per group along a row, the same two stages, the same names
    under the module (`weight`, `w2_rho`, `w2_init_scale`). No transform: a row is looked up, not multiplied."""

    table = True

    def __init__(self, base: nn.Embedding, scheme: Scheme, *, fit: bool = True, frozen: bool = False):
        if type(base) is not nn.Embedding:
            raise TypeError(f"a grid embedding replaces an nn.Embedding, got {type(base).__name__}")
        if not isinstance(scheme, Scheme) or scheme.block is not None:
            raise ValueError("a vocabulary table takes a scheme with no transform")
        shell = nn.Linear(1, 1, bias=False)  # the table seen as a linear's weight, [out = rows, in = width]
        shell.in_features, shell.out_features, shell.weight = base.embedding_dim, base.num_embeddings, base.weight
        super().__init__(shell, scheme, None, fit=fit, frozen=frozen)
        self.num_embeddings, self.embedding_dim, self.padding_idx = base.num_embeddings, base.embedding_dim, base.padding_idx

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return _lookup(self, ids, self.padding_idx)


class TiedEmbedding(nn.Module):
    """The input table of a model that ties it to its output head: the head's hard weight, looked up. One table,
    one set of codes and scales, all of them the head's; this module holds the shared parameter under its own
    name, as a tied model does, and nothing else."""

    def __init__(self, base: nn.Embedding, head: W2Linear):
        super().__init__()
        if type(base) is not nn.Embedding or not isinstance(head, W2Linear) or not head.table:
            raise TypeError("a tied embedding takes the nn.Embedding it replaces and the head's table")
        if (base.num_embeddings, base.embedding_dim) != (head.out_features, head.in_features):
            raise ValueError("the embedding and the head it is tied to are not one table")
        self.weight = head.weight
        object.__setattr__(self, "_head", head)  # not a child: its state is saved once, under the head's names
        self.num_embeddings, self.embedding_dim, self.padding_idx = base.num_embeddings, base.embedding_dim, base.padding_idx

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return _lookup(self._head, ids, self.padding_idx)


def _replace_tables(model: nn.Module, embedding: str, head: str, scheme: Scheme, fit: bool,
                    frozen: Sequence[str]) -> tuple[str, ...]:
    old_embedding, old_head = model.get_submodule(embedding), model.get_submodule(head)
    if type(old_embedding) is not nn.Embedding or type(old_head) is not nn.Linear:
        raise KeyError(f"{embedding} is not an nn.Embedding or {head} not an nn.Linear (missing, or already replaced)")
    if not isinstance(scheme, Scheme) or scheme.block is not None:
        raise ValueError("a vocabulary table takes a scheme with no transform")
    tied = old_head.weight is old_embedding.weight
    new_head = W2Linear(old_head, scheme, None, fit=fit, frozen=head in frozen).train(old_head.training)
    new_head.table = True
    new_embedding = (TiedEmbedding(old_embedding, new_head) if tied else
                     GridEmbedding(old_embedding, scheme, fit=fit, frozen=embedding in frozen))
    for name, module in ((head, new_head), (embedding, new_embedding.train(old_embedding.training))):
        parent, _, attr = name.rpartition(".")
        setattr(model.get_submodule(parent), attr, module)
    return table_scale_names(model)


def install_tables(model: nn.Module, embedding: str, head: str, scheme: Scheme = V4) -> tuple[str, ...]:
    """Put the two vocabulary tables on `scheme`'s grid: the output head becomes a W2Linear and the input
    embedding a GridEmbedding, each with scales fitted to its rows; where the model ties them there is one table,
    the head's, and the embedding looks its rows up. Returns the names of the scale parameters. As `install`:
    before the optimizer is built."""
    return _replace_tables(model, embedding, head, scheme, True, ())


def rebuild_tables(model: nn.Module, embedding: str, head: str, scheme: Scheme = V4, *,
                   frozen: Sequence[str] = ()) -> tuple[str, ...]:
    """The same graph with nothing fitted, for a strict load to fill (checkpoint.load)."""
    return _replace_tables(model, embedding, head, scheme, False, frozen)


@torch.no_grad()
def dense_weight(module: W2Linear, on: str | torch.device | None = None) -> torch.Tensor:
    """The fp32 weight [out, in] of the plain linear that computes what the module computes: the hard weight taken
    back to the module's own input, row by row — `(ŵ·H)·D`, the inverse of the rotation the forward applies to the
    activation — and cut to the input width, since the columns past it only ever multiply the zero padding.
    Without a transform it is the hard weight itself. Under one, its values are sums of grid values and no
    longer on the grid: equal as a function to fp32 rounding, not the two-bit weight in another layout. The sums
    are taken in float64 on the host and rounded to fp32 once, not once a stage. A linear with butterfly angles
    is taken back by its own rotation, `(ŵ·Bᵀ)·D`. `on`: where the float64 sums are taken (default the host; a
    card that computes in float64 takes a 27B's in seconds where the host takes minutes; the same sums)."""
    hard = module.fast_weight()
    if module.block is not None:
        on = "cpu" if on is None else on
        wide, signs, angles = hard.to(on, torch.float64), module.signs().to(on), module.angles()
        if angles is None:
            wide = signed_fwht_inverse(wide, signs, module.block)
        elif module.block <= module.scheme.products_to:  # `(ŵ·Bᵀ)·D`: the inverse of a rotation is its transpose
            matrix = _butterfly(angles.detach().to(on, torch.float64), module.block)
            wide = _turned(wide, matrix.T, module.block) * signs
        else:  # the same, stage by stage
            wide = _staged(wide, angles.detach().to(on, torch.float64), module.block, reverse=True, owned=True) * signs
        hard = wide.to(hard.device, torch.float32)
    return hard[:, :module.in_features].contiguous()


@torch.no_grad()
def to_plain(model: nn.Module, on: str | torch.device | None = None) -> tuple[str, ...]:
    """Replace every two-bit linear by the nn.Linear holding its `dense_weight` (and its bias), in place, and
    return their names. What is left is the plain model — Hugging Face's parameter names, no two-bit tensor — that
    computes what the two-bit model computed, for anything that reads 16-bit weights. The masters, the scales and
    the codes are gone: this is an export, not a stage a run comes back from. `on`: as `dense_weight`'s."""
    fix_signs(model)  # trained signs go out as the signs they are
    fix_rotation(model)  # and a trained rotation as the rotation it is
    names = tuple(linears(model)) + tuple(tables(model))
    made: dict[int, nn.Parameter] = {}  # by the module replaced: a tied embedding takes its head's new weight
    for name in names:
        module = model.get_submodule(name)
        weight = nn.Parameter(dense_weight(module, on), requires_grad=module.weight.requires_grad)
        if isinstance(module, GridEmbedding):
            plain = nn.Embedding(1, 1, padding_idx=None, device=weight.device)
            plain.num_embeddings, plain.embedding_dim, plain.padding_idx = module.num_embeddings, module.embedding_dim, module.padding_idx
        else:
            plain = torch.nn.utils.skip_init(nn.Linear, 1, 1, bias=module.bias is not None, device=weight.device)
            plain.in_features, plain.out_features, plain.bias = module.in_features, module.out_features, module.bias
        plain.weight = made[id(module)] = weight
        parent, _, attr = name.rpartition(".")
        setattr(model.get_submodule(parent), attr, plain.train(module.training))
    for name, module in list(model.named_modules()):
        if isinstance(module, TiedEmbedding):
            plain = nn.Embedding(1, 1, padding_idx=None, device=module.weight.device)
            plain.num_embeddings, plain.embedding_dim, plain.padding_idx = module.num_embeddings, module.embedding_dim, module.padding_idx
            plain.weight = made[id(module._head)]
            parent, _, attr = name.rpartition(".")
            setattr(model.get_submodule(parent), attr, plain.train(module.training))
    return names


@torch.no_grad()
def export(module: W2Linear) -> Packed:
    """The codes and FP16 scales the module's forward is using now: `decode(export(m))` is `m.hard_weight()`.
    The ten-byte format is the four-level grid's; the ternary grid has no export here yet."""
    if module.grid is not W2:
        raise ValueError(f"the packed format is the four-level grid's; this linear is on {module.grid.name!r}")
    if module.offset_spec is not None:
        raise ValueError("the packed format has no place for a group's offset; this linear's grid has them")
    if module.angles() is not None:
        raise ValueError("the packed format's rotation is the Hadamard matrix; this linear rotates by angles")
    scales = module.scales()
    ids = module.codes().unflatten(1, (-1, GROUP))
    return Packed(pack_codes(ids).flatten(1).cpu(), scales.to(torch.float16).cpu(), module.in_features)
