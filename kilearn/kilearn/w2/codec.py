"""The batched codec: the reference's rule on tensors. The signed Hadamard transform, the scale fit and the
groups' offsets, the code words and their bytes, and what a loader that holds only the stored arrays computes
(`linear`).

Part of `kilearn.w2`, which exports its names; this module exports none of its own."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from kilearn.w2.grid import FP16_MAX, FP16_TINY, GROUP, Grid, W2, padded_width

__all__: list[str] = []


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


def _host_float64(t: torch.Tensor) -> torch.Tensor:
    """`t` on the host in float64: moved first, then cast there. One `.to("cpu", torch.float64)` of a tensor on MPS
    returns wrong values in torch 2.14 (some of them 0, no error), where the move and then the cast are right; and
    MPS holds no float64, so the cast cannot come first either."""
    return t.cpu().to(torch.float64)


def _float64(t: torch.Tensor) -> torch.Tensor:
    """`t` in float64 where it is, or on the host if it is on MPS, which holds no float64 (`_host_float64`): a sum
    or a statistic reduced in float64 on any device."""
    return _host_float64(t) if t.device.type == "mps" else t.double()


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
    w = _host_float64(groups.detach())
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
        w = _host_float64(groups[start:start + chunk].detach())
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
