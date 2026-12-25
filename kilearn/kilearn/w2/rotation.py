"""The input basis past the fixed transform: trained signs (`_reflect`, `_sign_gradient`), the butterfly
rotation and its trained angles (`butterfly`, `_Turn`, `_TurnStaged`, the stages), and what a reader's held
rotation is kept under (`HELD_ROTATION`, `HELD_PRODUCT`).

Part of `kilearn.w2`, which exports its names; this module exports none of its own."""

from __future__ import annotations

from typing import NamedTuple

import torch

from kilearn.w2.codec import _fwht

__all__: list[str] = []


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
            back = _fwht(gradient, ctx.block) if ctx.hadamard else _product(flat, matrix.T).view_as(gradient)
            to_x = (back * ctx.signs).to(ctx.dtype)
        if ctx.needs_input_grad[2]:
            to_matrix = _product(matrix, _product(rotated.float().reshape(-1, ctx.block).T, flat))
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
        return _product(t.reshape(-1, block), turn).view_as(t)


_SPLIT = [False]  # see `split_products`
SPLIT_CHUNK = 65536  # rows, or terms of the sum, a split product takes at a time: bounds what its parts hold


def split_products(enabled: bool = True) -> bool:
    """Take the rotation's fp32 products (the activation's turn, the master's, and both of their gradients) on
    the tensor cores, each factor split into three bf16 parts, and return the setting it replaces. Off by
    default, and process-wide, as torch's own matmul settings are.

    Under 'highest' precision (`_full_fp32`) a GB200 takes an fp32 product on its CUDA cores, about a fifteenth
    of its bf16 rate. Here a = a₀ + a₁ + a₂, each part bf16 and each the bf16 rounding of what the ones before it
    leave, so the three hold a's 24 bits of mantissa; a·b is the six products aᵢ·bⱼ with i + j ≤ 2, smallest
    first, each a bf16 product with fp32 accumulation and an fp32 result. The three left out are below fp32's
    rounding of the sum. So it agrees with the fp32 product to fp32 rounding, not to the bit: a different sum of
    the same terms. TF32 is still refused: it keeps ten bits. Nothing it changes is in a checkpoint or record."""
    before, _SPLIT[0] = _SPLIT[0], bool(enabled)
    return before


def _product(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a·b for two fp32 matrices: in full fp32, or as `split_products` takes it."""
    if (not _SPLIT[0] or a.dtype != torch.float32 or b.dtype != torch.float32
            or (torch.is_grad_enabled() and (a.requires_grad or b.requires_grad))):
        return a @ b  # a product in a graph keeps autograd's own: the split parts' product has no derivative
    rows, terms = a.shape
    if rows > SPLIT_CHUNK and rows >= terms:  # an activation's turn: a row at a time is a row of the result
        out = a.new_empty(rows, b.shape[1])
        parts = _split3(b)
        for first in range(0, rows, SPLIT_CHUNK):
            out[first:first + SPLIT_CHUNK] = _split_sum(_split3(a[first:first + SPLIT_CHUNK]), parts)
        return out
    if terms > SPLIT_CHUNK:  # a gradient summed over every row: the sum taken a chunk of terms at a time
        out = None
        for first in range(0, terms, SPLIT_CHUNK):
            part = _split_sum(_split3(a[:, first:first + SPLIT_CHUNK]), _split3(b[first:first + SPLIT_CHUNK]))
            out = part if out is None else out.add_(part)
        return out
    return _split_sum(_split3(a), _split3(b))


def _split3(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Three bf16 parts whose sum is x to fp32's precision: each the bf16 rounding of what the ones before leave."""
    high = x.to(torch.bfloat16)
    rest = x - high.float()
    middle = rest.to(torch.bfloat16)
    return high, middle, rest.sub_(middle.float()).to(torch.bfloat16)


def _split_sum(a: tuple, b: tuple) -> torch.Tensor:
    """Σ aᵢ·bⱼ over i + j ≤ 2, the smallest terms first, in fp32."""
    out = _bf16_product(a[2], b[0])
    for i, j in ((1, 1), (0, 2), (1, 0), (0, 1), (0, 0)):
        out.add_(_bf16_product(a[i], b[j]))
    return out


def _bf16_product(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """A product of bf16 matrices, accumulated and returned in fp32: on the tensor cores on a GPU, with no
    reduction taken in bf16; on the CPU, which has no such product, the same exact bf16 values multiplied in fp32."""
    if not a.is_cuda:
        return a.float() @ b.float()
    settings = torch.backends.cuda.matmul
    before = settings.allow_bf16_reduced_precision_reduction
    settings.allow_bf16_reduced_precision_reduction = False
    try:
        return torch.mm(a, b, out_dtype=torch.float32)
    finally:
        settings.allow_bf16_reduced_precision_reduction = before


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
    for a matrix, the pair (stored angles or None, angles in use) for a wide one, taken stage by stage, or the
    two rotations' factors (`Factored`) on a fused linear."""
    if isinstance(turn, Factored):
        first, second = (turn.packed, turn.stored) if back else (turn.stored, turn.packed)
        return _factored(_factored(t, first, block, back=True), second, block)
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


# --- the rotation as two factors: a fused linear's (`fuse`) --------------------------------------------------------
#
# A block of 2^k is cut as b = b1·b2, its index i = h·b1 + l (h < b2, l < b1). The stages of stride below b1 mix
# coordinates of one sub-block h, each sub-block by its own angles; the stages from b1 up mix one lane l across the
# sub-blocks. So B(θ) = L·H / √b with L block-diagonal over h (b2 matrices of b1 × b1) and H the same over l
# (b1 matrices of b2 × b2): the product with B is two batched products of width 32 at a block of 1,024, 128
# multiplications a coordinate in place of 2,048, every stage still in fp32. It sums a block's terms in another
# order than the matrix or the stages do, so it agrees with both to fp32 rounding. Each unscaled stage is √2 times
# an orthogonal mix, so L·Lᵀ = b1·I and H·Hᵀ = b2·I: the backward pass undoes a factor by its transpose and keeps
# nothing of the forward but what the product after it keeps already.

FUSED = "w2_fused"  # on a linear's instance, not in its state: see `fuse`
FACTORS = "w2_factors"  # a forward's factors, on the holder of the angles (a linear or its SharedAngles): see `fuse`


def factor_split(block: int) -> tuple[int, int, int]:
    """(b1, b2, k1): a block of 2^k cut into sub-blocks of b1 = 2^k1, k1 = ⌊k/2⌋, and b2 of them."""
    k = block.bit_length() - 1
    return 1 << (k // 2), block >> (k // 2), k // 2


def _stage(y: torch.Tensor, theta: torch.Tensor, stride: int) -> torch.Tensor:
    """`_mix_stage` out of place and in the graph of the angles: one stage on the rows of `y`, one block wide."""
    pairs = y.unflatten(-1, (-1, 2, stride))
    a, b = pairs[..., 0, :], pairs[..., 1, :]
    theta = theta.view(-1, stride)
    cos, sin = theta.cos(), theta.sin()
    p, m = cos + sin, cos - sin
    return torch.stack((p * a + m * b, m * a - p * b), dim=-2).flatten(-3)


def factors(angles: torch.Tensor, block: int) -> torch.Tensor:
    """The two factors of `butterfly(angles, block)`, unscaled, packed in one vector: L [b2, b1, b1] (L[h] the
    first k1 stages on sub-block h, a row vector on its left) then H [b1, b2, b2] (H[l] the other stages on lane
    l). Made by the stages themselves on rows of the identity, so a zero angle is an exact (a + b, a − b) as in
    every other form; differentiable, in the dtype of `angles`."""
    if tuple(angles.shape) != angle_shape(block):
        raise ValueError(f"a block of {block} takes angles {list(angle_shape(block))}, got {list(angles.shape)}")
    b1, b2, k1 = factor_split(block)
    with torch.autocast(angles.device.type, enabled=False):
        low = torch.eye(b1, dtype=angles.dtype, device=angles.device).repeat(1, b2)  # [r, h·b1 + l] = δ(l, r)
        for k in range(k1):
            low = _stage(low, angles[k], 1 << k)
        high = torch.eye(b2, dtype=angles.dtype, device=angles.device).repeat_interleave(b1, dim=1)  # δ(h, r)
        for k in range(k1, len(angles)):
            high = _stage(high, angles[k], 1 << k)
        return torch.cat((low.view(b1, b2, b1).transpose(0, 1).flatten(), high.view(b2, b2, b1).permute(2, 0, 1).flatten()))


def _unpacked(packed: torch.Tensor, block: int) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    b1, b2, _ = factor_split(block)
    return packed[: b2 * b1 * b1].view(b2, b1, b1), packed[b2 * b1 * b1:].view(b1, b2, b2), b1, b2


def _factored(t: torch.Tensor, packed: torch.Tensor, block: int, *, back: bool = False) -> torch.Tensor:
    """t·B along the last dimension, block by block, or t·Bᵀ with `back`, B the rotation whose factors are
    `packed` (`factors`). fp32 under any compute contract; no graph of its own (the callers' backward passes
    take the factors' gradient, `_factored_back`)."""
    low, high, b1, b2 = _unpacked(packed, block)
    with torch.autocast(t.device.type, enabled=False):
        x = t.reshape(-1, b2, b1)
        if back:  # t·Hᵀ·Lᵀ
            x = torch.einsum("nhl,lrh->nrl", x, high)
            x = torch.einsum("nhl,hrl->nhr", x, low)
        else:  # t·L·H
            x = torch.einsum("nhr,hrl->nhl", x, low)
            x = torch.einsum("nrl,lrh->nhl", x, high)
        return x.reshape(t.shape).div_(block ** 0.5)


@torch.no_grad()
def _factored_back(value: torch.Tensor, gradient: torch.Tensor, packed: torch.Tensor,
                   block: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The backward pass of `value = t·B`, B from its factors: dL/d(the factors), summed over every block of every
    row, packed as `factors` packs them, and dL/dt = gradient·Bᵀ, from the output and its gradient alone. The
    input of each factor is had back from its output by the factor's transpose (L·Lᵀ = b1·I, H·Hᵀ = b2·I)."""
    low, high, b1, b2 = _unpacked(packed, block)
    root = block ** 0.5
    with torch.autocast(value.device.type, enabled=False):
        g = gradient.to(packed.dtype).reshape(-1, b2, b1) / root  # dL/d(t·L·H), before the scale
        y = torch.einsum("nhl,lrh->nrl", value.to(packed.dtype).reshape(-1, b2, b1), high).mul_(root / b2)  # t·L
        to_high = torch.einsum("nrl,nhl->lrh", y, g)
        g = torch.einsum("nhl,lrh->nrl", g, high)  # dL/d(t·L)
        t = torch.einsum("nhl,hrl->nhr", y, low).div_(b1)
        to_low = torch.einsum("nhr,nhl->hrl", t, g)
        back = torch.einsum("nhl,hrl->nhr", g, low).reshape(gradient.shape)
    return torch.cat((to_low.flatten(), to_high.flatten())), back


class Factored(NamedTuple):
    """A fused linear's turn of its master (`_rebased`): the factors of the stored rotation (of the Hadamard
    matrix where none is stored) and of the one in use, as values."""
    stored: torch.Tensor
    packed: torch.Tensor


_HADAMARD_FACTORS: dict = {}  # (block, device) → the Hadamard matrix's factors: every angle zero, exact ±1 entries


def _stored_factors(stored: torch.Tensor | None, block: int, device: torch.device) -> torch.Tensor:
    """The factors of the stored rotation, a value: the stored angles', or the Hadamard matrix's, kept once."""
    if stored is not None:
        return factors(stored.detach().float(), block)
    key = (block, str(device))
    if key not in _HADAMARD_FACTORS:
        _HADAMARD_FACTORS[key] = factors(torch.zeros(angle_shape(block), device=device), block)
    return _HADAMARD_FACTORS[key]


class _FactoredTurn(torch.autograd.Function):
    """`_Turn` with the rotation as its two factors (`factors`) in place of its matrix, and the factors' gradient
    in place of the matrix's. Like `_Turn` it keeps no activation: the factors' gradient is taken from the rotated
    activation the product that follows keeps (`box`), or alone from its own output. For angles that have moved:
    at the Hadamard matrix `_Turn`'s own pass gives the old transform's values to the bit."""

    @staticmethod
    def forward(ctx, x, signs, packed, block, box):
        _full_fp32()
        ctx.signs, ctx.block, ctx.box, ctx.dtype = signs, block, box, x.dtype
        out = _factored(x.float() * signs, packed, block)
        ctx.save_for_backward(packed, *((out,) if box is None and ctx.needs_input_grad[2] else ()))
        return out

    @staticmethod
    @torch.no_grad()
    def backward(ctx, gradient):
        packed, *own = ctx.saved_tensors
        to_x = to_packed = None
        if ctx.needs_input_grad[2]:
            rotated = own[0] if own else ctx.box.pop("rotated", None)
            to_packed, back = _factored_back(rotated, gradient, packed, ctx.block)
        elif ctx.needs_input_grad[0]:
            back = _factored(gradient.float(), packed, ctx.block, back=True)
        if ctx.needs_input_grad[0]:
            to_x = (back * ctx.signs).to(ctx.dtype)
        return to_x, None, to_packed, None, None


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
