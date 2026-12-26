"""The hard forward: a group's scale, level and offset as a forward takes them, with their surrogate gradients
(`hard_w2`), and the one operation a two-bit linear's product is (`_HardLinear`).

Part of `kilearn.w2`, which exports its names; this module exports none of its own."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from kilearn.w2.grid import FP16_MAX, FP16_TINY, Grid, W2
from kilearn.w2.codec import _fwht, _ids, _value
from kilearn.w2.rotation import (SIGN_BOUND, Factored, _factored, _factored_back, _product, _rebased, _reflect,
                                 _sign_gradient, _staged, _staged_back)

__all__: list[str] = []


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
        # A fused linear's factors are kept whether or not the rotation has moved: the angles' gradient goes through them.
        ctx.factors = module._turn_value(turn) if turn is not None and turn.dim() == 1 else None
        ctx.turn = (ctx.factors if ctx.factors is not None else module._turn_value(turn)) if moved else None
        ctx.angles = (None if turn is None or ctx.factors is not None or module.block <= module.scheme.products_to
                      else turn.detach().clone())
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
                    if needs_turn and ctx.factors is not None:  # a fused linear: the factors' gradient, and Bᵀ undone
                        value = master if shift is None else master + shift  # the weight in the basis in use
                        to_turn, back = _factored_back(value, to_master, ctx.factors.packed, module.block)
                    elif needs_turn and ctx.angles is None:
                        # that master is the stored weight times the matrix: dL/dT = Σ Wᵀ·(dL/dM·T)
                        stored = module.weight if shift is None else module.weight + shift
                        to_turn = _product(stored.reshape(-1, module.block).T, to_master.reshape(-1, module.block))
                    elif needs_turn:  # a wide block: the angles' own gradient, back through the stages
                        value = master if shift is None else master + shift  # the weight in the basis in use
                        value = value.clone() if value is module.weight else value  # the stored tensor is not overwritten
                        to_turn, back = _staged_back(value, to_master.clone(), ctx.angles, module.block)
                    in_use = to_master
                    if not (needs_master or recentred):
                        to_master = None
                    elif flips is not None:  # the stored master is in the basis of the stored signs
                        to_master = _reflect(to_master, flips, module.block)
                    elif isinstance(turn, Factored) and back is not None:  # in the stored rotation's: B_s applied
                        to_master = _factored(back, turn.stored, module.block)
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
