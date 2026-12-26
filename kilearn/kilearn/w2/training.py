"""A model's two-bit linears by name, the names a run trains (`params.Subset`), and what trains or holds
their basis: trained signs (`train_signs`, `fix_signs`), trained rotations (`train_rotation`, `fix_rotation`) and a
reader's held rotation (`hold_rotation`).

Part of `kilearn.w2`, which exports its names; this module exports none of its own."""

from __future__ import annotations

import hashlib
from typing import Sequence

import torch
from torch import nn

from kilearn.w2.rotation import (ANGLES, FACTORS, FUSED, HELD_PRODUCT, HELD_ROTATION, ROTATION_PRODUCTS, SHARED_ANGLES,
                                 SIGN_BOUND, _angles_mark, _butterfly, _full_fp32, angle_shape, factors)
from kilearn.w2.layer import W2Linear

__all__: list[str] = []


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
    angles = [a.detach().flatten().cpu().double() for a in angles.values() if a is not None]  # MPS holds no float64
    if not angles:
        return 0.0, 0.0
    every = torch.cat(angles)
    return float(every.abs().max()), float(every.square().mean().sqrt())


def fuse(model: nn.Module) -> int:
    """Turn a training model's trained rotations by their two factors (`factors`) in place of their matrices, and
    return how many linears do so: the activation's turn, the master's from its stored basis and both backward
    passes, two batched products of width √block where the matrix takes one of width block. It is how the
    rotation is computed, not what: it agrees with the matrix to fp32 rounding, and nothing it changes is in a
    checkpoint, a manifest or a record. A linear whose angles are all zero still takes the Hadamard matrix's own
    pass, and the layer reading's master is not turned at all.

    Each forward of the model makes every set of angles' factors once, before its first layer (a hook on the
    model, which runs after any sharding hook registered before it), and its linears take them from there while
    the angles are where they were; elsewhere a linear makes its own. Call it once the model is sharded, if it is.
    `unfuse(model)` goes back."""
    sites = [module for module in linears(model).values() if module.block is not None]
    for module in sites:
        module.__dict__[FUSED] = True
    if "_w2_fuse_hook" not in model.__dict__:
        model.__dict__["_w2_fuse_hook"] = model.register_forward_pre_hook(_make_factors)
    return len(sites)


def unfuse(model: nn.Module) -> None:
    """Back to the matrices: `fuse` undone, its hook and every forward's factors let go."""
    for module in model.modules():
        module.__dict__.pop(FUSED, None)
        module.__dict__.pop(FACTORS, None)
    hook = model.__dict__.pop("_w2_fuse_hook", None)
    if hook is not None:
        hook.remove()


def _make_factors(model: nn.Module, _inputs) -> None:
    """`fuse`'s hook: the factors of every set of trained angles that has moved, made once for this forward in
    its grad mode and kept on the holder of the angles, keyed by where they are and how often they were written,
    so a linear takes them only while they are still these angles' (`W2Linear._factors`)."""
    made = {}
    for module in linears(model).values():
        if not module.__dict__.get(FUSED):
            continue
        holder = module.__dict__.get("_shared_angles", module)
        angles = module.angles() if module.trained_angles()[0] is not None else None
        if (id(holder), module.width) in made:
            continue
        if angles is None or not bool(angles.detach().any()):
            holder.__dict__.get(FACTORS, {}).pop(module.width, None)
            continue
        packed = factors(angles, module.block)
        holder.__dict__.setdefault(FACTORS, {})[module.width] = ((_angles_mark(angles), torch.is_grad_enabled()), packed)
        made[id(holder), module.width] = packed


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
