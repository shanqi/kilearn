"""The two-bit linear, `W2Linear`: a Linear whose weight is on a grid in every forward.

Part of `kilearn.w2`, which exports its names; this module exports none of its own."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from kilearn.w2.grid import GRIDS, OFFSETS, Scheme
from kilearn.w2.codec import _Rotate, _value, fit_offsets, fit_scales, live_lanes, quantize, signed_fwht
from kilearn.w2.rotation import (ANGLES, FACTORS, FUSED, HELD_PRODUCT, HELD_ROTATION, Factored, _FactoredTurn, _Reflect,
                                 _Turn, _TurnStaged, _angles_mark, _butterfly, _hard_flips, _rebased, _reflect,
                                 _stored_factors, _turned, factors)
from kilearn.w2.hard import _HardLinear, _LOG_RANGE, _Offset, _fast_levels, _levels, _offset_value, _scale

__all__: list[str] = []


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
        if matrix is None and self.__dict__.get(FUSED) and bool(trained.detach().any()):
            matrix = self._factors(trained)  # read outside a forward (`_turn_now`): the forward's own way
        stored = self._buffers.get("w2_angles")
        moved = bool((trained.detach() != (0.0 if stored is None else stored)).any())
        if matrix is not None and matrix.dim() == 1:  # a fused linear's factors (`fuse`): the forward made them
            return matrix, moved
        if self.block <= self.scheme.products_to:
            return self._turn_matrix(matrix)
        return trained, moved

    @torch.no_grad()
    def _turn_value(self, turn: torch.Tensor):
        """`_turn`'s first result as what `_rebased` takes, a value: the matrix, for a wide block the pair
        (stored angles or None, angles in use), or on a fused linear the two rotations' factors (`Factored`)."""
        if turn.dim() == 1:
            return Factored(_stored_factors(self._buffers.get("w2_angles"), self.block, turn.device), turn.detach().clone())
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
            elif self.__dict__.get(FUSED) and not hadamard:
                # A fused linear (`fuse`) whose angles have moved: the rotation as its two factors, here and for
                # the master. At the Hadamard matrix it takes the matrix's pass, whose values are the transform's.
                matrix, box = self._factors(angles), ({} if learn else None)
                x = _FactoredTurn.apply(x, signs, matrix, self.block, box)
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

    def _factors(self, angles: torch.Tensor) -> torch.Tensor:
        """The factors of the rotation by `angles` (`factors`), in their graph: the ones `fuse`'s hook made for
        this forward of the model where they are still the angles' (where they were, how often written, and the
        same grad mode), else made here."""
        holder = self.__dict__.get("_shared_angles", self)
        kept = holder.__dict__.get(FACTORS, {}).get(self.width)
        if kept is not None and kept[0] == (_angles_mark(angles), torch.is_grad_enabled()):
            return kept[1]
        return factors(angles, self.block)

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
