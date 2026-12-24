"""A model onto the grid and off it: the linears (`install`, `rebuild`), the vocabulary tables
(`install_tables`, `GridEmbedding`, `TiedEmbedding`) and the exports (`dense_weight`, `to_plain`, `export`).

Part of `kilearn.w2`, which exports its names; this module exports none of its own."""

from __future__ import annotations

import zlib
from typing import Mapping, Sequence

import torch
from torch import nn

from kilearn.w2.grid import GROUP, Scheme, V4, W2
from kilearn.w2.codec import Packed, _host_float64, _value, pack_codes, seeded_signs, signed_fwht_inverse
from kilearn.w2.rotation import _butterfly, _staged, _turned
from kilearn.w2.hard import _levels, _scale
from kilearn.w2.layer import W2Linear
from kilearn.w2.training import fix_rotation, fix_signs, linears, scale_names, table_scale_names, tables

__all__: list[str] = []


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
    card that computes in float64 takes a 27B's in seconds where the host takes minutes; the same sums). The tensors
    are moved there, then cast, as `_host_float64` does."""
    hard = module.fast_weight()
    if module.block is not None:
        f64 = _host_float64 if on is None else (lambda t: t.to(on).to(torch.float64))
        wide, signs, angles = f64(hard), module.signs().to("cpu" if on is None else on), module.angles()
        if angles is None:
            wide = signed_fwht_inverse(wide, signs, module.block)
        elif module.block <= module.scheme.products_to:  # `(ŵ·Bᵀ)·D`: the inverse of a rotation is its transpose
            matrix = _butterfly(f64(angles.detach()), module.block)
            wide = _turned(wide, matrix.T, module.block) * signs
        else:  # the same, stage by stage
            wide = _staged(wide, f64(angles.detach()), module.block, reverse=True, owned=True) * signs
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
