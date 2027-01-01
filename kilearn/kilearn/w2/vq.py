"""Frozen-code grids: affine groups and output-axis codebooks, a per-site format map, and a trainable input rotation.

The two-bit grid (`kilearn.w2`) trains a latent per weight that a hard forward rounds to the grid. The grids here
start from codes another tool already chose (a one-shot quantizer, or a fit below) and hold them: what trains is the
small continuous part of the format, the part a code points into.

- An affine grid stores, per group of `group` weights along the input, `bits`-bit codes q and a scale s and a minimum
  m: a weight decodes to s·q + m. With the codes held, s and m train.
- A codebook grid stores, per matrix, a table of 2^bits vectors of `dim` entries, and per output row a scale. The
  weights are cut into vectors of `dim` along one axis (`axis` 0: `dim` neighbouring output rows at one input
  column), and each vector stores one index. A weight decodes to row_scale · codebook[index][j]. With the indices
  held, the codebook and the row scales train.
- A rotation is a fixed sign per input coordinate and a block of `block` along the input, rotated by
  `w2.butterfly`: the normalized Hadamard matrix while every angle is zero, any rotation of that family after the
  angles train. The stored weights live in the rotated basis; the dense weight a layer multiplies by is
  W' · Bᵀ · diag(signs), block by block, so that a forward reads x as the format does: signs, then the block.

A weight is either a linear's [out, in] or a stacked parameter [E, out, in] (a mixture-of-experts layer holds its
experts so); a stacked parameter has one codebook, one set of row scales and one set of groups per expert. Its
rotation is shared by its experts unless the site says `per_expert`.

`SiteMap` names, per parameter-name pattern, the grid and the rotation; `install` replaces each selected
parameter with a `FrozenCodes` module beside it (`<name>_q`) and a pre-forward hook that puts the decoded weight
where the layer reads it. The layer's own forward is unchanged, so a model class needs no edit to be trained on
these grids. Gradients reach the trained parts through the decode itself (plain autograd, checked against
finite differences in the tests); the codes are buffers and get none.

A site map is written as JSON by `SiteMap.to_record` and read back by `SiteMap.from_record`. A checkpoint carries
that record (`checkpoint.save(frozen_codes=...)`), and a load installs the structure from it (`install(fit=False)`)
before its strict load puts every held tensor in place.

A format keeps its tables and scales in a narrower float than training holds them in. A site that names that
precision (`Storage`) decodes from the kept values in every forward, so the weights a step sees are the weights the
written file will hold; the gradient passes the rounding straight through to the fp32 parameters, which keep
training. An exporter writes `FrozenCodes.kept()`, and the decode of what it wrote is the trained decode to the bit.

The codes are held, not fixed for good: `reassign` moves a held parameter's code vectors where the gradient
of the dense weight points, a capped share of them at a time, and `Reassignment` runs that in rounds over groups of
held parameters between optimizer steps, with a gate that takes a round back when a held-out measure got worse.

A codebook parameter decodes in fp32 unless told otherwise. `decode_in(model, torch.bfloat16)` makes its forward
give the fp32 decode rounded to bfloat16, to the bit, through a function that keeps nothing of the decode for the
backward (the codes it reads are held anyway) and sums the gradients of the entries and row scales in fp32. It is a
choice about memory in training, not part of the format: a record does not carry it and an export decodes in fp32.

Which format a site takes in a given model is the downstream project's; this module is the mechanism.
"""

from __future__ import annotations

import contextlib
import hashlib
import math
import os
import re
from dataclasses import asdict, dataclass, fields, replace
from typing import Any, Callable, Collection, Mapping, Sequence

import torch
from torch import nn

from kilearn import w2

__all__ = ["KINDS", "Affine", "Codebook", "FrozenCodes", "Reassignment", "Rotation", "Site", "SiteMap", "Storage",
           "check", "decode_in", "frozen", "grid_bits", "held_dtypes", "hold_decoded", "hold_in", "in_islands", "install", "keep_decoded", "param_groups", "reassign", "rotation_moved",
           "to_plain", "trained_names"]

KINDS = ("affine_scales", "affine_mins", "codebook", "row_scales", "rotation")  # optimizer groups, by what they hold
RECORD_SCHEMA = "kiln.frozen_codes/2"  # a site map as JSON (SiteMap.to_record): what a checkpoint carries


@dataclass(frozen=True)
class Affine:
    """`bits`-bit codes 0 … 2^bits − 1, one scale and one minimum per `group` weights along the input."""

    bits: int
    group: int

    def __post_init__(self):
        if not 1 <= self.bits <= 8 or self.group < 1:
            raise ValueError(f"an affine grid is 1-8 bits over a positive group, got {self}")

    @property
    def name(self) -> str:
        return f"affine{self.bits}-g{self.group}"


@dataclass(frozen=True)
class Codebook:
    """A table of 2^bits vectors of `dim`, one per matrix (per expert of a stacked parameter); vectors cut along
    `axis` (0: output rows, 1: input columns); one scale per output row.

    With `rows_per_table` (axis 0 only) each block of that many output rows has a table of its own: a matrix has
    out / rows_per_table tables. Two uses: a format whose tables cover a few rows each, and a stacked parameter
    made of two projections that were quantized apart (a fused gate and up projection: rows_per_table = the
    width of one). The codebook parameter is then [..., tables, entries, dim]."""

    dim: int = 2
    bits: int = 6
    axis: int = 0
    rows_per_table: int | None = None

    def __post_init__(self):
        if self.dim < 1 or not 1 <= self.bits <= 16 or self.axis not in (0, 1):
            raise ValueError(f"a codebook grid has dim >= 1, 1-16 bits and axis 0 or 1, got {self}")
        if self.rows_per_table is not None and (self.axis != 0 or self.rows_per_table < self.dim
                                                or self.rows_per_table % self.dim):
            raise ValueError(f"rows_per_table is a multiple of dim on axis 0, got {self}")

    @property
    def name(self) -> str:
        return f"vec{self.dim}-u{self.bits}-ax{self.axis}" + ("" if self.rows_per_table is None
                                                               else f"-r{self.rows_per_table}")

    def tables(self, out_features: int) -> int | None:
        """How many tables a matrix of `out_features` rows has; None for the one-table layout."""
        if self.rows_per_table is None:
            return None
        if out_features % self.rows_per_table:
            raise ValueError(f"{out_features} rows are not a whole number of {self.rows_per_table}-row tables")
        return out_features // self.rows_per_table

    @property
    def entries(self) -> int:
        return 1 << self.bits


@dataclass(frozen=True)
class Rotation:
    """A block rotation of the input: fixed signs, then a butterfly of `block` whose angles train when `trainable`.
    An input narrower than the block is rotated as one block of its own width (a power of two)."""

    block: int
    trainable: bool = True
    per_expert: bool = False

    def __post_init__(self):
        if self.block < 2 or self.block & (self.block - 1):
            raise ValueError(f"a rotation block is a power of two, got {self.block}")

    def width(self, in_features: int) -> int:
        if in_features >= self.block:
            if in_features % self.block:
                raise ValueError(f"an input of {in_features} is not a whole number of {self.block}-blocks")
            return self.block
        if in_features & (in_features - 1):
            raise ValueError(f"an input of {in_features}, narrower than the block, is not a power of two")
        return in_features


_STORAGE = {"float16": (torch.float16, "f16"), "bfloat16": (torch.bfloat16, "bf16")}  # dtype, and its name in a site's
_SCALES = ("affine_scales", "row_scales")  # the trained parts a storage's `scale_floor` applies to


@dataclass(frozen=True)
class Storage:
    """The precision a format keeps a grid's trained parts in (tables, row scales, affine scales and minimums):
    each value rounded to the nearest of `dtype` ("float16" or "bfloat16"), ties to even.

    - A rounded value smaller in magnitude than `flush_below` is kept as zero: a format that flushes float16's
      subnormals has `flush_below=2**-14`. The rounding comes first, so a value that rounds up to the line stays.
    - A scale (a row scale, an affine scale) is kept as at least `scale_floor`, whatever its sign was. The floor is
      itself a value of `dtype`.
    - A value beyond the dtype's range is kept as its largest finite value, never as an infinity.

    The rotation's angles are not covered: they are read as they are."""

    dtype: str = "float16"
    flush_below: float = 0.0
    scale_floor: float = 0.0

    def __post_init__(self):
        if self.dtype not in _STORAGE:
            raise ValueError(f"a storage dtype is one of {sorted(_STORAGE)}, got {self.dtype!r}")
        for name in ("flush_below", "scale_floor"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value < math.inf:
                raise ValueError(f"a storage's {name} is a finite number, zero or more, got {value!r}")
            object.__setattr__(self, name, float(value))  # a record holds a float, and reads back an equal storage
        floor = torch.tensor(self.scale_floor, dtype=torch.float64)
        if self.scale_floor and float(self.kept(floor)) != self.scale_floor:  # between two values, or under the flush
            raise ValueError(f"a scale floor of {self.scale_floor!r} is not a value {self.dtype} keeps")

    @property
    def name(self) -> str:
        return _STORAGE[self.dtype][1]

    def kept(self, values: torch.Tensor, *, scale: bool = False) -> torch.Tensor:
        """`values` as the format keeps them, in the dtype they came in; `scale` for a tensor of scales."""
        dtype = _STORAGE[self.dtype][0]
        top = torch.finfo(dtype).max
        kept = values.clamp(-top, top).to(dtype).to(values.dtype)
        if self.flush_below:
            kept = torch.where(kept.abs() < self.flush_below, torch.zeros_like(kept), kept)
        if scale and self.scale_floor:
            kept = kept.clamp_min(self.scale_floor)
        return kept


@dataclass(frozen=True)
class Site:
    """What one parameter is held to: a grid, optionally the rotation its input is read in, and optionally the
    precision the format keeps the grid's trained parts in. With a `storage` the decode reads the kept values."""

    grid: Affine | Codebook
    rotation: Rotation | None = None
    storage: Storage | None = None

    @property
    def name(self) -> str:
        return (self.grid.name + ("" if self.rotation is None else f"+rot{self.rotation.block}"
                                  + ("t" if self.rotation.trainable else ""))
                + ("" if self.storage is None else f"+{self.storage.name}"))


_GRIDS = {"affine": Affine, "codebook": Codebook}  # a grid's name in a record
_FIELD_TYPES = {"int": (int,), "bool": (bool,), "int | None": (int, type(None)), "str": (str,), "float": (float,)}


def _written(obj) -> dict[str, Any]:
    """One of the site classes as a record holds it: every field of the class by name."""
    return asdict(obj)


def _read(cls: type, entry: Any, where: str):
    """The inverse of `_written`, for a record this code may not have written: the entry's fields must be exactly
    the class's, each of the class's type. A record written by code whose class had another field, or lacked one,
    is refused here: read loosely, it would be a different format under the same name."""
    declared = {f.name: _FIELD_TYPES[f.type] for f in fields(cls)}
    if not isinstance(entry, Mapping) or set(entry) != set(declared):
        got = sorted(entry) if isinstance(entry, Mapping) else type(entry).__name__
        raise ValueError(f"{where}: this code's {cls.__name__} has exactly the fields {sorted(declared)}, the "
                         f"record has {got}")
    wrong = sorted(n for n, v in entry.items() if type(v) not in declared[n])
    if wrong:
        raise ValueError(f"{where}: {cls.__name__} fields {wrong} are not of the class's types")
    return cls(**entry)  # and the class's own refusals: a value it does not allow


class SiteMap:
    """Parameter-name patterns (regular expressions, matched in full against a parameter's name) to sites.

    `select` refuses a pattern that matches nothing (a declared site the model does not have) and a parameter two
    patterns claim. `check` (after `install`) refuses a model whose held parameters are not exactly the map's.
    Two maps are equal when they hold the same sites under the same patterns."""

    def __init__(self, sites: Mapping[str, Site]):
        self.sites = dict(sites)
        self._compiled = {p: re.compile(p) for p in self.sites}

    def __eq__(self, other) -> bool:
        return self.sites == other.sites if isinstance(other, SiteMap) else NotImplemented

    def to_record(self) -> dict[str, Any]:
        """The map as JSON data: every pattern with its grid (by kind, with every field of its class), its rotation
        and its storage (every field, or null). `from_record` gives an equal map back, through `json` as well."""
        kinds = {cls: kind for kind, cls in _GRIDS.items()}
        return {"schema": RECORD_SCHEMA,
                "sites": {pattern: {"grid": {"kind": kinds[type(site.grid)], **_written(site.grid)},
                                    "rotation": None if site.rotation is None else _written(site.rotation),
                                    "storage": None if site.storage is None else _written(site.storage)}
                          for pattern, site in self.sites.items()}}

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> "SiteMap":
        """The map a record describes. Refused: another schema, a grid kind this code does not have, and a site
        whose fields are not exactly its class's here (`_read`), so a record never loads as a neighbouring format."""
        if (not isinstance(record, Mapping) or record.get("schema") != RECORD_SCHEMA
                or set(record) != {"schema", "sites"}):
            got = record.get("schema") if isinstance(record, Mapping) else type(record).__name__
            raise ValueError(f"a frozen-code record is {{schema: {RECORD_SCHEMA!r}, sites}}, got schema {got!r}"
                             + (f" with {sorted(record)}" if isinstance(record, Mapping) else ""))
        if not isinstance(record["sites"], Mapping) or not record["sites"]:
            raise ValueError("a frozen-code record names at least one site, by pattern")
        sites = {}
        for pattern, entry in record["sites"].items():
            where = f"site {pattern!r}"
            if not isinstance(entry, Mapping) or set(entry) != {"grid", "rotation", "storage"}:
                raise ValueError(f"{where}: a site is {{grid, rotation, storage}}")
            grid = entry["grid"]
            if not isinstance(grid, Mapping) or grid.get("kind") not in _GRIDS:
                kind = grid.get("kind") if isinstance(grid, Mapping) else grid
                raise ValueError(f"{where}: grid kind {kind!r} is not one of {sorted(_GRIDS)}")
            rotation, storage = entry["rotation"], entry["storage"]
            sites[pattern] = Site(_read(_GRIDS[grid["kind"]], {k: v for k, v in grid.items() if k != "kind"}, where),
                                  None if rotation is None else _read(Rotation, rotation, where),
                                  None if storage is None else _read(Storage, storage, where))
        return cls(sites)

    def select(self, model: nn.Module) -> dict[str, Site]:
        names = [n for n, p in model.named_parameters() if p.dim() in (2, 3)]
        chosen: dict[str, Site] = {}
        unmatched = []
        for pattern, site in self.sites.items():
            hits = [n for n in names if self._compiled[pattern].fullmatch(n)]
            if not hits:
                unmatched.append(pattern)
            for n in hits:
                if n in chosen:
                    raise ValueError(f"{n} is claimed by two patterns of the site map")
                chosen[n] = site
        if unmatched:
            raise ValueError(f"site patterns {sorted(unmatched)} match no 2-D or stacked 3-D parameter of this model")
        return dict(sorted(chosen.items()))

    def describe(self) -> dict[str, str]:
        """pattern -> site name: what a record of the run carries."""
        return {p: s.name for p, s in self.sites.items()}


# --- fitting a start --------------------------------------------------------------------------------------------

def fit_affine(weight: torch.Tensor, grid: Affine) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(codes, scales, mins) by min/max per group: the generic start. A downstream format with its own rounding
    rules supplies its own codes through `FrozenCodes.from_codes` instead."""
    w = weight.detach().float()
    if w.shape[-1] % grid.group:
        raise ValueError(f"an input of {w.shape[-1]} is not a whole number of {grid.group}-groups")
    g = w.unflatten(-1, (-1, grid.group))
    lo, hi = g.amin(-1), g.amax(-1)
    top = (1 << grid.bits) - 1
    scales = ((hi - lo) / top).clamp_min(torch.finfo(torch.float32).tiny)
    codes = ((g - lo.unsqueeze(-1)) / scales.unsqueeze(-1)).round().clamp_(0, top)
    return codes.flatten(-2).to(torch.uint8 if grid.bits <= 8 else torch.int16), scales, lo


def _vectors(w: torch.Tensor, grid: Codebook) -> torch.Tensor:
    """[..., out, in] -> [..., n, dim]: the weight's vectors in storage order (vector p of axis 0 is rows
    p·dim … p·dim + dim − 1 at one column; of axis 1, columns at one row)."""
    if grid.axis == 0:
        if w.shape[-2] % grid.dim:
            raise ValueError(f"{w.shape[-2]} output rows are not a whole number of {grid.dim}-vectors")
        return w.unflatten(-2, (-1, grid.dim)).transpose(-1, -2).flatten(-3, -2)  # [..., (out/dim)·in, dim]
    if w.shape[-1] % grid.dim:
        raise ValueError(f"{w.shape[-1]} input columns are not a whole number of {grid.dim}-vectors")
    return w.unflatten(-1, (-1, grid.dim)).flatten(-3, -2)


def _matrix(v: torch.Tensor, grid: Codebook, out: int, inp: int) -> torch.Tensor:
    """The inverse of `_vectors`."""
    if grid.axis == 0:
        return v.unflatten(-2, (out // grid.dim, inp)).transpose(-1, -2).flatten(-3, -2)
    return v.unflatten(-2, (out, inp // grid.dim)).flatten(-2)


def nearest(vectors: torch.Tensor, codebook: torch.Tensor) -> torch.Tensor:
    """[..., n] the index of each vector's nearest entry (squared distance; a tie to the lower index)."""
    return torch.cdist(vectors.float(), codebook.float()).argmin(-1)


def fit_codebook(weight: torch.Tensor, grid: Codebook, *, rounds: int = 8, seed: int = 0
                 ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(codes, codebook, row_scales) by a per-row RMS scale and k-means on the normalized vectors, per matrix:
    the generic start. A downstream format's own quantizer supplies its codes through `FrozenCodes.from_codes`."""
    w = weight.detach().float()
    tables = grid.tables(w.shape[-2])
    if tables is not None:  # each table's rows are a matrix of their own: fit them so, then put them back
        flat = replace(grid, rows_per_table=None)
        codes, books, rows = fit_codebook(w.unflatten(-2, (tables, -1)).flatten(0, -3), flat, rounds=rounds, seed=seed)
        lead = w.shape[:-2]
        return (codes.unflatten(0, (*lead, tables)).flatten(-2), books.unflatten(0, (*lead, tables)),
                rows.unflatten(0, (*lead, tables)).flatten(-2))
    stacked = w.dim() == 3
    w = w if stacked else w.unsqueeze(0)
    rows = w.pow(2).mean(-1).sqrt().clamp_min(torch.finfo(torch.float32).tiny)  # [E, out]
    v = _vectors(w / rows.unsqueeze(-1), grid)  # [E, n, dim]
    g = torch.Generator().manual_seed(seed)
    books, codes = [], []
    for e in range(v.shape[0]):
        pick = torch.randperm(v.shape[1], generator=g)[:grid.entries]
        book = v[e, pick].clone()
        if book.shape[0] < grid.entries:  # fewer vectors than entries: the rest start as copies, never chosen first
            book = torch.cat([book, book[torch.arange(grid.entries - book.shape[0]) % book.shape[0]]])
        for _ in range(rounds):
            idx = nearest(v[e], book)
            sums = torch.zeros_like(book).index_add_(0, idx, v[e])
            counts = torch.bincount(idx, minlength=grid.entries).unsqueeze(-1)
            book = torch.where(counts > 0, sums / counts.clamp_min(1), book)
        books.append(book)
        codes.append(nearest(v[e], book))
    codes_t, books_t = torch.stack(codes), torch.stack(books)
    if not stacked:
        codes_t, books_t, rows = codes_t[0], books_t[0], rows[0]
    return codes_t.to(torch.uint8 if grid.bits <= 8 else torch.int16), books_t, rows


# --- the module that holds one parameter ------------------------------------------------------------------------

def _index(codes: torch.Tensor) -> torch.Tensor:
    """A codebook grid's codes as indices. Codes of 9-16 bits are kept in int16, so a 16-bit code from 32768 up is
    stored as its two's complement and read back here as the unsigned value it is: taken as it is stored it would
    index from the end of its table, or of the table before it where a parameter has a table per block of rows."""
    idx = codes.long()
    return idx & 0xFFFF if codes.dtype == torch.int16 else idx


DECODE_CHUNK_BYTES = 1 << 29  # the fp32 working size of a narrow decode's chunk of matrices (512 MiB)
_OFFSETS: dict[tuple, torch.Tensor] = {}


def _table_offsets(n: int, inp: int, grid: Codebook, device) -> torch.Tensor:
    """[n] each vector's first index in its matrix's tables flattened, for a table per block of rows: vector
    p·inp + i belongs to rows dim·p …, so to table dim·p // rows_per_table. The same for every matrix of a shape, so
    made once a shape and device and kept: rebuilt for every matrix it was an arange, a division and an add each
    time, three tiny kernels per expert in every decode."""
    key = (n, inp, grid.dim, grid.rows_per_table, grid.entries, str(device))
    if key not in _OFFSETS:
        _OFFSETS[key] = torch.arange(n, device=device) // inp * grid.dim // grid.rows_per_table * grid.entries
    return _OFFSETS[key]


def _chunk_index(books: torch.Tensor, codes: torch.Tensor, grid: Codebook, inp: int) -> torch.Tensor:
    """[c, n] the rows of `books` flattened to [c·tables·entries, dim] that matrices `codes` [c, n] read: each
    matrix's codes offset by its own tables (and, with a table per block of rows, by its vector's table)."""
    idx = _index(codes)
    per_matrix = books[0].numel() // grid.dim  # tables · entries
    if books.dim() == 4:
        idx = idx + _table_offsets(idx.shape[-1], inp, grid, idx.device)
    return idx + torch.arange(idx.shape[0], device=idx.device).unsqueeze(-1) * per_matrix


def _chunks(count: int, out: int, inp: int) -> range:
    """Chunk starts: as many matrices at a time as fit DECODE_CHUNK_BYTES in fp32 (at least one)."""
    return range(0, count, max(1, DECODE_CHUNK_BYTES // (4 * out * inp)))


def _book_sums(idx: torch.Tensor, parts: torch.Tensor, bins: int) -> torch.Tensor:
    """[bins, dim] fp32: the sum of the vectors that read each entry, given as their components `parts` [dim, N] and
    their entries `idx` [N]. A bincount a component: a table has few entries (64 for 6 bits) and each is read by
    thousands of vectors, so an index_add's adds pile onto a few addresses and wait on one another (12.7 s of a 35 s
    step on a 35B mixture of experts), where bincount sums a block's share in shared memory first (on an H200, 6.7 ms
    to 0.85 ms for 32 of its expert matrices)."""
    return torch.stack([torch.bincount(idx, weights=part.contiguous(), minlength=bins).float() for part in parts], -1)


FUSED = True  # the fused kernels where they run (`_fused`); False for the torch decode everywhere


def _fused(t: torch.Tensor):
    """The fused kernels module (`vq_kernels`) for a decode of `t`: on a card where Triton is, or anywhere under
    TRITON_INTERPRET=1 (Triton's interpreter, on the CPU); None otherwise, for the torch decode."""
    if not FUSED or not (t.is_cuda or os.environ.get("TRITON_INTERPRET") == "1"):
        return None
    from kilearn.w2 import vq_kernels

    return vq_kernels if vq_kernels.available() else None


class _NarrowDecode(torch.autograd.Function):
    """A codebook parameter's stored weight (entries times row scales), given in `dtype`: each matrix decoded in
    fp32 and rounded once, so the result is the fp32 decode rounded to `dtype`, to the bit. Nothing the size of the
    weight is kept for the backward. The backward decodes again in fp32 and sums the gradients of the entries and of
    the row scales in fp32: an entry's gradient is a sum over every weight that reads it, and a narrow float would
    lose most of it.

    The matrices of a stacked parameter (a mixture's experts) are taken a chunk at a time (`_chunks`), each chunk in
    one gather and, in the backward, one sum by entry (`_book_sums`): a loop a matrix at a time made a few small
    kernels per expert, which on a 35B mixture of experts was most of a training step's time, the card waiting on the
    host to start them."""

    @staticmethod
    def forward(ctx, book, row_scales, codes, grid, shape, dtype):
        out, inp = shape[-2:]
        lead = len(shape) == 3
        books, rows, codes_ = (book, row_scales, codes) if lead else (book[None], row_scales[None], codes[None])
        kernels = _fused(book)
        if kernels is not None:
            result = kernels.decode(books, rows, codes_, grid, out, inp, dtype)
        else:
            result = torch.empty(codes_.shape[0], out, inp, dtype=dtype, device=book.device)
            step = _chunks(codes_.shape[0], out, inp)
            for a in step:
                b = min(a + step.step, codes_.shape[0])
                vectors = books[a:b].reshape(-1, grid.dim)[_chunk_index(books[a:b], codes_[a:b], grid, inp)]
                result[a:b] = (_matrix(vectors, grid, out, inp) * rows[a:b].unsqueeze(-1)).to(dtype)
        ctx.save_for_backward(book, row_scales, codes)
        ctx.grid, ctx.shape = grid, shape
        return result if lead else result[0]

    @staticmethod
    def backward(ctx, grad):
        book, row_scales, codes = ctx.saved_tensors
        grid, shape = ctx.grid, ctx.shape
        out, inp = shape[-2:]
        lead = len(shape) == 3
        books, rows, codes_, grads = ((book, row_scales, codes, grad) if lead
                                      else (book[None], row_scales[None], codes[None], grad[None]))
        want_book, want_rows = ctx.needs_input_grad[:2]
        d_book = torch.zeros(books.shape, dtype=torch.float32, device=book.device) if want_book else None
        d_rows = torch.zeros(rows.shape, dtype=torch.float32, device=book.device) if want_rows else None
        kernels = _fused(book)
        step = _chunks(codes_.shape[0], out, inp)
        for a in step:
            b = min(a + step.step, codes_.shape[0])
            bins = d_book[a:b].numel() // grid.dim if want_book else 0
            if kernels is not None:
                rows_grad, slots, parts = kernels.backward(books[a:b], rows[a:b], codes_[a:b], grads[a:b], grid, out,
                                                           inp, want_rows=want_rows, want_book=want_book)
                if want_rows:
                    d_rows[a:b] = rows_grad
                if want_book:
                    d_book[a:b] = _book_sums(slots, parts, bins).view_as(d_book[a:b])
                continue
            g = grads[a:b].float()
            idx = _chunk_index(books[a:b], codes_[a:b], grid, inp)
            if want_rows:
                wide = books[a:b].float().reshape(-1, grid.dim)[idx]
                d_rows[a:b] = (g * _matrix(wide, grid, out, inp)).sum(-1)
            if want_book:
                vectors = _vectors(g * rows[a:b].float().unsqueeze(-1), grid)
                d_book[a:b] = _book_sums(idx.flatten(), vectors.reshape(-1, grid.dim).T, bins).view_as(d_book[a:b])
        if not lead:
            d_book = None if d_book is None else d_book[0]
            d_rows = None if d_rows is None else d_rows[0]
        return (None if d_book is None else d_book.to(book.dtype), None if d_rows is None else d_rows.to(row_scales.dtype),
                None, None, None, None)


class FrozenCodes(nn.Module):
    """One parameter on a frozen-code grid: the codes (a buffer), the trained parts (parameters, fp32), and the
    rotation's signs (a buffer) and angles (a parameter when it trains). `forward()` returns the dense weight in the
    layer's basis, [out, in] or [E, out, in], in fp32, or for a codebook grid in `decode_dtype` (`decode_in`).

    When the site names a `Storage`, the decode reads each trained part as the format keeps it (`kept()`), and the
    part's gradient is the kept value's, passed straight through the rounding. The parameters stay fp32 and are
    what a checkpoint holds, so a resumed run goes on from them, not from their rounded values."""

    def __init__(self, site: Site, shape: tuple[int, ...], *, signs: torch.Tensor | None = None):
        super().__init__()
        if len(shape) not in (2, 3):
            raise ValueError(f"a held parameter is [out, in] or [E, out, in], got {list(shape)}")
        self.site, self.shape = site, tuple(shape)
        lead, (out, inp) = tuple(shape[:-2]), shape[-2:]
        grid = site.grid
        if isinstance(grid, Affine):
            if inp % grid.group:
                raise ValueError(f"an input of {inp} is not a whole number of {grid.group}-groups")
            self.register_buffer("codes", torch.zeros(*lead, out, inp, dtype=torch.uint8))
            self.affine_scales = nn.Parameter(torch.ones(*lead, out, inp // grid.group))
            self.affine_mins = nn.Parameter(torch.zeros(*lead, out, inp // grid.group))
        else:
            n = out * inp // grid.dim
            _vectors(torch.empty(1, out, inp, device="meta"), grid)  # refuses a shape the vectors do not tile
            self.register_buffer("codes", torch.zeros(*lead, n, dtype=torch.uint8 if grid.bits <= 8 else torch.int16))
            tables = grid.tables(out)
            self.codebook = nn.Parameter(torch.zeros(*lead, *(() if tables is None else (tables,)), grid.entries,
                                                     grid.dim))
            self.row_scales = nn.Parameter(torch.ones(*lead, out))
        rot = site.rotation
        if rot is not None:
            block = rot.width(inp)
            if signs is None:
                signs = torch.ones(inp, dtype=torch.int8)
            if tuple(signs.shape) != (inp,) or signs.is_floating_point() or bool((signs.abs() != 1).any()):
                raise ValueError(f"a rotation's signs are [{inp}] integers, each +1 or -1")
            self.register_buffer("signs", signs.to(torch.int8).clone())
            angle_lead = lead if (rot.per_expert and lead) else ()
            angles = torch.zeros(*angle_lead, *w2.angle_shape(block))
            if rot.trainable:
                self.angles = nn.Parameter(angles)
            else:
                self.register_buffer("angles", angles)
            self.block = block
        # The dense weight's gradient, summed over the backward passes since `collect()`: what `reassign` reads.
        # Plain attributes, not buffers: they are no part of the model's state.
        self._collecting, self._gradient, self._backwards = False, None, 0
        self.decode_dtype = torch.float32  # what forward() gives; a codebook grid may give bfloat16 (`decode_in`)

    def collect(self, on: bool = True) -> None:
        """Start summing the gradient of the dense weight over every backward pass from here on (from zero), or
        stop and drop the sum. While it collects, a held parameter keeps one more tensor of the weight's size."""
        self._collecting, self._gradient, self._backwards = bool(on), None, 0

    def collected(self) -> tuple[torch.Tensor | None, int]:
        """The summed gradient of the dense weight (None before a first backward) and how many backward passes
        it is the sum of, since `collect()`."""
        return self._gradient, self._backwards

    def _collect(self, gradient: torch.Tensor) -> None:
        if self._gradient is None:  # summed in fp32 whatever the decode's dtype
            self._gradient = gradient.detach().float().clone()
        else:
            self._gradient += gradient.float()
        self._backwards += 1

    # The rotation: x is read as (x · signs) @ B per block, so the dense weight is W' @ Bᵀ · signs, block by block.
    def _rotate_back(self, stored: torch.Tensor) -> torch.Tensor:
        block, angles = self.block, self.angles
        if angles.dim() == 2:
            b = w2.butterfly(angles, block).to(stored.dtype)  # [block, block]
            dense = torch.einsum("...okj,ij->...oki", stored.unflatten(-1, (-1, block)), b)
        else:  # one rotation per expert
            b = torch.stack([w2.butterfly(a, block) for a in angles]).to(stored.dtype)  # [E, block, block]
            dense = torch.einsum("eokj,eij->eoki", stored.unflatten(-1, (-1, block)), b)
        return dense.flatten(-2) * self.signs.to(dense.dtype)

    def _rotate_in(self, weight: torch.Tensor, angles: torch.Tensor | None = None) -> torch.Tensor:
        """The inverse of `_rotate_back` with the angles as they are (or `angles`): the weight in the rotated basis.
        The rotation is orthogonal, so this is also how a gradient of the dense weight becomes the gradient of
        the stored one."""
        block, angles = self.block, (self.angles if angles is None else angles).detach()
        w = weight * self.signs.to(weight.dtype)
        if angles.dim() == 2:
            b = w2.butterfly(angles.to(w.dtype), block)
            return torch.einsum("...oki,ij->...okj", w.unflatten(-1, (-1, block)), b).flatten(-2)
        b = torch.stack([w2.butterfly(a.to(w.dtype), block) for a in angles])
        return torch.einsum("eoki,eij->eokj", w.unflatten(-1, (-1, block)), b).flatten(-2)

    def _part(self, name: str) -> torch.Tensor:
        """A trained part as the decode reads it: the parameter, or with a storage its kept value, exactly, whose
        gradient goes to the parameter unchanged (the kept value plus a zero that carries the gradient)."""
        p = getattr(self, name)
        storage = self.site.storage
        if storage is None:
            return p
        return storage.kept(p.detach(), scale=name in _SCALES) + (p - p.detach())

    def kept(self) -> dict[str, torch.Tensor]:
        """The grid's trained parts as the format keeps them, by name and detached: what an exporter writes. The
        parameters themselves where the site names no storage."""
        storage = self.site.storage
        return {name: p.detach() if storage is None else storage.kept(p.detach(), scale=name in _SCALES)
                for name, p in self.named_parameters(recurse=False) if name != "angles"}

    def stored(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """The weight as the format stores it: in the rotated basis where there is a rotation. In fp32, or for a
        codebook grid in `dtype`: the fp32 weight rounded to it, decoded by `_NarrowDecode`."""
        grid, (out, inp) = self.site.grid, self.shape[-2:]
        if dtype != torch.float32:
            if isinstance(grid, Affine):
                raise ValueError(f"a narrow decode is built for a codebook grid; this parameter is on {self.site.name}")
            return _NarrowDecode.apply(self._part("codebook"), self._part("row_scales"), self.codes, grid, self.shape,
                                       dtype)
        if isinstance(grid, Affine):
            scales, mins = self._part("affine_scales"), self._part("affine_mins")
            q = self.codes.to(scales.dtype).unflatten(-1, (-1, grid.group))
            return (q * scales.unsqueeze(-1) + mins.unsqueeze(-1)).flatten(-2)
        idx = _index(self.codes)
        book = self._part("codebook")
        tables = grid.tables(out)
        if tables is not None:  # vector p·inp + i belongs to rows dim·p …, so to table dim·p // rows_per_table
            table = torch.arange(idx.shape[-1], device=idx.device) // inp * grid.dim // grid.rows_per_table
            idx = idx + table * grid.entries
            book = book.flatten(-3, -2)
        if idx.dim() == 1:
            vectors = book[idx]
        else:
            vectors = torch.gather(book, 1, idx.unsqueeze(-1).expand(*idx.shape, grid.dim))
        return _matrix(vectors, grid, out, inp) * self._part("row_scales").unsqueeze(-1)

    def forward(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        """The dense weight in `dtype` (default `decode_dtype`). With a rotation and a narrow dtype, the rotation is
        applied in that dtype as well."""
        stored = self.stored(self.decode_dtype if dtype is None else dtype)
        dense = stored if self.site.rotation is None else self._rotate_back(stored)
        if self._collecting and dense.requires_grad:
            dense.register_hook(self._collect)
        return dense

    @classmethod
    def fit(cls, weight: torch.Tensor, site: Site, *, signs: torch.Tensor | None = None,
            seed: int = 0) -> "FrozenCodes":
        """A start from a dense weight: rotated into the format's basis (angles zero), then fitted by the generic
        quantizer of the grid."""
        q = cls(site, tuple(weight.shape), signs=signs)
        w = weight.detach().float()
        if site.rotation is not None:
            w = q._rotate_in(w)
        with torch.no_grad():
            if isinstance(site.grid, Affine):
                codes, scales, mins = fit_affine(w, site.grid)
                q.codes.copy_(codes)
                q.affine_scales.copy_(scales)
                q.affine_mins.copy_(mins)
            else:
                codes, book, rows = fit_codebook(w, site.grid, seed=seed)
                q.codes.copy_(codes)
                q.codebook.copy_(book)
                q.row_scales.copy_(rows)
        return q

    @classmethod
    def from_codes(cls, site: Site, shape: tuple[int, ...], tensors: Mapping[str, torch.Tensor]) -> "FrozenCodes":
        """A start from another tool's codes: `tensors` holds this module's state by name (codes, and the grid's
        trained parts; signs and angles where there is a rotation). Every key is required; none may be extra."""
        q = cls(site, shape, signs=tensors.get("signs"))
        own = q.state_dict()
        if set(tensors) != set(own):
            raise ValueError(f"from_codes takes exactly {sorted(own)}, got {sorted(tensors)}")
        for name, t in tensors.items():
            if tuple(t.shape) != tuple(own[name].shape):
                raise ValueError(f"{name}: expected {list(own[name].shape)}, got {list(t.shape)}")
        codes = tensors["codes"]
        if codes.is_floating_point() or codes.dtype == torch.bool:
            raise ValueError(f"codes are integers, got {codes.dtype}")
        top = (1 << site.grid.bits) - 1
        index = _index(codes) if codes.dtype == torch.int16 else codes.long()  # int16: as this module keeps them
        if codes.numel() and (int(index.min()) < 0 or int(index.max()) > top):
            raise ValueError(f"codes of a {site.grid.bits}-bit grid are 0-{top}, got {int(index.min())}-"
                             f"{int(index.max())}")
        q.load_state_dict({n: t.to(own[n].dtype) for n, t in tensors.items()})
        return q


# --- putting held parameters in a model ------------------------------------------------------------------------

SUFFIX = "_q"  # the held form of `<owner>.<attr>` is the module `<owner>.<attr>_q`
_HOOK = "_frozen_codes_hook"


def _owner(model: nn.Module, name: str) -> tuple[nn.Module, str]:
    path, _, attr = name.rpartition(".")
    return (model.get_submodule(path) if path else model), attr


def _held(owner: nn.Module) -> dict[str, FrozenCodes]:
    return {n[:-len(SUFFIX)]: m for n, m in owner.named_children() if isinstance(m, FrozenCodes) and n.endswith(SUFFIX)}


_KEPT = "_frozen_codes_kept"  # on an owner: {attr: its decoded weight}, while `hold_decoded` or `keep_decoded` keeps it


def _decode(owner: nn.Module, args):
    kept = owner.__dict__.get(_KEPT, {})
    for attr, q in _held(owner).items():
        # A plain tensor where the parameter was: the layer's own forward reads it as it read the parameter.
        object.__setattr__(owner, attr, kept[attr] if attr in kept else q().to(owner._frozen_codes_dtype[attr]))


def _placeholder(owner: nn.Module, attr: str, q: FrozenCodes) -> None:
    """Between forwards the layer's attribute is a meta tensor of the weight's shape and dtype: readable (a shape,
    a dtype, a repr), holding no memory. A decoded weight kept there would be a second dense copy of every held
    parameter for the whole run; the backward keeps what it needs through autograd, not through the attribute."""
    object.__setattr__(owner, attr, torch.empty(q.shape, dtype=owner._frozen_codes_dtype[attr], device="meta"))


def _release(owner: nn.Module, args, output):
    kept = owner.__dict__.get(_KEPT, {})
    for attr, q in _held(owner).items():
        if attr not in kept:
            _placeholder(owner, attr, q)


def _attach(owner: nn.Module, attr: str, q: FrozenCodes, dtype: torch.dtype) -> None:
    del owner._parameters[attr]
    owner.add_module(attr + SUFFIX, q)
    if not hasattr(owner, "_frozen_codes_dtype"):
        object.__setattr__(owner, "_frozen_codes_dtype", {})
        object.__setattr__(owner, _HOOK, (owner.register_forward_pre_hook(_decode),
                                          owner.register_forward_hook(_release)))
    owner._frozen_codes_dtype[attr] = dtype
    _placeholder(owner, attr, q)


def install(model: nn.Module, sites: SiteMap, *, signs: Mapping[str, torch.Tensor] | None = None,
            codes: Mapping[str, Mapping[str, torch.Tensor]] | None = None, seed: int = 0,
            fit: bool = True) -> tuple[str, ...]:
    """Every parameter `sites` selects, put on its grid. A parameter with an entry in `codes` starts from those
    tensors (`FrozenCodes.from_codes`); one without is fitted from its dense weight. `signs` gives a rotated
    site's signs by parameter name (default all +1; a format with seeded signs supplies them). Returns the held
    parameters' names.

    `fit=False` installs the structure only, for a caller about to load every held tensor (`checkpoint.load`): each
    held parameter's tensors have their shapes and dtypes and no values that mean anything, the dense weight is
    not read and nothing is fitted. It takes no `codes` or `signs`: the load supplies them."""
    chosen = sites.select(model)
    codes, signs = codes or {}, signs or {}
    unknown = sorted(set(codes) - set(chosen)) + sorted(set(signs) - set(chosen))
    if unknown:
        raise ValueError(f"codes or signs for parameters the site map does not select: {unknown}")
    if not fit and (codes or signs):
        raise ValueError("install(fit=False) is the structure alone: the load that follows supplies the codes and "
                         "the signs, so it takes neither")
    for name, site in chosen.items():
        owner, attr = _owner(model, name)
        p = owner._parameters[attr]
        if not fit:
            q = FrozenCodes(site, tuple(p.shape))
        elif name in codes:
            q = FrozenCodes.from_codes(site, tuple(p.shape), codes[name])
        else:
            q = FrozenCodes.fit(p, site, signs=signs.get(name), seed=seed)
        _attach(owner, attr, q.to(p.device), p.dtype)
    return tuple(chosen)


_NARROW = (torch.float32, torch.bfloat16)  # what a codebook parameter decodes in


def decode_in(model: nn.Module, dtype: torch.dtype, names: Sequence[str] | None = None) -> tuple[str, ...]:
    """Every held parameter on a codebook grid (or those of `names`) decodes in `dtype` from here on: torch.float32
    (the default) or torch.bfloat16. In bfloat16 a forward gives the fp32 decode rounded to bfloat16, keeps nothing
    of it for the backward, and applies a rotation in bfloat16; the gradients of the entries and row scales are
    summed in fp32. An affine parameter in `names` is refused. Not part of the format or of a checkpoint: a load
    decodes in fp32 until this is called again. Returns the names it set."""
    if dtype not in _NARROW:
        raise ValueError(f"a codebook parameter decodes in one of {list(_NARROW)}, got {dtype}")
    held = frozen(model)
    chosen = sorted(n for n, q in held.items() if isinstance(q.site.grid, Codebook)) if names is None else list(names)
    unknown = sorted(set(chosen) - set(held))
    affine = sorted(n for n in chosen if n in held and not isinstance(held[n].site.grid, Codebook))
    if unknown or affine:
        raise ValueError(f"decode_in sets held parameters on a codebook grid; not held: {unknown[:3]}, "
                         f"not on a codebook grid: {affine[:3]}")
    for n in chosen:
        held[n].decode_dtype = dtype
    return tuple(chosen)


@torch.no_grad()
def _keep(model: nn.Module, dtype: torch.dtype | None = None,
          islands: Collection[str] = ()) -> list[tuple[nn.Module, str]]:
    """Every held parameter not kept already, decoded once as its forward decodes it (in its `decode_dtype`, then
    the layer's dtype), then in `dtype` if given unless `islands` names it, and kept where the layer reads it.
    Returns what it kept. When a decode fails (a card out of memory) what this call kept is let go."""
    parts = _sharded(model)
    if parts:
        raise ValueError(f"the model is sharded: this rank holds its part of {len(parts)} held parameters, e.g. "
                         f"{parts[:3]}, which decode to nothing. A model whose weights are held whole decodes them")
    mine = []
    try:
        for path, owner in model.named_modules():
            for attr, q in _held(owner).items():
                if attr in owner.__dict__.get(_KEPT, {}):
                    continue
                weight = q().to(owner._frozen_codes_dtype[attr])
                own = (f"{path}.{attr}" if path else attr) in islands
                weight = weight if dtype is None or own else weight.to(dtype)
                owner.__dict__.setdefault(_KEPT, {})[attr] = weight
                object.__setattr__(owner, attr, weight)
                mine.append((owner, attr))
    except BaseException:
        _let_go(mine)
        raise
    return mine


def _let_go(mine: Sequence[tuple[nn.Module, str]]) -> None:
    """What `_keep` kept, by its return: every later forward decodes those parameters again."""
    for owner, attr in mine:
        kept = owner.__dict__[_KEPT]
        del kept[attr]
        if not kept:
            del owner.__dict__[_KEPT]
        _placeholder(owner, attr, _held(owner)[attr])


@contextlib.contextmanager
def hold_decoded(model: nn.Module, dtype: torch.dtype | None = None, *, islands: Collection[str] = ()):
    """While the weights do not change (a sampler writing a continuation a token at a time): each held parameter is
    decoded once and kept, and every forward reads that weight in place of decoding it again; a forward of a large
    mixture of experts would otherwise decode every expert of every layer at each token. The values are the
    forward's own, so the tokens and their log-probabilities are the plain forward's to the bit; in `dtype` where a
    contract computes below the layer's dtype, the cast its matmuls make (autocast), made once. Let go when the
    block ends; a parameter kept already for longer (`keep_decoded`) is left as it is. Nothing kept takes a
    gradient: a block for writing, not for a step. A sharded model is refused (its rank holds parts). `islands`
    names the held parameters whose layer an fp32 island runs with autocast off (`in_islands`): those are kept in
    the layer's own dtype, as their forward reads them, not in `dtype`."""
    mine = _keep(model, dtype, islands)
    try:
        yield
    finally:
        _let_go(mine)


def keep_decoded(model: nn.Module, dtype: torch.dtype | None = None, *, islands: Collection[str] = ()) -> int:
    """For a model that will never train again in this process (a writer's copy of a student): each held parameter
    decoded once, as `hold_decoded` does, and kept for the model's life. Returns how many it kept. The codes and trained
    parts stay (they are small beside the decoded weights) and the model saves as before; its weights no longer
    follow a change to them. `islands`: as in `hold_decoded`."""
    return len(_keep(model, dtype, islands))


def in_islands(model: nn.Module, precision: str) -> frozenset[str]:
    """The held parameters whose layer sits inside an fp32 island of `model`'s architecture under `precision` and is
    not one of the island's children the contract lowers (`onboard.fp32_modules`, `onboard.lowered`): the island
    runs them with autocast off, so their weight is read in the layer's own dtype (fp32 for a base kept in bf16, as
    for one in fp32 masters), never in the compute dtype. What `hold_decoded` and `keep_decoded` keep as they are."""
    from kilearn import onboard  # onboard imports the w2 package

    classes, lowered = set(onboard.fp32_modules(model, precision)), onboard.lowered(model, precision)
    out = set()
    for path, module in model.named_modules():
        if type(module).__name__ not in classes:
            continue
        children = lowered.get(type(module).__name__, ())
        for name in frozen(module):
            if name.split(".", 1)[0] not in children:
                out.add(f"{path}.{name}" if path else name)
    return frozenset(out)


def frozen(model: nn.Module) -> dict[str, FrozenCodes]:
    """Held parameters by the name the parameter had."""
    out = {}
    for path, owner in model.named_modules():
        for attr, q in _held(owner).items():
            out[f"{path}.{attr}" if path else attr] = q
    return out


_DTYPES = {str(d).removeprefix("torch."): d for d in (torch.float32, torch.bfloat16, torch.float16)}


def held_dtypes(model: nn.Module) -> dict[str, str]:
    """Each held parameter's dtype by the name the parameter had: what its decoded weight is cast to before the layer
    reads it, the dtype the parameter had when it was installed. A checkpoint and a gathered record keep it, so a
    load in the stored dtypes holds each parameter as it was held (`hold_in`), where the model it builds would give
    every parameter the build dtype (an fp32 island's linear in a base stored in bf16)."""
    out = {}
    for path, owner in model.named_modules():
        for attr in _held(owner):
            out[f"{path}.{attr}" if path else attr] = str(owner._frozen_codes_dtype[attr]).removeprefix("torch.")
    return out


def hold_in(model: nn.Module, dtypes: Mapping[str, str]) -> None:
    """Each held parameter of `dtypes` (`held_dtypes`' form) cast to that dtype after its decode from here on. The map
    must name exactly the model's held parameters, each a floating dtype."""
    held = frozen(model)
    if set(dtypes) != set(held):
        raise ValueError(f"held dtypes for {sorted(set(dtypes) ^ set(held))[:3]} that are not, or are not alone, the "
                         "model's held parameters")
    unknown = sorted({d for d in dtypes.values() if d not in _DTYPES})
    if unknown:
        raise ValueError(f"a held parameter's dtype is one of {sorted(_DTYPES)}, got {unknown}")
    for name, dtype in dtypes.items():
        owner, attr = _owner(model, name)
        owner._frozen_codes_dtype[attr] = _DTYPES[dtype]
        if attr not in owner.__dict__.get(_KEPT, {}):
            _placeholder(owner, attr, held[name])


def check(model: nn.Module, sites: SiteMap) -> None:
    """Refuses a model whose held parameters, or their sites, are not the map's: what a resumed or loaded run
    checks before it trains (the frozen-code counterpart of the two-bit contract's check)."""
    held = {n: q.site for n, q in frozen(model).items()}
    expected = {}
    for pattern, site in sites.sites.items():
        hits = [n for n in held if re.fullmatch(pattern, n)]
        if not hits:
            raise ValueError(f"site pattern {pattern!r} holds no parameter of this model")
        expected.update({n: site for n in hits})
    if held != expected:
        diff = sorted(set(held) ^ set(expected)) or sorted(n for n in held if held[n] != expected[n])
        raise ValueError(f"the model's held parameters are not the site map's: {diff}")


def trained_names(model: nn.Module) -> dict[str, tuple[str, ...]]:
    """The trainable parameters of every held parameter, by optimizer group (`KINDS`)."""
    groups: dict[str, list[str]] = {k: [] for k in KINDS}
    prefix = {id(q): f"{path}." if path else "" for path, q in model.named_modules() if isinstance(q, FrozenCodes)}
    for q in [m for m in model.modules() if isinstance(m, FrozenCodes)]:
        for local, p in q.named_parameters(recurse=False):
            kind = "rotation" if local == "angles" else local
            groups[kind].append(prefix[id(q)] + local)
    return {k: tuple(sorted(v)) for k, v in groups.items()}


def param_groups(model: nn.Module, rates: Mapping[str, float]) -> list[dict]:
    """Optimizer groups for the kinds `rates` names, each with its own rate; a kind it leaves out does not train.
    Each group says what it holds (`kind`), as `w2.distill.stage_optimizer`'s do."""
    unknown = sorted(set(rates) - set(KINDS))
    if unknown:
        raise ValueError(f"unknown kinds {unknown}; known: {list(KINDS)}")
    names = trained_names(model)
    return [{"params": [model.get_parameter(n) for n in names[k]], "lr": lr, "base": lr, "kind": k}
            for k, lr in rates.items() if names[k]]


def _sharded(model: nn.Module) -> list[str]:
    """The held parameters of which this rank holds only its part right now (`mesh.shard`), by name."""
    # Imported here: checkpoint.load imports this module, and a load should not start the loop and torch's
    # distributed runtime with it.
    from kilearn import mesh as kmesh

    return sorted(n for n, q in frozen(model).items() if any(kmesh.sharded(p) for p in q.parameters()))


def to_plain(model: nn.Module) -> tuple[str, ...]:
    """Every held parameter back to a dense parameter of its decoded weight, in its original dtype (the plain
    export a downstream converter reads). Returns their names. A sharded model is refused: a rank holds its part
    of each trained tensor, which decodes to nothing. Its state is gathered first (`mesh.full_state`) and loaded
    into a model held alike (`install(fit=False)`)."""
    parts = _sharded(model)
    if parts:
        raise ValueError(f"the model is sharded: this rank holds its part of {len(parts)} held parameters, e.g. "
                         f"{parts[:3]}. Gather the state (mesh.full_state), load it into a model held alike "
                         "(install(fit=False)), and export that")
    names = []
    for path, owner in list(model.named_modules()):
        held = _held(owner)
        for attr, q in held.items():
            with torch.no_grad():  # in fp32 whatever the training decoded in (`decode_in`), then the layer's dtype
                dense = q(torch.float32).to(owner._frozen_codes_dtype[attr])
            delattr(owner, attr + SUFFIX)
            owner.__dict__.get(_KEPT, {}).pop(attr, None)
            if attr in owner.__dict__:
                del owner.__dict__[attr]
            owner.register_parameter(attr, nn.Parameter(dense))
            names.append(f"{path}.{attr}" if path else attr)
        if held:
            for hook in getattr(owner, _HOOK):
                hook.remove()
            del owner.__dict__[_HOOK], owner.__dict__["_frozen_codes_dtype"]
            owner.__dict__.pop(_KEPT, None)
    return tuple(sorted(names))


def rotation_moved(model: nn.Module, mesh=None) -> float:
    """The largest |angle| of any trained rotation, in radians: zero until the angles move.

    On a mesh (`mesh`: the run's, from `mesh.join`) each rank takes the largest of its own part of every sharded
    set of angles, and the largest over the ranks is the model's: a collective, which every rank calls at the same
    point. A set that is whole on this rank is read as it is. A sharded model without its mesh is refused: a rank's
    own largest would come back as the model's."""
    from kilearn import mesh as kmesh  # imported here: see `_sharded`

    angles = [q.angles.detach() for q in frozen(model).values() if hasattr(q, "angles")]
    parts = [kmesh.local(a) for a in angles if kmesh.sharded(a)]
    if parts and mesh is None:
        raise ValueError("the model is sharded: give rotation_moved the run's mesh, or this rank's largest angle "
                         "would be reported as the model's")
    largest = max([float(a.abs().max()) for a in angles if not kmesh.sharded(a) and a.numel()], default=0.0)
    if mesh is None:
        return largest
    mine = max([float(a.abs().max()) for a in parts if a.numel()], default=0.0)
    return max(largest, *kmesh.gather(mine, mesh))


# --- re-assignment: moving held codes along the gradient ------------------------------------------------------------

_PICK_ELEMENTS = 1 << 24  # distances computed at once in `reassign`: vectors x entries x dim, 64 MB in fp32


def _check_move(alpha, cap) -> None:
    numbers = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (alpha, cap))
    if not numbers or not 0 <= alpha < math.inf or not 0 <= cap <= 1:
        raise ValueError(f"alpha is a finite number, zero or more, and cap a share from 0 to 1; got {alpha!r}, {cap!r}")


def _neighbour_gap(book: torch.Tensor) -> float:
    """The median, over a table's entries, of the distance from an entry to its nearest other entry. Taken a block
    of entries at a time (`_PICK_ELEMENTS`): the whole matrix of distances of a 16-bit table is 2^32 of them. Each
    distance is computed on its own, never through a product of matrices, so the blocks do not change it."""
    n = book.shape[0]
    if n < 2:
        return 0.0
    nearest_ = torch.empty(n, dtype=book.dtype, device=book.device)
    rows = max(1, _PICK_ELEMENTS // n)
    for start in range(0, n, rows):
        block = book[start:start + rows]
        apart = torch.cdist(block, book, compute_mode="donot_use_mm_for_euclid_dist")
        own = torch.arange(block.shape[0], device=book.device)
        apart[own, own + start] = math.inf
        nearest_[start:start + rows] = apart.amin(-1)
    return float(nearest_.median())


@torch.no_grad()
def reassign(q: FrozenCodes, grad: torch.Tensor, *, alpha: float, cap: float,
             parts: Mapping[str, torch.Tensor] | None = None) -> tuple[torch.Tensor, dict[str, list[int]]]:
    """New codes for a parameter on a codebook grid, moved along `grad`, the gradient of its dense weight (the
    layer's basis; it is rotated into the stored basis here). Nothing of `q` is changed.

    For each code vector, with d its decode (entry times the row scales of its weights) and g the gradient there:

    - the target is t = d − η·g, with η = `alpha` × the table's median gap between neighbouring entries × the
      |row scale| of each weight of the vector;
    - the candidate is the entry whose decode is nearest to t (a tie: the lower index);
    - its gain is the first-order fall of the loss less the move's size, g·(d − d_new) − Σ (d − d_new)² / 2η:
      the amount by which the candidate is nearer to t than d is, over 2η, where a vector's weights share η.

    A vector switches when its candidate is another entry with a gain above zero and it is among the largest
    `cap` × (the matrix's vector count) gains of its matrix (an expert of a stacked parameter; a tie in gain: the
    earlier vector). The target is the gradient's and never the nearest entry to a weight the codes came from:
    with `alpha` zero or a zero gradient nothing switches, whatever the codes are.

    `grad` is in the units the caller's loss gives it; η is not scaled by its size. `parts` gives the trained
    tensors to read (codebook, row_scales, and angles where the rotation trains) in place of the module's own,
    for a model whose parameters this rank holds in part; the storage's rounding is applied to them as in a
    forward. Returns the codes, in the dtype and shape of `q.codes`, and per matrix the counts `vectors`,
    `candidates` and `switched`."""
    grid, site = q.site.grid, q.site
    if not isinstance(grid, Codebook):
        raise ValueError(f"re-assignment is built for a codebook grid; this parameter is on {site.name}")
    _check_move(alpha, cap)
    if tuple(grad.shape) != q.shape:
        raise ValueError(f"the gradient of a {list(q.shape)} weight has its shape, got {list(grad.shape)}")
    parts = dict(parts or {})
    read = {name: parts.get(name, p).detach() for name, p in q.named_parameters(recurse=False)}
    if "angles" not in read and hasattr(q, "angles"):
        read["angles"] = q.angles  # a fixed rotation's: a buffer, whole everywhere
    if site.storage is not None:
        read.update({n: site.storage.kept(read[n], scale=n in _SCALES) for n in ("codebook", "row_scales")})
    out, inp = q.shape[-2:]
    stacked = len(q.shape) == 3
    lead = (lambda t: t) if stacked else (lambda t: t.unsqueeze(0))
    grads, rows, books = lead(grad.detach()), lead(read["row_scales"]), lead(read["codebook"])
    new = lead(q.codes).clone()
    tables = grid.tables(out)
    books = books if tables is not None else books.unsqueeze(1)  # [E, tables, entries, dim]
    n = new.shape[-1]
    table_of = (torch.arange(n, device=new.device) // inp * grid.dim // grid.rows_per_table if tables is not None
                else torch.zeros(n, dtype=torch.long, device=new.device))
    counts = {"vectors": [], "candidates": [], "switched": []}
    budget = int(cap * n + 1e-9)  # the share of the count, rounded down; 0.29 of 100 is 29, not 28.99...
    chunk = max(1, _PICK_ELEMENTS // (grid.entries * grid.dim))
    for e in range(new.shape[0]):  # a matrix at a time: nothing here is as large as the stacked parameter
        g = grads[e].to(books.dtype)
        if site.rotation is not None:
            angles = read["angles"]
            g = q._rotate_in(g, angles if angles.dim() == 2 else angles[e])
        g = _vectors(g, grid)  # [n, dim]
        scales = _vectors(rows[e].unsqueeze(-1).expand(out, inp), grid)  # each weight's row scale
        codes = _index(new[e])
        best = torch.zeros(n, dtype=g.dtype, device=g.device)  # a vector's gain; zero where it stays
        pick = codes.clone()
        for t in range(books.shape[1]) if alpha > 0 else ():  # with no step every target is where it is
            book = books[e, t]
            gap = _neighbour_gap(book)
            where = (table_of == t).nonzero().squeeze(-1)
            for part in where.split(chunk):
                s, ge, now = scales[part], g[part], codes[part]
                d = s * book[now]
                eta = alpha * gap * s.abs()
                target = d - eta * ge
                nearest_ = ((s.unsqueeze(1) * book.unsqueeze(0) - target.unsqueeze(1)) ** 2).sum(-1).argmin(-1)
                moved = d - s * book[nearest_]
                size = torch.where(eta > 0, moved ** 2 / (2 * eta).clamp_min(torch.finfo(eta.dtype).tiny),
                                   torch.zeros_like(moved))
                gain = (ge * moved).sum(-1) - size.sum(-1)
                gain = torch.where((nearest_ != now) & (gain > 0), gain, torch.zeros_like(gain))
                best[part], pick[part] = gain, nearest_
        candidates = int((best > 0).sum())
        if candidates > budget:  # the largest gains; among equal gains the earlier vector
            keep = torch.sort(best, descending=True, stable=True).indices[:budget]
            chosen = torch.zeros(n, dtype=torch.bool, device=best.device)
            chosen[keep] = True
        else:
            chosen = best > 0
        new[e] = torch.where(chosen, pick, codes).to(new.dtype)
        counts["vectors"].append(n)
        counts["candidates"].append(candidates)
        counts["switched"].append(int(chosen.sum()))
    return (new if stacked else new[0]), counts


class Reassignment:
    """Rounds of `reassign` over groups of held parameters, one group a round, in turn: what a training loop calls
    between optimizer steps.

        rounds = vq.Reassignment(model, groups, alpha=..., cap=..., measure=held_out, noise=...)
        rounds.collect()     # the group in turn starts summing its dense gradients
        ...                  # optimizer steps, as before
        record = rounds.round()

    `groups` are lists of held parameters' names (`frozen(model)`), each on a codebook grid: the layers of a model
    in a few groups, the experts alone, whatever the run re-assigns. Only the group in turn collects a gradient,
    one more tensor of the weight's size for each of its parameters, from `collect()` to `round()`.

    `round()` re-assigns each parameter of the group from the mean gradient of the backward passes since `collect()`
    and puts the new codes in place. `gradient` says in what unit `reassign` is given it ("rms" unless said):

    - "rms": the mean gradient over its root mean square across the parameter (every expert of a stacked one). A
      weight whose gradient is the typical one then has its target moved by `alpha` gaps, whatever the loss's
      scale, the batch's size or the number of passes a step is cut into. A parameter whose gradient is zero
      moves nothing.
    - "raw": the mean gradient as it is. `alpha` is then in the loss's units, and what it moves changes with how
      the loss is normalised and how a step is cut into backward passes.

    With `measure` (a function of no argument that returns a number to keep low,
    such as the divergence from a teacher on a fixed held-out batch) it reads the number before and after, and
    puts the old codes back when it rose by more than `noise`. Nothing else is touched: the trained parts and the
    optimizer's state for them carry on through a switch. It returns the round's record and moves the turn on.

    On a mesh (`mesh`: the run's) every rank calls `collect()` and `round()` at the same points. The gradient is the
    mean over every rank's backward passes, the trained parts are read whole, and `measure` must itself return the
    same number on every rank. After the round the ranks compare a checksum of the group's codes, and a rank that
    holds other codes than the rest stops the run. `turn` is the index of the group next in turn: a resumed run
    passes the one it saved."""

    def __init__(self, model: nn.Module, groups: Sequence[Sequence[str]], *, alpha: float, cap: float,
                 gradient: str = "rms", measure: Callable[[], float] | None = None, noise: float = 0.0, mesh=None,
                 turn: int = 0):
        held = frozen(model)
        self.groups = [tuple(group) for group in groups]
        named = [n for group in self.groups for n in group]
        unknown = sorted(set(named) - set(held))
        if not self.groups or not all(self.groups) or unknown or len(set(named)) != len(named):
            raise ValueError("the groups of a re-assignment are non-empty lists of held parameters, each named once"
                             + (f"; not held: {unknown[:3]}" if unknown else ""))
        other = sorted(n for n in named if not isinstance(held[n].site.grid, Codebook))
        if other:
            raise ValueError(f"re-assignment is built for a codebook grid; not on one: {other[:3]}")
        if not 0 <= turn < len(self.groups) or noise < 0:
            raise ValueError(f"turn is a group's index (0 to {len(self.groups) - 1}) and noise zero or more")
        _check_move(alpha, cap)
        if gradient not in ("rms", "raw"):
            raise ValueError(f"gradient is 'rms' (over its root mean square) or 'raw' (as it is), got {gradient!r}")
        self.model, self.alpha, self.cap, self.measure, self.noise = model, alpha, cap, measure, float(noise)
        self.gradient = gradient
        self.mesh, self.turn, self._open = mesh, turn, False

    def _group(self) -> dict[str, FrozenCodes]:
        held = frozen(self.model)
        return {name: held[name] for name in self.groups[self.turn]}

    def collect(self) -> None:
        """The group in turn starts summing its dense gradients, from zero."""
        for q in self._group().values():
            q.collect()
        self._open = True

    def discard(self) -> None:
        """Stop collecting and drop what was collected, without a round."""
        for q in self._group().values():
            q.collect(False)
        self._open = False

    @torch.no_grad()
    def round(self) -> dict[str, Any]:
        """One round on the group in turn (see the class). The record: `group` (its index), `backwards` (the passes
        the gradient is the mean of), `vectors`, `candidates` and `switched` (over the group), `before` and
        `after` (the measure; None without one), `kept` (False: the gate took the round back, and the codes are
        the old ones) and `checksum` (of the group's codes as the round left them)."""
        from kilearn import mesh as kmesh  # imported here: see `_sharded`

        if not self._open:
            raise RuntimeError("a round re-assigns from the gradients collected since collect(); collect() was not called")
        mesh, group = self.mesh, self._group()
        whole = lambda t: t.full_tensor() if kmesh.sharded(t) else t
        gradients, backwards = {}, None
        for name, q in group.items():  # the same order on every rank: each reduction is a collective
            gradient, passes = q.collected()
            if mesh is not None:
                gradient = torch.zeros(q.shape, device=q.codes.device) if gradient is None else gradient
                kmesh.total_(gradient, mesh)
                passes = int(kmesh.total([passes], mesh)[0])
            if not passes:
                raise RuntimeError(f"no backward pass reached {name} since collect(): there is no gradient to move along")
            if backwards not in (None, passes):
                raise RuntimeError(f"the group's parameters saw different numbers of backward passes ({backwards} "
                                   f"and {passes}): one gradient would weigh more than another")
            gradient.div_(passes)  # in place: the sum is not needed again, and it is as large as the weight
            if self.gradient == "rms":
                typical = float(gradient.pow(2).mean().sqrt())
                if typical > 0:
                    gradient.div_(typical)
            gradients[name], backwards = gradient, passes
            q.collect(False)
        self._open = False
        before = None if self.measure is None else float(self.measure())
        old, totals = {}, {"vectors": 0, "candidates": 0, "switched": 0}
        for name, q in group.items():
            parts = {n: whole(p) for n, p in q.named_parameters(recurse=False)}
            codes, counts = reassign(q, gradients.pop(name), alpha=self.alpha, cap=self.cap, parts=parts)
            old[name] = q.codes.clone()
            q.codes.copy_(codes)
            for key in totals:
                totals[key] += sum(counts[key])
        after = None if self.measure is None else float(self.measure())
        kept = after is None or after <= before + self.noise  # a measure that is not a number keeps nothing
        if not kept:
            for name, q in group.items():
                q.codes.copy_(old[name])
        digest = hashlib.sha256()
        for name, q in group.items():
            digest.update(name.encode())
            digest.update(q.codes.cpu().numpy().tobytes())
        checksum = digest.hexdigest()
        if mesh is not None:
            told = kmesh.gather(checksum, mesh)
            if len(set(told)) != 1:
                raise RuntimeError(f"after a round of re-assignment the ranks hold different codes for group "
                                   f"{self.turn} (checksums {[c[:12] for c in told]}): they are no longer one model")
        record = {"group": self.turn, "backwards": backwards, **totals, "before": before, "after": after,
                  "kept": kept, "checksum": checksum}
        self.turn = (self.turn + 1) % len(self.groups)
        return record


def grid_bits(model: nn.Module) -> float:
    """Bits a weight over every held parameter, counting codes, scales/mins/row scales at 16 bits and codebooks
    at 16 bits an entry; signs and angles left out (fixed size, not per weight)."""
    bits = weights = 0
    for q in frozen(model).values():
        n = math.prod(q.shape)
        weights += n
        grid = q.site.grid
        if isinstance(grid, Affine):
            bits += n * grid.bits + 32 * q.affine_scales.numel()
        else:
            bits += (n // grid.dim) * grid.bits + 16 * (q.codebook.numel() + q.row_scales.numel())
    return bits / weights if weights else 0.0
