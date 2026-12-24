"""Fused Triton kernels for a codebook grid's narrow decode (`vq._NarrowDecode`), on a card.

The decode in torch takes a stacked parameter in chunks and still writes several intermediates the size of the
weight: the codes widened to int64 indices, the gathered fp32 vectors, their transpose into the matrix, the product
with the row scales; then the narrow copy. On a 35B mixture of experts that was ~10 ms a call for one [256, 1024,
2048] parameter, read and written many times over, where the weight itself is ~1 GB in bf16.

Here one kernel reads each code once and writes each narrow weight once (`decode`): entry times row scale in fp32,
rounded once to the narrow dtype (to nearest, ties to even; bfloat16 on the bits, `_bf16_bits`), the torch decode's
result to the bit. The backward (`backward`) reads the upstream gradient once: it sums each row's gradient times
its entries (the row scales' gradient) in the kernel, and writes each weight's contribution to its entry's gradient,
the upstream gradient times the row scale, with the entry's slot, for a bincount a component to sum by entry
(`vq._book_sums`): a table has few entries, each read by thousands of weights, and atomics on so few addresses wait
on one another.

The module imports anywhere; the kernels are defined where Triton is (`available`, checked by `vq._fused`). With
TRITON_INTERPRET=1 they run on the CPU in Triton's interpreter, as the tests run them where there is no card.
"""

from __future__ import annotations

import torch

try:  # the module imports anywhere; the kernels are defined only where Triton is
    import triton
    import triton.language as tl
except ImportError:
    triton = tl = None


def available() -> bool:
    """Whether Triton is installed here, so the kernels are defined."""
    return triton is not None


# The kernels, module-level (a kernel finds the kernels it calls among its module's names). Under TRITON_INTERPRET=1,
# read as they are defined, they run in Triton's interpreter.
if triton is not None:
    @triton.jit
    def _place(r, c, n_cols, DIM: tl.constexpr, AXIS: tl.constexpr):
        """Matrix element (r, c): its vector in storage order and its component. Axis 0 cuts vectors down the rows
        (vector p·in + i is rows dim·p … at column i), axis 1 along a row."""
        if AXIS == 0:
            v = (r // DIM)[:, None] * n_cols + c[None, :]
            comp = (r % DIM)[:, None] + c[None, :] * 0
        else:
            v = r[:, None] * (n_cols // DIM) + (c // DIM)[None, :]
            comp = (c % DIM)[None, :] + r[:, None] * 0
        return v, comp


    @triton.jit
    def _slot(codes_e, v, r, mask, entries, rpt, WIDE16: tl.constexpr, TABLES: tl.constexpr):
        """Each element's entry in its matrix's tables flattened: its code, offset by its table where each block of
        `rpt` rows has a table of its own. 9-16 bit codes are int16, read back unsigned."""
        code = tl.load(codes_e + v, mask=mask, other=0).to(tl.int32)
        if WIDE16:
            code = code & 0xFFFF
        if TABLES:
            code += ((r // rpt) * entries)[:, None]
        return code


    @triton.jit
    def _bf16_bits(x):
        """fp32 `x` rounded to bfloat16 to nearest, ties to even, as its 16 bits: the rounding torch's cast does, done
        on the bits so it does not rest on how a Triton build casts (its CPU interpreter truncates). Finite values: a
        NaN may come out an infinity, and a weight is never one."""
        bits = x.to(tl.uint32, bitcast=True)
        bits = bits + 0x7FFF + ((bits >> 16) & 1)
        return (bits >> 16).to(tl.uint16).to(tl.int16, bitcast=True)


    @triton.jit
    def _decode_kernel(codes, book, rows, out, n_rows, n_cols, n_vec, slots, entries, rpt,
                       DIM: tl.constexpr, AXIS: tl.constexpr, WIDE16: tl.constexpr, TABLES: tl.constexpr,
                       BF16: tl.constexpr, BR: tl.constexpr, BC: tl.constexpr):
        e = tl.program_id(2).to(tl.int64)
        r = tl.program_id(0) * BR + tl.arange(0, BR)
        c = tl.program_id(1) * BC + tl.arange(0, BC)
        in_r = r < n_rows
        mask = in_r[:, None] & (c < n_cols)[None, :]
        v, comp = _place(r, c, n_cols, DIM, AXIS)
        slot = _slot(codes + e * n_vec, v, r, mask, entries, rpt, WIDE16, TABLES)
        entry = tl.load(book + e * slots * DIM + slot * DIM + comp, mask=mask, other=0.0)
        scale = tl.load(rows + e * n_rows + r, mask=in_r, other=0.0)
        value = entry * scale[:, None]
        if BF16:  # `out` is the bfloat16 result seen as int16
            value = _bf16_bits(value)
        tl.store(out + e * n_rows * n_cols + r[:, None] * n_cols + c[None, :], value.to(out.dtype.element_ty),
                 mask=mask)


    @triton.jit
    def _backward_kernel(codes, book, rows, grad, d_rows, slot_out, parts, n_rows, n_cols, n_vec, slots, entries, rpt,
                         part_stride, DIM: tl.constexpr, AXIS: tl.constexpr, WIDE16: tl.constexpr, TABLES: tl.constexpr,
                         WANT_ROWS: tl.constexpr, WANT_BOOK: tl.constexpr, BR: tl.constexpr, BC: tl.constexpr):
        e = tl.program_id(1).to(tl.int64)
        r = tl.program_id(0) * BR + tl.arange(0, BR)
        in_r = r < n_rows
        scale = tl.load(rows + e * n_rows + r, mask=in_r, other=0.0)
        acc = tl.zeros([BR], dtype=tl.float32)
        for c0 in range(0, n_cols, BC):
            c = c0 + tl.arange(0, BC)
            mask = in_r[:, None] & (c < n_cols)[None, :]
            v, comp = _place(r, c, n_cols, DIM, AXIS)
            slot = _slot(codes + e * n_vec, v, r, mask, entries, rpt, WIDE16, TABLES)
            g = tl.load(grad + e * n_rows * n_cols + r[:, None] * n_cols + c[None, :], mask=mask,
                        other=0.0).to(tl.float32)
            if WANT_ROWS:
                entry = tl.load(book + e * slots * DIM + slot * DIM + comp, mask=mask, other=0.0)
                acc += tl.sum(g * entry, axis=1)
            if WANT_BOOK:
                # component k of vector v of matrix e at parts[k·part_stride + e·n_vec + v]; its slot, once a vector,
                # matrix e's slots after the chunk's earlier matrices'
                tl.store(parts + comp * part_stride + e * n_vec + v, g * scale[:, None], mask=mask)
                tl.store(slot_out + e * n_vec + v, (e * slots + slot).to(tl.int32), mask=mask & (comp == 0))
        if WANT_ROWS:
            tl.store(d_rows + e * n_rows + r, acc, mask=in_r)


def _common(books: torch.Tensor, codes: torch.Tensor, grid, out: int, inp: int) -> dict:
    tables = books.dim() == 4
    return dict(n_rows=out, n_cols=inp, n_vec=codes.shape[-1], slots=books[0].numel() // grid.dim,
                entries=grid.entries, rpt=grid.rows_per_table if tables else 1, DIM=grid.dim, AXIS=grid.axis,
                WIDE16=codes.dtype == torch.int16, TABLES=tables)


def decode(books: torch.Tensor, rows: torch.Tensor, codes: torch.Tensor, grid, out: int, inp: int,
           dtype: torch.dtype) -> torch.Tensor:
    """[c, out, in] in `dtype`: matrices `codes` [c, n] decoded from `books` [c, (tables,) entries, dim] (fp32) times
    `rows` [c, out] (fp32), each weight rounded once."""
    result = torch.empty(codes.shape[0], out, inp, dtype=dtype, device=codes.device)
    br, bc = 8, 128
    _decode_kernel[(triton.cdiv(out, br), triton.cdiv(inp, bc), codes.shape[0])](
        codes.contiguous(), books.float().contiguous(), rows.float().contiguous(),
        result.view(torch.int16) if dtype == torch.bfloat16 else result,
        **_common(books, codes, grid, out, inp), BF16=dtype == torch.bfloat16, BR=br, BC=bc)
    return result


def backward(books: torch.Tensor, rows: torch.Tensor, codes: torch.Tensor, grad: torch.Tensor, grid, out: int,
             inp: int, *, want_rows: bool, want_book: bool):
    """For matrices `codes` [c, n] and upstream `grad` [c, out, in]: the row scales' gradient [c, out] (fp32; None
    unless `want_rows`), and for the entries' (None unless `want_book`) each vector's slot among the chunk's tables
    flattened [c·n] (int32) and its components' contributions [dim, c·n] (fp32), in storage order."""
    c, n = codes.shape
    d_rows = torch.empty(c, out, dtype=torch.float32, device=codes.device) if want_rows else None
    slots = torch.empty(c * n, dtype=torch.int32, device=codes.device) if want_book else None
    parts = torch.empty(grid.dim, c * n, dtype=torch.float32, device=codes.device) if want_book else None
    dummy = torch.empty(1, device=codes.device)
    br, bc = 4, 256
    _backward_kernel[(triton.cdiv(out, br), c)](
        codes.contiguous(), books.float().contiguous(), rows.float().contiguous(), grad.contiguous(),
        d_rows if want_rows else dummy, slots if want_book else dummy, parts if want_book else dummy,
        part_stride=c * n, **_common(books, codes, grid, out, inp), WANT_ROWS=want_rows, WANT_BOOK=want_book,
        BR=br, BC=bc)
    return d_rows, slots, parts


__all__ = ["available", "backward", "decode"]
