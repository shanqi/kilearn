"""Import of a published ternary model — a GGUF file in llama.cpp's Qwen3.5 layout whose large matrices are stored
ternary in a Hadamard-rotated basis — as a kilearn model on a two-bit contract.

What the file holds, and what this undoes: llama.cpp's tensor names and its changes to values (one added to norm
weights, −exp of the decay, the value heads of the linear-attention block reordered from grouped to tiled); the
fold W·D·H along the input of every matrix the file names, with one sign vector per input width; the token
embedding stored with its rows rotated; and ternary blocks, a two-bit code per weight and one FP16 scale per 128.

The matrices the contract declares become two-bit linears in the file's own basis, with the file's signs and scales.
Everything else — norms, the small recurrent projections, and the vocabulary tables, whatever they were stored as —
is taken back to fp32 in the original basis and is protected.

Nothing here was run against a published file when it was written: the layout was read from llama.cpp's converter
and from measurements of the files. So an import checks itself. Every name must map, every shape and byte count
must fit, and with the 16-bit model the file was made from, every rotated matrix must agree with it in sign.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import PretrainedConfig

from kilearn import model as km
from kilearn import onboard
from kilearn import params as kp
from kilearn import w2

__all__ = ["File", "fold", "load", "on_offsets", "placed_in_cells"]


F32, F16, BF16, Q2_0, PQ2_0 = 0, 1, 30, 42, 142  # ggml tensor types; 142 is an extension's, 34 bytes per 128 weights
FLOATS = {F32: torch.float32, F16: torch.float16, BF16: torch.bfloat16}
TERNARY = {Q2_0: (64, 18), PQ2_0: (128, 34)}  # weights per block, bytes per block: 16 or 32 code bytes and an FP16
_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
_NUMPY = {0: "u1", 1: "i1", 2: "<u2", 3: "<i2", 4: "<u4", 5: "<i4", 6: "<f4", 7: "?", 10: "<u8", 11: "<i8", 12: "<f8"}

_GLOBAL = {"token_embd.weight": "model.embed_tokens.weight", "output_norm.weight": "model.norm.weight",
           "output.weight": "lm_head.weight"}
_LAYER = {
    "attn_norm.weight": "input_layernorm.weight", "post_attention_norm.weight": "post_attention_layernorm.weight",
    "ffn_gate.weight": "mlp.gate_proj.weight", "ffn_up.weight": "mlp.up_proj.weight",
    "ffn_down.weight": "mlp.down_proj.weight",
    "attn_q.weight": "self_attn.q_proj.weight", "attn_k.weight": "self_attn.k_proj.weight",
    "attn_v.weight": "self_attn.v_proj.weight", "attn_output.weight": "self_attn.o_proj.weight",
    "attn_q_norm.weight": "self_attn.q_norm.weight", "attn_k_norm.weight": "self_attn.k_norm.weight",
    "attn_qkv.weight": "linear_attn.in_proj_qkv.weight", "attn_gate.weight": "linear_attn.in_proj_z.weight",
    "ssm_beta.weight": "linear_attn.in_proj_b.weight", "ssm_alpha.weight": "linear_attn.in_proj_a.weight",
    "ssm_out.weight": "linear_attn.out_proj.weight", "ssm_conv1d.weight": "linear_attn.conv1d.weight",
    "ssm_norm.weight": "linear_attn.norm.weight", "ssm_dt.bias": "linear_attn.dt_bias", "ssm_a": "linear_attn.A_log",
}


def hf_name(name: str) -> str:
    """llama.cpp's name for a Qwen3.5 tensor → the Hugging Face parameter name. An unknown name raises."""
    if name in _GLOBAL:
        return _GLOBAL[name]
    head, _, rest = name.partition(".")
    index, _, leaf = rest.partition(".")
    if head != "blk" or not index.isdigit() or leaf not in _LAYER:
        raise KeyError(f"no Hugging Face name for the tensor {name!r}")
    return f"model.layers.{index}.{_LAYER[leaf]}"


@dataclass(frozen=True)
class Info:
    shape: tuple[int, ...]  # as torch would have it: the file's dimensions reversed, [out, in] for a matrix
    type: int
    offset: int  # from the start of the tensor data


class File:
    """A GGUF file's metadata and tensor table, and its tensors on demand."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        with self.path.open("rb") as f:
            if f.read(4) != b"GGUF":
                raise ValueError(f"{path} is not a GGUF file")
            version, n_tensors, n_values = struct.unpack("<IQQ", f.read(20))
            if version not in (2, 3):
                raise ValueError(f"unsupported GGUF version {version}")
            self.meta = {}
            for _ in range(n_values):
                key = self._string(f)
                self.meta[key] = self._value(f, struct.unpack("<I", f.read(4))[0])
            self.tensors: dict[str, Info] = {}
            for _ in range(n_tensors):
                name = self._string(f)
                (n_dims,) = struct.unpack("<I", f.read(4))
                dims = struct.unpack(f"<{n_dims}Q", f.read(8 * n_dims))
                kind, offset = struct.unpack("<IQ", f.read(12))
                self.tensors[name] = Info(tuple(reversed(dims)), kind, offset)
            alignment = self.meta.get("general.alignment", 32)
            self.data_start = f.tell() + (-f.tell()) % alignment
        size = self.path.stat().st_size - self.data_start
        ordered = sorted(self.tensors.items(), key=lambda item: item[1].offset)
        for (name, info), following in zip(ordered, [i.offset for _, i in ordered[1:]] + [size]):
            room = following - info.offset
            if not 0 <= room - self.nbytes(name) < alignment:  # a wrong block size shows here, before any decode
                raise ValueError(f"tensor {name!r} of type {info.type} and shape {list(info.shape)} needs "
                                 f"{self.nbytes(name)} bytes; the file gives it {room}")

    @staticmethod
    def _string(f) -> str:
        (n,) = struct.unpack("<Q", f.read(8))
        return f.read(n).decode("utf-8")

    def _value(self, f, kind: int):
        if kind in _SCALAR:
            return struct.unpack(_SCALAR[kind], f.read(struct.calcsize(_SCALAR[kind])))[0]
        if kind == 8:
            return self._string(f)
        if kind == 9:
            element, count = struct.unpack("<IQ", f.read(12))
            if element in _NUMPY:
                return np.frombuffer(f.read(count * np.dtype(_NUMPY[element]).itemsize), dtype=_NUMPY[element]).tolist()
            return [self._value(f, element) for _ in range(count)]
        raise ValueError(f"unknown GGUF value type {kind}")

    def nbytes(self, name: str) -> int:
        info = self.tensors[name]
        count = math.prod(info.shape)
        if info.type in FLOATS:
            return count * (4 if info.type == F32 else 2)
        if info.type in TERNARY:
            weights, size = TERNARY[info.type]
            if len(info.shape) != 2 or info.shape[1] % 128:
                raise ValueError(f"ternary tensor {name!r} must be a matrix whose input width is a multiple of 128")
            return count // weights * size
        raise ValueError(f"tensor {name!r} has type {info.type}, which this importer does not read")

    def _raw(self, name: str) -> np.ndarray:
        info = self.tensors[name]
        return np.memmap(self.path, dtype=np.uint8, mode="r", offset=self.data_start + info.offset,
                         shape=(self.nbytes(name),))

    def floats(self, name: str) -> torch.Tensor:
        """A tensor stored as floats, as fp32."""
        info = self.tensors[name]
        return torch.frombuffer(bytearray(self._raw(name)), dtype=FLOATS[info.type]).reshape(info.shape).float()

    def ternary(self, name: str) -> tuple[torch.Tensor, torch.Tensor]:
        """A ternary matrix as codes [out, in] (0, 1, 2 for −1, 0, +1) and FP16 scales [out, in/128].

        Type 42 is llama.cpp's Q2_0: blocks of 64 weights, an FP16 scale and then 16 code bytes, the earliest weight
        in the low bits; two neighbouring blocks share a scale. Type 142 is one block per 128 weights; llama.cpp does
        not have it, so which end the scale sits at is settled by the data: at the wrong end, code bytes are read as
        scales and scale bytes as codes, and the unused code 3 appears."""
        info = self.tensors[name]
        out, width = info.shape
        weights, size = TERNARY[info.type]
        blocks = np.asarray(self._raw(name)).reshape(out, width // weights, size)
        layouts = []
        for scale_first in ((True,) if info.type == Q2_0 else (True, False)):
            scales = np.ascontiguousarray(blocks[..., :2] if scale_first else blocks[..., -2:]).view("<f2")[..., 0]
            packed = blocks[..., 2:] if scale_first else blocks[..., :-2]
            codes = ((packed[..., None] >> np.arange(0, 8, 2, dtype=np.uint8)) & 3).reshape(out, width)
            if not (codes == 3).any() and np.isfinite(scales).all() and (scales >= 0).all():
                layouts.append((codes, scales))
        if len(layouts) != 1:
            raise ValueError(f"ternary tensor {name!r} (type {info.type}): {len(layouts)} block layouts decode to "
                             "codes 0..2 and finite nonnegative scales; expected exactly one")
        codes, scales = layouts[0]
        if weights == 64:
            pairs = scales.reshape(out, -1, 2)
            if (pairs[..., 0] != pairs[..., 1]).any():
                raise ValueError(f"ternary tensor {name!r}: neighbouring blocks of 64 do not share a scale")
            scales = pairs[..., 0]
        return torch.from_numpy(codes.copy()), torch.from_numpy(scales.copy())

    def values(self, name: str) -> torch.Tensor:
        """Any tensor as fp32 values, in the basis it is stored in."""
        if self.tensors[name].type in FLOATS:
            return self.floats(name)
        codes, scales = self.ternary(name)
        return w2.dequantize(codes.unflatten(1, (-1, 128)), scales, w2.T128).flatten(1)


@dataclass(frozen=True)
class Fold:
    """The file's Hadamard fold (`prism.hadamard.*`): W·D·H along the input of each named matrix."""

    block: int
    signs: dict[int, torch.Tensor]  # by input width, int8
    folded: frozenset[str]  # matrices stored as W·D·H
    rows: frozenset[str]  # tables whose rows are stored rotated: a lookup needs the inverse
    grouped_out: bool  # the linear-attention output projection keeps its value heads grouped


def fold(meta: dict) -> Fold:
    key = lambda name, default=None: meta.get(f"prism.hadamard.{name}", default)
    if key("transform") != "normalized-sylvester-walsh-hadamard" or key("axis") != "input-last-dimension":
        raise ValueError(f"unknown Hadamard fold: transform {key('transform')!r} along {key('axis')!r}")
    block = key("block_size")
    if type(block) is not int or block < 2 or block & (block - 1):
        raise ValueError("the fold's block size must be a power of two")
    widths, values = key("sign_widths", []), key("sign_values", [])
    if key("sign_mode") != "explicit" or sum(widths) != len(values) or any(w % block for w in widths):
        raise ValueError("the fold must carry explicit signs: one value per coordinate of each listed width")
    signs, position = {}, 0
    for width in widths:
        part = torch.tensor(values[position:position + width], dtype=torch.int8)
        position += width
        if bool((part.abs() != 1).any()):
            raise ValueError(f"the signs of width {width} are not all +1 or -1")
        signs[width] = part
    inverse = frozenset(key("inverse_weight_names", []))
    if not inverse <= {"token_embd.weight"}:
        raise ValueError(f"rows stored rotated are expected for the token embedding only, got {sorted(inverse)}")
    return Fold(block, signs, frozenset(key("weight_names", [])), inverse, bool(key("gdn_v_grouped", False)))


def _tiled_to_grouped(n: int, keys: int, per_key: int, head: int) -> torch.Tensor:
    """llama.cpp stores value heads tiled, [per_key, keys, head]; Hugging Face has them grouped, [keys, per_key,
    head]. The index that takes a tiled axis back: grouped = tiled[index]."""
    tiled_from_grouped = torch.arange(n).reshape(keys, per_key, head).permute(1, 0, 2).reshape(n)
    return torch.argsort(tiled_from_grouped)


def _rows(config: PretrainedConfig, name: str, n: int) -> torch.Tensor | None:
    """The row order of a linear-attention tensor in Hugging Face's layout, as an index into the file's; None where
    the two are the same. Only the value heads move, and only when there are more of them than key heads."""
    keys, values = config.linear_num_key_heads, config.linear_num_value_heads
    if keys == values or "linear_attn." not in name:
        return None
    per_key, key_dim, value_dim = values // keys, config.linear_key_head_dim, config.linear_value_head_dim
    leaf = name.rsplit("linear_attn.", 1)[1]
    if leaf in ("in_proj_qkv.weight", "conv1d.weight"):
        fixed = 2 * keys * key_dim
        return torch.cat([torch.arange(fixed), fixed + _tiled_to_grouped(n - fixed, keys, per_key, value_dim)])
    if leaf == "in_proj_z.weight":
        return _tiled_to_grouped(n, keys, per_key, value_dim)
    if leaf in ("in_proj_a.weight", "in_proj_b.weight", "A_log", "dt_bias"):
        return _tiled_to_grouped(n, keys, per_key, 1)
    return None


def _protected(file: File, fold_: Fold, config: PretrainedConfig, name: str, target: str) -> torch.Tensor:
    """A tensor that stays fp32: its values in the original basis and in Hugging Face's convention."""
    value = file.values(name)
    if name in fold_.folded or name in fold_.rows:  # both come back by the same operation: (stored · H) · D
        if value.shape[-1] not in fold_.signs:
            raise KeyError(f"{name}: the file has no signs for an input width of {value.shape[-1]}")
        value = w2.signed_fwht_inverse(value, fold_.signs[value.shape[-1]], fold_.block)
    if target.endswith("norm.weight") and not target.endswith("linear_attn.norm.weight"):
        value = value - 1  # llama.cpp stores 1 + w
    elif target.endswith(".A_log"):
        value = (-value).log()  # stored as −exp(A_log)
    elif target.endswith("conv1d.weight"):
        value = value[:, None, :]  # stored squeezed: [channels, kernel]
    rows = _rows(config, target, value.shape[0])
    if rows is not None:
        value = value[rows]
    if target.endswith("linear_attn.out_proj.weight") and config.linear_num_key_heads != config.linear_num_value_heads:
        if name in fold_.folded and not fold_.grouped_out:
            raise ValueError(f"{name} is folded and its value heads are not marked as grouped")
        if name not in fold_.folded:  # stored tiled along the input
            per_key = config.linear_num_value_heads // config.linear_num_key_heads
            value = value[:, _tiled_to_grouped(value.shape[1], config.linear_num_key_heads, per_key,
                                               config.linear_value_head_dim)]
    return value.contiguous()


def _cosine(a: torch.Tensor, b: torch.Tensor, step: int = 1 << 22) -> float:
    """The cosine of two tensors as flat vectors, accumulated in float64 a piece at a time. In fp32 the three sums
    of a billion-element embedding table lose their low bits differently, by enough to report a cosine above 1."""
    a, b = a.flatten(), b.flatten()
    dot = norm_a = norm_b = 0.0
    for start in range(0, a.numel(), step):
        x, y = a[start:start + step].double(), b[start:start + step].double()
        dot, norm_a, norm_b = dot + float(x @ y), norm_a + float(x @ x), norm_b + float(y @ y)
    return dot / math.sqrt(norm_a * norm_b) if norm_a and norm_b else 0.0


# Where an imported weight starts inside its level's interval, in units of the scale. The file gives a weight's
# level, not the latent it was rounded from. On the level itself — 3 on the four-level grid, 1 on the ternary one —
# it would sit on the surrogate's clipping boundary and never receive a gradient; so an outer level starts inside
# its interval. A ternary zero has no level on the four-level grid and takes the inner one on the side of the
# teacher's weight; `zero_start` says where in that level's interval, in units of the scale, its latent begins:
# 1 is the level itself, the centre of the interval, a full scale from the decision line.
# Or "teacher": the magnitude the 16-bit weight has in the same basis, held to TEACHER_ZERO scales so that it stays
# inside the inner level's interval (0, 2) with a margin from both of its ends.
OUTER = {"w2": 2.5, "t128": 0.75}
ZERO_START = 1.0
TEACHER_ZERO = (0.25, 1.75)

# `latents="teacher"`: every latent placed by the 16-bit weight, not at a fixed point of its level. A fixed point
# is at least half a scale from every decision line, and a run moves a latent a few hundredths of a scale, so the
# codes of a start placed that way hardly change, far less than those of a start whose latents are the 16-bit
# weights. The size of a latent is what says how easily its code changes; the file does not
# store it, and the 16-bit weight in the same basis is the evidence there is. A weight whose 16-bit value lies
# inside its code's interval starts at that value, no closer than NEAR to a line. A weight whose 16-bit value
# contradicts its code starts on the code's side of the line between the two, spread from NEAR to FAR from it, the
# stronger contradictions nearer — spread, since a pile of such weights at one distance would cross together
# (every zero 0.001 of a scale from its line can cross in the first steps).
# Distances are in scales of the four-level grid, a third of the file's scale.
NEAR, FAR = 0.05, 0.5


def _spread(order: torch.Tensor, nearest_first: bool) -> torch.Tensor:
    """A distance from NEAR to FAR for each element, evenly over the elements in the order of `order`: the lowest
    value nearest when `nearest_first`, else the highest."""
    n = order.numel()
    if n == 0:
        return order.new_empty(0)
    rank = torch.empty(n, dtype=torch.float32)
    rank[order.argsort()] = torch.arange(n, dtype=torch.float32) / max(1, n - 1)
    return NEAR + (FAR - NEAR) * (rank if nearest_first else 1.0 - rank)


def _placed(level: torch.Tensor, reference: torch.Tensor, per_weight: torch.Tensor, grid) -> torch.Tensor:
    """The latents of `latents="teacher"`: for each weight the file's level (−1, 0, +1), the 16-bit weight in the
    same basis and the scale of its group on `grid`. The codes are the file's, as with a fixed point."""
    unit = 1.0 if grid is w2.W2 else 1.0 / 3.0  # the four-level grid's scale is a third of the ternary one
    near, far = NEAR * unit, FAR * unit
    line = 2.0 if grid is w2.W2 else 0.5  # between a zero (or the inner level) and an outer level, in scales
    top = float(grid.outer)  # the surrogate gradient's boundary
    position = reference / per_weight.clamp_min(w2.FP16_TINY)
    size, shape = position.abs().flatten(), level.shape
    level, position = level.flatten(), position.flatten()
    out = torch.zeros_like(position)
    outer = level != 0
    with_code = outer & (position.sign() == level) & (size >= line)
    out[with_code] = (level * size.clamp(line + near, top - near))[with_code]
    against = outer & ~with_code
    along = torch.where(position.sign() == level, size, -size)[against]  # how far along the code's side
    out[against] = level[against] * (line + _spread(along, True) * unit)
    side = torch.where(position >= 0, 1.0, -1.0)  # a zero takes the 16-bit weight's side
    inner = ~outer
    within = inner & (size < line)
    floor = near if grid is w2.W2 else 0.0  # the four-level grid has a line at 0; the ternary zero's interval has none
    out[within] = (side * size.clamp(floor, line - near))[within]
    beyond = inner & ~within
    out[beyond] = side[beyond] * (line - _spread(size[beyond], False) * unit)
    return out.reshape(shape) * per_weight


# On a grid with group offsets a latent can be placed by the 16-bit weight inside its code's cell instead of on
# the level's centre (`placed_in_cells`). A centre is at least half a scale from every decision line, and a run
# moves a latent a few hundredths of a scale: placed there, almost no code can change. The 16-bit weight in the
# same basis is the evidence there is of where inside its cell a weight lies. Distances are in the group's scales.
CELL_NEAR, CELL_FAR = 0.05, 0.5


def _ranked(values: torch.Tensor, lowest_nearest: bool) -> torch.Tensor:
    """A distance from CELL_NEAR to CELL_FAR for each element, evenly over the elements in the order of their
    values: the lowest value nearest when `lowest_nearest`, else the highest."""
    n = values.numel()
    if n == 0:
        return values.new_empty(0)
    rank = torch.empty(n, dtype=torch.float32)
    rank[values.argsort()] = torch.arange(n, dtype=torch.float32) / max(1, n - 1)
    return CELL_NEAR + (CELL_FAR - CELL_NEAR) * (rank if lowest_nearest else 1.0 - rank)


def placed_in_cells(level: torch.Tensor, offset: torch.Tensor, reference: torch.Tensor,
                    per_weight: torch.Tensor) -> torch.Tensor:
    """The masters of a ternary file on the four-level grid with group offsets, each placed by the 16-bit weight
    inside its code's cell. `level` is the file's −1, 0, +1 [out, width]; `offset` each group's offset, +1 or −1
    [out, width/32]; `reference` the 16-bit weight in the same basis; `per_weight` each weight's scale, half the
    file's. Returned relative to the grid, as that grid's masters are held: the weight less s·o.

    The code is the file's: level 2·level − o of (−3, −1, +1, +3), with the cell (−3, −2), (−2, 0), (0, 2) or
    (2, 3) around it — two decision lines, or one line and the surrogate's boundary at an outer level. The
    16-bit weight's position in the same units is w/s − o. Inside its code's cell, that position is the latent,
    no closer than CELL_NEAR to an edge. Across one of the cell's decision lines — the 16-bit weight contradicts
    the code — the latent starts on the code's side of that line, spread from CELL_NEAR to CELL_FAR from it, the
    stronger contradictions nearer: spread, since a pile of such weights at one distance would cross together.
    Beyond an outer level it is held just inside the boundary."""
    o = offset.repeat_interleave(32, dim=1)
    code = (2.0 * level - o).flatten()
    position = (reference / per_weight.clamp_min(w2.FP16_TINY) - o).flatten()
    low = torch.where(code == -3, -3.0, code - 1.0)
    high = torch.where(code == 3, 3.0, code + 1.0)
    out = position.clamp(low + CELL_NEAR, high - CELL_NEAR)
    under = (position < low) & (code != -3)  # across the cell's lower decision line
    over = (position > high) & (code != 3)  # across its upper one
    out[under] = low[under] + _ranked((position - low)[under], True)  # ranked by how far across its own line
    out[over] = high[over] - _ranked((position - high)[over], False)
    return out.reshape(level.shape) * per_weight


def on_offsets(level: torch.Tensor, scales: torch.Tensor, reference: torch.Tensor | None, bits: int,
               latents: str = "level") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
    """A ternary matrix on the four-level grid with group offsets: `level` the file's −1, 0, +1 [out, width],
    `scales` its scale per 128 [out, width/128], `reference` the 16-bit weight in the same basis (needed for
    offsets wider than a bit and for `latents="teacher"`). Returns the scale and the offset of every group of 32,
    the masters relative to their grid, and what was not exact.

    Each group of 128 becomes four groups of 32 at half its scale with an offset of one scale, so the file's
    −s, 0, +s are three of the four levels and every weight decodes to the file's value. One case cannot: a scale
    at the bottom of FP16's range (under 2^-13) whose half is not an FP16 value. Its nearest FP16 half is taken —
    zero for the smallest scale there is, which leaves that group structurally zero — and its nonzero weights are
    off by at most 2^-24, half the smallest FP16 step. They are counted in the returned dict (`inexact_weights`,
    `inexact_groups` of 128, `largest_error`, and `largest_scale`, the largest file scale among those groups).
    A weight that is not the file's value in any other group is an error, and raises."""
    scale = w2.round_to_fp16(scales.double() / 2).float().repeat_interleave(4, dim=1)
    per_weight = scale.repeat_interleave(32, dim=1)
    offset = torch.ones_like(scale)
    if bits > 1:  # the spare level's side: where more of the teacher's weights lie beyond it
        beyond = 3.0 * per_weight  # 1.5 of the file's scales
        plus = (reference > beyond).unflatten(1, (-1, 32)).sum(-1)
        minus = (reference < -beyond).unflatten(1, (-1, 32)).sum(-1)
        offset = torch.where(minus > plus, -1.0, 1.0)
    if latents == "teacher":
        latent = placed_in_cells(level, offset, reference, per_weight)
    else:
        code = 2.0 * level - offset.repeat_interleave(32, dim=1)  # the code's level: −3 … +3, less the offset
        centre = torch.where(code.abs() == 3, OUTER["w2"] * code.sign(), code)
        latent = centre * per_weight  # relative to the group's grid: the value less s·o
    made = (w2._fast_levels(latent.unflatten(1, (-1, 32)), scale.clamp_min(w2.FP16_TINY)[..., None], w2.W2)
            + offset[..., None]) * scale[..., None]
    file_value = level * scales.float().repeat_interleave(128, dim=1)
    differ = made.flatten(1) != file_value
    halved = 2.0 * w2.round_to_fp16(scales.double() / 2) == scales.double()  # per group of 128: its half is an FP16 value
    bad = differ & halved.repeat_interleave(128, dim=1)
    if bool(bad.any()):
        row, column = (int(i) for i in bad.nonzero()[0])
        theirs = scales.float().repeat_interleave(128, dim=1)[bad]
        raise ValueError(f"{int(bad.sum())} weights are not the file's values on the grid with offsets, in groups whose "
                         f"scale has an exact FP16 half (file scales {float(theirs.min()):g} to {float(theirs.max()):g}; "
                         f"the first, at [{row}, {column}]: level {float(level[row, column]):g}, file value "
                         f"{float(file_value[row, column]):g}, made {float(made.flatten(1)[row, column]):g}): the "
                         "placement is wrong")
    inexact = {"inexact_weights": int(differ.sum()), "inexact_groups": int((~halved).sum()),
               "largest_error": float((made.flatten(1) - file_value).abs().max()) if bool(differ.any()) else 0.0,
               "largest_scale": float(scales.float()[~halved].max()) if bool((~halved).any()) else 0.0}
    return scale, offset, latent, inexact


def load(path: str | Path, config: PretrainedConfig, precision: str, *, teacher: nn.Module | None = None,
         min_agreement: float = 0.75, zero_start: float | str = ZERO_START, latents: str = "level",
         tables_from: str = "file", weights: str = "file") -> tuple[nn.Module, dict]:
    """The file as a model of `config` on `precision`, a shared-sign contract in the file's block width, and a
    report of what was read and how it compares with `teacher`, the 16-bit model the file was made from.

    On the ternary grid the file's codes and scales are the model's, exactly. On the four-level grid each group
    of 128 becomes four groups of 32 at a third of its scale: ±s is ±3 thirds, and a zero, which that grid cannot
    hold, becomes ± a third on the side of the teacher's weight in the same basis — so the teacher is required. Its
    latent starts `zero_start` scales from the decision line, in (0, 2): 1, the default, is the centre of the level,
    and a flip needs the latent to travel a whole scale. Next to the line (0.001) a third of all the weights could
    change sign in the first steps. Or
    "teacher": each zero starts at the magnitude of the teacher's weight, held between 0.25 and 1.75 scales. The
    forward at the start is the same for every choice: a zero is ± a third of the file's scale.

    On the four-level grid with group offsets (`w2m<b>`) the file's values are the model's, exactly: each group
    of 128 becomes four groups of 32 at half its scale with an offset of one scale, so that its levels are
    (−2, 0, +2, +4) half-scales and the file's −s, 0, +s are three of them. The fourth, the spare level, is on
    the plus side at 1 bit; with wider offsets a group takes the minus side (offset −1) where more of the
    teacher's weights lie beyond 1.5 scales on that side than on the other. The one exception is a scale at the
    bottom of FP16's range whose half is not an FP16 value: its weights are off by at most 2^-24, and the report
    counts them (`inexact`, and per site). Every latent starts on its level's
    centre, a zero's too, held relative to its group's grid as that grid's masters are, and `zero_start` is not
    used; or, with `latents="teacher"`, where the 16-bit weight puts it inside its code's cell (`placed_in_cells`),
    the values still the file's. With a teacher, every folded matrix must agree with it in sign on at least `min_agreement` of its
    nonzero weights (chance is one half), and the decoded embedding must point the teacher's way.

    Three choices beyond the file as it is, each needing the teacher. `latents="teacher"`: the file's codes, each
    latent placed by the 16-bit weight inside its level (`_placed`) instead of at a fixed point, so that codes the
    16-bit model is unsure of can change. `tables_from="teacher"`: the two vocabulary tables are the 16-bit model's,
    not the file's ternary ones. `weights="teacher"`: only the file's basis and scales are taken — the latents are
    the 16-bit weights in that basis, their codes decided by rounding on the file's scales, and every other tensor
    is the 16-bit model's; the four-level grid only. The report then gives, per matrix, the share of weights whose
    rounded code is the file's.
    """
    if latents not in ("level", "teacher") or tables_from not in ("file", "teacher") or weights not in ("file", "teacher"):
        raise ValueError('latents is "level" or "teacher"; tables_from and weights are "file" or "teacher"')
    if teacher is None and (latents, tables_from, weights) != ("level", "file", "file"):
        raise ValueError("placing latents by the 16-bit weights, or taking its tables or weights, needs the teacher")
    if latents == "teacher" and zero_start != ZERO_START:
        raise ValueError('latents="teacher" places every latent, the zeros too: it takes no zero_start')
    if zero_start != "teacher" and (isinstance(zero_start, (bool, str)) or not isinstance(zero_start, (int, float))
                                    or not 0 < zero_start < 2):
        raise ValueError('zero_start is where a zero\'s latent begins inside the inner level, in scales: a number in '
                         '(0, 2), or "teacher" for the magnitude of the teacher\'s weight')
    scheme = kp.contract(precision).w2
    file = File(path)
    fold_ = fold(file.meta)
    if scheme is None or not scheme.shared_signs or scheme.block != fold_.block:
        raise ValueError(f"the file is folded in blocks of {fold_.block} with one sign vector per width; "
                         f"{precision!r} is not a shared-sign contract of that block width")
    grid = w2.GRIDS[scheme.grid]
    if grid is w2.W2 and teacher is None and scheme.offset_bits != 1:
        raise ValueError("on the four-level grid a ternary zero, or a group's spare level, has to take a side: pass "
                         "the 16-bit teacher")
    if weights == "teacher" and (grid is not w2.W2 or latents == "teacher" or scheme.offset_bits):
        raise ValueError('weights="teacher" rounds the 16-bit weights on the four-level grid: its latents are those '
                         'weights, and it is not for a ternary contract or a grid with a minimum')
    named = dict(teacher.named_parameters()) if teacher is not None else {}
    model = km.build(config, dtype=torch.float32, init=False)  # the strict load below writes every tensor
    eligible = onboard.w2_linears(model, precision)
    w2.rebuild(model, eligible, scheme)
    sites = w2.linears(model)
    state, report = {}, {"path": str(path), "precision": precision, "block": fold_.block, "sites": {}, "protected": {}}
    if scheme.offset_bits:  # what of the file a grid with offsets could not hold exactly: nothing, on most files
        report["inexact"] = {"inexact_weights": 0, "inexact_groups": 0, "largest_error": 0.0, "largest_scale": 0.0}
    for name in file.tensors:
        target = hf_name(name)
        site = target.removesuffix(".weight")
        if site not in sites:
            state[target] = _protected(file, fold_, config, name, target)
            if target in named:
                reference = named[target].detach().float()
                if reference.shape == state[target].shape:
                    report["protected"][target] = _cosine(state[target], reference)
                table = target in ("model.embed_tokens.weight", "lm_head.weight")
                if weights == "teacher" or (table and tables_from == "teacher"):
                    state[target] = reference.clone()  # the 16-bit model's own; the cosine above is the file's
            continue
        module = sites[site]
        if name not in fold_.folded or file.tensors[name].type not in TERNARY:
            raise ValueError(f"{name} is a declared two-bit linear, and the file does not store it folded and ternary")
        if (target.endswith("linear_attn.out_proj.weight") and not fold_.grouped_out
                and config.linear_num_key_heads != config.linear_num_value_heads):
            raise ValueError(f"{name} is folded and its value heads are not marked as grouped")  # as _protected
        codes, scales = file.ternary(name)
        rows = _rows(config, target, codes.shape[0])
        if rows is not None:
            codes, scales = codes[rows], scales[rows]
        width = codes.shape[1]
        if (module.out_features, module.width, module.block) != (codes.shape[0], width, fold_.block):
            raise ValueError(f"{name} is {list(codes.shape)} in blocks of {fold_.block}; the model's {site} is "
                             f"[{module.out_features}, {module.width}] in blocks of {module.block}")
        if width not in fold_.signs:
            raise KeyError(f"{name}: the file has no signs for an input width of {width}")
        signs = fold_.signs[width]
        level = codes.float() - 1.0  # −1, 0, +1
        reference = None
        if teacher is not None:
            reference = w2.signed_fwht(teacher.get_submodule(site).weight.detach().float(), signs, fold_.block)
            nonzero = level != 0
            count = int(nonzero.sum())  # counted as integers: a mean of fifty million fp32 ones is not exact
            agreement = int(((level.sign() == reference.sign()) & nonzero).sum()) / count if count else 1.0
            report["sites"][site] = {"sign_agreement": agreement, "zeros": 1.0 - count / nonzero.numel()}
        extra = {}
        if grid is w2.T128:
            scale = scales.float()
            per_weight = scale.repeat_interleave(128, dim=1)
            latent = _placed(level, reference, per_weight, grid) if latents == "teacher" else OUTER["t128"] * level * per_weight
        elif scheme.offset_bits:
            try:
                scale, offset, latent, inexact = on_offsets(level, scales, reference, scheme.offset_bits, latents)
            except ValueError as error:
                raise ValueError(f"{name}: {error}") from None
            for key, value in inexact.items():  # summed, or the largest, over the file's matrices
                report["inexact"][key] = max(report["inexact"].get(key, 0), value) if key.startswith("largest") else (
                    report["inexact"].get(key, 0) + value)
            if inexact["inexact_weights"] or inexact["inexact_groups"]:
                report["sites"].setdefault(site, {}).update(inexact)
            extra = {f"{site}.w2_offset": offset}
            if teacher is not None:
                report["sites"][site]["spare_level_minus"] = float((offset < 0).float().mean())
        else:
            scale = w2.round_to_fp16(scales.double() / 3).float().repeat_interleave(4, dim=1)
            side = torch.where(reference >= 0, 1.0, -1.0)
            per_weight = scale.repeat_interleave(32, dim=1)
            if weights == "teacher":  # the file's basis and scales; the weights, and so the codes, the 16-bit model's
                latent = reference * (per_weight > 0)  # a structurally zero group stays one
                rounded = w2.quantize(latent.unflatten(1, (-1, 32)), scale, grid).flatten(1)
                files = torch.where(level != 0, 1.5 + 1.5 * level, 1.5 + 0.5 * side).to(rounded.dtype)  # codes 0..3
                live = per_weight > 0
                report["sites"][site]["code_agreement"] = int(((rounded == files) & live).sum()) / max(1, int(live.sum()))
            elif latents == "teacher":
                latent = _placed(level, reference, per_weight, grid)
            else:
                if zero_start == "teacher":  # where the scale is 0 the group is structurally zero and so is the latent
                    start = (reference.abs() / per_weight.clamp_min(w2.FP16_TINY)).clamp(*TEACHER_ZERO)
                else:
                    start = zero_start
                latent = torch.where(level != 0, OUTER["w2"] * level, start * side) * per_weight
        state.update({f"{site}.weight": latent, f"{site}.w2_init_scale": scale, f"{site}.w2_rho": torch.zeros_like(scale),
                      f"{site}.w2_signs": signs.clone(), **extra})
    if "lm_head.weight" not in state and "lm_head.weight" in km.stored_state(model):
        if "lm_head.weight" in named and (weights == "teacher" or tables_from == "teacher"):
            state["lm_head.weight"] = named["lm_head.weight"].detach().float().clone()
        else:
            state["lm_head.weight"] = state["model.embed_tokens.weight"].clone()  # the file ties them; this config does not
    if weights == "teacher":
        agreements = [s["code_agreement"] for s in report["sites"].values()]
        report["code_agreement"] = sum(agreements) / len(agreements) if agreements else None
    km.load_state_strict(model, state)
    w2.check_shared_signs(model)
    agreements = [s["sign_agreement"] for s in report["sites"].values()]
    report["min_sign_agreement"] = min(agreements) if agreements else None
    if agreements and min(agreements) < min_agreement:
        worst = min(report["sites"], key=lambda n: report["sites"][n]["sign_agreement"])
        raise ValueError(f"{worst} agrees in sign with the teacher on {min(agreements):.3f} of its nonzero weights "
                         f"(chance is 0.5, the floor {min_agreement}): the layout, the fold or the row order is not "
                         "what this importer assumes, or this is not the file's teacher")
    embedding = report["protected"].get("model.embed_tokens.weight")
    if embedding is not None and embedding < 0.5:
        raise ValueError(f"the decoded token embedding has cosine {embedding:.3f} with the teacher's: its rows did "
                         "not come back to the original basis")
    if kp.contract(precision).tables is not None:  # the file's tables, back in the original basis, put on the grid
        w2.install_tables(model, *onboard.tables(model, precision), kp.contract(precision).tables)
    return model, report
