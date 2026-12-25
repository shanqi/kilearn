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

from kilearn.w2.grid import (FP16_MAX, FP16_TINY, GRIDS, GROUP, Grid, H32, IDENTITY, OFFSETS, Scheme, T128, V4, W2, W4,
                             padded_width)
from kilearn.w2.reference import _hard_signs, fwht_block, inverse_transform, pack_group, transform, unpack_group
from kilearn.w2.codec import (Packed, _BYTE_SHIFTS, _LANE_SHIFTS, _QUANTA, _Rotate, _SHRINK, _fwht, _ids,
                              _many_level_candidates, _signs_for, _value, decode, dequantize, encode, fit_offsets,
                              fit_scales, from_bytes, linear, live_lanes, pack_codes, pack_signs, quantize,
                              round_to_fp16, seeded_signs, signed_fwht, signed_fwht_inverse, to_bytes, unpack_codes,
                              unpack_signs, zero_extend)
from kilearn.w2.rotation import (ANGLES, FACTORS, FUSED, HELD_PRODUCT, HELD_ROTATION, ROTATION_PRODUCTS, SHARED_ANGLES,
                                 SIGN_BOUND, Factored, _FactoredTurn, _Reflect, _Turn, _TurnStaged, _angles_mark,
                                 _butterfly, _factored, _factored_back, _full_fp32, _hard_flips, _mix_stage, _rebased,
                                 _reflect, _sign_gradient, _staged, _staged_back, _turned, angle_shape, butterfly,
                                 factor_split, factors, split_products)
from kilearn.w2.hard import (_HardLinear, _LOG_RANGE, _Offset, _fast_levels, _levels, _offset_held, _offset_value,
                             _scale, hard_w2, levels, offset_value)
from kilearn.w2.layer import W2Linear
from kilearn.w2.training import (SHARED_SIGNS, SharedAngles, SharedSigns, _sign_latents, angle_names,
                                 check_shared_signs, fix_rotation, fix_signs, fuse, hold_rotation, latent_names,
                                 linears, offset_names, offsets_in_use, rebuild_rotation, release_rotation,
                                 rotation_moved, scale_names, sign_latent_names, signs_flipped, table_latent_names,
                                 table_scale_names, tables, train_rotation, train_signs, unfuse)
from kilearn.w2.convert import (GridEmbedding, TiedEmbedding, _lookup, _replace, _replace_tables, dense_weight, export,
                                install, install_tables, rebuild, rebuild_tables, to_plain)

__all__ = ["ANGLES", "DENSE_BLOCK", "Grid", "GridEmbedding", "OFFSETS", "Scheme", "SharedAngles", "TiedEmbedding", "V4",
           "W2Linear", "angle_names", "angle_shape", "butterfly", "check_shared_signs", "decode", "dense_weight",
           "export", "factors", "fix_rotation", "fix_signs", "fuse", "hold_rotation", "install", "latent_names",
           "levels", "linears", "offset_names", "offset_value", "offsets_in_use", "quantize", "rebuild",
           "rotation_moved", "round_to_fp16", "scale_names", "seeded_signs", "sign_latent_names", "signed_fwht",
           "signs_flipped", "split_products", "table_latent_names", "table_scale_names", "tables", "to_bytes", "to_plain",
           "train_rotation", "train_signs", "unfuse"]


# Up to this width a trained block's rotation is one matrix product (`_Turn`, `_turned`); wider blocks go stage by
# stage (`_TurnStaged`). 1,024: on a 27B's linears (block 1,024, fp32 products on a GB200) a
# pass of forward and backward over 400 linears took about 28 s by stages and 15 s as products: ten stages of a dozen
# small operations each, in every linear, cost more than one product with a 4 MB matrix. The two sum a block's terms
# in another order, so they agree to fp32 rounding, not to the bit (tests/test_w2_rotation.py runs its claims both
# ways). The stages stay for wider blocks, and are what a test reaches by setting this lower. This is the default: a
# scheme's own `dense_block` sets the line for the linears made with it (`Scheme.products_to`).
DENSE_BLOCK = 1024
