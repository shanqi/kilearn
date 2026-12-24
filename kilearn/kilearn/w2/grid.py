"""The grids and the scheme of two-bit weights: the levels a group is held to (`Grid`), what a precision contract
says about its two-bit linears (`Scheme`), the groups' offsets (`OFFSETS`) and the padding rule (`padded_width`).

Part of `kilearn.w2`, which exports its names; this module exports none of its own. `Scheme.products_to` reads
`DENSE_BLOCK` from the package, where it is bound, when the rotation is taken."""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field

__all__: list[str] = []


GROUP = 32  # weights per scale, along the input dimension; also the width of the Hadamard block
FP16_MAX = 65504.0  # the largest finite FP16
FP16_TINY = 2.0 ** -24  # the smallest positive FP16: an active group's scale never rounds to zero


@dataclass(frozen=True)
class Grid:
    """The levels a group's weights are held to, in units of the group's scale: ±inner and ±outer. Two grids fit a
    two-bit code. On the four-level grid codes 0..3 are −3, −1, +1, +3, the thresholds −2s, 0, +2s. On the ternary
    grid codes 0..2 are −1, 0, +1, the thresholds ∓s/2. The sixteen-level grid is the four-level one continued:
    codes 0..15 are the odd integers −15 … +15, the thresholds the even multiples of s between them, four bits a
    weight; it is the vocabulary tables'. A tie goes to the upper level on all three."""

    name: str
    group: int  # weights per scale, along the input dimension
    inner: int  # the smaller magnitude: 1, or 0 for a grid with a zero level
    outer: int  # the largest magnitude, and the clipping boundary of the surrogate gradient

    @property
    def codes(self) -> int:
        """How many codes the grid uses: the odd integers up to ±outer, or −1, 0, +1."""
        return self.outer + 1 if self.inner else 3

    @property
    def bits(self) -> int:
        return 2 if self.codes <= 4 else 4


W2 = Grid("w2", 32, 1, 3)
T128 = Grid("t128", 128, 0, 1)
W4 = Grid("w4", 32, 1, 15)
GRIDS = {grid.name: grid for grid in (W2, T128, W4)}


@dataclass(frozen=True)
class Scheme:
    """What a precision contract says about its two-bit linears: the grid, the input basis, and whose signs.

    `transform` is "identity" or "signed-fwht<B>": signs, then a normalized Hadamard block of width B (a power of
    two) along the input. With `shared_signs` every linear of one input width uses one sign vector, so that the
    rotation is one change of basis of an activation however many projections read it; without, each linear has
    its own, drawn from the seed and its name.

    `dense_block` is how a trained rotation is computed, not what: up to that block width as one matrix product,
    wider blocks stage by stage. None leaves it to `DENSE_BLOCK`, read when the rotation is taken. The two ways sum
    a block's terms in another order and agree to fp32 rounding, so the field is no part of the scheme's identity:
    it is left out of equality and the hash, and a model whose linears set it is still its contract's."""

    grid: str = "w2"
    transform: str = "identity"
    shared_signs: bool = False
    offset_bits: int = 0  # the width of each group's offset, its "minimum": 0 is none (`OFFSETS`)
    dense_block: int | None = field(default=None, compare=False)  # see `products_to`; None = `DENSE_BLOCK`

    def __post_init__(self):
        if self.grid not in GRIDS:
            raise ValueError(f"unknown grid {self.grid!r}; known: {sorted(GRIDS)}")
        if self.offset_bits not in OFFSETS:
            raise ValueError(f"a group's offset is {sorted(OFFSETS)} bits wide, got {self.offset_bits!r}")
        if self.offset_bits and (self.grid != "w2" or self.transform == "identity"):
            # The ternary grid has its zero already. And without a transform the zero extension of a padded row
            # must decode to zero, which a group with an offset does not.
            raise ValueError("a group's offset belongs to the four-level grid in a rotated basis")
        block = self.block
        if block is not None and (block < 2 or block & (block - 1)):
            raise ValueError("a Hadamard block width is a power of two")
        if self.shared_signs and block is None:
            raise ValueError("shared signs belong to a transform; identity has none")
        if self.dense_block is not None and (type(self.dense_block) is not int or self.dense_block < 0):
            raise ValueError(f"a dense block is a width of 0 or more, or None for DENSE_BLOCK; got {self.dense_block!r}")

    @property
    def products_to(self) -> int:
        """The widest block whose trained rotation is one matrix product: `dense_block`, or `DENSE_BLOCK` now."""
        return sys.modules[__package__].DENSE_BLOCK if self.dense_block is None else self.dense_block

    @property
    def block(self) -> int | None:
        """The Hadamard block width, or None without a transform."""
        if self.transform == "identity":
            return None
        if not self.transform.startswith("signed-fwht") or not self.transform[11:].isdigit():
            raise ValueError(f"unknown transform {self.transform!r}: identity, or signed-fwht<B>")
        return int(self.transform[11:])

    def layout(self, in_features: int) -> tuple[int, int | None]:
        """The stored width of an input of `in_features`, and the Hadamard block it is rotated in.

        The width is a multiple of the scale group and of the block (`padded_width`). An input narrower than the
        block is not stretched to it: it is rotated as one block of its own padded width, the next power of two
        the group divides. So `signed-fwht4096` means blocks of 4096 wherever the input has them."""
        group = GRIDS[self.grid].group
        if self.block is None:
            return padded_width(in_features, group), None
        if padded_width(in_features, group) >= self.block:
            return padded_width(in_features, math.lcm(group, self.block)), self.block
        narrow = 1 << (padded_width(in_features, group) - 1).bit_length()
        return narrow, narrow


# A group's offset by its width in bits: the fraction bits f of its steps, and the smallest and largest step count
# k. The group decodes to s × (level + k / 2^f): the four levels moved by a multiple of 2^-f of the group's scale.
# One bit is whole scales, k = 0 or 1: today's grid, or s × (−2, 0, +2, +4), the grid with a zero. Four bits are
# quarter scales, k = −8 … 7, and eight are 32nds, k = −128 … 127. They are nested: every 1-bit grid is a 4-bit
# grid and every 4-bit grid an 8-bit one.
OFFSETS = {0: None, 1: (0, 0, 1), 4: (2, -8, 7), 8: (5, -128, 127)}

IDENTITY, H32 = Scheme(), Scheme(transform="signed-fwht32")
V4 = Scheme(grid="w4")  # the vocabulary tables: sixteen levels, one scale per 32 along a row, no transform


def padded_width(in_features: int, multiple: int = GROUP) -> int:
    """The padding rule: an input width that is not a multiple of the scale group — and of the Hadamard block, where
    there is one — is zero-extended to the next one.

    The weight row and the activation are both extended with zeros, before any transform, so the product is
    unchanged. Without a transform the extension lanes stay zero: they are left out of the scale fit (`live`), carry
    the grid's zero-scale code and meet a zero activation. Under a transform they are mixed into the block like any
    other lane, are stored like any other lane and take part in the product. Storage is counted on the padded
    width: on the four-level grid, out × padded/16 code words and out × padded/32 scales.
    """
    if type(in_features) is not int or in_features < 1:
        raise ValueError("an input width is a positive integer")
    return -(-in_features // multiple) * multiple
