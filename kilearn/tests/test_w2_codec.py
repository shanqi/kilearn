"""T0: the two-bit codec and its input basis (kilearn/w2/reference.py, codec.py; the precision spec, "Two-bit weights").

The golden bytes and the hand-derived values here are the oracle: they do not come from the code under test. The
plain-Python reference is held to them, and the batched codec to the reference. Each claim has a negative control.
"""

import math
import struct
from bisect import bisect_right

import pytest
import torch

from kilearn import w2

pytestmark = pytest.mark.t0

ASCENDING = [-3.0, -1.0, 1.0, 3.0] * 8  # the four codes in order, eight times: every code word is 0xe4e4e4e4
GOLDEN = bytes.fromhex("e4 e4 e4 e4 e4 e4 e4 e4 00 3c")  # two little-endian words, then FP16 1.0
ZERO_GROUP = bytes.fromhex("aa aa aa aa aa aa aa aa 00 00")  # code 2 in every lane, scale 0


def _reference_bytes(weight: torch.Tensor) -> bytes:
    """`pack_group` on every group of every row, the last group of a row with its live lanes."""
    out, in_features = weight.shape
    rows = w2.zero_extend(weight).unflatten(1, (-1, 32))
    live = w2.live_lanes(out, in_features).unflatten(0, (out, -1))
    return b"".join(w2.pack_group(rows[i, g].tolist(), int(live[i, g]))
                    for i in range(out) for g in range(rows.shape[1]))


# --- the ten bytes ---------------------------------------------------------------------------------------------


def test_the_golden_group_is_ten_bytes_in_word_word_scale_order():
    assert w2.pack_group(ASCENDING) == GOLDEN
    assert struct.unpack("<IIe", GOLDEN) == (0xE4E4E4E4, 0xE4E4E4E4, 1.0)
    assert w2.unpack_group(GOLDEN) == ASCENDING
    packed = w2.encode(torch.tensor([ASCENDING]))
    assert w2.to_bytes(packed) == GOLDEN
    assert packed.codes.tolist() == [[0xE4E4E4E4, 0xE4E4E4E4]] and packed.scales.tolist() == [[1.0]]
    assert w2.decode(w2.from_bytes(GOLDEN, 1, 32)).tolist() == [ASCENDING]


def test_a_zero_group_is_scale_zero_and_code_two():
    assert w2.pack_group([0.0] * 32) == ZERO_GROUP
    assert w2.unpack_group(ZERO_GROUP) == [0.0] * 32
    assert w2.to_bytes(w2.encode(torch.zeros(1, 32))) == ZERO_GROUP
    assert w2.decode(w2.from_bytes(ZERO_GROUP, 1, 32)).tolist() == [[0.0] * 32]
    # An isolated zero in a live group is not a zero group: it follows the tie rule and decodes to +s.
    payload = w2.pack_group([0.0] + ASCENDING[1:])
    scale = struct.unpack("<IIe", payload)[2]
    assert scale > 0 and w2.unpack_group(payload)[0] == scale


def test_lane_j_is_bits_2j_mod_16_of_word_j_over_16():
    """The layout rule, lane by lane: a lone code 3 in lane j sets exactly bits 2(j mod 16), 2(j mod 16)+1 of
    word j // 16."""
    for j in range(32):
        ids = torch.zeros(32, dtype=torch.uint8)
        ids[j] = 3
        words = w2.pack_codes(ids).tolist()
        assert words[j // 16] == 3 << (2 * (j % 16)) and words[1 - j // 16] == 0
        assert w2.unpack_codes(w2.pack_codes(ids)).tolist() == ids.tolist()
    # The two halves of a group are distinct words, low lanes first. By hand: all magnitudes are 3, so the first
    # candidate (every lane on ±1) fits s = 3 with no error; −3 is code 1 and +3 is code 2; FP16 3.0 is 0x4200.
    halves = [-3.0] * 16 + [3.0] * 16
    assert w2.pack_group(halves) == bytes.fromhex("55 55 55 55 aa aa aa aa 00 42")
    assert w2.to_bytes(w2.encode(torch.tensor([halves]))) == w2.pack_group(halves)


def test_negative_control_reversed_lanes_fail_the_golden_bytes():
    """The fixture is not symmetric under lane reversal: a packer that put lane 0 in the high bits writes 0x1b for
    every 0xe4, and a decoder that read the lanes backwards returns the group reversed."""
    ids = w2.quantize(torch.tensor([ASCENDING]), torch.tensor([1.0]))
    assert ids.tolist() == [[0, 1, 2, 3] * 8]
    reversed_words = w2.pack_codes(ids.unflatten(-1, (2, 16)).flip(-1).flatten(-2))
    assert reversed_words.tolist() == [[0x1B1B1B1B, 0x1B1B1B1B]]
    assert struct.pack("<II", *reversed_words[0].tolist()) != GOLDEN[:8]
    backwards = w2.dequantize(w2.unpack_codes(w2.from_bytes(GOLDEN, 1, 32).codes).unflatten(-1, (2, 16)).flip(-1)
                              .flatten(-2), torch.tensor([1.0]))
    assert backwards.tolist() == [ASCENDING[::-1]] and backwards.tolist() != [ASCENDING]


# --- thresholds ------------------------------------------------------------------------------------------------


def test_thresholds_are_minus_2s_zero_plus_2s_and_a_tie_takes_the_upper_level():
    assert [bisect_right((-2.0, 0.0, 2.0), v) for v in (-2.0, 0.0, 2.0)] == [1, 2, 3]
    for i, threshold in enumerate((-2.0, 0.0, 2.0)):
        assert bisect_right((-2.0, 0.0, 2.0), math.nextafter(threshold, -math.inf)) == i
        assert bisect_right((-2.0, 0.0, 2.0), math.nextafter(threshold, math.inf)) == i + 1
    # The batched rule, in fp32, at scales that are FP16 values: 1, FP16(0.1) and the smallest positive FP16.
    for scale in (1.0, float(torch.tensor(0.1, dtype=torch.float16)), w2.FP16_TINY):
        s = torch.tensor(scale)
        at = torch.stack([-2 * s, torch.tensor(0.0), 2 * s])
        below, above = torch.nextafter(at, torch.tensor(-math.inf)), torch.nextafter(at, torch.tensor(math.inf))
        group = lambda values: torch.cat([values, torch.full((29,), scale)])[None]
        assert w2.quantize(group(at), s[None])[0, :3].tolist() == [1, 2, 3]
        assert w2.quantize(group(below), s[None])[0, :3].tolist() == [0, 1, 2]
        assert w2.quantize(group(above), s[None])[0, :3].tolist() == [1, 2, 3]


def test_negative_control_a_tie_to_the_lower_level_differs_exactly_at_the_thresholds():
    lower = lambda w, s: (w > -2 * s).long() + (w > 0).long() + (w > 2 * s).long()
    at = torch.tensor([-2.0, 0.0, 2.0])
    assert lower(at, 1.0).tolist() == [0, 1, 2]  # one level below the rule, at every threshold
    off = torch.tensor([-2.5, -0.5, 0.5, 2.5])
    assert lower(off, 1.0).tolist() == w2.quantize(torch.cat([off, torch.ones(28)])[None],
                                                   torch.ones(1))[0, :4].tolist()


def test_every_code_decodes_to_scale_times_two_code_minus_three():
    scale = torch.tensor([0.1], dtype=torch.float16)
    values = w2.dequantize(torch.tensor([[0, 1, 2, 3] * 8]), scale)[0, :4]
    s = float(scale)  # 0.0999755859375: one scale, so the inner levels are exactly ±s
    assert values.tolist() == [-3 * s, -s, s, 3 * s] and s == 0.0999755859375


# --- the batched encoder against the reference -----------------------------------------------------------------


def _samples() -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(0)
    normal = torch.randn(40, 96, generator=g)
    return {
        "normal": normal,
        "heavy tails": normal * torch.randn(40, 96, generator=g).exp(),
        "small integers (many ties)": torch.randint(-4, 5, (40, 96), generator=g).float(),
        "tiny": normal * 1e-6,
        "near the FP16 ceiling": normal * 3e4,
        "structured": torch.tensor([ASCENDING, [0.0] * 32, [3.0] * 32, [-2.0] * 32, [0.0] * 31 + [7.0],
                                    [1e-30] * 32, [-3.0] * 16 + [3.0] * 16]),
    }


@pytest.mark.parametrize("name", sorted(_samples()))
def test_the_batched_encoder_writes_the_reference_bytes(name):
    weight = _samples()[name]
    assert w2.to_bytes(w2.encode(weight)) == _reference_bytes(weight)


def test_a_candidate_tie_goes_to_the_first_candidate():
    """[3] × 32 fits exactly at s = 3 (every lane on +1) and at s = 1 (every lane on +3): both errors are 0, and
    the first candidate wins in the reference and in the batched fit."""
    assert struct.unpack("<IIe", w2.pack_group([3.0] * 32)) == (0xAAAAAAAA, 0xAAAAAAAA, 3.0)
    assert w2.fit_scales(torch.full((1, 32), 3.0)).tolist() == [3.0]


def _struct_fp16(values: torch.Tensor) -> torch.Tensor:
    return torch.tensor([struct.unpack("<e", struct.pack("<e", v))[0] for v in values.tolist()], dtype=torch.float64)


def test_float64_is_rounded_to_fp16_once_on_every_machine():
    """The fit rounds each float64 candidate to FP16 as struct's "<e" does: once. A cast cannot be trusted with
    that. On Apple silicon torch's float64 → float16 is one correctly rounded step; on x86-64 Linux it goes through
    fp32, and near a midpoint the two rounds land on the other neighbour. `round_to_fp16` does it in float64
    arithmetic instead. Probed where it matters — just off the midpoints — and across every binade, the
    subnormals, zero and the ceiling."""
    g = torch.Generator().manual_seed(0)
    low = (torch.rand(20000, generator=g) * 100 + 1e-3).to(torch.float16)
    mid = (low.double() + torch.nextafter(low, torch.tensor(math.inf, dtype=torch.float16)).double()) / 2
    off = torch.tensor([1e-9, -1e-9, 1e-12, -1e-12, 0.0]).double()[torch.randint(0, 5, (20000,), generator=g)]
    spread = torch.rand(20000, dtype=torch.float64, generator=g) * 2.0 ** torch.randint(-30, 16, (20000,), generator=g)
    edges = torch.tensor([0.0, 2.0 ** -25, 2.0 ** -25 * (1 + 1e-12), 2.0 ** -24, 1.5 * 2.0 ** -24, 2.0 ** -14,
                          2.0 ** -14 * (1 - 1e-12), 1.0, 65504.0, 65503.999], dtype=torch.float64)
    values = torch.cat([mid * (1 + off), spread, edges])
    reference = _struct_fp16(values)
    rounded = w2.round_to_fp16(values)
    assert torch.equal(rounded, reference)
    assert torch.equal(rounded.to(torch.float16).double(), reference)  # an FP16 value survives any cast
    # Negative control: through fp32, about two in five of the midpoint probes land on the wrong neighbour.
    assert int((values[:20000].float().to(torch.float16).double() != reference[:20000]).sum()) > 5000
    for bad in (torch.tensor([1.0]), torch.tensor([-1.0], dtype=torch.float64),
                torch.tensor([65505.0], dtype=torch.float64), torch.tensor([math.nan], dtype=torch.float64)):
        with pytest.raises(ValueError, match="FP16 range"):
            w2.round_to_fp16(bad)


def test_the_forward_cast_from_fp32_is_the_deployed_fp16_value():
    """The hard forward casts an fp32 scale to FP16, one rounding with no intermediate type. Held to struct on
    this machine, off the midpoints by one fp32 step and at them, so that a platform that rounds it another way is
    found here and not in an export that disagrees with its training."""
    g = torch.Generator().manual_seed(1)
    low = (torch.rand(20000, generator=g) * 100 + 1e-3).to(torch.float16)
    mid = ((low.double() + torch.nextafter(low, torch.tensor(math.inf, dtype=torch.float16)).double()) / 2).float()
    values = torch.cat([mid, torch.nextafter(mid, torch.tensor(math.inf)), torch.nextafter(mid, torch.tensor(-math.inf)),
                        torch.rand(20000, generator=g) * 2.0 ** torch.randint(-30, 16, (20000,), generator=g)])
    assert torch.equal(values.to(torch.float16).double(), _struct_fp16(values.double()))


def test_a_scale_just_above_an_fp16_midpoint_rounds_up_in_the_fit():
    """The same rounding, through the fit itself. Sixteen lanes at 1.50048828125 — the midpoint of the FP16 values 1.5 and
    1.5009765625 — and sixteen at the next fp32 above it: the first candidate's scale is their mean, half an fp32
    step above the midpoint. Rounded once it goes up. Rounded to fp32 first it can land on the midpoint itself, and
    then ties to the even neighbour, 1.5."""
    midpoint = torch.tensor(1.50048828125)
    above = torch.nextafter(midpoint, torch.tensor(math.inf))
    group = torch.cat([midpoint.expand(16), above.expand(16)])[None]
    assert struct.unpack("<IIe", w2.pack_group(group[0].tolist()))[2] == 1.5009765625
    assert w2.fit_scales(group).tolist() == [1.5009765625]
    mean = (midpoint.double() + above.double()) / 2
    assert w2.round_to_fp16(mean).item() == 1.5009765625
    assert float(mean.float().to(torch.float16)) == 1.5  # negative control: the two-step rounding


def test_the_fitted_scale_beats_the_largest_magnitude_over_three():
    """Why the scale is solved for: the obvious choice — put the largest magnitude on the outer level — leaves about
    twice the squared error on Gaussian weights. Measured here: 10.8% of the weight energy fitted, 21.2% with
    absmax/3 (ratio 0.51). The bound 0.6 sits between that and 1, so a fit that silently fell back would fail."""
    weight = torch.randn(256, 32, generator=torch.Generator().manual_seed(1))
    error = lambda scales: float(((weight - w2.dequantize(w2.quantize(weight, scales), scales)) ** 2).sum()
                                 / (weight ** 2).sum())
    fitted = error(w2.fit_scales(weight))
    absmax = error((weight.abs().amax(1) / 3).to(torch.float16))
    assert 0.10 < fitted < 0.14 and fitted < 0.6 * absmax


def test_the_fitted_scale_is_the_best_fp16_scale_near_it():
    """No FP16 scale within 20 steps either side of the fitted one has a smaller error with its own nearest codes:
    the candidates were each rounded and re-scored, not rounded once and trusted."""
    weight = torch.randn(64, 32, generator=torch.Generator().manual_seed(2))
    fitted = w2.fit_scales(weight)
    error = lambda scales: ((weight.double() - w2.dequantize(w2.quantize(weight, scales), scales).double()) ** 2).sum(1)
    best = error(fitted)
    for direction in (math.inf, -math.inf):
        neighbour = fitted
        for _ in range(20):
            neighbour = torch.nextafter(neighbour, torch.tensor(direction, dtype=torch.float16))
            assert bool((error(neighbour) >= best).all())


def test_non_finite_weights_and_malformed_groups_are_refused():
    for bad in (math.nan, math.inf):
        with pytest.raises(ValueError, match="finite"):
            w2.pack_group([bad] + [1.0] * 31)
        with pytest.raises(ValueError, match="finite"):
            w2.fit_scales(torch.tensor([[bad] + [1.0] * 31]))
    with pytest.raises(ValueError, match="32"):
        w2.pack_group([1.0] * 31)
    with pytest.raises(ValueError, match="32"):
        w2.fit_scales(torch.ones(2, 16))
    with pytest.raises(ValueError, match="0..3"):
        w2.pack_codes(torch.full((32,), 4))


# --- rows, groups and the padding rule -------------------------------------------------------------------------


def test_two_adjacent_groups_of_a_row_keep_their_own_scales():
    row = torch.tensor([ASCENDING + [0.5 * v for v in ASCENDING]])
    packed = w2.encode(row)
    assert packed.scales.tolist() == [[1.0, 0.5]]
    assert w2.to_bytes(packed) == GOLDEN + bytes.fromhex("e4 e4 e4 e4 e4 e4 e4 e4 00 38")  # FP16 0.5 is 0x3800
    assert torch.equal(w2.decode(packed), row)
    # Negative control: one scale over the 64 weights — either group's own, or one between — cannot hold both.
    groups = row.unflatten(1, (-1, 32))[0]
    for shared in (1.0, 0.5, 0.75):
        scale = torch.full((2,), shared, dtype=torch.float16)
        assert not torch.equal(w2.dequantize(w2.quantize(groups, scale), scale).flatten(), row[0])


def test_a_group_ends_at_its_row_and_storage_is_counted_on_the_padded_width():
    assert [w2.padded_width(n) for n in (1, 31, 32, 33, 40, 64, 3584)] == [32, 32, 32, 64, 64, 64, 3584]
    with pytest.raises(ValueError):
        w2.padded_width(0)
    pattern = torch.tensor(ASCENDING + ASCENDING[:8])  # 40 inputs: one full group and 8 live lanes
    weight = torch.stack([pattern, 0.25 * pattern, 4.0 * pattern])
    packed = w2.encode(weight)
    assert tuple(packed.codes.shape) == (3, 4) and tuple(packed.scales.shape) == (3, 2)  # padded/16, padded/32
    assert len(w2.to_bytes(packed)) == 3 * 2 * 10
    assert packed.scales.tolist() == [[1.0, 1.0], [0.25, 0.25], [4.0, 4.0]]  # no row's scale reaches into the next
    # The extension lanes carry code 2 (0xa per byte); the 8 live lanes of the last group are 0xe4e4.
    assert packed.codes[:, 2:].tolist() == [[0xAAAAE4E4, 0xAAAAAAAA]] * 3
    assert torch.equal(w2.decode(packed)[:, :40], weight)
    assert w2.to_bytes(packed) == _reference_bytes(weight)
    assert torch.equal(w2.from_bytes(w2.to_bytes(packed), 3, 40).codes, packed.codes)


def test_negative_control_counting_the_extension_as_weights_changes_the_scale():
    """The extension is left out of the fit. Fitted as if its zeros were weights — each would decode to +s, and the
    fit would shrink s to pay for them — the last group gets another scale: 0.625 here, where the weights are
    exactly on the grid of scale 1."""
    tail = ASCENDING[:8] + [0.0] * 24
    live = struct.unpack("<IIe", w2.pack_group(tail, live=8))[2]
    as_weights = struct.unpack("<IIe", w2.pack_group(tail))[2]
    assert live == 1.0 and as_weights == 0.625
    assert w2.fit_scales(torch.tensor([tail]), torch.tensor([8])).tolist() == [1.0]
    with pytest.raises(ValueError, match="zero extension"):
        w2.pack_group(ASCENDING, live=8)  # nonzero weights in lanes declared to be extension
    with pytest.raises(ValueError, match="zero extension"):
        w2.fit_scales(torch.tensor([ASCENDING]), torch.tensor([8]))


def test_a_payload_that_is_not_what_was_written_is_refused():
    with pytest.raises(ValueError, match="expected 20 bytes"):
        w2.from_bytes(GOLDEN, 1, 64)
    with pytest.raises(ValueError, match="expected 10 bytes"):
        w2.from_bytes(GOLDEN + b"\x00", 1, 32)
    for scale in (-1.0, math.inf, math.nan):
        payload = GOLDEN[:8] + struct.pack("<e", scale)
        with pytest.raises(ValueError, match="finite, nonnegative"):
            w2.unpack_group(payload)
        with pytest.raises(ValueError, match="finite, nonnegative"):
            w2.from_bytes(payload, 1, 32)
    with pytest.raises(ValueError, match="uint32 codes"):
        w2.Packed(torch.zeros(1, 2, dtype=torch.int64), torch.zeros(1, 1, dtype=torch.float16), 32)
    with pytest.raises(ValueError, match="uint32 codes"):
        w2.Packed(torch.zeros(1, 2, dtype=torch.uint32), torch.zeros(1, 2, dtype=torch.float16), 32)


def test_the_decoder_returns_what_the_reference_decodes_from_the_same_bytes():
    weight = _samples()["heavy tails"]
    payload = w2.to_bytes(w2.encode(weight))
    decoded = w2.decode(w2.from_bytes(payload, *weight.shape))
    reference = [w2.unpack_group(payload[i:i + 10]) for i in range(0, len(payload), 10)]
    # The reference multiplies in float64; scale × (2·code − 3) is exact in fp32 too, so the values are equal.
    assert torch.equal(decoded.double(), torch.tensor(reference, dtype=torch.float64).reshape(decoded.shape))


# --- the signed Hadamard basis ---------------------------------------------------------------------------------

X = [float(i % 7 - 3) for i in range(32)]
W = [float((5 * i + 1) % 13 - 6) for i in range(32)]
SIGNS = [-1 if i in {1, 2, 7, 12, 25} else 1 for i in range(32)]  # not symmetric: order matters
dot = lambda a, b: sum(ai * bi for ai, bi in zip(a, b))


def test_the_transform_is_signs_then_hadamard_by_a_hand_computed_block():
    """x = e₁ with a minus sign on lane 1. Signs first: −(row 1 of H)/√32, and row 1 of the natural-order matrix is
    (−1)^(j & 1), so every lane is ∓1/√32, alternating, starting negative. Signs after the mixing would give row 1
    with only lane 1 flipped: +, +, +, −, +, −, … A different vector, not a relabelling."""
    e1 = [0.0] * 32
    e1[1] = 1.0
    signs = [1] * 32
    signs[1] = -1
    a = 1 / 32 ** 0.5
    expected = [-a if j % 2 == 0 else a for j in range(32)]
    assert w2.transform(e1, signs) == expected
    block = w2.signed_fwht(torch.tensor(e1, dtype=torch.float64), torch.tensor(signs))
    assert block.tolist() == expected
    signs_after = [v * s for v, s in zip(w2.fwht_block(e1), signs)]
    assert signs_after == [a, a] + [a if j % 2 == 0 else -a for j in range(2, 32)]
    assert signs_after != expected


def test_the_inverse_undoes_the_transform_and_the_transform_is_not_its_own_inverse():
    xr = w2.transform(X, SIGNS)
    assert max(abs(a - b) for a, b in zip(X, w2.inverse_transform(xr, SIGNS))) < 1e-12
    assert max(abs(a - b) for a, b in zip(X, w2.transform(xr, SIGNS))) > 1e-2  # the forward twice is not the inverse
    x = torch.tensor([X, W], dtype=torch.float64)
    signs = torch.tensor(SIGNS)
    assert torch.equal(w2.signed_fwht(x, signs), torch.tensor([xr, w2.transform(W, SIGNS)], dtype=torch.float64))
    assert torch.equal(w2.signed_fwht_inverse(w2.signed_fwht(x, signs), signs),
                       torch.tensor([w2.inverse_transform(xr, SIGNS),
                                     w2.inverse_transform(w2.transform(W, SIGNS), SIGNS)], dtype=torch.float64))


def test_rotation_only_dot_products_are_unchanged():
    """X·Wᵀ = (X·R)·(W·R)ᵀ: with nothing quantized the rotation changes no product. In float64 the two are held to
    1e-12 (measured: equal on the integer fixture, 1e-14 apart on the batched one); a wrong pairing is off by more
    than 1e-2."""
    xr, wr = w2.transform(X, SIGNS), w2.transform(W, SIGNS)
    assert math.isclose(dot(X, W), dot(xr, wr), rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(dot(X, X), dot(xr, xr), rel_tol=1e-12)  # normalized once: norms are unchanged too
    # Negative control: activations on signs-after-mixing against weights on signs-before no longer agree.
    assert abs(dot(xr, wr) - dot(w2.inverse_transform(X, SIGNS), wr)) > 1e-2
    # Batched, block-local over two blocks, activations [B, T, 64] against weights [out, 64].
    g = torch.Generator().manual_seed(3)
    x, w = torch.randn(2, 5, 64, dtype=torch.float64, generator=g), torch.randn(7, 64, dtype=torch.float64, generator=g)
    signs = w2.seeded_signs(64, 11)
    rotated = w2.signed_fwht(x, signs) @ w2.signed_fwht(w, signs).T
    assert float((rotated - x @ w.T).abs().max()) < 1e-12
    for b in range(2):  # each block of 32 is transformed on its own, exactly as the reference does one block
        assert torch.equal(w2.signed_fwht(w, signs)[0, 32 * b:32 * b + 32],
                           torch.tensor(w2.transform(w[0, 32 * b:32 * b + 32].tolist(),
                                                     signs[32 * b:32 * b + 32].tolist()), dtype=torch.float64))


def test_zero_extended_coordinates_are_mixed_in_and_take_part_in_the_product():
    g = torch.Generator().manual_seed(4)
    x, w = torch.randn(3, 40, dtype=torch.float64, generator=g), torch.randn(5, 40, dtype=torch.float64, generator=g)
    signs = w2.seeded_signs(64, 7)
    xr, wr = w2.signed_fwht(w2.zero_extend(x), signs), w2.signed_fwht(w2.zero_extend(w), signs)
    assert float((xr @ wr.T - x @ w.T).abs().max()) < 1e-12
    assert float(xr[:, 40:].abs().min()) > 1e-3  # the extension is no longer zero after the mixing
    # Negative control: dropping the transformed extension changes the product.
    assert float((xr[:, :40] @ wr[:, :40].T - x @ w.T).abs().max()) > 1e-2
    with pytest.raises(ValueError, match="zero-extend"):
        w2.signed_fwht(x, signs[:40])


def test_signs_after_the_mixing_cannot_change_what_the_grid_keeps():
    """Why the signs go first. A sign after the last mixing stage only flips a stored coordinate, and the grid is
    symmetric: every fitted scale is the same whatever the signs, so a search over them would search nothing.
    Signs before the mixing change the rotated values themselves, and the scales with them."""
    weight = torch.randn(16, 32, generator=torch.Generator().manual_seed(5))
    plus, other = torch.ones(32, dtype=torch.int8), torch.tensor(SIGNS, dtype=torch.int8)
    after = lambda signs: w2.signed_fwht(weight, plus) * signs
    assert torch.equal(w2.fit_scales(after(plus)), w2.fit_scales(after(other)))
    assert not torch.equal(w2.fit_scales(w2.signed_fwht(weight, plus)), w2.fit_scales(w2.signed_fwht(weight, other)))


def test_signs_are_hard_stored_low_bit_first_and_reproducible():
    signs = torch.tensor([-1, 1, 1, 1, 1, 1, 1, -1] + [1] * 8 + [-1] * 8 + [1, -1] * 4, dtype=torch.int8)
    assert w2.pack_signs(signs) == bytes([0b10000001, 0, 0xFF, 0b10101010])  # 1 is minus; lane 0 is bit 0
    assert torch.equal(w2.unpack_signs(w2.pack_signs(signs), 32), signs)
    assert torch.equal(w2.seeded_signs(64, 9), w2.seeded_signs(64, 9))
    assert not torch.equal(w2.seeded_signs(64, 9), w2.seeded_signs(64, 10))
    assert set(w2.seeded_signs(64, 9).tolist()) == {-1, 1}
    with pytest.raises(ValueError, match="bytes of sign bits"):
        w2.unpack_signs(b"\x00", 32)
    for bad in (torch.zeros(32, dtype=torch.int8), torch.ones(32), torch.ones(31, dtype=torch.int8)):
        with pytest.raises(ValueError, match="sign"):
            w2.signed_fwht(torch.ones(32), bad)
    with pytest.raises(ValueError, match="hard sign"):
        w2.transform(X, [0] + SIGNS[1:])
