"""T0: GPTQ onto a given affine grid (kilearn.gptq), the codes' bit-stream packing, and a PEFT folder's changes
(kilearn.peft.deltas)."""

import json

import numpy as np
import pytest
import torch

from kilearn import gptq, peft
from kilearn.w2 import vq

pytestmark = pytest.mark.t0


def fitted(w, group=32, bits=6):
    """A grid fitted to `w` (each group's own minimum and maximum, vq.fit_affine), as a one-shot quantizer fits it."""
    _, scales, mins = vq.fit_affine(w, vq.Affine(bits, group))
    return scales, mins


def stats(cols, seed=0, rows=4096):
    g = torch.Generator().manual_seed(seed)
    mix = torch.randn(cols, cols, generator=g) / cols ** 0.5 + torch.eye(cols)
    x = torch.randn(rows, cols, generator=g) @ mix
    return x.T @ x / rows


def weights(rows, cols, seed=1):
    return torch.randn(rows, cols, generator=torch.Generator().manual_seed(seed)) * 0.02


def low_rank(rows, cols, rank=4, size=0.1, seed=2):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(rows, rank, generator=g) @ torch.randn(rank, cols, generator=g) * size


def column_by_column(w, scales, mins, order, u, group, bits):
    """GPTQ written out in numpy one column at a time, every error carried into every later column at once (no
    blocks): what quantize's blocked form computes."""
    w, s, m, u = (np.asarray(t, np.float64) for t in (w, scales, mins, u))
    order = np.asarray(order)
    rest = w[:, order].copy()
    s, m = s[:, order // group], m[:, order // group]
    codes = np.zeros_like(rest)
    for c in range(rest.shape[1]):
        q = np.clip(np.rint((rest[:, c] - m[:, c]) / s[:, c]), 0, 2 ** bits - 1)
        e = (rest[:, c] - (q * s[:, c] + m[:, c])) / u[c, c]
        codes[:, c] = q
        rest[:, c + 1:] -= e[:, None] * u[c, c + 1:]
    out = np.zeros_like(codes)
    out[:, order] = codes
    return out


def test_a_weight_on_the_grid_keeps_every_code():
    w = weights(16, 256)
    scales, mins = fitted(w)
    codes = gptq.nearest(w, scales, mins, group=32, bits=6)
    on = gptq.dequantize(codes, scales, mins, group=32)
    order, u = gptq.factors(stats(256))
    assert torch.equal(gptq.quantize(on, scales, mins, order, u, group=32, bits=6), codes)
    assert torch.equal(gptq.nearest(on.to(torch.bfloat16), scales, mins, group=32, bits=6), codes)


def test_the_blocks_compute_gptq_column_by_column():
    w = weights(8, 256, seed=3)
    scales, mins = fitted(w)
    target = w + low_rank(8, 256, size=0.02)
    order, u = gptq.factors(stats(256, seed=5))
    want = column_by_column(target, scales, mins, order, u, 32, 6)
    for block in (32, 128, 256):
        got = gptq.quantize(target, scales, mins, order, u, group=32, bits=6, block=block).numpy()
        assert (got == want).mean() > 0.999   # the sums run in another order: a code at a boundary may differ


@pytest.mark.parametrize("bits", [2, 3, 4, 6, 8])
def test_codes_stay_on_the_grid_even_for_an_update_past_its_ends(bits):
    w = weights(8, 128, seed=bits)
    scales, mins = fitted(w, bits=bits)
    order, u = gptq.factors(stats(128, seed=bits))
    codes = gptq.quantize(w + low_rank(8, 128, size=0.5), scales, mins, order, u, group=32, bits=bits)
    assert codes.dtype == torch.float32 and torch.equal(codes, codes.round())
    assert codes.min() >= 0 and codes.max() <= 2 ** bits - 1 and codes.max() == 2 ** bits - 1


def test_the_reference_weight_decides_how_much_of_a_sub_step_update_is_kept():
    w0 = weights(64, 256, seed=7)   # the higher-precision weight the grid was fitted to
    scales, mins = fitted(w0)
    on = gptq.dequantize(gptq.nearest(w0, scales, mins, group=32, bits=6), scales, mins, group=32)   # the quantized
    update = low_rank(64, 256, size=0.0001, seed=8)
    assert update.abs().mean() < 0.25 * scales.mean()   # well under half a step: rounding alone takes it back
    h = stats(256, seed=9)
    order, u = gptq.factors(h)
    target = w0 + update
    from_on = gptq.dequantize(gptq.quantize(on + update, scales, mins, order, u, group=32, bits=6), scales, mins,
                              group=32)
    from_w0 = gptq.dequantize(gptq.quantize(w0 + update, scales, mins, order, u, group=32, bits=6), scales, mins,
                              group=32)
    lost_on, lost_w0 = gptq.kept(from_on, target, update, h)["lost"], gptq.kept(from_w0, target, update, h)["lost"]
    assert lost_on > 0.3 and abs(lost_w0) < 0.1   # 0.58 and 0.04 here
    assert gptq.kept(from_w0, target, update, h)["err"] < gptq.kept(from_on, target, update, h)["err"]


def test_kept_measures_the_update_on_the_inputs():
    target, update, h = weights(8, 64), low_rank(8, 64), stats(64)
    assert gptq.kept(target, target, update, h) == {"err": 0.0, "lost": 0.0}
    none = gptq.kept(target - update, target, update, h)
    assert none["lost"] == pytest.approx(1.0) and none["err"] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="no size"):
        gptq.kept(target, target, torch.zeros_like(update), h)


def test_a_weight_off_the_blocks_or_groups_is_refused():
    w = weights(8, 256)
    scales, mins = fitted(w)
    order, u = gptq.factors(stats(256))
    with pytest.raises(ValueError, match="do not fit"):
        gptq.quantize(w[:, :200], scales[:, :7], mins[:, :7], order[:200], u[:200, :200], group=32, bits=6)


def test_weights_stacked_are_each_quantized_as_alone():
    w = weights(8, 128)
    scales, mins = fitted(w)
    ups = [low_rank(8, 128, size=0.02, seed=s) for s in (10, 11)]
    fs = [gptq.factors(stats(128, seed=s)) for s in (12, 13)]
    alone = [gptq.quantize(w + up, scales, mins, o, u, group=32, bits=6) for up, (o, u) in zip(ups, fs)]
    both = gptq.quantize(torch.stack([w + up for up in ups]), torch.stack([scales] * 2), torch.stack([mins] * 2),
                         torch.stack([f[0] for f in fs]), torch.stack([f[1] for f in fs]), group=32, bits=6)
    assert torch.equal(both[0], alone[0]) and torch.equal(both[1], alone[1])


def bit_stream(codes, bits):
    """One row's little-endian bit stream, one bit at a time, cut into 32-bit words."""
    stream = [(int(c) >> k) & 1 for c in codes for k in range(bits)]
    return [sum(b << k for k, b in enumerate(stream[i:i + 32])) for i in range(0, len(stream), 32)]


@pytest.mark.parametrize("bits", [1, 2, 3, 4, 5, 6, 7, 8])
def test_pack_is_each_rows_bit_stream_and_unpack_reads_it_back(bits):
    cols = 32 * 3
    codes = torch.randint(0, 2 ** bits, (2, 3, cols), generator=torch.Generator().manual_seed(bits))
    words = gptq.pack(codes, bits)
    assert words.dtype == torch.uint32 and words.shape == (2, 3, cols * bits // 32)
    assert words.to(torch.int64)[1, 2].tolist() == bit_stream(codes[1, 2].tolist(), bits)
    assert torch.equal(gptq.unpack(words, bits, cols), codes.to(torch.uint8))
    assert torch.equal(gptq.pack(codes.to(torch.float32), bits), words)   # quantize's float codes pack alike


def test_six_bit_codes_pack_sixteen_to_three_words():
    codes = torch.tensor([[63] + [0] * 15, [0] * 5 + [1] + [0] * 10])   # code 5 straddles words 0 and 1
    assert gptq.pack(codes, 6).to(torch.int64).tolist() == [[63, 0, 0], [1 << 30, 0, 0]]
    assert gptq.pack(torch.tensor([[0] * 5 + [7] + [0] * 10]), 6).to(torch.int64).tolist() == [[3 << 30, 1, 0]]


def test_pack_refuses_codes_off_the_grid_or_rows_that_do_not_fill_words():
    with pytest.raises(ValueError):
        gptq.pack(torch.tensor([[64] + [0] * 15]), 6)
    with pytest.raises(ValueError):
        gptq.pack(torch.tensor([[0.5] + [0.0] * 15]), 6)
    with pytest.raises(ValueError):
        gptq.pack(torch.zeros(1, 8, dtype=torch.int64), 6)
    with pytest.raises(ValueError):
        gptq.unpack(torch.zeros(1, 2, dtype=torch.uint32), 6, 16)
    with pytest.raises(ValueError):
        gptq.pack(torch.zeros(1, 32, dtype=torch.int64), 9)


def write_peft(tmp_path, tensors, **config):
    peft.save(tensors, {"peft_type": "LORA", "r": 4, "lora_alpha": 8, **config}, tmp_path / "p", dtype="fp32")
    return tmp_path / "p"


def test_deltas_are_each_modules_scaled_b_times_a(tmp_path):
    g = torch.Generator().manual_seed(0)
    t = {}
    for i in range(2):
        t[f"base_model.model.model.layers.{i}.q_proj.lora_A.weight"] = torch.randn(4, 16, generator=g)
        t[f"base_model.model.model.layers.{i}.q_proj.lora_B.weight"] = torch.randn(8, 4, generator=g)
    got = peft.deltas(write_peft(tmp_path, t))
    assert sorted(got) == ["model.layers.0.q_proj", "model.layers.1.q_proj"]
    for i in range(2):
        a = t[f"base_model.model.model.layers.{i}.q_proj.lora_A.weight"]
        b = t[f"base_model.model.model.layers.{i}.q_proj.lora_B.weight"]
        assert got[f"model.layers.{i}.q_proj"].dtype == torch.float32
        assert torch.equal(got[f"model.layers.{i}.q_proj"], 2.0 * (b @ a))


def test_deltas_refuse_an_adapter_that_is_not_a_plain_lora(tmp_path):
    t = {"base_model.model.m.lora_A.weight": torch.zeros(4, 16), "base_model.model.m.lora_B.weight": torch.zeros(8, 4)}
    with pytest.raises(ValueError, match="plain LoRA"):
        peft.deltas(write_peft(tmp_path, t, use_rslora=True))
    bad = tmp_path / "bad"
    t2 = {"base_model.model.m.lora_A.weight": torch.zeros(2, 16), "base_model.model.m.lora_B.weight": torch.zeros(8, 2)}
    peft.save(t2, {"peft_type": "LORA", "r": 4, "lora_alpha": 8}, bad, dtype="fp32")
    with pytest.raises(ValueError, match="rank-4 pair"):
        peft.deltas(bad)
    json.loads((bad / peft.CONFIG_FILE).read_text(encoding="utf-8"))   # the folder itself stays readable
