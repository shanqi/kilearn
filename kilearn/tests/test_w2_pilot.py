"""T0: what a two-bit student's distillation is made of (kilearn/w2/distill.py), the ternary importer's starts on a grid
with offsets (kilearn/gguf/ternary.py), and the distillation commands (kilearn/cli/w2_pilot.py) on tiny models. A study's
arms and its run driver are tested where they live, in the program built on these."""

import argparse
import json
import shutil

import pytest
import torch
from safetensors.torch import save_file
from torch import nn
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

from kilearn.gguf import ternary as importer
from kilearn import checkpoint as ck
from kilearn import loop
from kilearn import model as km
from kilearn import onboard
from kilearn import params as kp
from kilearn import signals as ks
from kilearn import teacher as kt
from kilearn import w2
from kilearn.w2 import distill
from kilearn.cli import onboard as onboard_cli
from kilearn.cli import w2_pilot as pilot

from kilearn.testing import kilearn_records, tiny_config, two_bit_start, write_ternary_gguf

pytestmark = [pytest.mark.t0, pytest.mark.usefixtures("two_bit_shapes")]  # the study shapes (conftest.py)


def _rows(path, n, vocab, seed):
    save_file({"input_ids": torch.randint(0, vocab, (n, 17), generator=torch.Generator().manual_seed(seed)).int()}, str(path))
    return path


def _teacher(directory, config, steps=30):
    """A 16-bit teacher: a small model trained a little on its own rows, so that its distributions are not flat."""
    model = km.build(config, seed=0)
    rows = torch.randint(0, config.vocab_size, (16, 17), generator=torch.Generator().manual_seed(7))
    loop.train(model, kp.Full(), iter(lambda: kt.rows_batch(rows), None), [ks.CrossEntropy()], "fp32", steps=steps,
               optimizer=torch.optim.AdamW(model.parameters(), lr=3e-3))
    ck.save(model, directory, precision="fp32")
    return model


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    root = tmp_path_factory.mktemp("pilot")
    _teacher(root / "teacher", tiny_config())
    paths = {"teacher": root / "teacher", "rows": _rows(root / "train.safetensors", 32, 256, 1),
             "held_out": _rows(root / "held.safetensors", 8, 256, 2)}
    for name in ("rows", "held_out"):
        paths[f"{name}_targets"] = root / f"{name}.teacher.safetensors"
        distill.take_targets(paths["teacher"], paths[name], paths[f"{name}_targets"], k=32)
    return paths


@pytest.fixture
def ternary(tmp_path, monkeypatch):
    """A published ternary model for a small teacher: a GGUF file folded in blocks of 128, and the two contracts of
    that block width with support records gated into a records folder of this test's own (`records`)."""
    records = tmp_path / "support"
    shutil.copytree(onboard.RECORDS, records)
    with kilearn_records(records):
        checkpoint = onboard_cli.write_tiny(tmp_path / "tiny")
        for name, grid in (("w2-h128s-fp32", "w2"), ("t128-h128s-fp32", "t128"), ("w2-h128s-v4-fp32", "w2"), ("w2-h128s-bf16", "w2")):
            bf16 = name.endswith("bf16")
            monkeypatch.setitem(kp.CONTRACTS, name, kp.Contract(torch.float32, torch.bfloat16 if bf16 else None, narrow=bf16,
                                                                w2=w2.Scheme(grid, "signed-fwht128", True),
                                                                tables=w2.V4 if "-v4-" in name else None))
            assert onboard.gate(checkpoint, name, source=onboard_cli.TINY_SOURCE, records=records)["passed"]
        config = Qwen3_5TextConfig(vocab_size=64, hidden_size=128, intermediate_size=256, num_hidden_layers=4,
                                   num_attention_heads=4, num_key_value_heads=2, head_dim=32, linear_key_head_dim=32,
                                   linear_value_head_dim=32, linear_num_key_heads=2, linear_num_value_heads=4)
        teacher = _teacher(tmp_path / "teacher", config, steps=10)
        write_ternary_gguf(tmp_path / "ternary.gguf", teacher)
        paths = {"teacher": tmp_path / "teacher", "gguf": tmp_path / "ternary.gguf", "records": records,
                 "rows": _rows(tmp_path / "train.safetensors", 16, 64, 1), "held_out": _rows(tmp_path / "held.safetensors", 8, 64, 2)}
        for name in ("rows", "held_out"):
            paths[f"{name}_targets"] = tmp_path / f"{name}.teacher.safetensors"
            distill.take_targets(paths["teacher"], paths[name], paths[f"{name}_targets"], k=16)
        yield paths


def test_the_offsets_drift_and_adams_push_are_measured_as_their_definitions_say():
    """`offset_drift_parts`: |latent − its rounded step| over the active groups, in scales. `offset_adam_parts`:
    |m̂| / (√v̂ + eps) from AdamW's own state, whatever the gradient's size. A gradient of one sign every step gives
    a ratio of 1 (to 1e-3) at sizes 5 and 0.002; one whose sign alternates, under 0.5; one far under eps, a ratio
    near 0 and every group counted below eps.
    Groups whose scale is zero are left out of all three."""
    torch.manual_seed(0)
    model = nn.ModuleList([w2.W2Linear(nn.Linear(64, 4, bias=False), w2.Scheme("w2", "signed-fwht32", offset_bits=4),
                                       w2.seeded_signs(64, 1))])
    module = model[0]
    with torch.no_grad():
        module.w2_init_scale[0, 0] = 0.0  # a structurally zero group: left out
        module.w2_offset.copy_(torch.tensor([[0.9, 0.0], [0.25, 0.3], [-0.6, 1.0], [0.0, 0.05]]))
    squares, largest, count = distill.offset_drift_parts(model)
    drift = torch.tensor([0.0, 0.0, 0.05, 0.1, 0.0, 0.0, 0.05])  # each latent less its nearest quarter, active groups
    assert count == 7 and largest == pytest.approx(0.1, abs=1e-6) and squares == pytest.approx(float(drift.square().sum()), abs=1e-7)

    def adam(gradient_of):
        optimizer = torch.optim.AdamW([module.w2_offset], lr=1e-3, weight_decay=0.0)
        for step in range(40):
            module.w2_offset.grad = gradient_of(step) * torch.ones_like(module.w2_offset)
            optimizer.step()
        squares, below, held = distill.offset_adam_parts(model, optimizer)
        return (squares / held) ** 0.5, below / held, held

    for size in (5.0, 0.002):
        steady, below, held = adam(lambda step: size)
        assert held == 7 and steady == pytest.approx(1.0, abs=1e-3) and below == 0.0
    flipping, below, _ = adam(lambda step: 1.0 if step % 2 else -1.0)
    assert flipping < 0.5 and below == 0.0
    tiny, below, _ = adam(lambda step: 1e-12)
    assert tiny < 1e-3 and below == 1.0
    empty = torch.optim.AdamW([module.w2_offset], lr=1e-3)
    assert distill.offset_adam_parts(model, empty) == (0.0, 0, 0)


@pytest.mark.parametrize("device", ["mps", "cuda"])
def test_the_offsets_drift_and_adams_push_on_a_device_are_the_cpus(device):
    """Both are reduced in float64, which MPS does not hold: there each tensor goes to the host first
    (`codec._float64`, moved, then cast), elsewhere it stays where it is; and on any device the parts are the CPU's,
    to AdamW's own arithmetic there."""
    if not (torch.backends.mps.is_available() if device == "mps" else torch.cuda.is_available()):
        pytest.skip(f"no {device} here")
    from kilearn.w2.codec import _float64

    x = torch.randn(3, 5, generator=torch.Generator().manual_seed(0))
    taken = _float64(x.to(device))
    assert taken.device.type == ("cpu" if device == "mps" else device) and torch.equal(taken.cpu(), x.double())

    def model() -> nn.ModuleList:
        torch.manual_seed(0)
        out = nn.ModuleList([w2.W2Linear(nn.Linear(64, 4, bias=False),
                                         w2.Scheme("w2", "signed-fwht32", offset_bits=4), w2.seeded_signs(64, 1))])
        with torch.no_grad():
            out[0].w2_init_scale[0, 0] = 0.0  # a structurally zero group: left out on both
            out[0].w2_offset.copy_(torch.tensor([[0.9, 0.0], [0.25, 0.3], [-0.6, 1.0], [0.0, 0.05]]))
        return out

    cpu, on = model(), model().to(device)
    assert distill.offset_drift_parts(on) == pytest.approx(distill.offset_drift_parts(cpu), rel=1e-6)
    gradients = torch.randn(6, 4, 2, generator=torch.Generator().manual_seed(1))
    parts = []
    for held in (cpu, on):
        optimizer = torch.optim.AdamW([held[0].w2_offset], lr=1e-3, weight_decay=0.0)
        for gradient in gradients:
            held[0].w2_offset.grad = gradient.to(held[0].w2_offset.device)
            optimizer.step()
        parts.append(distill.offset_adam_parts(held, optimizer))
    assert parts[1] == pytest.approx(parts[0], rel=1e-5) and parts[0][2] == 7


def test_the_correlations_of_the_probe_are_pearsons_and_the_one_its_signs_imply():
    """`_correlation` on jointly normal pairs of known correlation 0, 0.3 and 0.8 (200,000 pairs): both readings
    within 0.01 of it. Scaling some pairs by a thousand moves Pearson's and not the sign reading, which counts every
    pair alike. Moving either vector by a constant changes neither reading. Identical vectors read 1; fewer than two
    pairs, None."""
    generator = torch.Generator().manual_seed(0)
    for rho in (0.0, 0.3, 0.8):
        x, y = torch.randn(200_000, generator=generator, dtype=torch.float64), torch.randn(200_000, generator=generator, dtype=torch.float64)
        a, b = x, rho * x + (1 - rho ** 2) ** 0.5 * y
        pearson, signed = distill._correlation(a, b)
        assert pearson == pytest.approx(rho, abs=0.01) and signed == pytest.approx(rho, abs=0.01)
        assert distill._correlation(a + 5.0, b - 3.0) == pytest.approx((pearson, signed), abs=1e-6)
        if rho == 0.3:
            big = torch.ones_like(a)
            big[:200] = 1000.0
            heavy = distill._correlation(a * big, b * big * torch.where(torch.arange(200_000) < 200, -1.0, 1.0).double())
            assert heavy[0] < 0.0 and heavy[1] == pytest.approx(rho, abs=0.01)
    assert distill._correlation(a, a)[0] == pytest.approx(1.0) and distill._correlation(a, a)[1] == 1.0
    assert distill._correlation(a[:1], b[:1]) == (None, None)


@pytest.fixture
def ternary_offsets(ternary, tmp_path, monkeypatch):
    """`ternary` with the offset contracts of its block width, 1 and 4 bits, gated into its records folder, named: not
    through `onboard.RECORDS`, which is that folder only while `ternary`'s redirect holds."""
    checkpoint = tmp_path / "tiny"
    for bits in (1, 4):
        name = f"w2m{bits}-h128s-v4-fp32"
        monkeypatch.setitem(kp.CONTRACTS, name, kp.Contract(torch.float32, None, tables=w2.V4,
                                                            w2=w2.Scheme("w2", "signed-fwht128", True, offset_bits=bits)))
        assert onboard.gate(checkpoint, name, source=onboard_cli.TINY_SOURCE, records=ternary["records"])["passed"]
    return ternary


@pytest.mark.parametrize("bits", [1, 4])
def test_the_ternary_file_is_held_exactly_on_the_grid_with_offsets(ternary_offsets, bits):
    """`importer.load` under a `w2m` contract: every linear's weight is the weight the same file has on the ternary
    grid, bit for bit — the plain four-level grid, which has no zero, is not. Each group has an offset of one
    scale and half the file's scale, on the plus side at 1 bit and on either side at 4; every latent is on the
    centre of its level, a whole scale from a decision line, and the spare level is empty."""
    teacher, _ = ck.load(ternary_offsets["teacher"])
    load = lambda precision: importer.load(ternary_offsets["gguf"], teacher.config, precision, teacher=teacher)
    (model, report), (reference, _), (plain, _) = load(f"w2m{bits}-h128s-v4-fp32"), load("t128-h128s-fp32"), load("w2-h128s-v4-fp32")
    sites = w2.linears(model)
    assert len(sites) == len(w2.linears(reference)) > 20
    for name, module in sites.items():
        exact = w2.linears(reference)[name].fast_weight()
        assert torch.equal(module.fast_weight(), exact) and not torch.equal(w2.linears(plain)[name].fast_weight(), exact)
        offset, scale = module._offset_now(), module.scales()
        assert torch.equal(module.w2_offset.detach(), offset) and bool((offset.abs() == 1).all())
        assert torch.equal(scale * 2, w2.linears(reference)[name].scales().repeat_interleave(4, dim=1))
        centred = module.weight.detach().unflatten(1, (-1, 32)) / scale.clamp_min(1e-30)[..., None]  # held relative to the grid
        active = (scale > 0)[..., None].expand_as(centred)
        assert set(centred[active].unique().tolist()) <= {-2.5, -1.0, 1.0, 2.5}
        spare = module.codes().unflatten(1, (-1, 32)) == torch.where(offset > 0, 3, 0)[..., None]
        assert not bool((spare & active).any())
    minus = [s["spare_level_minus"] for s in report["sites"].values()]
    assert all(m == 0.0 for m in minus) if bits == 1 else 0.05 < sum(minus) / len(minus) < 0.95
    assert w2.offsets_in_use(model) == (1.0, 1.0)
    assert report["inexact"] == {"inexact_weights": 0, "inexact_groups": 0, "largest_error": 0.0, "largest_scale": 0.0}
    assert not any("inexact_weights" in site for site in report["sites"].values())
    if bits == 1:  # one bit needs no teacher: the spare level has one side
        alone, _ = importer.load(ternary_offsets["gguf"], teacher.config, "w2m1-h128s-v4-fp32")
        assert all(torch.equal(m.fast_weight(), sites[n].fast_weight()) for n, m in w2.linears(alone).items())
    else:
        with pytest.raises(ValueError, match="has to take a side"):
            importer.load(ternary_offsets["gguf"], teacher.config, "w2m4-h128s-v4-fp32")


def test_latents_placed_in_their_cells_keep_the_files_codes_and_follow_the_16_bit_weight():
    """`placed_in_cells` on a made-up file of a made-up teacher, a tenth of whose codes contradict it. Every
    weight still decodes to the file's value. A weight whose 16-bit position is inside its code's cell starts
    there, to within CELL_NEAR; one that contradicts its code starts on the code's side of the line between them,
    between CELL_NEAR and CELL_FAR from it, the stronger contradiction the nearer; none is on a line or on the
    surrogate's boundary. Negative control: the centred placement is further from the lines."""
    generator = torch.Generator().manual_seed(0)
    out, width = 6, 256
    file_scale = torch.rand(out, width // 128, generator=generator) + 0.5
    per_file = file_scale.repeat_interleave(128, dim=1)
    teacher = torch.randn(out, width, generator=generator) * per_file * 0.9
    level = (teacher / per_file).round().clamp(-1, 1)
    level = torch.where(torch.rand(out, width, generator=generator) < 0.1, torch.randint(-1, 2, (out, width), generator=generator).float(), level)
    scale = (file_scale / 2).repeat_interleave(4, dim=1)
    per_weight = scale.repeat_interleave(32, dim=1)
    offset = torch.where(torch.rand(out, width // 32, generator=generator) < 0.3, -1.0, 1.0)
    latent = importer.placed_in_cells(level, offset, teacher, per_weight)
    made = (w2._fast_levels(latent.unflatten(1, (-1, 32)), scale[..., None], w2.W2) + offset[..., None]) * scale[..., None]
    assert torch.equal(made.flatten(1), level * per_file)
    spread = offset.repeat_interleave(32, dim=1)
    c, code, position = latent / per_weight, 2 * level - spread, teacher / per_weight - spread
    low, high = torch.where(code == -3, -3.0, code - 1), torch.where(code == 3, 3.0, code + 1)
    lines = torch.tensor([-2.0, 0.0, 2.0])
    to_line = (c[..., None] - lines).abs().amin(-1)
    assert float(to_line.min()) > importer.CELL_NEAR - 1e-5 and float(c.abs().max()) < 3 - importer.CELL_NEAR + 1e-5
    inside = (position >= low + importer.CELL_NEAR) & (position <= high - importer.CELL_NEAR)
    assert 0.6 < float(inside.float().mean()) and float((c - position).abs()[inside].max()) < 1e-5
    under, over = (position < low) & (code != -3), (position > high) & (code != 3)
    assert int(under.sum()) > 20 and int(over.sum()) > 20
    for against, edge, sign in ((under, low, 1.0), (over, high, -1.0)):
        distance = (c - edge)[against] * sign  # from the contradicted line, on the code's side
        assert float(distance.min()) == pytest.approx(importer.CELL_NEAR, abs=1e-5) and float(distance.max()) == pytest.approx(importer.CELL_FAR, abs=1e-5)
        strength = (edge - position)[against] * sign  # how far across the line the 16-bit weight is
        order = strength.argsort()
        assert bool((distance[order][1:] <= distance[order][:-1] + 1e-6).all())  # the stronger, the nearer
    beyond = position.abs() >= 3
    assert int(beyond.sum()) > 0 and bool(((c.abs()[beyond & (code.abs() == 3) & (position.sign() == code.sign())] - (3 - importer.CELL_NEAR)).abs() < 1e-5).all())
    centre = torch.where(code.abs() == 3, 2.5 * code.sign(), code)
    assert float(to_line.mean()) < 0.7 * float((centre[..., None] - lines).abs().amin(-1).mean())


@pytest.mark.parametrize("latents", ["level", "teacher"])
def test_a_scale_with_no_fp16_half_is_taken_at_its_nearest_half_and_counted(latents, monkeypatch):
    """`on_offsets` on a matrix whose scales include the bottom of FP16's range. A scale with an FP16 half — every
    scale from 2^-13 up, and the even ones below — is held exactly. One without (an odd multiple of 2^-24 under
    2^-14) takes its nearest half: its nonzero weights are off by at most 2^-24 and are counted, with their groups
    and the largest such scale; the smallest scale there is halves to zero and its group is structurally zero.
    Every other weight is the file's value. A wrong placement in a group that halves exactly still raises."""
    generator = torch.Generator().manual_seed(0)
    tiny = 2.0 ** -24
    scales = torch.tensor([[0.02, 3 * tiny], [1 * tiny, 0.5], [6 * tiny, 2.0 ** -14 + tiny], [0.0, 0.07]])  # [4, 2]: 128 each
    scales = scales.to(torch.float16).float()  # a file's scales are FP16 values
    level = torch.randint(-1, 2, (4, 256), generator=generator).float()
    reference = torch.randn(4, 256, generator=generator) * scales.repeat_interleave(128, dim=1)
    scale, offset, latent, inexact = importer.on_offsets(level, scales, reference, 4, latents)
    assert tuple(scale.shape) == tuple(offset.shape) == (4, 8) and bool((offset.abs() == 1).all())
    assert scale.repeat_interleave(32, dim=1)[1, 0] == 0.0  # the smallest scale: no half but zero
    made = ((w2._fast_levels(latent.unflatten(1, (-1, 32)), scale.clamp_min(w2.FP16_TINY)[..., None], w2.W2) + offset[..., None])
            * scale[..., None]).flatten(1)
    file_value = level * scales.repeat_interleave(128, dim=1)
    no_half = torch.tensor([[False, True], [True, False], [False, True], [False, False]]).repeat_interleave(128, dim=1)
    assert torch.equal(made[~no_half], file_value[~no_half])
    off = (made - file_value).abs()
    assert bool((off[no_half & (level != 0)] > 0).all()) and float(off.max()) <= tiny and not bool(off[level == 0].any())
    assert inexact == {"inexact_weights": int((no_half & (level != 0)).sum()), "inexact_groups": 3,
                       "largest_error": float(off.max()), "largest_scale": float(2.0 ** -14 + tiny)}
    assert inexact["inexact_weights"] > 200 and inexact["largest_error"] == tiny
    clean = importer.on_offsets(level, torch.full((4, 2), 0.03).to(torch.float16).float(), reference, 4, latents)[3]
    assert clean == {"inexact_weights": 0, "inexact_groups": 0, "largest_error": 0.0, "largest_scale": 0.0}
    # Negative control: a placement that puts latents in other cells is refused, with where and what.
    monkeypatch.setattr(importer, "placed_in_cells", lambda level, offset, reference, per_weight: 0.5 * per_weight)
    monkeypatch.setitem(importer.OUTER, "w2", 1.5)
    with pytest.raises(ValueError, match="exact FP16 half .*level .*made .*the placement is wrong"):
        importer.on_offsets(level, scales, reference, 4, latents)


def test_the_loaders_report_totals_what_each_matrix_could_not_hold(ternary_offsets, monkeypatch):
    """What `on_offsets` could not hold exactly is in the report per matrix and in total: the counts summed, the
    largest error and the largest such scale taken over the matrices. (A file with such scales is made up here by
    wrapping the placement; a real one has them only at the bottom of FP16's range.)"""
    teacher, _ = ck.load(ternary_offsets["teacher"])
    original, calls = importer.on_offsets, []

    def counted(*args):
        scale, offset, latent, _ = original(*args)
        calls.append({"inexact_weights": 3 if len(calls) % 2 else 0, "inexact_groups": 1 if len(calls) % 2 else 0,
                      "largest_error": 1e-9 * len(calls), "largest_scale": 1e-6 * (len(calls) % 5)})
        return scale, offset, latent, calls[-1]

    monkeypatch.setattr(importer, "on_offsets", counted)
    _, report = importer.load(ternary_offsets["gguf"], teacher.config, "w2m4-h128s-v4-fp32", teacher=teacher)
    assert len(calls) > 20
    assert report["inexact"] == {"inexact_weights": 3 * (len(calls) // 2), "inexact_groups": len(calls) // 2,
                                 "largest_error": pytest.approx(1e-9 * (len(calls) - 1)), "largest_scale": pytest.approx(4e-6)}
    assert sum("inexact_weights" in site for site in report["sites"].values()) == len(calls) // 2
    assert all(site["inexact_weights"] == 3 for site in report["sites"].values() if "inexact_weights" in site)


def test_the_ternary_file_can_start_with_latents_placed_by_the_teacher(ternary_offsets):
    """`importer.load(..., latents="teacher")` on `w2m4`: every linear's weight is still the file's on the ternary
    grid, bit for bit, and its offsets and scales are the centred start's; the masters are not. Where the 16-bit
    weight agrees with a code, the weight in its basis is the 16-bit weight to within CELL_NEAR of a scale (most
    of them, on this tiny teacher more than half). It needs the teacher and a grid with offsets."""
    teacher, _ = ck.load(ternary_offsets["teacher"])
    load = lambda precision, **c: importer.load(ternary_offsets["gguf"], teacher.config, precision, teacher=teacher, **c)[0]
    placed, centred, reference = load("w2m4-h128s-v4-fp32", latents="teacher"), load("w2m4-h128s-v4-fp32"), load("t128-h128s-fp32")
    followed = []
    for name, module in w2.linears(placed).items():
        other = w2.linears(centred)[name]
        assert torch.equal(module.fast_weight(), w2.linears(reference)[name].fast_weight())
        assert torch.equal(module.w2_offset, other.w2_offset) and torch.equal(module.w2_init_scale, other.w2_init_scale)
        assert torch.equal(module.codes(), other.codes()) and not torch.equal(module.weight, other.weight)
        in_basis = w2.signed_fwht(teacher.get_submodule(name).weight.detach().float(), module.w2_signs, module.block)
        per_weight = module.scales().repeat_interleave(32, dim=1)
        active = per_weight > 0
        followed.append(float(((module.weight_in_basis() - in_basis).abs()[active] <= (importer.CELL_NEAR + 1e-4) * per_weight[active]).float().mean()))
        centred_weight = module.weight.detach().unflatten(1, (-1, 32)) / module.scales().clamp_min(1e-30)[..., None]
        assert float(centred_weight.abs().max()) < 3
    assert min(followed) > 0.3 and sum(followed) / len(followed) > 0.5
    with pytest.raises(ValueError, match="needs the teacher"):
        importer.load(ternary_offsets["gguf"], teacher.config, "w2m4-h128s-v4-fp32", latents="teacher")
    # On this branch the plain four-level grid takes placed latents too (`_placed`): the start of its best student.
    plain = load("w2-h128s-v4-fp32", latents="teacher")
    assert w2.linears(plain) and all(bool(torch.isfinite(m.weight).all()) for m in w2.linears(plain).values())
    with pytest.raises(ValueError, match='latents is "level" or "teacher"'):
        load("w2m4-h128s-v4-fp32", latents="weights")


def test_the_optimizer_goes_tensor_by_tensor_unless_fused(config):
    """On a card torch's default AdamW takes the square root of all second moments at once: a copy of every trained
    weight at each step, the peak of the first 9B runs. The pilot's optimizer is the single-tensor one."""
    model = km.build(config, seed=0)
    w2.install(model, onboard.w2_linears(model, "w2-h32-fp32"), w2.H32)
    _, plain = distill.stage_optimizer(model, False, 1e-2, 1e-3)
    _, fused = distill.stage_optimizer(model, False, 1e-2, 1e-3, fused=True)
    assert plain.defaults["foreach"] is False and not plain.defaults["fused"] and fused.defaults["fused"] is True
    assert [g["base"] for g in plain.param_groups] == [1e-2, 1e-3] and plain.defaults["weight_decay"] == 0.0


def test_the_tables_train_at_their_own_rate_when_given_one_and_at_the_latents_otherwise(config):
    """`stage_optimizer` with the vocabulary tables on a grid (`-v4-`): their latents are a group of their own, at
    `lr_table` when it is given and at the linears' latent rate when it is not; frozen, neither trains."""
    model = km.build(config, seed=0)
    onboard.install(model, "w2-h32-v4-fp32", seed=0)
    assert w2.table_latent_names(model)
    rates = lambda optimizer: {g["kind"]: g["lr"] for g in optimizer.param_groups}
    assert rates(distill.stage_optimizer(model, False, 1e-2, 1e-3, lr_table=5e-4)[1]) == {
        "scales": 1e-2, "latents": 1e-3, "tables": 5e-4}
    assert rates(distill.stage_optimizer(model, False, 1e-2, 1e-3)[1]) == {"scales": 1e-2, "latents": 1e-3, "tables": 1e-3}
    assert rates(distill.stage_optimizer(model, True, 1e-2, 1e-3, lr_table=5e-4)[1]) == {"scales": 1e-2}


@pytest.mark.parametrize("precision,option,kind", [("w2-h32-fp32", "lr_signs", "signs"),
                                                  ("w2-h32-fp32", "lr_rotation", "rotation"),
                                                  ("w2m4-h32-v4-fp32", "lr_offset", "offset"),
                                                  ("w2-h32-fp32", "lr_protected", "protected")])
def test_each_kind_a_stage_trains_by_option_is_a_group_at_that_options_rate(config, precision, option, kind):
    """The trained signs, the rotation's angles, the group offsets and the protected tensors are each a group of their
    own at the rate their option gives, not at the latents' or the scales'; without the option, no such group. While
    the codes are held (the frozen stage) the offsets and the protected tensors still train, with the scales; the
    signs and the rotation do not, as the latents do not."""
    model = km.build(config, seed=0)
    onboard.install(model, precision, seed=0)
    _, optimizer = distill.stage_optimizer(model, False, 1e-2, 1e-3, **{option: 7e-4})
    groups = {g["kind"]: g for g in optimizer.param_groups}
    assert groups[kind]["lr"] == groups[kind]["base"] == 7e-4 and groups[kind]["params"]
    assert groups["scales"]["lr"] == 1e-2 and groups["latents"]["lr"] == 1e-3
    fresh = km.build(config, seed=0)
    onboard.install(fresh, precision, seed=0)
    assert kind not in {g["kind"] for g in distill.stage_optimizer(fresh, False, 1e-2, 1e-3)[1].param_groups}
    held = km.build(config, seed=0)
    onboard.install(held, precision, seed=0)
    frozen = {g["kind"]: g["lr"] for g in distill.stage_optimizer(held, True, 1e-2, 1e-3, **{option: 7e-4})[1].param_groups}
    assert frozen == ({"scales": 1e-2, kind: 7e-4} if kind in ("offset", "protected") else {"scales": 1e-2})


@pytest.mark.parametrize("reading", ["basis", "layer"])
def test_a_stage_trains_the_rotation_in_the_reading_it_is_asked_for(config, reading):
    """`stage_optimizer(..., lr_rotation=, rotation=)` makes the angles the reading names (`w2.ANGLES`), and they are
    the rotation group's parameters."""
    model = km.build(config, seed=0)
    onboard.install(model, "w2-h32-fp32", seed=0)
    _, optimizer = distill.stage_optimizer(model, False, 1e-2, 1e-3, lr_rotation=7e-4, rotation=reading)
    names = w2.angle_names(model)
    assert names and all(name.endswith(w2.ANGLES[reading]) for name in names)
    group = next(g for g in optimizer.param_groups if g["kind"] == "rotation")
    assert {id(p) for p in group["params"]} == {id(model.get_parameter(n)) for n in names}


@pytest.mark.parametrize("shared", [False, True])
def test_the_counts_of_trainable_signs_and_angles_are_the_parameters_that_train(config, shared):
    """`sign_count` and `angle_count`, what a run logs it trains: the numbers of the sign latents and of the angles
    made when signs or a rotation train. Each linear holds its own where the basis gives each its own signs; one
    set serves every linear of an input width where the basis shares them."""
    def installed():
        model = km.build(config, seed=0)
        w2.install(model, onboard.w2_linears(model, "w2-h32-fp32"), w2.Scheme("w2", "signed-fwht32", shared), seed=0)
        return model
    signed, turned = installed(), installed()
    signs = sum(signed.get_parameter(n).numel() for n in w2.train_signs(signed))
    angles = sum(turned.get_parameter(n).numel() for n in w2.train_rotation(turned, "basis"))
    assert distill.sign_count(signed) == signs and distill.angle_count(turned) == angles > 0
    widths = {m.width for m in w2.linears(signed).values()}
    assert (len(w2.sign_latent_names(signed)) == len(widths)) == shared


@pytest.mark.parametrize("trained", ["signs", "rotation"])
def test_assembling_a_gathered_model_saves_trained_signs_and_angles_as_fixed(files, tmp_path, trained):
    """A gathered folder of a run that trained its signs, or its rotation's angles, assembled into a checkpoint: the
    signs are written into the model's signs and the angles into stored angles, as a one-process run saves them, so the
    checkpoint holds no sign latent and no trainable angle, and computes what the gathered model computed."""
    model, manifest = ck.load(files["teacher"])
    onboard.install(model, "w2-h32-fp32", seed=0)
    names = w2.train_signs(model) if trained == "signs" else w2.train_rotation(model, "basis")
    with torch.no_grad():
        for name in names:  # moved off their start, so that writing them in changes the model's tensors
            value = model.get_parameter(name)
            value.copy_(-value if trained == "signs" else value + 0.05)
    record = {"precision": "w2-h32-fp32", "step": 3, "trainable": [n for n, p in model.named_parameters() if p.requires_grad],
              "parent": manifest["digest"], "sites": sorted(w2.linears(model)), "config": model.config.to_dict(),
              "sign_latents": trained == "signs", "rotation": "basis" if trained == "rotation" else None}
    distill.write_gathered(tmp_path / "gathered", {n: t.detach().clone() for n, t in km.stored_state(model).items()}, record)
    batch = kt.rows_batch(distill.read_rows(files["rows"])[:2])
    with torch.no_grad():
        before = loop.scores(model, batch, teacher_at=[], precision="w2-h32-fp32")[0]
    report = distill.assemble(tmp_path / "gathered", tmp_path / "student")
    student, saved = ck.load(tmp_path / "student")
    assert not w2.sign_latent_names(student) and not w2.angle_names(student) and saved["precision"] == "w2-h32-fp32"
    assert (report["signs_flipped"] is not None) == (trained == "signs")
    assert (report["rotations_stored"] is not None) == (trained == "rotation")
    with torch.no_grad():
        torch.testing.assert_close(loop.scores(student, batch, teacher_at=[], precision="w2-h32-fp32")[0], before, atol=1e-5, rtol=0)


def test_a_gathered_folder_is_read_only_against_its_recorded_entries(files, tmp_path):
    """`read_gathered` checks each tensor against the entry its record holds: other bytes are refused. A record
    without entries (the first sharded runs') is read only when that is asked for by name (`unrecorded`)."""
    model, manifest = ck.load(files["teacher"])
    onboard.install(model, "w2-h32-fp32", seed=0)
    state = {n: t.detach().clone() for n, t in km.stored_state(model).items()}
    record = {"precision": "w2-h32-fp32", "step": 0, "trainable": [], "parent": manifest["digest"],
              "sites": sorted(w2.linears(model)), "config": model.config.to_dict(), "sign_latents": False, "rotation": None}
    distill.write_gathered(tmp_path / "gathered", state, record)
    read, meta = distill.read_gathered(tmp_path / "gathered")
    assert meta["step"] == 0 and all(torch.equal(t, state[n]) for n, t in km.stored_state(read).items())
    path = tmp_path / "gathered" / distill.GATHERED_FILE
    written = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({k: v for k, v in written.items() if k != "tensors"}), encoding="utf-8")
    with pytest.raises(ValueError, match="carries no tensor entries"):
        distill.read_gathered(tmp_path / "gathered")
    assert distill.read_gathered(tmp_path / "gathered", unrecorded=True)[1]["step"] == 0
    first = sorted(written["tensors"])[0]  # an entry that no longer describes its tensor: refused
    written["tensors"][first] = {**written["tensors"][first], "sha256": "0" * 64}
    path.write_text(json.dumps(written), encoding="utf-8")
    with pytest.raises(km.StrictLoadError):
        distill.read_gathered(tmp_path / "gathered")


def test_stored_targets_are_read_row_by_row_and_are_the_loaded_ones(files):
    rows = distill.read_rows(files["rows"])
    digest = kt.header(files["rows_targets"])["teacher_digest"]
    stored = kt.Stored(files["rows_targets"], rows=rows, teacher_digest=digest)
    loaded = kt.load(files["rows_targets"], rows=rows, teacher_digest=digest)
    index = torch.tensor([7, 0, 31, 7])
    got = stored.select(index)
    assert stored.k == 32 and stored.temperature == 1.0 and got.ids.dtype == torch.long
    assert torch.equal(got.ids, loaded.ids[index]) and torch.equal(got.logprobs, loaded.logprobs[index])
    assert torch.equal(got.tail, loaded.tail[index])
    # Taken batch by batch and kept compact off the device, the file is the one `save` writes from the whole set.
    # (In the same batches of 8: on the CPU a matmul's last bits depend on the batch it was part of.)
    teacher, manifest = ck.load(files["teacher"])
    parts = [kt.targets(teacher, kt.rows_batch(rows[i:i + 8]), k=32, temperature=1.0) for i in range(0, 32, 8)]
    whole = ks.Teacher(*(torch.cat([getattr(p, name) for p in parts]) for name in ("ids", "logprobs", "tail")), 1.0)
    assert [t.dtype for t in kt.compact(whole)] == [torch.int32, torch.float16, torch.float32]
    assert torch.equal(loaded.ids, whole.ids) and torch.equal(loaded.logprobs, whole.logprobs.half().float())
    assert torch.equal(loaded.tail, whole.tail)
    with pytest.raises(ValueError, match="compact teacher targets"):
        kt.write(files["rows_targets"].with_name("x.safetensors"), whole.ids, whole.logprobs, whole.tail, temperature=1.0,
                 rows=rows, teacher_digest=digest, vocab_size=256)
    # A sidecar lets go of its file when it is closed, and a run closes the two it opens.
    with kt.Stored(files["rows_targets"], rows=rows, teacher_digest=digest) as opened:
        assert opened.select(index).ids.shape == (4, 16, 32)
    assert not opened._open
    opened.close()  # closing twice is closing
    with pytest.raises(KeyError):
        opened.select(index)
    with pytest.raises(ValueError, match="is from teacher"):
        kt.Stored(files["rows_targets"], rows=rows, teacher_digest="0" * 64)
    with pytest.raises(ValueError, match="other token rows"):
        kt.Stored(files["rows_targets"], rows=rows[:8], teacher_digest=digest)


def test_a_batch_made_from_rows_is_on_the_rows_device(files):
    """The second cluster trial stopped at its first step: the loss mask of a batch was built on the CPU beside
    rows on the card, and nothing on a CPU can see that. A meta tensor can: it has a device and no data. The rows,
    the mask and the stored targets of a batch are on one device, and a batch that is not is refused before the
    forward, by name."""
    rows = distill.read_rows(files["rows"])
    index = torch.tensor([3, 1])
    digest = kt.header(files["rows_targets"])["teacher_digest"]
    stored = kt.Stored(files["rows_targets"], rows=rows, teacher_digest=digest)
    batch = kt.rows_batch(rows[index].to("meta"), distill.teacher_slice(stored, index, "meta"))
    tensors = [batch.input_ids, batch.labels, batch.loss_mask, batch.teacher.ids, batch.teacher.logprobs, batch.teacher.tail]
    assert {t.device.type for t in tensors} == {"meta"}
    loaded = kt.load(files["rows_targets"], rows=rows, teacher_digest=digest)
    assert distill.teacher_slice(loaded, index, "meta").ids.device.type == "meta"
    ks.check_batch(batch)
    # Negative control: the batch as the bug made it.
    wrong = ks.Batch(batch.input_ids, batch.labels, torch.ones(2, 16, dtype=torch.bool), {}, batch.teacher)
    with pytest.raises(ValueError, match="must be on one device.*loss_mask.*cpu"):
        ks.check_batch(wrong)
    with pytest.raises(ValueError, match="must be on one device"):
        ks.check_batch(ks.Batch(batch.input_ids, batch.labels, batch.loss_mask, {"advantages": torch.zeros(2, 16)}))
    with pytest.raises(ValueError, match="must be on one device.*teacher.tail"):
        ks.check_batch(ks.Batch(batch.input_ids, batch.labels, batch.loss_mask, {},
                                ks.Teacher(batch.teacher.ids, batch.teacher.logprobs, torch.zeros(2, 16), 1.0)))


def test_the_share_of_codes_changed_is_counted_code_by_code(config):
    """Seven codes changed by hand, in every lane of a byte and in two linears, out of all the two-bit codes of
    the model: the share is seven over that count, and the comparison moves on to the codes as they are now."""
    model = km.build(config, seed=0)
    w2.install(model, onboard.w2_linears(model, "w2-h32-fp32"), w2.H32)
    sites = w2.linears(model)
    total = sum(m.weight.numel() for m in sites.values())
    before = distill.packed_codes(model)
    assert sum(t.numel() for t in before.values()) * 4 == total and distill.codes_changed(model, before)[0] == 0.0
    first, second = list(sites.values())[0], list(sites.values())[-1]
    with torch.no_grad():
        for module, places in ((first, [(0, 0), (0, 1), (0, 2), (0, 3), (1, 5)]), (second, [(2, 7), (3, 30)])):
            for row, lane in places:  # across zero: another code, whatever the scale
                module.weight[row, lane] = -module.weight[row, lane]
    share, now = distill.codes_changed(model, before)
    assert share == 7 / total
    assert distill.codes_changed(model, now)[0] == 0.0
    # Three of the seven put back, and one code changed that had not: of the four that differ from the last
    # reading, three are what they were at the reading before it.
    with torch.no_grad():
        for module, row, lane in ((first, 0, 0), (first, 1, 5), (second, 3, 30), (second, 0, 9)):
            module.weight[row, lane] = -module.weight[row, lane]
    share, last = distill.codes_changed(model, now)
    assert share == 4 / total and distill.codes_back(model, last, now, before) == 3 / total
    assert distill.codes_back(model, last, now, now) == 0.0 and distill.codes_back(model, now, now, before) == 0.0
    # Taken as each linear's forward begins, they are the same codes: how a sharded run reads them.
    with distill.codes_seen(model) as seen:
        assert not seen
        model(torch.randint(0, 256, (1, 9)))
    assert seen.keys() == last.keys() and all(torch.equal(seen[name], last[name]) for name in last)
    assert not any(module._forward_pre_hooks for module in sites.values())


def test_a_code_log_says_what_changed_and_what_changed_back(config):
    """Three readings: nothing to compare the first with, the share changed at the second, and at the third also the
    share that went back to the first reading's code."""
    model = km.build(config, seed=0)
    w2.install(model, onboard.w2_linears(model, "w2-h32-fp32"), w2.H32)
    module = next(iter(w2.linears(model).values()))
    total = sum(m.weight.numel() for m in w2.linears(model).values())
    log = distill.CodeLog(model)
    assert log.read() == (None, None)
    with torch.no_grad():
        module.weight[0, :3] = -module.weight[0, :3]
    assert log.read() == (3 / total, None)
    with torch.no_grad():
        module.weight[0, :2] = -module.weight[0, :2]
    assert log.read() == (2 / total, 2 / total)
    assert log.read() == (0.0, 0.0)


@pytest.mark.parametrize("device", ["cpu", "mps", "cuda"])
def test_the_mean_kept_on_the_host_is_the_mean_kept_on_the_device_to_the_bit(device):
    """`WeightAverage(host=True)`: the mean in host memory (pinned for a CUDA card) is the mean beside the weights,
    bit for bit, after many steps of weights in several dtypes and shapes, and puts the same values back. Each update
    is three singly rounded fp32 operations on either side, so the device's arithmetic and the host's agree."""
    if device == "mps" and not torch.backends.mps.is_available() or device == "cuda" and not torch.cuda.is_available():
        pytest.skip(f"no {device} here")
    g = torch.Generator().manual_seed(0)
    weights = [nn.Parameter(torch.randn(shape, generator=g).to(dtype).to(device))
               for shape, dtype in (((257, 33), torch.float32), ((1000,), torch.float32), ((64, 48), torch.bfloat16))]
    optimizer = torch.optim.SGD(weights, lr=0.1)
    homes = {"device": distill.WeightAverage(optimizer), "host": distill.WeightAverage(optimizer, host=True)}
    for _ in range(23):
        with torch.no_grad():
            for w in weights:
                w.add_(torch.randn(w.shape, generator=g).to(w.dtype).to(device) * 0.01)
        for average in homes.values():
            average.add()
    on_device, on_host = homes["device"], homes["host"]
    assert on_host.count == on_device.count == 23
    assert all(m.device.type == "cpu" for m in on_host.means) and all(m.device.type == device for m in on_device.means)
    if device == "cuda":
        assert all(m.is_pinned() for m in on_host.means)
    for a, b in zip(on_device.means, on_host.means, strict=True):
        assert a.dtype == b.dtype == torch.float32 and torch.equal(a.cpu(), b)
    copies = [[w.detach().clone() for w in weights] for _ in homes]
    for average, tensors in zip(homes.values(), copies):
        average.put(tensors)
    assert all(torch.equal(a, b) for a, b in zip(*copies))


def test_the_teachers_confidence_on_a_rows_file_is_its_mean_probability_of_the_next_token(files, tmp_path, capsys):
    """`teacher-confidence`: from the stored targets alone, the teacher's mean probability of each position's next
    token, a listed label counting its stored probability and another 0. Against the teacher's own forward pass:
    the same mean of its probabilities of the labels it lists (to the sidecar's fp16 rounding), and no more than the
    mean over every label. Written to --out once; a taken --out is refused."""
    assert pilot.main(["teacher-confidence", "--teacher", str(files["teacher"]), "--rows", str(files["rows"]),
                       "--targets", str(files["rows_targets"]), "--batch-rows", "5", "--out", str(tmp_path / "gamma.json")]) == 0
    result = json.loads(capsys.readouterr().out)
    assert json.loads((tmp_path / "gamma.json").read_text(encoding="utf-8")) == result
    teacher, _ = ck.load(files["teacher"])
    rows = distill.read_rows(files["rows"]).long()
    with torch.no_grad():
        p = torch.softmax(teacher(rows[:, :-1]).logits.double(), -1)
    labels = rows[:, 1:]
    p_label = p.gather(-1, labels.unsqueeze(-1))[..., 0]
    listed = (p.topk(32, dim=-1).indices == labels.unsqueeze(-1)).any(-1)
    assert result["positions"] == labels.numel() and result["k"] == 32
    assert result["listed"] == pytest.approx(float(listed.double().mean()), abs=2 / labels.numel())
    assert result["gamma"] == pytest.approx(float((p_label * listed).mean()), rel=2e-3)
    assert result["gamma"] <= float(p_label.mean()) + 1e-6
    with pytest.raises(FileExistsError, match="nothing is written over"):
        pilot.main(["teacher-confidence", "--teacher", str(files["teacher"]), "--rows", str(files["rows"]),
                    "--targets", str(files["rows_targets"]), "--out", str(tmp_path / "gamma.json")])


def test_the_probe_measures_the_minimums_pull_without_changing_the_model(files, tmp_path, monkeypatch):
    """`probe_offsets` on a `w2m4` start whose offsets are fitted to the weights: two disjoint sets of eight batches
    of two rows. Every active group counts once, overall and by kind of projection; the pull estimate is the
    formula's of the correlation; the model's tensors, gradients and trainable flags are as they were. With the two
    sets made the same, both correlations are 1: the sets differ in nothing but their rows. Refused: a grid without
    offsets, and sets that need more rows than there are. The command line writes the same numbers to a file. (A
    study's run made its student until 2026-12-05; a start with fitted offsets asks the probe the same questions.)"""
    two_bit_start(files["teacher"], tmp_path / "student", tables=True, offset_bits=4, offset_start="fit")
    student, manifest = ck.load(tmp_path / "student")
    rows, (_, teacher) = distill.read_rows(files["rows"]), ck.load(files["teacher"])
    with kt.Stored(files["rows_targets"], rows=rows, teacher_digest=teacher["digest"]) as targets:
        probe = lambda: distill.probe_offsets(student, manifest["precision"], rows, targets, k=8, batch_rows=2, seed=0,
                                              lam=0.8, temperature=1.0, device="cpu")
        for name in w2.scale_names(student)[:3]:  # some flags off, so that the flags the probe restores say something
            student.get_parameter(name).requires_grad_(False)
        flags_before = {n: p.requires_grad for n, p in student.named_parameters()}
        saved = probe()  # the checkpoint as it is: what the command line reads too
        assert {n: p.requires_grad for n, p in student.named_parameters()} == flags_before
        assert sum(flags_before.values()) > len(w2.offset_names(student))  # more than the offsets train: the probe narrows them
        with torch.no_grad():  # one structurally zero group: it is not counted
            next(iter(w2.linears(student).values())).w2_init_scale[0, 0] = 0.0
        before = {n: t.clone() for n, t in km.stored_state(student).items()}
        flags = {n: p.requires_grad for n, p in student.named_parameters()}
        result = probe()
        assert all(torch.equal(t, before[n]) for n, t in km.stored_state(student).items())
        assert all(p.grad is None and p.requires_grad == flags[n] for n, p in student.named_parameters())
        active = sum(int((m.w2_init_scale > 0).sum()) for m in w2.linears(student).values())
        total = sum(m.w2_init_scale.numel() for m in w2.linears(student).values())
        assert result["groups"] == active == total - 1 == sum(v["groups"] for v in result["by_kind"].values())
        assert {"gate_proj", "down_proj", "q_proj"} <= set(result["by_kind"]) and result["tokens_per_batch"] == 32
        for key in ("correlation", "sign_correlation"):
            c, pull = result[key], result[key.replace("correlation", "pull_over_batch_noise")]
            assert -1 <= c < 1 and (pull is None if c < 0 else pull == pytest.approx((c / ((1 - c) * 8)) ** 0.5))
        same = lambda n, seed, epoch: torch.cat([torch.arange(16), torch.arange(16)])  # set B is set A
        monkeypatch.setattr(distill.kd, "permutation", same)
        twin = probe()
        assert twin["correlation"] == pytest.approx(1.0, abs=1e-9) and twin["sign_correlation"] == 1.0
        monkeypatch.undo()
        # Whatever happens inside, the model comes back as it went in: flags, gradients, training mode.
        student.eval()
        student.get_parameter(w2.offset_names(student)[0]).grad = torch.ones_like(student.get_parameter(w2.offset_names(student)[0]))
        kept = {n: (p.requires_grad, None if p.grad is None else p.grad.clone()) for n, p in student.named_parameters()}

        def failing(*args, **kwargs):
            raise RuntimeError("a pass that fails")
        monkeypatch.setattr(distill.loop, "step_loss", failing)
        with pytest.raises(RuntimeError, match="a pass that fails"):
            probe()
        monkeypatch.undo()
        assert all(not m.training for m in student.modules())
        assert all(p.requires_grad == kept[n][0] and (p.grad is None) == (kept[n][1] is None) for n, p in student.named_parameters())
        assert torch.equal(student.get_parameter(w2.offset_names(student)[0]).grad, kept[w2.offset_names(student)[0]][1])
        probe()
        assert all(not m.training for m in student.modules())
        with pytest.raises(ValueError, match="need 64 rows"):
            distill.probe_offsets(student, manifest["precision"], rows, targets, k=16, batch_rows=2, seed=0, lam=0.8,
                                  temperature=1.0, device="cpu")
    two_bit_start(files["teacher"], tmp_path / "plain", tables=True)
    plain, plain_manifest = ck.load(tmp_path / "plain")
    with kt.Stored(files["rows_targets"], rows=rows, teacher_digest=teacher["digest"]) as targets, \
            pytest.raises(ValueError, match="no group offsets"):
        distill.probe_offsets(plain, plain_manifest["precision"], rows, targets, k=2, batch_rows=2, seed=0, lam=0.8,
                              temperature=1.0, device="cpu")
    out = tmp_path / "probe.json"
    assert pilot.main(["probe-offsets", "--student", str(tmp_path / "student"), "--teacher", str(files["teacher"]),
                       "--rows", str(files["rows"]), "--targets", str(files["rows_targets"]), "--k", "8",
                       "--batch-rows", "2", "--out", str(out)]) == 0
    written = json.loads(out.read_text(encoding="utf-8"))
    assert written["correlation"] == pytest.approx(saved["correlation"]) and written["student"] == str(tmp_path / "student")
    assert written["groups"] == result["groups"] + 1


@pytest.mark.parametrize("precision,trained", [("w2m4-h32-v4-fp32", "rotation"), ("w2-h32-fp32", "signs"),
                                               ("w2-h32-fp32", "rotation")])  # signs and offsets do not train together
def test_the_protected_tensors_are_on_no_grid_and_are_no_vocabulary_table(precision, trained):
    """`protected_names`: the parameters a stage keeps in fp32 under every contract, or trains at --lr-protected. No
    scale, latent, offset, trained sign or rotation angle is among them, and no vocabulary table, whether the
    contract holds the tables on a grid (`-v4-`) or leaves them plain; the norms are, and nothing else is left out."""
    model = km.build(tiny_config(), seed=0)
    onboard.install(model, precision, seed=0)
    if trained == "signs":  # a stage trains one of the two, never both
        w2.train_signs(model)
    else:
        w2.train_rotation(model, "basis")
    protected = set(distill.protected_names(model))
    on_a_grid = set(w2.scale_names(model) + w2.latent_names(model) + w2.table_scale_names(model)
                    + w2.table_latent_names(model) + w2.sign_latent_names(model) + w2.angle_names(model)
                    + w2.offset_names(model))
    assert bool(w2.sign_latent_names(model)) == (trained == "signs") and bool(w2.angle_names(model)) == (trained == "rotation")
    assert bool(w2.offset_names(model)) == precision.startswith("w2m")
    assert not protected & on_a_grid
    tables = {id(model.get_submodule(name).weight) for name in onboard.TABLES[km.architecture(model)].values()}
    assert not [n for n, p in model.named_parameters() if n in protected and id(p) in tables]
    assert "model.norm.weight" in protected
    assert protected | on_a_grid | {n for n, p in model.named_parameters() if id(p) in tables} == {n for n, _ in model.named_parameters()}


def test_the_offsets_rate_is_shut_before_their_start_then_rises_over_their_warm_up():
    """`offset_ramp`: the factor on the offsets' rate for the step that starts after `tokens` training tokens: 0 before
    --offset-from, rising linearly to 1 over --offset-warmup tokens after it, and 1 at once without a warm-up."""
    ramp = argparse.Namespace(offset_from=100, offset_warmup=50)
    assert [distill.offset_ramp(ramp, t) for t in (0, 99, 100, 125, 150, 400)] == [0.0, 0.0, 0.0, 0.5, 1.0, 1.0]
    assert [distill.offset_ramp(argparse.Namespace(offset_from=100, offset_warmup=0), t) for t in (99, 100)] == [0.0, 1.0]


def test_the_rotation_trains_from_the_first_token_of_its_window_to_the_one_before_its_end():
    """`rotation_trains`: the step that starts after `tokens` training tokens is inside [--rotation-from,
    --rotation-until); with no end, every step from the start on."""
    window = argparse.Namespace(rotation_from=256, rotation_until=512)
    assert [distill.rotation_trains(window, t) for t in (0, 255, 256, 511, 512, 600)] == [False, False, True, True, False, False]
    open_ended = argparse.Namespace(rotation_from=0, rotation_until=None)
    assert distill.rotation_trains(open_ended, 0) and distill.rotation_trains(open_ended, 10 ** 9)
