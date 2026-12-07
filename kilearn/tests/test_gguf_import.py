"""T0: the import of a published ternary GGUF (kilearn/gguf/ternary.py). No such file is in the repository, so the tests write
one: a small Qwen3.5 model put through the steps llama.cpp's converter documents — its tensor names, its changes to
values, the value-head reorder, the Hadamard fold with one sign vector per width, ternary blocks — in the test helper's
own code (kilearn/testing.py), and read back by the importer. Each way the layout could be misread has a file that the importer refuses."""

import math
import struct

import pytest
import torch
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

from kilearn import loop
from kilearn import model as km
from kilearn import onboard
from kilearn import params as kp
from kilearn import signals as ks
from kilearn import w2
from kilearn.gguf import ternary

from kilearn.testing import FOLDED, write_ternary_gguf

pytestmark = [pytest.mark.t0, pytest.mark.usefixtures("two_bit_shapes")]  # the study shapes (conftest.py)

BLOCK = 128
TERNARY, FOUR = "t128-h128s-fp32", "w2-h128s-fp32"
@pytest.fixture(autouse=True)
def contracts(monkeypatch):
    """The file's fold, as two contracts: the registered ones are in blocks of 4096, too wide for a test model."""
    for name, grid in ((TERNARY, "t128"), (FOUR, "w2")):
        monkeypatch.setitem(kp.CONTRACTS, name, kp.Contract(torch.float32, None, w2=w2.Scheme(grid, "signed-fwht128", True)))


def _config(tied=False, **changes):
    return Qwen3_5TextConfig(**{**dict(vocab_size=64, hidden_size=128, intermediate_size=256, num_hidden_layers=4,
                                       num_attention_heads=4, num_key_value_heads=2, head_dim=32, linear_key_head_dim=32,
                                       linear_value_head_dim=32, linear_num_key_heads=2, linear_num_value_heads=4,
                                       tie_word_embeddings=tied), **changes})


def _ternary_reference(source, signs):
    """What the file's model computes, as a plain model: every folded matrix and the embedding replaced by its
    ternary values taken back to the original basis; and each folded matrix's ternary values in the rotated one."""
    plain = km.build(source.config, seed=5)
    km.load_state_strict(plain, {n: t.detach().clone() for n, t in km.stored_state(source).items()})
    rotated = {}
    with torch.no_grad():
        for hf, parameter in plain.named_parameters():
            if not (any(f"{part}.weight" in hf for part in FOLDED) or hf == "model.embed_tokens.weight"):
                continue
            s = signs[parameter.shape[1]]
            groups = w2.signed_fwht(parameter.detach(), s, BLOCK).unflatten(1, (-1, 128))
            scales = w2.fit_scales(groups.flatten(0, 1), grid=w2.T128).unflatten(0, (parameter.shape[0], -1))
            held = w2.dequantize(w2.quantize(groups, scales, w2.T128), scales, w2.T128).flatten(1)
            rotated[hf.removesuffix(".weight")] = (held, scales)
            parameter.copy_(w2.signed_fwht_inverse(held, s, BLOCK))
    return plain, rotated


def _batch():
    ids = torch.randint(0, 64, (4, 17), generator=torch.Generator().manual_seed(0))
    return ks.Batch(ids[:, :-1], ids[:, 1:], torch.ones(4, 16, dtype=torch.bool))


def _source(tied=False, **changes):
    """A stand-in for the 16-bit model: random, with norm gains and decays moved off their initial values so that
    a transform left out of the import would show."""
    model = km.build(_config(tied, **changes), seed=0)
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if parameter.ndim == 1:
                parameter.add_(0.1 * torch.randn(parameter.shape, generator=g))
    return model


@pytest.mark.parametrize("kind,scale_first", [(ternary.Q2_0, True), (ternary.PQ2_0, True), (ternary.PQ2_0, False)])
def test_a_ternary_file_comes_back_as_the_model_it_stores(tmp_path, kind, scale_first):
    source = _source()
    signs = write_ternary_gguf(tmp_path / "model.gguf", source, kind=kind, scale_first=scale_first)
    reference, rotated = _ternary_reference(source, signs)
    model, report = ternary.load(tmp_path / "model.gguf", source.config, TERNARY, teacher=source)
    sites = w2.linears(model)
    assert len(sites) == 25 and report["block"] == BLOCK and set(report["sites"]) == set(sites)
    for name, site in sites.items():  # the file's levels and scales, exactly, in Hugging Face's row order
        held, scales = rotated[name]
        assert torch.equal(site.hard_weight().detach(), held) and torch.equal(site.w2_init_scale, scales.float())
        assert torch.equal(site.w2_signs, signs[site.width]) and not site.w2_rho.any()
        assert int(site.weight.count_nonzero()) and float((site.weight.abs() / site.scales().repeat_interleave(128, 1)).max()) < 1
    assert report["min_sign_agreement"] == 1.0  # the file was made from this teacher
    # Protected tensors: the source's own, with llama.cpp's changes undone (1 + w in fp32 costs the last bit).
    for name, value in km.stored_state(source).items():
        if not any(f"{part}.weight" in name for part in FOLDED) and name != "model.embed_tokens.weight":
            torch.testing.assert_close(model.get_parameter(name), value, atol=1e-6, rtol=0)
    for name in ("lm_head.weight", "model.embed_tokens.weight"):  # stored ternary and rotated; fp32 and unrotated here
        torch.testing.assert_close(model.get_parameter(name), reference.get_parameter(name), atol=1e-6, rtol=0)
    batch = _batch()
    with torch.no_grad():
        got = loop.token_logprobs(model, batch, precision=TERNARY)
        assert float((got - loop.token_logprobs(reference, batch)).abs().max()) < 1e-4
        assert float((got - loop.token_logprobs(source, batch)).abs().max()) > 1e-2  # and it is not the 16-bit model


def test_under_a_contract_that_holds_the_tables_the_imported_tables_go_on_its_grid(tmp_path, monkeypatch):
    """The same file under the same grid and basis, with the two vocabulary tables on the sixteen-level grid
    (`-v4-`): the tables the file decodes to are put on that grid, and every two-bit linear is as without it."""
    v4 = "w2-h128s-v4-fp32"
    monkeypatch.setitem(kp.CONTRACTS, v4, kp.Contract(torch.float32, None, w2=w2.Scheme("w2", "signed-fwht128", True),
                                                      tables=w2.V4))
    source = _source()
    write_ternary_gguf(tmp_path / "model.gguf", source)
    plain, _ = ternary.load(tmp_path / "model.gguf", source.config, FOUR, teacher=source)
    gridded, _ = ternary.load(tmp_path / "model.gguf", source.config, v4, teacher=source)
    assert not w2.table_latent_names(plain) and w2.table_latent_names(gridded)
    embedding, head = onboard.tables(gridded, v4)
    assert {embedding, head} == {"model.embed_tokens", "lm_head"}
    for name, site in w2.linears(plain).items():
        assert torch.equal(w2.linears(gridded)[name].hard_weight().detach(), site.hard_weight().detach())


def test_on_the_four_level_grid_a_third_of_the_scale_holds_the_file_and_zeros_take_the_teachers_side(tmp_path):
    source = _source()
    signs = write_ternary_gguf(tmp_path / "model.gguf", source)
    _, rotated = _ternary_reference(source, signs)
    model, _ = ternary.load(tmp_path / "model.gguf", source.config, FOUR, teacher=source)
    for name, site in w2.linears(model).items():
        held, scales = rotated[name]
        third = w2.round_to_fp16(scales.double() / 3).float()
        assert torch.equal(site.w2_init_scale, third.repeat_interleave(4, dim=1))
        per_weight, hard = third.repeat_interleave(128, dim=1), site.hard_weight().detach()
        nonzero = held != 0
        assert torch.equal(hard[nonzero], (3 * per_weight * held.sign())[nonzero])  # ±s as three thirds
        assert float(((hard - held).abs()[nonzero] / held.abs()[nonzero]).max()) < 1e-3  # FP16(s/3)·3 against s
        teacher = w2.signed_fwht(source.get_submodule(name).weight.detach(), signs[site.width], BLOCK)
        assert torch.equal(hard[~nonzero], (per_weight * torch.where(teacher >= 0, 1.0, -1.0))[~nonzero])
        # Where the latents start: an outer level inside its interval, a zero on the inner level itself — a whole
        # scale from the decision line.
        ratio = site.weight.detach().abs() / per_weight
        assert float(ratio[nonzero].min()) == pytest.approx(2.5)
        assert float(ratio[~nonzero].min()) == pytest.approx(1.0) and float(ratio[~nonzero].max()) == pytest.approx(1.0)
    # The start next to the line is the same forward, with every zero a thousandth of a scale from changing sign.
    near, _ = ternary.load(tmp_path / "model.gguf", source.config, FOUR, teacher=source, zero_start=1e-3)
    for name, site in w2.linears(near).items():
        other = w2.linears(model)[name]
        assert torch.equal(site.hard_weight(), other.hard_weight()) and not torch.equal(site.weight, other.weight)
        zeros = rotated[name][0] == 0
        assert float((site.weight.detach().abs() / site.scales().repeat_interleave(32, 1))[zeros].max()) == pytest.approx(1e-3)
    # "teacher": each zero starts at the magnitude its 16-bit weight has in this basis, held inside the level.
    placed, _ = ternary.load(tmp_path / "model.gguf", source.config, FOUR, teacher=source, zero_start="teacher")
    spread = []
    for name, site in w2.linears(placed).items():
        other = w2.linears(model)[name]
        assert torch.equal(site.hard_weight(), other.hard_weight())  # the same forward
        zeros, per_weight = rotated[name][0] == 0, site.scales().detach().repeat_interleave(32, 1)
        teacher = w2.signed_fwht(source.get_submodule(name).weight.detach(), signs[site.width], BLOCK)
        expected = (teacher.abs() / per_weight).clamp(0.25, 1.75) * per_weight * torch.where(teacher >= 0, 1.0, -1.0)
        torch.testing.assert_close(site.weight.detach()[zeros], expected[zeros], rtol=1e-6, atol=0)
        assert torch.equal(site.weight.detach()[~zeros], other.weight.detach()[~zeros])  # only the zeros are placed
        spread.append((site.weight.detach().abs() / per_weight)[zeros])
    spread = torch.cat(spread)
    assert float(spread.min()) == pytest.approx(0.25) and float(spread.max()) <= 1.75 + 1e-6
    assert 0.2 < float(((spread > 0.26) & (spread < 1.74)).float().mean())  # and not all of them at an end
    for bad in (0.0, 2.0, -1.0, True, "centre"):
        with pytest.raises(ValueError, match="zero_start"):
            ternary.load(tmp_path / "model.gguf", source.config, FOUR, teacher=source, zero_start=bad)
    with pytest.raises(ValueError, match="pass the 16-bit teacher"):
        ternary.load(tmp_path / "model.gguf", source.config, FOUR)
    assert math.isfinite(float(loop.token_logprobs(model, _batch(), precision=FOUR).sum()))


def test_placing_a_latent_by_the_16_bit_weight_keeps_its_code_and_says_how_easily_it_changes():
    """`_placed` on four weights of each kind, on both grids. The 16-bit weight inside its code's interval is the
    latent, no closer than NEAR to a line. A 16-bit weight that contradicts the code puts the latent on the code's
    side of the line, from NEAR to FAR from it, the stronger contradiction nearer. Every latent rounds to the
    file's code, and none sits on the surrogate's boundary or a line."""
    for grid, unit, line, top in ((w2.W2, 1.0, 2.0, 3.0), (w2.T128, 1 / 3, 0.5, 1.0)):
        scale = torch.full((1, 1), 0.5)
        # In scales of the four-level grid: outer codes with the weight inside (2.6), above the boundary (9), on the
        # wrong side of the line (1.4, 0.4) and of the other sign (-1); zeros with it inside (0.6, -1.2, 0.001) and
        # beyond the line (2.2, -5, 3).
        level = torch.tensor([[1.0, 1.0, 1.0, 1.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
        size = torch.tensor([[2.6, 9.0, 1.4, 0.4, -1.0, -2.2, 0.6, -1.2, 0.001, 2.2, -5.0, 3.0]]) * unit
        z = (ternary._placed(level, size * 0.5, scale.expand_as(level), grid) / 0.5)[0]
        near, far = ternary.NEAR * unit, ternary.FAR * unit
        assert z[0] == pytest.approx(2.6 * unit) and z[5] == pytest.approx(-2.2 * unit)  # the 16-bit weight itself
        assert z[1] == pytest.approx(top - near)  # held inside the surrogate's boundary
        against = z[2:5]  # 1.4, 0.4, −1 along the code's side: the last contradicts most and starts nearest the line
        assert against.tolist() == pytest.approx([line + far, line + (near + far) / 2, line + near])
        assert z[6] == pytest.approx(0.6 * unit) and z[7] == pytest.approx(-1.2 * unit)
        assert z[8] == pytest.approx(near if grid is w2.W2 else 0.001 * unit)  # the four-level grid has a line at 0
        beyond = z[9:12]  # 2.2, −5, 3: the largest contradicts a zero most; each on the 16-bit weight's side
        assert beyond.tolist() == pytest.approx([line - far, -(line - near), line - (near + far) / 2])
        group = torch.zeros(1, grid.group)
        group[0, :12] = z * 0.5
        codes = w2.quantize(group, torch.full((1,), 0.5), grid)[0, :12]
        want = [3, 3, 3, 3, 3, 0, 2, 1, 2, 2, 1, 2] if grid is w2.W2 else [2, 2, 2, 2, 2, 0, 1, 1, 1, 1, 1, 1]
        assert codes.tolist() == want  # the file's code, every one
        lines = (0.0, line) if grid is w2.W2 else (line,)  # the ternary zero's interval has no line at 0
        assert min(float((z.abs() - at).abs().min()) for at in lines) >= near - 1e-6
        assert float(z.abs().max()) < top
    assert ternary._placed(torch.ones(1, 2), torch.ones(1, 2), torch.zeros(1, 2), w2.W2).tolist() == [[0.0, 0.0]]  # no scale, no weight


def test_latents_placed_by_the_teacher_are_the_same_forward_with_weights_near_the_lines(tmp_path):
    """The import with `latents="teacher"` on both grids: the forward at the start is the fixed-point import's, to
    the bit; where the fixed-point import has no latent within half a scale of a decision line, this one has a
    share of them; and the two vocabulary tables come from the file or, when asked, from the 16-bit model."""
    source = _source()
    signs = write_ternary_gguf(tmp_path / "model.gguf", source)
    for precision, group, lines in ((FOUR, 32, (0.0, 2.0)), (TERNARY, 128, (0.5,))):
        fixed, _ = ternary.load(tmp_path / "model.gguf", source.config, precision, teacher=source)
        placed, _ = ternary.load(tmp_path / "model.gguf", source.config, precision, teacher=source, latents="teacher")
        unit = 1.0 if precision == FOUR else 1 / 3
        near_a_line = {"fixed": [], "placed": []}
        for name, site in w2.linears(placed).items():
            other = w2.linears(fixed)[name]
            assert torch.equal(site.hard_weight(), other.hard_weight()) and torch.equal(site.codes(), other.codes())
            assert not torch.equal(site.weight, other.weight)
            for kind, module in (("fixed", other), ("placed", site)):
                z = module.weight.detach().abs() / module.scales().detach().repeat_interleave(group, 1)
                distance = torch.stack([(z - line).abs() for line in lines]).min(0).values
                near_a_line[kind].append(distance.flatten())
                assert float(z.max()) < module.grid.outer
        fixed_d, placed_d = torch.cat(near_a_line["fixed"]), torch.cat(near_a_line["placed"])
        assert float(fixed_d.min()) >= 0.25 - 1e-6  # a quarter of a ternary scale, half a four-level one, or more
        assert float(placed_d.min()) >= ternary.NEAR * unit - 1e-6  # none on a line
        assert float((placed_d < 0.5 * unit).float().mean()) > 0.2  # and a real share within reach of one
    with_file, _ = ternary.load(tmp_path / "model.gguf", source.config, FOUR, teacher=source)
    with_teacher, report = ternary.load(tmp_path / "model.gguf", source.config, FOUR, teacher=source, tables_from="teacher")
    for name in ("model.embed_tokens.weight", "lm_head.weight"):
        assert torch.equal(with_teacher.get_parameter(name), source.get_parameter(name))
        assert not torch.equal(with_file.get_parameter(name), source.get_parameter(name))
    assert 0.5 < report["protected"]["model.embed_tokens.weight"] < 1.0  # still the file's cosine: what was replaced
    for name, site in w2.linears(with_teacher).items():  # nothing else changes
        assert torch.equal(site.weight, w2.linears(with_file)[name].weight)
    for bad in (dict(latents="centre"), dict(tables_from="both"), dict(weights="mine"),
                dict(latents="teacher", zero_start=0.5)):
        with pytest.raises(ValueError, match="latents"):
            ternary.load(tmp_path / "model.gguf", source.config, FOUR, teacher=source, **bad)
    with pytest.raises(ValueError, match="needs the teacher"):
        ternary.load(tmp_path / "model.gguf", source.config, TERNARY, latents="teacher")


def test_the_teachers_weights_on_the_files_basis_and_scales(tmp_path):
    """`weights="teacher"`: the file gives its signs and its scales (a third each, four groups of 32), and nothing
    else. The latents are the 16-bit weights in that basis, the codes their rounding on those scales, every other
    tensor the 16-bit model's own; the report gives the share of codes that are the file's. Not for a ternary
    contract."""
    source = _source()
    signs = write_ternary_gguf(tmp_path / "model.gguf", source)
    _, rotated = _ternary_reference(source, signs)
    files, _ = ternary.load(tmp_path / "model.gguf", source.config, FOUR, teacher=source)
    model, report = ternary.load(tmp_path / "model.gguf", source.config, FOUR, teacher=source, weights="teacher")
    shares = []
    for name, site in w2.linears(model).items():
        third = w2.round_to_fp16(rotated[name][1].double() / 3).float().repeat_interleave(4, dim=1)
        assert torch.equal(site.w2_init_scale, third) and torch.equal(site.w2_signs, signs[site.width])
        teacher = w2.signed_fwht(source.get_submodule(name).weight.detach(), signs[site.width], BLOCK)
        assert torch.equal(site.weight.detach(), teacher)
        same = (site.codes() == w2.linears(files)[name].codes()).float().mean()
        assert report["sites"][name]["code_agreement"] == pytest.approx(float(same), abs=1e-6)
        shares.append(float(same))
    assert report["code_agreement"] == pytest.approx(sum(shares) / len(shares)) and 0.3 < min(shares) and max(shares) < 1.0
    for name, value in km.stored_state(source).items():  # everything that is not a two-bit linear: the source's, exactly
        if not any(name.startswith(site + ".") for site in w2.linears(model)):
            assert torch.equal(model.state_dict()[name], value), name
    assert math.isfinite(float(loop.token_logprobs(model, _batch(), precision=FOUR).sum()))
    with pytest.raises(ValueError, match="not for a ternary contract"):
        ternary.load(tmp_path / "model.gguf", source.config, TERNARY, teacher=source, weights="teacher")
    with pytest.raises(ValueError, match="not for a ternary contract"):
        ternary.load(tmp_path / "model.gguf", source.config, FOUR, teacher=source, weights="teacher", latents="teacher")


def test_a_cosine_over_a_large_table_is_accumulated_in_float64():
    """The first import of a real 9B file reported an embedding cosine of 1.89: fp32 sums over a billion elements.
    Here, on sixty-four million, fp32 already misses the fifth digit; the float64 accumulation does not, and a
    cosine is never above 1."""
    g = torch.Generator().manual_seed(0)
    a = torch.randn(1 << 26, generator=g)
    b = a + 0.5 * torch.randn(1 << 26, generator=g)
    got = ternary._cosine(a.reshape(1 << 13, 1 << 13), b.reshape(1 << 13, 1 << 13))
    assert got == pytest.approx(1 / math.sqrt(1.25), abs=3e-4) and got <= 1  # sampling error 1e-4 at this size
    exact = float(a.double() @ b.double()) / math.sqrt(float(a.double() @ a.double()) * float(b.double() @ b.double()))
    assert got == pytest.approx(exact, abs=1e-12)
    assert ternary._cosine(a[:8], a[:8]) == pytest.approx(1.0, abs=1e-12) and ternary._cosine(a[:8], torch.zeros(8)) == 0.0


def test_a_file_without_an_output_head_ties_it_to_the_embedding(tmp_path):
    for tied in (True, False):
        source = _source(tied=True)
        write_ternary_gguf(tmp_path / f"{tied}.gguf", source, with_head=False)
        model, _ = ternary.load(tmp_path / f"{tied}.gguf", _config(tied), TERNARY, teacher=source)
        assert torch.equal(model.lm_head.weight, model.model.embed_tokens.weight)


@pytest.mark.parametrize("damage,error,match", [
    ({"tile": False}, ValueError, "agrees in sign"),  # the value-head rows left in another order
    ({"low_first": False}, ValueError, "agrees in sign|block layouts"),  # the lanes of a byte read backwards
    ({"flip_signs": True}, ValueError, "agrees in sign"),  # folded with D and labelled −D: every weight comes back negated
    ({"bad_code": True}, ValueError, "block layouts"),
    ({"grouped": False}, ValueError, "ssm_out.weight is folded and its value heads are not marked as grouped"),
    ({"extra": {"blk.0.mystery.weight": ([4], ternary.F32, bytes(16))}}, KeyError, "no Hugging Face name"),
    ({"extra": {"blk.9.ffn_up.weight": ([4, 128], 7, bytes(64))}}, ValueError, "does not read"),
])
def test_a_file_that_is_not_laid_out_as_assumed_is_refused(tmp_path, damage, error, match):
    source = _source()
    write_ternary_gguf(tmp_path / "model.gguf", source, **damage)
    with pytest.raises(error, match=match):
        ternary.load(tmp_path / "model.gguf", source.config, TERNARY, teacher=source)


def test_three_value_heads_to_a_key_in_blocks_of_64_come_back_in_hugging_faces_order(tmp_path):
    """The shape of the 27B file: llama.cpp's Q2_0 (blocks of 64, a scale per 128 stored twice) and three value
    heads to each key head, so a third input width (384 here) and a three-way reorder. The model that comes back
    is the one stored. Negative control: with the value heads left tiled, the linear-attention matrices agree with
    the teacher at chance and the file is refused."""
    source = _source(linear_num_value_heads=6, linear_value_head_dim=64)
    signs = write_ternary_gguf(tmp_path / "model.gguf", source, kind=ternary.Q2_0)
    assert sorted(signs) == [128, 256, 384]
    reference, rotated = _ternary_reference(source, signs)
    model, report = ternary.load(tmp_path / "model.gguf", source.config, TERNARY, teacher=source)
    assert report["min_sign_agreement"] == 1.0
    for name, site in w2.linears(model).items():
        assert torch.equal(site.hard_weight().detach(), rotated[name][0])
    batch = _batch()
    with torch.no_grad():
        got = loop.token_logprobs(model, batch, precision=TERNARY)
    assert float((got - loop.token_logprobs(reference, batch)).abs().max()) < 1e-4
    original = ternary._tiled_to_grouped
    try:
        ternary._tiled_to_grouped = lambda n, keys, per_key, head: torch.arange(n)
        with pytest.raises(ValueError, match="agrees in sign"):
            ternary.load(tmp_path / "model.gguf", source.config, TERNARY, teacher=source)
    finally:
        ternary._tiled_to_grouped = original


def test_the_wrong_signs_the_wrong_teacher_and_the_wrong_contract_are_refused(tmp_path, monkeypatch):
    source = _source()
    write_ternary_gguf(tmp_path / "model.gguf", source)
    with pytest.raises(ValueError, match="agrees in sign"):  # another model's weights: agreement is chance
        ternary.load(tmp_path / "model.gguf", source.config, TERNARY, teacher=km.build(_config(), seed=9))
    for precision in ("fp32", "w2-h32-fp32", "t128-h4096s-fp32", "t128-h1024s-fp32", "w2-h1024s-fp32"):
        with pytest.raises(ValueError, match="not a shared-sign contract of that block width"):
            ternary.load(tmp_path / "model.gguf", source.config, precision, teacher=source)
    # One sign of the file's vector changed: every matrix of that width comes back in another basis.
    original = ternary.fold

    def one_sign_changed(meta):
        value = original(meta)
        value.signs[128][:64] *= -1
        return value

    monkeypatch.setattr(ternary, "fold", one_sign_changed)
    with pytest.raises(ValueError, match="agrees in sign"):
        ternary.load(tmp_path / "model.gguf", source.config, TERNARY, teacher=source)
    monkeypatch.setattr(ternary, "fold", original)
    (tmp_path / "short.gguf").write_bytes((tmp_path / "model.gguf").read_bytes()[:-64])
    with pytest.raises(ValueError, match="the file gives it"):
        ternary.File(tmp_path / "short.gguf")
    (tmp_path / "other.bin").write_bytes(b"GGML" + bytes(64))
    with pytest.raises(ValueError, match="not a GGUF file"):
        ternary.File(tmp_path / "other.bin")
    for name, expected in (("blk.3.attn_q.weight", "model.layers.3.self_attn.q_proj.weight"), ("blk.12.ssm_a", "model.layers.12.linear_attn.A_log"),
                           ("output.weight", "lm_head.weight")):
        assert ternary.hf_name(name) == expected

