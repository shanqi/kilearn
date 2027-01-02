"""T0: frozen-code grids (`kilearn.w2.vq`): the affine and codebook grids decode as stated, the rotation reads an
input as the two-bit transform does while its angles are zero, gradients reach exactly the trained parts, the site
map refuses what it does not select, and a mixture-of-experts model trains on held experts through its own forward.
Then: a held model saves and loads through its record (kilearn/checkpoint.py), one layer's memory is measured
(kilearn/cli/vq_memory.py), and held parameters sharded over the ranks of a mesh take the step one process takes
(kilearn/mesh.py; ranks are processes on the CPU, on gloo). Last: a site that names the precision its format keeps
the trained parts in decodes, in training, to the weights the written file will hold."""

import json
import os
from dataclasses import replace

import numpy as np
import pytest
import torch
from torch import nn

from kilearn import model as km
from kilearn import onboard, w2
from kilearn.cli import onboard as script
from kilearn.w2 import vq

pytestmark = pytest.mark.t0

ROT = vq.Rotation(32)
VEC = vq.Codebook(dim=2, bits=6, axis=0)
AFF = vq.Affine(bits=6, group=32)


def _w(*shape, seed=0):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


# --- the grids decode as stated ---------------------------------------------------------------------------------

def test_affine_decodes_to_scale_times_code_plus_min_and_fits_closely():
    w = _w(8, 64)
    q = vq.FrozenCodes.fit(w, vq.Site(AFF))
    g = q.codes.float().unflatten(-1, (-1, 32))
    expected = (g * q.affine_scales.unsqueeze(-1) + q.affine_mins.unsqueeze(-1)).flatten(-2)
    assert torch.equal(q(), expected)
    assert q.codes.max() <= 63 and q.codes.dtype == torch.uint8
    step = q.affine_scales.unsqueeze(-1).expand(8, 2, 32).flatten(-2)
    assert ((q() - w).abs() <= step / 2 + 1e-6).all()  # within half a step of the weight everywhere


@pytest.mark.parametrize("axis", [0, 1])
def test_codebook_vectors_round_trip_and_follow_the_axis(axis):
    grid = vq.Codebook(dim=2, bits=4, axis=axis)
    w = torch.arange(4 * 6, dtype=torch.float32).reshape(4, 6)
    v = vq._vectors(w, grid)
    assert torch.equal(vq._matrix(v, grid, 4, 6), w)
    if axis == 0:  # vector p at column i holds rows 2p and 2p+1
        assert v[0].tolist() == [w[0, 0].item(), w[1, 0].item()] and v[1].tolist() == [w[0, 1].item(), w[1, 1].item()]
    else:
        assert v[0].tolist() == [w[0, 0].item(), w[0, 1].item()]


def test_a_weight_made_of_codebook_entries_is_recovered_exactly():
    grid = vq.Codebook(dim=2, bits=3)
    book = _w(8, 2)
    idx = torch.randint(0, 8, (4 * 16 // 2,), generator=torch.Generator().manual_seed(1))
    rows = torch.tensor([1.0, 2.0, 0.5, 4.0])
    w = vq._matrix(book[idx], grid, 4, 16) * rows.unsqueeze(-1)
    q = vq.FrozenCodes.from_codes(vq.Site(grid), (4, 16), {"codes": idx, "codebook": book, "row_scales": rows})
    assert torch.equal(q(), w)


def test_stacked_experts_hold_one_codebook_and_row_scale_each():
    w = _w(3, 8, 32)
    q = vq.FrozenCodes.fit(w, vq.Site(VEC))
    assert q.codebook.shape == (3, 64, 2) and q.row_scales.shape == (3, 8) and q.codes.shape == (3, 4 * 32)
    for e in range(3):  # expert e decodes from its own table alone
        alone = vq.FrozenCodes.from_codes(vq.Site(VEC), (8, 32), {"codes": q.codes[e], "codebook": q.codebook[e],
                                                                   "row_scales": q.row_scales[e]})
        assert torch.equal(q()[e], alone())


@pytest.mark.parametrize("stacked", [False, True])
def test_a_table_per_block_of_rows_decodes_each_block_from_its_own_table(stacked):
    """Two projections quantized apart and stacked into one parameter (rows 0-7 and 8-15): each half reads its own
    table, exactly as if it were held alone."""
    grid = vq.Codebook(dim=2, bits=4, rows_per_table=8)
    shape = (3, 16, 32) if stacked else (16, 32)
    q = vq.FrozenCodes.fit(_w(*shape), vq.Site(grid))
    lead = shape[:-2]
    assert q.codebook.shape == (*lead, 2, 16, 2)
    one = vq.Codebook(dim=2, bits=4)
    for half in range(2):
        codes = q.codes.unflatten(-1, (2, -1))[..., half, :]
        alone = vq.FrozenCodes.from_codes(vq.Site(one), (*lead, 8, 32), {
            "codes": codes, "codebook": q.codebook[..., half, :, :],
            "row_scales": q.row_scales[..., 8 * half:8 * half + 8]})
        assert torch.equal(q()[..., 8 * half:8 * half + 8, :], alone())
    assert (q() - _w(*shape)).abs().mean() < 0.5  # and the fit is a fit
    with pytest.raises(ValueError, match="rows_per_table"):
        vq.Codebook(dim=2, rows_per_table=3)
    with pytest.raises(ValueError, match="whole number"):
        vq.FrozenCodes.fit(_w(12, 32), vq.Site(grid))


@pytest.mark.parametrize("stacked", [False, True])
@pytest.mark.parametrize("device", ["mps", "cuda"])
def test_a_table_per_block_of_rows_decodes_on_a_device_as_on_the_cpu(device, stacked):
    """A grid with a table per block of rows, moved to a device, decodes there: each vector's table is found beside
    the codes, not on the CPU. In fp32 and in a narrow dtype the decode is the CPU's to the bit, and the gradients of
    the table and the row scales are the CPU's to fp32 tolerance (a device may sum them in another order)."""
    if not (torch.backends.mps.is_available() if device == "mps" else torch.cuda.is_available()):
        pytest.skip(f"no {device} here")
    shape = (3, 16, 32) if stacked else (16, 32)
    site = vq.Site(vq.Codebook(dim=2, bits=4, rows_per_table=8))
    here = vq.FrozenCodes.fit(_w(*shape), site)
    there = vq.FrozenCodes.fit(_w(*shape), site).to(device)
    pull = _w(*shape, seed=1)
    for dtype in (torch.float32, torch.bfloat16):
        assert torch.equal(there(dtype).cpu(), here(dtype))
        (here(dtype).float() * pull).sum().backward()
        (there(dtype).float() * pull.to(device)).sum().backward()
        for name in ("codebook", "row_scales"):
            torch.testing.assert_close(getattr(there, name).grad.cpu(), getattr(here, name).grad)
            getattr(here, name).grad = getattr(there, name).grad = None


def test_from_codes_refuses_a_missing_extra_or_misshapen_tensor():
    q = vq.FrozenCodes.fit(_w(4, 32), vq.Site(VEC))
    state = q.state_dict()
    with pytest.raises(ValueError, match="exactly"):
        vq.FrozenCodes.from_codes(vq.Site(VEC), (4, 32), {k: v for k, v in state.items() if k != "row_scales"})
    with pytest.raises(ValueError, match="exactly"):
        vq.FrozenCodes.from_codes(vq.Site(VEC), (4, 32), {**state, "extra": torch.zeros(1)})
    with pytest.raises(ValueError, match="expected"):
        vq.FrozenCodes.from_codes(vq.Site(VEC), (4, 32), {**state, "row_scales": torch.ones(5)})


# --- the rotation -----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("block,width", [(32, 64), (128, 256), (128, 32)])
def test_with_zero_angles_the_rotation_reads_the_input_as_the_two_bit_transform(block, width):
    """y = W_dense·x must be W_stored·(signed Hadamard of x): the format's reading of a rotated input."""
    signs = w2.seeded_signs(width, 7)
    q = vq.FrozenCodes.fit(_w(6, width), vq.Site(VEC, vq.Rotation(block)), signs=signs)
    x = _w(5, width, seed=2)
    expected = w2.signed_fwht(x, signs, q.block) @ q.stored().T
    torch.testing.assert_close(x @ q().T, expected, rtol=1e-5, atol=1e-5)


def test_a_rotated_fit_comes_back_to_the_weight_on_a_fine_grid():
    w = _w(4, 64)
    q = vq.FrozenCodes.fit(w, vq.Site(vq.Affine(8, 32), ROT), signs=w2.seeded_signs(64, 3))
    assert (q() - w).abs().max() < 0.03
    nonrot = vq.FrozenCodes.fit(w, vq.Site(vq.Affine(8, 32)))
    assert not torch.allclose(q.stored(), nonrot.stored())  # the codes are in the rotated basis, not the layer's


def test_trained_angles_keep_the_dense_weight_a_rotation_of_the_stored_one():
    q = vq.FrozenCodes.fit(_w(2, 4, 64), vq.Site(VEC, ROT), signs=w2.seeded_signs(64, 1))
    with torch.no_grad():
        q.angles.uniform_(-0.5, 0.5)
    # orthogonal: each row keeps its norm, and the change is not nothing
    torch.testing.assert_close(q().norm(dim=-1), q.stored().norm(dim=-1), rtol=1e-5, atol=1e-5)
    with torch.no_grad():
        moved = q().clone()
        q.angles.zero_()
    assert not torch.allclose(moved, q())


def test_per_expert_angles_turn_each_expert_on_its_own():
    q = vq.FrozenCodes.fit(_w(3, 4, 32), vq.Site(VEC, vq.Rotation(32, per_expert=True)))
    assert q.angles.shape == (3, *w2.angle_shape(32))
    before = q().detach().clone()
    with torch.no_grad():
        q.angles[1].fill_(0.3)
    after = q().detach()
    assert torch.equal(after[0], before[0]) and torch.equal(after[2], before[2])
    assert not torch.allclose(after[1], before[1])


def test_a_fixed_rotation_holds_its_angles_as_a_buffer():
    q = vq.FrozenCodes.fit(_w(4, 32), vq.Site(VEC, vq.Rotation(32, trainable=False)))
    assert "angles" in dict(q.named_buffers()) and "angles" not in dict(q.named_parameters())


# --- gradients reach exactly the trained parts ------------------------------------------------------------------

@pytest.mark.parametrize("site", [vq.Site(AFF), vq.Site(VEC), vq.Site(VEC, ROT), vq.Site(AFF, ROT),
                                  vq.Site(VEC, vq.Rotation(32, per_expert=True)),
                                  vq.Site(vq.Codebook(dim=2, bits=6, rows_per_table=2), ROT)],
                         ids=["affine", "codebook", "codebook-rot", "affine-rot", "codebook-rot-per-expert",
                              "codebook-tables-rot"])
def test_the_decode_gradient_matches_finite_differences(site):
    shape = (2, 4, 32) if site.rotation and site.rotation.per_expert else (4, 32)
    q = vq.FrozenCodes.fit(_w(*shape), site, signs=w2.seeded_signs(32, 5)).double()
    if hasattr(q, "angles"):
        with torch.no_grad():
            q.angles.uniform_(-0.3, 0.3)
    x = _w(3, 32, seed=9).double()
    params = [p for _, p in sorted(q.named_parameters())]
    names = [n for n, _ in sorted(q.named_parameters())]

    def f(*ps):
        saved = [p.data for p in params]
        for p, v in zip(params, ps):
            p.data = v
        try:
            out = torch.func.functional_call(q, dict(zip(names, ps)), ())
        finally:
            for p, v in zip(params, saved):
                p.data = v
        return (x @ out.transpose(-1, -2)).sum(-1)

    assert torch.autograd.gradcheck(f, tuple(p.detach().clone().requires_grad_() for p in params))
    assert not any(b.requires_grad for b in q.buffers())  # codes and signs: never trained


# --- the site map and the model ---------------------------------------------------------------------------------

class _Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(32, 64, bias=False)
        self.b = nn.Linear(64, 32, bias=False)
        self.norm = nn.LayerNorm(32)

    def forward(self, x):
        return self.norm(self.b(torch.relu(self.a(x))))


SITES = vq.SiteMap({r"a\.weight": vq.Site(AFF), r"b\.weight": vq.Site(VEC, vq.Rotation(64))})


def test_the_site_map_refuses_an_unmatched_pattern_and_a_double_claim():
    with pytest.raises(ValueError, match="match no"):
        vq.SiteMap({r"c\.weight": vq.Site(AFF)}).select(_Tiny())
    with pytest.raises(ValueError, match="two patterns"):
        vq.SiteMap({r"a\.weight": vq.Site(AFF), r"a\..*": vq.Site(VEC)}).select(_Tiny())


def test_install_holds_the_selected_parameters_and_the_forward_reads_them():
    torch.manual_seed(0)
    model = _Tiny()
    held = vq.install(model, SITES, signs={"b.weight": w2.seeded_signs(64, 2)})
    assert held == ("a.weight", "b.weight")
    names = dict(model.named_parameters())
    assert "a.weight" not in names and "a.weight_q.affine_scales" in names and "b.weight_q.angles" in names
    assert "norm.weight" in names  # what the map leaves out stays a plain parameter
    vq.check(model, SITES)
    x = _w(5, 32, seed=3)
    y = model(x)
    plain = _Tiny()
    plain.load_state_dict({"a.weight": model.a.weight_q().detach(), "b.weight": model.b.weight_q().detach(),
                           **{k: v for k, v in model.state_dict().items() if k.startswith("norm.")}})
    torch.testing.assert_close(y, plain(x))


def test_between_forwards_the_layer_holds_no_decoded_copy():
    model = _Tiny()
    vq.install(model, SITES)
    assert model.a.weight.device.type == "meta" and model.a.weight.shape == (64, 32)
    seen = {}
    model.b.register_forward_hook(lambda m, a, o: seen.update(device=m.weight.device.type), prepend=True)
    model(_w(2, 32))
    assert seen["device"] == "cpu"  # during the forward: the decoded weight
    assert model.b.weight.device.type == "meta"  # after it: the placeholder again
    assert "a.weight" not in model.state_dict()


def test_check_refuses_a_model_held_otherwise():
    model = _Tiny()
    vq.install(model, vq.SiteMap({r"a\.weight": vq.Site(AFF)}))
    with pytest.raises(ValueError):
        vq.check(model, SITES)


def test_a_step_moves_only_the_kinds_it_is_given():
    torch.manual_seed(0)
    model = _Tiny()
    vq.install(model, SITES, signs={"b.weight": w2.seeded_signs(64, 2)})
    for p in model.parameters():
        p.requires_grad_(False)
    groups = vq.param_groups(model, {"codebook": 1e-2, "rotation": 1e-2})
    for g in groups:
        for p in g["params"]:
            p.requires_grad_(True)
    opt = torch.optim.AdamW(groups, weight_decay=0.0)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    model(_w(5, 32, seed=4)).pow(2).sum().backward()
    opt.step()
    after = model.state_dict()
    moved = sorted(k for k in before if not torch.equal(before[k], after[k]))
    assert moved == ["b.weight_q.angles", "b.weight_q.codebook"]
    assert vq.rotation_moved(model) > 0


def test_the_state_round_trips_through_from_codes_and_to_plain_gives_the_same_function():
    torch.manual_seed(0)
    model = _Tiny()
    vq.install(model, SITES, signs={"b.weight": w2.seeded_signs(64, 2)})
    with torch.no_grad():
        model.b.weight_q.angles.fill_(0.1)
    state = model.state_dict()
    codes = {name: {k[len(name) + 3:]: v for k, v in state.items() if k.startswith(name + "_q.")}
             for name in ("a.weight", "b.weight")}
    again = _Tiny()
    vq.install(again, SITES, codes=codes)
    again.load_state_dict({k: v for k, v in state.items() if k.startswith("norm.")}, strict=False)
    x = _w(5, 32, seed=6)
    torch.testing.assert_close(again(x), model(x))
    assert vq.to_plain(again) == ("a.weight", "b.weight")
    assert isinstance(again.a.weight, nn.Parameter) and not vq.frozen(again)
    torch.testing.assert_close(again(x), model(x))


def test_the_checkpoint_state_carries_the_held_form_and_strict_loads_into_a_model_held_alike():
    torch.manual_seed(0)
    model = _Tiny()
    vq.install(model, SITES, signs={"b.weight": w2.seeded_signs(64, 2)})
    with torch.no_grad():
        model.b.weight_q.angles.fill_(0.2)
    state = km.stored_state(model)
    assert {"a.weight_q.codes", "a.weight_q.affine_scales", "a.weight_q.affine_mins", "b.weight_q.codes",
            "b.weight_q.codebook", "b.weight_q.row_scales", "b.weight_q.signs", "b.weight_q.angles"} <= set(state)
    assert "a.weight" not in state and "b.weight" not in state
    torch.manual_seed(1)
    again = _Tiny()
    vq.install(again, SITES)  # the structure; the strict load then puts every held tensor in place
    km.load_state_strict(again, state)
    x = _w(5, 32, seed=6)
    torch.testing.assert_close(again(x), model(x))


def test_install_refuses_codes_for_a_parameter_the_map_does_not_select():
    with pytest.raises(ValueError, match="does not select"):
        vq.install(_Tiny(), SITES, codes={"norm.weight": {}})


def test_bits_per_weight_counts_codes_and_tables():
    model = _Tiny()
    vq.install(model, vq.SiteMap({r"b\.weight": vq.Site(VEC)}))
    # 32x64 weights: 1024 vectors x 6 bits + (64x2 codebook + 32 row scales) x 16 bits
    assert vq.grid_bits(model) == pytest.approx((1024 * 6 + 16 * (128 + 32)) / 2048)


# --- a mixture-of-experts model ---------------------------------------------------------------------------------

RELEASE = "qwen4-35b-a3b"
QWEN4_SITES = vq.SiteMap({
    r".*\.mlp\.experts\.gate_up_proj": vq.Site(VEC),
    # The fixture's experts are 32 wide, so their down projection is rotated as one block of 32.
    r".*\.mlp\.experts\.down_proj": vq.Site(VEC, vq.Rotation(128)),
    r".*\.(self_attn\.[qkvo]_proj|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|mlp\.shared_expert\.\w+_proj)\.weight":
        vq.Site(AFF),
})


def _qwen4(tmp_path):
    checkpoint = script.write_shrunk(RELEASE, tmp_path)
    _, _, config, _, _ = onboard.resolve(checkpoint)
    model = km.build(config)
    tensors, _ = onboard.transform(onboard.read_hf(checkpoint), onboard.DECLARATIONS["Qwen4ExpForCausalLM"],
                                   config.model_type)
    state = km.stored_state(model)
    km.load_state_strict(model, {n: t.to(state[n].dtype) for n, t in tensors.items()})
    return model


def test_a_moe_model_trains_on_held_experts_and_trunk_through_its_own_forward(tmp_path):
    model = _qwen4(tmp_path)
    selected = QWEN4_SITES.select(model)
    experts = [n for n in selected if ".experts." in n]
    assert experts and all(model.get_parameter(n).dim() == 3 for n in experts)
    router = {n: p.detach().clone() for n, p in model.named_parameters() if n.endswith(".mlp.gate.weight")}
    assert router
    signs = {n: w2.seeded_signs(model.get_parameter(n).shape[-1], 11) for n in selected if n.endswith("down_proj")}
    vq.install(model, QWEN4_SITES, signs=signs)
    vq.check(model, QWEN4_SITES)
    ids = torch.randint(0, model.config.vocab_size, (2, 12), generator=torch.Generator().manual_seed(0))

    # Step 0: the held model is the plain model whose weights are the decoded ones.
    with torch.no_grad():
        held = model(ids).logits
    for p in model.parameters():
        p.requires_grad_(False)
    groups = vq.param_groups(model, {"codebook": 1e-3, "row_scales": 1e-4, "affine_scales": 1e-4,
                                     "affine_mins": 1e-3, "rotation": 1e-3})
    assert {g["kind"] for g in groups} == set(vq.KINDS)
    for g in groups:
        for p in g["params"]:
            p.requires_grad_(True)
    opt = torch.optim.AdamW(groups, weight_decay=0.0)
    logits = model(ids).logits
    torch.testing.assert_close(logits.detach(), held)
    nn.functional.cross_entropy(logits[:, :-1].flatten(0, 1), ids[:, 1:].flatten()).backward()
    trained = {n for g in vq.trained_names(model).values() for n in g}
    with_grad = {n for n, p in model.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0}
    assert with_grad and with_grad <= trained
    assert any(n.endswith("down_proj_q.angles") for n in with_grad)
    opt.step()
    assert vq.rotation_moved(model) > 0
    assert all(torch.equal(router[n], model.get_parameter(n)) for n in router)  # the router stays as it is

    # The plain export is the same function as the held model after the step.
    with torch.no_grad():
        after = model(ids).logits
    plain = vq.to_plain(model)
    assert set(plain) == set(selected)
    with torch.no_grad():
        torch.testing.assert_close(model(ids).logits, after)
    assert json.dumps(QWEN4_SITES.describe())  # what a record carries


def test_the_qwen4_sites_are_eligible_and_a_map_that_holds_the_router_is_refused(tmp_path):
    model = _qwen4(tmp_path)
    mixers = vq.SiteMap({**QWEN4_SITES.sites, r".*input_mix_weight_(down|up)\.weight": vq.Site(vq.Affine(8, 16))})
    chosen = onboard.frozen_code_sites(model, mixers)
    assert any("input_mix_weight_up" in n for n in chosen) and any(".experts." in n for n in chosen)
    small = vq.SiteMap({r".*\.linear_attn\.in_proj_[ab]\.weight": vq.Site(vq.Affine(6, 32))})
    assert onboard.frozen_code_sites(model, small)
    inject = vq.SiteMap({r".*_hyper_connection\.block_inject_weight\.weight": vq.Site(vq.Affine(8, 16))})
    held = onboard.frozen_code_sites(model, inject)
    blocks = {n for n, _ in model.named_parameters() if n.endswith("_hyper_connection.block_inject_weight.weight")}
    assert blocks and set(held) == blocks  # every block's, attention's and the MLP's
    with pytest.raises(onboard.NotOnboarded, match="mlp.gate.weight"):
        onboard.frozen_code_sites(model, vq.SiteMap({r".*\.mlp\.gate\.weight": vq.Site(vq.Affine(8, 32))}))
    with pytest.raises(onboard.NotOnboarded, match="declares no parameters"):
        onboard.frozen_code_sites(nn.Linear(4, 4), mixers)


def test_stage_optimizer_trains_the_frozen_code_kinds_it_is_given_at_their_rates():
    from kilearn.w2 import distill

    model = _Tiny()
    vq.install(model, SITES, signs={"b.weight": w2.seeded_signs(64, 2)})
    _, opt = distill.stage_optimizer(model, False, 1e-2, 1e-3, lr_vq={"codebook": 1e-4, "rotation": 1e-3})
    assert {g["kind"]: g["lr"] for g in opt.param_groups} == {"vq_codebook": 1e-4, "vq_rotation": 1e-3}
    assert [n for n, p in model.named_parameters() if p.requires_grad] == ["b.weight_q.codebook", "b.weight_q.angles"]
    with pytest.raises(ValueError, match="unknown frozen-code kinds"):
        distill.stage_optimizer(model, False, 1e-2, 1e-3, lr_vq={"latents": 1e-3})


def test_a_stage_says_which_of_the_rates_it_is_given_train_and_refuses_to_train_nothing():
    """`what_trains`, a stage's start line: of the `--lr-vq` rates, those of the kinds the model has parts of, the kinds
    it has none of by name, and how many angles train, a frozen-code rotation's beside the two-bit ones'. They are what
    `stage_optimizer` trains. Without two-bit linears and without such a kind nothing would train, which is refused."""
    from kilearn.w2 import distill

    model = _Tiny()
    vq.install(model, SITES, signs={"b.weight": w2.seeded_signs(64, 2)})
    angles = model.b.weight_q.angles.numel()
    asked = {"codebook": 1e-4, "rotation": 1e-3, "affine_mins": 1e-2}
    assert distill.what_trains(model, lr_vq=asked) == {"lr_vq": asked, "lr_vq_absent": [], "angles_trained": angles}
    assert distill.what_trains(model, lr_vq={"codebook": 1e-4})["angles_trained"] == 0  # the rotation is held
    affine = _Tiny()
    vq.install(affine, vq.SiteMap({r"a\.weight": vq.Site(AFF), r"b\.weight": vq.Site(AFF, vq.Rotation(64, trainable=False))}))
    assert distill.what_trains(affine, lr_vq=asked) == {"lr_vq": {"affine_mins": 1e-2}, "lr_vq_absent": ["codebook", "rotation"],
                                                        "angles_trained": 0}
    _, optimizer = distill.stage_optimizer(affine, False, 1e-2, 1e-3, lr_vq=asked)
    assert [g["kind"] for g in optimizer.param_groups] == ["vq_affine_mins"]
    for rates in (None, {"codebook": 1e-4}):
        with pytest.raises(ValueError, match="nothing to train"):
            distill.what_trains(affine, lr_vq=rates)

    from kilearn.testing import tiny_config
    two_bit = km.build(tiny_config(), seed=0)
    onboard.install(two_bit, "w2-h32-fp32", seed=0)
    assert distill.what_trains(two_bit) == {"lr_vq": None, "lr_vq_absent": [], "angles_trained": 0}
    assert distill.what_trains(two_bit, lr_rotation=1e-3, lr_vq={"codebook": 1e-4}) == {
        "lr_vq": None, "lr_vq_absent": ["codebook"], "angles_trained": distill.angle_count(two_bit)}


def test_the_stages_rotation_reading_is_over_the_frozen_code_rotations_that_train_too():
    """`distill.rotation_moved`, the log's "how far the trained rotations are": a frozen-code rotation that trains is
    read with the two-bit ones, its largest angle and the root mean square; one that is held, by the run or by its
    site, is not, and with none training the reading is None. On a mesh the ranks' parts make the whole."""
    from kilearn import mesh as kmesh
    from kilearn.testing import patched
    from kilearn.w2 import distill

    model = _Tiny()
    vq.install(model, vq.SiteMap({r"a\.weight": vq.Site(AFF, vq.Rotation(32, trainable=False)),
                                  r"b\.weight": vq.Site(VEC, vq.Rotation(64))}))
    with torch.no_grad():
        model.a.weight_q.angles.fill_(0.9)  # its site holds it: never part of the reading
        model.b.weight_q.angles.uniform_(-0.01, 0.01, generator=torch.Generator().manual_seed(0))
        model.b.weight_q.angles[-1, 0] = -0.7
    distill.stage_optimizer(model, False, 1e-2, 1e-3, lr_vq={"codebook": 1e-4})
    assert distill.rotation_moved(model) == (None, None)
    distill.stage_optimizer(model, False, 1e-2, 1e-3, lr_vq={"codebook": 1e-4, "rotation": 1e-3})
    trained = model.b.weight_q.angles
    rms = float(trained.detach().double().square().mean().sqrt())
    assert distill.rotation_moved(model) == pytest.approx((0.7, rms)) and rms < 0.1
    cut = trained.shape[0] // 2
    rest = trained.detach()[cut:].double()
    other = (float(rest.square().sum()), rest.numel(), float(rest.abs().max()))
    with patched(kmesh, sharded=lambda t: t.shape == trained.shape, local=lambda t: t[:cut],
                 gather=lambda mine, mesh: [mine, other]):
        assert distill.rotation_moved(model, mesh=object()) == pytest.approx((0.7, rms))


def test_a_resumed_stage_reads_its_optimizer_back_by_kind_whatever_order_the_rates_are_named_in():
    """A checkpoint's optimizer is read back by position, and the rates may be named in another order when the run is
    started again: each kind keeps its own rate and moments, and the next step is the unbroken run's to the bit.
    Negative control: read back by position alone, an affine grid's scales and minimums (one shape) take each
    other's rate and nothing is refused. A checkpoint of other kinds than the run trains is refused."""
    from kilearn import mesh as kmesh
    from kilearn.w2 import distill

    rates = {"affine_scales": 1e-2, "affine_mins": 1e-4, "codebook": 1e-3, "rotation": 1e-3}
    backwards = dict(reversed(rates.items()))
    x = torch.randn(8, 32, generator=torch.Generator().manual_seed(1))

    def started(lr_vq, state=None):
        torch.manual_seed(0)
        model = _Tiny()
        vq.install(model, SITES, signs={"b.weight": w2.seeded_signs(64, 2)})
        if state is not None:
            model.load_state_dict(state)
        return model, distill.stage_optimizer(model, False, 1e-2, 1e-3, lr_vq=lr_vq)[1]

    def step(model, optimizer):
        optimizer.zero_grad()
        model(x).square().mean().backward()
        optimizer.step()

    def held(model, optimizer):
        names = {id(p): n for n, p in model.named_parameters()}
        return {names[id(p)]: (group["kind"], group["lr"], optimizer.state[p]["exp_avg"], optimizer.state[p]["exp_avg_sq"])
                for group in optimizer.param_groups for p in group["params"]}

    whole, optimizer = started(rates)
    for _ in range(2):
        step(whole, optimizer)
    taken, state = kmesh.optimizer_shards(optimizer), {n: t.clone() for n, t in whole.state_dict().items()}
    before = held(whole, optimizer)
    resumed, again = started(backwards, state)
    assert [g["kind"] for g in again.param_groups] == list(reversed([g["kind"] for g in optimizer.param_groups]))
    distill.load_stage_optimizer(again, taken, None)
    after = held(resumed, again)
    assert after.keys() == before.keys() and len(before) == 4
    for name, (kind, lr, *moments) in before.items():
        assert after[name][:2] == (kind, lr) and lr == rates[kind.removeprefix("vq_")]
        assert all(torch.equal(a, b) and float(a.abs().max()) > 0 for a, b in zip(moments, after[name][2:]))
    step(whole, optimizer)
    step(resumed, again)
    assert all(torch.equal(t, resumed.state_dict()[n]) for n, t in whole.state_dict().items())

    affine = {kind: rates[kind] for kind in ("affine_scales", "affine_mins")}
    for lr_vq, scales in ((affine, 1e-2), (dict(reversed(affine.items())), 1e-4)):  # by position: as named, swapped
        model, optimizer = started(affine)
        step(model, optimizer)
        other, by_position = started(lr_vq)
        kmesh.load_optimizer_shards(by_position, kmesh.optimizer_shards(optimizer), None)
        assert held(other, by_position)["a.weight_q.affine_scales"][1] == scales
    for lr_vq in ({**rates, "row_scales": 1e-3}, affine):
        with pytest.raises(ValueError, match="the checkpoint's optimizer holds the groups .*vq_codebook.* this run trains"):
            distill.load_stage_optimizer(started(lr_vq)[1], taken, None)


def test_the_parts_of_a_frozen_code_grid_are_not_protected_tensors():
    """A held parameter's trained parts are on a grid: the protected tensors (norms and the like, trained at
    `lr_protected`) leave them out, so a stage that trains both puts each part in its own kind's group alone."""
    from kilearn.w2 import distill

    model = _Tiny()
    vq.install(model, SITES, signs={"b.weight": w2.seeded_signs(64, 2)})
    held = {n for names in vq.trained_names(model).values() for n in names}
    assert held and not held & set(distill.protected_names(model))
    assert set(distill.protected_names(model)) == {"norm.weight", "norm.bias"}
    _, opt = distill.stage_optimizer(model, False, 1e-2, 1e-3, lr_protected=1e-5,
                                     lr_vq={kind: 1e-4 for kind in vq.KINDS})
    names = {id(p): n for n, p in model.named_parameters()}
    groups = {g["kind"]: sorted(names[id(p)] for p in g["params"]) for g in opt.param_groups}
    assert groups["protected"] == ["norm.bias", "norm.weight"]
    every = [n for g in groups.values() for n in g]
    assert len(every) == len(set(every)) and held <= set(every)


# --- save and load ----------------------------------------------------------------------------------------------

EVERY_SITE = vq.SiteMap({
    r"a\.weight": vq.Site(AFF),
    r"b\.weight": vq.Site(VEC, vq.Rotation(64)),
    r"c": vq.Site(vq.Codebook(dim=4, bits=9, axis=1), vq.Rotation(128, trainable=False, per_expert=True)),
    r"d\..*": vq.Site(vq.Codebook(dim=2, bits=6, rows_per_table=8), storage=vq.Storage("bfloat16")),
    r"e": vq.Site(VEC, ROT, vq.Storage("float16", flush_below=2 ** -14, scale_floor=2 ** -14)),
})


def test_a_site_map_round_trips_through_its_record_and_json_exactly():
    record = EVERY_SITE.to_record()
    assert record["schema"] == vq.RECORD_SCHEMA
    assert record["sites"][r"a\.weight"] == {"grid": {"kind": "affine", "bits": 6, "group": 32}, "rotation": None,
                                             "storage": None}
    assert record["sites"][r"c"] == {
        "grid": {"kind": "codebook", "dim": 4, "bits": 9, "axis": 1, "rows_per_table": None},
        "rotation": {"block": 128, "trainable": False, "per_expert": True}, "storage": None}
    assert record["sites"][r"e"]["storage"] == {"dtype": "float16", "flush_below": 2 ** -14, "scale_floor": 2 ** -14}
    assert record["sites"][r"d\..*"]["storage"] == {"dtype": "bfloat16", "flush_below": 0.0, "scale_floor": 0.0}
    for through in (record, json.loads(json.dumps(record)), json.loads(json.dumps(record, sort_keys=True))):
        again = vq.SiteMap.from_record(through)
        assert again == EVERY_SITE and again.sites == EVERY_SITE.sites and again.to_record() == record
    assert vq.SiteMap({r"a\.weight": vq.Site(vq.Affine(5, 32))}) != vq.SiteMap({r"a\.weight": vq.Site(AFF)})
    assert vq.SiteMap({r"a\.weight": vq.Site(AFF, storage=vq.Storage())}) != vq.SiteMap({r"a\.weight": vq.Site(AFF)})


def _edited(edit):
    record = json.loads(json.dumps(EVERY_SITE.to_record()))
    edit(record)
    return record


@pytest.mark.parametrize("edit,refusal", [
    (lambda r: r.update(schema="kiln.frozen_codes/1"), "schema"),  # the record before a site had a storage
    (lambda r: r.update(note="x"), "schema"),
    (lambda r: r.update(sites={}), "at least one site"),
    (lambda r: r["sites"]["c"].pop("rotation"), "grid, rotation, storage"),
    (lambda r: r["sites"]["c"].pop("storage"), "grid, rotation, storage"),
    (lambda r: r["sites"]["c"]["grid"].update(kind="lattice"), "grid kind 'lattice'"),
    # a later code's class with a field this code does not have, and an earlier one's without a field it has
    (lambda r: r["sites"]["c"]["grid"].update(shared=True), "this code's Codebook has exactly"),
    (lambda r: r["sites"]["c"]["grid"].pop("rows_per_table"), "this code's Codebook has exactly"),
    (lambda r: r["sites"][r"a\.weight"]["grid"].update(signed=False), "this code's Affine has exactly"),
    (lambda r: r["sites"]["c"]["rotation"].pop("per_expert"), "this code's Rotation has exactly"),
    (lambda r: r["sites"]["c"]["rotation"].update(trainable=1), "not of the class's types"),
    (lambda r: r["sites"]["c"]["grid"].update(bits="9"), "not of the class's types"),
    (lambda r: r["sites"]["c"]["grid"].update(bits=40), "1-16 bits"),  # the class's own refusal
    (lambda r: r["sites"]["e"]["storage"].pop("scale_floor"), "this code's Storage has exactly"),
    (lambda r: r["sites"]["e"]["storage"].update(flush_below=0), "not of the class's types"),
    (lambda r: r["sites"]["e"]["storage"].update(dtype="float8"), "a storage dtype is one of"),
], ids=["schema", "extra-key", "no-sites", "site-keys", "site-without-storage", "grid-kind", "grid-extra-field",
        "grid-missing-field", "affine-extra-field", "rotation-missing-field", "bool-as-int", "int-as-str", "value",
        "storage-missing-field", "float-as-int", "storage-value"])
def test_a_record_that_differs_from_the_codes_site_classes_is_refused(edit, refusal):
    with pytest.raises(ValueError, match=refusal):
        vq.SiteMap.from_record(_edited(edit))


def test_install_without_a_fit_is_the_structure_alone():
    torch.manual_seed(0)
    fitted = _Tiny()
    vq.install(fitted, SITES, signs={"b.weight": w2.seeded_signs(64, 2)})
    bare = _Tiny()
    with torch.no_grad():  # nothing reads the dense weight: one that is not a number changes nothing
        bare.a.weight.fill_(float("nan"))
    assert vq.install(bare, SITES, fit=False) == ("a.weight", "b.weight")
    vq.check(bare, SITES)
    want, got = fitted.state_dict(), bare.state_dict()
    assert {n: (t.shape, t.dtype) for n, t in got.items()} == {n: (t.shape, t.dtype) for n, t in want.items()}
    assert not got["a.weight_q.codes"].any() and not got["b.weight_q.codes"].any()  # no k-means, no min/max
    assert vq.trained_names(bare) == vq.trained_names(fitted)
    km.load_state_strict(bare, km.stored_state(fitted))
    x = _w(5, 32, seed=6)
    assert torch.equal(bare(x), fitted(x))
    with pytest.raises(ValueError, match="takes neither"):
        vq.install(_Tiny(), SITES, fit=False, signs={"b.weight": w2.seeded_signs(64, 2)})
    with pytest.raises(ValueError, match="takes neither"):
        vq.install(_Tiny(), SITES, fit=False, codes={"a.weight": {}})


def _held_qwen4(tmp_path):
    """The shrunk release held on QWEN4_SITES with seeded signs, after one step on every kind: the trained parts and
    the angles are no longer what a fit gives."""
    model = _qwen4(tmp_path)
    signs = {n: w2.seeded_signs(model.get_parameter(n).shape[-1], 11)
             for n in QWEN4_SITES.select(model) if n.endswith("down_proj")}
    vq.install(model, QWEN4_SITES, signs=signs)
    for p in model.parameters():
        p.requires_grad_(False)
    groups = vq.param_groups(model, {k: 1e-2 for k in vq.KINDS})
    for g in groups:
        for p in g["params"]:
            p.requires_grad_(True)
    ids = torch.randint(0, model.config.vocab_size, (2, 12), generator=torch.Generator().manual_seed(0))
    logits = model(ids).logits
    nn.functional.cross_entropy(logits[:, :-1].flatten(0, 1), ids[:, 1:].flatten()).backward()
    torch.optim.AdamW(groups, weight_decay=0.0).step()
    model.zero_grad(set_to_none=True)
    assert vq.rotation_moved(model) > 0
    return model, ids


@pytest.mark.parametrize("how", [{}, {"device": "cpu"}, {"stored_dtypes": True}],
                         ids=["copied", "placed", "stored-dtypes"])
def test_a_held_moe_model_saves_and_loads_to_the_same_logits_to_the_bit(tmp_path, how):
    from kilearn import checkpoint as ck

    model, ids = _held_qwen4(tmp_path)
    with torch.no_grad():
        before = model(ids).logits
    written = ck.save(model, tmp_path / "held", precision="fp32", frozen_codes=QWEN4_SITES.to_record())
    assert ck.FROZEN_CODES_FILE in written["files"]
    assert json.loads((tmp_path / "held" / ck.FROZEN_CODES_FILE).read_text(encoding="utf-8")) == QWEN4_SITES.to_record()
    loaded, manifest = ck.load(tmp_path / "held", **how)
    assert manifest["digest"] == written["digest"]
    vq.check(loaded, QWEN4_SITES)
    assert ck.read_frozen_codes(tmp_path / "held", manifest) == QWEN4_SITES
    held, back = km.stored_state(model), km.stored_state(loaded)
    assert held.keys() == back.keys() and all(torch.equal(held[n], back[n]) for n in held)
    assert {n: q.site for n, q in vq.frozen(loaded).items()} == {n: q.site for n, q in vq.frozen(model).items()}
    assert vq.trained_names(loaded) == vq.trained_names(model)
    with torch.no_grad():
        assert torch.equal(loaded(ids).logits, before)
    ck.verify(tmp_path / "held", mode="full")


def _rewrite_record(artifact, edit):
    """The artifact's record edited and its manifest signed again: what code with other site classes would have
    written, with every hash in order."""
    from kilearn import checkpoint as ck
    from kilearn import manifest as mf

    record = json.loads((artifact / ck.FROZEN_CODES_FILE).read_text(encoding="utf-8"))
    edit(record)
    (artifact / ck.FROZEN_CODES_FILE).write_text(json.dumps(record), encoding="utf-8")
    manifest = json.loads((artifact / mf.MANIFEST_FILE).read_text(encoding="utf-8"))
    manifest["files"][ck.FROZEN_CODES_FILE] = mf.file_entry(artifact / ck.FROZEN_CODES_FILE)
    manifest["digest"] = mf.digest(manifest)
    (artifact / mf.MANIFEST_FILE).write_text(json.dumps(manifest), encoding="utf-8")


def test_a_load_whose_stored_record_differs_from_the_codes_site_classes_is_refused(tmp_path):
    from kilearn import checkpoint as ck

    model, _ = _held_qwen4(tmp_path)
    artifact = tmp_path / "held"
    ck.save(model, artifact, precision="fp32", frozen_codes=QWEN4_SITES.to_record())
    experts = r".*\.mlp\.experts\.down_proj"
    pristine = (artifact / ck.FROZEN_CODES_FILE).read_bytes(), (artifact / "kiln_manifest.json").read_bytes()

    def restored():
        (artifact / ck.FROZEN_CODES_FILE).write_bytes(pristine[0])
        (artifact / "kiln_manifest.json").write_bytes(pristine[1])

    # A site class written with a field this code's class does not have, and one without a field it has.
    _rewrite_record(artifact, lambda r: r["sites"][experts]["grid"].update(shared_table=False))
    with pytest.raises(ValueError, match="this code's Codebook has exactly"):
        ck.load(artifact)
    restored()
    _rewrite_record(artifact, lambda r: r["sites"][experts]["rotation"].pop("per_expert"))
    with pytest.raises(ValueError, match="this code's Rotation has exactly"):
        ck.load(artifact)
    restored()
    _rewrite_record(artifact, lambda r: r.update(schema="kiln.frozen_codes/0"))
    with pytest.raises(ValueError, match="schema"):
        ck.load(artifact)
    restored()
    # A record this code reads, of another format than the tensors': the strict load refuses the shapes.
    _rewrite_record(artifact, lambda r: r["sites"][experts]["grid"].update(bits=5))
    with pytest.raises(km.StrictLoadError, match="shape: .*down_proj_q.codebook"):
        ck.load(artifact)
    restored()
    # A record that holds a parameter the tensors do not: refused by name. One that holds nothing of this model too.
    _rewrite_record(artifact, lambda r: r["sites"].update({r".*\.mlp\.gate\.weight": r["sites"][experts]}))
    with pytest.raises(km.StrictLoadError, match="unexpected: .*mlp.gate.weight"):
        ck.load(artifact)
    restored()
    _rewrite_record(artifact, lambda r: r.update(sites={r"nothing\.here": r["sites"][experts]}))
    with pytest.raises(ValueError, match="match no"):
        ck.load(artifact)
    restored()
    # The record's bytes changed under an unchanged manifest: refused before it is read.
    (artifact / ck.FROZEN_CODES_FILE).write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="content mismatch"):
        ck.load(artifact)
    restored()
    ck.load(artifact)  # and as it was written, it loads


def test_save_refuses_a_held_model_without_its_record_and_a_record_that_is_not_the_models(tmp_path, model):
    from kilearn import checkpoint as ck

    held, _ = _held_qwen4(tmp_path)
    with pytest.raises(ValueError, match="frozen_codes="):
        ck.save(held, tmp_path / "bare", precision="fp32")
    fewer = vq.SiteMap({p: s for p, s in QWEN4_SITES.sites.items() if "experts" in p})
    with pytest.raises(ValueError, match="not the site map's"):
        ck.save(held, tmp_path / "fewer", precision="fp32", frozen_codes=fewer.to_record())
    other = vq.SiteMap({**QWEN4_SITES.sites, r".*\.mlp\.experts\.gate_up_proj": vq.Site(vq.Codebook(2, 5))})
    with pytest.raises(ValueError, match="not the site map's"):
        ck.save(held, tmp_path / "other", precision="fp32", frozen_codes=other.to_record())
    with pytest.raises(ValueError, match="holds none"):  # the tiny plain model
        ck.save(model, tmp_path / "plain", precision="fp32", frozen_codes=QWEN4_SITES.to_record())
    assert not any((tmp_path / name).exists() for name in ("bare", "fewer", "other", "plain"))


def test_a_checkpoint_without_the_record_saves_and_loads_as_before(tmp_path, model):
    from kilearn import checkpoint as ck

    written = ck.save(model, tmp_path / "plain", precision="fp32")
    assert sorted(written["files"]) == ["config.json"] and not (tmp_path / "plain" / ck.FROZEN_CODES_FILE).exists()
    assert ck.read_frozen_codes(tmp_path / "plain", written) is None
    loaded, manifest = ck.load(tmp_path / "plain")
    assert manifest["digest"] == written["digest"] and not vq.frozen(loaded)
    state, back = km.stored_state(model), km.stored_state(loaded)
    assert state.keys() == back.keys() and all(torch.equal(state[n], back[n]) for n in state)


# --- memory -----------------------------------------------------------------------------------------------------

def test_traced_counts_the_allocators_peak_and_what_a_span_leaves():
    from torch.profiler import record_function

    from kilearn.cli import vq_memory

    kept = []

    def run():
        with record_function("first"):
            a = torch.zeros(1000, 1000)  # 4 MB held
            b = a + 1  # 8 MB held
            del a
            kept.append(b)  # the span ends holding 4 MB
        with record_function("second"):
            c = torch.zeros(3000, 1000)  # 16 MB held: the call's peak
            del c

    spans = vq_memory.traced(run, ("first", "second"))
    mb, slack = 4_000_000, 4096  # the tensors, and room for the few bytes of scalars torch makes beside them
    assert 2 * mb <= spans["first"]["peak_bytes"] < 2 * mb + slack
    assert mb <= spans["first"]["kept_bytes"] < mb + slack
    assert 4 * mb <= spans["second"]["peak_bytes"] < 4 * mb + slack
    assert 4 * mb <= spans["all"]["peak_bytes"] < 4 * mb + slack and mb <= spans["all"]["kept_bytes"] < mb + slack
    with pytest.raises(ValueError, match="no span"):
        vq_memory.traced(lambda: None, ("absent",))


def test_the_memory_report_of_a_moe_layer_adds_up_and_scales_with_the_experts():
    """The command's report on the shrunk release's layer: its parts are consistent, the decode keeps at least the
    dense fp32 weight, and the bytes grow by the same amount for every expert added: what lets a layer of fewer
    experts stand for the release's count where that does not fit in memory."""
    from kilearn.cli import vq_memory

    reports = {e: vq_memory.measure(RELEASE, experts=e, shrunk=True, tokens=12) for e in (8, 16, 32)}
    r = reports[8]
    assert r["class"] == "Qwen4ExpTextSparseMoeBlock" and r["layer"] == "model.layers.0.mlp"
    assert r["sizes"] == {"num_experts": 8, "release_num_experts": 256, "hidden_size": 64,
                          "moe_intermediate_size": 32, "experts_per_token": 2, "tokens": 12}
    assert r["sites"] == vq_memory.DEFAULT_SITES.describe()
    held = 8 * (64 * 64 + 64 * 32)  # gate_up_proj [8, 64, 64] and down_proj [8, 64, 32]
    assert r["dense"]["held_weights"] == held and r["dense"]["weights"] > held
    assert r["dense"]["bf16_bytes"] == 2 * r["dense"]["weights"]
    assert r["standing"]["codes_bytes"] == held // 2  # one byte an index, a vector of two weights
    assert set(r["decode"]) == {"model.layers.0.mlp.experts.gate_up_proj", "model.layers.0.mlp.experts.down_proj"}
    for d in r["decode"].values():
        assert d["peak_bytes"] >= d["kept_bytes"] >= d["dense_fp32_bytes"]
    step = r["step"]
    decodes_keep = sum(d["kept_bytes"] for d in r["decode"].values())
    assert step["forward_peak_bytes"] >= step["forward_kept_bytes"] >= decodes_keep
    assert step["peak_bytes"] == max(step["forward_peak_bytes"], step["backward_peak_bytes"])
    assert r["total_peak_bytes"] == r["standing"]["bytes"] + step["peak_bytes"]
    assert r["peak_over_dense_bf16"] == pytest.approx(r["total_peak_bytes"] / r["dense"]["bf16_bytes"])
    assert 0 < step["kept_bytes"] < r["standing"]["bytes"]  # after the step: the gradients of the trained parts

    def numbers(report):
        return [report["standing"]["bytes"], report["step"]["peak_bytes"], report["step"]["forward_kept_bytes"],
                *(d[k] for _, d in sorted(report["decode"].items()) for k in ("peak_bytes", "kept_bytes"))]

    a, b, c = (numbers(reports[e]) for e in (8, 16, 32))
    assert [y - x for x, y in zip(a, b)] == [(z - y) // 2 for y, z in zip(b, c)]  # the same bytes for every expert
    assert all(y > x for x, y in zip(a, b))


def test_the_memory_report_takes_a_site_map_written_for_the_whole_model(tmp_path):
    from kilearn.cli import vq_memory

    record = tmp_path / "sites.json"
    record.write_text(json.dumps(QWEN4_SITES.to_record()), encoding="utf-8")  # trunk patterns too: not in the layer
    sites = vq.SiteMap.from_record(json.loads(record.read_text(encoding="utf-8")))
    r = vq_memory.measure(RELEASE, sites=sites, shrunk=True, tokens=12)
    assert r["sites"] == {p: s.name for p, s in QWEN4_SITES.sites.items() if "experts" in p or "shared_expert" in p}
    assert r["dense"]["held_weights"] == 8 * (64 * 64 + 64 * 32) + 3 * 64 * 32  # the shared expert is held as well
    with pytest.raises(ValueError, match="no pattern"):
        vq_memory.measure(RELEASE, sites=vq.SiteMap({r".*\.self_attn\.q_proj\.weight": vq.Site(AFF)}), shrunk=True)


def _same_but_rounding(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Equal up to float32 rounding: a forward that recomputes in the backward pass sums in another order on some
    CPUs (bit for bit on one, 1-2 ulps apart on another); a wrong decode is far outside this."""
    return a.shape == b.shape and torch.allclose(a, b, rtol=1e-5, atol=1e-5 * float(b.abs().max()))


def test_a_recomputed_layer_decodes_again_in_the_backward_and_gives_the_same_gradients(tmp_path):
    """`model.recompute_layers` and held experts together, as they are: a layer that recomputes keeps almost nothing
    of its decode through the forward and decodes once more in the backward pass, one layer at a time. The
    gradients are the kept forward's up to float32 rounding; what the forward keeps for the backward is a fraction
    of it."""
    from torch.profiler import record_function

    from kilearn.cli import vq_memory

    experts = vq.SiteMap({p: s for p, s in QWEN4_SITES.sites.items() if "experts" in p})
    ids = torch.randint(0, 256, (2, 12), generator=torch.Generator().manual_seed(0))
    seen = {}
    for mode in ("kept", "recomputed"):
        (tmp_path / mode).mkdir()
        model = _qwen4(tmp_path / mode)
        vq.install(model, experts)
        model.requires_grad_(False)
        for names in vq.trained_names(model).values():
            for n in names:
                model.get_parameter(n).requires_grad_(True)
        model.train()
        if mode == "recomputed":
            assert km.recompute_layers(model) == model.config.num_hidden_layers

        def step():
            with record_function("forward"):
                logits = model(ids).logits
                loss = nn.functional.cross_entropy(logits[:, :-1].flatten(0, 1), ids[:, 1:].flatten())
            with record_function("backward"):
                loss.backward()

        spans = vq_memory.traced(step, ("forward", "backward"))
        seen[mode] = spans, {n: p.grad for n, p in model.named_parameters() if p.grad is not None}
    (kept, grads), (again, same) = seen["kept"], seen["recomputed"]
    assert grads.keys() == same.keys() and grads and all(_same_but_rounding(same[n], grads[n]) for n in grads)
    assert again["forward"]["kept_bytes"] < kept["forward"]["kept_bytes"] / 4
    assert again["all"]["peak_bytes"] < kept["all"]["peak_bytes"]


# --- sharding ---------------------------------------------------------------------------------------------------

# One run of two steps on the shrunk release with held experts and trunk: alone (no launcher's environment), or as a
# rank of a mesh. Every rank builds the same model and installs the same start, then shards it; the 8 rows of a
# step are shared by the ranks, and a process alone takes them in two passes of 4.
_HELD_STEPS = r"""
import json, os, sys
from pathlib import Path
import torch
from safetensors.torch import save_file
from kilearn import loop, mesh as kmesh, model as km, onboard, params as kp, signals as ks, teacher as kt, w2
from kilearn.w2 import distill, vq

checkpoint, out, record = Path(sys.argv[1]), Path(sys.argv[2]), json.loads(sys.argv[3])
moving = json.loads(sys.argv[4]) if len(sys.argv) > 4 else None  # a round of re-assignment after the steps
mesh = kmesh.join("cpu") if os.environ.get("RANK") else None
world, rank = (kmesh.world(mesh), kmesh.rank(mesh)) if mesh is not None else (1, 0)
_, _, config, _, _ = onboard.resolve(checkpoint)
model = km.build(config)
declared = onboard.DECLARATIONS[km.architecture(model)]
tensors, _ = onboard.transform(onboard.read_hf(checkpoint), declared, config.model_type)
state = km.stored_state(model)
km.load_state_strict(model, {n: t.to(state[n].dtype) for n, t in tensors.items()})
sites = vq.SiteMap.from_record(record)
signs = {n: w2.seeded_signs(model.get_parameter(n).shape[-1], 11) for n, s in sites.select(model).items() if s.rotation}
vq.install(model, sites, signs=signs)
names = list(km.stored_state(model))
facts = {"rank": rank, "world": world}
if mesh is not None:
    kmesh.shard(model, model.model.layers, mesh)
    vq.check(model, sites)
trained = [n for kind in vq.trained_names(model).values() for n in kind]
_, optimizer = distill.stage_optimizer(model, False, 1e-2, 1e-3, lr_vq={kind: 1e-2 for kind in vq.KINDS})
run = loop.start(model, kp.Subset(tuple(trained)), "fp32", optimizer)
rows = torch.randint(0, config.vocab_size, (8, 13), generator=torch.Generator().manual_seed(3))
mine = kmesh.share(torch.arange(8), mesh) if mesh is not None else torch.arange(8)
batches = [kt.rows_batch(rows[part]) for part in mine.chunk(2 // world)]
signals = [ks.CrossEntropy()]
losses = []
def step():
    if mesh is not None:
        metrics = kmesh.step(model, run, batches, signals, optimizer, mesh)
    else:
        metrics = loop.step(model, run, batches, signals, optimizer)
    losses.append(metrics.loss["ce"])
    return metrics
if moving is not None:
    held_out = torch.randint(0, config.vocab_size, (4, 13), generator=torch.Generator().manual_seed(4))
    def measure():  # the same rows on every rank, so the same number
        logits = model(held_out).logits
        if mesh is not None:
            kmesh.reshard(model)
        # In float64: the round moves this mean by about 5e-7, under one float32 step at 5.5, and in float32 the
        # order a CPU's kernel sums the tokens in decides whether before and after round to the same number.
        logits = logits[:, :-1].flatten(0, 1).double()
        return float(torch.nn.functional.cross_entropy(logits, held_out[:, 1:].flatten()))
    experts = sorted(n for n in vq.frozen(model) if ".experts." in n)
    layers = sorted({n.split(".")[2] for n in experts})
    groups = [[n for n in experts if n.split(".")[2] in part] for part in (layers[::2], layers[1::2])]
    rounds = vq.Reassignment(model, groups, measure=measure, mesh=mesh, **moving)
    rounds.collect()
for _ in range(2):
    metrics = step()
if moving is not None:
    before = {n: q.codes.clone() for n, q in vq.frozen(model).items()}
    first = rounds.round()
    changed = {n: int((q.codes != before[n]).sum()) for n, q in vq.frozen(model).items()}
    rounds.collect()
    metrics = step()  # training goes on from the new codes, and the other group collects
    facts.update(rounds=[first, rounds.round()], groups=groups, changed={n: c for n, c in changed.items() if c})
facts.update(losses=losses, grad_norm=metrics.grad_norm, moved=vq.rotation_moved(model, mesh), bits=vq.grid_bits(model))
if mesh is not None:
    held = vq.frozen(model)
    q = held[next(n for n in held if n.endswith("experts.down_proj"))]
    part = lambda t: [list(t.shape), list(kmesh.local(t).shape), [kmesh.rows(t, mesh).start, kmesh.rows(t, mesh).stop]]
    facts.update(trained=len(trained), sharded=sum(kmesh.sharded(model.get_parameter(n)) for n in trained),
                 codebook=part(q.codebook), angles=part(q.angles),
                 buffers=[[kmesh.sharded(b), list(b.shape)] for b in (q.codes, q.signs)])
    with torch.no_grad():  # a forward no backward follows: the root's group stays whole, a block's is given back
        model(rows[:1])
    whole = [n for n, p in model.named_parameters() if not kmesh.sharded(p)]
    facts.update(whole_in_blocks=sum(n.startswith("model.layers.") for n in whole), whole_at_root=len(whole))
    kmesh.reshard(model)
    for what, call in (("moved_alone", lambda: vq.rotation_moved(model)), ("plain", lambda: vq.to_plain(model)),
                       ("kept", lambda: vq.keep_decoded(model))):
        try:
            call()
            facts[what] = "ran"
        except ValueError as refusal:
            facts[what] = str(refusal)
    full = kmesh.full_state(model, names, mesh)
else:
    full = {n: t.detach().clone() for n, t in km.stored_state(model).items()}
if full is not None:
    save_file(full, str(out))
print(json.dumps(facts))
if mesh is not None:
    kmesh.leave()
"""


def test_held_parameters_sharded_over_two_ranks_take_the_step_one_rank_takes(tmp_path):
    """The shrunk release with held experts and trunk, two steps on every frozen-code kind with the stage's
    optimizer: alone in one process, as one rank on gloo, and as two ranks. The same losses and the same step.
    Tolerance: 1e-5 relative on a loss and 5e-4 on a stored tensor, the lines kilearn's sharded stages are held to;
    on the CPU this was written on the three runs agree to the bit, and what never trains (codes, signs, every
    plain tensor) must on every CPU. Of each trained tensor a rank holds its rows, cut by expert for a stacked
    parameter's tables; the codes and signs are whole on every rank; a held parameter is in its block's group."""
    import subprocess
    import sys

    from safetensors.torch import load_file

    from kilearn import mesh as kmesh
    from kilearn import testing

    (tmp_path / "release").mkdir()
    checkpoint = script.write_shrunk(RELEASE, tmp_path / "release")
    command = lambda name: [sys.executable, "-c", _HELD_STEPS, str(checkpoint), str(tmp_path / f"{name}.safetensors"),
                            json.dumps(QWEN4_SITES.to_record())]
    said, states = {}, {}
    env = {k: v for k, v in os.environ.items() if k not in kmesh.LAUNCH}
    alone = subprocess.run(command("alone"), env=env, capture_output=True, text=True, timeout=600)
    assert alone.returncode == 0, alone.stderr[-3000:]
    said["alone"] = [json.loads(alone.stdout.strip().splitlines()[-1])]
    for name, ranks in (("one", 1), ("two", 2)):
        results = testing.ranks(command(name), ranks)
        assert [code for code, _, _ in results] == [0] * ranks, results
        said[name] = [json.loads(out.strip().splitlines()[-1]) for _, out, _ in results]
    states = {name: load_file(str(tmp_path / f"{name}.safetensors")) for name in said}

    reference = said["alone"][0]
    assert reference["losses"][1] < reference["losses"][0] and reference["moved"] > 0  # it trained, rotation too
    for name in ("one", "two"):
        for facts in said[name]:  # every rank reports the step's numbers, not its own part's
            assert facts["losses"] == pytest.approx(reference["losses"], rel=1e-5)
            assert facts["grad_norm"] == pytest.approx(reference["grad_norm"], rel=1e-5)
            assert facts["moved"] == pytest.approx(reference["moved"], rel=1e-5) and facts["bits"] == reference["bits"]
            assert facts["sharded"] == facts["trained"] > 0
            assert facts["buffers"] == [[False, [8, 1024]], [False, [32]]]  # codes and signs: whole on every rank
            assert facts["whole_in_blocks"] == 0 and facts["whole_at_root"] > 0
            assert "give rotation_moved the run's mesh" in facts["moved_alone"]
            assert "the model is sharded" in facts["plain"] and "the model is sharded" in facts["kept"]
    # Two ranks: the tables of the 8 experts are cut by expert, 4 and 4; the five rows of angles 3 and 2.
    first, second = sorted(said["two"], key=lambda facts: facts["rank"])
    assert first["codebook"] == [[8, 64, 2], [4, 64, 2], [0, 4]]
    assert second["codebook"] == [[8, 64, 2], [4, 64, 2], [4, 8]]
    assert first["angles"] == [[5, 16], [3, 16], [0, 3]] and second["angles"] == [[5, 16], [2, 16], [3, 5]]
    assert said["one"][0]["codebook"] == [[8, 64, 2], [8, 64, 2], [0, 8]]

    start = _qwen4(tmp_path)  # what every run started from, before anything was held
    trained = {n for n in states["alone"] if n.rpartition(".")[2] in ("codebook", "row_scales", "affine_scales",
                                                                     "affine_mins", "angles")}
    assert trained and all("_q." in n for n in trained)
    worst = 0.0
    for name in ("one", "two"):
        assert states[name].keys() == states["alone"].keys()
        for n, t in states["alone"].items():
            if n in trained:
                worst = max(worst, float((states[name][n].double() - t.double()).abs().max()))
            else:
                assert torch.equal(states[name][n], t), n
    print("largest difference of a trained tensor, sharded against one process:", worst)
    assert worst <= 5e-4
    plain = km.stored_state(start)
    assert all(torch.equal(states["two"][n], plain[n]) for n in plain if n in states["two"])  # nothing else moved
    # The gathered state of the sharded run is a held model's state: it strict-loads into the structure alone, and
    # that model is saved and loaded as any held model is.
    from kilearn import checkpoint as ck

    vq.install(start, QWEN4_SITES, fit=False)
    km.load_state_strict(start, states["two"])
    vq.check(start, QWEN4_SITES)
    ids = torch.randint(0, 256, (2, 12), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        logits = start(ids).logits
    assert torch.isfinite(logits).all()
    ck.save(start, tmp_path / "gathered", precision="fp32", frozen_codes=QWEN4_SITES.to_record())
    with torch.no_grad():
        assert torch.equal(ck.load(tmp_path / "gathered")[0](ids).logits, logits)


def test_the_largest_angle_of_a_sharded_model_is_reduced_over_every_rank():
    """A rank holds the first rows of every set of angles, and the largest angle sits in the other rank's rows:
    with the mesh the reading is the whole model's, as one process reads it. Without the mesh a sharded model is
    refused, since this rank's own largest is not the model's. A set of angles that is whole on the rank (a fixed
    rotation's is a buffer) is read as it is."""
    from kilearn import mesh as kmesh
    from kilearn.testing import patched

    torch.manual_seed(0)
    model = _Tiny()
    vq.install(model, vq.SiteMap({r"a\.weight": vq.Site(AFF, vq.Rotation(32, trainable=False)),
                                  r"b\.weight": vq.Site(VEC, vq.Rotation(64))}))
    with torch.no_grad():
        model.b.weight_q.angles.uniform_(-0.01, 0.01)
        model.b.weight_q.angles[-1, 0] = 0.7  # the last rows are the other rank's
    whole = vq.rotation_moved(model)
    assert whole == pytest.approx(0.7)
    trained = model.b.weight_q.angles
    cut = trained.shape[0] // 2
    other = float(trained[cut:].abs().max())
    with patched(kmesh, sharded=lambda t: t.shape == trained.shape,  # the trained angles, and nothing else
                 local=lambda t: t[:cut], gather=lambda mine, mesh: [mine, other]):
        assert vq.rotation_moved(model, mesh=object()) == pytest.approx(whole)
        assert float(trained[:cut].abs().max()) < 0.02  # this rank's own part would have said so
        with pytest.raises(ValueError, match="give rotation_moved the run's mesh"):
            vq.rotation_moved(model)
        with pytest.raises(ValueError, match="the model is sharded"):
            vq.to_plain(model)
        with pytest.raises(ValueError, match="the model is sharded"), vq.hold_decoded(model):
            raise AssertionError("refused, so its block does not run")
        assert all(vq._KEPT not in owner.__dict__ for owner in model.modules())
        with torch.no_grad():  # a fixed rotation's angles are whole on the rank: counted as they are
            model.a.weight_q.angles[0, 0] = 0.9
        assert vq.rotation_moved(model, mesh=object()) == pytest.approx(0.9)


# --- the precision a format keeps the trained parts in -----------------------------------------------------------

F16 = vq.Storage("float16", flush_below=2 ** -14, scale_floor=2 ** -14)  # float16, subnormals flushed, scales floored


def _as_float16_file(values, *, scale=False):
    """What a float16 file with flushed subnormals and floored scales holds of fp32 `values`, by numpy and not by
    the code under test: nearest float16 (ties to even, the largest finite value beyond the range), a result
    under 2^-14 in magnitude as zero, a scale as at least 2^-14."""
    a = np.clip(values.detach().numpy().astype(np.float32), -65504.0, 65504.0).astype(np.float16).astype(np.float32)
    a[np.abs(a) < 2.0 ** -14] = 0.0
    if scale:
        a = np.maximum(a, np.float32(2.0 ** -14))
    return torch.from_numpy(a)


def test_a_storage_keeps_each_value_as_its_dtype_rounds_it():
    g = torch.Generator().manual_seed(0)
    values = torch.cat([torch.randn(4096, generator=g) * 10.0 ** torch.randint(-7, 6, (4096,), generator=g),
                        torch.tensor([0.0, -0.0, 2.0 ** -14, -(2.0 ** -14), 2.0 ** -14 - 2.0 ** -26, 2.0 ** -15, 1e-7,
                                      65504.0, 65519.0, 65520.0, 1e9, -1e9, 1.0 + 2.0 ** -11, 1.0 + 3 * 2.0 ** -11])])
    kept = F16.kept(values)
    assert kept.dtype == values.dtype and torch.equal(kept, _as_float16_file(values))
    assert torch.equal(F16.kept(kept), kept)  # what the file holds, it holds again
    by_value = dict(zip(values[4096:].tolist(), kept[4096:].tolist()))
    assert by_value[2.0 ** -14] == 2.0 ** -14 and by_value[2.0 ** -15] == 0.0
    assert by_value[float(torch.tensor(1e-7))] == 0.0
    assert kept[4096 + 4] == 2.0 ** -14  # just under the line in fp32, but it rounds up to it: kept
    assert by_value[1e9] == 65504.0 and by_value[-1e9] == -65504.0 and by_value[65520.0] == 65504.0  # never an infinity
    assert kept[-2] == 1.0 and kept[-1] == 1.0 + 2.0 ** -9  # ties go to the even neighbour
    # A normal value moves by at most half a unit in the last of float16's 11 places.
    normal = (values.abs() >= 2.0 ** -14) & (values.abs() <= 65504.0)
    assert ((kept - values).abs()[normal] <= values.abs()[normal] * 2.0 ** -11).all()
    # Scales: at least the floor, whatever they were.
    scales = torch.tensor([0.0, -3.0, 1e-9, 2.0 ** -14, 0.3, 7e4])
    assert torch.equal(F16.kept(scales, scale=True), _as_float16_file(scales, scale=True))
    assert F16.kept(scales, scale=True).tolist()[:4] == [2.0 ** -14] * 4
    # Without a flush or a floor the subnormals stay; bfloat16 keeps 8 places.
    plain = vq.Storage("float16")
    assert plain.kept(torch.tensor([2.0 ** -15, 2.0 ** -24, 2.0 ** -26])).tolist() == [2.0 ** -15, 2.0 ** -24, 0.0]
    wide = vq.Storage("bfloat16").kept(values)
    assert torch.equal(wide, values.to(torch.bfloat16).float()) and not torch.equal(wide, kept)
    assert vq.Storage("float16", 0, 0) == vq.Storage() and type(vq.Storage("float16", 0).flush_below) is float


@pytest.mark.parametrize("fields,refusal", [
    ({"dtype": "float8"}, "a storage dtype is one of"),
    ({"flush_below": -1.0}, "flush_below is a finite number"),
    ({"scale_floor": float("inf")}, "scale_floor is a finite number"),
    ({"flush_below": True}, "flush_below is a finite number"),
    ({"scale_floor": 1e-5}, "not a value float16 keeps"),  # between two float16 values
    ({"flush_below": 2 ** -14, "scale_floor": 2 ** -15}, "not a value float16 keeps"),  # a floor the flush takes
], ids=["dtype", "negative", "infinite", "bool", "floor-between-values", "floor-under-the-flush"])
def test_a_storage_refuses_what_its_dtype_cannot_keep(fields, refusal):
    with pytest.raises(ValueError, match=refusal):
        vq.Storage(**fields)


def test_a_site_says_its_storage_in_its_name():
    assert vq.Site(VEC, vq.Rotation(128), F16).name == "vec2-u6-ax0+rot128t+f16"
    assert vq.Site(AFF, storage=vq.Storage("bfloat16")).name == "affine6-g32+bf16"
    assert vq.Site(AFF).name == "affine6-g32"


def _stepped(site, shape, seed=0):
    """A held parameter on `site` after two AdamW steps on every trained part, from a start with entries and
    scales on both sides of the lines a float16 file draws (the flush, the floor)."""
    q = vq.FrozenCodes.fit(_w(*shape, seed=seed), site, signs=w2.seeded_signs(shape[-1], 5) if site.rotation else None)
    with torch.no_grad():
        for name, p in q.named_parameters():
            if name == "angles":
                p.uniform_(-0.2, 0.2, generator=torch.Generator().manual_seed(seed))
            else:  # every fourth value small: under the flush line, or as a scale under the floor
                p.view(-1)[::4] *= 2.0 ** -16
                p.view(-1)[1::8] *= -1.0
    opt = torch.optim.AdamW(q.parameters(), lr=3e-5, weight_decay=0.0)
    x = _w(5, shape[-1], seed=seed + 1)
    for _ in range(2):
        opt.zero_grad()
        (x @ q().transpose(-1, -2)).pow(2).sum().backward()
        opt.step()
    return q


STORED_SITES = [(vq.Site(AFF, storage=F16), (8, 64)), (vq.Site(VEC, storage=F16), (8, 64)),
                (vq.Site(VEC, ROT, F16), (8, 64)), (vq.Site(AFF, vq.Rotation(32, trainable=False), F16), (8, 64)),
                (vq.Site(vq.Codebook(dim=2, bits=6, rows_per_table=4), vq.Rotation(32, per_expert=True), F16),
                 (3, 8, 64)),
                (vq.Site(vq.Codebook(dim=4, bits=5, axis=1), storage=F16), (3, 8, 64))]
STORED_IDS = ["affine", "codebook", "codebook-rot", "affine-fixed-rot", "stacked-tables-rot-per-expert",
              "stacked-axis1"]


@pytest.mark.parametrize("site,shape", STORED_SITES, ids=STORED_IDS)
def test_after_a_step_the_decode_is_the_decode_of_what_a_float16_file_holds_to_the_bit(site, shape):
    """The weight a forward reads after optimizer steps, against the weight decoded from the parameters after their
    trip through the file's precision (rounded here by numpy, and decoded by a module that knows no storage)."""
    q = _stepped(site, shape)
    trained = {n: p.detach() for n, p in q.named_parameters() if n != "angles"}
    assert trained and all(p.dtype == torch.float32 for p in trained.values())
    filed = {n: _as_float16_file(p, scale=n in ("affine_scales", "row_scales")) for n, p in trained.items()}
    # The parameters are not what the file holds: they moved off float16's values, some are under its lines.
    assert all(not torch.equal(filed[n], trained[n]) for n in trained)
    assert any(((filed[n] == 0) & (trained[n] != 0)).any() for n in trained)  # flushed
    assert any((filed[n] == 2.0 ** -14).any() for n in trained if n.endswith("scales"))  # floored
    kept = q.kept()
    assert kept.keys() == filed.keys() and all(torch.equal(kept[n], filed[n]) for n in filed)

    with torch.no_grad():
        decoded = q()
    reader = vq.FrozenCodes(replace(site, storage=None), shape)  # what reads the file: no storage, exact values
    reader.load_state_dict({**q.state_dict(), **filed})
    with torch.no_grad():
        assert torch.equal(reader(), decoded)
        assert torch.equal(reader.stored(), q.stored())
    # And a module with the storage, holding the file's values, decodes the same: the trip is taken once.
    again = vq.FrozenCodes(site, shape)
    again.load_state_dict({**q.state_dict(), **filed})
    with torch.no_grad():
        assert torch.equal(again(), decoded)
    # Without the storage the same parameters decode to another weight: the gap this closes.
    bare = vq.FrozenCodes(replace(site, storage=None), shape)
    bare.load_state_dict(q.state_dict())
    with torch.no_grad():
        assert not torch.equal(bare(), decoded)


@pytest.mark.parametrize("site,shape", STORED_SITES, ids=STORED_IDS)
def test_the_gradient_of_a_kept_value_reaches_its_parameter_unchanged(site, shape):
    """Straight through: each parameter's gradient is the gradient of the value the file holds, as a module
    without a storage computes it at those values. A flushed entry and a floored scale get theirs too."""
    q = _stepped(site, shape, seed=3)
    x = _w(5, shape[-1], seed=8)
    reader = vq.FrozenCodes(replace(site, storage=None), shape)
    reader.load_state_dict({**q.state_dict(), **q.kept()})
    for module in (q, reader):
        module.zero_grad()
        (x @ module().transpose(-1, -2)).pow(2).sum().backward()
    for (name, p), (_, at_kept) in zip(sorted(q.named_parameters()), sorted(reader.named_parameters())):
        assert p.grad is not None and torch.equal(p.grad, at_kept.grad), name
        assert p.grad.abs().sum() > 0, name
    before = {n: p.detach().clone() for n, p in q.named_parameters()}
    torch.optim.SGD(q.parameters(), lr=1e-9).step()  # a step far smaller than float16's spacing
    assert all(not torch.equal(p, before[n]) for n, p in q.named_parameters())  # still moves the fp32 parameter
    assert not any(b.requires_grad for b in q.buffers())


def test_a_model_held_with_a_storage_trains_saves_and_exports_the_weights_it_trained_on(tmp_path):
    """The shrunk release, every site with a float16 storage: a step, a save and a load to the same logits to the
    bit with the storage in the record, and the export. A model that holds what the file holds (`kept()`), read
    with no storage, gives the logits training saw; the plain export does too."""
    from kilearn import checkpoint as ck

    sites = vq.SiteMap({p: replace(s, storage=F16) for p, s in QWEN4_SITES.sites.items()})
    model = _qwen4(tmp_path)
    signs = {n: w2.seeded_signs(model.get_parameter(n).shape[-1], 11)
             for n in sites.select(model) if n.endswith("down_proj")}
    vq.install(model, sites, signs=signs)
    with pytest.raises(ValueError, match="not the site map's"):
        vq.check(model, QWEN4_SITES)  # the same grids without the storage are another format
    optimizer = torch.optim.AdamW(vq.param_groups(model, {k: 1e-3 for k in vq.KINDS}), weight_decay=0.0)
    ids = torch.randint(0, model.config.vocab_size, (2, 12), generator=torch.Generator().manual_seed(0))
    loss = nn.functional.cross_entropy(model(ids).logits[:, :-1].flatten(0, 1), ids[:, 1:].flatten())
    loss.backward()
    optimizer.step()
    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        trained = model(ids).logits
    assert torch.isfinite(trained).all()

    ck.save(model, tmp_path / "held", precision="fp32", frozen_codes=sites.to_record())
    loaded, manifest = ck.load(tmp_path / "held")
    assert ck.read_frozen_codes(tmp_path / "held", manifest) == sites
    assert all(q.site.storage == F16 for q in vq.frozen(loaded).values())
    state, back = km.stored_state(model), km.stored_state(loaded)
    assert all(torch.equal(state[n], back[n]) for n in state)  # the fp32 parameters, not their kept values
    with torch.no_grad():
        assert torch.equal(loaded(ids).logits, trained)

    # The export: the file's values, read by a model whose sites name no storage.
    filed = dict(state)
    moved = 0
    for name, q in vq.frozen(model).items():
        for part, values in q.kept().items():
            assert values.dtype == torch.float32 and torch.equal(values, values.half().float())  # float16's values
            moved += int((values != state[f"{name}_q.{part}"]).sum())
            filed[f"{name}_q.{part}"] = values
    assert moved > 0
    reader = _qwen4(tmp_path)
    vq.install(reader, QWEN4_SITES, fit=False)
    km.load_state_strict(reader, filed)
    with torch.no_grad():
        assert torch.equal(reader(ids).logits, trained)
        km.load_state_strict(reader, state)  # the fp32 parameters read with no storage: not what training saw
        assert not torch.equal(reader(ids).logits, trained)
    vq.to_plain(loaded)
    with torch.no_grad():
        assert torch.equal(loaded(ids).logits, trained)


# --- re-assignment: moving held codes along the gradient ----------------------------------------------------------

MOVED_SITES = [(vq.Site(VEC), (8, 64)), (vq.Site(VEC), (3, 8, 64)), (vq.Site(VEC, ROT), (8, 64)),
               (vq.Site(vq.Codebook(dim=2, bits=4, rows_per_table=4), vq.Rotation(32, per_expert=True)), (3, 8, 64)),
               (vq.Site(vq.Codebook(dim=4, bits=5, axis=1), vq.Rotation(32, trainable=False), F16), (3, 8, 64)),
               (vq.Site(VEC, ROT, F16), (3, 8, 64))]
MOVED_IDS = ["codebook", "stacked", "rotated", "stacked-tables-rot-per-expert", "stacked-axis1-fixed-rot-f16",
             "stacked-rot-f16"]


def _scattered(site, shape, seed=0):
    """A held parameter whose tables are random and distinct, whose row scales differ (one of them negative) and
    whose angles are not zero: nothing a fit would have made convenient."""
    q = vq.FrozenCodes.fit(_w(*shape, seed=seed), site, signs=w2.seeded_signs(shape[-1], 5) if site.rotation else None)
    g = torch.Generator().manual_seed(seed + 100)
    with torch.no_grad():
        q.codebook.copy_(torch.randn(q.codebook.shape, generator=g))
        q.row_scales.copy_(torch.rand(q.row_scales.shape, generator=g) + 0.5)
        q.row_scales.view(-1)[1] *= -1.0
        if hasattr(q, "angles"):
            q.angles.copy_(torch.rand(q.angles.shape, generator=g) * 0.4 - 0.2)
    return q


def _layout(q):
    """Independently of `reassign`: per matrix and vector, the table it reads, its weights' row scales, the
    decodes of every entry of that table, and each table's median distance from an entry to its nearest other."""
    grid, (out, inp) = q.site.grid, q.shape[-2:]
    kept = q.kept()
    lead = (lambda t: t) if len(q.shape) == 3 else (lambda t: t.unsqueeze(0))
    books, rows, codes = lead(kept["codebook"]), lead(kept["row_scales"]), vq._index(lead(q.codes))
    tables = grid.tables(out) or 1
    books = books.reshape(books.shape[0], tables, grid.entries, grid.dim)
    scales = vq._vectors(rows.unsqueeze(-1).expand(-1, out, inp), grid)  # [E, n, dim]
    n = codes.shape[-1]
    table = torch.zeros(n, dtype=torch.long)
    if grid.axis == 0:
        table = torch.arange(n) // inp * grid.dim // (grid.rows_per_table or out)
    gaps = torch.zeros(books.shape[:2])
    for e in range(books.shape[0]):
        for t in range(tables):
            apart = (books[e, t][:, None] - books[e, t][None]).norm(dim=-1)
            gaps[e, t] = (apart + torch.eye(grid.entries) * 1e9).min(-1).values.median()
    entries = scales.unsqueeze(2) * books[:, table]  # [E, n, entries, dim]: every entry's decode at each vector
    return codes, scales, entries, gaps[:, table]


def _dense_gradient(q, stored_vectors):
    """The gradient of the dense weight whose rotation into the stored basis is `stored_vectors` ([E, n, dim])."""
    grid, (out, inp) = q.site.grid, q.shape[-2:]
    stored = vq._matrix(stored_vectors, grid, out, inp)
    stored = stored if len(q.shape) == 3 else stored[0]
    with torch.no_grad():
        return stored if q.site.rotation is None else q._rotate_back(stored)


@pytest.mark.parametrize("site,shape", [(vq.Site(VEC, ROT), (8, 64)),
                                        (vq.Site(AFF, vq.Rotation(32, trainable=False)), (8, 64)),
                                        (vq.Site(VEC, vq.Rotation(32, per_expert=True)), (3, 8, 64))],
                         ids=["rotated", "fixed-rotation", "per-expert"])
def test_the_dense_gradient_rotated_in_is_the_gradient_of_the_stored_weight(site, shape):
    q = vq.FrozenCodes.fit(_w(*shape), site, signs=w2.seeded_signs(shape[-1], 5)).double()
    with torch.no_grad():
        q.angles.uniform_(-0.3, 0.3, generator=torch.Generator().manual_seed(1))
    stored = q.stored()
    stored.retain_grad()
    dense = q._rotate_back(stored)
    dense.retain_grad()
    (dense * _w(*shape, seed=2).double()).sum().backward()
    torch.testing.assert_close(q._rotate_in(dense.grad), stored.grad, rtol=1e-12, atol=1e-12)


def test_a_held_parameter_sums_the_dense_gradient_only_while_it_is_asked_to():
    q = _scattered(vq.Site(VEC, ROT), (8, 64))
    x = [_w(5, 64, seed=s) for s in (1, 2)]
    loss = lambda dense, xs: (xs @ dense.transpose(-1, -2)).pow(2).sum()
    wanted = [torch.autograd.grad(loss(dense, xs), dense)[0] for xs in x for dense in [q()]]
    assert q.collected() == (None, 0)
    loss(q(), x[0]).backward()
    assert q.collected() == (None, 0)  # not asked
    q.collect()
    with torch.no_grad():
        q()
    assert q.collected() == (None, 0)  # a forward no backward follows
    loss(q(), x[0]).backward()
    loss(q(), x[1]).backward()
    gradient, passes = q.collected()
    assert passes == 2 and torch.equal(gradient, wanted[0] + wanted[1]) and not gradient.requires_grad
    assert sorted(dict(q.named_buffers())) == ["codes", "signs"] and "_gradient" not in q.state_dict()
    q.collect()  # from zero again
    loss(q(), x[1]).backward()
    assert q.collected()[1] == 1 and torch.equal(q.collected()[0], wanted[1])
    q.collect(False)
    loss(q(), x[1]).backward()
    assert q.collected() == (None, 0)


@pytest.mark.parametrize("site,shape", MOVED_SITES, ids=MOVED_IDS)
def test_without_a_step_or_a_gradient_no_code_changes(site, shape):
    q = _scattered(site, shape)
    with torch.no_grad():  # two entries alike: the lower one is as near, and still nothing moves
        q.codebook[..., 3, :] = q.codebook[..., 9, :]
    before = q.codes.clone()
    state = {n: t.clone() for n, t in q.state_dict().items()}
    loud = _w(*shape, seed=4) * 1e3
    for alpha, grad, cap in ((0.0, loud, 1.0), (0.5, torch.zeros(shape), 1.0), (0.5, loud, 0.0)):
        codes, counts = vq.reassign(q, grad, alpha=alpha, cap=cap)
        assert torch.equal(codes, before) and codes.dtype == before.dtype
        assert sum(counts["switched"]) == 0 and len(counts["vectors"]) == (shape[0] if len(shape) == 3 else 1)
    assert sum(vq.reassign(q, loud, alpha=0.5, cap=1.0)[1]["switched"]) > 0  # and with all three, codes move
    assert all(torch.equal(t, state[n]) for n, t in q.state_dict().items())  # reassign changes nothing itself


@pytest.mark.parametrize("site,shape", MOVED_SITES, ids=MOVED_IDS)
def test_a_planted_gradient_switches_exactly_the_vectors_it_points_at(site, shape):
    """For a chosen few vectors the gradient is the one whose target, d − η·g, is the decode of a chosen other
    entry; everywhere else it is zero. Exactly those vectors switch, each to its chosen entry."""
    alpha = 0.5
    q = _scattered(site, shape)
    codes, scales, entries, gaps = _layout(q)
    count, n = codes.shape
    g = torch.Generator().manual_seed(7)
    planted = torch.zeros(count, n, dtype=torch.bool)
    aimed = codes.clone()
    stored = torch.zeros(count, n, q.site.grid.dim)
    for e in range(count):
        for i in torch.randperm(n, generator=g)[:5 + e].tolist():
            entries_ = q.site.grid.entries
            to = int((codes[e, i] + 1 + torch.randint(0, entries_ - 1, (1,), generator=g)) % entries_)
            eta = alpha * gaps[e, i] * scales[e, i].abs()
            stored[e, i] = (entries[e, i, codes[e, i]] - entries[e, i, to]) / eta
            planted[e, i], aimed[e, i] = True, to
    new, counts = vq.reassign(q, _dense_gradient(q, stored), alpha=alpha, cap=1.0)
    new = new.long().reshape(count, n)
    assert torch.equal(new != codes, planted) and torch.equal(new, aimed)
    assert counts == {"vectors": [n] * count, "candidates": [5 + e for e in range(count)],
                      "switched": [5 + e for e in range(count)]}
    # A gradient that points the other way from an entry (at −g the target is on the far side) aims elsewhere.
    back, _ = vq.reassign(q, -_dense_gradient(q, stored), alpha=alpha, cap=1.0)
    assert not (back.long().reshape(count, n)[planted] == aimed[planted]).any()


def test_the_cap_keeps_the_largest_gains_of_each_matrix():
    """Axis 1, so that a vector's weights share a row scale and its gain is the distance it closes to its target
    over 2η: computed here and compared with what the cap kept."""
    site, shape, alpha = vq.Site(vq.Codebook(dim=4, bits=5, axis=1)), (3, 8, 64), 2.0
    q = _scattered(site, shape)
    codes, scales, entries, gaps = _layout(q)
    grad = _w(*shape, seed=11)
    free, counts = vq.reassign(q, grad, alpha=alpha, cap=1.0)
    free = free.long()
    n = codes.shape[1]
    assert all(c > 40 for c in counts["candidates"]) and counts["switched"] == counts["candidates"]
    g = vq._vectors(grad, site.grid)
    eta = alpha * gaps * scales[..., 0].abs()
    d = torch.gather(entries, 2, codes[..., None, None].expand(-1, -1, 1, 4)).squeeze(2)
    target = d - eta.unsqueeze(-1) * g
    d_new = torch.gather(entries, 2, free[..., None, None].expand(-1, -1, 1, 4)).squeeze(2)
    assert torch.equal(free, ((entries - target.unsqueeze(2)) ** 2).sum(-1).argmin(-1).where(free != codes, codes))
    gain = (((d - target) ** 2).sum(-1) - ((d_new - target) ** 2).sum(-1)) / (2 * eta)
    assert (gain[free != codes] > 0).all()
    for cap in (0.25, 0.1, 1 / n, 0.5 / n):
        capped, kept = vq.reassign(q, grad, alpha=alpha, cap=cap)
        capped = capped.long()
        budget = int(cap * n + 1e-9)
        assert kept["switched"] == [min(budget, c) for c in counts["candidates"]]
        assert kept["candidates"] == counts["candidates"]
        for e in range(3):
            switched = capped[e] != codes[e]
            assert torch.equal(capped[e][switched], free[e][switched])  # to the entry it would have taken anyway
            left = (free[e] != codes[e]) & ~switched
            if switched.any() and left.any():
                assert gain[e][switched].min() >= gain[e][left].max() * (1 - 1e-5)
    with pytest.raises(ValueError, match="cap a share from 0 to 1"):
        vq.reassign(q, grad, alpha=alpha, cap=1.5)
    with pytest.raises(ValueError, match="alpha is a finite number"):
        vq.reassign(q, grad, alpha=-1.0, cap=0.5)
    with pytest.raises(ValueError, match="has its shape"):
        vq.reassign(q, grad[0], alpha=alpha, cap=0.5)
    with pytest.raises(ValueError, match="built for a codebook grid"):
        vq.reassign(vq.FrozenCodes.fit(_w(8, 64), vq.Site(AFF)), _w(8, 64), alpha=alpha, cap=0.5)


@pytest.mark.parametrize("site,shape", [(vq.Site(VEC), (3, 8, 64)), (vq.Site(VEC, ROT), (3, 8, 64)),
                                        (vq.Site(vq.Codebook(dim=4, bits=5, axis=1), ROT), (8, 64))],
                         ids=["stacked", "stacked-rot", "axis1-rot"])
def test_codes_move_to_where_the_gradient_of_a_loss_points_and_the_loss_falls(site, shape):
    """The loss is half the squared distance of the dense weight from the decode of other codes, so its gradient
    points from each vector to the entry it should hold. With unit row scales, one table for every expert and
    η = 1 the target is that entry: one call lands on the other codes. A capped call takes the largest gains and
    the loss falls by them."""
    q = _scattered(site, shape)
    with torch.no_grad():
        q.row_scales.fill_(1.0)
        if len(shape) == 3:
            q.codebook.copy_(q.codebook[:1].expand_as(q.codebook).clone())
    start = q.codes.clone()
    other = torch.randint(0, site.grid.entries, start.shape, generator=torch.Generator().manual_seed(5)).to(start.dtype)
    with torch.no_grad():
        q.codes.copy_(other)
        wanted = q()
        q.codes.copy_(start)
        dense = q()
    loss = lambda: float(0.5 * (q() - wanted).pow(2).sum())
    gap = float(_layout(q)[3].unique().item())
    with torch.no_grad():
        first = loss()
        codes, counts = vq.reassign(q, dense - wanted, alpha=1.0 / gap, cap=1.0)
        assert torch.equal(codes, other) and sum(counts["switched"]) == int((start != other).sum())
        codes, counts = vq.reassign(q, dense - wanted, alpha=1.0 / gap, cap=0.25)
        quarter = int(0.25 * counts["vectors"][0])
        assert counts["switched"] == [quarter] * len(counts["vectors"])
        q.codes.copy_(codes)
        assert 0 < loss() < 0.6 * first  # a quarter of the vectors, the ones farthest from where they should be
        q.codes.copy_(vq.reassign(q, q() - wanted, alpha=1.0 / gap, cap=1.0)[0])
        assert loss() < 1e-9 and torch.equal(q.codes, other)


MOVING = vq.SiteMap({r"a\.weight": vq.Site(VEC, storage=F16), r"b\.weight": vq.Site(VEC, vq.Rotation(64))})


def _moving(scale=1.0):
    """The tiny model on two codebook sites with its optimizer, and a function that takes optimizer steps."""
    torch.manual_seed(0)
    model = _Tiny()
    vq.install(model, MOVING, signs={"b.weight": w2.seeded_signs(64, 2)})
    optimizer = torch.optim.AdamW(vq.param_groups(model, {k: 1e-3 for k in vq.KINDS}), weight_decay=0.0)

    def steps(count, update=True):
        for i in range(count):
            optimizer.zero_grad()
            (model(_w(6, 32, seed=20 + i)).pow(2).sum() * scale).backward()
            if update:
                optimizer.step()
    return model, optimizer, steps


def _tensors(state):
    """Every tensor in an optimizer's state, in order."""
    return [v for group in state["state"].values() for v in group.values() if torch.is_tensor(v)]


def test_a_round_reassigns_the_group_in_turn_and_nothing_else_moves():
    model, optimizer, steps = _moving()
    a, b = model.a.weight_q, model.b.weight_q
    rounds = vq.Reassignment(model, [["a.weight"], ["b.weight"]], alpha=0.5, cap=0.05, gradient="rms")
    steps(1)
    assert a.collected() == b.collected() == (None, 0)  # before collect(): nothing is kept
    rounds.collect()
    steps(2)
    assert a.collected()[1] == 2 and a.collected()[0].shape == a.shape and b.collected() == (None, 0)
    state = {n: t.clone() for n, t in model.state_dict().items()}
    moments = [t.clone() for t in _tensors(optimizer.state_dict())]
    record = rounds.round()
    after = model.state_dict()
    changed = {n: int((after[n] != state[n]).sum()) for n in state if not torch.equal(after[n], state[n])}
    n = a.codes.numel()
    assert record["group"] == 0 and record["backwards"] == 2 and record["vectors"] == n and record["kept"]
    assert 0 < record["switched"] <= int(0.05 * n) <= record["candidates"]
    assert changed == {"a.weight_q.codes": record["switched"]}  # the group's codes, and no trained part
    assert all(torch.equal(now, was) for now, was in zip(_tensors(optimizer.state_dict()), moments))
    assert record["before"] is None and record["after"] is None and len(record["checksum"]) == 64
    assert rounds.turn == 1 and a.collected() == (None, 0)
    steps(1)  # the optimizer goes on from the same moments, on the new codes
    assert torch.isfinite(model(_w(3, 32))).all() and b.collected() == (None, 0)  # between rounds nothing collects
    rounds.collect()
    steps(3)
    assert b.collected()[1] == 3 and a.collected() == (None, 0)
    second = rounds.round()
    assert second["group"] == 1 and second["backwards"] == 3 and second["switched"] > 0 and rounds.turn == 0
    assert second["checksum"] != record["checksum"]
    assert vq.Reassignment(model, [["a.weight"], ["b.weight"]], alpha=0.5, cap=0.05, gradient="rms", turn=1).turn == 1


def test_the_gate_takes_a_round_back_when_the_measure_got_worse_by_more_than_the_noise():
    def run(readings, noise):
        model, _, steps = _moving()
        said = iter(readings)
        rounds = vq.Reassignment(model, [["a.weight", "b.weight"]], alpha=0.5, cap=0.05, gradient="rms",
                                 measure=lambda: next(said), noise=noise)
        rounds.collect()
        steps(2)
        before = {n: q.codes.clone() for n, q in vq.frozen(model).items()}
        record = rounds.round()
        moved = sum(int((q.codes != before[n]).sum()) for n, q in vq.frozen(model).items())
        return record, moved

    record, moved = run([1.0, 1.2], noise=0.1)
    assert not record["kept"] and moved == 0 and record["switched"] > 0  # tried, measured, taken back
    assert (record["before"], record["after"]) == (1.0, 1.2)
    back = record["checksum"]
    record, moved = run([1.0, 1.05], noise=0.1)
    assert record["kept"] and moved == record["switched"] > 0 and record["checksum"] != back
    record, moved = run([1.0, 1.0], noise=0.0)
    assert record["kept"] and moved > 0  # not worse
    record, moved = run([1.0, float("nan")], noise=0.1)
    assert record["kept"] is False and moved == 0  # a measure that is not a number is not "no worse"

    # A measure read from the model sees the old codes before and the new ones after.
    model, _, steps = _moving()
    held_out = _w(16, 32, seed=99)
    seen = []

    def measure():
        seen.append({n: q.codes.clone() for n, q in vq.frozen(model).items()})
        return float(model(held_out).pow(2).mean())

    rounds = vq.Reassignment(model, [["a.weight", "b.weight"]], alpha=0.5, cap=0.05, gradient="rms", measure=measure,
                             noise=1e9)
    rounds.collect()
    steps(2)
    record = rounds.round()
    assert len(seen) == 2 and record["kept"]
    # The second measure is the new codes': it moved by more than rounding alone could move it. The round moves this
    # float32 mean by about 6e-5 of it; 1e-6 is a dozen float32 steps, so no CPU's order of summing decides it.
    assert record["after"] != pytest.approx(record["before"], rel=1e-6)
    assert sum(int((seen[1][n] != seen[0][n]).sum()) for n in seen[0]) == record["switched"]
    assert not any(p.grad is not None and p.grad.abs().sum() == 0 for p in model.parameters())  # no graph was kept


def test_an_rms_round_does_not_depend_on_the_losses_scale_and_a_raw_one_does():
    def run(gradient, scale, alpha=0.5):
        model, _, steps = _moving(scale)
        rounds = vq.Reassignment(model, [["a.weight", "b.weight"]], alpha=alpha, cap=1.0, gradient=gradient)
        rounds.collect()
        steps(2, update=False)
        return rounds.round(), {n: q.codes.clone() for n, q in vq.frozen(model).items()}

    one, codes = run("rms", 1.0)
    model, _, steps = _moving()
    usual = vq.Reassignment(model, [["a.weight", "b.weight"]], alpha=0.5, cap=1.0)  # unless said: "rms"
    usual.collect()
    steps(2, update=False)
    assert usual.gradient == "rms" and usual.round() == one
    for scale in (64.0, 1 / 4096):  # powers of two: the gradients scale exactly
        other, scaled = run("rms", scale)
        assert other == one and all(torch.equal(scaled[n], codes[n]) for n in codes)
    assert one["switched"] > 0
    # As it is, the same gradient moves nothing at this loss's scale, and more and more as the loss is scaled up.
    moved = [run("raw", scale)[0]["switched"] for scale in (1.0, 2.0 ** 8, 2.0 ** 12, 2.0 ** 16)]
    print("raw gradient, switched at loss scales 1, 2^8, 2^12, 2^16:", moved)
    assert moved[0] == 0 and moved == sorted(moved) and moved[-1] > moved[0]


def test_a_round_refuses_what_it_cannot_reassign():
    model, _, steps = _moving()
    usual = {"alpha": 0.5, "cap": 0.05, "gradient": "rms"}
    make = lambda groups, **more: vq.Reassignment(model, groups, **{**usual, **more})
    for groups in ([], [[]], [["a.weight"], ["a.weight"]], [["norm.weight"]], [["c.weight"]]):
        with pytest.raises(ValueError, match="non-empty lists of held parameters"):
            make(groups)
    with pytest.raises(ValueError, match="gradient is 'rms'"):
        make([["a.weight"]], gradient="mean")
    with pytest.raises(ValueError, match="alpha is a finite number"):
        make([["a.weight"]], alpha=float("inf"))
    with pytest.raises(ValueError, match="turn is a group's index"):
        make([["a.weight"]], turn=1)
    affine = _Tiny()
    vq.install(affine, SITES)
    with pytest.raises(ValueError, match="built for a codebook grid.*a.weight"):
        vq.Reassignment(affine, [["a.weight", "b.weight"]], alpha=0.5, cap=0.05, gradient="rms")
    rounds = make([["a.weight"], ["b.weight"]])
    with pytest.raises(RuntimeError, match="collect\\(\\) was not called"):
        rounds.round()
    rounds.collect()
    with pytest.raises(RuntimeError, match="no backward pass reached a.weight"):
        rounds.round()
    rounds.discard()
    steps(1)
    assert model.a.weight_q.collected() == (None, 0) and rounds.turn == 0


def test_ranks_that_hold_different_codes_after_a_round_stop_the_run():
    """On a mesh each rank sums its gradients with the others', and after the round the ranks compare what they
    hold. Here the mesh is two ranks that saw the same passes; the other rank then reports other codes."""
    from kilearn import mesh as kmesh
    from kilearn.testing import patched

    told = {}

    def run(mesh):
        model, _, steps = _moving()
        rounds = vq.Reassignment(model, [["a.weight", "b.weight"]], alpha=2.0 ** 14, cap=0.05, gradient="raw",
                                 mesh=mesh)
        rounds.collect()
        steps(2)
        return rounds

    with patched(kmesh, total_=lambda tensor, mesh: tensor.mul_(2),
                 total=lambda values, mesh: torch.as_tensor(values, dtype=torch.float64) * 2,
                 gather=lambda value, mesh: [value, told.get("other", value)]):
        record, alone = run(object()).round(), run(None).round()
        assert record["backwards"] == 4 and alone["backwards"] == 2  # both ranks' passes, and their mean is one rank's:
        assert record["switched"] == alone["switched"] > 0 and record["checksum"] == alone["checksum"]
        told["other"] = "0" * 64
        with pytest.raises(RuntimeError, match="the ranks hold different codes for group 0"):
            run(object()).round()


def test_a_round_on_two_ranks_leaves_the_codes_a_round_in_one_process_leaves(tmp_path):
    """The shrunk release, experts and trunk held, the experts in two groups of layers. Two steps while the first
    group collects, a round with a held-out measure, a step while the second collects, its round: alone in one
    process, as one rank on gloo, and as two ranks. The same vectors switch, every rank holds the same codes, and
    the state gathered after it is the same."""
    import subprocess
    import sys

    from safetensors.torch import load_file

    from kilearn import mesh as kmesh
    from kilearn import testing

    (tmp_path / "release").mkdir()
    checkpoint = script.write_shrunk(RELEASE, tmp_path / "release")
    moving = {"alpha": 0.5, "cap": 0.02, "gradient": "rms", "noise": 1.0}
    command = lambda name: [sys.executable, "-c", _HELD_STEPS, str(checkpoint), str(tmp_path / f"{name}.safetensors"),
                            json.dumps(QWEN4_SITES.to_record()), json.dumps(moving)]
    env = {k: v for k, v in os.environ.items() if k not in kmesh.LAUNCH}
    alone = subprocess.run(command("alone"), env=env, capture_output=True, text=True, timeout=600)
    assert alone.returncode == 0, alone.stderr[-3000:]
    said = {"alone": [json.loads(alone.stdout.strip().splitlines()[-1])]}
    for name, ranks in (("one", 1), ("two", 2)):
        results = testing.ranks(command(name), ranks)
        assert [code for code, _, _ in results] == [0] * ranks, results
        said[name] = [json.loads(out.strip().splitlines()[-1]) for _, out, _ in results]
    states = {name: load_file(str(tmp_path / f"{name}.safetensors")) for name in said}

    reference = said["alone"][0]
    first, second = reference["rounds"]
    assert [first["group"], second["group"]] == [0, 1] and first["kept"] and second["kept"]
    assert first["switched"] > 0 and second["switched"] > 0 and first["candidates"] > first["switched"]
    assert set(reference["changed"]) <= set(reference["groups"][0])  # the first round: its group's codes alone
    assert sum(reference["changed"].values()) == first["switched"]
    assert first["before"] != first["after"]  # the measure after the round read the new codes on the held-out rows
    for name in ("one", "two"):
        for facts in said[name]:
            for mine, wanted in zip(facts["rounds"], reference["rounds"]):
                exact = ("group", "vectors", "candidates", "switched", "kept", "checksum")
                assert {k: mine[k] for k in exact} == {k: wanted[k] for k in exact}, name
                assert mine["backwards"] == wanted["backwards"]  # 2 steps x 2 passes alone; x 1 pass x 2 ranks
                assert mine["before"] == pytest.approx(wanted["before"], rel=1e-5)
                assert mine["after"] == pytest.approx(wanted["after"], rel=1e-5)
            assert facts["changed"] == reference["changed"]
            assert facts["losses"] == pytest.approx(reference["losses"], rel=1e-5)
    codes = [n for n in states["alone"] if n.endswith("_q.codes")]
    start = _qwen4(tmp_path)  # held as the ranks held it, before any round
    vq.install(start, QWEN4_SITES, signs={n: w2.seeded_signs(start.get_parameter(n).shape[-1], 11)
                                          for n, site in QWEN4_SITES.select(start).items() if site.rotation})
    fitted = km.stored_state(start)
    moved = sum(int((states["alone"][n] != fitted[n]).sum()) for n in codes)
    assert moved == first["switched"] + second["switched"]
    for name in ("one", "two"):
        assert all(torch.equal(states[name][n], states["alone"][n]) for n in codes), name
        worst = max(float((states[name][n].double() - t.double()).abs().max()) for n, t in states["alone"].items())
        assert worst <= 5e-4


def test_a_layer_that_recomputes_collects_the_dense_gradient_a_kept_forward_collects(tmp_path):
    """With `model.recompute_layers` the decode runs again inside the backward pass, and it is that decode the
    gradient reaches: one pass counted, the same gradient up to float32 rounding."""
    experts = vq.SiteMap({p: s for p, s in QWEN4_SITES.sites.items() if "experts" in p})
    ids = torch.randint(0, 256, (2, 12), generator=torch.Generator().manual_seed(0))
    seen = {}
    for mode in ("kept", "recomputed"):
        (tmp_path / mode).mkdir()
        model = _qwen4(tmp_path / mode)
        vq.install(model, experts)
        model.requires_grad_(False)
        for names in vq.trained_names(model).values():
            for n in names:
                model.get_parameter(n).requires_grad_(True)
        model.train()
        if mode == "recomputed":
            assert km.recompute_layers(model) == model.config.num_hidden_layers
        for q in vq.frozen(model).values():
            q.collect()
        logits = model(ids).logits
        nn.functional.cross_entropy(logits[:, :-1].flatten(0, 1), ids[:, 1:].flatten()).backward()
        seen[mode] = {n: q.collected() for n, q in vq.frozen(model).items()}
    assert seen["kept"].keys() == seen["recomputed"].keys() and seen["kept"]
    for name, (gradient, passes) in seen["kept"].items():
        again, counted = seen["recomputed"][name]
        assert passes == counted == 1 and gradient.abs().sum() > 0 and _same_but_rounding(again, gradient), name


# --- a narrow decode: memory in training --------------------------------------------------------------------------

NARROW_SITES = [(vq.Site(VEC), (8, 64)), (vq.Site(VEC), (3, 8, 64)),
                (vq.Site(vq.Codebook(dim=2, bits=4, rows_per_table=4)), (3, 8, 64)),
                (vq.Site(vq.Codebook(dim=4, bits=5, axis=1)), (3, 8, 64)),
                (vq.Site(VEC, storage=F16), (3, 8, 64)),
                (vq.Site(vq.Codebook(dim=2, bits=9)), (64, 64))]
NARROW_IDS = ["codebook", "stacked", "stacked-tables", "stacked-axis1", "stacked-f16", "int16-codes"]


@pytest.mark.parametrize("site,shape", NARROW_SITES, ids=NARROW_IDS)
def test_a_bf16_decode_is_the_fp32_decode_rounded_and_its_gradients_are_summed_in_fp32(site, shape):
    """The weight is the fp32 decode rounded to bfloat16, to the bit. The gradients of the entries and row scales,
    for the same upstream gradient, are the fp32 decode's up to the order of an fp32 sum, and are fp32."""
    q = _scattered(site, shape)
    with torch.no_grad():
        wide, narrow = q.stored(), q.stored(torch.bfloat16)
    assert narrow.dtype == torch.bfloat16 and torch.equal(narrow, wide.to(torch.bfloat16))
    upstream = _w(*shape, seed=9).to(torch.bfloat16).float()  # a value bfloat16 holds: both decodes get it exactly

    def grads(dtype):
        q.zero_grad(set_to_none=True)
        (q.stored(dtype).float() * upstream).sum().backward()
        return {n: p.grad.clone() for n, p in q.named_parameters()}

    wanted, got = grads(torch.float32), grads(torch.bfloat16)
    assert wanted.keys() == got.keys() == {"codebook", "row_scales"}
    for n in wanted:
        assert got[n].dtype == torch.float32 and float(wanted[n].abs().max()) > 0, n
        torch.testing.assert_close(got[n], wanted[n], rtol=1e-5, atol=1e-6 * float(wanted[n].abs().max()))


@pytest.mark.parametrize("site,shape", [x for x in NARROW_SITES if len(x[1]) == 3],
                         ids=[i for i, x in zip(NARROW_IDS, NARROW_SITES) if len(x[1]) == 3])
def test_a_stacked_decode_taken_in_chunks_is_the_decode_taken_whole(site, shape, monkeypatch):
    """Three matrices decoded two at a time (a full chunk, then one left over) give the weight and gradients the one
    chunk does: the chunking only bounds memory. Each check above then holds for both."""
    q = _scattered(site, shape)
    upstream = _w(*shape, seed=9).to(torch.bfloat16).float()

    def decode():
        q.zero_grad(set_to_none=True)
        w = q.stored(torch.bfloat16)
        (w.float() * upstream).sum().backward()
        return w.detach(), {n: p.grad.clone() for n, p in q.named_parameters()}

    whole, whole_grads = decode()
    monkeypatch.setattr(vq, "DECODE_CHUNK_BYTES", 2 * 4 * shape[1] * shape[2])
    assert list(vq._chunks(shape[0], *shape[1:])) == [0, 2]
    parts, parts_grads = decode()
    assert torch.equal(parts, whole)
    for n in whole_grads:
        torch.testing.assert_close(parts_grads[n], whole_grads[n], rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("site,shape", NARROW_SITES, ids=NARROW_IDS)
def test_the_fused_kernels_decode_as_the_torch_decode_does(site, shape, monkeypatch):
    """Where the fused kernels run (a card with Triton, or Triton's interpreter under TRITON_INTERPRET=1 on the CPU),
    the narrow decode through them is the torch decode's weight to the bit, and its gradients are the torch decode's
    up to the order of an fp32 sum. Every other narrow-decode test above then runs through them too."""
    pytest.importorskip("triton")
    interpret = os.environ.get("TRITON_INTERPRET") == "1"
    if not interpret and not torch.cuda.is_available():
        pytest.skip("the kernels run on a card, or in Triton's interpreter (TRITON_INTERPRET=1)")
    q = _scattered(site, shape).to("cpu" if interpret else "cuda")
    upstream = _w(*shape, seed=9).to(torch.bfloat16).float().to(q.codes.device)
    assert vq._fused(q.codebook) is not None

    def decode(fused):
        monkeypatch.setattr(vq, "FUSED", fused)
        q.zero_grad(set_to_none=True)
        w = q.stored(torch.bfloat16)
        (w.float() * upstream).sum().backward()
        return w.detach(), {n: p.grad.clone() for n, p in q.named_parameters()}

    (torch_w, torch_g), (fused_w, fused_g) = decode(False), decode(True)
    assert fused_w.dtype == torch.bfloat16 and torch.equal(fused_w, torch_w)
    assert torch_g.keys() == fused_g.keys() == {"codebook", "row_scales"}
    for n in torch_g:
        assert fused_g[n].dtype == torch.float32 and float(torch_g[n].abs().max()) > 0, n
        torch.testing.assert_close(fused_g[n], torch_g[n], rtol=1e-5, atol=1e-6 * float(torch_g[n].abs().max()))


def _sixteen_bit(seed=1):
    """A stacked parameter on a 16-bit grid with a table per block of rows, every code 32768 or more: kept in int16,
    each is stored as a negative number. Its tables are random. Returns it and the codes as unsigned values."""
    site = vq.Site(vq.Codebook(dim=2, bits=16, rows_per_table=4))
    shape = (2, 8, 4)
    g = torch.Generator().manual_seed(seed)
    unsigned = torch.randint(32768, 65536, (2, 16), generator=g)
    tensors = {"codes": unsigned.to(torch.int32), "codebook": torch.randn(2, 2, 65536, 2, generator=g),
               "row_scales": torch.rand(2, 8, generator=g) + 0.5}
    return vq.FrozenCodes.from_codes(site, shape, tensors), unsigned


def _sixteen_bit_decode(q, unsigned):
    """The decode read independently: vector v of matrix e is rows 2·(v // 4) and 2·(v // 4) + 1, column v % 4
    (vectors cut down the rows), table (2·(v // 4)) // 4."""
    book, rows = q.codebook, q.row_scales
    out = []
    for e in range(2):
        m = torch.zeros(8, 4)
        for v in range(16):
            r, c = 2 * (v // 4), v % 4
            m = m.index_put((torch.tensor([r, r + 1]), torch.tensor([c, c])), book[e, r // 4, unsigned[e, v]])
        out.append(m * rows[e].unsqueeze(-1))
    return torch.stack(out)


def test_sixteen_bit_codes_from_32768_up_decode_and_train_as_the_unsigned_codes_they_are():
    """int16 keeps a 16-bit code from 32768 up as a negative number; read as it is stored it would index the table
    before its own. The fp32 decode, the bf16 decode and both backwards read the unsigned code, and re-assignment
    moves codes in that range (a 16-bit table's neighbour gap is taken in blocks: whole, it is 17 GB)."""
    q, unsigned = _sixteen_bit()
    assert q.codes.dtype == torch.int16 and int(q.codes.max()) < 0  # every code stored negative
    wanted = _sixteen_bit_decode(q, unsigned)
    upstream = _w(2, 8, 4, seed=9).to(torch.bfloat16).float()
    torch.testing.assert_close(q.stored(), wanted, rtol=0, atol=0)
    q.zero_grad(set_to_none=True)
    (wanted * upstream).sum().backward()
    reference = {n: p.grad.clone() for n, p in q.named_parameters()}
    for dtype in (torch.float32, torch.bfloat16):
        q.zero_grad(set_to_none=True)
        w = q.stored(dtype)
        assert torch.equal(w, wanted.detach().to(dtype)), dtype
        (w.float() * upstream).sum().backward()
        for n, p in q.named_parameters():
            torch.testing.assert_close(p.grad, reference[n], rtol=1e-5, atol=1e-6), (dtype, n)
    # Re-assignment on one 16-bit table (each table's neighbour gap is 2^32 distances: one is enough here).
    g = torch.Generator().manual_seed(4)
    one = vq.FrozenCodes.from_codes(vq.Site(vq.Codebook(dim=2, bits=16)), (8, 4),
                                    {"codes": torch.randint(32768, 65536, (16,), generator=g),
                                     "codebook": torch.randn(65536, 2, generator=g), "row_scales": torch.ones(8)})
    codes, counts = vq.reassign(one, torch.randn(8, 4, generator=g), alpha=50.0, cap=1.0)
    assert codes.dtype == torch.int16 and sum(counts["switched"]) > 0
    moved = vq._index(codes)
    assert int(moved.min()) >= 0 and int(moved.max()) < 65536


def test_a_tables_neighbour_gap_taken_in_blocks_is_the_gap_taken_whole(monkeypatch):
    book = torch.randn(300, 3, generator=torch.Generator().manual_seed(5))
    apart = (book[:, None] - book[None]).norm(dim=-1) + torch.eye(300) * 1e9
    whole = float(apart.min(-1).values.median())
    for elements in (1 << 24, 300 * 7, 1):  # one block, blocks of seven rows with a short last one, a row a block
        monkeypatch.setattr(vq, "_PICK_ELEMENTS", elements)
        assert vq._neighbour_gap(book) == pytest.approx(whole, rel=1e-6)


def test_codes_outside_the_grid_are_refused_when_given():
    q, unsigned = _sixteen_bit()
    site, base = q.site, {"codebook": q.codebook.detach(), "row_scales": q.row_scales.detach()}
    for bad, why in ((unsigned + 32768, "0-65535"), (unsigned - 65536, "0-65535"), (unsigned.float(), "integers")):
        with pytest.raises(ValueError, match=why):
            vq.FrozenCodes.from_codes(site, (2, 8, 4), {"codes": bad, **base})
    kept = vq.FrozenCodes.from_codes(site, (2, 8, 4), {"codes": q.codes.clone(), **base})  # int16 as kept: taken
    assert torch.equal(kept.codes, q.codes)
    with pytest.raises(ValueError, match="0-63"):
        vq.FrozenCodes.from_codes(vq.Site(vq.Codebook(dim=2, bits=6)), (8, 4),
                                  {"codes": torch.full((16,), 64), "codebook": torch.zeros(64, 2),
                                   "row_scales": torch.ones(8)})


@pytest.mark.parametrize("site,shape", [(vq.Site(VEC, ROT), (8, 64)),
                                        (vq.Site(VEC, vq.Rotation(32, per_expert=True)), (3, 8, 64)),
                                        (vq.Site(VEC, vq.Rotation(32, trainable=False), F16), (3, 8, 64))],
                         ids=["rotated", "per-expert", "fixed-rotation-f16"])
def test_a_rotated_bf16_decode_is_the_fp32_decode_to_bf16_precision(site, shape):
    """With a rotation the stored weight is rounded once and the rotation applied in bfloat16: the weight and the
    gradients are the fp32 decode's to bfloat16's precision, not to the bit."""
    q = _scattered(site, shape)
    with torch.no_grad():
        wide, narrow = q(), q(torch.bfloat16)
    assert narrow.dtype == torch.bfloat16
    assert float((narrow.float() - wide).abs().max()) <= 2 ** -6 * float(wide.abs().max())
    upstream = _w(*shape, seed=9).to(torch.bfloat16).float()

    def grads(dtype):
        q.zero_grad(set_to_none=True)
        (q(dtype).float() * upstream).sum().backward()
        return {n: p.grad.clone() for n, p in q.named_parameters()}

    wanted, got = grads(torch.float32), grads(torch.bfloat16)
    assert wanted.keys() == got.keys()
    for n in wanted:
        assert got[n].dtype == torch.float32, n
        torch.testing.assert_close(got[n], wanted[n], rtol=0, atol=2 ** -5 * float(wanted[n].abs().max()))


def test_a_bf16_decode_keeps_nothing_for_the_backward_but_the_weight_it_gives():
    from torch.profiler import record_function

    from kilearn.cli import vq_memory

    shape = (16, 256, 512)
    weights = 16 * 256 * 512
    kept = {}
    for dtype in (torch.float32, torch.bfloat16):
        q = vq.FrozenCodes(vq.Site(VEC), shape)  # parameters that train: the decode keeps what their gradient needs
        held = []

        def one():
            with record_function("decode"):
                held.append(q(dtype))

        kept[dtype] = vq_memory.traced(one, ("decode",))["decode"]["kept_bytes"]
        held.clear()
    assert 2 * weights <= kept[torch.bfloat16] < 2 * weights + 4096  # the bf16 weight, and nothing else
    assert kept[torch.float32] >= 2.5 * 4 * weights  # the fp32 decode keeps an index and a copy beside its weight


def test_a_moe_model_trains_on_bf16_decoded_experts_with_and_without_recompute(tmp_path):
    """The shrunk release, experts held and decoded in bfloat16: a step's loss and gradients are the fp32 decode's
    to bfloat16's precision, a layer that recomputes gives the kept forward's gradients up to float32 rounding, the
    collected dense gradient is fp32, and the setting is no part of a checkpoint or of the export."""
    from kilearn import checkpoint as ck

    experts = vq.SiteMap({p: s for p, s in QWEN4_SITES.sites.items() if "experts" in p})
    ids = torch.randint(0, 256, (2, 12), generator=torch.Generator().manual_seed(0))
    seen, models = {}, {}
    for mode in ("fp32", "bf16", "bf16-recomputed"):
        (tmp_path / mode).mkdir()
        model = _qwen4(tmp_path / mode)
        vq.install(model, experts)
        if mode != "fp32":
            names = vq.decode_in(model, torch.bfloat16)
            assert names == tuple(sorted(vq.frozen(model))) and names
        model.requires_grad_(False)
        for group in vq.trained_names(model).values():
            for n in group:
                model.get_parameter(n).requires_grad_(True)
        model.train()
        if mode == "bf16-recomputed":
            assert km.recompute_layers(model) == model.config.num_hidden_layers
        for q in vq.frozen(model).values():
            q.collect()
        logits = model(ids).logits
        loss = nn.functional.cross_entropy(logits[:, :-1].flatten(0, 1), ids[:, 1:].flatten())
        loss.backward()
        seen[mode] = float(loss), {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
        assert all(q.collected()[0].dtype == torch.float32 and q.collected()[1] == 1 for q in vq.frozen(model).values())
        models[mode] = model
    (wide, wanted), (narrow, got), (again, same) = seen["fp32"], seen["bf16"], seen["bf16-recomputed"]
    assert abs(narrow - wide) <= 1e-2 * abs(wide)
    assert wanted.keys() == got.keys() == same.keys() and wanted
    for n in wanted:
        assert got[n].dtype == torch.float32, n
        cosine = float(nn.functional.cosine_similarity(got[n].flatten(), wanted[n].flatten(), dim=0))
        assert cosine > 0.99, (n, cosine)
        torch.testing.assert_close(same[n], got[n], rtol=1e-5, atol=1e-5 * float(got[n].abs().max()))

    # Refusals: another dtype, an affine parameter, a name not held; an affine decode in bfloat16.
    bf16 = models["bf16"]
    with pytest.raises(ValueError, match="decodes in one of"):
        vq.decode_in(bf16, torch.float16)
    with pytest.raises(ValueError, match="not held"):
        vq.decode_in(bf16, torch.bfloat16, names=["model.layers.0.mlp.gate.weight"])
    with pytest.raises(ValueError, match="built for a codebook grid"):
        vq.FrozenCodes.fit(_w(8, 64), vq.Site(AFF)).stored(torch.bfloat16)

    # Not part of a checkpoint: a load decodes in fp32. The export decodes in fp32 whatever the training did.
    bf16.zero_grad(set_to_none=True)
    ck.save(bf16, tmp_path / "held", precision="fp32", frozen_codes=experts.to_record())
    loaded, _ = ck.load(tmp_path / "held")
    assert all(q.decode_dtype == torch.float32 for q in vq.frozen(loaded).values())
    vq.to_plain(bf16)
    vq.to_plain(models["fp32"])
    plain, reference = km.stored_state(bf16), km.stored_state(models["fp32"])
    assert plain.keys() == reference.keys() and all(torch.equal(plain[n], reference[n]) for n in plain)


def test_held_weights_are_decoded_in_the_dtype_the_forward_decodes_in(tmp_path):
    """A model set to decode in bf16 (`decode_in`) whose layers run in fp32: the weight a hold keeps is the bf16 decode, as
    the forward makes it, so the logits are the plain forward's to the bit. Negative control: an fp32 decode, which is
    what a hold that ignored the setting would keep, gives others."""
    model, ids = _held_qwen4(tmp_path)
    with torch.no_grad():
        in_fp32 = model(ids).logits
        narrow = vq.decode_in(model, torch.bfloat16)
        plain = model(ids).logits
        assert narrow and not torch.equal(plain, in_fp32)
        with vq.hold_decoded(model):
            for name in narrow:
                weight = getattr(*vq._owner(model, name))
                assert weight.dtype == torch.float32 and torch.equal(weight, weight.to(torch.bfloat16).float())
            assert torch.equal(model(ids).logits, plain)


@pytest.mark.parametrize("hold", ["a block", "for good"])
def test_a_hold_that_fails_part_way_lets_go_of_what_it_had_decoded(tmp_path, monkeypatch, hold):
    """A decode that fails in the middle of `hold_decoded` or `keep_decoded` (a card out of memory) leaves the model as it
    was: every weight the call had decoded is let go, and the next forward reads the trained parts as they are then.
    What was kept before the call stays kept. Before, the decoded weights stayed for good and later forwards read
    them, whatever the parts had become."""
    model, ids = _held_qwen4(tmp_path)
    held, first = vq.frozen(model), model.model.layers[0]
    early = vq.keep_decoded(first)
    assert 0 < early < len(held) - 3
    calls, real = [], vq.FrozenCodes.forward

    def failing(self, dtype=None):
        calls.append(self)
        if len(calls) == 4:
            raise MemoryError("the fourth decode")
        return real(self, dtype)

    with monkeypatch.context() as patch, pytest.raises(MemoryError, match="the fourth decode"):
        patch.setattr(vq.FrozenCodes, "forward", failing)
        if hold == "a block":
            with vq.hold_decoded(model):
                raise AssertionError("the hold failed, so its block does not run")
        vq.keep_decoded(model)
    assert len(calls) == 4
    kept = {f"{path}.{attr}" for path, owner in model.named_modules() for attr in owner.__dict__.get(vq._KEPT, {})}
    assert kept == {f"model.layers.0.{name}" for name in vq.frozen(first)} and len(kept) == early
    assert all(owner.__dict__.get(vq._KEPT) != {} for owner in model.modules())  # and no empty record either
    for name in held:
        owner, attr = vq._owner(model, name)
        assert (getattr(owner, attr).device.type == "meta") == (name not in kept)
    with torch.no_grad():
        before = model(ids).logits
        for q in calls[:3]:  # decoded by the call that failed
            (q.codebook if hasattr(q, "codebook") else q.affine_scales).mul_(1.5)
        assert not torch.equal(model(ids).logits, before)


def test_held_weights_are_decoded_once_and_read_by_every_forward_until_let_go(tmp_path, monkeypatch):
    """`hold_decoded` decodes each held parameter once, as its forward does, and every forward in the block reads it: the
    logits are the plain forward's to the bit, with no decode a forward. When the block ends the placeholders are
    back and a change to a trained part is what the next forward reads. In bf16 the kept weight is the forward's
    weight rounded once, as a bf16 product rounds it. `keep_decoded` keeps them for the model's life, and a model so
    held still goes back to plain parameters (`to_plain`) with the same logits."""
    model, ids = _held_qwen4(tmp_path)
    held = vq.frozen(model)
    with torch.no_grad():
        plain = model(ids).logits
    calls, real = [], vq.FrozenCodes.forward
    monkeypatch.setattr(vq.FrozenCodes, "forward", lambda self, dtype=None: calls.append(1) or real(self, dtype))
    with torch.no_grad(), vq.hold_decoded(model):
        assert len(calls) == len(held)
        first, second = model(ids).logits, model(ids).logits
    assert len(calls) == len(held) and torch.equal(first, plain) and torch.equal(second, plain)
    monkeypatch.undo()
    owner, attr = vq._owner(model, sorted(held)[0])
    assert getattr(owner, attr).device.type == "meta" and vq._KEPT not in owner.__dict__
    with vq.hold_decoded(model, torch.bfloat16):
        assert getattr(owner, attr).dtype == torch.bfloat16
        assert torch.equal(getattr(owner, attr), held[sorted(held)[0]]().detach().to(torch.bfloat16))
    q = held[next(n for n in sorted(held) if ".experts." in n)]
    with torch.no_grad():
        q.codebook.mul_(1.5)
        changed = model(ids).logits
    assert not torch.equal(changed, plain)
    assert vq.keep_decoded(model) == len(held)
    with torch.no_grad(), vq.hold_decoded(model):  # nothing more to keep, and nothing let go after it
        assert torch.equal(model(ids).logits, changed)
    assert getattr(owner, attr).device.type != "meta"
    vq.to_plain(model)
    with torch.no_grad():
        assert torch.equal(model(ids).logits, changed)
