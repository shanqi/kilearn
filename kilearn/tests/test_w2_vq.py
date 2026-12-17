"""T0: frozen-code grids (`kilearn.w2.vq`): the affine and codebook grids decode as stated, the rotation reads an
input as the two-bit transform does while its angles are zero, gradients reach exactly the trained parts, the site
map refuses what it does not select, and a mixture-of-experts model trains on held experts through its own forward."""

import json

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
