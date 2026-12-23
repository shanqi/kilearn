"""T0: the hard two-bit forward on one linear, trained through the loop (kilearn/w2/hard.py, layer.py; the precision
spec, "Two-bit weights"). The linear is the one the architecture declares (onboard.W2_LINEARS); the two contracts are
the two input bases. Predictions come from plain models and hand formulas, never from the module under test."""

import copy
import math
import struct

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn

from kilearn import adapters as ka
from kilearn import checkpoint as ck
from kilearn import data as kd
from kilearn import loop
from kilearn import model as km
from kilearn import onboard
from kilearn import params as kp
from kilearn import signals as ks
from kilearn import w2

from kilearn.testing import sequences, tiny_config

pytestmark = pytest.mark.t0

SITE = "model.layers.0.mlp.down_proj"  # one of the declared linears of the tiny model: 32 rows × 64 inputs, two groups a row
SCALES = f"{SITE}.w2_rho"
CONTRACTS = ("w2-fp32", "w2-h32-fp32")
CE = [ks.CrossEntropy()]


def _batch():
    return next(kd.TokenStream(sequences(64), seq_len=16, batch_size=8, seed=0))


def _loss(model, precision) -> float:
    batch = _batch()
    with torch.no_grad():
        logprobs = loop.token_logprobs(model, batch, precision=precision)
    return float((-logprobs.double() * batch.loss_mask).sum() / batch.loss_mask.sum())


def _install(model, precision) -> kp.Subset:
    """The run's graph, and the parameter choice of these tests: every declared linear on the grid, and the scales
    of one of them training."""
    w2.install(model, onboard.w2_linears(model, precision), kp.contract(precision).w2)
    return kp.Subset((SCALES,))


def _original_basis(site) -> torch.Tensor:
    """A two-bit linear's decoded weight, taken back to the basis and width of the nn.Linear it replaced."""
    hard = w2.decode(w2.export(site))
    hard = hard if site.block is None else w2.signed_fwht_inverse(hard, site.w2_signs, site.block)
    return hard[:, :site.in_features]


def _plain(pretrained, model):
    """A plain copy of the model: every nn.Linear holds the decoded weight of the two-bit linear at its place."""
    plain = copy.deepcopy(pretrained)
    with torch.no_grad():
        for name, site in w2.linears(model).items():
            plain.get_submodule(name).weight.copy_(_original_basis(site))
    return plain


@pytest.fixture(scope="module")
def pretrained():
    """The tiny model after 60 SFT steps on one batch (fp32 loss 0.309): a model whose weights mean something, so
    that what the two-bit linear does to them shows in the loss. Tests copy it; none changes it."""
    model = km.build(tiny_config(), seed=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    loop.train(model, kp.Full(), iter(_batch, None), CE, "fp32", optimizer=optimizer, steps=60)
    model.zero_grad(set_to_none=True)
    return model


def _state(model) -> dict[str, torch.Tensor]:
    return {n: t.detach().clone() for n, t in km.stored_state(model).items()}


# --- the forward and its gradients, on bare groups -------------------------------------------------------------


def test_the_hard_forward_and_both_gradients_are_the_reference_values():
    """One group holding every rounding and clipping boundary at scale 1: −3 … 4 in steps of 1."""
    w = torch.tensor([[-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0] * 4], requires_grad=True)
    init, rho = torch.ones(1, 1), torch.zeros(1, 1, requires_grad=True)
    codes = torch.tensor([[0, 1, 1, 2, 2, 3, 3, 3] * 4], dtype=torch.uint8)  # ties to the upper level
    decoded = 2.0 * codes.float() - 3.0
    hard = w2.hard_w2(w, init, rho)
    assert torch.equal(hard.detach(), decoded)
    hard.sum().backward()
    inside = (w.detach().abs() < 3.0).float()  # the clipping boundary 3 is exclusive: ±3 and 4 get no gradient
    assert torch.equal(w.grad, inside)
    assert torch.equal(rho.grad, (decoded - inside * w.detach()).sum(dim=1, keepdim=True))
    # Frozen codes: the master is out of the graph, and the scale derivative is exactly the level.
    w.grad, rho.grad = None, None
    w2.hard_w2(w, init, rho, frozen_ids=codes).sum().backward()
    assert w.grad is None and torch.equal(rho.grad, decoded.sum(dim=1, keepdim=True))


def test_the_forward_holds_the_fp16_scale_and_the_cast_passes_the_gradient():
    w = torch.tensor([[-3.0, -1.0, 1.0, 3.0] * 8])
    for delta in (1e-4, 0.01, 0.3):
        rho = torch.full((1, 1), delta, requires_grad=True)
        deployed = struct.unpack("<e", struct.pack("<e", math.exp(delta)))[0]  # what an export would store
        hard = w2.hard_w2(w, torch.ones(1, 1), rho)
        assert set(hard.detach().unique().tolist()) <= {-3 * deployed, -deployed, deployed, 3 * deployed}
        (hard * w).sum().backward()
        assert float(rho.grad) > 0  # the cast passes the gradient on
    # 1e-4 is below FP16's resolution at 1 (2^-10): the forward still holds exactly 1.0, where the uncast scale
    # would not. The weights then sit on the grid: the inner lanes give q − z = 0, the outer ones are not inside
    # and give q = ±3, so d(Σ ŵ·w)/ds = 8 × (3·3 + 3·3) = 144 — times ∂s/∂ρ, which is the scale before its cast.
    assert struct.unpack("<e", struct.pack("<e", math.exp(1e-4)))[0] == 1.0 != math.exp(1e-4)
    rho = torch.full((1, 1), 1e-4, requires_grad=True)
    (w2.hard_w2(w, torch.ones(1, 1), rho) * w).sum().backward()
    assert float(rho.grad) == pytest.approx(144 * math.exp(1e-4), rel=1e-6) and float(rho.grad) != 144.0
    # The scale is held to the FP16 range: never zero, never infinite.
    for delta, bound in ((-100.0, w2.FP16_TINY), (100.0, w2.FP16_MAX)):
        hard = w2.hard_w2(torch.full((1, 32), bound), torch.ones(1, 1), torch.full((1, 1), delta))
        assert hard.unique().tolist() == [bound]


def test_the_hard_forward_refuses_what_it_does_not_define():
    w, one, zero = torch.ones(2, 32), torch.ones(2, 1), torch.zeros(2, 1)
    with pytest.raises(ValueError, match="32"):
        w2.hard_w2(torch.ones(2, 16), one, zero)
    with pytest.raises(ValueError, match="one scale"):
        w2.hard_w2(w, torch.ones(2), zero)
    with pytest.raises(ValueError, match="fp32"):
        w2.hard_w2(w.double(), one, zero)
    for bad in (0.0, -1.0, math.inf, math.nan):
        with pytest.raises(ValueError, match="structurally zero"):
            w2.hard_w2(w, torch.tensor([[1.0], [bad]]), zero)
    with pytest.raises(ValueError, match="0 through 3"):
        w2.hard_w2(w, one, zero, frozen_ids=torch.full((2, 32), 4))
    with pytest.raises(ValueError, match="integer codes"):
        w2.hard_w2(w, one, zero, frozen_ids=torch.ones(2, 32))


# --- one linear, on its own ------------------------------------------------------------------------------------


@pytest.mark.parametrize("in_features", [64, 40])
@pytest.mark.parametrize("scheme", [w2.IDENTITY, w2.H32], ids=["identity", "h32"])
def test_the_hard_forward_is_the_plain_linear_holding_the_decoded_weight(scheme, in_features):
    """What the module computes is F.linear with the decoded weight taken back to the original basis — at a width
    of 40 too, where the padded lanes are stored and, under the transform, mixed in. fp32 against fp32 on outputs
    of order 1: measured 1e-6 apart at most, held to 1e-5; the rounding it must not be confused with moves the
    outputs by 0.4 or more."""
    torch.manual_seed(0)
    base = nn.Linear(in_features, 5)
    original = base.weight.detach().clone()
    width = w2.padded_width(in_features)
    signs = w2.seeded_signs(width, 3) if scheme.block else None
    module = w2.W2Linear(base, scheme, signs)
    assert tuple(module.weight.shape) == (5, width) and tuple(module.w2_rho.shape) == (5, width // 32)
    assert module.bias is base.bias
    if signs is None and width == in_features:
        assert module.weight is base.weight  # the master is the original parameter, under its own name
    elif signs is not None:  # rotated once, when the module is made
        assert torch.equal(module.weight, w2.signed_fwht(w2.zero_extend(original), signs))
    x = torch.randn(4, 7, in_features, generator=torch.Generator().manual_seed(1))
    packed = w2.export(module)
    assert tuple(packed.codes.shape) == (5, width // 16) and tuple(packed.scales.shape) == (5, width // 32)
    hard = w2.decode(packed)
    assert torch.equal(hard, module.hard_weight())
    in_original_basis = (hard if signs is None else w2.signed_fwht_inverse(hard, signs))[:, :in_features]
    out = module(x)
    assert float((out - F.linear(x, in_original_basis, base.bias)).abs().max()) < 1e-5
    assert torch.equal(out, w2.linear(x, packed, signs, base.bias))  # the loader's computation, to the bit
    assert float((out - F.linear(x, original, base.bias)).abs().max()) > 0.1  # and the weight really was rounded
    if signs is not None:  # negative control: signs after the mixing on the activation, against this weight
        wrong = F.linear(w2.signed_fwht_inverse(w2.zero_extend(x), signs), hard, base.bias)
        assert float((out - wrong).abs().max()) > 1e-2
    else:  # without a transform the extension lanes hold code 2 and meet a zero activation
        ids = w2.unpack_codes(packed.codes.unflatten(1, (-1, 2))).flatten(1)
        assert ids[:, in_features:].eq(2).all()


def test_a_structurally_zero_group_decodes_to_zero_and_its_scale_does_not_train():
    torch.manual_seed(0)
    base = nn.Linear(64, 3, bias=False)
    with torch.no_grad():
        base.weight[1, :32] = 0.0
    module = w2.W2Linear(base, w2.IDENTITY)
    assert module.w2_init_scale[1, 0] == 0 and int((module.w2_init_scale > 0).sum()) == 5
    assert module.scales()[1, 0] == 0 and not module.hard_weight()[1, :32].any()
    out = module(torch.randn(2, 64, generator=torch.Generator().manual_seed(1)))
    assert torch.isfinite(out).all()
    (out ** 2).sum().backward()
    assert torch.isfinite(module.w2_rho.grad).all() and module.w2_rho.grad[1, 0] == 0
    assert int(module.w2_rho.grad.count_nonzero()) == 5  # exactly the active groups
    packed = w2.export(module)
    assert packed.scales[1, 0] == 0 and packed.codes[1, :2].tolist() == [0xAAAAAAAA, 0xAAAAAAAA]


def test_install_resolves_everything_before_it_changes_anything(model):
    before = dict(model.named_modules())
    for names, error, match in (((SITE, "model.layers.9.mlp.down_proj"), KeyError, "not an nn.Linear"),
                                ((SITE, "model.norm"), KeyError, "not an nn.Linear"),
                                ((SITE, SITE), ValueError, "unique"), ((), ValueError, "unique")):
        with pytest.raises(error, match=match):
            w2.install(model, names, w2.IDENTITY)
    with pytest.raises(TypeError, match="w2.Scheme"):
        w2.install(model, (SITE,), "identity")
    for bad in ({"transform": "hadamard"}, {"transform": "signed-fwht48"}, {"grid": "w3"}, {"shared_signs": True}):
        with pytest.raises(ValueError, match="unknown transform|power of two|unknown grid|shared signs"):
            w2.Scheme(**bad)
    assert dict(model.named_modules()).keys() == before.keys() and model.get_submodule(SITE) is before[SITE]
    assert w2.install(model, (SITE,), w2.IDENTITY) == (SCALES,)
    with pytest.raises(KeyError, match="already replaced"):
        w2.install(model, (SITE,), w2.IDENTITY)
    with pytest.raises(ValueError, match="fp32 master"):
        w2.W2Linear(nn.Linear(32, 2).to(torch.bfloat16), w2.IDENTITY)
    with pytest.raises(ValueError, match="one sign per padded"):
        w2.W2Linear(nn.Linear(32, 2), w2.H32)
    with pytest.raises(ValueError, match="one sign per padded"):
        w2.W2Linear(nn.Linear(32, 2), w2.IDENTITY, w2.seeded_signs(32, 0))


def test_the_signs_of_a_site_depend_on_the_seed_and_its_name_alone(config):
    one, two = km.build(config, seed=0), km.build(config, seed=0)
    w2.install(one, (SITE,), w2.H32, seed=4)
    w2.install(two, ("model.layers.1.mlp.down_proj", SITE), w2.H32, seed=4)
    assert torch.equal(one.get_submodule(SITE).w2_signs, two.get_submodule(SITE).w2_signs)
    assert not torch.equal(two.get_submodule(SITE).w2_signs, two.get_submodule("model.layers.1.mlp.down_proj").w2_signs)
    other = km.build(config, seed=0)
    w2.install(other, (SITE,), w2.H32, seed=5)
    assert not torch.equal(one.get_submodule(SITE).w2_signs, other.get_submodule(SITE).w2_signs)


# --- the contract ----------------------------------------------------------------------------------------------


def test_a_two_bit_linear_and_its_contract_name_each_other(config):
    """A two-bit linear rounds its weight under any name. So the name must be its own: a plain contract on a model
    that carries one, a w2 contract on a model that carries none, or the other basis, is refused — at a run's start
    and in every scorer."""
    plain, identity, rotated = (km.build(config, seed=0) for _ in range(3))
    w2.install(identity, (SITE,), w2.IDENTITY)
    w2.install(rotated, (SITE,), w2.H32)
    batch = _batch()
    for model, precision, match in ((identity, "fp32", "has no two-bit weights"),
                                    (rotated, "bf16", "has no two-bit weights"),
                                    (plain, "w2-fp32", "holds two-bit linears"),
                                    (identity, "w2-h32-fp32", "'signed-fwht32' basis"),
                                    (rotated, "w2-fp32", "'identity' basis")):
        with pytest.raises(ValueError, match=match):
            kp.assert_realized(model, precision)
        with pytest.raises(ValueError, match=match):
            loop.token_logprobs(model, batch, precision=precision)
        with pytest.raises(ValueError, match=match):
            loop.start(model, kp.Full(), precision, torch.optim.SGD(model.parameters(), lr=0.1))
    assert torch.isfinite(loop.token_logprobs(identity, batch, precision="w2-fp32")).all()
    assert torch.isfinite(loop.token_logprobs(rotated, batch, precision="w2-h32-fp32")).all()


@pytest.mark.parametrize("precision", CONTRACTS)
def test_the_support_record_admits_exactly_the_declared_linears(config, precision, monkeypatch):
    """Every large projection of the tiny model — 3 linear-attention blocks × 6 and 1 full-attention block × 7 —
    and none of the small recurrent-control projections, nor the output head."""
    declared = onboard.w2_linears(km.build(config, seed=0), precision)
    assert len(declared) == 3 * 6 + 7 and SITE in declared
    assert not [n for n in declared if n.endswith(("in_proj_a", "in_proj_b", "lm_head"))]
    assert onboard.w2_linears(km.build(config, seed=0), "fp32") == ()
    scheme = kp.contract(precision).w2
    model = km.build(config, seed=0)
    w2.install(model, declared, scheme)
    assert onboard.w2_linears(model, precision) == declared  # the same names once they are installed
    assert onboard.require(model, precision)["w2"] == onboard.W2_LINEARS["Qwen3_5ForCausalLM"]
    for names in ((SITE,), declared[1:], (*declared, "model.layers.0.linear_attn.in_proj_a")):
        other = km.build(config, seed=0)
        w2.install(other, names, scheme)
        with pytest.raises(onboard.NotOnboarded, match="was gated with two-bit linears"):
            loop.start(other, kp.Subset(w2.scale_names(other)), precision, torch.optim.SGD(other.parameters(), lr=0.1))
    # A declaration that changed since the record was measured admits nothing; a declared kind of projection the
    # model does not have is refused, and so is an architecture with no declaration.
    monkeypatch.setitem(onboard.W2_LINEARS, "Qwen3_5ForCausalLM", {"mlp.down_proj": "another declaration"})
    with pytest.raises(onboard.NotOnboarded, match="two-bit linears changed"):
        onboard.require(model, precision)
    monkeypatch.setitem(onboard.W2_LINEARS, "Qwen3_5ForCausalLM", {"mlp.down_proj": "", "mlp.side_proj": ""})
    with pytest.raises(onboard.NotOnboarded, match="does not have"):
        onboard.w2_linears(model, precision)
    monkeypatch.delitem(onboard.W2_LINEARS, "Qwen3_5ForCausalLM")
    with pytest.raises(onboard.NotOnboarded, match="declares no two-bit linears"):
        onboard.w2_linears(model, precision)


def test_the_optimizer_is_built_after_the_install(config):
    """The scales are new parameters. An optimizer built before the install does not hold them, and the run refuses
    to start rather than train nothing."""
    model = km.build(config, seed=0)
    early = torch.optim.AdamW(model.parameters(), lr=1e-2)
    params = _install(model, "w2-fp32")
    with pytest.raises(ValueError, match="not in the optimizer"):
        loop.start(model, params, "w2-fp32", early)
    loop.start(model, params, "w2-fp32", torch.optim.AdamW([model.get_parameter(SCALES)], lr=1e-2))


def test_an_adapter_on_a_two_bit_linear_is_refused_not_skipped(config):
    """A two-bit linear is not an nn.Linear. A LoRA or bank target that names it would otherwise attach to every
    other linear of that name and leave this one out, without a word."""
    model = km.build(config, seed=0)
    w2.install(model, (SITE,), w2.IDENTITY)
    with pytest.raises(ValueError, match="two-bit linears"):
        ka.LoRA(("down_proj",), rank=2, alpha=4.0).apply(model)
    with pytest.raises(ValueError, match="two-bit linears"):
        ka.Bank(("down_proj",), (ka.Slot(rank=2, alpha=4.0, seed=0),)).apply(model)
    assert not ka.adapted_modules(model) and not ka.bank_modules(model)
    assert ka.LoRA(("q_proj",), rank=2, alpha=4.0).apply(model)  # a target that names no two-bit linear attaches


# --- trained through the loop ----------------------------------------------------------------------------------


@pytest.mark.parametrize("precision", CONTRACTS)
def test_groups_scales_and_gradients_are_counted(pretrained, precision):
    """25 linears of widths 32 and 64. A group is 32 inputs of one row, so a linear has out × in/32 groups and
    one scale each; under `Subset(scales)` exactly those train and each receives a gradient. Under scales and
    latents together the master receives the surrogate's gradient, which is zero exactly where a weight lies at
    or beyond three scales."""
    model = copy.deepcopy(pretrained)
    w2.install(model, onboard.w2_linears(model, precision), kp.contract(precision).w2)
    sites = w2.linears(model)
    params = kp.Subset(w2.scale_names(model))
    groups = {n: m.out_features * m.in_features // 32 for n, m in sites.items()}
    assert len(sites) == 25 and sum(groups.values()) == 1280 and groups[SITE] == 64
    assert all(m.w2_rho.numel() == groups[n] and int((m.w2_init_scale > 0).sum()) == groups[n] for n, m in sites.items())
    assert params.names == tuple(sorted(f"{n}.w2_rho" for n in sites)) and params.apply(model) == list(params.names)
    assert sorted(n for n, p in model.named_parameters() if p.requires_grad) == list(params.names)
    loop.step_loss(model, [_batch()], CE, params, precision)
    grads = {n: p.grad for n, p in model.named_parameters() if p.grad is not None}
    assert sorted(grads) == list(params.names)
    assert sum(int(g.count_nonzero()) for g in grads.values()) == 1280
    # Scales and latents: the stage after. The master's gradient is masked by the clipping boundary, nothing else.
    both = kp.Subset(w2.scale_names(model) + w2.latent_names(model))
    both.apply(model)
    model.zero_grad(set_to_none=True)
    loop.step_loss(model, [_batch()], CE, both, precision)
    assert sorted(n for n, p in model.named_parameters() if p.grad is not None) == sorted(both.names)
    site = sites[SITE]
    inside = (site.weight.detach().unflatten(1, (-1, 32)) / site.scales().detach()[..., None]).abs().flatten(1) < 3
    assert 0 < int((~inside).sum()) < inside.numel()  # both kinds of weight are present
    assert not site.weight.grad[~inside].any() and site.weight.grad[inside].all()
    assert int(site.w2_rho.grad.count_nonzero()) == 64


def _oracle(pretrained, model):
    """The site's decoded weight, and dL/d(that weight) in its stored basis — from a plain copy of the model whose
    nn.Linear holds the decoded weight in the original basis. Nothing here runs the two-bit module's forward."""
    site = model.get_submodule(SITE)
    hard = w2.decode(w2.export(site))
    signs = getattr(site, "w2_signs", None)
    plain = _plain(pretrained, model)
    linear = plain.get_submodule(SITE)
    loop.step_loss(plain, [_batch()], CE, kp.Full(), "fp32")
    gradient = linear.weight.grad  # in the original basis; W = Ŵ·Rᵀ, so dL/dŴ = (dL/dW)·R
    return hard, gradient if signs is None else w2.signed_fwht(gradient, signs)


def _inflated(pretrained, precision):
    """The designed state: every scale of one linear 32 times its fitted value. With every declared linear on
    the grid the loss is 0.35 (0.36 rotated); this takes it to 1.38 (1.33), and which way the scales should move
    is not in doubt."""
    model = copy.deepcopy(pretrained)
    params = _install(model, precision)
    with torch.no_grad():
        model.get_parameter(SCALES).fill_(math.log(32.0))
    return model, params


@pytest.mark.parametrize("inflate", [False, True])
@pytest.mark.parametrize("precision", CONTRACTS)
def test_the_scale_gradient_is_the_surrogate_computed_by_hand(pretrained, precision, inflate):
    """dL/dρ of a group = s_real · Σ_lanes dL/dŵ · (q − z·1[|z| < 3]), with dL/dŵ from the plain model.
    At the fitted scales and at the designed ones (32 times larger). The loop's gradient agrees to 6e-7 of the
    largest entry at worst (measured; fp32 sums of 32 terms on both sides); the bound is 1e-4 of it. The
    frozen-code derivative, s·Σ dL/dŵ·q, is another vector — off by 4% to 6% of the largest entry at the designed
    scales, where every weight is well inside, and by 93% to 156% at the fitted ones — so the comparison would
    catch the other surrogate."""
    model, params = _inflated(pretrained, precision) if inflate else (copy.deepcopy(pretrained), None)
    params = params or _install(model, precision)
    site = model.get_submodule(SITE)
    hard, gradient = _oracle(pretrained, model)
    loop.step_loss(model, [_batch()], CE, params, precision)
    s = site.scales().detach()[..., None]
    q, z = hard.unflatten(1, (-1, 32)) / s, site.weight.detach().unflatten(1, (-1, 32)) / s
    real = site.w2_init_scale * site.w2_rho.detach().exp()  # ∂s/∂ρ is the scale before its cast
    by_hand = real * (gradient.unflatten(1, (-1, 32)) * (q - (z.abs() < 3) * z)).sum(-1)
    frozen = real * (gradient.unflatten(1, (-1, 32)) * q).sum(-1)
    largest = float(by_hand.abs().max())
    assert float((site.w2_rho.grad - by_hand).abs().max()) < 1e-4 * largest
    assert float((site.w2_rho.grad - frozen).abs().max()) > 1e-2 * largest


@pytest.mark.parametrize("precision", CONTRACTS)
def test_a_designed_scale_update_moves_the_loss_as_predicted_and_nothing_else_moves(pretrained, precision):
    """From scales 32 times too large, one SGD step on the scales through the loop.

    Predicted without the module: ΔL ≈ Σ dL/dŵ · Δŵ, the plain model's gradient against the change in the decoded
    weight. Measured: descent −0.0231 predicted and −0.0232 found (rotated: −0.0266, −0.0264), 94% (92%) of the
    scales moving down; ascent +0.0238 and +0.0237 (+0.0278, +0.0280). The prediction leaves out curvature, 0.7%
    of the change at most here; the bound is 5%, and a step in the wrong direction is 200% away.
    """
    for maximize in (False, True):
        model, params = _inflated(pretrained, precision)
        site = model.get_submodule(SITE)
        optimizer = torch.optim.SGD([site.w2_rho], lr=1.0, maximize=maximize)
        run = loop.start(model, params, precision, optimizer)
        before, state = _loss(model, precision), _state(model)
        hard, gradient = _oracle(pretrained, model)
        metrics = loop.step(model, run, [_batch()], CE, optimizer)
        assert metrics.loss["ce"] == pytest.approx(before, abs=1e-6)  # the step reports the loss it started from
        after, moved = _loss(model, precision), _state(model)
        predicted = float((gradient * (w2.decode(w2.export(site)) - hard)).sum())
        assert (predicted > 0.01) if maximize else (predicted < -0.01)
        assert abs((after - before) - predicted) < 0.05 * abs(predicted)
        down = float((moved[SCALES] < state[SCALES]).float().mean())
        assert (down < 0.1) if maximize else (down > 0.9)  # the scales come down, toward where they were fitted
        # Protected: the master, the initial scales, the signs and every other tensor of the model, to the bit.
        assert [n for n in state if not torch.equal(state[n], moved[n])] == [SCALES]
        assert [n for n, p in model.named_parameters() if p.grad is not None] == [SCALES]


@pytest.mark.parametrize("precision", CONTRACTS)
def test_an_update_below_fp16_resolution_changes_the_parameter_and_not_the_forward(pretrained, precision):
    """The forward holds the FP16 scale. Every scale here starts on an FP16 value (32 times its fitted one), so a
    step that moves log s by 4e-6 at most — half an FP16 step is 2.4e-4 of the scale at least — moves the fp32
    parameter and rounds back to the same deployed scale: the loss is exactly where it was. A scale's learning
    rate has to clear that step; this is what it looks like when it does not."""
    model, params = _inflated(pretrained, precision)
    site = model.get_submodule(SITE)
    optimizer = torch.optim.SGD([site.w2_rho], lr=1e-4)
    run = loop.start(model, params, precision, optimizer)
    before, rho, scales = _loss(model, precision), site.w2_rho.detach().clone(), w2.export(site).scales
    loop.step(model, run, [_batch()], CE, optimizer)
    change = (site.w2_rho.detach() - rho).abs()
    assert 0 < float(change.max()) < 1e-5 and int(change.count_nonzero()) > 32  # most scales' parameters moved
    assert torch.equal(w2.export(site).scales, scales) and _loss(model, precision) == before


def _train(model, params, precision, optimizer, steps, start=0, position=0):
    data = kd.TokenStream(sequences(64), seq_len=16, batch_size=4, seed=3, start=position)
    metrics = loop.train(model, params, data, CE, precision, optimizer=optimizer, steps=steps, start_step=start)
    return data.position, metrics


def _scale_optimizer(model):
    return torch.optim.AdamW([model.get_parameter(SCALES)], lr=0.05, weight_decay=0.0)  # no decay on a scale


@pytest.mark.parametrize("precision", CONTRACTS)
def test_the_trained_projection_is_a_fresh_reload_of_its_exported_bytes(pretrained, precision):
    """Three steps on the scales, then the projection leaves as bytes: ten per group in the reference order, and
    the sign bits. Read back with nothing but those bytes and the two shape numbers, it is the trained forward."""
    model = copy.deepcopy(pretrained)
    params = _install(model, precision)
    site = model.get_submodule(SITE)
    untrained = w2.to_bytes(w2.export(site))
    _train(model, params, precision, _scale_optimizer(model), steps=3)
    payload = w2.to_bytes(w2.export(site))
    signs = getattr(site, "w2_signs", None)
    sign_bytes = None if signs is None else w2.pack_signs(signs)
    assert len(payload) == 64 * 10 and (sign_bytes is None or len(sign_bytes) == 8)
    # Training moved every scale off its fitted value, so this is the trained projection and not the initial one.
    assert payload != untrained
    assert int((w2.from_bytes(payload, 32, 64).scales.float() != site.w2_init_scale).sum()) == 64

    reloaded = w2.from_bytes(payload, 32, 64)
    reloaded_signs = None if sign_bytes is None else w2.unpack_signs(sign_bytes, 64)
    weight = w2.decode(reloaded)
    assert torch.equal(weight, site.hard_weight().detach())
    # The plain-Python reference decodes the same ten-byte groups to the same values.
    reference = [w2.unpack_group(payload[i:i + 10]) for i in range(0, len(payload), 10)]
    assert torch.equal(weight.double(), torch.tensor(reference, dtype=torch.float64).reshape(32, 64))
    x = torch.randn(3, 5, 64, generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        assert torch.equal(w2.linear(x, reloaded, reloaded_signs), site(x))
    # Negative controls: one flipped code bit, or the next FP16 scale, is another projection.
    for position, flip in ((0, 0x01), (9, 0x01)):
        damaged = bytearray(payload)
        damaged[position] ^= flip
        assert not torch.equal(w2.decode(w2.from_bytes(bytes(damaged), 32, 64)), weight)
    # Inside the model: a plain nn.Linear holding the reloaded weight in the original basis scores the same.
    plain = _plain(pretrained, model)
    with torch.no_grad():
        plain.get_submodule(SITE).weight.copy_(weight if signs is None else w2.signed_fwht_inverse(weight, reloaded_signs))
    batch = _batch()
    with torch.no_grad():
        gap = (loop.token_logprobs(model, batch, precision=precision) - loop.token_logprobs(plain, batch)).abs().max()
    # Measured: equal without a transform, 1e-6 apart with one (the rotation is done on the other side of the
    # product). Held to 1e-4; the rounding itself moved these logprobs by 0.9.
    assert float(gap) < 1e-4
    with torch.no_grad():
        assert float((loop.token_logprobs(model, batch, precision=precision)
                      - loop.token_logprobs(pretrained, batch)).abs().max()) > 0.05


def _optimizer_tensors(optimizer):
    return [v for state in optimizer.state_dict()["state"].values() for v in state.values() if isinstance(v, torch.Tensor)]


@pytest.mark.parametrize("precision", CONTRACTS)
def test_two_steps_equal_one_step_a_save_a_reload_and_one_step(pretrained, precision, tmp_path):
    whole = copy.deepcopy(pretrained)
    whole_optimizer = _scale_optimizer(whole) if _install(whole, precision) else None
    _train(whole, kp.Subset((SCALES,)), precision, whole_optimizer, steps=2)

    split = copy.deepcopy(pretrained)
    params = _install(split, precision)
    optimizer = _scale_optimizer(split)
    position, _ = _train(split, params, precision, optimizer, steps=1)
    artifact = tmp_path / "checkpoint"
    manifest = ck.save(split, artifact, precision=precision, step=1, trainable=list(params.names),
                       train_state={"optimizer": optimizer.state_dict(), "data_position": position, "step": 1})
    assert manifest["precision"] == precision and manifest["lineage"]["trainable"] == [SCALES]
    assert ck.verify(artifact, mode="full")["digest"] == manifest["digest"]

    def resume(restore_optimizer: bool):
        model, loaded = ck.load(artifact)
        site = model.get_submodule(SITE)
        assert loaded["digest"] == manifest["digest"]
        assert type(site) is w2.W2Linear and site.scheme == kp.contract(precision).w2
        assert all(torch.equal(t, km.stored_state(split)[n]) for n, t in km.stored_state(model).items())
        state = ck.load_train_state(artifact)
        resumed_params = kp.Subset((SCALES,))
        resumed_optimizer = _scale_optimizer(model)  # after the load rebuilt the graph: it holds the loaded scales
        if restore_optimizer:
            resumed_optimizer.load_state_dict(state["optimizer"])
        _train(model, resumed_params, precision, resumed_optimizer, steps=1, start=state["step"],
               position=state["data_position"])
        return model, resumed_optimizer

    resumed, resumed_optimizer = resume(restore_optimizer=True)
    expected = km.stored_state(whole)
    assert km.stored_state(resumed).keys() == expected.keys()
    assert [n for n, t in km.stored_state(resumed).items() if not torch.equal(t, expected[n])] == []
    moments, resumed_moments = _optimizer_tensors(whole_optimizer), _optimizer_tensors(resumed_optimizer)
    assert len(moments) == 3 and all(torch.equal(a, b) for a, b in zip(moments, resumed_moments))  # step, m, v
    assert whole_optimizer.state_dict()["param_groups"] == resumed_optimizer.state_dict()["param_groups"]
    # Negative control: without the optimizer's state the second step is another step.
    cold, _ = resume(restore_optimizer=False)
    assert not torch.equal(cold.get_parameter(SCALES), whole.get_parameter(SCALES))


@pytest.mark.parametrize("precision", CONTRACTS)
def test_an_artifact_is_saved_and_loaded_as_the_graph_it_was_trained_as(pretrained, precision, tmp_path):
    model = copy.deepcopy(pretrained)
    _install(model, precision)
    with pytest.raises(ValueError, match="has no two-bit weights"):
        ck.save(model, tmp_path / "wrong-name", precision="fp32")  # a two-bit forward recorded as fp32
    assert not (tmp_path / "wrong-name").exists()
    ck.save(model, tmp_path / "checkpoint", precision=precision)
    tensors = load_file(str(tmp_path / "checkpoint" / ck.WEIGHTS_FILE))
    extra = {f"{n}.{t}" for n in w2.linears(model)
             for t in ("w2_rho", "w2_init_scale") + (("w2_signs",) if precision == "w2-h32-fp32" else ())}
    assert tensors.keys() - km.stored_state(pretrained).keys() == extra and len(extra) in (50, 75)
    # Negative control: the plain graph cannot take these tensors, so a load that skipped the rebuild would raise.
    with pytest.raises(km.StrictLoadError, match="w2_rho"):
        km.load_state_strict(km.build(tiny_config(), seed=0), tensors)
    loaded, _ = ck.load(tmp_path / "checkpoint")
    batch = _batch()
    with torch.no_grad():
        assert torch.equal(loop.token_logprobs(loaded, batch, precision=precision),
                           loop.token_logprobs(model, batch, precision=precision))
