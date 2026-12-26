"""T0: trained rotation signs (the precision spec, "Trained signs"). A two-bit linear's signs are fixed unless
`w2.train_signs` gives each a latent; then the sign of the latent flips the stored sign, the master stays stored in
the basis of the stored signs, and the latents' gradient is a closed form on weight-shaped tensors. Each claim has
a negative control."""

import copy

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from kilearn import checkpoint as ck
from kilearn import data as kd
from kilearn import loop, onboard, w2
from kilearn import model as km
from kilearn.w2 import packed as kpk
from kilearn import params as kp
from kilearn import signals as ks
from kilearn.cli import w2_export as export
from kilearn.testing import patched, sequences, tiny_config

# The study shapes (conftest.py), and those whose support records its admissions read.
pytestmark = [pytest.mark.t0, pytest.mark.usefixtures("two_bit_shapes"),
              pytest.mark.shape_records("t128-h1024s-bf16", "w2-h1024s-fp32", "w2-h1024s-v4-bf16")]

CE = [ks.CrossEntropy()]
SHAPES = [("w2", 32, 64, 6, False), ("w2", 64, 128, 7, True), ("t128", 128, 256, 5, True)]
IDS = ["w2-h32", "w2-h64s", "t128-h128s"]


def _batch(seed=0):
    return next(kd.TokenStream(sequences(64), seq_len=16, batch_size=8, seed=seed))


@pytest.fixture(scope="module")
def pretrained():
    model = km.build(tiny_config(), seed=0)
    loop.train(model, kp.Full(), iter(_batch, None), CE, "fp32", steps=60,
               optimizer=torch.optim.AdamW(model.parameters(), lr=3e-3))
    model.zero_grad(set_to_none=True)
    return model


def _hadamard(block, width):
    h = torch.ones(1, 1, dtype=torch.float64)
    while h.shape[0] < block:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return torch.block_diag(*[h / block ** 0.5] * (width // block))


def _linear(grid, block, width, out, shared, *, flipped=0.2, latent=0.5):
    """One two-bit linear whose signs train, a fifth of them flipped, with weights beyond the outer level in every
    row; the latents inside the bound unless told otherwise. Returns it with the weight it was made from."""
    torch.manual_seed(0)
    base = nn.Linear(width, out, bias=False)
    with torch.no_grad():
        base.weight.mul_(torch.rand(out, 1) * 3 + 0.2)
        base.weight[:, ::7] *= 4.0
    module = w2.W2Linear(base, w2.Scheme(grid, f"signed-fwht{block}", shared), w2.seeded_signs(width, 3))
    module.w2_sign_latent = nn.Parameter(torch.full((width,), float(latent)))
    with torch.no_grad():
        module.w2_sign_latent[torch.randperm(width, generator=torch.Generator().manual_seed(1))[: int(width * flipped)]] *= -1
    return module, base.weight.detach().clone()


# --- the map between bases --------------------------------------------------------------------------------------


@pytest.mark.parametrize("grid,block,width,out,shared", SHAPES, ids=IDS)
def test_a_flip_moves_the_master_to_the_new_basis_and_leaves_the_weight_where_it_was(grid, block, width, out, shared):
    """The master in the basis of the signs in use is the stored one times H·F·H, block by block. Taken back to
    the original basis by those signs it is the weight the linear was made from — to 2e-6 of its largest value,
    measured 1.4e-7 — so without quantization a flip changes nothing. Read with the new signs, the stored master
    is another weight (more than its largest value away). A block that holds no flip is not touched."""
    module, weight = _linear(grid, block, width, out, shared)
    flips, H = module._flips(), _hadamard(block, width)
    assert int((flips < 0).sum()) == int(width * 0.2) and module.signs().dtype == torch.int8
    assert torch.equal(module.signs(), module.w2_signs * flips.to(torch.int8)) and not torch.equal(module.signs(), module.w2_signs)
    master = module._master()
    by_hand = ((module.weight.detach().double() @ H) * flips.double()) @ H
    assert float((master.double() - by_hand).abs().max()) < 2e-6 * float(by_hand.abs().max())
    original = w2.signed_fwht_inverse(master.double(), module.signs(), block)
    assert float((original - weight.double()).abs().max()) < 2e-6 * float(weight.abs().max())
    # Negative control: the stored master read with the new signs is another weight.
    wrong = w2.signed_fwht_inverse(module.weight.detach().double(), module.signs(), block)
    assert float((wrong - weight.double()).abs().max()) > float(weight.abs().max())
    # The plain linear of the export is taken back by the signs in use: the function the module computes.
    x = torch.randn(4, width, generator=torch.Generator().manual_seed(4))
    out_plain, out_module = F.linear(x, w2.dense_weight(module)), module(x).detach()
    assert float((out_plain - out_module).abs().max()) < 1e-5 * float(out_module.abs().max())
    # A block without a flip: the stored values themselves. And with no flip at all, the stored tensor.
    with torch.no_grad():
        module.w2_sign_latent[:block].abs_()
    assert torch.equal(module._master()[:, :block], module.weight[:, :block])
    assert not torch.equal(module._master()[:, block:], module.weight[:, block:])
    with torch.no_grad():
        module.w2_sign_latent.abs_()
    assert module._master() is module.weight


def test_the_reflection_is_its_own_inverse_and_its_own_transpose():
    torch.manual_seed(0)
    t, u = torch.randn(5, 128), torch.randn(5, 128)
    flips = torch.ones(128)
    flips[[3, 40, 41, 100]] = -1
    back = w2._reflect(w2._reflect(t, flips, 32), flips, 32)
    assert float((back - t).abs().max()) < 1e-5 and not torch.equal(w2._reflect(t, flips, 32), t)
    assert float((w2._reflect(t, flips, 32) * u).sum()) == pytest.approx(float((t * w2._reflect(u, flips, 32)).sum()), rel=1e-5)
    assert torch.equal(w2._reflect(t, flips, 32)[:, 64:96], t[:, 64:96])  # the third block holds no flip
    graph = t.clone().requires_grad_()
    (w2._Reflect.apply(graph, flips, 32) * u).sum().backward()
    assert torch.allclose(graph.grad, w2._reflect(u, flips, 32))


# --- the gradients ----------------------------------------------------------------------------------------------


def _reference(module, weight, x, target, *, clipped=True, error=True):
    """dL/df by autograd, in float64, on y = W·x + E·H·D·F·x with E = ŵ − M, M = W·D·F·H and W fixed: the signs
    enter through the quantization error alone. `clipped=False` drops E's dependence on M; `error=False` puts the
    hard weight in the error's place (the gradient of a model whose codes never follow a sign)."""
    grid, block, width = module.grid, module.block, module.width
    H, d0 = _hadamard(block, width), module.w2_signs.double()
    s = module.scales().detach().double()[..., None]
    W = F.pad(weight.double(), (0, width - weight.shape[1]))
    f = module._flips().double().requires_grad_()
    master = (W * d0 * f) @ H
    z = master.unflatten(1, (-1, grid.group)) / s
    q = w2._fast_levels(master.detach().float().unflatten(1, (-1, grid.group)), s.float(), grid).double()
    inside = (z.detach().abs() < grid.outer).double()
    hard = ((q + (inside * (z - z.detach()) if clipped else 0.0)) * s).flatten(1)
    if not clipped:
        master = master.detach()
    rotated = (x.double() * d0 * f) @ H
    y = (x.double() @ W.T + rotated @ (hard - master).T) if error else rotated @ hard.detach().T
    (gradient,) = torch.autograd.grad(((y - target.double()) ** 2).sum(), f)
    return y.detach(), gradient


@pytest.mark.parametrize("grid,block,width,out,shared", SHAPES, ids=IDS)
def test_the_sign_gradient_is_autograd_on_the_error_term(grid, block, width, out, shared):
    """The closed form of the hand-written backward — four transforms of the weight — against autograd on the
    function it is the gradient of, in float64: within 1e-5 of its norm (measured 3e-7, fp32 against float64).
    Negative controls on the same linear, where 13 to 22% of the weights are beyond the outer level: without
    their term, and with the hard weight in the error's place, the gradient is more than a norm off (1.2 to 1.6)."""
    module, weight = _linear(grid, block, width, out, shared)
    x = torch.randn(9, width, generator=torch.Generator().manual_seed(2))
    target = torch.randn(9, out, generator=torch.Generator().manual_seed(3))
    y = module(x)
    ((y - target) ** 2).sum().backward()
    reference_y, reference = _reference(module, weight, x, target)
    assert float((y.detach().double() - reference_y).abs().max()) < 1e-5 * float(reference_y.abs().max())
    apart = lambda other: float((module.w2_sign_latent.grad.double() - other).norm() / other.norm())
    assert float(reference.norm()) > 0 and apart(reference) < 1e-5
    assert 1.0 < apart(_reference(module, weight, x, target, clipped=False)[1])
    assert 1.0 < apart(_reference(module, weight, x, target, error=False)[1])
    share = float((module._master().unflatten(1, (-1, module.grid.group)).abs()
                   >= module.grid.outer * module.scales()[..., None]).float().mean())
    assert 0.05 < share < 0.4  # the clipped term is exercised: this share of the weights is beyond the outer level


@pytest.mark.parametrize("grid,block,width,out,shared", SHAPES, ids=IDS)
def test_with_flipped_signs_the_other_gradients_are_those_of_the_graph(grid, block, width, out, shared):
    """Master, scales and input: the lean backward against autograd through the rotation by the signs in use and
    `hard_weight()`, whose graph takes the stored master to the current basis."""
    module, _ = _linear(grid, block, width, out, shared)
    x = torch.randn(9, width, generator=torch.Generator().manual_seed(2), requires_grad=True)
    target = torch.randn(9, out, generator=torch.Generator().manual_seed(3))
    leaves = [x, module.weight, module.w2_rho]
    lean = torch.autograd.grad(((module(x) - target) ** 2).sum(), leaves)
    rotated = w2.signed_fwht(x, module.signs(), block)
    whole = torch.autograd.grad(((F.linear(rotated, module.hard_weight()) - target) ** 2).sum(), leaves)
    for a, b in zip(lean, whole):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5 * float(b.abs().max()))
    # Negative control: the gradient in the basis of the signs in use is not the stored master's.
    in_use = w2._reflect(lean[1], module._flips(), block)
    assert float((in_use - whole[1]).norm() / whole[1].norm()) > 0.1


def test_a_latent_is_held_inside_its_bound():
    """At or beyond ±1 a gradient whose descent step leads further out is dropped and one that leads back passes;
    inside the bound every gradient passes."""
    module, _ = _linear("w2", 32, 64, 6, False, flipped=0.5, latent=0.5)
    x, target = torch.randn(9, 64, generator=torch.Generator().manual_seed(2)), torch.randn(9, 6, generator=torch.Generator().manual_seed(3))

    def gradient(scale):
        with torch.no_grad():
            module.w2_sign_latent.copy_(module.w2_sign_latent.sign() * scale)
        module.w2_sign_latent.grad = None
        ((module(x) - target) ** 2).sum().backward()
        return module.w2_sign_latent.grad.clone()

    inside, latent = gradient(0.5), module.w2_sign_latent.detach().sign()
    assert bool((inside != 0).all()) and 5 < int((inside * latent < 0).sum()) < 59  # both directions occur
    for scale in (1.0, 3.0):
        held = gradient(scale)
        outward = inside * latent < 0  # descent would raise the latent's magnitude
        assert bool((held[outward] == 0).all()) and torch.equal(held[~outward], inside[~outward])


def test_one_shared_latent_takes_the_sum_of_its_linears_gradients():
    """Two linears of one input width under a shared-sign scheme read one vector at the model's root, and its
    gradient is the sum of what each linear's backward returns."""
    torch.manual_seed(0)
    scheme = w2.Scheme("w2", "signed-fwht64", True)
    class Two(nn.Module):
        def __init__(self):
            super().__init__()
            self.first, self.second = nn.Linear(64, 64, bias=False), nn.Linear(64, 5, bias=False)

        def forward(self, x):
            return self.second(torch.tanh(self.first(x)))

    model = Two()
    w2.install(model, ["first", "second"], scheme)
    names = w2.train_signs(model)
    assert names == ("w2_shared_signs.64",) and isinstance(model.w2_shared_signs, w2.SharedSigns)
    latent = model.get_parameter(names[0])
    assert model.first.sign_latent() is latent and model.second.sign_latent() is latent
    assert not any(n.endswith("w2_sign_latent") for n, _ in model.named_parameters())
    with torch.no_grad():
        latent.mul_(0.5)
        latent[[1, 9, 40]] *= -1
    parts, original = [], w2._sign_gradient
    x = torch.randn(4, 64, generator=torch.Generator().manual_seed(1))
    with patched(w2, _sign_gradient=lambda *a: (parts.append(original(*a).clone()), parts[-1])[1]):
        model(x).pow(2).sum().backward()
    assert len(parts) == 2 and float(parts[0].norm()) > 0 and float(parts[1].norm()) > 0
    assert torch.allclose(latent.grad, parts[0] + parts[1], rtol=1e-6, atol=0) and not torch.allclose(latent.grad, parts[0])
    w2.check_shared_signs(model)
    copied = copy.deepcopy(model)  # a copy shares within itself, not with the original
    assert copied.first.sign_latent() is copied.second.sign_latent() is copied.w2_shared_signs.latent(64)
    assert copied.first.sign_latent() is not latent


# --- a model whose signs train ----------------------------------------------------------------------------------


def _step(model, precision, names, batch):
    params = kp.Subset(names)
    params.apply(model)
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.0)
    (metrics,) = loop.train(model, params, iter([batch]), CE, precision, optimizer=optimizer, steps=1)
    return metrics.loss["ce"], {n: p.grad.clone() for n, p in model.named_parameters() if p.requires_grad}


@pytest.mark.parametrize("precision", ["w2-h32-fp32", "w2-h32-bf16", "w2-h1024s-fp32", "t128-h1024s-bf16", "w2-h32-v4-bf16"])
def test_until_a_sign_flips_the_model_is_the_fixed_sign_model_to_the_bit(pretrained, precision):
    """`train_signs` adds latents and changes nothing else: the loss and the gradient of every master, scale and
    table are the fixed-sign model's, bit for bit, and every latent has a gradient. One latent per sign of a
    linear, or per input width where the scheme shares them."""
    fixed, trained = copy.deepcopy(pretrained), copy.deepcopy(pretrained)
    names = onboard.install(fixed, precision) + w2.latent_names(fixed) + w2.table_latent_names(fixed)
    onboard.install(trained, precision)
    latents = w2.train_signs(trained)
    shared = kp.contract(precision).w2.shared_signs
    sites = w2.linears(trained)
    assert len(sites) == 25 and len(latents) == (len({m.width for m in sites.values()}) if shared else 25)
    assert all(bool((trained.get_parameter(n) == 1).all()) for n in latents) and w2.signs_flipped(trained)[0] == 0
    assert w2.signs_flipped(trained)[1] == sum(trained.get_parameter(n).numel() for n in latents)
    batch = _batch()
    loss, grads = _step(fixed, precision, names, batch)
    loss_trained, grads_trained = _step(trained, precision, names + latents, batch)
    assert loss_trained == loss and all(torch.equal(grads[n], grads_trained[n]) for n in grads)
    assert set(grads_trained) - set(grads) == set(latents)
    assert all(float(grads_trained[n].abs().sum()) > 0 for n in latents)
    assert w2.sign_latent_names(fixed) == () and w2.signs_flipped(fixed) == (0, 0)


def _flip_some(model, share=0.2, seed=5):
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name in w2.sign_latent_names(model):
            latent = model.get_parameter(name)
            latent.mul_(0.5)
            latent[torch.randperm(latent.numel(), generator=generator)[: max(1, int(latent.numel() * share))]] *= -1


@pytest.mark.parametrize("precision", ["w2-h32-fp32", "w2-h1024s-bf16", "t128-h1024s-v4-bf16"])
def test_fixing_the_signs_changes_no_bit_of_the_forward(pretrained, precision):
    """`fix_signs` writes the flips into the stored form — master, signs — and removes the latents. The scores
    are the same bit for bit, the model is an ordinary two-bit model again, and its codes can then be held."""
    model = copy.deepcopy(pretrained)
    onboard.install(model, precision)
    before_state = set(km.stored_state(model))
    w2.train_signs(model)
    _flip_some(model)
    batch, flipped = _batch(), w2.signs_flipped(model)[0]
    signs = {n: m.signs().clone() for n, m in w2.linears(model).items()}
    stored = {n: m.w2_signs.clone() for n, m in w2.linears(model).items()}
    assert flipped > 0 and any(not torch.equal(signs[n], stored[n]) for n in signs)
    with torch.no_grad():
        before = loop.token_logprobs(model, batch, precision=precision)
    with pytest.raises(ValueError, match="the signs are training"):
        next(iter(w2.linears(model).values())).freeze()
    with pytest.raises(ValueError, match="already training"):
        w2.train_signs(model)
    assert w2.fix_signs(model) == flipped
    assert w2.sign_latent_names(model) == () and not hasattr(model, w2.SHARED_SIGNS)
    assert set(km.stored_state(model)) == before_state
    assert all(torch.equal(m.w2_signs, signs[n]) and m.sign_latent() is None for n, m in w2.linears(model).items())
    with torch.no_grad():
        assert torch.equal(loop.token_logprobs(model, batch, precision=precision), before)
    w2.check_shared_signs(model)
    for module in w2.linears(model).values():
        module.freeze()
    with torch.no_grad():
        assert torch.equal(loop.token_logprobs(model, batch, precision=precision), before)
    with pytest.raises(ValueError, match="hold theirs"):
        w2.train_signs(model)
    assert w2.fix_signs(model) == 0  # nothing to fix: a model with fixed signs is left as it is


def test_only_a_rotated_basis_has_signs_to_train(pretrained):
    model = copy.deepcopy(pretrained)
    onboard.install(model, "w2-fp32")
    with pytest.raises(ValueError, match="no two-bit linear in a rotated basis"):
        w2.train_signs(model)
    with pytest.raises(ValueError, match="no two-bit linear in a rotated basis"):
        w2.train_signs(copy.deepcopy(pretrained))


@pytest.mark.parametrize("precision,lr", [("w2-h32-fp32", 0.05), ("w2-h1024s-fp32", 0.05)])
def test_training_the_signs_alone_lowers_the_loss_and_a_shuffled_gradient_does_not(pretrained, precision, lr):
    """Thirty AdamW steps on one batch with every other tensor still. With each linear's own signs the loss falls
    from 2.400 to 2.228 (measured) and with one vector per width, 96 signs in all, from 2.381 to 2.282. The same
    run with each latent's gradient permuted among its coordinates — the same magnitudes, no direction — stays
    within 0.03 of the start."""
    def run(shuffle):
        model = copy.deepcopy(pretrained)
        onboard.install(model, precision)
        names = w2.train_signs(model)
        kp.Subset(names).apply(model)
        latents = [model.get_parameter(n) for n in names]
        optimizer, generator, batch = torch.optim.AdamW(latents, lr=lr, weight_decay=0.0), torch.Generator().manual_seed(0), _batch()
        mean = lambda: -loop.token_logprobs(model, batch, precision=precision).mean()
        with torch.no_grad():
            start = float(mean())
        for _ in range(30):
            optimizer.zero_grad(set_to_none=True)
            mean().backward()
            if shuffle:
                for latent in latents:
                    latent.grad.copy_(latent.grad[torch.randperm(latent.numel(), generator=generator)])
            optimizer.step()
        with torch.no_grad():
            return start, float(mean()), w2.signs_flipped(model)[0]

    start, end, flipped = run(False)
    _, control, _ = run(True)
    assert flipped > 10 and end < start - 0.07
    assert abs(control - start) < 0.03


@pytest.mark.parametrize("precision", ["w2-h32-bf16", "w2-h1024s-v4-bf16"])
def test_recomputed_layers_give_the_same_gradients_with_trained_signs(pretrained, precision):
    """With flipped signs and recomputed layers every gradient, the latents' among them, is the kept pass's to the
    bit under bf16 compute: the forward run again in the backward pass reads the same latents."""
    def step(every):
        model = copy.deepcopy(pretrained)
        names = onboard.install(model, precision) + w2.latent_names(model) + w2.table_latent_names(model)
        names += w2.train_signs(model)
        _flip_some(model)
        if every:
            km.recompute_layers(model, every)
        return _step(model, precision, names, _batch())

    (loss, kept), (loss_again, again) = step(0), step(1)
    assert loss == loss_again and kept.keys() == again.keys()
    assert all(torch.equal(kept[n], again[n]) for n in kept)
    assert all(float(kept[n].abs().sum()) > 0 for n in kept if "sign" in n)


@pytest.mark.parametrize("precision", ["w2-h32-fp32", "w2-h1024s-v4-bf16"])
def test_a_checkpoint_keeps_the_latents_and_an_export_writes_the_signs(pretrained, precision, tmp_path):
    """Saved while its signs train, a model comes back with its latents, its stored signs and its master as they
    were, and scores the same to the bit. The plain export of that checkpoint is the plain export of the model
    with its signs fixed, and the packed export stores the signs in use; a packed export of a model whose signs
    still train is refused."""
    model = copy.deepcopy(pretrained)
    onboard.install(model, precision)
    names = w2.train_signs(model)
    _flip_some(model)
    batch, reading = _batch(), kp.sibling(precision, "fp32")
    manifest = ck.save(model, tmp_path / "training", precision=precision)
    assert all(any(t == n for t in manifest["tensors"]) for n in names)
    loaded, read = ck.load(tmp_path / "training")
    assert read["digest"] == manifest["digest"] and w2.sign_latent_names(loaded) == names
    assert all(torch.equal(loaded.get_parameter(n), model.get_parameter(n)) for n in names)
    assert w2.signs_flipped(loaded) == w2.signs_flipped(model) and w2.signs_flipped(model)[0] > 0
    with torch.no_grad():
        scores = loop.token_logprobs(model, batch, precision=reading)
        assert torch.equal(loop.token_logprobs(loaded, batch, precision=reading), scores)
    with pytest.raises(ValueError, match="signs are training"):
        kpk.save(model, tmp_path / "refused", precision=reading)

    signs = {n: m.signs().clone() for n, m in w2.linears(model).items()}
    fixed = copy.deepcopy(model)
    w2.fix_signs(fixed)
    ck.save(fixed, tmp_path / "fixed", precision=precision)
    export.plain(tmp_path / "training", tmp_path / "plain")
    export.plain(tmp_path / "fixed", tmp_path / "plain-fixed")
    a, b = ck.load(tmp_path / "plain")[0], ck.load(tmp_path / "plain-fixed")[0]
    assert set(km.stored_state(a)) == set(km.stored_state(pretrained))
    assert all(torch.equal(t, km.stored_state(b)[n]) for n, t in km.stored_state(a).items())
    report = export.packed(tmp_path / "training", tmp_path / "packed")
    assert report["reloaded"]
    packed, _ = kpk.load(tmp_path / "packed")
    assert w2.sign_latent_names(packed) == ()
    assert all(torch.equal(m.w2_signs, signs[n]) for n, m in w2.linears(packed).items())
    with torch.no_grad():
        assert torch.equal(loop.token_logprobs(packed, batch, precision=reading), scores)
