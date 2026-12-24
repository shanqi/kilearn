"""T0: what a two-bit pilot adds to one trainable linear (the precision spec, "Two-bit weights"): the frozen-code
and latent stages and the switch between them, Hadamard blocks of any width with signs shared per input width, and
the ternary grid. Predictions are by hand or from plain models; each claim has a negative control."""

import copy
import math

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from kilearn import checkpoint as ck
from kilearn import data as kd
from kilearn import loop
from kilearn import model as km
from kilearn import onboard
from kilearn import params as kp
from kilearn import signals as ks
from kilearn import w2

from kilearn.testing import sequences, tiny_config

# The study shapes (conftest.py), and those whose support records its admissions read.
pytestmark = [pytest.mark.t0, pytest.mark.usefixtures("two_bit_shapes"),
              pytest.mark.shape_records("t128-h1024s-bf16", "t128-h1024s-fp32", "t128-h4096s-fp32",
                                        "w2-h1024s-fp32", "w2-h4096s-fp32")]

SITE = "model.layers.0.mlp.down_proj"
CE = [ks.CrossEntropy()]


def _batch():
    return next(kd.TokenStream(sequences(64), seq_len=16, batch_size=8, seed=0))


@pytest.fixture(scope="module")
def pretrained():
    model = km.build(tiny_config(), seed=0)
    loop.train(model, kp.Full(), iter(_batch, None), CE, "fp32", steps=60,
               optimizer=torch.optim.AdamW(model.parameters(), lr=3e-3))
    model.zero_grad(set_to_none=True)
    return model


def _installed(pretrained, precision):
    model = copy.deepcopy(pretrained)
    w2.install(model, onboard.w2_linears(model, precision), kp.contract(precision).w2)
    return model


def test_every_two_bit_shape_passes_its_gate(two_bit_shape_gates):
    """Every study shape the two-bit tests train under passes kilearn's gate on the tiny model, and each released shape on
    the shrunk release too: a test of its own, so a gate that fails is this test's failure, not a setup error in every
    test that uses the shapes (conftest.py)."""
    verdicts, expected = two_bit_shape_gates
    assert expected and set(verdicts) == expected  # every shape gated, and nothing else
    failed = sorted(pair for pair, passed in verdicts.items() if passed is not True)
    assert not failed, failed


# --- frozen codes, latent weights, and the switch --------------------------------------------------------------


@pytest.mark.parametrize("precision", ["w2-fp32", "w2-h32-fp32"])
def test_frozen_codes_hold_the_forward_and_give_the_scale_its_exact_derivative(pretrained, precision):
    model = _installed(pretrained, precision)
    site = model.get_submodule(SITE)
    before, codes = site.hard_weight().detach().clone(), site.codes().clone()
    for module in w2.linears(model).values():
        module.freeze()
    assert site.frozen and torch.equal(site.hard_weight().detach(), before) and torch.equal(site.w2_codes, codes)
    # Scales and latents both asked to train: the master is out of the graph, and gets nothing.
    both = kp.Subset(w2.scale_names(model) + w2.latent_names(model))
    both.apply(model)
    loop.step_loss(model, [_batch()], CE, both, precision)
    assert site.weight.grad is None and int(site.w2_rho.grad.count_nonzero()) == 64
    # dL/dρ = s_real · Σ dL/dŵ · q exactly, with dL/dŵ from autograd on the weight the forward multiplied by.
    hard = site.hard_weight()
    hard.retain_grad()
    x = torch.randn(4, 64, generator=torch.Generator().manual_seed(0))
    site.w2_rho.grad = None
    (F.linear(w2.signed_fwht(x, site.w2_signs) if site.block else x, hard) ** 2).sum().backward()
    q = w2._value(codes.unflatten(1, (-1, 32)).float())
    real = site.w2_init_scale * site.w2_rho.detach().exp()
    by_hand = real * (hard.grad.unflatten(1, (-1, 32)) * q).sum(-1)
    assert float((site.w2_rho.grad - by_hand).abs().max()) < 1e-5 * float(by_hand.abs().max())
    with pytest.raises(ValueError, match="already frozen"):
        site.freeze()


def test_thaw_carries_the_master_so_that_every_held_code_is_decided_again(pretrained):
    """Scales train while the codes are held, so the thresholds move under a master that did not. Thawed as it
    is, the master would decide other codes — 4% of them here, after three steps on the scales. Carried along with
    its group's scale, it decides the ones that were held, and the forward does not change."""
    precision = "w2-h32-fp32"
    model = _installed(pretrained, precision)
    for module in w2.linears(model).values():
        module.freeze()
    params = kp.Subset(w2.scale_names(model))
    params.apply(model)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.05, weight_decay=0.0)
    loop.train(model, params, iter(_batch, None), CE, precision, optimizer=optimizer, steps=3)
    site = model.get_submodule(SITE)
    held, forward = site.w2_codes.clone(), site.hard_weight().detach().clone()
    stale = w2.quantize(site.weight.detach().unflatten(1, (-1, 32)), site.scales().detach()).flatten(1)
    assert 0.02 < float((stale != held).float().mean()) < 0.5  # negative control: the master left where it was
    for module in w2.linears(model).values():
        module.thaw()
    assert not site.frozen and "w2_codes" not in dict(site.named_buffers())
    assert torch.equal(site.codes(), held) and torch.equal(site.hard_weight().detach(), forward)
    with pytest.raises(ValueError, match="not frozen"):
        site.thaw()


def _stream(position=0):
    return kd.TokenStream(sequences(64), seq_len=16, batch_size=4, seed=3, start=position)


def _stage(model, precision, steps, start, position, state=None):
    """One stage of a run: scales alone while the codes are held, scales and latents once they are not. Each stage
    starts with a new optimizer — a second moment of a scale cannot be carried into a stage with other parameters
    beside it — and a stage resumed in its middle restores that stage's."""
    frozen = next(iter(w2.linears(model).values())).frozen
    names = w2.scale_names(model) + (() if frozen else w2.latent_names(model))
    params = kp.Subset(names)
    params.apply(model)
    groups = [{"params": [model.get_parameter(n) for n in w2.scale_names(model)], "lr": 0.02}]
    if not frozen:
        groups.append({"params": [model.get_parameter(n) for n in w2.latent_names(model)], "lr": 1e-3})
    optimizer = torch.optim.AdamW(groups, weight_decay=0.0)
    if state is not None:
        optimizer.load_state_dict(state)
    data = _stream(position)
    loop.train(model, params, data, CE, precision, optimizer=optimizer, steps=steps, start_step=start)
    return optimizer, data.position


def _through_disk(model, optimizer, precision, step, position, path):
    """Save, and come back as a fresh process would: the graph and its stage from the artifact alone."""
    state = None if optimizer is None else optimizer.state_dict()
    ck.save(model, path, precision=precision, step=step, train_state={"optimizer": state, "data_position": position})
    loaded, _ = ck.load(path)
    saved = ck.load_train_state(path)
    return loaded, saved["optimizer"], saved["data_position"]


@pytest.mark.parametrize("precision", ["w2-fp32", "w2-h32-fp32"])
def test_a_run_resumes_bit_for_bit_inside_each_stage_and_across_the_switch(pretrained, precision, tmp_path):
    """Two frozen steps, the thaw, two latent steps — against the same run saved and reloaded after every step,
    the thaw included. A frozen artifact comes back frozen, with its held codes; a latent one comes back latent."""
    def run(disk: bool):
        model = _installed(pretrained, precision)
        for module in w2.linears(model).values():
            module.freeze()
        optimizer, position = _stage(model, precision, 1, 0, 0)
        if disk:
            model, state, position = _through_disk(model, optimizer, precision, 1, position, tmp_path / "frozen-1")
            assert all(m.frozen for m in w2.linears(model).values())
            optimizer, position = _stage(model, precision, 1, 1, position, state)
        else:
            loop.train(model, kp.Subset(w2.scale_names(model)), _stream(position), CE, precision, optimizer=optimizer,
                       steps=1, start_step=1)
            position = position + 4
        for module in w2.linears(model).values():
            module.thaw()
        if disk:
            model, _, position = _through_disk(model, None, precision, 2, position, tmp_path / "thawed-2")
            assert not any(m.frozen for m in w2.linears(model).values())
        optimizer, position = _stage(model, precision, 1, 2, position)
        if disk:
            model, state, position = _through_disk(model, optimizer, precision, 3, position, tmp_path / "latent-3")
            _stage(model, precision, 1, 3, position, state)
        else:
            both = kp.Subset(w2.scale_names(model) + w2.latent_names(model))
            loop.train(model, both, _stream(position), CE, precision, optimizer=optimizer, steps=1, start_step=3)
        return model

    whole, resumed = run(False), run(True)
    a, b = km.stored_state(whole), km.stored_state(resumed)
    assert a.keys() == b.keys() and [n for n in a if not torch.equal(a[n], b[n])] == []
    # The latent stage moved latents and scales; the run is not a no-op that would compare equal trivially.
    start = km.stored_state(_installed(pretrained, precision))
    assert not torch.equal(a[f"{SITE}.weight"], start[f"{SITE}.weight"])
    assert not torch.equal(a[f"{SITE}.w2_rho"], start[f"{SITE}.w2_rho"])


def test_latent_training_lowers_a_loss_that_scales_alone_cannot(pretrained):
    """What the latent stage is for. Putting every projection on the grid took the loss from 0.309 to 0.362. From
    there, the same 30 steps on one batch: scales alone recover 0.012 of it (to 0.350); latents and scales, 0.041
    (to 0.321)."""
    def trained(latents: bool):
        model = _installed(pretrained, "w2-h32-fp32")
        names = w2.scale_names(model) + (w2.latent_names(model) if latents else ())
        params = kp.Subset(names)
        params.apply(model)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-3, weight_decay=0.0)
        return loop.train(model, params, iter(_batch, None), CE, "w2-h32-fp32", optimizer=optimizer, steps=30)

    scales, both = trained(False), trained(True)
    assert scales[0].loss["ce"] == both[0].loss["ce"]
    recovered = lambda run: run[0].loss["ce"] - run[-1].loss["ce"]
    assert recovered(scales) > 0.005 and recovered(both) > 2 * recovered(scales)


# --- Hadamard blocks of any width, signs shared per input width ------------------------------------------------


@pytest.mark.parametrize("block", [32, 1024, 4096])
def test_a_block_of_any_width_is_the_reference_transform_block_by_block(block):
    g = torch.Generator().manual_seed(block)
    width = 3 * block  # as a 12288-wide input under blocks of 4096
    x, w = torch.randn(2, width, dtype=torch.float64, generator=g), torch.randn(3, width, dtype=torch.float64, generator=g)
    signs = w2.seeded_signs(width, 7)
    xr, wr = w2.signed_fwht(x, signs, block), w2.signed_fwht(w, signs, block)
    for b in range(3):
        part = slice(b * block, (b + 1) * block)
        assert xr[0, part].tolist() == w2.transform(x[0, part].tolist(), signs[part].tolist())
    assert float((xr @ wr.T - x @ w.T).abs().max()) < 1e-10  # rotation-only: products of order 100 unchanged
    assert float((w2.signed_fwht_inverse(xr, signs, block) - x).abs().max()) < 1e-12
    # Negative control: the right signs and the wrong block width is another transform.
    if block > 32:
        assert float((w2.signed_fwht(x, signs, block // 2) - xr).abs().max()) > 1e-2
    with pytest.raises(ValueError, match="multiple of"):
        w2.signed_fwht(x[:, :block + 16], signs[:block + 16], block)


def test_a_table_stored_rotated_comes_back_by_the_inverse():
    """A token embedding kept in the rotated basis holds E·R; a lookup must return a row of E. The inverse on the
    looked-up row gives it back, to fp32 rounding; the forward transform a second time does not."""
    g = torch.Generator().manual_seed(0)
    table = torch.randn(10, 128, generator=g)
    signs = w2.seeded_signs(128, 3)
    stored = w2.signed_fwht(table, signs, 64)
    assert float((w2.signed_fwht_inverse(stored[[4, 7]], signs, 64) - table[[4, 7]]).abs().max()) < 1e-5
    assert float((w2.signed_fwht(stored[[4, 7]], signs, 64) - table[[4, 7]]).abs().max()) > 0.1


def test_shared_signs_are_one_vector_per_input_width(config):
    shared = w2.Scheme("w2", "signed-fwht64", shared_signs=True)
    # (stored width, block): a multiple of the group and of the block; an input narrower than the block is one
    # block of its own padded width, not stretched to the block.
    assert shared.layout(64) == (64, 64) and shared.layout(200) == (256, 64) and shared.layout(20) == (32, 32)
    assert w2.Scheme("t128", "signed-fwht64", True).layout(40) == (128, 64)
    wide = w2.Scheme("w2", "signed-fwht4096", True)
    assert wide.layout(4096) == (4096, 4096) and wide.layout(12288) == (12288, 4096) and wide.layout(40) == (64, 64)
    assert w2.Scheme("t128", "signed-fwht4096", True).layout(40) == (128, 128) and w2.IDENTITY.layout(40) == (64, None)
    names = ("model.layers.0.mlp.down_proj", "model.layers.1.mlp.down_proj", "model.layers.0.mlp.gate_proj")
    model = km.build(config, seed=0)
    w2.install(model, names, shared, seed=5)
    down0, down1, gate = (model.get_submodule(n) for n in names)
    assert torch.equal(down0.w2_signs, down1.w2_signs)  # both read 64 inputs
    assert gate.width == 32 and gate.block == 32  # narrower than the block: one block of its own width
    w2.check_shared_signs(model)
    # Explicit vectors, by padded width, instead of the seed: what an imported model brings.
    given = {64: w2.seeded_signs(64, 99)}
    explicit = km.build(config, seed=0)
    w2.install(explicit, names[:2], shared, signs=given)
    assert all(torch.equal(explicit.get_submodule(n).w2_signs, given[64]) for n in names[:2])
    with pytest.raises(KeyError, match="no sign vector for input width 32"):
        w2.install(km.build(config, seed=0), names, shared, signs=given)
    with pytest.raises(ValueError, match="shared signs"):
        w2.install(km.build(config, seed=0), names, w2.H32, signs=given)
    # Negative control: one linear's signs changed — the rotation is no longer one change of basis of that input.
    down1.w2_signs.neg_()
    with pytest.raises(ValueError, match="different signs"):
        w2.check_shared_signs(model)
    # Without sharing, two linears of one width have their own.
    own = km.build(config, seed=0)
    w2.install(own, names[:2], w2.H32, seed=5)
    assert not torch.equal(own.get_submodule(names[0]).w2_signs, own.get_submodule(names[1]).w2_signs)


@pytest.mark.parametrize("scheme", [w2.Scheme("w2", "signed-fwht64", True), w2.Scheme("t128", "signed-fwht64", True),
                                    w2.Scheme("t128")], ids=["w2-h64s", "t128-h64s", "t128"])
@pytest.mark.parametrize("in_features", [128, 40])
def test_the_hard_forward_on_any_scheme_is_the_plain_linear_holding_the_decoded_weight(scheme, in_features):
    torch.manual_seed(0)
    base = nn.Linear(in_features, 5)
    original = base.weight.detach().clone()
    width, block = scheme.layout(in_features)
    signs = w2.seeded_signs(width, 3) if block else None
    module = w2.W2Linear(base, scheme, signs)
    grid = w2.GRIDS[scheme.grid]
    assert tuple(module.weight.shape) == (5, width) and tuple(module.w2_rho.shape) == (5, width // grid.group)
    hard = module.hard_weight().detach()
    levels = hard.unflatten(1, (-1, grid.group)) / module.scales().detach()[..., None]
    assert set(levels.unique().tolist()) <= ({-3.0, -1.0, 1.0, 3.0} if grid.inner else {-1.0, 0.0, 1.0})
    back = (hard if signs is None else w2.signed_fwht_inverse(hard, signs, block))[:, :in_features]
    x = torch.randn(4, 7, in_features, generator=torch.Generator().manual_seed(1))
    out = module(x)
    assert float((out - F.linear(x, back, base.bias)).abs().max()) < 1e-5  # fp32 against fp32: 2e-6 measured
    assert float((out - F.linear(x, original, base.bias)).abs().max()) > 0.1  # and the weight was rounded
    assert torch.equal(w2.dequantize(module.codes().unflatten(1, (-1, grid.group)), module.scales().detach(), grid)
                       .flatten(1), hard)
    if grid is not w2.W2:
        with pytest.raises(ValueError, match="four-level grid"):
            w2.export(module)


def test_a_registered_two_bit_contract_is_what_its_name_says():
    """`<grid>[m<bits>]-h<block>[s][-v4]-<compute>`: the grid and, after an m, the width of its group offsets;
    the Hadamard block; whose signs; whether the vocabulary tables are on the sixteen-level grid; the compute
    dtype. A file folded in blocks of 1024 is another basis than one folded in 4096, and the name is what a run
    is told."""
    import re
    seen = set()
    for name, contract in kp.CONTRACTS.items():
        if contract.w2 is None:
            continue
        grid, bits, block, shared, tables, compute = re.fullmatch(
            r"(w2|t128)(?:m([148]))?(?:-h(\d+)(s?))?(-v4)?-(fp32|bf16)", name).groups()
        scheme = contract.w2
        assert scheme.offset_bits == int(bits or 0) and (not bits or (grid == "w2" and block and tables))
        assert contract.tables == (w2.V4 if tables else None) and w2.V4 == w2.Scheme("w4", "identity", False)
        assert scheme.grid == grid and scheme.shared_signs is bool(shared) and contract.master == torch.float32
        assert scheme.block == (int(block) if block else None)
        assert contract.compute == (torch.bfloat16 if compute == "bf16" else None) and contract.narrow is (compute == "bf16")
        # Every four-level contract in a rotated basis has both compute dtypes; so has the ternary grid in blocks of 1024.
        if (grid == "w2" and block) or (grid, block) == ("t128", "1024"):
            other = kp.sibling(name, "fp32" if compute == "bf16" else "bf16")
            assert other != name and kp.sibling(other, compute) == name and kp.sibling(name, compute) == name
            assert (kp.contract(other).w2, kp.contract(other).tables) == (scheme, contract.tables)
        if block:  # a wide input is cut in blocks of that width
            assert scheme.layout(3 * 4096) == (3 * 4096, int(block))
        seen.add(name)
    assert {"w2-h1024s-fp32", "t128-h1024s-fp32", "w2-h4096s-fp32", "t128-h4096s-fp32", "w2-h32-bf16",
            "w2-h32-v4-fp32", "w2-h32-v4-bf16", "w2-h1024s-v4-fp32", "w2-h4096s-v4-fp32",
            "w2-h1024s-bf16", "w2-h4096s-bf16", "w2-h1024s-v4-bf16", "w2-h4096s-v4-bf16",
            "t128-h1024s-bf16", "t128-h1024s-v4-fp32", "t128-h1024s-v4-bf16"} <= seen
    assert kp.sibling("t128-h1024s-fp32", "bf16") == "t128-h1024s-bf16"  # by grid and tables, not by name
    assert kp.sibling("t128-h1024s-v4-bf16", "fp32") == "t128-h1024s-v4-fp32"
    for name, message in (("t128-h4096s-fp32", "no registered sibling computing in bf16"), ("w2-fp32", "no registered sibling"),
                          ("bf16-narrow", "not a two-bit contract")):
        with pytest.raises(ValueError, match=message):
            kp.sibling(name, "bf16")
    assert kp.sibling("t128-h1024s-fp32", "fp32") == "t128-h1024s-fp32"
    with pytest.raises(ValueError, match="unknown compute dtype 'fp16'"):
        kp.sibling("w2-h32-fp32", "fp16")


def test_a_linear_as_wide_as_its_blocks_is_rotated_in_blocks_of_4096():
    """The real case: 12288 inputs under blocks of 4096, one sign vector for the width, on both grids."""
    torch.manual_seed(0)
    base = nn.Linear(12288, 2, bias=False)
    signs = w2.seeded_signs(12288, 1)
    x = torch.randn(3, 12288, generator=torch.Generator().manual_seed(1))
    for scheme in (w2.Scheme("w2", "signed-fwht4096", True), w2.Scheme("t128", "signed-fwht4096", True)):
        module = w2.W2Linear(base, scheme, signs)
        assert (module.width, module.block) == (12288, 4096)
        assert torch.equal(module.weight, w2.signed_fwht(base.weight.detach(), signs, 4096))
        back = w2.signed_fwht_inverse(module.hard_weight().detach(), signs, 4096)
        assert float((module(x) - F.linear(x, back)).abs().max()) < 1e-4  # outputs of order 1
        out = module(x)
        out.sum().backward()
        assert int(module.w2_rho.grad.count_nonzero()) == module.w2_rho.numel() == 2 * 12288 // module.grid.group


@pytest.mark.parametrize("frozen", [False, True])
@pytest.mark.parametrize("scheme", [w2.IDENTITY, w2.H32, w2.Scheme("t128", "signed-fwht64", True)], ids=["w2", "h32", "t128"])
def test_the_forward_keeps_no_copy_of_the_weight_and_gives_the_gradients_of_its_definition(scheme, frozen):
    """The module's forward is one operation: it keeps the activation, makes the hard weight again in the backward
    pass, and writes the master's and the scales' gradients out there with no graph. Against F.linear on the graph
    of `hard_weight` kept whole — the definition — every gradient is the same to fp32 rounding."""
    torch.manual_seed(0)
    base = nn.Linear(128, 6)
    width, block = scheme.layout(128)
    module = w2.W2Linear(base, scheme, w2.seeded_signs(width, 3) if block else None)
    if frozen:
        module.freeze()
    x = torch.randn(3, 5, 128, generator=torch.Generator().manual_seed(1), requires_grad=True)
    target = torch.randn(3, 5, 6, generator=torch.Generator().manual_seed(2))
    leaves = [x, module.weight, module.w2_rho, module.bias]

    assert torch.equal(module.fast_weight(), module.hard_weight().detach())  # the forward's weight, to the bit
    out = module(x)
    assert out.grad_fn.name() == "_HardLinearBackward"
    kept = [t for t in out.grad_fn.saved_tensors if tuple(t.shape) == tuple(module.weight.shape)]
    assert not kept and not any(t.shape == module.weight.shape for t in out.grad_fn.saved_tensors)
    lean = torch.autograd.grad(((out - target) ** 2).sum(), leaves, allow_unused=True)

    rotated = w2.signed_fwht(x, module.w2_signs, block) if block else x
    whole = torch.autograd.grad(((F.linear(rotated, module.hard_weight(), module.bias) - target) ** 2).sum(), leaves,
                                allow_unused=True)
    for a, b in zip(lean, whole):
        assert (a is None) == (b is None)
        if a is not None:
            torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
    assert (lean[1] is None) == frozen and int(lean[2].count_nonzero()) == module.w2_rho.numel()


def test_a_master_changed_between_the_forward_and_the_backward_is_refused():
    """The backward pass makes the hard weight again from the module, not from a saved copy. So it must find the
    master, the scales and any held codes as the forward left them; autograd refuses an in-place change to a
    tensor it saved, and this does the same for the ones it did not save."""
    torch.manual_seed(0)
    x = torch.randn(2, 32)
    for change in ("weight", "w2_rho", "w2_codes", None):
        module = w2.W2Linear(nn.Linear(32, 3, bias=False), w2.IDENTITY)
        if change == "w2_codes":
            module.freeze()
        out = module(x).sum()
        if change is None:
            out.backward()
            assert module.w2_rho.grad is not None
            continue
        with torch.no_grad():
            getattr(module, change).add_(1)
        with pytest.raises(RuntimeError, match="modified in place between its forward and its backward"):
            out.backward()


@pytest.mark.parametrize("grid", [w2.W2, w2.T128], ids=["w2", "t128"])
def test_the_graph_free_forward_and_backward_are_the_definition_at_every_edge(grid):
    """The forward's weight and its gradients are written out without a graph, and `hard_weight()` is their
    definition. Held equal where the two could part: weights exactly on every threshold and on the clipping
    boundary, a structurally zero group, a scale pinned at each end of the FP16 range, and — once the codes are
    held — a master and scales that would decide other codes."""
    n = grid.group
    module = w2.W2Linear(nn.Linear(2 * n, 4, bias=False), w2.Scheme(grid.name))
    edges = torch.tensor([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0] if grid.inner else
                         [-1.5, -1.0, -0.75, -0.5, -0.25, 0.0, 0.5, 1.0])
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        module.weight.copy_(torch.randn(4, 2 * n, generator=g))
        module.weight[0] = edges.repeat(2 * n // 8)  # every threshold and the clipping boundary, at scale 1
        module.w2_init_scale.fill_(1.0)
        module.w2_init_scale[3, 0] = 0.0  # structurally zero
        module.weight[3, :n] = 0.0
        module.w2_rho.copy_(torch.tensor([[0.0, 0.0], [100.0, -100.0], [0.3, -0.2], [0.0, 0.1]]))  # row 1: pinned

    def check():
        definition = module.hard_weight()
        assert torch.equal(module.fast_weight(), definition.detach())
        x = torch.randn(3, 2 * n, generator=torch.Generator().manual_seed(1), requires_grad=True)
        target = torch.randn(3, 4, generator=torch.Generator().manual_seed(2))
        leaves = [x, module.weight, module.w2_rho]
        lean = torch.autograd.grad(((module(x) - target) ** 2).sum(), leaves, allow_unused=True)
        whole = torch.autograd.grad(((F.linear(x, definition) - target) ** 2).sum(), leaves, allow_unused=True)
        for a, b in zip(lean, whole):
            assert (a is None) == (b is None)
            if a is not None:
                torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
        assert not lean[2][1].any() and lean[2][3, 0] == 0  # a pinned scale and a zero group do not train
        assert bool(lean[2][0].all()) and bool(lean[2][2].all())
        return definition.detach()

    hard = check()
    levels = hard[0, :8].tolist()
    assert levels == ([-3.0, -1.0, -1.0, 1.0, 1.0, 3.0, 3.0, 3.0] if grid.inner else [-1.0, -1.0, -1.0, 0.0, 0.0, 0.0, 1.0, 1.0])
    assert not hard[3, :n].any()
    # Pinned at the top of the range every weight is on the inner level; at the bottom, on the outer one.
    assert hard[1, :n].abs().unique().tolist() == [w2.FP16_MAX * grid.inner]
    assert hard[1, n:].abs().unique().tolist() == [w2.FP16_TINY * grid.outer]
    module.freeze()
    with torch.no_grad():
        module.weight.mul_(1.7)  # decided again, these would be other codes
        module.w2_rho[2] += 0.5
    held = check()
    assert torch.equal(held[0], hard[0]) and not torch.equal(
        w2.dequantize(w2.quantize(module.weight.detach().unflatten(1, (-1, n)), module.scales().detach(), grid),
                      module.scales().detach(), grid).flatten(1), held)


# --- 16-bit compute: the weight exact, the product in bf16 -----------------------------------------------------


def test_under_bf16_compute_the_weight_is_made_exactly_and_the_product_takes_it_rounded():
    """`w2-h32-bf16` changes the dtype of the product and of the activation, and nothing about the weight: the
    codes and FP16 scales are decided in fp32, the rotation is done in fp32, and both operands are then rounded to
    bf16 for the product. A two-bit value s × 3 is not a bf16 number, so the product's weight operand is off by up
    to 2^-8 of a value (measured 3.9e-3); that is the whole difference from fp32 compute, and it is stated."""
    torch.manual_seed(0)
    base = nn.Linear(64, 6, bias=False)
    signs = w2.seeded_signs(64, 3)
    module = w2.W2Linear(base, w2.H32, signs)
    x = torch.randn(3, 5, 64, generator=torch.Generator().manual_seed(1), requires_grad=True)
    exact = w2.decode(w2.export(module))
    plain = module(x)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = module(x)
        assert torch.equal(module.fast_weight(), exact) and module.fast_weight().dtype == torch.float32
    assert plain.dtype == torch.float32 and out.dtype == torch.bfloat16
    assert out.grad_fn.saved_tensors[0].dtype == torch.bfloat16  # the activation kept for the backward: half the bytes
    rotated = w2.signed_fwht(x.detach(), signs)  # in fp32
    assert torch.equal(out, F.linear(rotated.to(torch.bfloat16), exact.to(torch.bfloat16)))
    operand = (exact.to(torch.bfloat16).float() - exact).abs() / exact.abs()
    assert 1e-3 < float(operand.max()) <= 2.0 ** -8  # rounded, and by no more than bf16's half step
    gap = float((out.float() - plain).abs().max() / plain.abs().max())
    assert 1e-4 < gap < 2e-2  # the contract engages, and stays close: 3.5e-3 of the largest output, measured
    # Negative control: the rotation's five stages done in bf16 are another activation.
    in_bf16 = F.linear(w2._fwht((x.detach() * signs).to(torch.bfloat16), 32), exact.to(torch.bfloat16))
    assert not torch.equal(in_bf16, out)

    # The gradients are those of the same product written with autograd: bf16 through the product, fp32 on the master.
    target = torch.randn(3, 5, 6, generator=torch.Generator().manual_seed(2))
    leaves = [x, module.weight, module.w2_rho]
    lean = torch.autograd.grad(((out.float() - target) ** 2).sum(), leaves)
    x_rot = w2.signed_fwht(x, signs).to(torch.bfloat16)
    whole = torch.autograd.grad(((F.linear(x_rot, module.hard_weight().to(torch.bfloat16)).float() - target) ** 2).sum(), leaves)
    for a, b in zip(lean, whole):
        assert a.dtype == torch.float32
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)


def test_under_bf16_compute_a_ternary_weight_is_made_exactly_and_enters_the_product_rounded():
    """The ternary grid under 16-bit compute is the four-level one's case: codes and FP16 scales decided in fp32,
    the rotation in fp32, both operands rounded to bf16 for the product. A ternary value is ±s, an FP16 number
    of up to 11 significant bits where bf16 keeps 8, so the operand is off by up to 2^-8 of a value (measured
    2.8e-3 over six scales) and a zero stays zero."""
    torch.manual_seed(0)
    signs = w2.seeded_signs(128, 3)
    module = w2.W2Linear(nn.Linear(128, 6, bias=False), w2.Scheme("t128", "signed-fwht128", True), signs)
    x = torch.randn(3, 5, 128, generator=torch.Generator().manual_seed(1), requires_grad=True)
    exact = module.hard_weight().detach().clone()
    plain = module(x)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = module(x)
        assert torch.equal(module.fast_weight(), exact) and module.fast_weight().dtype == torch.float32
    assert plain.dtype == torch.float32 and out.dtype == torch.bfloat16
    assert out.grad_fn.saved_tensors[0].dtype == torch.bfloat16
    rotated = w2.signed_fwht(x.detach(), signs, 128)  # in fp32
    assert torch.equal(out, F.linear(rotated.to(torch.bfloat16), exact.to(torch.bfloat16)))
    rounded, some = exact.to(torch.bfloat16).float(), exact != 0
    assert 0.2 < float((~some).float().mean()) < 0.8 and torch.equal(rounded[~some], exact[~some])
    assert 1e-3 < float(((rounded - exact).abs() / exact.abs())[some].max()) <= 2.0 ** -8
    assert 1e-4 < float((out.float() - plain).abs().max() / plain.abs().max()) < 2e-2  # 3.6e-3, measured
    # Negative control: the rotation's seven stages done in bf16 are another activation.
    assert not torch.equal(F.linear(w2._fwht((x.detach() * signs).to(torch.bfloat16), 128), exact.to(torch.bfloat16)), out)
    out.float().sum().backward()  # fp32 gradients on the master and the scales, through a bf16 product
    assert module.weight.grad.dtype == module.w2_rho.grad.dtype == torch.float32
    assert bool(module.weight.grad.abs().sum() > 0) and bool(module.w2_rho.grad.abs().sum() > 0)


def test_the_bf16_contract_lowers_every_two_bit_linear_and_keeps_the_islands_other_work_in_fp32(config, monkeypatch):
    """Under `w2-h32-bf16` every two-bit product is in bf16, the three inside the linear-attention block among
    them (lowered as `bf16-narrow` lowers them), while that block's small projections, a plain nn.Linear each,
    stay in fp32. Under `w2-h32-fp32` everything is fp32."""
    model = km.build(config, seed=0)
    w2.install(model, onboard.w2_linears(model, "w2-h32-bf16"), w2.H32)
    two_bit = {tuple(m.weight.shape) for m in w2.linears(model).values()}
    seen = []
    original = F.linear
    monkeypatch.setattr(F, "linear", lambda x, w, b=None: (seen.append((tuple(w.shape), x.dtype)), original(x, w, b))[1])
    ids = torch.randint(0, 256, (2, 8), generator=torch.Generator().manual_seed(0))
    batch = ks.Batch(ids, ids, torch.ones(2, 8, dtype=torch.bool))
    for precision, expected in (("w2-h32-bf16", torch.bfloat16), ("w2-h32-fp32", torch.float32)):
        seen.clear()
        with torch.no_grad():
            logprobs = loop.token_logprobs(model, batch, precision=precision)
        assert logprobs.dtype == torch.float32 and bool(torch.isfinite(logprobs).all())
        grid = [dtype for shape, dtype in seen if shape in two_bit and shape != (4, 32)]
        island_small = [dtype for shape, dtype in seen if shape == (4, 32)]  # in_proj_a and in_proj_b: 4 × 32
        assert len(grid) >= 25 and set(grid) == {expected}
        assert len(island_small) == 6 and set(island_small) == {torch.float32}


def _trainable(pretrained, precision, stage):
    model = copy.deepcopy(pretrained)
    w2.install(model, onboard.w2_linears(model, precision), w2.H32)
    params = kp.Subset(w2.scale_names(model) + (w2.latent_names(model) if stage == "latents" else ()))
    params.apply(model)
    return model, params, [p for p in model.parameters() if p.requires_grad]


def test_one_bf16_compute_step_has_the_fp32_compute_steps_gradients(pretrained):
    """One step on one batch under each contract, every latent weight and every scale trainable. The losses differ
    by 6e-4 and no tensor's gradient by more than 2.2% of its norm (measured); the tolerance is 5%.
    Negative control: the same model's gradient on the next batch is more than three times its norm away."""
    data = kd.TokenStream(sequences(64), seq_len=16, batch_size=8, seed=0)
    first, second = next(data), next(data)

    def step(precision, batch):
        model, params, trainable = _trainable(pretrained, precision, "latents")
        optimizer = torch.optim.SGD(trainable, lr=0.0)
        (metrics,) = loop.train(model, params, iter([batch]), CE, precision, optimizer=optimizer, steps=1)
        return metrics.loss["ce"], {name: p.grad.clone() for name, p in model.named_parameters() if p.requires_grad}

    def apart(a, b):
        return [float((a[name] - b[name]).norm() / a[name].norm()) for name in a]

    (loss_fp32, fp32), (loss_bf16, bf16), (_, other) = step("w2-h32-fp32", first), step("w2-h32-bf16", first), step("w2-h32-fp32", second)
    assert len(fp32) == 50 and all(g.dtype == torch.float32 for g in bf16.values())
    assert 0 < abs(loss_fp32 - loss_bf16) < 2e-3
    assert 0 < max(apart(fp32, bf16)) < 5e-2
    assert min(apart(fp32, other)) > 1.0


@pytest.mark.parametrize("stage, lr, moved", [("scales", 1e-2, 0.015), ("latents", 1e-3, 0.039)])
def test_a_bf16_compute_run_tracks_the_fp32_compute_run(pretrained, stage, lr, moved):
    """Twenty steps on one batch from the same start under `w2-h32-fp32` and `w2-h32-bf16`. Training moves the
    loss by `moved` (0.015 with the scales alone, 0.039 with the latent weights); the two contracts stay within
    1.3e-3 of each other at every step (measured: 6e-4 of it is there at the first forward). Tolerance 5e-3: four
    times the measurement and under half the smaller movement. Over changing batches the latent stage is not
    comparable step by step: moving the masters by 1e-4 of their value in fp32 separates two runs as far."""
    def losses(precision):
        model, params, trainable = _trainable(pretrained, precision, stage)
        optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.0)
        return [m.loss["ce"] for m in loop.train(model, params, iter(_batch, None), CE, precision, optimizer=optimizer, steps=20)]

    fp32, bf16 = losses("w2-h32-fp32"), losses("w2-h32-bf16")
    assert fp32[0] - fp32[-1] == pytest.approx(moved, abs=2e-3) and bf16[0] - bf16[-1] == pytest.approx(moved, abs=2e-3)
    gaps = [abs(a - b) for a, b in zip(fp32, bf16)]
    assert gaps[0] > 1e-4  # engaged from the first forward
    assert max(gaps) < 5e-3 < (fp32[0] - fp32[-1]) / 2


def test_a_bf16_checkpoint_comes_back_and_scores_the_same(pretrained, tmp_path):
    model = copy.deepcopy(pretrained)
    w2.install(model, onboard.w2_linears(model, "w2-h32-bf16"), w2.H32)
    manifest = ck.save(model, tmp_path / "checkpoint", precision="w2-h32-bf16")
    assert manifest["precision"] == "w2-h32-bf16" and manifest["fingerprint"]["lowered"]
    loaded, _ = ck.load(tmp_path / "checkpoint")
    assert all(p.dtype == torch.float32 for p in loaded.parameters())  # fp32 masters under a bf16 compute contract
    batch = _batch()
    with torch.no_grad():
        assert torch.equal(loop.token_logprobs(loaded, batch, precision="w2-h32-bf16"),
                           loop.token_logprobs(model, batch, precision="w2-h32-bf16"))
    with pytest.raises(ValueError, match="holds two-bit linears|has no two-bit weights"):
        loop.token_logprobs(model, batch, precision="bf16-narrow")


# --- the ternary grid ------------------------------------------------------------------------------------------


def test_the_ternary_forward_and_both_gradients_are_the_hand_values():
    """Levels −1, 0, +1 × scale, thresholds ∓s/2 with a tie to the upper level, the surrogate inside |w/s| < 1.
    One group of 128 at scale 1 holding every boundary."""
    values = [-1.5, -1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5]
    w = torch.tensor([values * 16], requires_grad=True)
    rho = torch.zeros(1, 1, requires_grad=True)
    levels = torch.tensor([[-1.0, -1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0] * 16])  # −0.5 is a tie: up, to 0
    hard = w2.hard_w2(w, torch.ones(1, 1), rho, grid=w2.T128)
    assert torch.equal(hard.detach(), levels)
    hard.sum().backward()
    inside = (w.detach().abs() < 1.0).float()
    assert torch.equal(w.grad, inside) and int(inside.sum()) == 6 * 16  # ±1 and beyond get no gradient
    assert torch.equal(rho.grad, (levels - inside * w.detach()).sum(dim=1, keepdim=True))
    codes = (levels + 1).to(torch.uint8)
    assert torch.equal(w2.quantize(w.detach(), torch.ones(1), w2.T128), codes)
    assert torch.equal(w2.dequantize(codes, torch.tensor([0.5]), w2.T128), 0.5 * levels)
    w.grad, rho.grad = None, None
    w2.hard_w2(w, torch.ones(1, 1), rho, frozen_ids=codes, grid=w2.T128).sum().backward()
    assert w.grad is None and torch.equal(rho.grad, levels.sum(dim=1, keepdim=True))
    with pytest.raises(ValueError, match="0 through 2"):
        w2.hard_w2(w, torch.ones(1, 1), rho, frozen_ids=torch.full((1, 128), 3), grid=w2.T128)
    with pytest.raises(ValueError, match="128"):
        w2.hard_w2(torch.ones(1, 32), torch.ones(1, 1), rho, grid=w2.T128)
    # Negative control: the four-level rule on the same values is another set of codes.
    assert not torch.equal(w2.quantize(w.detach()[:, :32], torch.ones(1)), codes[:, :32])


def test_the_ternary_scale_is_solved_for_and_holds_weights_already_on_its_grid():
    g = torch.Generator().manual_seed(0)
    levels = torch.randint(-1, 2, (16, 128), generator=g).float()
    scales = torch.tensor([0.5, 0.25, 1.5, 0.0078125] * 4)
    assert w2.fit_scales(levels * scales[:, None], grid=w2.T128).tolist() == scales.tolist()
    assert w2.fit_scales(torch.zeros(1, 128), grid=w2.T128).tolist() == [0.0]
    assert w2.quantize(torch.zeros(1, 128), torch.zeros(1), w2.T128).unique().tolist() == [1]  # the zero level
    # On Gaussian weights the fit leaves 18.7% of the weight energy (measured); the mean magnitude as the scale
    # leaves 26.1%. And no FP16 scale within 20 steps either side does better with its own nearest codes.
    weight = torch.randn(64, 128, generator=g)
    error = lambda s: ((weight.double() - w2.dequantize(w2.quantize(weight, s, w2.T128), s, w2.T128).double()) ** 2).sum(1)
    fitted = w2.fit_scales(weight, grid=w2.T128)
    share = float(error(fitted).sum() / (weight.double() ** 2).sum())
    naive = float(error(weight.abs().mean(1).to(torch.float16)).sum() / (weight.double() ** 2).sum())
    assert 0.17 < share < 0.21 and share < 0.85 * naive
    for direction in (math.inf, -math.inf):
        neighbour = fitted
        for _ in range(20):
            neighbour = torch.nextafter(neighbour, torch.tensor(direction, dtype=torch.float16))
            assert bool((error(neighbour) >= error(fitted)).all())
    # A row's zero extension is declared, not guessed: 40 live lanes on the grid of 0.75, and 88 lanes of extension.
    padded = torch.cat([0.75 * levels[:1, :40], torch.zeros(1, 88)], 1)
    assert w2.fit_scales(padded, torch.tensor([40]), grid=w2.T128).tolist() == [0.75]
    with pytest.raises(ValueError, match="zero extension"):
        w2.fit_scales(0.75 * levels[:1], torch.tensor([40]), grid=w2.T128)
    with pytest.raises(ValueError, match="128"):
        w2.fit_scales(torch.ones(2, 32), grid=w2.T128)


@pytest.mark.parametrize("precision", ["w2-h4096s-fp32", "t128-h4096s-fp32", "w2-h1024s-fp32", "t128-h1024s-fp32",
                                       "t128-h1024s-bf16"])
def test_the_shared_sign_contracts_train_through_the_loop(config, precision):
    """The contracts of an imported ternary model's basis, in blocks of 4096 and of 1024, on the tiny model. Its
    inputs are narrower than either block, so each is one block of its own padded width, with one sign vector per width; scales and
    latents train."""
    scheme = kp.contract(precision).w2
    model = km.build(config, seed=0)
    names = w2.install(model, onboard.w2_linears(model, precision), scheme)
    sites = w2.linears(model)
    grid = w2.GRIDS[scheme.grid]
    widths = {m.width for m in sites.values()}
    assert len(sites) == 25 and widths == ({32, 64} if grid is w2.W2 else {128})
    assert all(m.block == m.width and m.w2_rho.numel() == m.out_features * m.width // grid.group for m in sites.values())
    assert len({(m.width, m.w2_signs.numpy().tobytes()) for m in sites.values()}) == len(widths)
    params = kp.Subset(names + w2.latent_names(model))
    params.apply(model)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    first, second = loop.train(model, params, iter(_batch, None), CE, precision, optimizer=optimizer, steps=2)
    assert math.isfinite(second.loss["ce"]) and second.loss["ce"] < first.loss["ce"]
    with pytest.raises(ValueError, match="holds two-bit linears"):
        loop.token_logprobs(model, _batch(), precision="w2-h32-fp32")


@pytest.mark.parametrize("precision", ["w2-fp32", "w2-h32-fp32", "w2-h32-bf16", "w2-h4096s-fp32", "t128-h4096s-fp32",
                                       "w2-h1024s-fp32", "t128-h1024s-fp32"])
def test_a_real_release_configuration_is_admitted_because_it_was_gated(precision, tmp_path, monkeypatch):
    """A released Qwen3.5 configuration carries keys the tiny one does not (`rope_parameters.mrope_section`), and
    admission is per configuration: the first cluster run of the pilot was refused on that key. Each two-bit record
    therefore holds evidence gated on the release's own configuration, shrunk. Without that evidence the same
    model is refused — the record is what admits it, not the check being loose."""
    import json
    import shutil

    from kilearn.cli import onboard as script

    (tmp_path / "release").mkdir()
    checkpoint = script.write_shrunk("qwen3.5-0.8b-base", tmp_path / "release")
    _, _, config, _, _ = onboard.resolve(checkpoint)
    assert "mrope_section" in config.rope_parameters
    config.output_gate_type = "swish"  # as Qwen3.8-27B's configuration states it: declared, the class hardcodes it
    model = km.build(config, seed=0)
    w2.install(model, onboard.w2_linears(model, precision), kp.contract(precision).w2)
    onboard.require(model, precision)
    records = tmp_path / "support"
    shutil.copytree(onboard.RECORDS, records)
    path = onboard.record_path("Qwen3_5ForCausalLM", precision, records)
    record = json.loads(path.read_text(encoding="utf-8"))
    del record["evidence"][script.shrunk_source("qwen3.5-0.8b-base")]
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(onboard.NotOnboarded, match="mrope_section"):
        onboard.require(model, precision, records)
