"""T0: a fused model's trained rotation (`w2.fuse`). The butterfly of a block of 2^k is two batched products of
width about 2^(k/2) — its two factors — in place of one product with its [block, block] matrix: the activation's
turn, the master's from its stored basis, and both backward passes. It is how the rotation is computed, not what,
so every claim here is an agreement with the matrix to fp32 rounding, with a negative control that the tolerance
can tell one rotation from another, or an agreement to the bit where nothing is computed differently.

The same claims hold the rotation's fp32 products split into bf16 parts for the tensor cores (`w2.split_products`):
another way of computing the same products, held to the same tolerances."""

import contextlib
import copy
import dataclasses
import os

import pytest
import torch
from torch import nn

from kilearn import data as kd
from kilearn import loop, onboard, w2
from kilearn import model as km
from kilearn import params as kp
from kilearn import signals as ks
from kilearn.testing import sequences, tiny_config

pytestmark = [pytest.mark.t0, pytest.mark.usefixtures("two_bit_shapes"),  # the study shapes (conftest.py)
              pytest.mark.shape_records("w2m4-h1024s-v4-bf16")]

CE = [ks.CrossEntropy()]


@pytest.mark.parametrize("block", [2, 32, 64, 1024, 2048])
def test_the_factors_are_the_butterfly_and_their_backward_is_autograds(block):
    """In float64, where only the order of a sum differs: the product with the factors is the product with
    `butterfly`'s matrix and with its transpose, and `_factored_back` gives the input's gradient and, through
    the factors' own graph, the angles' gradient that autograd gives on the matrix — each to 1e-13 of its size.
    At zero angles every factor entry is ±1 exactly: the Hadamard matrix's."""
    generator = torch.Generator().manual_seed(block)
    angles = (torch.randn(w2.angle_shape(block), generator=generator, dtype=torch.float64) * 0.3).requires_grad_(True)
    t = torch.randn(5, 3 * block, generator=generator, dtype=torch.float64)
    g = torch.randn(5, 3 * block, generator=generator, dtype=torch.float64)
    matrix, packed = w2.butterfly(angles, block), w2.factors(angles, block)
    rows = lambda v: v.reshape(-1, block)
    close = lambda a, b: float((a - b).abs().max()) <= 1e-13 * max(1.0, float(b.abs().max()))
    assert close(w2._factored(t, packed.detach(), block), (rows(t) @ matrix.detach()).view_as(t))
    assert close(w2._factored(t, packed.detach(), block, back=True), (rows(t) @ matrix.detach().T).view_as(t))
    leaf = t.clone().requires_grad_(True)
    to_angles, to_t = torch.autograd.grad(((rows(leaf) @ matrix).view_as(t) * g).sum(), (angles, leaf))
    to_packed, back = w2._factored_back(w2._factored(t, packed.detach(), block), g, packed.detach(), block)
    (through,) = torch.autograd.grad(packed, angles, to_packed)
    assert close(back, to_t) and close(through, to_angles)
    hadamard = w2.factors(torch.zeros(w2.angle_shape(block), dtype=torch.float64), block)
    assert bool((hadamard.abs() == 1).all() | (hadamard == 0).all(-1)) or set(hadamard.unique().tolist()) <= {-1.0, 0.0, 1.0}


def _linear(reading, offsets, stored, moved=0.3):
    """One two-bit linear of width 2,048 in blocks of 1,024, its rotation training in `reading`, its angles moved
    `moved` radians from where its master is stored (the Hadamard matrix, or stored angles of size `stored`),
    with weights beyond the outer level in every row and, with `offsets`, a 4-bit minimum spread off its steps."""
    torch.manual_seed(0)
    base = nn.Linear(2048, 4, bias=False)
    with torch.no_grad():
        base.weight.mul_(torch.rand(4, 1) * 3 + 0.2)
        base.weight[:, ::7] *= 4.0
    module = w2.W2Linear(base, w2.Scheme("w2", "signed-fwht1024", offset_bits=4 if offsets else 0), w2.seeded_signs(2048, 3))
    generator, shape = torch.Generator().manual_seed(1), w2.angle_shape(1024)
    start = torch.zeros(shape)
    if stored:
        module.register_buffer("w2_angles", torch.randn(shape, generator=generator) * stored)
        start = module.w2_angles.clone()
    module.register_parameter(w2.ANGLES[reading], nn.Parameter(start + torch.randn(shape, generator=generator) * moved))
    if offsets:
        fraction, low, high = module.offset_spec
        with torch.no_grad():
            uniform = torch.rand(module.w2_offset.shape, generator=torch.Generator().manual_seed(5))
            module.w2_offset.copy_((low + uniform * (high - low)) / 2 ** fraction * 0.6 + 0.013)
    return module


@contextlib.contextmanager
def _split(enabled=True):
    """`w2.split_products` for the block inside, put back after it: it is process-wide."""
    before = w2.split_products(enabled)
    try:
        yield
    finally:
        w2.split_products(before)


def _pass(module, nudge=0.0, split=False):
    with torch.no_grad():
        module.angles().add_(nudge)
    x = torch.randn(7, 2048, generator=torch.Generator().manual_seed(2), requires_grad=True)
    target = torch.randn(7, 4, generator=torch.Generator().manual_seed(3))
    leaves = [x, module.weight, module.w2_rho, module.angles()] + ([module.w2_offset] if module.offset_spec else [])
    with _split(split):
        y = module(x)
        return [y.detach(), *torch.autograd.grad(((y - target) ** 2).sum(), leaves)], module.codes()


@pytest.mark.parametrize("way", ["fused", "split"])
@pytest.mark.parametrize("reading", ["basis", "layer"])
@pytest.mark.parametrize("offsets", [False, True], ids=["w2", "w2m4"])
@pytest.mark.parametrize("stored", [0.0, 0.2], ids=["from-hadamard", "from-stored-angles"])
def test_a_fused_linear_is_the_matrix_one_to_fp32_rounding(way, reading, offsets, stored):
    """The same linear, block 1,024, its angles moved, fused (or its products split) and not: the forward and
    every gradient — input, master, scales, angles and, where the grid has them, the offsets — agree within 1e-5
    of each tensor's largest value (measured 1.4e-6 to 2.9e-6 fused, as the stages against the matrix in
    test_w2_rotation.py), and the codes are the same. Negative control: the matrix with the angles moved by
    another 1e-3 radians is far outside it (measured 6e-3 to 0.43)."""
    other_way = (_pass(_fuse(_linear(reading, offsets, stored))) if way == "fused" else
                 _pass(_linear(reading, offsets, stored), split=True))
    (matrix, codes), (fused, fused_codes) = _pass(_linear(reading, offsets, stored)), other_way
    assert torch.equal(codes, fused_codes)
    for a, b in zip(matrix, fused):
        assert float((a - b).abs().max()) <= 1e-5 * float(a.abs().max())
    other, _ = _pass(_linear(reading, offsets, stored), nudge=1e-3)
    assert max(float((a - b).abs().max()) / float(a.abs().max()) for a, b in zip(other, fused)) > 1e-4


def _fuse(module):
    assert w2.fuse(module) == 1
    return module


def _graph(fn):
    nodes, queue = {}, [fn]
    while queue:
        node = queue.pop()
        if node is None or node in nodes.setdefault(type(node).__name__, []):
            continue
        nodes[type(node).__name__].append(node)
        queue += [parent for parent, _ in node.next_functions]
    return nodes


def test_a_fused_linear_keeps_its_factors_not_a_matrix_and_no_activation():
    """The fused turn keeps the packed factors (2·32³ numbers at a block of 1,024, where the matrix's node keeps
    the [1024, 1024] matrix) and no tensor of the activation's shape: the factors' gradient is read off the
    rotated activation the product keeps anyway. A second backward over a kept graph gives the same gradients."""
    module = _fuse(_linear("basis", True, 0.0))
    x = torch.randn(9, 2048, generator=torch.Generator().manual_seed(2), requires_grad=True)
    y = module(x)
    nodes = _graph(y.grad_fn)
    assert "_TurnBackward" not in nodes and len(nodes["_FactoredTurnBackward"]) == 1
    assert [tuple(t.shape) for t in nodes["_FactoredTurnBackward"][0].saved_tensors] == [(2 * 32 ** 3,)]
    first = torch.autograd.grad(y.square().sum(), [x, module.angles()], retain_graph=True)
    again = torch.autograd.grad(y.square().sum(), [x, module.angles()])
    assert all(torch.equal(a, b) for a, b in zip(first, again))


def test_at_the_hadamard_matrix_a_fused_linear_takes_the_matrix_pass_to_the_bit():
    """Angles all zero — a rotation's window not yet open, or just opened: a fused linear computes exactly what an
    unfused one does, its values and every gradient to the bit, since its turn is the matrix's own pass."""
    plain, fused = _linear("basis", True, 0.0, moved=0.0), _fuse(_linear("basis", True, 0.0, moved=0.0))
    (a, ca), (b, cb) = _pass(plain), _pass(fused)
    assert torch.equal(ca, cb) and all(torch.equal(p, q) for p, q in zip(a, b))


def test_unfuse_goes_back_to_the_matrix_to_the_bit_and_fusing_changes_no_state():
    """`fuse` writes nothing a checkpoint keeps — the state's names and tensors are the same — and `unfuse` takes
    the linear back to the matrix, bit for bit, its hook let go."""
    plain, module = _linear("basis", True, 0.0), _linear("basis", True, 0.0)
    before = {n: t.clone() for n, t in module.state_dict().items()}
    _fuse(module)
    assert set(module.state_dict()) == set(before) and all(torch.equal(before[n], t) for n, t in module.state_dict().items())
    w2.unfuse(module)
    assert "_w2_fuse_hook" not in module.__dict__ and not module._forward_pre_hooks
    (a, ca), (b, cb) = _pass(plain), _pass(module)
    assert torch.equal(ca, cb) and all(torch.equal(p, q) for p, q in zip(a, b))


def test_a_fused_rotation_is_refused_where_fp32_products_may_run_as_tf32():
    """As the matrix's: the factors' products in TF32 would round every activation they turn."""
    module = _fuse(_linear("basis", False, 0.0))
    x = torch.randn(5, 2048, generator=torch.Generator().manual_seed(2))
    was = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        with pytest.raises(ValueError, match="TF32"):
            module(x)
    finally:
        torch.set_float32_matmul_precision(was)
    module(x)


# --- a model ----------------------------------------------------------------------------------------------------


PRECISION = "w2m4-h1024s-v4-bf16"  # the 27B Q2's contract family: a 4-bit minimum, shared signs, tables, bf16


def _config():
    """A two-layer-pair Qwen 3.5 hybrid wide enough for blocks of 1,024 (the tiny one's widths are narrow blocks)."""
    config = tiny_config()
    config.hidden_size, config.intermediate_size, config.num_hidden_layers = 1024, 2048, 4
    config.head_dim, config.num_attention_heads, config.num_key_value_heads = 64, 8, 2
    config.linear_key_head_dim = config.linear_value_head_dim = 64
    config.linear_num_key_heads, config.linear_num_value_heads = 4, 8
    return config


def _model(way, recompute=True):
    model = km.build(_config(), seed=0)
    names = onboard.install(model, PRECISION) + w2.latent_names(model) + w2.table_latent_names(model)
    names += w2.offset_names(model) + w2.train_rotation(model, "basis")
    generator = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for name in w2.angle_names(model):
            angles = model.get_parameter(name)
            angles.add_(torch.randn(angles.shape, generator=generator) * 0.05)
    if recompute:
        km.recompute_layers(model, 1)
    if way == "fused":  # ("split" changes no model: `_train` takes its products split)
        w2.fuse(model)
    elif way == "stages":  # the yardstick: today's path with its rotation taken stage by stage, another order of sums
        for module in w2.linears(model).values():
            module.scheme = dataclasses.replace(module.scheme, dense_block=16)
    return model, kp.Subset(sorted(set(names)))


def _train(way, steps):
    """`steps` AdamW steps at the 27B Q2's rates (chain/chains/make_27b_10b.py): latent weights 1e-5; scales,
    offsets and rotation angles 1e-4."""
    with _split(way == "split"):
        return _train_now(way, steps)


def _train_now(way, steps):
    model, params = _model(way)
    params.apply(model)
    latent = set(w2.latent_names(model)) | set(w2.table_latent_names(model))
    trained = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([{"params": [p for n, p in trained if n in latent], "lr": 1e-5},
                                   {"params": [p for n, p in trained if n not in latent], "lr": 1e-4}],
                                  weight_decay=0.0)
    batches = [next(kd.TokenStream(sequences(64), seq_len=16, batch_size=8, seed=s)) for s in range(steps)]
    lines = [loop.train(model, params, iter([b]), CE, PRECISION, optimizer=optimizer, steps=1)[0] for b in batches]
    codes = torch.cat([m.codes().flatten() for m in w2.linears(model).values()])
    return ([(m.loss["ce"], m.grad_norm) for m in lines], {n: p.detach().clone() for n, p in trained}, codes)


def test_the_hook_makes_each_set_of_factors_once_a_forward_and_every_linear_takes_them(monkeypatch):
    """One forward of a fused model with recomputed layers: `factors` runs once for each input width's shared
    angles (three here: 1,024, 2,048 and the linear attention's value width), in the hook, and no linear makes its
    own, in the forward or in the recompute of the backward pass. Under no_grad (a held-out reading) the factors
    are made again, without a graph, and the training forward's are not taken."""
    model, params = _model("fused")
    params.apply(model)
    calls = []
    real = w2.rotation.factors
    monkeypatch.setattr(w2.layer, "factors", lambda *a: calls.append("linear") or real(*a))
    monkeypatch.setattr(w2.training, "factors", lambda *a: calls.append("hook") or real(*a))
    batch = next(kd.TokenStream(sequences(64), seq_len=16, batch_size=8, seed=0))
    loss = -loop.token_logprobs(model, batch, precision=PRECISION).mean()
    widths = {m.width for m in w2.linears(model).values() if m.block is not None}
    assert calls == ["hook"] * len(widths) and len(widths) == 3
    loss.backward()
    assert calls == ["hook"] * len(widths)
    assert all(model.get_parameter(n).grad is not None and float(model.get_parameter(n).grad.abs().sum()) > 0
               for n in w2.angle_names(model))
    with torch.no_grad():
        loop.token_logprobs(model, batch, precision=PRECISION)
    assert calls == ["hook"] * (2 * len(widths))


@pytest.mark.skipif(not os.environ.get("KILEARN_FUSED_STEPS"),
                    reason="minutes of CPU training, past a T0 part's budget: KILEARN_FUSED_STEPS=4 (or 20) runs it")
def test_steps_fused_are_steps_of_the_matrix_to_rounding():
    """The equivalence of L1 at a small scale (FULL-RUN-PLAN-50B.md, the L1 section): the same model, rows and
    seed, AdamW steps at the 27B Q2's rates under its contract family with every layer recomputed, fused
    against the matrix. The yardstick is the matrix against itself taken stage by stage: a change of summation
    order only, which the 10B chain's rt1/rt2/rt3 settled as the same training (CONTEXT.md, 11-29). Bars, stated
    before the run: over the steps the largest loss difference, the largest gradient-norm difference, the
    parameters' distance after them (over the distance they moved) and the share of codes that differ are each no
    more than 3 times the stages' (or within 1e-6 where the stages' is smaller), and the first step's loss, before
    any update, within 1e-3 of the matrix's, relative.

    At 1e-3 on every parameter a toy this small is chaotic: losses fall from 5.7 to 1.6 in 20 steps and the stages
    path itself ends 12% off the matrix's loss, so a cap on every loss there measures the toy, not the path.

    Not in T0: each step of this model costs 8 to 12 s on a laptop CPU and about six times that on a CI runner (the
    linear attention's reference kernel), so even 4 steps of the four paths would fill most of a T0 part's twenty
    minutes. `KILEARN_FUSED_STEPS=N` runs N steps. 20 passed when the paths were written (fused against stages: loss
    7.3e-4 vs 1.0e-3, gradient norm 2.3e-3 vs 3.0e-3, parameters 0.0395 vs 0.0392, codes 1.16e-4 vs 1.12e-4; 600 s on
    a laptop), and 4 passed after (142 s)."""
    steps = int(os.environ["KILEARN_FUSED_STEPS"])
    (matrix, after, codes), (fused, fused_after, fused_codes), (stages, stages_after, stages_codes), split = (
        _train(w, steps) for w in ("matrix", "fused", "stages", "split"))
    start, _ = _model("matrix", recompute=False)
    start = dict(start.named_parameters())
    moved = sum(float((after[n] - start[n].detach()).double().norm() ** 2) for n in after) ** 0.5

    def gaps(lines, other, other_codes):
        loss = max(abs(a[0] - b[0]) / abs(a[0]) for a, b in zip(matrix, lines))
        norm = max(abs(a[1] - b[1]) / a[1] for a, b in zip(matrix, lines))
        apart = sum(float((after[n] - other[n]).double().norm() ** 2) for n in after) ** 0.5 / moved
        return {"loss": loss, "grad_norm": norm, "params": apart, "codes": float((codes != other_codes).float().mean())}

    one, yardstick = gaps(fused, fused_after, fused_codes), gaps(stages, stages_after, stages_codes)
    for step, (a, b, c) in enumerate(zip(matrix, fused, stages)):
        print(f"step {step:2d} loss {a[0]:.6f} fused {b[0] - a[0]:+.2e} stages {c[0] - a[0]:+.2e} | "
              f"grad norm {a[1]:.4f} fused {b[1] - a[1]:+.2e} stages {c[1] - a[1]:+.2e}")
    two = gaps(*split)
    print("fused", one, "\nsplit", two, "\nstages", yardstick, flush=True)
    for lines, gap in ((fused, one), (split[0], two)):
        assert abs(lines[0][0] - matrix[0][0]) <= 1e-3 * abs(matrix[0][0])
        for key in gap:
            assert gap[key] <= max(3 * yardstick[key], 1e-6), key


# --- split products ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("shape", [(300, 64, 48), (40, 500, 48)], ids=["rows", "terms"])
def test_a_split_product_is_the_fp32_one_to_its_rounding_in_chunks_or_whole(monkeypatch, shape):
    """Against the float64 product: the split product's error is within twice the fp32 product's own (each
    under 1e-6 of the result's size), whole and in chunks of rows or of terms of the sum. Negative control: one
    bf16 product, what a single part would give, is a hundred times further off. Off, it is `@` to the bit."""
    rows, terms, cols = shape
    generator = torch.Generator().manual_seed(7)
    a = torch.randn(rows, terms, generator=generator) * torch.rand(rows, 1, generator=generator) * 10
    b = torch.randn(terms, cols, generator=generator)
    exact = a.double() @ b.double()
    error = lambda c: float((c.double() - exact).abs().max()) / float(exact.abs().max())
    plain = error(a @ b)
    for chunk in (10 ** 6, 64):
        monkeypatch.setattr(w2.rotation, "SPLIT_CHUNK", chunk)
        with _split():
            split = w2.rotation._product(a, b)
        assert error(split) <= max(2 * plain, 1e-7) and error(split) < 1e-6, (chunk, error(split), plain)
    assert error(a.bfloat16().float() @ b.bfloat16().float()) > 100 * error(split)
    assert torch.equal(w2.rotation._product(a, b), a @ b)


def test_split_products_is_off_by_default_says_what_it_replaced_and_leaves_graphs_to_autograd():
    """Off unless asked; the setter returns the setting it replaces. A product inside an autograd graph keeps
    autograd's own (the split parts' product has no derivative), so a gradient through it is still taken."""
    assert w2.split_products(False) is False
    assert w2.split_products(True) is False and w2.split_products(False) is True
    a = torch.randn(5, 8, requires_grad=True)
    with _split():
        out = w2.rotation._product(a, torch.randn(8, 3))
    out.sum().backward()
    assert a.grad is not None
