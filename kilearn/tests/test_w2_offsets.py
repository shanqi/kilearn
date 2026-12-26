"""T0: the four-level grid with group offsets (the precision spec, "Group offsets"). A `w2m<b>` contract gives
each group of 32 an offset of b bits: the group decodes to scale × (level + k / 2^f), and its latents are held
relative to that grid. With every offset zero it is the four-level grid to the bit; with an offset of one scale a
group holds a zero. Each claim has a negative control."""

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
from kilearn.testing import sequences, tiny_config

# The study shapes (conftest.py), and those whose support records its admissions read.
pytestmark = [pytest.mark.t0, pytest.mark.usefixtures("two_bit_shapes"),
              pytest.mark.shape_records("w2-h1024s-v4-bf16", "w2-h1024s-v4-fp32", "w2m1-h1024s-v4-fp32",
                                        "w2m1-h32-v4-fp32", "w2m4-h1024s-v4-bf16", "w2m4-h32-v4-bf16",
                                        "w2m4-h32-v4-fp32", "w2m8-h1024s-v4-bf16")]

CE = [ks.CrossEntropy()]
BITS = [1, 4, 8]


def _batch(seed=0):
    return next(kd.TokenStream(sequences(64), seq_len=16, batch_size=8, seed=seed))


@pytest.fixture(scope="module")
def pretrained():
    model = km.build(tiny_config(), seed=0)
    loop.train(model, kp.Full(), iter(_batch, None), CE, "fp32", steps=60,
               optimizer=torch.optim.AdamW(model.parameters(), lr=3e-3))
    model.zero_grad(set_to_none=True)
    return model


def _linear(bits, *, offsets="zero", width=96, out=6, block=32):
    """One two-bit linear in blocks of 32 (or `block`) with group offsets of `bits` (0: none), with weights beyond
    the outer level in every row. Returns it with the weight it was made from."""
    torch.manual_seed(0)
    base = nn.Linear(width, out, bias=False)
    with torch.no_grad():
        base.weight.mul_(torch.rand(out, 1) * 3 + 0.2)
        base.weight[:, ::7] *= 4.0
    scheme = w2.Scheme("w2", f"signed-fwht{block}", offset_bits=bits)
    return w2.W2Linear(base, scheme, w2.seeded_signs(width, 3), offsets=offsets), base.weight.detach().clone()


def _spread(module, share=0.6, seed=5):
    """Latents over most of the width's range, off its steps, and scales moved from their start."""
    fraction, low, high = module.offset_spec
    low, high = low / 2 ** fraction, high / 2 ** fraction
    with torch.no_grad():
        uniform = torch.rand(module.w2_offset.shape, generator=torch.Generator().manual_seed(seed))
        module.w2_offset.copy_((low + uniform * (high - low)) * share + 0.013)
        module.w2_rho.add_(0.1 * torch.randn(module.w2_rho.shape, generator=torch.Generator().manual_seed(seed + 1)))


# --- the grid ---------------------------------------------------------------------------------------------------


def test_an_offset_is_a_number_of_steps_of_the_groups_scale_and_the_widths_are_nested():
    """1 bit: whole scales, 0 or 1. 4 bits: quarter scales, −8 … 7. 8 bits: 32nds, −128 … 127. Every value a
    narrower width can hold, the wider ones hold too. A latent is held to the range and rounded to the nearest
    step, a tie to the even one. The ternary grid and a basis without a transform take no offset."""
    assert w2.OFFSETS == {0: None, 1: (0, 0, 1), 4: (2, -8, 7), 8: (5, -128, 127)}
    values = {bits: {k / 2 ** f for k in range(low, high + 1)} for bits, (f, low, high) in list(w2.OFFSETS.items())[1:]}
    assert values[1] == {0.0, 1.0} and values[1] < values[4] < values[8]
    assert (min(values[4]), max(values[4]), min(values[8]), max(values[8])) == (-2.0, 1.75, -4.0, 3.96875)
    assert {-1.0, 1.0} <= values[4]  # both grids with a zero
    latent = torch.tensor([-9.0, -0.3, 0.124, 0.126, 0.375, 0.49, 0.51, 1.2, 9.0])
    assert w2._offset_value(latent, w2.OFFSETS[1]).tolist() == [0, 0, 0, 0, 0, 0, 1, 1, 1]
    assert w2._offset_value(latent, w2.OFFSETS[4]).tolist() == [-2, -0.25, 0, 0.25, 0.5, 0.5, 0.5, 1.25, 1.75]
    assert w2._offset_value(torch.tensor([0.125, 0.375]), w2.OFFSETS[4]).tolist() == [0.0, 0.5]  # ties to the even step
    assert w2._offset_value(latent, w2.OFFSETS[8]).tolist()[1:4] == [-0.3125, 0.125, 0.125]
    for refused in (dict(grid="t128", transform="signed-fwht128", offset_bits=1), dict(offset_bits=4),
                    dict(transform="signed-fwht32", offset_bits=2)):
        with pytest.raises(ValueError, match="offset"):
            w2.Scheme(**refused)
    assert w2.Scheme("w2", "signed-fwht32", offset_bits=4) != w2.H32  # another scheme: another contract


@pytest.mark.parametrize("bits", BITS)
def test_with_every_offset_zero_the_grid_is_the_four_level_grid_to_the_bit(bits):
    """The output, and the gradient of the input, the master and the scales, are the plain linear's bit for bit.
    The offsets have a gradient of their own, from every weight of their group, and at the low end of a 1-bit
    range only where the step would lead inside."""
    module, _ = _linear(bits)
    plain, _ = _linear(0)
    x = torch.randn(9, 96, generator=torch.Generator().manual_seed(2), requires_grad=True)
    target = torch.randn(9, 6, generator=torch.Generator().manual_seed(3))
    assert "w2_offset" in dict(module.named_parameters()) and "w2_offset" not in dict(plain.named_parameters())
    assert tuple(module.w2_offset.shape) == tuple(module.w2_rho.shape) and not bool(module.w2_offset.any())
    assert torch.equal(module(x), plain(x)) and torch.equal(module.fast_weight(), plain.fast_weight())
    assert torch.equal(module.codes(), plain.codes()) and torch.equal(module.hard_weight(), plain.hard_weight())
    mine = torch.autograd.grad(((module(x) - target) ** 2).sum(), [x, module.weight, module.w2_rho, module.w2_offset])
    theirs = torch.autograd.grad(((plain(x) - target) ** 2).sum(), [x, plain.weight, plain.w2_rho])
    assert all(torch.equal(a, b) for a, b in zip(mine, theirs))
    assert float(mine[3].norm()) > 1.0 and (bits != 1 or bool((mine[3] <= 0).all()))  # at 0, the low end of 1 bit
    assert w2.offset_names(nn.ModuleList([module, plain])) == ("0.w2_offset",)


@pytest.mark.parametrize("bits", BITS)
def test_a_group_decodes_to_its_scale_times_the_level_plus_the_offset(bits):
    """By hand from the stored pieces: the code decided on the master with the plain thresholds — the master is
    the weight less s·o — and the value s × (level + o), exact in fp32. So the weight itself is the master plus
    s·o (`weight_in_basis`), and an offset moves a group's values without touching a code. With an offset of one
    scale a group's values are s × (−2, 0, +2, +4): it holds a zero. The plain linear of the export computes the
    same function."""
    module, _ = _linear(bits)
    _spread(module)
    offset, scale = module._offset_now(), module.scales()
    fraction, low, high = module.offset_spec
    steps = offset * 2 ** fraction
    assert torch.equal(steps, steps.round()) and float(steps.min()) >= low and float(steps.max()) <= high
    assert len(offset.unique()) > 1
    groups = module.weight.detach().unflatten(1, (-1, 32))
    codes = w2.quantize(groups, scale)
    assert torch.equal(codes.flatten(1), module.codes())
    by_hand = (w2.dequantize(codes, scale) + (scale * offset)[..., None]).flatten(1)
    assert torch.equal(by_hand, module.fast_weight()) and torch.equal(by_hand, module.hard_weight())
    assert not torch.equal(w2.dequantize(codes, scale).flatten(1), module.fast_weight())  # the offset is in the value
    assert torch.equal(module.weight_in_basis(), (groups + (scale * offset)[..., None]).flatten(1))
    before = module.codes().clone()
    with torch.no_grad():
        module.w2_offset.add_(0.6)
    assert torch.equal(module.codes(), before) and not torch.equal(module.fast_weight(), by_hand)  # no code follows an offset
    with torch.no_grad():
        module.w2_offset.sub_(0.6)
    x = torch.randn(4, 96, generator=torch.Generator().manual_seed(4))
    out_plain, out_module = F.linear(x, w2.dense_weight(module)), module(x).detach()
    assert float((out_plain - out_module).abs().max()) < 1e-5 * float(out_module.abs().max())
    with torch.no_grad():
        module.w2_offset.fill_(1.0)
    levels = (module.fast_weight().unflatten(1, (-1, 32)) / module.scales()[..., None]).unique().tolist()
    assert levels == [-2.0, 0.0, 2.0, 4.0]
    with torch.no_grad():
        module.w2_offset.fill_(0.0)
    assert (module.fast_weight().unflatten(1, (-1, 32)) / module.scales()[..., None]).unique().tolist() == [-3.0, -1.0, 1.0, 3.0]


# --- the gradients ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("bits", BITS)
@pytest.mark.parametrize("frozen", [False, True], ids=["latent", "held-codes"])
def test_the_lean_backward_is_the_graphs_with_offsets(bits, frozen):
    """Input, master, scales and offsets: the hand-written backward against autograd through `hard_weight()`. An
    offset's gradient is s × the summed gradient of its group's weights, all of them, whether the codes are
    decided from the master or held: the exact derivative of the forward. Negative control: the gradient of the
    clipped weights alone, which is what an offset under fixed weights would take."""
    module, _ = _linear(bits)
    _spread(module)
    if frozen:
        module.freeze()
    x = torch.randn(9, 96, generator=torch.Generator().manual_seed(2), requires_grad=True)
    target = torch.randn(9, 6, generator=torch.Generator().manual_seed(3))
    leaves = [x, module.w2_rho, module.w2_offset] + ([] if frozen else [module.weight])
    lean = torch.autograd.grad(((module(x) - target) ** 2).sum(), leaves)
    rotated = w2.signed_fwht(x, module.w2_signs, 32)
    whole = torch.autograd.grad(((F.linear(rotated, module.hard_weight()) - target) ** 2).sum(), leaves)
    for a, b in zip(lean, whole):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5 * float(b.abs().max()))
    assert all(float(g.norm()) > 0 for g in lean)
    # The offset's gradient by its definition, on dL/dŵ taken from the graph.
    hard = module.hard_weight().detach().requires_grad_()
    (to_hard,) = torch.autograd.grad(((F.linear(rotated.detach(), hard) - target) ** 2).sum(), hard)
    scale, offset = module.scales(), module._offset_now()
    z = module.weight.detach().unflatten(1, (-1, 32)) / scale[..., None]
    by_hand = to_hard.unflatten(1, (-1, 32)).sum(-1) * scale
    clipped_only = (to_hard.unflatten(1, (-1, 32)) * (z.abs() >= 3)).sum(-1) * scale
    inside = (module.w2_offset > module.offset_spec[1] / 2 ** module.offset_spec[0]) & (
        module.w2_offset < module.offset_spec[2] / 2 ** module.offset_spec[0])
    assert bool(inside.any())
    torch.testing.assert_close(lean[2][inside], by_hand.detach()[inside], rtol=1e-4, atol=1e-5 * float(by_hand.abs().max()))
    assert float((lean[2][inside] - clipped_only[inside]).norm() / lean[2][inside].norm()) > 0.3


def test_a_latent_on_an_end_of_its_range_takes_only_a_gradient_that_leads_back():
    """A 1-bit offset starts on the low end of its range. A gradient whose descent step would take the latent
    further out is dropped; one that leads inside passes; inside the range every gradient passes. Without that a
    latent stepped past an end would stay there with no gradient at all."""
    latent = torch.tensor([-0.5, 0.0, 0.0, 0.4, 1.0, 1.0, 1.7]).requires_grad_()
    gradient = torch.tensor([1.0, 1.0, -1.0, 1.0, 1.0, -1.0, -1.0])
    (held,) = torch.autograd.grad(w2._Offset.apply(latent, w2.OFFSETS[1]), latent, gradient)
    assert held.tolist() == [0.0, 0.0, -1.0, 1.0, 1.0, 0.0, 0.0]
    (back,) = torch.autograd.grad(w2._Offset.apply(latent, w2.OFFSETS[1]), latent, -gradient)
    assert back.tolist() == [-1.0, -1.0, 0.0, -1.0, 0.0, 1.0, 1.0]
    assert w2._Offset.apply(latent, w2.OFFSETS[1]).tolist() == [0, 0, 0, 0, 1, 1, 1]


# --- a trained rotation on a grid with offsets ------------------------------------------------------------------


def _turning(reading, block, width, *, stored=0.0, moved=0.3):
    """A 4-bit-offset linear with spread offsets whose rotation trains in `reading`, its angles `moved` radians
    from where its master is stored (the Hadamard matrix, or stored angles)."""
    module, weight = _linear(4, width=width, block=block)
    _spread(module)
    generator, shape = torch.Generator().manual_seed(1), w2.angle_shape(block)
    start = torch.zeros(shape)
    if stored:
        module.register_buffer("w2_angles", torch.randn(shape, generator=generator) * stored)
        start = module.w2_angles.clone()
    module.register_parameter(w2.ANGLES[reading], nn.Parameter(start + torch.randn(shape, generator=generator) * moved))
    return module, weight


TURNS = [(32, 96), (128, 256)]


@pytest.mark.parametrize("reading", ["basis", "layer"])
@pytest.mark.parametrize("block,width", TURNS, ids=["matrix", "staged"])
@pytest.mark.parametrize("stored", [0.0, 0.2], ids=["from-hadamard", "from-stored-angles"])
def test_with_a_moved_rotation_and_offsets_the_lean_backward_is_the_graphs(reading, block, width, stored):
    """Input, master, scales, offsets and angles, with the rotation moved and the offsets spread: the lean
    backward against autograd through the product with the matrix and `hard_weight()`. As a basis the weight
    itself, the master plus s·o, is taken to the basis in use and measured from the grid again, so the scales and
    the offsets take a term from the rotation; with the angles' gradient off the others are the same ones.
    Negative control: without that term the offsets' gradient is another one."""
    module, _ = _turning(reading, block, width, stored=stored)
    x = torch.randn(9, width, generator=torch.Generator().manual_seed(2), requires_grad=True)
    target = torch.randn(9, 6, generator=torch.Generator().manual_seed(3))
    leaves = [x, module.weight, module.w2_rho, module.w2_offset, module.angles()]
    lean = torch.autograd.grad(((module(x) - target) ** 2).sum(), leaves)
    rotated = ((x * module.w2_signs.float()).reshape(-1, block) @ w2._butterfly(module.angles(), block)).view_as(x)
    whole = torch.autograd.grad(((F.linear(rotated, module.hard_weight()) - target) ** 2).sum(), leaves)
    for a, b in zip(lean, whole):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5 * float(b.abs().max()))
    assert all(float(g.norm()) > 0 for g in lean) and torch.equal(module.fast_weight(), module.hard_weight())
    module.angles().requires_grad_(False)
    still = torch.autograd.grad(((module(x) - target) ** 2).sum(), leaves[:4])
    for a, b in zip(still, whole):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5 * float(b.abs().max()))
    if reading == "basis":
        hard = module.hard_weight().detach().requires_grad_()
        (to_hard,) = torch.autograd.grad(((F.linear(rotated.detach(), hard) - target) ** 2).sum(), hard)
        direct = to_hard.unflatten(1, (-1, 32)).sum(-1) * module.scales()
        inside = (module.w2_offset > -2) & (module.w2_offset < 1.75)
        assert float((lean[3][inside] - direct[inside]).norm() / lean[3][inside].norm()) > 0.05


@pytest.mark.parametrize("block,width", TURNS, ids=["matrix", "staged"])
@pytest.mark.parametrize("stored", [0.0, 0.2], ids=["from-hadamard", "from-stored-angles"])
def test_as_a_basis_a_rotation_leaves_the_weight_of_a_grid_with_offsets_where_it_was(block, width, stored):
    """The weight itself — master plus s·o — in the basis in use, taken back by the rotation in use, is the weight
    the stored master and offsets stand for in the stored basis taken back by the stored rotation: to 2e-6 of its
    largest value. The angles' gradient is autograd's in float64 on the function that says so, y = W·x + E·R(θ)·x
    with W fixed and E the rounding error on the grid with offsets (within 1e-5 of its norm). `fix_rotation`
    writes the master in the new basis without changing a bit of the forward."""
    module, _ = _turning("basis", block, width, stored=stored)
    signs, shift = module.w2_signs.double(), module._offset_shift().double()
    B = w2._butterfly(module.angles().detach().double(), block)
    kept = module._buffers.get("w2_angles")
    Bs = w2._butterfly(torch.zeros(w2.angle_shape(block), dtype=torch.float64) if kept is None else kept.double(), block)
    back = lambda t, matrix: w2._turned(t, matrix.T, block) * signs
    in_use = back(module._master().double() + shift, B)
    stored_weight = back(module.weight.detach().double() + shift, Bs)
    assert float((in_use - stored_weight).abs().max()) < 2e-6 * float(stored_weight.abs().max())
    assert float((back(module.weight.detach().double() + shift, B) - stored_weight).abs().max()) > 0.1 * float(stored_weight.abs().max())

    x = torch.randn(9, width, generator=torch.Generator().manual_seed(2))
    target = torch.randn(9, 6, generator=torch.Generator().manual_seed(3))
    y = module(x)
    ((y - target) ** 2).sum().backward()
    theta = module.angles().detach().double().requires_grad_()
    turned = w2._butterfly(theta, block)
    scale, offset = module.scales().detach().double()[..., None], module._offset_now().double()[..., None]
    weight = module.weight.detach().double() + shift
    master = (weight.reshape(-1, block) @ (Bs.T @ turned)).view_as(weight) - shift
    z = master.unflatten(1, (-1, 32)) / scale
    q = w2._fast_levels(master.detach().float().unflatten(1, (-1, 32)), scale.float(), w2.W2).double()
    hard = ((q + (z.detach().abs() < 3).double() * (z - z.detach()) + offset) * scale).flatten(1)
    spun = ((x.double() * signs).reshape(-1, block) @ turned).view(9, width)
    fixed = ((master + shift).reshape(-1, block) @ turned.T).view_as(weight).mul(signs).detach()  # W: it does not move
    reference_y = x.double() @ fixed.T + spun @ (hard - master - shift).T
    (reference,) = torch.autograd.grad(((reference_y - target.double()) ** 2).sum(), theta)
    assert float((y.detach().double() - reference_y).abs().max()) < 1e-5 * float(reference_y.abs().max())
    assert float(reference.norm()) > 1.0 and float((module.angles().grad.double() - reference).norm() / reference.norm()) < 1e-5

    before = module(x).detach()
    container = nn.ModuleList([module])
    assert w2.fix_rotation(container) == 1 and module.trained_angles() == (None, None)
    assert torch.equal(module(x), before) and torch.equal(module.w2_offset.detach(), module._offset_now() * 0 + module.w2_offset.detach())


@pytest.mark.parametrize("reading", ["basis", "layer"])
@pytest.mark.parametrize("precision", ["w2m4-h32-v4-fp32", "w2m4-h1024s-v4-bf16"])
def test_a_rotation_trains_on_a_model_with_offsets_and_until_an_angle_moves_changes_nothing(pretrained, precision, reading):
    """`train_rotation` on a `w2m` contract, each linear's own angles or one set an input width: with fitted
    offsets and angles at zero the loss and every other gradient are the fixed-rotation model's bit for bit, the
    offsets' among them, and the angles have theirs. With recomputed layers and moved angles every gradient is
    the kept pass's, to the bit under bf16 compute. Signs stay refused on this grid."""
    fixed, trained = copy.deepcopy(pretrained), copy.deepcopy(pretrained)
    names = (onboard.install(fixed, precision, offsets="fit") + w2.latent_names(fixed) + w2.table_latent_names(fixed)
             + w2.offset_names(fixed))
    onboard.install(trained, precision, offsets="fit")
    angles = w2.train_rotation(trained, reading)
    assert len(angles) == (25 if "h32" in precision else len({m.width for m in w2.linears(trained).values()}))
    batch = _batch()
    loss, grads = _step(fixed, precision, names, batch)
    loss_trained, grads_trained = _step(trained, precision, names + angles, batch)
    assert loss_trained == loss and all(torch.equal(grads[n], grads_trained[n]) for n in grads)
    assert set(grads_trained) - set(grads) == set(angles) and all(float(grads_trained[n].abs().sum()) > 0 for n in angles)
    assert any(n.endswith(".w2_offset") and float(g.abs().sum()) > 0 for n, g in grads.items())
    with pytest.raises(ValueError, match="group offsets"):
        w2.train_signs(fixed)

    def step(every):
        model = copy.deepcopy(pretrained)
        onboard.install(model, precision, offsets="fit")
        w2.train_rotation(model, reading)
        generator = torch.Generator().manual_seed(5)
        with torch.no_grad():
            for name in w2.angle_names(model):
                model.get_parameter(name).add_(0.2 * torch.randn(model.get_parameter(name).shape, generator=generator))
        if every:
            km.recompute_layers(model, every)
        return _step(model, precision, names + angles, batch)

    (kept_loss, kept), (again_loss, again) = step(0), step(1)
    # The moved angles move the loss by over 1% of it: by more than ten times what a recomputed pass may differ by
    # (1e-5), so rounding alone cannot pass this, on any CPU.
    assert kept_loss != pytest.approx(loss, rel=1e-4)
    if precision.endswith("bf16"):  # to the bit under bf16 compute, as recomputed layers are without a rotation
        assert kept_loss == again_loss and all(torch.equal(kept[n], again[n]) for n in kept)
    else:
        assert kept_loss == pytest.approx(again_loss, rel=1e-5)
        assert all(torch.allclose(kept[n], again[n], rtol=1e-3, atol=1e-5 * float(kept[n].abs().max())) for n in kept)
    assert all(float(kept[n].abs().sum()) > 0 for n in kept if "angles" in n or n.endswith(".w2_offset"))


# --- where the offsets start ------------------------------------------------------------------------------------


@pytest.mark.parametrize("bits", BITS)
def test_fitted_offsets_never_start_a_group_worse_and_keep_an_unmoved_group_to_the_bit(bits):
    """`offsets="fit"`: scale and offset alternately, kept per group only where the squared error falls. On a
    heavy-tailed weight the linear's error falls by more than 5% at 4 and 8 bits (measured 9 to 10%), and at 1 bit
    no group moves: a group's mean is a fraction of a scale. A group that keeps offset 0 keeps its scale to the
    bit. The fit is a descent from the plain grid: it does not look for the grid with a zero, which a ternary
    file's placement sets directly (`ternary.load`)."""
    fitted, weight = _linear(bits, offsets="fit")
    plain, _ = _linear(bits)
    error = lambda module: ((w2.dense_weight(module) - weight) ** 2).unflatten(1, (-1, 32)).sum(-1)
    rotated = lambda module: ((module.fast_weight() - module.weight_in_basis()) ** 2).unflatten(1, (-1, 32)).sum(-1)
    assert bool((rotated(fitted) <= rotated(plain)).all())
    # The weight in its basis is the same one either way: the fit moved the grid, and the master with it.
    assert float((fitted.weight_in_basis() - plain.weight).abs().max()) < 1e-6 * float(plain.weight.abs().max())
    offset = fitted._offset_now()
    kept = offset == 0
    assert torch.equal(fitted.w2_init_scale[kept], plain.w2_init_scale[kept])
    assert torch.equal(fitted.w2_offset.detach(), offset)  # a latent starts on its step
    if bits == 1:
        assert bool(kept.all()) and torch.equal(fitted.fast_weight(), plain.fast_weight())
    else:
        assert 0.3 < float((~kept).float().mean()) and float(error(fitted).sum()) < 0.95 * float(error(plain).sum())
        assert bool((rotated(fitted)[~kept] < rotated(plain)[~kept]).all())
    with pytest.raises(ValueError, match="zero"):
        _linear(bits, offsets="fitted")


# --- a model on a grid with offsets -----------------------------------------------------------------------------


def _step(model, precision, names, batch):
    params = kp.Subset(names)
    params.apply(model)
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.0)
    (metrics,) = loop.train(model, params, iter([batch]), CE, precision, optimizer=optimizer, steps=1)
    return metrics.loss["ce"], {n: p.grad.clone() for n, p in model.named_parameters() if p.requires_grad}


@pytest.mark.parametrize("precision", ["w2m1-h32-v4-fp32", "w2m4-h32-v4-bf16", "w2m8-h1024s-v4-bf16", "w2m1-h1024s-v4-fp32"])
def test_a_model_installed_with_offsets_at_zero_is_the_plain_model_to_the_bit(pretrained, precision):
    """`onboard.install` under a `w2m` contract: every linear has offsets, all zero, and the loss and every
    gradient the plain contract has are that contract's bit for bit; the offsets add a gradient of their own. Its
    sibling by compute dtype is the same grid."""
    plain_precision = precision.replace(f"w2m{kp.contract(precision).w2.offset_bits}", "w2")
    plain, model = copy.deepcopy(pretrained), copy.deepcopy(pretrained)
    names = onboard.install(plain, plain_precision) + w2.latent_names(plain) + w2.table_latent_names(plain)
    onboard.install(model, precision)
    offsets = w2.offset_names(model)
    assert len(offsets) == 25 and w2.offset_names(plain) == () and w2.offsets_in_use(model) == (0.0, 0.0)
    kp.assert_realized(model, precision)
    other = kp.sibling(precision, "bf16" if precision.endswith("fp32") else "fp32")
    assert kp.contract(other).w2 == kp.contract(precision).w2 and other != precision
    batch = _batch()
    loss, grads = _step(plain, plain_precision, names, batch)
    loss_model, grads_model = _step(model, precision, names + offsets, batch)
    assert loss_model == loss and all(torch.equal(grads[n], grads_model[n]) for n in grads)
    assert set(grads_model) - set(grads) == set(offsets) and all(float(grads_model[n].abs().sum()) > 0 for n in offsets)


@pytest.mark.parametrize("precision", ["w2m4-h32-v4-fp32", "w2m8-h1024s-v4-bf16"])
def test_fitted_offsets_start_a_model_nearer_its_weights(pretrained, precision):
    """`offsets="fit"` at install: the squared error of every linear against the weight it was made from is at
    most the zero start's and lower in all, and more than a fifth of the groups move (measured 29% at 4 bits)."""
    zero, fitted = copy.deepcopy(pretrained), copy.deepcopy(pretrained)
    onboard.install(zero, precision)
    onboard.install(fitted, precision, offsets="fit")
    moved, with_zero = w2.offsets_in_use(fitted)
    assert moved > 0.2 and 0.0 <= with_zero < moved
    error = lambda model: {n: float(((w2.dense_weight(m) - pretrained.get_submodule(n).weight) ** 2).sum())
                           for n, m in w2.linears(model).items()}
    a, b = error(zero), error(fitted)
    assert all(b[n] < a[n] for n in a) and sum(b.values()) < 0.97 * sum(a.values())


def _move(model, seed=5):
    for name in w2.offset_names(model):
        _spread(model.get_submodule(name.rpartition(".")[0]), seed=seed)


@pytest.mark.parametrize("precision", ["w2m1-h32-v4-fp32", "w2m4-h1024s-v4-bf16"])
def test_codes_are_held_and_decided_again_with_their_offsets(pretrained, precision):
    """`freeze()` holds the codes; the scores do not change by a bit. While they are held the scales and the
    offsets both move. `thaw()` carries the master by its scale's ratio alone and decides the held codes again:
    a latent held relative to its grid follows its offset by itself."""
    model = copy.deepcopy(pretrained)
    onboard.install(model, precision)
    _move(model)
    batch = _batch()
    assert w2.offsets_in_use(model)[0] > 0.2
    with torch.no_grad():
        before = loop.token_logprobs(model, batch, precision=precision)
    codes = {n: m.codes().clone() for n, m in w2.linears(model).items()}
    for module in w2.linears(model).values():
        module.freeze()
    with torch.no_grad():
        assert torch.equal(loop.token_logprobs(model, batch, precision=precision), before)
        for module in w2.linears(model).values():
            module.w2_rho.add_(0.2)
            module.w2_offset.copy_(module._offset_now() + (0.25 if module.offset_spec[0] else 1.0)).remainder_(2.0 if module.offset_spec[0] else 1.5)
        moved = loop.token_logprobs(model, batch, precision=precision)
        assert not torch.equal(moved, before)
    for name, module in w2.linears(model).items():
        module.thaw()
        assert torch.equal(module.codes(), codes[name]) and "w2_frozen_scale" not in module._buffers
    with torch.no_grad():
        assert torch.equal(loop.token_logprobs(model, batch, precision=precision), moved)


@pytest.mark.parametrize("precision", ["w2m1-h32-v4-fp32", "w2m8-h1024s-v4-bf16"])
def test_a_checkpoint_keeps_the_offsets_and_the_plain_export_folds_them_in(pretrained, precision, tmp_path):
    """A model with moved offsets comes back from a checkpoint with every tensor as it was and scores the same to
    the bit. Its plain export is a model with no two-bit tensor that scores as it does (to 1e-4); with the offsets
    left out it is another model. The packed export, whose format has no place for an offset, is refused, and so
    are trained signs on this grid."""
    model = copy.deepcopy(pretrained)
    onboard.install(model, precision)
    _move(model)
    batch, read_as = _batch(), kp.sibling(precision, "fp32")
    manifest = ck.save(model, tmp_path / "student", precision=precision)
    assert all(name in manifest["tensors"] for name in w2.offset_names(model))
    loaded, read = ck.load(tmp_path / "student")
    assert read["digest"] == manifest["digest"]
    assert all(torch.equal(t, km.stored_state(model)[n]) for n, t in km.stored_state(loaded).items())
    with torch.no_grad():
        scores = loop.token_logprobs(model, batch, precision=read_as)
        assert torch.equal(loop.token_logprobs(loaded, batch, precision=read_as), scores)
    export.plain(tmp_path / "student", tmp_path / "plain")
    plain, _ = ck.load(tmp_path / "plain")
    assert set(km.stored_state(plain)) == set(km.stored_state(pretrained))
    with torch.no_grad():
        assert float((loop.token_logprobs(plain, batch, precision="fp32") - scores).abs().max()) < 1e-4
        for name in w2.offset_names(loaded):
            loaded.get_parameter(name).zero_()
        assert float((loop.token_logprobs(loaded, batch, precision=read_as) - scores).abs().max()) > 0.01
    with pytest.raises(ValueError, match="no place for a group's offset"):
        w2.export(next(iter(w2.linears(model).values())))
    with pytest.raises(ValueError, match="offset"):
        export.packed(tmp_path / "student", tmp_path / "packed")
    with pytest.raises(ValueError, match="group offsets"):
        w2.train_signs(model)


@pytest.mark.parametrize("bits", [1, 4])
def test_training_the_offsets_alone_lowers_the_loss_and_a_shuffled_gradient_does_not(pretrained, bits):
    """Thirty AdamW steps at 0.02 on one batch with every other tensor still. The offsets start at zero and take
    their gradient from every weight of their group: the loss falls from 2.405 to 2.119 at 1 bit, where 47% of the
    groups end on the grid with a zero, and to 2.003 at 4 bits, where 88% leave zero (measured). With each
    linear's gradient permuted among its groups the loss ends within 0.05 of its start (2.405 and 2.395)."""
    precision = f"w2m{bits}-h32-v4-fp32"

    def run(shuffle):
        model = copy.deepcopy(pretrained)
        onboard.install(model, precision)
        names = w2.offset_names(model)
        kp.Subset(names).apply(model)
        latents = [model.get_parameter(n) for n in names]
        optimizer, generator, batch = torch.optim.AdamW(latents, lr=0.02, weight_decay=0.0), torch.Generator().manual_seed(0), _batch()
        mean = lambda: -loop.token_logprobs(model, batch, precision=precision).mean()
        with torch.no_grad():
            start = float(mean())
        for _ in range(30):
            optimizer.zero_grad(set_to_none=True)
            mean().backward()
            if shuffle:
                for latent in latents:
                    latent.grad.copy_(latent.grad.flatten()[torch.randperm(latent.numel(), generator=generator)].view_as(latent))
            optimizer.step()
        with torch.no_grad():
            return start, float(mean()), w2.offsets_in_use(model)

    start, end, (moved, with_zero) = run(False)
    _, control, _ = run(True)
    assert end < start - 0.2 and abs(control - start) < 0.05
    assert (0.3 < moved == with_zero < 0.6) if bits == 1 else (moved > 0.7 and with_zero < 0.1)
