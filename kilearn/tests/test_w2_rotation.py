"""T0: a trained rotation (the precision spec, "Trained rotation"). A rotated two-bit linear mixes its input by
the Hadamard matrix unless `w2.train_rotation` gives it butterfly angles; then every two-by-two mix of the
Hadamard block is turned by its own angle. The angles have two readings — a choice of basis, where the weight
before rounding stays the same function, and a layer, where the rotation turns under a weight that stays where it
is — and each claim has a negative control."""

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
              pytest.mark.shape_records("t128-h1024s-bf16", "w2-h1024s-fp32", "w2-h1024s-v4-bf16")]

CE = [ks.CrossEntropy()]
READINGS = ["basis", "layer"]
# Blocks up to w2.DENSE_BLOCK take the product with a matrix; wider blocks go stage by stage. The default reaches
# 1,024 (every block a model here has); `threshold` runs every claim of this file both ways, the second with the
# matrix kept to blocks of 32 so that the blocks of 128 and 1,024 go stage by stage.
DEFAULT_DENSE_BLOCK = w2.DENSE_BLOCK
SHAPES = [("w2", 32, 64, 6), ("w2", 32, 96, 5), ("t128", 128, 256, 5), ("w2", 1024, 2048, 3)]
IDS = ["w2-h32", "w2-h32-three-blocks", "t128-h128", "w2-h1024"]


@pytest.fixture(autouse=True, params=["products-to-1024", "stages-above-32"])
def threshold(request, monkeypatch):
    monkeypatch.setattr(w2, "DENSE_BLOCK", 1024 if request.param == "products-to-1024" else 32)
    return w2.DENSE_BLOCK


def _batch(seed=0):
    return next(kd.TokenStream(sequences(64), seq_len=16, batch_size=8, seed=seed))


@pytest.fixture(scope="module")
def pretrained():
    model = km.build(tiny_config(), seed=0)
    loop.train(model, kp.Full(), iter(_batch, None), CE, "fp32", steps=60,
               optimizer=torch.optim.AdamW(model.parameters(), lr=3e-3))
    model.zero_grad(set_to_none=True)
    return model


def _linear(reading, grid="w2", block=32, width=64, out=6, *, moved=0.3, stored=0.0):
    """One two-bit linear whose rotation trains in `reading`, its angles `moved` radians (standard deviation) from
    where its master is stored — the Hadamard matrix, or stored angles of size `stored` — with weights beyond the
    outer level in every row. Returns it with the weight it was made from."""
    torch.manual_seed(0)
    base = nn.Linear(width, out, bias=False)
    with torch.no_grad():
        base.weight.mul_(torch.rand(out, 1) * 3 + 0.2)
        base.weight[:, ::7] *= 4.0
    module = w2.W2Linear(base, w2.Scheme(grid, f"signed-fwht{block}"), w2.seeded_signs(width, 3))
    generator, shape = torch.Generator().manual_seed(1), w2.angle_shape(block)
    start = torch.zeros(shape)
    if stored:
        module.register_buffer("w2_angles", torch.randn(shape, generator=generator) * stored)
        start = module.w2_angles.clone()
    module.register_parameter(w2.ANGLES[reading], nn.Parameter(start + torch.randn(shape, generator=generator) * moved))
    return module, base.weight.detach().clone()


def _orthogonality(matrix):
    return float((matrix.T @ matrix - torch.eye(len(matrix), dtype=matrix.dtype)).abs().max())


# --- the rotation -----------------------------------------------------------------------------------------------


def test_the_butterfly_is_the_hadamard_matrix_at_zero_and_a_rotation_at_any_angles():
    """With every angle zero the matrix is the transform of the identity, to the bit. At any angles it is
    orthogonal (1e-15 in float64, under 1e-5 in fp32), it is another matrix, and one angle turns one pair of one
    stage: the first stage's first angle changes only what coordinates 0 and 1 are multiplied by."""
    for block in (2, 32, 128):
        zero = torch.zeros(w2.angle_shape(block))
        assert torch.equal(w2._butterfly(zero, block), w2._fwht(torch.eye(block), block))
    assert w2.angle_shape(32) == (5, 16) and w2.angle_shape(1024) == (10, 512)
    angles = torch.randn(5, 16, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    matrix, hadamard = w2._butterfly(angles, 32), w2._butterfly(torch.zeros(5, 16, dtype=torch.float64), 32)
    assert _orthogonality(matrix) < 1e-14 and _orthogonality(w2._butterfly(angles.float(), 32)) < 1e-5
    assert float((matrix - hadamard).abs().max()) > 0.1
    one = torch.zeros(5, 16, dtype=torch.float64)
    one[0, 0] = 0.3
    changed = (w2._butterfly(one, 32) - hadamard).abs().amax(1) > 1e-12  # by row: the input coordinate it multiplies
    assert changed.nonzero().flatten().tolist() == [0, 1]
    last = torch.zeros(5, 16, dtype=torch.float64)
    last[4, 0] = 0.3  # the last stage pairs coordinate i with i + 16: its first angle mixes every input into outputs 0 and 16
    assert ((w2._butterfly(last, 32) - hadamard).abs().amax(0) > 1e-12).nonzero().flatten().tolist() == [0, 16]
    with pytest.raises(ValueError, match="takes angles"):
        w2._butterfly(torch.zeros(5, 32), 32)


def test_the_turn_is_the_product_with_the_matrix_and_at_the_hadamard_matrix_the_old_transform_to_the_bit():
    """`_Turn` against the same product written in autograd: the value, the input's gradient and the matrix's.
    With the Hadamard flag the value and the input's gradient are `_Rotate`'s bit for bit, and the matrix still
    has its gradient — the one the product gives at that matrix."""
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(3, 7, 64, generator=generator, requires_grad=True)
    u = torch.randn(3, 7, 64, generator=generator)
    signs = w2.seeded_signs(64, 1).float()
    angles = (torch.randn(5, 16, generator=generator) * 0.4).requires_grad_()
    lean = torch.autograd.grad((w2._Turn.apply(x, signs, w2._butterfly(angles, 32), 32, False, None) * u).sum(), [x, angles])
    by_hand = ((x * signs).reshape(-1, 32) @ w2._butterfly(angles, 32)).view_as(x)
    assert torch.allclose(w2._Turn.apply(x, signs, w2._butterfly(angles, 32), 32, False, None), by_hand, atol=1e-6)
    whole = torch.autograd.grad((by_hand * u).sum(), [x, angles])
    for a, b in zip(lean, whole):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5 * float(b.abs().max()))
    zero = torch.zeros(5, 16, requires_grad=True)
    turned = w2._Turn.apply(x, signs, w2._butterfly(zero, 32), 32, True, None)
    rotated = w2._Rotate.apply(x, signs, 32, False)
    assert torch.equal(turned, rotated)
    to_x, to_zero = torch.autograd.grad((turned * u).sum(), [x, zero])
    assert torch.equal(to_x, torch.autograd.grad((rotated * u).sum(), x)[0])
    product = ((x * signs).reshape(-1, 32) @ w2._butterfly(zero, 32)).view_as(x)
    torch.testing.assert_close(to_zero, torch.autograd.grad((product * u).sum(), zero)[0], rtol=1e-4, atol=1e-5)
    assert float(to_zero.norm()) > 1.0
    # In its own dtype under autocast: a bf16 input is turned in fp32 and its gradient comes back in bf16.
    half = x.detach().to(torch.bfloat16).requires_grad_()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = w2._Turn.apply(half, signs, w2._butterfly(angles, 32), 32, False, None)
    assert out.dtype == torch.float32 and torch.autograd.grad(out.sum(), half)[0].dtype == torch.bfloat16


@pytest.mark.parametrize("block,width", [(32, 96), (128, 256), (1024, 2048)])
def test_stage_by_stage_the_butterfly_is_the_product_with_its_matrix(block, width):
    """`_staged` against the matrix in float64, forward and transposed (1e-14 measured, 1e-12 allowed), and a
    round trip back to the input. With every angle zero the forward is the old transform to the bit. Its
    backward pass, from the output and its gradient alone, gives autograd's gradients of the product: the
    angles' and the input's (1e-15 in float64, 3e-7 in fp32)."""
    generator = torch.Generator().manual_seed(0)
    t = torch.randn(3, 5, width, generator=generator)
    assert torch.equal(w2._staged(t, torch.zeros(w2.angle_shape(block)), block), w2._fwht(t, block))
    angles = torch.randn(w2.angle_shape(block), generator=generator, dtype=torch.float64) * 0.4
    wide, matrix = t.double(), w2._butterfly(angles, block)
    product = lambda m: (wide.reshape(-1, block) @ m).view_as(wide)
    assert float((w2._staged(wide, angles, block) - product(matrix)).abs().max()) < 1e-12
    assert float((w2._staged(wide, angles, block, reverse=True) - product(matrix.T)).abs().max()) < 1e-12
    assert float((w2._staged(wide, angles, block) - product(matrix.T)).abs().max()) > 0.1  # the two are not one
    assert float((w2._staged(w2._staged(wide, angles, block), angles, block, reverse=True) - wide).abs().max()) < 1e-12
    kept = wide.clone()
    w2._staged(wide, angles, block)
    assert torch.equal(wide, kept) and w2._staged(wide, angles, block, owned=True) is wide  # overwritten only when owned
    leaf, x = angles.clone().requires_grad_(), kept.clone().requires_grad_()
    u = torch.randn(3, 5, width, generator=generator, dtype=torch.float64)
    out = (x.reshape(-1, block) @ w2._butterfly(leaf, block)).view_as(x)
    to_leaf, to_x = torch.autograd.grad((out * u).sum(), [leaf, x])
    to_angles, back = w2._staged_back(out.detach().clone(), u.clone(), angles, block)
    assert float((to_angles - to_leaf).norm() / to_leaf.norm()) < 1e-12 and float((back - to_x).norm() / to_x.norm()) < 1e-12
    single, _ = w2._staged_back(w2._staged(kept.float(), angles.float(), block), u.float(), angles.float(), block)
    assert float((single.double() - to_leaf).norm() / to_leaf.norm()) < 1e-5
    with pytest.raises(ValueError, match="takes angles"):
        w2._staged(t, torch.zeros(w2.angle_shape(block * 2)), block)


def test_the_staged_turn_is_the_staged_product_and_at_the_hadamard_matrix_the_old_transform_to_the_bit():
    """`_TurnStaged` against the product with the matrix in autograd: value, input's gradient, angles' gradient.
    With the Hadamard flag the value and the input's gradient are `_Rotate`'s bit for bit and the angles still
    have their gradient. A bf16 input is turned in fp32 and its gradient comes back in bf16."""
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(3, 7, 256, generator=generator, requires_grad=True)
    u = torch.randn(3, 7, 256, generator=generator)
    signs = w2.seeded_signs(256, 1).float()
    angles = (torch.randn(w2.angle_shape(128), generator=generator) * 0.4).requires_grad_()
    turned = w2._TurnStaged.apply(x, signs, angles, 128, False, None)
    by_hand = ((x * signs).reshape(-1, 128) @ w2._butterfly(angles, 128)).view_as(x)
    assert torch.allclose(turned, by_hand, atol=1e-5)
    lean, whole = torch.autograd.grad((turned * u).sum(), [x, angles]), torch.autograd.grad((by_hand * u).sum(), [x, angles])
    for a, b in zip(lean, whole):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5 * float(b.abs().max()))
    (alone,) = torch.autograd.grad((w2._TurnStaged.apply(x, signs, angles.detach(), 128, False, None) * u).sum(), x)
    torch.testing.assert_close(alone, whole[0], rtol=1e-4, atol=1e-5 * float(whole[0].abs().max()))
    zero = torch.zeros(w2.angle_shape(128), requires_grad=True)
    still, rotated = w2._TurnStaged.apply(x, signs, zero, 128, True, None), w2._Rotate.apply(x, signs, 128, False)
    assert torch.equal(still, rotated)
    to_x, to_zero = torch.autograd.grad((still * u).sum(), [x, zero])
    assert torch.equal(to_x, torch.autograd.grad((rotated * u).sum(), x)[0])
    product = ((x * signs).reshape(-1, 128) @ w2._butterfly(zero, 128)).view_as(x)
    torch.testing.assert_close(to_zero, torch.autograd.grad((product * u).sum(), zero)[0], rtol=1e-4, atol=1e-5)
    assert float(to_zero.norm()) > 1.0
    half = x.detach().to(torch.bfloat16).requires_grad_()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = w2._TurnStaged.apply(half, signs, angles, 128, False, None)
    assert out.dtype == torch.float32 and torch.autograd.grad(out.sum(), half)[0].dtype == torch.bfloat16


# --- the two readings -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("grid,block,width,out", SHAPES, ids=IDS)
@pytest.mark.parametrize("stored", [0.0, 0.2], ids=["from-hadamard", "from-stored-angles"])
def test_as_a_basis_the_master_follows_the_rotation_and_the_weight_stays_where_it_was(grid, block, width, out, stored):
    """The master in use is the stored one times B_sᵀ·B, block by block. Taken back to the original basis by the
    rotation in use it is the weight the linear was made from — to 2e-6 of its largest value — so without rounding
    the angles change nothing. Read with the rotation in use, the stored master is another weight. As a layer the
    master in use is the stored tensor itself."""
    module, weight = _linear("basis", grid, block, width, out, stored=0.0)
    if stored:  # stored angles: the master is put in their basis by fixing a first rotation
        w2.fix_rotation(module)
        with torch.no_grad():
            module.register_parameter(w2.ANGLES["basis"], nn.Parameter(module.w2_angles + 0.3 * torch.randn(
                w2.angle_shape(block), generator=torch.Generator().manual_seed(7))))
    matrix = w2._butterfly(module.angles().detach().double(), block)
    back = lambda master: w2._turned(master.double(), matrix.T, block) * module.w2_signs.double()
    master = module._master()
    assert master is not module.weight and isinstance(module._turn_now(), torch.Tensor) is (block <= w2.DENSE_BLOCK)
    original = back(master)[:, :weight.shape[1]]
    assert float((original - weight.double()).abs().max()) < 2e-6 * float(weight.abs().max())
    # Negative control: the stored master read with the rotation in use is another weight.
    wrong = back(module.weight.detach())[:, :weight.shape[1]]
    assert float((wrong - weight.double()).abs().max()) > 0.1 * float(weight.abs().max())
    # The plain linear of the export is taken back by the rotation in use: the function the module computes.
    x = torch.randn(4, width, generator=torch.Generator().manual_seed(4))
    out_plain, out_module = F.linear(x, w2.dense_weight(module)), module(x).detach()
    assert float((out_plain - out_module).abs().max()) < 1e-5 * float(out_module.abs().max())
    layer, _ = _linear("layer", grid, block, width, out)
    assert layer._master() is layer.weight and layer._turn() == (None, False)
    assert float((F.linear(x, w2.dense_weight(layer)) - layer(x).detach()).abs().max()) < 1e-5 * float(out_module.abs().max())


def _reference(module, x, target, reading):
    """dL/dθ by autograd, in float64, on the function each reading names. Basis: y = W·x + E·R(θ)·x with W fixed
    and E = ŵ − M the rounding error of the master in use, which follows θ. Layer: y = ŵ·R(θ)·x with the master
    where it is stored."""
    grid, block, width = module.grid, module.block, module.width
    d = module.w2_signs.double()
    theta = module.angles().detach().double().requires_grad_()
    B = w2._butterfly(theta, block)
    stored = module._buffers.get("w2_angles")
    Bs = w2._butterfly(torch.zeros_like(theta) if stored is None else stored.double(), block)
    M = module.weight.detach().double()
    s = module.scales().detach().double()[..., None]
    master = (M.reshape(-1, block) @ (Bs.T @ B)).view_as(M) if reading == "basis" else M
    z = master.unflatten(1, (-1, grid.group)) / s
    q = w2._fast_levels(master.detach().float().unflatten(1, (-1, grid.group)), s.float(), grid).double()
    inside = (z.detach().abs() < grid.outer).double()
    hard = ((q + inside * (z - z.detach())) * s).flatten(1)
    rotated = ((x.double() * d).reshape(-1, block) @ B).view(x.shape[0], width)
    if reading == "basis":
        W = ((master.reshape(-1, block) @ B.T).view_as(M) * d).detach()  # the weight in the original basis: fixed
        y = x.double() @ W.T + rotated @ (hard - master).T
    else:
        y = rotated @ hard.T
    (gradient,) = torch.autograd.grad(((y - target.double()) ** 2).sum(), theta)
    return y.detach(), gradient


@pytest.mark.parametrize("reading", READINGS)
@pytest.mark.parametrize("grid,block,width,out", SHAPES, ids=IDS)
@pytest.mark.parametrize("stored", [0.0, 0.2], ids=["from-hadamard", "from-stored-angles"])
def test_the_angles_gradient_is_autograd_on_the_function_its_reading_names(reading, grid, block, width, out, stored):
    """The lean backward — the rotation of the activation's part and, as a basis, the master's — against float64
    autograd: within 1e-5 of its norm (measured 7e-7). As a basis that function is W·x + E·R(θ)·x: the angles
    enter through the rounding error alone. Negative control: the other reading's gradient is more than half a
    norm away (measured 1.0 to 2.8), so the two readings are two different trainings."""
    module, _ = _linear(reading, grid, block, width, out, stored=stored)
    x = torch.randn(9, width, generator=torch.Generator().manual_seed(2))
    target = torch.randn(9, out, generator=torch.Generator().manual_seed(3))
    y = module(x)
    ((y - target) ** 2).sum().backward()
    reference_y, reference = _reference(module, x, target, reading)
    assert float((y.detach().double() - reference_y).abs().max()) < 1e-5 * float(reference_y.abs().max())
    apart = lambda other: float((module.angles().grad.double() - other).norm() / other.norm())
    assert float(reference.norm()) > 1.0 and apart(reference) < 1e-5
    assert apart(_reference(module, x, target, "layer" if reading == "basis" else "basis")[1]) > 0.5


@pytest.mark.parametrize("reading", READINGS)
@pytest.mark.parametrize("grid,block,width,out", SHAPES, ids=IDS)
@pytest.mark.parametrize("stored", [0.0, 0.2], ids=["from-hadamard", "from-stored-angles"])
def test_with_a_moved_rotation_the_other_gradients_are_those_of_the_graph(reading, grid, block, width, out, stored):
    """Input, master, scales and angles: the lean backward against autograd through the product with the matrix
    and `hard_weight()`, whose graph takes the stored master to the basis in use — from the Hadamard basis, and
    from stored angles."""
    module, _ = _linear(reading, grid, block, width, out, stored=stored)
    x = torch.randn(9, width, generator=torch.Generator().manual_seed(2), requires_grad=True)
    target = torch.randn(9, out, generator=torch.Generator().manual_seed(3))
    leaves = [x, module.weight, module.w2_rho, module.angles()]
    lean = torch.autograd.grad(((module(x) - target) ** 2).sum(), leaves)
    rotated = ((x * module.w2_signs.float()).reshape(-1, block) @ w2._butterfly(module.angles(), block)).view_as(x)
    whole = torch.autograd.grad(((F.linear(rotated, module.hard_weight()) - target) ** 2).sum(), leaves)
    for a, b in zip(lean, whole):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5 * float(b.abs().max()))
    if reading == "basis":  # negative control: the gradient in the basis in use is not the stored master's
        in_use = w2._rebased(lean[1], module._turn_now(), block)
        assert float((in_use - whole[1]).norm() / whole[1].norm()) > 0.1
    # With the angles' gradient off — outside a run's window — the others are the same ones.
    module.angles().requires_grad_(False)
    still = torch.autograd.grad(((module(x) - target) ** 2).sum(), leaves[:3])
    for a, b in zip(still, whole):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5 * float(b.abs().max()))


def _graph(fn):
    """Every node of an autograd graph, by the name of its type."""
    nodes, queue = {}, [fn]
    while queue:
        node = queue.pop()
        if node is None or node in nodes.setdefault(type(node).__name__, []):
            continue
        nodes[type(node).__name__].append(node)
        queue += [parent for parent, _ in node.next_functions]
    return nodes


@pytest.mark.parametrize("reading", READINGS)
@pytest.mark.parametrize("block,width", [(32, 64), (128, 256)], ids=["matrix", "staged"])
def test_a_trained_rotation_keeps_no_activation_of_its_own(reading, block, width):
    """The fixed rotation keeps nothing between a forward and its backward, and neither does a trained one: the
    angles' gradient is read off the rotated activation, which the product keeps anyway and hands over in its
    backward pass. The turn's node holds no tensor of the activation's shape (a narrow block's holds its matrix);
    alone, without a product behind it, it holds its own output. A second backward pass over a kept graph gives
    the same gradients: nothing kept was overwritten."""
    turn_node = "_TurnBackward" if block <= w2.DENSE_BLOCK else "_TurnStagedBackward"
    module, _ = _linear(reading, "w2", block, width, 6)
    x = torch.randn(9, width, generator=torch.Generator().manual_seed(2), requires_grad=True)
    y = module(x * 1.0)
    nodes = _graph(y.grad_fn)
    assert len(nodes[turn_node]) == 1 and "_RotateBackward" not in nodes
    assert [tuple(t.shape) for t in nodes[turn_node][0].saved_tensors] == ([(block, block)] if block <= w2.DENSE_BLOCK else [])
    assert [tuple(t.shape) for t in y.grad_fn.saved_tensors] == [(9, width)]  # the product's: the rotated activation
    leaves = [x, module.weight, module.angles()]
    first = torch.autograd.grad(y.pow(2).sum(), leaves, retain_graph=True)
    again = torch.autograd.grad(y.pow(2).sum(), leaves)
    assert all(torch.equal(a, b) for a, b in zip(first, again)) and float(first[2].norm()) > 0
    signs = module.w2_signs.float()
    alone = (w2._Turn.apply(x, signs, w2._butterfly(module.angles(), block), block, False, None) if block <= w2.DENSE_BLOCK
             else w2._TurnStaged.apply(x, signs, module.angles(), block, False, None))
    assert (9, width) in [tuple(t.shape) for t in alone.grad_fn.saved_tensors]
    still = (w2._Turn.apply(x, signs, w2._butterfly(module.angles().detach(), block), block, False, None) if block <= w2.DENSE_BLOCK
             else w2._TurnStaged.apply(x, signs, module.angles().detach(), block, False, None))
    assert (9, width) not in [tuple(t.shape) for t in still.grad_fn.saved_tensors]  # nothing to learn: nothing kept


@pytest.mark.parametrize("reading", READINGS)
@pytest.mark.parametrize("block,width", [(32, 64), (128, 256)], ids=["matrix", "staged"])
def test_angles_held_at_their_start_take_the_fixed_rotations_own_pass(reading, block, width):
    """Angles that are zero and take no gradient — a run before its window opens: the graph is the fixed
    rotation's, node for node, with no turn and nothing of the rotation in the product. Once they take a
    gradient the turn is there; once they have moved it stays, gradient or not, and as a basis the product
    carries the rotation of its master."""
    module, _ = _linear(reading, "w2", block, width, 6, moved=0.0)
    plain, _ = _linear(reading, "w2", block, width, 6, moved=0.0)
    del plain._parameters[w2.ANGLES[reading]]
    x = torch.randn(9, width, generator=torch.Generator().manual_seed(2), requires_grad=True)
    names = lambda m: {name: len(found) for name, found in _graph(m(x).grad_fn).items()}
    module.angles().requires_grad_(False)
    held = module(x)
    assert names(module) == names(plain) and "_RotateBackward" in names(module)
    assert held.grad_fn.turn is None and held.grad_fn.angles is None and held.grad_fn.box is None
    assert torch.equal(held, plain(x))
    module.angles().requires_grad_(True)
    turn_node = "_TurnBackward" if block <= w2.DENSE_BLOCK else "_TurnStagedBackward"
    assert "_RotateBackward" not in names(module) and names(module)[turn_node] == 1
    with torch.no_grad():
        module.angles().add_(0.1)
    module.angles().requires_grad_(False)
    moved = module(x)
    assert "_RotateBackward" not in names(module) and (moved.grad_fn.turn is not None) == (reading == "basis")
    assert moved.grad_fn.box is None and not torch.equal(moved, held)


@pytest.mark.parametrize("reading", READINGS)
@pytest.mark.parametrize("block,width", [(32, 64), (128, 256)], ids=["matrix", "staged"])
def test_under_bf16_compute_the_angles_gradient_is_the_fp32_one_to_the_products_rounding(reading, block, width):
    """Under 16-bit compute the rotated activation the product keeps is the rounded one, and the angles' gradient
    is read off it: within 3% of the fp32 gradient's norm (measured 0.5 to 0.9%), where another input's gradient
    is more than a fifth of a norm away (measured 0.38 to 0.54)."""
    module, _ = _linear(reading, "w2", block, width, 6)
    x = torch.randn(9, width, generator=torch.Generator().manual_seed(2))
    target = torch.randn(9, 6, generator=torch.Generator().manual_seed(3))
    (exact,) = torch.autograd.grad(((module(x) - target) ** 2).sum(), module.angles())
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = module(x)
    assert out.dtype == torch.bfloat16
    (rounded,) = torch.autograd.grad(((out.float() - target) ** 2).sum(), module.angles())
    (other,) = torch.autograd.grad(((module(x.flip(0)) - target) ** 2).sum(), module.angles())
    assert float((rounded - exact).norm() / exact.norm()) < 0.03 < 0.2 < float((other - exact).norm() / exact.norm())


@pytest.mark.parametrize("reading", READINGS)
def test_where_the_rotation_has_not_moved_the_hard_weight_is_the_stored_masters_to_the_bit(reading):
    """Angles that are where the master was stored: the graph's weight has the values of the weight without
    angles, exactly, and still gives the angles their gradient through the master in use (as a basis)."""
    module, _ = _linear(reading, moved=0.0)
    plain, _ = _linear(reading, moved=0.0)
    del plain._parameters[w2.ANGLES[reading]]
    with torch.no_grad():  # weights on a decision line: the product with a matrix that is the identity up to
        for m in (module, plain):  # rounding would put about half of them on the other side
            m.weight[:, ::3] = 0.0
    assert torch.equal(module.hard_weight(), plain.hard_weight()) and torch.equal(module.fast_weight(), plain.fast_weight())
    if reading == "basis":  # negative control: the product's own values decide other codes
        product = w2._turned(module.weight.detach(), module._turn_matrix()[0].detach(), 32)
        assert int((w2._fast_levels(product, torch.ones(()), w2.W2) != w2._fast_levels(module.weight.detach(), torch.ones(()), w2.W2)).sum()) > 5
    assert module._master() is module.weight and module._turn_now() is None
    (to_angles,) = torch.autograd.grad(module.hard_weight().pow(2).sum(), module.angles(), allow_unused=True)
    assert (to_angles is None) == (reading == "layer")
    assert reading == "layer" or float(to_angles.norm()) > 0


# --- a model whose rotation trains ------------------------------------------------------------------------------


def _step(model, precision, names, batch):
    params = kp.Subset(names)
    params.apply(model)
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.0)
    (metrics,) = loop.train(model, params, iter([batch]), CE, precision, optimizer=optimizer, steps=1)
    return metrics.loss["ce"], {n: p.grad.clone() for n, p in model.named_parameters() if p.requires_grad}


def _sets(model):
    """The sets of angles a model's rotation has: one a linear, or one an input width where the basis is shared."""
    return {(m.width if m.scheme.shared_signs else n): m for n, m in w2.linears(model).items()}


@pytest.mark.parametrize("reading", READINGS)
@pytest.mark.parametrize("precision", ["w2-h32-fp32", "w2-h32-bf16", "w2-h32-v4-bf16", "w2-h1024s-fp32", "t128-h1024s-bf16"])
def test_until_an_angle_moves_the_model_is_the_fixed_rotation_model_to_the_bit(pretrained, precision, reading):
    """`train_rotation` adds one set of angles a linear, 80 for a block of 32 — or, where the basis shares its
    signs, one set an input width at the model's root — all zero, and changes nothing else: the loss and the
    gradient of every master, scale and table are the Hadamard model's, bit for bit, and every set of angles has
    a gradient."""
    fixed, trained = copy.deepcopy(pretrained), copy.deepcopy(pretrained)
    names = onboard.install(fixed, precision) + w2.latent_names(fixed) + w2.table_latent_names(fixed)
    onboard.install(trained, precision)
    angles = w2.train_rotation(trained, reading)
    sets, shared = _sets(trained), kp.contract(precision).w2.shared_signs
    assert len(w2.linears(trained)) == 25 and len(angles) == len(sets) and (len(sets) < 5 if shared else len(sets) == 25)
    if shared:
        assert angles == tuple(sorted(f"{w2.SHARED_ANGLES[reading]}.{width}" for width in sets))
        assert all(m.trained_angles() == (trained.get_parameter(f"{w2.SHARED_ANGLES[reading]}.{m.width}"), reading)
                   for m in w2.linears(trained).values())
        assert not any(leaf in n for n, _ in trained.named_parameters() for leaf in w2.ANGLES.values())
    else:
        assert all(n.endswith(f".{w2.ANGLES[reading]}") for n in angles)
    shapes = sorted(tuple(trained.get_parameter(n).shape) for n in angles)
    assert shapes == sorted(w2.angle_shape(m.block) for m in sets.values()) and (shared or set(shapes) == {(5, 16)})
    assert not any(bool(trained.get_parameter(n).any()) for n in angles)
    assert w2.rotation_moved(trained) == (0.0, 0.0) and w2.rotation_moved(fixed) == (0.0, 0.0)
    batch = _batch()
    loss, grads = _step(fixed, precision, names, batch)
    loss_trained, grads_trained = _step(trained, precision, names + angles, batch)
    assert loss_trained == loss and all(torch.equal(grads[n], grads_trained[n]) for n in grads)
    assert set(grads_trained) - set(grads) == set(angles)
    # No stored tensor was touched by the pass: the backward of a wide block works on copies.
    assert all(torch.equal(t, km.stored_state(trained)[n]) for n, t in km.stored_state(fixed).items())
    assert all(float(grads_trained[n].abs().sum()) > 0 for n in angles)
    assert w2.angle_names(fixed) == ()


def _move(model, size=0.2, seed=5):
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name in w2.angle_names(model):
            angles = model.get_parameter(name)
            angles.add_(torch.randn(angles.shape, generator=generator) * size)


@pytest.mark.parametrize("reading", READINGS)
@pytest.mark.parametrize("precision", ["w2-h32-fp32", "w2-h32-v4-bf16", "w2-h1024s-fp32", "t128-h1024s-v4-bf16"])
def test_fixing_the_rotation_changes_no_bit_of_the_forward(pretrained, precision, reading):
    """`fix_rotation` writes the angles into the stored form — the buffer `w2_angles`, and as a basis the master in
    their basis — and removes the trainable ones. The scores are the same bit for bit, the codes can then be held,
    and a rotation trained again starts at the stored angles, as the same model. A rotation that never moved is
    stored as nothing: the artifact is the Hadamard model's."""
    model = copy.deepcopy(pretrained)
    onboard.install(model, precision)
    before_state = set(km.stored_state(model))
    never = copy.deepcopy(model)
    w2.train_rotation(never, reading)
    assert w2.fix_rotation(never) == 0 and set(km.stored_state(never)) == before_state
    assert all(torch.equal(t, km.stored_state(model)[n]) for n, t in km.stored_state(never).items())

    names = w2.train_rotation(model, reading)
    _move(model)
    batch = _batch()
    masters = {n: m.weight.detach().clone() for n, m in w2.linears(model).items()}
    angles = {n: m.angles().detach().clone() for n, m in w2.linears(model).items()}
    largest, rms = w2.rotation_moved(model)
    assert 0.3 < largest < 1.0 and 0.15 < rms < 0.25
    every = torch.cat([m.angles().detach().flatten() for m in _sets(model).values()]).double()  # a shared set once
    assert largest == float(every.abs().max()) and rms == pytest.approx(float(every.square().mean().sqrt()), rel=1e-12)
    with torch.no_grad():
        before = loop.token_logprobs(model, batch, precision=precision)
    with pytest.raises(ValueError, match="the rotation is training"):
        next(iter(w2.linears(model).values())).freeze()
    with pytest.raises(ValueError, match="already training"):
        w2.train_rotation(model, reading)
    assert w2.fix_rotation(model) == 25 and w2.angle_names(model) == ()
    assert not any(hasattr(model, root) for root in w2.SHARED_ANGLES.values())
    assert set(km.stored_state(model)) == before_state | {f"{n}.w2_angles" for n in w2.linears(model)}
    w2.check_shared_signs(model)
    sites = w2.linears(model)
    assert all(torch.equal(m.w2_angles, angles[n]) and m.trained_angles() == (None, None) for n, m in sites.items())
    # As a basis the stored master moved to the new basis; as a layer it is the tensor it was.
    assert all(torch.equal(m.weight, masters[n]) is (reading == "layer") for n, m in sites.items())
    assert w2.rotation_moved(model) == (largest, rms)
    with torch.no_grad():
        assert torch.equal(loop.token_logprobs(model, batch, precision=precision), before)
    again = copy.deepcopy(model)
    assert w2.train_rotation(again, reading) == names
    assert all(m.trained_angles()[1] == reading and torch.equal(m.trained_angles()[0], angles[n])
               for n, m in w2.linears(again).items())
    with torch.no_grad():
        assert torch.equal(loop.token_logprobs(again, batch, precision=precision), before)
    for module in sites.values():
        module.freeze()
    with torch.no_grad():
        assert torch.equal(loop.token_logprobs(model, batch, precision=precision), before)
    with pytest.raises(ValueError, match="hold theirs"):
        w2.train_rotation(model, reading)
    assert w2.fix_rotation(model) == 25  # nothing to fix: the stored rotations are left as they are


def test_how_far_the_rotations_moved_is_the_largest_angle_and_the_root_mean_square():
    """Over every angle of every linear that has angles, trained or stored, in radians; the largest by magnitude."""
    trained, _ = _linear("basis", moved=0.1)
    stored, _ = _linear("layer", moved=0.1)
    w2.fix_rotation(stored)
    with torch.no_grad():
        stored.w2_angles[3, 5] = -0.9
    model = nn.ModuleList([trained, stored, nn.Linear(4, 4)])
    every = torch.cat([trained.angles().detach().flatten(), stored.w2_angles.flatten()]).double()
    largest, rms = w2.rotation_moved(model)
    assert largest == pytest.approx(0.9, abs=1e-6) and rms == pytest.approx(float(every.square().mean().sqrt()), rel=1e-9)
    assert rms != pytest.approx(float(every.abs().mean()), rel=1e-2)
    assert w2.rotation_moved(nn.ModuleList([nn.Linear(4, 4)])) == (0.0, 0.0)


def test_what_a_trained_rotation_refuses(pretrained, tmp_path):
    """No rotated linear, an unknown reading, trained signs beside it, and the signs' training and the packed
    format on a model that rotates by angles."""
    plain = copy.deepcopy(pretrained)
    onboard.install(plain, "w2-fp32")
    for model in (plain, copy.deepcopy(pretrained)):
        with pytest.raises(ValueError, match="no two-bit linear in a rotated basis"):
            w2.train_rotation(model)
    model = copy.deepcopy(pretrained)
    onboard.install(model, "w2-h32-fp32")
    with pytest.raises(ValueError, match="unknown reading"):
        w2.train_rotation(model, "both")
    signed = copy.deepcopy(model)
    w2.train_signs(signed)
    with pytest.raises(ValueError, match="the signs are training"):
        w2.train_rotation(signed)
    assert w2.angle_names(signed) == ()
    w2.train_rotation(model)
    with pytest.raises(ValueError, match="written for the Hadamard matrix"):
        w2.train_signs(model)
    with pytest.raises(ValueError, match="rotation is the Hadamard matrix"):
        kpk.save(model, tmp_path / "refused", precision="w2-h32-fp32")
    _move(model)
    w2.fix_rotation(model)
    with pytest.raises(ValueError, match="written for the Hadamard matrix"):
        w2.train_signs(model)
    with pytest.raises(ValueError, match="rotation is the Hadamard matrix"):
        kpk.save(model, tmp_path / "refused", precision="w2-h32-fp32")
    with pytest.raises(ValueError, match="rotates by angles"):
        w2.export(next(iter(w2.linears(model).values())))


def test_one_shared_set_of_angles_takes_the_sum_of_its_linears_gradients():
    """Two linears of one input width under a shared-sign scheme read one set of angles at the model's root, and
    its gradient is the sum of what each gets alone: its own activation's part and, as a basis, its own master's.
    A copy shares within itself. Stored angles that differ between the two are refused."""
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
    names = w2.train_rotation(model)
    assert names == ("w2_shared_basis_angles.64",) and isinstance(model.w2_shared_basis_angles, w2.SharedAngles)
    angles = model.get_parameter(names[0])
    assert model.first.trained_angles() == (angles, "basis") and model.second.trained_angles()[0] is angles
    assert tuple(angles.shape) == w2.angle_shape(64) == (6, 32)
    with torch.no_grad():
        angles.add_(0.2 * torch.randn(angles.shape, generator=torch.Generator().manual_seed(1)))
    x = torch.randn(4, 64, generator=torch.Generator().manual_seed(1))
    (together,) = torch.autograd.grad(model(x).pow(2).sum(), angles)
    parts = []
    for name in ("first", "second"):  # the other linear reads a copy of the angles that takes no gradient
        alone = copy.deepcopy(model)
        other = alone.get_submodule("second" if name == "first" else "first")
        holder = copy.deepcopy(alone.w2_shared_basis_angles).requires_grad_(False)
        object.__setattr__(other, "_shared_angles", holder)
        parts.append(torch.autograd.grad(alone(x).pow(2).sum(), alone.w2_shared_basis_angles.angles(64))[0])
    assert float(parts[0].norm()) > 0 and float(parts[1].norm()) > 0
    torch.testing.assert_close(together, parts[0] + parts[1], rtol=1e-4, atol=1e-6 * float(together.abs().max()))
    assert float((together - parts[0]).norm() / together.norm()) > 0.1
    w2.check_shared_signs(model)
    copied = copy.deepcopy(model)
    assert copied.first.trained_angles()[0] is copied.second.trained_angles()[0] is copied.w2_shared_basis_angles.angles(64)
    assert copied.first.trained_angles()[0] is not angles
    assert w2.fix_rotation(model) == 2 and torch.equal(model.first.w2_angles, model.second.w2_angles)
    with torch.no_grad():
        model.second.w2_angles[0, 0] += 0.1
    with pytest.raises(ValueError, match="different rotations"):
        w2.check_shared_signs(model)
    with pytest.raises(ValueError, match="different rotations"):
        w2.train_rotation(model)


@pytest.mark.parametrize("reading,precision,fall,count", [
    ("basis", "w2-h32-fp32", 0.3, 2000), ("layer", "w2-h32-fp32", 0.45, 2000),
    ("basis", "w2-h1024s-fp32", 0.15, 272), ("layer", "w2-h1024s-fp32", 0.3, 272)])
def test_training_the_angles_alone_lowers_the_loss_and_a_shuffled_gradient_does_not(pretrained, reading, precision, fall, count):
    """Thirty AdamW steps at 0.01 on one batch with every other tensor still. With each linear's own rotation,
    2,000 angles in 25 linears: as a basis the loss falls from 2.400 to 2.000 (measured) and as a layer to 1.856.
    With one rotation an input width, 272 angles in 2 sets: from 2.381 to 2.157 and to 2.015. The same run with
    each set's gradient permuted among its angles — the same magnitudes, no direction — ends within 0.08 of the
    start (2.447 and 2.345; 2.343 and 2.392). Every rotation is still a rotation: R'R = 1 to 1e-5 in fp32."""
    def run(shuffle):
        model = copy.deepcopy(pretrained)
        onboard.install(model, precision)
        names = w2.train_rotation(model, reading)
        kp.Subset(names).apply(model)
        angles = [model.get_parameter(n) for n in names]
        optimizer, generator, batch = torch.optim.AdamW(angles, lr=0.01, weight_decay=0.0), torch.Generator().manual_seed(0), _batch()
        mean = lambda: -loop.token_logprobs(model, batch, precision=precision).mean()
        with torch.no_grad():
            start = float(mean())
        for _ in range(30):
            optimizer.zero_grad(set_to_none=True)
            mean().backward()
            if shuffle:
                for a in angles:
                    a.grad.copy_(a.grad.flatten()[torch.randperm(a.numel(), generator=generator)].view_as(a))
            optimizer.step()
        with torch.no_grad():
            return start, float(mean()), model

    start, end, model = run(False)
    _, control, _ = run(True)
    assert end < start - fall and abs(control - start) < 0.08
    largest, rms = w2.rotation_moved(model)
    assert 0.2 < largest < 0.5 and 0.1 < rms < 0.2
    assert sum(model.get_parameter(n).numel() for n in w2.angle_names(model)) == count
    assert all(_orthogonality(w2._butterfly(m.angles().detach(), m.block)) < 1e-5 for m in w2.linears(model).values())


@pytest.mark.parametrize("reading", READINGS)
@pytest.mark.parametrize("precision", ["w2-h32-bf16", "w2-h32-v4-bf16", "w2-h1024s-v4-bf16"])
def test_recomputed_layers_give_the_same_gradients_with_a_trained_rotation(pretrained, precision, reading):
    """With moved angles and recomputed layers every gradient, the angles' among them, is the kept pass's to the
    bit under bf16 compute: the forward run again in the backward pass reads the same angles."""
    def step(every):
        model = copy.deepcopy(pretrained)
        names = onboard.install(model, precision) + w2.latent_names(model) + w2.table_latent_names(model)
        names += w2.train_rotation(model, reading)
        _move(model)
        if every:
            km.recompute_layers(model, every)
        return _step(model, precision, names, _batch())

    (loss, kept), (loss_again, again) = step(0), step(1)
    assert loss == loss_again and kept.keys() == again.keys()
    assert all(torch.equal(kept[n], again[n]) for n in kept)
    assert all(float(kept[n].abs().sum()) > 0 for n in kept if "angles" in n)


@pytest.mark.parametrize("reading", READINGS)
@pytest.mark.parametrize("precision", ["w2-h32-fp32", "w2-h32-v4-bf16", "w2-h1024s-fp32", "t128-h1024s-v4-bf16"])
def test_a_checkpoint_keeps_the_angles_and_the_plain_export_folds_the_rotation_in(pretrained, precision, reading, tmp_path):
    """Saved while its rotation trains — from stored angles, so both tensors are in the artifact — a model comes
    back with its trainable angles in their reading, its stored angles and its master as they were, and scores
    the same to the bit. So does the saved student, whose rotation is fixed. The plain export of the training
    checkpoint is the plain export of that student, tensor for tensor, a model with no two-bit tensor that scores
    as the two-bit model does (to 1e-4); the packed export is refused."""
    model = copy.deepcopy(pretrained)
    onboard.install(model, precision)
    w2.train_rotation(model, reading)
    _move(model, seed=3)
    w2.fix_rotation(model)
    names = w2.train_rotation(model, reading)
    _move(model)
    batch, read_as = _batch(), kp.sibling(precision, "fp32")
    manifest = ck.save(model, tmp_path / "training", precision=precision)
    stored = [f"{n}.w2_angles" for n in w2.linears(model)]
    assert all(n in manifest["tensors"] for n in [*names, *stored])
    loaded, read = ck.load(tmp_path / "training")
    assert read["digest"] == manifest["digest"] and w2.angle_names(loaded) == names
    assert all(m.trained_angles()[1] == reading for m in w2.linears(loaded).values())
    assert all(torch.equal(t, km.stored_state(model)[n]) for n, t in km.stored_state(loaded).items())
    with torch.no_grad():
        scores = loop.token_logprobs(model, batch, precision=read_as)
        assert torch.equal(loop.token_logprobs(loaded, batch, precision=read_as), scores)

    fixed = copy.deepcopy(model)
    assert w2.fix_rotation(fixed) == 25
    ck.save(fixed, tmp_path / "fixed", precision=precision)
    student, _ = ck.load(tmp_path / "fixed")
    assert w2.angle_names(student) == () and all(m.angles() is m.w2_angles for m in w2.linears(student).values())
    with torch.no_grad():
        assert torch.equal(loop.token_logprobs(student, batch, precision=read_as), scores)
    export.plain(tmp_path / "training", tmp_path / "plain")
    export.plain(tmp_path / "fixed", tmp_path / "plain-fixed")
    a, b = ck.load(tmp_path / "plain")[0], ck.load(tmp_path / "plain-fixed")[0]
    assert set(km.stored_state(a)) == set(km.stored_state(pretrained))
    assert all(torch.equal(t, km.stored_state(b)[n]) for n, t in km.stored_state(a).items())
    with torch.no_grad():
        folded = loop.token_logprobs(a, batch, precision="fp32")
    assert float((folded - scores).abs().max()) < 1e-4
    # Negative control: taken back by the Hadamard matrix, the rotation left out, it is another model.
    wrong = copy.deepcopy(fixed)
    for module in w2.linears(wrong).values():
        del module._buffers["w2_angles"]
    w2.to_plain(wrong)
    with torch.no_grad():
        assert float((loop.token_logprobs(wrong, batch, precision="fp32") - scores).abs().max()) > 0.01
    for directory in ("training", "fixed"):
        with pytest.raises(ValueError, match="rotation is the Hadamard matrix"):
            export.packed(tmp_path / directory, tmp_path / "packed")


# --- a block of 1,024 as one product ----------------------------------------------------------------------------


def test_a_block_of_1024_trains_as_one_product_by_default(monkeypatch):
    """The module's own threshold, not the test's: a trained block of 1,024 turns its activation by one product
    with its matrix (`_TurnBackward`, which keeps the [1024, 1024] matrix), and so does its backward pass. Below
    the threshold, the same block goes stage by stage and keeps no matrix."""
    monkeypatch.setattr(w2, "DENSE_BLOCK", DEFAULT_DENSE_BLOCK)
    assert DEFAULT_DENSE_BLOCK >= 1024
    module, _ = _linear("basis", "w2", 1024, 2048, 3)
    x = torch.randn(5, 2048, generator=torch.Generator().manual_seed(2), requires_grad=True)
    nodes = _graph(module(x).grad_fn)
    assert len(nodes["_TurnBackward"]) == 1 and "_TurnStagedBackward" not in nodes
    assert [tuple(t.shape) for t in nodes["_TurnBackward"][0].saved_tensors] == [(1024, 1024)]
    monkeypatch.setattr(w2, "DENSE_BLOCK", 32)
    nodes = _graph(module(x).grad_fn)
    assert len(nodes["_TurnStagedBackward"]) == 1 and "_TurnBackward" not in nodes


@pytest.mark.parametrize("reading", READINGS)
@pytest.mark.parametrize("grid", ["w2", "w2m4"])
@pytest.mark.parametrize("stored", [0.0, 0.2], ids=["from-hadamard", "from-stored-angles"])
def test_at_a_block_of_1024_the_product_and_the_stages_give_one_training(monkeypatch, reading, grid, stored):
    """The same linear, block 1,024, its angles moved: the forward and every gradient — input, master, scales,
    angles, and the group offsets where the grid has them — taken as one product and stage by stage. They sum a
    block's terms in another order, so they agree to fp32 rounding: within 1e-5 of each tensor's largest value
    (measured 8e-7 to 2.2e-6), and the hard weight's codes are the same. Negative control: the same comparison
    against angles moved by another 1e-3 radians is far outside it (measured 6e-3 to 0.44 for the tensor that
    moved most), so the tolerance can tell one rotation from another."""
    def run(dense, nudge=0.0):
        monkeypatch.setattr(w2, "DENSE_BLOCK", dense)
        module = _linear_1024(reading, grid, stored)
        with torch.no_grad():
            module.angles().add_(nudge)
        x = torch.randn(7, 2048, generator=torch.Generator().manual_seed(2), requires_grad=True)
        target = torch.randn(7, 4, generator=torch.Generator().manual_seed(3))
        y = module(x)
        leaves = [x, module.weight, module.w2_rho, module.angles()] + ([module.w2_offset] if grid == "w2m4" else [])
        grads = torch.autograd.grad(((y - target) ** 2).sum(), leaves)
        return [y.detach(), *grads], module.codes()
    (product, codes), (stages, staged_codes) = run(1024), run(32)
    assert torch.equal(codes, staged_codes)
    for a, b in zip(product, stages):
        assert float((a - b).abs().max()) <= 1e-5 * float(b.abs().max())
    other, _ = run(1024, nudge=1e-3)
    assert max(float((a - b).abs().max()) / float(b.abs().max()) for a, b in zip(other, stages)) > 1e-4


def _linear_1024(reading, grid, stored):
    """`_linear` at a block of 1,024 and width 2,048, on the plain grid or with a 4-bit minimum per group, the
    minimum's latents spread over its range off their steps so that they enter the forward."""
    torch.manual_seed(0)
    base = nn.Linear(2048, 4, bias=False)
    with torch.no_grad():
        base.weight.mul_(torch.rand(4, 1) * 3 + 0.2)
        base.weight[:, ::7] *= 4.0
    scheme = w2.Scheme("w2", "signed-fwht1024", offset_bits=4 if grid == "w2m4" else 0)
    module = w2.W2Linear(base, scheme, w2.seeded_signs(2048, 3))
    generator, shape = torch.Generator().manual_seed(1), w2.angle_shape(1024)
    start = torch.zeros(shape)
    if stored:
        module.register_buffer("w2_angles", torch.randn(shape, generator=generator) * stored)
        start = module.w2_angles.clone()
    module.register_parameter(w2.ANGLES[reading], nn.Parameter(start + torch.randn(shape, generator=generator) * 0.3))
    if grid == "w2m4":
        fraction, low, high = module.offset_spec
        with torch.no_grad():
            uniform = torch.rand(module.w2_offset.shape, generator=torch.Generator().manual_seed(5))
            module.w2_offset.copy_((low + uniform * (high - low)) / 2 ** fraction * 0.6 + 0.013)
    return module


@pytest.mark.parametrize("block,width", [(32, 64), (1024, 2048)])
def test_a_trained_rotation_is_refused_where_fp32_products_may_run_as_tf32(block, width):
    """Taken as a product, a trained rotation would be rounded to TF32's ten bits of mantissa: its forward refuses,
    and says how to set the precision back. The fixed rotation's own pass (angles at zero, no gradient) has no
    product and goes on, and once the precision is "highest" again the trained one does too."""
    module, _ = _linear("basis", "w2", block, width, 3)
    x = torch.randn(5, width, generator=torch.Generator().manual_seed(2))
    was = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        if block <= w2.DENSE_BLOCK:
            with pytest.raises(ValueError, match="TF32"):
                module(x)
        held, _ = _linear("basis", "w2", block, width, 3, moved=0.0)
        held.angles().requires_grad_(False)
        held(x)
    finally:
        torch.set_float32_matmul_precision(was)
    module(x)
