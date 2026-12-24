"""T0: public names for what callers outside kilearn took from the two-bit module privately, and a scheme's own dense
block (the precision spec, "Two-bit weights", "For callers outside kilearn").

A caller that wanted the butterfly matrix, a group's offset or the levels of a set of weights called
`w2._butterfly`, `w2._offset_value` and `w2._fast_levels`. One that wanted a trained rotation taken stage by stage,
or as one product, set the module global `w2.DENSE_BLOCK`, for every linear of the process at once. These tests
hold the public names to the functions the hard forward itself uses, and `Scheme.dense_block` to every effect the
global has, for the linears made with that scheme alone, without its becoming part of what a contract is. Each
check has a negative control."""

from __future__ import annotations

import dataclasses

import pytest
import torch
from torch import nn

from kilearn import model as km
from kilearn import onboard, w2
from kilearn import params as kp
from kilearn.testing import patched, tiny_config

pytestmark = pytest.mark.t0

BLOCK, WIDTH, OUT = 64, 128, 6


# --- the public names --------------------------------------------------------------------------------------------


def test_the_public_names_are_the_functions_kilearn_uses_and_the_private_ones_still_work():
    """Each public name is the very function the module calls under its earlier name, so a caller that moves to it
    computes what it computed before, and a caller that has not moved is unchanged."""
    assert w2.butterfly is w2._butterfly
    assert w2.offset_value is w2._offset_value
    assert w2.levels is w2._fast_levels
    # The negative control: `levels` is the forward's levels without a graph, not `_levels`, which adds the
    # surrogate gradient. Same values, another function.
    assert w2.levels is not w2._levels


def test_butterfly_is_the_hadamard_matrix_at_zero_and_the_rotation_a_linear_turns_by():
    """At zero angles the normalized Hadamard matrix, to the bit; at any angles, the matrix a linear's forward
    turns its activation by: the linear's output is the hard product of the turned input."""
    zero = torch.zeros(w2.angle_shape(BLOCK))
    assert torch.equal(w2.butterfly(zero, BLOCK), w2._fwht(torch.eye(BLOCK), BLOCK))
    angles = torch.randn(w2.angle_shape(BLOCK), generator=torch.Generator().manual_seed(1)) * 0.3
    module = _linear(stored=0.0, moved=0.0)
    module.register_buffer("w2_angles", angles.clone())
    x = torch.randn(5, WIDTH, generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        turned = ((x * module.w2_signs.float()).reshape(-1, BLOCK) @ w2.butterfly(angles, BLOCK)).view_as(x)
        assert torch.allclose(module(x), turned @ module.fast_weight().T, atol=1e-5)
        # The negative control: the Hadamard matrix in its place gives another output.
        hadamard = ((x * module.w2_signs.float()).reshape(-1, BLOCK) @ w2.butterfly(zero, BLOCK)).view_as(x)
        assert not torch.allclose(module(x), hadamard @ module.fast_weight().T, atol=1e-2)
    with pytest.raises(ValueError, match="takes angles"):
        w2.butterfly(torch.zeros(5, 32), BLOCK)


def test_offset_value_rounds_to_the_steps_of_its_width_and_is_what_a_linear_uses():
    """A latent in scales goes to the nearest step of its width, a tie to the even step count, held to the range:
    quarter scales from −2 to +1.75 at four bits. A linear's offsets are this of its latents."""
    spec = w2.OFFSETS[4]
    latent = torch.tensor([-3.0, -0.125, 0.3, 0.375, 5.0])
    assert w2.offset_value(latent, spec).tolist() == [-2.0, 0.0, 0.25, 0.5, 1.75]
    # The negative control: another width rounds the same latents to other steps.
    assert w2.offset_value(latent, w2.OFFSETS[8]).tolist() != [-2.0, 0.0, 0.25, 0.5, 1.75]
    torch.manual_seed(0)
    module = w2.W2Linear(nn.Linear(WIDTH, OUT, bias=False), w2.Scheme("w2", "signed-fwht32", offset_bits=4),
                         w2.seeded_signs(WIDTH, 3))
    with torch.no_grad():
        module.w2_offset.copy_(torch.randn(module.w2_offset.shape, generator=torch.Generator().manual_seed(3)))
    assert torch.equal(module._offset_now(), w2.offset_value(module.w2_offset, module.offset_spec))
    assert not torch.equal(module._offset_now(), w2.offset_value(module.w2_offset, w2.OFFSETS[1]))


@pytest.mark.parametrize("grid", ["w2", "t128", "w4"])
def test_levels_are_the_codes_the_reference_decides(grid):
    """On every grid, for weights spread over and past its levels and set on its thresholds, `levels` gives the
    level of the code `_ids` decides, as `_value` reads it: what the codec exports."""
    g = w2.GRIDS[grid]
    generator = torch.Generator().manual_seed(0)
    w = torch.randn(40, g.group, generator=generator) * (g.outer + 1)
    s = torch.rand(40, 1, generator=generator) + 0.5
    edges = torch.tensor([-2.0, 0.0, 2.0] if g.inner else [-0.5, 0.5])
    w[:, : len(edges)] = edges * s  # the thresholds themselves: a tie goes to the upper level
    reference = w2._value(w2._ids(w, s, g), g)
    assert torch.equal(w2.levels(w, s, g), reference)
    # The negative control: the same weights read on another grid are other levels.
    other = w2.GRIDS["w2" if grid != "w2" else "w4"]
    assert not torch.equal(w2.levels(w, s, other), reference)


# --- a scheme's dense block --------------------------------------------------------------------------------------


def _linear(*, dense_block=None, stored=0.2, moved=0.3, reading="basis"):
    """One four-level linear in blocks of 64 with stored angles and, where `moved`, angles that train in `reading`
    and have moved from them; weights beyond the outer level in every row."""
    torch.manual_seed(0)
    base = nn.Linear(WIDTH, OUT, bias=False)
    with torch.no_grad():
        base.weight.mul_(torch.rand(OUT, 1) * 3 + 0.2)
        base.weight[:, ::7] *= 4.0
    module = w2.W2Linear(base, w2.Scheme("w2", f"signed-fwht{BLOCK}", dense_block=dense_block), w2.seeded_signs(WIDTH, 3))
    generator, shape = torch.Generator().manual_seed(1), w2.angle_shape(BLOCK)
    start = torch.zeros(shape)
    if stored:
        module.register_buffer("w2_angles", torch.randn(shape, generator=generator) * stored)
        start = module.w2_angles.clone()
    if moved:
        module.register_parameter(w2.ANGLES[reading], nn.Parameter(start + torch.randn(shape, generator=generator) * moved))
    return module


def _graph(fn):
    """The names of the node types of an autograd graph."""
    names, seen, queue = set(), set(), [fn]
    while queue:
        node = queue.pop()
        if node is None or id(node) in seen:
            continue
        seen.add(id(node))
        names.add(type(node).__name__)
        queue += [parent for parent, _ in node.next_functions]
    return names


def _run(module):
    """A forward and backward of the linear: its output, the gradient of every input, and the routes it took."""
    x = torch.randn(9, WIDTH, generator=torch.Generator().manual_seed(2), requires_grad=True)
    y = module(x)
    leaves = [x] + [p for p in module.parameters() if p.requires_grad]
    gradients = torch.autograd.grad(y.pow(2).sum(), leaves)
    return [y.detach(), *gradients], _graph(y.grad_fn) & {"_TurnBackward", "_TurnStagedBackward"}


def test_a_dense_block_is_no_part_of_a_schemes_identity():
    """Two schemes that differ only in the dense block are equal and hash alike, so every registered contract,
    its sibling by compute dtype and the support records that name it are what they were, and a model whose
    linears set it is still its contract's (`assert_realized`)."""
    base = kp.contract("w2-h32-v4-fp32").w2
    mine = dataclasses.replace(base, dense_block=0)
    assert mine == base and hash(mine) == hash(base) and {mine, base} == {base}
    assert mine.dense_block == 0 and base.dense_block is None
    assert all(c.w2 is None or c.w2.dense_block is None for c in kp.CONTRACTS.values())
    assert all(c.tables is None or c.tables.dense_block is None for c in kp.CONTRACTS.values())
    assert kp.sibling("w2-h32-v4-fp32", "bf16") == "w2-h32-v4-bf16"
    model = km.build(tiny_config(), seed=0)
    w2.install(model, onboard.w2_linears(model, "w2-h32-fp32"), dataclasses.replace(kp.contract("w2-h32-fp32").w2,
                                                                                     dense_block=0), seed=0)
    kp.assert_realized(model, "w2-h32-fp32")
    assert {m.scheme.products_to for m in w2.linears(model).values()} == {0}
    # The negative control: a field that is part of the identity still tells schemes, and models, apart.
    assert dataclasses.replace(base, offset_bits=1) != base
    with pytest.raises(ValueError, match="holds two-bit linears"):
        kp.assert_realized(model, "w2-fp32")


@pytest.mark.parametrize("bad", [-1, 1.5, True, "32"])
def test_a_dense_block_is_a_width_or_none(bad):
    with pytest.raises(ValueError, match="dense block"):
        w2.Scheme("w2", "signed-fwht64", dense_block=bad)
    for good in (None, 0, 32, 4096):  # the negative control: what is a width is taken
        assert w2.Scheme("w2", "signed-fwht64", dense_block=good).dense_block == good


def test_without_its_own_dense_block_a_scheme_follows_the_global_when_the_rotation_is_taken(monkeypatch):
    """None leaves the line to `DENSE_BLOCK`, read when it is used, so code that sets the global still moves every
    linear of a scheme that does not say; a scheme that says keeps its own line whatever the global is."""
    default, own = w2.Scheme("w2", "signed-fwht64"), w2.Scheme("w2", "signed-fwht64", dense_block=4096)
    assert default.products_to == w2.DENSE_BLOCK == 1024 and own.products_to == 4096
    monkeypatch.setattr(w2, "DENSE_BLOCK", 32)
    assert default.products_to == 32  # the negative control of the next line: the global does reach a scheme
    assert own.products_to == 4096


@pytest.mark.parametrize("reading", ["basis", "layer"])
@pytest.mark.parametrize("line,default", [(32, 1024), (1024, 32)], ids=["stages-by-the-scheme", "products-by-the-scheme"])
def test_a_schemes_dense_block_takes_the_route_the_global_would(reading, line, default, monkeypatch):
    """A linear made with `dense_block=line`, under a global of `default`, computes bit for bit what a linear of
    the default scheme computes with the global at `line`: the output and the gradient of the input, the master,
    the scales and the angles. A block of 64 goes stage by stage on a line of 32 and as one product on a line of
    1,024, so each case reaches the other route than its global."""
    monkeypatch.setattr(w2, "DENSE_BLOCK", default)
    own, own_route = _run(_linear(dense_block=line, reading=reading))
    other, other_route = _run(_linear(reading=reading))  # the negative control: the global's route, other bits
    monkeypatch.setattr(w2, "DENSE_BLOCK", line)
    by_global, global_route = _run(_linear(reading=reading))
    route = {"_TurnBackward"} if BLOCK <= line else {"_TurnStagedBackward"}
    assert own_route == global_route == route and other_route != route
    assert len(own) == len(by_global) == 5  # the input, the master, the scales' log-change, the angles
    assert all(torch.equal(a, b) for a, b in zip(own, by_global))
    assert not all(torch.equal(a, b) for a, b in zip(own, other))
    assert all(torch.allclose(a, b, rtol=1e-4, atol=1e-5 * float(b.abs().max())) for a, b in zip(own, other))


@pytest.mark.parametrize("line,default", [(32, 1024), (1024, 32)], ids=["stages-by-the-scheme", "products-by-the-scheme"])
def test_a_schemes_dense_block_decides_how_dense_weight_takes_the_rotation_back(line, default, monkeypatch):
    """`dense_weight` takes the hard weight back through the linear's rotation by the scheme's route: one product
    with the transposed matrix up to the line, the stages in reverse past it."""
    monkeypatch.setattr(w2, "DENSE_BLOCK", default)  # read through the package where it is used: one binding
    taken = []
    spies = {name: (lambda f, n: lambda *a, **k: (taken.append(n), f(*a, **k))[1])(getattr(w2, name), name)
             for name in ("_turned", "_staged")}

    def route(module):
        taken.clear()
        w2.dense_weight(module)
        return list(taken)

    expected = ["_turned"] if BLOCK <= line else ["_staged"]
    with patched(w2, **spies):
        assert route(_linear(dense_block=line, moved=0.0)) == expected
        assert route(_linear(moved=0.0)) != expected  # the negative control: the default scheme takes the global's route
