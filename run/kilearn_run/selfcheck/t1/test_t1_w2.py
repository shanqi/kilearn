"""t1: two-bit weights (kilearn.w2) and frozen-code grids (kilearn.w2.vq) on the device. A two-bit linear computes
on the device what it computes on the CPU, forward and backward, and its dense weight is the plain linear of its
forward there; a two-bit student trained on the device exports packed and comes back as its weights, to the bit, and
made plain scores what it scored. A frozen-code weight (affine and codebook grids, with and without a rotation, a
table per block of rows, stacked experts) decodes on the device as on the CPU, in fp32 and narrowed to bf16, and its
trained parts get the CPU's gradients; a model held on such grids exports to plain weights that compute what it did.

Each layer is built and fitted on the CPU and moved to the device, so the CPU side never runs linear attention."""

from __future__ import annotations

import copy

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from kilearn import loop, onboard, w2
from kilearn import data as kd
from kilearn import model as km
from kilearn import params as kp
from kilearn import signals as ks
from kilearn.testing import sequences, tiny_config
from kilearn.w2 import packed as kpk
from kilearn.w2 import vq

pytestmark = pytest.mark.t1

# The accelerator gate's bounds for a gradient against the CPU (kilearn/fixtures/accelerator/mps_tiny_fp32.json), and
# for one tensor computed two ways on the same device: rtol 1e-5, atol 1e-6.
GATE_RTOL, GATE_ATOL, SAME_RTOL, SAME_ATOL = 1e-3, 1e-5, 1e-5, 1e-6

# `FrozenCodes.stored` (w2/vq.py) builds the row offsets of a table per block of rows with torch.arange on the CPU and
# adds them to codes on the device, so an fp32 decode with `rows_per_table` fails off the CPU. Its fix is a pull
# request of its own (#39): until it lands the case is an expected failure there, and once it lands the mark comes off.
# Its two siblings (the bf16 decode and its backward, `_codebook_matrix` and `_NarrowDecode.backward`) build theirs on
# the codes' device and pass.
TABLES_ON_THE_CPU = ("w2/vq.py FrozenCodes.stored adds row offsets built on the CPU (torch.arange without the codes' "
                     "device) to codes on the device; fixed by pull request #39, after which this case passes")

# torch on MPS (2.14) returns wrong values from one `.to("cpu", torch.float64)` of an MPS tensor (some come back 0;
# `.cpu()` then `.double()` is right, and so is every other dtype). kilearn makes that cast where it fits a two-bit
# linear's scales (w2.fit_scales and fit_offsets, w2/codec.py) and takes a transformed hard weight back to a plain one
# (w2.dense_weight, w2/convert.py, which w2.to_plain calls; without a transform it casts nothing): an expected failure
# on MPS until its own pull request.
FLOAT64_ON_MPS = ("torch on MPS returns wrong values from one .to('cpu', torch.float64) of an MPS tensor; kilearn "
                  "makes that cast in w2.fit_scales, fit_offsets and dense_weight: fixed in its own pull request, "
                  "after which this case passes")


def _float64_on_mps(request, device, casts: bool = True) -> None:
    if device.type == "mps" and casts:
        request.applymarker(pytest.mark.xfail(reason=FLOAT64_ON_MPS, strict=True))


def _w(*shape, seed=0) -> torch.Tensor:
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


def _grads(module) -> dict:
    return {n: p.grad.detach().float().cpu() for n, p in module.named_parameters() if p.grad is not None}


# --- a two-bit linear -----------------------------------------------------------------------------------------------

LINEARS = {"identity": (w2.IDENTITY, 40, None), "h32": (w2.H32, 40, 64),
           "wide-shared-signs": (w2.Scheme("w2", "signed-fwht64", True), 192, 192),
           "ternary": (w2.Scheme("t128", "signed-fwht4096", True), 300, 512)}


def _linear(name, device=None):
    """A two-bit linear on `name`'s scheme, built on the CPU (or on `device`) from one nn.Linear, its scales moved."""
    scheme, in_features, width = LINEARS[name]
    base = nn.Linear(in_features, 5)
    base.load_state_dict({k: _w(*v.shape, seed=i) / in_features ** 0.5
                          for i, (k, v) in enumerate(base.state_dict().items())})
    signs = None if width is None else w2.seeded_signs(width, 3)
    if device is not None:
        base, signs = base.to(device), None if signs is None else signs.to(device)
    module = w2.W2Linear(base, scheme, signs)
    with torch.no_grad():
        module.w2_rho.add_(0.1 * _w(*module.w2_rho.shape, seed=1).to(module.w2_rho.device))
    return module


@pytest.mark.parametrize("name", list(LINEARS))
def test_a_two_bit_linear_computes_on_the_device_what_it_computes_on_the_cpu(device, name):
    """The same module on the CPU and on the device: the same codes, and the output and every gradient to the gate's
    bounds."""
    in_features = LINEARS[name][1]
    module = _linear(name)
    on_device = copy.deepcopy(module).to(device)
    x = _w(7, in_features, seed=2)
    outs = []
    for m, xx in ((module, x), (on_device, x.to(device))):
        out = m(xx)
        out.pow(2).sum().backward()
        outs.append(out.detach().cpu())
    assert torch.equal(on_device.codes().cpu(), module.codes())
    torch.testing.assert_close(outs[1], outs[0], rtol=GATE_RTOL, atol=GATE_ATOL)
    cpu, dev = _grads(module), _grads(on_device)
    assert cpu.keys() == dev.keys() and cpu
    for n, g in cpu.items():
        torch.testing.assert_close(dev[n], g, rtol=GATE_RTOL, atol=GATE_ATOL, msg=n)


@pytest.mark.parametrize("name", list(LINEARS))
def test_a_two_bit_linear_built_on_the_device_fits_the_scales_the_cpu_fits(device, name, request):
    """A two-bit linear built from an nn.Linear already on the device fits its scales on the host from the master it
    holds there (in float64): the CPU's scales to the bit wherever the two masters are the same to the bit."""
    _float64_on_mps(request, device)
    cpu, dev = _linear(name), _linear(name, device)
    want, got = cpu.state_dict(), {k: v.cpu() for k, v in dev.state_dict().items()}
    assert want.keys() == got.keys() and all(v.device.type == device.type for v in dev.state_dict().values())
    if torch.equal(got["weight"], want["weight"]):
        assert torch.equal(got["w2_init_scale"], want["w2_init_scale"])
    else:  # a transform taken on the device rounds otherwise: one FP16 step
        torch.testing.assert_close(got["w2_init_scale"], want["w2_init_scale"], rtol=2.0 ** -10, atol=0.0)


@pytest.mark.parametrize("name", list(LINEARS))
def test_a_two_bit_linears_dense_weight_on_the_device_is_the_plain_linear_of_its_forward(device, name, request,
                                                                                        record_property):
    """On the device, `w2.dense_weight` is the CPU's to the bit (both take the same hard weight back on the host, in
    float64), on the device, and the plain linear of the forward there (within 2e-6, test_w2_export)."""
    _float64_on_mps(request, device, casts=LINEARS[name][2] is not None)
    module = _linear(name)
    on_device = copy.deepcopy(module).to(device)
    x = _w(7, LINEARS[name][1], seed=2).to(device)
    with torch.no_grad():
        dense = w2.dense_weight(on_device)
        assert dense.device.type == device.type and torch.equal(dense.cpu(), w2.dense_weight(module))
        gap = float((on_device(x) - F.linear(x, dense, on_device.bias)).abs().max())
    record_property("dense_gap", gap)
    assert gap < 2e-6


def _batch(device) -> ks.Batch:
    b = next(kd.TokenStream(sequences(64), seq_len=16, batch_size=8, seed=0))
    return ks.Batch(b.input_ids.to(device), b.labels.to(device), b.loss_mask.to(device))


def _student(device, precision):
    """The tiny model on `precision`'s two-bit linears (installed on the CPU), its latent weights and scales trained
    three steps on the device; and the batch it trained on."""
    model = km.build(tiny_config(), seed=0)
    names = w2.install(model, onboard.w2_linears(model, precision), kp.contract(precision).w2)
    params = kp.Subset(names + w2.latent_names(model))
    params.apply(model)
    model.to(device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=0.0)
    run = loop.start(model, params, precision, optimizer, admit=lambda m, p: {})
    batch = _batch(device)
    for _ in range(3):
        loop.step(model, run, [batch], [ks.CrossEntropy()], optimizer)
    return model, batch


@pytest.mark.parametrize("precision", ["w2-fp32", "w2-h32-fp32"])
def test_a_two_bit_student_trained_on_the_device_exports_packed_as_its_weights(device, tmp_path, precision):
    """A student trained on the device, written packed (codes, FP16 scales, signs) and read back: every hard weight
    the student's to the bit, and on the device it scores exactly what the student scored."""
    model, batch = _student(device, precision)
    kpk.save(model, tmp_path / "packed", precision=precision)
    loaded, _ = kpk.load(tmp_path / "packed")
    sites, back = w2.linears(model), w2.linears(loaded)
    assert set(back) == set(sites) and sites
    for name, module in sites.items():
        assert torch.equal(back[name].hard_weight(), module.hard_weight().detach().cpu()), name
    loaded.to(device)
    with torch.no_grad():
        assert torch.equal(loop.token_logprobs(loaded, batch, precision=precision),
                           loop.token_logprobs(model, batch, precision=precision))


@pytest.mark.parametrize("precision", ["w2-fp32", "w2-h32-fp32"])
def test_a_two_bit_student_trained_on_the_device_made_plain_there_scores_what_it_scored(device, precision, request):
    """The student made plain on the device (w2.to_plain): no two-bit linear left, and under fp32 it scores what the
    student scored under its contract, within 1e-5 (test_w2_export)."""
    _float64_on_mps(request, device, casts=precision != "w2-fp32")  # w2-fp32: no transform
    model, batch = _student(device, precision)
    with torch.no_grad():
        student = loop.token_logprobs(model, batch, precision=precision)
        w2.to_plain(model)
        assert not w2.linears(model)
        gap = float((loop.token_logprobs(model, batch, precision="fp32") - student).abs().max())
    assert gap < 1e-5


# --- frozen-code grids ----------------------------------------------------------------------------------------------

ROT = vq.Rotation(32)
VEC = vq.Codebook(dim=2, bits=6, axis=0)
AFF = vq.Affine(bits=6, group=32)
SITES = {"affine": (vq.Site(AFF), (8, 64)), "codebook": (vq.Site(VEC), (8, 64)),
         "codebook-rotation": (vq.Site(VEC, ROT), (8, 64)), "affine-rotation": (vq.Site(AFF, ROT), (8, 64)),
         "tables": (vq.Site(vq.Codebook(dim=2, bits=4, rows_per_table=4)), (8, 64)),
         "stacked-tables-rotation": (vq.Site(vq.Codebook(dim=2, bits=6, rows_per_table=4),
                                             vq.Rotation(32, per_expert=True)), (3, 8, 64))}
CASES = [(name, "fp32") for name in SITES] + [(name, "bf16") for name, (site, _) in SITES.items()
                                              if isinstance(site.grid, vq.Codebook)]


@pytest.mark.parametrize("name,dtype", CASES, ids=[f"{n}-{d}" for n, d in CASES])
def test_a_frozen_code_weight_decodes_and_trains_on_the_device_as_on_the_cpu(device, name, dtype, request):
    """A weight fitted on the CPU and moved to the device decodes there as on the CPU (to the bit without a rotation,
    to rtol 1e-5 with one), in fp32 and, on a codebook grid, narrowed to bf16; and a loss of it gives every trained
    part (entries, scales, minimums, angles) the CPU's gradient to the gate's bounds."""
    site, shape = SITES[name]
    tables = isinstance(site.grid, vq.Codebook) and site.grid.rows_per_table is not None
    if tables and dtype == "fp32" and device.type != "cpu":
        request.applymarker(pytest.mark.xfail(reason=TABLES_ON_THE_CPU, raises=RuntimeError, strict=True))
    q = vq.FrozenCodes.fit(_w(*shape), site, signs=w2.seeded_signs(shape[-1], 5) if site.rotation else None)
    if hasattr(q, "angles"):
        with torch.no_grad():
            q.angles.uniform_(-0.3, 0.3, generator=torch.Generator().manual_seed(4))
    on_device = copy.deepcopy(q).to(device)
    narrow = torch.bfloat16 if dtype == "bf16" else None
    x = _w(5, shape[-1], seed=8)
    decoded = []
    for module, xx in ((q, x), (on_device, x.to(device))):
        weight = module(narrow)
        (xx.to(weight.dtype) @ weight.transpose(-1, -2)).float().pow(2).sum().backward()
        decoded.append(weight.detach().float().cpu())
    if site.rotation is None:
        assert torch.equal(decoded[1], decoded[0])
    else:
        torch.testing.assert_close(decoded[1], decoded[0], rtol=SAME_RTOL if narrow is None else 1e-2, atol=SAME_ATOL)
    cpu, dev = _grads(q), _grads(on_device)
    assert cpu.keys() == dev.keys() and cpu
    for n, g in cpu.items():
        torch.testing.assert_close(dev[n], g, rtol=GATE_RTOL if narrow is None else 1e-2, atol=GATE_ATOL, msg=n)


class _Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(32, 64, bias=False)
        self.b = nn.Linear(64, 32, bias=False)
        self.norm = nn.LayerNorm(32)

    def forward(self, x):
        return self.norm(self.b(torch.relu(self.a(x))))


def test_a_model_held_on_frozen_codes_exports_plain_on_the_device_to_what_it_computed(device):
    """Two layers held on the device (an affine grid; a codebook with a rotation whose angles moved), then made
    plain there (vq.to_plain): plain parameters on the device, computing what the held model computed."""
    torch.manual_seed(0)
    model = _Tiny()
    sites = vq.SiteMap({r"a\.weight": vq.Site(AFF), r"b\.weight": vq.Site(VEC, vq.Rotation(64))})
    vq.install(model, sites, signs={"b.weight": w2.seeded_signs(64, 2)})
    with torch.no_grad():
        model.b.weight_q.angles.fill_(0.1)
    model.to(device)
    x = _w(5, 32, seed=6).to(device)
    with torch.no_grad():
        held = model(x)
    assert vq.to_plain(model) == ("a.weight", "b.weight") and not vq.frozen(model)
    assert isinstance(model.a.weight, nn.Parameter) and model.a.weight.device.type == device.type
    with torch.no_grad():
        torch.testing.assert_close(model(x).cpu(), held.cpu(), rtol=SAME_RTOL, atol=SAME_ATOL)
