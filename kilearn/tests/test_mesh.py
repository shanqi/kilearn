"""T0: the mesh (kilearn/mesh.py) — a two-bit model sharded across the ranks of a process group: its rows of each
master, a step's totals, the store and the leaving, and the sharded readings of kilearn/w2/distill.py. Ranks are
processes on the CPU (gloo), started as a launcher starts them, with RANK, WORLD_SIZE, MASTER_ADDR, MASTER_PORT in
the environment. Sharded runs of whole stages are in test_mesh_stages.py."""

import json
import os
import socket
import subprocess
import sys
import time
import types


import pytest
import torch
from safetensors.torch import save_file
from torch import nn
from torch.distributed.fsdp import FSDPModule

from kilearn import checkpoint as ck
from kilearn import loop
from kilearn import mesh as kmesh
from kilearn import model as km
from kilearn import onboard
from kilearn import params as kp
from kilearn import signals as ks
from kilearn import teacher as kt
from kilearn import w2
from kilearn.w2 import distill
from kilearn import testing
from kilearn.testing import patched, restored, tiny_config, two_bit_start

pytestmark = [pytest.mark.t0, pytest.mark.usefixtures("two_bit_shapes")]  # the study shapes (conftest.py)

RANKS = 2


def _rows(path, n, vocab, seed):
    save_file({"input_ids": torch.randint(0, vocab, (n, 17), generator=torch.Generator().manual_seed(seed)).int()}, str(path))
    return path


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    root = tmp_path_factory.mktemp("mesh")
    config = tiny_config()
    model = km.build(config, seed=0)  # a teacher trained a little on its own rows, so its distributions are not flat
    rows = torch.randint(0, config.vocab_size, (16, 17), generator=torch.Generator().manual_seed(7))
    loop.train(model, kp.Full(), iter(lambda: kt.rows_batch(rows), None), [ks.CrossEntropy()], "fp32", steps=30,
               optimizer=torch.optim.AdamW(model.parameters(), lr=3e-3))
    ck.save(model, root / "teacher", precision="fp32")
    paths = {"teacher": root / "teacher", "rows": _rows(root / "train.safetensors", 32, 256, 1),
             "held_out": _rows(root / "held.safetensors", 8, 256, 2)}
    for name in ("rows", "held_out"):
        paths[f"{name}_targets"] = root / f"{name}.teacher.safetensors"
        distill.take_targets(paths["teacher"], paths[name], paths[f"{name}_targets"], k=32)
    return paths


def test_the_distance_from_the_hadamard_is_reduced_over_every_rank(files):
    """The two figures a sharded run logs for its rotation, held to the one-process figures with the largest angle
    on the OTHER rank: this rank holds the first rows of every set of angles, the other rank's reduction of the
    rest (sum of squares, count, largest) comes back from the gather. In the two-rank runs above the largest angle
    happens to sit in rank 0's rows, so a rank that reported its own largest as the model's went unseen there."""
    precision = "w2-h32-fp32"
    model, _ = ck.load(files["teacher"])
    w2.install(model, onboard.w2_linears(model, precision), kp.contract(precision).w2, seed=0)
    names = w2.train_rotation(model, "basis")
    generator = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for name in names:
            angles = model.get_parameter(name)
            angles.copy_(0.01 * torch.randn(angles.shape, generator=generator))
            angles[-1] *= 7.0  # the last rows, the other rank's, hold the largest
    cut = lambda t: t.shape[0] // 2
    rest = [model.get_parameter(name).detach().double()[cut(model.get_parameter(name)):] for name in names]
    other = (sum(float(r.square().sum()) for r in rest), sum(r.numel() for r in rest), max(float(r.abs().max()) for r in rest))
    with patched(kmesh, sharded=lambda tensor: True, local=lambda tensor: tensor[:cut(tensor)],
                 gather=lambda mine, mesh: [mine, other]):
        largest, rms = distill.rotation_moved(model, mesh=object())
    want_largest, want_rms = w2.rotation_moved(model)
    assert largest == pytest.approx(want_largest, rel=1e-9) and rms == pytest.approx(want_rms, rel=1e-9)
    assert largest > max(float(model.get_parameter(n)[:cut(model.get_parameter(n))].abs().max()) for n in names)


def test_a_rank_carries_its_rows_of_a_master_as_the_whole_model_would(files):
    """`thaw_part` on the two halves of a linear's rows against `thaw` on the whole: the same master, bit for bit,
    after the scales moved under held codes. Structurally zero groups and the tables' scheme are in the model."""
    def frozen_model():
        precision = "w2-h32-v4-fp32"
        model, _ = ck.load(files["teacher"])
        w2.install_tables(model, *onboard.tables(model, precision), kp.contract(precision).tables)
        w2.install(model, onboard.w2_linears(model, precision), kp.contract(precision).w2, seed=0)
        modules = [*w2.linears(model).values(), *w2.tables(model).values()]
        generator = torch.Generator().manual_seed(5)
        with torch.no_grad():
            for module in modules:
                module.freeze()
                module.w2_rho.add_(0.3 * torch.randn(module.w2_rho.shape, generator=generator))
        return modules

    whole, parts = frozen_model(), frozen_model()
    for a, b in zip(whole, parts, strict=True):
        a.thaw()
        cut = b.weight.shape[0] // 2
        held = b._buffers["w2_codes"], b._buffers["w2_frozen_scale"]
        b.thaw_part(b.weight.data[:cut], b.w2_rho.data[:cut], slice(0, cut))
        b.register_buffer("w2_codes", held[0]), b.register_buffer("w2_frozen_scale", held[1])  # the other rank's copy
        b.thaw_part(b.weight.data[cut:], b.w2_rho.data[cut:], slice(cut, b.weight.shape[0]))
        assert not b.frozen and torch.equal(a.weight, b.weight)
    with pytest.raises(ValueError, match="are not a part of"):
        module = frozen_model()[0]
        module.thaw_part(module.weight.data[:3], module.w2_rho.data[:2], slice(0, 3))


class _Banked(kp.Full):
    """A parameter choice with two normalisation groups: a row's tokens are its group's."""

    def groups(self, batch):
        rows = torch.arange(len(batch.input_ids)) % 2
        return rows[:, None].expand_as(batch.labels)


def test_a_step_gives_ranks_whose_weights_differ_the_step_s_totals():
    """The ranks' gradients are averaged, so the step is one batch's only when every rank divides each signal by
    the same number in each normalisation group: the step's total over the ranks. Counted before any forward, from
    what each rank reports. Here the other rank is made to report half this one's weight, and the step is run on
    the mean of the two; then the same total split differently over two groups, which a comparison of totals would
    pass; ranks that report equal weights use their own; and one group where this rank has two is not one step."""
    batch = kt.rows_batch(torch.randint(0, 16, (2, 9), generator=torch.Generator().manual_seed(0)))
    given = []
    metrics = loop.StepMetrics(step=0, loss={"ce": 0.0}, weight={"ce": 1.0}, grad_norm=0.0, quarantined=(), masked={"ce": 0.0})
    run = types.SimpleNamespace(params=kp.Full())
    banked = types.SimpleNamespace(params=_Banked())
    with patched(loop, step=lambda *a, totals=None, **k: given.append(totals) or metrics), \
            patched(kmesh, total=lambda values, mesh: torch.as_tensor(values, dtype=torch.float64)):
        with patched(kmesh, gather=lambda mine, mesh: [mine, {n: [v / 2 for v in values] for n, values in mine.items()}]):
            kmesh.step(nn.Linear(2, 2), run, [batch], [ks.CrossEntropy()], None, mesh=None)
        assert given[-1] == {"ce": [12.0]}  # 16 here and 8 there: 24 in the step, 12 a rank
        with patched(kmesh, gather=lambda mine, mesh: [mine, {n: [values[0] + 2, values[1] - 2] for n, values in mine.items()}]):
            kmesh.step(nn.Linear(2, 2), banked, [batch], [ks.CrossEntropy()], None, mesh=None)
        assert given[-1] == {"ce": [9.0, 7.0]}
        with patched(kmesh, gather=lambda mine, mesh: [mine, mine]):
            kmesh.step(nn.Linear(2, 2), run, [batch], [ks.CrossEntropy()], None, mesh=None)
        assert given[-1] is None  # equal weights: each rank's own total is the step's over the ranks
        with patched(kmesh, gather=lambda mine, mesh: [mine, {n: [sum(values)] for n, values in mine.items()}]):
            with pytest.raises(ValueError, match=r"ce: \[1, 2\] normalisation groups"):
                kmesh.step(nn.Linear(2, 2), banked, [batch], [ks.CrossEntropy()], None, mesh=None)
    assert len(given) == 3  # the loop's step was asked three times, and not for the refused one


def test_parts_given_the_step_s_totals_average_to_the_whole_step_s_gradient():
    """What the mesh's step relies on, in one process: two parts of a step whose rows weigh differently (a loss on
    some of each row's tokens), each normalised by the step's total over two, have gradients whose mean is the whole
    step's. The negative control is each part normalised by its own total, which is not."""
    model = km.build(tiny_config(), seed=0)
    generator = torch.Generator().manual_seed(4)
    rows = torch.randint(0, 256, (8, 17), generator=generator)
    mask = torch.rand((8, 16), generator=generator) < torch.linspace(0.1, 0.9, 8)[:, None]  # the last rows weigh most
    mask[:, 0] = True
    batch = lambda index: ks.Batch(rows[index, :-1], rows[index, 1:], mask[index], {}, None)
    signals = [ks.CrossEntropy()]

    def gradient(index, totals=None):
        model.zero_grad(set_to_none=True)
        out = loop.step_loss(model, [batch(index)], signals, totals=totals)
        return torch.cat([p.grad.flatten().double() for p in model.parameters() if p.grad is not None]), out

    whole, reported = gradient(torch.arange(8))
    total = float(mask.sum())
    assert reported["weight"]["ce"] == total and float(mask[:4].sum()) != float(mask[4:].sum())
    parts = [gradient(index, {"ce": [total / 2]}) for index in (torch.arange(4), torch.arange(4, 8))]
    mean = (parts[0][0] + parts[1][0]) / 2
    assert float((mean - whole).abs().max()) <= 1e-6 * float(whole.abs().max())
    # each part reports its sum over the given total: together, the step's loss
    assert sum(out["loss"]["ce"] * out["weight"]["ce"] for _, out in parts) / total == pytest.approx(reported["loss"]["ce"], rel=1e-9)
    own = (gradient(torch.arange(4))[0] + gradient(torch.arange(4, 8))[0]) / 2
    assert float((own - whole).abs().max()) > 1e-3 * float(whole.abs().max())
    with pytest.raises(ValueError, match="has weight in a group whose given total is zero"):
        loop.step_loss(model, [batch(torch.arange(4))], signals, totals={"ce": [0.0]})
    with pytest.raises(ValueError, match="totals were given for"):
        loop.step_loss(model, [batch(torch.arange(4))], signals, totals={"kl": [1.0]})


def test_no_rank_leaves_the_group_before_every_rank_has_come_to_leave_it():
    """Two ranks on gloo, in their own processes: rank 0 comes to leave a second and a half after rank 1, as when it
    writes the gathered model alone. Rank 1's leave returns only once rank 0 has come to it, so no rank tears its
    group down while another still holds its own."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    script = (
        "import json, os, sys, time\n"
        "from kilearn import mesh as kmesh\n"
        "kmesh.join('cpu')\n"
        "if os.environ['RANK'] == '0':\n"
        "    time.sleep(1.5)\n"
        "came = time.time()\n"
        "kmesh.leave()\n"
        "print(json.dumps({'came': came, 'left': time.time()}))\n")
    processes = [subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                  text=True, env={**os.environ, "RANK": str(r), "WORLD_SIZE": "2",
                                                  "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port)})
                 for r in range(2)]
    try:
        outs = [p.communicate(timeout=120) for p in processes]
    finally:
        for p in processes:
            p.kill()
    assert [p.returncode for p in processes] == [0, 0], outs
    first, second = (json.loads(out.strip().splitlines()[-1]) for out, _ in outs)
    assert second["came"] < first["came"] - 1.0  # rank 1 came to leave well before rank 0
    assert second["left"] >= first["came"]


def test_the_store_s_host_closes_it_only_after_every_other_rank_has_left():
    """Two ranks on gloo, started without a launcher's agent, so rank 0 hosts the store `join` made. Rank 1 counts
    itself out a second and a half late (its store is slowed for this): rank 0's leave returns only after that, so
    the store is not torn down while another rank still holds a connection to it. Each rank says on stderr that it
    left its group, which tells an abort after the group's teardown from one inside it."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    script = (
        "import json, os, time\n"
        "from kilearn import mesh as kmesh\n"
        "kmesh.join('cpu')\n"
        "class Slow:\n"
        "    def __init__(self, store):\n"
        "        self.store = store\n"
        "    def add(self, key, n):\n"
        "        time.sleep(1.5)\n"
        "        return self.store.add(key, n)\n"
        "if os.environ['RANK'] == '1':\n"
        "    kmesh._held['store'] = Slow(kmesh._held['store'])\n"
        "came = time.time()\n"
        "kmesh.leave()\n"
        "print(json.dumps({'came': came, 'left': time.time(), 'held': kmesh._held}))\n")
    processes = [subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                  text=True, env={**os.environ, "RANK": str(r), "WORLD_SIZE": "2",
                                                  "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port)})
                 for r in range(2)]
    try:
        outs = [p.communicate(timeout=120) for p in processes]
    finally:
        for p in processes:
            p.kill()
    assert [p.returncode for p in processes] == [0, 0], outs
    host, other = (json.loads(out.strip().splitlines()[-1]) for out, _ in outs)
    assert host["left"] - host["came"] > 1.2  # the host waited for rank 1's count
    assert host["left"] >= other["left"] - 0.25  # and returned no earlier than rank 1 had counted itself out
    assert host["held"] == other["held"] == {}  # neither process keeps the store past leave
    for r, (_, err) in enumerate(outs):
        assert f"kilearn.mesh: rank {r} left its group" in err, err


def test_a_host_waiting_for_a_rank_that_never_leaves_says_how_many_did():
    """A rank that ends badly after the barrier never counts itself out: the store's host does not wait for it for
    good, it fails after LEAVE_SECONDS and says how many of the other ranks it saw leave. Negative control: with every
    other rank counted, it returns."""
    class Store:
        def __init__(self, count):
            self.count = count

        def add(self, key, n):
            assert key == kmesh.LEFT
            self.count += n
            return self.count

    with restored(kmesh._held), patched(kmesh, LEAVE_SECONDS=0.2):  # what `join` keeps, filled in place
        kmesh._held.update(store=Store(1), rank=0, world=3)
        started = time.monotonic()
        with pytest.raises(RuntimeError, match="for the other 2 ranks to leave and 1 did"):
            kmesh.leave()
        assert time.monotonic() - started < 30  # LEAVE_SECONDS, not the minute a run waits
        assert kmesh._held == {}
        kmesh._held.update(store=Store(2), rank=0, world=3)
        kmesh.leave()
        assert kmesh._held == {}


def test_a_rank_without_what_a_launcher_gives_is_refused_by_name(monkeypatch):
    """`join` refuses a process that was not started as a rank, naming what it lacks, rather than train alone."""
    for name in ("RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"):
        monkeypatch.setenv(name, "1" if name != "MASTER_ADDR" else "127.0.0.1")
    monkeypatch.delenv("MASTER_PORT")
    monkeypatch.delenv("WORLD_SIZE")
    with pytest.raises(ValueError, match="this process has no WORLD_SIZE, MASTER_PORT"):
        kmesh.join("cpu")


def test_an_optimizer_s_shards_load_only_onto_the_shards_they_were_taken_from(monkeypatch):
    """On a mesh of one rank, in this process: the state taken from an optimizer of sharded parameters is plain
    tensors, and loaded into a fresh optimizer over the same parameters it is the state it was, moments sharded
    again, so the next step is the step the first optimizer would take. A moment of another shape — another rank's
    part where the rows do not divide evenly, another mesh's, another model's — is refused."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    for name, value in (("RANK", "0"), ("WORLD_SIZE", "1"), ("MASTER_ADDR", "127.0.0.1"), ("MASTER_PORT", str(port))):
        monkeypatch.setenv(name, value)
    try:
        mesh = kmesh.join("cpu")
        torch.manual_seed(0)
        model = nn.Sequential(nn.Linear(3, 5), nn.Linear(5, 2))
        kmesh.shard(model, list(model), mesh)
        make = lambda: torch.optim.AdamW(model.parameters(), lr=1e-2, foreach=False)
        first, x = make(), torch.randn(4, 3)
        for _ in range(2):
            first.zero_grad()
            model(x).square().sum().backward()
            first.step()
        taken = kmesh.optimizer_shards(first)
        moments = [v for entry in taken["state"].values() for k, v in entry.items() if k != "step"]
        assert moments and all(type(v) is torch.Tensor and v.device.type == "cpu" for v in moments)
        assert any(float(v.abs().max()) > 0 for v in moments)
        again = make()
        kmesh.load_optimizer_shards(again, taken, mesh)
        back = kmesh.optimizer_shards(again)
        assert back["state"].keys() == taken["state"].keys()
        for index, entry in taken["state"].items():
            assert all(torch.equal(torch.as_tensor(back["state"][index][k]), torch.as_tensor(v)) for k, v in entry.items())
        assert all(isinstance(v, kmesh.DTensor) for entry in again.state_dict()["state"].values()
                   for k, v in entry.items() if k != "step")
        wrong = {"state": {i: {k: (v[:-1] if k == "exp_avg" and i == 0 else v) for k, v in entry.items()}
                           for i, entry in taken["state"].items()}, "param_groups": taken["param_groups"]}
        with pytest.raises(ValueError, match=r"optimizer state 'exp_avg' of parameter 0 is \[4, 3\]; this rank's shard of it is \[5, 3\]"):
            kmesh.load_optimizer_shards(make(), wrong, mesh)
        with pytest.raises(ValueError, match="names parameters this optimizer does not hold"):
            kmesh.load_optimizer_shards(make(), {"state": {9: {}}, "param_groups": taken["param_groups"]}, mesh)
    finally:
        kmesh.leave()


def test_a_sharded_module_is_still_its_architecture():
    """fully_shard regroups a module under a subclass it names FSDP<Class>; records and manifests are keyed by the
    class underneath. Without this a sharded model is refused as an architecture nobody onboarded."""
    class Block(nn.Linear):
        pass

    block = Block(2, 2)
    assert km.architecture(block) == "Block"
    block.__class__ = type("FSDPBlock", (FSDPModule, Block), {})  # what fully_shard does to the module it is given
    assert type(block).__name__ == "FSDPBlock" and km.architecture(block) == "Block"


def test_the_probe_s_sums_give_its_correlations():
    """What a sharded probe adds over its ranks (`_moments`, then `_same_side` about the means those sums give) is
    the two correlations the one-process probe takes from the whole vectors (`_correlation`): on vectors whose
    means are far from zero, cut into three unequal parts as ranks holding rows of a matrix would. A sign count
    about zero, where the means are not, would be another number."""
    generator = torch.Generator().manual_seed(11)
    pull = torch.randn(4000, generator=generator, dtype=torch.float64)
    a = 3.0 + pull + 2.0 * torch.randn(4000, generator=generator, dtype=torch.float64)
    b = -1.5 + pull + 2.0 * torch.randn(4000, generator=generator, dtype=torch.float64)
    parts = [slice(0, 700), slice(700, 2900), slice(2900, 4000)]
    added = [sum(values) for values in zip(*(distill._moments(a[p], b[p]) for p in parts))]
    same = sum(distill._same_side(a[p], b[p], added[1] / added[0], added[2] / added[0]) for p in parts)
    want = distill._correlation(a, b)
    assert distill._correlation_of_moments(*added, same) == pytest.approx(want, rel=1e-9)
    assert 0.1 < want[0] < 0.3 and 0.1 < want[1] < 0.3
    about_zero = sum(distill._same_side(a[p], b[p], 0.0, 0.0) for p in parts)
    assert abs(distill._correlation_of_moments(*added, about_zero)[1] - want[1]) > 0.3
    assert distill._correlation_of_moments(*distill._moments(a[:1], b[:1]), 1.0) == (None, None)
    flat = torch.ones(5, dtype=torch.float64)
    assert distill._correlation_of_moments(*distill._moments(flat, flat), 5.0)[0] is None


def test_a_rank_counts_its_group_offsets_against_the_active_groups_of_its_own_rows(files):
    """The three offset counts of a sharded run, held to the one-process counts on a model whose inactive groups
    (a scale of zero: a structurally zero group) all sit in the OTHER rank's rows. The scales that say which groups
    are active are a buffer, whole on every rank, and a rank must take its own rows of it: this rank is the last
    of two and holds the last rows of every offset latent. In the two-rank runs above every group is active, so a
    rank that read the first rows' mask for its own part went unseen there."""
    precision = "w2m4-h32-v4-fp32"
    model, _ = ck.load(files["teacher"])
    onboard.install(model, precision, seed=0)
    cut = lambda t: t.shape[0] // 2
    generator = torch.Generator().manual_seed(5)
    sites = [m for m in w2.linears(model).values() if m.offset_spec is not None]
    assert sites
    with torch.no_grad():
        for m in sites:
            m.w2_offset.copy_(torch.randint(-8, 8, m.w2_offset.shape, generator=generator) / 4.0)
            dead = torch.rand(m.w2_init_scale[:cut(m.w2_offset)].shape, generator=generator) < 0.5
            m.w2_init_scale[:cut(m.w2_offset)][dead] = 0.0  # half of the first rows' groups, none of the last rows'
    want_in_use, before_whole = w2.offsets_in_use(model), distill.offset_steps(model)

    def first_rows(count):  # what the other rank, holding the first rows, sends to the gather
        out = [0] * 3
        for m in sites:
            n = cut(m.w2_offset)
            value, active = w2._offset_value(m.w2_offset, m.offset_spec)[:n], m.w2_init_scale[:n] > 0
            for i, hit in enumerate(count(m, value, n)):
                out[i] += int((hit & active).sum())
            out[-1] += int(active.sum())
        return out

    in_use = lambda m, value, n: (value != 0, value.abs() % 2 == 1)
    with patched(kmesh, sharded=lambda tensor: True, local=lambda tensor: tensor[cut(tensor):],
                 rows=lambda tensor, mesh: slice(cut(tensor), tensor.shape[0]), rank=lambda mesh: 1,
                 gather=lambda mine, mesh: [tuple(first_rows(in_use)), mine]):
        assert distill.offsets_in_use(model, mesh=object()) == pytest.approx(want_in_use, rel=1e-12)
        assert 0 < want_in_use[1] < want_in_use[0] < 1

        before = distill.offset_steps(model, mesh=object())  # this rank's rows
        with torch.no_grad():
            for m in sites:
                flip = torch.rand(m.w2_offset.shape, generator=generator) < 0.3
                m.w2_offset[flip] = (m.w2_offset[flip] + 0.25).clamp(max=1.75)
        names = dict(zip([n for n, m in w2.linears(model).items() if m.offset_spec is not None], sites))
        steps = lambda m: (w2._offset_value(m.w2_offset, m.offset_spec) * 4).round().to(torch.int16)
        changed = [0, 0]
        for name, m in names.items():
            n = cut(m.w2_offset)
            active = m.w2_init_scale[:n] > 0
            changed[0] += int(((steps(m)[:n] != before_whole[name][:n]) & active).sum())
            changed[1] += int(active.sum())
        with patched(kmesh, gather=lambda mine, mesh: [tuple(changed), mine]):
            got, _ = distill.offsets_changed(model, before, mesh=object())
    want, _ = distill.offsets_changed(model, before_whole)
    assert got == pytest.approx(want, rel=1e-12) and 0 < want < 1


def test_the_offsets_drift_and_adamw_s_push_are_reduced_over_every_rank(files):
    """The four figures a run logs for how its group offsets travel (`_offset_numbers`), held to the one-process
    figures on a model whose inactive groups and whose largest drift both sit in the OTHER rank's rows: this rank is
    the last of two, holds the last rows of every offset latent and of the moments the optimizer keeps for it, and
    the first rank's parts come back from the gather. In the two-rank runs every group is active and nothing says
    which rank holds the largest drift. The optimizer's parameters are not the modules' attributes here, as on a
    mesh while a module is whole between its forward and the end of its backward: the moments are found by the
    parameters `_stage` records by name, and a lookup by the attribute finds none."""
    precision = "w2m4-h32-v4-fp32"
    model, _ = ck.load(files["teacher"])
    onboard.install(model, precision, seed=0)
    cut = lambda t: t.shape[0] // 2
    generator = torch.Generator().manual_seed(7)
    named = {name: m for name, m in w2.linears(model).items() if m.offset_spec is not None}
    sites = list(named.values())
    held = {id(m): nn.Parameter(m.w2_offset.detach().clone()) for m in sites}  # what the optimizer holds
    optimizer = torch.optim.AdamW(list(held.values()), lr=1e-3, weight_decay=0.0)
    optimizer.w2_offsets = {f"{name}.w2_offset": held[id(m)] for name, m in named.items()}
    with torch.no_grad():
        for m in sites:
            n = cut(m.w2_offset)
            dead = torch.rand(m.w2_init_scale[:n].shape, generator=generator) < 0.5
            dead[0, 0] = False
            m.w2_init_scale[:n][dead] = 0.0  # half of the first rows' groups, none of the last rows'
    for _ in range(3):  # moments of different sizes: some groups far under eps, the first rows pushed harder
        for m in sites:
            grad = torch.randn(m.w2_offset.shape, generator=generator) * 1e-4
            grad[torch.rand(m.w2_offset.shape, generator=generator) < 0.2] *= 1e-7
            grad[:cut(m.w2_offset)] *= 3.0
            held[id(m)].grad = grad
        optimizer.step()
    with torch.no_grad():
        for m in sites:
            m.w2_offset.add_(0.02 * torch.randn(m.w2_offset.shape, generator=generator))
            m.w2_offset[0, 0] = 0.25 + 0.12  # the largest drift, in an active group of the first rows
    want = distill.offset_numbers(model, optimizer, 4)
    assert want["offset_drift_largest"] == pytest.approx(0.12, abs=1e-6) and 0 < want["offset_below_eps"] < 1

    first = [0.0, 0.0, 0, 0.0, 0, 0]  # what the other rank, holding the first rows, sends to the gather
    for m in sites:
        n, state = cut(m.w2_offset), optimizer.state[held[id(m)]]
        active = m.w2_init_scale[:n] > 0
        drift = (m.w2_offset.detach()[:n] - w2._offset_value(m.w2_offset[:n], m.offset_spec))[active].double()
        step = float(state["step"])
        root = (state["exp_avg_sq"][:n] / (1 - 0.999 ** step)).sqrt()
        ratio = ((state["exp_avg"][:n] / (1 - 0.9 ** step)).abs() / (root + 1e-8))[active].double()
        first[0] += float(drift.square().sum())
        first[1] = max(first[1], float(drift.abs().max()))
        first[2] += drift.numel()
        first[3] += float(ratio.square().sum())
        first[4] += int((root[active] < 1e-8).sum())
        first[5] += ratio.numel()
    with patched(kmesh, sharded=lambda tensor: True, local=lambda tensor: tensor[cut(tensor):],
                 rows=lambda tensor, mesh: slice(cut(tensor), tensor.shape[0]), rank=lambda mesh: 1,
                 gather=lambda mine, mesh: [tuple(first), mine]):
        got = distill.offset_numbers(model, optimizer, 4, mesh=object())
        assert got == pytest.approx(want, rel=1e-9)
        assert got["offset_drift_largest"] > float(distill.offset_drift_parts(model, mesh=object())[1])


def test_a_sharded_probe_of_the_group_offsets_is_the_one_process_probe(files, tmp_path):
    """`probe-offsets --mesh` on two ranks against `probe_offsets` in one process on the same checkpoint and rows:
    a batch is each rank's `--batch-rows` rows together, each rank passes its share and the shards' gradients are the
    ranks' average, so each set's gradient is the one process's over the same rows; each rank sums what the
    correlations need over its own rows of it, against its own rows of the scales, and the sums are added. The
    checkpoint has one structurally zero group in the LAST rows, the other rank's: it is counted by neither.
    Rank 0 alone writes the result. Ranks started with different settings refuse together. The checkpoint is a
    `w2m4` start with fitted offsets (until 2026-12-05 a study's run made it)."""
    two_bit_start(files["teacher"], tmp_path / "fitted", tables=True, offset_bits=4, offset_start="fit")
    student, manifest = ck.load(tmp_path / "fitted")
    with torch.no_grad():
        next(iter(w2.linears(student).values())).w2_init_scale[-1, 0] = 0.0
    ck.save(student, tmp_path / "student", precision=manifest["precision"], parent=manifest["digest"])
    student, manifest = ck.load(tmp_path / "student")
    rows, (_, teacher) = distill.read_rows(files["rows"]), ck.load(files["teacher"])
    with kt.Stored(files["rows_targets"], rows=rows, teacher_digest=teacher["digest"]) as targets:
        alone = distill.probe_offsets(student, manifest["precision"], rows, targets, k=4, batch_rows=2 * RANKS, seed=0,
                                      lam=0.8, temperature=1.0, device="cpu")

    def command(out, last_seed):
        argv = ["probe-offsets", "--mesh", "--student", str(tmp_path / "student"), "--teacher", str(files["teacher"]),
                "--rows", str(files["rows"]), "--targets", str(files["rows_targets"]), "--k", "4", "--batch-rows", "2",
                "--lam", "0.8", "--out", str(out)]
        # The seed by rank: the last rank's may differ, as a launcher started with a mistake would start it.
        script = ("import os, runpy, sys, torch\n"
                  "from kilearn import params as kp, w2\n"  # the study shape the student is on, as kilearn defined it
                  "kp.CONTRACTS['w2m4-h32-v4-fp32'] = kp.Contract(torch.float32, None, w2=w2.Scheme('w2', "
                  "'signed-fwht32', offset_bits=4), tables=w2.V4)\n"
                  f"sys.argv = ['w2_pilot'] + {argv!r} + ['--seed', '{last_seed}' if os.environ['RANK'] == '{RANKS - 1}' else '0']\n"
                  "runpy.run_module('kilearn.cli.w2_pilot', run_name='__main__')\n")
        return [sys.executable, "-c", script]

    results = testing.ranks(command(tmp_path / "probe.json", 0), RANKS)
    assert [code for code, _, _ in results] == [0] * RANKS, results
    assert results[0][1].strip() and not results[1][1].strip()  # one rank prints the numbers
    sharded = json.loads((tmp_path / "probe.json").read_text(encoding="utf-8"))
    total = sum(m.w2_init_scale.numel() for m in w2.linears(student).values() if m.offset_spec is not None)
    assert sharded["ranks"] == RANKS and sharded["groups"] == alone["groups"] == total - 1
    assert sharded["batch_rows"] == alone["batch_rows"] == 4 and sharded["tokens_per_batch"] == alone["tokens_per_batch"]
    assert sharded["by_kind"].keys() == alone["by_kind"].keys()
    for a, b in [(sharded, alone)] + [(sharded["by_kind"][kind], alone["by_kind"][kind]) for kind in alone["by_kind"]]:
        assert a["groups"] == b["groups"]
        assert a["correlation"] == pytest.approx(b["correlation"], abs=2e-4), (a, b)
        assert a["sign_correlation"] == pytest.approx(b["sign_correlation"], abs=1e-9), (a, b)
    differ = testing.ranks(command(tmp_path / "other.json", 1), RANKS)
    assert all(code != 0 for code, _, _ in differ) and "different probes" in differ[0][2] + differ[1][2]
    assert not (tmp_path / "other.json").exists()


def test_a_trained_sign_whole_on_every_rank_is_counted_once_and_a_sharded_one_by_its_parts(files):
    """`signs_flipped` on a mesh of two ranks, both run here through the same code: a sharded latent is counted by
    its parts, each rank its own rows, and the counts are totalled; a latent that is whole on every rank at this
    moment (the root's, after a forward without a backward) is counted once, not once a rank. Rank 1 counts first
    and its count is what the total adds to rank 0's."""
    model, _ = ck.load(files["teacher"])
    onboard.install(model, "w2-h32-fp32", seed=0)
    names = w2.train_signs(model)
    assert len(names) > 1
    generator = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for name in names:
            latent = model.get_parameter(name)
            latent.copy_(torch.where(torch.rand(latent.shape, generator=generator) < 0.2, -latent.abs(), latent.abs()))
    whole_one = model.get_parameter(names[0])  # this one is whole on every rank; the others are sharded
    assert int((whole_one < 0).sum()) > 0
    cut = lambda t: t.shape[0] // 2

    def count_as(rank, total):
        local = lambda tensor: (tensor if tensor is whole_one
                                else tensor[:cut(tensor)] if rank == 0 else tensor[cut(tensor):])
        with patched(kmesh, sharded=lambda tensor: tensor is not whole_one, local=local, total=total):
            return distill.signs_flipped(model, mesh=object())

    sent = []
    count_as(1, lambda values, mesh, **kw: (sent.append(values[0]), [values[0]])[1])
    assert count_as(0, lambda values, mesh, **kw: [values[0] + sent[0]]) == w2.signs_flipped(model)[0]


def test_a_rank_holds_its_own_rows_and_a_reshard_gives_back_the_whole_copies():
    """Two ranks on gloo, a tiny model sharded over them. `rows` is the rows each rank holds of a parameter:
    consecutive chunks, rank 1's after rank 0's, matching the part it holds. After a forward that no backward
    follows the root's parameters are whole on every rank; `reshard` makes them this rank's part again."""
    script = (
        "import json, torch\n"
        "from kilearn import mesh as kmesh, model as km\n"
        "from kilearn.testing import tiny_config\n"
        "mesh = kmesh.join('cpu')\n"
        "model = km.build(tiny_config(), seed=0)\n"
        "kmesh.shard(model, model.model.layers, mesh)\n"
        "name, p = next((n, p) for n, p in model.named_parameters() if kmesh.sharded(p))\n"
        "got = kmesh.rows(p, mesh)\n"
        "with torch.no_grad():\n"
        "    model(torch.zeros(1, 4, dtype=torch.long))\n"
        "root = [n for n, q in model.named_parameters() if not n.startswith('model.layers.')]\n"
        "whole = [n for n, q in model.named_parameters() if n in root and not kmesh.sharded(q)]\n"
        "kmesh.reshard(model)\n"
        "after = [n for n, q in model.named_parameters() if n in root and not kmesh.sharded(q)]\n"
        "print(json.dumps({'rank': kmesh.rank(mesh), 'n': p.shape[0], 'held': kmesh.local(p).shape[0], 'start': got.start,\n"
        "                  'stop': got.stop, 'root': len(root), 'whole': len(whole), 'after': len(after)}))\n"
        "kmesh.leave()\n")
    results = testing.ranks([sys.executable, "-c", script], RANKS)
    assert [code for code, _, _ in results] == [0] * RANKS, results
    seen = [json.loads(out.strip().splitlines()[-1]) for _, out, _ in results]
    n, chunk = seen[0]["n"], -(-seen[0]["n"] // RANKS)
    assert [(s["start"], s["stop"]) for s in seen] == [(0, chunk), (chunk, n)]
    assert [s["stop"] - s["start"] for s in seen] == [s["held"] for s in seen]
    assert all(s["whole"] > 0 and s["after"] == 0 for s in seen)


_CHUNKED = (
    "import json, os, torch\n"
    "from kilearn import checkpoint as ck, loop, mesh as kmesh, onboard, params as kp, signals as ks, w2\n"
    "mesh = kmesh.join('cpu')\n"
    "precision = 'w2-h32-v4-fp32'\n"
    "rows = torch.randint(0, 256, (4, 17), generator=torch.Generator().manual_seed(6))\n"
    "mask = torch.ones(4, 16, dtype=torch.bool)\n"
    "mask[:, :5] = False\n"
    "mine = kmesh.share(torch.arange(4), mesh)\n"
    "batch = ks.Batch(rows[mine, :-1], rows[mine, 1:], mask[mine], {}, None)\n"
    "seen = {}\n"
    "for head_chunk in (None, 3):\n"
    "    model, _ = ck.load(os.environ['TEACHER'])\n"
    "    w2.install_tables(model, *onboard.tables(model, precision), kp.contract(precision).tables)\n"
    "    w2.install(model, onboard.w2_linears(model, precision), kp.contract(precision).w2, seed=0)\n"
    "    kmesh.shard(model, model.model.layers, mesh)\n"
    "    out = loop.step_loss(model, [batch], [ks.CrossEntropy()], kp.Full(), precision, False, head_chunk=head_chunk)\n"
    "    grads = {n: p.grad.full_tensor() for n, p in model.named_parameters() if p.grad is not None}\n"
    "    seen[str(head_chunk)] = out['loss']['ce']\n"
    "    if kmesh.rank(mesh) == 0:\n"
    "        torch.save(grads, os.environ['OUT'] + f'.{head_chunk}.pt')\n"
    "print(json.dumps({'rank': kmesh.rank(mesh), 'loss': seen}))\n"
    "kmesh.leave()\n")


def test_the_chunked_head_on_a_mesh_is_the_model_s_own_step(files, tmp_path, monkeypatch):
    """Two ranks on gloo, a two-bit model whose vocabulary tables are on the grid too, sharded over them. The chunked
    head runs the backbone apart from the model's forward; through the root's forward method the root's parameters
    (embedding, final norm, output layer) are gathered for it, and kept whole for the output layer's chunks and their
    backward. Each rank's loss and every gathered gradient are the model's own forward's. Called alone, the backbone
    read this rank's shard of the embedding table and the step failed."""
    monkeypatch.setenv("TEACHER", str(files["teacher"]))
    monkeypatch.setenv("OUT", str(tmp_path / "grads"))
    results = testing.ranks([sys.executable, "-c", _CHUNKED], RANKS)
    assert [code for code, _, _ in results] == [0] * RANKS, results
    for seen in (json.loads(out.strip().splitlines()[-1]) for _, out, _ in results):
        assert seen["loss"]["3"] == pytest.approx(seen["loss"]["None"], rel=1e-6), seen
    whole, chunked = torch.load(tmp_path / "grads.None.pt"), torch.load(tmp_path / "grads.3.pt")
    assert whole.keys() == chunked.keys()
    assert any(n.startswith("model.embed_tokens.") for n in whole) and any(n.startswith("lm_head.") for n in whole)
    for name, g in whole.items():
        torch.testing.assert_close(chunked[name], g, rtol=0, atol=1e-4 * float(g.abs().max()) + 1e-12, msg=name)


_ACROSS = (
    "import json, os, torch\n"
    "from kilearn import mesh as kmesh, model as km\n"
    "from kilearn.testing import tiny_config\n"
    "nodes = int(os.environ['NODES'])\n"
    "mesh = kmesh.join('cpu', nodes=nodes)\n"
    "model = km.build(tiny_config(), seed=0)\n"
    "kmesh.shard(model, model.model.layers, mesh)\n"
    "name, p = next((n, p) for n, p in model.named_parameters() if kmesh.sharded(p))\n"
    "got = kmesh.rows(p, mesh)\n"
    "optimizer = torch.optim.SGD(model.parameters(), lr=0.5)\n"
    "rows = torch.randint(0, 256, (8, 17), generator=torch.Generator().manual_seed(4))\n"
    "mine = rows[kmesh.share(torch.arange(8), mesh)]\n"
    "for _ in range(2):\n"
    "    logits = model(mine[:, :-1]).logits\n"
    "    torch.nn.functional.cross_entropy(logits.flatten(0, 1), mine[:, 1:].flatten()).backward()\n"
    "    optimizer.step(); optimizer.zero_grad()\n"
    "state = kmesh.full_state(model, list(model.state_dict()), mesh)\n"
    "if state is not None:\n"
    "    torch.save(state, os.environ['OUT'])\n"
    "print(json.dumps({'rank': kmesh.rank(mesh), 'world': kmesh.world(mesh), 'start': got.start, 'stop': got.stop,\n"
    "                  'held': kmesh.local(p).shape[0], 'n': p.shape[0], 'rows': mine[:, 0].tolist(),\n"
    "                  'total': float(kmesh.total([1.0], mesh)[0]), 'told': kmesh.gather(kmesh.rank(mesh), mesh)}))\n"
    "kmesh.leave()\n")


def test_a_mesh_across_machines_trains_as_one_machine_of_all_its_ranks(tmp_path, monkeypatch):
    """Four ranks on gloo as two machines of two (hybrid: each machine holds the model sharded over its own two ranks)
    against the same four ranks as one machine. Every rank takes its own quarter of a step's rows and the totals and
    gathers are over all four; a parameter is cut in two, a machine's first rank holding the first half. Two SGD
    steps leave the same weights, to float32 rounding (the gradient is averaged in another order). Not Adam: it
    divides each entry's gradient by its own size, so where a gradient is near zero the order's rounding can become
    a step of the whole rate (seen on Linux CI)."""
    seen, states = {}, {}
    for nodes in (1, 2):
        out = tmp_path / f"state-{nodes}.pt"
        monkeypatch.setenv("NODES", str(nodes))
        monkeypatch.setenv("OUT", str(out))
        results = testing.ranks([sys.executable, "-c", _ACROSS], 4)
        assert [code for code, _, _ in results] == [0] * 4, results
        seen[nodes] = [json.loads(o.strip().splitlines()[-1]) for _, o, _ in results]
        states[nodes] = torch.load(out)
    for nodes, ranks in seen.items():
        assert [s["rank"] for s in ranks] == [0, 1, 2, 3] and all(s["world"] == 4 for s in ranks)
        assert all(s["total"] == 4.0 and s["told"] == [0, 1, 2, 3] for s in ranks)
        assert sorted(r for s in ranks for r in s["rows"]) == sorted(r for s in seen[1] for r in s["rows"])
    assert [s["rows"] for s in seen[2]] == [s["rows"] for s in seen[1]]  # rank r takes the same rows either way
    n = seen[2][0]["n"]
    half, quarter = -(-n // 2), -(-n // 4)
    assert [(s["start"], s["stop"]) for s in seen[2]] == [(0, half), (half, n)] * 2
    assert [(s["start"], s["stop"]) for s in seen[1]] == [(min(n, r * quarter), min(n, (r + 1) * quarter)) for r in range(4)]
    assert all(s["stop"] - s["start"] == s["held"] for ranks in seen.values() for s in ranks)
    assert states[1].keys() == states[2].keys()
    start = km.build(tiny_config(), seed=0).state_dict()
    moved = [k for k in states[1] if not torch.equal(states[1][k], start[k])]
    assert moved  # the steps changed the weights
    for key in states[1]:
        assert torch.allclose(states[1][key], states[2][key], rtol=1e-5, atol=1e-6), key


def test_a_mesh_across_machines_is_refused_unless_they_share_the_ranks_equally(monkeypatch):
    for bad in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="whole number of machines"):
            kmesh.join("cpu", nodes=bad)
    script = ("from kilearn import mesh as kmesh\n"
              "try:\n    kmesh.join('cpu', nodes=2)\nexcept ValueError as e:\n    print('refused:', e)\n")
    results = testing.ranks([sys.executable, "-c", script], 3)
    assert all("cannot be shared equally by 2 machines" in out for _, out, _ in results), results
