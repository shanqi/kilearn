"""T0: replicas (`kilearn_run.device.replicated`): a step's passes shared out over replicas, which devices a replicated
backend takes, and data parallel over replicas computing the one-process step. Two CPU replicas over gloo stand in for
two GPUs over NCCL: the arithmetic of a step is the same, only the collective's transport differs. Moved from the
downstream project that wrote them (their names are kept)."""

import pytest
import torch
from kilearn import signals as ks
from kilearn.codec import Codec

from kilearn_run import recipe as rc
from kilearn_run import site
from kilearn_run.data import chat
from kilearn_run.device import backend_for
from kilearn_run.device.replicated import ReplicaError, ReplicatedBackend, shares
from kilearn_run.device.torch_backend import TorchBackend
from kilearn_run.run.runner import Runner
from kilearn_run.testing import VALID, adapter_recipe, admitter, copy_task, isolated_site, variant

pytestmark = pytest.mark.t0


def batch(rows, positions):
    return ks.Batch(input_ids=torch.zeros(rows, positions, dtype=torch.long),
                    labels=torch.zeros(rows, positions, dtype=torch.long),
                    loss_mask=torch.ones(rows, positions, dtype=torch.bool))


def test_shares_give_every_pass_to_one_replica_and_even_out_the_positions():
    batches = [batch(2, 10), batch(2, 40), batch(2, 30), batch(2, 20), batch(2, 5)]
    assert shares(batches, 2) == [[1, 0, 4], [2, 3]]  # 110 and 100 positions: largest first, to the lighter replica
    assert shares(batches[:1], 3) == [[0], [], []]  # fewer passes than replicas: the rest run nothing this step


def test_replicas_are_two_or_more_devices_of_one_kind_and_a_recipe_names_them():
    for devices in (["cpu"], ["cuda:0", "cpu"], ["cuda:0", "cuda:0"], ["mps", "mps"]):
        with pytest.raises(ValueError, match="replica"):
            ReplicatedBackend(devices)
    assert rc.from_dict(variant(backend="torch:cuda:0,1,2,3")).backend == "torch:cuda:0,1,2,3"
    for bad in ("torch:cuda:0,0", "torch:cuda:0,x", "torch:cpu:0,1", "torch:cuda:0,"):
        with pytest.raises(rc.RecipeError, match="backend"):
            rc.from_dict(variant(backend=bad))
    assert rc.from_dict(VALID).backend == "torch:cpu"
    if torch.cuda.is_available():
        backend = backend_for("torch:cuda:0,1")  # naming the devices starts no process
        assert isinstance(backend, ReplicatedBackend) and backend.devices == ("cuda:0", "cuda:1")
        assert backend.name == "torch:cuda:0,1"
    else:
        with pytest.raises(ValueError, match="CUDA is not available"):
            backend_for("torch:cuda:0,1")
    assert ReplicatedBackend(["cpu", "cpu"]).name == "torch:cpu,cpu"


def test_prepare_says_admit_must_pickle_before_it_starts_a_replica():
    """The replicas are sent prepare's arguments: an `admit` that cannot be sent (a closure, a lambda) is refused by
    name, before any replica starts or anything is loaded."""
    backend = ReplicatedBackend(["cpu", "cpu"])
    with pytest.raises(ValueError, match="must pickle: `admit` is a module-level function"):
        backend.prepare(None, admit=lambda model, precision: {})
    assert backend._workers == []


def test_a_step_packed_for_its_replicas_gives_each_of_them_the_same_number_of_passes():
    from kilearn_run.data.stream import pack

    lengths = [40, 38, 33, 30, 28, 26, 25, 22, 20, 19, 18, 17, 15, 14, 12, 12, 11, 10, 9, 9, 8, 8, 7, 6]
    rows = [([i] * n, [False] + [True] * (n - 1)) for i, n in enumerate(lengths)]

    def load(batches, share):
        return sum(batches[i].input_ids.numel() for i in share)

    def heaviest(batches):
        return max(load(batches, share) for share in shares(batches, 4))

    fewest = pack(rows, positions=120, seq_len=64)
    assert sorted(len(share) for share in shares(fewest, 4)) == [1, 1, 1, 2]  # one replica runs two of five
    for positions, each in ((120, 2), (240, 1)):
        even = pack(rows, positions=positions, seq_len=64, passes=4)
        assert [len(share) for share in shares(even, 4)] == [each] * 4
        assert heaviest(even) < heaviest(pack(rows, positions=positions, seq_len=64))
    # even passes are taken only when the heaviest replica gets lighter: three rows over four replicas stay as packed
    few = rows[:3]
    assert heaviest(pack(few, positions=120, seq_len=64, passes=4)) <= heaviest(pack(few, positions=120, seq_len=64))


@pytest.mark.slow
def test_two_replicas_take_the_steps_one_process_takes(tmp_path, word_tokenizer, tiny_base, tiny_records):
    codec = Codec.load(word_tokenizer)
    data = tmp_path / "compiled"
    chat.compile(copy_task(96, "train", 1) + copy_task(12, "test", 2), codec,
                 chat.ChatSpec(seq_len=32, max_drop_rate=0.0), data, source={"kind": "copy-task"})
    recipe = rc.from_dict(variant(base=str(tiny_base), data=str(data), steps=6, controls=["shuffled_labels"],
                                  schedule={"kind": "cosine", "warmup_steps": 2, "min_lr_ratio": 0.1},
                                  batch={"rows": 12, "micro_batches": 3, "seq_len": 32, "positions": None},
                                  eval={"every": 3, "split": "test", "rows": 12},
                                  checkpoint={"every": 3, "keep": 1}))
    one = Runner(recipe, tmp_path / "runs", backend=backend_for("torch:cpu"), name="one",
                 records_dir=tiny_records).run()
    backend = ReplicatedBackend(["cpu", "cpu"])
    try:
        two = Runner(recipe, tmp_path / "runs", backend=backend, name="two", records_dir=tiny_records).run()
        assert len(backend._workers) == 1 and backend._workers[0][2].is_alive()  # the control ran on the same replica
    finally:
        backend.close()
    assert not backend._workers and not torch.distributed.is_initialized()
    assert two.manifest["backend"]["replicas"] == 2 and two.manifest["backend"]["collective"] == "gloo"
    a, b = one.metrics(), two.metrics()
    assert len(a) == len(b) == 6
    for x, y in zip(a, b):  # three passes a step, shared 2 and 1: the same step up to the order of a float32 sum
        assert y["supervised_tokens"] == x["supervised_tokens"] and y["forward_passes"] == x["forward_passes"] == 3
        assert y["loss"]["ce"] == pytest.approx(x["loss"]["ce"], rel=1e-4)
        assert y["weight"]["ce"] == x["weight"]["ce"]
        assert y["grad_norm"] == pytest.approx(x["grad_norm"], rel=1e-3)

    def evals(folder):
        return [e for e in folder.events() if e["kind"] == "eval"]

    for x, y in zip(evals(one), evals(two)):  # evaluation is shared out too and comes back in the rows' order
        assert y["step"] == x["step"] and y["mean"] == pytest.approx(x["mean"], rel=1e-4)
    assert [e["step"] for e in two.events() if e["kind"] == "checkpoint"] == [3, 6]
    assert two.summary["verdict"]["verdict"] == one.summary["verdict"]["verdict"]


@pytest.mark.slow
def test_replicas_train_one_adapter_and_a_replica_that_drifts_stops_the_save(tmp_path, word_tokenizer, tiny_records):
    """A large adapter run's shape on two replicas: a bf16 base, an adapter drawn at random in each process and then
    made replica 0's, activation checkpointing. A replica whose parameters are no longer the others' is found before
    anything is saved."""
    recipe = adapter_recipe(tmp_path, word_tokenizer)
    one = Runner(recipe, tmp_path / "runs", backend=backend_for("torch:cpu"), name="one",
                 records_dir=tiny_records).run()
    backend = ReplicatedBackend(["cpu", "cpu"])
    try:
        two = Runner(recipe, tmp_path / "runs", backend=backend, name="two", records_dir=tiny_records).run()
        for x, y in zip(one.metrics(), two.metrics()):
            assert y["loss"]["ce"] == pytest.approx(x["loss"]["ce"], rel=1e-3)
        assert two.status["state"] == "finished" and len(two.metrics()) == 4

        loaded = backend.load(recipe.base, base_dtype="bf16")
        session = backend.prepare(loaded, params=recipe.params, precision="bf16", optimizer=recipe.optimizer,
                                  admit=site.admit_for("strict", tiny_records))
        assert backend.fingerprints(session)[3] == 0
        # what a replicated start costs is in the run's start event, phase by phase
        assert loaded.seconds["replicas"] > 0 and list(session.seconds) == ["attach", "adopt", "fingerprint"]
        assert loaded.seconds["read"] > 0  # the weights file's one read, taken while the replicas start
        with torch.no_grad():
            next(p for p in loaded.model.parameters() if p.requires_grad).add_(1.0)
        with pytest.raises(ReplicaError, match="no longer hold"):
            backend.save(session, tmp_path / "never", step=0, data_sha256=None, train_state=None, codec=None)
        assert not (tmp_path / "never").exists()
        with pytest.raises(ValueError, match="2 signals"):
            backend.step(session, [], [ks.CrossEntropy(), ks.CrossEntropy()], max_grad_norm=1.0, lr=1e-3)
    finally:
        backend.close()


def _cpu_options(device_type):
    """A project's options on a kind of device: on the CPU, attention without the cuDNN kernel."""
    return {"sdp_backends": ("efficient", "flash", "math")} if device_type == "cpu" else {}


@pytest.mark.slow
def test_replicas_prepare_with_the_device_defaults_of_a_site_registered_after_the_program_started(
        tiny_base, tiny_records):
    """A project that registers its site in its command's `main`, not when its modules are imported: the spawned
    replicas import no such registration, and still start and prepare with the options replica 0 got from the site,
    so every replica's facts record the same options applied. (Before 2026-12-06 replica 1 ran without them.)"""
    with isolated_site():
        site.register(site.Site(name="a-project", device_defaults=_cpu_options))
        backend = ReplicatedBackend(["cpu", "cpu"])
        try:
            recipe = rc.from_dict(variant(base=str(tiny_base)))
            loaded = backend.load(tiny_base, base_dtype="fp32")
            backend.prepare(loaded, params=recipe.params, precision="fp32", optimizer=recipe.optimizer,
                            admit=admitter("strict", tiny_records), run_options={"mps_pool_trim": False})
            _, (theirs,) = backend._everywhere("facts", backend._same(), lambda: None)
            mine = TorchBackend.facts(backend)
        finally:
            backend.close()
    assert "sdp_backends" in mine["run_options_applied"]["applied"]  # control: the site's option did something
    assert theirs["run_options_applied"] == mine["run_options_applied"]
