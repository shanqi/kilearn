"""T0: the run's schedule (`kilearn_run.run.schedule.lr_at`) and its verdict (`kilearn_run.run.convergence`): the train trend,
the paired bootstrap of held-out losses, and health; and the runner (`kilearn_run.run.runner`) end to end on the tiny
model: a run and its shuffled-labels control, adapter checkpoints and the save rehearsed before step 0, a run
concluded from its folder, a verdict recorded again, a positions budget, replicas training a mixed-rank adapter.
Moved from the downstream project that wrote them (their names are kept)."""

import dataclasses
import json
import math
from pathlib import Path

import pytest
import torch
from kilearn.codec import Codec

from kilearn_run import recipe as rc
from kilearn_run import site
from kilearn_run.data import chat
from kilearn_run.device import backend_for
from kilearn_run.run import convergence
from kilearn_run.run.folder import RunFolder
from kilearn_run.run.runner import Runner, judged, rejudge
from kilearn_run.run.schedule import lr_at
from kilearn_run.testing import VALID, adapter_recipe, copy_task, variant

pytestmark = pytest.mark.t0


def test_schedules_warm_up_then_decay_to_the_floor():
    spec = rc.ScheduleSpec(kind="cosine", warmup_steps=4, min_lr_ratio=0.1)
    values = [lr_at(s, spec, lr=1.0, total_steps=20) for s in range(20)]
    assert values[:4] == pytest.approx([0.25, 0.5, 0.75, 1.0])
    assert values[4] == pytest.approx(1.0) and values[-1] == pytest.approx(0.1)
    assert all(a >= b for a, b in zip(values[4:], values[5:]))
    linear = rc.ScheduleSpec(kind="linear", warmup_steps=0, min_lr_ratio=0.0)
    assert lr_at(0, linear, lr=2.0, total_steps=5) == 2.0 and lr_at(4, linear, lr=2.0, total_steps=5) == 0.0
    constant = rc.ScheduleSpec(kind="constant", warmup_steps=0, min_lr_ratio=1.0)
    assert lr_at(17, constant, lr=3e-4, total_steps=100) == 3e-4


def test_the_train_trend_tells_a_falling_curve_from_a_flat_and_a_rising_one():
    falling = [5.0 * math.exp(-0.02 * s) + 0.01 * ((s * 7) % 5) for s in range(100)]
    flat = [5.0 + 0.01 * ((s * 7) % 5) for s in range(100)]
    rising = [3.0 + 0.02 * s + 0.01 * ((s * 7) % 5) for s in range(100)]
    assert convergence.train_trend(falling)["passed"] is True
    assert convergence.train_trend(flat)["passed"] is False and not convergence.train_trend(flat)["diverging"]
    assert convergence.train_trend(rising)["diverging"] is True
    assert convergence.train_trend(falling[:10])["passed"] is None  # too few steps
    # a run that fell and then sits on its plateau has a second-half slope of either sign: that is not a failure
    noise = [0.03 * math.sin(s * 12.9898) for s in range(200)]
    plateau = [2.0 * math.exp(-0.05 * s) + 0.3 + e for s, e in enumerate(noise)]
    trend = convergence.train_trend(plateau)
    assert trend["passed"] is True and abs(trend["second_half_trend_z"]) < convergence.Z_TREND
    rebound = [v + 0.002 * max(0, s - 100) for s, v in enumerate(plateau)]  # fell, then climbs: C1 fails
    trend = convergence.train_trend(rebound)
    assert trend["passed"] is False and trend["second_half_rising"] and not trend["diverging"]
    # a set of two kinds of example: a step's loss follows its composition, and the window means still fell. The
    # decrease is judged against the noise of a window's mean, not of one step
    mixed = [(0.11 - 0.0001 * s) * (1.6 if (s * 7) % 3 == 0 else 0.7) for s in range(500)]
    trend = convergence.train_trend(mixed)
    assert trend["decrease"] < 2 * trend["window_spread"] and trend["decrease"] > 2 * trend["decrease_se"]
    assert trend["passed"] is True
    still = [0.1 * (1.6 if (s * 7) % 3 == 0 else 0.7) for s in range(500)]
    assert convergence.train_trend(still)["passed"] is False


def test_the_paired_bootstrap_resolves_a_real_change_and_not_noise():
    before = [1.0 + 0.1 * ((i * 13) % 7) for i in range(64)]
    after_better = [b - 0.3 for b in before]
    after_same = [b + (0.01 if i % 2 else -0.01) for i, b in enumerate(before)]
    assert convergence.heldout_change([{"step": 0, "losses": before}, {"step": 9, "losses": after_better}])["passed"]
    assert not convergence.heldout_change([{"step": 0, "losses": before}, {"step": 9, "losses": after_same}])["passed"]


def test_only_a_failure_between_the_final_checkpoint_and_a_resumed_conclusion_is_set_apart():
    metric = {"step": 0, "grad_norm": 1.0, "lr": 1e-3}
    final, failure, resumed = {"kind": "checkpoint", "final": True}, {"kind": "failure"}, {"kind": "conclude_resumed"}
    cases = {
        "in training": ([failure, final, resumed], (False, 1, 0)),
        "never resumed": ([final, failure], (False, 1, 0)),
        "resumed": ([final, failure, resumed], (True, 0, 1)),
        "failed again after the resumption": ([final, failure, resumed, failure], (False, 1, 1)),
        "no final checkpoint": ([failure, resumed], (False, 1, 0)),
    }
    for name, (events, want) in cases.items():
        h = convergence.health([metric], events, None)
        assert (h["passed"], h["failures"], h["failures_after_training_resumed"]) == want, name



def test_a_decay_has_its_own_shape_and_reaches_the_floor_exactly_at_the_last_step():
    """Without warmup over five steps the decay's progress is step / 4: a quarter of the way down, cosine holds
    0.5 (1 + cos(π/4)) of the span and linear three quarters (the negative control of each other); the floor comes
    at step 4, the last, and not one step before."""
    cosine = rc.ScheduleSpec(kind="cosine", warmup_steps=0, min_lr_ratio=0.0)
    linear = rc.ScheduleSpec(kind="linear", warmup_steps=0, min_lr_ratio=0.0)
    assert lr_at(1, cosine, lr=1.0, total_steps=5) == pytest.approx(0.5 * (1 + math.cos(math.pi / 4)), abs=1e-12)
    assert lr_at(1, linear, lr=1.0, total_steps=5) == pytest.approx(0.75, abs=1e-12)
    assert lr_at(3, linear, lr=1.0, total_steps=5) == pytest.approx(0.25, abs=1e-12)
    assert lr_at(4, linear, lr=1.0, total_steps=5) == 0.0 and lr_at(4, cosine, lr=1.0, total_steps=5) == 0.0


def test_a_decrease_smaller_than_twice_the_noise_of_the_window_means_is_not_a_trend():
    """Steps alternate ±0.5 around a slow decline: the windows' means differ by 0.045, under twice their standard
    error (about 0.45), so C1 does not pass; the same noise around a decline forty times steeper passes (the
    negative control)."""
    slow = [5.0 - 0.0005 * s + (0.5 if s % 2 else -0.5) for s in range(100)]
    trend = convergence.train_trend(slow)
    assert 0 < trend["decrease"] < 2 * trend["decrease_se"] and trend["passed"] is False
    steep = [5.0 - 0.02 * s + (0.5 if s % 2 else -0.5) for s in range(100)]
    assert convergence.train_trend(steep)["passed"] is True


@pytest.mark.slow
def test_a_tiny_run_converges_and_its_shuffled_labels_control_does_not(tmp_path, word_tokenizer, tiny_base,
                                                                       tiny_records):
    codec = Codec.load(word_tokenizer)
    data = tmp_path / "compiled"
    chat.compile(copy_task(400, "train", 1) + copy_task(32, "test", 2), codec,
                 chat.ChatSpec(seq_len=32, max_drop_rate=0.0), data, source={"kind": "copy-task"})
    recipe = rc.from_dict(variant(base=str(tiny_base), data=str(data), steps=80, optimizer__lr=2e-2,
                                  schedule={"kind": "cosine", "warmup_steps": 8, "min_lr_ratio": 0.1},
                                  batch={"rows": 16, "micro_batches": 2, "seq_len": 32, "positions": None},
                                  eval={"every": 20, "split": "test", "rows": 32},
                                  checkpoint={"every": 40, "keep": 1}))
    folder = Runner(recipe, tmp_path / "runs", backend=backend_for("torch:cpu"), name="tiny",
                    records_dir=tiny_records).run()
    summary = folder.summary
    assert folder.status["state"] == "finished"
    assert summary["verdict"]["verdict"] == "CONVERGING", summary["text"]
    metrics = folder.metrics()
    assert len(metrics) == 80 and metrics[0]["loss"]["ce"] > metrics[-1]["loss"]["ce"]
    assert metrics[0]["lr"] == pytest.approx(2e-2 / 8)
    evals = [e for e in folder.events() if e["kind"] == "eval"]
    assert [e["step"] for e in evals] == [0, 20, 40, 60, 80] and evals[-1]["mean"] < evals[0]["mean"]
    checkpoints = [e for e in folder.events() if e["kind"] == "checkpoint"]
    assert [c["step"] for c in checkpoints] == [40, 80] and checkpoints[-1]["final"]
    control = RunFolder(summary["control_run"])
    assert control.manifest["control"] == "shuffled_labels" and control.manifest["control_of"] == str(folder.path)
    assert summary["verdict"]["control"]["main_exceeds_control"] is True, summary["text"]
    assert folder.manifest["admission"]["admitted"] is True
    assert folder.manifest["recipe_digest"] == recipe.digest


def test_a_held_out_draw_reads_its_rows_across_a_key_and_a_key_the_set_lacks_is_refused_before_the_load(
        tmp_path, word_tokenizer, tiny_base, tiny_records, monkeypatch):
    from kilearn_run.data import compiled
    from kilearn_run.data.stream import Stream

    codec = Codec.load(word_tokenizer)
    data = tmp_path / "compiled"
    held = [dataclasses.replace(c, meta={"part": "early" if i < 24 else "late"})
            for i, c in enumerate(copy_task(32, "test", 2))]
    chat.compile(copy_task(64, "train", 1) + held, codec, chat.ChatSpec(seq_len=32, max_drop_rate=0.0), data,
                 source={"kind": "copy-task"})
    draw = {"by": "part", "seed": 0}
    recipe = rc.from_dict(variant(base=str(tiny_base), data=str(data), steps=4,
                                  schedule={"kind": "cosine", "warmup_steps": 2, "min_lr_ratio": 0.1},
                                  batch={"rows": 8, "micro_batches": 2, "seq_len": 32, "positions": None},
                                  eval={"every": 2, "split": "test", "rows": 8, "draw": draw},
                                  checkpoint={"every": 0, "keep": 1}))
    asked = []
    fixed = Stream.fixed
    monkeypatch.setattr(Stream, "fixed", lambda self, n, **kw: asked.append(kw.get("draw")) or fixed(self, n, **kw))
    runner = Runner(recipe, tmp_path / "runs", backend=backend_for("torch:cpu"), name="drawn",
                    records_dir=tiny_records)
    folder = runner.run()
    record = {"kind": "stratified", "by": "part", "seed": 0, "strata": {"early": 6, "late": 2}}
    evals = [e for e in folder.events() if e["kind"] == "eval"]
    assert [e["step"] for e in evals] == [0, 2, 4] and all(e["draw"] == record and e["items"] == 8 for e in evals)
    drawn = Stream.drawn(data, compiled.read(data), "test", 8, draw)[0]
    assert sorted(runner._eval_order) == drawn and drawn[-1] >= 24 and asked[0] == draw
    # a draw by a key the held-out rows lack is refused before anything loads or is written
    refused = Runner(rc.with_overrides(recipe, {"eval.draw": {"by": "subject", "seed": 0}}), tmp_path / "runs",
                     backend=backend_for("torch:cpu"), name="undrawable", records_dir=tiny_records)
    with pytest.raises(compiled.DatasetError, match="has no 'subject' to be drawn by"):
        refused.check()
    monkeypatch.setattr(refused, "_session", lambda: pytest.fail("the model loaded"))
    with pytest.raises(compiled.DatasetError, match="has no 'subject' to be drawn by"):
        refused.run()
    assert not (tmp_path / "runs" / "undrawable").exists()


def test_an_unknown_backend_and_mlx_are_refused_by_name():
    with pytest.raises(ValueError, match="unknown backend"):
        backend_for("jax")
    with pytest.raises(ValueError, match="conformance"):
        backend_for("mlx")


def test_the_valid_recipe_fixture_is_valid():
    assert rc.from_dict(VALID).steps == 60


def test_an_adapter_run_rehearses_its_save_before_step_0_and_then_checkpoints(tmp_path, word_tokenizer,
                                                                              tiny_records):
    """A large adapter run's shape end to end on the tiny model: a bf16 base, activation checkpointing, a mid-run
    adapter checkpoint. The save path runs once before the first evaluation and leaves nothing behind."""
    recipe = adapter_recipe(tmp_path, word_tokenizer)
    folder = Runner(recipe, tmp_path / "runs", backend=backend_for("torch:cpu"), name="adapter",
                    records_dir=tiny_records).run()
    assert folder.status["state"] == "finished"
    kinds = [e["kind"] for e in folder.events()]
    assert kinds.index("checkpoint_preflight") < kinds.index("eval")
    assert not (folder.path / "checkpoints" / "preflight").exists()
    checkpoints = [e for e in folder.events() if e["kind"] == "checkpoint"]
    assert [(c["step"], c["artifact_kind"]) for c in checkpoints] == [(2, "adapter"), (4, "adapter")]
    assert len(folder.metrics()) == 4
    from kilearn_run.hashing import sha256_file
    from kilearn_run.run.runner import load_train_state

    for c in checkpoints:  # the optimizer's state beside each adapter, hashed in its event (runner.save_train_state)
        sidecar = Path(c["path"]).parent / "train_state.pt"
        assert c["train_state"] == {"file": str(sidecar), **sha256_file(sidecar)}
        state = load_train_state(sidecar.parent)
        assert list(state) == ["optimizer", "data_position", "step", "quarantined", "run", "next_step", "masters",
                               "rng"]
        assert state["step"] == c["step"] and state["run"] == str(folder.path) and state["optimizer"]["state"]
        assert state["data_position"] is not None and state["next_step"] == c["step"]
        assert state["masters"] and {t.dtype for t in state["masters"].values()} == {torch.float32}  # bf16 base
        assert state["rng"]["schema"] == "kiln.rng/1"


def _seeded(seed=0):
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _timeless(metrics):
    return [{k: v for k, v in m.items() if k not in ("seconds", "tokens_per_second", "memory")} for m in metrics]


def _weights(artifact: Path) -> dict:
    from safetensors.torch import load_file

    return {f.name: load_file(str(f)) for f in sorted(artifact.glob("*.safetensors"))}


@pytest.mark.parametrize("params", ["lora on a bf16 base", "full on an fp32 base"])
def test_a_run_that_stopped_resumes_from_its_latest_checkpoint_and_makes_the_steps_it_would_have_made(
        tmp_path, word_tokenizer, tiny_base, tiny_records, monkeypatch, params):
    """Six steps, a checkpoint every two (one kept), and a run that dies at step 5: resumed from step 4's checkpoint
    in its own folder, its metrics, evaluations, final weights, optimizer state, verdict and each step's draw from the
    global generators are the run's that never stopped, to the bit; what the stopped attempt wrote after step 4 is set
    aside, and the resume is on record."""
    from kilearn_run.run.runner import load_train_state

    every = {"every": 2, "keep": 1}
    if params.startswith("lora"):
        recipe = adapter_recipe(tmp_path, word_tokenizer, steps=6, checkpoint=every)
    else:
        codec = Codec.load(word_tokenizer)
        data = tmp_path / "compiled"
        chat.compile(copy_task(64, "train", 1) + copy_task(8, "test", 2), codec,
                     chat.ChatSpec(seq_len=32, max_drop_rate=0.0), data, source={"kind": "copy-task"})
        recipe = rc.from_dict(variant(base=str(tiny_base), data=str(data), steps=6, controls=[], checkpoint=every,
                                      batch={"rows": 4, "micro_batches": 2, "seq_len": 32, "positions": None},
                                      schedule={"kind": "cosine", "warmup_steps": 1, "min_lr_ratio": 0.1},
                                      eval={"every": 2, "split": "test", "rows": 8}))
    def drawing(draws, dies_at=None):
        """A backend whose every step draws from the global generator, as a dropout layer would."""
        backend = backend_for("torch:cpu")
        step = backend.step

        def drawn(*args, **kwargs):
            if len(draws) + 1 == dies_at:
                raise RuntimeError("the device went away")
            draws.append(torch.rand(()).item())
            return step(*args, **kwargs)

        monkeypatch.setattr(backend, "step", drawn)
        return backend

    draws = {"whole": [], "halves": [], "resumed": []}
    _seeded()
    whole = Runner(recipe, tmp_path / "runs", backend=drawing(draws["whole"]), name="whole",
                   records_dir=tiny_records).run()
    _seeded()
    with pytest.raises(RuntimeError, match="went away"):
        Runner(recipe, tmp_path / "runs", backend=drawing(draws["halves"], dies_at=6), name="halves",
               records_dir=tiny_records).run()
    assert draws["halves"] == draws["whole"][:5]
    folder = RunFolder(tmp_path / "runs" / "halves")
    assert folder.status["state"] == "failed" and len(folder.metrics()) == 5
    assert sorted(p.name for p in (folder.path / "checkpoints").iterdir()) == ["step-0000004"]

    with pytest.raises(ValueError, match="control run"):  # refused before anything is loaded or written
        Runner.resume(whole.summary["control_run"] or _control_of(folder, tmp_path), records_dir=tiny_records)
    with pytest.raises(ValueError, match="already concluded"):
        Runner.resume(whole.path, records_dir=tiny_records)
    folder.set_status("running", step=5)  # as a run killed without a word leaves it
    with pytest.raises(ValueError, match="status says it is running"):
        Runner.resume(folder.path, records_dir=tiny_records)
    assert not (folder.path / "resumes").exists() and len(folder.metrics()) == 5

    _seeded(123)  # anything: the resume takes back the generators the checkpoint captured
    done = Runner.resume(folder.path, backend=drawing(draws["resumed"]), records_dir=tiny_records, gone=True)
    assert done.status["state"] == "finished" and draws["resumed"] == draws["whole"][4:]
    assert _timeless(done.metrics()) == _timeless(whole.metrics())
    evals = [[(e["step"], e["losses"]) for e in f.events() if e["kind"] == "eval"] for f in (done, whole)]
    assert evals[0] == evals[1] and [s for s, _ in evals[0]] == [0, 2, 4, 6]
    assert done.summary["verdict"]["verdict"] == whole.summary["verdict"]["verdict"]
    finals = [f.path / "checkpoints" / "final" for f in (done, whole)]
    a, b = (_weights(f / "artifact") for f in finals)
    assert a.keys() == b.keys() and all(torch.equal(a[f][n], b[f][n]) for f in a for n in a[f])
    sa, sb = (load_train_state(f)["optimizer"]["state"] for f in finals)
    assert sa.keys() == sb.keys() and all(torch.equal(sa[i][k], sb[i][k]) for i in sa for k in sa[i])

    kinds = [e["kind"] for e in done.events()]
    assert "failure" not in kinds and kinds.count("resumed") == 1
    assert [e["step"] for e in done.events() if e["kind"] == "checkpoint"] == [2, 4, 6]
    resumed = next(e for e in done.events() if e["kind"] == "resumed")
    assert resumed["step"] == 4 and resumed["resume"] == 1 and resumed["rng"] is True
    assert "went away" in resumed["after"] and resumed["set_aside"] == ["metrics.jsonl: 1 lines",
                                                                         "events.jsonl: 1 lines"]
    aside = done.path / "resumes" / "001"
    assert [json.loads(line)["step"] for line in (aside / "metrics.jsonl").read_text().splitlines()] == [4]
    assert [json.loads(line)["kind"] for line in (aside / "events.jsonl").read_text().splitlines()] == ["failure"]
    with pytest.raises(ValueError, match="already concluded"):
        Runner.resume(done.path, records_dir=tiny_records)


def _control_of(folder, tmp_path):
    """A control run's folder: a manifest that says it is one."""
    control = tmp_path / "runs" / "a-control"
    control.mkdir()
    (control / "manifest.json").write_text(json.dumps({**folder.manifest, "control": "shuffled_labels"}),
                                           encoding="utf-8")
    (control / "status.json").write_text(json.dumps(folder.status), encoding="utf-8")
    return control


def test_a_run_without_a_checkpoint_is_not_resumed(tmp_path, word_tokenizer, tiny_records, monkeypatch):
    recipe = adapter_recipe(tmp_path, word_tokenizer)
    backend = backend_for("torch:cpu")

    def dies(*args, **kwargs):
        raise RuntimeError("the device went away")

    monkeypatch.setattr(backend, "step", dies)
    with pytest.raises(RuntimeError, match="went away"):
        Runner(recipe, tmp_path / "runs", backend=backend, name="early", records_dir=tiny_records).run()
    with pytest.raises(ValueError, match="no checkpoint to resume from: run the recipe again"):
        Runner.resume(tmp_path / "runs" / "early", records_dir=tiny_records)
    assert not (tmp_path / "runs" / "early" / "resumes").exists()


def test_a_save_that_would_fail_stops_an_adapter_run_before_its_first_step(tmp_path, word_tokenizer, tiny_records,
                                                                           monkeypatch):
    from kilearn import model as km

    recipe = adapter_recipe(tmp_path, word_tokenizer)
    backend = backend_for("torch:cpu")
    prepare = backend.prepare

    def prepare_then_drift(loaded, **kwargs):
        session = prepare(loaded, **kwargs)
        loaded.model.config.use_cache = not loaded.model.config.use_cache  # drift no earlier check has seen
        return session

    monkeypatch.setattr(backend, "prepare", prepare_then_drift)
    with pytest.raises(km.StrictLoadError, match="runtime_config_sha256"):
        Runner(recipe, tmp_path / "runs", backend=backend, name="drift", records_dir=tiny_records).run()
    folder = RunFolder(tmp_path / "runs" / "drift")
    assert folder.status["state"] == "failed" and folder.status["step"] == 0
    assert folder.metrics() == [] and not [e for e in folder.events() if e["kind"] == "eval"]
    with pytest.raises(ValueError, match="no final checkpoint"):
        Runner.conclude(folder.path, backend=backend, records_dir=tiny_records)


def test_the_main_runs_model_is_gone_before_its_control_loads_the_base_again(tmp_path, word_tokenizer, tiny_records,
                                                                             monkeypatch):
    """Two copies of a 27B do not fit one H200: the control must hold the only one."""
    import weakref

    recipe = adapter_recipe(tmp_path, word_tokenizer, controls=["shuffled_labels"])
    backend = backend_for("torch:cpu")
    load, release, models, alive_at_load, order = backend.load, backend.release, [], [], []

    def release_and_note():
        order.append("release")
        release()

    def load_and_watch(artifact_dir, **kwargs):
        order.append("load")
        alive_at_load.append(sum(ref() is not None for ref in models))
        loaded = load(artifact_dir, **kwargs)
        models.append(weakref.ref(loaded.model))
        return loaded

    monkeypatch.setattr(backend, "load", load_and_watch)
    monkeypatch.setattr(backend, "release", release_and_note)
    folder = Runner(recipe, tmp_path / "runs", backend=backend, name="pair", records_dir=tiny_records).run()
    assert folder.status["state"] == "finished" and alive_at_load == [0, 0]
    assert order[:3] == ["load", "release", "load"]  # the allocator's cache is emptied between the two
    assert RunFolder(folder.summary["control_run"]).manifest["control"] == "shuffled_labels"


def test_a_run_whose_control_failed_is_concluded_from_its_folder_without_training_again(tmp_path, word_tokenizer,
                                                                                        tiny_records, monkeypatch):
    recipe = adapter_recipe(tmp_path, word_tokenizer, controls=["shuffled_labels"])
    backend = backend_for("torch:cpu")
    load, step, loads = backend.load, backend.step, []

    def load_counted(artifact_dir, **kwargs):
        loads.append(artifact_dir)
        return load(artifact_dir, **kwargs)

    def step_that_fails_in_the_first_control(*args, **kwargs):
        if len(loads) == 2:
            raise RuntimeError("CUDA out of memory, as far as this test knows")
        return step(*args, **kwargs)

    monkeypatch.setattr(backend, "load", load_counted)
    monkeypatch.setattr(backend, "step", step_that_fails_in_the_first_control)
    with pytest.raises(RuntimeError, match="out of memory"):
        Runner(recipe, tmp_path / "runs", backend=backend, name="main", records_dir=tiny_records).run()
    folder = RunFolder(tmp_path / "runs" / "main")
    assert folder.status["state"] == "failed" and folder.summary is None
    assert (folder.path / "checkpoints" / "final" / "artifact").is_dir() and len(folder.metrics()) == 4
    failed_control = RunFolder(tmp_path / "runs" / "main-control-shuffled_labels")
    assert failed_control.status["state"] == "failed"

    done = Runner.conclude(folder.path, backend=backend, records_dir=tiny_records)
    summary = done.summary
    assert done.status["state"] == "finished" and len(done.metrics()) == 4 and len(loads) == 3
    assert summary["control_run"] == str(tmp_path / "runs" / "main-control-shuffled_labels-2")
    assert summary["verdict"]["control"] is not None and summary["final_checkpoint"].endswith("checkpoints/final")
    kinds = [e["kind"] for e in done.events()]
    assert kinds[-5:] == ["failure", "conclude_resumed", "control_start", "control_done", "verdict"]
    assert failed_control.status["state"] == "failed"  # the failed attempt stays as it was
    # the control's crash is on the record and is not a fault of the training the verdict judges
    health = summary["verdict"]["C3_health"]
    assert health["passed"] and health["failures"] == 0 and health["failures_after_training_resumed"] == 1
    assert "1 more after the final checkpoint" in summary["text"]
    with pytest.raises(ValueError, match="already concluded"):
        Runner.conclude(folder.path, backend=backend, records_dir=tiny_records)
    with pytest.raises(ValueError, match="control run"):
        Runner.conclude(summary["control_run"], backend=backend, records_dir=tiny_records)


def test_a_verdict_recorded_again_keeps_the_one_it_replaces(tmp_path, word_tokenizer, tiny_records):
    recipe = adapter_recipe(tmp_path, word_tokenizer, controls=["shuffled_labels"])
    folder = Runner(recipe, tmp_path / "runs", backend=backend_for("torch:cpu"), name="main",
                    records_dir=tiny_records).run()
    first = folder.summary
    with pytest.raises(ValueError, match="says why"):
        rejudge(folder.path, reason=" ")
    again = rejudge(folder.path, reason="the health rule changed").summary
    assert again["verdict"] == first["verdict"] and again["control_run"] == first["control_run"]
    assert [s["written"] for s in again["supersedes"]] == [first["written"]]
    replaced = again["supersedes"][0]
    assert replaced["reason"] == "the health rule changed" and replaced["text"] == first["text"]
    last = folder.events()[-1]
    assert last["kind"] == "verdict" and last["rejudged"] and last["previous"] == first["verdict"]["verdict"]
    twice = rejudge(folder.path, reason="and again").summary
    assert len(twice["supersedes"]) == 2 and twice["supersedes"][1]["written"] == first["written"]
    events, summary = (folder.path / "events.jsonl").read_bytes(), (folder.path / "summary.json").read_bytes()
    folder.path.chmod(0o555)  # its summary cannot be written: nothing of the verdict is, its event neither
    try:
        with pytest.raises(PermissionError):
            rejudge(folder.path, reason="a third time")
    finally:
        folder.path.chmod(0o755)
    assert (folder.path / "events.jsonl").read_bytes() == events
    assert (folder.path / "summary.json").read_bytes() == summary
    with pytest.raises(ValueError, match="control run"):
        rejudge(first["control_run"], reason="x")


def test_pruning_keeps_the_newest_checkpoints_only(tmp_path):
    folder = RunFolder.create(tmp_path / "run", {})
    made = [tmp_path / "run" / "checkpoints" / f"step_{s}" for s in (10, 20, 30)]
    for d in made:
        d.mkdir(parents=True)
    held = list(made)
    Runner._prune(None, held, keep=1, folder=folder)  # its own state is not read
    assert held == made[2:] and [d.exists() for d in made] == [False, False, True]
    assert [e["path"] for e in folder.events() if e["kind"] == "checkpoint_removed"] == [str(d) for d in made[:2]]


def test_a_run_whose_recorded_recipe_no_longer_has_its_digest_is_not_concluded(tmp_path):
    recipe = rc.from_dict(variant())
    folder = RunFolder.create(tmp_path / "run", {"recipe": {**recipe.to_dict(), "steps": 61},
                                                 "recipe_digest": recipe.digest})
    (folder.path / "checkpoints" / "final" / "artifact").mkdir(parents=True)
    folder.event("checkpoint", step=60, final=True)
    with pytest.raises(ValueError, match="no longer has the digest recorded beside it"):
        Runner.conclude(folder.path)
    assert [e["kind"] for e in folder.events()] == ["checkpoint"]  # nothing resumed


def synthetic_run(path, *, control=False, learned=1.0, lr_off=None, non_finite=False, draw=None) -> RunFolder:
    """A finished run's folder written by hand from VALID: a falling train loss at the schedule's rate at every step
    (`lr_off`: that step's rate is off it), and two held-out evaluations of 16 items whose losses fall by `learned`
    (`non_finite`: one of the last is NaN; `draw`: the items drawn so). `control`: a shuffled-labels control's
    folder."""
    import random

    from kilearn_run.run.runner import expected_lrs

    recipe = rc.from_dict(variant())
    folder = RunFolder.create(path, {"recipe": recipe.to_dict(), "recipe_digest": recipe.digest,
                                     "control": "shuffled_labels" if control else None})
    lrs, rng = expected_lrs(recipe), random.Random(0)
    for s in range(recipe.steps):
        folder.metric(step=s, loss={"ce": 3.0 - 2.0 * s / recipe.steps + rng.random() * 0.01}, grad_norm=1.0,
                      lr=lrs[s] * (2.0 if s == lr_off else 1.0), quarantined=[])
    first = [2.0 + rng.random() * 0.01 for _ in range(16)]
    drew = {} if draw is None else {"draw": draw}
    folder.event("eval", step=0, split="test", mean=sum(first) / 16, losses=first, items=16, **drew)
    last = [x - learned for x in first]
    if non_finite:
        last[3] = math.nan
    folder.event("eval", step=recipe.steps, split="test", mean=sum(last) / 16, losses=last, items=16, **drew)
    return folder


def concluded(folder: RunFolder, control: RunFolder) -> dict:
    """`folder`'s summary as the runner writes it, judged against `control`."""
    result = judged(folder, control=control)
    folder.write_summary({"verdict": result, "text": convergence.summarize(result), "final_step": 60,
                          "final_checkpoint": str(folder.path / "checkpoints" / "final"),
                          "control_run": str(control.path), "last_metrics": folder.metrics()[-1]})
    return result


def test_a_control_that_learned_as_much_as_its_run_makes_the_verdict_inconclusive(tmp_path):
    """The shuffled-labels control's rule: a run that learns what label-shuffled training learns has shown nothing,
    however well it trained; a control that learned nothing leaves it CONVERGING."""
    main = synthetic_run(tmp_path / "main")
    alone = convergence.verdict(main)
    assert alone["verdict"] == "CONVERGING" and alone["control"] is None
    same = convergence.verdict(main, control=synthetic_run(tmp_path / "same", control=True))
    assert same["verdict"] == "INCONCLUSIVE" and same["control"]["main_exceeds_control"] is False
    assert any("shuffled-labels control" in r for r in same["reasons"])
    still = convergence.verdict(main, control=synthetic_run(tmp_path / "still", control=True, learned=0.0))
    assert still["verdict"] == "CONVERGING" and still["control"]["main_exceeds_control"] is True


def test_a_control_is_paired_with_its_run_item_by_item_only_when_they_drew_their_held_out_rows_alike(tmp_path):
    drawn = {"kind": "stratified", "by": "part", "seed": 0, "strata": {"early": 12, "late": 4}}
    main = synthetic_run(tmp_path / "main", draw=drawn)
    alike = convergence.verdict(main, control=synthetic_run(tmp_path / "alike", control=True, learned=0.0, draw=drawn))
    assert alike["control"]["excess"]["test"]["passed"] is True
    unpaired = {"passed": None, "reason": "the control drew its held-out rows otherwise than the main run"}
    for name, draw in (("seeded", {**drawn, "seed": 1}), ("first", None)):
        other = convergence.verdict(main, control=synthetic_run(tmp_path / name, control=True, learned=0.0, draw=draw))
        assert other["control"]["excess"]["test"] == unpaired, name


def test_a_learning_rate_off_the_schedule_fails_health(tmp_path):
    """C3: a step whose logged rate is not the recipe's schedule's makes the run DIVERGING, and only when the
    schedule is given (`judged` gives the run's own)."""
    folder = synthetic_run(tmp_path / "off", lr_off=7)
    result = judged(folder)
    assert result["verdict"] == "DIVERGING" and result["C3_health"]["lr_mismatch_steps"] == [7]
    assert not result["C3_health"]["passed"]
    assert convergence.verdict(folder)["C3_health"]["lr_mismatch_steps"] == []
    assert judged(synthetic_run(tmp_path / "on"))["C3_health"]["lr_mismatch_steps"] == []


def test_a_held_out_loss_that_is_not_finite_makes_the_run_diverging(tmp_path):
    """Recorded as null in the evaluation's event (RunFolder), it fails C2 and the verdict is DIVERGING, with a
    control beside it too; the summary names why."""
    folder = synthetic_run(tmp_path / "nan", non_finite=True)
    assert folder.events()[-1]["losses"][3] is None and folder.events()[-1]["mean"] is None
    for control in (None, synthetic_run(tmp_path / "control", control=True, learned=0.0)):
        result = convergence.verdict(folder, control=control)
        assert result["verdict"] == "DIVERGING" and result["C2_heldout"]["test"]["passed"] is False
        assert "C2 test: a held-out loss is not finite." in convergence.summarize(result)
    assert result["control"]["excess"]["test"] == {"passed": None, "reason": "a held-out loss is not finite"}


def test_the_verdict_command_judges_a_run_as_the_run_did_and_exits_as_train(tmp_path, capsys):
    """`kilearn-run verdict RUN` judges against the control the run records and with its schedule's LR check, so it
    prints the verdict the run recorded, with train's exit status (2 unless CONVERGING); `--control` replaces the
    recorded control, with `--record` too, and the recorded summary then names it."""
    from kilearn_run import cli

    main = synthetic_run(tmp_path / "main")
    learned = synthetic_run(tmp_path / "main-control", control=True)
    assert concluded(main, learned)["verdict"] == "INCONCLUSIVE"
    capsys.readouterr()
    assert cli.main(["verdict", str(main.path), "--json"]) == 2
    out = capsys.readouterr().out
    assert out.startswith("INCONCLUSIVE") and json.loads(out[out.index("{"):]) == main.summary["verdict"]
    still = synthetic_run(tmp_path / "still", control=True, learned=0.0)
    assert cli.main(["verdict", str(main.path), "--control", str(still.path)]) == 0
    assert capsys.readouterr().out.startswith("CONVERGING")
    assert cli.main(["verdict", str(main.path), "--record", "judged against a quiet control",
                     "--control", str(still.path)]) == 0
    assert main.summary["verdict"]["verdict"] == "CONVERGING" and main.summary["control_run"] == str(still.path)
    assert cli.main(["verdict", str(main.path)]) == 0  # the recorded control is now the one it was judged against
    off = synthetic_run(tmp_path / "off", lr_off=3)
    concluded(off, still)
    assert cli.main(["verdict", str(off.path)]) == 2 and capsys.readouterr().out.count("DIVERGING") >= 1


def test_a_positions_budget_changes_the_forward_passes_of_a_step_and_not_its_loss(tmp_path, word_tokenizer, tiny_base,
                                                                                  tiny_records):
    codec = Codec.load(word_tokenizer)
    data = tmp_path / "compiled"
    chat.compile(copy_task(64, "train", 1) + copy_task(8, "test", 2), codec,
                 chat.ChatSpec(seq_len=32, max_drop_rate=0.0), data, source={"kind": "copy-task"})

    def run(name, positions):
        recipe = rc.from_dict(variant(base=str(tiny_base), data=str(data), steps=3, controls=[],
                                      schedule={"kind": "constant", "warmup_steps": 0, "min_lr_ratio": 1.0},
                                      batch={"rows": 8, "micro_batches": 4, "seq_len": 32, "positions": positions},
                                      eval={"every": 0, "split": "test", "rows": 8},
                                      checkpoint={"every": 0, "keep": 1}))
        return Runner(recipe, tmp_path / "runs", backend=backend_for("torch:cpu"), name=name,
                      records_dir=tiny_records).run()

    drawn, packed = run("drawn", None), run("packed", 8 * 32)
    a, b = drawn.metrics(), packed.metrics()
    assert [m["forward_passes"] for m in a] == [4, 4, 4] and [m["forward_passes"] for m in b] == [1, 1, 1]
    for x, y in zip(a, b):
        assert x["supervised_tokens"] == y["supervised_tokens"] and x["data_position"] == y["data_position"]
        assert y["loss"]["ce"] == pytest.approx(x["loss"]["ce"], rel=1e-4)
        assert y["grad_norm"] == pytest.approx(x["grad_norm"], rel=1e-3)
    assert packed.manifest["plan"]["positions"] == 8 * 32
    # the evaluation is packed to the budget too (longest rows first) and reports its losses in the items' order

    def first_eval(folder):
        return next(e for e in folder.events() if e["kind"] == "eval")["losses"]

    tight = run("tight", 2 * 32)
    assert len(set(first_eval(drawn))) > 1 and first_eval(tight) == pytest.approx(first_eval(drawn), rel=1e-4)
    # a folder recorded before the field existed is still read: its recipe is a record, not a recipe file
    manifest = drawn.manifest
    del manifest["recipe"]["batch"]["positions"]
    (drawn.path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert rejudge(drawn.path, reason="read again").summary["verdict"]["verdict"] == drawn.summary["verdict"]["verdict"]


MIXED_RANKS = [{"targets": ["in_proj_qkv"], "layers": ["0-1"], "rank": 2, "alpha": 4.0},
               {"match": "layers.3.self_attn.q_proj", "rank": 8, "alpha": 8.0}]


def mixed_rank_recipe(tmp_path, word_tokenizer):
    from kilearn import adapters as ka

    if not hasattr(ka, "Override"):
        pytest.skip("this kilearn's adapters hold one rank")
    return adapter_recipe(tmp_path, word_tokenizer, params={
        "kind": "lora", "targets": ["q_proj", "v_proj", "in_proj_qkv"], "rank": 4, "alpha": 8.0,
        "ranks": MIXED_RANKS})


def ranks_held(model):
    from kilearn import adapters as ka

    return {n.removeprefix("model."): (m.rank, m.alpha) for n, m in ka.adapted_modules(model).items()}


MIXED_HELD = {"layers.0.linear_attn.in_proj_qkv": (2, 4.0), "layers.1.linear_attn.in_proj_qkv": (2, 4.0),
              "layers.2.linear_attn.in_proj_qkv": (4, 8.0), "layers.3.self_attn.q_proj": (8, 8.0),
              "layers.3.self_attn.v_proj": (4, 8.0)}


@pytest.mark.slow
def test_replicas_train_one_mixed_rank_adapter(tmp_path, word_tokenizer, tiny_records):
    from kilearn_run.device.replicated import ReplicatedBackend

    recipe = mixed_rank_recipe(tmp_path, word_tokenizer)
    one = Runner(recipe, tmp_path / "runs", backend=backend_for("torch:cpu"), name="one",
                 records_dir=tiny_records).run()
    backend = ReplicatedBackend(["cpu", "cpu"])
    try:
        two = Runner(recipe, tmp_path / "runs", backend=backend, name="two", records_dir=tiny_records).run()
        assert two.status["state"] == "finished" and len(two.metrics()) == 4
        for x, y in zip(one.metrics(), two.metrics()):
            assert y["loss"]["ce"] == pytest.approx(x["loss"]["ce"], rel=1e-3)
        loaded = backend.load(recipe.base, base_dtype="bf16")
        session = backend.prepare(loaded, params=recipe.params, precision="bf16", optimizer=recipe.optimizer,
                                  admit=site.admit_for("strict", tiny_records))
        assert backend.fingerprints(session)[3] == 0 and ranks_held(loaded.model) == MIXED_HELD
    finally:
        backend.close()
    from kilearn import manifest as mf

    from kilearn_run.testing import recorded_ranks

    info = mf.read(two.path / "checkpoints" / "final" / "artifact")["adapter"]
    assert recorded_ranks(info, MIXED_HELD) == MIXED_HELD
    assert info["overrides"] == mf.read(one.path / "checkpoints" / "final" / "artifact")["adapter"]["overrides"]
