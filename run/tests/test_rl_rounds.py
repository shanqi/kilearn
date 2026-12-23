"""T0: RL rounds over a rounds folder (`kilearn_run.rl.rounds`): its parts with fakes, then a whole run on CPU (the tiny
model served by a vLLM stand-in, the toy words environment, kilearn's trainer) that must learn."""

from __future__ import annotations

import inspect
import json
import os
import random
import socket
import subprocess
import sys
import threading
import time
import types
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pytest

from kilearn_run.envs import Episode, Grade
from kilearn_run.rl import rounds as rd
from kilearn_run.rl.curriculum import Curriculum
from kilearn_run.rl.groups import GroupSampler
from kilearn_run.serve import Call
from kilearn_run.stages.rows import RoundRows, Row

pytestmark = pytest.mark.t0


def row(i, routing=False):
    return Row(ids=[1, 2, 3 + i], sampled=[False, False, True], sampler_logprobs=[-0.25], group=f"g{i}", reward=1.0,
               episode=i, advantage=0.5 - i, routing=np.arange(4, dtype=np.int16).reshape(2, 1, 2) if routing else None,
               calls=[0], finishes=["stop"])


def test_rows_round_trip_with_and_without_routing(tmp_path):
    rd.write_rows(tmp_path / "a", [row(0), row(1)])
    back = rd.read_rows(tmp_path / "a")
    assert [(r.ids, r.advantage, r.routing) for r in back] == [([1, 2, 3], 0.5, None), ([1, 2, 4], -0.5, None)]
    assert not (tmp_path / "a" / "routing.npz").exists()
    rd.write_rows(tmp_path / "b", [row(0, True), row(1, True)])
    back = rd.read_rows(tmp_path / "b")
    assert back[1].routing.tolist() == [[[0, 1]], [[2, 3]]] and back[1].finishes == ["stop"]


def test_parts_are_written_whole_and_a_rolled_round_reads_them_in_order(tmp_path):
    d = tmp_path / "000"
    rd.write_part(d, 0, [row(0, True)])
    rd.write_part(d, 1, [row(1), row(2)])
    (d / "rollout.json").write_text(json.dumps({"parts": 2}), encoding="utf-8")
    assert [r.group for r in rd.read_rows(d)] == ["g0", "g1", "g2"]
    assert rd.read_part(d, 0)[0].routing.tolist() == [[[0, 1]], [[2, 3]]] and rd.read_part(d, 1)[0].routing is None
    assert sorted(p.name for p in (d / "parts").iterdir()) == ["000.jsonl", "000.npz", "001.jsonl"]  # nothing half


def landing(folder, r, parts, *, gap=0.2, end="ROLLED"):
    """A sampling side writing round r's parts `gap` seconds apart, then its record and `end` (ROLLED or REFUSED)."""
    def write():
        d = folder.round(r)
        for i, rows in enumerate(parts):
            time.sleep(gap)
            rd.write_part(d, i, rows)
        time.sleep(gap)
        rd._write_json(d / "rollout.json", {"policy": f"pol-s{r:04d}", "parts": len(parts), "row_counts": {}})
        (d / end).touch()

    thread = threading.Thread(target=write, daemon=True)
    thread.start()
    return thread


@pytest.mark.parametrize("overlap", [True, False])
def test_a_rounds_parts_come_as_they_land_or_once_it_is_rolled(tmp_path, overlap):
    folder = rd.Folder(tmp_path, poll=0.005, timeout=5)
    sampling = landing(folder, 0, [[row(0)], [row(1), row(2)], [row(3)]])
    parts = rd.RoundParts(folder, 0, overlap=overlap)
    got = [([r.group for r in rows], (folder.round(0) / "ROLLED").exists()) for rows in parts]
    sampling.join()
    assert [groups for groups, _ in got] == [["g0"], ["g1", "g2"], ["g3"]]
    assert [rolled for _, rolled in got] == [not overlap] * 3  # with the overlap, each before the round is rolled
    assert parts.rollout["parts"] == parts.parts == 3 and parts.rolled_at is not None and parts.waited > 0.5


def test_a_rounds_parts_end_without_a_record_when_it_is_refused_or_the_run_stops(tmp_path):
    folder = rd.Folder(tmp_path, poll=0.005, timeout=5)
    landing(folder, 0, [[row(0)]], gap=0.0, end="REFUSED").join()
    parts = rd.RoundParts(folder, 0)
    assert [len(rows) for rows in parts] == [1] and parts.rollout is None  # what had landed came, and no record
    parts = rd.RoundParts(folder, 0, overlap=False)
    assert list(parts) == [] and parts.rollout is None
    rd.write_part(folder.round(1), 0, [row(0)])
    folder.stop()
    parts = rd.RoundParts(folder, 1)
    assert [len(rows) for rows in parts] == [1] and parts.rollout is None


def test_a_round_in_one_piece_comes_as_one_part(tmp_path):
    folder = rd.Folder(tmp_path, poll=0.005, timeout=5)
    rolled(folder, 0, [row(0), row(1)])
    for overlap in (True, False):
        parts = rd.RoundParts(folder, 0, overlap=overlap)
        assert [[r.group for r in rows] for rows in parts] == [["g0", "g1"]] and parts.rollout["policy"] == "pol-s0000"


def test_a_round_that_stalls_times_out_and_more_parts_than_its_record_are_refused(tmp_path):
    folder = rd.Folder(tmp_path, poll=0.005, timeout=0.1)
    rd.write_part(folder.round(0), 0, [row(0)])
    parts = iter(rd.RoundParts(folder, 0))
    assert len(next(parts)) == 1
    with pytest.raises(TimeoutError, match="nothing new after part 1"):
        next(parts)
    rd._write_json(folder.round(0) / "rollout.json", {"parts": 0})
    (folder.round(0) / "ROLLED").touch()
    with pytest.raises(RuntimeError, match="1 parts read, and its record says 0"):
        list(rd.RoundParts(folder, 0))


def test_the_training_side_adds_each_part_as_it_lands_and_drops_a_round_refused_midway(tmp_path):
    folder = rd.Folder(tmp_path, poll=0.005, timeout=5)
    sampling = landing(folder, 0, [[row(0)], [row(1)]], gap=0.1)
    tr = FakeTrainer()
    out = rd.train_rounds(folder, tr, rounds=1, lr=0.1, log=lambda _: None)
    sampling.join()
    assert tr.parts == [[["g0"], ["g1"]]] and tr.steps[0][0] == 2
    rec = json.loads((folder.round(0) / "step.json").read_text(encoding="utf-8"))
    assert rec["rows"] == 2 and rec["waited"] > 0.1 and rec["after_rolled"] >= 0 and out[0]["round"] == 0
    refused = rd.Folder(tmp_path / "refused", poll=0.005, timeout=5)
    landing(refused, 0, [[row(0)]], gap=0.0, end="REFUSED").join()
    tr = FakeTrainer()
    assert rd.train_rounds(refused, tr, rounds=2, lr=0.1, log=lambda _: None) == []
    assert tr.discarded == 1 and tr.steps == [] and tr.parts == []  # its part was added, then dropped
    assert not (refused.round(0) / "step.json").exists() and not (refused.round(0) / "TRAINED").exists()


def tensors_file(path: Path, content: bytes, step: int = 0) -> None:
    from safetensors.numpy import save_file

    save_file({"w": np.frombuffer(content, dtype=np.uint8).copy()}, str(path), metadata={"step": str(step)})


def test_tensor_digest_reads_the_tensors_only(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for d, step in ((a, 1), (b, 2)):
        d.mkdir()
        tensors_file(d / "adapter.safetensors", b"same weights", step)  # the header's notes differ
        (d / "manifest.json").write_text(json.dumps({"step": step}), encoding="utf-8")
    assert rd.tensor_digest(a) == rd.tensor_digest(b)
    tensors_file(b / "adapter.safetensors", b"other weights")
    assert rd.tensor_digest(a) != rd.tensor_digest(b)
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError):
        rd.tensor_digest(tmp_path / "empty")


def test_schedule_checkpoints_and_soup_picks():
    assert rd.cosine_lr(0, 10, 1.0, warmup=2) == 0.5 and rd.cosine_lr(1, 10, 1.0, warmup=2) == 1.0
    assert rd.cosine_lr(10, 10, 1.0, warmup=2, floor=0.2) == pytest.approx(0.2)
    assert rd.cosine_lr(50, 10, 1.0, floor=0.2) == pytest.approx(0.2) and rd.cosine_lr(3, 0, 0.7) == 0.7
    with pytest.raises(ValueError):
        rd.cosine_lr(0, 10, 1.0, floor=2)
    assert rd.checkpoint_rounds([True] * 7, 3) == [2, 5, 6]
    assert rd.checkpoint_rounds([True, False, True, True, False], 2) == [2]  # the last round made no update
    assert rd.soup_picks([5, 10, 15, 20]) == (20, 15, 10)
    with pytest.raises(ValueError):
        rd.soup_picks([1, 2])
    with pytest.raises(ValueError):
        rd.checkpoint_rounds([], 0)


def test_folder_waits_stops_and_times_out(tmp_path):
    f = rd.Folder(tmp_path, poll=0.01, timeout=0.05)
    with pytest.raises(TimeoutError):
        f.wait(tmp_path / "never")
    (tmp_path / "x").touch()
    assert f.wait(tmp_path / "never", tmp_path / "x") == tmp_path / "x"
    f.stop()
    assert f.stopped and f.wait(tmp_path / "never") is None and f.failed is None
    g = rd.Folder(tmp_path / "g", poll=0.01, timeout=60)
    try:
        raise OSError("disk full")
    except OSError as exc:
        g.fail("sampling", exc)
    g.fail("training", RuntimeError("later"))  # the first FAILED stays
    assert g.stopped and g.wait(tmp_path / "never") is None and g.failed.startswith("sampling: OSError: disk full")
    (g.root / "STOP").unlink()
    assert g.stopped  # FAILED alone stops a run too


class FakeServer:
    base_url = "http://unused/v1"

    def __init__(self):
        self.swaps = []

    def swap(self, name, path, *, previous=None, reset_cache=True):
        self.swaps.append((name, previous, reset_cache))
        return [name]


def adapter(d: Path, content: bytes) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    tensors_file(d / "adapter.safetensors", content)
    return d


def test_serving_names_steps_keeps_unchanged_tensors_and_prunes_old_copies(tmp_path):
    server = FakeServer()
    ro = rd.Rollouts(rd.Folder(tmp_path / "r"), sampler=None, server=server, name="pol", served_dir=tmp_path / "s",
                     reset_cache=True, keep=2)
    first = ro.serve(adapter(tmp_path / "a0", b"w0"), 0)
    assert first["name"] == "pol-s0000" and server.swaps == [("pol-s0000", "pol", True)]
    same = ro.serve(adapter(tmp_path / "a1", b"w0"), 1)
    assert same["name"] == "pol-s0000" and same["unchanged_from"].endswith("a1") and len(server.swaps) == 1
    assert not (tmp_path / "s" / "step_0001").exists()
    ro.serve(adapter(tmp_path / "a2", b"w2"), 2)
    ro.serve(adapter(tmp_path / "a3", b"w3"), 3)
    assert server.swaps[-1] == ("pol-s0003", "pol-s0002", True)
    assert sorted(p.name for p in (tmp_path / "s").iterdir()) == ["step_0002", "step_0003"]
    assert ro.policy().version == f"pol-s0003@{ro.served['digest'][:12]}"


def scripted_env(calls_for):
    env = types.ModuleType("scripted")
    env.NAME, env.tasks, env.task_key, env.task_family = "scripted", (lambda s: []), (lambda t: t.id), (lambda t: "f")
    env.run = lambda task, policy, *, attempt, seed, work_dir: Episode(
        task=task.id, attempt=attempt, seed=seed, calls=calls_for(policy, attempt), record={"p": attempt % 2 == 0})
    env.grade = lambda task, ep: Grade(passed=ep.record["p"], reward=float(ep.record["p"]))
    return env


class Task:
    def __init__(self, i):
        self.id, self.family, self.behavior, self.difficulty = f"t{i}", "f", "b", "easy"


def test_a_corrupt_round_is_refused_before_any_row_is_written(tmp_path):
    def calls(policy, attempt):  # one completion token too many for its log-probabilities
        return [Call(prompt_ids=[1], completion_ids=[2, 3] if attempt == 1 else [2], logprobs=[-0.1],
                     model=policy.model, version=policy.version)]

    folder = rd.Folder(tmp_path / "r", poll=0.01, timeout=5)
    sampler = GroupSampler(scripted_env(calls), Curriculum([Task(0), Task(1)]), group_size=2, groups=2)
    ro = rd.Rollouts(folder, sampler, FakeServer(), name="pol", served_dir=tmp_path / "s", log=lambda _: None)
    adapter(folder.init / "adapter", b"w0")
    (folder.init / "TRAINED").touch()
    out = ro.run(3)
    d = folder.round(0)
    assert len(out) == 1 and out[0]["corrupt"] == ["t0#1: {'mismatch': 1}"]
    assert (d / "REFUSED").exists() and folder.stopped and not (d / "ROLLED").exists()
    assert not (d / "rows.jsonl").exists() and not (d / "parts").exists()
    assert json.loads((folder.root / "done.json").read_text(encoding="utf-8"))["ended"] == "round 0 corrupt"


class FakeTrainer:
    def __init__(self, refuse_at=None):
        self.steps, self.saved, self.souped, self.refuse_at = [], [], None, refuse_at
        self.parts, self.discarded, self.begun = [], 0, []

    def begin(self, *, drop_zero=True, **given):
        self.begun.append(given)  # what train_rounds passed beyond drop_zero
        return FakeUpdate(self, drop_zero)

    def save(self, d):
        adapter(Path(d), f"w{len(self.steps)}".encode())

    def gap(self, rr):
        return {"rows": len(rr.rows)}

    def step(self, rr, *, lr, drop_zero=True):
        if self.refuse_at == len(self.steps):
            raise Refused("too far")
        self.steps.append((len(rr.rows), round(lr, 6), [r.advantage for r in rr.rows], drop_zero))
        return {"loss": 0.1} if rr.rows else {"skipped": "no row with signal"}

    def soup(self, sources, weights, out, *, form="exact"):
        self.souped = ([Path(s).parent.name for s in sources], list(weights), form)
        adapter(Path(out), b"soup")
        return {"digest": "d", "adapter": {"rank": 12}}


class FakeUpdate:
    """RoundUpdate's protocol over FakeTrainer.step: the parts in order, stepped on together at finish."""

    def __init__(self, trainer, drop_zero):
        self.trainer, self.drop_zero, self.got, self.held, self.rows = trainer, drop_zero, [], [], 0

    def add(self, rows):
        self.got.append([r.group for r in rows])
        self.held.extend(rows)
        self.rows += len(rows)

    def finish(self, *, lr, counts=None):
        self.trainer.parts.append(self.got)
        return self.trainer.step(RoundRows(rows=self.held, counts=dict(counts or {})), lr=lr, drop_zero=self.drop_zero)

    def discard(self):
        self.trainer.discarded += 1


class Refused(RuntimeError):
    failures = ["too far"]


def rolled(folder, r, rows):
    d = folder.round(r)
    rd.write_rows(d, rows)
    rollout = {"policy": f"pol-s{r:04d}", "row_counts": {"calls": len(rows)}}
    (d / "rollout.json").write_text(json.dumps(rollout), encoding="utf-8")
    (d / "ROLLED").touch()


def test_the_training_side_steps_each_round_on_a_schedule_and_soups(tmp_path):
    folder = rd.Folder(tmp_path, poll=0.01, timeout=5)
    for r in range(6):
        rolled(folder, r, [] if r == 2 else [row(0), row(1)])
    tr = FakeTrainer()
    out = rd.train_rounds(folder, tr, rounds=6, lr=1.0, schedule={"warmup": 1, "floor": 0.0}, soup_every=1,
                          soup_form="factors", log=lambda _: None)
    assert [rec["updates"] for rec in out] == [1, 2, 2, 3, 4, 5]
    assert tr.begun == [{}] * 6 and not any("again" in rec for rec in out)  # one update a round, begun as it always was
    assert [s[1] for s in tr.steps][:2] == [1.0, round(rd.cosine_lr(1, 6, 1.0, warmup=1), 6)]
    assert tr.steps[2][1] == tr.steps[3][1]  # a round that made no update does not advance the schedule
    assert "gap" in out[0] and "gap" not in out[1]
    assert all((folder.round(r) / "TRAINED").exists() for r in range(6)) and (folder.init / "TRAINED").exists()
    assert tr.souped == (["005", "004", "001"], [0.5, 0.35, 0.15], "factors")  # of the checkpoints 0, 1, 3, 4, 5
    soup = json.loads((folder.root / "soup" / "soup.json").read_text(encoding="utf-8"))
    assert soup["steps"] == [5, 4, 2] and soup["form"] == "factors"


def test_a_round_makes_its_later_updates_on_its_parts_again_at_its_rate_without_the_gate(tmp_path):
    """updates=3: a round with rows to learn from makes three updates on them, its parts again in the order they came,
    all at the round's one rate; the first begun as before, the other two ungated. A round with nothing to learn from
    makes no more. The schedule counts rounds that moved, not updates."""
    folder = rd.Folder(tmp_path, poll=0.01, timeout=5)
    d = folder.round(0)
    for i in range(2):
        rd.write_part(d, i, [row(i)])
    (d / "rollout.json").write_text(json.dumps({"policy": "pol-s0000", "parts": 2, "row_counts": {}}), encoding="utf-8")
    (d / "ROLLED").touch()
    rolled(folder, 1, [])
    rolled(folder, 2, [row(0), row(1)])
    tr = FakeTrainer()
    out = rd.train_rounds(folder, tr, rounds=3, lr=1.0, schedule={"warmup": 0, "floor": 0.0}, updates=3,
                          log=lambda _: None)
    again = {"gated": False}
    assert tr.begun == [{}, again, again, {}, {}, again, again]
    assert tr.parts == [[["g0"], ["g1"]]] * 3 + [[[]]] + [[["g0", "g1"]]] * 3
    rate = round(rd.cosine_lr(1, 3, 1.0), 6)
    assert [s[:2] for s in tr.steps] == [(2, 1.0)] * 3 + [(0, rate)] + [(2, rate)] * 3
    assert [rec["updates"] for rec in out] == [1, 1, 2] and [len(rec.get("again", [])) for rec in out] == [2, 0, 2]
    rec = json.loads((folder.round(2) / "step.json").read_text(encoding="utf-8"))
    assert rec["loss"] == 0.1 and rec["again"] == [{"loss": 0.1}] * 2 and rec["rows"] == 2


class Keeping(FakeTrainer):
    """A FakeTrainer that keeps an optimizer state: the steps it had made when the state was saved."""

    def save_state(self, path, *, run):
        from kilearn_run.hashing import sha256_file

        Path(path).write_text(json.dumps({"steps": len(self.steps), "run": str(run)}), encoding="utf-8")
        return {"file": str(path), **sha256_file(path)}


@pytest.mark.parametrize("keep", [False, True])
def test_the_optimizer_state_is_saved_after_a_rounds_last_update_and_the_latest_only_is_kept(tmp_path, keep):
    """updates=3: one state a round, saved once the round's last update is made (3 steps a round that learns, 1 for
    the round with no rows); its hash in step.json (init's in load.json) as written. By default the one before is
    removed once the next is recorded, so the latest only stays; with keep_train_states, all of them."""
    from kilearn_run.hashing import sha256_file

    folder = rd.Folder(tmp_path, poll=0.01, timeout=5)
    for r in range(3):
        rolled(folder, r, [] if r == 1 else [row(0), row(1)])
    out = rd.train_rounds(folder, Keeping(), rounds=3, lr=0.1, updates=3, keep_train_states=keep, log=lambda _: None)
    assert [len(rec.get("again", [])) for rec in out] == [2, 0, 2]
    training = json.loads((folder.init / "run.json").read_text(encoding="utf-8"))["training"]
    assert training["updates"] == 3 and training["keep_train_states"] is keep
    places = [folder.init] + [folder.round(r) for r in range(3)]
    recorded = [json.loads((d / name).read_text(encoding="utf-8"))["train_state"]
                for d, name in zip(places, ["load.json"] + ["step.json"] * 3)]
    assert [(d / "train_state.pt").exists() for d in places] == [keep] * 3 + [True]
    kept = [d for d in places if (d / "train_state.pt").exists()]
    assert [json.loads((d / "train_state.pt").read_text(encoding="utf-8"))["steps"] for d in kept] == (
        [0, 3, 4, 7] if keep else [7])
    for d, rec in zip(places, recorded):
        assert rec["file"] == "train_state.pt" and len(rec["sha256"]) == 64
        if d in kept:
            assert rec == {"file": "train_state.pt", **sha256_file(d / "train_state.pt")}
    assert len({rec["sha256"] for rec in recorded}) == 4  # each round's own state, recorded as it was written


@pytest.mark.parametrize("updates", [0, True, 1.5, "2"])
def test_updates_is_a_whole_number_of_at_least_one(tmp_path, updates):
    folder = rd.Folder(tmp_path, poll=0.01, timeout=5)
    with pytest.raises(ValueError, match="updates"):
        rd.train_rounds(folder, FakeTrainer(), rounds=1, lr=0.1, updates=updates, log=lambda _: None)
    assert not folder.init.exists()  # refused before anything is written


def test_more_than_one_update_a_round_is_refused_in_the_tis_form(tmp_path):
    """The tis form's ratio is against each step's own forward: a round's second update would be bounded by
    nothing. One update a round in that form is as it was."""
    folder = rd.Folder(tmp_path, poll=0.01, timeout=5)
    tr = FakeTrainer()
    tr.signal = types.SimpleNamespace(form="tis")
    with pytest.raises(ValueError, match="tis form"):
        rd.train_rounds(folder, tr, rounds=1, lr=0.1, updates=2, log=lambda _: None)
    assert not folder.init.exists()
    rolled(folder, 0, [row(0)])
    assert rd.train_rounds(folder, tr, rounds=1, lr=0.1, log=lambda _: None)[0]["updates"] == 1
    tr.signal = types.SimpleNamespace(form="ppo")
    rolled(rd.Folder(tmp_path / "ppo"), 0, [row(0)])
    out = rd.train_rounds(rd.Folder(tmp_path / "ppo", poll=0.01, timeout=5), tr, rounds=1, lr=0.1, updates=2,
                          log=lambda _: None)
    assert len(out[0]["again"]) == 1


def test_an_ungated_update_leaves_the_gate_as_it_was():
    """RLTrainer._made tightens a gate that has a multiple after a gated step only. An ungated step (a round's later
    update, whose mismatch is the trainer's own move) neither calibrates the gate nor fails in its calibration,
    which refuses a step that would not have passed."""
    from kilearn import signals as ks
    from kilearn_run.stages.rollout import RLTrainer

    t = RLTrainer.__new__(RLTrainer)  # _made only: no model
    t.steps, t.kl, t.gate = 0, None, ks.MismatchGate()
    t.signal = ks.PolicyGradient(form="ppo", low=0.8, high=1.28)
    t.backend = types.SimpleNamespace(memory=lambda: {})
    moved = {"pg": {"tokens": 10, "mean_ratio": 1.2, "delta_mean": 0.15, "delta_std": 0.5, "k3": 0.02,
                    "truncated_share": None}}
    m = types.SimpleNamespace(mismatch=moved, loss={"pg": 0.1}, weight={"pg": 10.0}, masked={"pg": 3.0},
                              grad_norm=1.0, quarantined=[])
    out = t._made({}, m, 0.0, gated=False)
    assert t.gate == ks.MismatchGate() and "gate_calibrated" not in out and t.steps == 1
    assert out["masked_share"] == 0.3 and out["mismatch"] == moved["pg"]
    with pytest.raises(ValueError, match="calibrated on a step that passed"):
        t._made({}, m, 0.0)  # the same step gated: the calibration refuses it


def test_null_rounds_zero_advantages_and_a_refused_round_stops_the_run(tmp_path):
    folder = rd.Folder(tmp_path, poll=0.01, timeout=5)
    rolled(folder, 0, [row(0), row(1)])
    tr = FakeTrainer()
    rd.train_rounds(folder, tr, rounds=1, lr=0.1, null=True, log=lambda _: None)
    assert tr.steps[0][2:] == ([0.0, 0.0], False)
    folder2 = rd.Folder(tmp_path / "two", poll=0.01, timeout=5)
    rolled(folder2, 0, [row(0)])
    rolled(folder2, 1, [row(0)])
    with pytest.raises(Refused):
        rd.train_rounds(folder2, FakeTrainer(refuse_at=1), rounds=2, lr=0.1, refused=(Refused,), log=lambda _: None)
    assert (folder2.round(1) / "REFUSED").exists() and folder2.stopped
    assert json.loads((folder2.round(1) / "step.json").read_text(encoding="utf-8"))["refused"] == ["too far"]
    assert not (folder2.round(1) / "TRAINED").exists()


def test_a_null_run_on_a_recipe_with_weight_decay_is_refused_before_anything_is_written(tmp_path):
    """A null round's rows keep their weight with every advantage zero, so each LoRA parameter has a zero gradient,
    not none, and AdamW's decoupled decay still moves it: the null run would read as the pipeline moving the policy
    with nothing to learn. The same trainer trains a run that is not null."""
    from kilearn_run import recipe as rc
    from kilearn_run.testing import variant

    tr = FakeTrainer()
    tr.recipe = rc.from_dict(variant(optimizer__weight_decay=0.01))
    folder = rd.Folder(tmp_path / "null", poll=0.01, timeout=5)
    rolled(folder, 0, [row(0)])
    with pytest.raises(ValueError, match=r"weight decay \(0.01\).*optimizer.weight_decay 0"):
        rd.train_rounds(folder, tr, rounds=1, lr=0.1, null=True, log=lambda _: None)
    assert not folder.init.exists() and not tr.steps and not folder.stopped
    folder = rd.Folder(tmp_path / "trained", poll=0.01, timeout=5)
    rolled(folder, 0, [row(0)])
    rd.train_rounds(folder, tr, rounds=1, lr=0.1, log=lambda _: None)
    assert len(tr.steps) == 1


class Dying(FakeTrainer):
    """A FakeTrainer whose round `at` fails as it begins."""

    def __init__(self, at):
        super().__init__()
        self.at, self.began = at, 0

    def begin(self, *, drop_zero=True, **given):
        self.began += 1
        if self.began > self.at:
            raise RuntimeError("the trainer's device went away")
        return super().begin(drop_zero=drop_zero, **given)


def mixed_sampler(**kw):
    """A GroupSampler on the scripted environment whose every group is mixed (each trains)."""
    def calls(policy, attempt):
        return [Call(prompt_ids=[1], completion_ids=[2], logprobs=[-0.1], model=policy.model, version=policy.version)]

    return GroupSampler(scripted_env(calls), Curriculum([Task(0), Task(1)]), group_size=2, groups=2, **kw)


def test_a_round_whose_parts_are_not_its_training_groups_in_draw_order_is_refused(tmp_path):
    """The parts the training side reads must be the groups that train, in the order drawn: a sampler that lands one
    of them without telling (here the first) fails the round before ROLLED is written."""
    sampler = mixed_sampler()
    collect = sampler.collect

    def first_unlanded(step, policy, *, stop=None, on_group=None):
        seen = []

        def landed(group):
            seen.append(group)
            if len(seen) > 1:
                on_group(group)

        return collect(step, policy, stop=stop, on_group=landed)

    sampler.collect = first_unlanded
    folder = rd.Folder(tmp_path / "r", poll=0.01, timeout=5)
    ro = rd.Rollouts(folder, sampler, FakeServer(), name="pol", served_dir=tmp_path / "s", log=lambda _: None)
    adapter(folder.init / "adapter", b"w0")
    (folder.init / "TRAINED").touch()
    with pytest.raises(RuntimeError, match=r"the parts written \(1\) are not the groups that train \(2\)"):
        ro.run(1)
    assert not (folder.round(0) / "ROLLED").exists() and folder.stopped


def test_episodes_are_kept_for_the_last_keep_episodes_rounds_only(tmp_path):
    folder = rd.Folder(tmp_path / "r", poll=0.01, timeout=20)
    ro = rd.Rollouts(folder, mixed_sampler(), FakeServer(), name="pol", served_dir=tmp_path / "s",
                     keep_episodes=2, log=lambda _: None)
    thread = threading.Thread(target=lambda: ro.run(4), daemon=True)
    thread.start()
    rd.train_rounds(folder, FakeTrainer(), rounds=4, lr=0.1, log=lambda _: None)
    thread.join(timeout=20)
    kept = [r for r in range(4) if (folder.round(r) / "episodes.jsonl").exists()]
    assert kept == [2, 3]
    assert len((folder.round(3) / "episodes.jsonl").read_text(encoding="utf-8").splitlines()) == 4  # 2 groups of 2


def sampling_side(folder, tmp_path, *, draw=None):
    """Rollouts on the scripted environment (every group mixed), on a thread; `draw` replaces the curriculum's."""
    def calls(policy, attempt):
        return [Call(prompt_ids=[1], completion_ids=[2], logprobs=[-0.1], model=policy.model, version=policy.version)]

    curriculum = Curriculum([Task(0), Task(1)])
    if draw is not None:
        curriculum.draw = draw
    sampler = GroupSampler(scripted_env(calls), curriculum, group_size=2, groups=2)
    ro = rd.Rollouts(folder, sampler, FakeServer(), name="pol", served_dir=tmp_path / "s", log=lambda _: None)
    errors = []

    def run():
        try:
            ro.run(5)
        except Exception as exc:  # noqa: BLE001 - the test reads it
            errors.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, errors


def test_a_training_side_that_dies_writes_failed_and_the_sampling_side_stops_at_once(tmp_path):
    folder = rd.Folder(tmp_path / "r", poll=0.01, timeout=60)  # the sampling side must not wait this out
    thread, errors = sampling_side(folder, tmp_path)
    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match="device went away"):
        rd.train_rounds(folder, Dying(at=1), rounds=5, lr=0.1, log=lambda _: None)
    thread.join(timeout=20)
    assert not thread.is_alive() and time.monotonic() - t0 < 20 and errors == []
    failed = folder.failed
    assert failed.startswith("training: RuntimeError: the trainer's device went away")
    assert "Traceback (most recent call last)" in failed and "in begin" in failed
    assert folder.stopped and (folder.root / "STOP").exists() and (folder.round(0) / "TRAINED").exists()
    done = json.loads((folder.root / "done.json").read_text(encoding="utf-8"))
    assert done["ended"] == "training failed"


def test_a_sampling_side_that_dies_writes_failed_and_the_training_side_stops_at_once(tmp_path):
    folder = rd.Folder(tmp_path / "r", poll=0.01, timeout=60)
    real = Curriculum([Task(0), Task(1)])

    def draw(n, *, exclude=frozenset(), step=None):
        if step == 2:
            raise KeyError("the task store went away")
        return real.draw(n, exclude=exclude, step=step)

    thread, errors = sampling_side(folder, tmp_path, draw=draw)
    t0 = time.monotonic()
    out = rd.train_rounds(folder, FakeTrainer(), rounds=5, lr=0.1, log=lambda _: None)
    thread.join(timeout=20)
    assert time.monotonic() - t0 < 20 and [rec["round"] for rec in out] == [0]  # round 0 trained, then it stopped
    assert len(errors) == 1 and isinstance(errors[0], KeyError)
    assert folder.failed.startswith("sampling: KeyError: 'the task store went away'") and folder.stopped
    assert not (folder.round(1) / "TRAINED").exists() and not (folder.root / "done.json").exists()


def test_the_trainers_own_refusal_is_marked_refused_by_default_and_other_errors_fail(tmp_path):
    class Gated(FakeTrainer):
        refusals = (Refused,)

    folder = rd.Folder(tmp_path / "a", poll=0.01, timeout=5)
    rolled(folder, 0, [row(0)])
    with pytest.raises(Refused):
        rd.train_rounds(folder, Gated(refuse_at=0), rounds=1, lr=0.1, log=lambda _: None)  # refused: not passed
    assert (folder.round(0) / "REFUSED").exists() and folder.stopped and folder.failed is None
    assert json.loads((folder.round(0) / "step.json").read_text(encoding="utf-8"))["refused"] == ["too far"]
    folder = rd.Folder(tmp_path / "b", poll=0.01, timeout=5)
    rolled(folder, 0, [row(0)])
    with pytest.raises(Refused):
        rd.train_rounds(folder, Gated(refuse_at=0), rounds=1, lr=0.1, refused=(), log=lambda _: None)
    assert not (folder.round(0) / "REFUSED").exists() and folder.stopped
    assert folder.failed.startswith("training: Refused: too far")


def test_a_part_rolled_but_not_yet_visible_is_waited_for_with_the_folders_poll_and_timeout(tmp_path):
    folder = rd.Folder(tmp_path, poll=0.02, timeout=0.3)
    d = folder.round(0)
    rd.write_part(d, 0, [row(0)])
    rd._write_json(d / "rollout.json", {"policy": "pol-s0000", "parts": 2, "row_counts": {}})
    (d / "ROLLED").touch()  # its record says two parts; the second is not there yet
    late = threading.Timer(0.1, lambda: rd.write_part(d, 1, [row(1)]))
    late.start()
    parts = rd.RoundParts(folder, 0)
    assert [[r.group for r in rows] for rows in parts] == [["g0"], ["g1"]] and parts.waited >= 0.05
    late.join()
    (d / "parts" / "001.jsonl").unlink()
    parts, raised = rd.RoundParts(folder, 0), []

    def read():
        try:
            list(parts)
        except TimeoutError as exc:
            raised.append(str(exc))

    reader = threading.Thread(target=read, daemon=True)  # bounded: a reader that never gives up fails, not hangs
    reader.start()
    reader.join(timeout=10)
    assert raised == ["round 0: rolled with 2 parts, and part 1 not there after 0 s"]
    assert parts.waited >= 0.25  # it slept between looks, and gave up


def test_each_side_records_its_settings_and_refuses_a_folder_holding_its_own_earlier_rounds(tmp_path):
    from functools import partial

    from kilearn_run.rl.groups import drgrpo

    def calls(policy, attempt):
        return [Call(prompt_ids=[1], completion_ids=[2], logprobs=[-0.1], model=policy.model, version=policy.version)]

    def sampling(folder, **kw):
        sampler = GroupSampler(scripted_env(calls), Curriculum([Task(0), Task(1)], seed=5), group_size=2, groups=2,
                               seed=9, signal=partial(drgrpo, floor=0.0), work_dir=tmp_path / "work")
        return rd.Rollouts(folder, sampler, FakeServer(), name="pol", served_dir=tmp_path / "s", api_key="sk-not-kept",
                           sampling={"temperature": 1.0}, log=lambda _: None)

    folder = rd.Folder(tmp_path / "r", poll=0.01, timeout=20)
    ro = sampling(folder)
    thread = threading.Thread(target=lambda: ro.run(2), daemon=True)
    thread.start()
    rd.train_rounds(folder, FakeTrainer(), rounds=2, lr=0.1, schedule={"warmup": 1}, log=lambda _: None)
    thread.join(timeout=20)
    text = (folder.init / "run.json").read_text(encoding="utf-8")
    run = json.loads(text)
    assert run["schema"] == "kilearn.rl.run/1" and set(run) == {"schema", "training", "sampling"}
    assert run["training"] == {"rounds": 2, "lr": 0.1, "schedule": {"warmup": 1}, "null": False, "soup_every": None,
                               "soup_form": "exact", "overlap": True, "updates": 1, "publish": None, "refused": [],
                               "keep_train_states": False, "trainer": None}
    sampler = run["sampling"]["sampler"]
    assert run["sampling"]["rounds"] == 2 and run["sampling"]["sampling"] == {"temperature": 1.0}
    assert sampler["env"] == "scripted" and sampler["seed"] == 9 and sampler["group_size"] == 2
    assert sampler["signal"] == {"function": "kilearn_run.rl.groups.drgrpo", "args": [], "keywords": {"floor": 0.0}}
    assert sampler["curriculum"]["mode"] == "round_robin" and sampler["curriculum"]["seed"] == 5
    assert sampler["curriculum"]["tasks"] == 2 and len(sampler["curriculum"]["task_ids_sha256"]) == 64
    assert "sk-not-kept" not in text and str(tmp_path) not in text  # no key, no path
    assert ended_after_their_rounds(folder)
    before = listing(folder)
    for again in (lambda **kw: rd.train_rounds(folder, FakeTrainer(), rounds=1, lr=0.1, log=lambda _: None, **kw),
                  lambda **kw: sampling(folder).run(1, **kw)):
        with pytest.raises(FileExistsError, match="already holds (training|sampling) records"):
            again()
        with pytest.raises(ValueError, match=r"(training|sampling) settings differ from init/run.json's: \['rounds'"):
            again(resume=True)  # a resumed run is the run it was
    with pytest.raises(ValueError, match="nothing to resume .*: all 2 rounds are trained"):
        rd.train_rounds(folder, FakeTrainer(), rounds=2, lr=0.1, schedule={"warmup": 1}, resume=True,
                        log=lambda _: None)
    assert listing(folder) == before and folder.failed is None  # a refused start writes nothing
    assert json.loads((folder.init / "run.json").read_text(encoding="utf-8")) == run
    assert folder.ended("training")["ended"] == "rounds" and folder.ended("sampling")["ended"] == "rounds"
    fresh = rd.Folder(tmp_path / "fresh", poll=0.01, timeout=5)
    rolled(fresh, 0, [row(0)])  # the sampling side's records only: the training side's start
    assert len(rd.train_rounds(fresh, FakeTrainer(), rounds=1, lr=0.1, resume=True, log=lambda _: None)) == 1


@pytest.mark.parametrize("more", ["training", "sampling", None])
def test_a_side_that_ends_after_its_rounds_stops_the_run_and_one_asked_for_more_stops_at_once(tmp_path, more):
    """A side that ends after all its rounds STOPs the run once it has written ENDED.<side>. The other side, asked for
    more rounds (`more`), stops at once rather than wait out the folder's timeout for a round that never comes: the
    training side returns the rounds it trained and ends "stopped"; the sampling side ends with done.json "training
    ended". Asked for the same rounds, both end "rounds", the last round's adapter served."""
    folder = rd.Folder(tmp_path / "r", poll=0.01, timeout=30)
    ro, said, rolls = scripted_rollouts(tmp_path, folder), [], {}
    sampling, training = (5 if more == "sampling" else 3), (5 if more == "training" else 3)
    thread = threading.Thread(target=lambda: rolls.update(out=ro.run(sampling)), daemon=True)
    t0 = time.monotonic()
    thread.start()
    trained = rd.train_rounds(folder, Keeping(), rounds=training, lr=0.1, log=said.append)
    thread.join(timeout=30)
    assert not thread.is_alive() and time.monotonic() - t0 < 15  # not the folder's timeout
    assert [rec["round"] for rec in trained] == [0, 1, 2] and rd._last_trained(folder) == 2
    assert folder.failed is None and (folder.root / "STOP").exists() and folder.ended("training")["trained"] == 3
    done = json.loads((folder.root / "done.json").read_text(encoding="utf-8"))
    if more == "training":
        assert done["ended"] == "rounds" and done["rounds"] == 3 and len(rolls["out"]) == 3
        assert folder.ended("training")["ended"] == "stopped" and folder.ended("sampling")["ended"] == "rounds"
        assert "round 003: not trained, the sampling side ended after its rounds (done.json)" in said
    elif more == "sampling":  # it may roll round 3 before the training side's STOP shows: never more
        assert done["ended"] == "training ended" and done["rounds"] == len(rolls["out"]) in (3, 4)
        assert folder.ended("training")["ended"] == "rounds" and folder.ended("sampling")["ended"] == "training ended"
        assert not (folder.round(3) / "TRAINED").exists() and not (folder.round(4)).exists()
    else:
        assert ended_after_their_rounds(folder) and done["rounds"] == 3 and len(rolls["out"]) == 3
        assert json.loads((folder.round(2) / "next.json").read_text(encoding="utf-8"))["index"] == 3  # served


def test_a_round_the_training_side_trained_before_it_ended_is_waited_for_though_its_stop_shows_first(tmp_path):
    """On a shared file system the STOP the training side writes as it ends may show before the last TRAINED it wrote
    does: they are in two folders, refreshed apart. The sampling side waits on for a round that ENDED.training counts
    among those it trained, and stops at once for one it does not count."""
    folder = rd.Folder(tmp_path / "r", poll=0.01, timeout=5)
    folder.round(2).mkdir(parents=True)
    folder.mark_ended("training", "rounds", trained=3)
    folder.stop()
    late = threading.Timer(0.3, (folder.round(2) / "TRAINED").touch)
    t0 = time.monotonic()
    late.start()
    assert rd._wait_trained(folder, 2) == folder.round(2) / "TRAINED" and time.monotonic() - t0 >= 0.3
    t0 = time.monotonic()
    assert rd._wait_trained(folder, 3) is None and time.monotonic() - t0 < 1  # never trained: the stop ends it
    folder.mark_ended("training", "stopped", trained=5)
    with pytest.raises(TimeoutError, match=r"round 4: the training side ended with it trained \(ENDED.training\)"):
        rd._wait_trained(rd.Folder(folder.root, poll=0.01, timeout=0.2), 4)
    folder.mark_ended("training", "lost")  # no count: a stop ends the wait
    assert rd._wait_trained(folder, 1) is None


class Resuming(Keeping):
    """A Keeping trainer that takes its saved state back (`resume`), and dies at its `die_at`-th step: once the
    round's rows are all in and rolled, before anything of the round is saved."""

    def __init__(self, die_at=None):
        super().__init__()
        self.die_at, self.resumed = die_at, None

    def step(self, rr, *, lr, drop_zero=True):
        if self.die_at == len(self.steps):
            raise RuntimeError("the trainer's device went away")
        return super().step(rr, lr=lr, drop_zero=drop_zero)

    def resume(self, adapter_dir, state_path):
        steps = json.loads(Path(state_path).read_text(encoding="utf-8"))["steps"]
        self.steps, self.resumed = [None] * steps, (Path(adapter_dir).parent.name, steps)
        return {"steps": steps}


def scripted_rollouts(root, folder, curriculum=None):
    """both_sides' sampling side."""
    def calls(policy, attempt):
        return [Call(prompt_ids=[1], completion_ids=[2], logprobs=[-0.1], model=policy.model, version=policy.version)]

    curriculum = curriculum or Curriculum([Task(i) for i in range(5)], adaptive=True, seed=7)
    sampler = GroupSampler(scripted_env(calls), curriculum, group_size=2, groups=2, seed=4)
    return rd.Rollouts(folder, sampler, FakeServer(), name="pol", served_dir=root / "s", log=lambda _: None)


def both_sides(root, trainer, *, rounds, resume=False, die_drawing=None, timeout=20, stale=None):
    """One run in root/r on the scripted environment (every group mixed) with an adaptive curriculum, so each step's
    draws depend on everything before it: the sampling side on a thread, the training side here, as two processes
    run them. `die_drawing`: the curriculum's draw raises at that step; `stale`: the folder's. Returns the folder, what
    the training side returned or raised, and what the sampling side raised."""
    curriculum = Curriculum([Task(i) for i in range(5)], adaptive=True, seed=7)
    if die_drawing is not None:
        real = curriculum.draw

        def draw(n, *, exclude=frozenset(), step=None):
            if step == die_drawing:
                raise KeyError("the task store went away")
            return real(n, exclude=exclude, step=step)

        curriculum.draw = draw
    folder = rd.Folder(root / "r", poll=0.01, timeout=timeout, stale=stale)
    ro = scripted_rollouts(root, folder, curriculum)
    errors = []

    def run():
        try:
            ro.run(rounds, resume=resume)
        except Exception as exc:  # noqa: BLE001 - the test reads it
            errors.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    try:
        trained = rd.train_rounds(folder, trainer, rounds=rounds, lr=0.1, schedule={"warmup": 1}, resume=resume,
                                  keep_train_states=True, log=lambda _: None)
    except RuntimeError as exc:
        trained = exc
    thread.join(timeout=timeout)
    assert not thread.is_alive()
    return folder, trained, errors


# The parameters each side leaves out of the settings it records in init/run.json, on purpose, and why.
NOT_RECORDED = {
    "train_rounds": {
        "folder": "the rounds folder itself: the record is in it",
        "resume": "how this process starts, not what the run is: a resumed run is the run it was",
        "log": "where messages go: nothing the run makes depends on it",
    },
    "Rollouts.__init__": {
        "folder": "the rounds folder itself: the record is in it",
        "server": "the process serving the policy, which a resume may start again; what it serves is recorded",
        "served_dir": "a path, where the served copies go: the record holds no path",
        "api_key": "a secret: never written down",
        "log": "where messages go: nothing the run makes depends on it",
    },
    "Rollouts.run": {
        "resume": "how this process starts, not what the run is: a resumed run is the run it was",
    },
}


def test_every_parameter_of_either_side_is_recorded_in_its_settings_or_left_out_on_purpose(tmp_path):
    """A resume compares each side's settings with init/run.json's and refuses one that differs, so a parameter the
    record leaves out could change across a resume unseen. Every parameter of the training side (train_rounds) and of
    the sampling side (Rollouts, Rollouts.run) is recorded under its own name, or named in NOT_RECORDED with why; the
    record holds nothing else."""
    folder, trained, errors = both_sides(tmp_path, FakeTrainer(), rounds=1)
    assert errors == [] and len(trained) == 1
    run = json.loads((folder.init / "run.json").read_text(encoding="utf-8"))
    for side, functions in (("training", [rd.train_rounds]), ("sampling", [rd.Rollouts.__init__, rd.Rollouts.run])):
        expected = set()
        for fn in functions:
            names = [n for n in inspect.signature(fn).parameters if n != "self"]
            left_out = NOT_RECORDED[fn.__qualname__]
            assert set(left_out) <= set(names), f"NOT_RECORDED names what {fn.__qualname__} does not take"
            expected |= {n for n in names if n not in left_out}
        recorded = set(run[side])
        assert not expected - recorded, f"{side}: neither recorded nor in NOT_RECORDED: {sorted(expected - recorded)}"
        assert not recorded - expected, f"{side}: recorded, and not a parameter: {sorted(recorded - expected)}"


@pytest.mark.parametrize("dies", ["training", "sampling"])
def test_a_run_that_died_resumes_in_its_folder_and_gives_the_rounds_of_one_that_never_stopped(tmp_path, dies):
    """Round 2 dies: the trainer at its update, once the round is rolled (its rows are kept and train as they are),
    or the sampler drawing it (it is set aside and rolled again). Both sides started again with resume=True, a new
    trainer from round 1's adapter and state, a new sampler from round 1's (or 2's) curriculum: every round's records
    are those of the run that never stopped (the same draws, the same served names, the same adapters and states)."""
    rounds = 5
    whole, _, errors = both_sides(tmp_path / "whole", Resuming(), rounds=rounds)
    assert errors == []
    halves, trained, errors = both_sides(tmp_path / "halves", Resuming(die_at=2 if dies == "training" else None),
                                         rounds=rounds, die_drawing=3 if dies == "sampling" else None)
    assert halves.failed.startswith(dies) and rd._last_trained(halves) == 1
    if dies == "training":
        assert isinstance(trained, RuntimeError) and errors == []
    else:
        assert [rec["round"] for rec in trained] == [0, 1] and isinstance(errors[0], KeyError)
    assert halves.ended("training")["ended"] == ("failed" if dies == "training" else "stopped")
    assert halves.ended("sampling")["ended"] == ("training failed" if dies == "training" else "failed")
    rolled = dies == "training"
    assert (halves.round(2) / "ROLLED").exists() is rolled

    trainer = Resuming()
    again, trained, errors = both_sides(tmp_path / "halves", trainer, rounds=rounds, resume=True)
    assert errors == [] and ended_after_their_rounds(again)
    assert trainer.resumed == ("001", 2) and [rec["round"] for rec in trained] == [2, 3, 4]
    resumed = json.loads((again.root / "resumes" / "001" / "resume.json").read_text(encoding="utf-8"))
    assert resumed["round"] == 2 and resumed["from"] == "001" and resumed["rolled"] is rolled
    ends = ["ENDED.sampling", "ENDED.training", "FAILED", "STOP"] + (["done.json"] if rolled else ["002"])
    assert sorted(resumed["set_aside"]) == sorted(ends)
    assert all((again.root / "resumes" / "001" / "set_aside" / p).exists() for p in ends)
    claimed = json.loads((again.root / "resumes" / "001" / "sampling.json").read_text(encoding="utf-8"))
    assert claimed["round"] == 2 and claimed["rolled"] is rolled
    done = json.loads((again.root / "done.json").read_text(encoding="utf-8"))
    assert done["ended"] == "rounds" and done["rounds"] == rounds and done["resume"] == 1
    assert again.ended("training")["ended"] == again.ended("sampling")["ended"] == "rounds"
    assert records(again, rounds, tmp_path / "halves") == records(whole, rounds, tmp_path / "whole")
    for r in range(rounds):  # each round's state: the steps the trainer had made, the run that never stopped's
        a, b = (json.loads((f.round(r) / "train_state.pt").read_text(encoding="utf-8"))["steps"]
                for f in (again, whole))
        assert a == b == r + 1, r
    curricula = [json.loads((f.round(rounds - 1) / "curriculum.json").read_text(encoding="utf-8"))
                 for f in (again, whole)]
    assert curricula[0] == curricula[1]


def test_a_resume_is_refused_before_it_writes_anything_until_each_side_has_ended_and_its_state_is_whole(tmp_path):
    folder, _, errors = both_sides(tmp_path, Resuming(), rounds=5, die_drawing=3)
    assert isinstance(errors[0], KeyError)
    listing = sorted(p.relative_to(folder.root).as_posix() for p in folder.root.rglob("*"))

    def resume(trainer=None, **kw):
        return rd.train_rounds(folder, trainer or Resuming(), **{"rounds": 5, "lr": 0.1, "schedule": {"warmup": 1},
                                                                 "keep_train_states": True, "resume": True,
                                                                 "log": said.append, **kw})

    said = []
    with pytest.raises(ValueError, match=r"training settings differ from init/run.json's: \['lr'\]"):
        resume(lr=0.2)
    with pytest.raises(TypeError, match="cannot take back a saved adapter and state"):
        resume(Keeping())
    state = folder.round(1) / "train_state.pt"
    held = state.read_bytes()
    state.write_text('{"steps": 99}', encoding="utf-8")
    with pytest.raises(ValueError, match="is not the state that round recorded"):
        resume()
    state.write_bytes(held)
    (folder.root / "ENDED.sampling").unlink()  # as if the sampling side were still running, or killed without a word
    quick = rd.Folder(folder.root, poll=0.01, timeout=0.2)
    with pytest.raises(TimeoutError, match=r"the sampling side .* has not ended .*\(Folder.mark_ended\)"):
        rd.train_rounds(quick, Resuming(), rounds=5, lr=0.1, schedule={"warmup": 1}, keep_train_states=True,
                        resume=True, log=said.append)
    assert any("waiting for the sampling side" in line for line in said)
    assert sorted(p.relative_to(folder.root).as_posix() for p in folder.root.rglob("*")) == [
        p for p in listing if p != "ENDED.sampling"]  # nothing written, nothing moved
    folder.mark_ended("sampling", "killed")
    assert folder.ended("sampling")["ended"] == "killed"
    trainer = Resuming()
    again, trained, errors = both_sides(tmp_path, trainer, rounds=5, resume=True)
    assert errors == [] and [rec["round"] for rec in trained] == [2, 3, 4] and trainer.resumed == ("001", 2)
    with pytest.raises(ValueError, match="nothing to resume .*: all 5 rounds are trained"):
        resume()
    with pytest.raises(ValueError, match="nothing to resume .*: the sampling side rolled all its rounds"):
        scripted_rollouts(tmp_path, folder).run(5, resume=True)


def test_a_sampling_side_told_to_resume_a_run_that_never_stopped_starts_it(tmp_path):
    """resume=True on both sides of a new run (a launcher that always passes it): each starts the run as new."""
    folder, trained, errors = both_sides(tmp_path, Resuming(), rounds=2, resume=True)
    assert errors == [] and len(trained) == 2 and not (folder.root / "resumes").exists()
    assert json.loads((folder.root / "done.json").read_text(encoding="utf-8"))["rounds"] == 2


def test_a_resume_reads_what_was_trained_once_the_training_side_has_ended(tmp_path):
    """A resume started while the earlier training side is still ending (stopped, finishing its round) waits for it,
    then resumes from the last round it trained, not from the one trained when the resume started."""
    folder, _, _ = both_sides(tmp_path, Resuming(die_at=2), rounds=5)
    (folder.round(1) / "TRAINED").rename(folder.round(1) / "TRAINED.later")  # round 1 still being trained
    (folder.root / "ENDED.training").unlink()

    def ends():  # the earlier training side finishes round 1, then ends
        (folder.round(1) / "TRAINED.later").rename(folder.round(1) / "TRAINED")
        folder.mark_ended("training", "stopped")

    timer = threading.Timer(0.3, ends)
    timer.start()
    trainer = Resuming()
    again, trained, errors = both_sides(tmp_path, trainer, rounds=5, resume=True)
    timer.join()
    assert errors == [] and trainer.resumed == ("001", 2) and [rec["round"] for rec in trained] == [2, 3, 4]


def test_a_resume_waits_for_a_sampling_side_that_recorded_its_settings_and_holds_nothing_yet(tmp_path):
    """A sampling side that saw round 0's adapter records its settings at once, then serves and probes it (minutes,
    on a real server) before it writes anything of its own: a resume waits for it to end all the same."""
    folder = rd.Folder(tmp_path / "r", poll=0.01, timeout=0.2)
    folder.init.mkdir(parents=True)
    (folder.init / "run.json").write_text(json.dumps({"schema": rd.RUN_SCHEMA, "training": {}, "sampling": {}}),
                                          encoding="utf-8")
    folder.mark_ended("training", "failed")
    with pytest.raises(TimeoutError, match="the sampling side .* has not ended"):
        rd._wait_ended(folder, log=lambda _: None)
    folder.mark_ended("sampling")
    rd._wait_ended(folder, log=lambda _: None)


class Unloading(FakeServer):
    """A FakeServer that also unloads, as a server that kept running from the earlier run is told to."""

    def __init__(self):
        super().__init__()
        self.unloads = []

    def unload(self, name, *, missing_ok=True):
        self.unloads.append(name)
        return True


def test_a_resumed_sampling_side_serves_what_the_run_served_and_unloads_what_a_running_server_kept(tmp_path):
    """Serving again after round 1 where the run had not recorded it (no 001/next.json), and round 0's adapter where
    it had not recorded serving it (no init/served.json): under the names the run gave them, the start and the policy
    served before unloaded, and the record written."""
    folder, _, _ = both_sides(tmp_path, Resuming(die_at=2), rounds=5)
    keys = ("name", "version", "digest", "index")
    for r, recorded in ((1, folder.round(1) / "next.json"), (-1, folder.init / "served.json")):
        held = json.loads(recorded.read_text(encoding="utf-8"))
        before = (json.loads((folder.round(r) / "served.json").read_text(encoding="utf-8"))["name"] if r >= 0
                  else None)
        recorded.unlink()
        server = Unloading()
        ro = rd.Rollouts(folder, scripted_rollouts(tmp_path, folder).sampler, server, name="pol",
                         served_dir=tmp_path / "s", log=lambda _: None)
        ro._serve_again(r)
        again = json.loads(recorded.read_text(encoding="utf-8"))
        assert {k: again[k] for k in keys} == {k: held[k] for k in keys} and ro.served["name"] == held["name"], r
        assert server.swaps == [(held["name"], None, ro.reset_cache)]
        assert server.unloads == sorted({"pol", before} - {None, held["name"]}), r


class Unrecordable(Resuming):
    """A Resuming trainer whose record of what it took back cannot be written (not JSON)."""

    def resume(self, adapter_dir, state_path):
        super().resume(adapter_dir, state_path)
        return {"what": object()}


def test_a_resume_that_fails_to_record_itself_leaves_a_run_that_resumes_again(tmp_path):
    folder, _, _ = both_sides(tmp_path, Resuming(), rounds=5, die_drawing=3)
    with pytest.raises(TypeError):
        rd.train_rounds(folder, Unrecordable(), rounds=5, lr=0.1, schedule={"warmup": 1}, keep_train_states=True,
                        resume=True, log=lambda _: None)
    assert folder.ended("training") is not None and folder.ended("sampling") is not None  # put back
    assert not (folder.root / "resumes" / "001" / "resume.json").exists()
    trainer = Resuming()
    again, trained, errors = both_sides(tmp_path, trainer, rounds=5, resume=True)
    assert errors == [] and trainer.resumed == ("001", 2) and [rec["round"] for rec in trained] == [2, 3, 4]
    assert json.loads((again.root / "resumes" / "002" / "resume.json").read_text(encoding="utf-8"))["resume"] == 2


# ---------------------------------------------------------------------------------------------------------- liveness


def beaten(folder, side, beats=2, within=10.0):
    """What ALIVE.<side> says once its side has beaten `beats` times; AssertionError after `within` s."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < within:
        held = folder.alive(side)
        if held and held.get("beats", 0) >= beats:
            return held
        time.sleep(0.01)
    raise AssertionError(f"ALIVE.{side} did not beat {beats} times in {within} s: {folder.alive(side)}")


def listing(folder):
    """Every path under the folder, but a heartbeat's file on its way into place."""
    return sorted(p.relative_to(folder.root).as_posix() for p in folder.root.rglob("*") if not p.name.endswith(".tmp"))


def ended_after_their_rounds(folder):
    """Both sides ended after all their rounds, as a run that never stopped does: each wrote ENDED.<side> "rounds"
    and STOPped the run, no side failed, and done.json says so."""
    done = json.loads((folder.root / "done.json").read_text(encoding="utf-8"))
    return (folder.failed is None and (folder.root / "STOP").exists() and done["ended"] == "rounds"
            and folder.ended("training")["ended"] == folder.ended("sampling")["ended"] == "rounds")


def stale_heartbeat(folder, side, **record):
    """ALIVE.<side> as a process killed without a word left it: it never beats again. Its last beat's time is written
    by another host's clock, which never counts."""
    folder.root.mkdir(parents=True, exist_ok=True)
    held = {"side": side, "token": "f" * 32, "pid": 4242, "host": "elsewhere", "started": "2026-12-23T01:00:00Z",
            "beat": "2026-12-23T01:05:00Z", "beats": 60, "every": folder.beat, "resuming": False, **record}
    (folder.root / f"ALIVE.{side}").write_text(json.dumps(held), encoding="utf-8")
    return held


def test_a_heartbeat_beats_every_few_polls_and_goes_stale_after_two_minutes_or_ten_beats(tmp_path):
    f = rd.Folder(tmp_path)
    assert (f.beat, f.stale, f.alive("training")) == (5.0, 120.0, None)  # 5 polls; 120 s, or 10 beats if longer
    fast, slow = rd.Folder(tmp_path, poll=0.01), rd.Folder(tmp_path, poll=30)
    assert (fast.beat, fast.stale) == (0.05, 120.0) and (slow.beat, slow.stale) == (150.0, 1500.0)
    assert rd.Folder(tmp_path, beat=1, stale=3).stale == 3.0
    assert f._lost_after({"every": 60.0}) == 180.0  # a side that says it beats slower is given 3 of its beats
    for bad in ({"beat": 0}, {"beat": 1, "stale": 2.9}):
        with pytest.raises(ValueError, match="goes stale after at least 3 beats"):
            rd.Folder(tmp_path, **bad)
    (tmp_path / "ALIVE.sampling").write_text('{"side": "samp', encoding="utf-8")  # an exclusive create, not whole
    assert f.alive("sampling") == {}


def test_a_second_process_for_a_side_another_process_holds_and_beats_is_refused(tmp_path):
    """A sampling side holds its heartbeat before it writes anything: one waiting for round 0's adapter holds no
    records yet, and a second process started for that side is refused all the same, at its first beat, writing
    nothing. The first ends as it would: its ENDED.sampling names its process, and its heartbeat is taken away."""
    folder = rd.Folder(tmp_path / "r", poll=0.01, timeout=20, stale=3)
    first = scripted_rollouts(tmp_path, folder)
    thread = threading.Thread(target=lambda: first.run(2), daemon=True)
    thread.start()
    held = beaten(folder, "sampling")
    assert held["side"] == "sampling" and held["pid"] == os.getpid() and held["host"] == socket.gethostname()
    assert held["resuming"] is False and held["every"] == folder.beat and len(held["token"]) == 32
    before, t0 = listing(folder), time.monotonic()
    for resume in (False, True):
        with pytest.raises(RuntimeError, match=r"sampling side of .* is held by a process that is running: pid \d+ "
                                               r"on .* beats \(ALIVE.sampling\); one process a side"):
            scripted_rollouts(tmp_path, folder).run(2, resume=resume)
    assert time.monotonic() - t0 < 2.5  # it saw a beat: it did not wait for the heartbeat to go stale
    assert listing(folder) == before and folder.alive("sampling")["token"] == held["token"]
    folder.stop()
    thread.join(timeout=10)
    assert not thread.is_alive() and folder.alive("sampling") is None
    ended = folder.ended("sampling")
    assert ended["ended"] == "stopped" and (ended["token"], ended["pid"]) == (held["token"], os.getpid())


def test_a_resume_while_a_side_of_the_run_beats_and_the_run_is_not_stopped_is_refused(tmp_path):
    """A training side waiting for round 0's rows beats: a resume of its run (resume=True, a second process) is
    refused at once and writes nothing, rather than wait for a side that does not end. Once that side has ended the
    run resumes."""
    folder = rd.Folder(tmp_path / "r", poll=0.01, timeout=20)
    trained = []
    thread = threading.Thread(target=lambda: trained.append(rd.train_rounds(
        folder, Resuming(), rounds=2, lr=0.1, schedule={"warmup": 1}, keep_train_states=True, log=lambda _: None)),
        daemon=True)
    thread.start()
    held = beaten(folder, "training")
    before = listing(folder)
    with pytest.raises(RuntimeError, match=r"the training side of the run in .* is running: pid \d+ on .* beats "
                                           r"\(ALIVE.training\) and the run is not stopped. Stop it \(Folder.stop\)"):
        rd.train_rounds(folder, Resuming(), rounds=2, lr=0.1, schedule={"warmup": 1}, keep_train_states=True,
                        resume=True, log=lambda _: None)
    assert listing(folder) == before and folder.alive("training")["token"] == held["token"]
    folder.stop()
    thread.join(timeout=10)
    assert trained == [[]] and folder.ended("training")["token"] == held["token"]
    _, again, errors = both_sides(tmp_path, Resuming(), rounds=2, resume=True)
    assert errors == [] and [rec["round"] for rec in again] == [0, 1]


def test_a_side_killed_without_a_word_is_lost_once_its_heartbeat_is_stale_and_the_other_side_stops_at_once(tmp_path):
    """A side killed without a word writes no FAILED, and its heartbeat stops changing. The other side waits for what
    the killed side would have written. It finds that side lost once the heartbeat has not changed for the folder's
    `stale` seconds, counted by its own clock. It marks the side ended, "lost", takes its heartbeat away, STOPs the
    run and ends, long before the folder's timeout."""
    folder = rd.Folder(tmp_path / "t", poll=0.01, timeout=20, stale=1)  # a sampler killed once round 0 was rolled
    rolled(folder, 0, [row(0)])
    dead = stale_heartbeat(folder, "sampling")
    said, t0 = [], time.monotonic()
    out = rd.train_rounds(folder, FakeTrainer(), rounds=3, lr=0.1, log=said.append)
    assert time.monotonic() - t0 < 10 and [rec["round"] for rec in out] == [0]
    lost = folder.ended("sampling")
    keys = ("token", "pid", "host", "started", "beats")
    assert lost["ended"] == "lost" and lost["noticed_by"] == "training" and lost["after_s"] == 1.0
    assert {k: lost[k] for k in keys} == {k: dead[k] for k in keys} and lost["last_beat"] == dead["beat"]
    assert folder.alive("sampling") is None and folder.alive("training") is None
    assert folder.stopped and folder.failed is None and folder.ended("training")["ended"] == "stopped"
    assert any(line.startswith("the sampling side is lost: pid 4242 on elsewhere") for line in said)
    assert "round 001: not trained, the sampling side is lost (no heartbeat)" in said

    folder = rd.Folder(tmp_path / "s", poll=0.01, timeout=20, stale=1)  # a trainer killed once it had saved init
    adapter(folder.init / "adapter", b"w0")
    (folder.init / "TRAINED").touch()
    stale_heartbeat(folder, "training")
    t0 = time.monotonic()
    out = scripted_rollouts(tmp_path, folder).run(3)
    assert time.monotonic() - t0 < 10 and [rec["round"] for rec in out] == [0]
    assert folder.ended("training")["ended"] == "lost" and folder.ended("training")["noticed_by"] == "sampling"
    done = json.loads((folder.root / "done.json").read_text(encoding="utf-8"))
    assert done["ended"] == "training lost" and folder.ended("sampling")["ended"] == "training lost"
    assert folder.alive("training") is None and folder.alive("sampling") is None and folder.failed is None


@pytest.fixture
def lives(monkeypatch):
    """Each side's hold on its heartbeat (rd._Live) as it is made, so a test can stop one's beats, as a kill does."""
    made = []

    from kilearn_run.rl import sampling, training

    class Recorded(rd._Live):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            made.append(self)

    for side in (sampling, training):  # each side makes its hold where its code is
        monkeypatch.setattr(side, "_Live", Recorded)
    return made


def killed(lives, side, release, gone=None):
    """`side` killed without a word, as kill -9 kills its process: its heartbeat stops as it was (then `gone` is set),
    and the side does nothing more (its thread waits for `release`, then raises)."""
    live = next(live for live in reversed(lives)
                if live.side == side and live._thread is not None and not live._halt.is_set())
    live._halt.set()
    live._thread.join()
    if gone is not None:
        gone.set()
    release.wait()
    raise RuntimeError("the killed side's thread let go")


@pytest.mark.parametrize("dies", ["training", "sampling"])
def test_a_side_killed_without_a_word_stops_the_run_and_it_resumes_with_no_marking_by_hand(tmp_path, lives, dies):
    """Round 2 dies without a word (no FAILED, no ENDED, its heartbeat left as it was): the trainer at its update, or
    the sampler drawing it. The other side finds it lost, STOPs and ends; both sides started again with resume=True
    resume the run, nothing marked by hand, and every round's records are those of the run that never stopped. The
    killed side's thread, let go at the end, writes nothing more: its side is not its own any more."""
    rounds, release, root = 5, threading.Event(), tmp_path / "halves"
    whole, _, errors = both_sides(tmp_path / "whole", Resuming(), rounds=rounds)
    assert errors == []
    curriculum, trainer = Curriculum([Task(i) for i in range(5)], adaptive=True, seed=7), Resuming()
    if dies == "sampling":
        draw = curriculum.draw
        curriculum.draw = lambda n, *, exclude=frozenset(), step=None: (
            killed(lives, "sampling", release) if step == 3 else draw(n, exclude=exclude, step=step))
    else:
        step = trainer.step
        trainer.step = lambda rr, **kw: killed(lives, "training", release) if len(trainer.steps) == 2 else step(rr, **kw)
    folder = rd.Folder(root / "r", poll=0.01, timeout=20, stale=0.5)
    ro, ends, threads = scripted_rollouts(root, folder, curriculum), {}, {}
    runs = {"sampling": lambda: ro.run(rounds),
            "training": lambda: rd.train_rounds(folder, trainer, rounds=rounds, lr=0.1, schedule={"warmup": 1},
                                                keep_train_states=True, log=lambda _: None)}
    for side, run in runs.items():
        def go(side=side, run=run):
            try:
                ends[side] = run()
            except BaseException as exc:  # noqa: BLE001 - the test reads it
                ends[side] = exc

        threads[side] = threading.Thread(target=go, daemon=True)
        threads[side].start()
    other = "training" if dies == "sampling" else "sampling"
    threads[other].join(timeout=15)  # well within the folder's timeout
    assert not threads[other].is_alive() and threads[dies].is_alive()  # the killed side never ends
    lost = folder.ended(dies)
    assert lost["ended"] == "lost" and lost["noticed_by"] == other and folder.alive(dies) is None
    assert folder.stopped and folder.failed is None and rd._last_trained(folder) == 1
    if dies == "sampling":
        assert [rec["round"] for rec in ends["training"]] == [0, 1]
        assert folder.ended("training")["ended"] == "stopped"
    else:
        assert [rec["round"] for rec in ends["sampling"]] == [0, 1, 2]
        assert folder.ended("sampling")["ended"] == "training lost"

    again, trained, errors = both_sides(root, Resuming(), rounds=rounds, resume=True)
    assert errors == [] and ended_after_their_rounds(again)
    assert [rec["round"] for rec in trained] == [2, 3, 4]
    resumed = json.loads((again.root / "resumes" / "001" / "resume.json").read_text(encoding="utf-8"))
    assert resumed["rolled"] is (dies == "training")
    aside = again.root / "resumes" / "001" / "set_aside"
    assert json.loads((aside / f"ENDED.{dies}").read_text(encoding="utf-8"))["ended"] == "lost"
    assert records(again, rounds, root) == records(whole, rounds, tmp_path / "whole")
    before = listing(again)
    release.set()
    threads[dies].join(timeout=10)
    assert isinstance(ends[dies], RuntimeError) and str(ends[dies]) == "the killed side's thread let go"
    assert listing(again) == before and ended_after_their_rounds(again)  # no FAILED, ENDED or heartbeat of its own


def test_a_resume_finds_sides_killed_without_a_word_lost_by_their_heartbeats_with_no_marking_by_hand(tmp_path):
    """Both sides killed without a word, as by a lost machine running both: no ENDED, each heartbeat left as it was.
    A resume waits until each has not changed for the folder's `stale` seconds, marks it lost, and resumes the run;
    a sampling side started at once for the resume may find its side's heartbeat stale first, which comes to the same
    thing."""
    rounds = 5
    whole, _, _ = both_sides(tmp_path / "whole", Resuming(), rounds=rounds)
    folder, _, errors = both_sides(tmp_path / "halves", Resuming(), rounds=rounds, die_drawing=3)
    assert isinstance(errors[0], KeyError)
    dead = {}
    for side in ("training", "sampling"):  # as if both had been killed: no ENDED, their heartbeats as they were
        (folder.root / f"ENDED.{side}").unlink()
        dead[side] = stale_heartbeat(folder, side, token=side[0] * 32)
    trainer = Resuming()
    again, trained, errors = both_sides(tmp_path / "halves", trainer, rounds=rounds, resume=True, stale=0.5)
    assert errors == [] and trainer.resumed == ("001", 2) and [rec["round"] for rec in trained] == [2, 3, 4]
    aside = again.root / "resumes" / "001" / "set_aside"
    for side in ("training", "sampling"):
        lost = json.loads((aside / f"ENDED.{side}").read_text(encoding="utf-8"))
        assert lost["ended"] == "lost" and lost["token"] == dead[side]["token"] and lost["pid"] == 4242
    assert json.loads((aside / "ENDED.training").read_text(encoding="utf-8"))["noticed_by"] == "a resume"
    assert records(again, rounds, tmp_path / "halves") == records(whole, rounds, tmp_path / "whole")


def test_a_resume_started_before_the_other_side_noticed_a_side_killed_without_a_word_waits_for_it(tmp_path, lives):
    """The trainer is killed without a word at round 2, in a run whose sampler would find it lost only after a
    minute. A resume started at once finds it lost by its own look, STOPs the run, waits for the sampler to end there,
    and resumes, rather than refuse a run whose sampler still beats. A sampler started for the resume while the old
    one beats is refused (one process a side); started once the old one has ended, it takes the resume up."""
    rounds, release, root = 5, threading.Event(), tmp_path / "halves"
    whole, _, _ = both_sides(tmp_path / "whole", Resuming(), rounds=rounds)
    folder = rd.Folder(root / "r", poll=0.01, timeout=30, stale=60)
    trainer, ends, gone = Resuming(), {}, threading.Event()
    step = trainer.step
    trainer.step = lambda rr, **kw: (killed(lives, "training", release, gone) if len(trainer.steps) == 2
                                     else step(rr, **kw))

    def side(name, run):
        def go():
            try:
                ends[name] = run()
            except BaseException as exc:  # noqa: BLE001 - the test reads it
                ends[name] = exc

        thread = threading.Thread(target=go, daemon=True)
        thread.start()
        return thread

    train = dict(rounds=rounds, lr=0.1, schedule={"warmup": 1}, keep_train_states=True, log=lambda _: None)
    old = {"sampling": side("sampling", lambda: scripted_rollouts(root, folder).run(rounds)),
           "training": side("training", lambda: rd.train_rounds(folder, trainer, **train))}
    assert gone.wait(10)  # the trainer is killed
    quick = rd.Folder(root / "r", poll=0.01, timeout=30, stale=1)
    resuming = side("resume", lambda: rd.train_rounds(quick, Resuming(), resume=True, **train))
    with pytest.raises(RuntimeError, match="sampling side of .* is held by a process that is running"):
        scripted_rollouts(root, quick).run(rounds, resume=True)
    old["sampling"].join(timeout=15)
    assert not old["sampling"].is_alive() and [rec["round"] for rec in ends["sampling"]] == [0, 1, 2]
    sampling = side("sampling again", lambda: scripted_rollouts(root, quick).run(rounds, resume=True))
    resuming.join(timeout=30)
    sampling.join(timeout=30)
    assert [rec["round"] for rec in ends["resume"]] == [2, 3, 4] and len(ends["sampling again"]) == 2
    aside = quick.root / "resumes" / "001" / "set_aside"
    lost = json.loads((aside / "ENDED.training").read_text(encoding="utf-8"))
    assert lost["ended"] == "lost" and lost["noticed_by"] == "a resume"
    assert json.loads((aside / "ENDED.sampling").read_text(encoding="utf-8"))["ended"] == "training lost"
    assert records(quick, rounds, root) == records(whole, rounds, tmp_path / "whole")
    release.set()
    old["training"].join(timeout=10)
    assert isinstance(ends["training"], RuntimeError) and ended_after_their_rounds(quick)  # it wrote nothing


class Usurped(FakeTrainer):
    """A FakeTrainer during whose first step another process takes the training side's heartbeat (it found this one
    lost, and it is not)."""

    def __init__(self, folder):
        super().__init__()
        self.folder = folder

    def step(self, rr, *, lr, drop_zero=True):
        if not self.steps:
            stale_heartbeat(self.folder, "training", token="o" * 32)
        return super().step(rr, lr=lr, drop_zero=drop_zero)


def test_a_side_whose_heartbeat_another_process_took_stops_at_its_next_round_and_writes_nothing_more(tmp_path):
    folder = rd.Folder(tmp_path / "r", poll=0.01, timeout=20, beat=10, stale=30)  # no beat of its own meanwhile
    for r in range(3):
        rolled(folder, r, [row(r)])
    with pytest.raises(RuntimeError, match="ALIVE.training in .* is no longer this process's"):
        rd.train_rounds(folder, Usurped(folder), rounds=3, lr=0.1, log=lambda _: None)
    assert (folder.round(0) / "TRAINED").exists() and not (folder.round(1) / "TRAINED").exists()
    assert folder.failed is None and not folder.stopped and folder.ended("training") is None
    assert folder.alive("training")["token"] == "o" * 32  # the other process's, left as it was


@dataclass(frozen=True)
class Made:
    id: str
    family: str = "f"
    behavior: str = "b"
    difficulty: str = "easy"


class Harder:
    """An evolver: a task that graduates is followed by a harder one, its id and "+h"."""

    def seen(self, task):
        pass

    def harder(self, curriculum, parent):
        return Made(f"{parent.id}+h", difficulty="hard"), "strictly_harder"

    def replace(self, curriculum, retired):
        return None

    def diagnose(self, curriculum, state, *, step):
        return {"validation_ok": True}

    def summary(self):
        return {}


def evolving_env(hooks):
    """Every try of a task whose id starts with t0 passes (it graduates at once, and its harder task too); t1's are
    mixed. `hooks`: the environment writes and reads its tasks as JSON."""
    def run(task, policy, *, attempt, seed, work_dir):
        calls = [Call(prompt_ids=[1], completion_ids=[2], logprobs=[-0.1], model=policy.model, version=policy.version)]
        return Episode(task=task.id, attempt=attempt, seed=seed, calls=calls,
                       record={"p": task.id.startswith("t0") or attempt % 2 == 0})

    env = scripted_env(None)
    env.run = run
    if hooks:
        env.task_to_json, env.task_from_json = asdict, (lambda data: Made(**data))
    return env


@pytest.mark.parametrize("hooks", [True, False])
def test_the_tasks_a_curriculum_adds_and_its_state_are_kept_each_round(tmp_path, hooks):
    env = evolving_env(hooks)
    cur = Curriculum([Made("t0"), Made("t1")], graduate_after=1, evolver=Harder(), seed=11)
    folder, said = rd.Folder(tmp_path / "r", poll=0.01, timeout=20), []
    ro = rd.Rollouts(folder, GroupSampler(env, cur, group_size=2, groups=2), FakeServer(), name="pol",
                     served_dir=tmp_path / "s", log=said.append)
    thread = threading.Thread(target=lambda: ro.run(2), daemon=True)
    thread.start()
    rd.train_rounds(folder, FakeTrainer(), rounds=2, lr=0.1, log=lambda _: None)
    thread.join(timeout=20)
    groups = [json.loads(line) for r in range(2)
              for line in (folder.round(r) / "groups.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [g["evolved"] for g in groups if g["evolved"]] == ["t0+h", "t0+h+h"]  # one each round
    if hooks:
        assert rd.read_tasks(folder.round(0), env) == [Made("t0+h", difficulty="hard")]
        assert rd.read_tasks(folder.round(1), env) == [Made("t0+h+h", difficulty="hard")]
        assert json.loads((folder.round(0) / "tasks.jsonl").read_text(encoding="utf-8")) == {
            "id": "t0+h", "parent": "t0", "step": 1, "task": asdict(Made("t0+h", difficulty="hard"))}
    else:
        assert not any((folder.round(r) / "tasks.jsonl").exists() for r in range(2))
        assert len([line for line in said if "has no task_to_json" in line]) == 1  # said once, for two rounds
        assert rd.read_tasks(folder.round(2), env) == []
    first = json.loads((folder.round(0) / "curriculum.json").read_text(encoding="utf-8"))
    state = json.loads((folder.round(1) / "curriculum.json").read_text(encoding="utf-8"))
    assert first["order"] == ["t0", "t1", "t0+h"] and state["order"] == ["t0", "t1", "t0+h", "t0+h+h"]
    assert state["states"]["t0+h"]["graduated"] and state["states"]["t0+h+h"]["evolved"]
    assert state["cursor"] == cur._cursor and state == json.loads(json.dumps(cur.state()))
    rng = random.Random()
    rng.setstate((state["rng"][0], tuple(state["rng"][1]), state["rng"][2]))
    assert rng.getstate() == cur._rng.getstate() and rng.random() == random.Random(11).random()


@pytest.mark.parametrize("module", ["rounds", "folder", "resume", "parts", "sampling", "training"])
def test_the_rounds_modules_import_no_torch(module):
    """Each module of the rounds, imported alone in a fresh process, loads no torch: a sampling node need not have it.
    The training side's module is named too, as rounds.py imports it only when one of its names is asked for."""
    code = f"import sys, kilearn_run.rl.{module}; print('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          check=True).stdout.strip() == "False"


def test_a_run_records_its_publish_by_the_names_it_had_before_rounds_was_split(tmp_path):
    """init/run.json records each side's publish by its module and name (groups.described), and a resume refuses a
    record that differs. The default publish and peft_publisher's are recorded as kilearn_run.rl.rounds' names, as
    they were before the module was split, so a run recorded then still resumes."""
    from kilearn_run.rl.groups import described

    ro = rd.Rollouts(rd.Folder(tmp_path / "r"), sampler=None, server=FakeServer(), name="pol",
                     served_dir=tmp_path / "s")
    assert ro.settings()["publish"] == "kilearn_run.rl.rounds._copy_published"
    assert described(rd.peft_publisher()) == "kilearn_run.rl.rounds.peft_publisher.<locals>.publish"
    assert rd.Rollouts.__module__ == "kilearn_run.rl.sampling"  # the class moved; what it records did not


def test_serving_an_adapter_loads_no_torch(tmp_path):
    """The sampling side's own work on an adapter, in a fresh process: its copy and digest (the default publish) and
    the swap to serve it. None of it may load torch, which a sampling node need not have."""
    adapter(tmp_path / "a", b"weights")
    code = (
        "import sys, json\n"
        "from pathlib import Path\n"
        "from kilearn_run.rl import rounds as rd\n"
        "class Server:\n"
        "    base_url = 'http://unused/v1'\n"
        "    def swap(self, name, path, *, previous=None, reset_cache=True):\n"
        "        return [name]\n"
        "root = Path(sys.argv[1])\n"
        "copied = rd._copy_published(root / 'a', root / 'copy')\n"
        "ro = rd.Rollouts(rd.Folder(root / 'r'), sampler=None, server=Server(), name='pol', served_dir=root / 's')\n"
        "served = ro.serve(root / 'a', 0)\n"
        "print(json.dumps([copied['digest'], served['digest'], 'torch' in sys.modules]))\n")
    out = subprocess.run([sys.executable, "-c", code, str(tmp_path)], capture_output=True, text=True, check=True)
    copied, served, torch_loaded = json.loads(out.stdout)
    assert copied == served == rd.tensor_digest(tmp_path / "a") and torch_loaded is False


# ------------------------------------------------------------------------------------------------ a whole run on CPU


@pytest.fixture
def pg_kind():
    from kilearn_run import recipe as rc

    held, held_on = rc.signal_kinds(), dict(rc._TRAINS_ON)
    rc.register_signal_kind("pg", by="kilearn-run-tests")
    yield
    rc._SIGNAL_KINDS.clear()
    rc._SIGNAL_KINDS.update(held)
    rc.SIGNAL_KINDS = tuple(held)
    rc._TRAINS_ON.clear()
    rc._TRAINS_ON.update(held_on)


def run_on_cpu(tmp_path, word_tokenizer, tiny_base, tiny_records, *, rounds, lr, null=False, publish=None,
               soup=None, overlap=True, slow=0.0, early=None, replicas=1, batch=None, updates=1, trainer_kw=None,
               keep_train_states=False):
    """A whole run on CPU (module docstring). Returns the folder, the training log, the trainer's and server's
    log-probability gaps before every update, and the probability of a passing first token, before and after.
    `overlap` is train_rounds'; `slow` delays each try by up to that many seconds (a random wait, the timing only);
    `early`, a list, gets for each part the trainer adds whether its round was not rolled yet. `replicas` > 1 trains
    on that many CPU replicas (kilearn_run.device.replicated); `batch` replaces the recipe's. `updates` and
    `keep_train_states` are train_rounds'; `trainer_kw` goes to the trainer (RLTrainer). The gaps are read before each
    round's first update."""
    import torch
    from kilearn import loop
    from kilearn_run.device import backend_for
    from kilearn_run.serve.vllm import Server
    from kilearn_run.stages.rollout import RLTrainer
    from kilearn_run.testing import adapter_recipe
    from kilearn_run.testing.rl import LocalServer, words_env

    lora = {"kind": "lora", "targets": ["q_proj", "v_proj", "in_proj_qkv", "o_proj", "out_proj", "gate_proj",
                                        "up_proj", "down_proj"], "rank": 8, "alpha": 16.0}
    recipe = adapter_recipe(tmp_path, word_tokenizer, signals=[{"kind": "pg"}], base=str(tiny_base), precision="fp32",
                            base_dtype="fp32", activation_checkpointing=False, params=lora,
                            batch=batch or {"rows": 8, "micro_batches": 1, "seq_len": 64, "positions": 512})
    if replicas > 1:
        from kilearn_run.device.replicated import ReplicatedBackend

        backend = ReplicatedBackend(["cpu"] * replicas)
    else:
        backend = backend_for("torch:cpu")
    trainer = RLTrainer(recipe, backend, records_dir=tiny_records, **(trainer_kw or {}))
    serving = RLTrainer(recipe, backend_for("torch:cpu"), records_dir=tiny_records)  # the server's own copy
    # A target the model can reach: the half of the vocabulary on the positive side of its output matrix's main
    # direction, which one direction of the last hidden state raises together (a random half, such as the even ids,
    # no direction reaches: such a run learns too slowly to test).
    w = trainer.loaded.model.get_output_embeddings().weight.detach().float()
    w = w - w.mean(0)
    side = w @ torch.linalg.svd(w, full_matrices=False).Vh[0]
    passing = sorted(i for i in range(w.shape[0]) if side[i] > side.median())
    env = words_env(max_tokens=1, passing=set(passing))
    if slow:
        import random

        run, timing = env.run, random.Random()

        def slowed(*a, **kw):
            time.sleep(timing.uniform(0.0, slow))
            return run(*a, **kw)

        env.run = slowed
    gaps, begun = [], []
    begin = trainer.begin

    def checked(**kw):  # before each round's first update, the server sampled exactly what the trainer holds
        update = begin(**kw)
        if not kw.get("gated", True):  # a later update of the same round: the trainer has moved since
            return update
        add, finish, held = update.add, update.finish, []
        r = len(begun)
        begun.append(r)

        def add_rows(rows):
            if early is not None:
                early.append(not (folder.round(r) / "ROLLED").exists())
            held.extend(rows)
            return add(rows)

        def made(**k):
            gaps.append(trainer.gap(RoundRows(rows=held, counts={})).get("mean_abs_row_gap"))
            return finish(**k)

        update.add, update.finish = add_rows, made
        return update

    trainer.begin = checked
    local = LocalServer(serving.loaded, recipe.params, word_tokenizer, name="pol")

    def p_pass(name):
        with local.lock:
            local._use(name)
            total = 0.0
            for t in env.tasks():
                ids = torch.tensor([local.render([{"role": "user", "content": t.prompt}])])
                with torch.no_grad():
                    logits = local.loaded.model(input_ids=ids).logits[0, -1].float()
                    total += float(torch.softmax(logits, -1)[passing].sum())
            return total / len(env.tasks())

    try:
        folder = rd.Folder(tmp_path / "rounds", poll=0.02, timeout=120)
        sampler = GroupSampler(env, Curriculum(env.tasks()), group_size=6, groups=4, max_draws=8, workers=4, seed=3,
                               work_dir=tmp_path)
        ro = rd.Rollouts(folder, sampler, Server(local.base_url), name="pol", served_dir=tmp_path / "served",
                         sampling={"temperature": 1.0}, reset_cache=True, publish=publish, log=lambda _: None)
        thread = threading.Thread(target=lambda: ro.run(rounds), daemon=True)
        thread.start()
        log = rd.train_rounds(folder, trainer, rounds=rounds, lr=lr, null=null, refused=(loop.MismatchRefused,),
                              soup_form=soup[0] if soup else "exact", soup_every=soup[1] if soup else None,
                              overlap=overlap, updates=updates, keep_train_states=keep_train_states,
                              log=lambda _: None)
        thread.join(timeout=60)
        before, after = p_pass("pol"), p_pass(ro.served["name"])
    finally:
        local.close()
        if replicas > 1:
            backend.close()
    return folder, log, gaps, local, before, after


def test_a_whole_run_on_cpu_learns(pg_kind, tmp_path, word_tokenizer, tiny_base, tiny_records):
    rounds = 12
    folder, log, gaps, local, before, after = run_on_cpu(tmp_path, word_tokenizer, tiny_base, tiny_records,
                                                         rounds=rounds, lr=0.01)
    done = json.loads((folder.root / "done.json").read_text(encoding="utf-8"))
    assert done["ended"] == "rounds" and done["rounds"] == rounds
    text = (folder.init / "run.json").read_text(encoding="utf-8")
    trainer = json.loads(text)["training"]["trainer"]
    assert trainer["pg_form"] == "masked" and trainer["kl_beta"] == 0.0 and trainer["gate"] is None
    assert trainer["recipe"]["signals"] == [{"kind": "pg"}] and len(trainer["recipe"]["digest"]) == 64
    assert "base" not in trainer["recipe"] and str(tiny_base) not in text and str(tmp_path) not in text
    from kilearn_run.hashing import sha256_file
    from kilearn_run.run.runner import load_train_state

    assert json.loads(text)["training"]["keep_train_states"] is False
    places = [folder.init] + [folder.round(r) for r in range(rounds)]
    # the optimizer's state beside the latest adapter only; every round's hash recorded as it was written
    assert [(d / "train_state.pt").exists() for d in places] == [False] * rounds + [True]
    hashes = [json.loads((d / name).read_text(encoding="utf-8"))["train_state"]
              for d, name in zip(places, ["load.json"] + ["step.json"] * rounds)]
    assert all(h["file"] == "train_state.pt" and len(h["sha256"]) == 64 and h["bytes"] > 0 for h in hashes)
    assert hashes[-1] == {"file": "train_state.pt", **sha256_file(places[-1] / "train_state.pt")}
    state = load_train_state(places[-1])
    record = json.loads((places[-1] / "step.json").read_text(encoding="utf-8"))
    assert list(state) == ["optimizer", "data_position", "step", "quarantined", "run", "next_step", "masters",
                           "reference_start", "gate"]  # the runner's sidecar, then what resumes an RL trainer
    assert state["run"] == str(folder.root) and state["data_position"] is None and state["next_step"] == state["step"]
    assert state["masters"] == {} and state["reference_start"] is None and state["gate"] is None  # fp32, no KL
    assert state["step"] == record["updates"] and state["optimizer"]["state"]
    served = [json.loads((folder.round(r) / "served.json").read_text(encoding="utf-8"))["name"] for r in range(rounds)]
    assert served[0] == "pol-s0000" and served[-1] == f"pol-s{rounds - 1:04d}"
    assert local.resets >= rounds and {q["temperature"] for q in local.requests} == {1.0}
    assert gaps and all(g == pytest.approx(0.0, abs=1e-5) for g in gaps)  # the server sampled what the trainer held
    assert all(rec.get("masked_share") in (0.0, None) for rec in log)  # the trainer's ratio is 1: nothing masked
    assert after > before + 0.03, (before, after)  # it learned to start with a passing token


def test_a_run_on_cpu_soups_what_it_served(pg_kind, tmp_path, word_tokenizer, tiny_base, tiny_records):
    """soup_form "served": the late, mid and early rounds published as bf16 PEFT folders and their A and B averaged,
    exactly as kilearn.peft.soup of those folders does; "factors" of the same rounds, from the trainer's tensors."""
    from kilearn import peft
    from safetensors.torch import load_file

    folder, log, _, _, _, _ = run_on_cpu(tmp_path, word_tokenizer, tiny_base, tiny_records, rounds=4, lr=0.01,
                                         soup=("served", 1))
    soup = json.loads((folder.root / "soup" / "soup.json").read_text(encoding="utf-8"))
    assert soup["form"] == "served" and soup["rounds"] == [3, 2, 1]
    served = [folder.root / "soup" / "served" / f"{r:03d}" for r in (3, 2, 1)]
    peft.soup(served, rd.SOUP_WEIGHTS, tmp_path / "again")
    assert peft.digest(tmp_path / "again" / peft.WEIGHTS_FILE) == soup["digest"] == peft.digest(
        folder.root / "soup" / "peft" / peft.WEIGHTS_FILE)
    assert {str(t.dtype) for t in load_file(str(folder.root / "soup" / "peft" / peft.WEIGHTS_FILE)).values()} == {
        "torch.bfloat16"}


def test_a_null_run_on_cpu_moves_nothing(pg_kind, tmp_path, word_tokenizer, tiny_base, tiny_records):
    """Also served as PEFT folders (peft_publisher), as a real server takes them: in fp32, so nothing is rounded."""
    folder, log, gaps, local, before, after = run_on_cpu(tmp_path, word_tokenizer, tiny_base, tiny_records,
                                                         rounds=3, lr=0.01, null=True,
                                                         publish=rd.peft_publisher(dtype="fp32"))
    assert not (tmp_path / "served" / "step_0000" / "manifest.json").exists()
    assert (tmp_path / "served" / "step_0000" / "adapter_model.safetensors").exists()
    assert after == before
    assert all(json.loads((folder.round(r) / "step.json").read_text(encoding="utf-8"))["null"] is True
               for r in range(3))  # each round's record says it was a null round
    served = [json.loads((folder.round(r) / "served.json").read_text(encoding="utf-8")) for r in range(3)]
    assert {s["name"] for s in served} == {"pol-s0000"}  # the same tensors keep the name they were served under
    unchanged = json.loads((folder.round(2) / "next.json").read_text(encoding="utf-8"))["unchanged_from"]
    assert unchanged.endswith("002/adapter")


TIMING = {"seconds", "memory", "waited", "after_rolled", "swap_s", "load_s", "elapsed"}  # when, not what
PLACE = {"train_state"}  # its file names the run's folder; the optimizer's state in it is compared on its own


def timeless(value):
    """A record without its timings."""
    if isinstance(value, dict):
        return {k: timeless(v) for k, v in value.items() if k not in TIMING | PLACE}
    if isinstance(value, list):
        return [timeless(v) for v in value]
    return value


def records(folder, rounds, root):
    """Every round's records (served, rollout, groups, step, next) without timings, the paths in them under `root`
    relative, and its adapter's tensor digest."""
    def read(path):
        return path.read_text(encoding="utf-8").replace(str(root), "")

    out = []
    for r in range(rounds):
        d = folder.round(r)
        got = {"adapter": rd.tensor_digest(d / "adapter")}
        for name in ("served.json", "rollout.json", "step.json", "next.json"):
            if (d / name).exists():
                got[name] = timeless(json.loads(read(d / name)))
        got["groups"] = [timeless(json.loads(line)) for line in read(d / "groups.jsonl").splitlines() if line]
        out.append(got)
    return out


@pytest.mark.parametrize("replicas", [1, 2])
def test_the_overlap_gives_the_bytes_of_waiting_for_each_whole_round(pg_kind, tmp_path, word_tokenizer, tiny_base,
                                                                     tiny_records, replicas):
    """The same run trained as each group lands, its tries slowed at random so the parts land at other times, and
    trained once each round is rolled: the same adapter tensors every round, the same records but for their timings,
    and the same served policy at the end. The overlapped run did add parts before their round was rolled. On two
    replicas each part's passes are shared out (two of a group's six rows a pass: three passes a part, two to one
    replica and one to the other) and their shares summed at the update: the same, on both replicas."""
    rounds, runs, early = 4, {}, []
    batch = {"rows": 8, "micro_batches": 1, "seq_len": 16, "positions": 18} if replicas > 1 else None
    for overlap in (True, False):
        (tmp_path / str(overlap)).mkdir()
        folder, log, gaps, _, before, after = run_on_cpu(
            tmp_path / str(overlap), word_tokenizer, tiny_base, tiny_records, rounds=rounds, lr=0.01, overlap=overlap,
            slow=0.03 if overlap else 0.0, early=early if overlap else None, replicas=replicas, batch=batch,
            keep_train_states=True)
        runs[overlap] = (records(folder, rounds, tmp_path / str(overlap)), [timeless(rec) for rec in log], gaps,
                         before, after)
    with_overlap, without = runs[True], runs[False]
    assert len(with_overlap[0]) == rounds and with_overlap[0][-1]["step.json"]["updates"] >= 1
    from kilearn_run.hashing import sha256_file
    from kilearn_run.run.runner import load_train_state

    for o in (True, False):  # with keep_train_states, every round's state stays, as its record says
        folder = rd.Folder(tmp_path / str(o) / "rounds")
        assert json.loads((folder.init / "run.json").read_text(encoding="utf-8"))["training"]["keep_train_states"]
        for d, name in [(folder.init, "load.json")] + [(folder.round(r), "step.json") for r in range(rounds)]:
            recorded = json.loads((d / name).read_text(encoding="utf-8"))["train_state"]
            assert recorded == {"file": "train_state.pt", **sha256_file(d / "train_state.pt")}, d
        assert not load_train_state(folder.init)["optimizer"]["state"]  # none before the first update

    def same(a, b):
        if isinstance(a, dict):
            return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
        if isinstance(a, (list, tuple)):
            return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
        return bool((a == b).all()) if hasattr(a, "dtype") else a == b

    for r in range(rounds):  # the optimizer's state after each round: the same, bit for bit
        a, b = (load_train_state(tmp_path / str(o) / "rounds" / f"{r:03d}")["optimizer"] for o in (True, False))
        assert a["state"] and same(a, b), r
    assert all(rec["step.json"]["streamed"] for rec in with_overlap[0])  # made part by part, not stepped at the end
    assert with_overlap[0] == without[0] and with_overlap[1] == without[1]
    assert with_overlap[2:] == without[2:]  # the gaps before each update, and what the served policy passes
    assert sum(early) >= rounds  # parts trained while their round was still sampled
    if replicas > 1:
        assert all(rec["step.json"]["forward_passes"] == 3 * rec["step.json"]["parts"] for rec in with_overlap[0])
    for r, rec in enumerate(with_overlap[0]):  # each group that trains is one part, in draw order
        trains = [g["task"] for g in rec["groups"] if g["status"] == "mixed"]
        assert rec["rollout.json"]["parts"] == rec["step.json"]["parts"] == len(trains), r



@pytest.mark.parametrize("aggregation", ["token", "constant"])
def test_a_run_on_cpu_with_two_updates_a_round_bounds_the_second_by_its_clip(pg_kind, tmp_path, word_tokenizer,
                                                                             tiny_base, tiny_records, aggregation):
    """updates=2 in the ppo form, with a gate whose calibrated bounds are tight. Each round's second update starts
    where the first left the trainer, away from what the sampler served: its mismatch is that move, past the gate's
    bounds, and it is made anyway (ungated), with the clip taking out tokens where the move is large; the first
    update's clip takes none. The next round samples the adapter after both: its first update measures no mismatch,
    and its gate passes it. The run learns. Part by part (token aggregation) and stepped at the end (constant)."""
    from kilearn import signals as ks

    gate = ks.MismatchGate(floors=(1e-5, 1e-5, 1e-5))
    folder, log, gaps, local, before, after = run_on_cpu(
        tmp_path, word_tokenizer, tiny_base, tiny_records, rounds=8, lr=0.05, updates=2,
        trainer_kw={"pg_form": "ppo", "pg_band": (0.8, 1.28), "gate": gate, "aggregation": aggregation})
    calibrated = log[0]["gate_calibrated"]
    assert calibrated["std"] < 1e-4 and all(rec["gate"] == calibrated for rec in log[1:])
    assert all(len(rec["again"]) == 1 and rec["streamed"] == (aggregation == "token") for rec in log)
    assert gaps and all(g == pytest.approx(0.0, abs=1e-5) for g in gaps)  # each round served what the trainer held
    assert all(rec["mismatch"]["delta_std"] < 1e-5 and rec["masked_share"] == 0.0 for rec in log)
    later = [rec["again"][0] for rec in log]
    assert all("gate" not in a and "gate_calibrated" not in a for a in later)
    assert all(a["mismatch"]["delta_std"] > calibrated["std"] for a in later)  # a gated second update was refused
    assert any(a["masked_share"] > 0 for a in later) and all(a["masked_share"] < 0.5 for a in later)
    assert after > before + 0.03, (before, after)
    from kilearn_run.run.runner import load_train_state

    assert json.loads((folder.init / "run.json").read_text(encoding="utf-8"))["training"]["updates"] == 2
    places = [folder.init] + [folder.round(r) for r in range(8)]
    assert [d.name for d in places if (d / "train_state.pt").exists()] == ["007"]  # the latest only
    state = load_train_state(folder.round(7))  # saved after the round's second update: every step made
    assert state["step"] == log[-1]["again"][-1]["step"] + 1 == sum(1 + len(rec["again"]) for rec in log) == 16


def cpu_recipe(root, word_tokenizer, tiny_base, *, bf16, replicas):
    """run_on_cpu's recipe under `root`; with `bf16`, on a base held in bf16 (its A and B train as fp32 masters and
    are written in bf16)."""
    from kilearn_run.testing import adapter_recipe

    lora = {"kind": "lora", "targets": ["q_proj", "v_proj", "in_proj_qkv", "o_proj", "out_proj", "gate_proj",
                                        "up_proj", "down_proj"], "rank": 8, "alpha": 16.0}
    batch = ({"rows": 8, "micro_batches": 1, "seq_len": 16, "positions": 18} if replicas > 1
             else {"rows": 8, "micro_batches": 1, "seq_len": 64, "positions": 512})
    dtype = {} if bf16 else {"base": str(tiny_base), "precision": "fp32", "base_dtype": "fp32"}
    return adapter_recipe(root, word_tokenizer, signals=[{"kind": "pg"}], activation_checkpointing=False, params=lora,
                          batch=batch, **dtype)


def cpu_sides(root, recipe, word_tokenizer, tiny_records, *, rounds, resume=False, dies=None, at=2, replicas=1,
              trainer_kw=None):
    """One run of run_on_cpu's in root/rounds, each side built afresh, as a process started again builds it: a
    trainer (on `replicas` CPU replicas), a server of its own, an adaptive curriculum. `dies` ("training" or
    "sampling") makes round `at` die: the trainer at its update, once the round is rolled, or the sampler drawing it."""
    import torch
    from kilearn import loop
    from kilearn_run.device import backend_for
    from kilearn_run.serve.vllm import Server
    from kilearn_run.stages.rollout import RLTrainer
    from kilearn_run.testing.rl import LocalServer, words_env

    if replicas > 1:
        from kilearn_run.device.replicated import ReplicatedBackend

        backend = ReplicatedBackend(["cpu"] * replicas)
    else:
        backend = backend_for("torch:cpu")
    trainer = RLTrainer(recipe, backend, records_dir=tiny_records, **(trainer_kw or {}))
    serving = RLTrainer(recipe, backend_for("torch:cpu"), records_dir=tiny_records)
    w = trainer.loaded.model.get_output_embeddings().weight.detach().float()  # run_on_cpu's reachable target
    w = w - w.mean(0)
    side = w @ torch.linalg.svd(w, full_matrices=False).Vh[0]
    env = words_env(max_tokens=1, passing={i for i in range(w.shape[0]) if side[i] > side.median()})
    curriculum = Curriculum(env.tasks(), adaptive=True, seed=5)
    if dies == "sampling":
        real = curriculum.draw

        def draw(n, *, exclude=frozenset(), step=None):
            if step == at + 1:
                raise KeyError("the task store went away")
            return real(n, exclude=exclude, step=step)

        curriculum.draw = draw
    if dies == "training":
        begin, begun = trainer.begin, []

        def dying(**kw):
            update = begin(**kw)
            begun.append(kw)
            if len(begun) == at + 1:
                def finish(**k):
                    raise RuntimeError("the trainer's device went away")

                update.finish = finish
            return update

        trainer.begin = dying
    local = LocalServer(serving.loaded, recipe.params, word_tokenizer, name="pol")
    try:
        folder = rd.Folder(root / "rounds", poll=0.02, timeout=120)
        sampler = GroupSampler(env, curriculum, group_size=6, groups=4, max_draws=8, workers=4, seed=3,
                               work_dir=root)
        ro = rd.Rollouts(folder, sampler, Server(local.base_url), name="pol", served_dir=root / "served",
                         sampling={"temperature": 1.0}, reset_cache=True, log=lambda _: None)
        thread = threading.Thread(target=lambda: ro.run(rounds, resume=resume), daemon=True)
        thread.start()
        try:
            trained = rd.train_rounds(folder, trainer, rounds=rounds, lr=0.01, refused=(loop.MismatchRefused,),
                                      keep_train_states=True, resume=resume, log=lambda _: None)
        except RuntimeError as exc:
            trained = exc
        thread.join(timeout=60)
        assert not thread.is_alive()
    finally:
        local.close()
        if replicas > 1:
            backend.close()
    return folder, trained, local


@pytest.mark.parametrize("dies, replicas", [("training", 1), ("sampling", 1), ("training", 2)])
def test_a_run_on_cpu_that_died_and_resumed_gives_the_bytes_of_one_that_never_stopped(
        pg_kind, tmp_path, word_tokenizer, tiny_base, tiny_records, dies, replicas):
    """kilearn's trainer and the vLLM stand-in, a KL against the start and a gate that calibrates: round 2 dies (the
    trainer at its update, or the sampler drawing it), then both sides are started again with resume=True, on a new
    trainer (its adapter, optimizer state, step counts, KL reference and gate taken back), a new server (the policy
    served again under its name) and a new curriculum (taken back). Every round's adapter, records and optimizer state
    are those of the run that never stopped, to the bit; on two replicas too, each taking the state back. (The
    masters a base held in bf16 adds: test_a_trainer_resumed_on_a_bf16_base_...)"""
    bf16 = False
    from kilearn import signals as ks
    from kilearn_run.run.runner import load_train_state

    rounds = 5
    kw = {"kl_beta": 0.05, "kl_against": "start", "gate": ks.MismatchGate(floors=(1e-5, 1e-5, 1e-5))}
    folders = {}
    for name in ("whole", "halves"):
        root = tmp_path / name
        root.mkdir()
        recipe = cpu_recipe(root, word_tokenizer, tiny_base, bf16=bf16, replicas=replicas)
        folder, trained, _ = cpu_sides(root, recipe, word_tokenizer, tiny_records, rounds=rounds, replicas=replicas,
                                       trainer_kw=kw, dies=None if name == "whole" else dies)
        if name == "halves":
            assert folder.failed.startswith(dies) and rd._last_trained(folder) == 1
            folder, trained, local = cpu_sides(root, recipe, word_tokenizer, tiny_records, rounds=rounds,
                                               replicas=replicas, trainer_kw=kw, resume=True)
            assert folder.failed is None and [rec["round"] for rec in trained] == [2, 3, 4]
            resumed = json.loads((folder.root / "resumes" / "001" / "resume.json").read_text(encoding="utf-8"))
            assert resumed["rolled"] is (dies == "training") and resumed["trainer"]["state"]["step"] == 2
            assert resumed["trainer"]["state"]["masters"] == (32 if bf16 else 0)  # A and B of 16 modules
            served = json.loads((folder.round(1) / "next.json").read_text(encoding="utf-8"))["name"]
            assert {q["model"] for q in local.requests} == {served, "pol-s0002", "pol-s0003", "pol-s0004"} - (
                {served} if dies == "training" else set())  # round 2 kept: sampled before the resume
        folders[name] = folder
    whole, again = folders["whole"], folders["halves"]
    log = [json.loads((whole.round(r) / "step.json").read_text(encoding="utf-8")) for r in range(rounds)]
    assert "gate_calibrated" in log[0] and all(rec["gate"] == log[0]["gate_calibrated"] for rec in log[1:])
    assert all(rec.get("kl") is not None for rec in log)
    assert records(again, rounds, tmp_path / "halves") == records(whole, rounds, tmp_path / "whole")

    def same(a, b):
        if isinstance(a, dict):
            return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
        if isinstance(a, (list, tuple)):
            return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
        return bool((a == b).all()) if hasattr(a, "dtype") else a == b

    for r in range(rounds):  # what resumes each round, the same to the bit but for the folder it names
        a, b = (load_train_state(f.round(r)) for f in (again, whole))
        assert a.pop("run") != b.pop("run") and same(a, b), r
        assert a["optimizer"]["state"] and a["step"] == r + 1 and (len(a["masters"]) == 32) is bf16


def test_a_trainer_resumed_on_a_bf16_base_makes_the_steps_it_would_have_made(pg_kind, tmp_path, word_tokenizer,
                                                                              tiny_base, tiny_records):
    """On a base held in bf16 the adapter is written in bf16 and its A and B train as fp32 masters: a trainer that
    takes back a saved adapter and state (`RLTrainer.resume`) makes the next steps the trainer that saved them makes,
    to the bit. Taking back the adapter alone (a fresh optimizer), or the state without its masters (training on from
    the adapter's rounding), does not."""
    import torch
    from kilearn import adapters as ka
    from kilearn_run.device import backend_for
    from kilearn_run.stages.rollout import RLTrainer

    recipe = cpu_recipe(tmp_path, word_tokenizer, tiny_base, bf16=True, replicas=1)
    rng = random.Random(0)
    rows = RoundRows(rows=[Row(ids=[rng.randrange(1, 200) for _ in range(12)], sampled=[False] * 4 + [True] * 8,
                               sampler_logprobs=[-1.0] * 8, group=f"g{i}", reward=1.0, episode=i, advantage=1.0)
                           for i in range(8)], counts={})

    def trainer():
        return RLTrainer(recipe, backend_for("torch:cpu"), records_dir=tiny_records)

    def masters(t):
        return {n: v.detach().clone() for n, v in ka.adapter_state(t.loaded.model).items()}

    saved = trainer()
    saved.sft(rows, lr=0.05, epochs=2, rows_per_step=4, seed=1)
    saved.save(tmp_path / "adapter")
    saved.save_state(tmp_path / "state.pt", run=tmp_path)
    state = torch.load(tmp_path / "state.pt", weights_only=True)
    assert state["masters"] and {t.dtype for t in state["masters"].values()} == {torch.float32}
    assert state["next_step"] == 4 and state["step"] == 0 and state["reference_start"] is None
    torch.save({**state, "masters": {}}, tmp_path / "no-masters.pt")
    torch.save({k: v for k, v in state.items() if k not in ("masters", "gate")}, tmp_path / "earlier.pt")
    refused = trainer()
    fresh = masters(refused)
    with pytest.raises(ValueError, match=r"saved by an earlier kilearn-run that kept no \['masters', 'gate'\]"):
        refused.resume(tmp_path / "adapter", tmp_path / "earlier.pt")  # its masters would be the adapter's rounding
    assert all(torch.equal(v, fresh[n]) for n, v in masters(refused).items())  # refused before anything moved
    assert refused.session.run.next_step == 0 and not refused.session.optimizer.state
    saved.sft(rows, lr=0.05, epochs=1, rows_per_step=4, seed=2)
    want = masters(saved)
    for path, same in ((tmp_path / "state.pt", True), (None, False), (tmp_path / "no-masters.pt", False)):
        again = trainer()
        record = again.resume(tmp_path / "adapter", path)
        assert record["state"] is None if path is None else record["state"]["next_step"] == 4
        again.sft(rows, lr=0.05, epochs=1, rows_per_step=4, seed=2)
        got = masters(again)
        assert all(torch.equal(got[n], want[n]) for n in want) is same, path
