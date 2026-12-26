"""T0: RL rounds over a rounds folder (`kilearn_run.rl.rounds`): its parts with fakes, then a whole run on CPU (the tiny
model served by a vLLM stand-in, the toy words environment, kilearn's trainer) that must learn."""

from __future__ import annotations

import importlib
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
from kilearn.testing import patched

from kilearn_run.envs import Episode
from kilearn_run.rl import rounds as rd
from kilearn_run.rl.curriculum import Curriculum
from kilearn_run.rl.groups import GroupSampler
from kilearn_run.rl.rows import RoundRows, Row
from kilearn_run.serve import Call
from kilearn_run.testing.rl import (FakeServer, FakeTrainer, Refused, ScriptedTask, WordsRun, both_sides, fake_adapter,
                                    scripted_env, scripted_rollouts, words_recipe)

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


def test_tensor_digest_reads_the_tensors_only(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for d, step in ((a, 1), (b, 2)):
        fake_adapter(d, b"same weights", step)  # the header's notes differ
        (d / "manifest.json").write_text(json.dumps({"step": step}), encoding="utf-8")
    assert rd.tensor_digest(a) == rd.tensor_digest(b)
    fake_adapter(b, b"other weights")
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


def test_serving_names_steps_keeps_unchanged_tensors_and_prunes_old_copies(tmp_path):
    server = FakeServer()
    ro = rd.Rollouts(rd.Folder(tmp_path / "r"), sampler=None, server=server, name="pol", served_dir=tmp_path / "s",
                     reset_cache=True, keep=2)
    first = ro.serve(fake_adapter(tmp_path / "a0", b"w0"), 0)
    assert first["name"] == "pol-s0000" and server.swaps == [("pol-s0000", "pol", True)]
    same = ro.serve(fake_adapter(tmp_path / "a1", b"w0"), 1)
    assert same["name"] == "pol-s0000" and same["unchanged_from"].endswith("a1") and len(server.swaps) == 1
    assert not (tmp_path / "s" / "step_0001").exists()
    ro.serve(fake_adapter(tmp_path / "a2", b"w2"), 2)
    ro.serve(fake_adapter(tmp_path / "a3", b"w3"), 3)
    assert server.swaps[-1] == ("pol-s0003", "pol-s0002", True)
    assert sorted(p.name for p in (tmp_path / "s").iterdir()) == ["step_0002", "step_0003"]
    assert ro.policy().version == f"pol-s0003@{ro.served['digest'][:12]}"


def test_a_corrupt_round_is_refused_before_any_row_is_written(tmp_path):
    def calls(policy, attempt):  # one completion token too many for its log-probabilities
        return [Call(prompt_ids=[1], completion_ids=[2, 3] if attempt == 1 else [2], logprobs=[-0.1],
                     model=policy.model, version=policy.version)]

    folder = rd.Folder(tmp_path / "r", poll=0.01, timeout=5)
    sampler = GroupSampler(scripted_env(calls), Curriculum([ScriptedTask(0), ScriptedTask(1)]), group_size=2, groups=2)
    ro = rd.Rollouts(folder, sampler, FakeServer(), name="pol", served_dir=tmp_path / "s", log=lambda _: None)
    fake_adapter(folder.init / "adapter", b"w0")
    (folder.init / "TRAINED").touch()
    out = ro.run(3)
    d = folder.round(0)
    assert len(out) == 1 and out[0]["corrupt"] == ["t0#1: {'mismatch': 1}"]
    assert (d / "REFUSED").exists() and folder.stopped and not (d / "ROLLED").exists()
    assert not (d / "rows.jsonl").exists() and not (d / "parts").exists()
    assert json.loads((folder.root / "done.json").read_text(encoding="utf-8"))["ended"] == "round 0 corrupt"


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
    from kilearn_run.rl.trainer import RLTrainer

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
    tr.recipe = rc.from_dict(variant(optimizer__weight_decay=0.01, batch__positions=64))
    folder = rd.Folder(tmp_path / "null", poll=0.01, timeout=5)
    rolled(folder, 0, [row(0)])
    with pytest.raises(ValueError, match=r"weight decay \(0.01\).*optimizer.weight_decay 0"):
        rd.train_rounds(folder, tr, rounds=1, lr=0.1, null=True, log=lambda _: None)
    assert not folder.init.exists() and not tr.steps and not folder.stopped
    folder = rd.Folder(tmp_path / "trained", poll=0.01, timeout=5)
    rolled(folder, 0, [row(0)])
    rd.train_rounds(folder, tr, rounds=1, lr=0.1, log=lambda _: None)
    assert len(tr.steps) == 1


def test_a_trainer_whose_recipe_has_no_positions_budget_is_refused_before_anything_is_written(tmp_path):
    """A round's rows are packed by the recipe's batch.positions, which a recipe may leave null: refused before the
    run starts, not as a TypeError at round 0's second row, after the sampler has served it. The same trainer with a
    budget trains."""
    from kilearn_run import recipe as rc
    from kilearn_run.testing import variant

    tr = FakeTrainer()
    tr.recipe = rc.from_dict(variant(batch__positions=None))
    folder = rd.Folder(tmp_path / "none", poll=0.01, timeout=5)
    rolled(folder, 0, [row(0)])
    with pytest.raises(ValueError, match=r"recipe's batch.positions .* has it null: give batch.positions a number"):
        rd.train_rounds(folder, tr, rounds=1, lr=0.1, log=lambda _: None)
    assert not folder.init.exists() and not tr.steps and not folder.stopped
    tr.recipe = rc.from_dict(variant(batch__positions=64))
    folder = rd.Folder(tmp_path / "budget", poll=0.01, timeout=5)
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

    return GroupSampler(scripted_env(calls), Curriculum([ScriptedTask(0), ScriptedTask(1)]), group_size=2, groups=2, **kw)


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
    fake_adapter(folder.init / "adapter", b"w0")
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

    curriculum = Curriculum([ScriptedTask(0), ScriptedTask(1)])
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
    real = Curriculum([ScriptedTask(0), ScriptedTask(1)])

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


def test_a_part_whose_routing_is_not_visible_yet_is_waited_for_and_never_read_without_it(tmp_path):
    """A part's routing is renamed into place before its rows, but a file system shared between hosts may show the
    rows first. Its rows name their tables, so the training side waits for the npz with the folder's poll and
    timeout, and a direct read refuses, instead of training the part without the sampler's routing. A part written
    before rows named their tables reads as it did."""
    folder = rd.Folder(tmp_path, poll=0.02, timeout=0.3)
    d = folder.round(0)
    rd.write_part(d, 0, [row(0, True), row(1)])
    npz, held = d / "parts" / "000.npz", tmp_path / "held.npz"
    os.replace(npz, held)  # the rows visible, their routing not yet
    with pytest.raises(FileNotFoundError, match=r"rows \[0\] carry routing, and .*000.npz is not there"):
        rd.read_part(d, 0)
    rd._write_json(d / "rollout.json", {"policy": "pol-s0000", "parts": 1, "row_counts": {}})
    (d / "ROLLED").touch()
    late = threading.Timer(0.1, lambda: os.replace(held, npz))
    late.start()
    parts = rd.RoundParts(folder, 0)
    got = list(parts)
    late.join()
    assert [r.routing is None for r in got[0]] == [False, True] and parts.waited >= 0.05
    assert got[0][0].routing.tolist() == [[[0, 1]], [[2, 3]]]
    os.replace(npz, held)
    parts, raised = rd.RoundParts(folder, 0), []

    def read():
        try:
            list(parts)
        except TimeoutError as exc:
            raised.append(str(exc))

    reader = threading.Thread(target=read, daemon=True)  # bounded: a reader that never gives up fails, not hangs
    reader.start()
    reader.join(timeout=10)
    assert raised == ["round 0: part 0's rows carry routing, and its npz not there after 0 s"]
    jsonl = d / "parts" / "000.jsonl"  # as written before rows named their tables: row i's "r{i}", when it is there
    lines = [json.loads(line) for line in jsonl.read_text(encoding="utf-8").splitlines()]
    jsonl.write_text("".join(json.dumps({k: v for k, v in line.items() if k != "routing"}) + "\n" for line in lines),
                     encoding="utf-8")
    assert [r.routing for r in rd.read_part(d, 0)] == [None, None]
    os.replace(held, npz)
    assert rd.read_part(d, 0)[0].routing.tolist() == [[[0, 1]], [[2, 3]]]


def test_each_side_records_its_settings_and_refuses_a_folder_holding_its_own_earlier_rounds(tmp_path):
    from functools import partial

    from kilearn_run.rl.groups import drgrpo

    def calls(policy, attempt):
        return [Call(prompt_ids=[1], completion_ids=[2], logprobs=[-0.1], model=policy.model, version=policy.version)]

    def sampling(folder, **kw):
        sampler = GroupSampler(scripted_env(calls), Curriculum([ScriptedTask(0), ScriptedTask(1)], seed=5), group_size=2, groups=2,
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
    assert run["schema"] == "kilearn.rl.run/1"
    assert set(run) == {"schema", "training", "sampling", "environment", "backend", "server"}
    assert set(run["environment"]) == {"training", "sampling"} and run["environment"]["training"]["python"]
    assert run["backend"] is None and run["server"] == {"info": None, "startup": None}  # neither says what it is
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


class SlowSoup(Keeping):
    """A Keeping trainer whose soup takes `delay` seconds, as a real trainer's does (three adapters read, averaged)."""

    def __init__(self, delay):
        super().__init__()
        self.delay = delay

    def soup(self, sources, weights, out, *, form="exact"):
        time.sleep(self.delay)
        return super().soup(sources, weights, out, form=form)


def test_the_soup_comes_after_the_sampling_sides_stop_and_wait_soup_waits_for_it(tmp_path):
    """The training side soups once its last round is trained, after the sampling side has ended after all its rounds
    and STOPped the run. `Folder.wait` ends at that STOP, before the soup is there; `Folder.wait_soup` waits on and
    gives soup.json's record."""
    folder = rd.Folder(tmp_path / "r", poll=0.01, timeout=30)
    ro, got = scripted_rollouts(tmp_path, folder), {}

    def sampling():
        ro.run(3)
        got["stopped"] = folder.stopped
        got["wait"] = folder.wait(folder.root / "soup" / "soup.json")
        got["soup"] = folder.wait_soup()

    thread = threading.Thread(target=sampling, daemon=True)
    thread.start()
    rd.train_rounds(folder, SlowSoup(1.0), rounds=3, lr=0.1, soup_every=1, log=lambda _: None)
    thread.join(timeout=30)
    assert not thread.is_alive() and ended_after_their_rounds(folder)
    assert got["stopped"] and got["wait"] is None  # its own STOP, and no soup yet: what `wait` gives
    soup = json.loads((folder.root / "soup" / "soup.json").read_text(encoding="utf-8"))
    assert got["soup"] == soup and soup["rounds"] == [2, 1, 0] and (folder.root / "soup" / "adapter").is_dir()


def test_the_soup_is_waited_for_until_the_training_side_writes_it_or_ends_without_it(tmp_path):
    """`Folder.wait_soup`: a STOP alone never ends it. A training side that ended after all its rounds wrote its soup
    first; another host may see the soup after ENDED.training (two folders, refreshed apart), so the wait goes on for
    it, up to the folder's timeout. Any other end, a FAILED, or training settings that ask for no soup end it at once:
    None."""
    def run_folder(name, soup_every=1, timeout=60.0):
        f = rd.Folder(tmp_path / name, poll=0.01, timeout=timeout)
        rd._write_json(f.init / "run.json", {"schema": rd.RUN_SCHEMA, "training": {"soup_every": soup_every}})
        return f

    folder = run_folder("late", timeout=5)
    folder.mark_ended("training", "rounds", trained=3)
    folder.stop()
    late = threading.Timer(0.3, rd._write_json, (folder.root / "soup" / "soup.json", {"rounds": [2, 1, 0]}))
    t0 = time.monotonic()
    late.start()
    assert folder.wait_soup() == {"rounds": [2, 1, 0]} and time.monotonic() - t0 >= 0.3
    never = run_folder("never", timeout=0.2)
    never.mark_ended("training", "rounds", trained=3)
    never.stop()
    with pytest.raises(TimeoutError, match=r"though the training side ended after all its rounds \(ENDED.training\)"):
        never.wait_soup()
    for how in ("stopped", "refused", "failed", "lost"):
        f = run_folder(how)
        f.mark_ended("training", how)
        f.stop()
        t0 = time.monotonic()
        assert f.wait_soup() is None and time.monotonic() - t0 < 1
    died = run_folder("died")
    died.fail("training", RuntimeError("the device went away"))
    assert died.wait_soup() is None
    unasked = run_folder("unasked", soup_every=None)
    unasked.stop()
    assert unasked.wait_soup() is None


def test_a_training_side_killed_while_it_soups_is_marked_lost_and_the_soup_wait_ends(tmp_path):
    """A training side killed without a word while it soups writes no soup and no ENDED.training, and no heartbeat
    thread of the sampling side looks at it any more (that side has ended). `Folder.wait_soup` finds it lost once its
    heartbeat has not changed for the folder's `stale` seconds, marks it so, and ends: None, long before the timeout."""
    folder = rd.Folder(tmp_path / "r", poll=0.01, timeout=20, stale=1)
    rd._write_json(folder.init / "run.json", {"schema": rd.RUN_SCHEMA, "training": {"soup_every": 1}})
    folder.stop()  # the sampling side's, as it ended after all its rounds
    dead = stale_heartbeat(folder, "training")
    said, t0 = [], time.monotonic()
    assert folder.wait_soup(log=said.append) is None and time.monotonic() - t0 < 10
    lost = folder.ended("training")
    assert lost["ended"] == "lost" and lost["noticed_by"] == "sampling" and lost["token"] == dead["token"]
    assert folder.alive("training") is None and not (folder.root / "soup").exists()
    assert any(line.startswith("the training side is lost: pid 4242 on elsewhere") for line in said)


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
        "startup": "what the server was started with: recorded beside the settings (init/run.json's \"server\"), "
                   "never compared, as a resume may start the server again",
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


WINDOWED = ("dropped_groups", "dropped_tries", "dropped_ms")  # the counts only a draw window's rounds have


def windowless(recs):
    """`records` without the counts a draw window adds to rollout.json."""
    return [{**rec, "rollout.json": {k: v for k, v in rec["rollout.json"].items() if k not in WINDOWED}}
            for rec in recs]


@pytest.mark.parametrize("window", [False, True])
def test_a_run_recorded_before_the_draw_window_resumes_with_waves_and_one_recorded_with_it_with_its_window(tmp_path,
                                                                                                            window):
    """A run recorded before the draw window existed: its sampler's settings have no "window", as a waved sampler's
    still have none. Its sampling side dies drawing round 2. A sampling side that draws in a window is refused before
    it writes anything, and one that draws in waves resumes it into the rounds of a run that never stopped. A run
    recorded with a window (2 x 8 workers tries ahead) is refused waves, and resumes with its window."""
    rounds, kw, other = 5, {"max_draws": 4}, {"max_draws": 4, "window": not window}
    kw["window"] = window
    whole, _, errors = both_sides(tmp_path / "whole", Resuming(), rounds=rounds, sampler_kw=kw)
    assert errors == []
    root = tmp_path / "halves"
    halves, _, errors = both_sides(root, Resuming(), rounds=rounds, die_drawing=3, sampler_kw=kw)
    assert isinstance(errors[0], KeyError) and halves.failed.startswith("sampling")
    sampler = json.loads((halves.init / "run.json").read_text(encoding="utf-8"))["sampling"]["sampler"]
    assert sampler.get("window", "none") == ({"ahead": 16} if window else "none")
    before = sorted(p.relative_to(root).as_posix() for p in root.rglob("*"))
    with pytest.raises(ValueError, match=r"sampling settings differ from init/run.json's: \['sampler'\]"):
        scripted_rollouts(root, halves, sampler_kw=other).run(rounds, resume=True)
    assert sorted(p.relative_to(root).as_posix() for p in root.rglob("*")) == before  # nothing written
    again, trained, errors = both_sides(root, Resuming(), rounds=rounds, resume=True, sampler_kw=kw)
    assert errors == [] and ended_after_their_rounds(again) and [rec["round"] for rec in trained] == [2, 3, 4]
    got, wanted = records(again, rounds, root), records(whole, rounds, tmp_path / "whole")
    assert all((WINDOWED[0] in rec["rollout.json"]) is window for rec in got)
    assert windowless(got) == windowless(wanted)
    assert [rec["rollout.json"].get("dropped_groups") for rec in got] == [rec["rollout.json"].get(
        "dropped_groups") for rec in wanted]


def test_a_window_that_draws_no_task_ahead_gives_the_rounds_of_waves(tmp_path):
    """Every group of the scripted environment is mixed, so the first two tasks a round draws are all it keeps. A
    window with fewer tries ahead than a group has draws no task ahead: each round draws, keeps and trains what waves
    do (the same parts in the same order, the same steps, the same records but for the window's counts), at every
    round of a run. With its default 2 x workers tries ahead it draws two tasks more each round and drops them: its
    first round's parts and records are those of waves still, but the curriculum is told of the tasks drawn ahead."""
    rounds, runs = 4, {}
    for name, kw in (("waves", {}), ("no_ahead", {"window": True, "ahead": 1}), ("window", {"window": True})):
        trainer = FakeTrainer()
        folder, trained, errors = both_sides(tmp_path / name, trainer, rounds=rounds,
                                             sampler_kw={"max_draws": 4, **kw})
        assert errors == [] and len(trained) == rounds and ended_after_their_rounds(folder)
        runs[name] = (trainer.parts, trainer.steps, records(folder, rounds, tmp_path / name))
    waves, no_ahead, window = runs["waves"], runs["no_ahead"], runs["window"]
    assert [rec["rollout.json"]["draws"] for rec in waves[2]] == [2] * rounds
    assert [rec["rollout.json"]["dropped_groups"] for rec in no_ahead[2]] == [0] * rounds
    assert no_ahead[:2] == waves[:2] and windowless(no_ahead[2]) == windowless(waves[2])
    assert [rec["rollout.json"]["draws"] for rec in window[2]] == [4] * rounds
    assert window[0][0] == waves[0][0] and window[1][0] == waves[1][0]  # the first round's parts and step
    first = windowless(window[2])[0]
    assert {**first, "rollout.json": {**first["rollout.json"], "draws": 2}} == windowless(waves[2])[0]


@pytest.mark.parametrize("marker", ["SAVED", "TRAINED"])
def test_the_sampling_side_serves_a_rounds_adapter_at_its_adapter_marker_or_at_trained_where_it_has_none(tmp_path,
                                                                                                        marker):
    """A training side played by hand marks each round's adapter with `marker` alone. The sampling side serves it at
    SAVED, though the round is never TRAINED, and at TRAINED, as from a training side that writes no SAVED (one
    from before it): each round's adapter, served as the next round's policy."""
    folder = rd.Folder(tmp_path / "r", poll=0.01, timeout=5)
    server, errors = FakeServer(), []
    ro = rd.Rollouts(folder, mixed_sampler(), server, name="pol", served_dir=tmp_path / "s", log=lambda _: None)

    def run():
        try:
            ro.run(2)
        except Exception as exc:  # noqa: BLE001 - read below
            errors.append(exc)

    fake_adapter(folder.init / "adapter", b"w0")
    (folder.init / "TRAINED").touch()
    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    for r in range(2):
        assert folder.wait(folder.round(r) / "ROLLED") is not None
        fake_adapter(folder.round(r) / "adapter", f"w{r + 1}".encode())
        (folder.round(r) / marker).touch()
    thread.join(timeout=10)
    assert not thread.is_alive() and errors == []
    assert [name for name, _, _ in server.swaps] == ["pol-s0000", "pol-s0001", "pol-s0002"]
    nexts = [json.loads((folder.round(r) / "next.json").read_text(encoding="utf-8")) for r in range(2)]
    assert [(n["name"], n["from"]) for n in nexts] == [(f"pol-s{r + 1:04d}", str(folder.round(r) / "adapter"))
                                                      for r in range(2)]
    other = {"SAVED": "TRAINED", "TRAINED": "SAVED"}[marker]
    assert not any((folder.round(r) / other).exists() for r in range(2))
    assert json.loads((folder.root / "done.json").read_text(encoding="utf-8"))["ended"] == "rounds"


class Unhurried(Keeping):
    """A Keeping trainer whose state for a round saves only once the sampling side has served the round's adapter (its
    next.json is there), or after `wait` seconds: a sampling side that waited for TRAINED would make it wait them out.
    It records, for each state it saves, whether the adapter beside it was served first."""

    def __init__(self, wait=5.0):
        super().__init__()
        self.wait, self.served_first = wait, []

    def save_state(self, path, *, run):
        d = Path(path).parent
        served = d / ("served.json" if d.name == "init" else "next.json")
        t0 = time.monotonic()
        while d.name != "init" and not served.exists() and time.monotonic() - t0 < self.wait:
            time.sleep(0.01)
        self.served_first.append(served.exists())
        return super().save_state(path, run=run)


def test_the_sampling_side_serves_a_rounds_adapter_while_the_trainers_state_is_saved(tmp_path):
    """The training side marks each round's adapter (SAVED) as soon as it is saved, and the sampling side serves it
    then, while the trainer's state is saved and before the round is TRAINED. Round 0's start adapter is served at
    init/TRAINED, after its state, as before. The run's records are those of a run whose trainer saves at once. No two
    names in a round's folder differ in case only: on a file system that ignores case (macOS's, by default) such a
    marker would be its namesake, and a marker named ADAPTER would be there as soon as the adapter's folder is."""
    rounds = 3
    whole, _, errors = both_sides(tmp_path / "whole", Keeping(), rounds=rounds)
    assert errors == []
    trainer = Unhurried()
    folder, trained, errors = both_sides(tmp_path / "early", trainer, rounds=rounds)
    assert errors == [] and len(trained) == rounds and ended_after_their_rounds(folder)
    assert trainer.served_first == [False] + [True] * rounds
    for d in [folder.init] + [folder.round(r) for r in range(rounds)]:
        names = [p.name for p in d.iterdir()]
        assert len({n.casefold() for n in names}) == len(names), d
        assert {"adapter", "TRAINED"} <= set(names) and ("SAVED" in names) is (d != folder.init), d
    assert records(folder, rounds, tmp_path / "early") == records(whole, rounds, tmp_path / "whole")


class DiesSaving(Resuming):
    """A Resuming trainer that dies saving round `at`'s state: its adapter saved and marked (SAVED), once the
    sampling side has started the next round from it (that round's served.json is there)."""

    def __init__(self, at):
        super().__init__()
        self.at = at

    def save_state(self, path, *, run):
        d = Path(path).parent
        if d.name == f"{self.at:03d}":
            started = d.parent / f"{self.at + 1:03d}" / "served.json"
            t0 = time.monotonic()
            while not started.exists() and time.monotonic() - t0 < 10:
                time.sleep(0.01)
            raise RuntimeError("no space left on the device")
        return super().save_state(path, run=run)


def test_a_run_that_died_saving_a_served_rounds_state_resumes_after_the_round_before_and_sets_aside_what_was_served(
        tmp_path):
    """The training side dies saving round 2's state: the sampling side had served round 2's adapter at its SAVED marker
    (002/next.json) and started round 3 from it. Round 2 is not TRAINED, so the run resumes after round 1: round 2,
    rolled whole, trains again, and the resume sets aside its adapter and marker, the record of serving it, and round
    3. Every round's records are then those of the run that never stopped."""
    rounds = 5
    whole, _, errors = both_sides(tmp_path / "whole", Resuming(), rounds=rounds)
    assert errors == []
    halves, trained, errors = both_sides(tmp_path / "halves", DiesSaving(2), rounds=rounds)
    assert isinstance(trained, RuntimeError) and errors == [] and halves.failed.startswith("training")
    served = halves.round(2)
    assert (served / "SAVED").exists() and (served / "next.json").exists() and not (served / "TRAINED").exists()
    assert (halves.round(3) / "served.json").exists() and rd._last_trained(halves) == 1

    trainer = Resuming()
    again, trained, errors = both_sides(tmp_path / "halves", trainer, rounds=rounds, resume=True)
    assert errors == [] and ended_after_their_rounds(again)
    assert trainer.resumed == ("001", 2) and [rec["round"] for rec in trained] == [2, 3, 4]
    resumed = json.loads((again.root / "resumes" / "001" / "resume.json").read_text(encoding="utf-8"))
    assert resumed["round"] == 2 and resumed["rolled"] is True
    early = ["002/SAVED", "002/next.json", "002/adapter", "003"]
    assert set(early) <= set(resumed["set_aside"])
    assert all((again.root / "resumes" / "001" / "set_aside" / p).exists() for p in early)
    assert records(again, rounds, tmp_path / "halves") == records(whole, rounds, tmp_path / "whole")


@pytest.mark.parametrize("recorded", [True, False])
def test_each_side_records_what_it_ran_on_and_a_resume_on_other_software_records_its_own(tmp_path, monkeypatch,
                                                                                        recorded):
    """Beside each side's settings, init/run.json holds what each side ran on: its software (site.environment(), by
    side), the trainer's facts ("backend") and the server's ("server": what it says it is, `info()`, and the startup
    check it was given). None of it is compared: the run resumes on other code, another card and a new server, and
    the resume records what each side runs on now (resumes/001/resume.json, sampling.json), while run.json keeps what
    the run started on. A run recorded before run.json held any of it (`recorded` False) resumes the same."""
    from kilearn_run import site
    from kilearn_run.rl import sampling, training  # noqa: F401 - loaded before the patch, which checks loaded ones

    now = {"commit": "aaa", "card": "card 0", "vllm": "0.11.0"}
    monkeypatch.setattr(FakeServer, "info", lambda self: {"version": now["vllm"]}, raising=False)

    class OnACard(Resuming):
        def facts(self):
            return {"device_type": "cpu", "device_name": now["card"]}

    startup = {"routing": False, "prefix_caching": None, "generation_config": "vllm",
               "logprobs_mode": "processed_logprobs"}
    # the software both sides read, now: never kilearn-run's own record (Python, the packages, `code_from`), so a
    # side this patch did not reach records that instead, and the asserts below fail
    with patched(site, environment=lambda: {"kilearn_commit": now["commit"]}):
        folder, trained, errors = both_sides(tmp_path, OnACard(die_at=2), rounds=4, rollouts_kw={"startup": startup})
        assert isinstance(trained, RuntimeError) and errors == [] and rd._last_trained(folder) == 1
        run = json.loads((folder.init / "run.json").read_text(encoding="utf-8"))
        assert run["environment"] == {"training": {"kilearn_commit": "aaa"}, "sampling": {"kilearn_commit": "aaa"}}
        assert run["backend"] == {"device_type": "cpu", "device_name": "card 0"}
        assert run["server"] == {"info": {"version": "0.11.0"}, "startup": startup}
        if not recorded:  # a run from before the record: its settings only
            run = {key: run[key] for key in ("schema", "training", "sampling")}
            (folder.init / "run.json").write_text(json.dumps(run), encoding="utf-8")

        now.update(commit="bbb", card="card 1", vllm="0.11.1")  # the resume: other code, another card, a new server
        again, trained, errors = both_sides(tmp_path, OnACard(), rounds=4, resume=True, rollouts_kw={"startup": None})
        assert errors == [] and [rec["round"] for rec in trained] == [2, 3] and ended_after_their_rounds(again)
        assert json.loads((again.init / "run.json").read_text(encoding="utf-8")) == run  # what the run started on
        resumed, claimed = (json.loads((again.root / "resumes" / "001" / name).read_text(encoding="utf-8"))
                            for name in ("resume.json", "sampling.json"))
        assert resumed["environment"] == claimed["environment"] == {"kilearn_commit": "bbb"}
        assert resumed["backend"] == {"device_type": "cpu", "device_name": "card 1"} and "server" not in resumed
        assert claimed["server"] == {"info": {"version": "0.11.1"}, "startup": None} and "backend" not in claimed


def test_a_sampling_side_given_a_startup_record_that_is_not_plain_data_is_refused_as_it_is_built(tmp_path):
    with pytest.raises(ValueError, match="startup is check_startup's record, plain data"):
        scripted_rollouts(tmp_path, rd.Folder(tmp_path / "r"), rollouts_kw={"startup": {"log": tmp_path / "log"}})


class Interrupting(Resuming):
    """A Resuming trainer that, as round `at`'s first part comes, stops the run (`how` "stop": a STOP by hand) or dies
    of it ("training")."""

    def __init__(self, folder, how, at):
        super().__init__()
        self.folder, self.how, self.at, self.began = folder, how, at, 0

    def begin(self, *, drop_zero=True, **given):
        update, self.began = super().begin(drop_zero=drop_zero, **given), self.began + 1
        if self.began == self.at + 1:
            add = update.add

            def interrupted(rows):
                add(rows)
                if self.how == "stop":
                    self.folder.stop()
                else:
                    raise RuntimeError("the trainer's device went away")

            update.add = interrupted
        return update


@pytest.mark.parametrize("how", ["stop", "training"])
def test_a_round_stopped_midway_is_not_rolled_and_a_resume_rolls_it_again(tmp_path, how):
    """The run is stopped (a STOP by hand), or the training side dies, as round 2's first part comes, while the
    sampling side waits for the tries of its second group: those end at the stop, and the round ends where it is. Its
    second group never settles, nothing more of it is written (no records, no ROLLED), and done.json counts the rounds
    before it. Both sides started again with resume=True set the round aside and roll it again: every round's records
    are those of the run that never stopped."""
    rounds = 4
    whole, _, errors = both_sides(tmp_path / "whole", Resuming(), rounds=rounds)
    assert errors == []
    root = tmp_path / "halves"
    folder = rd.Folder(root / "r", poll=0.01, timeout=20)
    ro, said, held = scripted_rollouts(root, folder), [], set()
    ro.log = said.append
    draw, run = ro.sampler.curriculum.draw, ro.sampler.env.run

    def drawn(n, *, exclude=frozenset(), step=None):
        tasks = draw(n, exclude=exclude, step=step)
        if step == 3:  # round 2: the tries of every group but its first wait for the stop
            held.update(t.id for t in tasks[1:])
        return tasks

    def waiting(task, policy, *, attempt, seed, work_dir):
        if task.id in held:
            t0 = time.monotonic()
            while not folder.stopped and time.monotonic() - t0 < 10:
                time.sleep(0.01)
            time.sleep(0.2)  # the sampling side sees the stop meanwhile
        return run(task, policy, attempt=attempt, seed=seed, work_dir=work_dir)

    ro.sampler.curriculum.draw, ro.sampler.env.run = drawn, waiting
    rolls, errors = {}, []

    def sampling():
        try:
            rolls["out"] = ro.run(rounds)
        except Exception as exc:  # noqa: BLE001 - the test reads it
            errors.append(exc)

    thread = threading.Thread(target=sampling, daemon=True)
    t0 = time.monotonic()
    thread.start()
    try:
        trained = rd.train_rounds(folder, Interrupting(folder, how, at=2), rounds=rounds, lr=0.1,
                                  schedule={"warmup": 1}, keep_train_states=True, log=lambda _: None)
    except RuntimeError as exc:
        trained = exc
    thread.join(timeout=20)
    assert not thread.is_alive() and time.monotonic() - t0 < 8 and errors == []  # never the tries' 10 s wait
    if how == "stop":
        assert [rec["round"] for rec in trained] == [0, 1] and folder.failed is None
    else:
        assert isinstance(trained, RuntimeError) and folder.failed.startswith("training: RuntimeError")
    d = folder.round(2)
    assert held and not (d / "ROLLED").exists() and not (d / "rollout.json").exists()
    assert not (d / "groups.jsonl").exists() and {p.name.split(".")[0] for p in (d / "parts").iterdir()} == {"000"}
    assert [rec["round"] for rec in rolls["out"]] == [0, 1]
    ended = "stop" if how == "stop" else "training failed"
    done = json.loads((folder.root / "done.json").read_text(encoding="utf-8"))
    assert done["ended"] == ended and done["rounds"] == 2 and folder.ended("sampling")["ended"] == ended
    assert "round 002: stopped midway (groups settled: 1, parts written: 1); not rolled" in said

    trainer = Resuming()
    again, trained, errors = both_sides(root, trainer, rounds=rounds, resume=True)
    assert errors == [] and ended_after_their_rounds(again) and [rec["round"] for rec in trained] == [2, 3]
    resumed = json.loads((again.root / "resumes" / "001" / "resume.json").read_text(encoding="utf-8"))
    assert resumed["round"] == 2 and resumed["rolled"] is False and "002" in resumed["set_aside"]
    assert (again.root / "resumes" / "001" / "set_aside" / "002" / "parts").is_dir()
    assert records(again, rounds, root) == records(whole, rounds, tmp_path / "whole")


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
    it had not recorded serving it (no init/served.json): under the names the run gave them, the start, the policy
    served before and the name the next round's adapter is served under (a run that served it once it was SAVED and
    ended before it was trained left it on the server) unloaded, and the record written."""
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
        assert server.unloads == sorted({"pol", before, f"pol-s{r + 2:04d}"} - {None, held["name"]}), r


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
    fake_adapter(folder.init / "adapter", b"w0")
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
    curriculum, trainer = Curriculum([ScriptedTask(i) for i in range(5)], adaptive=True, seed=7), Resuming()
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


def test_a_sampling_side_whose_heartbeat_another_process_took_stops_in_the_middle_of_a_round_and_writes_nothing_more(
        tmp_path):
    """Another process takes ALIVE.sampling while the second group of round 0 is tried, and no STOP is written: the
    round ends where it is once this side sees its heartbeat gone, and nothing more is written (no records, no ROLLED,
    no done.json, no ENDED.sampling, no FAILED or STOP)."""
    folder = rd.Folder(tmp_path / "r", poll=0.01, timeout=3, beat=0.05, stale=30)
    fake_adapter(folder.init / "adapter", b"w0")
    (folder.init / "TRAINED").touch()
    ro, held, gone = scripted_rollouts(tmp_path, folder), set(), threading.Event()

    def said(line):
        if line.startswith("ALIVE.sampling is no longer this process's"):
            gone.set()

    ro.log = said
    draw, run = ro.sampler.curriculum.draw, ro.sampler.env.run

    def drawn(n, *, exclude=frozenset(), step=None):
        tasks = draw(n, exclude=exclude, step=step)
        held.update(t.id for t in tasks[1:])
        return tasks

    def taken(task, policy, *, attempt, seed, work_dir):
        if task.id in held:
            stale_heartbeat(folder, "sampling", token="o" * 32)
            assert gone.wait(timeout=10)
            time.sleep(0.2)  # the round's stop is seen meanwhile
        return run(task, policy, attempt=attempt, seed=seed, work_dir=work_dir)

    ro.sampler.curriculum.draw, ro.sampler.env.run = drawn, taken
    with pytest.raises(RuntimeError, match="ALIVE.sampling in .* is no longer this process's"):
        ro.run(2)
    d = folder.round(0)
    assert not (d / "ROLLED").exists() and not (d / "groups.jsonl").exists()
    assert {p.name.split(".")[0] for p in (d / "parts").iterdir()} == {"000"}
    assert not (folder.root / "done.json").exists() and folder.ended("sampling") is None and not folder.stopped
    assert folder.alive("sampling")["token"] == "o" * 32  # the other process's, left as it was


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


# The callables and classes a run names in init/run.json (`groups.described`), as a project's code holds them: the
# sampling side's publish, probe and signal, the training side's publish and refusals; an evolver's class.
TOY = '''\
from kilearn_run.rl import rounds as rd
from kilearn_run.rl.groups import drgrpo


def publish(adapter_dir, out_dir):
    return rd._copy_published(adapter_dir, out_dir)


def probe(server, name):
    return {"probed": name}


def signal(task, grades, *, floor=None):
    return drgrpo(task, grades, floor=floor)


class Refusal(RuntimeError):
    failures = ["refused"]


class Evolver:
    @classmethod
    def made(cls):
        return cls()
'''
MOVED = "from toyproj.new import Evolver, Refusal, probe, publish, signal\n"  # toyproj.old, once its code moved


@pytest.fixture
def toy_code(tmp_path, monkeypatch):
    """Code of the test's own, in a package `toyproj` on sys.path: `toy_code(old=text, new=None)` writes
    toyproj/old.py, removes toyproj/new.py, and forgets every toyproj module imported before, as a process started
    after the edit never had them. They are forgotten again after the test."""
    code = tmp_path / "code"
    (code / "toyproj").mkdir(parents=True)
    (code / "toyproj" / "__init__.py").write_text("", encoding="utf-8")
    monkeypatch.syspath_prepend(str(code))
    monkeypatch.setattr(sys, "dont_write_bytecode", True)  # each edit is read from its source

    def forget():
        for name in [n for n in sys.modules if n.split(".")[0] == "toyproj"]:
            del sys.modules[name]
        importlib.invalidate_caches()

    def write(**modules):
        for name, text in modules.items():
            path = code / "toyproj" / f"{name}.py"
            if text is None:
                path.unlink()
            else:
                path.write_text(text, encoding="utf-8")
        forget()

    yield write
    forget()


def test_a_run_resumes_after_the_callables_it_names_moved_where_their_old_names_still_import(tmp_path, toy_code):
    """init/run.json names a run's callables and classes by module and name (`groups.described`). A resume takes a
    name that differs as the same where both import to one object today, as a function moved behind a re-export at
    its old name does, a partial's function too; the record keeps the names it had. A name whose module is gone, or
    one that is another function, is still refused, before anything is written."""
    from functools import partial

    def named(code):  # what a run names, taken from `code`
        return {"sampler_kw": {"signal": partial(code.signal, floor=0.0)},
                "rollouts_kw": {"publish": code.publish, "probe": code.probe},
                "train_kw": {"publish": code.publish, "refused": (Refused, code.Refusal)}}

    def train(**kw):
        return rd.train_rounds(folder, Resuming(), rounds=4, lr=0.1, schedule={"warmup": 1}, keep_train_states=True,
                               resume=True, log=lambda _: None, **kw)

    def sample(sampler_kw, rollouts_kw):
        return scripted_rollouts(tmp_path, folder, sampler_kw=sampler_kw, rollouts_kw=rollouts_kw).run(4, resume=True)

    toy_code(old=TOY)
    old = importlib.import_module("toyproj.old")
    folder, trained, errors = both_sides(tmp_path, Resuming(), rounds=4, die_drawing=3, **named(old))
    assert [rec["round"] for rec in trained] == [0, 1] and isinstance(errors[0], KeyError)
    run = json.loads((folder.init / "run.json").read_text(encoding="utf-8"))
    assert run["sampling"]["publish"] == "toyproj.old.publish" and run["sampling"]["probe"] == "toyproj.old.probe"
    assert run["sampling"]["sampler"]["signal"] == {"function": "toyproj.old.signal", "args": [],
                                                    "keywords": {"floor": 0.0}}
    assert run["training"]["publish"] == "toyproj.old.publish"
    assert run["training"]["refused"] == ["kilearn_run.testing.rl.Refused", "toyproj.old.Refusal"]
    before = listing(folder)

    toy_code(new=TOY, old=None)  # the code moved, and nothing is left at its old name
    now = named(importlib.import_module("toyproj.new"))
    with pytest.raises(ValueError, match=r"training settings differ from init/run.json's: \['publish', 'refused'\]"):
        train(**now["train_kw"])
    with pytest.raises(ValueError, match=r"sampling settings differ .*: \['probe', 'publish', 'sampler'\]"):
        sample(now["sampler_kw"], now["rollouts_kw"])

    toy_code(old=MOVED)  # its old name imports it again
    new = importlib.import_module("toyproj.new")
    now = named(new)
    with pytest.raises(ValueError, match=r"training settings differ from init/run.json's: \['publish'\]"):
        train(**{**now["train_kw"], "publish": rd._copy_published})  # what the toy's publish calls, not it
    with pytest.raises(ValueError, match=r"sampling settings differ from init/run.json's: \['probe'\]"):
        sample(now["sampler_kw"], {**now["rollouts_kw"], "probe": new.publish})
    with pytest.raises(ValueError, match=r"sampling settings differ from init/run.json's: \['sampler'\]"):
        sample({"signal": partial(new.signal, floor=0.5)}, now["rollouts_kw"])  # the moved function, another floor
    assert listing(folder) == before  # a refused resume writes nothing

    again, trained, errors = both_sides(tmp_path, Resuming(), rounds=4, resume=True, **now)
    assert errors == [] and ended_after_their_rounds(again) and [rec["round"] for rec in trained] == [2, 3]
    assert json.loads((again.init / "run.json").read_text(encoding="utf-8")) == run  # the names it had


def test_a_resume_imports_a_name_only_where_one_is_named_and_the_two_differ_as_text(toy_code):
    """Each side's settings name callables and classes in some places only (`resume._NAMED`). There, two names that
    differ are the same where both import to one object today: a class (a curriculum's, an evolver's, a refusal's),
    a classmethod, a partial's function (its arguments compared as they are). A function's local (its qualname
    "<locals>") never imports, so its name stays the same only as text; nor does a module that is gone or raises as it
    imports. Anywhere else a name is text, never imported: a string that names a module is not code to run."""
    from kilearn_run.rl.resume import _differ

    toy_code(new=TOY, old=MOVED, watched="raise RuntimeError('imported')\n")
    importlib.import_module("toyproj.new")

    def sampling(held, today):
        return _differ(held, today, "sampling")

    def curriculum(named, mode="adaptive"):  # a curriculum's settings that name its evolver's class
        return {"sampler": {"curriculum": {"evolver": named, "mode": mode}}}

    assert "toyproj.old" not in sys.modules
    assert sampling({"publish": "toyproj.old.publish"}, {"publish": "toyproj.new.publish"}) == []
    assert "toyproj.old" in sys.modules  # imported to see what its name is: the run's own code, as recorded
    assert sampling({"sampler": {"curriculum": "toyproj.old.Evolver"}},
                    {"sampler": {"curriculum": "toyproj.new.Evolver"}}) == []  # a curriculum without settings
    assert sampling(curriculum("toyproj.old.Evolver"), curriculum("toyproj.new.Evolver")) == []
    assert sampling(curriculum("toyproj.old.Evolver"), curriculum("toyproj.new.Evolver", "round_robin")) == [
        "sampler"]
    assert sampling({"probe": "toyproj.old.Evolver.made"}, {"probe": "toyproj.new.Evolver.made"}) == []

    def signal(name, *args, **keywords):
        return {"sampler": {"signal": {"function": name, "args": list(args), "keywords": keywords}}}

    assert sampling(signal("toyproj.old.signal", 1, floor=0.0), signal("toyproj.new.signal", 1, floor=0.0)) == []
    for today in (signal("toyproj.new.signal", 2, floor=0.0), signal("toyproj.new.signal", 1, floor=0.5),
                  signal("toyproj.new.publish", 1, floor=0.0)):
        assert sampling(signal("toyproj.old.signal", 1, floor=0.0), today) == ["sampler"], today
    refused = ["kilearn_run.testing.rl.Refused", "toyproj.old.Refusal"]
    assert _differ({"refused": refused}, {"refused": ["kilearn_run.testing.rl.Refused", "toyproj.new.Refusal"]},
                   "training") == []
    assert _differ({"refused": refused[1:]}, {"refused": ["toyproj.new.Refusal", "toyproj.new.Refusal"]},
                   "training") == ["refused"]

    local = "toyproj.new.publish.<locals>.inner"
    assert sampling({"publish": local}, {"publish": local}) == []
    assert sampling({"publish": local}, {"publish": "toyproj.new.signal.<locals>.inner"}) == ["publish"]
    for gone in ("toyproj.gone.publish", "toyproj.new.Evolver.gone", "toyproj.watched.publish.<locals>.inner",
                 "toyproj.watched.publish"):
        assert sampling({"publish": gone}, {"publish": "toyproj.new.publish"}) == ["publish"], gone
    assert "toyproj.gone" not in sys.modules and "toyproj.watched" not in sys.modules  # raised as it imported

    toy_code(watched="SEEN = True\n\n\ndef publish(a, b):\n    pass\n")
    importlib.import_module("toyproj.new")
    assert sampling({"publish": "toyproj.watched.publish.<locals>.inner"}, {"publish": "toyproj.new.publish"}) == [
        "publish"]
    assert sampling({"publish": "toyproj.watched.publish"}, {"publish": "toyproj.watched.publish"}) == []
    assert sampling({"name": "toyproj.watched.publish"}, {"name": "toyproj.new.publish"}) == ["name"]
    assert "toyproj.watched" not in sys.modules  # a local, the same text, a place no name is in: nothing imported
    # One object under two names, in a place no name is: the sampling side's "name", a probe on the training side.
    assert sampling({"name": "toyproj.old.publish"}, {"name": "toyproj.new.publish"}) == ["name"]
    assert _differ({"probe": "toyproj.old.publish"}, {"probe": "toyproj.new.publish"}, "training") == ["probe"]


def test_serving_an_adapter_loads_no_torch(tmp_path):
    """The sampling side's own work on an adapter, in a fresh process: its copy and digest (the default publish), the
    swap to serve it, and its record of what it runs on (init/run.json's "environment" and "server"). None of it may
    load torch, which a sampling node need not have."""
    fake_adapter(tmp_path / "a", b"weights")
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
        "ran = ro._ran()\n"
        "print(json.dumps([copied['digest'], served['digest'], ran, 'torch' in sys.modules]))\n")
    out = subprocess.run([sys.executable, "-c", code, str(tmp_path)], capture_output=True, text=True, check=True)
    copied, served, ran, torch_loaded = json.loads(out.stdout)
    assert copied == served == rd.tensor_digest(tmp_path / "a") and torch_loaded is False
    assert ran["environment"]["packages"]["kilearn"] and ran["server"] == {"info": None, "startup": None}


# ----------------------------------------------------------------------------------------------------- the trainers


def lacks(obj, protocol) -> list[str]:
    """What `obj` lacks of `protocol` (one of rl.rounds' trainer protocols, none of which derives from another): each
    attribute the protocol declares and `obj` does not have, and each method it does not have or whose signature
    refuses a call the protocol allows. The protocol's parameters before a `/` are passed by position, those after a
    `*` by name; each method is called with every parameter, then with the required ones only."""
    found = [f"no {name}" for name in inspect.get_annotations(protocol) if not hasattr(obj, name)]
    for name, member in sorted(vars(protocol).items()):
        if name.startswith("_") or not inspect.isfunction(member):
            continue
        method = getattr(obj, name, None)
        if not callable(method):
            found.append(f"no {name}()")
            continue
        params = list(inspect.signature(member).parameters.values())[1:]  # without self
        assert all(p.kind in (p.POSITIONAL_ONLY, p.KEYWORD_ONLY) for p in params), f"{protocol.__name__}.{name}"
        for given in (params, [p for p in params if p.default is p.empty]):
            try:
                inspect.signature(method).bind(*[None for p in given if p.kind is p.POSITIONAL_ONLY],
                                               **{p.name: None for p in given if p.kind is p.KEYWORD_ONLY})
            except TypeError as error:
                found.append(f"{name}{inspect.signature(method)}: {error}")
                break
    return found


def test_negative_control_a_trainer_without_what_train_rounds_calls_is_named():
    class Wrong:
        def begin(self, *, drop_zero):  # no gated: train_rounds passes gated=False to a round's later updates
            return None

        def gap(self, *, rr):  # by name only: train_rounds passes the rows by position
            return {}

        def save(self, out_dir, codec):  # a second argument train_rounds never passes
            return None

    update = types.SimpleNamespace(add=lambda rows: None, finish=lambda lr: {}, discard=lambda: None)
    assert lacks(Wrong(), rd.RoundTrainer) == [
        "begin(*, drop_zero): got an unexpected keyword argument 'gated'",
        "gap(*, rr): too many positional arguments",
        "save(out_dir, codec): missing a required argument: 'codec'",
        "no soup()"]
    assert lacks(update, rd.TrainerUpdate) == ["no rows", "finish(lr): got an unexpected keyword argument 'counts'"]


def test_every_trainer_the_tests_run_has_what_train_rounds_calls(pg_kind, tmp_path, word_tokenizer, tiny_base,
                                                                 tiny_records):
    """`train_rounds` calls RoundTrainer's members on its trainer, and TrainerUpdate's on what the trainer's `begin`
    returns, as the protocols write those calls. kilearn's trainer has them all: RLTrainer, which WordsRun runs, and
    its two updates, RoundUpdate (made a part at a time) and WholeRound. So does the fake that the tests without a
    model run: FakeTrainer and its FakeUpdate. RLTrainer also has every member read only where a trainer has it
    (StatefulTrainer, TrainerDetails); FakeTrainer has none, so the runs on it take the paths without them."""
    from kilearn_run.device import backend_for
    from kilearn_run.rl.trainer import RLTrainer, RoundUpdate, WholeRound

    trainer = RLTrainer(words_recipe(tmp_path, word_tokenizer, base=tiny_base), backend_for("torch:cpu"),
                        records_dir=tiny_records)
    streamed, fake = trainer.begin(drop_zero=True), FakeTrainer()
    try:
        assert type(streamed) is RoundUpdate
        for t, updates in ((trainer, [streamed, WholeRound(trainer)]), (fake, [fake.begin(drop_zero=True)])):
            assert lacks(t, rd.RoundTrainer) == []
            assert [lacks(u, rd.TrainerUpdate) for u in updates] == [[] for _ in updates]
        assert lacks(trainer, rd.StatefulTrainer) == lacks(trainer, rd.TrainerDetails) == []
        assert trainer.facts()["backend"] == "torch:cpu" and trainer.facts()["device_type"] == "cpu"
        optional = [*vars(rd.StatefulTrainer), *vars(rd.TrainerDetails), *inspect.get_annotations(rd.TrainerDetails)]
        assert [name for name in optional if not name.startswith("_") and hasattr(fake, name)] == []
    finally:
        streamed.discard()


# ------------------------------------------------------------------------------------------------ a whole run on CPU


@pytest.fixture
def pg_kind():
    from kilearn_run import recipe as rc
    from kilearn_run.testing import isolated_signal_kinds

    with isolated_signal_kinds():
        rc.register_signal_kind("pg", by="kilearn-run-tests")
        yield


def test_a_words_run_builds_its_backends_through_kilearn_run_device_so_a_patch_of_it_reaches_both(
        pg_kind, tmp_path, word_tokenizer, tiny_base, tiny_records):
    """A test that replaces how a backend is built does `patched(kilearn_run.device, backend_for=...)`. WordsRun reads
    `backend_for` through the package when it is made, so the patch reaches the trainer's backend and the server's;
    a WordsRun that bound it at import would build both with the real one. Here the patch counts what it builds."""
    import kilearn_run.device
    from kilearn.testing import patched

    real, built = kilearn_run.device.backend_for, []

    def counted(name, *, run_options=None):
        built.append(name)
        return real(name, run_options=run_options)

    with patched(kilearn_run.device, backend_for=counted):
        with WordsRun(tmp_path, words_recipe(tmp_path, word_tokenizer, base=tiny_base), word_tokenizer, tiny_records):
            pass
    assert built == ["torch:cpu", "torch:cpu"]  # the trainer's, then the server's


def run_on_cpu(tmp_path, word_tokenizer, tiny_base, tiny_records, *, rounds, lr, null=False, publish=None,
               soup=None, overlap=True, slow=0.0, early=None, replicas=1, updates=1, trainer_kw=None,
               keep_train_states=False):
    """A whole run on CPU (kilearn_run.testing.rl.WordsRun) in tmp_path, on the fp32 tiny base. Returns the folder,
    the training log, the trainer's and server's log-probability gaps before every update, the server, and the
    probability of a passing first token, before and after. `publish` and `slow` are WordsRun's; `overlap`, `updates`
    and `keep_train_states` are train_rounds', `soup` its (soup_form, soup_every); `trainer_kw` goes to the trainer
    (RLTrainer). `early`, a list, gets for each part the trainer adds whether its round was not rolled yet.
    `replicas` > 1 trains on that many CPU replicas (kilearn_run.device.replicated), each pass two of a group's rows
    (words_recipe). The gaps are read before each round's first update."""
    recipe = words_recipe(tmp_path, word_tokenizer, base=tiny_base, replicas=replicas)
    with WordsRun(tmp_path, recipe, word_tokenizer, tiny_records, devices=["cpu"] * replicas, trainer_kw=trainer_kw,
                  slow=slow, publish=publish) as run:
        trainer, gaps, begun = run.trainer, [], []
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
                    early.append(not (run.folder.round(r) / "ROLLED").exists())
                held.extend(rows)
                return add(rows)

            def made(**k):
                gaps.append(trainer.gap(RoundRows(rows=held, counts={})).get("mean_abs_row_gap"))
                return finish(**k)

            update.add, update.finish = add_rows, made
            return update

        trainer.begin = checked
        log = run.train(rounds, lr=lr, null=null, soup_form=soup[0] if soup else "exact",
                        soup_every=soup[1] if soup else None, overlap=overlap, updates=updates,
                        keep_train_states=keep_train_states)
        before, after = run.p_pass("pol"), run.p_pass(run.rollouts.served["name"])
    return run.folder, log, gaps, run.server, before, after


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
    for overlap in (True, False):
        (tmp_path / str(overlap)).mkdir()
        folder, log, gaps, _, before, after = run_on_cpu(
            tmp_path / str(overlap), word_tokenizer, tiny_base, tiny_records, rounds=rounds, lr=0.01, overlap=overlap,
            slow=0.03 if overlap else 0.0, early=early if overlap else None, replicas=replicas, keep_train_states=True)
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


def cpu_sides(root, recipe, word_tokenizer, tiny_records, *, rounds, resume=False, dies=None, at=2, replicas=1,
              trainer_kw=None):
    """One run of run_on_cpu's in root/rounds, each side built afresh, as a process started again builds it
    (WordsRun): a trainer (on `replicas` CPU replicas), a server of its own, an adaptive curriculum. `dies` ("training"
    or "sampling") makes round `at` die: the trainer at its update, once the round is rolled, or the sampler drawing
    it. Returns the folder, what the training side returned or raised, and the server."""
    with WordsRun(root, recipe, word_tokenizer, tiny_records, devices=["cpu"] * replicas, trainer_kw=trainer_kw,
                  curriculum_kw={"adaptive": True, "seed": 5}, dies=dies, at=at) as run:
        try:
            trained = run.train(rounds, lr=0.01, keep_train_states=True, resume=resume)
        except RuntimeError as exc:
            trained = exc
        assert not run.sampling.is_alive()
    return run.folder, trained, run.server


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
        recipe = words_recipe(root, word_tokenizer, base=None if bf16 else tiny_base, replicas=replicas)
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
            run = json.loads((folder.init / "run.json").read_text(encoding="utf-8"))
            for facts in (run["backend"], resumed["backend"]):  # RLTrainer.facts: its backend's, at either start
                assert facts["device_type"] == "cpu" and facts.get("replicas", 1) == replicas
            claimed = json.loads((folder.root / "resumes" / "001" / "sampling.json").read_text(encoding="utf-8"))
            assert run["server"] == claimed["server"] == {"info": {}, "startup": None}  # the stand-in says nothing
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
    from kilearn_run.rl.trainer import RLTrainer

    recipe = words_recipe(tmp_path, word_tokenizer)  # on a base held in bf16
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
