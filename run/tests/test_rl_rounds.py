"""T0: RL rounds over a rounds folder (`kilearn_run.rl.rounds`): its parts with fakes, then a whole run on CPU (the tiny
model served by a vLLM stand-in, the toy words environment, kilearn's trainer) that must learn."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import types
from pathlib import Path

import numpy as np
import pytest

from kilearn_run.envs import Episode, Grade
from kilearn_run.rl import rounds as rd
from kilearn_run.rl.curriculum import Curriculum
from kilearn_run.rl.groups import GroupSampler
from kilearn_run.serve import Call
from kilearn_run.stages.rows import Row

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
    assert f.stopped and f.wait(tmp_path / "never") is None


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
    assert not (d / "rows.jsonl").exists()
    assert json.loads((folder.root / "done.json").read_text(encoding="utf-8"))["ended"] == "round 0 corrupt"


class FakeTrainer:
    def __init__(self, refuse_at=None):
        self.steps, self.saved, self.souped, self.refuse_at = [], [], None, refuse_at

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
    assert [s[1] for s in tr.steps][:2] == [1.0, round(rd.cosine_lr(1, 6, 1.0, warmup=1), 6)]
    assert tr.steps[2][1] == tr.steps[3][1]  # a round that made no update does not advance the schedule
    assert "gap" in out[0] and "gap" not in out[1]
    assert all((folder.round(r) / "TRAINED").exists() for r in range(6)) and (folder.init / "TRAINED").exists()
    assert tr.souped == (["005", "004", "001"], [0.5, 0.35, 0.15], "factors")  # of the checkpoints 0, 1, 3, 4, 5
    soup = json.loads((folder.root / "soup" / "soup.json").read_text(encoding="utf-8"))
    assert soup["steps"] == [5, 4, 2] and soup["form"] == "factors"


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


def test_the_sampling_side_imports_no_torch():
    code = "import sys, kilearn_run.rl.rounds; print('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          check=True).stdout.strip() == "False"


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
               soup=None):
    """A whole run on CPU (module docstring). Returns the folder, the training log, the trainer's and server's
    log-probability gaps before every update, and the probability of a passing first token, before and after."""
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
                            batch={"rows": 8, "micro_batches": 1, "seq_len": 64, "positions": 512})
    trainer = RLTrainer(recipe, backend_for("torch:cpu"), records_dir=tiny_records)
    serving = RLTrainer(recipe, backend_for("torch:cpu"), records_dir=tiny_records)  # the server's own copy
    # A target the model can reach: the half of the vocabulary on the positive side of its output matrix's main
    # direction, which one direction of the last hidden state raises together (a random half, such as the even ids,
    # no direction reaches: such a run learns too slowly to test).
    w = trainer.loaded.model.get_output_embeddings().weight.detach().float()
    w = w - w.mean(0)
    side = w @ torch.linalg.svd(w, full_matrices=False).Vh[0]
    passing = sorted(i for i in range(w.shape[0]) if side[i] > side.median())
    env = words_env(max_tokens=1, passing=set(passing))
    gaps = []
    step = trainer.step

    def checked(rr, **kw):  # before each update, the server sampled exactly what the trainer holds
        gaps.append(trainer.gap(rr).get("mean_abs_row_gap"))
        return step(rr, **kw)

    trainer.step = checked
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
                              log=lambda _: None)
        thread.join(timeout=60)
        before, after = p_pass("pol"), p_pass(ro.served["name"])
    finally:
        local.close()
    return folder, log, gaps, local, before, after


def test_a_whole_run_on_cpu_learns(pg_kind, tmp_path, word_tokenizer, tiny_base, tiny_records):
    rounds = 12
    folder, log, gaps, local, before, after = run_on_cpu(tmp_path, word_tokenizer, tiny_base, tiny_records,
                                                         rounds=rounds, lr=0.01)
    done = json.loads((folder.root / "done.json").read_text(encoding="utf-8"))
    assert done["ended"] == "rounds" and done["rounds"] == rounds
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
    served = [json.loads((folder.round(r) / "served.json").read_text(encoding="utf-8")) for r in range(3)]
    assert {s["name"] for s in served} == {"pol-s0000"}  # the same tensors keep the name they were served under
    unchanged = json.loads((folder.round(2) / "next.json").read_text(encoding="utf-8"))["unchanged_from"]
    assert unchanged.endswith("002/adapter")
