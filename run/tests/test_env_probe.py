"""T0: environment probes (kilearn_run.evals.env_probe): a suite scored on a served adapter, with fakes, then on the
tiny model's stand-in server."""

from __future__ import annotations

import json
import threading
import types
from dataclasses import dataclass

import pytest

from kilearn_run.envs import Episode, Grade
from kilearn_run.evals import env_probe as ep

pytestmark = pytest.mark.t0


@dataclass(frozen=True)
class T:
    id: str
    family: str


class FakeServer:
    base_url = "http://unused/v1"

    def __init__(self, also=("decider",)):
        self.loaded, self.also, self.log = {}, list(also), []

    def models(self):
        return ["base", *self.also, *self.loaded]

    def load(self, name, path):
        self.loaded[name] = str(path)
        self.log.append(("load", name))

    def unload(self, name, *, missing_ok=True):
        self.log.append(("unload", name))
        return self.loaded.pop(name, None) is not None

    def reset_prefix_cache(self):
        self.log.append(("reset",))


def env_of(plan):
    """plan[task id] = what each slot does: True/False, or "infra" then the next run's value."""
    runs, lock = {}, threading.Lock()
    env = types.ModuleType("scripted")
    env.NAME, env.tasks = "scripted", (lambda split: [])
    # A key is a fingerprint of the task's content, not its id (as a project's environment has it): a summary that
    # keyed its tries by it would not find them.
    env.task_key, env.task_family = (lambda t: f"content-of-{t.id}-{t.family}"), (lambda t: t.family)

    def run(task, policy, *, attempt, seed, work_dir):
        with lock:
            n = runs.get((task.id, attempt), 0)
            runs[(task.id, attempt)] = n + 1
        what = plan[task.id][attempt]
        if isinstance(what, list):
            what = what[min(n, len(what) - 1)]
        return Episode(task=task.id, attempt=attempt, seed=seed, record={"pass": what is True, "model": policy.model},
                       error="server down" if what == "infra" else None)

    env.run = run
    env.grade = lambda task, e: Grade(passed=e.record["pass"], reward=float(e.record["pass"]),
                                      details={"calls": 2 + e.attempt, "unsafe": task.id == "c" and e.attempt == 0})
    env.runs = runs
    return env


@pytest.fixture
def adapter(tmp_path):
    from kilearn import peft
    import torch

    tensors = {"base_model.model.m.lora_A.weight": torch.ones(2, 3), "base_model.model.m.lora_B.weight": torch.ones(3, 2)}
    peft.save(tensors, {"peft_type": "LORA", "r": 2, "lora_alpha": 4}, tmp_path / "adapter")
    return tmp_path / "adapter"


TASKS = [T("a", "x"), T("b", "x"), T("c", "y")]
PLAN = {"a": [True, True, False], "b": [False, ["infra", True], False], "c": [True, ["infra"], True]}


def test_a_suite_is_scored_retried_and_summed(adapter, tmp_path):
    server, env = FakeServer(), env_of(PLAN)
    s = ep.score(env, TASKS, server, adapter, label="cand_1", out_dir=tmp_path / "out", samples=3, seed=5,
                 sampling={"temperature": 0.8}, workers=4, retries=2, subsets={"first": {"a", "b"}},
                 require=("decider",), log=lambda _: None)
    alias = s["served_as"]
    assert alias.startswith("probe-cand-1-") and server.loaded == {}
    assert server.log[:3] == [("unload", alias), ("load", alias), ("reset",)] and server.log[-1] == ("unload", alias)
    assert env.runs[("b", 1)] == 2 and env.runs[("c", 1)] == 3  # retried until it ran, or the retries ran out
    assert (s["passed"], s["total"], s["infra_errors"], s["retries"]) == (5, 9, 1, 3)
    assert s["pass_rate"] == 5 / 9 and s["mean_reward"] == 5 / 9
    assert s["by_task"] == {"a": 2 / 3, "b": 1 / 3, "c": 2 / 3}
    assert s["by_family"]["y"] == {"passed": 2, "total": 3, "pass_rate": 2 / 3, "infra_errors": 1,
                                   "policy_failures": 0}
    assert s["subsets"]["first"]["total"] == 6 and s["subsets"]["first"]["passed"] == 3
    assert s["details"] == {"means": {"calls": 3.0}, "counts": {"unsafe": 1}}
    lo, hi = s["interval_95"]
    assert lo <= s["pass_rate"] <= hi
    lines = (tmp_path / "out" / "cand_1" / "tries.jsonl").read_text(encoding="utf-8").splitlines()
    tries = [json.loads(line) for line in lines]
    assert [(t["task"], t["slot"]) for t in tries] == [(k, i) for k in "abc" for i in range(3)]
    assert tries[4]["retried"] == ["server down"] and tries[7]["kind"] == "infra" and tries[7]["grade"] is None
    assert tries[0]["episode"]["record"]["model"] == alias
    summary = json.loads((tmp_path / "out" / "cand_1" / "summary.json").read_text(encoding="utf-8"))
    assert summary == json.loads(json.dumps(s))


def test_a_finished_suite_is_reused_and_one_with_infra_errors_is_not(adapter, tmp_path):
    clean = {"a": [True] * 2, "b": [False] * 2, "c": [True, False]}
    env = env_of(clean)
    first = ep.score(env, TASKS, FakeServer(), adapter, label="c", out_dir=tmp_path, samples=2, log=lambda _: None)
    again = ep.score(env, TASKS, FakeServer(), adapter, label="c", out_dir=tmp_path, samples=2, log=lambda _: None)
    assert again == json.loads(json.dumps(first)) and sum(env.runs.values()) == 6
    env2 = env_of(PLAN)
    ep.score(env2, TASKS, FakeServer(), adapter, label="d", out_dir=tmp_path, samples=3, log=lambda _: None)
    ep.score(env2, TASKS, FakeServer(), adapter, label="d", out_dir=tmp_path, samples=3, log=lambda _: None)
    assert env2.runs[("a", 0)] == 2  # an infra error left: scored again


def test_a_served_model_is_scored_as_the_server_serves_it(adapter, tmp_path):
    server, env = FakeServer(also=("decider", "cand")), env_of(PLAN)
    s = ep.score(env, TASKS, server, label="m", out_dir=tmp_path, model="cand", samples=3, seed=5,
                 require=("decider",), log=lambda _: None)
    assert server.log == [] and server.loaded == {}  # nothing loaded, unloaded or reset
    assert (s["adapter"], s["sha256"], s["tensor_sha256"], s["served_as"]) == (None, None, None, "cand")
    assert (s["passed"], s["total"], s["infra_errors"], s["retries"]) == (5, 9, 1, 3)
    tries = [json.loads(line) for line in (tmp_path / "m" / "tries.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {t["episode"]["record"]["model"] for t in tries if t["episode"]} == {"cand"}
    with pytest.raises(RuntimeError, match="not served: \\['other'\\]"):
        ep.score(env_of(PLAN), TASKS, server, label="n", out_dir=tmp_path, model="other", log=lambda _: None)
    for adapter_dir, model in ((adapter, "cand"), (None, None)):
        with pytest.raises(ValueError, match="one of the two"):
            ep.score(env, TASKS, server, adapter_dir, label="o", out_dir=tmp_path, model=model, log=lambda _: None)
    assert server.log == []


def test_what_cannot_be_scored_is_refused(adapter, tmp_path):
    with pytest.raises(RuntimeError, match="not served: \\['decider'\\]"):
        ep.score(env_of(PLAN), TASKS, FakeServer(also=()), adapter, label="c", out_dir=tmp_path,
                 require=("decider",), log=lambda _: None)
    with pytest.raises(ValueError, match="label"):
        ep.score(env_of(PLAN), TASKS, FakeServer(), adapter, label="a b", out_dir=tmp_path, log=lambda _: None)


def test_a_before_and_after_make_the_verdicts_task_probe(adapter, tmp_path):
    from kilearn_run.run.convergence import task_probe
    from kilearn_run.run.folder import RunFolder

    folder = RunFolder.create(tmp_path / "run", {"kind": "test"})
    tasks = [T(f"t{i}", "x") for i in range(30)]
    before = ep.score(env_of({t.id: [False, False] for t in tasks}), tasks, FakeServer(), adapter, label="before",
                      out_dir=tmp_path, samples=2, log=lambda _: None)
    after = ep.score(env_of({t.id: [True, i % 5 != 0] for i, t in enumerate(tasks)}), tasks, FakeServer(), adapter,
                     label="after", out_dir=tmp_path, samples=2, log=lambda _: None)
    ep.record(folder, before, when="before", step=0)
    ep.record(folder, after, when="after", step=10)
    c4 = task_probe(folder.events())
    assert c4["passed"] and c4["before_mean"] == 0.0 and c4["after_mean"] == after["pass_rate"]


def test_a_suite_on_the_tiny_models_server(tmp_path, word_tokenizer, tiny_base, tiny_records):
    """Through the real client: the stand-in server loads the PEFT folder, every try is sampled under its name, and the
    adapter is gone after. A zero adapter scores as the base does: the same tries pass."""
    from kilearn import adapters as ka
    from kilearn import peft
    from kilearn_run.device import backend_for
    from kilearn_run.rl.trainer import RLTrainer
    from kilearn_run.serve.vllm import Server
    from kilearn_run.testing import adapter_recipe
    from kilearn_run.testing.rl import LocalServer, words_env

    recipe = adapter_recipe(tmp_path, word_tokenizer, base=str(tiny_base), precision="fp32", base_dtype="fp32",
                            activation_checkpointing=False)
    trainer = RLTrainer(recipe, backend_for("torch:cpu"), records_dir=tiny_records)
    trainer.save(tmp_path / "zero")
    peft.export(tmp_path / "zero", tmp_path / "zero-peft", dtype="fp32")
    local = LocalServer(trainer.loaded, recipe.params, word_tokenizer, name="pol")
    try:
        env, server = words_env(max_tokens=1), Server(local.base_url)
        tasks = env.tasks("test") if callable(env.tasks) else env.tasks
        s = ep.score(env, tasks, server, tmp_path / "zero-peft", label="zero", out_dir=tmp_path / "out", samples=2,
                     seed=3, sampling={"temperature": 1.0}, workers=2, log=lambda _: None)
        base = ep.score(env, tasks, server, tmp_path / "zero-peft", label="zero2", out_dir=tmp_path / "out",
                        samples=2, seed=3, sampling={"temperature": 1.0}, workers=2, log=lambda _: None)
        served = set(server.models())
    finally:
        local.close()
    assert s["total"] == 2 * len(tasks) and s["infra_errors"] == 0
    assert {q["model"] for q in local.requests} == {s["served_as"], base["served_as"]}
    assert s["served_as"] not in served and s["by_task"] == base["by_task"]
    assert ka.adapter_state(trainer.loaded.model)  # the trainer's own adapter is untouched


CLEAN = {"a": [True] * 2, "b": [False] * 2, "c": [True, False]}


def _other_adapter(tmp_path):
    from kilearn import peft
    import torch

    tensors = {"base_model.model.m.lora_A.weight": torch.zeros(2, 3),
               "base_model.model.m.lora_B.weight": torch.ones(3, 2)}
    peft.save(tensors, {"peft_type": "LORA", "r": 2, "lora_alpha": 4}, tmp_path / "other")
    return tmp_path / "other"


def _env_named(name):
    env = env_of(CLEAN)
    env.NAME = name
    return env


def _env_keyed(prefix):
    env = env_of(CLEAN)
    env.task_key = lambda t: f"{prefix}-{t.id}"
    return env


@pytest.mark.parametrize("change, named", [
    (lambda tmp: {"adapter_dir": _other_adapter(tmp)}, "sha256"),
    (lambda tmp: {"seed": 1}, "seed"),
    (lambda tmp: {"samples": 3}, "samples"),
    (lambda tmp: {"sampling": {"temperature": 0.7}}, "sampling"),
    (lambda tmp: {"tasks": TASKS[:2]}, "task_keys"),
    (lambda tmp: {"env": _env_keyed("edited")}, "task_keys"),  # the same ids, other content
    (lambda tmp: {"env": _env_named("other")}, "environment"),
    (lambda tmp: {"identity": {"runtime": "r2", "contracts": "v1"}}, "identity runtime"),
    (lambda tmp: {"identity": {"runtime": "r1"}}, "identity contracts"),  # a name it no longer holds
    (lambda tmp: {"identity": None}, "identity"),
])
def test_a_saved_summary_is_reused_only_by_its_own_run(adapter, tmp_path, change, named):
    """What decides how a try plays is recorded in the summary, and a summary of another run, under the same label
    and with the same number of tries, is refused, not reused and not overwritten."""
    base = {"env": env_of(CLEAN), "tasks": TASKS, "adapter_dir": adapter, "seed": 0, "samples": 2, "sampling": None,
            "identity": {"runtime": "r1", "contracts": "v1"}}

    def score(**kw):
        a = {**base, **kw}
        return ep.score(a["env"], a["tasks"], FakeServer(), a["adapter_dir"], label="c", out_dir=tmp_path,
                        samples=a["samples"], seed=a["seed"], sampling=a["sampling"], identity=a["identity"],
                        log=lambda _: None)

    first = score()
    assert first["identity"] == {"runtime": "r1", "contracts": "v1"} and first["keep_episodes"] is True
    assert score() == json.loads(json.dumps(first)) and sum(base["env"].runs.values()) == 6  # its own run: reused
    saved = (tmp_path / "c" / "summary.json").read_bytes()
    kw = change(tmp_path)
    env = kw.get("env", base["env"])
    before = sum(env.runs.values())
    with pytest.raises(RuntimeError, match=f"another run \\({named}[ ,)]"):
        score(**kw)
    assert sum(env.runs.values()) == before and (tmp_path / "c" / "summary.json").read_bytes() == saved


def test_a_summary_that_does_not_record_its_run_is_refused(adapter, tmp_path):
    env = env_of(CLEAN)
    ep.score(env, TASKS, FakeServer(), adapter, label="c", out_dir=tmp_path, samples=2, log=lambda _: None)
    path = tmp_path / "c" / "summary.json"
    old = json.loads(path.read_text(encoding="utf-8"))
    for name in ("task_keys", "identity", "keep_episodes"):
        del old[name]
    path.write_text(json.dumps(old), encoding="utf-8")
    with pytest.raises(RuntimeError, match="does not record its run \\(task_keys, identity unrecorded, as an older"):
        ep.score(env, TASKS, FakeServer(), adapter, label="c", out_dir=tmp_path, samples=2, log=lambda _: None)
    assert sum(env.runs.values()) == 6


def test_a_summary_that_kept_no_episodes_is_reused_only_without_them(adapter, tmp_path):
    env = env_of(CLEAN)
    lean = ep.score(env, TASKS, FakeServer(), adapter, label="c", out_dir=tmp_path, samples=2, keep_episodes=False,
                    log=lambda _: None)
    assert lean["keep_episodes"] is False
    with pytest.raises(RuntimeError, match="kept no episodes"):
        ep.score(env, TASKS, FakeServer(), adapter, label="c", out_dir=tmp_path, samples=2, log=lambda _: None)
    again = ep.score(env, TASKS, FakeServer(), adapter, label="c", out_dir=tmp_path, samples=2, keep_episodes=False,
                     log=lambda _: None)
    assert again == json.loads(json.dumps(lean)) and sum(env.runs.values()) == 6
    full = ep.score(env, TASKS, FakeServer(), adapter, label="d", out_dir=tmp_path, samples=2, log=lambda _: None)
    lean_of_full = ep.score(env, TASKS, FakeServer(), adapter, label="d", out_dir=tmp_path, samples=2,
                            keep_episodes=False, log=lambda _: None)
    assert lean_of_full == json.loads(json.dumps(full)) and sum(env.runs.values()) == 12  # episodes kept: reused


def test_a_lean_run_left_with_an_infra_error_is_scored_again_with_episodes(adapter, tmp_path):
    """A summary of this run that is not finished is scored again in full, whatever it kept: a lean run left with an
    infra error is no summary to reuse, so asking for episodes this time plays every try again, not refused."""
    env = env_of({"a": [["infra", True], True], "b": [False, False], "c": [True, False]})
    lean = ep.score(env, TASKS, FakeServer(), adapter, label="c", out_dir=tmp_path, samples=2, retries=0,
                    keep_episodes=False, log=lambda _: None)
    assert lean["infra_errors"] == 1 and lean["keep_episodes"] is False
    full = ep.score(env, TASKS, FakeServer(), adapter, label="c", out_dir=tmp_path, samples=2, retries=0,
                    log=lambda _: None)
    assert full["infra_errors"] == 0 and full["keep_episodes"] is True and sum(env.runs.values()) == 12
    tries = [json.loads(line) for line in (tmp_path / "c" / "tries.jsonl").read_text().splitlines()]
    assert len(tries) == 6 and all(t.get("episode") for t in tries)


def test_a_served_models_summary_is_reused_only_for_that_model(tmp_path):
    server, env = FakeServer(also=("cand", "other")), env_of(CLEAN)
    s = ep.score(env, TASKS, server, label="m", out_dir=tmp_path, model="cand", samples=2, log=lambda _: None)
    assert ep.score(env, TASKS, server, label="m", out_dir=tmp_path, model="cand", samples=2,
                    log=lambda _: None) == json.loads(json.dumps(s))
    with pytest.raises(RuntimeError, match="another run \\(served_as differ\\)"):
        ep.score(env, TASKS, server, label="m", out_dir=tmp_path, model="other", samples=2, log=lambda _: None)
    assert sum(env.runs.values()) == 6
