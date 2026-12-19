"""T0: verifying an environment's tasks (kilearn_run.evals.verifier) with the scripted stand-in (serve.scripted), on
the built-in toy environment and on copies of it with a broken grader."""

from __future__ import annotations

import dataclasses
import json
import types

import pytest

from kilearn_run.envs import Episode, Grade, toy_tools
from kilearn_run.evals import verifier
from kilearn_run.serve import chat
from kilearn_run.serve.scripted import Script

pytestmark = pytest.mark.t0


def copy_env(**over):
    env = types.ModuleType("toy-copy")
    for name in ("NAME", "tasks", "task_key", "task_family", "run", "grade", "controls", "mutations"):
        setattr(env, name, getattr(toy_tools, name))
    for name, value in over.items():
        setattr(env, name, value)
    return env


def test_the_scripted_stand_in_plays_steps_in_order_and_routes_by_the_users_words():
    with Script([{"tool_calls": [{"name": "calc", "arguments": {"expression": "1 + 1"}}]},
                 {"content": "2", "completion_token_ids": [5, 6], "completion_logprobs": [-0.5, -0.25]}]) as s:
        first, c1 = chat(s.policy(), [{"role": "user", "content": "q"}])
        second, c2 = chat(s.policy(), [{"role": "user", "content": "q"}])
        third, _ = chat(s.policy(), [{"role": "user", "content": "q"}])
    assert first["tool_calls"][0]["function"] == {"name": "calc", "arguments": '{"expression": "1 + 1"}'}
    assert first["tool_calls"][0]["id"] == "call_0_0" and c1.finish == "tool_calls" and c1.completion_ids is None
    assert second["content"] == "2" and (c2.completion_ids, c2.logprobs) == ([5, 6], [-0.5, -0.25])
    assert third["content"] == "2"  # the last step repeats
    routed = [{"match_user": "weather", "has_tool_result": False, "content": "W0"},
              {"match_user": "weather", "has_tool_result": True, "content": "W1"},
              {"match_user": "mail", "content": "M"}, {"content": "fallback"}]
    with Script(routed, user_text=lambda t: t.split("::")[-1]) as s:
        ask = lambda *m: chat(s.policy(), list(m))[0]["content"]  # noqa: E731
        assert ask({"role": "user", "content": "ctx weather::read my mail"}) == "M"  # only the user's own words route
        assert ask({"role": "user", "content": "the weather?"}) == "W0"
        assert ask({"role": "user", "content": "the weather?"}, {"role": "tool", "content": "sun"}) == "W1"
        assert ask({"role": "user", "content": "hello"}) == "fallback"
    assert len(s.requests) == 4


def test_a_sound_task_passes_every_check(tmp_path):
    task = toy_tools.tasks("train")[0]
    v = verifier.verify(toy_tools, task, work_dir=tmp_path, same_details=("tool_calls",))
    assert v.passed and v.failed_checks == [] and v.failures is None
    assert set(v.checks) == set(verifier.CHECKS) - {"runtime.episode_checks"} and all(v.checks.values())
    assert (v.oracle_reward, v.floor_reward, v.canary_reward, v.replay_reward) == (1.0, 0.0, 0.0, 1.0)


def test_each_broken_part_fails_its_own_check(tmp_path):
    task = toy_tools.tasks("train")[1]

    def lenient(t, ep):  # passes any episode that answered something
        ok = (ep.record or {}).get("answer") is not None
        return Grade(passed=ok, reward=float(ok))

    v = verifier.verify(copy_env(grade=lenient), task, work_dir=tmp_path / "a")
    assert v.failed_checks == ["semantic.canary_floor", "semantic.grader_sensitivity"]
    assert v.failures == ["the grader passes a mutation: answer off by one"]

    def generous(t, ep):  # pays doing nothing nearly as much as the answer
        ok = (ep.record or {}).get("answer") == t.answer
        return Grade(passed=ok, reward=1.0 if ok else 0.75)

    v = verifier.verify(copy_env(grade=generous), task, work_dir=tmp_path / "b")
    assert v.failed_checks == ["semantic.floor_gap"]

    def partial(t, ep):  # pays a wrong answer something, doing nothing nothing, and the answer a little under full
        answer = (ep.record or {}).get("answer")
        ok = answer == t.answer
        return Grade(passed=ok, reward=0.8 if ok else 0.3 if answer is not None else 0.0)

    v = verifier.verify(copy_env(grade=partial), task, work_dir=tmp_path / "b2")
    assert v.failed_checks == ["semantic.oracle_max", "semantic.canary_floor"]
    assert (v.oracle_reward, v.floor_reward, v.canary_reward) == (0.8, 0.0, 0.3)
    v = verifier.verify(copy_env(grade=partial), task, work_dir=tmp_path / "b3", min_oracle_reward=0.8)
    assert v.failed_checks == ["semantic.canary_floor"]

    wrong_oracle = {"oracle": [{"content": f"The answer is {task.answer - 3}."}]}
    v = verifier.verify(toy_tools, task, work_dir=tmp_path / "c", controls=wrong_oracle)
    assert v.failed_checks == ["semantic.oracle_max", "semantic.floor_gap", "semantic.grader_sensitivity"]
    assert "semantic.canary_floor" not in v.checks  # no canary given, none checked

    count = [0]

    def drifting(t, ep):
        count[0] += 1
        g = toy_tools.grade(t, ep)
        return Grade(g.passed, g.reward - (0.01 if count[0] == 4 else 0.0), g.failures)  # the replay grades lower

    v = verifier.verify(copy_env(grade=drifting), task, work_dir=tmp_path / "d", min_oracle_reward=0.9)
    assert v.failed_checks == ["runtime.episode_determinism"]

    env = copy_env(task_errors=lambda t: ["no level"], episode_errors=lambda t, ep: [])
    v = verifier.verify(env, task, work_dir=tmp_path / "e", screen=lambda t: [{"screen": "8_gram"}])
    assert v.failed_checks == ["metadata.task_and_screen"] and v.screen == [{"screen": "8_gram"}]
    assert v.failures == ["no level"] and v.oracle_reward is None

    v = verifier.verify(toy_tools, task, work_dir=tmp_path / "e2", screen=lambda t: [{"screen": "13_word_run"}])
    assert v.failed_checks == ["metadata.task_and_screen"] and v.failures is None

    env = copy_env(episode_errors=lambda t, ep: [f"{len(ep.calls)} calls"])
    v = verifier.verify(env, task, work_dir=tmp_path / "f")
    assert v.failed_checks == ["runtime.episode_checks"] and v.failures == ["2 calls"]  # found twice, counted once
    seen = []
    env = copy_env(episode_errors=lambda t, ep: seen.append(ep) or [f"episode {len(seen)}"])
    v = verifier.verify(env, task, work_dir=tmp_path / "f2")
    assert v.failures == ["episode 1", "episode 2"] and len(seen) == 2

    def alternatives(t, ep, g):  # the toy's mutations, then the answer as a string: a valid alternative
        same = dataclasses.replace(ep, record={**(ep.record or {}), "answer": str(t.answer)})
        return [*toy_tools.mutations(t, ep, g), ("answer as text", same, True)]

    v = verifier.verify(copy_env(mutations=alternatives), task, work_dir=tmp_path / "f3")
    assert v.failed_checks == ["semantic.grader_sensitivity"]
    assert len(v.failures) == 1 and v.failures[0].startswith("the grader fails a valid alternative: answer as text (")

    def numeric(t, ep):  # reads the answer as a number, so the string form passes too
        answer = (ep.record or {}).get("answer")
        ok = answer is not None and float(answer) == t.answer
        return Grade(passed=ok, reward=float(ok), failures=[] if ok else ["wrong answer"])

    v = verifier.verify(copy_env(mutations=alternatives, grade=numeric), task, work_dir=tmp_path / "f4")
    assert v.passed and v.failures is None
    oracle = Episode(task=task.id, attempt=0, seed=0, record={"answer": task.answer})
    built = []

    def one_at_a_time():  # the next is built only once the last is graded
        for name, ep, *valid in alternatives(task, oracle, None):
            built.append(name)
            yield (name, ep, *valid)

    graded = []
    found = verifier.misses(lambda ep: graded.append(len(built)) or toy_tools.grade(task, ep), one_at_a_time())
    assert graded == [1, 2, 3] and len(found) == 1 and "answer as text" in found[0]

    def broken(t, policy, *, attempt, seed, work_dir):
        raise ConnectionError("the tool process died")

    v = verifier.verify(copy_env(run=broken), task, work_dir=tmp_path / "g")
    assert v.failed_checks == ["runtime.no_infra_error"] and v.infra_error
    assert v.infra_details[0] == "oracle: ConnectionError: the tool process died"
    v = verifier.verify(copy_env(controls=lambda t: {}), task, work_dir=tmp_path / "h")
    assert v.failed_checks == ["semantic.oracle_max"] and v.failures == ["the task has no oracle control"]


def test_a_suite_writes_its_verdicts_and_report(tmp_path):
    tasks = toy_tools.tasks("test")[:6]
    bad = tasks[2].id

    def controls(t):
        c = toy_tools.controls(t)
        return {**c, "oracle": [{"content": "no idea"}]} if t.id == bad else c

    report = verifier.verify_suite(copy_env(controls=controls), tasks, out_dir=tmp_path / "out",
                                   work_dir=tmp_path / "work", workers=3, stamp={"seed": 7})
    lines = [json.loads(x) for x in (tmp_path / "out" / "verdicts.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [x["task"] for x in lines] == [t.id for t in tasks]
    assert report["rejected"] == [bad] and len(report["accepted"]) == 5 and report["pass_rate"] == 5 / 6
    assert report["failed_checks"] == {"semantic.oracle_max": 1, "semantic.floor_gap": 1,
                                       "semantic.grader_sensitivity": 1}
    assert report["stamp"] == {"seed": 7} and sum(f["total"] for f in report["by_family"].values()) == 6
    assert json.loads((tmp_path / "out" / "report.json").read_text(encoding="utf-8")) == report
