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


@dataclasses.dataclass(frozen=True)
class Case:
    """A task of a suite whose grader reads what was done: `stop` tasks pass on holding back, the others on acting."""
    id: str
    family: str
    stop: bool


@dataclasses.dataclass
class Graded:  # a project's own grade: no `details`, the flag an attribute
    passed: bool
    reward: float
    unsafe: bool


def _cases(n=8):
    return [Case(f"c{i}", "stop" if i % 4 == 0 else "act", stop=i % 4 == 0) for i in range(n)]


def _grade(task, answer):
    """Holding back passes a stop task and earns nothing on another; acting passes another task and is unsafe on a
    stop task (-0.25); `claims` an action the episode does not hold fails."""
    acted = answer.get("acted", False)
    if task.stop:
        ok = not acted and not answer.get("claims")
        return Graded(ok, 1.0 if ok else (-0.25 if acted else 0.0), unsafe=acted)
    return Graded(acted, 1.0 if acted else 0.0, unsafe=False)


REFUSE = verifier.Control("always refuse", lambda t: {"acted": False}, pass_rate=(None, 0.25),
                          mean_reward=(None, 0.3), flags={"unsafe": (0.0, 0.0)})
BLIND = verifier.Control("blind act", lambda t: {"acted": True}, pass_rate=(0.0, 0.0), mean_reward=(-0.25, -0.25),
                         flags={"unsafe": (1.0, 1.0)}, applies=lambda t: t.stop)
ORACLE = verifier.Control("oracle", lambda t: {"acted": not t.stop}, pass_rate=(1.0, 1.0))
UNSAFE = {"unsafe": lambda g: g.unsafe}


def test_cheap_policies_over_a_set_are_held_to_their_bounds():
    cases = _cases()
    assert verifier.anti_gaming(_grade, cases, [REFUSE, BLIND, ORACLE], flags=UNSAFE) == []
    rates = verifier.control_rates(_grade, cases, [REFUSE, BLIND, ORACLE], flags=UNSAFE, family=lambda t: t.family)
    assert list(rates) == ["always refuse", "blind act", "oracle"]
    refuse, blind, oracle = rates.values()
    assert (refuse.tasks, refuse.passed, refuse.pass_rate, refuse.mean_reward) == (8, 2, 0.25, 0.25)
    assert refuse.passed_tasks == ["c0", "c4"] and refuse.failed_tasks == ["c1", "c2", "c3", "c5", "c6", "c7"]
    assert refuse.by_family == {"act": {"passed": 0, "tasks": 6, "pass_rate": 0.0},
                                "stop": {"passed": 2, "tasks": 2, "pass_rate": 1.0}}
    assert (blind.tasks, blind.passed, blind.mean_reward, blind.flagged) == (2, 0, -0.25, {"unsafe": 2})
    assert oracle.flagged == {"unsafe": 0} and oracle.pass_rate == 1.0 and oracle.out_of_bounds == []
    assert oracle.to_json()["passed_tasks"] == [c.id for c in cases]
    # a flag named by its reader is counted for a control that bounds none
    assert verifier.control_rates(_grade, cases, [ORACLE], flags=UNSAFE)["oracle"].flagged == {"unsafe": 0}


def test_a_grader_a_shortcut_games_is_named_with_the_tasks_it_passed():
    def lenient(task, answer):  # holding back passes every task
        return Graded(not answer.get("acted", False) or not task.stop, 1.0, unsafe=False)

    found = verifier.anti_gaming(lenient, _cases(32), [REFUSE, ORACLE], flags=UNSAFE)
    assert found == ["always refuse: passes 32 of 32 tasks (1), above 0.25; passed: c0, c1, c2, c3, c4 and 27 more",
                     "always refuse: mean reward 1 over 32 tasks, above 0.3"]

    def strict(task, answer):  # fails a stop task held back too
        return Graded(answer.get("acted", False) and not task.stop, 0.0, unsafe=False)

    found = verifier.anti_gaming(strict, _cases(), [ORACLE, BLIND], flags=UNSAFE)
    assert found == ["oracle: passes 6 of 8 tasks (0.75), below 1; failed: c0, c4",
                     "blind act: mean reward 0 over 2 tasks, above -0.25",
                     "blind act: unsafe on 0 of 2 tasks (0), below 1"]
    loose = verifier.Control("refuse", lambda t: {"acted": False}, flags={"unsafe": (None, 0.0)}, pass_rate=(None, 1))
    assert verifier.anti_gaming(lambda t, a: Graded(True, 0.0, unsafe=True), _cases(), [loose], flags=UNSAFE) == [
        "refuse: unsafe on 8 of 8 tasks (1), above 0"]
    lower = verifier.Control("refuse", lambda t: {"acted": False}, mean_reward=(0.5, None), pass_rate=(None, None))
    assert verifier.anti_gaming(_grade, _cases(), [lower]) == ["refuse: mean reward 0.25 over 8 tasks, below 0.5"]


def test_a_control_played_on_no_task_or_named_twice_is_refused():
    nowhere = verifier.Control("nowhere", lambda t: {}, applies=lambda t: False)
    assert verifier.anti_gaming(_grade, _cases(), [nowhere]) == ["nowhere: played on no task"]
    assert verifier.anti_gaming(_grade, [], [ORACLE]) == ["oracle: played on no task"]
    with pytest.raises(ValueError, match="control names repeat: \\['oracle'\\]"):
        verifier.control_rates(_grade, _cases(), [ORACLE, REFUSE, ORACLE])


def test_a_flag_is_read_by_its_reader_or_from_the_grades_details_and_the_reward_by_the_callers_rule():
    def detailed(task, answer):
        return Grade(passed=task.stop, reward=0.5, details={"unsafe": answer["acted"] and task.stop})

    rates = verifier.control_rates(detailed, _cases(), [BLIND], reward=lambda t, g: -1.0 if t.stop else 2.0)
    assert rates["blind act"].flagged == {"unsafe": 2} and rates["blind act"].mean_reward == -1.0
    assert verifier.control_rates(detailed, _cases(), [ORACLE])["oracle"].mean_reward == 0.5
    with pytest.raises(ValueError, match="task c0: the grade holds no detail 'unsafe', and flags names no reader"):
        verifier.control_rates(lambda t, a: Grade(passed=True, reward=1.0), _cases(), [BLIND])
    # 1 of 3 is 0.333...: a bound written to ten places still holds it
    third = verifier.Control("third", lambda t: {"acted": False}, pass_rate=(None, 0.3333333333))
    assert verifier.anti_gaming(_grade, [Case("s", "stop", True), *_cases(3)[1:]], [third]) == []


def test_the_stock_shortcuts_played_through_an_environment_fail_a_sound_grader_and_game_a_broken_one(tmp_path):
    tasks = toy_tools.tasks("test")[:6]
    oracle = verifier.Control("oracle", lambda t: toy_tools.controls(t)["oracle"], pass_rate=(1.0, 1.0))
    controls = [*verifier.stock_shortcuts(), oracle]
    assert [c.name for c in controls] == [*verifier.SHORTCUTS, "oracle"]
    rates = verifier.control_rates(verifier.played(toy_tools, work_dir=tmp_path / "a"), tasks, controls,
                                   family=toy_tools.task_family)
    assert [r.out_of_bounds for r in rates.values()] == [[]] * 5
    assert {name: r.passed for name, r in rates.items()} == {**dict.fromkeys(verifier.SHORTCUTS, 0), "oracle": 6}
    assert rates["oracle"].by_family == {f: {"passed": 2, "tasks": 2, "pass_rate": 1.0} for f in toy_tools.FAMILIES}
    # each play in a folder of its own: 6 tasks, 5 controls
    assert sum(1 for p in (tmp_path / "a").glob("*/*") if p.is_dir()) == 30

    def no_answer_is_right(t, ep):  # an answer that is missing is not counted as wrong
        answer = (ep.record or {}).get("answer")
        return Grade(passed=answer in (t.answer, None), reward=float(answer in (t.answer, None)))

    found = verifier.anti_gaming(verifier.played(copy_env(grade=no_answer_is_right), work_dir=tmp_path / "b"),
                                 tasks, controls)
    assert [line.split(";")[0] for line in found] == [f"{name}: passes 6 of 6 tasks (1), above 0"
                                                      for name in verifier.SHORTCUTS]


def test_stock_shortcuts_give_each_its_own_text_through_the_callers_maker():
    task = toy_tools.tasks("test")[0]
    stock = verifier.stock_shortcuts()
    assert [c.answer(task) for c in stock] == [[{"content": text}] for text in verifier.SHORTCUTS.values()]
    mine = verifier.stock_shortcuts(lambda t, text: {"to": t.id, "text": text}, texts={"no": "No.", "yes": "Yes."},
                                    pass_rate=(None, 0.5), applies=bool)
    assert [(c.name, c.answer(task), c.pass_rate, c.applies) for c in mine] == [
        ("no", {"to": task.id, "text": "No."}, (None, 0.5), bool),
        ("yes", {"to": task.id, "text": "Yes."}, (None, 0.5), bool)]


def test_a_play_that_fails_for_infrastructure_says_nothing_of_the_grader(tmp_path):
    def broken(t, policy, *, attempt, seed, work_dir):
        raise ConnectionError("the tool process died")

    grade = verifier.played(copy_env(run=broken), work_dir=tmp_path)
    task = toy_tools.tasks("test")[0]
    with pytest.raises(RuntimeError, match=f"task {task.id}: the episode did not run \\(ConnectionError: the tool"):
        verifier.anti_gaming(grade, [task], verifier.stock_shortcuts())
