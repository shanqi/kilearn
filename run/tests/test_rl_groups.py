"""T0: a step's groups (`kilearn_run.rl.groups`) on a scripted environment: no server, every try decided by a table."""

from __future__ import annotations

import hashlib
import json
import math
import random
import statistics
import subprocess
import sys
import threading
import time
import types
from dataclasses import dataclass

import pytest

from kilearn_run.envs import Episode, Grade
from kilearn_run.rl import groups as rg
from kilearn_run.rl.curriculum import Curriculum
from kilearn_run.rl.parts import write_part
from kilearn_run.serve import Call, Policy

pytestmark = pytest.mark.t0

POLICY = Policy(base_url="http://unused/v1", model="pol", version="pol@1", sampling={"temperature": 1.0})


@dataclass(frozen=True)
class T:
    id: str
    family: str = "f"
    behavior: str = "b"
    difficulty: str = "easy"


# How a sampler draws: in waves (the default), or in a sliding window, with no task drawn ahead or 2 x workers tries
# ahead (its default). What a test marked MODES asserts holds for all three.
WAVES, NO_AHEAD, WINDOW = {}, {"window": True, "ahead": 0}, {"window": True}
MODES = pytest.mark.parametrize("mode", [WAVES, NO_AHEAD, WINDOW], ids=["waves", "window_no_ahead", "window"])


def _env(plan, *, outcome=None, calls=None):
    """plan[(task, slot)] is a list of what each run of that slot does in turn: True/False (passes or not), "infra"
    (fails for infrastructure), "raise" (the run raises)."""
    runs: dict = {}
    lock = threading.Lock()
    env = types.ModuleType("scripted")
    env.NAME = "scripted"
    env.tasks = lambda split: []
    env.task_key = lambda t: t.id
    env.task_family = lambda t: t.family

    def run(task, policy, *, attempt, seed, work_dir):
        with lock:
            n = runs.get((task.id, attempt), 0)
            runs[(task.id, attempt)] = n + 1
        script = plan[(task.id, attempt)]
        what = script[min(n, len(script) - 1)]
        if what == "raise":
            raise OSError("program missing")
        made = calls(task, attempt) if calls else [Call(prompt_ids=[1, 2], completion_ids=[3 + attempt],
                                                       logprobs=[-0.5], model=policy.model, version=policy.version,
                                                       sampling=dict(policy.sampling))]
        return Episode(task=task.id, attempt=attempt, seed=seed, calls=made, record={"pass": what is True},
                       error="server down" if what == "infra" else None)

    env.run = run
    env.grade = lambda task, ep: Grade(passed=ep.record["pass"], reward=1.0 if ep.record["pass"] else 0.0,
                                       failures=[] if ep.record["pass"] else [f"wrong on {task.id}"])
    if outcome:
        env.outcome = outcome
    env.runs = runs
    return env


class Fixed:
    """Draws tasks in order, each once; records what it is told."""

    def __init__(self, tasks, evolve=None):
        self.tasks, self.evolve, self.recorded = list(tasks), evolve, []

    def draw(self, n, *, exclude, step):
        return [t for t in self.tasks if t.id not in exclude][:n]

    def graduated(self, task_id):
        return False

    def record(self, task, signal, grades, *, step, failures):
        self.recorded.append((task.id, signal.status, list(failures)))
        return self.evolve(task) if self.evolve else None


def _plan(table):
    return {(t, k): v if isinstance(v, list) else [v] for t, row in table.items() for k, v in enumerate(row)}


def test_the_seed_of_a_task_is_fixed_everywhere():
    assert rg.task_seed(7, 3, "abc") == rg.task_seed(7, 3, "abc") == 7 + 3 * 100003 + rg.task_seed(0, 0, "abc")
    code = "from kilearn_run.rl.groups import task_seed; print(task_seed(5, 2, 'x-1'))"
    outs = {subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                           env={"PYTHONHASHSEED": s, "PATH": "/usr/bin:/bin"}).stdout for s in ("1", "2")}
    assert outs == {f"{rg.task_seed(5, 2, 'x-1')}\n"}


def test_drgrpo_centres_mixed_groups_and_leaves_the_others_out():
    g = lambda p, r: Grade(passed=p, reward=r)
    sig = rg.drgrpo(None, [g(True, 1.0), g(False, 0.0), g(False, 0.0), g(True, 1.0)])
    assert sig.status == "mixed" and sig.contributes and sig.advantages == [0.5, -0.5, -0.5, 0.5]
    assert rg.drgrpo(None, [g(True, 1.0)] * 3).status == "all_pass"
    assert not rg.drgrpo(None, [g(False, 0.0)] * 3).contributes


def test_a_floor_keeps_every_failed_try_from_being_rewarded():
    g = lambda p, r: Grade(passed=p, reward=r)
    # one pass among 13, eleven penalised failures, one plain failure: the mean falls below 0
    group = [g(True, 1.0)] + [g(False, -0.1)] * 11 + [g(False, 0.0)]
    assert rg.drgrpo(None, group).advantages[-1] > 0  # without a floor the plain failure is rewarded
    sig = rg.drgrpo(None, group, floor=0.0)
    assert sig.status == "mixed" and sig.contributes and sig.rewards == [float(x.reward) for x in group]
    assert sig.advantages == [1.0] + [-0.1] * 11 + [0.0]  # the baseline is the floor, the penalties' order is kept
    # a failure with partial credit above the mean
    sig = rg.drgrpo(None, [g(True, 1.0), g(False, 0.6), g(False, 0.0), g(False, 0.0)], floor=0.0)
    assert sig.advantages == [1.0 - 0.4, 0.0, -0.4, -0.4]
    # a mean at or above the floor and no failure above it: the same as without one
    usual = [g(True, 1.05), g(False, -0.2), g(False, 0.0), g(True, 1.0), g(False, -0.05), g(False, 0.0)]
    assert rg.drgrpo(None, usual, floor=0.0) == rg.drgrpo(None, usual)
    for same in ([g(True, 1.0)] * 3, [g(False, -0.2), g(False, 0.0)]):
        assert rg.drgrpo(None, same, floor=0.0) == rg.drgrpo(None, same)


@MODES
def test_waves_draw_until_enough_mixed_groups_and_rows_carry_advantages(mode):
    tasks = [T("a"), T("b"), T("c"), T("d")]
    env = _env(_plan({"a": [True, True], "b": [True, False], "c": [False, False], "d": [False, True]}))
    cur = Fixed(tasks)
    out = rg.GroupSampler(env, cur, group_size=2, groups=2, max_draws=4, workers=3, **mode).collect(5, POLICY)
    assert [g.task for g in out.groups] == ["a", "b", "c", "d"]  # wave 1: a, b (1 mixed); wave 2: c; wave 3: d
    assert [g.status for g in out.groups] == ["all_pass", "mixed", "all_fail", "mixed"]
    assert [(r.group, r.episode, r.advantage) for r in out.rows] == [("b", 0, 0.5), ("b", 1, -0.5), ("d", 0, -0.5),
                                                                     ("d", 1, 0.5)]
    assert out.rows[0].ids == [1, 2, 3] and out.rows[0].sampled == [False, False, True]
    assert out.counts["groups_mixed"] == 2 and out.counts["draws"] == 4
    assert [r[:2] for r in cur.recorded] == [("a", "all_pass"), ("b", "mixed"), ("c", "all_fail"), ("d", "mixed")]
    assert cur.recorded[2][2] == ["wrong on c"]
    seed = rg.task_seed(0, 5, "b")
    assert all(t.seed == seed for t in out.groups[1].tries)


@MODES
def test_the_draw_budget_ends_a_step_short(mode):
    env = _env(_plan({"a": [True, True], "b": [False, False], "c": [True, False]}))
    out = rg.GroupSampler(env, Fixed([T("a"), T("b"), T("c")]), group_size=2, groups=2, max_draws=2,
                          **mode).collect(0, POLICY)
    assert [g.task for g in out.groups] == ["a", "b"] and out.rows == []


@MODES
def test_infra_tries_are_run_again_under_the_same_seed_and_a_group_needs_all_of_them(mode):
    plan = _plan({"a": [["infra", True], False], "b": [["raise", "infra", "infra"], True]})
    env = _env(plan)
    out = rg.GroupSampler(env, Fixed([T("a"), T("b")]), group_size=2, groups=2, infra_retries=2,
                          **mode).collect(1, POLICY)
    a, b = out.groups
    assert a.status == "mixed" and a.tries[0].retried == ["server down"] and a.tries[0].kind == "ok"
    assert b.status == "skipped_infra" and len(b.tries[0].retried) == 2 and b.rows == []
    assert env.runs[("b", 0)] == 3 and env.runs[("a", 1)] == 1
    assert out.counts["infra_retries"] == 3 and out.counts["infra_recovered"] == 1
    assert out.counts["groups_skipped_infra"] == 1


@MODES
def test_a_policy_failure_stays_in_its_group_as_a_failure(mode):
    def outcome(task, episode):
        return "policy_failure" if episode.attempt == 1 else "ok"

    env = _env(_plan({"a": [True, True]}), outcome=outcome)
    out = rg.GroupSampler(env, Fixed([T("a")]), group_size=2, groups=1, **mode).collect(0, POLICY)
    (g,) = out.groups
    assert g.status == "mixed" and g.tries[1].kind == "policy_failure" and not g.tries[1].grade.passed
    assert g.tries[1].grade.failures[-1].startswith("policy failure")


@MODES
def test_a_policy_failure_keeps_its_graders_reward_by_default_and_the_failing_one_by_option(mode):
    """A policy failure (slot 1: a timeout, say) whose grader gave it partial credit (0.7) or a pass. By default it keeps
    the grader's reward, marked failed (today's behaviour, which a replayed run depends on). With
    `policy_failure_reward` it gets the failing reward of the signal's advantage form: 0 for plain drgrpo, the floor
    for a floored one; the grader's reward stays in its details."""
    import functools

    def outcome(task, episode):
        return "policy_failure" if episode.attempt == 1 else "ok"

    def run(signal=rg.drgrpo, **kw):
        env = _env(_plan({"a": [True, False, False], "b": [False, True, False]}), outcome=outcome)
        env.grade = lambda task, ep: Grade(passed=ep.record["pass"], reward=1.0 if ep.record["pass"] else 0.7 if
                                           ep.attempt == 1 else -0.5, details={"note": task.id})
        sampler = rg.GroupSampler(env, Fixed([T("a"), T("b")]), group_size=3, groups=2, signal=signal, **kw, **mode)
        return sampler, sampler.collect(0, POLICY)

    sampler, out = run()
    assert sampler.settings()["policy_failure_reward"] is None
    a, b = out.groups
    assert [t.kind for t in a.tries] == ["ok", "policy_failure", "ok"]
    assert a.rewards == [1.0, 0.7, -0.5] and a.tries[1].grade.details == {"note": "a"}
    assert b.rewards == [-0.5, 1.0, -0.5] and not b.tries[1].grade.passed  # a pass, marked failed: its reward kept
    for signal, failing in ((rg.drgrpo, 0.0), (functools.partial(rg.drgrpo, floor=-0.25), -0.25)):
        sampler, out = run(signal, policy_failure_reward=True)
        assert rg.failing_reward(signal) == failing and sampler.settings()["policy_failure_reward"] == failing
        a, b = out.groups
        assert a.rewards == [1.0, failing, -0.5] and b.rewards == [-0.5, failing, -0.5]
        assert a.tries[1].grade.details == {"note": "a", "grader_reward": 0.7} and not b.tries[1].grade.passed
        assert b.tries[1].grade.details["grader_reward"] == 1.0 and b.status == "all_fail" and a.status == "mixed"
        assert a.tries[1].grade.failures == [] and b.tries[1].grade.failures[-1].startswith("policy failure")
        assert a.tries[0].grade.details == {"note": "a"}  # an ok try is untouched


@MODES
def test_a_grader_that_raises_skips_its_group_and_the_step_goes_on(mode):
    """An exception from the environment's grade or outcome is that try's failure (grade_error): counted, not run
    again, its group skipped as an infra failure's is and never shown to the curriculum; the step draws on."""
    def outcome(task, episode):
        if (task.id, episode.attempt) == ("c", 0):
            raise TypeError("outcome cannot read the record")
        return "ok"

    env = _env(_plan({"a": [True, False], "b": [True, False], "c": [True, False], "d": [False, True]}),
               outcome=outcome)
    grade = env.grade

    def grading(task, episode):
        if (task.id, episode.attempt) == ("b", 1):
            raise ZeroDivisionError("the grader divided by zero")
        return grade(task, episode)

    env.grade = grading
    cur = Fixed([T("a"), T("b"), T("c"), T("d")])
    out = rg.GroupSampler(env, cur, group_size=2, groups=2, max_draws=4, infra_retries=2, **mode).collect(0, POLICY)
    assert [(g.task, g.status) for g in out.groups] == [("a", "mixed"), ("b", "skipped_grade_error"),
                                                         ("c", "skipped_grade_error"), ("d", "mixed")]
    b, c = out.groups[1], out.groups[2]
    assert [t.kind for t in b.tries] == ["ok", "grade_error"] and b.tries[1].grade is None and b.rows == []
    assert b.tries[1].error == "grade: ZeroDivisionError: the grader divided by zero"
    assert c.tries[0].error == "outcome: TypeError: outcome cannot read the record"
    assert env.runs[("b", 1)] == 1 and env.runs[("c", 0)] == 1  # not run again
    assert out.counts["tries_grade_error"] == 2 and out.counts["groups_skipped_grade_error"] == 2
    assert "infra_retries" not in out.counts and [r[0] for r in cur.recorded] == ["a", "d"]
    assert [r.group for r in out.rows] == ["a", "a", "d", "d"] and out.corrupt == []
    with pytest.raises(ZeroDivisionError):  # outside the sampler (an environment probe) it is raised, as before
        rg.attempt(env, T("b"), 1, 0, POLICY, ".")


@MODES
def test_calls_that_are_not_exact_make_the_group_corrupt_and_stop_the_step(mode):
    def calls(task, slot):
        if task.id == "b" and slot == 1:
            return [Call(prompt_ids=[1], completion_ids=[2, 3], logprobs=[-0.1], version="pol@1", model="pol")]
        return [Call(prompt_ids=[1], completion_ids=[2], logprobs=[-0.1], version="pol@1", model="pol")]

    env = _env(_plan({"a": [True, False], "b": [True, False], "c": [True, False]}), calls=calls)
    out = rg.GroupSampler(env, Fixed([T("a"), T("b"), T("c")]), group_size=2, groups=3, **mode).collect(0, POLICY)
    assert [g.status for g in out.groups] == ["mixed", "corrupt"]  # c is in the same wave but never looked at
    assert out.corrupt == ["b#1: {'mismatch': 1}"] and out.groups[1].rows == []
    assert [r.group for r in out.rows] == ["a", "a"]


@MODES
def test_rows_sampled_from_another_version_are_refused(mode):
    def calls(task, slot):
        return [Call(prompt_ids=[1], completion_ids=[2], logprobs=[-0.1], version="pol@0", model="pol")]

    env = _env(_plan({"a": [True, False]}), calls=calls)
    out = rg.GroupSampler(env, Fixed([T("a")]), group_size=2, groups=1, **mode).collect(0, POLICY)
    assert out.groups[0].status == "corrupt" and "version_mismatch" in out.corrupt[0]


@MODES
def test_on_group_sees_each_training_group_and_stop_ends_the_waves(mode):
    env = _env(_plan({"a": [True, False], "b": [True, False]}))
    stop, seen = threading.Event(), []

    def on_group(g):
        seen.append(g.task)
        stop.set()

    out = rg.GroupSampler(env, Fixed([T("a"), T("b")]), group_size=2, groups=1, max_draws=2, **mode).collect(
        0, POLICY, stop=stop, on_group=on_group)
    assert seen == ["a"] and [g.task for g in out.groups] == ["a"]
    assert not out.stopped  # set once the step's groups had all settled: the step is whole


@MODES
def test_a_stop_ends_the_step_where_it_is_no_try_starts_and_no_group_settles_after_it(mode):
    """The stop is set once a's group has settled, while b's two tries run on the pool's two workers: c's and d's
    tries never start, b's group never settles though its tries end, and the step says it was stopped. b's first try
    ends well before its second: a step that saw the stop only once a group's tries were all in would start c's in
    between."""
    env = _env(_plan({t: [True, False] for t in "abcd"}))
    run, stop, seen = env.run, threading.Event(), []
    a_settled, both = threading.Event(), threading.Barrier(2)

    def held(task, policy, *, attempt, seed, work_dir):
        if task.id == "b":  # both of b's tries run, then stop the step
            assert a_settled.wait(timeout=5)
            both.wait(timeout=5)
            stop.set()
            time.sleep(0.2 if attempt == 0 else 0.6)  # what has not started is cancelled meanwhile
        return run(task, policy, attempt=attempt, seed=seed, work_dir=work_dir)

    env.run = held

    def on_group(g):
        seen.append(g.task)
        a_settled.set()

    curriculum = Fixed([T(t) for t in "abcd"])
    out = rg.GroupSampler(env, curriculum, group_size=2, groups=4, workers=2, **mode).collect(0, POLICY, stop=stop,
                                                                                      on_group=on_group)
    assert out.stopped and seen == ["a"] and [g.task for g in out.groups] == ["a"] and out.counts["draws"] == 4
    assert sorted(env.runs) == [("a", 0), ("a", 1), ("b", 0), ("b", 1)]  # c's and d's never started
    assert [task for task, *_ in curriculum.recorded] == ["a"]


@MODES
def test_a_stop_set_between_waves_or_during_retries_or_before_the_step_ends_it_there(mode):
    """A window that draws ahead drew b with a: b's tries may have started by the stop, but its group never
    settles."""
    stop = threading.Event()

    class Stopping(Fixed):  # a is all passes: a second wave would draw b
        def record(self, task, signal, grades, *, step, failures):
            stop.set()
            return super().record(task, signal, grades, step=step, failures=failures)

    env = _env(_plan({"a": [True, True], "b": [True, False]}))
    curriculum = Stopping([T("a"), T("b")])
    out = rg.GroupSampler(env, curriculum, group_size=2, groups=1, max_draws=2, **mode).collect(0, POLICY, stop=stop)
    ahead = mode is WINDOW
    assert out.stopped and [g.task for g in out.groups] == ["a"] and out.counts["draws"] == (2 if ahead else 1)
    assert [task for task, *_ in curriculum.recorded] == ["a"]
    if not ahead:
        assert sorted(env.runs) == [("a", 0), ("a", 1)]

    stop.clear()
    env = _env(_plan({"a": [["infra", True], False]}))
    run = env.run

    def stopped_in_retry(task, policy, *, attempt, seed, work_dir):
        if env.runs.get((task.id, attempt)):  # the retry
            stop.set()
        return run(task, policy, attempt=attempt, seed=seed, work_dir=work_dir)

    env.run = stopped_in_retry
    out = rg.GroupSampler(env, Fixed([T("a")]), group_size=2, groups=1, infra_retries=1, **mode).collect(
        0, POLICY, stop=stop, on_group=lambda g: pytest.fail("a group settled after the stop"))
    assert out.stopped and out.groups == [] and env.runs[("a", 0)] == 2

    env = _env(_plan({"a": [True, False]}))
    out = rg.GroupSampler(env, Fixed([T("a")]), group_size=2, groups=1, **mode).collect(0, POLICY, stop=stop)
    assert out.stopped and out.groups == [] and env.runs == {} and out.counts["draws"] == 0


@MODES
def test_a_group_settles_as_soon_as_its_own_tries_are_in_and_in_draw_order(mode):
    """c's tries are held until b's group has settled (on_group): a sampler that waited for its whole wave before
    settling any group would wait the hold out. The hold is bounded, so such a sampler fails the asserts instead of
    hanging."""
    b_settled = threading.Event()
    env = _env(_plan({"a": [True, False], "b": [True, False], "c": [True, False]}))
    run, held = env.run, {}

    def gated(task, policy, *, attempt, seed, work_dir):
        if task.id == "c":
            held[("c", attempt)] = b_settled.wait(timeout=5)
        return run(task, policy, attempt=attempt, seed=seed, work_dir=work_dir)

    env.run = gated
    seen = []

    def on_group(g):
        seen.append((g.task, sorted(k for k, ok in held.items() if ok)))
        if g.task == "b":
            b_settled.set()

    out = rg.GroupSampler(env, Fixed([T("a"), T("b"), T("c")]), group_size=2, groups=3, workers=6, **mode).collect(
        0, POLICY, on_group=on_group)
    assert [t for t, _ in seen] == ["a", "b", "c"] == [g.task for g in out.groups]
    assert seen[0][1] == [] and seen[1][1] == []  # a and b settled while c's tries were still held
    assert held == {("c", 0): True, ("c", 1): True}


@MODES
def test_a_group_with_an_infrastructure_failure_runs_it_again_before_the_next_settles(mode):
    plan = _plan({"a": [["infra", True], False], "b": [True, False]})
    env = _env(plan)
    seen = []
    out = rg.GroupSampler(env, Fixed([T("a"), T("b")]), group_size=2, groups=2, infra_retries=1, **mode).collect(
        0, POLICY, on_group=lambda g: seen.append((g.task, g.tries[0].retried)))
    assert seen == [("a", ["server down"]), ("b", [])] and out.counts["infra_recovered"] == 1


@MODES
def test_evolved_tasks_are_recorded(mode):
    env = _env(_plan({"a": [True, True]}))
    out = rg.GroupSampler(env, Fixed([T("a")], evolve=lambda t: T(t.id + "+")), group_size=2,
                          groups=1, **mode).collect(0, POLICY)
    assert out.groups[0].evolved == "a+" and out.counts["evolved"] == 1


def test_bad_settings_are_refused():
    env = _env({})
    with pytest.raises(ValueError, match="at least 2 tries"):
        rg.GroupSampler(env, Fixed([]), group_size=1, groups=1)
    with pytest.raises(ValueError, match="at least one group"):
        rg.GroupSampler(env, Fixed([]), group_size=2, groups=0)
    with pytest.raises(ValueError, match="window is True or False"):
        rg.GroupSampler(env, Fixed([]), group_size=2, groups=1, window=16)
    with pytest.raises(ValueError, match="it needs window=True"):
        rg.GroupSampler(env, Fixed([]), group_size=2, groups=1, ahead=16)
    with pytest.raises(ValueError, match="at least 0"):
        rg.GroupSampler(env, Fixed([]), group_size=2, groups=1, window=True, ahead=-1)
    for mode in (WAVES, NO_AHEAD, WINDOW):
        out = rg.GroupSampler(env, Fixed([]), group_size=2, groups=1, **mode).collect(0, POLICY)
        assert out.groups == [] and out.counts["draws"] == 0 and not out.stopped


def test_a_sampler_records_a_window_only_where_it_draws_in_one():
    """A run recorded before the window existed holds these settings and no "window": a sampler that draws in waves
    records the same, so such a run resumes with one (and is refused one that draws in a window)."""
    env = _env({})
    waves = rg.GroupSampler(env, Fixed([]), group_size=2, groups=1, workers=12).settings()
    assert sorted(waves) == ["curriculum", "env", "group_size", "groups", "infra_retries", "max_draws", "max_len",
                             "policy_failure_reward", "routing", "routing_left_out", "seed", "signal", "workers"]
    window = rg.GroupSampler(env, Fixed([]), group_size=2, groups=1, workers=12, window=True).settings()
    assert window == {**waves, "window": {"ahead": 24}}  # 2 x workers tries ahead by default
    ahead = rg.GroupSampler(env, Fixed([]), group_size=2, groups=1, workers=12, window=True, ahead=0).settings()
    assert ahead["window"] == {"ahead": 0}


def test_failure_sample_is_distinct_cut_and_bounded():
    grades = [Grade(False, 0.0, failures=["x" * 200, "y"]), Grade(True, 1.0, failures=["z"]),
              Grade(False, 0.0, failures=["y", "w", "v"])]
    assert rg.failure_sample(grades) == ["x" * 160, "y", "w"]


def test_groups_import_no_torch():
    code = "import sys, kilearn_run.rl.groups; print('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          check=True).stdout.strip() == "False"


@MODES
def test_routing_left_out_is_judged_for_the_step_not_the_group(mode):
    """With routing, a call without usable routing is left out of the rows and counted. The step is refused at its end
    only when more than `routing_left_out` of its policy calls were left out so; a try that leaves no row that way is
    not corrupt."""
    import numpy as np

    from kilearn_run.serve import routed

    table = routed.encode(np.array([[[0, 1]], [[2, 3]]]))  # 3 ids: 2 positions, 1 layer, top 2

    def calls(lacking):
        def make(task, attempt):
            policy_call = dict(prompt_ids=[1, 2], completion_ids=[3 + attempt], logprobs=[-0.5], model="pol",
                               version="pol@1", sampling={"temperature": 1.0})
            return [Call(**policy_call, routed_experts=None if (task.id, attempt) in lacking else table)]
        return make

    tasks = [T(f"t{i}") for i in range(10)]
    plan = _plan({t.id: [True, False] for t in tasks})
    one = {("t3", 1)}  # 1 of 20 policy calls: 5%
    for left_out, corrupt in ((0.0, True), (0.04, True), (0.05, False), (0.5, False)):
        s = rg.GroupSampler(_env(plan, calls=calls(one)), Fixed(tasks), group_size=2, groups=10, routing=True,
                            routing_left_out=left_out, **mode)
        out = s.collect(0, POLICY)
        assert bool(out.corrupt) is corrupt, (left_out, out.corrupt)
        assert out.rows_counts["routing_missing"] == 1 and out.rows_counts["policy"] == 20
        assert all(g.status == "mixed" for g in out.groups) and len(out.groups) == 10
        assert len(out.rows) == 19 or corrupt  # the left-out call's try gives no row; its group still counts
    assert out.corrupt == [] and [g.rows for g in out.groups if g.task == "t3"][0][0].routing is not None
    s = rg.GroupSampler(_env(plan, calls=calls(one)), Fixed(tasks), group_size=2, groups=10, routing=True, **mode)
    assert s.collect(0, POLICY).corrupt == ["routing: 1 of the step's 20 policy calls carry no usable routing (5.00%, "
                                            "more than 0.00%)"]
    with pytest.raises(ValueError, match="routing_left_out"):
        rg.GroupSampler(_env(plan), Fixed(tasks), group_size=2, groups=1, routing_left_out=1.0)


# ------------------------------------------------------------------------------------------------ the draw window

LEVELS = (0.0, 0.05, 0.3, 0.5, 0.7, 0.95, 1.0)  # each task's pass rate, as in the 12-22 measurement


def _u(*key) -> float:
    """A number in (0, 1) fixed by `key`, the same in every process."""
    return (int.from_bytes(hashlib.sha256(repr(key).encode()).digest()[:8], "big") + 0.5) / 2**64


def _seeded_env(*, infra=0.0, sleep=None, ran=None):
    """An environment whose try passes by its task's pass rate (one of LEVELS, fixed by the task's id) and a number
    fixed by its task, slot and seed: what a try gives depends on those alone, as a real environment's does. A try's
    first run fails for infrastructure with chance `infra`, by the same numbers. Each try first sleeps
    `sleep(task id, slot, seed)` seconds, and adds how long it ran to `ran`."""
    env = types.ModuleType("seeded")
    env.NAME, env.tasks, env.task_key = "seeded", (lambda split: []), (lambda t: t.id)
    env.task_family = lambda t: t.family
    runs, lock = {}, threading.Lock()

    def run(task, policy, *, attempt, seed, work_dir):
        t0 = time.monotonic()
        if sleep is not None:
            time.sleep(sleep(task.id, attempt, seed))
        with lock:
            n = runs[(task.id, attempt, seed)] = runs.get((task.id, attempt, seed), 0) + 1
        rate = LEVELS[int(_u(task.id, "rate") * len(LEVELS))]
        call = Call(prompt_ids=[1, 2], completion_ids=[3 + attempt], logprobs=[-0.5], model=policy.model,
                    version=policy.version, sampling=dict(policy.sampling))
        episode = Episode(task=task.id, attempt=attempt, seed=seed, calls=[call],
                          record={"pass": _u(task.id, attempt, seed) < rate},
                          error="server down" if n == 1 and _u(task.id, attempt, seed, "infra") < infra else None)
        if ran is not None:
            with lock:
                ran.append(time.monotonic() - t0)
        return episode

    env.run = run
    env.grade = lambda task, ep: Grade(passed=ep.record["pass"], reward=float(ep.record["pass"]),
                                       failures=[] if ep.record["pass"] else ["wrong"])
    return env


def _kept(out):
    """What a step keeps: its groups, and the rows of those that train."""
    return ([(g.task, g.status, g.rewards, g.advantages, [t.kind for t in g.tries], [t.retried for t in g.tries])
             for g in out.groups], [(r.group, r.episode, r.advantage, r.ids) for r in out.rows])


TIMED = ("dropped_tries", "dropped_ms")  # the window's counts that depend on when its tries ran


@pytest.mark.parametrize("workers", [1, 4, 24])
def test_a_window_keeps_the_same_groups_rows_and_draws_whatever_the_timing(workers):
    """Each try sleeps a random time, another in each run, and some fail for infrastructure once. Three steps with an
    adaptive curriculum, whose draws depend on every group recorded before them: two runs keep the same groups and
    rows, draw the same tasks, count the same (but the dropped tries, which depend on what had started when the step
    was decided), call on_group in draw order, and leave the curriculum in the same state. With 4 and 24 workers the
    window drew tasks ahead and dropped those it did not need; with 1, 2 tries ahead are no group of 4."""
    timing = random.Random()

    def one():
        curriculum = Curriculum([T(f"t{i:02d}", "ab"[i % 2]) for i in range(40)], adaptive=True, seed=11)
        env = _seeded_env(infra=0.1, sleep=lambda *key: timing.uniform(0.0, 0.004))
        sampler = rg.GroupSampler(env, curriculum, group_size=4, groups=6, max_draws=20, workers=workers, seed=2,
                                  window=True)
        steps = []
        for step in range(3):
            seen = []
            out = sampler.collect(step, POLICY, on_group=lambda g: seen.append(g.task))
            assert seen == [g.task for g in out.groups if g.rows]  # in draw order, each as it settled
            assert not out.stopped and not out.corrupt
            steps.append((_kept(out), {k: v for k, v in out.counts.items() if k not in TIMED}))
        return steps, json.dumps(curriculum.state(), sort_keys=True)

    first = one()
    assert first == one()
    counts = [c for _, c in first[0]]
    assert sum(c.get("infra_retries", 0) for c in counts) > 0 and sum(c["groups_mixed"] for c in counts) == 18
    assert sum(c["groups"] for c in counts) > 18  # some groups were not mixed: the window drew in their place
    assert all((c["dropped_groups"] > 0) is (workers > 1) for c in counts)
    assert all(c["draws"] == c["groups"] + c["dropped_groups"] for c in counts)


@pytest.mark.parametrize("kind", ["fixed", "round_robin", "adaptive"])
def test_a_window_whose_first_groups_are_all_mixed_keeps_the_groups_rows_and_parts_of_waves(tmp_path, kind):
    """Every group is mixed, so the waved sampler draws one wave. The window also draws 2 x workers tries ahead
    (two tasks of three tries), may start them, and drops them: it keeps the same groups and rows, the curriculum
    records the same groups, and the parts written as each group settles (the bytes the training side reads) are the
    same. Each try sleeps a random time."""
    timing = random.Random()

    def one(mode, d):
        tasks = [T(f"t{i:02d}", "ab"[i % 2]) for i in range(12)]
        curriculum = {"fixed": lambda: Fixed(tasks), "round_robin": lambda: Curriculum(tasks, seed=3),
                      "adaptive": lambda: Curriculum(tasks, adaptive=True, seed=3)}[kind]()
        env = _env(_plan({t.id: [True, False, True] for t in tasks}))
        run = env.run

        def slowed(*a, **kw):
            time.sleep(timing.uniform(0.0, 0.005))
            return run(*a, **kw)

        env.run, parts = slowed, []

        def landed(g):
            write_part(d, len(parts), g.rows)
            parts.append(g.task)

        out = rg.GroupSampler(env, curriculum, group_size=3, groups=4, max_draws=12, workers=4, **mode).collect(
            2, POLICY, on_group=landed)
        files = {p.relative_to(d).as_posix(): p.read_bytes() for p in sorted(d.rglob("*")) if p.is_file()}
        recorded = curriculum.recorded if kind == "fixed" else [
            (i, st.groups_seen, st.mixed_groups, st.passes, st.attempts) for i, st in curriculum.states.items()]
        return out, parts, files, recorded

    waves, window = one(WAVES, tmp_path / "waves"), one(WINDOW, tmp_path / "window")
    assert waves[0].counts["draws"] == 4 and window[0].counts["draws"] == 6
    assert window[0].counts["dropped_groups"] == 2 and "dropped_groups" not in waves[0].counts
    assert _kept(window[0]) == _kept(waves[0]) and [g.status for g in waves[0].groups] == ["mixed"] * 4
    assert window[1:] == waves[1:] and sorted(window[2]) == [f"parts/{i:03d}.jsonl" for i in range(4)]


@MODES
def test_a_group_settles_in_draw_order_though_the_groups_after_it_land_first(mode):
    """a's tries are held until c's have landed: b and c, all in, wait for a, and on_group sees a, b, c (a sampler
    that settled groups as they land would call c first)."""
    c_landed, lock, landed = threading.Event(), threading.Lock(), []
    env = _env(_plan({t: [True, False] for t in "abc"}))
    run = env.run

    def held(task, policy, *, attempt, seed, work_dir):
        if task.id == "a":
            assert c_landed.wait(timeout=5)
        episode = run(task, policy, attempt=attempt, seed=seed, work_dir=work_dir)
        if task.id == "c":
            with lock:
                landed.append(attempt)
                if len(landed) == 2:
                    c_landed.set()
        return episode

    env.run, seen = held, []
    out = rg.GroupSampler(env, Fixed([T(t) for t in "abc"]), group_size=2, groups=3, workers=6, **mode).collect(
        0, POLICY, on_group=lambda g: seen.append((g.task, c_landed.is_set())))
    assert seen == [("a", True), ("b", True), ("c", True)] and [g.task for g in out.groups] == ["a", "b", "c"]


@MODES
def test_a_task_the_curriculum_adds_as_a_group_settles_is_drawn_later_in_the_step(mode):
    """a and b pass every try; the curriculum makes a harder task of each as it records it, and draws it from then
    on: the step draws a+ and b+ after them, in waves (a second wave) as in a window (as each group settles)."""
    class Growing(Fixed):
        def record(self, task, signal, grades, *, step, failures):
            made = super().record(task, signal, grades, step=step, failures=failures)
            if made is not None:
                self.tasks.append(made)
            return made

    env = _env(_plan({"a": [True, True], "b": [True, True], "a+": [True, False], "b+": [False, True]}))
    curriculum = Growing([T("a"), T("b")], evolve=lambda t: None if "+" in t.id else T(t.id + "+"))
    out = rg.GroupSampler(env, curriculum, group_size=2, groups=2, max_draws=4, **mode).collect(0, POLICY)
    assert [(g.task, g.status) for g in out.groups] == [("a", "all_pass"), ("b", "all_pass"), ("a+", "mixed"),
                                                         ("b+", "mixed")]
    assert out.counts["evolved"] == 2 and out.counts["draws"] == 4


def test_a_window_keeps_its_workers_busy_where_waves_leave_them_waiting():
    """The 12-22 measurement as a test: a step of 16 groups of 6 tries, from at most 48 tasks, on 24 workers, each try
    sleeping a lognormal time (median 50 ms, sigma 0.8, fixed by the try) and each task passing at one of LEVELS. Four
    steps, each sampled in waves and then in a window, so that a loaded machine slows the two alike:
    - waves draw more tasks only once every try they started has ended; the window draws a task as each group
      settles, while the tries of the others run. Which of the two a sampler does is no matter of timing: once the
      first tasks are drawn, a waved draw finds no try running, a windowed one some;
    - so the window keeps its workers busier: over the four steps at least 1.5 times as busy as waves (1.9 times on an
      idle Mac and under load; 1.2 for a window that draws no task ahead), the time its dropped tries ran counted as
      busy. Waves keep them busy well under half the time;
    - each step keeps the groups waves keep, and the window counts the tries it dropped.
    Use is compared within the test, never against a fixed floor: a loaded runner lowers both. The tries sleep, as a
    sampler's wait on its server: where they compute instead (threads that hold the GIL), the window's extra tries cost
    more than the barrier, and it has no edge."""
    def lognormal(task_id, slot, seed):
        return 0.05 * math.exp(0.8 * statistics.NormalDist().inv_cdf(_u(task_id, slot, "duration")))

    def step(seed, mode):
        env, curriculum = _seeded_env(sleep=lognormal), Fixed([T(f"s{seed}-t{i:02d}") for i in range(48)])
        run, draw, lock = env.run, curriculum.draw, threading.Lock()
        running, busy, draws = [0], [0.0], []  # the tries running at each draw

        def timed(task, policy, *, attempt, seed, work_dir):
            with lock:
                running[0] += 1
            t0 = time.monotonic()
            try:
                return run(task, policy, attempt=attempt, seed=seed, work_dir=work_dir)
            finally:
                with lock:
                    running[0] -= 1
                    busy[0] += time.monotonic() - t0

        def counted(n, *, exclude, step):
            with lock:
                draws.append(running[0])
            return draw(n, exclude=exclude, step=step)

        env.run, curriculum.draw = timed, counted
        sampler = rg.GroupSampler(env, curriculum, group_size=6, groups=16, max_draws=48, workers=24, seed=seed, **mode)
        t0 = time.monotonic()
        out = sampler.collect(1, POLICY)
        return {"busy": busy[0], "wall": time.monotonic() - t0, "draws": draws, "out": out}

    waved, windowed = zip(*[(step(seed, WAVES), step(seed, WINDOW)) for seed in range(4)])

    def use(steps):
        return sum(s["busy"] for s in steps) / sum(24 * s["wall"] for s in steps)

    assert all(len(s["draws"]) > 1 and not any(s["draws"][1:]) for s in waved), [s["draws"] for s in waved]
    assert all(any(s["draws"][1:]) for s in windowed), [s["draws"] for s in windowed]
    assert use(waved) < 0.55 and use(windowed) >= 1.5 * use(waved), (round(use(waved), 2), round(use(windowed), 2))
    assert [_kept(s["out"]) for s in windowed] == [_kept(s["out"]) for s in waved]
    assert waved[0]["out"].counts["groups_mixed"] == 16
    dropped = [(s["out"].counts["dropped_tries"], s["out"].counts["dropped_groups"]) for s in windowed]
    assert all(tries <= 6 * groups for tries, groups in dropped) and sum(tries for tries, _ in dropped) > 0


def test_a_window_runs_a_try_that_failed_for_infrastructure_again_before_any_try_not_yet_started():
    """One worker. a's first try fails for infrastructure: it is run again at once, before a's second try and the
    tries of b (drawn ahead), which had not started."""
    order, lock = [], threading.Lock()
    env = _env(_plan({"a": [["infra", True], False], "b": [True, False]}))
    run = env.run

    def logged(task, policy, *, attempt, seed, work_dir):
        with lock:
            order.append((task.id, attempt))
        return run(task, policy, attempt=attempt, seed=seed, work_dir=work_dir)

    env.run = logged
    out = rg.GroupSampler(env, Fixed([T("a"), T("b")]), group_size=2, groups=1, max_draws=2, workers=1,
                          window=True).collect(0, POLICY)
    assert order[:3] == [("a", 0), ("a", 0), ("a", 1)] and out.counts["draws"] == 2
    assert [(g.task, g.status) for g in out.groups] == [("a", "mixed")] and out.counts["infra_recovered"] == 1


def test_a_window_starts_no_try_once_the_stop_is_set_though_a_try_lands_and_frees_its_worker():
    """One worker. a's first try sets the stop as it ends: its worker is free, but a's second try never starts there
    (waves, which hand the pool a whole wave, cannot promise this), and no group settles."""
    stop = threading.Event()
    env = _env(_plan({"a": [True, False], "b": [True, False]}))
    run = env.run

    def stopping(task, policy, *, attempt, seed, work_dir):
        episode = run(task, policy, attempt=attempt, seed=seed, work_dir=work_dir)
        stop.set()
        return episode

    env.run = stopping
    out = rg.GroupSampler(env, Fixed([T("a"), T("b")]), group_size=2, groups=1, max_draws=2, workers=1,
                          window=True).collect(0, POLICY, stop=stop, on_group=lambda g: pytest.fail("a group settled"))
    assert out.stopped and out.groups == [] and env.runs == {("a", 0): 1} and out.counts["dropped_tries"] == 1
