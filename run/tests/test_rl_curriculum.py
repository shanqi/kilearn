"""T0: the curriculum (`kilearn_run.rl.curriculum`) on toy tasks, with a scripted evolver."""

from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass

import pytest

from kilearn_run.envs import Grade
from kilearn_run.rl.curriculum import Curriculum
from kilearn_run.rl.groups import Signal

pytestmark = pytest.mark.t0


@dataclass(frozen=True)
class T:
    id: str
    family: str = "f"
    behavior: str = "b"
    difficulty: str = "easy"


def tasks(n, families=("f", "g")):
    return [T(f"t{i}", family=families[i % len(families)]) for i in range(n)]


def outcome(cur, task, status, step, failures=()):
    passed = {"all_pass": 6, "all_fail": 0, "mixed": 3}[status]
    return cur.record(task, Signal(status, [], [], status == "mixed"), [Grade(k < passed, 0.0) for k in range(6)],
                      step=step, failures=failures)


class Evolver:
    def __init__(self, broken=()):
        self.seen_ids, self.made, self.broken = [], 0, set(broken)

    def seen(self, task):
        self.seen_ids.append(task.id)

    def harder(self, cur, parent):
        self.made += 1
        return T(f"{parent.id}+h", family=parent.family, difficulty="hard"), "strictly_harder"

    def replace(self, cur, retired):
        self.made += 1
        return T(f"{retired.id}+r", family=retired.family), "same_tier_fallback"

    def diagnose(self, cur, state, *, step):
        return {"task_id": state.task.id, "step": step, "validation_ok": state.task.id not in self.broken,
                "top": state.top_failures(3)}

    def summary(self):
        return {"made": self.made}


def test_round_robin_goes_round_skips_graduated_and_recycles_when_all_graduated():
    ts = tasks(5)
    cur = Curriculum(ts)
    assert [t.id for t in cur.draw(3, step=1)] == ["t0", "t1", "t2"]
    assert [t.id for t in cur.draw(3, step=2)] == ["t3", "t4", "t0"]
    for step in (3, 4):
        outcome(cur, ts[1], "all_pass", step)
    assert cur.graduated("t1") and cur.last_mode("t1") == "round_robin"
    assert "t1" not in [t.id for t in cur.draw(4, step=5)]
    for t in ts:
        for step in (6, 7):
            outcome(cur, t, "all_pass", step)
    assert len(cur.active_ids) == 0 and len(cur.draw(5, step=8)) == 5  # every task graduated: all come round again
    # the default carries on from a count into the tasks it could draw (here t2-t4), not from the last task drawn
    assert [t.id for t in cur.draw(3, exclude={"t0", "t1"}, step=9)] == ["t3", "t4", "t2"]


def drawn_by_waves(cur, steps):
    """A step's draws as a sampler's waves make them: 4 tasks, then 2 more excluding the first 4."""
    seen = []
    for step in range(1, steps + 1):
        first = [t.id for t in cur.draw(4, step=step)]
        seen += first + [t.id for t in cur.draw(2, exclude=set(first), step=step)]
    return seen


def test_round_robin_by_default_skips_tasks_when_the_excluded_change_between_draws():
    """Today's round robin, kept as the default because recorded runs' draws depend on it: 10 tasks drawn 4 then 2
    a step only ever draw t0-t3 and t8-t9."""
    cur = Curriculum(tasks(10))
    assert sorted(set(drawn_by_waves(cur, 5))) == ["t0", "t1", "t2", "t3", "t8", "t9"]
    assert cur.settings()["walk"] is False and cur.state()["last"] is None


def test_round_robin_with_walk_carries_on_from_the_last_task_drawn_and_reaches_every_task():
    ts = tasks(10)
    cur = Curriculum(ts, walk=True)
    assert drawn_by_waves(cur, 2) == ["t0", "t1", "t2", "t3", "t4", "t5", "t6", "t7", "t8", "t9", "t0", "t1"]
    assert cur.settings()["walk"] is True and cur.state()["last"] == "t1"
    for step in (3, 4):  # t2 and t3 graduate: skipped; the walk goes on past them
        outcome(cur, ts[2], "all_pass", step)
        outcome(cur, ts[3], "all_pass", step)
    assert [t.id for t in cur.draw(3, exclude={"t4"}, step=5)] == ["t5", "t6", "t7"]
    assert [t.id for t in cur.draw(4, step=6)] == ["t8", "t9", "t0", "t1"]
    for t in ts:  # every task graduated: all come round again, from where the walk was
        for step in (7, 8):
            outcome(cur, t, "all_pass", step)
    assert [t.id for t in cur.draw(3, exclude={"t3"}, step=9)] == ["t2", "t4", "t5"]


def test_graduation_asks_the_evolver_for_a_harder_task_once():
    ts = tasks(3)
    ev = Evolver()
    cur = Curriculum(ts, evolver=ev)
    assert ev.seen_ids == ["t0", "t1", "t2"]
    assert outcome(cur, ts[0], "all_pass", 1) is None
    made = outcome(cur, ts[0], "all_pass", 2)
    assert made.id == "t0+h" and cur.states["t0+h"].evolved and not cur.states["t0+h"].fallback
    assert ev.seen_ids[-1] == "t0+h" and cur.order[-1] == "t0+h"
    assert ("f", "b", "easy") in cur.mastered
    assert outcome(cur, ts[0], "all_pass", 3) is None  # already graduated: nothing more
    assert cur.summary()["evolved_kinds"] == {"strictly_harder": 1} and cur.summary()["made"] == 1


def test_a_mixed_group_breaks_the_streak():
    ts = tasks(2)
    cur = Curriculum(ts)
    outcome(cur, ts[0], "all_pass", 1)
    outcome(cur, ts[0], "mixed", 2)
    outcome(cur, ts[0], "all_pass", 3)
    assert not cur.graduated("t0")


def test_adaptive_sets_aside_retests_and_retires_a_task_that_never_passes():
    ts = tasks(4)
    ev = Evolver()
    cur = Curriculum(ts, adaptive=True, evolver=ev, quarantine_after=2, retest_every=3, max_retests=2)
    outcome(cur, ts[0], "all_fail", 1, ["no answer"])
    assert not cur.states["t0"].quarantined
    outcome(cur, ts[0], "all_fail", 2, ["no answer", "wrong tool"])
    st = cur.states["t0"]
    assert st.quarantined and st.next_retest_step == 5 and "t0" in cur.quarantined_ids
    assert st.top_failures(1) == ["no answer"] and cur.priority("t0") == 0.02
    assert "t0" not in cur.active_ids
    outcome(cur, ts[0], "all_fail", 5)  # first retest fails: tried again after 3 * 2 steps
    assert st.quarantined and st.retest_count == 1 and st.next_retest_step == 11
    made = outcome(cur, ts[0], "all_fail", 11)  # second: retired, and replaced
    assert st.retired and not st.quarantined and made.id == "t0+r" and cur.states["t0+r"].fallback
    assert [d["action"] for d in cur.zero_diagnostics] == ["quarantined", "retest_failed", "retired_after_retests"]
    s = cur.summary()
    assert s["zero_retired_events"] == 1 and s["evolved_zero_replacements"] == 1 and s["retired_zero_tasks"] == 1


def test_a_broken_task_is_retired_at_once_and_a_set_aside_task_can_recover():
    ts = tasks(4)
    cur = Curriculum(ts, adaptive=True, evolver=Evolver(broken={"t1"}), quarantine_after=1)
    outcome(cur, ts[1], "all_fail", 1)
    assert cur.states["t1"].retired and cur.zero_diagnostics[-1]["action"] == "retired_defect"
    outcome(cur, ts[2], "all_fail", 1)
    assert cur.states["t2"].quarantined
    outcome(cur, ts[2], "mixed", 4)
    assert not cur.states["t2"].quarantined and cur.zero_diagnostics[-1]["action"] == "recovered"


def test_max_retests_zero_retires_without_setting_aside():
    ts = tasks(2)
    cur = Curriculum(ts, adaptive=True, quarantine_after=1, max_retests=0)
    assert outcome(cur, ts[0], "all_fail", 1) is None  # no evolver: no replacement
    assert cur.states["t0"].retired and cur.zero_diagnostics[-1]["action"] == "retired_zero"


def test_a_graduated_task_that_fails_again_is_learned_again():
    ts = tasks(3)
    cur = Curriculum(ts, adaptive=True)
    for step in (1, 2):
        outcome(cur, ts[0], "all_pass", step)
    assert cur.graduated("t0") and cur.priority("t0") == 0.0
    outcome(cur, ts[0], "mixed", 3)
    assert not cur.graduated("t0") and cur.summary()["ungraduated_tasks"] == 1 and not cur.mastered


def test_adaptive_draws_are_distinct_repeatable_and_spread_over_modes():
    def run():
        ts = tasks(30, families=("a", "b", "c"))
        cur = Curriculum(ts, adaptive=True, explore=0.25, seed=7)
        seen = []
        for step in range(1, 25):
            drawn = cur.draw(8, step=step)
            ids = [t.id for t in drawn]
            assert len(set(ids)) == len(ids)
            seen.append(ids)
            for i, t in enumerate(drawn):
                outcome(cur, t, ("all_pass", "mixed", "all_fail")[(step + i) % 3], step)
        return seen, cur.summary()

    first, summary = run()
    assert run()[0] == first
    assert summary["explore_draws"] > 0 and summary["exploit_draws"] > 0
    assert summary["observed_explore_fraction"] > 0.15


def test_the_same_draws_in_another_process():
    code = ("from dataclasses import dataclass\nfrom kilearn_run.rl.curriculum import Curriculum\n"
            "@dataclass(frozen=True)\nclass T:\n id: str\n family: str\n behavior: str = 'b'\n difficulty: str = 'easy'\n"
            "c = Curriculum([T(f't{i}', 'abc'[i % 3]) for i in range(20)], adaptive=True, seed=3)\n"
            "print([t.id for s in range(1, 6) for t in c.draw(6, step=s)])")
    outs = {subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                           env={"PYTHONHASHSEED": h, "PATH": "/usr/bin:/bin"}).stdout for h in ("1", "99")}
    assert len(outs) == 1


def test_priors_seed_priority_and_bad_ones_are_counted():
    ts = tasks(4)
    priors = {"t0": (3, 6), "t1": (0, 6), "t2": "task_hash_mismatch", "t3": (7, 6)}
    cur = Curriculum(ts, adaptive=True, prior=lambda t: priors.get(t.id), quarantine_after=2)
    assert cur.priority("t0") == 1.0 and cur.states["t0"].ema_mixed == 0.85
    assert cur.priority("t1") == 0.12 and cur.states["t1"].ema_mixed == 0.15
    assert cur.states["t2"].prior_ignored == "task_hash_mismatch"
    assert cur.states["t3"].prior_ignored == "invalid_counts" and cur.summary()["priors_ignored"] == 2
    outcome(cur, ts[1], "all_fail", 1)  # never passed before: set aside one group sooner
    assert cur.states["t1"].quarantined


def test_health_floors():
    ts = tasks(6)
    cur = Curriculum(ts, adaptive=True)
    assert cur.health(min_tasks=4) == (True, None)
    for t in ts[:3]:
        for step in (1, 2):
            outcome(cur, t, "all_pass", step)
    ok, reason = cur.health(min_tasks=4)
    assert not ok and reason == "active_tasks=3 < floor 4"
    for t in ts[3:]:
        if t.family == "g":
            for step in (1, 2):
                outcome(cur, t, "all_pass", step)
    assert cur.health(min_tasks=0) == (False, "active_families=1 < floor 2")


def test_an_unknown_task_joins_when_recorded():
    cur = Curriculum(tasks(2))
    outcome(cur, T("new"), "mixed", 1)
    assert cur.order[-1] == "new" and cur.states["new"].groups_seen == 1


def test_bad_settings_are_refused():
    with pytest.raises(ValueError, match="at least one task"):
        Curriculum([])
    for kw, match in (({"explore": 0.0}, "explore"), ({"graduated_explore": 1.5}, "graduated_explore"),
                      ({"quarantine_after": 0}, "quarantine_after"), ({"retest_every": 0}, "retest_every"),
                      ({"max_retests": -1}, "max_retests")):
        with pytest.raises(ValueError, match=match):
            Curriculum(tasks(1), **kw)


def test_the_state_is_json_with_each_tasks_state_the_cursor_and_the_generator():
    import json
    import random

    ts = tasks(5)
    cur = Curriculum(ts, evolver=Evolver())
    cur.draw(3, step=1)
    outcome(cur, ts[0], "all_pass", 1)
    outcome(cur, ts[0], "all_pass", 2)  # graduates, and a harder task joins
    state = json.loads(json.dumps(cur.state()))
    assert state["cursor"] == 3 and state["order"] == ["t0", "t1", "t2", "t3", "t4", "t0+h"]
    assert state["states"]["t0"]["graduated"] and state["states"]["t0"]["all_pass_streak"] == 2
    assert state["states"]["t0+h"]["evolved"] and state["counts"] == {"graduated": 1}
    assert state["mastered"] == [["f", "b", "easy"]]
    picked = Curriculum(tasks(12, families=("a", "b", "c")), adaptive=True, seed=3)
    for step in (1, 2):
        picked.draw(4, step=step)
    state = json.loads(json.dumps(picked.state()))
    rng = random.Random()
    rng.setstate((state["rng"][0], tuple(state["rng"][1]), state["rng"][2]))
    assert [rng.random() for _ in range(3)] == [picked._rng.random() for _ in range(3)]  # it goes on from there
    assert state["draws"] == 8 and sum(state["family_draws"].values()) == 8 and state["step"] == 2


class KeepingEvolver(Evolver):
    """An Evolver that keeps its own state (what it has made, and the tasks it has seen) for a resume."""

    def state(self):
        return {"made": self.made}

    def restore(self, state):
        self.made = state["made"]


def test_a_restored_curriculum_draws_what_the_one_that_wrote_its_state_draws():
    """An adaptive curriculum with an evolver, mid-run (tasks graduated, set aside, retired, replaced and added): its
    state as JSON and the tasks it added, taken back by a curriculum built as it was, which then makes the same draws
    from the same outcomes and comes to the same state, the evolver's included."""
    import json

    def built():
        return Curriculum(tasks(12, families=("a", "b", "c")), adaptive=True, explore=0.3, seed=5, graduate_after=1,
                          evolver=KeepingEvolver(broken={"t4"}), quarantine_after=1, retest_every=2)

    def steps(cur, first, last):
        seen = []
        for step in range(first, last + 1):
            drawn = cur.draw(4, step=step)
            seen.append([t.id for t in drawn])
            for i, t in enumerate(drawn):
                outcome(cur, t, ("all_pass", "mixed", "all_fail")[(step + i) % 3], step, failures=[f"f{i}"])
        return seen

    cur = built()
    steps(cur, 1, 8)
    state = json.loads(json.dumps(cur.state()))
    added = [cur.states[i].task for i in cur.order[12:]]
    assert added and state["evolver"] == {"made": cur.evolver.made} and cur.counts["zero_retired"]
    again = built()
    again.restore(state, added)
    assert json.loads(json.dumps(again.state())) == state
    assert again.evolver.seen_ids == cur.evolver.seen_ids  # every task it holds, seen in the order it joined
    assert steps(again, 9, 16) == steps(cur, 9, 16)
    assert json.loads(json.dumps(again.state())) == json.loads(json.dumps(cur.state()))


def test_a_curriculum_refuses_a_state_it_cannot_take_back():
    import json

    cur = Curriculum(tasks(4), evolver=KeepingEvolver(), graduate_after=1)
    outcome(cur, cur.draw(1, step=1)[0], "all_pass", 1)  # t0 graduates: t0+h joins
    state = json.loads(json.dumps(cur.state()))
    with pytest.raises(ValueError, match="1 tasks the curriculum added are not given, e.g. \\['t0\\+h'\\]"):
        Curriculum(tasks(4), evolver=KeepingEvolver(), graduate_after=1).restore(state, [])
    with pytest.raises(ValueError, match="starting tasks are not this curriculum's"):
        Curriculum(tasks(5), evolver=KeepingEvolver(), graduate_after=1).restore(state, [T("t0+h")])
    with pytest.raises(ValueError, match="the evolver Evolver has no state\\(\\) and restore\\(\\)"):
        Curriculum(tasks(4), evolver=Evolver(), graduate_after=1).restore(state, [T("t0+h")])
    drawn = Curriculum(tasks(4), evolver=KeepingEvolver(), graduate_after=1)
    drawn.draw(1, step=1)
    with pytest.raises(ValueError, match="restored before it draws"):
        drawn.restore(state, [T("t0+h")])


def test_curriculum_imports_no_torch():
    code = "import sys, kilearn_run.rl.curriculum; print('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          check=True).stdout.strip() == "False"
