"""A curriculum: which tasks a step draws, learned from how each task's groups went.

Two modes:

- Round robin (the default): every task not yet graduated, in order, a step's draws continuing where the last step's
  ended. When every task has graduated, all of them come round again. The place it carries on from is a count into
  the tasks it could draw that time (those not excluded or graduated), so when the tasks a step excludes change from
  draw to draw (a wave's second draw excludes its first's), it skips some: 10 tasks drawn 4 then 2 a step only ever
  draw t0-t3 and t8-t9. With `walk`, it carries on from the last task it drew instead, in the tasks' order, skipping
  the excluded and graduated: every task comes round. Off by default (the draws a recorded run made depend on it).
- Adaptive: each draw either exploits (a weighted pick favouring tasks likely to give a mixed group: priority from a
  running average of how often the task's groups were mixed and how close its pass rate is to one half, squared, with
  family balance within the step and overall, and a recency term) or, for `explore` of the draws, explores: a task
  due for a retest, a graduated task (`graduated_explore` of the explore draws, or at once when a family has no task
  left to learn), or a weighted pick favouring tasks seen little or not lately. A task whose groups all failed
  `quarantine_after` times in a row is diagnosed: a task found broken is retired (and replaced), any other is set
  aside and tried again every `retest_every` steps (doubling, up to 4x) up to `max_retests` times, then retired. A
  graduated task whose group is not all-pass again is learned again.

Either way, a task whose groups all passed `graduate_after` times in a row graduates, and the curriculum asks its
evolver for a harder task to take its place.

The task-specific work is the evolver's (`Evolver`): making a harder task or a replacement, deduplicating against
what the curriculum holds, and diagnosing a task that never passes. Without one, tasks still graduate and retire, and
no task is added. `prior(task)` may give a task's pass count from an earlier qualification run, (passes, attempts),
which seeds its priority; a string says why the task's prior was ignored.

The same seed and the same outcomes give the same draws, in any process: one `random.Random(seed)` decides every
weighted pick, in draw order.
"""

from __future__ import annotations

import dataclasses
import hashlib
import random
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Protocol, Sequence

from kilearn_run.envs import Grade

__all__ = ["Curriculum", "Evolver", "TaskState"]

MODES = ("round_robin", "exploit", "explore", "explore_graduated", "retest", "recycle")


@dataclass
class TaskState:
    """What the curriculum knows of one task."""

    task: Any
    attempts: int = 0
    passes: int = 0
    all_pass_streak: int = 0
    graduated: bool = False
    groups_seen: int = 0
    mixed_groups: int = 0
    all_pass_groups: int = 0
    all_fail_groups: int = 0
    all_fail_streak: int = 0
    last_status: str | None = None
    last_pass_rate: float | None = None
    last_step_drawn: int = -1
    ema_mixed: float = 0.5
    ema_pass_rate: float = 0.5
    prior_passes: int | None = None
    prior_attempts: int | None = None
    prior_ignored: str | None = None
    quarantined: bool = False
    retired: bool = False
    quarantined_at_step: int | None = None
    next_retest_step: int | None = None
    retest_count: int = 0
    failure_counts: dict[str, int] = field(default_factory=dict)
    diagnosis: dict[str, Any] | None = None
    evolved: bool = False
    fallback: bool = False

    @property
    def has_prior(self) -> bool:
        return self.prior_attempts is not None

    @property
    def prior_mixed(self) -> bool:
        return self.has_prior and 0 < (self.prior_passes or 0) < (self.prior_attempts or 0)

    def top_failures(self, n: int = 5) -> list[str]:
        return [m for m, _ in sorted(self.failure_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]]


class Evolver(Protocol):
    """The task-specific side of a curriculum."""

    def seen(self, task: Any) -> None:
        """A task joined the curriculum (every starting task too, in order): remember it, to deduplicate against."""

    def harder(self, curriculum: "Curriculum", parent: Any) -> tuple[Any, str] | None:
        """A harder task to follow `parent`, which just graduated, and its kind ("strictly_harder" or a fallback), or
        None."""

    def replace(self, curriculum: "Curriculum", retired: Any) -> tuple[Any, str] | None:
        """A fresh task in place of one retired for never passing, or None."""

    def diagnose(self, curriculum: "Curriculum", state: TaskState, *, step: int) -> dict[str, Any]:
        """The record of a task whose groups keep failing; "validation_ok" False retires it as broken."""

    def summary(self) -> dict[str, Any]: ...

    # Optional, for a run to be resumed (`Curriculum.restore`): what the evolver keeps beyond the tasks it has seen
    # (`seen`, which a restore calls again for each task the curriculum holds), as JSON, and taking it back.
    # def state(self) -> Any: ...
    # def restore(self, state: Any) -> None: ...


def _json(value: Any) -> Any:
    """`value` as JSON can hold it: mappings with string keys, sequences as lists, anything else not plain as its text."""
    if isinstance(value, (str, int, float, bool, type(None))):
        return value
    if isinstance(value, dict):
        return {str(k): _json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json(v) for v in value]
    return str(value)


def _attr(name: str) -> Callable[[Any], Any]:
    return lambda task: getattr(task, name)


class Curriculum:
    """Module docstring. `family`, `behavior` and `level` read a task's family, behaviour (within its family) and
    difficulty level; by default its attributes of those names (`level` reads `.difficulty`)."""

    def __init__(self, tasks: Sequence[Any], *, seed: int = 20261210, graduate_after: int = 2,
                 evolver: Evolver | None = None, adaptive: bool = False, explore: float = 0.20,
                 quarantine_after: int = 2, retest_every: int = 10, max_retests: int = 3, max_retests_per_step: int = 2,
                 graduated_explore: float = 0.25, prior: Callable[[Any], Any] | None = None,
                 family: Callable[[Any], str] = _attr("family"), behavior: Callable[[Any], str] = _attr("behavior"),
                 level: Callable[[Any], str] = _attr("difficulty"), walk: bool = False):
        if not tasks:
            raise ValueError("a curriculum needs at least one task")
        if not 0.0 < float(explore) <= 1.0:
            raise ValueError(f"explore must be in (0, 1], got {explore!r}")
        if not 0.0 <= float(graduated_explore) <= 1.0:
            raise ValueError(f"graduated_explore must be in [0, 1], got {graduated_explore!r}")
        if int(quarantine_after) < 1:
            raise ValueError(f"quarantine_after must be >= 1, got {quarantine_after!r}")
        if int(retest_every) < 1:
            raise ValueError(f"retest_every must be >= 1, got {retest_every!r}")
        if int(max_retests) < 0:
            raise ValueError(f"max_retests must be >= 0, got {max_retests!r}")
        self.seed = int(seed)
        self._rng = random.Random(seed)
        self.graduate_after = max(1, int(graduate_after))
        self.adaptive = bool(adaptive)
        self.explore = float(explore)
        self.graduated_explore = float(graduated_explore)
        self.quarantine_after = int(quarantine_after)
        self.retest_every = int(retest_every)
        self.max_retests = int(max_retests)
        self.max_retests_per_step = max(1, int(max_retests_per_step))
        self.evolver, self._prior = evolver, prior
        self.family, self.behavior, self.level = family, behavior, level
        self.families: frozenset[str] = frozenset(family(t) for t in tasks)
        self.behaviors: frozenset[tuple[str, str]] = frozenset((family(t), behavior(t)) for t in tasks)
        self.initial_tasks = len(tasks)
        self.states: dict[str, TaskState] = {t.id: self._state(t) for t in tasks}
        self.order: list[str] = [t.id for t in tasks]
        self.mastered: set[tuple[str, str, str]] = set()
        self.priors_ignored = sum(1 for st in self.states.values() if st.prior_ignored is not None)
        self.counts: Counter[str] = Counter()
        self.evolved_kinds: Counter[str] = Counter()
        self.zero_diagnostics: list[dict[str, Any]] = []
        self._cursor = 0
        self.walk = bool(walk)  # round robin from the last task drawn, not a count into a pool (module docstring)
        self._last: str | None = None  # the last task a round-robin draw gave, with `walk`
        self._modes: dict[str, str] = {}
        self._step = 0
        self._step_family: Counter[str] = Counter()
        self._family_draws: Counter[str] = Counter()
        self._behavior_draws: Counter[tuple[str, str]] = Counter()
        self._behavior_last: dict[tuple[str, str], int] = {}
        self._draws = 0
        self._step_retests = 0
        self._explore_acc = 0.0
        self._graduated_acc = 0.0
        if evolver is not None:
            for t in tasks:
                evolver.seen(t)

    def settings(self) -> dict[str, Any]:
        """What this curriculum was built with, as plain data (a rounds folder's init/run.json): its mode and rules,
        its seed, and its starting tasks by count and the sha256 of their ids in order (not the ids or the tasks)."""
        ids = "\n".join(str(t.id) for t in (self.states[i].task for i in self.order[: self.initial_tasks]))
        return {"mode": "adaptive" if self.adaptive else "round_robin", "seed": self.seed, "walk": self.walk,
                "graduate_after": self.graduate_after, "explore": self.explore,
                "graduated_explore": self.graduated_explore, "quarantine_after": self.quarantine_after,
                "retest_every": self.retest_every, "max_retests": self.max_retests,
                "max_retests_per_step": self.max_retests_per_step,
                "evolver": None if self.evolver is None else f"{type(self.evolver).__module__}."
                                                             f"{type(self.evolver).__qualname__}",
                "prior": self._prior is not None, "tasks": self.initial_tasks,
                "task_ids_sha256": hashlib.sha256(ids.encode("utf-8")).hexdigest()}

    def state(self) -> dict[str, Any]:
        """Everything its next draws depend on, as JSON (a rounds folder's NNN/curriculum.json): each task's state (its
        task by id), the order, the round-robin cursor (and, with `walk`, the last task drawn), the generator's state (random.getstate(), its tuples as
        lists: `random.Random().setstate((v, tuple(s), g))` takes it back), the adaptive draws' running counts, and
        what it has counted."""
        version, internal, gauss = self._rng.getstate()
        states = {i: {f.name: _json(getattr(st, f.name)) for f in dataclasses.fields(st) if f.name != "task"}
                  for i, st in self.states.items()}
        return {"order": list(self.order), "states": states, "cursor": self._cursor, "last": self._last,
                "rng": [version, list(internal), gauss], "step": self._step, "draws": self._draws,
                "step_retests": self._step_retests, "explore_acc": self._explore_acc,
                "graduated_acc": self._graduated_acc, "modes": dict(self._modes),
                "step_family": dict(self._step_family), "family_draws": dict(self._family_draws),
                "behavior_draws": sorted([f, b, n] for (f, b), n in self._behavior_draws.items()),
                "behavior_last": sorted([f, b, n] for (f, b), n in self._behavior_last.items()),
                "mastered": sorted(list(m) for m in self.mastered), "counts": dict(self.counts),
                "evolved_kinds": dict(self.evolved_kinds), "zero_diagnostics": _json(self.zero_diagnostics),
                **({"evolver": _json(self.evolver.state())} if callable(getattr(self.evolver, "state", None)) else {})}

    def restore(self, state: Mapping[str, Any], added: Sequence[Any] = ()) -> None:
        """Take back a `state()` written by a curriculum built as this one was (the same starting tasks and
        settings), to resume a run: its next draws are then the ones the curriculum that wrote it would have made.
        `added` are the tasks it had added (an RL rounds folder's tasks.jsonl, `kilearn_run.rl.rounds.read_tasks`),
        each joining as it did, its evolver told (`seen`); the evolver's own state is taken back with its
        `restore`. Called on a curriculum that has drawn nothing yet. Refused (ValueError) when the state's starting
        tasks are not this curriculum's, a task it added is not in `added`, or the curriculum has an evolver that
        cannot keep its own state (no `state` and `restore`): its next tasks would not be the run's."""
        start = self.order[: self.initial_tasks]
        if (self._step or self._draws or self._cursor or len(self.order) != self.initial_tasks
                or any(st.groups_seen for st in self.states.values())):
            raise ValueError("a curriculum is restored before it draws, records or adds anything")
        order = list(state["order"])
        if order[: self.initial_tasks] != start:
            raise ValueError("the state's starting tasks are not this curriculum's: it was written by another one")
        if self.evolver is not None and not (callable(getattr(self.evolver, "state", None))
                                             and callable(getattr(self.evolver, "restore", None))):
            raise ValueError(f"the evolver {type(self.evolver).__qualname__} has no state() and restore(): what it "
                             "keeps beyond the tasks it has seen cannot be taken back, so its next tasks would not be "
                             "the run's")
        if self.evolver is not None and "evolver" not in state:
            raise ValueError("the state holds no evolver state: it was written by a curriculum whose evolver kept none")
        by_id = {t.id: t for t in added}
        missing = [i for i in order[self.initial_tasks:] if i not in by_id]
        if missing:
            raise ValueError(f"{len(missing)} tasks the curriculum added are not given, e.g. {missing[:3]}")
        names = {f.name for f in dataclasses.fields(TaskState)} - {"task"}
        if set(state["states"]) != set(order) or any(set(v) != names for v in state["states"].values()):
            raise ValueError("the state's task states are not one of each of its tasks, with TaskState's fields")
        for i in order[self.initial_tasks:]:
            st = state["states"][i]
            self._add(by_id[i], evolved=bool(st["evolved"]), fallback=bool(st["fallback"]))
        for i, values in state["states"].items():
            for name, value in values.items():
                setattr(self.states[i], name, value)
        self._cursor, self._last = int(state["cursor"]), state["last"]
        version, internal, gauss = state["rng"]
        self._rng.setstate((version, tuple(internal), gauss))
        self._step, self._draws = int(state["step"]), int(state["draws"])
        self._step_retests = int(state["step_retests"])
        self._explore_acc, self._graduated_acc = float(state["explore_acc"]), float(state["graduated_acc"])
        self._modes = dict(state["modes"])
        self._step_family, self._family_draws = Counter(state["step_family"]), Counter(state["family_draws"])
        self._behavior_draws = Counter({(f, b): n for f, b, n in state["behavior_draws"]})
        self._behavior_last = {(f, b): n for f, b, n in state["behavior_last"]}
        self.mastered = {tuple(m) for m in state["mastered"]}
        self.counts, self.evolved_kinds = Counter(state["counts"]), Counter(state["evolved_kinds"])
        self.zero_diagnostics = list(state["zero_diagnostics"])
        if self.evolver is not None:
            self.evolver.restore(state["evolver"])

    # -- states

    def _state(self, task: Any, *, evolved: bool = False, fallback: bool = False) -> TaskState:
        st = TaskState(task=task, evolved=evolved, fallback=fallback)
        prior = self._prior(task) if self._prior is not None else None
        if isinstance(prior, str):
            st.prior_ignored = prior
        elif prior is not None:
            passes, attempts = prior
            if (isinstance(passes, int) and not isinstance(passes, bool) and isinstance(attempts, int)
                    and not isinstance(attempts, bool) and attempts > 0 and 0 <= passes <= attempts):
                st.prior_passes, st.prior_attempts = passes, attempts
                st.ema_pass_rate = passes / float(attempts)
                st.ema_mixed = 0.85 if st.prior_mixed else 0.15
            else:
                st.prior_ignored = "invalid_counts"
        return st

    def _add(self, task: Any, *, evolved: bool = False, fallback: bool = False) -> None:
        self.states[task.id] = self._state(task, evolved=evolved, fallback=fallback)
        self.order.append(task.id)
        if self.evolver is not None:
            self.evolver.seen(task)

    def _key(self, st: TaskState) -> tuple[str, str]:
        return self.family(st.task), self.behavior(st.task)

    @property
    def active_ids(self) -> list[str]:
        """Tasks still being learned, in order (adaptive: neither set aside nor retired)."""
        s = self.states
        if not self.adaptive:
            return [i for i in self.order if not s[i].graduated]
        return [i for i in self.order if not s[i].graduated and not s[i].quarantined and not s[i].retired]

    @property
    def active_families(self) -> set[str]:
        return {self.family(self.states[i].task) for i in self.active_ids}

    @property
    def active_behaviors(self) -> set[tuple[str, str]]:
        return {self._key(self.states[i]) for i in self.active_ids}

    @property
    def starved_behaviors(self) -> set[tuple[str, str]]:
        """Behaviours with graduated tasks and none left to learn."""
        return {self._key(st) for st in self.states.values() if st.graduated and not st.retired} - self.active_behaviors

    @property
    def quarantined_ids(self) -> list[str]:
        return [i for i in self.order if self.states[i].quarantined and not self.states[i].retired]

    @property
    def retired_ids(self) -> list[str]:
        return [i for i in self.order if self.states[i].retired]

    def graduated(self, task_id: str) -> bool:
        st = self.states.get(task_id)
        return bool(st and st.graduated)

    def last_mode(self, task_id: str) -> str:
        return self._modes.get(task_id, "exploit" if self.adaptive else "round_robin")

    def priority(self, task_id: str) -> float:
        """How likely a task's next group is to be mixed, in [0.02, 1]; 0 for graduated and retired tasks."""
        st = self.states.get(task_id)
        if st is None or st.graduated or st.retired:
            return 0.0
        if st.quarantined:
            return 0.02
        if st.groups_seen == 0:
            if st.has_prior:
                p0 = (st.prior_passes or 0) / float(st.prior_attempts or 1)
                if st.prior_mixed:
                    return round(0.65 + 0.35 * 4.0 * p0 * (1.0 - p0), 6)
                return 0.15 if (st.prior_passes or 0) >= (st.prior_attempts or 0) else 0.12
            return 0.42 if st.fallback else 0.55
        prio = 0.55 * st.ema_mixed + 0.45 * 4.0 * st.ema_pass_rate * (1.0 - st.ema_pass_rate)
        if st.last_status == "mixed":
            prio = min(1.0, prio + 0.15)
        elif st.last_status == "all_pass":
            prio *= 0.45
        elif st.last_status == "all_fail":
            prio *= 0.35
        return round(max(0.02, min(1.0, prio)), 6)

    def _balance(self, family: str, families: set[str]) -> float:
        if not families or self._draws <= 0:
            return 1.0
        share = (self._family_draws.get(family, 0) + 0.5) / (float(self._draws) + 0.5 * len(families))
        return max(0.5, min(2.0, (1.0 / float(len(families))) / max(share, 1e-6)))

    def _pick(self, ids: list[str], weights: list[float]) -> str:
        total = sum(w for w in weights if w > 0.0)
        if total <= 0.0:
            return ids[0]
        r, acc = self._rng.random() * total, 0.0
        for i, w in zip(ids, weights):
            if w <= 0.0:
                continue
            acc += w
            if r <= acc:
                return i
        return ids[-1]

    # -- draws

    def _walk(self, pool: list[str], n: int) -> list[str]:
        """Up to `n` of `pool`, in the tasks' order, starting after the last task drawn (from the first, before any)."""
        start = self.order.index(self._last) + 1 if self._last is not None else 0
        allowed = set(pool)
        walked = (self.order[(start + k) % len(self.order)] for k in range(len(self.order)))
        picked = [i for i in walked if i in allowed][: max(0, int(n))]
        if picked:
            self._last = picked[-1]
        return picked

    def draw(self, n: int, *, exclude: set[str] | frozenset[str] = frozenset(), step: int | None = None) -> list[Any]:
        """Up to `n` distinct tasks for a step, none of `exclude` (module docstring)."""
        excluded = set(exclude)
        s = self.states
        if not self.adaptive:
            pool = [i for i in self.order if not s[i].graduated and i not in excluded] or \
                   [i for i in self.order if i not in excluded]
            if not pool:
                return []
            if self.walk:
                picked = self._walk(pool, n)
            else:
                start = self._cursor % len(pool)
                picked = [pool[(start + k) % len(pool)] for k in range(min(n, len(pool)))]
                self._cursor = (start + len(picked)) % max(1, len(pool))
            for i in picked:
                self._modes[i] = "round_robin"
            return [s[i].task for i in picked]
        eff = int(step) if step is not None else self._step + 1
        if step is None or eff != self._step:
            self._step, self._step_family, self._step_retests = eff, Counter(), 0
        out: list[Any] = []
        taken: set[str] = set()
        for _ in range(max(0, int(n))):
            blocked = excluded | taken
            active = [i for i in self.order if not s[i].graduated and not s[i].quarantined and not s[i].retired
                      and i not in blocked]
            due = [i for i in self.order if s[i].quarantined and not s[i].retired and i not in blocked
                   and s[i].next_retest_step is not None and eff >= int(s[i].next_retest_step)
                   and s[i].retest_count < self.max_retests]
            grads = [i for i in self.order if s[i].graduated and not s[i].retired and i not in blocked]
            recycle = [i for i in self.order if not s[i].retired and i not in blocked] or \
                      [i for i in self.order if i not in blocked]
            if not active and not due and not recycle:
                break
            self._explore_acc += self.explore
            exploring = self._explore_acc >= 1.0 - 1e-9
            if exploring:
                self._explore_acc = max(0.0, self._explore_acc - 1.0)
                chosen, mode = self._explore(eff, active, due, grads, recycle)
            elif active:
                families = {self.family(s[i].task) for i in active}
                weights = []
                for i in active:
                    st = s[i]
                    fam = self.family(st.task)
                    balance = (1.0 / (1.0 + self._step_family[fam]) ** 1.75) * self._balance(fam, families)
                    if st.last_step_drawn == eff - 1:
                        recency = 0.65
                    elif st.last_step_drawn >= 0:
                        recency = 1.0 + 0.10 * min(max(0, eff - st.last_step_drawn - 1), 5)
                    else:
                        recency = 1.0
                    p = self.priority(i)
                    weights.append((p * p) * balance * recency)
                chosen, mode = self._pick(active, weights), "exploit"
            elif due:
                chosen, mode = due[0], "retest"
                self._step_retests += 1
            else:
                chosen, mode = recycle[self._rng.randrange(len(recycle))], "recycle"
            self.counts[f"{mode}_draws"] += 1
            st = s[chosen]
            st.last_step_drawn = eff
            self._modes[chosen] = mode
            fam, key = self.family(st.task), self._key(st)
            self._step_family[fam] += 1
            self._family_draws[fam] += 1
            self._behavior_draws[key] += 1
            self._behavior_last[key] = eff
            self._draws += 1
            taken.add(chosen)
            out.append(st.task)
        return out

    def _explore(self, eff: int, active: list[str], due: list[str], grads: list[str],
                 recycle: list[str]) -> tuple[str, str]:
        s = self.states
        # Starvation is measured over every task still being learned, not only those left this step, so a family with
        # one task drawn already does not take graduated exploration from behaviours that have none left.
        live = self.active_ids
        fam_live = Counter(self.family(s[i].task) for i in live)
        beh_live = Counter(self._key(s[i]) for i in live)
        starved_fam = [i for i in grads if fam_live.get(self.family(s[i].task), 0) == 0]
        starved_beh = [i for i in grads if beh_live.get(self._key(s[i]), 0) == 0]
        graduated_turn = False
        if grads and self.graduated_explore > 0.0:
            self._graduated_acc += self.graduated_explore
            if starved_fam or self._graduated_acc >= 1.0 - 1e-9:
                graduated_turn = True
                self._graduated_acc = max(0.0, self._graduated_acc - 1.0)
        if due and self._step_retests < self.max_retests_per_step:
            due.sort(key=lambda i: (int(s[i].next_retest_step or 0), self._step_family[self.family(s[i].task)],
                                    self._family_draws[self.family(s[i].task)]))
            self._step_retests += 1
            return due[0], "retest"
        if graduated_turn and grads:
            pool = starved_beh or grads
            pool.sort(key=lambda i: (0 if beh_live.get(self._key(s[i]), 0) == 0 else 1,
                                     self._behavior_last.get(self._key(s[i]), -1), s[i].last_step_drawn,
                                     self._behavior_draws[self._key(s[i])], self._family_draws[self.family(s[i].task)]))
            return pool[0], "explore_graduated"
        if active:
            families = {self.family(s[i].task) for i in active}
            weights = []
            for i in active:
                st = s[i]
                fam = self.family(st.task)
                since = max(1, eff - st.last_step_drawn) if st.last_step_drawn >= 0 else 6
                novelty = 1.0 / (1.0 + float(st.groups_seen))
                staleness = 1.0 + 0.25 * min(since, 8)
                balance = (1.0 / (1.0 + self._step_family[fam]) ** 1.5) * self._balance(fam, families)
                confirm = 1.35 if (st.last_status == "all_pass" or (st.evolved and st.groups_seen == 0)) else 1.0
                weights.append(novelty * staleness * balance * confirm)
            return self._pick(active, weights), "explore"
        if due:
            self._step_retests += 1
            return due[0], "retest"
        return recycle[self._rng.randrange(len(recycle))], "recycle"

    # -- outcomes

    def record(self, task: Any, signal: Any, grades: Sequence[Grade], *, step: int | None = None,
               failures: Sequence[str] = ()) -> Any:
        """Learn from one complete group of `task` (status from `signal`, pass count from `grades`); returns a task
        the curriculum added because of it (a harder one, or a replacement), or None."""
        st = self.states.get(task.id)
        if st is None:
            self._add(task)
            st = self.states[task.id]
        eff = int(step) if step is not None else max(1, self._step)
        status, k = signal.status, len(grades)
        passed = sum(1 for g in grades if g.passed)
        st.attempts += k
        st.passes += passed
        st.groups_seen += 1
        st.last_status = status
        rate = passed / float(max(1, k))
        st.last_pass_rate = rate
        mixed = 1.0 if status == "mixed" else 0.0
        if st.groups_seen == 1 and not st.has_prior:
            st.ema_mixed = 0.75 * mixed + 0.25 * 0.5
            st.ema_pass_rate = 0.75 * rate + 0.25 * 0.5
        else:
            alpha = 0.60
            st.ema_mixed = alpha * mixed + (1.0 - alpha) * st.ema_mixed
            st.ema_pass_rate = alpha * rate + (1.0 - alpha) * st.ema_pass_rate
        mastered = (self.family(task), self.behavior(task), self.level(task))
        replacement = None
        if status == "all_pass":
            st.all_pass_groups += 1
            st.all_pass_streak += 1
            st.all_fail_streak = 0
            if self.adaptive and st.quarantined:
                self._recover(st, eff)
        elif status == "all_fail":
            st.all_fail_groups += 1
            st.all_pass_streak = 0
            if self.adaptive and st.graduated:
                self._ungraduate(st, mastered)
            st.all_fail_streak += 1
            for reason in failures:
                text = str(reason).strip()[:160]
                if text:
                    st.failure_counts[text] = st.failure_counts.get(text, 0) + 1
            if self.adaptive and not st.retired:
                replacement = self._zero(st, eff)
        else:
            st.mixed_groups += 1
            st.all_pass_streak = 0
            st.all_fail_streak = 0
            if self.adaptive and st.graduated:
                self._ungraduate(st, mastered)
            if self.adaptive and st.quarantined:
                self._recover(st, eff)
        if replacement is not None:
            return replacement
        if st.all_pass_streak < self.graduate_after or st.graduated:
            return None
        st.graduated = True
        self.counts["graduated"] += 1
        self.mastered.add(mastered)
        made = self.evolver.harder(self, task) if self.evolver is not None else None
        return self._admit(made)

    def _admit(self, made: tuple[Any, str] | None, *, replacement: bool = False) -> Any:
        if made is None or made[0] is None:
            return None
        task, kind = made
        self._add(task, evolved=True, fallback=kind != "strictly_harder")
        self.evolved_kinds[kind] += 1
        if replacement:
            self.counts["zero_replacements"] += 1
        return task

    def _ungraduate(self, st: TaskState, mastered: tuple[str, str, str]) -> None:
        st.graduated = False
        self.counts["ungraduated"] += 1
        self.mastered.discard(mastered)

    def _recover(self, st: TaskState, step: int) -> None:
        st.quarantined, st.next_retest_step, st.retest_count = False, None, 0
        self.counts["zero_recovered"] += 1
        self._note(st.diagnosis or {"task_id": st.task.id, "family": self.family(st.task), "step": step}, "recovered")

    def _diagnose(self, st: TaskState, step: int) -> dict[str, Any]:
        if self.evolver is not None:
            diag = dict(self.evolver.diagnose(self, st, step=step))
        else:
            diag = {"task_id": st.task.id, "family": self.family(st.task), "step": step,
                    "top_failures": st.top_failures(3), "validation_ok": True, "validation_errors": []}
        st.diagnosis = diag
        return diag

    def _retire(self, st: TaskState, diag: dict[str, Any], action: str) -> Any:
        st.retired, st.quarantined, st.next_retest_step = True, False, None
        self.counts["zero_retired"] += 1
        self._note(diag, action)
        if self.evolver is None:
            return None
        return self._admit(self.evolver.replace(self, st.task), replacement=True)

    def _zero(self, st: TaskState, step: int) -> Any:
        """A complete group of `st`'s task all failed (adaptive): set it aside, retest it, or retire it."""
        if st.quarantined:
            st.retest_count += 1
            diag = self._diagnose(st, step)
            if not diag.get("validation_ok", True) or st.retest_count >= self.max_retests:
                return self._retire(st, diag, "retired_defect" if not diag.get("validation_ok", True)
                                    else "retired_after_retests")
            st.next_retest_step = step + self.retest_every * (2 ** min(st.retest_count, 2))
            self._note(diag, "retest_failed")
            return None
        # A task that never passed in its prior run is set aside one group sooner.
        threshold = (max(1, self.quarantine_after - 1) if st.has_prior and (st.prior_passes or 0) == 0
                     else self.quarantine_after)
        if st.all_fail_streak < threshold:
            return None
        diag = self._diagnose(st, step)
        if not diag.get("validation_ok", True):
            return self._retire(st, diag, "retired_defect")
        if self.max_retests == 0:
            return self._retire(st, diag, "retired_zero")
        st.quarantined, st.quarantined_at_step = True, step
        st.next_retest_step = step + self.retest_every
        self.counts["zero_quarantined"] += 1
        self._note(diag, "quarantined")
        return None

    def _note(self, diag: dict[str, Any], action: str) -> None:
        if len(self.zero_diagnostics) < 200:
            self.zero_diagnostics.append({**diag, "action": action})

    # -- health and summary

    def health(self, *, min_tasks: int = 16, min_families: int = 0) -> tuple[bool, str | None]:
        """Whether enough tasks and families are still being learned. `min_families` 0 means every family, in the
        adaptive mode."""
        ids = self.active_ids
        n, fams = len(ids), len({self.family(self.states[i].task) for i in ids})
        floor_tasks = min(max(0, int(min_tasks)), self.initial_tasks)
        floor_fams = (len(self.families) if int(min_families) <= 0 and self.adaptive
                      else min(max(0, int(min_families)), len(self.families)))
        reasons = []
        if floor_tasks > 0 and n < floor_tasks:
            reasons.append(f"active_tasks={n} < floor {floor_tasks}")
        if floor_fams > 0 and fams < floor_fams:
            reasons.append(f"active_families={fams} < floor {floor_fams}")
        return (False, "; ".join(reasons)) if reasons else (True, None)

    def summary(self) -> dict[str, Any]:
        c = self.counts
        explored = c["explore_draws"] + c["explore_graduated_draws"] + c["retest_draws"]
        drawn = c["exploit_draws"] + explored
        ids = self.active_ids
        out = {
            "adaptive": self.adaptive,
            "explore_fraction_target": self.explore if self.adaptive else 0.0,
            "all_fail_quarantine_streak": self.quarantine_after if self.adaptive else None,
            "zero_retest_interval_steps": self.retest_every if self.adaptive else None,
            "max_zero_retests": self.max_retests if self.adaptive else None,
            "active_tasks": len(ids),
            "active_families": len({self.family(self.states[i].task) for i in ids}),
            "initial_families": len(self.families),
            "active_behaviors": len({self._key(self.states[i]) for i in ids}),
            "initial_behaviors": len(self.behaviors),
            "starved_graduated_behaviors": sorted(f"{f}/{b}" for f, b in self.starved_behaviors),
            "graduated_tasks": c["graduated"],
            "ungraduated_tasks": c["ungraduated"],
            "quarantined_zero_tasks": len(self.quarantined_ids),
            "retired_zero_tasks": len(self.retired_ids),
            "priors_ignored": self.priors_ignored,
            "zero_quarantined_events": c["zero_quarantined"],
            "zero_retired_events": c["zero_retired"],
            "zero_recovered_events": c["zero_recovered"],
            "evolved_tasks": sum(self.evolved_kinds.values()),
            "evolved_kinds": dict(sorted(self.evolved_kinds.items())),
            "evolved_zero_replacements": c["zero_replacements"],
            "exploit_draws": c["exploit_draws"],
            "explore_draws": c["explore_draws"],
            "graduated_explore_draws": c["explore_graduated_draws"],
            "retest_draws": c["retest_draws"],
            "recycle_draws": c["recycle_draws"],
            "observed_explore_fraction": round(explored / float(drawn), 4) if drawn > 0 else 0.0,
            "draws_by_family": dict(sorted(self._family_draws.items())),
            "zero_diagnostics_sample": self.zero_diagnostics[:20],
        }
        if self.evolver is not None:
            out.update(self.evolver.summary())
        return out
