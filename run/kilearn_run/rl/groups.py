"""A step's groups: tasks drawn, each tried K times against the served policy, graded and turned into rows.

`GroupSampler.collect(step, policy)` draws tasks from a curriculum in waves until `groups` of them gave a learning
signal (a mixed group: some tries passed, some failed, under the default rule) or `max_draws` tasks were drawn:

- Each wave draws the groups still missing (within the draw budget), never a task already drawn this step, and runs
  K tries of each on a pool of `workers`. Every try of a task at step s gets `task_seed(seed, s, task_id)` and its
  slot k (`env.run(..., attempt=k, seed=...)`); the environment derives the try's sampling seed from both, so a step
  can be run again exactly, on any machine.
- A try is "ok", a "policy_failure" (the policy's own fault, kept in its group as a failure: a timeout, say) or
  "infra" (the server or the environment's programs failed; says nothing about the policy). The environment's
  `outcome(task, episode)` decides where it has one; otherwise an episode error is infra. Infra tries are run again,
  every infra slot of the group at once, up to `infra_retries` times, under the same seed. A try whose `outcome` or
  `grade` raised is a "grade_error": counted (`tries_grade_error`), not run again, and its group is skipped as one
  with an infra try is (`skipped_grade_error`); the step goes on.
- A policy failure keeps its grader's reward (marked failed) by default. With `policy_failure_reward`, it gets the
  failing reward instead, the one the signal's advantage form treats as a plain failure (the signal's `floor`
  where it has one, else 0), its grader's reward kept in its grade's details ("grader_reward"): a try that timed
  out, say, then never earns partial credit for what it did before it stopped.
- The wave's groups settle in draw order, each as soon as its own tries (and their retries) are in, while the rest
  of the wave runs on: so a group that trains is ready (`on_group`) long before the step ends, and always in the
  same order. Any try's result depends on its task, slot, seed and policy only, never on when it ran.
- A group counts only when all K tries are valid; otherwise it is skipped. `signal(task, grades)` gives its status,
  rewards and advantages (`drgrpo` by default: Dr.GRPO, r - mean(r), on mixed groups only; `partial(drgrpo,
  floor=0.0)` for rewards that penalise failures below 0, so that no failed try is ever rewarded).
- A group that contributes has its tries' calls made into rows (`rl.rows.episode_rows`), each sampled under the
  served policy's model, version and sampling. Any try whose calls are not exact, or that leaves no sampled token,
  makes the group corrupt: the step stops there (the wave's tries not yet started never start) and
  `StepTries.corrupt` says why (the trainer refuses the round).
  With `routing`, a call that comes back without usable routing is left out of the rows and counted, not corrupt;
  the step is corrupt at its end when more than `routing_left_out` of its policy calls were left out so (0 by default:
  any).
- The curriculum is told every complete group's outcome (`record`, with a sample of its failure reasons), and may
  return a harder task made from it.
- A `stop` Event, once set, ends the step where it is: no task is drawn and no try starts after it (the tries not yet
  started are cancelled), and no further group settles. The tries already running are waited for, their results
  dropped, and `StepTries.stopped` says the step was cut short (it never trains). A step whose groups have all
  settled by then is whole.

With `window=True` the step draws in a sliding window instead of waves, so its workers are not left waiting for a
wave's slowest try before the next tasks start:

- It holds the tasks the step still needs (one for each mixed group it lacks) and, past them, at most `ahead` tries
  more (2 x `workers` by default) of tasks it may not need. Each task is drawn as it enters the window: at the step's
  start, and as each group settles, in draw order. So what it draws depends on the outcomes of the groups before it,
  never on timing, and a task the curriculum adds as a group settles can be drawn later in the step, as between waves.
- Its tries run in draw order as workers free up. A try that failed for infrastructure is run again at the front of
  that order as soon as it is in, not once its group's turn comes.
- Groups settle in draw order, as in waves, and the step keeps the first `groups` mixed ones: once they have settled,
  no further try starts, and the tries still running are waited for and dropped. The counts say what the window drew
  and did not keep: `dropped_groups` (the tasks drawn that never settled), `dropped_tries` (their tries that ran) and
  `dropped_ms` (how long the step waited for those still running once it was done).
- With a curriculum whose `draw(n)` gives `draw(m)`'s tasks first for m < n (kilearn's does), a step whose first
  `groups` tasks are all mixed keeps the groups and rows the waved sampler does. The curriculum is told of the tasks
  the window drew ahead, though, so it may draw otherwise later; with `ahead` under `group_size`, no task is drawn
  ahead, and a curriculum that draws in a fixed order gives the waved sampler's draws at every step.
- Off by default: a recipe whose curriculum adds tasks within a step draws them at other points than waves do.
"""

from __future__ import annotations

import functools
import hashlib
import threading
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

from kilearn_run.envs import Environment, Episode, Grade, outcome
from kilearn_run.rl.rows import Row, episode_rows
from kilearn_run.serve import Policy

__all__ = ["Curriculum", "Group", "GroupSampler", "SKIPPED", "Signal", "StepTries", "Try", "attempt", "described",
           "drgrpo", "failing_reward", "failure_sample", "task_seed"]

KINDS = ("ok", "policy_failure", "infra")  # what an environment's `outcome` may say; "grade_error" is the sampler's
SKIPPED = ("skipped_infra", "skipped_grade_error", "corrupt")  # group statuses that never train
TICK = 0.05  # seconds: how often a step waiting for its tries looks at its `stop`


def task_seed(seed: int, step: int, task_id: str) -> int:
    """The seed of every try of `task_id` at `step`: the same in every process and on every machine."""
    offset = int.from_bytes(hashlib.sha256(task_id.encode()).digest()[:4], "little") % 9973
    return int(seed) + int(step) * 100003 + offset


@dataclass
class Signal:
    """A group's learning signal: its status ("mixed", "all_pass", "all_fail"), one reward and one advantage per try,
    and whether it trains this step."""

    status: str
    rewards: list[float]
    advantages: list[float]
    contributes: bool


_PLAIN = (str, int, float, bool, type(None))


def described(fn: Any) -> Any:
    """A callable (or a class) as plain data, for a run's record: "module.name"; a functools.partial as its
    function, with its arguments where they are plain (anything else by its type's name)."""
    if isinstance(fn, functools.partial):
        plain = lambda v: v if isinstance(v, _PLAIN) else type(v).__name__  # noqa: E731
        return {"function": described(fn.func), "args": [plain(a) for a in fn.args],
                "keywords": {k: plain(v) for k, v in sorted(fn.keywords.items())}}
    named = fn if hasattr(fn, "__qualname__") else type(fn)
    return f"{getattr(named, '__module__', None)}.{named.__qualname__}"


def drgrpo(task: Any, grades: Sequence[Grade], *, floor: float | None = None) -> Signal:
    """Dr.GRPO on the grades' rewards: advantage r - mean(r), no division by the spread. Only a mixed group (some
    passed, some not) trains; a group that all passed or all failed gets zero advantages.

    With `floor` (0 is the usual one) the baseline is max(mean, floor) and a failed try's advantage is at most 0.
    Where failures can score below the floor (penalties for the worst ones), a large group with few passes can have
    its mean fall under it, and r - mean would then reward a failed try for failing less badly than the rest; and a
    failure with partial credit above the mean is not rewarded either. While the mean is at or above the floor and
    no failure scores above it, the advantages are r - mean, as without one."""
    passed = sum(g.passed for g in grades)
    rewards = [float(g.reward) for g in grades]
    if passed in (0, len(grades)):
        return Signal("all_pass" if passed else "all_fail", rewards, [0.0] * len(grades), False)
    mean = sum(rewards) / len(rewards)
    if floor is None:
        return Signal("mixed", rewards, [r - mean for r in rewards], True)
    base = max(mean, float(floor))
    return Signal("mixed", rewards, [r - base if g.passed else min(0.0, r - base) for r, g in zip(rewards, grades)],
                  True)


class Curriculum(Protocol):
    """What the sampler needs of a curriculum (`kilearn_run.rl.curriculum` has one)."""

    def draw(self, n: int, *, exclude: set[str], step: int) -> list[Any]: ...

    def graduated(self, task_id: str) -> bool: ...

    def record(self, task: Any, signal: Signal, grades: Sequence[Grade], *, step: int,
               failures: Sequence[str]) -> Any: ...


@dataclass
class Try:
    """One try of a task: its slot in the group, seed, episode, grade (None for infra and grade_error), kind, the
    earlier tries of the same slot that failed for infrastructure (their errors), and, for a grade_error, what the
    environment's outcome or grade raised."""

    task: str
    slot: int
    seed: int
    episode: Episode
    grade: Grade | None
    kind: str
    retried: list[str] = field(default_factory=list)
    error: str | None = None


def attempt(env: Environment, task: Any, slot: int, seed: int, policy: Policy, work_dir: str | Path, *,
            grade_errors: bool = False, failing_reward: float | None = None) -> Try:
    """One try of `task` in `slot` under `seed`: run (an exception is an episode error), classified (the environment's
    `outcome`, else infra on an error), and graded unless infra; a policy failure never passes.

    With `grade_errors`, an exception from the environment's `outcome` or `grade` makes the try a "grade_error" (no
    grade; `Try.error` says what was raised) instead of ending the caller's work; without, it is raised, as before.
    With `failing_reward`, a policy failure's reward is that, its grader's kept in the details ("grader_reward");
    without, it keeps its grader's."""
    t0 = time.monotonic()
    try:
        episode = env.run(task, policy, attempt=slot, seed=seed, work_dir=Path(work_dir))
    except Exception as exc:  # noqa: BLE001 - one broken try never ends the step
        episode = Episode(task=task.id, attempt=slot, seed=seed, error=f"{type(exc).__name__}: {exc}",
                          seconds=round(time.monotonic() - t0, 3))
    try:
        kind = outcome(env, task, episode)
    except Exception as exc:
        if not grade_errors:
            raise
        return _grade_error(task, slot, seed, episode, "outcome", exc)
    if kind not in KINDS:
        raise ValueError(f"{env.NAME}.outcome returned {kind!r}, not one of {KINDS}")
    grade = None
    if kind != "infra":
        try:
            grade = env.grade(task, episode)
        except Exception as exc:
            if not grade_errors:
                raise
            return _grade_error(task, slot, seed, episode, "grade", exc)
        if kind == "policy_failure" and grade.passed:
            grade = Grade(passed=False, reward=grade.reward, failures=[*grade.failures, "policy failure: "
                                                                     f"{episode.error or 'did not finish'}"],
                          details=grade.details)
        if kind == "policy_failure" and failing_reward is not None:
            grade = Grade(passed=False, reward=float(failing_reward), failures=grade.failures,
                          details={**grade.details, "grader_reward": grade.reward})
    return Try(task=task.id, slot=slot, seed=seed, episode=episode, grade=grade, kind=kind)


def failing_reward(signal: Callable[..., Signal]) -> float:
    """The reward a signal's advantage form treats as a plain failure: its `floor` where it has one (drgrpo's, as a
    keyword of a functools.partial or an attribute), else 0."""
    floor = signal.keywords.get("floor") if isinstance(signal, functools.partial) else getattr(signal, "floor", None)
    return 0.0 if floor is None else float(floor)


def _grade_error(task: Any, slot: int, seed: int, episode: Episode, where: str, exc: Exception) -> Try:
    return Try(task=task.id, slot=slot, seed=seed, episode=episode, grade=None, kind="grade_error",
               error=f"{where}: {type(exc).__name__}: {exc}"[:2000])


@dataclass
class Group:
    task: str
    family: str
    status: str  # mixed, all_pass, all_fail, skipped_infra, skipped_grade_error, corrupt
    tries: list[Try]
    graduated: bool = False
    rewards: list[float] = field(default_factory=list)
    advantages: list[float] = field(default_factory=list)
    rows: list[Row] = field(default_factory=list)
    evolved: str | None = None
    problems: list[str] = field(default_factory=list)
    evolved_task: Any = None  # the task the curriculum added because of this group (its id is `evolved`)

    @property
    def passed(self) -> int:
        return sum(1 for t in self.tries if t.grade is not None and t.grade.passed)


@dataclass
class StepTries:
    """What a step's rollouts gave: its groups in draw order, the rows of those that train, and counts. `stopped`:
    the step's `stop` cut it short (groups were left to draw or settle), so it never trains."""

    step: int
    groups: list[Group] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)
    rows_counts: dict[str, int] = field(default_factory=dict)
    corrupt: list[str] = field(default_factory=list)
    seconds: float = 0.0
    stopped: bool = False

    @property
    def rows(self) -> list[Row]:
        return [r for g in self.groups if g.status not in SKIPPED for r in g.rows]

    def contributing(self) -> list[Group]:
        return [g for g in self.groups if g.rows and g.status not in SKIPPED]

    def bump(self, key: str, n: int = 1) -> None:
        self.counts[key] = self.counts.get(key, 0) + n


class _Drawn:
    """A task the draw window holds: by slot, its last run (`latest`), the infra tries run again before it
    (`earlier`), and whether that last run is the slot's (`final`); and how many runs it started (`runs`)."""

    def __init__(self, task: Any, graduated: bool, seed: int, k: int):
        self.task, self.graduated, self.seed, self.runs = task, graduated, seed, 0
        self.latest: list[Future] = [None] * k  # type: ignore[list-item] # each set as its slot first starts
        self.earlier: list[list[Try]] = [[] for _ in range(k)]
        self.final = [False] * k


# A try's rows are refused when any of these counts is not zero (the routing ones only when routing is replayed).
ROW_PROBLEMS = ("missing", "mismatch", "nonfinite", "usage_mismatch", "version_mismatch", "sampling_mismatch",
                "count_mismatch")


class GroupSampler:
    """Collects a step's groups (module docstring) from `env` (a registered environment module) and `curriculum`.
    `signal` is the group rule; `max_len` and `routing` go to the rows; `work_dir` holds the episodes' work folders.
    `window` draws in a sliding window instead of waves, running at most `ahead` tries (2 x `workers` by default) of
    tasks the step may not need."""

    def __init__(self, env: Environment, curriculum: Curriculum, *, group_size: int, groups: int,
                 max_draws: int | None = None, infra_retries: int = 2, workers: int = 8, seed: int = 0,
                 signal: Callable[[Any, Sequence[Grade]], Signal] = drgrpo, max_len: int = 24576,
                 routing: bool = False, routing_left_out: float = 0.0, work_dir: str | Path = ".",
                 policy_failure_reward: bool = False, window: bool = False, ahead: int | None = None):
        if group_size < 2:
            raise ValueError("a group needs at least 2 tries: one try has no baseline")
        if groups < 1:
            raise ValueError("a step needs at least one group")
        if not 0.0 <= routing_left_out < 1.0:
            raise ValueError(f"routing_left_out is a share in [0, 1), got {routing_left_out!r}")
        if not isinstance(window, bool):
            raise ValueError(f"window is True or False (ahead says how far it runs ahead), got {window!r}")
        if ahead is not None and not window:
            raise ValueError("ahead is how far the draw window runs ahead: it needs window=True")
        if ahead is not None and int(ahead) < 0:
            raise ValueError(f"ahead is a number of tries, at least 0, got {ahead!r}")
        self.routing_left_out = float(routing_left_out)
        self.env, self.curriculum, self.k, self.groups = env, curriculum, int(group_size), int(groups)
        self.max_draws = max(self.groups, int(max_draws or self.groups))
        self.infra_retries, self.workers, self.seed = int(infra_retries), max(1, int(workers)), int(seed)
        self.signal, self.max_len, self.routing, self.work_dir = signal, max_len, routing, Path(work_dir)
        self.policy_failure_reward = bool(policy_failure_reward)  # off: a policy failure keeps its grader's reward
        self._failing = failing_reward(signal) if self.policy_failure_reward else None
        self.window = window  # off: waves, as a run recorded before the window existed drew
        self.ahead = (2 * self.workers if ahead is None else int(ahead)) if window else None

    def settings(self) -> dict[str, Any]:
        """What this sampler was built with, as plain data (a rounds folder's init/run.json): the environment's name,
        the group rule, the curriculum's settings where it has them; no path. "window" only where it draws in one: a
        run recorded before the window existed has none, and resumes with a sampler that draws in waves.
        "env_settings" only where the environment has `settings()` (a dispatch's routing, `envs.dispatch`): a run on
        an environment without one records none, as before."""
        curriculum = getattr(self.curriculum, "settings", None)
        env_settings = getattr(self.env, "settings", None)
        return {"env": getattr(self.env, "NAME", None), "group_size": self.k, "groups": self.groups,
                "max_draws": self.max_draws, "infra_retries": self.infra_retries, "workers": self.workers,
                "seed": self.seed, "signal": described(self.signal), "max_len": self.max_len, "routing": self.routing,
                "routing_left_out": self.routing_left_out, "policy_failure_reward": self._failing,
                "curriculum": curriculum() if callable(curriculum) else described(type(self.curriculum)),
                **({"window": {"ahead": self.ahead}} if self.window else {}),
                **({"env_settings": env_settings()} if callable(env_settings) else {})}

    # -- one try

    def _try(self, task: Any, slot: int, seed: int, policy: Policy) -> Try:
        return attempt(self.env, task, slot, seed, policy, self.work_dir, grade_errors=True,
                       failing_reward=self._failing)

    # -- a step

    def collect(self, step: int, policy: Policy, *, stop: threading.Event | None = None,
                on_group: Callable[[Group], None] | None = None) -> StepTries:
        """The step's groups (module docstring). `stop`, once set, ends the step where it is (`StepTries.stopped`):
        no try starts and no group settles after it, and the step returns once the tries already running end.
        `on_group` is called with each group that trains, in draw order, as soon as it and every group drawn before
        it have settled (a group called so may still be followed by a corrupt one, or the step be stopped: the step
        is the trainer's only once it has ended whole). With `window`, in a sliding window (module docstring)."""
        if self.window:
            return self._collect_window(step, policy, stop=stop, on_group=on_group)
        out = StepTries(step=step)
        t0 = time.monotonic()
        drawn: set[str] = set()
        mixed = 0
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            while not out.corrupt and not out.stopped and mixed < self.groups and len(drawn) < self.max_draws:
                if stop is not None and stop.is_set():
                    out.stopped = True
                    break
                tasks = self.curriculum.draw(min(self.groups - mixed, self.max_draws - len(drawn)), exclude=drawn,
                                             step=step)
                if not tasks:
                    break
                graduated = {t.id: self.curriculum.graduated(t.id) for t in tasks}
                drawn.update(t.id for t in tasks)
                seeds = {t.id: task_seed(self.seed, step, t.id) for t in tasks}
                futures = {(t.id, k): pool.submit(self._try, t, k, seeds[t.id], policy) for t in tasks
                           for k in range(self.k)}
                submitted = list(futures.values())  # and every retry: what a stop cancels
                for task in tasks:  # each group in draw order, as soon as its own tries are in
                    if not _settled([futures[(task.id, k)] for k in range(self.k)], stop):
                        out.stopped = True
                        break
                    tries = [futures[(task.id, k)].result() for k in range(self.k)]
                    for _ in range(self.infra_retries):
                        again = [k for k, t in enumerate(tries) if t.kind == "infra"]
                        if not again:
                            break
                        retry = {k: pool.submit(self._try, task, k, seeds[task.id], policy) for k in again}
                        submitted.extend(retry.values())
                        if not _settled(list(retry.values()), stop):
                            out.stopped = True
                            break
                        for k, f in retry.items():
                            before = tries[k]
                            out.bump("infra_retries")
                            tries[k] = f.result()
                            tries[k].retried = [*before.retried, before.episode.error or "infra"]
                            if tries[k].kind != "infra":
                                out.bump("infra_recovered")
                    if out.stopped:
                        break
                    group = self._group(task, tries, graduated[task.id], step, policy, out)
                    out.groups.append(group)
                    if group.status == "corrupt":
                        out.corrupt.extend(group.problems)
                        for f in futures.values():  # the step ends here: tries not yet started never start
                            f.cancel()
                        break
                    if group.status == "mixed":
                        mixed += 1
                    if group.rows and on_group is not None:
                        on_group(group)
                if out.stopped:
                    for f in submitted:  # the step ends here: tries not yet started never start
                        f.cancel()
        return self._finish(out, len(drawn), t0)

    def _finish(self, out: StepTries, draws: int, t0: float) -> StepTries:
        """The step's time and counts, and its routing judged where it ended whole."""
        out.seconds = round(time.monotonic() - t0, 3)
        out.counts.update(groups=len(out.groups), draws=draws)
        if self.routing and not out.corrupt and not out.stopped:
            left = out.rows_counts.get("routing_missing", 0) + out.rows_counts.get("routing_mismatch", 0)
            policy_calls = out.rows_counts.get("policy", 0)
            if policy_calls and left / policy_calls > self.routing_left_out:
                out.corrupt.append(f"routing: {left} of the step's {policy_calls} policy calls carry no usable "
                                   f"routing ({left / policy_calls:.2%}, more than {self.routing_left_out:.2%})")
        return out

    def _collect_window(self, step: int, policy: Policy, *, stop: threading.Event | None,
                        on_group: Callable[[Group], None] | None) -> StepTries:
        """`collect` in a sliding window (module docstring). Only this thread draws and settles, at the step's start
        and after each group, so what is drawn and kept depends on the groups' outcomes in draw order alone. The tries
        start on the workers' own threads as each try before them lands, at most `workers` at a time, so a try that
        failed for infrastructure can be run again before any try that has not started."""
        out = StepTries(step=step)
        t0 = time.monotonic()
        spare = self.ahead // self.k  # tasks the window may hold past those the step still needs
        drawn: list[_Drawn] = []  # in draw order
        head = mixed = 0  # the first task drawn that has not settled; the mixed groups kept
        fresh: deque[tuple[_Drawn, int]] = deque()  # tries not yet started, in draw order
        again: deque[tuple[_Drawn, int]] = deque()  # infra tries to run again, before any in `fresh`
        lock = threading.Condition()
        running, starting, closed = 0, False, False

        def stopping() -> bool:
            return stop is not None and stop.is_set()

        def start() -> None:  # under the lock
            nonlocal running, starting
            if starting:  # a try that landed as it was submitted: the loop below goes on
                return
            starting = True
            try:
                while running < self.workers and not closed and not stopping() and (again or fresh):
                    d, k = (again or fresh).popleft()
                    running += 1
                    d.runs += 1
                    d.latest[k] = pool.submit(self._try, d.task, k, d.seed, policy)
                    d.latest[k].add_done_callback(functools.partial(landed, d, k))
            finally:
                starting = False

        def landed(d: _Drawn, k: int, f: Future) -> None:  # on the worker that ran the try
            nonlocal running
            with lock:
                running -= 1
                t = f.result() if f.exception() is None else None  # one that raised is raised as its group settles
                if (t is not None and t.kind == "infra" and len(d.earlier[k]) < self.infra_retries and not closed
                        and not stopping()):
                    d.earlier[k].append(t)
                    again.append((d, k))
                else:
                    d.final[k] = True
                start()
                lock.notify_all()

        def draw() -> None:  # this thread only: the tasks the window has room for
            want = min(self.groups - mixed + spare - (len(drawn) - head), self.max_draws - len(drawn))
            if want <= 0:
                return
            tasks = self.curriculum.draw(want, exclude={d.task.id for d in drawn}, step=step)
            made = [_Drawn(t, self.curriculum.graduated(t.id), task_seed(self.seed, step, t.id), self.k)
                    for t in tasks]
            with lock:
                drawn.extend(made)
                fresh.extend((d, k) for d in made for k in range(self.k))
                start()

        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            try:
                out.stopped = stopping()
                if not out.stopped:
                    draw()
                while not out.stopped and head < len(drawn):  # none left in the window: the curriculum gave no more
                    with lock:
                        while not stopping() and not all(drawn[head].final):
                            lock.wait(TICK if stop is not None else None)
                        out.stopped = stopping()  # looked at with the slots: a try the stop kept from its retry
                    if out.stopped:
                        break
                    d, head = drawn[head], head + 1
                    group = self._group(d.task, self._landed(d, out), d.graduated, step, policy, out)
                    out.groups.append(group)
                    if group.status == "corrupt":
                        out.corrupt.extend(group.problems)
                        break
                    if group.status == "mixed":
                        mixed += 1
                    if group.rows and on_group is not None:
                        on_group(group)
                    if mixed >= self.groups:
                        break
                    out.stopped = stopping()  # no task is drawn after a stop
                    if not out.stopped:
                        draw()
            finally:
                with lock:  # the step is decided: no try starts after this
                    closed = True
                    fresh.clear()
                    again.clear()
                decided = time.monotonic()
        dropped = drawn[head:]  # drawn, never settled: their tries that ran were waited for above
        out.bump("dropped_groups", len(dropped))
        out.bump("dropped_tries", sum(d.runs for d in dropped))
        out.bump("dropped_ms", round((time.monotonic() - decided) * 1000))
        return self._finish(out, len(drawn), t0)

    def _landed(self, d: _Drawn, out: StepTries) -> list[Try]:
        """A drawn task's tries once each slot's last run is in, each with the errors of the runs before it, counted
        as the waved sampler counts them: a round of retries at a time."""
        tries = [f.result() for f in d.latest]
        for k, t in enumerate(tries):
            if d.earlier[k]:
                t.retried = [e.episode.error or "infra" for e in d.earlier[k]]
        for n in range(1, self.infra_retries + 1):
            for k, t in enumerate(tries):
                if len(d.earlier[k]) >= n:
                    out.bump("infra_retries")
                    if len(d.earlier[k]) == n and t.kind != "infra":
                        out.bump("infra_recovered")
        return tries

    def _group(self, task: Any, tries: list[Try], graduated: bool, step: int, policy: Policy,
               out: StepTries) -> Group:
        family = self.env.task_family(task)
        for t in tries:
            out.bump(f"tries_{t.kind}")
            out.bump("tries_infra", len(t.retried))
        group = Group(task=task.id, family=family, status="skipped_infra", tries=tries, graduated=graduated)
        if any(t.kind == "infra" for t in tries):
            out.bump("groups_skipped_infra")
            return group
        if any(t.kind == "grade_error" for t in tries):  # skipped as an infra failure is, not run again
            group.status = "skipped_grade_error"
            out.bump("groups_skipped_grade_error")
            return group
        grades = [t.grade for t in tries]
        sig = self.signal(task, grades)
        group.status, group.rewards, group.advantages = sig.status, list(sig.rewards), list(sig.advantages)
        if sig.contributes:
            for t, reward, advantage in zip(tries, sig.rewards, sig.advantages):
                counts: dict[str, int] = {}
                rows = episode_rows(t.episode.calls, group=task.id, reward=reward, episode=t.slot, max_len=self.max_len,
                                    routing=self.routing, model=policy.model or None, version=policy.version or None,
                                    sampling=policy.sampling or None, counts=counts)
                for k, v in counts.items():
                    out.rows_counts[k] = out.rows_counts.get(k, 0) + v
                routed = {"missing": counts.get("routing_missing", 0), "mismatch": counts.get("routing_mismatch", 0)}
                bad = {k: counts[k] - routed.get(k, 0) for k in ROW_PROBLEMS if counts.get(k, 0) - routed.get(k, 0)}
                if bad or (not rows and not any(routed.values())):  # routing left out is the step's to judge
                    group.problems.append(f"{task.id}#{t.slot}: {bad or 'no sampled token'}")
                for row in rows:
                    row.advantage = advantage
                group.rows.extend(rows)
            if group.problems:
                group.status, group.rows = "corrupt", []
                out.bump("groups_corrupt")
                return group
        out.bump(f"groups_{group.status}")
        evolved = self.curriculum.record(task, sig, grades, step=step, failures=failure_sample(grades))
        if evolved is not None:
            group.evolved, group.evolved_task = evolved.id, evolved
            out.bump("evolved")
        return group


def _settled(futures: list[Future], stop: threading.Event | None) -> bool:
    """Wait for every one of `futures`: True once they are all in, False as soon as `stop` is set (they may be in
    by then, or not: either way the step stops there)."""
    pending = set(futures)
    while pending:
        if stop is not None and stop.is_set():
            return False
        _, pending = wait(pending, timeout=None if stop is None else TICK)
    return stop is None or not stop.is_set()


def failure_sample(grades: Sequence[Grade], *, limit: int = 3, width: int = 160) -> list[str]:
    """Up to `limit` distinct failure reasons of the failed tries, in order, each cut to `width` characters (what a
    curriculum shows when it makes a harder task)."""
    out: list[str] = []
    for g in grades:
        if g.passed:
            continue
        for reason in g.failures:
            text = str(reason).strip()[:width]
            if text and text not in out:
                out.append(text)
                if len(out) >= limit:
                    return out
    return out
