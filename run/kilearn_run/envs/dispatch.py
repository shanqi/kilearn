"""One environment made of several: each task of a suite played on the environment that suits it.

A suite may hold tasks that are played in different ways: most through one environment (an agent program, say) and a
few through another (one direct call). `Dispatch(default, cases)` is an environment that plays each task on the first
case whose `when(task)` is true, else on `default`, and asks that same environment for the task's key and family, the
try's outcome and its grade. A runner that takes one environment (`evals.env_probe.score`, `rl.groups`) then plays a
mixed suite in one run, each try classified and graded as its own environment would.

A case may change how its tasks are played. `sampling` is laid over the policy's sampling: a key the case names
replaces the policy's whole value (a nested mapping is replaced, not merged). `max_timeout` caps the policy's timeout
(a lower one is kept). Every other task is played under the policy as given.

`when` is code, so a run's settings say nothing of it: `describe(tasks)` is the routing as JSON (each case's
environment, sampling and cap, and the ids of the tasks it takes), for a downstream project to record with the run and
compare before it reuses one. `when` is asked again at every lookup, so it gives the same answer for a task every time.

A dispatch has the required names (`NAME`, `tasks`, `task_key`, `task_family`, `run`, `grade`), `outcome` (the playing
environment's, else the default rule: `envs.outcome`) and `preflight` (each environment's that has one, once). It has
none of the other optional names: a curriculum's `evolve`, or the verifier's controls, use each environment on its own.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from kilearn_run.envs import Environment, Episode, Grade, outcome
from kilearn_run.serve import Policy

__all__ = ["Case", "Dispatch"]


@dataclass(frozen=True)
class Case:
    """The tasks `when` is true for, played on `env` under the policy with `sampling` laid over its sampling and its
    timeout at most `max_timeout` seconds (None: the policy's)."""

    env: Environment
    when: Callable[[Any], bool]
    sampling: Mapping[str, Any] = field(default_factory=dict)
    max_timeout: float | None = None

    def __post_init__(self) -> None:
        if not callable(self.when):
            raise TypeError(f"a case's `when` is a function of a task, got {self.when!r}")
        if not isinstance(self.sampling, Mapping):
            raise TypeError(f"a case's `sampling` is a mapping, got {type(self.sampling).__name__}")
        if self.max_timeout is not None and not float(self.max_timeout) > 0:
            raise ValueError(f"a case's `max_timeout` is a positive number of seconds, got {self.max_timeout!r}")

    def policy(self, policy: Policy) -> Policy:
        """`policy` as this case plays its tasks."""
        timeout = policy.timeout if self.max_timeout is None else min(float(policy.timeout), float(self.max_timeout))
        return dataclasses.replace(policy, sampling={**policy.sampling, **self.sampling}, timeout=timeout)


@dataclass(frozen=True)
class Dispatch:
    """An environment that plays each task on the first of `cases` that takes it, else on `default` (module
    docstring). Its NAME is `name`, or the default environment's."""

    default: Environment
    cases: Sequence[Case] = ()
    name: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "cases", tuple(self.cases))
        for case in self.cases:
            if not isinstance(case, Case):
                raise TypeError(f"a dispatch's cases are Case, got {type(case).__name__}")

    @property
    def NAME(self) -> str:  # noqa: N802 - the environment protocol's name
        return self.name or self.default.NAME

    def case(self, task: Any) -> Case | None:
        """The case that takes `task`: the first whose `when` is true, or None (the default plays it)."""
        return next((case for case in self.cases if case.when(task)), None)

    def env(self, task: Any) -> Environment:
        """The environment that plays `task`."""
        case = self.case(task)
        return self.default if case is None else case.env

    def tasks(self, split: str) -> list[Any]:
        """Each environment's tasks of `split` that this dispatch plays on it: the default's first, then each case's
        in order. A task an environment lists that another one plays is left out there."""
        out = [task for task in self.default.tasks(split) if self.case(task) is None]
        for case in self.cases:
            out += [task for task in case.env.tasks(split) if self.case(task) is case]
        return out

    def task_key(self, task: Any) -> str:
        return self.env(task).task_key(task)

    def task_family(self, task: Any) -> str:
        return self.env(task).task_family(task)

    def run(self, task: Any, policy: Policy, *, attempt: int, seed: int, work_dir: Path) -> Episode:
        case = self.case(task)
        if case is None:
            return self.default.run(task, policy, attempt=attempt, seed=seed, work_dir=work_dir)
        return case.env.run(task, case.policy(policy), attempt=attempt, seed=seed, work_dir=work_dir)

    def outcome(self, task: Any, episode: Episode) -> str:
        return outcome(self.env(task), task, episode)

    def grade(self, task: Any, episode: Episode) -> Grade:
        return self.env(task).grade(task, episode)

    def preflight(self, policy: Policy | None, *, work_dir: Path | None) -> None:
        """Each environment's `preflight`, where it has one, once each (the default's first, then the cases' in
        order), under the policy as that environment's tasks are played."""
        done: list[Any] = []
        for env, case in ((self.default, None), *((case.env, case) for case in self.cases)):
            if any(env is seen for seen in done) or not hasattr(env, "preflight"):
                continue
            done.append(env)
            env.preflight(policy if case is None or policy is None else case.policy(policy), work_dir=work_dir)

    def describe(self, tasks: Sequence[Any] = ()) -> dict[str, Any]:
        """The routing as JSON: this dispatch's NAME, the default environment's, and each case's environment, sampling,
        timeout cap and the ids of `tasks` it takes (sorted)."""
        return {"name": self.NAME, "default": self.default.NAME,
                "cases": [{"env": case.env.NAME, "sampling": dict(case.sampling), "max_timeout": case.max_timeout,
                           "tasks": sorted(task.id for task in tasks if self.case(task) is case)}
                          for case in self.cases]}
