"""One environment made of several: each task of a suite played on the environment that suits it.

A suite may hold tasks that are played in different ways: most through one environment (an agent program, say) and a
few through another (one direct call). `Dispatch(default, cases)` is an environment that plays each task on the first
case whose `when(task)` is true, else on `default`, and asks that same environment for the task's key and family, the
try's outcome and its grade. A runner that takes one environment (`evals.env_probe.score`, `rl.groups`) then plays a
mixed suite in one run, each try classified and graded as its own environment would.

A case may change how its tasks are played. `unset` names keys of the policy's sampling the case drops, and
`sampling` is then laid over what is left: a key the case names replaces the policy's whole value (a nested mapping is
replaced, not merged). So a case can play its tasks without a setting the policy carries for the others (a chat
template switch, say) rather than only change it. `max_timeout` caps the policy's timeout (a lower one is kept). Every
other task is played under the policy as given.

`when` is code, so a run's settings say nothing of it: `describe(tasks)` is the routing as JSON (each case's
environment, sampling, unset keys and cap, and the ids of the tasks it takes), for a downstream project to record with
the run and compare before it reuses one; `settings()` is the same routing without the task ids, which an RL run
records (`rl.groups.GroupSampler.settings`) so that a resume under another routing is refused. `when` is asked again
at every lookup, so it gives the same answer for a task every time.

A dispatch has the required names (`NAME`, `tasks`, `task_key`, `task_family`, `run`, `grade`), `outcome` (the playing
environment's, else the default rule: `envs.outcome`) and `preflight` (each environment's that has one, once). It has
`task_to_json` and `task_from_json` when every environment it plays on has them: a task is written by the environment
that plays it, with that environment's NAME, and read back by the first environment of that NAME (the default first,
then the cases in order). It has none of the other optional names: a curriculum's `evolve`, or the verifier's
controls, use each environment on its own.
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
    """The tasks `when` is true for, played on `env` under the policy without the sampling keys named in `unset`,
    with `sampling` laid over what is left, and its timeout at most `max_timeout` seconds (None: the policy's)."""

    env: Environment
    when: Callable[[Any], bool]
    sampling: Mapping[str, Any] = field(default_factory=dict)
    max_timeout: float | None = None
    unset: Sequence[str] = ()

    def __post_init__(self) -> None:
        if not callable(self.when):
            raise TypeError(f"a case's `when` is a function of a task, got {self.when!r}")
        if not isinstance(self.sampling, Mapping):
            raise TypeError(f"a case's `sampling` is a mapping, got {type(self.sampling).__name__}")
        if self.max_timeout is not None and not float(self.max_timeout) > 0:
            raise ValueError(f"a case's `max_timeout` is a positive number of seconds, got {self.max_timeout!r}")
        if isinstance(self.unset, str) or not all(isinstance(key, str) for key in self.unset):
            raise TypeError(f"a case's `unset` is a sequence of sampling keys, got {self.unset!r}")
        object.__setattr__(self, "unset", tuple(dict.fromkeys(self.unset)))
        if both := sorted(set(self.unset) & set(self.sampling)):
            raise ValueError(f"a case sets or unsets a sampling key, not both: {', '.join(both)}")

    def policy(self, policy: Policy) -> Policy:
        """`policy` as this case plays its tasks."""
        timeout = policy.timeout if self.max_timeout is None else min(float(policy.timeout), float(self.max_timeout))
        kept = {key: value for key, value in policy.sampling.items() if key not in self.unset}
        return dataclasses.replace(policy, sampling={**kept, **self.sampling}, timeout=timeout)

    def routing(self) -> dict[str, Any]:
        """This case's routing as JSON: its environment's NAME, sampling and cap, and the keys it unsets where any."""
        return {"env": self.env.NAME, "sampling": dict(self.sampling), "max_timeout": self.max_timeout,
                **({"unset": list(self.unset)} if self.unset else {})}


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
        timeout cap, unset keys (where it has any) and the ids of `tasks` it takes (sorted)."""
        return {"name": self.NAME, "default": self.default.NAME,
                "cases": [{**case.routing(), "tasks": sorted(task.id for task in tasks if self.case(task) is case)}
                          for case in self.cases]}

    def settings(self) -> dict[str, Any]:
        """The routing as plain data, without task ids (a rounds folder's init/run.json, through the sampler's
        settings): `describe()` less each case's "tasks"."""
        return {"name": self.NAME, "default": self.default.NAME, "cases": [case.routing() for case in self.cases]}

    def _environments(self) -> list[Any]:
        return [self.default, *(case.env for case in self.cases)]

    def _codec(self, name: str) -> Callable[..., Any]:
        """Each environment's `name` method, the default's first; AttributeError when one of them has none, so that
        `getattr(dispatch, "task_to_json", None)` is None then, as for an environment without the pair."""
        found = [getattr(env, name, None) for env in self._environments()]
        if not all(callable(method) for method in found):
            raise AttributeError(f"{name}: not every environment of this dispatch has one")
        return getattr(self, f"_{name}")

    @property
    def task_to_json(self) -> Callable[[Any], dict[str, Any]]:
        """A task as JSON, written by the environment that plays it (only while every environment has the pair)."""
        return self._codec("task_to_json")

    @property
    def task_from_json(self) -> Callable[[Mapping[str, Any]], Any]:
        """A task written by `task_to_json`, read by the first environment of the NAME it was written with."""
        return self._codec("task_from_json")

    def _task_to_json(self, task: Any) -> dict[str, Any]:
        env = self.env(task)
        return {"env": env.NAME, "task": env.task_to_json(task)}

    def _task_from_json(self, data: Mapping[str, Any]) -> Any:
        env = next((env for env in self._environments() if env.NAME == data.get("env")), None)
        if env is None:
            raise ValueError(f"a task written by environment {data.get('env')!r}, which this dispatch does not play on")
        return env.task_from_json(data["task"])
