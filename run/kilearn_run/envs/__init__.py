"""Environments: where a policy acts over several turns, calls tools, and is graded.

A task source (`kilearn_run.sources`) asks one question and reads one answer. An environment runs an episode: the
policy, served by a server (`kilearn_run.serve`), is called as often as the episode needs, its tools act on a world
the environment keeps, and the environment grades what happened. Reinforcement learning on such episodes
(`kilearn_run.rl`), scoring a suite of them, and the run folder's records then work on any registered environment.

An environment is a module, or any object, with, by these names (`Environment`):

    NAME                            what it is called here
    tasks(split)                    its tasks for a split ("train", "test", or names of its own); each task has an `id`
    task_key(task)                  a fingerprint of the task's content: the same content, the same key, on every
                                    machine and in every process (draws, seeds and screens are keyed by it)
    task_family(task)               the family a task belongs to (a curriculum keeps families in play; a score can be
                                    read by family)
    run(task, policy, *, attempt, seed, work_dir) -> Episode
                                    one episode: every model call it made (`serve.Call`) and the environment's own
                                    record of what happened; an infrastructure failure is `Episode.error`, which says
                                    nothing about the policy. Its calls are sampled under `sampling_seed(seed,
                                    attempt)`: a group's tries share `seed` and differ by `attempt`
    grade(task, episode) -> Grade   the episode's verdict and reward

and, where it has them:

    cluster(task)                   the unit tasks come in, where they are not independent (a suite's bootstrap
                                    resamples by it)
    outcome(task, episode) -> str   what a try was: "ok", "policy_failure" (the policy's own fault: a timeout, say) or
                                    "infra" (says nothing about the policy). Without it, an episode error is infra and
                                    any other episode ok; `outcome(env, task, episode)` asks either way
    preflight(policy, *, work_dir)  checks made once before a run's first episode (the server, the environment's own
                                    programs); raises when episodes would be wasted. Runners call it by name: a check
                                    does not depend on which function a runner was handed
    evolve(task, grades, *, seed)   a harder task made from one the policy passed every time, or None
    task_to_json(task) -> dict      a task as JSON, and back: `task_from_json(task_to_json(t))` is a task equal to
    task_from_json(data) -> task    `t`, with the same id and content. A rounds folder keeps every task a curriculum
                                    adds mid-run this way (`rl.rounds`, NNN/tasks.jsonl, read with `read_tasks`);
                                    without them it keeps their ids only
    controls, task_errors, episode_errors, mutations, script_options
                                    what `kilearn_run.evals.verifier` plays and checks to verify a task's grader

Environments are a registry. A small example is built in (`toy_tools`, arithmetic with a calculator tool, for tests
and examples); a project adds its own with `register(module, by=)`. A suite whose tasks need different environments
is played as one through `envs.dispatch.Dispatch`, which plays each task on the environment that suits it.
"""

from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

from kilearn_run.serve import Call, Policy

__all__ = ["Environment", "Episode", "Grade", "OPTIONAL", "REQUIRED", "SEED_STRIDE", "environment", "outcome", "play",
           "register", "registered", "sampling_seed"]

REQUIRED = ("NAME", "tasks", "task_key", "task_family", "run", "grade")
OPTIONAL = ("cluster", "outcome", "preflight", "evolve", "task_to_json", "task_from_json", "controls", "task_errors",
            "episode_errors", "mutations", "script_options")
SEED_STRIDE = 9973  # a prime: the tries of a task, k apart, never share a sampling seed with a nearby task's


def sampling_seed(seed: int, attempt: int) -> int:
    """The seed a try's calls are sampled under: the group's `seed` moved by the try's slot. Every try of a group
    gets the same `seed` (rl.groups.task_seed), so a server that honours seeds would give a group the same sample
    over and over if an environment sent `seed` as it is."""
    return int(seed) + int(attempt) * SEED_STRIDE


@dataclass
class Episode:
    """What one try of a task did: its calls in order and the environment's record (anything JSON can hold). `error`
    marks an infrastructure failure (the server, a tool's process): such an episode is not graded and not trained on."""

    task: str
    attempt: int
    seed: int
    calls: list[Call] = field(default_factory=list)
    record: Any = None
    error: str | None = None
    seconds: float = 0.0

    def to_json(self) -> dict[str, Any]:
        return {"task": self.task, "attempt": self.attempt, "seed": self.seed,
                "calls": [c.to_json() for c in self.calls], "record": self.record, "error": self.error,
                "seconds": self.seconds}

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> "Episode":
        return cls(task=data["task"], attempt=int(data["attempt"]), seed=int(data["seed"]),
                   calls=[Call.from_json(c) for c in data.get("calls", ())], record=data.get("record"),
                   error=data.get("error"), seconds=float(data.get("seconds", 0.0)))


@dataclass
class Grade:
    """An episode's verdict: whether it passed, its reward, the reasons it failed, and the environment's details."""

    passed: bool
    reward: float
    failures: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


class Environment(Protocol):
    """The names every environment has (module docstring), for type hints: a module or any object with them matches.
    The optional ones (OPTIONAL) are looked up by name where they are used."""

    NAME: str

    def tasks(self, split: str) -> Sequence[Any]: ...

    def task_key(self, task: Any) -> str: ...

    def task_family(self, task: Any) -> str: ...

    def run(self, task: Any, policy: Policy, *, attempt: int, seed: int, work_dir: Path) -> Episode: ...

    def grade(self, task: Any, episode: Episode) -> Grade: ...


ENVIRONMENTS: dict[str, Environment] = {}
_BY: dict[str, str] = {}


def register(module: Environment, *, by: str) -> None:
    """Add an environment: a module, or any object, with the names above. Registering the same one again for the same
    project changes nothing; another under a name already taken, or the same name from another project, is refused."""
    missing = [name for name in REQUIRED if not hasattr(module, name)]
    if missing:
        raise ValueError(f"an environment module needs {', '.join(missing)}")
    if not isinstance(by, str) or not by:
        raise ValueError("register needs `by`, the project that adds the environment")
    name = module.NAME
    if not isinstance(name, str) or not name:
        raise ValueError(f"an environment's NAME is a non-empty string, got {name!r}")
    held = ENVIRONMENTS.get(name)
    if held is not None and (held is not module or _BY[name] != by):
        owner = "built in" if _BY[name] == "kilearn-run" else "registered by " + _BY[name]
        raise ValueError(f"environment {name!r} is already {owner}")
    ENVIRONMENTS[name], _BY[name] = module, by


def registered() -> dict[str, str]:
    """Every environment by name, with who added it (`kilearn-run` for the built-in ones)."""
    return dict(_BY)


def environment(name: str) -> Environment:
    """The environment of that name."""
    if name not in ENVIRONMENTS:
        raise KeyError(f"unknown environment {name!r}; have {', '.join(ENVIRONMENTS) or 'none'}")
    return ENVIRONMENTS[name]


def play(env: Environment, task: Any, policy: Policy, *, attempt: int, seed: int,
         work_dir: str | Path) -> tuple[Episode, Grade | None]:
    """One episode of `task` and its grade (None when the episode failed for infrastructure). An exception from the
    environment's `run` is recorded as the episode's error, so one broken try does not end a group of tries."""
    t0 = time.monotonic()
    try:
        episode = env.run(task, policy, attempt=attempt, seed=seed, work_dir=Path(work_dir))
    except Exception as exc:  # noqa: BLE001 - recorded, and the try counts as an infrastructure failure
        return Episode(task=task.id, attempt=attempt, seed=seed, error=f"{type(exc).__name__}: {exc}",
                       seconds=round(time.monotonic() - t0, 3)), None
    if episode.error is not None:
        return episode, None
    return episode, env.grade(task, episode)


def outcome(env: Environment, task: Any, episode: Episode) -> str:
    """What a try of `task` was: the environment's own `outcome(task, episode)` where it has one; otherwise "infra"
    for an episode that failed for infrastructure and "ok" for any other (`rl.groups.KINDS` names the kinds)."""
    return env.outcome(task, episode) if hasattr(env, "outcome") else ("infra" if episode.error else "ok")


from kilearn_run.envs import toy_tools  # noqa: E402 - the built-in example registers once the registry exists

register(toy_tools, by="kilearn-run")
