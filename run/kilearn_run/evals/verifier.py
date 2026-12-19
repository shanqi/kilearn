"""Verifying an environment's tasks before they train or score anything: does the grader tell right from wrong?

Each task's controls are played through the environment's own `run` and graded by its own `grade`, a scripted model
(`kilearn_run.serve.scripted`) standing in for the policy:

  metadata.task_and_screen   the environment finds nothing wrong with the task (`task_errors`) and the screen (an
                             overlap screen against evaluation content, `kilearn_run.data.overlap`) finds no hit
  runtime.no_infra_error     every control's episode ran
  semantic.oracle_max        the reference answer (the "oracle" control) passes with at least `min_oracle_reward`
  runtime.episode_checks     the environment finds nothing wrong with the oracle's episodes (`episode_errors`), where
                             it has that hook; a problem found in both is counted once
  semantic.floor_gap         doing nothing (the "floor" control, by default one empty reply) fails, at least
                             `min_floor_gap` below the oracle
  semantic.canary_floor      a known-wrong answer (the "canary" control), where the task has one, fails and earns no
                             more than doing nothing
  runtime.episode_determinism  the oracle played again, on a fresh stand-in, grades the same: verdict, failures,
                             number of model calls, reward (within 1e-6), and the grade details named
  semantic.grader_sensitivity  every mutation of the oracle's episode (`mutations`: the same episode with one thing
                             made wrong) fails, and every valid alternative among them (one thing changed that must
                             not matter, such as an equivalent wording) passes

The environment adds, as optional hooks by these names:

  controls(task) -> {"oracle": steps, "floor": steps, "canary": steps}   scripts (`serve.scripted` steps); only the
                                                                         oracle is required
  task_errors(task) -> [str]                       what is wrong with a task before it runs
  episode_errors(task, episode) -> [str]           what is wrong with an oracle's episode though it passed
  mutations(task, episode, grade) -> [(name, Episode)]   wrong copies of the oracle's episode; a valid alternative is
                                                         (name, Episode, True), in the same list and order
  script_options(task) -> dict                     keyword arguments for the stand-in (`user_text`, `render`)

`verify_suite` runs `verify` over tasks in a thread pool and writes verdicts.jsonl (task order) and report.json.
`misses` is the grader-sensitivity check alone, for an oracle's episode a project already holds.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from typing import Any

from kilearn_run.envs import Environment, Episode, Grade, play
from kilearn_run.serve.scripted import Script

__all__ = ["CHECKS", "FLOOR", "Verdict", "misses", "verify", "verify_suite"]

CHECKS = ("metadata.task_and_screen", "runtime.no_infra_error", "semantic.oracle_max", "runtime.episode_checks",
          "semantic.floor_gap", "semantic.canary_floor", "runtime.episode_determinism",
          "semantic.grader_sensitivity")
FLOOR = ({"content": ""},)


@dataclass
class Verdict:
    task: str
    family: str
    passed: bool
    failed_checks: list[str] = field(default_factory=list)
    checks: dict[str, bool] = field(default_factory=dict)
    oracle_reward: float | None = None
    floor_reward: float | None = None
    canary_reward: float | None = None
    replay_reward: float | None = None
    failures: list[str] | None = None
    screen: list[dict[str, Any]] | None = None
    infra_error: bool = False
    infra_details: list[str] | None = None

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def _hit(h: Any) -> dict[str, Any]:
    return asdict(h) if is_dataclass(h) else dict(h) if isinstance(h, Mapping) else {"hit": str(h)}


def misses(grade: Callable[[Episode], Grade], mutations: Iterable[Sequence[Any]]) -> list[str]:
    """What a grader gets wrong among `mutations` (the `mutations` hook's list: (name, episode) must fail, (name,
    episode, True) must pass), worded as semantic.grader_sensitivity reports it. Each is graded before the next is
    taken, so a generator may build them one at a time."""
    found = []
    for name, mutated, *marked in mutations:
        graded, valid = grade(mutated), bool(marked and marked[0])
        if valid and not graded.passed:
            found.append(f"the grader fails a valid alternative: {name} ({'; '.join(graded.failures)})")
        elif not valid and graded.passed:
            found.append(f"the grader passes a mutation: {name}")
    return found


def _play(env: Environment, task: Any, steps: Sequence[Any], options: Mapping[str, Any],
          work_dir: Path) -> tuple[Episode, Grade | None]:
    work_dir.mkdir(parents=True, exist_ok=True)
    with Script(steps, **options) as script:
        return play(env, task, script.policy(), attempt=0, seed=0, work_dir=work_dir)


def verify(env: Environment, task: Any, *, work_dir: str | Path, screen: Callable[[Any], Sequence[Any]] | None = None,
           controls: Mapping[str, Sequence[Any]] | None = None, min_oracle_reward: float = 1.0,
           min_floor_gap: float = 0.5, same_details: Sequence[str] = ()) -> Verdict:
    """The checks of the module docstring for one task, in that order; a task that fails the first, or whose
    controls do not run, stops there. `controls` overrides the environment's own."""
    v = Verdict(task=str(task.id), family=str(env.task_family(task)), passed=False)

    def check(name: str, ok: bool) -> bool:
        v.checks[name] = ok
        if not ok:
            v.failed_checks.append(name)
        return ok

    errors = list(env.task_errors(task)) if hasattr(env, "task_errors") else []
    hits = list(screen(task)) if screen is not None else []
    if not check("metadata.task_and_screen", not errors and not hits):
        v.failures, v.screen = errors or None, [_hit(h) for h in hits] or None
        return v
    controls = dict(controls if controls is not None else env.controls(task) if hasattr(env, "controls") else {})
    if not controls.get("oracle"):
        check("semantic.oracle_max", False)
        v.failures = ["the task has no oracle control"]
        return v
    options = dict(env.script_options(task)) if hasattr(env, "script_options") else {}
    root = Path(work_dir) / str(env.task_key(task))
    runs = {"oracle": controls["oracle"], "floor": controls.get("floor") or FLOOR}
    if controls.get("canary"):
        runs["canary"] = controls["canary"]
    runs["replay"] = controls["oracle"]
    played = {name: _play(env, task, steps, options, root / name) for name, steps in runs.items()}
    infra = [f"{name}: {ep.error or 'no grade'}" for name, (ep, g) in played.items() if g is None]
    rewards = {name: (g.reward if g is not None else None) for name, (_, g) in played.items()}
    v.oracle_reward, v.floor_reward = rewards["oracle"], rewards["floor"]
    v.canary_reward, v.replay_reward = rewards.get("canary"), rewards["replay"]
    if not check("runtime.no_infra_error", not infra):
        v.infra_error, v.infra_details = True, infra
        return v
    (oracle_ep, oracle), (_, floor) = played["oracle"], played["floor"]
    replay_ep, replay = played["replay"]
    failures = list(oracle.failures)
    check("semantic.oracle_max", oracle.passed and oracle.reward >= min_oracle_reward)
    if hasattr(env, "episode_errors"):
        found = list(dict.fromkeys([*env.episode_errors(task, oracle_ep), *env.episode_errors(task, replay_ep)]))
        failures += found
        check("runtime.episode_checks", not found)
    check("semantic.floor_gap", not floor.passed and oracle.reward - floor.reward >= min_floor_gap)
    if "canary" in played:
        canary = played["canary"][1]
        check("semantic.canary_floor", not canary.passed and canary.reward <= floor.reward)
    check("runtime.episode_determinism",
          replay.passed == oracle.passed and replay.failures == oracle.failures and
          len(replay_ep.calls) == len(oracle_ep.calls) and abs(replay.reward - oracle.reward) < 1e-6 and
          all(replay.details.get(k) == oracle.details.get(k) for k in same_details))
    missed = misses(lambda ep: env.grade(task, ep), env.mutations(task, oracle_ep, oracle)) \
        if oracle.passed and hasattr(env, "mutations") else []
    failures += missed
    check("semantic.grader_sensitivity", oracle.passed and not missed)
    v.failures, v.passed = failures or None, not v.failed_checks
    return v


def _write(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def verify_suite(env: Environment, tasks: Iterable[Any], *, out_dir: str | Path, work_dir: str | Path,
                 workers: int = 1, stamp: Mapping[str, Any] | None = None, **kw: Any) -> dict[str, Any]:
    """`verify` every task (`workers` at once), then write verdicts.jsonl, one line a task in task order, and
    report.json: counts, the tasks accepted and rejected, each check's failures, and pass rates by family. `stamp`
    (what made the tasks: a commit, a seed) is copied into the report."""
    tasks, out = list(tasks), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    run = lambda t: verify(env, t, work_dir=work_dir, **kw)  # noqa: E731
    if workers <= 1:
        verdicts = [run(t) for t in tasks]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            verdicts = list(pool.map(run, tasks))
    _write(out / "verdicts.jsonl", "".join(json.dumps(v.to_json(), sort_keys=True) + "\n" for v in verdicts))
    failed = Counter(c for v in verdicts for c in v.failed_checks)
    families: dict[str, list[int]] = {}
    for v in verdicts:
        families.setdefault(v.family, [0, 0])
        families[v.family][0] += v.passed
        families[v.family][1] += 1
    report = {"environment": env.NAME, "stamp": dict(stamp or {}), "total": len(verdicts),
              "accepted": [v.task for v in verdicts if v.passed],
              "rejected": [v.task for v in verdicts if not v.passed and not v.infra_error],
              "infra_errors": [v.task for v in verdicts if v.infra_error],
              "failed_checks": {c: failed[c] for c in CHECKS if failed[c]},
              "by_family": {f: {"passed": p, "total": n, "pass_rate": p / n} for f, (p, n) in sorted(families.items())}}
    report["pass_rate"] = len(report["accepted"]) / len(verdicts) if verdicts else 0.0
    _write(out / "report.json", json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report
