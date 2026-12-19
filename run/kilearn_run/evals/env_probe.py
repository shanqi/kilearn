"""Environment probes: a held-out suite of an environment's tasks scored on an adapter a server serves, or on a model
it already serves.

`score` loads the adapter (a PEFT folder) on the server under its own name (or, given `model`, uses that model as the
server serves it: nothing is loaded, unloaded or reset), runs every task `samples` times on a pool of workers (each try
as the group sampler runs one, `rl.groups.attempt`: classified, graded, a policy failure never passing), runs a try
that failed for infrastructure again up to `retries` times under the same seed, unloads the adapter, and writes the
suite's result under `out_dir/<label>`:

  summary.json   the pass rate and its interval (a bootstrap over tasks of their pass rates, evals.stats), the mean
                 reward, tries still failed for infrastructure, retries, policy failures, by family, named subsets of
                 the tasks, and each numeric grade detail's mean (a true/false detail: how many tries had it)
  tries.jsonl    every try in task and slot order: its grade, kind, retries and, unless `keep_episodes` is off, its
                 episode

A summary of the same suite (every try, none failed for infrastructure) is reused rather than scored again. `record`
writes the result as a probe event in a run folder, its items the tasks and its scores their pass rates, so the
verdict's C4 pairs a before and an after on the same tasks.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from kilearn_run.envs import Environment
from kilearn_run.evals import stats
from kilearn_run.rl.groups import Try, attempt
from kilearn_run.serve import Policy

__all__ = ["record", "score"]

INTERVAL_SEED = 20261214  # the bootstrap's default seed, so two summaries of one suite are read alike


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _rate(passed: int, total: int) -> float:
    return passed / total if total else 0.0


def _metrics(tries: Sequence[Try], *, resamples: int, seed: int) -> dict[str, Any]:
    """Pass counts and the interval over tasks of a set of tries."""
    graded = [t for t in tries if t.grade is not None]
    passed = sum(t.grade.passed for t in graded)
    by_task: dict[str, list[int]] = defaultdict(list)
    for t in tries:
        by_task[t.task].append(int(bool(t.grade and t.grade.passed)))
    se, low, high = stats.bootstrap([sum(v) / len(v) for v in by_task.values()], resamples=resamples, seed=seed)
    return {"passed": passed, "total": len(tries), "pass_rate": _rate(passed, len(tries)), "tasks": len(by_task),
            "interval_95": [low, high], "se": se}


def _details(tries: Sequence[Try]) -> dict[str, Any]:
    """Each grade detail that is a number: its mean over the graded tries; one that is true or false: how many."""
    sums: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)
    flags: dict[str, int] = defaultdict(int)
    for t in tries:
        for k, v in ((t.grade.details or {}) if t.grade else {}).items():
            if isinstance(v, bool):
                flags[k] += int(v)
            elif isinstance(v, (int, float)):
                sums[k] += float(v)
                counts[k] += 1
    return {"means": {k: sums[k] / counts[k] for k in sorted(sums)}, "counts": dict(sorted(flags.items()))}


def _cached(out: Path, expected: int, keep_episodes: bool) -> dict | None:
    path = out / "summary.json"
    if not path.is_file():
        return None
    summary = json.loads(path.read_text(encoding="utf-8"))
    if summary.get("total") == expected and summary.get("infra_errors", 0) == 0 and \
            (not keep_episodes or (out / "tries.jsonl").is_file()):
        return summary
    return None


def score(env: Environment, tasks: Sequence[Any], server, adapter_dir: str | Path | None = None, *, label: str,
          out_dir: str | Path, model: str | None = None, samples: int = 3, seed: int = 0,
          sampling: Mapping[str, Any] | None = None,
          workers: int = 24, retries: int = 2, subsets: Mapping[str, set[str]] | None = None,
          require: Sequence[str] = (), keep_episodes: bool = True, resamples: int = 10_000,
          interval_seed: int = INTERVAL_SEED, work_dir: str | Path = ".", api_key: str | None = None,
          timeout: float = 600.0, log: Callable[[str], None] = print) -> dict[str, Any]:
    """Score `tasks` of `env` on the adapter in `adapter_dir`, or on the served `model` (one of the two; module
    docstring). `server` is a kilearn_run.serve.vllm.Server (for a served model, any server with `base_url` and
    `models()`); `require` names other models the environment calls, which must be served too.
    Every try of task t in slot s runs under `seed` (the environment derives the try's sampling seed from it and s).
    Returns the summary."""
    if samples < 1 or retries < 0:
        raise ValueError(f"samples is at least 1 and retries at least 0: {samples}, {retries}")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", label):
        raise ValueError(f"a label is letters, digits, '_', '.', '-': {label!r}")
    if (adapter_dir is None) == (model is None):
        raise ValueError("score an adapter (adapter_dir) or a served model (model), one of the two")
    out = Path(out_dir) / label
    cached = _cached(out, len(tasks) * samples, keep_episodes)
    if cached is not None:
        log(f"[{label}] reused {cached['passed']}/{cached['total']}")
        return cached
    if model is not None:
        sha = digest = None
        alias, version = model, model
    else:
        adapter_dir = Path(adapter_dir)
        weights = adapter_dir / "adapter_model.safetensors"
        sha = _sha256(weights)
        from kilearn import peft

        digest = peft.digest(weights)
        alias = f"probe-{label.replace('_', '-')}-{sha[:8]}"
        version = f"{alias}@{digest[:12]}"
        server.unload(alias, missing_ok=True)
        server.load(alias, adapter_dir)
    try:
        served = server.models()
        missing = [m for m in (alias, *require) if m not in served]
        if missing:
            raise RuntimeError(f"not served: {missing} (served: {served})")
        if model is None:
            server.reset_prefix_cache()
        policy = Policy(base_url=server.base_url, model=alias, version=version,
                        sampling=dict(sampling or {}), api_key=api_key, timeout=timeout)
        t0 = time.monotonic()

        def one(task, slot) -> Try:
            done = attempt(env, task, slot, seed, policy, work_dir)
            failed = []
            while done.kind == "infra" and len(failed) < retries:
                failed.append(done.episode.error or "infra")
                done = attempt(env, task, slot, seed, policy, work_dir)
            done.retried = failed
            return done

        tries: list[Try] = []
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futures = [pool.submit(one, task, s) for task in tasks for s in range(samples)]
            for i, f in enumerate(as_completed(futures), 1):
                tries.append(f.result())
                if i % 60 == 0 or i == len(futures):
                    log(f"[{label}] {i}/{len(futures)} passed {sum(bool(t.grade and t.grade.passed) for t in tries)}")
        wall = time.monotonic() - t0
    finally:
        if model is None:
            server.unload(alias, missing_ok=True)
    tries.sort(key=lambda t: (t.task, t.slot))
    # By the task's id, as each try names its task (rl.groups.attempt); task_key is a fingerprint of the content.
    family = {t.id: env.task_family(t) for t in tasks}
    graded = [t for t in tries if t.grade is not None]
    by_family: dict[str, dict[str, Any]] = {}
    for fam in sorted(set(family.values())):
        rows = [t for t in tries if family[t.task] == fam]
        passed = sum(bool(t.grade and t.grade.passed) for t in rows)
        by_family[fam] = {"passed": passed, "total": len(rows), "pass_rate": _rate(passed, len(rows)),
                          "infra_errors": sum(t.kind == "infra" for t in rows),
                          "policy_failures": sum(t.kind == "policy_failure" for t in rows)}
    summary = {
        "environment": env.NAME, "label": label, "adapter": None if adapter_dir is None else str(adapter_dir),
        "sha256": sha, "tensor_sha256": digest,
        "served_as": alias, "seed": seed, "samples": samples, "sampling": dict(sampling or {}),
        **_metrics(tries, resamples=resamples, seed=interval_seed),
        "mean_reward": sum(t.grade.reward for t in graded) / len(tries) if tries else 0.0,
        "infra_errors": sum(t.kind == "infra" for t in tries), "retries": sum(len(t.retried) for t in tries),
        "policy_failures": sum(t.kind == "policy_failure" for t in tries), "wall_s": round(wall, 1),
        "by_family": by_family, "details": _details(tries),
        "subsets": {name: _metrics([t for t in tries if t.task in ids], resamples=resamples, seed=interval_seed)
                    for name, ids in sorted((subsets or {}).items())},
        "by_task": {task: sum(bool(t.grade and t.grade.passed) for t in tries if t.task == task) / samples
                    for task in dict.fromkeys(t.task for t in tries)},
    }
    out.mkdir(parents=True, exist_ok=True)
    with (out / "tries.jsonl").open("w", encoding="utf-8") as f:
        for t in tries:
            row = {"task": t.task, "family": family[t.task], "slot": t.slot, "seed": t.seed, "kind": t.kind,
                   "retried": t.retried, "grade": t.grade.to_json() if t.grade else None}
            if keep_episodes:
                row["episode"] = t.episode.to_json()
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp = out / "summary.json.tmp"
    tmp.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    tmp.replace(out / "summary.json")
    lo, hi = summary["interval_95"]
    log(f"[{label}] {summary['passed']}/{summary['total']} ({summary['pass_rate']:.2%}, interval {lo:.1%}-{hi:.1%}), "
        f"infra {summary['infra_errors']}, retries {summary['retries']}, {summary['wall_s']} s")
    return summary


def record(folder, summary: Mapping[str, Any], *, when: str, step: int, name: str | None = None) -> None:
    """Write a scored suite as a probe event in a run folder (kilearn_run.run.folder.RunFolder): its items the tasks,
    its scores their pass rates, for the verdict's C4. `when` is before or after."""
    if when not in ("before", "after"):
        raise ValueError(f"when is before or after, not {when!r}")
    items = sorted(summary["by_task"])
    folder.event("probe", step=step, when=when, name=name or f"{summary['environment']}:{summary['label']}",
                 items=items, scores=[summary["by_task"][i] for i in items], mean=summary["pass_rate"], replies=[])
