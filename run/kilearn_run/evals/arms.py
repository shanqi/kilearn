"""Two arms of runs compared on one suite of tasks: probe runs loaded, checked to be comparable, and B's difference
from A with its intervals.

An arm is one or more runs, each a suite scored by the environment probe (`env_probe.score`: `out_dir/label/` holds
summary.json and tries.jsonl). `load_run` reads one: its summary's seed, sample count, sampling, the tasks' digest
(`task_keys`), the identity the caller recorded with it, and per task its family and counts of graded, passed and
infrastructure-failed tries, and of graded tries whose grade holds each named true/false detail (`flags`).

`same_runs` refuses runs that cannot be compared: runs scored under different seeds, sample counts or sampling, or
over different task ids, always; and the keys the caller names, each a path into the loaded run ("identity.routes",
"task_keys"; a dotted string, or a tuple of names when a name holds a dot). A key in `require` must be recorded by every
run (present and not None) and equal in all of them. A key in `when_recorded` is compared among the runs that recorded
it; a run that did not is named in the lines returned, unchecked, and not refused. A caller adds fields of its own to
a loaded run before the check where its rule needs them (a value that counts only when another is recorded, say).

`compare` is B against A, after `same_runs`. For run r and task t, p[r, t] is the share of t's graded tries that
passed (an infrastructure failure is no try). A task some run has no graded try of is left out, and counted
(`tasks_left_out`). The arms' difference is

    D = mean over tasks of ( mean over B's runs of p[r, t]  -  mean over A's runs of p[r, t] )

and its interval a crossed bootstrap: tasks drawn freely, runs resampled within each arm, percentile intervals at
95% and 90%. With one run an arm the interval holds the draw of tasks, not the run-to-run spread; `runs` says how many
there were, and `run_sd` is the spread of an arm's runs' pass rates when it has two or more. It does not hold a second
scoring's noise either: the same adapter scored twice under different sampling seeds can read better or worse than
itself.

A bootstrap interval cannot see how few tasks changed when they all changed one way (4 tasks gained and none lost
excludes zero), so `compare` also gives the exact sign test over tasks (`stats.mcnemar`): the tasks whose mean B gained
against those it lost. The test is two-sided: its p alone does not say which way.

Each named flag's rate (the share of graded tries that hold it) is resampled with the same draws: the difference B - A
and its interval, and the ratio B / A (0.5 added to each count) with its interval. Also given: the interval with whole
templates resampled (`clusters`, each task's template; for templates not in the suite), and the difference in each
family. A free draw can hold none of a small family's tasks, so a family's interval is over the draws that hold one or
more of them (`draws_without` counts the others).

Given only when asked for (`parts`, named sets of task ids), how much of D each set makes: its compared tasks'
differences (mean over B's runs of p[r, t] less mean over A's runs) summed and divided by the number of tasks compared,
so the parts of a partition of the compared tasks add up to D, and that part over D, its share (None when D is within
stats.ZERO of 0; outside 0 to 1 when the other tasks moved the other way). A task a set names that was not compared
(left out, or not in the suite) adds nothing and is not counted. Both are rounded to 4 places, a zero never as -0.0.
No other number in the result depends on it.

The bootstrap draws numpy's `default_rng(seed)` in chunks of 500 resamples, each chunk the tasks, then the templates,
then A's runs, then B's: one of the bootstraps `stats.bootstrap` lists, kept apart so the intervals already recorded
stay comparable. A verdict over these numbers (how wide a margin is "the same") is the caller's.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from kilearn_run.evals import stats

__all__ = ["RESAMPLES", "SEED", "compare", "load_run", "same_runs"]

RESAMPLES = 10_000
SEED = 20261219  # the bootstrap's default seed
_CHUNK = 500  # resamples drawn at once; part of the draw order, so of every interval
_UNSET = object()


def load_run(folder: str | Path, *, flags: Sequence[str] = ()) -> dict[str, Any]:
    """One probe run (module docstring): `folder` is env_probe.score's out_dir/label. `flags` names the true/false
    grade details counted per task. A field the summary does not record is None.

    tries.jsonl is read a line at a time, so only one row is held at once: a run that keeps its tries' episodes writes
    gigabytes of them. A line ends at "\\n", "\\r\\n" or a lone "\\r" (text mode's universal newlines, as read_text
    reads a file) and nowhere else: the probe writes rows with ensure_ascii off, so a row can hold a raw U+2028, U+2029
    or U+0085, which str.splitlines would end it at. Blank lines are skipped."""
    folder = Path(folder)
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    tasks: dict[str, dict[str, Any]] = {}
    with (folder / "tries.jsonl").open(encoding="utf-8") as f:
        for line in f:
            line = line.removesuffix("\n")  # the row as split("\n") cut it, so a bad row's error names the same place
            if not line.strip():
                continue
            row = json.loads(line)
            e = tasks.setdefault(row["task"], {"family": row.get("family"), "graded": 0, "passed": 0, "infra": 0,
                                               "flags": dict.fromkeys(flags, 0)})
            grade = row.get("grade")
            if row.get("kind") == "infra" or grade is None:
                e["infra"] += 1
                continue
            e["graded"] += 1
            e["passed"] += int(bool(grade.get("passed")))
            details = grade.get("details") or {}
            for name in flags:
                e["flags"][name] += int(bool(details.get(name)))
    fields = ("label", "environment", "sha256", "served_as", "seed", "samples", "sampling", "task_keys", "identity")
    return {"folder": str(folder), **{k: summary.get(k) for k in fields}, "flags": list(flags), "tasks": tasks}


def _path(key: str | Sequence[str]) -> tuple[str, ...]:
    return tuple(key.split(".")) if isinstance(key, str) else tuple(key)


def _get(run: Mapping[str, Any], key: str | Sequence[str]) -> Any:
    """The value at `key` in a loaded run; _UNSET when a name on the way is missing or the value is None."""
    value: Any = run
    for name in _path(key):
        if not isinstance(value, Mapping) or name not in value:
            return _UNSET
        value = value[name]
    return _UNSET if value is None else value


def _short(value: Any) -> str:
    """A value as a refusal names it: a string by its first 12 characters, anything else by its JSON's sha256."""
    if isinstance(value, str):
        return value[:12]
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:12]


def _names(runs: Sequence[Mapping[str, Any]]) -> list[str]:
    """Each run as messages name it: its folder's parent and name, numbered where two are the same."""
    names = [f"{Path(r['folder']).parent.name}/{Path(r['folder']).name}" for r in runs]
    return [n if names.count(n) == 1 else f"{n} ({i + 1})" for i, n in enumerate(names)]


def same_runs(runs: Sequence[Mapping[str, Any]], *, require: Sequence[str | Sequence[str]] = (),
              when_recorded: Sequence[str | Sequence[str]] = ()) -> list[str]:
    """Refuse runs that cannot be compared (module docstring): ValueError naming everything that differs. Returns a
    line for each `when_recorded` key some run did not record, naming those runs (unchecked)."""
    names, problems, unchecked = _names(runs), [], []
    keys = {(r.get("seed"), r.get("samples"), json.dumps(r.get("sampling"), sort_keys=True)) for r in runs}
    if len(keys) > 1:
        problems.append(f"runs scored under different seeds, samples or sampling: {sorted(map(str, keys))}")
    if len({frozenset(r["tasks"]) for r in runs}) > 1:
        every = set.intersection(*(set(r["tasks"]) for r in runs))
        problems.append("runs scored over different task sets: "
                        + ", ".join(f"{n} {len(r['tasks'])} tasks" for n, r in zip(names, runs))
                        + f", {len(every)} in every run")
    for key, strict in [*((k, True) for k in require), *((k, False) for k in when_recorded)]:
        shown = ".".join(_path(key))
        values = {n: _get(r, key) for n, r in zip(names, runs)}
        missing = [n for n, v in values.items() if v is _UNSET]
        if missing and strict:
            problems.append(f"{shown} is not recorded by {', '.join(missing)}")
        elif missing:
            unchecked.append(f"{shown} is not recorded by {', '.join(missing)}: unchecked")
        recorded = {n: v for n, v in values.items() if v is not _UNSET}
        if len({json.dumps(v, sort_keys=True) for v in recorded.values()}) > 1:
            problems.append(f"runs differ in {shown}: " + ", ".join(f"{n} {_short(v)}" for n, v in recorded.items()))
    if problems:
        raise ValueError("; ".join(problems))
    return unchecked


def _interval(values: np.ndarray, level: float) -> list[float]:
    lo, hi = np.percentile(values, [50 - level / 2, 50 + level / 2])
    return [round(float(lo), 4), round(float(hi), 4)]


def compare(a: Sequence[Mapping[str, Any]], b: Sequence[Mapping[str, Any]],
            clusters: Mapping[str, str] | None = None, *, flags: Sequence[str] = (), resamples: int = RESAMPLES,
            seed: int = SEED, require: Sequence[str | Sequence[str]] = (),
            when_recorded: Sequence[str | Sequence[str]] = (),
            parts: Mapping[str, Collection[str]] | None = None) -> dict[str, Any]:
    """B against A (module docstring). `a` and `b` are load_run's runs; `clusters` each task's template (None: each
    task its own); `flags` the true/false details whose rates are compared, each counted by load_run. `require` and
    `when_recorded` go to same_runs, whose lines are `unchecked`. `parts` names sets of task ids: the result's "parts",
    its last key and only then given, holds each one's compared tasks, the part of D they make and its share of D."""
    if not a or not b:
        raise ValueError("each arm needs a run")
    runs = [*a, *b]
    unchecked = same_runs(runs, require=require, when_recorded=when_recorded)
    names = _names(runs)
    uncounted = [f"{n} {f}" for n, r in zip(names, runs) for f in flags if f not in (r.get("flags") or ())]
    if uncounted:
        raise ValueError(f"flags not counted by load_run: {', '.join(uncounted)}")
    clusters = {t: t for t in runs[0]["tasks"]} if clusters is None else clusters
    unclustered = sorted(t for t in runs[0]["tasks"] if t not in clusters)
    if unclustered:
        raise ValueError(f"{len(unclustered)} tasks have no template in clusters: {', '.join(unclustered[:5])}")
    tasks = sorted((t for t in runs[0]["tasks"] if all(r["tasks"][t]["graded"] for r in runs)),
                   key=lambda t: (clusters[t], t))
    if not tasks:
        raise ValueError("no task has a graded try in every run")
    left_out = len(runs[0]["tasks"]) - len(tasks)
    n = len(tasks)

    def matrix(arm, count):  # runs by tasks
        return np.array([[count(r["tasks"][t]) for t in tasks] for r in arm], dtype=float)

    ga, gb = matrix(a, lambda e: e["graded"]), matrix(b, lambda e: e["graded"])
    pa, pb = matrix(a, lambda e: e["passed"]) / ga, matrix(b, lambda e: e["passed"]) / gb
    fa = {f: matrix(a, lambda e, f=f: e["flags"][f]) for f in flags}
    fb = {f: matrix(b, lambda e, f=f: e["flags"][f]) for f in flags}
    family = np.array([runs[0]["tasks"][t]["family"] for t in tasks])
    cl = np.array([clusters[t] for t in tasks])
    _, inverse, counts = np.unique(cl, return_inverse=True, return_counts=True)
    n_cl = len(counts)

    rng = np.random.default_rng(seed)
    d_free, d_tmpl, fam_d = [], [], {f: [] for f in sorted(set(family))}
    flag_d, flag_ratio = {f: [] for f in flags}, {f: [] for f in flags}
    for lo in range(0, resamples, _CHUNK):
        m = min(_CHUNK, resamples - lo)
        idx = rng.integers(0, n, (m, n))  # tasks drawn freely
        w = np.zeros((m, n))
        np.add.at(w, (np.repeat(np.arange(m), n), idx.ravel()), 1.0)
        pick = rng.integers(0, n_cl, (m, n_cl))  # whole templates
        cw = np.zeros((m, n_cl))
        np.add.at(cw, (np.repeat(np.arange(m), n_cl), pick.ravel()), 1.0)
        wt = cw[:, inverse]
        ra = rng.integers(0, len(a), (m, len(a)))
        rb = rng.integers(0, len(b), (m, len(b)))

        def arm_mean(p, rows, weights):  # mean over the drawn runs of each run's weighted task mean
            per_run = (p @ weights.T) / weights.sum(axis=1)  # (runs, m)
            return per_run[rows, np.arange(len(rows))[:, None]].mean(axis=1)

        d_free.append(arm_mean(pb, rb, w) - arm_mean(pa, ra, w))
        d_tmpl.append(arm_mean(pb, rb, wt) - arm_mean(pa, ra, wt))
        for f in flags:
            rate_b = arm_mean(fb[f], rb, w) + 0.5 / n, arm_mean(gb, rb, w) + 0.5 / n
            rate_a = arm_mean(fa[f], ra, w) + 0.5 / n, arm_mean(ga, ra, w) + 0.5 / n
            flag_ratio[f].append((rate_b[0] / rate_b[1]) / (rate_a[0] / rate_a[1]))
            flag_d[f].append(arm_mean(fb[f], rb, w) / arm_mean(gb, rb, w)
                             - arm_mean(fa[f], ra, w) / arm_mean(ga, ra, w))
        for f in fam_d:
            mask = family == f
            with np.errstate(invalid="ignore"):  # a draw holding none of the family's tasks: 0 / 0, dropped below
                fam_d[f].append(arm_mean(pb[:, mask], rb, w[:, mask]) - arm_mean(pa[:, mask], ra, w[:, mask]))
    d_free, d_tmpl = np.concatenate(d_free), np.concatenate(d_tmpl)
    d = float(pb.mean(axis=0).mean() - pa.mean(axis=0).mean())

    def rate(arm):
        return [round(sum(r["tasks"][t]["passed"] for t in tasks) / sum(r["tasks"][t]["graded"] for t in tasks), 4)
                for r in arm]

    def flagged(arm, f):
        return {"flagged": int(sum(r["tasks"][t]["flags"][f] for r in arm for t in tasks)),
                "graded": int(sum(r["tasks"][t]["graded"] for r in arm for t in tasks))}

    by_family = {}
    for f, vals in fam_d.items():
        mask = family == f
        vals = np.concatenate(vals)
        drawn = vals[~np.isnan(vals)]
        by_family[f] = {"tasks": int(mask.sum()), "a": round(float(pa[:, mask].mean()), 4),
                        "b": round(float(pb[:, mask].mean()), 4),
                        "diff": round(float(pb[:, mask].mean() - pa[:, mask].mean()), 4),
                        "interval_95": _interval(drawn, 95), "draws_without": int(len(vals) - len(drawn))}
    ra_, rb_ = rate(a), rate(b)
    per_task = pb.mean(axis=0) - pa.mean(axis=0)
    gained, lost = int((per_task > stats.ZERO).sum()), int((per_task < -stats.ZERO).sum())
    shares = {}
    for name, ids in (parts or {}).items():
        mask = np.isin(np.array(tasks), list(ids))
        made = float(per_task[mask].sum() / n)
        shares[name] = {"tasks": int(mask.sum()), "diff": round(made, 4) + 0.0,  # + 0.0: never a -0.0
                        "share": round(made / d, 4) + 0.0 if abs(d) > stats.ZERO else None}
    return {
        "tasks": n, "templates": int(n_cl), "tasks_left_out": int(left_out),
        "runs": {"a": [r["label"] for r in a], "b": [r["label"] for r in b]},
        "pass_rate": {"a": ra_, "b": rb_},
        "run_sd": {k: (round(float(np.std(v, ddof=1)), 4) if len(v) > 1 else None)
                   for k, v in (("a", ra_), ("b", rb_))},
        "diff": round(d, 4), "interval_95": _interval(d_free, 95), "interval_90": _interval(d_free, 90),
        "interval_95_templates": _interval(d_tmpl, 95),
        "tasks_gained": gained, "tasks_lost": lost, "sign_p": round(stats.mcnemar(gained, lost), 6),
        "flags": {f: {"a": flagged(a, f), "b": flagged(b, f),
                      "diff": round(float(fb[f].mean(axis=0).sum() / gb.mean(axis=0).sum()
                                          - fa[f].mean(axis=0).sum() / ga.mean(axis=0).sum()), 6),
                      "diff_interval_95": _interval(np.concatenate(flag_d[f]), 95),
                      "ratio_interval_95": _interval(np.concatenate(flag_ratio[f]), 95)} for f in flags},
        "by_family": by_family, "unchecked": unchecked,
        "seed": runs[0]["seed"], "samples": runs[0]["samples"], "resamples": resamples,
        **({"parts": shares} if parts is not None else {}),
    }
