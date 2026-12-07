"""Scores of answers folders: one model's answers to a task's split beside another's, read by the task's rule.

The `answers` command writes a folder per model under one root (`<task>/<split>-<setting>/<model>/`). The
table here is every finished folder of a root: exact match, the wrong replies split by what went wrong (cut off at
the token budget, ended without an answer line, or a wrong answer), the same by group where the task has groups,
and every adapted model paired with its base on the same questions. Every row is scored again from its reply, so a
folder answered before a reading rule changed is read by the rule of today. `versus` pairs any two folders of one
task the same way: whether one recipe beats another is a narrower question than whether each beats the base, since
two adapters of one base are right and wrong on many of the same questions.

A base is found by digest: the record of an adapted model's answers names the base its adapter was attached to.
The interval of a paired gain is a bootstrap over questions, 10,000 resamples. Where a task's questions come in
clusters (GSM-Plus: eight rewrites of one question) whole clusters are resampled, since the rewrites of a question
are right or wrong together more often than not and an interval over single questions would be too narrow.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from kilearn_run import sources
from kilearn_run.data.compiled import DatasetError
from kilearn_run.sources import gsm8k, teacher_answers

__all__ = ["render", "table"]


def task_in(folder: Path, split: str):
    """The task a folder's shards answer, from the first shard record; None while no shard has finished."""
    for path in sorted(folder.glob(f"{split}-*of*.json")):
        return sources.task(json.loads(path.read_text(encoding="utf-8"))["setting"].get("task", gsm8k.NAME))
    return None


def rescored(rows: dict[str, dict], task) -> dict[str, dict]:
    out = {}
    for i, row in rows.items():
        got = task.read_answer(row["reply"])
        out[i] = row | {"got": got, "correct": task.same_answer(got, row["gold"])}
    return out


def counts(rows: list[dict]) -> dict:
    """Exact match and the three ways a reply is wrong."""
    wrong = [r for r in rows if not r["correct"]]
    cut = sum(1 for r in wrong if not r["stopped_at_end_of_turn"])
    no_line = sum(1 for r in wrong if r["stopped_at_end_of_turn"] and "####" not in r["reply"])
    return {"n": len(rows), "exact": (len(rows) - len(wrong)) / max(len(rows), 1), "cut": cut, "no_line": no_line,
            "wrong": len(wrong) - cut - no_line}


def summary(rows: dict[str, dict], task) -> dict:
    """The headline over the groups that are not scored apart, and each group on its own."""
    headline = [r for r in rows.values() if r.get("group") not in task.APART]
    groups: dict[str, list[dict]] = {}
    for row in rows.values():
        if "group" in row:
            groups.setdefault(row["group"], []).append(row)
    return counts(headline) | {"groups": {g: counts(groups[g]) for g in sorted(groups)}}


def paired(model: dict[str, dict], base: dict[str, dict], task, *, resamples: int = 10000, seed: int = 0) -> dict:
    """The model's exact match minus its base's on the headline questions both answered, with a 95% interval."""
    ids = sorted(i for i in model if i in base and model[i].get("group") not in task.APART)
    diff = np.array([int(model[i]["correct"]) - int(base[i]["correct"]) for i in ids], dtype=np.float64)
    cluster = getattr(task, "cluster", None)
    names = [cluster(i) for i in ids] if cluster else ids
    index = {name: k for k, name in enumerate(dict.fromkeys(names))}
    at = np.array([index[name] for name in names])
    sums = np.bincount(at, weights=diff, minlength=len(index))
    sizes = np.bincount(at, minlength=len(index)).astype(np.float64)
    rng = np.random.default_rng(seed)
    means = []
    for start in range(0, resamples, 250):
        drawn = rng.multinomial(len(index), np.full(len(index), 1 / len(index)), size=min(250, resamples - start))
        means.append((drawn @ sums) / (drawn @ sizes))
    low, high = np.quantile(np.concatenate(means), [0.025, 0.975])
    return {"n": len(ids), "clusters": len(index), "gain": float(diff.mean()), "low": float(low), "high": float(high),
            "better": int((diff > 0).sum()), "worse": int((diff < 0).sum())}


def table(root: str | Path, *, split: str = "test", versus: tuple[tuple[str, str], ...] = ()) -> dict:
    """Every answers folder under `root`: finished ones scored, each adapted one paired with its base, and each
    `(model, other)` of `versus` paired with one another."""
    models, unfinished, rows_of, records = {}, [], {}, {}
    for folder in sorted(p for p in Path(root).iterdir() if p.is_dir()):
        task = task_in(folder, split)
        try:
            if task is None:
                raise DatasetError("answers.none", "no finished shard")
            record, rows = teacher_answers.read(folder, split=split, task=task)
        except DatasetError as error:
            unfinished.append({"name": folder.name, "why": str(error)})
            continue
        rows_of[folder.name], records[folder.name] = rescored(rows, task), record | {"task": task}
        models[folder.name] = {"task": task.NAME, "max_new_tokens": record["setting"]["max_new_tokens"],
                               **summary(rows_of[folder.name], task)}
    bases = {record["teacher"]["digest"]: name for name, record in records.items() if "base" not in record["teacher"]}
    pairs = {}
    for name, record in records.items():
        base = bases.get(record["teacher"].get("base", {}).get("digest"))
        if base is not None and records[base]["task"] is record["task"]:
            pairs[name] = {"base": base, **paired(rows_of[name], rows_of[base], record["task"])}
    against = []
    for model, other in versus:
        for name in (model, other):
            if name not in records:
                raise DatasetError("score.versus", f"{name} is not a finished answers folder under {root}")
        if records[model]["task"] is not records[other]["task"]:
            raise DatasetError("score.versus", f"{model} and {other} answer different tasks")
        against.append({"model": model, "other": other,
                        **paired(rows_of[model], rows_of[other], records[model]["task"])})
    return {"root": str(root), "split": split, "models": models, "pairs": pairs, "versus": against,
            "unfinished": unfinished}


def render(result: dict) -> str:
    """The table as text."""
    models = result["models"]
    width = max([len(name) for name in models] + [len(u["name"]) for u in result["unfinished"]] + [5])
    lines = [f"{'model':{width}} {'n':>6} {'exact':>7} {'cut':>5} {'no line':>7} {'wrong':>6}"]
    for name, m in models.items():
        lines.append(f"{name:{width}} {m['n']:6d} {m['exact']:7.4f} {m['cut']:5d} {m['no_line']:7d} {m['wrong']:6d}")
    for u in result["unfinished"]:
        lines.append(f"{u['name']:{width}} not finished: {u['why']}")
    groups = sorted({g for m in models.values() for g in m["groups"]})
    if groups:
        apart = {g for m in models.values() for g in sources.task(m["task"]).APART}
        lines += ["", "exact match by group" + (f" (apart from the headline: {', '.join(sorted(apart))})"
                                                 if apart else "")]
        lines += [f"  {k + 1}: {g} ({next(m['groups'][g]['n'] for m in models.values() if g in m['groups'])})"
                  for k, g in enumerate(groups)]
        lines.append(f"{'model':{width}} " + " ".join(f"{k + 1:>6}" for k in range(len(groups))))
        for name, m in models.items():
            lines.append(f"{name:{width}} " + " ".join(f"{m['groups'][g]['exact']:6.3f}" if g in m["groups"]
                                                        else f"{'':6}" for g in groups))
    if result["pairs"]:
        lines += ["", "against its base on the same questions: gain, 95% interval, better / worse"]
        for name, p in result["pairs"].items():
            lines.append(f"{name:{width}} {p['gain']:+.4f} ({p['low']:+.4f} to {p['high']:+.4f}) "
                         f"+{p['better']} / -{p['worse']}  vs {p['base']}")
    if result.get("versus"):
        lines += ["", "one model against another on the same questions: difference, 95% interval, better / worse"]
        for p in result["versus"]:
            lines.append(f"{p['model']:{width}} {p['gain']:+.4f} ({p['low']:+.4f} to {p['high']:+.4f}) "
                         f"+{p['better']} / -{p['worse']}  vs {p['other']}")
    return "\n".join(lines)
