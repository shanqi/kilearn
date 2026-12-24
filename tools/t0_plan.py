"""Plan which part of T0 each test file runs in, from what the tests took on CI, so the parts end together.

    gh run download RUN --pattern 't0-times-*' --dir times/   # the artifacts of a T0 run (or of several, in one folder)
    python tools/t0_plan.py times/ --parts 8 --source "T0 run RUN" > tools/t0_parts.json

Each part of the run kept what its tests took (tools/t0_halves.py, T0_TIMES), in an artifact named
`t0-times-<job>-part-<N>`: every test's own seconds, and apart from them each fixture of a wider scope that cost a
second or more. A fixture shared by a session costs a part its whole set-up once if any test of the part uses it,
however few: the two-bit shape records (kilearn/tests/conftest.py) took two to four minutes and were set up in every
part, since the files that use them were spread over all of them (until 2026-12-24, when a shape came to be gated in
the first test that names it). So the plan puts the files that use a costly shared fixture into some parts (its
hosts) and the rest beside them, by greedy placement (the longest file first, each where the part it lands in ends
soonest, the shared fixtures it brings counted when that part has none yet), and keeps the host count that ends
soonest. With no costly shared fixture, every part is a host.

A part's time is the sum of its files' times, measured on whichever runner each part had, so a plan from one run
carries that run's luck of processors; times from several runs in the folder are averaged per test. The plan's own
prediction of each part is in its `predicted` entry; the parts' own CI times are the check.

The files in BY_CASE stay spread by test case (tools/t0_halves.py): over the hosts of the shared fixtures they use,
or over every part. A test file the plan does not name (added since) goes by its name's hash to one of the parts
under `new`: the hosts of the costliest shared fixture, so a new file that uses it adds no set-up of its own.
"""
from __future__ import annotations

import argparse
import ast
import json
import statistics
import sys
import zlib
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _halves() -> tuple[frozenset[str], str]:
    """tools/t0_halves.py's BY_CASE and SALT, read without importing it: it needs pytest, and it loads the plan this
    tool replaces."""
    tree = ast.parse((ROOT / "tools" / "t0_halves.py").read_text(encoding="utf-8"))
    found = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and getattr(node.targets[0], "id", None) in ("BY_CASE", "SALT"):
            value = node.value.args[0] if isinstance(node.value, ast.Call) else node.value
            found[node.targets[0].id] = ast.literal_eval(value)
    return frozenset(found["BY_CASE"]), found["SALT"]


def read(folder: Path) -> dict:
    """The records under `folder`, by job (`suite`, `packages`): each test's mean seconds, each file's module- and
    class-scoped fixtures (mean seconds per set-up), each shared fixture's mean set-up, and which files use which;
    every time at the pace of the median runner (`pace`)."""
    records = []
    for path in sorted(folder.rglob("times-*.json")):
        where = next((p.split("-") for p in path.relative_to(folder).parts if p.startswith("t0-times-")), None)
        if where is None or len(where) != 5 or where[3] != "part":
            raise ValueError(f"{path}: not under a t0-times-<job>-part-<N> folder")
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["part"].split("/")[0] == where[4]:  # not a part some test ran inside this one
            records.append((where[2], record))
    if not records:
        raise ValueError(f"{folder}: no times-*.json records")
    # A shared fixture does the same work wherever it is set up, so its set-ups time the runners: a processor's pace
    # is the median of its set-ups' ratios to each fixture's median set-up. A processor without one keeps pace 1.
    setups = defaultdict(list)
    for _, record in records:
        for fixture in record["fixtures"]:
            if fixture["scope"] in ("session", "package"):
                setups[fixture["fixture"]].append((record["cpu"], fixture["seconds"]))
    ratios = defaultdict(list)
    for name, seen in setups.items():
        middle = statistics.median(seconds for _, seconds in seen)
        for cpu, seconds in seen:
            ratios[cpu].append(seconds / middle)
    pace = {cpu: statistics.median(r) for cpu, r in sorted(ratios.items())}
    seen = defaultdict(lambda: {"tests": defaultdict(list), "scoped": defaultdict(list), "shared": defaultdict(list)})
    uses = defaultdict(set)
    for job, record in records:
        rate = pace.get(record["cpu"], 1.0)
        for name, seconds in record["tests"].items():
            seen[job]["tests"][name].append(seconds / rate)
        for fixture in record["fixtures"]:
            if fixture["scope"] in ("session", "package"):
                seen[job]["shared"][fixture["fixture"]].append(fixture["seconds"] / rate)
            elif fixture["test"] is not None:
                file = fixture["test"].split("::", 1)[0]
                seen[job]["scoped"][(file, fixture["fixture"])].append(fixture["seconds"] / rate)
        for file, names in record["uses"].items():
            uses[file].update(names)
    jobs = {}
    for job, kept in seen.items():
        jobs[job] = {"tests": {n: statistics.fmean(s) for n, s in kept["tests"].items()},
                     "scoped": {k: statistics.fmean(s) for k, s in kept["scoped"].items()},
                     "shared": {n: statistics.fmean(s) for n, s in kept["shared"].items()}}
    return {"jobs": jobs, "uses": {f: sorted(n) for f, n in uses.items()}, "records": len(records),
            "pace": {cpu: round(r, 2) for cpu, r in pace.items()}}


HOSTED = 30.0  # seconds: a shared fixture that costs more is kept to hosts; a cheaper one is only counted where it lands


def plan(times: dict, parts: int, by_case: frozenset, salt: str) -> dict:
    """The plan for `parts` parts: for each count of hosts of the costliest shared fixture, place the files, and keep
    the count whose last part ends soonest (the fewest hosts among equals)."""
    jobs = sorted(times["jobs"])
    shared = defaultdict(float)
    for job in jobs:
        for name, seconds in times["jobs"][job]["shared"].items():
            shared[name] = max(shared[name], seconds)
    hosted = max((n for n in shared if shared[n] >= HOSTED), key=lambda n: shared[n], default=None)
    seconds = {j: defaultdict(float) for j in jobs}  # a file's own seconds in a job, its scoped fixtures once each
    cases = {j: defaultdict(list) for j in jobs}  # a file spread by case: its cases' seconds
    scoped = {j: defaultdict(float) for j in jobs}
    for job in jobs:
        kept = times["jobs"][job]
        for name, s in kept["tests"].items():
            file, case = name.split("::", 1)
            seconds[job][file] += s
            cases[job][file].append((case, s))
        for (file, _), s in kept["scoped"].items():
            seconds[job][file] += s
            scoped[job][file] += s
    files = sorted({f for j in jobs for f in seconds[j]})

    def wants(file):
        return set(times["uses"].get(file, ())) & set(shared)

    def place(hosts: int):
        load = {j: [0.0] * parts for j in jobs}
        paid = [set() for _ in range(parts)]
        hosting = list(range(hosts))

        def pay(p, names):
            for name in sorted(names - paid[p]):
                paid[p].add(name)
                for job in jobs:
                    load[job][p] += times["jobs"][job]["shared"].get(name, 0.0)

        spread = {}
        for file in sorted(f for f in files if f in by_case):  # spread by case, over the hosts or over every part
            over = hosting if hosted in wants(file) and hosting else list(range(parts))
            spread[file] = over
            for job in jobs:
                there = set()
                for case, s in cases[job][file]:
                    p = over[zlib.crc32(f"{salt}:{file}::{case}".encode("utf-8")) % len(over)]
                    load[job][p] += s
                    there.add(p)
                for p in there:
                    load[job][p] += scoped[job][file]
                    pay(p, wants(file))
        placed = {}
        whole = sorted((f for f in files if f not in by_case), key=lambda f: (-max(seconds[j][f] for j in jobs), f))
        for file in whole:  # the longest first, each where its part ends soonest
            choices = []
            for p in (hosting if hosted in wants(file) and hosting else range(parts)):
                extra = wants(file) - paid[p]
                ends = [load[j][p] + seconds[j][file] + sum(times["jobs"][j]["shared"].get(n, 0.0) for n in extra)
                        for j in jobs]
                choices.append((max(ends), sum(ends), p))
            p = min(choices)[2]
            placed[file] = p
            pay(p, wants(file))
            for job in jobs:
                load[job][p] += seconds[job][file]
        hosts = [p for p in range(parts) if hosted in paid[p]]  # the parts that set the fixture up
        return max(max(load[j]) for j in jobs), hosts, placed, spread, load

    options = [place(h) for h in range(1, parts + 1)] if hosted else [place(0)]
    end, hosts, placed, spread, load = min(options, key=lambda o: (o[0], len(o[1])))
    return {"files": dict(sorted(placed.items())), "spread": dict(sorted(spread.items())),
            "new": hosts or list(range(parts)),
            "predicted": {j: [round(x) for x in load[j]] for j in jobs},
            "shared": {n: round(s) for n, s in sorted(shared.items(), key=lambda x: -x[1])},
            "options": [[len(o[1]), round(o[0])] for o in options]}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path, help="the t0-times-* artifacts of one T0 run or more, downloaded")
    parser.add_argument("--parts", type=int, required=True, help="the number of parts, the workflow's matrix")
    parser.add_argument("--source", required=True, help="what the times are from, kept in the plan (`T0 run 123`)")
    args = parser.parse_args(argv)
    if args.parts < 2:
        parser.error("--parts is 2 or more")
    by_case, salt = _halves()
    times = read(args.folder)
    result = plan(times, args.parts, by_case, salt)
    result = {"parts": args.parts, "source": f"{args.source}: {times['records']} records", **result,
              "pace": times["pace"]}
    json.dump(result, sys.stdout, indent=1)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
