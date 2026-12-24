#!/usr/bin/env python3
"""Whether a change touches what the three packages ship, which decides if a pull request runs the built wheels.

    git diff --name-status --find-renames BASE HEAD | python3 tools/what_ships.py

prints `ships=true` or `ships=false` and `tests=<the test files it adds or changes>` (lines for $GITHUB_OUTPUT) and,
on stderr, each reason. T0's `packages` job
(the built wheels on Python 3.13) builds and tests them on every push to main and every manual run; on a pull request
it does when this says the change touches what ships, so that a failure only the built wheels show cannot merge
unseen (otherwise its parts pass without building, so the required checks still report). What
ships changes when:
- a `pyproject.toml`, `MANIFEST.in` or `LICENSE` changes, anywhere (metadata, package data, the licence text);
- `tools/verify_installation.py`, `tools/t0_halves.py`, its plan `tools/t0_parts.json`, the `Makefile` or
  `.github/workflows/t0.yml` changes (how the wheels are built, split into parts and checked);
- a file is added, deleted, renamed, copied or changes type under a package (`kilearn/kilearn/`, `cloud/kilearn_cloud/`,
  `run/kilearn_run/`): the set of modules and data files a wheel holds.
An edit to the body of a file already shipped changes no file set; the editable suite runs it on every pull request.

Tests run against the installed wheels too, and a test can fail only there (one that reads a checkout file through
a package's path). So a pull request that adds or changes test files (`test_*.py` under
`kilearn/tests/`, `cloud/tests/`, `run/tests/`) and ships nothing else runs just those files against the built wheels,
in T0's `tests` job. Three kinds of test change run the whole `packages` job
instead, since one job could not hold them in the twenty minutes: a `conftest.py` (it governs every test below it),
the guards the conftests load (`tools/records_guard.py` and `tools/signal_kind_guard.py`, every test), and a file
`tools/t0_halves.py` spreads over the parts by case (`BY_CASE`, each nearly a part by itself).
Only the Python standard library is used.
"""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path
from typing import Iterable

PACKAGES = ("kilearn/kilearn/", "cloud/kilearn_cloud/", "run/kilearn_run/")
NAMES = ("pyproject.toml", "MANIFEST.in", "LICENSE")
FILES = ("tools/verify_installation.py", "tools/t0_halves.py", "tools/t0_parts.json", "Makefile",
         ".github/workflows/t0.yml")
GUARDS = {"tools/records_guard.py": "the records guard",  # the conftests load each into every test
          "tools/signal_kind_guard.py": "the signal-kind guard"}
SUITES = ("kilearn", "cloud", "run")  # each suite's tests are <suite>/tests/
TEST = re.compile(r"(kilearn|cloud|run)/tests/(?:.+/)?test_[^/]*\.py")


def _by_case() -> frozenset[str]:
    """tools/t0_halves.py's BY_CASE (`kilearn/test_mesh.py` and the like), read without importing it (it needs pytest)."""
    tree = ast.parse((Path(__file__).resolve().parent / "t0_halves.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "BY_CASE" for t in node.targets):
            return frozenset(ast.literal_eval(node.value.args[0]))
    raise ValueError("tools/t0_halves.py defines no BY_CASE")


BY_CASE = _by_case()


def _case_key(path: str) -> str:
    """`kilearn/tests/test_mesh.py` as t0_halves names it: `kilearn/test_mesh.py`."""
    suite, _, rest = path.partition("/tests/")
    return f"{suite}/{rest}"


def reasons(lines: Iterable[str]) -> list[str]:
    """Why the changes in `git diff --name-status` lines touch what ships; empty when they do not. A rename or copy
    line names both paths, and either one counts."""
    found = []
    for line in lines:
        line = line.rstrip("\n")
        if not line.strip():
            continue
        status, *paths = line.split("\t")
        if not status or not paths:
            raise ValueError(f"not a --name-status line: {line!r}")
        for path in paths:
            name = path.rsplit("/", 1)[-1]
            if name in NAMES or path in FILES:
                found.append(f"{status[0]} {path}: packaging")
            elif status[0] != "M" and path.startswith(PACKAGES):
                found.append(f"{status[0]} {path}: the files a wheel holds")
            elif name == "conftest.py":
                found.append(f"{status[0]} {path}: a conftest, every test it governs")
            elif path in GUARDS:
                found.append(f"{status[0]} {path}: {GUARDS[path]}, every test it governs")
            elif TEST.fullmatch(path) and _case_key(path) in BY_CASE:
                found.append(f"{status[0]} {path}: a test file spread over the parts by case")
    return found


def tests(lines: Iterable[str]) -> list[str]:
    """The test files the changes add or change (a rename's or copy's new path; a deleted one has nothing to run),
    in the order given and each once."""
    found = []
    for line in lines:
        line = line.rstrip("\n")
        if not line.strip():
            continue
        status, *paths = line.split("\t")
        if status[0] == "D" or not paths:
            continue
        path = paths[-1]
        if TEST.fullmatch(path) and path not in found:
            found.append(path)
    return found


def main() -> int:
    lines = sys.stdin.readlines()
    why, changed = reasons(lines), tests(lines)
    for reason in why:
        print(reason, file=sys.stderr)
    for path in changed:
        print(f"test file: {path}", file=sys.stderr)
    print(f"ships={'true' if why else 'false'}")
    print(f"tests={' '.join(changed)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
