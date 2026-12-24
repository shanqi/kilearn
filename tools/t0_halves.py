"""Run one part of a pytest collection, split by test file, so a suite can run as parallel CI jobs.

    python -m pytest --part 1/2                                      # from the root (the option is the root conftest's)
    python tools/verify_installation.py --require-wheels --part 2/8  # the installed packages, suite by suite

A test file belongs to exactly one part, and the part is a function of the file's name within its suite
(`kilearn/test_loop.py`) and of nothing else. So the parts of a collection cover every test once by construction; a file
is in the same part in every install mode; adding or removing a file moves no other file; and every test of a file
runs in one process, in its usual order, with its module's fixtures built once. The T0 workflow runs each install
mode as eight parts (docs/BUILD.md, "Continuous integration").

For the workflow's count of parts the function is a plan, tools/t0_parts.json, which tools/t0_plan.py writes from
what each test took on CI: the parts it predicts end within a few seconds of each other. For any other count, and
for a file the plan does not name, it is the hash of the name (SALT): a file added since the plan goes by its hash to
one of the plan's parts for new files.

The files named in BY_CASE are the exception: each is long enough to fill most of a part by itself, so its tests
are spread over the parts one by one, the part a function of the file's name and the test's id within the file
(`test_x[case]`): over the parts the plan names for it, or over all of them. Every test still runs once and in the same
part in every install mode; such a file's tests keep their order within each part, and its module fixtures are built
once in each part that runs any of them.

Until 2026-12-19 the split was by the hash alone, and the parts were near equal in count, not in time. The costliest
thing a part did was not a test: the two-bit shape records, a session fixture of kilearn's suite (kilearn/tests/
conftest.py), took 110 to 230 s to set up, by the runner's processor, and every part set them up, since every part
held a file that uses them (until 2026-12-24, when a shape came to be gated in the first test that names it). Eight
parts by hash ran their tests in 206 to 521 s on CI (T0 run 50423923767), 503 s the longest at the median runner's
pace; the plan from that run puts the files that use the records into six parts and the rest beside them, 323 s the
longest at that pace. On its first run (50425829713) the parts came to 282 to 380 s at that pace. When a part nears
the limit of its job, or the parts have drifted apart as files were added, write the plan again from a recent run's
times (tools/t0_plan.py); when every part has grown, plan more parts.
"""
from __future__ import annotations

import json
import os
import platform
import time
import zlib
from pathlib import Path

import pytest

# The hash of a file's name, for a count of parts the plan is not for and for a file it does not name. Chosen on
# 2026-12-05, when the five parts were split by the hash alone (9.3 min the longest predicted; t0-halves-18: 12.0).
SALT = "t0-halves-97"

# The test files whose tests are spread over the parts one by one (the module docstring). Measured on 2026-11-30 on the
# branch that held the two-bit stack: kept whole, each of these filled most of a part on a CI runner, and the
# built-wheels part that held test_w2_pilot.py took 19 min 22 s of its 20 while another part took 3. Spread, the
# simulated longest part is about 13 minutes. A name here may be a file that exists only on a branch for now.
BY_CASE = frozenset({"kilearn/test_mesh.py", "kilearn/test_mesh_stages.py", "kilearn/test_w2_pilot.py"})


def key(path: Path) -> str:
    """The file's name within its suite: `kilearn/tests/test_loop.py` is `kilearn/test_loop.py` wherever the checkout is."""
    parts = Path(path).parts
    if "tests" in parts[:-1]:
        at = len(parts) - 1 - parts[::-1].index("tests")
        return "/".join((*parts[max(at - 1, 0):at], *parts[at + 1:]))
    return parts[-1]


# The plan for the workflow's count of parts (tools/t0_plan.py wrote it from what the tests took on CI): each test
# file's part, the parts each file in BY_CASE is spread over, and the parts a file the plan does not name goes to.
PLAN_FILE = Path(__file__).resolve().with_name("t0_parts.json")


def check(plan: dict) -> list[str]:
    """What is wrong with a plan; empty when nothing is. Each part named must be one of its parts, a file in BY_CASE
    has no part of its own (it is spread), and a list of parts names each once, so no test falls outside them."""
    count = plan.get("parts")
    if not (type(count) is int and count >= 2):
        return [f"parts is {count!r}, not a count of 2 or more"]
    one = lambda p: type(p) is int and 0 <= p < count
    some = lambda ps: isinstance(ps, list) and ps and all(one(p) for p in ps) and len(set(ps)) == len(ps)
    problems = [f"files: {name} is in BY_CASE, so it is spread, not placed" for name in plan.get("files", {}) if name in BY_CASE]
    problems += [f"files: {name} is in part {p!r}, not one of 0 to {count - 1}"
                 for name, p in plan.get("files", {}).items() if not one(p)]
    problems += [f"spread: {name} is not in BY_CASE" for name in plan.get("spread", {}) if name not in BY_CASE]
    problems += [f"spread: {name} is over {ps!r}, not distinct parts of 0 to {count - 1}"
                 for name, ps in plan.get("spread", {}).items() if not some(ps)]
    if not some(plan.get("new")):
        problems.append(f"new is {plan.get('new')!r}, not distinct parts of 0 to {count - 1}")
    return problems


def load(path: Path = PLAN_FILE) -> dict | None:
    """The plan at `path`, refused at once if anything in it is wrong; None when there is none."""
    if not path.exists():
        return None
    plan = json.loads(path.read_text(encoding="utf-8"))
    problems = check(plan)
    if problems:
        raise ValueError(f"{path}: " + "; ".join(problems))
    return plan


PLAN = load()


def part_of(path: Path, count: int, case: str | None = None) -> int:
    """Which part, counted from 0, a test of this file runs in when a collection is split into `count` parts: the
    file's part, or for a file in BY_CASE the part of the test itself, `case` being its id within the file
    (`test_x[a]`, `TestY::test_z`). A file in BY_CASE has no part of its own: without `case` it is refused.

    With the plan's count, a file the plan names is in its part, a file in BY_CASE is spread over the plan's parts for
    it, and any other file goes to one of the plan's parts for new files; with any other count, the hash of its
    name chooses among all the parts."""
    name = key(path)
    plan = PLAN if PLAN is not None and PLAN["parts"] == count else None
    if name in BY_CASE:
        if case is None:
            raise ValueError(f"{name} is split by test case (BY_CASE): give the test's id within the file")
        over = plan["spread"].get(name) if plan is not None else None
        over = over or range(count)
        return over[zlib.crc32(f"{SALT}:{name}::{case}".encode("utf-8")) % len(over)]
    if plan is not None:
        if name in plan["files"]:
            return plan["files"][name]
        return plan["new"][zlib.crc32(f"{SALT}:{name}".encode("utf-8")) % len(plan["new"])]
    return zlib.crc32(f"{SALT}:{name}".encode("utf-8")) % count


def planned(path: Path, count: int) -> bool:
    """Whether the plan places this file for `count` parts: it names it, or spreads it."""
    return PLAN is not None and PLAN["parts"] == count and (key(path) in PLAN["files"] or key(path) in PLAN["spread"])


def case_of(item) -> str:
    """A collected test's id within its file: the node id after the file's path, the same wherever the checkout
    and whatever the root directory is."""
    return item.nodeid.split("::", 1)[1]


def parse(spec: str) -> tuple[int, int]:
    """`N/M` as (N - 1, M). Anything that does not name one of M >= 2 parts is refused: it would select nothing,
    or everything."""
    number, _, count = spec.partition("/")
    if not (number.isdecimal() and count.isdecimal() and int(count) >= 2 and 1 <= int(number) <= int(count)):
        raise pytest.UsageError(f"--part takes N/M with 1 <= N <= M and M >= 2 (for example 1/2), not {spec!r}")
    return int(number) - 1, int(count)


# With this set to a directory, each part writes there what its tests took (times-<N>of<M>-<pid>.json, one per pytest
# process):
# every test's seconds, set-up and tear-down included, less the fixtures of a wider scope than the test, which are
# timed apart by what they cost themselves (a fixture inside another counts once), and which files use the costly
# ones. The T0 workflow keeps them as the run's artifacts; tools/t0_plan.py reads them.
TIMES = "T0_TIMES"
COSTLY = 1.0  # seconds: a fixture of a wider scope that took less is left in the time of the test that set it up


def _cpu() -> str:
    """The processor's model name, which sets the pace of a runner (Linux), or the platform's own name for it."""
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


class Part:
    """The pytest plugin: deselect every test whose file is in another part, and say in the header what ran."""

    def __init__(self, spec: str):
        self.index, self.count = parse(spec)
        self.kept = self.total = self.spread = self.unplanned = 0
        self.folder = os.environ.get(TIMES) or None
        self.names = {}  # a kept test's node id: its name within its suite, `kilearn/test_x.py::test_y[case]`
        self.uses = {}  # a kept file: the fixtures its tests declare, and the scoped ones they set up
        self.seconds = {}  # a test: its set-up, call and tear-down
        self.fixtures = []  # the costly fixtures of a wider scope, each once per set-up
        self._open = []  # the scoped fixtures being set up: the seconds of the scoped fixtures set up inside each
        self._test = None

    @pytest.hookimpl(trylast=True)  # after the suites' own deselection, so the counts are of tests that would run
    def pytest_collection_modifyitems(self, config, items):
        mine = [part_of(item.path, self.count, case_of(item)) == self.index for item in items]
        kept = [item for item, keep in zip(items, mine) if keep]
        dropped = [item for item, keep in zip(items, mine) if not keep]
        self.kept, self.total = len(kept), len(items)
        self.spread = len({key(item.path) for item in kept} & BY_CASE)
        self.unplanned = len({key(item.path) for item in kept if not planned(item.path, self.count)})
        for item in kept:
            self.names[item.nodeid] = f"{key(item.path)}::{case_of(item)}"
            self.uses.setdefault(key(item.path), set()).update(item.fixturenames)
        if dropped:
            config.hook.pytest_deselected(items=dropped)
            items[:] = kept

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_protocol(self, item, nextitem):
        self._test = self.names.get(item.nodeid)
        yield
        self._test = None

    @pytest.hookimpl(hookwrapper=True)
    def pytest_fixture_setup(self, fixturedef, request):
        if self.folder is None or fixturedef.scope == "function":
            yield
            return
        self._open.append(0.0)
        start = time.perf_counter()
        yield
        took = time.perf_counter() - start
        inside = self._open.pop()
        if self._open:
            self._open[-1] += took
        if took - inside >= COSTLY:
            self.fixtures.append({"fixture": fixturedef.argname, "scope": fixturedef.scope,
                                  "seconds": round(took - inside, 3), "test": self._test})
        if self._test is not None:  # a fixture asked for by name inside another is in no test's declared fixtures
            self.uses.setdefault(self._test.split("::", 1)[0], set()).add(fixturedef.argname)

    def pytest_runtest_logreport(self, report):
        name = self.names.get(report.nodeid)
        if self.folder is not None and name is not None:
            self.seconds[name] = self.seconds.get(name, 0.0) + report.duration

    def pytest_sessionfinish(self, session):
        if self.folder is None:
            return
        own = dict(self.seconds)
        for fixture in self.fixtures:
            if fixture["test"] in own:
                own[fixture["test"]] -= fixture["seconds"]
        shared = {f["fixture"] for f in self.fixtures if f["scope"] in ("session", "package")}
        record = {"part": f"{self.index + 1}/{self.count}", "python": platform.python_version(), "cpu": _cpu(),
                  "tests": {name: round(max(seconds, 0.0), 3) for name, seconds in sorted(own.items())},
                  "fixtures": self.fixtures,
                  "uses": {file: sorted(names & shared) for file, names in sorted(self.uses.items()) if names & shared}}
        folder = Path(self.folder)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"times-{self.index + 1}of{self.count}-{os.getpid()}.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")

    def pytest_report_collectionfinish(self, config, items):
        files = len({item.path for item in items})
        how = ("by the plan, tools/t0_parts.json" if PLAN is not None and PLAN["parts"] == self.count else
               "by the hash of each file's name")
        return (f"part {self.index + 1} of {self.count} {how} (tools/t0_halves.py): "
                f"{self.kept} of {self.total} tests, in {files} files, {self.spread} of them split by test case, "
                f"{self.unplanned} not in the plan")
