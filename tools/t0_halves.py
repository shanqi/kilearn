"""Run one part of a pytest collection, split by test file, so a suite can run as parallel CI jobs.

    python -m pytest --part 1/2                                      # from the root (the option is the root conftest's)
    python tools/verify_installation.py --require-wheels --part 2/2  # the installed packages, suite by suite

A test file belongs to exactly one part, and the part is a function of the file's name within its suite
(`kilearn/test_loop.py`) and of nothing else. So the parts of a collection cover every test once by construction; a file
is in the same part in every install mode; adding or removing a file moves no other file; and every test of a file
runs in one process, in its usual order, with its module's fixtures built once. The T0 workflow runs each install
mode as five parts (docs/BUILD.md, "Continuous integration").

The files named in BY_CASE are the exception: each is long enough to fill most of a part by itself, so its tests
are spread over the parts one by one, the part a function of the file's name and the test's id within the file
(`test_x[case]`). Every test still runs once and in the same part in every install mode; such a file's tests keep
their order within each part, and its module fixtures are built once in each part that runs any of them.

The split is by name, not by measured time, so the parts are near equal, not equal. SALT was chosen
so that the parts take about the same time; it is not re-tuned as files are added. When a part nears the limit of its job because one file has grown, name the file in
BY_CASE; when every part has grown, split into more parts.

That happened once, from four parts to five. At that point the four root parts measured 475, 975, 481 and 499 s
on a CI runner under t0-halves-18, and 764, 501, 640 and 849 s under another salt tried then: every part had grown
and the longest went past the twenty minutes on slower runners. The salt was chosen again with the split, from
times weighted by both runs' slowest-20 lists (other tests by their local time and their file's CI-to-local
ratio). That model's error on the eight measured parts was up to 26%, so the five parts' own CI times are the
check, not its prediction.
"""
from __future__ import annotations

import zlib
from pathlib import Path

import pytest

# Predicted root parts when this salt was chosen, five parts: 9.3 min the longest (t0-halves-18: 12.0 min).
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


def part_of(path: Path, count: int, case: str | None = None) -> int:
    """Which part, counted from 0, a test of this file runs in when a collection is split into `count` parts: the
    file's part, or for a file in BY_CASE the part of the test itself, `case` being its id within the file
    (`test_x[a]`, `TestY::test_z`). A file in BY_CASE has no part of its own: without `case` it is refused."""
    name = key(path)
    if name in BY_CASE:
        if case is None:
            raise ValueError(f"{name} is split by test case (BY_CASE): give the test's id within the file")
        return zlib.crc32(f"{SALT}:{name}::{case}".encode("utf-8")) % count
    return zlib.crc32(f"{SALT}:{name}".encode("utf-8")) % count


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


class Part:
    """The pytest plugin: deselect every test whose file is in another part, and say in the header what ran."""

    def __init__(self, spec: str):
        self.index, self.count = parse(spec)
        self.kept = self.total = self.spread = 0

    @pytest.hookimpl(trylast=True)  # after the suites' own deselection, so the counts are of tests that would run
    def pytest_collection_modifyitems(self, config, items):
        mine = [part_of(item.path, self.count, case_of(item)) == self.index for item in items]
        kept = [item for item, keep in zip(items, mine) if keep]
        dropped = [item for item, keep in zip(items, mine) if not keep]
        self.kept, self.total = len(kept), len(items)
        self.spread = len({key(item.path) for item in kept} & BY_CASE)
        if dropped:
            config.hook.pytest_deselected(items=dropped)
            items[:] = kept

    def pytest_report_collectionfinish(self, config, items):
        files = len({item.path for item in items})
        return (f"part {self.index + 1} of {self.count} by test file (tools/t0_halves.py): "
                f"{self.kept} of {self.total} tests, in {files} files, {self.spread} of them split by test case")
