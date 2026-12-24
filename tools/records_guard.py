"""kilearn's own support records (`kilearn/support/`, `onboard.RECORDS`) are not the tests' to write. A test that gates
writes into a records folder of its own (`records=`, or `kilearn.testing.kilearn_records`); when that redirect breaks,
the gate writes into kilearn's folder, and until 2026-12-24 every test still passed (the positive control C2 of the
test seams, shanqi/kilearn#45). The conftests register this plugin over the folder of the kilearn the run imported, so
a test that writes, changes or deletes anything there fails, and so does the run.

Three conftests register it, once a run, whichever the run loads first: the root's, for `make test` and `tools/tests`,
and kilearn's and kilearn-run's tests' own, since a run of one suite (`pytest kilearn/tests/test_x.py`, `make records`,
each suite of the built-wheels job) takes the suite's directory as its root and never loads the root's. A source
distribution has the suite's tests without `tools/`, and runs them without the guard.

What it compares with is a snapshot taken when the guard is registered, before any test is collected: every entry
under the folder and the folder itself, each with its modification time, and each file with its bytes.
- Before each test's set-up and after its tear-down (fixtures of a wider scope included), the folder is read again and
  compared with what the last check saw. A difference after the tear-down fails that test's tear-down with the entries
  it names; one before the set-up (made while collecting, between tests, or by another process) fails no test. Either
  is what the next check compares with, so a change fails at most one test.
- When the session finishes, the folder is compared with the first snapshot. A difference fails the run, and the
  summary names every entry and when each check saw it.

Why a snapshot, and not a comparison with git or a read-only folder:
- It needs no git. The built-wheels job runs the suites against the installed wheel, whose folder is in
  site-packages, and a tree may be a copy without `.git`.
- A developer's own edits to a record, committed or not, are in the snapshot, so they fail nothing: only a change made
  during the run does.
- Runs that share a tree (`make test PYTEST_ARGS="--part k/8"`, several at once) each compare with their own start and
  change nothing. A read-only folder would have each run set permissions the others rely on, and a run that was killed
  would leave the tree read-only. Tests copy kilearn's records into folders of their own with `shutil.copytree`, which
  copies the mode, so those copies would be read-only too. Permissions also do not hold for root, and they cannot fail
  a test whose code swallows the error.
- A record written again with the same bytes has a new modification time. That is still a write into kilearn's records.

A change by another process in the same tree (a parallel run, an editor, `git checkout`) fails the test that was
running when it was seen. The message says so.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

NAME = "kilearn-records-guard"  # `-p no:kilearn-records-guard` blocks it
ADVICE = ("A test writes support records into a folder of its own: it gates with `records=`, or under "
          "`kilearn.testing.kilearn_records(folder)`. Nothing here puts the folder back.")


def snapshot(folder: Path) -> dict[str, tuple]:
    """Every entry under `folder` and the folder itself (`.`), by its path relative to the folder: a directory's
    modification time, and a file's modification time and bytes. An absent folder has no entries."""
    entries = {}
    for top, directories, files in os.walk(folder):
        directories.sort()
        here = Path(top)
        entries[here.relative_to(folder).as_posix()] = ("directory", here.stat().st_mtime_ns, None)
        for name in sorted(files):
            path = here / name
            try:
                entries[path.relative_to(folder).as_posix()] = ("file", path.stat().st_mtime_ns, path.read_bytes())
            except FileNotFoundError:  # removed while it was read: the next check sees it gone
                pass
    return entries


def changes(before: dict, after: dict) -> list[str]:
    """What differs between two snapshots, a line for each entry: added, removed, changed (other bytes), or written
    again with the same bytes. A directory whose time alone moved is named only when nothing else differs: then an
    entry was made in it and removed again."""
    lines, directories = [], []
    for name in sorted(before.keys() | after.keys()):
        old, new = before.get(name), after.get(name)
        if old == new:
            continue
        if old is None or new is None:
            lines.append(f"{name}: {'added' if old is None else 'removed'}")
        elif old[0] != new[0] or old[2] != new[2]:
            lines.append(f"{name}: changed")
        elif old[0] == "file":
            lines.append(f"{name}: written again, with the same bytes")
        else:
            directories.append(f"{name}: an entry was made in it and removed again")
    return lines or directories


def register(config, folder: Path) -> None:
    """The guard over `folder` in this run, registered by the first conftest that asks; a later one asks in vain, and so
    does any when the run blocks the name."""
    if not config.pluginmanager.has_plugin(NAME):
        config.pluginmanager.register(RecordsGuard(folder), NAME)


class RecordsGuard:
    """The plugin over `folder` (the module docstring); the snapshot it compares with is taken here."""

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self.start = self.seen = snapshot(self.folder)
        self.found = []  # (when the check saw it: after or before a test, the lines)
        self.differs = []  # the run's end against the first snapshot

    def _check(self, when: str) -> list[str]:
        now = snapshot(self.folder)
        if now == self.seen:
            return []
        lines, self.seen = changes(self.seen, now), now
        self.found.append((when, lines))
        return lines

    def pytest_runtest_logstart(self, nodeid):
        self._check(f"before {nodeid}, in no test")

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_teardown(self, item):
        try:
            result = yield
        except BaseException:  # the tear-down's own error is the one reported; the summary still names the change
            self._check(f"after {item.nodeid}")
            raise
        lines = self._check(f"after {item.nodeid}")
        if lines:
            listed = "".join(f"  {line}\n" for line in lines)
            pytest.fail(f"kilearn's own records ({self.folder}) changed while this test ran (its set-up to its "
                        f"tear-down), or while another process used this tree.\n{listed}{ADVICE}", pytrace=False)
        return result

    def pytest_sessionfinish(self, session):
        self.differs = changes(self.start, snapshot(self.folder))
        if self.differs and session.exitstatus in (pytest.ExitCode.OK, pytest.ExitCode.NO_TESTS_COLLECTED):
            session.exitstatus = pytest.ExitCode.TESTS_FAILED

    def pytest_terminal_summary(self, terminalreporter):
        if not (self.differs or self.found):
            return
        write = terminalreporter.line
        terminalreporter.section("kilearn's own records were written", sep="=", red=True, bold=True)
        write(f"{self.folder}, against the run's start:")
        for line in self.differs or ["(as it was: changed, and changed back)"]:
            write(f"  {line}")
        for when, lines in self.found:
            write(f"seen {when}: " + "; ".join(lines))
        write(ADVICE)
