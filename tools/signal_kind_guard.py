"""kilearn-run's signal kinds (`kilearn_run.recipe.register_signal_kind`) are the process's: a kind a test registers
outside `kilearn_run.testing.isolated_signal_kinds()` stays registered for every later test. Until 2026-12-24 nothing
in the suite saw it: a leak failed a later test only when test_recipe's registration test, which names every kind,
happened to run after it (shanqi/kilearn#71's control LEAK_REAL; #45's C5 found the same). The conftests register this
plugin, so a test that leaves the kinds changed fails at its tear-down, naming them, and so does the run.

What it compares: recipe's two tables, `_SIGNAL_KINDS` (kind → who registered it) and `_TRAINS_ON`, and the tuple
`SIGNAL_KINDS` in every loaded module of kilearn-run that binds it. `register_signal_kind` binds the tuple anew, and
after a split of recipe a re-export is a binding apart: these are the bindings `isolated_signal_kinds` puts back. A
module loaded or dropped since the last check is not a registration, and is not compared until both checks see it;
a registration writes the tables, and those are always compared. A tuple is compared by the kinds it holds: an equal
one bound anew is no change. The registry is the process's own, so another run in the same tree cannot change it.

Two conftests register it, once a run, whichever the run loads first: the root's (`make test`, `tools/tests`, runs
across suites) and kilearn-run's tests' own, since a run of that suite alone takes the suite's directory as its root
and never loads the root's. It is a file of `tools/`, loaded by path, and imports only recipe: `kilearn_run.testing`,
where the seam is, imports torch, which every run the root conftest governs would then load, `tools/tests` included.
The device tier (`kilearn_run.selfcheck`, t1) does not register it: the tier runs the same from the installed wheel
as from a checkout, and the wheel has no `tools/`. Its one registration is in a fixture of each case's own scope,
inside the seam.

The baseline is what is registered when the guard is registered, before any test is collected: kilearn-run's built-in
kinds, which recipe holds once imported (the guard imports it). A registration after that lasts for the process
whatever made it, a test or a module a test imports that registers kinds when imported, so either is a leak unless it
is made inside the seam. No module of kilearn-run registers a kind when imported; one that did would be imported in
`register`, beside recipe, to be in the baseline.
- Before each test's set-up, the registry is compared with what the last check saw. A difference there (a
  registration while collecting, between tests, or by a plugin) fails no test, and is kept: it is what the next check
  compares with, and the run fails at its end.
- After each test's tear-down (fixtures of a wider scope included, when the test is their last), a difference fails
  the test's tear-down, naming each change, and the guard puts the tables and bindings back as the check before the
  test saw them, so that a leak fails the test that made it and no later one. A fixture that registers a kind for a
  module or a session is blamed on its first test: a fixture registers a kind for each test (function scope), as
  every fixture does.
- When the session finishes, the registry is compared with the baseline. A difference fails the run, and the summary
  names every change and when each check saw it.

`-p no:kilearn-signal-kind-guard` blocks it, for a control that shows what a run did before the guard.
"""
from __future__ import annotations

import importlib
import importlib.util
import sys

import pytest

NAME = "kilearn-signal-kind-guard"  # `-p no:kilearn-signal-kind-guard` blocks it
PACKAGE = "kilearn_run"
TABLES = (("kilearn_run.recipe", "_SIGNAL_KINDS"), ("kilearn_run.recipe", "_TRAINS_ON"))  # (module, its dict)
BOUND = "SIGNAL_KINDS"  # the tuple `register_signal_kind` binds anew, wherever a module of kilearn-run binds it
ADVICE = ("A test registers a signal kind inside `with kilearn_run.testing.isolated_signal_kinds():`, in the test or "
          "in a fixture of its own scope, which puts every table and binding of the kinds back after the block.")


def snapshot() -> dict[str, object]:
    """The registry as it is, by `module.attribute`: a copy of each table of a loaded module, and the tuple each loaded
    module of kilearn-run binds as `SIGNAL_KINDS`, itself."""
    held = {}
    for module, table in TABLES:
        loaded = sys.modules.get(module)
        if loaded is not None:
            held[f"{module}.{table}"] = dict(vars(loaded)[table])
    for name, module in sys.modules.copy().items():
        if name.split(".")[0] == PACKAGE and module is not None and BOUND in vars(module):
            held[f"{name}.{BOUND}"] = vars(module)[BOUND]
    return held


def changes(before: dict, after: dict) -> list[str]:
    """What differs between two snapshots, in what both hold: a line for each kind added to, removed from or changed
    in a table, and one for each binding of the tuple that holds other kinds (an equal tuple bound anew is none)."""
    lines = []
    for where in sorted(before.keys() & after.keys()):
        old, new = before[where], after[where]
        if old == new:
            continue
        if isinstance(old, dict):
            for kind in [k for k in new if k not in old] + [k for k in old if k not in new or old[k] != new[k]]:
                if kind not in old:
                    lines.append(f"{where}: {kind!r} added ({new[kind]!r})")
                elif kind not in new:
                    lines.append(f"{where}: {kind!r} removed")
                else:
                    lines.append(f"{where}: {kind!r} is {new[kind]!r}, was {old[kind]!r}")
        else:
            lines.append(f"{where}: {new!r}, was {old!r}")
    return lines


def put_back(held: dict) -> None:
    """Each table and binding of `held` (a snapshot) as it was then, in the modules loaded now: a table's contents in
    place, and each binding to the very tuple it held."""
    for where, value in held.items():
        module, attribute = where.rsplit(".", 1)
        loaded = sys.modules.get(module)
        if loaded is None:
            continue
        if isinstance(value, dict):
            table = vars(loaded)[attribute]
            table.clear()
            table.update(value)
        else:
            setattr(loaded, attribute, value)


def register(config) -> None:
    """The guard in this run, registered by the first conftest that asks, once kilearn-run's recipe is imported for
    the baseline; a later conftest asks in vain, and so does any when the run blocks the name. Without kilearn-run
    there is nothing to guard."""
    if config.pluginmanager.has_plugin(NAME) or importlib.util.find_spec(PACKAGE) is None:
        return
    for module, _ in TABLES:
        importlib.import_module(module)
    config.pluginmanager.register(SignalKindGuard(), NAME)


class SignalKindGuard:
    """The plugin (the module docstring); the baseline it compares with is taken here."""

    def __init__(self):
        self.start = self.seen = snapshot()
        self.found = []  # (when the check saw it: after or before a test, the lines)
        self.differs = []  # the run's end against the baseline

    def _check(self, when: str) -> tuple[list[str], dict]:
        """What changed since the last check, recorded, and what the last check saw; the new state is what the next
        check compares with."""
        now, last = snapshot(), self.seen
        lines = changes(last, now)
        self.seen = now
        if lines:
            self.found.append((when, lines))
        return lines, last

    def pytest_runtest_logstart(self, nodeid):
        self._check(f"before {nodeid}, in no test")

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_teardown(self, item):
        try:
            result = yield
        except BaseException:  # the tear-down's own error is the one reported; the registry is still put back
            lines, last = self._check(f"after {item.nodeid}")
            if lines:
                put_back(last)
                self.seen = snapshot()
            raise
        lines, last = self._check(f"after {item.nodeid}")
        if lines:
            put_back(last)
            self.seen = snapshot()
            listed = "".join(f"  {line}\n" for line in lines)
            pytest.fail(f"kilearn-run's signal kinds were left changed by this test (its set-up to its tear-down): a "
                        f"kind registered outside the seam lasts for the process, and every later test sees it.\n"
                        f"{listed}{ADVICE} The guard has put them back as they were before this test.", pytrace=False)
        return result

    def pytest_sessionfinish(self, session):
        self.differs = changes(self.start, snapshot())
        if self.differs and session.exitstatus in (pytest.ExitCode.OK, pytest.ExitCode.NO_TESTS_COLLECTED):
            session.exitstatus = pytest.ExitCode.TESTS_FAILED

    def pytest_terminal_summary(self, terminalreporter):
        if not (self.differs or self.found):
            return
        write = terminalreporter.line
        terminalreporter.section("kilearn-run's signal kinds were left changed", sep="=", red=True, bold=True)
        write("against the run's start:")
        for line in self.differs or ["(as they were: each change was put back)"]:
            write(f"  {line}")
        for when, lines in self.found:
            write(f"seen {when}: " + "; ".join(lines))
        write(ADVICE)
