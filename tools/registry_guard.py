"""The registries of kilearn, kilearn-run and kilearn-cloud are the process's: what a test registers into one outside
its seam stays registered for every later test, which sees it only by chance of order (shanqi/kilearn#71's control
LEAK_REAL; #45's C5 found the same). The conftests register this plugin, so a test that leaves a registry changed
fails at its tear-down, naming each change, and so does the run. Each registry is a module's tables (REGISTRIES),
filled in place, and the seam that puts them back after a block:
- kilearn's onboarding tables, `kilearn.onboard`'s DECLARATIONS, RELEASES and REGISTERED:
  `kilearn.testing.isolated_onboarding()`;
- kilearn's precision contracts, `kilearn.params`' CONTRACTS and REGISTERED_CONTRACTS:
  `kilearn.testing.isolated_contracts()`;
- kilearn's signals and streams, `kilearn.spec`'s TYPES, SIGNALS, STREAMS and REGISTERED: `kilearn.testing.restored`
  over the four (#61; kilearn/tests/test_signal_registry.py's `kilearns_own`);
- kilearn-run's signal kinds, `kilearn_run.recipe`'s _SIGNAL_KINDS and _TRAINS_ON, and the tuple SIGNAL_KINDS in every
  loaded module of kilearn-run that binds it: `kilearn_run.testing.isolated_signal_kinds()` (#71).
  `register_signal_kind` binds the tuple anew, and after a split of recipe a re-export is a binding apart: the seam
  puts back each one;
- kilearn-run's environments, `kilearn_run.envs`' ENVIRONMENTS and _BY: `kilearn_run.testing.isolated_environments()`;
- kilearn-run's site, `kilearn_run.site`'s list _SITE, which holds at most one: `kilearn_run.testing.isolated_site()`
  (#85), whose block starts with no site. `site.register` fills the list in place and every reader goes through it,
  so the guard puts back its items in the same list. A spawned replica (`kilearn_run.device.replicated`) registers
  the site it was given in its own process, which the guard does not see; that process ends with its backend;
- kilearn-cloud's providers, `kilearn_cloud`'s _PROVIDERS and _REGISTERED_PROVIDERS:
  `kilearn_cloud.testing.isolated_providers()`.

What it compares: a copy of each table (a dict, its nested dicts copied too, since a registration writes into them,
as `restored` copies them; a list, its items), and each binding of the tuple itself. A dict is compared entry by entry,
and a list whole. An entry is unchanged while it holds the same object, or one of the same type that is equal to it
and reads the same (its repr): an equal value set anew, or an equal tuple bound anew, is no change, but a contract
whose scheme differs only in a field its equality skips (`dense_block`) is one. A module loaded or dropped since the
last check is not a registration, and is not compared until both checks see it; a registration writes the tables, and
those are compared whenever their module is loaded. The registries are the process's own, so another run in the same
tree cannot change them.

It imports none of them: kilearn's three import torch (`kilearn.onboard` about 10 s cold), and `tools/tests` and
kilearn-cloud's suite load no torch, nor any package of the others they do not import themselves. So a registry is
compared from the first check that finds its module loaded, and what that check saw is its baseline. Each suite's
conftest loads its own package's registry modules before it registers the guard (kilearn-run's also its signals,
which register into kilearn's spec), and a check follows every collected file and directory, so each suite's tables
are compared from before its first test file is imported. A registration made while a module is imported (a package
that registers its own entries, a test file that registers at its top) is in the baseline only when that import is
the one that loads the registry's module, and is found otherwise. A module of these packages that registers into
another's tables when imported (AT_IMPORT: kilearn-run's pair and soft signals, in `kilearn.spec`) moves that
registry's baseline: the check that first finds it loaded takes those tables as they are then, and reports no change
in them. A run loads each suite's conftest before the guard starts when its paths, or testpaths, name the suite's
tests, and as it collects the suite's folder otherwise (`pytest .` from the root: kilearn's, and spec, before
kilearn-run's). No other module registers when imported, outside its own registry's module
(kilearn-run's toy environment, imported by `kilearn_run.envs` itself).
- After each collected file or directory, and before each test's set-up, each registry is compared with what the last
  check saw. A difference there (a registration while collecting, between tests, or by a plugin) fails no test, and is
  kept: it is what the next check compares with, and the run fails at its end.
- After each test's tear-down (fixtures of a wider scope included, when the test is their last), a difference fails
  the test's tear-down, naming each change, and the guard puts back each table and binding that changed as the check
  before the test saw it, so that a leak fails the test that made it and no later one. A fixture that registers for a
  module or a session is blamed on its first test, so a fixture that registers is one of each test's (function
  scope), as kilearn-run's suite registers the site its tests run as (run/tests/conftest.py's `site_of_the_tests`).
- When the session finishes, each registry is compared with its baseline. A difference, or a change a check kept,
  fails the run, and the summary names every change and when each check saw it.

Four conftests register it, once a run, whichever the run loads first: the root's (`make test`, `tools/tests`, runs
across suites) and kilearn's, kilearn-run's and kilearn-cloud's tests' own, since a run of one suite alone takes the
suite's directory as its root and never loads the root's. It is a file of `tools/`, loaded by path, so that none of
the packages ships pytest code. The device tier (`kilearn_run.selfcheck`, t1) does not register it: the tier runs the
same from the installed wheel as from a checkout, and the wheel has no `tools/`. Its one registration is in a fixture
of each case's own scope, inside the seam.

`-p no:kilearn-registry-guard` blocks it, for a control that shows what a run did before the guard, and so does
`-p no:kilearn-signal-kind-guard`, the name #78 gave it when it compared the signal kinds alone.
"""
from __future__ import annotations

import sys

import pytest

NAME = "kilearn-registry-guard"  # `-p no:kilearn-registry-guard` blocks it
ALIAS = "kilearn-signal-kind-guard"  # #78's name for it, blocking it too
# (the module, its tables, what they hold, the seam a test registers inside)
REGISTRIES = (
    ("kilearn.onboard", ("DECLARATIONS", "RELEASES", "REGISTERED"), "kilearn's onboarding tables",
     "kilearn.testing.isolated_onboarding()"),
    ("kilearn.params", ("CONTRACTS", "REGISTERED_CONTRACTS"), "kilearn's precision contracts",
     "kilearn.testing.isolated_contracts()"),
    ("kilearn.spec", ("TYPES", "SIGNALS", "STREAMS", "REGISTERED"), "kilearn's signals and streams",
     "kilearn.testing.restored(spec.TYPES, spec.SIGNALS, spec.STREAMS, spec.REGISTERED)"),
    ("kilearn_run.recipe", ("_SIGNAL_KINDS", "_TRAINS_ON"), "kilearn-run's signal kinds",
     "kilearn_run.testing.isolated_signal_kinds()"),
    ("kilearn_run.envs", ("ENVIRONMENTS", "_BY"), "kilearn-run's environments",
     "kilearn_run.testing.isolated_environments()"),
    ("kilearn_run.site", ("_SITE",), "kilearn-run's site", "kilearn_run.testing.isolated_site()"),
    ("kilearn_cloud", ("_PROVIDERS", "_REGISTERED_PROVIDERS"), "kilearn-cloud's providers",
     "kilearn_cloud.testing.isolated_providers()"),
)
BOUND = ("kilearn_run", "SIGNAL_KINDS", "kilearn_run.recipe")  # (package, the name, its registry's module)
AT_IMPORT = {"kilearn_run.signals": "kilearn.spec"}  # a module: the registry's module it registers into when imported


def _copied(value):
    return {k: _copied(v) for k, v in value.items()} if type(value) is dict else value


def snapshot() -> dict[str, object]:
    """The registries as they are, by `module.attribute`: a copy of each table of a loaded module (a dict, or a list's
    items), and the tuple each loaded module of kilearn-run binds as `SIGNAL_KINDS`, itself."""
    held = {}
    for module, tables, _, _ in REGISTRIES:
        loaded = sys.modules.get(module)
        for table in tables if loaded is not None else ():
            if type(vars(loaded).get(table)) is dict:
                held[f"{module}.{table}"] = _copied(vars(loaded)[table])
            elif type(vars(loaded).get(table)) is list:
                held[f"{module}.{table}"] = list(vars(loaded)[table])
    package, bound, _ = BOUND
    for name, module in sys.modules.copy().items():
        if name.split(".")[0] == package and module is not None and bound in vars(module):
            held[f"{name}.{bound}"] = vars(module)[bound]
    return held


def _same(old, new) -> bool:
    """The same object, or one of the same type, equal to it, that reads the same: a field its equality leaves out (a
    two-bit scheme's `dense_block`, which makes two contracts two definitions) shows in its repr."""
    if old is new:
        return True
    try:
        return type(old) is type(new) and bool(old == new) and repr(old) == repr(new)
    except Exception:  # noqa: BLE001 - a value that cannot say it is equal is taken as changed
        return False


def _shown(value) -> str:
    text = repr(value)
    return text if len(text) <= 120 else text[:117] + "..."


def _differences(where: str, old, new) -> list[str]:
    if type(old) is not dict or type(new) is not dict:
        return [] if _same(old, new) else [f"{where}: {_shown(new)}, was {_shown(old)}"]
    lines = [f"{where}: {key!r} added ({_shown(new[key])})" for key in new if key not in old]
    for key in old:
        if key not in new:
            lines.append(f"{where}: {key!r} removed")
        elif type(old[key]) is dict and type(new[key]) is dict:
            lines += _differences(f"{where}[{key!r}]", old[key], new[key])
        elif not _same(old[key], new[key]):
            lines.append(f"{where}: {key!r} is {_shown(new[key])}, was {_shown(old[key])}")
    return lines


def changes(before: dict, after: dict) -> list[str]:
    """What differs between two snapshots, in what both hold: a line for each entry added to, removed from or changed
    in a dict (a nested table's own entries, under its key), one for each list that holds other items, and one for each
    binding of the tuple that holds other kinds."""
    return [line for lines in _changed(before, after).values() for line in lines]


def _changed(before: dict, after: dict) -> dict[str, list[str]]:
    """Each table or binding both snapshots hold that differs, with its lines, in order."""
    found = {where: _differences(where, before[where], after[where]) for where in sorted(before.keys() & after.keys())}
    return {where: lines for where, lines in found.items() if lines}


def put_back(held: dict) -> None:
    """Each table and binding of `held` (a snapshot, or part of one) as it was then, in the modules loaded now: a
    table's contents in place (a dict's entries, a list's items: modules may bind the table itself), and each binding
    to the very tuple it held."""
    for where, value in held.items():
        module, attribute = where.rsplit(".", 1)
        loaded = sys.modules.get(module)
        if loaded is None:
            continue
        if type(value) is dict:
            table = vars(loaded)[attribute]
            table.clear()
            table.update(_copied(value))
        elif type(value) is list:
            vars(loaded)[attribute][:] = value
        else:
            setattr(loaded, attribute, value)


def registry_of(where: str) -> tuple:
    """The entry of REGISTRIES a snapshot's key belongs to."""
    module, attribute = where.rsplit(".", 1)
    if attribute == BOUND[1] and module.split(".")[0] == BOUND[0]:
        module = BOUND[2]
    return next(entry for entry in REGISTRIES if entry[0] == module)


def _advice(wheres) -> str:
    seams = dict.fromkeys(f"{what} inside `with {seam}:`" for what, seam in
                          (registry_of(where)[2:] for where in sorted(wheres)))
    return (f"A test registers {'; '.join(seams)}, in the test or in a fixture of its own scope: the seam puts every "
            f"table back after the block.")


def _named(wheres) -> str:
    names = list(dict.fromkeys(registry_of(where)[2] for where in sorted(wheres)))
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def register(config) -> None:
    """The guard in this run, registered by the first conftest that asks; a later conftest asks in vain, and so does
    any when the run blocks the guard by either name."""
    manager = config.pluginmanager
    if manager.has_plugin(NAME) or manager.is_blocked(ALIAS):
        return
    manager.register(RegistryGuard(), NAME)


class RegistryGuard:
    """The plugin (the module docstring); the first baselines are taken here."""

    def __init__(self):
        self.start = self.seen = snapshot()
        self.imported = {name for name in AT_IMPORT if name in sys.modules}
        self.found = []  # [when the check saw it, its lines, the tables and bindings it changed, whether put back]
        self.differs, self.ended = [], []  # the run's end against the baselines: the lines, what changed

    def _check(self, when: str) -> tuple[list[str], dict]:
        """What changed since the last check, recorded, and the part of the last check's snapshot that changed. The new
        state is what the next check compares with; a table seen for the first time, or one a module that registers
        when imported has just written into, takes it as its baseline."""
        now, last = snapshot(), self.seen
        imported = {name for name in AT_IMPORT if name in sys.modules}
        moved = {AT_IMPORT[name] for name in imported - self.imported}
        self.imported = imported
        compared = {where: last[where] for where in last if where.rsplit(".", 1)[0] not in moved}
        found = _changed(compared, now)
        lines = [line for listed in found.values() for line in listed]
        changed = {where: compared[where] for where in found}
        self.start = {**self.start, **{where: now[where] for where in now
                                       if where not in self.start or where.rsplit(".", 1)[0] in moved}}
        self.seen = now
        if lines:
            self.found.append([when, lines, sorted(changed), False])
        return lines, changed

    def pytest_collectreport(self, report):
        self._check(f"after collecting {report.nodeid or 'the session'}, in no test")

    def pytest_runtest_logstart(self, nodeid):
        self._check(f"before {nodeid}, in no test")

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_teardown(self, item):
        try:
            result = yield
        except BaseException:  # the tear-down's own error is the one reported; the registries are still put back
            self._put_back(*self._check(f"after {item.nodeid}"))
            raise
        lines, changed = self._check(f"after {item.nodeid}")
        if lines:
            self._put_back(lines, changed)
            listed = "".join(f"  {line}\n" for line in lines)
            pytest.fail(f"This test left {_named(changed)} changed (its set-up to its tear-down): what a test "
                        f"registers outside a registry's seam lasts for the process, and every later test sees it.\n"
                        f"{listed}{_advice(changed)} The guard has put them back as they were before this test.",
                        pytrace=False)
        return result

    def _put_back(self, lines, changed):
        if lines:
            put_back(changed)
            self.found[-1][3] = True
            self.seen = snapshot()

    def pytest_sessionfinish(self, session):
        now = snapshot()
        self.differs = changes(self.start, now)
        self.ended = list(_changed(self.start, now))
        kept = any(not put for *_, put in self.found)
        if (self.differs or kept) and session.exitstatus in (pytest.ExitCode.OK, pytest.ExitCode.NO_TESTS_COLLECTED):
            session.exitstatus = pytest.ExitCode.TESTS_FAILED

    def pytest_terminal_summary(self, terminalreporter):
        if not (self.differs or self.found):
            return
        write = terminalreporter.line
        terminalreporter.section("kilearn's registries were left changed", sep="=", red=True, bold=True)
        write("against each registry's baseline:")
        for line in self.differs or ["(as they were: each change was put back)"]:
            write(f"  {line}")
        for when, lines, _, _ in self.found:
            write(f"seen {when}: " + "; ".join(lines))
        write(_advice([*self.ended, *(where for _, _, wheres, _ in self.found for where in wheres)]))
