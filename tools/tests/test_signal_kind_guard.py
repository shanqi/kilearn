"""The signal-kind guard (tools/signal_kind_guard.py): a test that leaves a kilearn-run signal kind registered fails at
its tear-down, naming it, the kinds are put back, and the run fails; a registration while collecting fails the run
and no test. Toy suites run in this process with a guard of their own, as tools/tests/test_records_guard.py runs its
toy collections; they register in kilearn-run's real recipe, and each test puts what a toy left back through the
seam (`kinds`), so this run's own guard sees nothing."""

import importlib.util
import itertools
import subprocess
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("signal_kind_guard", ROOT / "tools" / "signal_kind_guard.py")
sg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sg)

rc = pytest.importorskip("kilearn_run.recipe")
# Each toy suite's module a name of its own, here and apart from test_records_guard's `test_toy_N`: importlib mode keeps a
# module by its name, so a run of both files would otherwise collect that file's toy again.
RUNS = itertools.count()
BUILT_IN = ("ce", "pair", "soft", "closed_set")


class Registers:
    """As each conftest does: the guard, asked for twice, registered once."""

    def pytest_configure(self, config):
        sg.register(config)
        sg.register(config)
        self.guards = [p for p in config.pluginmanager.get_plugins() if isinstance(p, sg.SignalKindGuard)]


class Reports:
    def __init__(self):
        self.outcomes = {}  # test name: its call's outcome, and its tear-down's failure if it had one

    def pytest_runtest_logreport(self, report):
        name = report.nodeid.rsplit("::", 1)[-1]
        if report.when == "call":
            self.outcomes[name] = (report.outcome, self.outcomes.get(name, (None, None))[1])
        elif report.when == "teardown" and report.failed:
            self.outcomes[name] = (self.outcomes[name][0], report.longreprtext)


@pytest.fixture
def kinds():
    """The registry as it was, back after the test, whatever a toy suite left of it: the seam's own block."""
    from kilearn_run.testing import isolated_signal_kinds

    assert tuple(rc.signal_kinds()) == rc.SIGNAL_KINDS == BUILT_IN  # what each toy's expected lines start from
    with isolated_signal_kinds():
        yield


def _run(tmp_path, source, *plugins, args=()):
    tests = tmp_path / "toy"
    tests.mkdir(parents=True)
    head = "from kilearn_run import recipe as rc\nfrom kilearn_run.testing import isolated_signal_kinds\n\n"
    (tests / f"test_kinds_toy_{next(RUNS)}.py").write_text(head + source, encoding="utf-8")
    registers, reports = Registers(), Reports()
    code = pytest.main(["-q", "-p", "no:cacheprovider", "-p", "no:faulthandler", "--import-mode=importlib", *args,
                        "--rootdir", str(tests), str(tests)], plugins=[registers, reports, *plugins])
    assert len(registers.guards) == (0 if "no:" + sg.NAME in args else 1)
    return code, reports.outcomes


LEAKS = '''
def test_reads():
    assert "ce" in rc.SIGNAL_KINDS

def test_registers_outside_the_seam():
    rc.register_signal_kind("toy_pg", by="a-project", trains_on="its rounds")

def test_after_the_leak():
    assert "toy_pg" not in rc.signal_kinds() and rc.trains_on("toy_pg") is None and "toy_pg" not in rc.SIGNAL_KINDS
    rc.register_signal_kind("toy_pg", by="another-project")  # refused had the leak lasted
    rc._SIGNAL_KINDS.pop("toy_pg")
    rc.SIGNAL_KINDS = tuple(rc._SIGNAL_KINDS)  # taken out again, the tuple equal to the one before: no change

def test_registers_inside_the_seam():
    with isolated_signal_kinds():
        rc.register_signal_kind("seam_pg", by="a-project", trains_on="its rounds")

def test_rebinds_the_tuple_alone():
    rc.SIGNAL_KINDS = (*rc.SIGNAL_KINDS, "bound_pg")

def test_changes_who_added_a_kind():
    rc._SIGNAL_KINDS["ce"] = "a-project"

def test_removes_what_a_kind_trains_on():
    del rc._TRAINS_ON["closed_set"]
'''


def test_a_test_that_leaves_the_kinds_changed_fails_at_its_tear_down_and_no_later_test_sees_it(tmp_path, kinds, capsys):
    """Each change outlasting its test fails that test, by the table entry or binding it changed, at its tear-down (its
    call passed), and is put back: the test after a leak registers the kind for another project. A registration inside
    the seam, and a change a test undoes itself, fail nothing. The summary names when each was seen."""
    before = sg.snapshot()
    code, outcomes = _run(tmp_path, LEAKS)
    assert code == pytest.ExitCode.TESTS_FAILED
    assert all(call == "passed" for call, _ in outcomes.values())
    failed = {name: text.splitlines()[1:-1] for name, (_, text) in outcomes.items() if text}
    tuple_was = f"was {BUILT_IN!r}"
    assert failed == {
        "test_registers_outside_the_seam": [
            f"  kilearn_run.recipe.SIGNAL_KINDS: {(*BUILT_IN, 'toy_pg')!r}, {tuple_was}",
            "  kilearn_run.recipe._SIGNAL_KINDS: 'toy_pg' added ('a-project')",
            "  kilearn_run.recipe._TRAINS_ON: 'toy_pg' added ('its rounds')"],
        "test_rebinds_the_tuple_alone": [
            f"  kilearn_run.recipe.SIGNAL_KINDS: {(*BUILT_IN, 'bound_pg')!r}, {tuple_was}"],
        "test_changes_who_added_a_kind": ["  kilearn_run.recipe._SIGNAL_KINDS: 'ce' is 'a-project', was 'kilearn-run'"],
        "test_removes_what_a_kind_trains_on": ["  kilearn_run.recipe._TRAINS_ON: 'closed_set' removed"]}
    assert all(text.startswith("kilearn-run's signal kinds were left changed by this test") and "put them back" in text
               for _, text in outcomes.values() if text)
    assert sg.changes(before, sg.snapshot()) == []
    out = capsys.readouterr().out
    summary = out[out.index("kilearn-run's signal kinds were left changed ="):]
    assert "against the run's start:\n  (as they were: each change was put back)" in summary
    assert summary.count("seen after ") == 4
    assert "::test_rebinds_the_tuple_alone: kilearn_run.recipe.SIGNAL_KINDS" in summary


def test_a_run_that_leaves_the_kinds_as_they_were_passes_without_the_summary(tmp_path, kinds, capsys):
    """Tests that read the kinds, or register one inside the seam, fail nothing, and the run has no guard summary."""
    source = ('def test_reads():\n    assert rc.signal_kinds()\n\n'
              'def test_in_the_seam():\n    with isolated_signal_kinds():\n'
              '        rc.register_signal_kind("seam_pg", by="a-project")\n')
    code, outcomes = _run(tmp_path, source)
    assert code == pytest.ExitCode.OK
    assert outcomes == {"test_reads": ("passed", None), "test_in_the_seam": ("passed", None)}
    assert "signal kinds were left changed" not in capsys.readouterr().out


IN_NO_TEST = '''
import pytest

rc.register_signal_kind("collected_pg", by="a-project")  # as a project's module registers its kinds when imported

@pytest.fixture
def leaves_a_kind_and_fails():
    yield
    rc.register_signal_kind("torn_pg", by="a-project")
    raise RuntimeError("a tear-down of its own that fails")

def test_first():
    pass

def test_whose_tear_down_fails_too(leaves_a_kind_and_fails):
    pass

def test_last():
    assert "collected_pg" in rc.signal_kinds() and "torn_pg" not in rc.signal_kinds()
'''


def test_a_registration_while_collecting_blames_no_test_and_fails_the_run(tmp_path, kinds, capsys):
    """A kind registered while the tests are collected fails no test, not even the first, is not put back, and fails
    the run. A tear-down that fails after registering keeps its own error, and its kind is put back all the same."""
    code, outcomes = _run(tmp_path, IN_NO_TEST)
    assert code == pytest.ExitCode.TESTS_FAILED
    assert outcomes["test_first"] == ("passed", None) and outcomes["test_last"] == ("passed", None)
    call, error = outcomes["test_whose_tear_down_fails_too"]
    assert call == "passed" and "RuntimeError: a tear-down of its own that fails" in error
    assert "signal kinds were left changed" not in error
    assert "collected_pg" in rc.signal_kinds() and "torn_pg" not in rc.signal_kinds()  # the seam (kinds) takes it out
    out = capsys.readouterr().out
    summary = out[out.index("kilearn-run's signal kinds were left changed ="):]
    assert "against the run's start:\n  kilearn_run.recipe.SIGNAL_KINDS: " in summary
    assert "  kilearn_run.recipe._SIGNAL_KINDS: 'collected_pg' added ('a-project')" in summary
    assert "::test_first, in no test: kilearn_run.recipe.SIGNAL_KINDS" in summary
    assert "::test_whose_tear_down_fails_too: " in summary and "'torn_pg' added" in summary


class RegistersAtTheEnd:
    @pytest.hookimpl(tryfirst=True)
    def pytest_sessionfinish(self, session):
        rc.register_signal_kind("late_pg", by="a-project")


def test_a_registration_no_tests_check_saw_still_fails_the_run(tmp_path, kinds, capsys):
    """A kind registered after the last test's check (here, by a plugin at the session's end) fails no test, and fails
    the run."""
    code, outcomes = _run(tmp_path, "def test_reads():\n    pass\n", RegistersAtTheEnd())
    assert outcomes == {"test_reads": ("passed", None)} and code == pytest.ExitCode.TESTS_FAILED
    out = capsys.readouterr().out
    assert "'late_pg' added" in out[out.index("kilearn-run's signal kinds were left changed ="):]


LASTS = '''
def test_registers_outside_the_seam():
    rc.register_signal_kind("toy_pg", by="a-project")

def test_after_the_leak():
    assert "toy_pg" in rc.signal_kinds()
'''


def test_negative_control_a_run_that_blocks_the_guard_by_name_fails_no_leak(tmp_path, kinds, capsys):
    """`-p no:kilearn-signal-kind-guard` registers none: a test that leaves a kind registered passes, as every test did
    before the guard, and the kind lasts into the tests after it and past the run."""
    code, outcomes = _run(tmp_path, LASTS, args=("-p", "no:" + sg.NAME))
    assert code == pytest.ExitCode.OK and all(outcome == ("passed", None) for outcome in outcomes.values())
    assert rc.signal_kinds()["toy_pg"] == "a-project" and rc.SIGNAL_KINDS[-1] == "toy_pg"
    assert "signal kinds were left changed" not in capsys.readouterr().out


def test_the_guard_compares_each_binding_the_seam_puts_back(monkeypatch, kinds):
    """The bindings the guard compares and puts back are the seam's: every module of kilearn-run that binds
    SIGNAL_KINDS. Here a module of kilearn-run stands for recipe's split registry, holding the package's tuple as a
    re-export does. A block inside the seam that registers a kind and rebinds that module's tuple leaves no change the
    guard sees; the same rebinding outside the seam is one, and the guard puts back the tuple it held. A module outside
    kilearn-run is not the seam's, nor the guard's. (test_recipe has the seam put back a module whose tuple differs
    from the package's at entry.)"""
    from kilearn_run.testing import isolated_signal_kinds

    split = types.ModuleType("kilearn_run.recipe._split_kinds")
    split.SIGNAL_KINDS = held = rc.SIGNAL_KINDS
    monkeypatch.setitem(sys.modules, split.__name__, split)
    outside = types.ModuleType("a_project.kinds")
    outside.SIGNAL_KINDS = rc.SIGNAL_KINDS
    monkeypatch.setitem(sys.modules, outside.__name__, outside)
    before = sg.snapshot()
    assert before[f"{split.__name__}.SIGNAL_KINDS"] is held and f"{outside.__name__}.SIGNAL_KINDS" not in before
    with isolated_signal_kinds():
        rc.register_signal_kind("seam_pg", by="a-project")
        split.SIGNAL_KINDS = (*held, "seam_pg")
    assert sg.changes(before, sg.snapshot()) == [] and split.SIGNAL_KINDS is held
    split.SIGNAL_KINDS = leaked = (*held, "leaked_pg")
    assert sg.changes(before, sg.snapshot()) == [f"{split.__name__}.SIGNAL_KINDS: {leaked!r}, was {held!r}"]
    sg.put_back(before)
    assert split.SIGNAL_KINDS is held and sg.changes(before, sg.snapshot()) == []


def test_a_run_of_kilearn_runs_suite_alone_is_guarded_by_the_suites_own_conftest():
    """A run of kilearn-run's test file takes the suite's directory as its root (its pyproject.toml) and never loads the
    root conftest: the suite's conftest registers the guard."""
    command = [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", "--trace-config"]
    out = subprocess.run([*command, "run/tests/test_hashing.py"], cwd=ROOT, capture_output=True, text=True).stdout
    assert f"PLUGIN registered: <module 'conftest' from '{ROOT / 'run' / 'tests' / 'conftest.py'}'>" in out
    assert f"from '{ROOT / 'conftest.py'}'" not in out
    assert "PLUGIN registered: <signal_kind_guard.SignalKindGuard object" in out


def test_the_guard_of_this_run_started_from_kilearn_runs_built_in_kinds(request):
    """This run's guard (the root conftest's) took its baseline before collection, with recipe imported: the built-in
    kinds, and the one binding of their tuple."""
    guard = request.config.pluginmanager.get_plugin(sg.NAME)
    assert type(guard).__name__ == "SignalKindGuard"
    assert guard.start["kilearn_run.recipe._SIGNAL_KINDS"] == dict.fromkeys(BUILT_IN, "kilearn-run")
    assert [k for k in guard.start if k.endswith(".SIGNAL_KINDS")] == ["kilearn_run.recipe.SIGNAL_KINDS"]
    assert guard.start["kilearn_run.recipe.SIGNAL_KINDS"] == BUILT_IN
