"""The records guard (tools/records_guard.py): a test that writes into kilearn's own support records fails at its
tear-down, and so does the run; what the folder held before the run fails nothing. Toy suites run in this process
with the guard over a folder of their own, as tools/tests/test_t0_halves.py runs its toy collections."""

import importlib.util
import itertools
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("records_guard", ROOT / "tools" / "records_guard.py")
rg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rg)

LONG_AGO = (1_000_000_000, 1_000_000_000)  # seconds: a time no write during the test can leave, at any resolution
RUNS = itertools.count()  # each toy suite's module a name of its own: importlib mode keeps a module by its name


class Registers:
    """As each conftest does: the guard over `folder`, asked for twice, registered once."""

    def __init__(self, folder):
        self.folder = folder

    def pytest_configure(self, config):
        rg.register(config, self.folder)
        rg.register(config, self.folder)
        self.guards = [p for p in config.pluginmanager.get_plugins() if isinstance(p, rg.RecordsGuard)]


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
def records(tmp_path):
    """A records folder as a checkout holds it, its times long ago."""
    folder = tmp_path / "support"
    folder.mkdir()
    for name in ("A.fp32.json", "A.bf16.json"):
        (folder / name).write_text(f'{{"precision": "{name}"}}\n', encoding="utf-8")
        os.utime(folder / name, LONG_AGO)
    os.utime(folder, LONG_AGO)
    return folder


def _run(tmp_path, folder, source, *plugins, args=()):
    tests = tmp_path / "toy"
    tests.mkdir(parents=True)
    head = f"from pathlib import Path\nFOLDER = Path({str(folder)!r})\n\n"
    (tests / f"test_toy_{next(RUNS)}.py").write_text(head + source, encoding="utf-8")
    registers, reports = Registers(folder), Reports()
    code = pytest.main(["-q", "-p", "no:cacheprovider", "-p", "no:faulthandler", "--import-mode=importlib", *args,
                        "--rootdir", str(tests), str(tests)], plugins=[registers, reports, *plugins])
    assert len(registers.guards) == (0 if "no:" + rg.NAME in args else 1)
    return code, reports.outcomes


WRITERS = '''
def test_reads():
    assert (FOLDER / "A.fp32.json").read_text(encoding="utf-8")

def test_makes_and_removes():  # first to move the folder's time from long ago: a coarse clock cannot hide it
    (FOLDER / "scratch.json").write_text("{}", encoding="utf-8")
    (FOLDER / "scratch.json").unlink()

def test_adds():
    (FOLDER / "B.fp32.json").write_text("{}", encoding="utf-8")

def test_after_the_add():
    pass

def test_changes():
    (FOLDER / "A.fp32.json").write_text('{"evidence": "another"}', encoding="utf-8")

def test_writes_the_same_bytes():
    path = FOLDER / "A.bf16.json"
    path.write_bytes(path.read_bytes())

def test_removes():
    (FOLDER / "B.fp32.json").unlink()
'''


def test_a_test_that_writes_into_the_records_fails_at_its_tear_down_and_so_does_the_run(tmp_path, records, capsys):
    """Each write fails the test that made it, by the entries it touched, at its tear-down (its call passed); the test
    after it passes, so a change fails one test. A file written again with its own bytes is a write, and so is a file
    made and removed within a test (the folder's time moved). The summary names what differs from the start."""
    code, outcomes = _run(tmp_path, records, WRITERS)
    assert code == pytest.ExitCode.TESTS_FAILED
    assert all(call == "passed" for call, _ in outcomes.values())
    failed = {name: text.splitlines()[1:-1] for name, (_, text) in outcomes.items() if text}
    assert failed == {"test_adds": ["  B.fp32.json: added"], "test_changes": ["  A.fp32.json: changed"],
                      "test_writes_the_same_bytes": ["  A.bf16.json: written again, with the same bytes"],
                      "test_removes": ["  B.fp32.json: removed"],
                      "test_makes_and_removes": ["  .: an entry was made in it and removed again"]}
    assert all(f"kilearn's own records ({records}) changed" in outcomes[name][1] for name in failed)
    out = capsys.readouterr().out
    summary = out[out.index("kilearn's own records were written"):]
    assert "A.fp32.json: changed" in summary and "A.bf16.json: written again" in summary and "B.fp32.json" not in \
        summary.split("seen after")[0]  # added, then removed: not a difference from the start
    assert summary.count("seen after ") == 5 and "::test_adds: B.fp32.json: added" in summary


def test_what_the_folder_held_before_the_run_fails_nothing(tmp_path, records, capsys):
    """A developer's own edits to the records before the run, committed or not, and a folder the run starts without:
    no test that only reads fails, and the run passes without the guard's summary."""
    (records / "A.fp32.json").write_text('{"edited": "by hand"}\n', encoding="utf-8")
    (records / "A.bf16.json").unlink()
    (records / "C.fp32.json").write_text("{}\n", encoding="utf-8")
    code, outcomes = _run(tmp_path, records, 'def test_reads():\n    assert sorted(p.name for p in FOLDER.iterdir())\n')
    assert code == pytest.ExitCode.OK and outcomes == {"test_reads": ("passed", None)}
    absent = tmp_path / "absent"
    code, outcomes = _run(tmp_path / "second", absent, 'def test_reads():\n    assert not FOLDER.exists()\n')
    assert code == pytest.ExitCode.OK and outcomes == {"test_reads": ("passed", None)}
    assert "kilearn's own records" not in capsys.readouterr().out


WRITES_IN_NO_TEST = '''
import pytest

(FOLDER / "collected.json").write_text("{}", encoding="utf-8")

@pytest.fixture
def leaves_a_record_and_fails():
    yield
    (FOLDER / "D.fp32.json").write_text("{}", encoding="utf-8")
    raise RuntimeError("a tear-down of its own that fails")

def test_first():
    pass

def test_whose_tear_down_fails_too(leaves_a_record_and_fails):
    pass
'''


def test_a_write_while_collecting_blames_no_test_and_a_failing_tear_down_keeps_its_own_error(tmp_path, records, capsys):
    """A record written while the tests are collected fails no test, not even the first, and fails the run. A tear-down
    that fails after writing keeps its own error, and its write is in the summary."""
    code, outcomes = _run(tmp_path, records, WRITES_IN_NO_TEST)
    assert code == pytest.ExitCode.TESTS_FAILED and outcomes["test_first"] == ("passed", None)
    call, error = outcomes["test_whose_tear_down_fails_too"]
    assert call == "passed" and "RuntimeError: a tear-down of its own that fails" in error
    assert "kilearn's own records" not in error
    out = capsys.readouterr().out
    summary = out[out.index("kilearn's own records were written"):]
    assert "::test_first, in no test: collected.json: added" in summary
    assert "seen after " in summary and "::test_whose_tear_down_fails_too: D.fp32.json: added" in summary


class WritesAtTheEnd:
    def __init__(self, folder):
        self.folder = folder

    @pytest.hookimpl(tryfirst=True)
    def pytest_sessionfinish(self, session):
        (self.folder / "late.json").write_text("{}", encoding="utf-8")


def test_a_change_no_tests_check_saw_still_fails_the_run(tmp_path, records, capsys):
    """A write after the last test's check (here, a plugin's at the session's end) fails no test, and fails the run."""
    code, outcomes = _run(tmp_path, records, "def test_reads():\n    pass\n", WritesAtTheEnd(records))
    assert outcomes == {"test_reads": ("passed", None)} and code == pytest.ExitCode.TESTS_FAILED
    out = capsys.readouterr().out
    assert "late.json: added" in out[out.index("kilearn's own records were written"):]


def test_negative_control_a_run_that_blocks_the_guard_by_name_fails_no_writer(tmp_path, records, capsys):
    """`-p no:kilearn-records-guard` registers none, and a test that writes into the records passes, as every test
    did before the guard."""
    code, outcomes = _run(tmp_path, records, WRITERS, args=("-p", "no:" + rg.NAME))
    assert code == pytest.ExitCode.OK and all(outcome == ("passed", None) for outcome in outcomes.values())
    assert (records / "A.fp32.json").read_text(encoding="utf-8") == '{"evidence": "another"}'
    assert "kilearn's own records" not in capsys.readouterr().out


@pytest.mark.parametrize("suite, light", [("kilearn", "test_testing_seams.py"), ("run", "test_hashing.py")])
def test_a_run_of_one_suite_alone_is_guarded_by_the_suites_own_conftest(suite, light):
    """A run of one suite's file takes the suite's directory as its root (its pyproject.toml) and never loads the root
    conftest: the suite's conftest registers the guard."""
    command = [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", "--trace-config"]
    out = subprocess.run([*command, f"{suite}/tests/{light}"], cwd=ROOT, capture_output=True, text=True).stdout
    assert f"PLUGIN registered: <module 'conftest' from '{ROOT / suite / 'tests' / 'conftest.py'}'>" in out
    assert f"from '{ROOT / 'conftest.py'}'" not in out
    assert "PLUGIN registered: <records_guard.RecordsGuard object" in out


def test_the_guard_of_this_run_is_over_the_folder_onboard_reads_kilearns_own_records_from(request):
    """This run's guard is over `onboard.RECORDS`, as the run started with it: every committed record in it."""
    from kilearn import onboard

    guard = request.config.pluginmanager.get_plugin(rg.NAME)
    assert type(guard).__name__ == "RecordsGuard" and guard.folder == onboard.RECORDS
    held = {name for name, (kind, _, _) in guard.start.items() if kind == "file"}
    committed = {p.relative_to(onboard.RECORDS).as_posix() for p in onboard.RECORDS.rglob("*") if p.is_file()}
    assert held and held == committed
