"""The mutation score counts behavioral detection, never a broken pytest harness."""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import types

import pytest

import kilearn

REPO = Path(__file__).resolve().parents[2]

def _tool(name):
    """A module of tools/ (not a package), loaded by path and registered, as the tools load each other."""
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, REPO / "tools" / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


mc = _tool("mutation_check")


@pytest.fixture
def toy(tmp_path):
    root = tmp_path / "toy"
    (root / "kilearn").mkdir(parents=True)
    (root / "kilearn" / "__init__.py").write_text("VALUE = 1\n", encoding="utf-8")
    (root / "tests").mkdir()
    (root / "pytest.ini").write_text("[pytest]\ntestpaths = tests\n", encoding="utf-8")
    test_source = "import kilearn\ndef test_value():\n    assert kilearn.VALUE == 1\n"
    (root / "tests" / "test_value.py").write_text(test_source, encoding="utf-8")
    return root


CHANGE = ("wrong value", "kilearn/__init__.py", "VALUE = 1", "VALUE = 2")


def _run(root, mutations=(CHANGE,), **kwargs):
    log_dir = root.parent / "evidence"
    code = mc.run(root, mutations, log_dir=log_dir, **kwargs)
    logs = next(log_dir.iterdir())
    return code, json.loads((logs / "summary.json").read_text(encoding="utf-8")), logs


def test_a_real_test_failure_catches_the_copied_mutant(toy, monkeypatch):
    # Even a competing import path must not supply the installed original. The real subprocess must import VALUE
    # from the copied toy package and then observe its mutation; the installed Kilearn has no such attribute.
    monkeypatch.setenv("PYTHONPATH", str(Path(kilearn.__file__).resolve().parents[1]))  # where the installed kilearn is
    code, summary, logs = _run(toy)
    assert code == 0
    assert summary["baseline"]["status"] == "passed"
    assert summary["mutations"][0]["status"] == "caught"
    assert summary["mutations"][0]["failures"] == 1
    evidence = (logs / "mutant-001.log").read_text(encoding="utf-8")
    assert "MUTATION_SOURCE " in evidence and "mutant-001/kilearn/__init__.py" in evidence.replace("\\", "/")
    assert "assert 2 == 1" in evidence
    assert (logs / "mutant-001.xml").is_file()
    assert (toy / "kilearn" / "__init__.py").read_text(encoding="utf-8") == "VALUE = 1\n"


def test_surviving_change_is_not_caught(toy):
    code, summary, _ = _run(toy, [("equivalent", CHANGE[1], CHANGE[2], "VALUE = 1 + 0")])
    assert code == 1
    assert summary["mutations"][0]["status"] == "survived"


def test_source_verification_failure_cannot_count_as_a_caught_test_failure(toy):
    source = """import kilearn, sys, types
def test_value():
    if kilearn.VALUE == 2:
        foreign = types.ModuleType('kilearn.foreign')
        foreign.__file__ = '/outside-copied-package.py'
        sys.modules['kilearn.foreign'] = foreign
    assert kilearn.VALUE == 1
"""
    (toy / "tests" / "test_value.py").write_text(source, encoding="utf-8")
    code, summary, logs = _run(toy)
    assert code == 2
    mutant = summary["mutations"][0]
    assert mutant["status"] == "invalid" and mutant["returncode"] == 6
    assert "source verification" in mutant["reason"]
    evidence = (logs / "mutant-001.log").read_text(encoding="utf-8")
    assert "1 failed" in evidence and "kilearn.foreign loaded outside" in evidence


def test_mutants_use_the_passing_baseline_when_live_source_changes(toy, monkeypatch):
    real_pytest = mc._pytest
    def change_original_after_baseline(work, logs, name, args, timeout):
        result = real_pytest(work, logs, name, args, timeout)
        if name == "baseline":
            assert result.status == "passed"
            (toy / "kilearn" / "__init__.py").write_text("VALUE = 999\n", encoding="utf-8")
        return result
    monkeypatch.setattr(mc, "_pytest", change_original_after_baseline)
    code, summary, logs = _run(toy)
    assert code == 0 and summary["mutations"][0]["status"] == "caught"
    assert "assert 2 == 1" in (logs / "mutant-001.log").read_text(encoding="utf-8")
    assert (toy / "kilearn" / "__init__.py").read_text(encoding="utf-8") == "VALUE = 999\n"


def test_failing_baseline_prevents_all_mutations(toy):
    (toy / "tests" / "test_value.py").write_text("def test_bad():\n    assert False\n", encoding="utf-8")
    code, summary, logs = _run(toy)
    assert code == 2
    assert summary["baseline"]["status"] == "failed"
    assert summary["mutations"] == []
    assert not list(logs.glob("mutant-*"))


def test_stale_ambiguous_and_noop_mutations_are_invalid(toy):
    mutations = [("missing", CHANGE[1], "VALUE = 99", "VALUE = 2"),
                 ("noop", CHANGE[1], CHANGE[2], CHANGE[2]),
                 ("ambiguous", CHANGE[1], " ", "  "),
                 ("removed file", "kilearn/removed.py", "old", "new")]
    code, summary, logs = _run(toy, mutations)
    assert code == 2
    assert [m["status"] for m in summary["mutations"]] == ["stale"] * 4
    assert not list(logs.glob("mutant-*"))


def test_no_test_of_a_suite_the_runner_copies_holds_the_registry_against_the_source():
    """Inside a mutant copy the mutated file no longer matches its own registry entry. A test in kilearn/tests or
    run/tests (the suites the runners copy) that compared the registry with the source would fail for every mutant
    and, with -x, take the credit for mutations whose own test runs later: one did once, and took the credit
    for a third of the verdicts. That comparison lives in tools/tests, which the root suite runs and the
    mutation runners never copy."""
    registry = "MUTA" "TIONS"  # in two pieces, so this file passes its own check
    files = [p for suite in ("kilearn", "run") for p in sorted((REPO / suite / "tests").glob("*.py"))]
    assert len(files) > 40  # the suites were found
    for path in files:
        assert registry not in path.read_text(encoding="utf-8"), f"{path.name} names the registry"


@pytest.mark.parametrize(("args", "reason"), [
    (("--not-a-real-pytest-option",), "usage error"),
    (("-k", "does_not_exist"), "no tests collected"),
])
def test_usage_and_no_tests_invalidate_baseline(toy, args, reason):
    code, summary, logs = _run(toy, pytest_args=args)
    assert code == 2
    assert reason in summary["baseline"]["reason"]
    assert not summary["mutations"]
    assert (logs / "baseline.log").stat().st_size > 0


def test_collection_failure_is_not_detection(toy):
    code, summary, _ = _run(toy, [("syntax error", CHANGE[1], CHANGE[2], "VALUE = (")])
    assert code == 2
    mutant = summary["mutations"][0]
    assert mutant["status"] == "invalid"
    # The bootstrap imports kilearn before pytest starts, so invalid package syntax is a process failure without
    # JUnit. A collection-only syntax error below separately exercises pytest's exit 2.
    assert "JUnit" in mutant["reason"]


def test_pytest_collection_error_is_invalid(toy):
    source = "import kilearn\nif kilearn.VALUE == 2:\n    raise RuntimeError('collection broke')\n"
    path = toy / "tests" / "test_value.py"
    path.write_text(source + path.read_text(encoding="utf-8"), encoding="utf-8")
    code, summary, logs = _run(toy)
    assert code == 2
    assert summary["mutations"][0]["returncode"] == 2
    assert "collection error" in summary["mutations"][0]["reason"]
    assert "collection broke" in (logs / "mutant-001.log").read_text(encoding="utf-8")


@pytest.mark.parametrize("phase", ["setup", "teardown"])
def test_exit_one_with_junit_errors_is_invalid_even_with_a_test_failure(toy, phase):
    error = "    if kilearn.VALUE == 2:\n        raise RuntimeError('fixture broke')\n"
    fixture = "import kilearn, pytest\n@pytest.fixture(autouse=True)\ndef broken():\n"
    fixture += error + "    yield\n" if phase == "setup" else "    yield\n" + error
    (toy / "tests" / "conftest.py").write_text(fixture, encoding="utf-8")
    code, summary, logs = _run(toy)
    mutant = summary["mutations"][0]
    assert code == 2 and mutant["status"] == "invalid"
    assert mutant["returncode"] == 1 and mutant["errors"] == 1
    assert mutant["failures"] == (phase == "teardown")
    assert phase in mutant["reason"] and "fixture broke" in mutant["reason"]
    assert (logs / "mutant-001.xml").is_file()


@pytest.mark.parametrize(("hook", "returncode", "reason"), [
    ("raise RuntimeError('internal broke')", 3, "internal error"),
    ("__import__('os')._exit(7)", 7, "process exited with status 7"),
])
def test_internal_and_abrupt_process_errors_are_not_caught(toy, hook, returncode, reason):
    source = f"import kilearn\ndef pytest_sessionstart(session):\n    if kilearn.VALUE == 2:\n        {hook}\n"
    (toy / "tests" / "conftest.py").write_text(source, encoding="utf-8")
    code, summary, _ = _run(toy)
    assert code == 2
    mutant = summary["mutations"][0]
    assert mutant["status"] == "invalid" and mutant["returncode"] == returncode
    assert reason in mutant["reason"]


def test_all_skipped_baseline_is_not_a_passing_control(toy):
    path = toy / "tests" / "test_value.py"
    path.write_text("import pytest\n@pytest.mark.skip\n" + path.read_text(encoding="utf-8").replace("import kilearn\n", ""),
                    encoding="utf-8")
    code, summary, _ = _run(toy)
    assert code == 2
    assert "no tests executed" in summary["baseline"]["reason"]


def test_timeout_retains_partial_diagnostics(toy, tmp_path, monkeypatch):
    def timed_out(*args, **kwargs):
        raise subprocess.TimeoutExpired(args[0], 1, output=b"partial diagnostic\n")
    monkeypatch.setattr(mc.subprocess, "run", timed_out)
    result = mc._pytest(toy, tmp_path, "timeout", (), 1)
    assert result.status == "invalid" and "timed out" in result.reason
    assert "partial diagnostic" in (tmp_path / "timeout.log").read_text(encoding="utf-8")


def test_main_accepts_explicit_root_and_forwards_pytest_options(toy, monkeypatch):
    calls = []
    monkeypatch.setattr(mc, "run", lambda root, **kwargs: calls.append((root, kwargs)) or 2)
    assert mc.main(["--root", str(toy), "--", "--invalid-pytest-option"]) == 2
    assert mc.main(["--root", str(toy), "--timeout", "900"]) == 2
    assert calls == [(toy, {"pytest_args": ("--invalid-pytest-option",), "log_dir": None, "timeout": None}),
                     (toy, {"pytest_args": (), "log_dir": None, "timeout": 900.0})]


def _clocked(monkeypatch, baseline_seconds):
    """`_pytest` that records each process's limit, and a clock on which the baseline takes `baseline_seconds`."""
    limits, now, real_pytest = {}, [0.0], mc._pytest

    def recorded(work, logs, name, args, timeout):
        limits[name] = timeout
        result = real_pytest(work, logs, name, args, timeout)
        now[0] += baseline_seconds if name == "baseline" else 1.0
        return result
    monkeypatch.setattr(mc, "_pytest", recorded)
    monkeypatch.setattr(mc, "time", types.SimpleNamespace(monotonic=lambda: now[0]))  # the runner's clock alone
    return limits


@pytest.mark.parametrize(("baseline_seconds", "mutant_limit"), [(1500.0, 4500.0), (20.0, 300.0)])
def test_with_no_timeout_the_baseline_may_take_the_whole_suite_and_a_mutant_a_multiple_of_its_time(
        toy, monkeypatch, baseline_seconds, mutant_limit):
    """The baseline is the whole suite: a fixed 300 s was less than kilearn's suite takes, so `make mutation` ended
    "BASELINE invalid" before its first mutant. With no --timeout the baseline is held only to BASELINE_LIMIT, and each
    mutant to RELATIVE times what the baseline took (a survivor runs the whole suite too), at least FLOOR."""
    limits = _clocked(monkeypatch, baseline_seconds)
    code, summary, _ = _run(toy)
    assert code == 0 and summary["mutations"][0]["status"] == "caught"
    assert limits == {"baseline": mc.BASELINE_LIMIT, "mutant-001": mutant_limit}
    assert (summary["baseline_seconds"], summary["mutant_timeout"]) == (baseline_seconds, mutant_limit)
    assert mc.BASELINE_LIMIT >= 3600 and mutant_limit == max(mc.FLOOR, mc.RELATIVE * baseline_seconds)


def test_a_timeout_given_bounds_the_baseline_and_every_mutant(toy, monkeypatch):
    limits = _clocked(monkeypatch, 1500.0)
    code, summary, _ = _run(toy, timeout=60)
    assert code == 0 and limits == {"baseline": 60, "mutant-001": 60} and summary["mutant_timeout"] == 60


@pytest.mark.parametrize("kind", ["missing", "installed_package", "tests_only"])
def test_invalid_source_is_rejected_before_copying(tmp_path, monkeypatch, kind):
    root = tmp_path / kind
    if kind == "installed_package":
        (root / "kilearn").mkdir(parents=True)
        (root / "kilearn" / "__init__.py").touch()
    elif kind == "tests_only":
        (root / "tests").mkdir(parents=True)
    def never_copy(*args, **kwargs):
        pytest.fail("invalid source must not be copied")
    monkeypatch.setattr(mc.shutil, "copytree", never_copy)
    code, summary, logs = _run(root)
    assert code == 2 and summary["baseline"]["status"] == "invalid"
    assert summary["mutations"] == []
    assert "source project" in (logs / "baseline.log").read_text(encoding="utf-8")
    monkeypatch.setattr(mc, "ROOT", root)
    with pytest.raises(SystemExit) as exc:
        mc.main([])
    assert exc.value.code == 2
