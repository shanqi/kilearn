"""Which pull requests run the built wheels (tools/what_ships.py, .github/workflows/t0.yml): a change to what the
packages ship turns `packages` on, an edit to a shipped file's body does not."""

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("what_ships", ROOT / "tools" / "what_ships.py")
ws = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ws)


@pytest.mark.parametrize("line", [
    "M\tkilearn/kilearn/records.py",                  # an edit to a module's body
    "M\tcloud/kilearn_cloud/contracts.py",
    "M\trun/kilearn_run/options.py",
    "M\tkilearn/kilearn/schemas/records.schema.json",  # and to a data file already shipped
    "A\tkilearn/tests/test_new.py",                 # tests, docs and tools are not in a wheel
    "D\tdocs/old.md",
    "R100\ttools/a.py\ttools/b.py",
    "M\tREADME.md",
])
def test_negative_control_a_change_that_ships_nothing_new_runs_no_wheels(line):
    assert ws.reasons([line]) == []


@pytest.mark.parametrize("line", [
    "A\tkilearn/kilearn/new_module.py",                # a file added, deleted, renamed, copied or retyped in a package
    "D\tcloud/kilearn_cloud/providers.py",
    "R087\trun/kilearn_run/a.py\trun/kilearn_run/b.py",
    "R100\tkilearn/kilearn/fixtures/x.json\tkilearn/tests/fixtures/x.json",  # a file leaving a package
    "C100\tkilearn/kilearn/a.py\tkilearn/kilearn/b.py",
    "T\tkilearn/kilearn/link.py",
    "A\tkilearn/kilearn/schemas/examples/new.jsonl",   # package data
    "M\tkilearn/pyproject.toml",                    # packaging, wherever it is
    "M\tcloud/pyproject.toml",
    "M\trun/pyproject.toml",
    "M\tkilearn/MANIFEST.in",
    "M\tLICENSE",
    "A\trun/LICENSE",
    "M\ttools/verify_installation.py",
    "M\ttools/t0_halves.py",                    # how the wheels' suites are split into parts
    "M\ttools/t0_parts.json",                   # and the plan it splits them by
    "M\tMakefile",                              # `make wheels` builds them
    "M\t.github/workflows/t0.yml",
])
def test_a_change_to_what_ships_runs_the_wheels(line):
    assert len(ws.reasons([line])) >= 1


def test_one_line_that_ships_is_enough_and_blank_lines_are_nothing():
    lines = ["M\tkilearn/kilearn/records.py\n", "\n", "A\tkilearn/kilearn/new.py\n", "M\tdocs/BUILD.md\n"]
    assert ws.reasons(lines) == ["A kilearn/kilearn/new.py: the files a wheel holds"]


def test_a_line_that_is_not_name_status_is_refused():
    with pytest.raises(ValueError, match="--name-status"):
        ws.reasons(["kilearn/kilearn/records.py"])


def _git(repo, *args):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args], cwd=repo,
                          check=True, capture_output=True, text=True).stdout


@pytest.fixture
def repo(tmp_path):
    _git(tmp_path, "init", "-q")
    (tmp_path / "kilearn" / "kilearn").mkdir(parents=True)
    (tmp_path / "kilearn" / "kilearn" / "records.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "kilearn" / "pyproject.toml").write_text("[project]\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "base")
    return tmp_path


def _decide(repo):
    """What the workflow's first job does: the diff against the base, through the command line."""
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "change")
    diff = _git(repo, "diff", "--name-status", "--find-renames", "HEAD^1", "HEAD")
    done = subprocess.run([sys.executable, str(ROOT / "tools" / "what_ships.py")], input=diff, text=True,
                          capture_output=True, check=True)
    return done.stdout


def test_the_command_says_false_for_an_edit_to_a_module_body(repo):
    (repo / "kilearn" / "kilearn" / "records.py").write_text("x = 2\n", encoding="utf-8")
    assert _decide(repo) == "ships=false\ntests=\n"


@pytest.mark.parametrize("change", ["add", "delete", "rename", "pyproject"])
def test_the_command_says_true_when_what_ships_changes(repo, change):
    if change == "add":
        (repo / "kilearn" / "kilearn" / "new.py").write_text("y = 1\n", encoding="utf-8")
    elif change == "delete":
        (repo / "kilearn" / "kilearn" / "records.py").unlink()
    elif change == "rename":
        (repo / "kilearn" / "kilearn" / "records.py").rename(repo / "kilearn" / "kilearn" / "records2.py")
    else:
        (repo / "kilearn" / "pyproject.toml").write_text("[project]\nname = 'kilearn'\n", encoding="utf-8")
    assert _decide(repo) == "ships=true\ntests=\n"


def test_the_command_lists_the_test_files_a_change_adds_or_changes(repo):
    (repo / "kilearn" / "tests").mkdir()
    (repo / "kilearn" / "tests" / "test_new.py").write_text("def test_x(): pass\n", encoding="utf-8")
    (repo / "kilearn" / "kilearn" / "records.py").write_text("x = 2\n", encoding="utf-8")
    assert _decide(repo) == "ships=false\ntests=kilearn/tests/test_new.py\n"


# --- option F: the test files a pull request changes run against the built wheels (2026-12-05) -------------------

@pytest.mark.parametrize("lines, expected", [
    (["A\tkilearn/tests/test_new.py"], ["kilearn/tests/test_new.py"]),
    (["M\tcloud/tests/test_contracts.py", "M\trun/tests/sub/test_deep.py"],
     ["cloud/tests/test_contracts.py", "run/tests/sub/test_deep.py"]),
    (["R095\tkilearn/tests/test_old.py\tkilearn/tests/test_renamed.py"], ["kilearn/tests/test_renamed.py"]),
    (["C100\tkilearn/tests/test_a.py\tkilearn/tests/test_b.py"], ["kilearn/tests/test_b.py"]),
    (["M\tkilearn/tests/test_a.py", "M\tkilearn/tests/test_a.py"], ["kilearn/tests/test_a.py"]),  # each once
])
def test_the_test_files_a_change_adds_or_changes_are_listed(lines, expected):
    assert ws.tests(lines) == expected


@pytest.mark.parametrize("line", [
    "D\tkilearn/tests/test_gone.py",              # nothing left to run
    "M\tkilearn/tests/helpers.py",                # not a test file
    "M\tkilearn/tests/fixtures/data/test_x.json",  # not Python
    "M\ttools/tests/test_what_ships.py",       # tools' tests run from the checkout, never against the wheels
    "M\tkilearn/kilearn/test_like_module.py",        # a package module, not a suite's test
])
def test_negative_control_what_is_not_a_test_file_to_run_is_not_listed(line):
    assert ws.tests([line]) == []


@pytest.mark.parametrize("line, why", [
    ("M\tkilearn/tests/conftest.py", "a conftest, every test it governs"),
    ("M\tconftest.py", "a conftest, every test it governs"),
    ("M\ttools/records_guard.py", "the records guard, every test it governs"),
    ("A\ttools/signal_kind_guard.py", "the signal-kind guard, every test it governs"),
    ("M\tkilearn/tests/test_w2_pilot.py", "a test file spread over the parts by case"),
])
def test_a_conftest_or_a_file_split_by_case_runs_the_whole_wheels_job(line, why):
    """None fits one job's twenty minutes: a conftest governs every test below it, and so does each guard the
    conftests load; a BY_CASE file is nearly a part by itself (tools/t0_halves.py)."""
    assert ws.reasons([line]) == [f"{line.split(chr(9))[0][0]} {line.split(chr(9))[-1]}: {why}"]


def test_the_by_case_files_are_read_from_t0_halves():
    halves = (ROOT / "tools" / "t0_halves.py").read_text(encoding="utf-8")
    assert ws.BY_CASE and all(f'"{name}"' in halves for name in ws.BY_CASE)
    assert ws.reasons(["M\tkilearn/tests/test_loop.py"]) == []  # negative control: an ordinary test file


def _verify():
    spec = importlib.util.spec_from_file_location("verify_installation", ROOT / "tools" / "verify_installation.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_verify_installation_groups_the_chosen_files_by_suite():
    v = _verify()
    cloud = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "cloud" / "tests").glob("test_*.py"))[0]
    assert v.suite_files(["kilearn/tests/test_records.py", cloud, "kilearn/tests/test_loop.py"]) == {
        "kilearn": ["kilearn/tests/test_records.py", "kilearn/tests/test_loop.py"], "cloud": [cloud]}
    assert v.suite_files([]) == {}


def test_with_the_wheels_required_the_checkouts_package_sources_are_forbidden(tmp_path):
    """Against the built wheels a test must read a package's files where the wheel installed them: the checkout's
    package sources are forbidden roots, beside any given. Each named source is a package of this checkout, so a move
    of one cannot leave the guard pointing at nothing."""
    v = _verify()
    sources = {(ROOT / s).resolve() for s in ("kilearn/kilearn", "cloud/kilearn_cloud", "run/kilearn_run")}
    assert all((s / "__init__.py").is_file() for s in sources)
    assert set(v.forbidden_roots([], require_wheels=True)) == sources
    assert set(v.forbidden_roots([tmp_path], require_wheels=True)) == sources | {tmp_path.resolve()}
    # negative control: an editable install imports from those sources, so without the wheels they stay open
    assert v.forbidden_roots([], require_wheels=False) == ()
    assert v.forbidden_roots([tmp_path], require_wheels=False) == (tmp_path.resolve(),)


@pytest.mark.parametrize("name", ["tools/tests/test_what_ships.py", "kilearn/tests/conftest.py", "kilearn/kilearn/records.py",
                                  "kilearn/tests/test_no_such_file.py", "/abs/kilearn/tests/test_x.py",
                                  "kilearn/tests/../tests/test_records.py"])
def test_negative_control_verify_installation_refuses_what_is_not_a_suite_test_file(name):
    with pytest.raises(ValueError):
        _verify().suite_files([name])


def test_verify_installation_runs_just_the_chosen_file_and_refuses_part_with_file(tmp_path):
    script = str(ROOT / "tools" / "verify_installation.py")
    both = subprocess.run([sys.executable, script, "--part", "1/5", "--file", "kilearn/tests/test_records.py"],
                          capture_output=True, text=True, cwd=tmp_path)
    assert both.returncode == 2 and "give one" in both.stderr
    done = subprocess.run([sys.executable, script, "--file", "kilearn/tests/test_records_lifecycle.py"],
                          capture_output=True, text=True, cwd=tmp_path)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    assert "cloud: none of the chosen test files" in done.stdout and "run: none of the chosen" in done.stdout
    assert "kilearn: installed-package isolation verified" in done.stdout


def test_the_workflow_asks_this_tool_and_gives_each_push_to_main_its_own_run():
    """t0.yml is wired as decided: `packages` needs the first job and builds on its answer, which is true for every
    event but a pull request; its parts always start (they are required checks, and a matrix job skipped whole reports
    none of them by name), so every step but the one that passes at once waits on the answer; a push to main is
    grouped by its commit, so a later merge never replaces its run."""
    import yaml

    workflow = (ROOT / ".github" / "workflows" / "t0.yml").read_text(encoding="utf-8")
    assert "python3 tools/what_ships.py" in workflow
    packages = yaml.safe_load(workflow)["jobs"]["packages"]
    assert packages["needs"] == "ships" and "if" not in packages
    first, *building = packages["steps"]
    assert first["if"] == "needs.ships.outputs.ships != 'true'" and set(first) == {"name", "if", "run"}
    assert building and all(step.get("if") == "needs.ships.outputs.ships == 'true'" for step in building)
    assert "github.event_name != 'pull_request'" not in workflow.split("packages:")[1].split("steps:")[0]
    assert "group: t0-${{ github.event_name == 'push' && github.sha || github.ref }}" in workflow
    tests = workflow.split("\n  tests:\n")[1]  # option F: the changed test files, against the wheels
    assert "    needs: ships\n" in tests
    assert ("if: github.event_name == 'pull_request' && needs.ships.outputs.ships != 'true' "
            "&& needs.ships.outputs.tests != ''") in tests
    assert "TESTS: ${{ needs.ships.outputs.tests }}" in tests and "verify_installation.py --require-wheels" in tests
    assert "tests: ${{ steps.decide.outputs.tests }}" in workflow


# --- the first job fails, not passes, when it cannot decide ----------------------------------------------------------

# How GitHub runs a step's script on Linux: a step that names no shell runs under `bash -e`, one that names `bash`
# under `bash --noprofile --norc -eo pipefail` (GitHub's workflow syntax, `jobs.<job_id>.steps[*].shell`).
SHELLS = {None: ["bash", "-e"], "bash": ["bash", "--noprofile", "--norc", "-eo", "pipefail"]}


def _decide_step():
    import yaml

    workflow = yaml.safe_load((ROOT / ".github" / "workflows" / "t0.yml").read_text(encoding="utf-8"))
    (step,) = [s for s in workflow["jobs"]["ships"]["steps"] if s.get("id") == "decide"]
    return step


def _run_decide(repo, tool_source):
    """The ships job's decide step, run as GitHub runs it, for a pull request in `repo` with `tool_source` as
    tools/what_ships.py: its exit code and what it wrote for the later jobs."""
    step = _decide_step()
    (repo / "tools").mkdir(exist_ok=True)
    (repo / "tools" / "what_ships.py").write_text(tool_source, encoding="utf-8")
    shutil.copy(ROOT / "tools" / "t0_halves.py", repo / "tools" / "t0_halves.py")
    (repo / "step.sh").write_text(step["run"], encoding="utf-8")
    output = repo / "github_output"
    output.write_text("", encoding="utf-8")
    done = subprocess.run([*SHELLS[step.get("shell")], str(repo / "step.sh")], cwd=repo, capture_output=True,
                          text=True, env={**os.environ, "EVENT": "pull_request", "GITHUB_OUTPUT": str(output)})
    return done.returncode, output.read_text(encoding="utf-8")


def test_the_decide_step_answers_a_pull_request(repo):
    """Control: the step as written, with this tool, on a pull request that adds a module."""
    (repo / "kilearn" / "kilearn" / "new.py").write_text("y = 1\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "change")
    code, written = _run_decide(repo, (ROOT / "tools" / "what_ships.py").read_text(encoding="utf-8"))
    assert code == 0 and "ships=true\n" in written


@pytest.mark.parametrize("broken", ["the tool", "the diff"])
def test_the_decide_step_fails_when_it_cannot_decide(repo, broken):
    """A crash of what_ships.py, or a `git diff` that fails, fails the step: otherwise `ships` is left empty, so
    `packages` and `tests` are skipped and nothing is red (the step pipes both into `tee`)."""
    tool = (ROOT / "tools" / "what_ships.py").read_text(encoding="utf-8")
    if broken == "the tool":
        tool = "raise RuntimeError('what_ships.py broke')\n"
        (repo / "kilearn" / "kilearn" / "new.py").write_text("y = 1\n", encoding="utf-8")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-q", "-m", "change")
    # "the diff": the base commit alone, so HEAD^1 does not exist and `git diff` fails
    code, written = _run_decide(repo, tool)
    assert code != 0, written
    assert "ships=" not in written
