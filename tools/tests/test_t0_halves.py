"""The split of a collection into parts by test file, and by test case for the files in BY_CASE: every test in
exactly one part, wherever the checkout is."""

import importlib.util
import json
import sys
import zlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("t0_halves", ROOT / "tools" / "t0_halves.py")
th = importlib.util.module_from_spec(spec)
spec.loader.exec_module(th)


@pytest.fixture(autouse=True)
def _no_times_of_the_toys(monkeypatch):
    """The toy collections here run the part plugin in this process: in a CI part, T0_TIMES names that part's folder,
    which must hold the part's own records only. A test that wants records sets it to a folder of its own."""
    monkeypatch.delenv(th.TIMES, raising=False)


@pytest.fixture(autouse=True)
def _no_modules_of_another_tests_folder():
    """A toy's files are in a `tests` folder, and with --import-mode=importlib their modules are named by it:
    `tests.conftest`, `tests.test_f0`. pytest takes a module it finds under that name in sys.modules instead of
    importing the file, so an earlier run in this process of another suite's `tests` folder alone (kilearn's
    test_onboard collects its own file) would hand a toy that suite's conftest, without the toy's fixtures. Each test
    here starts with no such module and leaves none of its toys' behind."""
    ours = lambda name: name == "tests" or name.startswith("tests.")
    kept = {name: sys.modules.pop(name) for name in [n for n in sys.modules if ours(n)]}
    yield
    for name in [n for n in sys.modules if ours(n)]:
        del sys.modules[name]
    sys.modules.update(kept)


class Seen:
    def pytest_collection_finish(self, session):  # after every plugin has deselected what it deselects
        self.ids = [item.nodeid for item in session.items]


def _collect(directory, *plugins):
    seen = Seen()
    code = pytest.main(["--collect-only", "-q", "-p", "no:cacheprovider", "-p", "no:faulthandler", "--import-mode=importlib",
                        "--rootdir", str(directory), str(directory / "tests")], plugins=[*plugins, seen])
    return code, getattr(seen, "ids", [])


@pytest.fixture
def toy(tmp_path):
    (tmp_path / "tests").mkdir()
    for n in range(12):
        source = "import pytest\n@pytest.mark.parametrize('case', [1, 2, 3])\ndef test_case(case):\n    pass\n" \
                 "def test_plain():\n    pass\n"
        (tmp_path / "tests" / f"test_file_{n:02}.py").write_text(source, encoding="utf-8")
    return tmp_path


def test_a_file_has_one_name_within_its_suite_wherever_the_checkout_is():
    assert th.key(Path("/home/runner/work/kilearn/kilearn/kilearn/tests/test_loop.py")) == "kilearn/test_loop.py"
    assert th.key(Path("kilearn/tests/test_loop.py")) == th.key(Path("/elsewhere/kilearn/tests/test_loop.py")) == "kilearn/test_loop.py"
    assert th.key(Path("recall/tests/test_loop.py")) == "recall/test_loop.py"  # the same file name in another suite
    assert th.key(Path("/a/tests/b/kilearn/tests/nested/test_x.py")) == "kilearn/nested/test_x.py"  # the nearest tests directory
    assert th.key(Path("tests/test_x.py")) == "test_x.py" and th.key(Path("/tmp/test_x.py")) == "test_x.py"
    for count in (2, 3, 5):
        assert th.part_of(Path("/one/kilearn/tests/test_loop.py"), count) == th.part_of(Path("/two/kilearn/tests/test_loop.py"), count)
        assert 0 <= th.part_of(Path("kilearn/tests/test_loop.py"), count) < count


@pytest.mark.parametrize("count", [2, 3])
def test_the_parts_of_a_collection_cover_every_test_once_and_keep_each_file_whole(toy, count):
    code, everything = _collect(toy)
    assert code == 0 and len(everything) == 12 * 4
    parts = []
    for number in range(1, count + 1):
        part = th.Part(f"{number}/{count}")
        code, ids = _collect(toy, part)
        assert code == 0 and ids, "the toy suite has a file in every part"
        assert (part.kept, part.total) == (len(ids), len(everything))
        parts.append(ids)
    assert sorted(i for ids in parts for i in ids) == sorted(everything)  # every test once: none lost, none twice
    files = [{i.split("::")[0] for i in ids} for ids in parts]
    assert all(not (a & b) for n, a in enumerate(files) for b in files[n + 1:])  # a file is never shared by two parts
    assert [i for i in everything if i in set(parts[0])] == parts[0]  # and its tests keep their order


@pytest.fixture
def toy_with_a_long_file(toy, monkeypatch):
    """`toy` and one long file of forty cases, named in BY_CASE for the test."""
    source = "import pytest\n@pytest.mark.parametrize('case', range(40))\ndef test_long(case):\n    pass\n" \
             "class TestGrouped:\n    def test_method(self):\n        pass\n"
    (toy / "tests" / "test_long.py").write_text(source, encoding="utf-8")
    monkeypatch.setattr(th, "BY_CASE", th.BY_CASE | {th.key(toy / "tests" / "test_long.py")})
    return toy


@pytest.mark.parametrize("count", [2, 4])
def test_a_long_file_s_tests_are_spread_over_the_parts_and_still_run_once(toy_with_a_long_file, count):
    """A file in BY_CASE: its tests land in every part, each in one; the other files stay whole; every test of the
    collection runs once and in its order; and a test's part is the same whatever the root it is collected from."""
    code, everything = _collect(toy_with_a_long_file)
    assert code == 0 and len(everything) == 12 * 4 + 41
    parts, reports = [], []
    for number in range(1, count + 1):
        part = th.Part(f"{number}/{count}")
        code, ids = _collect(toy_with_a_long_file, part)
        assert code == 0 and ids
        parts.append(ids)
        reports.append(part.spread)
    assert sorted(i for ids in parts for i in ids) == sorted(everything)  # every test once
    assert all(ids == [i for i in everything if i in set(ids)] for ids in parts)  # in its order
    long = [{i for i in ids if "test_long.py::" in i} for ids in parts]
    assert all(long) and reports == [1] * count  # the long file has tests in every part, and each part says so
    short = [{i.split("::")[0] for i in ids if "test_long.py::" not in i} for ids in parts]
    assert all(not (a & b) for n, a in enumerate(short) for b in short[n + 1:])  # every other file stays whole
    path = toy_with_a_long_file / "tests" / "test_long.py"
    elsewhere = Path("/elsewhere/checkout") / path.parent.parent.name / "tests" / "test_long.py"
    for case in ("test_long[7]", "TestGrouped::test_method"):
        assert th.part_of(path, count, case) == th.part_of(elsewhere, count, case)


def test_negative_control_a_long_file_without_its_case_ids_is_refused(toy_with_a_long_file, monkeypatch, capsys):
    """Were the tests of a BY_CASE file placed without their ids, the split could not spread them: the run stops
    with the refusal instead of putting the file whole into one part."""
    with pytest.raises(ValueError, match="split by test case"):
        th.part_of(toy_with_a_long_file / "tests" / "test_long.py", 4)
    monkeypatch.setattr(th, "case_of", lambda item: None)
    code, _ = _collect(toy_with_a_long_file, th.Part("1/4"))
    assert code == pytest.ExitCode.INTERNAL_ERROR and "test_long.py is split by test case" in capsys.readouterr().out


def test_the_files_named_in_by_case_are_written_as_key_writes_them():
    """A name in BY_CASE that `key` never produces would split nothing: each is a suite and a test file's name."""
    assert th.BY_CASE
    for name in th.BY_CASE:
        suite, file = name.split("/")
        assert th.key(Path(suite) / "tests" / file) == name and file.startswith("test_") and file.endswith(".py")


@pytest.mark.parametrize("spec", ["0/2", "3/2", "1/1", "1/0", "2", "1/2/3", "a/b", "-1/2", "1.0/2", ""])
def test_a_part_that_names_nothing_is_refused(spec):
    with pytest.raises(pytest.UsageError, match="--part takes N/M"):
        th.parse(spec)
    with pytest.raises(pytest.UsageError):
        th.Part(spec)


def test_negative_control_a_valid_part_is_accepted():
    assert th.parse("1/2") == (0, 2) and th.parse("2/2") == (1, 2) and th.parse("3/3") == (2, 3)


def test_both_halves_of_this_checkout_hold_a_fair_share_of_its_test_files():
    """The salt is one constant: a change that sent most files to one half would bring back the long job it removes.
    Two parts are not the plan's count, so the hash of each name places the files."""
    files = sorted(p for suite in ("kilearn", "cloud", "run", "tools") for p in (ROOT / suite / "tests").glob("test_*.py")
                   if th.key(p) not in th.BY_CASE)  # those have no part of their own
    assert len(files) > 40 and th.PLAN["parts"] != 2
    halves = [sum(1 for p in files if th.part_of(p, 2) == half) for half in (0, 1)]
    assert sum(halves) == len(files) and min(halves) >= len(files) // 3, halves


# --- the plan: the workflow's parts, placed from what the tests took on CI ----------------------------------------

def _plan_for(toy, count, files, spread, new):
    name = toy.name
    return {"parts": count, "files": {f"{name}/{f}": p for f, p in files.items()},
            "spread": {f"{name}/{f}": ps for f, ps in spread.items()}, "new": new}


def test_with_its_count_the_plan_places_every_test_once_and_a_file_it_does_not_name_among_its_parts_for_new_files(
        toy_with_a_long_file, monkeypatch):
    """Under a plan of three parts: the files it names are in their parts, the long file's cases only in the parts it
    is spread over, the files it does not name only in its parts for new files; every test runs once and in its order.
    Another count ignores the plan."""
    toy = toy_with_a_long_file
    named = {f"test_file_{n:02}.py": n % 3 for n in range(8)}  # test_file_08 to 11 are not in the plan
    plan = _plan_for(toy, 3, named, {"test_long.py": [1, 2]}, [0])
    assert th.check(plan) == []
    monkeypatch.setattr(th, "PLAN", plan)
    code, everything = _collect(toy)
    assert code == 0
    parts, headers = [], []
    for number in (1, 2, 3):
        part = th.Part(f"{number}/3")
        code, ids = _collect(toy, part)
        assert code == 0 and ids
        parts.append(ids)
        headers.append(part.unplanned)
    assert sorted(i for ids in parts for i in ids) == sorted(everything)  # every test once
    assert all(ids == [i for i in everything if i in set(ids)] for ids in parts)  # in its order
    for n in range(12):
        holding = [k for k, ids in enumerate(parts) if any(f"test_file_{n:02}.py::" in i for i in ids)]
        assert holding == ([n % 3] if n < 8 else [0]), (n, holding)
    long = [sum(1 for i in ids if "test_long.py::" in i) for ids in parts]
    assert long[0] == 0 and long[1] and long[2] and sum(long) == 41
    assert headers == [4, 0, 0]  # the files the plan does not name, all in part 1, its part for new files
    assert th.part_of(toy / "tests" / "test_file_01.py", 3) == 1 and th.part_of(toy / "tests" / "test_file_01.py", 2) == \
        zlib.crc32(f"{th.SALT}:{toy.name}/test_file_01.py".encode()) % 2  # two parts: the hash, as with no plan


@pytest.mark.parametrize("change, problem", [
    (lambda p: p.update(parts=1), "not a count of 2 or more"),
    (lambda p: p.update(parts=True), "not a count of 2 or more"),
    (lambda p: p["files"].update({"kilearn/test_loop.py": 3}), "not one of 0 to 2"),
    (lambda p: p["files"].update({"kilearn/test_loop.py": -1}), "not one of 0 to 2"),
    (lambda p: p["files"].update({"kilearn/test_loop.py": 1.0}), "not one of 0 to 2"),
    (lambda p: p["files"].update({"kilearn/test_mesh.py": 1}), "is in BY_CASE, so it is spread"),
    (lambda p: p["spread"].update({"kilearn/test_loop.py": [0, 1]}), "is not in BY_CASE"),
    (lambda p: p["spread"].update({"kilearn/test_mesh.py": [1, 1]}), "not distinct parts"),
    (lambda p: p["spread"].update({"kilearn/test_mesh.py": []}), "not distinct parts"),
    (lambda p: p["spread"].update({"kilearn/test_mesh.py": [0, 3]}), "not distinct parts"),
    (lambda p: p.update(new=[]), "new is"),
    (lambda p: p.pop("new"), "new is"),
])
def test_negative_control_a_plan_that_could_lose_a_test_is_refused(tmp_path, change, problem):
    """A part outside the count would run its files nowhere; a file in BY_CASE placed whole, or spread over nothing,
    would not be split as the docstring says. Each is refused, and a plan file with one stops the run at once."""
    plan = {"parts": 3, "files": {"kilearn/test_records.py": 2}, "spread": {"kilearn/test_mesh.py": [0, 2]}, "new": [1]}
    assert th.check(plan) == []  # the control: this plan is good
    change(plan)
    problems = th.check(plan)
    assert problems and any(problem in p for p in problems), problems
    path = tmp_path / "t0_parts.json"
    path.write_text(json.dumps(plan), encoding="utf-8")
    with pytest.raises(ValueError, match=problem.split()[0]):
        th.load(path)
    assert th.load(tmp_path / "none.json") is None


def test_the_committed_plan_is_for_the_workflow_s_parts_and_spreads_the_slow_files():
    """tools/t0_parts.json is the plan for the count of parts in t0.yml, both jobs: the matrix, the job's name and the
    --part it passes. Were the counts apart, every file would fall back to the hash of its name with no failure."""
    import yaml

    count = th.PLAN["parts"]
    workflow = yaml.safe_load((ROOT / ".github" / "workflows" / "t0.yml").read_text(encoding="utf-8"))
    for job in ("suite", "packages"):
        spec = workflow["jobs"][job]
        assert spec["strategy"]["matrix"]["half"] == list(range(1, count + 1)), job
        assert spec["name"].endswith(f"part ${{{{ matrix.half }}}} of {count}"), spec["name"]
        assert sum(f"--part ${{{{ matrix.half }}}}/{count}" in step.get("run", "") for step in spec["steps"]) == 1, job
    files = sorted(p for suite in ("kilearn", "cloud", "run", "tools") for p in (ROOT / suite / "tests").glob("test_*.py")
                   if th.key(p) not in th.BY_CASE)
    parts = [[p.name for p in files if th.part_of(p, count) == part] for part in range(count)]
    assert all(parts), [len(p) for p in parts]  # every part holds files
    slow = {"test_w2_sft.py", "test_w2_policy.py", "test_examples.py"}
    assert max(len(slow & set(part)) for part in parts) <= 1
    assert set(th.PLAN["spread"]) == th.BY_CASE


# --- what each part's tests took, and the plan made from it -------------------------------------------------------

spec_plan = importlib.util.spec_from_file_location("t0_plan", ROOT / "tools" / "t0_plan.py")
tp = importlib.util.module_from_spec(spec_plan)
spec_plan.loader.exec_module(tp)


@pytest.fixture
def toy_with_a_shared_fixture(tmp_path):
    """Six files: three quick ones use a session fixture, three slower ones do not. Of the quick ones, test_f0 sets it
    up inside a module fixture's own set-up (`late` asks for it by name, so no test declares it; test_f0 is the first
    file of its part), test_f1 through a module fixture that declares it (pytest sets it up first), and test_f2
    directly."""
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "conftest.py").write_text(
        "import time, pytest\n"
        "@pytest.fixture(scope='session')\ndef shared():\n    time.sleep(0.15)\n"
        "@pytest.fixture(scope='module')\ndef built(shared):\n    time.sleep(0.08)\n"
        "@pytest.fixture(scope='module')\ndef late(request):\n    request.getfixturevalue('shared')\n"
        "    time.sleep(0.08)\n", encoding="utf-8")
    for n, (uses, sleep) in enumerate([("late", 0.002), ("built", 0.002), ("shared", 0.002)] + [("", 0.1)] * 3):
        (tmp_path / "tests" / f"test_f{n}.py").write_text(
            "import time, pytest\n@pytest.mark.parametrize('c', [1, 2])\n"
            f"def test_a(c{', ' + uses if uses else ''}):\n    time.sleep({sleep})\n", encoding="utf-8")
    return tmp_path


def test_each_part_keeps_what_its_tests_and_its_shared_fixtures_took_and_the_plan_hosts_the_fixture(
        toy_with_a_shared_fixture, tmp_path_factory, monkeypatch):
    """With T0_TIMES set, a part writes every test it ran, and apart from them each scoped fixture's own set-up (the
    session fixture once, not again inside the module fixture that needs it), and which files use the shared one.
    The plan from those records, in four parts, puts the three files that use it into one part, which ends sooner
    than paying the set-up in two; every file is placed, and the plan passes the checks a committed one must."""
    toy, times = toy_with_a_shared_fixture, tmp_path_factory.mktemp("times")
    monkeypatch.setattr(th, "COSTLY", 0.05)
    for job in ("suite", "packages"):
        for number in (1, 2):
            monkeypatch.setenv(th.TIMES, str(times / f"t0-times-{job}-part-{number}"))
            code, ids = _collect_and_run(toy, th.Part(f"{number}/2"))
            assert code == 0
    records = [json.loads(p.read_text()) for p in sorted(times.rglob("times-*.json"))]
    assert len(records) == 4 and {r["part"] for r in records} == {"1/2", "2/2"}
    tests = [name for r in records[:2] for name in r["tests"]]
    assert sorted(tests) == sorted(f"{toy.name}/test_f{n}.py::test_a[{c}]" for n in range(6) for c in (1, 2))
    shared = [f for r in records[:2] for f in r["fixtures"] if f["fixture"] == "shared"]
    module = [f for r in records[:2] for f in r["fixtures"] if f["fixture"] in ("built", "late")]
    assert sorted(f["fixture"] for f in module) == ["built", "late"]
    assert all(0.07 < f["seconds"] < 0.14 for f in module), module  # its own 0.08 s, not the shared 0.15 s inside it
    assert 1 <= len(shared) <= 2 and all(0.14 < f["seconds"] < 0.3 and f["scope"] == "session" for f in shared)
    quick = [s for r in records for name, s in r["tests"].items() if int(name.split("test_f")[1][0]) < 3]
    assert quick and all(s < 0.05 for s in quick)  # no test carries a fixture's set-up
    uses = {f for r in records for f, names in r["uses"].items() if names == ["shared"]}
    assert uses == {f"{toy.name}/test_f{n}.py" for n in range(3)}

    monkeypatch.setattr(tp, "HOSTED", 0.1)
    result = tp.plan(tp.read(times), 4, frozenset(), th.SALT)
    plan = {"parts": 4, **result}
    assert th.check(plan) == []
    assert set(plan["files"]) == {f"{toy.name}/test_f{n}.py" for n in range(6)}
    hosts = {plan["files"][f"{toy.name}/test_f{n}.py"] for n in range(3)}
    assert hosts == set(plan["new"]) and len(hosts) == 1, plan  # one part pays the shared set-up
    assert len({plan["files"][f"{toy.name}/test_f{n}.py"] for n in range(3, 6)} - hosts) == 3  # the slow ones beside it
    monkeypatch.setattr(tp, "HOSTED", 10.0)  # the negative control: a fixture under HOSTED is not kept to hosts
    assert tp.plan(tp.read(times), 4, frozenset(), th.SALT)["new"] == [0, 1, 2, 3]


def _collect_and_run(directory, part):
    code = pytest.main(["-q", "-p", "no:cacheprovider", "-p", "no:faulthandler", "--import-mode=importlib",
                        "--rootdir", str(directory), str(directory / "tests")], plugins=[part])
    return code, part.names
