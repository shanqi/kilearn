"""The split of a collection into parts by test file, and by test case for the files in BY_CASE: every test in
exactly one part, wherever the checkout is."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("t0_halves", ROOT / "tools" / "t0_halves.py")
th = importlib.util.module_from_spec(spec)
spec.loader.exec_module(th)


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
    """The salt is one constant: a change that sent most files to one half would bring back the long job it removes."""
    files = sorted(p for suite in ("kilearn", "cloud", "run", "tools") for p in (ROOT / suite / "tests").glob("test_*.py")
                   if th.key(p) not in th.BY_CASE)  # those have no part of their own
    assert len(files) > 40
    halves = [sum(1 for p in files if th.part_of(p, 2) == half) for half in (0, 1)]
    assert sum(halves) == len(files) and min(halves) >= len(files) // 3, halves
    # The workflow's five parts (four from 2026-11-28, five since 2026-12-05): each holds files, and the slow files
    # kept whole are not all in one (the slowest three are spread by test case since 2026-11-30: BY_CASE).
    parts = [[p.name for p in files if th.part_of(p, 5) == part] for part in range(5)]
    assert sum(len(part) for part in parts) == len(files) and min(len(part) for part in parts) >= len(files) // 10, [len(p) for p in parts]
    slow = {"test_w2_sft.py", "test_w2_policy.py", "test_examples.py"}
    assert max(len(slow & set(part)) for part in parts) <= 2
