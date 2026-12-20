"""The content boundary (tools/content_boundary.py): the tree names no private path, and nothing a terms file kept
outside the tree lists. Every rule kind is shown to refuse a planted hit. The terms here are synthetic and are
written to a temporary terms file, as a maintainer's would be; the tree itself holds the generic rules only."""

import hashlib
import importlib.util
import json
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec =importlib.util.spec_from_file_location("content_boundary", ROOT / "tools" / "content_boundary.py")
cb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cb)

WORD = "zorbl"  # a made-up name standing in for one a terms file lists
TERMS = {"schema": cb.SCHEMA,
         "words": [{"rule": "person's name", "match": "token", "word": "Zorbl"},
                   {"rule": "product name", "match": "substring", "word": "qux7"}],
         "patterns": [{"rule": "host name", "regex": r"\bhost-[0-9]{3}\b"}]}


@pytest.fixture
def terms_file(tmp_path):
    path = tmp_path / "terms" / "boundary-terms.json"
    path.parent.mkdir()
    path.write_text(json.dumps(TERMS), encoding="utf-8")
    return path


@pytest.fixture
def terms(terms_file):
    return cb.Terms.read(terms_file)


def test_the_tree_is_inside_the_boundary():
    """The generic rules always; a maintainer's terms too when KILEARN_BOUNDARY_TERMS names their file."""
    assert cb.check(ROOT, cb.Terms.named()) == []


def test_the_tree_holds_the_generic_rules_only():
    """No word, digest, salt, length or host-name shape is kept in the tool or its tests: only the generic patterns,
    which name nothing."""
    assert set(cb.GENERIC) == {"home directory", "mount"}
    assert not {"WORDS", "SALT", "digest", "entry", "PATTERNS"} & set(vars(cb))
    for path in (ROOT / "tools" / "content_boundary.py", Path(__file__)):
        assert not re.search(r"\b[0-9a-f]{64}\b", path.read_text(encoding="utf-8")), path.name


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    (root / "clean.md").write_text("A benchmark of bento boxes.\n", encoding="utf-8")
    return root


GIT = ["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false"]


def _track(repo, name, content):
    """`name` written, added and committed: the command screens a tree whose tracked files are HEAD's."""
    path = repo / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content if isinstance(content, bytes) else content.encode("utf-8"))
    subprocess.run(["git", "add", "--", name], cwd=repo, check=True)
    subprocess.run([*GIT, "commit", "-q", "--no-verify", "-m", f"track {name}"], cwd=repo, check=True)
    return path


def test_a_clean_tree_passes(repo, terms):
    _track(repo, "clean.md", "A benchmark of bento boxes, run on /home/runner/work by a person on host-12.\n")
    assert cb.check(repo, terms) == []


@pytest.mark.parametrize("line, column", [
    ("Zorbl wrote this.", 1),            # case-insensitive
    ("see zorbl's notes", 5),            # an apostrophe ends the token
    ("the zorbls pair", 5),              # one trailing s: a plural, or a possessive without its apostrophe
    ("ZORBLS and more", 1),              # the same, in capitals
    ("path/zorbl_data/x", 6),            # so do _ and /
    ("the ZorblTool demo", 5),          # joined to a capitalised word (the run's column)
    ("zorbl2 and more", 1),              # joined to a number
    ("see API2Zorbl", 5),                # a run of capitals, a number, then the name
])
def test_negative_control_a_planted_name_fails(repo, terms, line, column):
    _track(repo, "doc.md", f"first line\n{line}\n")
    assert cb.check(repo, terms) == [f"doc.md:2:{column}: words[0]"]


def test_a_token_word_does_not_match_inside_a_longer_token(repo, terms):
    _track(repo, "doc.md", "zorblite and azorbl and zorblss and zorbless\n")  # one trailing s, no more
    assert cb.check(repo, terms) == []


def test_negative_control_a_substring_word_matches_inside_a_token(repo, terms):
    _track(repo, "doc.md", "the Qux7Labs app\n")
    assert cb.check(repo, terms) == ["doc.md:1:5: words[1]"]


def test_negative_control_a_name_in_a_file_name_fails(repo, terms):
    _track(repo, "notes/zorbl-plan.txt", "nothing here\n")
    assert cb.check(repo, terms) == ["notes/*****-plan.txt:0:7: words[0]"]  # the path is shown masked


def test_negative_control_a_terms_file_pattern_refuses_its_shape(repo, terms):
    _track(repo, "log.txt", "ran on host-" + "123 overnight\n")
    assert cb.check(repo, terms) == ["log.txt:1:8: patterns[0]"]
    assert cb.check(repo) == []  # without the terms file, the shape is not the tree's to know


@pytest.mark.parametrize("planted, rule", [
    ("/Vol" + "umes/Disk/run", "mount"),
    ("/Us" + "ers/someone/project", "home directory"),
    ("/home/" + "someone/project", "home directory"),
])
def test_negative_control_each_generic_pattern_refuses_its_shape_without_a_terms_file(repo, planted, rule):
    _track(repo, "log.txt", planted + "\n")
    hits = cb.check(repo)
    assert len(hits) == 1 and hits[0].startswith(f"log.txt:1: {rule}: ")


def test_without_a_terms_file_no_word_is_refused(repo):
    _track(repo, "doc.md", "Zorbl and Qux7Labs\n")
    assert cb.check(repo) == []


def test_only_tracked_files_are_read(repo, terms):
    (repo / "untracked.md").write_text("Zorbl\n", encoding="utf-8")  # never added
    _track(repo, "blob.bin", bytes(range(256)) * 4)  # binary bytes that hold no name
    assert cb.check(repo, terms) == []


@pytest.mark.parametrize("raw, column, label", [
    (b"caf\xe9 Zorbl\n", 6, "latin-1"),                      # one byte that is not UTF-8
    (b"\xff\xfeZorbl\x00", 3, "latin-1"),                     # binary bytes around the name
    ("Zorbl wrote this\n".encode("utf-16"), 2, "utf-16-le"),  # UTF-16 with its byte-order mark (column 1)
    ("Zorbl wrote this\n".encode("utf-16-be"), 1, "utf-16-be"),  # and without one
])
def test_negative_control_a_file_that_is_not_utf_8_is_read_too(repo, terms, raw, column, label):
    _track(repo, "notes.txt", raw)
    assert cb.check(repo, terms) == [f"notes.txt:1:{column}: words[0] (read as {label})"]


VENDOR = "kilearn/tests/fixtures/tokenizers/tok"


def _pin(repo, directory, names):
    files = {name: {"sha256": hashlib.sha256((repo / directory / Path(name).name).read_bytes()).hexdigest()}
             for name in names}
    _track(repo, f"{directory}/NOTICE.json", json.dumps({"files": files}))


def test_a_pinned_third_party_file_is_skipped_until_a_byte_changes(repo, terms):
    _track(repo, f"{VENDOR}/vocab.txt", "zorbl\n")
    _pin(repo, VENDOR, ["vocab.txt"])
    assert cb.check(repo, terms) == []
    _track(repo, f"{VENDOR}/vocab.txt", "zorbl \n")  # negative control: no longer the pinned bytes
    assert cb.check(repo, terms) == [f"{VENDOR}/vocab.txt:1:1: words[0]"]


def test_negative_control_a_notice_outside_the_vendored_directories_exempts_nothing(repo, terms):
    _track(repo, "docs/notes.md", "zorbl\n")
    _pin(repo, "docs", ["notes.md"])
    assert cb.check(repo, terms) == ["docs/notes.md:1:1: words[0]"]


def test_negative_control_a_pin_outside_the_notices_own_directory_exempts_nothing(repo, terms):
    _track(repo, "README.md", "zorbl\n")
    _track(repo, f"{VENDOR}/README.md", "zorbl\n")  # the same bytes, so the pin's digest is the README's too
    _track(repo, f"{VENDOR}/NOTICE.json", json.dumps({"files": {"../../../../../README.md": {
        "sha256": hashlib.sha256(b"zorbl\n").hexdigest()}}}))
    assert cb.check(repo, terms) == ["README.md:1:1: words[0]", f"{VENDOR}/README.md:1:1: words[0]"]


def test_negative_control_no_output_holds_a_term(repo, terms_file, capsys):
    """Every term planted where output could show it: in content, in a file's name, in the directory of a file with
    other hits, inside a generic hit's text, in UTF-16. The command finds them all and prints none of them."""
    _track(repo, "doc.md", "Zorbl and the Qux7Labs app ran on host-" + "123\n")
    _track(repo, "zorbl/notes-qux7.txt", "nothing, then /home/" + "zorbl/project and /Us" + "ers/Qux7/x\n")
    _track(repo, "wide.txt", ("Zorbl on host-" + "456\n").encode("utf-16"))
    assert cb.main(["--root", str(repo)], {cb.ENV: str(terms_file)}) == 1
    out = capsys.readouterr()
    lines = out.out.splitlines()
    assert {"*****/notes-****.txt:0:1: words[0]", "*****/notes-****.txt:0:13: words[1]",
            "*****/notes-****.txt:1: home directory: /home/*****/", "doc.md:1:35: patterns[0]",
            "wide.txt:1:2: words[0] (read as utf-16-le)"} <= set(lines)
    printed = (out.out + out.err).lower()
    for term in ("zorbl", "qux7", "host-123", "host-456"):
        assert term not in printed, term


def test_a_generic_hit_keeps_its_text_except_what_a_term_matches(repo, terms):
    _track(repo, "log.txt", "/home/" + "zorbl/project\n")
    assert cb.check(repo, terms) == ["log.txt:1: home directory: /home/*****/", "log.txt:1:7: words[0]"]
    assert cb.check(repo) == ["log.txt:1: home directory: /home/" + "zorbl/"]  # no terms file: nothing to mask


@pytest.mark.parametrize("change, message", [
    ({"schema": "something/1"}, "schema"),
    ({"extra": []}, "no field 'extra'"),
    ({"words": [{"rule": "person's name", "match": "token"}]}, r"words\[0\]: an entry is"),
    ({"words": [{"rule": "person's name", "match": "token", "word": "two words"}]}, "letters and digits only"),
    ({"words": [{"rule": "person's name", "match": "prefix", "word": "Zorbl"}]}, "'token' or 'substring'"),
    ({"words": [{"rule": " ", "match": "token", "word": "Zorbl"}]}, "name the rule"),
    ({"words": [{"rule": "a", "match": "token", "word": "Zorbl"}, {"rule": "b", "match": "token", "word": "zorbl"}]},
     "listed twice"),
    ({"patterns": [{"rule": "host name", "regex": "("}]}, "not a regular expression"),
    ({"patterns": [{"rule": "host name", "regex": "x*"}]}, "matches an empty line"),
    ({"patterns": [{"rule": " ", "regex": "x"}]}, "name the rule"),
])
def test_negative_control_a_malformed_terms_file_is_refused_without_echoing_a_word(change, message):
    with pytest.raises(ValueError, match=message) as refused:
        cb.Terms.of({**TERMS, **change})
    assert WORD not in str(refused.value).lower()


def test_the_terms_file_comes_from_the_option_then_the_environment(terms_file, tmp_path):
    assert cb.Terms.named(None, {}) is None
    assert len(cb.Terms.named(None, {cb.ENV: str(terms_file)})) == 3
    assert len(cb.Terms.named(terms_file, {cb.ENV: str(tmp_path / "missing.json")})) == 3  # the option wins
    with pytest.raises(ValueError, match="not a readable JSON terms file"):
        cb.Terms.named(None, {cb.ENV: str(tmp_path / "missing.json")})


def test_the_command_exits_1_on_a_hit_and_0_without(repo, terms_file, capsys):
    environ = {cb.ENV: str(terms_file)}
    assert cb.main(["--root", str(repo)], environ) == 0
    _track(repo, "doc.md", "Zorbl\n")
    assert cb.main(["--root", str(repo)], environ) == 1
    out = capsys.readouterr()
    assert out.out == "doc.md:1:1: words[0]\n"
    assert "3 term(s) from a terms file" in out.err
    assert cb.main(["--root", str(repo), "--terms", str(terms_file)], {}) == 1


def test_the_command_says_when_it_runs_the_generic_rules_alone(repo, capsys):
    _track(repo, "doc.md", "Zorbl\n")
    assert cb.main(["--root", str(repo)], {}) == 0
    assert "the generic rules alone" in capsys.readouterr().err


def test_negative_control_a_root_that_is_not_a_git_checkout_fails_the_command(repo, tmp_path, capsys):
    """A plain folder (a copy of a tree, say), a folder inside a checkout and a missing one are exit 2 with one line
    that says so, never exit 1 with no hit listed, or a pass over files that were never listed."""
    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "doc.md").write_text("Zorbl\n", encoding="utf-8")
    _track(repo, "sub/doc.md", "Zorbl\n")
    for root in (plain, repo / "sub", tmp_path / "missing"):
        assert cb.main(["--root", str(root)], {}) == 2
        out = capsys.readouterr()
        assert out.out == "" and out.err.startswith(f"content boundary: {root} is not a git checkout")
    assert cb.main(["--root", str(plain)], {}) == 2
    assert capsys.readouterr().err == f"content boundary: {plain} is not a git checkout\n"


def test_negative_control_tracked_files_that_differ_from_head_fail_the_command_unless_the_worktree_is_asked(
        repo, terms_file, capsys):
    """What is pushed is the commit: a hit committed and edited away in the working tree only (or staged only) is
    exit 2, naming how many tracked files differ, not a pass over the working tree; `--worktree` screens the working
    tree as it is."""
    environ = {cb.ENV: str(terms_file)}
    _track(repo, "doc.md", "Zorbl\n")
    _track(repo, "other.md", "fine\n")
    (repo / "doc.md").write_text("fine\n", encoding="utf-8")
    assert cb.main(["--root", str(repo)], environ) == 2
    out = capsys.readouterr()
    assert out.out == "" and "1 tracked file(s) that differ from HEAD" in out.err and "--worktree" in out.err
    assert cb.main(["--root", str(repo), "--worktree"], environ) == 0
    subprocess.run(["git", "add", "doc.md"], cwd=repo, check=True)  # staged, not committed
    (repo / "other.md").write_text("changed\n", encoding="utf-8")
    assert cb.main(["--root", str(repo)], environ) == 2
    assert "2 tracked file(s) that differ from HEAD" in capsys.readouterr().err
    subprocess.run([*GIT, "commit", "-q", "--no-verify", "-am", "edit"], cwd=repo, check=True)
    (repo / "untracked.md").write_text("Zorbl\n", encoding="utf-8")  # never added: not the tree's
    assert cb.main(["--root", str(repo)], environ) == 0


def test_negative_control_a_named_terms_file_that_cannot_be_read_fails_the_command(repo, tmp_path, capsys):
    """A terms file named and missing, or malformed, is exit 2, never a pass under the generic rules alone."""
    assert cb.main(["--root", str(repo)], {cb.ENV: str(tmp_path / "missing.json")}) == 2
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    assert cb.main(["--root", str(repo), "--terms", str(bad)], {}) == 2
    assert "not a readable JSON terms file" in capsys.readouterr().err
