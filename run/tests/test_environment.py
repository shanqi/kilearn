"""T0: the environment record (`kilearn_run.run.environment`): the software a run used and its code. The project's code
from its own checkout (its commit, dirty or not, and a digest of its source); installed code (kilearn's, kilearn-run's, or
the project's on a node) by the commit its install record or build stamp names and a digest of its installed files,
dirty when they changed after install; and every commit or digest that cannot be known named, with why. The project
is the caller's."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import re
import subprocess
import sys
import tarfile
import zipfile
from importlib import resources
from pathlib import Path

import pytest

from kilearn_run.run import environment as env

pytestmark = pytest.mark.t0

SOURCE = ("src", "settings.yaml")
PLACEHOLDER = {"commit": "$Format:%H$"}  # what git archive fills in (.gitattributes: export-subst)
GIT_ENV = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@example.com", "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin"}


def _git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, env=GIT_ENV).stdout


@pytest.fixture
def project(tmp_path):
    repo = tmp_path / "proj"
    (repo / "src" / "proj").mkdir(parents=True)
    (repo / "src" / "proj" / "a.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "settings.yaml").write_text("k: 1\n", encoding="utf-8")
    (repo / "notes.txt").write_text("outside the source\n", encoding="utf-8")
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "one")
    return repo


def record(repo):
    return env.environment(project="proj", root=repo, marker="src/proj", source=SOURCE, packages=("kilearn", "absent-x"))


def test_the_record_names_the_project_and_its_clean_commit(project):
    out = record(project)
    head = subprocess.run(["git", "-C", str(project), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    assert out["proj_commit"] == head and len(out["proj_source_sha256"]) == 64
    assert list(out) == ["python", "platform", "machine", "packages", "kilearn_commit", "kilearn_source_sha256",
                         "kilearn_run_commit", "kilearn_run_source_sha256", "proj_commit", "proj_source_sha256",
                         "code_from", "unknown"]
    assert out["packages"]["kilearn"] == "0.0.1" and out["packages"]["absent-x"] is None
    assert list(out["packages"]) == ["kilearn", "absent-x", "kilearn-run"]  # kilearn-run listed though not asked for
    assert out["code_from"]["proj"] == "checkout" and "proj_commit" not in out["unknown"]


def test_a_change_in_the_source_marks_the_commit_dirty_and_moves_the_digest_and_one_outside_does_not(project):
    clean = record(project)
    (project / "notes.txt").write_text("edited, but not source\n", encoding="utf-8")
    outside = record(project)
    assert outside["proj_commit"] == clean["proj_commit"]  # the negative control: not under `source`
    assert outside["proj_source_sha256"] == clean["proj_source_sha256"]
    (project / "src" / "proj" / "a.py").write_text("x = 2\n", encoding="utf-8")
    edited = record(project)
    assert edited["proj_commit"] == clean["proj_commit"] + "-dirty"
    assert edited["proj_source_sha256"] != clean["proj_source_sha256"]
    (project / "src" / "proj" / "__pycache__").mkdir()
    (project / "src" / "proj" / "__pycache__" / "a.cpython.pyc").write_bytes(b"\0")
    assert record(project)["proj_source_sha256"] == edited["proj_source_sha256"]  # compiled files are not source


def test_outside_the_projects_own_checkout_its_commit_and_digest_are_none(project, tmp_path):
    assert env.git_commit(tmp_path, marker="src/proj", source=SOURCE) is None  # no marker here
    assert env.source_sha256(tmp_path, marker="src/proj", source=SOURCE) is None
    inner = project / "src"
    (inner / "src" / "proj").mkdir(parents=True)
    assert env.git_commit(inner, marker="src/proj", source=SOURCE) is None  # a marker, but not the checkout's top
    out = env.environment(project="proj", root=inner, marker="src/proj", source=SOURCE)
    assert out["proj_commit"] is None and "not the top of a git checkout" in out["unknown"]["proj_commit"]


def test_a_distribution_commit_is_read_from_its_install_record_and_the_project_name_is_a_key():
    assert env.distribution_commit("absent-x") is None
    assert env.distribution_commit("kilearn") is None or len(env.distribution_commit("kilearn")) == 40
    with pytest.raises(ValueError, match="identifier"):
        env.environment(project="a-project", root=".", marker="src", source=())
    with pytest.raises(ValueError, match="kilearn's own keys"):
        env.environment(project="kilearn_run", root=".", marker="src", source=())


@pytest.mark.parametrize("source", [(), [], "src"])
def test_a_projects_checkout_is_refused_without_the_files_its_record_covers(project, source):
    """Without `source` a checkout's digest would cover nothing (one digest for every version of it) and `git status`
    with no path would mark the commit -dirty for a change anywhere in the repository; a string would be read as its
    letters. Both are refused. A project recorded from its installed distribution needs none (control)."""
    with pytest.raises(ValueError, match="`source`, a sequence of paths"):
        env.environment(project="proj", root=project, marker="src/proj", source=source)
    with pytest.raises(ValueError, match="none of the project's source paths"):  # misspelt: names nothing there
        env.environment(project="proj", root=project, marker="src/proj", source=("src/prj", "setings.yaml"))
    assert env.environment(project="proj", root=project, marker="src/proj",
                           source=("src", "absent.yaml"))["code_from"]["proj"] == "checkout"  # one there is enough
    assert record(project)["code_from"]["proj"] == "checkout"
    installed = env.environment(project="proj", root=project.parent, marker="src/proj", distribution="absent-x")
    assert installed["code_from"]["proj"] == "not installed"


def test_every_commit_or_digest_not_known_is_named_with_why(project, tmp_path):
    """Never a silent None: whatever this environment's kilearn is (editable here, an unstamped wheel in CI's wheels
    job, a git install downstream), each None among the commits and digests is in `unknown` with a reason, and
    nothing else is. A project with neither a checkout nor an install says so."""
    for out in (record(project), env.environment(project=None),
                env.environment(project="proj", root=tmp_path, marker="src/proj", distribution="absent-x")):
        nulls = {k for k, v in out.items() if k.endswith(("_commit", "_source_sha256")) and v is None}
        assert set(out["unknown"]) == nulls and all(isinstance(why, str) and why for why in out["unknown"].values())
        assert set(out["code_from"]) >= {"kilearn", "kilearn_run"}
    gone = env.environment(project="proj", root=tmp_path, marker="src/proj", distribution="absent-x")
    assert gone["code_from"]["proj"] == "not installed"
    assert gone["unknown"]["proj_commit"] == "absent-x is not installed"


@pytest.mark.parametrize("package", ["kilearn", "kilearn_run"])
def test_kilearn_and_kilearn_run_each_ship_a_build_stamp(package):
    """The stamp is package data: from a checkout it holds git's placeholder, from a wheel built from `git archive` a
    commit. CI's built-wheels job reads it from the installed wheel."""
    commit = json.loads((resources.files(package) / env.STAMP).read_text(encoding="utf-8"))["commit"]
    assert commit == PLACEHOLDER["commit"] or re.fullmatch(r"[0-9a-f]{40}", commit)


# Installed code: a wheel in a fresh virtual environment, and install records written by hand.

def _record_line(name: str, data: bytes) -> str:
    return f"{name},sha256={base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b'=').decode()},{len(data)}"


def _wheel(tree: Path, out: Path, name: str) -> Path:
    """A wheel of the package under tree/src, as a build backend writes one: the package's files, then its
    .dist-info with METADATA, WHEEL and a RECORD of every file's hash."""
    dist = f"{name.replace('-', '_')}-0.1.0"
    wheel = out / f"{dist}-py3-none-any.whl"
    lines = []
    with zipfile.ZipFile(wheel, "w") as z:
        def add(arcname, data):
            z.writestr(arcname, data)
            lines.append(_record_line(arcname, data))
        for path in sorted((tree / "src").rglob("*")):
            if path.is_file():
                add(path.relative_to(tree / "src").as_posix(), path.read_bytes())
        add(f"{dist}.dist-info/METADATA", f"Metadata-Version: 2.1\nName: {name}\nVersion: 0.1.0\n".encode())
        add(f"{dist}.dist-info/WHEEL", b"Wheel-Version: 1.0\nGenerator: kilearn-run-tests\nRoot-Is-Purelib: true\n"
                                       b"Tag: py3-none-any\n")
        z.writestr(f"{dist}.dist-info/RECORD", "\n".join([*lines, f"{dist}.dist-info/RECORD,,"]) + "\n")
    return wheel


PROBE = """
import importlib.util, json, sys
spec = importlib.util.spec_from_file_location("environment_under_test", sys.argv[1])
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
print(json.dumps(module.environment(project="demo_proj", root=sys.argv[2], marker="src/demo_proj",
                                    distribution="demo-proj", packages=())))
"""


@pytest.fixture
def stamped_repo(tmp_path):
    """A project whose package carries a build stamp marked export-subst, committed."""
    repo = tmp_path / "demo"
    package = repo / "src" / "demo_proj"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "core.py").write_text("x = 1\n", encoding="utf-8")
    (package / env.STAMP).write_text(json.dumps(PLACEHOLDER) + "\n", encoding="utf-8")
    (repo / ".gitattributes").write_text(f"src/demo_proj/{env.STAMP} export-subst\n", encoding="utf-8")
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "one")
    return repo


def _venv(tmp_path: Path, wheel: Path) -> tuple[Path, Path]:
    """A fresh virtual environment with the wheel installed by pip, offline; its python and its package folder."""
    venv = tmp_path / "venv"
    subprocess.run([sys.executable, "-m", "venv", str(venv)], check=True, capture_output=True)
    python = venv / "bin" / "python"
    subprocess.run([str(python), "-m", "pip", "install", "-q", "--no-index", "--no-deps",
                    "--disable-pip-version-check", str(wheel)], check=True, capture_output=True)
    site = subprocess.run([str(python), "-I", "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
                          check=True, capture_output=True, text=True).stdout.strip()
    return python, Path(site) / "demo_proj"


def _probe(python: Path, nowhere: Path) -> dict:
    out = subprocess.run([str(python), "-I", "-c", PROBE, env.__file__, str(nowhere)], check=True,
                         capture_output=True, text=True).stdout
    return json.loads(out)


def test_a_wheel_built_from_git_archive_and_installed_in_a_fresh_venv_names_its_commit_and_an_edit_shows(
        stamped_repo, tmp_path):
    """How a kit is built for a node: `git archive` of a commit, a wheel of that, installed with no git and no
    checkout. The record names the commit and digests the installed files; an installed file edited afterwards moves
    the digest and marks the commit dirty (the negative control), and so does one added."""
    head = _git(stamped_repo, "rev-parse", "HEAD").decode().strip()
    tree = tmp_path / "archive"
    with tarfile.open(fileobj=io.BytesIO(_git(stamped_repo, "archive", "--format=tar", head))) as archive:
        archive.extractall(tree, filter="data")
    assert json.loads((tree / "src" / "demo_proj" / env.STAMP).read_text()) == {"commit": head}
    python, installed = _venv(tmp_path, _wheel(tree, tmp_path, "demo-proj"))
    nowhere = tmp_path / "no-checkout"
    out = _probe(python, nowhere)
    assert out["demo_proj_commit"] == head and out["code_from"]["demo_proj"] == "stamped build"
    assert re.fullmatch(r"[0-9a-f]{64}", out["demo_proj_source_sha256"])
    assert "demo_proj_commit" not in out["unknown"] and "demo_proj_source_sha256" not in out["unknown"]
    assert out["unknown"]["kilearn_commit"] == "kilearn is not installed"  # nothing else in this environment, and it says so
    assert _probe(python, nowhere) == out  # the same files, the same record

    (installed / "core.py").write_text("x = 2\n", encoding="utf-8")
    edited = _probe(python, nowhere)
    assert edited["demo_proj_commit"] == head + "-dirty"
    assert edited["demo_proj_source_sha256"] != out["demo_proj_source_sha256"]
    (installed / "core.py").write_text("x = 1\n", encoding="utf-8")
    assert _probe(python, nowhere) == out  # the digest is of the files, not of the act of editing
    (installed / "extra.py").write_text("y = 1\n", encoding="utf-8")
    added = _probe(python, nowhere)
    assert added["demo_proj_commit"] == head + "-dirty"
    assert added["demo_proj_source_sha256"] not in (out["demo_proj_source_sha256"], edited["demo_proj_source_sha256"])


def test_a_wheel_built_from_a_working_tree_has_no_commit_and_says_why(stamped_repo, tmp_path):
    """Built from the checkout instead of `git archive`, the stamp keeps git's placeholder: no commit, and the
    record says why; the installed files are still digested."""
    python, _ = _venv(tmp_path, _wheel(stamped_repo, tmp_path, "demo-proj"))
    out = _probe(python, tmp_path / "no-checkout")
    assert out["demo_proj_commit"] is None and out["code_from"]["demo_proj"] == "unstamped build"
    assert "git archive" in out["unknown"]["demo_proj_commit"]
    assert re.fullmatch(r"[0-9a-f]{64}", out["demo_proj_source_sha256"])


def _dist_info(site: Path, name: str, files: dict[str, bytes], direct_url: dict | None) -> None:
    """An installed distribution written by hand: its files, and a .dist-info whose RECORD lists them."""
    dist = site / f"{name.replace('-', '_')}-0.1.0.dist-info"
    dist.mkdir(parents=True)
    (dist / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: 0.1.0\n", encoding="utf-8")
    lines = []
    for arcname, data in files.items():
        (site / arcname).parent.mkdir(parents=True, exist_ok=True)
        (site / arcname).write_bytes(data)
        lines.append(_record_line(arcname, data))
    if direct_url is not None:
        (dist / "direct_url.json").write_text(json.dumps(direct_url), encoding="utf-8")
    (dist / "RECORD").write_text("\n".join([*lines, f"{dist.name}/RECORD,,"]) + "\n", encoding="utf-8")


def test_a_git_install_names_the_commit_of_its_install_record_and_an_editable_one_says_it_has_none(
        tmp_path, monkeypatch):
    site = tmp_path / "site"
    commit = "c0ffee" * 6 + "abcd"
    _dist_info(site, "demo-git",
               {"demo_git/__init__.py": b"", "demo_git/_build.json": json.dumps(PLACEHOLDER).encode()},
               {"url": "https://example.com/demo.git", "vcs_info": {"vcs": "git", "commit_id": commit}})
    _dist_info(site, "demo-editable", {"__editable__.demo_editable-0.1.0.pth": b"/somewhere\n"},
               {"url": "file:///somewhere", "dir_info": {"editable": True}})
    monkeypatch.syspath_prepend(str(site))
    git = env.installed("demo-git")
    assert (git.came_from, git.commit) == ("git install", commit) and len(git.sha256) == 64
    (site / "demo_git" / "__init__.py").write_text("changed = True\n", encoding="utf-8")
    assert env.installed("demo-git").commit == commit + "-dirty"
    editable = env.installed("demo-editable")
    assert editable.came_from == "editable install" and editable.commit is None and editable.sha256 is None
    assert "editable install" in editable.commit_why and editable.sha256_why == editable.commit_why


def test_an_installed_file_removed_after_the_install_marks_the_commit_dirty(tmp_path, monkeypatch):
    """A file the install record lists that is gone is a change, as an edited or an added one is: the commit is marked
    -dirty and the digest moves. (Python's `Distribution.files` leaves a missing file out since 3.12, so a check that
    read it saw nothing missing.)"""
    commit = "c0ffee" * 6 + "abcd"
    _dist_info(tmp_path, "demo-code", {"demo_code/__init__.py": b"", "demo_code/core.py": b"x = 1\n"},
               {"url": "https://example.com/demo.git", "vcs_info": {"vcs": "git", "commit_id": commit}})
    monkeypatch.syspath_prepend(str(tmp_path))
    whole = env.installed("demo-code")
    assert whole.commit == commit  # control: as installed
    (tmp_path / "demo_code" / "core.py").unlink()
    gone = env.installed("demo-code")
    assert gone.commit == commit + "-dirty" and gone.sha256 != whole.sha256


@pytest.mark.parametrize("damage, why", [
    ("removed", "build stamp is missing: removed after install"),
    ("unreadable", "build stamp cannot be read: changed after install"),
    ("edited", "build stamp holds 'not-a-commit', not a commit: changed after install"),
    ("unlisted", "install record lists no build stamp"),
    ("placeholder", "was built from a working tree, not from `git archive`"),
])
def test_a_stamped_wheel_whose_stamp_names_no_commit_says_why(tmp_path, monkeypatch, damage, why):
    """A stamped wheel's stamp removed, made unreadable or edited after the install, or never listed in the install
    record, is not a wheel built from a working tree: the record says what happened to the stamp (git's placeholder,
    the control, keeps the working-tree reason)."""
    commit = "c0ffee" * 6 + "abcd"
    stamp = {"commit": "$Format:%H$" if damage == "placeholder" else commit}
    files = {"demo_code/__init__.py": b""}
    if damage != "unlisted":
        files["demo_code/_build.json"] = json.dumps(stamp).encode()
    _dist_info(tmp_path, "demo-code", files, {"url": "file:///dist/demo_code-0.1.0-py3-none-any.whl", "archive_info": {}})
    written = tmp_path / "demo_code" / "_build.json"
    if damage == "removed":
        written.unlink()
    elif damage == "unreadable":
        written.write_text("{not json", encoding="utf-8")
    elif damage == "edited":
        written.write_text(json.dumps({"commit": "not-a-commit"}), encoding="utf-8")
    elif damage == "unlisted":  # on disk, beside the files the install record lists
        written.write_text(json.dumps(stamp), encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    found = env.installed("demo-code")
    assert found.commit is None and found.came_from == "unstamped build" and why in found.commit_why


def test_one_commit_has_one_digest_from_git_or_from_a_stamped_wheel_and_a_hand_edited_stamp_shows(
        tmp_path, monkeypatch):
    """The digest is of the code: the stamp, which differs between a git install (git's placeholder) and a wheel from
    `git archive` (the commit), is left out of it, but still checked against RECORD."""
    commit = "c0ffee" * 6 + "abcd"
    code = {"demo_code/__init__.py": b"", "demo_code/core.py": b"x = 1\n"}
    _dist_info(tmp_path / "git", "demo-code", {**code, "demo_code/_build.json": json.dumps(PLACEHOLDER).encode()},
               {"url": "https://example.com/demo.git", "vcs_info": {"vcs": "git", "commit_id": commit}})
    _dist_info(tmp_path / "wheel", "demo-code",
               {**code, "demo_code/_build.json": json.dumps({"commit": commit}).encode()},
               {"url": "file:///dist/demo_code-0.1.0-py3-none-any.whl", "archive_info": {}})
    path = list(sys.path)
    monkeypatch.setattr(sys, "path", [str(tmp_path / "git"), *path])
    from_git = env.installed("demo-code")
    monkeypatch.setattr(sys, "path", [str(tmp_path / "wheel"), *path])
    from_wheel = env.installed("demo-code")
    assert (from_git.came_from, from_wheel.came_from) == ("git install", "stamped build")
    assert from_git.commit == from_wheel.commit == commit and from_git.sha256 == from_wheel.sha256
    (tmp_path / "wheel" / "demo_code" / "_build.json").write_text(json.dumps({"commit": "f" * 40}), encoding="utf-8")
    assert env.installed("demo-code").commit == "f" * 40 + "-dirty"  # the stamp names another commit, and says so
