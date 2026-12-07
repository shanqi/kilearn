"""The software a run used: Python, the platform, the pinned packages, and its code: kilearn's, kilearn-run's and the
project's, each by the commit it came from and a SHA-256 of its files.

Where each piece of code came from decides how it is named, and the record says which (`code_from`):

- "checkout": the project's own git checkout. Its commit, with "-dirty" when anything under its source differs from
  the commit, and a digest of that source as it is, so two uncommitted versions can be told apart and a run folder
  copied back from a node can be matched to the code that wrote it.
- "git install": installed from git, which uv and pip write into the install record (direct_url.json).
- "stamped build": installed from a wheel built from `git archive`, which writes the commit into the package's build
  stamp (`_build.json`, marked `export-subst` in .gitattributes). This is how a kit for a node is built: a node has
  no git and no checkout.
- "unstamped build": installed from a wheel whose stamp names no commit: built from a working tree (the stamp still
  holds git's placeholder), or its stamp removed, edited or unlisted since. Its commit is not known; `unknown` says
  which.
- "editable install": the package is a working folder, not a commit: neither its commit nor a digest is known.
- "not installed".

An installed package's digest covers its installed files (every file of its top-level packages, by path and content,
in path order, compiled files and the build stamp left out), so two kits differ in it whenever their code does, and
one commit has one digest however it was installed. Its commit gains "-dirty" when any of those files, the stamp
included, differs from what was installed (the hashes in its RECORD), was added or is missing: a kit edited by hand
says so.

Nothing is left as a silent None: every commit or digest that cannot be known is None and named in `unknown`, with
why. The project is the caller's: its name (which names its keys), its checkout, a folder only its checkout has, the
files its checkout digest covers, and its distribution, read when there is no checkout.
"""

from __future__ import annotations

import base64
import csv
import hashlib
import json
import platform
import re
import subprocess
import sys
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path, PurePosixPath
from typing import Any, Sequence

__all__ = ["environment"]


PACKAGES = ("kilearn", "kilearn-run", "torch", "transformers", "safetensors", "peft", "huggingface-hub", "numpy")
CODE = (("kilearn", "kilearn"), ("kilearn_run", "kilearn-run"))  # the record's key for each, and its distribution
STAMP = "_build.json"  # in a top-level package: {"commit": "$Format:%H$"} until `git archive` fills it in
_COMMIT = re.compile(r"[0-9a-f]{40}")


@dataclass(frozen=True)
class Code:
    """Where a piece of code came from, its commit and the SHA-256 of its files, and for each that is None, why."""

    came_from: str
    commit: str | None
    sha256: str | None
    commit_why: str | None = None
    sha256_why: str | None = None


def git_commit(repo: Path, *, marker: str, source: Sequence[str]) -> str | None:
    """The project's commit, or None outside a checkout of its own: `marker` (relative to `repo`) is a folder only
    its checkout has, and `repo` must be the top of that checkout. "-dirty" when anything under `source` differs
    from the commit."""
    repo = Path(repo)
    if not (repo / marker).is_dir():
        return None
    try:
        top = subprocess.run(["git", "-C", str(repo), "rev-parse", "--show-toplevel"], capture_output=True,
                             text=True, check=True).stdout.strip()
        if Path(top).resolve() != repo.resolve():
            return None
        commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True,
                                text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--", *source],
                               capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return commit + ("-dirty" if dirty else "")


def _compiled(path: PurePosixPath) -> bool:
    return "__pycache__" in path.parts or path.suffix == ".pyc" or path.name == ".DS_Store"


def _stamp(name: str) -> bool:
    """Whether an installed file is a build stamp: `_build.json` directly in a top-level package."""
    path = PurePosixPath(name)
    return len(path.parts) == 2 and path.name == STAMP


def _entry(name: str, content: bytes) -> bytes:
    """A file's part of a digest over files: its path, then the SHA-256 of its content."""
    return name.encode("utf-8") + b"\0" + hashlib.sha256(content).digest()


def source_sha256(root: Path, *, marker: str, source: Sequence[str]) -> str | None:
    """SHA-256 over the project's source files, each by path and content, in path order; None outside a checkout."""
    root = Path(root)
    if not (root / marker).is_dir():
        return None
    digest = hashlib.sha256()
    for area in source:
        base = root / area
        if not base.exists():
            continue
        for path in [base] if base.is_file() else sorted(p for p in base.rglob("*") if p.is_file()):
            if not _compiled(PurePosixPath(path.relative_to(root).as_posix())):
                digest.update(_entry(path.relative_to(root).as_posix(), path.read_bytes()))
    return digest.hexdigest()


def _direct_url(dist: metadata.Distribution) -> dict:
    """The distribution's install record of where it came from (direct_url.json), or {} without one."""
    try:
        text = dist.read_text("direct_url.json")
    except FileNotFoundError:
        return {}
    return json.loads(text) if text else {}


def distribution_commit(name: str) -> str | None:
    """The commit a distribution was installed from, when it came from a git source (uv writes direct_url.json)."""
    try:
        dist = metadata.distribution(name)
    except metadata.PackageNotFoundError:
        return None
    return (_direct_url(dist).get("vcs_info") or {}).get("commit_id")


def _listed(dist: metadata.Distribution) -> list[metadata.PackagePath]:
    """Every file the distribution's RECORD lists, whether or not it is still there, with its hash. `dist.files`
    leaves out a listed file that no longer exists (Python 3.12 on), and a file removed since the install is a change
    the record must show. Without a RECORD, what `dist.files` gives."""
    text = dist.read_text("RECORD")
    if text is None:
        return list(dist.files or ())
    listed = []
    for row in csv.reader(text.splitlines()):
        if not row or not row[0]:
            continue
        name, digest, size = (row + ["", ""])[:3]
        path = metadata.PackagePath(name)
        path.hash = metadata.FileHash(digest) if digest else None
        path.size = int(size) if size.isdigit() else None
        path.dist = dist
        listed.append(path)
    return listed


def _package_files(dist: metadata.Distribution) -> dict[str, metadata.PackagePath]:
    """The installed files the distribution's RECORD lists in its own top-level packages: not its .dist-info, not a
    script outside site-packages, not a compiled file. A listed file that is gone is among them (`_listed`)."""
    found = {}
    for path in _listed(dist):
        pure = PurePosixPath(path.as_posix())
        if pure.parts and pure.parts[0] != ".." and not pure.parts[0].endswith(".dist-info") and not _compiled(pure):
            found[pure.as_posix()] = path
    return found


def build_stamp(dist: metadata.Distribution) -> str | None:
    """The commit in the distribution's build stamp, or None: no stamp, or one `git archive` did not fill in."""
    stamps = [p for name, p in _package_files(dist).items() if _stamp(name)]
    commits = set()
    for path in stamps:
        try:
            commit = json.loads(Path(dist.locate_file(path)).read_text(encoding="utf-8")).get("commit")
        except (OSError, ValueError, AttributeError):
            return None
        commits.add(commit)
    if len(commits) != 1:
        return None
    commit = commits.pop()
    return commit if isinstance(commit, str) and _COMMIT.fullmatch(commit) else None


def _stamp_unread(dist: metadata.Distribution, name: str) -> str:
    """Why `build_stamp` found no commit, as a record names it in `unknown`: a stamp the install record does not list,
    one removed or edited since the install (its files' digest has moved too), git's placeholder (a wheel built from a
    working tree), or stamps that disagree."""
    stamps = [p for n, p in _package_files(dist).items() if _stamp(n)]
    if not stamps:
        return f"{name}'s install record lists no build stamp, so its commit is not known"
    for path in stamps:
        file = Path(dist.locate_file(path))
        if not file.is_file():
            return f"{name}'s build stamp is missing: removed after install, so its commit is not known"
        try:
            commit = json.loads(file.read_text(encoding="utf-8")).get("commit")
        except (OSError, ValueError, AttributeError):
            return f"{name}'s build stamp cannot be read: changed after install, so its commit is not known"
        if commit == "$Format:%H$":
            return (f"{name} was built from a working tree, not from `git archive`, so its build stamp names no "
                    "commit")
        if not (isinstance(commit, str) and _COMMIT.fullmatch(commit)):
            return f"{name}'s build stamp holds {commit!r}, not a commit: changed after install"
    return f"{name}'s build stamps name different commits"


def installed_sha256(dist: metadata.Distribution) -> tuple[str | None, bool]:
    """SHA-256 over the distribution's installed files (every file now under its top-level packages, by path and
    content, in path order), and whether any differs from its RECORD: changed, added or missing. The build stamp is
    checked against RECORD but left out of the digest, which is of the code: the same for one commit whether it was
    installed from git or from a stamped wheel. (None, False) when its RECORD lists no file of its own."""
    recorded = _package_files(dist)
    if not recorded:
        return None, False
    base = Path(dist.locate_file(""))
    present: dict[str, Path] = {}
    for top in sorted({PurePosixPath(name).parts[0] for name in recorded}):
        path = base / top
        for found in [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file()):
            name = found.relative_to(base).as_posix()
            if not _compiled(PurePosixPath(name)):
                present[name] = found
    changed = set(present) != set(recorded)
    digest = hashlib.sha256()
    for name in sorted(present):
        content = present[name].read_bytes()
        if not _stamp(name):
            digest.update(_entry(name, content))
        expected = recorded.get(name)
        expected = expected.hash if expected is not None else None
        if expected is not None and expected.mode == "sha256":
            actual = base64.urlsafe_b64encode(hashlib.sha256(content).digest()).rstrip(b"=").decode("ascii")
            changed = changed or actual != expected.value
    return digest.hexdigest(), changed


def installed(name: str) -> Code:
    """An installed distribution: where it came from, its commit ("-dirty" when its files differ from what was
    installed) and the SHA-256 of its installed files."""
    try:
        dist = metadata.distribution(name)
    except metadata.PackageNotFoundError:
        why = f"{name} is not installed"
        return Code("not installed", None, None, why, why)
    direct = _direct_url(dist)
    if (direct.get("dir_info") or {}).get("editable"):
        why = f"{name} is an editable install: its files are a working folder, not a commit"
        return Code("editable install", None, None, why, why)
    digest, changed = installed_sha256(dist)
    commit, came_from = (direct.get("vcs_info") or {}).get("commit_id"), "git install"
    if not commit:
        commit, came_from = build_stamp(dist), "stamped build"
    if not commit:
        came_from = "unstamped build"
    return Code(came_from, commit and commit + ("-dirty" if changed else ""), digest,
                None if commit else _stamp_unread(dist, name),
                None if digest else f"{name}'s install record lists none of its files")


def checkout(root: Path, *, marker: str, source: Sequence[str]) -> Code:
    """The project's own checkout at `root`: its commit and the SHA-256 of its source, as `git_commit` and
    `source_sha256` give them."""
    commit = git_commit(root, marker=marker, source=source)
    return Code("checkout", commit, source_sha256(root, marker=marker, source=source),
                None if commit else "the project's folder is not the top of a git checkout that git can read")


def versions(names: Sequence[str] = PACKAGES) -> dict[str, str | None]:
    """Each distribution's installed version, None for one that is not installed."""
    found: dict[str, str | None] = {}
    for name in names:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            found[name] = None
    return found


def environment(*, project: str | None, root: Path | None = None, marker: str | None = None,
                source: Sequence[str] = (), packages: Sequence[str] = PACKAGES,
                distribution: str | None = None) -> dict[str, Any]:
    """The record. Its code is kilearn's and kilearn-run's and, with `project`, the project's, which names its keys
    (`<project>_commit`, `<project>_source_sha256`): from its checkout when `root` is one (`marker` and `source` as
    in `git_commit` and `source_sha256`), else from its installed `distribution` (by default the project's name).
    `packages` are the distributions whose versions it lists, with kilearn and kilearn-run always among them. With
    `project` None the record has no project's keys (a run with no site)."""
    if project is not None and (not isinstance(project, str) or not project.isidentifier()):
        raise ValueError(f"project names the record's keys, so it is an identifier, got {project!r}")
    if project in {key for key, _ in CODE}:
        raise ValueError(f"{project!r} names kilearn's own keys in the record; a project needs a name of its own")
    names = list(dict.fromkeys([*packages, *(dist for _, dist in CODE)]))
    code = {key: installed(dist) for key, dist in CODE}
    if project is not None:
        if root is None or marker is None:
            raise ValueError("a project's record needs its checkout (root) and a folder only it has (marker)")
        if (Path(root) / marker).is_dir():
            if isinstance(source, str) or not source:  # else every checkout gets one digest, of nothing, and any
                # change anywhere in the repository marks the commit "-dirty" (`git status` with no path)
                raise ValueError("a project's checkout is recorded by the files its digest covers and a change to "
                                 f"which marks its commit -dirty: `source`, a sequence of paths; got {source!r}")
            if not any((Path(root) / area).exists() for area in source):  # a misspelt source covers nothing either
                raise ValueError(f"none of the project's source paths {list(source)} is in its checkout {root}: its "
                                 "digest would be of nothing and no change would mark its commit -dirty")
            code[project] = checkout(root, marker=marker, source=source)
        else:
            code[project] = installed(distribution or project)
    record: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": versions(names),
    }
    unknown = {}
    for key, found in code.items():
        record[f"{key}_commit"], record[f"{key}_source_sha256"] = found.commit, found.sha256
        if found.commit is None:
            unknown[f"{key}_commit"] = found.commit_why
        if found.sha256 is None:
            unknown[f"{key}_source_sha256"] = found.sha256_why
    record["code_from"] = {key: found.came_from for key, found in code.items()}
    record["unknown"] = unknown
    return record
