"""T0: kilearn's and kilearn-run's build stamps (`_build.json`, read by `kilearn_run.run.environment`). Each holds git's
placeholder in the checkout, .gitattributes marks it export-subst, and `git archive` of a commit writes that commit
into it: how a wheel built for a node, where there is no git, names the code it holds."""

from __future__ import annotations

import io
import json
import subprocess
import tarfile
from pathlib import Path

import pytest

pytestmark = pytest.mark.t0

ROOT = Path(__file__).resolve().parents[2]
STAMPS = ("kilearn/kilearn/_build.json", "run/kilearn_run/_build.json")


def _git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *args], check=True, capture_output=True, text=True).stdout


def test_each_stamp_holds_gits_placeholder_and_is_marked_export_subst():
    for stamp in STAMPS:
        assert json.loads((ROOT / stamp).read_text(encoding="utf-8")) == {"commit": "$Format:%H$"}
        assert _git("check-attr", "export-subst", "--", stamp).strip() == f"{stamp}: export-subst: set"


def test_git_archive_of_a_commit_writes_that_commit_into_each_stamp_as_a_kit_is_built():
    """`git archive <commit>`, as a kit takes kilearn/ and run/ (just the stamps here): each names the commit."""
    head = _git("rev-parse", "HEAD").strip()
    archive = subprocess.run(["git", "-C", str(ROOT), "archive", "--format=tar", head, *STAMPS],
                             check=True, capture_output=True).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        for stamp in STAMPS:
            assert json.loads(tar.extractfile(stamp).read()) == {"commit": head}
