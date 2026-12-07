"""T0: kilearn-run depends on kilearn, and kilearn never imports kilearn_run (run/README.md). The core keeps its small surface;
framework services sit beside it. Read from the installed kilearn package's source, every module of it."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import kilearn

pytestmark = pytest.mark.t0


def _imports_of(source: str) -> set[str]:
    """The top-level package of every module a source imports, absolute imports only (kilearn's own are absolute)."""
    found = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.add(node.module.split(".")[0])
    return found


def test_kilearn_never_imports_kilearn_run():
    files = sorted(Path(kilearn.__file__).parent.rglob("*.py"))
    assert len(files) > 30  # the whole package, not an empty glob
    importing = [str(p) for p in files if "kilearn_run" in _imports_of(p.read_text(encoding="utf-8"))]
    assert not importing, importing


def test_the_scan_sees_both_forms_of_import():  # the negative control of the test above
    assert "kilearn_run" in _imports_of("import kilearn_run.device\n")
    assert "kilearn_run" in _imports_of("def f():\n    from kilearn_run.device import RunOptions\n")
    assert "kilearn_run" not in _imports_of("import kilearn\n# kilearn_run is not imported here\n")
