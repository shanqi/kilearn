"""The records page is built from the real artifacts, so its rule list cannot drift from the validator or the tests."""

import importlib.util
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.t0

REPO = Path(__file__).resolve().parents[2]
CHECKOUT = REPO / "kilearn"  # the kilearn project: kilearn/records.py, tests/, docs/

def _tool(name):
    """A module of tools/ (not a package), loaded by path and registered, as the tools load each other."""
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, REPO / "tools" / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


records_page = _tool("records_page")


def test_every_validator_rule_is_on_the_page_and_named_by_a_test():
    records_page.check_rules(CHECKOUT)


def test_a_directory_that_is_not_a_checkout_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="not a source checkout"):
        records_page.check_rules(tmp_path)


def test_the_page_renders_from_the_real_artifacts(tmp_path):
    records_page.main(out=tmp_path / "records.html", root=CHECKOUT)
    text = (tmp_path / "records.html").read_text(encoding="utf-8")
    assert "consent.zone" in text and "tombstone.target_type" in text


def test_the_committed_page_is_the_page_the_tool_writes_now(tmp_path):
    """kilearn/docs/records.html is generated and committed: a change to the validator, the examples or the records
    mutations that does not regenerate it leaves the page describing an older kilearn (2026-12-06: "42 mutations" where
    there were 47). Regenerate with `python tools/records_page.py`."""
    records_page.main(out=tmp_path / "records.html", root=CHECKOUT)
    assert (tmp_path / "records.html").read_bytes() == (CHECKOUT / "docs" / "records.html").read_bytes(), (
        "kilearn/docs/records.html is out of date: run `python tools/records_page.py` and commit it")
