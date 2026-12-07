"""The licence: Apache-2.0 for the whole repository, its text at the root (LICENSE) and its SPDX expression in the
metadata of every package the repository builds. Each package also carries the text itself (its own LICENSE, a copy of
the root's, named in `license-files`), so every wheel ships it: Apache-2.0 4(a) asks for a copy with each
redistribution. tools/verify_installation.py checks the built wheels."""

import hashlib
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
EXPRESSION = "Apache-2.0"
# sha256 of the standard Apache License 2.0 text with its appendix left as the template (the file safetensors 0.8.0
# and peft 0.21.0 ship, among many). A changed byte is a different file, so a reviewer reads the diff.
TEXT_SHA256 = "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"


def licence_problems(root: Path) -> list[str]:
    """Every way `root` falls short of one licence: the text missing or altered, a package without the expression, or
    without its own copy of the text to ship. The packages are found, not listed (every directory directly under the
    root with a pyproject.toml), so a package added later is checked and one that leaves the repository needs no edit
    here."""
    problems = []
    text = root / "LICENSE"
    if not text.is_file():
        problems.append("LICENSE: missing")
    elif hashlib.sha256(text.read_bytes()).hexdigest() != TEXT_SHA256:
        problems.append("LICENSE: not the Apache License 2.0 text")
    projects = sorted(root.glob("*/pyproject.toml"))
    if not projects:
        problems.append("no package: no */pyproject.toml under the root")
    for pyproject in projects:
        project = tomllib.loads(pyproject.read_text(encoding="utf-8")).get("project", {})
        found = project.get("license")
        if found != EXPRESSION:
            problems.append(f"{pyproject.relative_to(root)}: license is {found!r}, not {EXPRESSION!r}")
        if project.get("license-files") != ["LICENSE"]:
            problems.append(f"{pyproject.relative_to(root)}: license-files is {project.get('license-files')!r}, "
                            "not ['LICENSE']")
        copy = pyproject.parent / "LICENSE"
        if not copy.is_file():
            problems.append(f"{copy.relative_to(root)}: missing")
        elif hashlib.sha256(copy.read_bytes()).hexdigest() != TEXT_SHA256:
            problems.append(f"{copy.relative_to(root)}: not the Apache License 2.0 text")
    return problems


def test_the_repository_and_every_package_it_builds_are_apache_2_0():
    assert licence_problems(ROOT) == []
    names = {p.parent.name for p in ROOT.glob("*/pyproject.toml")}
    assert {"kilearn", "cloud", "run"} <= names  # the check found the packages, not an empty tree


def test_the_expression_is_one_the_packaging_tools_accept():
    """setuptools (>= 77) writes the field to the wheel's License-Expression; it must be a valid SPDX expression."""
    licenses = pytest.importorskip("packaging.licenses")
    assert licenses.canonicalize_license_expression(EXPRESSION) == EXPRESSION


@pytest.fixture
def tree(tmp_path):
    (tmp_path / "LICENSE").write_bytes((ROOT / "LICENSE").read_bytes())
    for name in ("alpha", "beta"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "pyproject.toml").write_text(
            f'[project]\nname = "{name}"\nlicense = "Apache-2.0"\nlicense-files = ["LICENSE"]\n', encoding="utf-8")
        (tmp_path / name / "LICENSE").write_bytes((ROOT / "LICENSE").read_bytes())
    return tmp_path


def test_a_copy_of_the_repository_passes(tree):
    assert licence_problems(tree) == []


def test_negative_control_a_package_without_the_field_fails(tree):
    (tree / "beta" / "pyproject.toml").write_text('[project]\nname = "beta"\nlicense-files = ["LICENSE"]\n',
                                                  encoding="utf-8")
    assert licence_problems(tree) == ["beta/pyproject.toml: license is None, not 'Apache-2.0'"]


def test_negative_control_a_package_under_another_licence_fails(tree):
    (tree / "alpha" / "pyproject.toml").write_text(
        '[project]\nname = "alpha"\nlicense = "MIT"\nlicense-files = ["LICENSE"]\n', encoding="utf-8")
    assert licence_problems(tree) == ["alpha/pyproject.toml: license is 'MIT', not 'Apache-2.0'"]


def test_negative_control_a_package_that_does_not_ship_the_text_fails(tree):
    (tree / "alpha" / "pyproject.toml").write_text('[project]\nname = "alpha"\nlicense = "Apache-2.0"\n',
                                                   encoding="utf-8")
    assert licence_problems(tree) == ["alpha/pyproject.toml: license-files is None, not ['LICENSE']"]
    copy = tree / "beta" / "LICENSE"
    copy.write_bytes(copy.read_bytes().replace(b"Version 2.0", b"Version 3.0", 1))
    assert licence_problems(tree)[1:] == ["beta/LICENSE: not the Apache License 2.0 text"]
    copy.unlink()
    assert licence_problems(tree)[1:] == ["beta/LICENSE: missing"]


def test_negative_control_an_altered_or_missing_text_fails(tree):
    text = tree / "LICENSE"
    text.write_bytes(text.read_bytes().replace(b"Copyright [yyyy]", b"Copyright 2026", 1))
    assert licence_problems(tree) == ["LICENSE: not the Apache License 2.0 text"]
    text.unlink()
    assert licence_problems(tree) == ["LICENSE: missing"]


def test_negative_control_a_tree_with_no_package_fails(tmp_path):
    (tmp_path / "LICENSE").write_bytes((ROOT / "LICENSE").read_bytes())
    assert licence_problems(tmp_path) == ["no package: no */pyproject.toml under the root"]


# --- the built wheels: tools/verify_installation.py --require-wheels checks each installed one -----------------------

def _verify():
    import importlib.util

    spec = importlib.util.spec_from_file_location("verify_installation", ROOT / "tools" / "verify_installation.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _installed(tmp_path, *, named=("LICENSE",), text=None):
    """A dist-info as a wheel built with license-files installs it."""
    from importlib.metadata import PathDistribution

    info = tmp_path / "example-0.0.1.dist-info"
    (info / "licenses").mkdir(parents=True)
    lines = ["Metadata-Version: 2.4", "Name: example", "Version: 0.0.1", "License-Expression: Apache-2.0"]
    (info / "METADATA").write_text("\n".join(lines + [f"License-File: {n}" for n in named]) + "\n", encoding="utf-8")
    if text is not False:
        (info / "licenses" / "LICENSE").write_bytes(text if text is not None else (ROOT / "LICENSE").read_bytes())
    return PathDistribution(info)


def test_an_installed_wheel_carrying_the_text_passes(tmp_path):
    assert _verify().licence_problems(_installed(tmp_path), (ROOT / "LICENSE").read_bytes()) == []
    assert _verify().DISTRIBUTIONS == ("kilearn", "kilearn-cloud", "kilearn-run")


@pytest.mark.parametrize("defect,expected", [
    (dict(named=()), "example: License-File is None, not ['LICENSE']"),
    (dict(text=False), "example: no licenses/LICENSE in its dist-info"),
    (dict(text=b"MIT License\n"), "example: licenses/LICENSE is not the repository's LICENSE"),
])
def test_negative_control_an_installed_wheel_without_the_text_fails(tmp_path, defect, expected):
    assert _verify().licence_problems(_installed(tmp_path, **defect), (ROOT / "LICENSE").read_bytes()) == [expected]
