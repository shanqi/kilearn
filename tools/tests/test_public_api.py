"""The public API: every module of kilearn, kilearn-cloud and kilearn-run says what it exports in `__all__`, and
docs/public-api.txt holds each exported name with its signature (tools/public_api.py). A change to what a module
exports, or to an exported signature, fails here until the file is regenerated (`python tools/public_api.py --write`)
and committed with it, so the change is a diff a reviewer reads. docs/PUBLIC-API.md says what is public.

Each package also ships `py.typed` (PEP 561): checked here in the source, and in the built wheels by
tools/verify_installation.py --require-wheels (typed_problems).

These tests are in tools/tests, not kilearn/tests: the mutation runner runs kilearn/tests on every mutant, and a test that
compares the source's signatures with a file would catch mutants for the wrong reason."""

import dataclasses
import importlib.util
import tomllib
import types
from pathlib import Path
from typing import Protocol

import pytest

ROOT = Path(__file__).resolve().parents[2]
PACKAGES = {"kilearn": "kilearn", "kilearn_cloud": "cloud", "kilearn_run": "run"}  # package -> its project folder


def _tool(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def api():
    return _tool("public_api")


def test_the_installed_api_is_the_committed_snapshot(api):
    expected = api.SNAPSHOT.read_text(encoding="utf-8")
    actual = api.render()
    assert actual == expected, ("The public API differs from docs/public-api.txt. If the change is meant, run "
                                "`python tools/public_api.py --write` and commit the file with it:\n"
                                + api.diff(expected, actual))


def test_every_module_says_what_it_exports(api):
    names = api.module_names()
    assert {"kilearn", "kilearn.loop", "kilearn_cloud", "kilearn_run.recipe"} <= set(names)
    assert not any(n.startswith("kilearn.examples") for n in names)
    assert [p for n in names for p in api.problems(api.load(n))] == []


# --- negative controls: what the snapshot is there to catch -------------------------------------------------------

def test_negative_control_a_changed_signature_shows_in_the_diff(api, monkeypatch):
    import kilearn.advantages as advantages

    expected = api.render()

    def grpo(rewards, groups, loss_mask, scale=1.0):
        raise NotImplementedError

    grpo.__module__, grpo.__qualname__ = "kilearn.advantages", "grpo"
    monkeypatch.setattr(advantages, "grpo", grpo)
    actual = api.render()
    assert actual != expected
    changed = [line for line in api.diff(expected, actual).splitlines()
               if line[:1] in "+-" and not line.startswith(("+++", "---"))]
    assert changed == ["-  grpo: def kilearn.advantages.grpo(rewards: 'torch.Tensor', groups: 'torch.Tensor', "
                       "loss_mask: 'torch.Tensor', *, scale: 'str' = 'none', eps: 'float' = 1e-06) -> 'torch.Tensor'",
                       "+  grpo: def kilearn.advantages.grpo(rewards, groups, loss_mask, scale=1.0)"]


def test_negative_control_a_name_taken_out_of_or_added_to_all_shows(api, monkeypatch):
    import kilearn.advantages as advantages

    expected = api.render()
    monkeypatch.setattr(advantages, "__all__", ["grpo"])
    assert "-  opd: def kilearn.advantages.opd(" in api.diff(expected, api.render())
    monkeypatch.setattr(advantages, "__all__", ["grpo", "opd", "torch"])
    assert "+  torch: module torch" in api.diff(expected, api.render())


def test_negative_control_a_method_change_shows(api, monkeypatch):
    import kilearn.adapters as adapters

    expected = api.render()
    monkeypatch.setattr(adapters.LoRA, "rank_of", lambda self, name: 0, raising=False)
    assert "+    .rank_of(self, name)" in api.diff(expected, api.render())


def test_a_protocols_attributes_show_with_their_annotations_and_a_dataclasss_fields_in_its_constructor_only(api):
    class Shaped(Protocol):
        name: str
        sides: "tuple[int, ...]"
        _hidden: int

        def area(self) -> float: ...

    @dataclasses.dataclass
    class Square:
        name: str
        side: float = 1.0

    assert api.describe("Shaped", Shaped)[1:] == ["    .area(self) -> float", "    .name: str",
                                                  "    .sides: 'tuple[int, ...]'"]
    line, = api.describe("Square", Square)
    assert line.endswith("Square(object)(name: str, side: float = 1.0) -> None")


def test_negative_control_a_changed_protocol_attribute_shows_in_the_diff(api, monkeypatch):
    import kilearn.signals as signals

    expected = api.render()
    monkeypatch.setitem(signals.Signal.__annotations__, "aggregation", "int")
    changed = [line for line in api.diff(expected, api.render()).splitlines()
               if line[:1] in "+-" and not line.startswith(("+++", "---"))]
    assert changed == ["-    .aggregation: 'str'", "+    .aggregation: 'int'"]


def test_negative_control_a_module_without_all_is_refused(api, monkeypatch):
    import kilearn.advantages as advantages

    monkeypatch.delattr(advantages, "__all__")
    with pytest.raises(ValueError, match=r"^kilearn\.advantages has no __all__$"):
        api.render()


def test_negative_control_a_wrong_all_is_named(api):
    module = types.ModuleType("example")
    module.__all__ = ["present", "present", "_hidden", "absent"]
    module.present = module._hidden = 1
    assert api.problems(module) == ["example.__all__ repeats 'present'",
                                    "example.__all__ exports the private name '_hidden'",
                                    "example.__all__ names 'absent', which the module does not have"]
    module.__all__ = "present"
    assert api.problems(module) == ["example.__all__ is not a list of names"]


def test_the_text_is_the_same_on_every_machine(api):
    import kilearn

    folder = Path(kilearn.__file__).parent

    def example(path=folder / "support", marker=object(), where=str(folder.resolve())):
        raise NotImplementedError

    line, = api.describe("example", example)
    assert "<kilearn>/support" in line and "<kilearn>'" in line
    assert str(folder) not in line and str(folder.resolve()) not in line and " at 0x" not in line


def test_negative_control_packages_installed_side_by_side_keep_their_own_names(api, monkeypatch):
    """In site-packages kilearn's folder is the start of kilearn_run's: written as `<kilearn>_run` until the longest folder
    was replaced first (found from the built wheels, 2026-12-05)."""
    import kilearn
    import kilearn_run

    site = Path("/nonexistent-root/site-packages")
    monkeypatch.setattr(kilearn, "__file__", str(site / "kilearn" / "__init__.py"))
    monkeypatch.setattr(kilearn_run, "__file__", str(site / "kilearn_run" / "__init__.py"))
    assert api._clean(f"{site}/kilearn_run/sources/gsm8k.py {site}/kilearn/support {site}/kilearn") == (
        "<kilearn_run>/sources/gsm8k.py <kilearn>/support <kilearn>")


@pytest.mark.parametrize("value,shown", [
    ("model.safetensors", "str = 'model.safetensors'"),
    (("a", "b"), "tuple = ('a', 'b')"),
    (frozenset({"b", "a"}), "frozenset = frozenset({'a', 'b'})"),
    ({"a": 1}, "dict"),  # a registry: its contents change at run time
    (tuple(range(40)), "tuple"),  # too long to read
])
def test_a_value_is_shown_only_when_short_and_plain(api, value, shown):
    assert api.describe("NAME", value) == [f"  NAME: {shown}"]


# --- py.typed ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("package,project", PACKAGES.items())
def test_every_package_ships_its_typing_marker(package, project):
    assert (ROOT / project / package / "py.typed").is_file()
    data = tomllib.loads((ROOT / project / "pyproject.toml").read_text(encoding="utf-8"))
    assert "py.typed" in data["tool"]["setuptools"]["package-data"][package]


def _installed(tmp_path, *, listed=True, present=True):
    """A distribution as a wheel installs it: its package's files, and a dist-info whose RECORD lists them."""
    from importlib.metadata import PathDistribution

    info = tmp_path / "example_pkg-0.0.1.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.4\nName: example-pkg\nVersion: 0.0.1\n", encoding="utf-8")
    (tmp_path / "example_pkg").mkdir()
    (tmp_path / "example_pkg" / "__init__.py").write_text("", encoding="utf-8")
    record = ["example_pkg/__init__.py,,"]
    if present:
        (tmp_path / "example_pkg" / "py.typed").write_text("", encoding="utf-8")
    if listed:
        record.append("example_pkg/py.typed,,")
    (info / "RECORD").write_text("\n".join(record + ["example_pkg-0.0.1.dist-info/RECORD,,"]) + "\n",
                                 encoding="utf-8")
    return PathDistribution(info)


def test_an_installed_wheel_with_its_typing_marker_passes(tmp_path):
    assert _tool("verify_installation").typed_problems(_installed(tmp_path)) == []


@pytest.mark.parametrize("defect", [
    dict(listed=False, present=False),  # the wheel did not have it
    dict(present=False),  # listed, but deleted since
    dict(listed=False),  # a stray file beside the package, not the wheel's
])
def test_negative_control_an_installed_wheel_without_its_typing_marker_fails(tmp_path, defect):
    assert _tool("verify_installation").typed_problems(_installed(tmp_path, **defect)) == [
        "example-pkg: example_pkg/py.typed is not among the files it installed"]
