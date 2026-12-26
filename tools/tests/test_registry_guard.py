"""The registry guard (tools/registry_guard.py): a test that leaves a registry of kilearn, kilearn-run or kilearn-cloud
changed fails at its tear-down, naming each change, the registry is put back, and the run fails; a registration while
collecting fails the run and no test. Toy suites run in this process with a guard of their own, as
tools/tests/test_records_guard.py runs its toy collections. They register in the real registries whose modules load no
torch (kilearn-run's signal kinds, environments and site, kilearn-cloud's providers), and each test puts what a toy
left back through their seams (`seams`), so this run's own guard sees nothing. kilearn's registries (onboard's tables,
the contracts, spec's), whose modules import torch, are checked against their seams in a process of their own, which
also imports every module of the three packages under a guard."""

import ast
import importlib.util
import itertools
import json
import subprocess
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("registry_guard", ROOT / "tools" / "registry_guard.py")
rg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rg)

rc = pytest.importorskip("kilearn_run.recipe")
envs = pytest.importorskip("kilearn_run.envs")
site = pytest.importorskip("kilearn_run.site")
cloud = pytest.importorskip("kilearn_cloud")
# Each toy suite's module a name of its own, here and apart from test_records_guard's `test_toy_N`: importlib mode keeps
# a module by its name, so a run of both files would otherwise collect that file's toy again.
RUNS = itertools.count()
BUILT_IN = ("ce", "pair", "soft", "closed_set")
ENVIRONMENTS = {"toy-tools": "kilearn-run"}
PROVIDERS = {"local": "file", "s3": "s3", "gs": "gs"}


class Registers:
    """As each conftest does: the guard, asked for twice, registered once."""

    def pytest_configure(self, config):
        rg.register(config)
        rg.register(config)
        self.guards = [p for p in config.pluginmanager.get_plugins() if isinstance(p, rg.RegistryGuard)]


class Reports:
    def __init__(self):
        self.outcomes = {}  # test name: its call's outcome, and its tear-down's failure if it had one

    def pytest_runtest_logreport(self, report):
        name = report.nodeid.rsplit("::", 1)[-1]
        if report.when == "call":
            self.outcomes[name] = (report.outcome, self.outcomes.get(name, (None, None))[1])
        elif report.when == "teardown" and report.failed:
            self.outcomes[name] = (self.outcomes[name][0], report.longreprtext)


@pytest.fixture
def seams():
    """The registries the toys write as they were, back after the test, whatever a toy suite left of them: the seams'
    own blocks."""
    from kilearn_cloud.testing import isolated_providers
    from kilearn_run.testing import isolated_environments, isolated_signal_kinds, isolated_site

    # what each toy's expected lines start from
    assert tuple(rc.signal_kinds()) == rc.SIGNAL_KINDS == BUILT_IN
    assert envs.registered() == ENVIRONMENTS and cloud._PROVIDERS == PROVIDERS and cloud._REGISTERED_PROVIDERS == {}
    assert site._SITE == []  # kilearn-run's tests register theirs for each test, not for the session
    with isolated_signal_kinds(), isolated_environments(), isolated_providers(), isolated_site():
        yield


HEAD = '''import sys
import types

import kilearn_cloud
from kilearn_cloud.testing import isolated_providers
from kilearn_run import envs, site
from kilearn_run import recipe as rc
from kilearn_run.testing import isolated_environments, isolated_signal_kinds, isolated_site


class ToyEnvironment:
    tasks = task_key = task_family = run = grade = None

    def __init__(self, name):
        self.NAME = name

    def __repr__(self):
        return f"<environment {self.NAME}>"


'''


def _run(tmp_path, source, *plugins, args=()):
    tests = tmp_path / "toy"
    tests.mkdir(parents=True)
    (tests / f"test_registries_toy_{next(RUNS)}.py").write_text(HEAD + source, encoding="utf-8")
    registers, reports = Registers(), Reports()
    code = pytest.main(["-q", "-p", "no:cacheprovider", "-p", "no:faulthandler", "--import-mode=importlib", *args,
                        "--rootdir", str(tests), str(tests)], plugins=[registers, reports, *plugins])
    blocked = any(f"no:{name}" in args for name in (rg.NAME, rg.ALIAS))
    assert len(registers.guards) == (0 if blocked else 1)
    return code, reports.outcomes


def _failed(outcomes) -> dict:
    """Each tear-down failure's lines that name a change."""
    return {name: text.splitlines()[1:-1] for name, (_, text) in outcomes.items() if text}


def _summary(out: str) -> str:
    return out[out.index("kilearn's registries were left changed ="):]


LEAKS = '''
def test_reads():
    assert "ce" in rc.SIGNAL_KINDS and "toy-tools" in envs.registered() and "s3" in kilearn_cloud.providers()

def test_registers_a_kind_outside_the_seam():
    rc.register_signal_kind("toy_pg", by="a-project", trains_on="its rounds")

def test_after_the_leak():
    assert "toy_pg" not in rc.signal_kinds() and rc.trains_on("toy_pg") is None and "toy_pg" not in rc.SIGNAL_KINDS
    rc.register_signal_kind("toy_pg", by="another-project")  # refused had the leak lasted
    rc._SIGNAL_KINDS.pop("toy_pg")
    rc.SIGNAL_KINDS = tuple(rc._SIGNAL_KINDS)  # taken out again, the tuple equal to the one before: no change

def test_registers_an_environment_outside_the_seam():
    envs.register(ToyEnvironment("toy-env"), by="a-project")

def test_registers_a_provider_outside_the_seam():
    kilearn_cloud.register_provider("toy-cloud", artifact_scheme="s3", by="a-project")

def test_after_the_other_leaks():
    assert "toy-env" not in envs.registered() and "toy-cloud" not in kilearn_cloud.providers()
    envs.register(ToyEnvironment("toy-env"), by="another-project")  # refused had the leak lasted
    kilearn_cloud.register_provider("toy-cloud", artifact_scheme="gs", by="another-project")
    del envs.ENVIRONMENTS["toy-env"], envs._BY["toy-env"]
    del kilearn_cloud._PROVIDERS["toy-cloud"], kilearn_cloud._REGISTERED_PROVIDERS["toy-cloud"]

def test_registers_in_each_inside_its_seam():
    with isolated_signal_kinds(), isolated_environments(), isolated_providers():
        rc.register_signal_kind("seam_pg", by="a-project", trains_on="its rounds")
        envs.register(ToyEnvironment("seam-env"), by="a-project")
        kilearn_cloud.register_provider("seam-cloud", artifact_scheme="gs", by="a-project")

def test_leaves_two_registries_changed():
    envs.register(ToyEnvironment("toy-env"), by="a-project")
    rc.SIGNAL_KINDS = (*rc.SIGNAL_KINDS, "bound_pg")

def test_changes_who_added_a_kind():
    rc._SIGNAL_KINDS["ce"] = "a-project"

def test_removes_what_a_kind_trains_on():
    del rc._TRAINS_ON["closed_set"]

def test_changes_a_provider_s_scheme():
    kilearn_cloud._PROVIDERS["s3"] = "gs"
'''


def test_a_test_that_leaves_a_registry_changed_fails_at_its_tear_down_and_no_later_test_sees_it(tmp_path, seams,
                                                                                                 capsys):
    """Each change outlasting its test fails that test, by the registry and the entry or binding it changed, at its
    tear-down (its call passed), and is put back: the test after a leak registers the name for another project. A
    registration inside the seam, and a change a test undoes itself, fail nothing. The summary names when each was
    seen."""
    before = rg.snapshot()
    code, outcomes = _run(tmp_path, LEAKS)
    assert code == pytest.ExitCode.TESTS_FAILED
    assert all(call == "passed" for call, _ in outcomes.values())
    tuple_was = f"was {BUILT_IN!r}"
    assert _failed(outcomes) == {
        "test_registers_a_kind_outside_the_seam": [
            f"  kilearn_run.recipe.SIGNAL_KINDS: {(*BUILT_IN, 'toy_pg')!r}, {tuple_was}",
            "  kilearn_run.recipe._SIGNAL_KINDS: 'toy_pg' added ('a-project')",
            "  kilearn_run.recipe._TRAINS_ON: 'toy_pg' added ('its rounds')"],
        "test_registers_an_environment_outside_the_seam": [
            "  kilearn_run.envs.ENVIRONMENTS: 'toy-env' added (<environment toy-env>)",
            "  kilearn_run.envs._BY: 'toy-env' added ('a-project')"],
        "test_registers_a_provider_outside_the_seam": [
            "  kilearn_cloud._PROVIDERS: 'toy-cloud' added ('s3')",
            "  kilearn_cloud._REGISTERED_PROVIDERS: 'toy-cloud' added ('a-project')"],
        "test_leaves_two_registries_changed": [
            "  kilearn_run.envs.ENVIRONMENTS: 'toy-env' added (<environment toy-env>)",
            "  kilearn_run.envs._BY: 'toy-env' added ('a-project')",
            f"  kilearn_run.recipe.SIGNAL_KINDS: {(*BUILT_IN, 'bound_pg')!r}, {tuple_was}"],
        "test_changes_who_added_a_kind": ["  kilearn_run.recipe._SIGNAL_KINDS: 'ce' is 'a-project', was 'kilearn-run'"],
        "test_removes_what_a_kind_trains_on": ["  kilearn_run.recipe._TRAINS_ON: 'closed_set' removed"],
        "test_changes_a_provider_s_scheme": ["  kilearn_cloud._PROVIDERS: 's3' is 'gs', was 's3'"]}
    texts = {name: text for name, (_, text) in outcomes.items() if text}
    assert all("put them back as they were before this test" in text for text in texts.values())
    named = {name: text.splitlines()[0] for name, text in texts.items()}
    assert named["test_registers_a_kind_outside_the_seam"].startswith(
        "This test left kilearn-run's signal kinds changed (its set-up to its tear-down)")
    assert named["test_registers_a_provider_outside_the_seam"].startswith(
        "This test left kilearn-cloud's providers changed")
    assert named["test_leaves_two_registries_changed"].startswith(
        "This test left kilearn-run's environments and kilearn-run's signal kinds changed")
    assert "kilearn-run's environments inside `with kilearn_run.testing.isolated_environments():`" in texts[
        "test_leaves_two_registries_changed"]
    assert "`with kilearn_cloud.testing.isolated_providers():`" in texts["test_changes_a_provider_s_scheme"]
    assert rg.changes(before, rg.snapshot()) == []
    summary = _summary(capsys.readouterr().out)
    assert "against each registry's baseline:\n  (as they were: each change was put back)" in summary
    assert summary.count("seen after ") == 7
    assert "::test_leaves_two_registries_changed: kilearn_run.envs.ENVIRONMENTS" in summary


def test_a_run_that_leaves_the_registries_as_they_were_passes_without_the_summary(tmp_path, seams, capsys):
    """Tests that read the registries, or register inside their seams, fail nothing, and the run has no summary."""
    source = ('def test_reads():\n    assert rc.signal_kinds() and envs.registered() and kilearn_cloud.providers()\n\n'
              'def test_in_the_seams():\n'
              '    with isolated_signal_kinds(), isolated_environments(), isolated_providers(), isolated_site():\n'
              '        rc.register_signal_kind("seam_pg", by="a-project")\n'
              '        kilearn_cloud.register_provider("seam-cloud", artifact_scheme="gs", by="a-project")\n'
              '        site.register(site.Site(name="a-project"))\n')
    code, outcomes = _run(tmp_path, source)
    assert code == pytest.ExitCode.OK
    assert outcomes == {"test_reads": ("passed", None), "test_in_the_seams": ("passed", None)}
    assert "registries were left changed" not in capsys.readouterr().out


IN_NO_TEST = '''
import pytest

rc.register_signal_kind("collected_pg", by="a-project")  # as a project's module registers its kinds when imported
kilearn_cloud.register_provider("collected-cloud", artifact_scheme="s3", by="a-project")
site.register(site.Site(name="a-collected-project"))

@pytest.fixture
def leaves_a_provider_and_fails():
    yield
    kilearn_cloud.register_provider("torn-cloud", artifact_scheme="s3", by="a-project")
    raise RuntimeError("a tear-down of its own that fails")

def test_first():
    pass

def test_whose_tear_down_fails_too(leaves_a_provider_and_fails):
    pass

def test_last():
    assert "collected_pg" in rc.signal_kinds() and "collected-cloud" in kilearn_cloud.providers()
    assert "torn-cloud" not in kilearn_cloud.providers() and site.current().name == "a-collected-project"
'''


def test_a_registration_while_collecting_blames_no_test_and_fails_the_run(tmp_path, seams, capsys):
    """Kinds, providers and a site registered while the tests are collected (their modules were loaded before) fail no
    test, not even the first, are not put back, and fail the run; the summary names the file that was being collected.
    A tear-down that fails after registering keeps its own error, and its provider is put back all the same."""
    code, outcomes = _run(tmp_path, IN_NO_TEST)
    assert code == pytest.ExitCode.TESTS_FAILED
    assert outcomes["test_first"] == ("passed", None) and outcomes["test_last"] == ("passed", None)
    call, error = outcomes["test_whose_tear_down_fails_too"]
    assert call == "passed" and "RuntimeError: a tear-down of its own that fails" in error
    assert "were left changed" not in error
    assert "collected_pg" in rc.signal_kinds() and "torn-cloud" not in cloud.providers()  # the seams take them out
    assert site.current() == site.Site(name="a-collected-project")
    summary = _summary(capsys.readouterr().out)
    assert "against each registry's baseline:\n  kilearn_cloud._PROVIDERS: 'collected-cloud' added ('s3')" in summary
    assert "  kilearn_run.recipe._SIGNAL_KINDS: 'collected_pg' added ('a-project')" in summary
    assert f"  kilearn_run.site._SITE: {[site.Site(name='a-collected-project')]!r}, was []" in summary
    collected = next(line for line in summary.splitlines() if line.startswith("seen after collecting "))
    assert collected.split(":", 1)[0].endswith(".py, in no test") and "'collected-cloud' added" in collected
    assert not [line for line in summary.splitlines() if line.startswith("seen before ")]  # once, after collecting
    assert "::test_whose_tear_down_fails_too: " in summary and "'torn-cloud' added" in summary
    assert "kilearn-cloud's providers inside `with kilearn_cloud.testing.isolated_providers():`" in summary


class RegistersAtTheEnd:
    @pytest.hookimpl(tryfirst=True)
    def pytest_sessionfinish(self, session):
        envs.register(types.SimpleNamespace(**{**dict.fromkeys(envs.REQUIRED), "NAME": "late-env"}), by="a-project")


def test_a_registration_no_tests_check_saw_still_fails_the_run(tmp_path, seams, capsys):
    """An environment registered after the last test's check (here, by a plugin at the session's end) fails no test,
    and fails the run."""
    code, outcomes = _run(tmp_path, "def test_reads():\n    pass\n", RegistersAtTheEnd())
    assert outcomes == {"test_reads": ("passed", None)} and code == pytest.ExitCode.TESTS_FAILED
    assert "kilearn_run.envs._BY: 'late-env' added ('a-project')" in _summary(capsys.readouterr().out)


LASTS = '''
def test_registers_outside_the_seams():
    rc.register_signal_kind("toy_pg", by="a-project")
    kilearn_cloud.register_provider("toy-cloud", artifact_scheme="s3", by="a-project")
    site.register(site.Site(name="a-project"))

def test_after_the_leak():
    assert "toy_pg" in rc.signal_kinds() and "toy-cloud" in kilearn_cloud.providers()
    assert site.current().name == "a-project"
'''


@pytest.mark.parametrize("name", [rg.NAME, rg.ALIAS])
def test_negative_control_a_run_that_blocks_the_guard_by_either_name_fails_no_leak(tmp_path, seams, capsys, name):
    """`-p no:kilearn-registry-guard`, or #78's `-p no:kilearn-signal-kind-guard`, registers none: a test that leaves
    a registry changed passes, as every test did before the guard, and the change lasts into the tests after it and
    past the run."""
    code, outcomes = _run(tmp_path, LASTS, args=("-p", "no:" + name))
    assert code == pytest.ExitCode.OK and all(outcome == ("passed", None) for outcome in outcomes.values())
    assert rc.signal_kinds()["toy_pg"] == "a-project" and rc.SIGNAL_KINDS[-1] == "toy_pg"
    assert cloud.providers()["toy-cloud"] == {"artifact_scheme": "s3", "by": "a-project"}
    assert site.current() == site.Site(name="a-project")
    assert "registries were left changed" not in capsys.readouterr().out


SITES = '''
import pytest

REGISTRY = site._SITE  # the list as collected


@pytest.fixture
def a_site_of_its_own():
    with isolated_site():
        site.register(site.Site(name="a-project"))
        yield site.current()


@pytest.fixture(scope="module")
def a_site_for_the_module():
    with isolated_site():
        site.register(site.Site(name="a-module-project"))
        yield site.current()


def test_registers_a_site_outside_the_seam():
    site.register(site.Site(name="a-project"))

def test_after_the_leak():
    assert site.current() is None and site._SITE is REGISTRY
    site.register(site.Site(name="another-project"))  # refused had the leak lasted
    REGISTRY.clear()

def test_registers_inside_the_seam():
    with isolated_site():
        site.register(site.Site(name="another-project"))

def test_in_a_fixture_of_its_own(a_site_of_its_own):
    site.register(site.Site(name="a-project"))  # the same project again: replaced, inside the fixture's block
    assert site.current() is not a_site_of_its_own and site.current() == a_site_of_its_own

def test_first_under_a_fixture_of_the_module(a_site_for_the_module):
    assert site.current() is a_site_for_the_module

def test_second_under_a_fixture_of_the_module(a_site_for_the_module):
    assert site.current() is None and site._SITE is REGISTRY
'''


def test_a_site_left_registered_fails_its_test_and_the_guard_empties_the_same_list(tmp_path, seams, capsys):
    """kilearn-run's site is a list, compared whole. A site a test registers outside `isolated_site()` fails that test
    at its tear-down, naming the site, and the guard puts back what the list held in the list itself, so the test
    after it may register another project's (`register` refuses one while a site is there). A site registered inside
    the seam, in the test or in a fixture of its own, fails nothing. A fixture of a module's that registers, even
    inside the seam, is blamed on its first test, and its site is gone for the next: the guard put the list back."""
    registry = site._SITE
    code, outcomes = _run(tmp_path, SITES)
    assert code == pytest.ExitCode.TESTS_FAILED
    assert all(call == "passed" for call, _ in outcomes.values()) and len(outcomes) == 6
    assert _failed(outcomes) == {
        "test_registers_a_site_outside_the_seam": [
            f"  kilearn_run.site._SITE: {[site.Site(name='a-project')]!r}, was []"],
        "test_first_under_a_fixture_of_the_module": [
            f"  kilearn_run.site._SITE: {[site.Site(name='a-module-project')]!r}, was []"]}
    text = outcomes["test_registers_a_site_outside_the_seam"][1]
    assert text.startswith("This test left kilearn-run's site changed (its set-up to its tear-down)")
    assert "A test registers kilearn-run's site inside `with kilearn_run.testing.isolated_site():`" in text
    assert site._SITE is registry and registry == []
    summary = _summary(capsys.readouterr().out)
    assert "against each registry's baseline:\n  (as they were: each change was put back)" in summary
    assert summary.count("seen after ") == 2


FIRST_LOADED = '''
from a_project import registry, registers

def test_loads_the_registry_and_registers():
    sys.modules["a_project.registry"] = registry
    registry.TABLE["first"] = "a-project"

def test_registers_again():
    registry.TABLE["second"] = "a-project"

def test_loads_a_module_that_registers_when_imported():
    sys.modules["a_project.registers"] = registers
    registry.TABLE["at_import"] = "a-project"

def test_after():
    assert registry.TABLE == {"first": "a-project", "at_import": "a-project"}
'''


def test_a_registry_is_compared_from_the_first_check_that_finds_its_module_loaded(tmp_path, seams, monkeypatch,
                                                                                    capsys):
    """The guard imports no registry: one whose module a test loads is compared from the check after that test, which
    takes what it finds as its baseline (the test's own registration among it). A module listed as registering into
    another's tables when imported moves that registry's baseline, at the check that first finds it loaded."""
    registry, registers = types.ModuleType("a_project.registry"), types.ModuleType("a_project.registers")
    registry.TABLE = {}
    package = types.ModuleType("a_project")
    package.registry, package.registers = registry, registers
    monkeypatch.setitem(sys.modules, "a_project", package)
    monkeypatch.setattr(rg, "REGISTRIES", (*rg.REGISTRIES, ("a_project.registry", ("TABLE",), "a project's table",
                                                             "a_project.isolated()")))
    monkeypatch.setitem(rg.AT_IMPORT, "a_project.registers", "a_project.registry")
    try:
        code, outcomes = _run(tmp_path, FIRST_LOADED)
    finally:
        for name in ("a_project.registry", "a_project.registers"):
            sys.modules.pop(name, None)
    assert code == pytest.ExitCode.TESTS_FAILED
    assert _failed(outcomes) == {"test_registers_again": ["  a_project.registry.TABLE: 'second' added ('a-project')"]}
    assert all(call == "passed" for call, _ in outcomes.values())
    summary = _summary(capsys.readouterr().out)
    assert "a project's table inside `with a_project.isolated():`" in summary
    assert "against each registry's baseline:\n  (as they were: each change was put back)" in summary


def test_the_guard_compares_each_binding_the_seam_puts_back(monkeypatch, seams):
    """The bindings the guard compares and puts back are the seam's: every module of kilearn-run that binds
    SIGNAL_KINDS. Here a module of kilearn-run stands for recipe's split registry, holding the package's tuple as a
    re-export does. A block inside the seam that registers a kind and rebinds that module's tuple leaves no change the
    guard sees; the same rebinding outside the seam is one, and the guard puts back the tuple it held. A module outside
    kilearn-run is not the seam's, nor the guard's. (test_recipe has the seam put back a module whose tuple differs
    from the package's at entry.)"""
    from kilearn_run.testing import isolated_signal_kinds

    split = types.ModuleType("kilearn_run.recipe._split_kinds")
    split.SIGNAL_KINDS = held = rc.SIGNAL_KINDS
    monkeypatch.setitem(sys.modules, split.__name__, split)
    outside = types.ModuleType("a_project.kinds")
    outside.SIGNAL_KINDS = rc.SIGNAL_KINDS
    monkeypatch.setitem(sys.modules, outside.__name__, outside)
    before = rg.snapshot()
    assert before[f"{split.__name__}.SIGNAL_KINDS"] is held and f"{outside.__name__}.SIGNAL_KINDS" not in before
    with isolated_signal_kinds():
        rc.register_signal_kind("seam_pg", by="a-project")
        split.SIGNAL_KINDS = (*held, "seam_pg")
    assert rg.changes(before, rg.snapshot()) == [] and split.SIGNAL_KINDS is held
    split.SIGNAL_KINDS = leaked = (*held, "leaked_pg")
    assert rg.changes(before, rg.snapshot()) == [f"{split.__name__}.SIGNAL_KINDS: {leaked!r}, was {held!r}"]
    rg.put_back(before)
    assert split.SIGNAL_KINDS is held and rg.changes(before, rg.snapshot()) == []


def test_an_entry_equal_to_the_one_before_but_read_otherwise_is_a_change():
    """An entry is unchanged while it is the same object, or one of its type equal to it that reads the same. Two
    contracts whose two-bit schemes differ only in a field equality leaves out are two definitions
    (`params._same_definition`): their reprs differ, and the guard names it. Nested tables are compared entry by entry,
    each under its key."""

    class Scheme:
        def __init__(self, block):
            self.block = block

        def __eq__(self, other):
            return type(other) is Scheme  # the block left out, as w2.Scheme's dense_block is

        def __repr__(self):
            return f"Scheme(block={self.block})"

    same = {"t.A": {"x": Scheme(1)}}
    assert rg.changes(same, {"t.A": {"x": Scheme(1)}}) == []  # equal and read the same: an equal entry set anew
    assert rg.changes(same, {"t.A": {"x": Scheme(2)}}) == ["t.A: 'x' is Scheme(block=2), was Scheme(block=1)"]
    assert rg.changes(same, {"t.A": {"x": "Scheme(block=1)"}}) == ["t.A: 'x' is 'Scheme(block=1)', was Scheme(block=1)"]
    nested = {"t.R": {"declarations": {}, "extensions": {"Toy": {"ignored": {"k": "a"}}}}}
    assert rg.changes(nested, {"t.R": {"declarations": {"Toy": "b"}, "extensions": {"Toy": {"ignored": {}}}}}) == [
        "t.R['declarations']: 'Toy' added ('b')", "t.R['extensions']['Toy']['ignored']: 'k' removed"]


IN_A_PROCESS = r'''
import importlib
import importlib.util
import json
import pkgutil
import sys
from pathlib import Path


def load(path):
    spec = importlib.util.spec_from_file_location(path.rsplit("/", 1)[-1][:-3], path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def names(package):
    """public_api's module_names for one package, read from the folders: pkgutil.walk_packages imports packages."""
    found = [package]

    def walk(folder, prefix):
        for info in pkgutil.iter_modules([str(folder)]):
            if f"{prefix}{info.name}" not in api.EXAMPLES:
                found.append(f"{prefix}{info.name}")
                if info.ispkg:
                    walk(folder / info.name, f"{prefix}{info.name}.")

    walk(Path(importlib.util.find_spec(package).origin).parent, f"{package}.")
    return found


rg, api = load(sys.argv[1]), load(sys.argv[2])
out = {}
modules = sorted(name for package in api.PACKAGES for name in names(package))

# Every module of the three packages, one import at a time, each followed by a check, as a run's checks follow its
# files: one guard as it is, one without AT_IMPORT.
guard, unlisted = rg.RegistryGuard(), rg.RegistryGuard()
listed = dict(rg.AT_IMPORT)
for name in modules:
    importlib.import_module(name)
    guard._check(f"after importing {name}")
    rg.AT_IMPORT = {}
    unlisted._check(f"after importing {name}")
    rg.AT_IMPORT = listed
out["imports"] = [found[:2] for found in guard.found]
out["unlisted"] = [found[:2] for found in unlisted.found]
out["compared"] = sorted(guard.start)
out["every module"] = modules == api.module_names()

import torch
from kilearn import onboard, testing
from kilearn import params as kp
from kilearn import spec as ks


def case(name, seam, register):
    before = rg.snapshot()
    with seam():
        register()
        inside = rg.changes(before, rg.snapshot())
    after = rg.changes(before, rg.snapshot())
    register()
    leaked = rg.changes(before, rg.snapshot())
    rg.put_back(before)
    out[name] = {"inside": inside, "after": after, "leaked": leaked, "back": rg.changes(before, rg.snapshot())}


def declare():
    onboard.register("ToyForCausalLM", onboard.Declaration(), by="a-project")
    onboard.extend("ToyForCausalLM", by="a-project", ignored={"toy_key": "nothing reads it"})


case("onboard", testing.isolated_onboarding, declare)
case("contracts", testing.isolated_contracts,
     lambda: kp.register_contract("toy-fp32", kp.Contract(torch.float32, None), by="a-project"))
case("spec", lambda: testing.restored(ks.TYPES, ks.SIGNALS, ks.STREAMS, ks.REGISTERED),
     lambda: ks.register_stream("toy_rows", made_by="a toy's rows", by="a-project"))
with open(sys.argv[3], "w", encoding="utf-8") as f:
    json.dump(out, f)
'''


@pytest.fixture(scope="module")
def in_a_process(tmp_path_factory):
    """What the guard sees in a process of its own, with torch: every module of the three packages imported under it,
    and kilearn's three registries written inside and outside their seams."""
    pytest.importorskip("kilearn")
    out = tmp_path_factory.mktemp("in-a-process") / "out.json"
    done = subprocess.run([sys.executable, "-c", IN_A_PROCESS, str(ROOT / "tools" / "registry_guard.py"),
                           str(ROOT / "tools" / "public_api.py"), str(out)], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(out.read_text(encoding="utf-8"))


def test_no_module_of_the_packages_registers_when_imported_but_those_the_guard_lists(in_a_process):
    """Imported one at a time, each with a check after it, no module of kilearn, kilearn-cloud or kilearn-run changes
    a registry whose module was loaded before it, but kilearn-run's signals, which register the pair and soft signals
    into kilearn.spec: without AT_IMPORT, the guard would take them for a leak. Every table REGISTRIES names is a dict
    or a list of its module, and is compared: kilearn-run's site among them, which no module registers when imported
    (a spawned replica registers the one it was given when it starts)."""
    assert in_a_process["every module"] and in_a_process["imports"] == []
    [(when, lines)] = in_a_process["unlisted"]
    assert when.startswith("after importing kilearn_run") and all(line.startswith("kilearn.spec.") for line in lines)
    assert {"kilearn.spec.STREAMS: 'pairs' added", "kilearn.spec.SIGNALS: 'PairPreference' added"} <= {
        line.split(" (")[0] for line in lines}
    assert {f"{module}.{table}" for module, tables, _, _ in rg.REGISTRIES for table in tables} <= set(
        in_a_process["compared"])


@pytest.mark.parametrize("registry, lines", [
    ("onboard", ["kilearn.onboard.DECLARATIONS: 'ToyForCausalLM' added (Declaration(",
                 "kilearn.onboard.REGISTERED['declarations']: 'ToyForCausalLM' added ('a-project')",
                 "kilearn.onboard.REGISTERED['extensions']: 'ToyForCausalLM' added "
                 "({'ignored': {'toy_key': 'a-project'}})"]),
    ("contracts", ["kilearn.params.CONTRACTS: 'toy-fp32' added (Contract(",
                   "kilearn.params.REGISTERED_CONTRACTS: 'toy-fp32' added ('a-project')"]),
    ("spec", ["kilearn.spec.REGISTERED['streams']: 'toy_rows' added ('a-project')",
              "kilearn.spec.STREAMS: 'toy_rows' added (\"a toy's rows\")"]),
])
def test_kilearn_s_registries_are_compared_where_their_seams_put_them_back(in_a_process, registry, lines):
    """A registration inside the registry's seam (onboard's, the contracts', `restored` over spec's four tables) is
    seen inside the block and gone after it; the same registration outside is a change, by entry and by nested key,
    and the guard puts it back."""
    seen = in_a_process[registry]
    assert seen["after"] == [] and seen["back"] == []
    assert seen["inside"] == seen["leaked"] and len(seen["leaked"]) == len(lines)
    assert all(line.startswith(start) for line, start in zip(seen["leaked"], lines))


def test_the_guard_imports_none_of_the_packages():
    """Its imports are the standard library's `sys` and pytest: a run loads no registry's module, torch or package
    because of it (kilearn's modules import torch)."""
    tree = ast.parse((ROOT / "tools" / "registry_guard.py").read_text(encoding="utf-8"))
    imported = {alias.name for node in tree.body if isinstance(node, ast.Import) for alias in node.names}
    imported |= {node.module for node in tree.body if isinstance(node, ast.ImportFrom)}
    assert imported == {"__future__", "sys", "pytest"}
    assert not [node for node in ast.walk(tree) if isinstance(node, ast.Call) and "import" in ast.unparse(node.func)]


@pytest.mark.parametrize("path", ["kilearn/tests/test_closed_set.py", "run/tests/test_hashing.py",
                                  "cloud/tests/test_providers.py"])
def test_a_run_of_one_suite_alone_is_guarded_by_the_suites_own_conftest(path):
    """A run of one suite's test file takes the suite's directory as its root (its pyproject.toml) and never loads the
    root conftest: the suite's conftest registers the guard."""
    suite = path.split("/")[0]
    command = [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", "--trace-config"]
    out = subprocess.run([*command, path], cwd=ROOT, capture_output=True, text=True).stdout
    assert f"PLUGIN registered: <module 'conftest' from '{ROOT / suite / 'tests' / 'conftest.py'}'>" in out
    assert f"from '{ROOT / 'conftest.py'}'" not in out
    assert "PLUGIN registered: <registry_guard.RegistryGuard object" in out


def test_a_run_of_kilearn_clouds_suite_alone_loads_neither_kilearn_nor_torch():
    """kilearn-cloud depends only on jsonschema, and its suite, guarded, loads no more."""
    script = ("import sys, pytest\ncode = pytest.main(['-q', '-p', 'no:cacheprovider', 'cloud/tests'])\n"
              "loaded = {name.split('.')[0] for name in sys.modules}\n"
              "print(int(code), sorted({'torch', 'kilearn', 'kilearn_run'} & loaded))")
    out = subprocess.run([sys.executable, "-c", script], cwd=ROOT, capture_output=True, text=True).stdout
    assert out.splitlines()[-1] == "0 []", out[-2000:]


def test_the_guard_of_this_run_took_each_registry_s_baseline_from_its_module_as_loaded(request):
    """This run's guard (the root conftest's) took each light registry's baseline when it first found its module
    loaded: kilearn-run's built-in kinds and the one binding of their tuple, its toy environment, no site,
    kilearn-cloud's own providers."""
    guard = request.config.pluginmanager.get_plugin(rg.NAME)
    assert type(guard).__name__ == "RegistryGuard"
    assert guard.start["kilearn_run.recipe._SIGNAL_KINDS"] == dict.fromkeys(BUILT_IN, "kilearn-run")
    assert [k for k in guard.start if k.endswith(".SIGNAL_KINDS")] == ["kilearn_run.recipe.SIGNAL_KINDS"]
    assert guard.start["kilearn_run.recipe.SIGNAL_KINDS"] == BUILT_IN
    assert guard.start["kilearn_run.envs._BY"] == ENVIRONMENTS
    assert guard.start["kilearn_run.site._SITE"] == []
    assert guard.start["kilearn_cloud._PROVIDERS"] == PROVIDERS
    assert guard.start["kilearn_cloud._REGISTERED_PROVIDERS"] == {}
