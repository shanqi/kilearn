"""T0: contracts and support records an installed package contributes through the `kilearn.contracts` entry point
(kilearn/contributions.py, the onboarding spec). A program kilearn runs, such as one of its command lines, imports
nothing of the package that defines a contract; the entry point is how the definition and its records reach it.
The registry's rules hold for what is contributed, every contribution names its source, a contributed directory never
shadows kilearn's records or the directory asked for, and nothing that fails to load is skipped."""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import shutil
import subprocess
import sys
import textwrap
import threading
import time

import pytest
import torch
from transformers import AutoModelForCausalLM

from kilearn import contributions
from kilearn import loop
from kilearn import model as km
from kilearn import onboard
from kilearn import params as kp
from kilearn.contributions import Contribution, ContributionError
from kilearn.testing import isolated_contracts, isolated_onboarding, kilearn_records, patched, tiny_config

pytestmark = pytest.mark.t0

NAME = "example-fp32-bf16"  # fp32 masters, bf16 products, no islands narrowed: a contract kilearn does not define
EXAMPLE = kp.Contract(torch.float32, torch.bfloat16)
QWEN = "Qwen3_5ForCausalLM"
SOURCE = "example-studies 0.1 (kilearn.contracts entry point studies)"


class _Distribution:
    def __init__(self, name):
        self.name, self.version = name, "0.1"


class _EntryPoint:
    """An installed package's entry point as importlib.metadata gives it: a name, a value, its distribution, load()."""

    def __init__(self, given, name="studies", distribution="example-studies"):
        self.name, self.value, self.dist, self._given = name, f"example_studies:{name}", _Distribution(distribution), given

    def load(self):
        if isinstance(self._given, BaseException):
            raise self._given
        return self._given


@contextlib.contextmanager
def installed(*entry_points):
    """Inside the block the group's installed entry points are `entry_points` and nothing is loaded yet, as in a
    process that has just started; after it the loader holds what it held before. `_LOADED` is patched in the module
    `loaded()` reads it from: a load binds it anew there, so a copy bound elsewhere (a re-export, after a split of the
    module) keeps the value it was imported with, and once anything has loaded a patch found through it would miss."""
    loader = sys.modules[contributions.loaded.__module__]
    with patched(loader, _LOADED=None), patched(contributions, _RECORDS=[], _entry_points=lambda: list(entry_points)):
        yield


@pytest.fixture(autouse=True)
def fresh():
    """Each test starts from kilearn's own tables, nothing installed and nothing loaded, and leaves no definition
    behind."""
    with isolated_contracts(), installed():
        yield


def _checkpoint(path):
    torch.manual_seed(0)
    AutoModelForCausalLM.from_config(tiny_config()).save_pretrained(path)
    return path


def _gated(tmp_path, contract=EXAMPLE):
    """A records directory holding the tiny model's record under NAME, gated with NAME defined as `contract`."""
    kp.CONTRACTS[NAME], kp.REGISTERED_CONTRACTS[NAME] = contract, SOURCE
    records = tmp_path / "contributed"
    with installed():  # what the gate loads (nothing is installed) is gone after it: the test installs its package next
        assert onboard.gate(_checkpoint(tmp_path / "checkpoint"), NAME, source="test", records=records)["passed"]
    del kp.CONTRACTS[NAME], kp.REGISTERED_CONTRACTS[NAME]
    return records


def test_a_block_loads_what_it_installs_and_leaves_the_loader_as_it_found_it(tmp_path):
    """`installed`, the seam every test here runs in. In a process that has loaded already, a block loads the entry
    points it was given; after it the loader holds the very objects it held before, and the records directories it
    held were not written into. The contracts the block registered are `isolated_contracts`' to put back."""
    loader = sys.modules[contributions.loaded.__module__]
    assert contributions.load() == []  # `fresh`'s block: nothing installed, and now loaded
    held = loader._LOADED, loader._RECORDS, loader._entry_points
    with installed(_EntryPoint(Contribution({NAME: EXAMPLE}, records=tmp_path))):
        assert contributions.records() == [tmp_path] and [e["source"] for e in contributions.loaded()] == [SOURCE]
    assert loader._LOADED is held[0] and loader._RECORDS is held[1] and loader._entry_points is held[2]
    assert held[1] == [] and contributions.records() == [] and contributions.loaded() == []
    assert kp.registered_contracts() == {NAME: SOURCE}


def test_a_package_contributes_a_contract_and_the_records_gated_under_it(tmp_path):
    """Without the package, the name is unknown and no record admits it. With it installed, the first lookup of the
    name loads the contribution: the contract is registered under the package's name, version and entry point,
    `require()` finds the record in the contributed directory, and a run started on it keeps what was contributed."""
    records = _gated(tmp_path)
    model = km.build(tiny_config(), seed=0)
    with pytest.raises(ValueError, match="unknown precision contract"):
        kp.contract(NAME)
    with pytest.raises(onboard.NotOnboarded, match="no support record"):
        onboard.require(model, NAME)

    with installed(_EntryPoint(lambda: Contribution({NAME: EXAMPLE}, records=records))):
        assert kp.contract(NAME) == EXAMPLE
        assert kp.registered_contracts() == {NAME: SOURCE}
        assert onboard.record_dirs() == [onboard.RECORDS, records]
        assert onboard.require(model, NAME)["passed"]
        assert contributions.loaded() == [{"source": SOURCE, "distribution": "example-studies", "version": "0.1",
                                           "entry_point": "studies", "contracts": [NAME], "records": str(records)}]
        run = loop.start(model, kp.Full(), NAME, torch.optim.AdamW(model.parameters(), lr=1e-3))
        assert run.contributions == contributions.loaded() and run.admission["passed"]


def test_a_contributed_contracts_definition_is_what_its_records_hold_before_anything_else_loads_it():
    """`contract_entry`, the definition a record must hold, asked first in a process: the name is the package's, so it
    is the package's definition, not None as for kilearn's own contracts."""
    with installed(_EntryPoint(Contribution({NAME: EXAMPLE}))):
        assert onboard.contract_entry(NAME) == {"master": "torch.float32", "compute": "torch.bfloat16",
                                                "narrow": False, "w2": None, "tables": None}
        assert onboard.contract_entry("fp32") is None


def test_a_contribution_never_takes_a_name_kilearn_defines():
    """A contributed contract under one of kilearn's names is refused with the package named, and kilearn's own definition
    stands; so is a name a second package already defined otherwise."""
    with installed(_EntryPoint(Contribution({"fp32": EXAMPLE}))):
        with pytest.raises(ContributionError,
                           match=r"example-studies 0\.1 .*'fp32' is refused.*kilearn's own contracts"):
            contributions.load()
        assert kp.CONTRACTS["fp32"] == kp.Contract(torch.float32, None) and kp.registered_contracts() == {}

    other = kp.Contract(torch.float32, torch.bfloat16, narrow=True)
    with installed(_EntryPoint(Contribution({NAME: EXAMPLE})),
                   _EntryPoint(Contribution({NAME: other}), name="more", distribution="other-studies")):
        with pytest.raises(ContributionError, match=f"other-studies 0.1 .*'{NAME}' is refused.*already defined by "
                                                    f"example-studies"):
            contributions.load()


@pytest.mark.parametrize("given,message", [
    (ImportError("no module named example_studies"), "failed to load: ImportError: no module named example_studies"),
    (lambda: (_ for _ in ()).throw(RuntimeError("broken")), "failed to load: RuntimeError: broken"),
    ({NAME: EXAMPLE}, "gives dict, not a kilearn.contributions.Contribution"),
    (Contribution(records="/nonexistent/kilearn-records"), "records directory /nonexistent/kilearn-records is not a directory"),
    (Contribution(contracts=[NAME]), "its contracts are not a mapping of names to contracts"),
    (Contribution(records=3), "its records directory is not a path: 3"),
    # relative: read from wherever the process started, so it would load in one folder and stop kilearn in another
    (Contribution(records="records"), "its records directory records is not an absolute path"),
])
def test_an_entry_point_that_cannot_be_used_stops_kilearn_loudly_and_every_time(given, message):
    """Nothing is skipped: the error names the package and the entry point, the lookup that started the load fails
    with it, and a later lookup loads again and fails again rather than going on without the package."""
    with installed(_EntryPoint(given)):
        for _ in range(2):
            with pytest.raises(ContributionError, match=f"example-studies 0.1 \\(kilearn.contracts entry point "
                                                        f"studies\\).*{message}"):
                kp.contract(NAME)
        assert contributions.loaded() == []


def test_the_directory_asked_for_and_kilearns_own_come_before_a_contributed_one(tmp_path):
    """A contributed directory holding a record that fails for a contract kilearn has a record of its own: kilearn's own
    record is the one checked. Given a directory, `require()` checks its record first, and looks in the contributed
    one only where the given one has none."""
    contributed = tmp_path / "contributed"
    contributed.mkdir()
    name = f"{QWEN}.fp32.json"
    failing = json.loads(onboard.record_path(QWEN, "fp32").read_text(encoding="utf-8"))
    failing["passed"] = False
    (contributed / name).write_text(json.dumps(failing), encoding="utf-8")
    model = km.build(tiny_config(), seed=0)
    with installed(_EntryPoint(Contribution(records=contributed))):
        assert onboard.record_dirs() == [onboard.RECORDS, contributed]
        assert onboard.require(model, "fp32")["passed"]  # kilearn's own record, not the contributed one
        asked = tmp_path / "asked"
        asked.mkdir()
        shutil.copy(onboard.record_path(QWEN, "fp32"), asked / name)
        assert onboard.record_dirs(asked) == [asked, contributed]
        assert onboard.require(model, "fp32", records=asked)["passed"]
        (asked / name).unlink()  # the directory asked for has none: the contributed one is looked in, and refuses
        with pytest.raises(onboard.NotOnboarded, match="failed onboarding gates"):
            onboard.require(model, "fp32", records=asked)


def test_a_record_under_a_contributed_contract_is_refused_under_another_definition(tmp_path):
    """The record holds the contract's definition when it was gated: installed again with another definition under
    the same name, the package's record no longer admits."""
    records = _gated(tmp_path)
    model = km.build(tiny_config(), seed=0)
    with installed(_EntryPoint(Contribution({NAME: EXAMPLE}, records=records))):
        assert onboard.require(model, NAME)["passed"]
    del kp.CONTRACTS[NAME]  # as in a process that has loaded nothing yet; `fresh` puts the tables back
    kp.REGISTERED_CONTRACTS.clear()
    narrow = kp.Contract(torch.float32, torch.bfloat16, narrow=True)
    with installed(_EntryPoint(Contribution({NAME: narrow}, records=records))):
        with pytest.raises(onboard.NotOnboarded, match=f"contract '{NAME}' is not defined as it was"):
            onboard.require(model, NAME)


def test_kilearns_gate_command_writes_a_contributed_contracts_record_only_where_it_is_told(tmp_path, monkeypatch, capsys):
    """kilearn's onboarding command gates into kilearn's own folder by default. For a contract a package contributes that
    would put a record where `require()` reads it before the package's own, so the command refuses without
    `--records`, and with it writes there and nowhere in kilearn's folder. kilearn's own contracts are gated as before."""
    from kilearn.cli import onboard as command

    kilearns = tmp_path / "kilearns-folder"
    with kilearn_records(kilearns), installed(_EntryPoint(Contribution({NAME: EXAMPLE}))):
        monkeypatch.setattr(sys, "argv", ["onboard", "--tiny", "--precision", NAME])
        with pytest.raises(SystemExit) as refused:
            command.main()
        assert refused.value.code == 2 and "give --records" in capsys.readouterr().err and not kilearns.exists()
        monkeypatch.setattr(sys, "argv", ["onboard", "--tiny", "--precision", NAME, "--records", str(tmp_path / "its")])
        assert command.main() == 0
        assert (tmp_path / "its" / f"{QWEN}.{NAME}.json").exists() and not kilearns.exists()
        monkeypatch.setattr(sys, "argv", ["onboard", "--tiny", "--precision", "fp32"])  # control: kilearn's own contract
        assert command.main() == 0 and (kilearns / f"{QWEN}.fp32.json").exists()


def test_a_distribution_installed_in_an_environment_contributes_through_its_entry_point(tmp_path):
    """A real distribution, found by importlib.metadata on the path of a fresh process: its `entry_points.txt`
    declares the group, and the process resolves the contract, names the distribution as its source and admits the
    model through the distribution's records. The same process without the distribution on its path does not."""
    site = tmp_path / "site"
    package = site / "example_studies"
    package.mkdir(parents=True)
    source = textwrap.dedent(f'''\
        from pathlib import Path
        import torch
        from kilearn import params as kp
        from kilearn.contributions import Contribution

        def contribution():
            return Contribution({{"{NAME}": kp.Contract(torch.float32, torch.bfloat16)}}, records=Path(__file__).parent / "support")
        ''')
    (package / "__init__.py").write_text(source, encoding="utf-8")
    shutil.copytree(_gated(tmp_path), package / "support")
    info = site / "example_studies-0.1.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: example-studies\nVersion: 0.1\n", encoding="utf-8")
    (info / "entry_points.txt").write_text("[kilearn.contracts]\nstudies = example_studies:contribution\n", encoding="utf-8")
    script = textwrap.dedent(f'''\
        import json
        from kilearn import model as km, onboard, params as kp
        from kilearn.testing import tiny_config
        try:
            kp.contract("{NAME}")
        except ValueError as error:
            print(json.dumps({{"unknown": str(error)[:60]}}))
            raise SystemExit(0)
        record = onboard.require(km.build(tiny_config(), seed=0), "{NAME}")
        print(json.dumps({{"registered": kp.registered_contracts(), "passed": record["passed"],
                          "dirs": [str(d) for d in onboard.record_dirs()]}}))
        ''')

    def run(path):
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        if path:
            env["PYTHONPATH"] = str(path)
        done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, env=env, timeout=300)
        assert done.returncode == 0, done.stderr
        return json.loads(done.stdout.strip().splitlines()[-1])

    installed = run(site)
    assert installed["registered"] == {NAME: "example-studies 0.1 (kilearn.contracts entry point studies)"}
    assert installed["passed"] is True and installed["dirs"][1] == str(package / "support")
    without = run(None)
    assert list(without) == ["unknown"] and without["unknown"].startswith(f"unknown precision contract '{NAME}'")


WRAPPER = "Qwen3_5ForConditionalGeneration"  # kilearn's release wrapper of the tiny model's architecture


def _wrapped(path, **keys):
    """The tiny checkpoint behind the release wrapper: its config.json is the wrapper's, the text model's inside it."""
    _checkpoint(path)
    text = json.loads((path / "config.json").read_text(encoding="utf-8"))
    raw = {"architectures": [WRAPPER], "model_type": "qwen3_5", "text_config": text,
           "tie_word_embeddings": text["tie_word_embeddings"], **keys}
    (path / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    return path


def test_a_gate_sees_from_its_start_what_a_contributing_packages_import_declares(tmp_path):
    """A package whose import extends a release wrapper (onboard.extend), gated under its own contract in a process
    that has loaded nothing yet. G0 runs under the extension, so the evidence keeps the wrapper's entry, and once the
    package no longer declares the key, `require()` refuses the record. (Until 2026-12-06 the gate read the wrapper
    before its first lookup of the contract loaded the package: G0 passed under the extension, the evidence kept no
    entry, and the record kept admitting without it.)"""
    def contribution():  # the package's import declares, then gives its contract
        onboard.extend(WRAPPER, ignored={"depth_config": "a modality text training does not load"},
                       by="example.declarations/1")
        return Contribution({NAME: EXAMPLE})

    with isolated_onboarding(), installed(_EntryPoint(contribution)):
        record = onboard.gate(_wrapped(tmp_path / "checkpoint", depth_config={}), NAME, source="wrapped",
                              records=tmp_path / "support")
        evidence = record["evidence"]["wrapped"]
        assert record["passed"] and evidence["gates"]["G0"]["undeclared"] == []
        assert evidence["release"]["name"] == WRAPPER and "depth_config" in evidence["release"]["ignored"]
        model = km.build(tiny_config(), seed=0)
        assert onboard.require(model, NAME, records=tmp_path / "support")["passed"]  # control: as gated, admitted
        entry = onboard.RELEASES[WRAPPER]  # the package's next version no longer declares the key
        onboard.RELEASES[WRAPPER] = dataclasses.replace(
            entry, ignored={k: v for k, v in entry.ignored.items() if k != "depth_config"})
        onboard.REGISTERED["extensions"].pop(WRAPPER)
        with pytest.raises(onboard.NotOnboarded, match="release wrapper a caller declared"):
            onboard.require(model, NAME, records=tmp_path / "support")


def test_resolving_a_checkpoint_loads_the_contributions_first(tmp_path):
    """`resolve()` (and so `g0()`) reads the wrapper as a contributing package's import leaves it, whether or not
    anything loaded the contributions before: the same release gets the same G0 in any order."""
    def contribution():
        onboard.extend(WRAPPER, ignored={"depth_config": "a modality text training does not load"},
                       by="example.declarations/1")
        return Contribution({})

    with isolated_onboarding(), installed(_EntryPoint(contribution)):
        path = _wrapped(tmp_path / "checkpoint", depth_config={})
        assert onboard.resolve(path)[3] == [] and contributions.loaded()[0]["source"] == SOURCE


def test_a_load_that_fails_leaves_no_contract_it_defined():
    """All or nothing: a package that loads, then one that fails. Neither's contract stays defined, so every later
    lookup of either name loads again and fails the same way, not only the lookups that reach the loader."""
    first = _EntryPoint(Contribution({"first-fp32-bf16": EXAMPLE}), name="first", distribution="first-studies")
    broken = _EntryPoint(Contribution({NAME: EXAMPLE}, records="/nonexistent/kilearn-records"))
    with installed(first, broken):
        for name in ("first-fp32-bf16", NAME, "first-fp32-bf16"):
            with pytest.raises(ContributionError, match="is not a directory"):
                kp.contract(name)
            assert {"first-fp32-bf16", NAME}.isdisjoint(kp.CONTRACTS) and kp.registered_contracts() == {}
    with installed(first):  # control: without the broken package both load, and stay
        assert kp.contract("first-fp32-bf16") == EXAMPLE and set(kp.registered_contracts()) == {"first-fp32-bf16"}


def test_a_lookup_from_another_thread_waits_for_a_load_under_way():
    """While one thread loads, a lookup from another waits for it and finds the contract, rather than taking the load
    for done and reporting the name unknown."""
    started, release = threading.Event(), threading.Event()

    def slow():
        started.set()
        release.wait(10)
        return Contribution({NAME: EXAMPLE})

    seen = {}

    def lookup(key):
        try:
            seen[key] = kp.contract(NAME)
        except Exception as error:  # noqa: BLE001 - what the second lookup met is the result
            seen[key] = error

    with installed(_EntryPoint(slow)):
        first = threading.Thread(target=lookup, args=("first",))
        first.start()
        assert started.wait(10)
        second = threading.Thread(target=lookup, args=("second",))
        second.start()
        time.sleep(0.3)  # the second lookup reaches the loader while the first is in it
        release.set()
        first.join(10)
        second.join(10)
    assert seen == {"first": EXAMPLE, "second": EXAMPLE}


def test_a_failed_load_undefines_a_contract_the_packages_import_registered_itself():
    """All or nothing covers what a package's import defines itself (`register_contract`), not only the contracts
    its Contribution lists: after the failed load the name is undefined, so a lookup of it loads again and fails."""
    def contribution():
        kp.register_contract("direct-fp32-bf16", EXAMPLE, by="the package's own import")
        return Contribution({NAME: EXAMPLE}, records="/nonexistent/kilearn-records")

    with installed(_EntryPoint(contribution)):
        for name in (NAME, "direct-fp32-bf16"):
            with pytest.raises(ContributionError, match="is not a directory"):
                kp.contract(name)
            assert {NAME, "direct-fp32-bf16"}.isdisjoint(kp.CONTRACTS) and kp.registered_contracts() == {}


def test_a_lookup_made_while_importing_a_module_the_load_imports_does_not_deadlock(tmp_path, monkeypatch):
    """Thread B imports a contributing package whose import looks a contract up while thread A is loading the
    contributions, and A's load imports that same package: A waits for B's import, B for A's load. B waits `WAIT`
    seconds, then goes on as a lookup during the load does (without the contributions), its import ends, and A's
    load finishes. Neither waits for ever."""
    import importlib
    import sys

    pkgs = tmp_path / "pkgs"
    pkgs.mkdir()
    coord_source = "import threading\nimporting, loading = threading.Event(), threading.Event()\n"
    (pkgs / "deadlock_coord.py").write_text(coord_source, encoding="utf-8")
    contrib_source = textwrap.dedent("""
        import deadlock_coord
        from kilearn import params as kp
        from kilearn.contributions import Contribution
        deadlock_coord.importing.set()
        deadlock_coord.loading.wait(10)
        try:
            kp.contract("another-packages-contract")  # a lookup made by this module's import
        except ValueError:
            pass
        contribution = Contribution({})
        """)
    (pkgs / "deadlock_contrib.py").write_text(contrib_source, encoding="utf-8")
    monkeypatch.syspath_prepend(str(pkgs))
    coord = importlib.import_module("deadlock_coord")

    class Importing(_EntryPoint):
        def load(self):
            return importlib.import_module("deadlock_contrib").contribution

    def entry_points():
        coord.loading.set()
        time.sleep(0.2)  # B is now in its lookup, waiting
        return [Importing(None)]

    done = {}

    def a():
        coord.importing.wait(10)
        done["a"] = contributions.load()

    def b():
        importlib.import_module("deadlock_contrib")
        done["b"] = True

    threads = [threading.Thread(target=b, daemon=True), threading.Thread(target=a, daemon=True)]
    try:
        with patched(contributions, WAIT=1.0, _entry_points=entry_points):
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(20)
        assert not any(thread.is_alive() for thread in threads) and set(done) == {"a", "b"}
        assert [entry["source"] for entry in done["a"]] == [SOURCE]
    finally:
        sys.modules.pop("deadlock_contrib", None)
        sys.modules.pop("deadlock_coord", None)
