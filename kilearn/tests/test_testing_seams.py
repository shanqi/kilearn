"""The seams tests change kilearn through (kilearn.testing). `patched` sets a hook on every module of a package that
binds it, where a patch of the package alone reaches none of the code that reads it; the registry seams put a registry
back in place, so every module that reads it, wherever it lives, sees what the test did and then what was there. kilearn
reads its mesh through the module, so a patch of the mesh reaches every reader; kilearn-run reads `backend_for` through
kilearn_run.device, and its site through kilearn_run.site, the same way."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import types

import pytest
import torch

from kilearn import onboard
from kilearn import params as kp
from kilearn import w2
from kilearn.testing import isolated_contracts, isolated_onboarding, kilearn_records, patched, restored

pytestmark = pytest.mark.t0

REVIEW = "example.seams/2026-12-23"


@pytest.fixture
def probe(monkeypatch):
    """A package of three loaded modules, as the w2 split left `kilearn.w2`: `a` imported the package's `hook`, `b`
    binds another object under that name, `c` binds nothing. `shared` is bound in `a` and `b` alone, as one object,
    and `split` in `a` and `b` as two. A module whose name only starts as the package's binds `hook` too."""
    hook, other, shared = object(), object(), object()
    root, a, b, c = (types.ModuleType(name) for name in ("seam_probe", "seam_probe.a", "seam_probe.b", "seam_probe.c"))
    root.__path__ = []
    root.hook = a.hook = hook
    b.hook = other
    a.shared = b.shared = shared
    a.split, b.split = object(), object()
    lookalike = types.ModuleType("seam_probe_lookalike")
    lookalike.hook = hook
    for module in (root, a, b, c, lookalike):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    return types.SimpleNamespace(root=root, a=a, b=b, c=c, lookalike=lookalike, hook=hook, other=other, shared=shared)


def test_a_patch_reaches_every_module_that_binds_the_packages_object_and_is_put_back(probe):
    new = object()
    with patched(probe.root, hook=new) as where:
        assert where == {"hook": ["seam_probe", "seam_probe.a"]}
        assert probe.root.hook is new and probe.a.hook is new
        assert probe.b.hook is probe.other and "hook" not in vars(probe.c)  # another object, or none: left as it is
        assert probe.lookalike.hook is probe.hook  # not a module of the package
    assert probe.root.hook is probe.hook and probe.a.hook is probe.hook and probe.b.hook is probe.other


def test_a_patch_is_put_back_when_the_block_raises(probe):
    with pytest.raises(KeyError), patched(probe.root, hook=None):
        raise KeyError("in the block")
    assert probe.root.hook is probe.hook and probe.a.hook is probe.hook


def test_a_name_no_module_binds_is_refused_and_nothing_is_patched(probe):
    with pytest.raises(LookupError, match="no module of seam_probe binds 'missing'"):
        with patched(probe.root, hook=None, missing=None):
            pass
    assert probe.root.hook is probe.hook and probe.a.hook is probe.hook


def test_a_name_the_package_does_not_bind_is_patched_where_its_modules_bind_one_object_and_refused_for_two(probe):
    with patched(probe.root, shared=None) as where:
        assert where == {"shared": ["seam_probe.a", "seam_probe.b"]} and probe.a.shared is None is probe.b.shared
    assert probe.a.shared is probe.shared is probe.b.shared
    with pytest.raises(LookupError, match="bind 'split' to different objects"):
        with patched(probe.root, split=None):
            pass


def test_what_the_package_defines_bound_by_a_module_outside_it_is_refused_by_name_and_nothing_is_patched(monkeypatch):
    """A module outside the package, under the same top package, that binds a function the package defines holds a
    copy a patch would miss, and a test of it would check nothing: refused, naming it, before anything is set. A
    function the package imports from elsewhere is its own to patch, wherever else it is bound; and a function moved
    into a module under the package, the package binding it again, is patched in both."""
    top, inner, defs, outer, lib = (types.ModuleType(name) for name in (
        "seam_top", "seam_top.inner", "seam_top.inner.defs", "seam_top.outer", "seam_top.lib"))
    top.__path__ = inner.__path__ = []
    hook, imported = (lambda: None), (lambda: None)
    hook.__module__, imported.__module__ = defs.__name__, lib.__name__
    inner.hook = defs.hook = outer.hook = hook
    inner.imported = lib.imported = outer.imported = imported
    for module in (top, inner, defs, outer, lib):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    with pytest.raises(LookupError, match=r"^seam_top\.outer bind seam_top\.inner\.hook themselves"):
        with patched(inner, imported=None, hook=None):
            pass
    assert inner.hook is defs.hook is outer.hook is hook and inner.imported is imported
    with patched(inner, imported=None) as where:
        assert where == {"imported": ["seam_top.inner"]} and outer.imported is lib.imported is imported
    del outer.hook
    with patched(inner, hook=None) as where:
        assert where == {"hook": ["seam_top.inner", "seam_top.inner.defs"]}
    assert inner.hook is defs.hook is hook


def test_a_w2_hook_is_bound_in_several_modules_and_patched_in_all_of_them(monkeypatch):
    """The case the seam is for. `_fwht` lives in `w2.codec` and is imported by `rotation` and `hard`, which call
    it: a patch of the package changes none of their bindings (the negative control), `patched` changes all four."""
    original, new = w2._fwht, lambda *args: None
    readers = [w2.codec, w2.rotation, w2.hard]
    with monkeypatch.context() as patch:
        patch.setattr(w2, "_fwht", new)
        assert all(module._fwht is original for module in readers)
    with patched(w2, _fwht=new) as where:
        assert {"kilearn.w2", "kilearn.w2.codec", "kilearn.w2.hard", "kilearn.w2.rotation"} <= set(where["_fwht"])
        assert w2._fwht is new and all(module._fwht is new for module in readers)
        assert not [name for name, module in list(sys.modules.items()) if name.split(".")[:2] == ["kilearn", "w2"]
                    and module is not None and vars(module).get("_fwht") is original]  # no binding of it is left
    assert w2._fwht is original and all(module._fwht is original for module in readers)


# Run in a process of its own: it imports every module of a package (`package`), and the probe is a module it adds.
# It checks every name of `home` given in `names`, and every function `home` binds that it or a module under it
# defines (what it exports included, a name it imports on first use too), against every global of every module of the
# package outside `home`.
_COPIES = r"""
import importlib, inspect, json, pkgutil, sys, types

package, home, names, skip, (probe, probed) = json.loads(sys.argv[1])
under = lambda name, top: name == top or name.startswith(top + ".")
module = importlib.import_module(home)
for name in getattr(module, "__all__", ()):
    getattr(module, name)  # what it imports on first use (kilearn_run.device's), bound in it from here on
own = {name: value for name, value in vars(module).items() if name in names or inspect.isfunction(value)
       and not name.startswith("__") and under(value.__module__, home)}


def copies():
    found = []
    for name, loaded in sorted(sys.modules.copy().items()):
        if loaded is None or not under(name, package) or under(name, home):
            continue
        found += [f"{name}.{bound} is {home}.{held}" for bound, value in list(vars(loaded).items())
                  for held, mine in own.items() if value is mine]
    return found


for info in pkgutil.walk_packages(importlib.import_module(package).__path__, package + "."):
    if not any(under(info.name, s) for s in skip):
        importlib.import_module(info.name)
found = copies()
fake = types.ModuleType(probe)
setattr(fake, probed, own[probed])  # what `from <home> import <probed>` binds
sys.modules[probe] = fake
print(json.dumps({"loaded": sorted(sys.modules), "checked": sorted(own), "copies": found, "probe": copies()}))
"""


def _copies(package: str, home: str, names: list, skip: list, probe: list) -> dict:
    """What `_COPIES` saw: the modules loaded, the names it checked, the copies of them bound outside `home`, and the
    copies once the probe (`[module, name]`) is added."""
    done = subprocess.run([sys.executable, "-c", _COPIES, json.dumps([package, home, names, skip, probe])],
                          capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_kilearn_reads_the_mesh_through_its_module_so_a_patch_of_the_mesh_reaches_every_reader():
    """A test that plays a rank of a mesh replaces the mesh's collectives with `patched(kmesh, gather=...)`. That
    reaches the mesh's own functions, which call each other by name, through every module of kilearn.mesh that binds
    them; and kilearn's other modules, because they read the mesh through it when they call it (`from kilearn import
    mesh as kmesh`, then `kmesh.gather(...)`). A module that bound one of the mesh's functions (what it exports, and
    every function it defines) or the setting a test changes itself (`from kilearn.mesh import gather`) would keep the
    real one under the patch, and a test of it would fail or check nothing. Every module of kilearn is imported, and
    none may; the probe, a module that does, is found."""
    from kilearn import mesh

    seen = _copies("kilearn", "kilearn.mesh", [*mesh.__all__, "LEAVE_SECONDS"], ["kilearn.examples"],
                   ["kilearn.w2.seam_probe", "gather"])  # what it exports by name, so a move out is checked too
    readers = {"kilearn.w2.distill", "kilearn.w2.policy", "kilearn.w2.sft", "kilearn.w2.vq", "kilearn.cli.w2_pilot"}
    assert readers <= set(seen["loaded"])
    assert {"gather", "step", "LEAVE_SECONDS"} <= set(seen["checked"]) and any(n.startswith("_") for n in seen["checked"])
    assert seen["copies"] == []
    assert seen["probe"] == ["kilearn.w2.seam_probe.gather is kilearn.mesh.gather"]


def test_kilearn_reads_the_fingerprint_through_its_module_so_a_patch_of_the_probes_reaches_every_reader():
    """The same for the fingerprint: a test that fingerprints the whole vocabulary with fewer probes does
    `patched(fp, N_PROBES=4, probes=...)`, which reaches `kilearn.fingerprint`, whose `write` reads both when it runs.
    kilearn's other modules read the fingerprint through the module when they call it (`from kilearn import
    fingerprint as fp`, then `fp.write(...)`), so none may bind a function it defines or exports itself; `write` is
    named, though not exported, so a move out of it is checked too. `N_PROBES` is not: a number bound elsewhere cannot
    be told from it by identity. The probe, a module that binds `probes`, is found."""
    from kilearn import fingerprint

    seen = _copies("kilearn", "kilearn.fingerprint", [*fingerprint.__all__, "write"], ["kilearn.examples"],
                   ["kilearn.cli.seam_probe", "probes"])
    readers = {"kilearn.checkpoint", "kilearn.adapters", "kilearn.cli.accelerator_gate"}
    assert readers <= set(seen["loaded"])
    assert {"probes", "write", "verify", "_verified_tensors"} <= set(seen["checked"]) and "N_PROBES" not in seen["checked"]
    assert seen["copies"] == []
    assert seen["probe"] == ["kilearn.cli.seam_probe.probes is kilearn.fingerprint.probes"]


def test_kilearn_run_reads_backend_for_through_its_device_package_so_a_patch_of_it_reaches_every_reader():
    """The same for kilearn-run, which depends on kilearn: a test that replaces how a backend is built does
    `patched(kilearn_run.device, backend_for=...)`, which reaches the package and its modules. kilearn-run's other
    modules import `backend_for` inside the function that calls it (`from kilearn_run.device import backend_for`), so
    they read the patched one; a module that bound it at import (the runner and the RL test harness did) would build a
    real backend under the patch. Every module of kilearn-run is imported, and none may bind `backend_for`, or another
    function kilearn_run.device defines or exports, itself; what it exports that is not a function (`Backend`,
    `Session`) is a type, which a module may import for its annotations. The probe, a module that binds `backend_for`,
    is found. Without kilearn-run installed there is nothing to check."""
    if importlib.util.find_spec("kilearn_run") is None:
        pytest.skip("kilearn-run is not installed")
    seen = _copies("kilearn_run", "kilearn_run.device", ["backend_for"], [],
                   ["kilearn_run.run.seam_probe", "backend_for"])
    readers = {"kilearn_run.cli", "kilearn_run.run.runner", "kilearn_run.rl.trainer", "kilearn_run.testing.rl"}
    assert readers <= set(seen["loaded"])
    assert {"backend_for", "first_device", "compile_modules"} <= set(seen["checked"])
    assert not {"Backend", "Session", "__getattr__"} & set(seen["checked"])
    assert seen["copies"] == []
    assert seen["probe"] == ["kilearn_run.run.seam_probe.backend_for is kilearn_run.device.backend_for"]


def test_kilearn_run_reads_its_site_through_the_module_so_a_patch_of_the_site_reaches_every_reader():
    """The same for kilearn-run's site: a test that replaces the software a run records does `patched(site,
    environment=...)`, which reaches `kilearn_run.site` and any module under it. kilearn-run's other modules read the
    site through it when they call it (`from kilearn_run import site`, then `site.environment()`), so they read the
    patched one; a module that bound a function of the site at import (`from kilearn_run.site import environment`)
    would record the real software under the patch. Every module of kilearn-run is imported, and none may bind a
    function `kilearn_run.site` defines or exports itself; `Site`, a type, may be imported. The probe, a module that
    binds `environment`, is found. Without kilearn-run installed there is nothing to check."""
    if importlib.util.find_spec("kilearn_run") is None:
        pytest.skip("kilearn-run is not installed")
    exports = ["admit_for", "current", "device_defaults", "environment", "register"]  # by name: a move out is checked
    seen = _copies("kilearn_run", "kilearn_run.site", exports, [], ["kilearn_run.run.seam_probe", "environment"])
    readers = {"kilearn_run.rl.resume", "kilearn_run.run.runner", "kilearn_run.cli", "kilearn_run.rl.trainer",
               "kilearn_run.device.defaults", "kilearn_run.device.replicated"}
    assert readers <= set(seen["loaded"])
    assert {"environment", "admit_for", "current", "device_defaults", "register", "_admit"} <= set(seen["checked"])
    assert "Site" not in seen["checked"]
    assert seen["copies"] == []
    assert seen["probe"] == ["kilearn_run.run.seam_probe.environment is kilearn_run.site.environment"]


def test_a_restored_table_is_the_same_object_with_what_it_held(probe):
    kept, inner = object(), {"declared": "kilearn"}
    table = {"kept": kept, "nested": {"inner": inner}}
    with restored(table):
        table["added"] = 1
        table["nested"]["inner"]["declared"] = "a caller"  # a registration writes into a nested table
        table["nested"]["more"] = {}
        del table["kept"]
    assert table == {"kept": kept, "nested": {"inner": {"declared": "kilearn"}}} and table["kept"] is kept
    with pytest.raises(KeyError), restored(table):
        table.clear()
        raise KeyError("in the block")
    assert table["kept"] is kept


def test_kilearns_records_are_read_from_the_folder_inside_the_block(tmp_path):
    own = onboard.RECORDS
    with kilearn_records(tmp_path):
        assert onboard.RECORDS == tmp_path and onboard.record_dirs()[0] == tmp_path
        assert onboard.record_path("Qwen3_5ForCausalLM", "fp32").parent == tmp_path
    assert onboard.RECORDS is own and onboard.record_dirs()[0] == own


def test_what_a_block_registers_or_extends_in_onboard_lasts_for_the_block():
    tables = (onboard.DECLARATIONS, onboard.RELEASES, onboard.REGISTERED)
    before = (dict(onboard.DECLARATIONS), dict(onboard.RELEASES), onboard.registered())
    with isolated_onboarding():
        onboard.register("ExampleForCausalLM", onboard.Declaration(), by=REVIEW)
        onboard.register("ExampleForConditionalGeneration", onboard.Release(trains="ExampleForCausalLM",
                                                                            text_config="text_config"), by=REVIEW)
        onboard.extend("Qwen3_5ForCausalLM", fixed={"example_gate_type": "swish"}, by=REVIEW)
        assert onboard.registered()["extensions"] and "example_gate_type" in onboard.DECLARATIONS["Qwen3_5ForCausalLM"].fixed
    assert all(a is b for a, b in zip((onboard.DECLARATIONS, onboard.RELEASES, onboard.REGISTERED), tables))  # in place
    assert all(onboard.DECLARATIONS[name] is entry for name, entry in before[0].items())
    assert dict(onboard.RELEASES) == before[1] and onboard.registered() == before[2]
    assert set(onboard.DECLARATIONS) == set(before[0])


def test_a_contract_a_block_registers_or_defines_anew_lasts_for_the_block():
    contracts, own, registered = kp.CONTRACTS, dict(kp.CONTRACTS), kp.registered_contracts()
    with isolated_contracts():
        kp.register_contract("example-fp32-bf16", kp.Contract(torch.float32, torch.bfloat16), by=REVIEW)
        kp.CONTRACTS["fp32"] = kp.Contract(torch.float32, torch.bfloat16)  # as a test that defines a name anew
        assert kp.registered_contracts() == {**registered, "example-fp32-bf16": REVIEW}
    assert kp.CONTRACTS is contracts and kp.CONTRACTS == own and kp.registered_contracts() == registered
    assert all(kp.CONTRACTS[name] is contract for name, contract in own.items())
