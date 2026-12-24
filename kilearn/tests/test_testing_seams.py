"""The seams tests change kilearn through (kilearn.testing). `patched` sets a hook on every module of a package that
binds it, where a patch of the package alone reaches none of the code that reads it; the registry seams put a registry
back in place, so every module that reads it, wherever it lives, sees what the test did and then what was there. kilearn
reads its mesh through the module, so a patch of the mesh reaches every reader."""

from __future__ import annotations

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


# Run in a process of its own: it imports every module of kilearn, and the probe is a module it adds.
_MESH_COPIES = r"""
import importlib, json, pkgutil, sys, types
import kilearn
from kilearn import mesh

own = {name: value for name, value in vars(mesh).items() if name in (*mesh.__all__, "LEAVE_SECONDS")
       or callable(value) and getattr(value, "__module__", "").split(".")[:2] == ["kilearn", "mesh"]}


def copies():
    found = []
    for name, module in sorted(sys.modules.copy().items()):
        if module is None or name.split(".")[0] != "kilearn" or name.split(".")[:2] == ["kilearn", "mesh"]:
            continue
        found += [f"{name}.{bound} is kilearn.mesh.{held}" for bound, value in list(vars(module).items())
                  for held, mine in own.items() if value is mine]
    return found


for info in pkgutil.walk_packages(kilearn.__path__, "kilearn."):
    if not info.name.startswith("kilearn.examples."):
        importlib.import_module(info.name)
found = copies()
probe = types.ModuleType("kilearn.w2.seam_probe")
probe.gather = mesh.gather  # what `from kilearn.mesh import gather` binds
sys.modules[probe.__name__] = probe
print(json.dumps({"loaded": sorted(sys.modules), "checked": sorted(own), "copies": found, "probe": copies()}))
"""


def test_kilearn_reads_the_mesh_through_its_module_so_a_patch_of_the_mesh_reaches_every_reader():
    """A test that plays a rank of a mesh replaces the mesh's collectives with `patched(kmesh, gather=...)`. That
    reaches the mesh's own functions, which call each other by name, through every module of kilearn.mesh that binds
    them; and kilearn's other modules, because they read the mesh through it when they call it (`from kilearn import
    mesh as kmesh`, then `kmesh.gather(...)`). A module that bound one of the mesh's functions (what it exports, and
    every function it defines) or the setting a test changes itself (`from kilearn.mesh import gather`) would keep the
    real one under the patch, and a test of it would fail or check nothing. Every module of kilearn is imported, and
    none may; the probe, a module that does, is found."""
    done = subprocess.run([sys.executable, "-c", _MESH_COPIES], capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr[-3000:]
    seen = json.loads(done.stdout.strip().splitlines()[-1])
    readers = {"kilearn.w2.distill", "kilearn.w2.policy", "kilearn.w2.sft", "kilearn.w2.vq", "kilearn.cli.w2_pilot"}
    assert readers <= set(seen["loaded"])
    assert {"gather", "step", "LEAVE_SECONDS"} <= set(seen["checked"]) and any(n.startswith("_") for n in seen["checked"])
    assert seen["copies"] == []
    assert seen["probe"] == ["kilearn.w2.seam_probe.gather is kilearn.mesh.gather"]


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
