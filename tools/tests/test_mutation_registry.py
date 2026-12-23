"""The mutation registry against the source of this checkout. Here, not in kilearn/tests: the mutation runner copies the
kilearn project and runs its tests on each mutant, and in a mutant the mutated file no longer matches its own entry, so
this check would fail for every mutant and be counted as catching it (tools/tests/test_mutation_check.py holds the
guard). The root suite and the T0 workflow run it. The registries are read from tools/ of this checkout and compared
with this checkout's source, whatever kilearn the environment has installed."""

import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

def _tool(name):
    """A module of tools/ (not a package), loaded by path and registered, as the tools load each other."""
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, REPO / "tools" / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


mc = _tool("mutation_check")


def test_every_registered_mutation_changes_exactly_one_place_in_the_source_as_it_is_now():
    """The runner reports an entry whose text has left the source as stale: it tests nothing and the whole run ends
    invalid. Two entries sat that way from 2026-11-16 to 2026-11-26 (the bf16 contract and the codec's train-and-serve load probe),
    because nothing compared the registry with the source between full runs. This is the runner's own rule."""
    stale = []
    for label, rel, old, new in mc.MUTATIONS:
        count = (mc.ROOT / rel).read_text(encoding="utf-8").count(old)
        if not old or old == new or count != 1:
            stale.append(f"{rel}: {label!r} (found {count})")
    assert not stale, "\n".join(stale)


def test_every_kilearn_run_mutation_changes_exactly_one_place_in_its_source():
    """The same rule for kilearn-run's registry (tools/run_mutation_check.py), whose paths are under run/."""
    krm = _tool("run_mutation_check")

    stale = []
    for label, rel, old, new in krm.MUTATIONS:
        count = (krm.RUN / rel).read_text(encoding="utf-8").count(old)
        if not old or old == new or count != 1:
            stale.append(f"{rel}: {label!r} (found {count})")
    assert not stale, "\n".join(stale)


def test_every_device_tier_mutation_changes_exactly_one_place_in_its_source():
    """The same rule for the device tier's registry (`--t1`), whose paths name kilearn's package or kilearn-run's."""
    krm = _tool("run_mutation_check")

    stale = []
    for label, rel, old, new in krm.T1 + krm.T1_CUDA:
        count = krm.source(rel).read_text(encoding="utf-8").count(old)
        if not old or old == new or count != 1:
            stale.append(f"{rel}: {label!r} (found {count})")
    assert not stale, "\n".join(stale)
    assert {rel.split("/")[0] for _, rel, _, _ in krm.T1 + krm.T1_CUDA} <= {"kilearn", "kilearn_run"}
