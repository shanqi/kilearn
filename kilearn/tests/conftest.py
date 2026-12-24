"""Shared fixtures: a tiny model with the primary family's real architecture (Qwen3.5: 3 linear-attention layers to 1
full-attention layer), under its real HF parameter names, with random weights — no download, CPU only."""

from __future__ import annotations

import functools
import importlib.util
import os
import shutil
from pathlib import Path

import pytest
import torch
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

from kilearn import model as km
from kilearn import onboard
from kilearn import params as kp
from kilearn import spec  # noqa: F401 - loaded before the registry guard, which compares from here
from kilearn import w2

# Tiny models: many threads only contend. One thread is also fully deterministic across runs.
torch.set_num_threads(1)
# The processes a test starts (ranks, writers, commands) run on one thread as well. On Linux the number of threads
# decides how a sum is shared out, so a process on more threads than this one rounds apart from it.
os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"

from kilearn.testing import kilearn_records, tiny_config


@pytest.fixture
def config() -> Qwen3_5TextConfig:
    return tiny_config()


@pytest.fixture
def model(config):
    return km.build(config, dtype=torch.float32, seed=0)


# The records guard: a test that writes into kilearn's own support records fails, and so does the run. The registry
# guard: a test that leaves a registry changed (onboard's tables, the contracts, spec's) fails, and so does the run. The
# root conftest registers both too; a run of this suite alone (a file, `make records`, the built wheels) does not load
# that one. A source distribution has these tests without tools/, and runs them without either.
GUARD = Path(__file__).resolve().parents[2] / "tools" / "records_guard.py"
REGISTRY_GUARD = GUARD.with_name("registry_guard.py")


def _load(path: Path):
    found = importlib.util.spec_from_file_location(path.stem, path)  # not `spec`: that is kilearn.spec here
    module = importlib.util.module_from_spec(found)
    found.loader.exec_module(module)
    return module


def pytest_configure(config):
    config.addinivalue_line("markers", "t0_records(cases): the cases of a per-record check that T0 runs; its other "
                                       "cases are deselected unless KILEARN_ALL_RECORDS=1 (`make records`)")
    config.addinivalue_line("markers", "shape_records(*shapes): the study shapes (TWO_BIT_SHAPES) whose support "
                                       "records the test's admissions read; two_bit_shapes gates each the first time "
                                       "a test names it")
    if GUARD.is_file():
        _load(GUARD).register(config, onboard.RECORDS)
    if REGISTRY_GUARD.is_file():
        _load(REGISTRY_GUARD).register(config)


def pytest_collection_modifyitems(config, items):
    """T0 runs the cases a per-record check names in `t0_records` and deselects the check's other cases; with
    KILEARN_ALL_RECORDS=1 every case runs, and a case asked for by its own id always does. A named case the check does
    not list is refused: it would select nothing."""
    if os.environ.get("KILEARN_ALL_RECORDS"):
        return
    asked = tuple(str(argument) for argument in config.args)
    kept, dropped = [], []
    for item in items:
        mark = item.get_closest_marker("t0_records")
        if mark is None:
            kept.append(item)
            continue
        names, cases = item.get_closest_marker("parametrize").args[:2]
        unknown = [case for case in mark.args[0] if case not in cases]
        if unknown:
            raise pytest.UsageError(f"{item.originalname}: t0_records names cases the check does not list: {unknown}")
        case = tuple(item.callspec.params[name.strip()] for name in names.split(","))
        by_id = any(argument.endswith("::" + item.name) for argument in asked)
        (kept if case in mark.args[0] or by_id else dropped).append(item)
    if dropped:
        config.hook.pytest_deselected(items=dropped)
        items[:] = kept


# Two-bit contracts of the shapes a study uses beyond kilearn's own eight: a basis whose signs are shared by the linears
# of one input width, in blocks of 1024 and 4096 (a published ternary model's); the ternary grid; group offsets; and
# their bf16 siblings. kilearn defined them until 2026-12-05; now their caller registers them. kilearn's tests of those
# features define them for the test that uses them (`two_bit_shapes`), as kilearn defined them.
def _two_bit_shapes() -> dict:
    shared = lambda grid, block, **kw: w2.Scheme(grid, f"signed-fwht{block}", True, **kw)
    table = {"w2-h4096s-fp32": kp.Contract(torch.float32, None, w2=shared("w2", 4096)),
             "t128-h4096s-fp32": kp.Contract(torch.float32, None, w2=shared("t128", 4096)),
             "w2-h1024s-fp32": kp.Contract(torch.float32, None, w2=shared("w2", 1024)),
             "t128-h1024s-fp32": kp.Contract(torch.float32, None, w2=shared("t128", 1024)),
             "t128-h1024s-bf16": kp.Contract(torch.float32, torch.bfloat16, narrow=True, w2=shared("t128", 1024)),
             "t128-h1024s-v4-fp32": kp.Contract(torch.float32, None, w2=shared("t128", 1024), tables=w2.V4),
             "t128-h1024s-v4-bf16": kp.Contract(torch.float32, torch.bfloat16, narrow=True, w2=shared("t128", 1024),
                                                tables=w2.V4),
             "w2-h1024s-v4-fp32": kp.Contract(torch.float32, None, w2=shared("w2", 1024), tables=w2.V4),
             "w2-h4096s-v4-fp32": kp.Contract(torch.float32, None, w2=shared("w2", 4096), tables=w2.V4)}
    for bits in (1, 4, 8):
        table[f"w2m{bits}-h32-v4-fp32"] = kp.Contract(torch.float32, None, w2=w2.Scheme("w2", "signed-fwht32", offset_bits=bits),
                                                      tables=w2.V4)
        table[f"w2m{bits}-h1024s-v4-fp32"] = kp.Contract(torch.float32, None, w2=shared("w2", 1024, offset_bits=bits),
                                                         tables=w2.V4)
    for name in [n for n in table if n.startswith(("w2-h", "w2m")) and n.endswith("-fp32")]:
        table.setdefault(name.removesuffix("fp32") + "bf16",
                         kp.Contract(torch.float32, torch.bfloat16, narrow=True, w2=table[name].w2, tables=table[name].tables))
    return table


TWO_BIT_SHAPES = _two_bit_shapes()


# The shapes the released-configuration test admits (test_w2_stages.py): their records hold the shrunk release's
# evidence too, as kilearn's committed records did.
RELEASED_SHAPES = ("w2-h4096s-fp32", "t128-h4096s-fp32", "w2-h1024s-fp32", "t128-h1024s-fp32")


class ShapeRecords:
    """The study shapes' support records for a session. A shape is gated the first time a test names it
    (`shape_records`): on the tiny model, and on the shrunk Qwen3.5 release as well for RELEASED_SHAPES, under the
    shapes as TWO_BIT_SHAPES defines them, and its verdict kept. The verdicts are not asserted here. A shape whose gate
    fails keeps a record that says so, every test that trains under it fails where admission refuses it, and
    test_every_two_bit_shape_passes_its_gate (test_w2_stages.py), which gates them all, fails by name. Until 2026-12-06
    they were asserted here, so a failing gate was a setup error in every test that uses the shapes, which kilearn's
    mutation runner counts as invalid, not caught. Until 2026-12-24 every shape was gated when the first test that uses
    any was set up: 120 to 230 s of each T0 part that ran one, where most test files admit one shape or none."""

    def __init__(self, folder: Path):
        self.folder, self.own = folder, onboard.RECORDS  # kilearn's own records, as the session found them
        self.gated, self.verdicts, self.files, self.sets = folder / "gated", {}, {}, {}
        self.gated.mkdir()

    @functools.cached_property
    def checkpoints(self) -> dict:
        """The checkpoints a shape is gated on, by source, written when the first shape is gated."""
        from kilearn.cli import onboard as onboard_cli

        tiny = onboard_cli.write_tiny(self.folder / "tiny")
        (self.folder / "shrunk").mkdir()
        shrunk = onboard_cli.write_shrunk("qwen3.5-0.8b-base", self.folder / "shrunk")
        return {onboard_cli.TINY_SOURCE: tiny, onboard_cli.shrunk_source("qwen3.5-0.8b-base"): shrunk}

    def gate(self, names) -> None:
        """Each shape of `names` that this session has not gated, gated now, in that order. The global random state is
        put back after: a test draws the same numbers whether or not it is the first to name a shape."""
        new = [name for name in names if name not in self.files]
        if not new:
            return
        with pytest.MonkeyPatch.context() as patch, torch.random.fork_rng(devices=[]):
            for name, contract in TWO_BIT_SHAPES.items():
                patch.setitem(kp.CONTRACTS, name, contract)
            tiny, shrunk = self.checkpoints.items()
            for name in new:
                for source, checkpoint in [tiny, shrunk] if name in RELEASED_SHAPES else [tiny]:
                    record = onboard.gate(checkpoint, name, source=source, records=self.gated)
                    self.verdicts[(name, source)] = record["passed"]
                    path = onboard.record_path(record["architecture"], name, self.gated)
                    self.files.setdefault(name, set()).add(path)

    def records(self, names) -> Path:
        """A records folder that holds kilearn's own records and those of the shapes in `names`, and no other shape's,
        whichever this session has gated: a test that admits a shape it does not name is refused in any order."""
        key = frozenset(names)
        if key not in self.sets:
            self.gate(sorted(key))
            folder = self.folder / f"support-{len(self.sets)}"
            shutil.copytree(self.own, folder)
            for path in sorted(path for name in key for path in self.files[name]):
                shutil.copy2(path, folder)
            self.sets[key] = folder
        return self.sets[key]


@pytest.fixture(scope="session")
def _shape_records(tmp_path_factory):
    return ShapeRecords(tmp_path_factory.mktemp("two-bit-shapes"))


@pytest.fixture
def two_bit_shapes(request, _shape_records):
    """The study shapes defined for this test as kilearn defined them, and `onboard.RECORDS` a folder that holds
    kilearn's own records and the records of the shapes the test names with `shape_records` (on its module or on
    itself), each gated the first time a test names it. A shape it does not name has no record there, and admission
    refuses it as it refuses any shape without one. Its own patches: a test that undoes its monkeypatch keeps the
    shapes."""
    names = {name for mark in request.node.iter_markers("shape_records") for name in mark.args}
    if unknown := sorted(names - set(TWO_BIT_SHAPES)):
        raise ValueError(f"shape_records names shapes conftest.py does not define: {unknown}")
    folder = _shape_records.records(names)
    with pytest.MonkeyPatch.context() as patch, kilearn_records(folder):
        for name, contract in TWO_BIT_SHAPES.items():
            patch.setitem(kp.CONTRACTS, name, contract)
        yield folder


@pytest.fixture
def two_bit_shape_gates(_shape_records):
    """Every study shape gated (those no test has named yet, now), and each gate's verdict in this session by (shape,
    source), with the pairs that must be there: every shape on the tiny model, and the released shapes on the shrunk
    release as well."""
    from kilearn.cli import onboard as onboard_cli

    _shape_records.gate(TWO_BIT_SHAPES)
    expected = {(name, onboard_cli.TINY_SOURCE) for name in TWO_BIT_SHAPES} | {
        (name, onboard_cli.shrunk_source("qwen3.5-0.8b-base")) for name in RELEASED_SHAPES}
    return dict(_shape_records.verdicts), expected
