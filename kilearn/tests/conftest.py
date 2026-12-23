"""Shared fixtures: a tiny model with the primary family's real architecture (Qwen3.5: 3 linear-attention layers to 1
full-attention layer), under its real HF parameter names, with random weights — no download, CPU only."""

from __future__ import annotations

import os
import shutil
import sys

import pytest
import torch
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

from kilearn import model as km
from kilearn import onboard
from kilearn import params as kp
from kilearn import w2

# Tiny models: many threads only contend. One thread is also fully deterministic across runs.
torch.set_num_threads(1)
# The processes a test starts (ranks, writers, commands) run on one thread as well. On Linux the number of threads
# decides how a sum is shared out, so a process on more threads than this one rounds apart from it.
os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"

from kilearn.testing import tiny_config


@pytest.fixture
def config() -> Qwen3_5TextConfig:
    return tiny_config()


@pytest.fixture
def model(config):
    return km.build(config, dtype=torch.float32, seed=0)


@pytest.fixture
def patch_w2(monkeypatch):
    """`patch_w2(name, value)`: a name of `kilearn.w2` patched where its code reads it. That code lives in the
    package's modules (grid, codec, rotation, hard, ...), each binding what it reads of the others, so one function
    is bound in several of them: `_fwht` in four. A patch of the package alone would reach none of its readers, and
    a test that patches a hook to break it or count its calls would check nothing. So the name is patched on every
    module of `kilearn.w2` that binds the same object, and a name that no module binds fails. `using` is the
    MonkeyPatch to patch with, a `monkeypatch.context()` for a patch that ends before the test does; the test's
    own by default. Returns the modules patched, by name."""
    def patch(name: str, value, using: pytest.MonkeyPatch | None = None) -> list[str]:
        modules = [module for key, module in sorted(sys.modules.items())
                   if (key == w2.__name__ or key.startswith(f"{w2.__name__}.")) and module is not None
                   and name in vars(module)]
        assert modules, f"no module of {w2.__name__} binds {name!r}"
        original = vars(w2)[name] if name in vars(w2) else vars(modules[0])[name]
        patched = [module for module in modules if vars(module)[name] is original]
        for module in patched:
            (using or monkeypatch).setattr(module, name, value)
        return [module.__name__ for module in patched]

    return patch


def pytest_configure(config):
    config.addinivalue_line("markers", "t0_records(cases): the cases of a per-record check that T0 runs; its other "
                                       "cases are deselected unless KILEARN_ALL_RECORDS=1 (`make records`)")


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


@pytest.fixture(scope="session")
def _shape_records(tmp_path_factory):
    """A records folder for the session: kilearn's own records, and every shape's record, gated on the tiny model (and
    on the shrunk Qwen3.5 release for RELEASED_SHAPES) once, when the first test that uses them is set up; with each
    gate's verdict. The verdicts are not asserted here. A shape whose gate fails keeps a record that says so, every
    test that trains under it fails where admission refuses it, and test_every_two_bit_shape_passes_its_gate
    (test_w2_stages.py) fails by name. Until 2026-12-06 they were asserted here, so a failing gate was a setup error in
    every test that uses the shapes, which kilearn's mutation runner counts as invalid, not caught."""
    from kilearn.cli import onboard as onboard_cli

    folder = tmp_path_factory.mktemp("two-bit-shapes")
    records = folder / "support"
    shutil.copytree(onboard.RECORDS, records)
    tiny = onboard_cli.write_tiny(folder / "tiny")
    (folder / "shrunk").mkdir()
    shrunk = onboard_cli.write_shrunk("qwen3.5-0.8b-base", folder / "shrunk")
    verdicts = {}
    with pytest.MonkeyPatch.context() as patch:
        for name, contract in TWO_BIT_SHAPES.items():
            patch.setitem(kp.CONTRACTS, name, contract)
        for name in TWO_BIT_SHAPES:
            made = [(tiny, onboard_cli.TINY_SOURCE)] + ([(shrunk, onboard_cli.shrunk_source("qwen3.5-0.8b-base"))]
                                                        if name in RELEASED_SHAPES else [])
            for checkpoint, source in made:
                verdicts[(name, source)] = onboard.gate(checkpoint, name, source=source, records=records)["passed"]
    return records, verdicts


@pytest.fixture
def two_bit_shapes(_shape_records):
    """The study shapes defined for this test as kilearn defined them, and `onboard.RECORDS` the session's folder, which
    holds their records beside kilearn's own. Its own patches: a test that undoes its monkeypatch keeps the shapes."""
    with pytest.MonkeyPatch.context() as patch:
        for name, contract in TWO_BIT_SHAPES.items():
            patch.setitem(kp.CONTRACTS, name, contract)
        patch.setattr(onboard, "RECORDS", _shape_records[0])
        yield _shape_records[0]


@pytest.fixture
def two_bit_shape_gates(_shape_records):
    """Each study shape's gate verdict in this session, by (shape, source), and the pairs that must be there: every
    shape on the tiny model, and the released shapes on the shrunk release as well."""
    from kilearn.cli import onboard as onboard_cli

    expected = {(name, onboard_cli.TINY_SOURCE) for name in TWO_BIT_SHAPES} | {
        (name, onboard_cli.shrunk_source("qwen3.5-0.8b-base")) for name in RELEASED_SHAPES}
    return dict(_shape_records[1]), expected
