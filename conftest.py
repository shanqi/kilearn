"""Load the installed package before pytest assigns names to the test modules, and guard its support records.

With importlib collection, kilearn/tests can otherwise create a synthetic `kilearn` namespace that hides the runtime.
The installation verifier performs the same imports before collecting from an unrelated directory.

The folder `support` of the kilearn imported here holds kilearn's own support records (`onboard.RECORDS`). A test that
writes, changes or deletes anything in it fails, and so does the run (tools/records_guard.py; kilearn's and
kilearn-run's tests register the same guard for a run of their suite alone, which does not load this file). A test that
leaves a registry changed (a kilearn-run signal kind registered outside its seam, say) fails too, and so does the run
(tools/registry_guard.py; kilearn's, kilearn-run's and kilearn-cloud's tests register it for a run of their suite
alone).
"""

import importlib.util
from pathlib import Path

import kilearn
import pytest


for package in (kilearn,):
    if package.__file__ is None:
        raise pytest.UsageError(
            f"{package.__name__} resolved to a checkout directory; refresh the editable installations with "
            "`.venv/bin/python -m pip install --no-deps --no-build-isolation -e ./kilearn -e ./cloud -e ./run`"
        )


def pytest_addoption(parser):
    parser.addoption("--part", metavar="N/M", default=None,
                     help="run part N of M of the collection, split by test file (tools/t0_halves.py)")


def _tool(name: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parent / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pytest_configure(config):
    """`--part N/M` runs the tests of the files in one part and deselects the rest; the T0 workflow runs eight parts.
    The records guard watches kilearn's own support records in every run, and the registry guard the registries of
    the three packages."""
    if config.getoption("--part") is not None:
        config.pluginmanager.register(_tool("t0_halves").Part(config.getoption("--part")), "t0-part")
    _tool("records_guard").register(config, Path(kilearn.__file__).parent / "support")
    _tool("registry_guard").register(config)
