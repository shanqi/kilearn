"""Load the installed package before pytest assigns names to the test modules.

With importlib collection, kilearn/tests can otherwise create a synthetic `kilearn` namespace that hides the runtime.
The installation verifier performs the same imports before collecting from an unrelated directory.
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


def pytest_configure(config):
    """`--part N/M` runs the tests of the files in one part and deselects the rest; the T0 workflow runs eight parts."""
    if config.getoption("--part") is not None:
        spec = importlib.util.spec_from_file_location("t0_halves", Path(__file__).parent / "tools" / "t0_halves.py")
        halves = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(halves)
        config.pluginmanager.register(halves.Part(config.getoption("--part")), "t0-part")
