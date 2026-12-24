"""The registry guard (tools/registry_guard.py), as the root conftest registers it: for a run of this suite alone, which
takes the suite's directory as its root and does not load the root conftest. A test that leaves a provider registered
outside `kilearn_cloud.testing.isolated_providers()` fails at its tear-down, and so does the run. kilearn_cloud is
loaded first, so a provider a test file registers when it is collected is found too; the guard itself imports nothing
(kilearn-cloud's tests load neither kilearn nor torch). A source distribution has these tests without tools/, and runs
them without it."""

import importlib.util
from pathlib import Path

import kilearn_cloud  # noqa: F401 - loaded before the guard, which compares its providers from here

GUARD = Path(__file__).resolve().parents[2] / "tools" / "registry_guard.py"


def pytest_configure(config):
    if GUARD.is_file():
        spec = importlib.util.spec_from_file_location(GUARD.stem, GUARD)
        guard = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(guard)
        guard.register(config)
