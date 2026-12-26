"""Fixtures the tests share: kilearn's tiny model as an artifact, its word-level tokenizer, support records for the tiny
architecture gated here, an admission through them (admission is the caller's, `prepare(admit=)`), the site the tests
run as, whose admission a runner or a rollout trainer gets through `kilearn_run.site`, and the waits a call to a server
asked for before trying again."""

from __future__ import annotations

import functools
import importlib.util
from pathlib import Path

import pytest
import torch
from kilearn import checkpoint as ck
from kilearn import model as km
from kilearn import onboard
from kilearn.codec import Codec
from kilearn.testing import patched, tiny_config, word_level_tokenizer

from kilearn_run import serve, site, testing
from kilearn_run import envs, recipe, signals  # noqa: F401 - loaded before the registry guard, which compares from here
# (`site` above too: the guard compares its list from before the first test file is collected)


# The records guard (tools/records_guard.py), as kilearn's tests register it, and the registry guard
# (tools/registry_guard.py), as the root conftest registers both: for a run of this suite alone. A source
# distribution has these tests without tools/, and runs them without either.
GUARD = Path(__file__).resolve().parents[2] / "tools" / "records_guard.py"
REGISTRY_GUARD = GUARD.with_name("registry_guard.py")


def _load(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: an end-to-end run on the tiny model (tens of seconds)")
    if GUARD.is_file():
        _load(GUARD).register(config, onboard.RECORDS)
    if REGISTRY_GUARD.is_file():
        _load(REGISTRY_GUARD).register(config)


def _admit(model, precision, *, records):
    """A strict admission through support records in `records`: kilearn's `onboard.require`, its record kept."""
    return onboard.require(model, precision, records=records)


@pytest.fixture(scope="session")
def tiny_records(tmp_path_factory):
    """Support records for the tiny architecture, fp32 and bf16, gated once in the session by kilearn's own gate."""
    from safetensors.torch import save_file

    root = tmp_path_factory.mktemp("tiny-records")
    checkpoint = root / "checkpoint"
    checkpoint.mkdir()
    model = km.build(tiny_config(), dtype=torch.float32, seed=0)
    model.config.architectures = [type(model).__name__]  # kilearn's resolver reads it, as HF's save_pretrained writes it
    model.config.save_pretrained(checkpoint)
    save_file({n: t.contiguous() for n, t in km.stored_state(model).items()}, str(checkpoint / "model.safetensors"))
    for precision in ("fp32", "bf16"):
        onboard.gate(checkpoint, precision, source="tiny (kilearn-run tests)", records=root / "support")
    return root / "support"


@pytest.fixture(scope="module")
def admit(tiny_records):
    """Admission for the tiny architecture, fp32 and bf16, through the records gated in the session. A partial of a
    module-level function, as a replicated backend needs."""
    return functools.partial(_admit, records=tiny_records)


def _admission(policy, records_dir, *, records):
    """The tests' site's admission: `kilearn_run.testing.admit` under a recipe's policy, through the records folder a run
    is given, or else the tiny records gated in the session."""
    return testing.admitter(policy, records_dir if records_dir is not None else records)


@pytest.fixture(autouse=True)
def site_of_the_tests(tiny_records):
    """The tests run as a project: a site whose admission goes through support records, so that a runner or a rollout
    trainer given `records_dir=tiny_records` admits through them. Each test registers it, inside
    `testing.isolated_site()`, and the site there was before is back after the test (a registration lasts for the
    process), so the registry guard sees every test leave the site as it found it. Registered for the session, it
    would be set up in the first test's set-up: the guard would fail that test and take the site away from the rest.
    No fixture of a wider scope reads the site."""
    with testing.isolated_site():
        site.register(site.Site(name="kilearn-run-tests",
                                admission=functools.partial(_admission, records=tiny_records)))
        yield site.current()


@pytest.fixture
def backoff():
    """The waits a call to a server asked for before each try again (`kilearn_run.serve`'s backoff), in order, with
    nothing slept. A test that retries asserts them: were the patch to stop reaching the backoff, the test would
    otherwise pass, only seconds slower."""
    waits: list[float] = []
    with patched(serve, _sleep=waits.append):
        yield waits


@pytest.fixture
def word_tokenizer(tmp_path):
    return word_level_tokenizer(tmp_path / "tok")


@pytest.fixture
def tiny_base(tmp_path, word_tokenizer):
    """A kilearn checkpoint artifact of the tiny model, with the word tokenizer's codec identity."""
    codec = Codec.load(word_tokenizer)
    model = km.build(tiny_config(), dtype=torch.float32, seed=0)
    (tmp_path / "base").mkdir()
    ck.save(model, tmp_path / "base" / "artifact", precision="fp32", codec=codec.identity)
    return tmp_path / "base" / "artifact"
