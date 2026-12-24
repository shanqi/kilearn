"""T0: a recipe's CUDA allocator setting is applied when its backend is built, before CUDA starts.

CUDA's caching allocator reads its settings once, when CUDA starts, and a backend's `load` starts it. Applied at
`prepare`, after the load, `run_options.allocator` was refused ("CUDA has started") unless the job's environment
already said the same; so the option on its own never worked on a GPU. `backend_for(name, run_options=)` now applies
it as the backend is built, and `prepare` refuses a recipe whose allocator differs from that one. With no allocator
from the recipe, the project or the job's environment, a CUDA backend applies kilearn-run's default as it is built
(`defaults.CUDA_ALLOCATOR`); CPU and MPS get none. CUDA is mocked here (available; started by "load")."""

from __future__ import annotations

import os

import pytest
import torch

from kilearn_run import recipe as rc
from kilearn_run.device import backend_for
from kilearn_run.device import defaults as dd
from kilearn_run.device import options as ko
from kilearn_run.device.options import RunOptions
from kilearn_run.device.torch_backend import TorchBackend

pytestmark = pytest.mark.t0

EXPANDABLE = "expandable_segments:True"
OPT = rc.OptimizerSpec(kind="adamw", lr=1e-3, betas=(0.9, 0.95), weight_decay=0.0, eps=1e-8)
FULL = rc.ParamsSpec(kind="full", targets=None, rank=None, alpha=None)


@pytest.fixture
def cuda(monkeypatch):
    """CUDA that is available and starts when `started["now"]` is set (a backend's load starts it); no allocator in
    the environment."""
    for name in ko.ALLOC_ENV:
        monkeypatch.delenv(name, raising=False)
    started = {"now": False}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: started["now"])
    yield started
    for name in ko.ALLOC_ENV:
        os.environ.pop(name, None)


def test_a_recipes_allocator_is_set_when_its_backend_is_built_before_cuda_starts(cuda):
    # the negative control, the order before: CUDA started by the load with no allocator setting, and the option
    # applied afterwards, at prepare, is refused
    cuda["now"] = True
    with pytest.raises(ValueError, match="CUDA has started"):
        RunOptions(allocator=EXPANDABLE).apply_process("cuda:0")
    assert not any(name in os.environ for name in ko.ALLOC_ENV)
    # now: built for the recipe, the setting is in the environment before anything starts CUDA
    cuda["now"] = False
    backend = backend_for("torch:cuda:0", run_options={"allocator": EXPANDABLE, "compile": []})
    assert backend.start_allocator == EXPANDABLE and "allocator" in backend.start_applied["applied"]
    assert EXPANDABLE in {os.environ.get(name) for name in ko.ALLOC_ENV}
    cuda["now"] = True  # the load starts CUDA with it; nothing has to be applied again


def test_a_backend_with_no_allocator_given_gets_the_default_on_cuda_and_nothing_on_cpu_or_mps(cuda, monkeypatch):
    """Neither the recipe, nor the project, nor the job's environment gives an allocator: CUDA gets kilearn-run's
    default as the backend is built, before anything starts CUDA; CPU and MPS get nothing."""
    backend = backend_for("torch:cuda:0")
    assert backend.start_allocator == dd.CUDA_ALLOCATOR == EXPANDABLE and backend.allocator_from == "kilearn-run"
    assert "allocator" in backend.start_applied["applied"] and os.environ[ko.ALLOC_ENV[0]] == EXPANDABLE
    for name in ko.ALLOC_ENV:
        os.environ.pop(name, None)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)  # an Apple GPU, here or not
    for device in ("cpu", "mps"):
        other = TorchBackend(device)
        assert other.start_allocator is None and other.start_applied == {} and other.allocator_from is None
        assert not any(name in os.environ for name in ko.ALLOC_ENV)
    with pytest.raises(ValueError, match="allocator's settings as a string"):  # refused as it is built
        backend_for("torch:cuda:0", run_options={"allocator": 3})


def test_a_recipes_allocator_or_the_jobs_environment_replaces_the_default(cuda, monkeypatch):
    """A recipe that gives an allocator has it, not the default; a job whose environment sets one keeps its own and
    the default yields; a recipe whose allocator the environment contradicts is refused, as before."""
    from kilearn_run.run.runner import Runner
    from kilearn_run.testing import VALID

    gc = "garbage_collection_threshold:0.6"
    recipes = backend_for("torch:cuda:0", run_options={"allocator": gc})
    assert recipes.start_allocator == gc and recipes.allocator_from == "recipe" and os.environ[ko.ALLOC_ENV[0]] == gc
    os.environ.pop(ko.ALLOC_ENV[0])
    on_cuda = {**VALID, "backend": "torch:cuda:0"}
    assert Runner(rc.from_dict(on_cuda), "runs").backend.allocator_from == "kilearn-run"  # a run's backend: the same
    os.environ.pop(ko.ALLOC_ENV[0])
    given = Runner(rc.from_dict({**on_cuda, "run_options": {"allocator": gc}}), "runs").backend
    assert given.start_allocator == gc and given.allocator_from == "recipe"
    os.environ.pop(ko.ALLOC_ENV[0])
    monkeypatch.setenv(ko.ALLOC_ENV[1], "expandable_segments:False")  # the job's own setting
    jobs = backend_for("torch:cuda:0")
    assert jobs.start_allocator is None and jobs.allocator_from == "environment"
    assert ko.ALLOC_ENV[0] not in os.environ and os.environ[ko.ALLOC_ENV[1]] == "expandable_segments:False"
    with pytest.raises(ValueError, match="the environment sets the allocator otherwise"):
        backend_for("torch:cuda:0", run_options={"allocator": EXPANDABLE})


def test_a_cuda_run_with_the_default_prepares_and_its_facts_name_the_allocator(cuda, tiny_base, admit, monkeypatch):
    """A recipe that gives no allocator prepares on a backend that applied the default (it does not differ from it),
    runs with it, and the facts name it and where it came from; a recipe that gives another one is refused at
    prepare, as one that differs from a project's is. The model stays on the CPU: CUDA is mocked."""
    from types import SimpleNamespace

    cpu = backend_for("torch:cpu")
    backend = backend_for("torch:cuda:0")
    session = backend.prepare(cpu.load(tiny_base, base_dtype="fp32"), params=FULL, precision="fp32", optimizer=OPT,
                              admit=admit)
    assert session.run is not None and backend.options.allocator == EXPANDABLE
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda device: SimpleNamespace(name="a card", total_memory=1, major=9, minor=0))
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    facts = backend.facts()
    assert facts["allocator"] == {"settings": EXPANDABLE, "from": "kilearn-run"}
    assert facts["current_device"] == 0  # the card this process asks for when it asks no tensor's
    assert "allocator" not in cpu.facts() and "current_device" not in cpu.facts()  # the CPU's facts are as they were
    os.environ.pop(ko.ALLOC_ENV[0])
    other = backend_for("torch:cuda:0")
    with pytest.raises(ValueError, match="differs from 'expandable_segments:True'"):
        other.prepare(cpu.load(tiny_base, base_dtype="fp32"), params=FULL, precision="fp32", optimizer=OPT,
                      admit=admit, run_options={"allocator": "garbage_collection_threshold:0.6"})


def test_prepare_refuses_a_recipe_whose_allocator_differs_from_the_one_applied_at_start(tiny_base, admit):
    """On the CPU the allocator acts on nothing (skipped), so prepare can run here: the same setting is accepted and
    listed as skipped, another is refused, and a backend built without a recipe takes the recipe's as before."""
    same = backend_for("torch:cpu", run_options={"allocator": EXPANDABLE})
    session = same.prepare(same.load(tiny_base, base_dtype="fp32"), params=FULL, precision="fp32", optimizer=OPT,
                           admit=admit, run_options={"allocator": EXPANDABLE})
    assert session.run is not None and same.facts()["run_options_applied"]["skipped"].count("allocator") == 1
    other = backend_for("torch:cpu", run_options={"allocator": EXPANDABLE})
    with pytest.raises(ValueError, match="differs from 'expandable_segments:True'"):
        other.prepare(other.load(tiny_base, base_dtype="fp32"), params=FULL, precision="fp32", optimizer=OPT,
                      admit=admit, run_options={"allocator": "garbage_collection_threshold:0.6"})
    plain = backend_for("torch:cpu")  # the negative control: no allocator at start, nothing to differ from
    plain.prepare(plain.load(tiny_base, base_dtype="fp32"), params=FULL, precision="fp32", optimizer=OPT,
                  admit=admit, run_options={"allocator": "garbage_collection_threshold:0.6"})
    assert "allocator" in plain.facts()["run_options_applied"]["skipped"]


def test_replicas_are_built_with_the_recipes_options():
    from kilearn_run.device.replicated import ReplicatedBackend

    backend = ReplicatedBackend(["cpu", "cpu"], run_options={"allocator": EXPANDABLE})
    assert backend.start_allocator == EXPANDABLE and backend._run_options == {"allocator": EXPANDABLE}
    assert ReplicatedBackend(["cpu", "cpu"])._run_options == {}


def test_the_runner_and_the_rollout_trainer_build_their_backend_for_the_recipe(tmp_path):
    from kilearn_run.run.runner import Runner
    from kilearn_run.testing import VALID

    recipe = rc.from_dict({**VALID, "run_options": {"allocator": EXPANDABLE}})
    assert Runner(recipe, tmp_path / "runs").backend.start_allocator == EXPANDABLE
    assert Runner(rc.from_dict(VALID), tmp_path / "runs").backend.start_allocator is None


def test_a_runner_builds_its_backend_through_kilearn_run_device_so_a_patch_of_it_reaches_the_runner(tmp_path):
    """A test that replaces how a backend is built does `patched(kilearn_run.device, backend_for=...)`. The runner
    reads `backend_for` through the package when it is made, so the patch reaches it; a runner that bound it at import
    would build a real backend under the patch. A runner given a backend builds none."""
    import kilearn_run.device
    from kilearn.testing import patched
    from kilearn_run.run.runner import Runner
    from kilearn_run.testing import VALID

    recipe, built = rc.from_dict({**VALID, "run_options": {"allocator": EXPANDABLE}}), []

    def backend_for(name, *, run_options=None):
        built.append((name, run_options))
        return "built"

    with patched(kilearn_run.device, backend_for=backend_for):
        assert Runner(recipe, tmp_path / "runs").backend == "built"
        assert Runner(recipe, tmp_path / "runs", backend="given").backend == "given"
    assert built == [(recipe.backend, recipe.run_options)]


@pytest.fixture
def site_allocator():
    """A project whose site sets the CUDA allocator for its cards (a RunOptions field, as `device_defaults` may),
    registered inside `isolated_site()`: the site's list is filled in place, so every module that reads it sees it."""
    from kilearn_run import site
    from kilearn_run.testing import isolated_site

    with isolated_site():
        site.register(site.Site(name="a-project",
                                device_defaults=lambda kind: {"allocator": EXPANDABLE} if kind == "cuda" else {}))
        yield


def test_a_projects_allocator_is_set_when_the_backend_is_built_and_a_recipes_wins(cuda, site_allocator):
    """A site's allocator is read when CUDA starts too, so it is applied as the backend is built, before the load; at
    prepare it would only be refused ("CUDA has started"), on every run. A recipe that gives its own still wins. The
    site's setting is kilearn-run's default too, so where it came from is what shows the site was read."""
    backend = backend_for("torch:cuda:0")
    assert backend.start_allocator == EXPANDABLE and "allocator" in backend.start_applied["applied"]
    assert backend.allocator_from == "project"  # without the site: "kilearn-run", the same setting
    assert EXPANDABLE in {os.environ.get(name) for name in ko.ALLOC_ENV}  # set before anything started CUDA
    for name in ko.ALLOC_ENV:
        os.environ.pop(name, None)
    recipes = backend_for("torch:cuda:0", run_options={"allocator": "garbage_collection_threshold:0.6"})
    assert recipes.start_allocator == "garbage_collection_threshold:0.6"


def test_a_backend_that_is_refused_leaves_no_allocator_setting_behind(cuda, monkeypatch):
    """The recipe's allocator is set first, before the checks that can refuse the backend; a refused one puts the
    environment back, so the next backend in the process is not refused for a setting nobody holds."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="CUDA is not available"):
        backend_for("torch:cuda:0", run_options={"allocator": EXPANDABLE})
    assert not any(name in os.environ for name in ko.ALLOC_ENV)
    monkeypatch.setenv(ko.ALLOC_ENV[0], EXPANDABLE)  # one the job's environment set is left as it was
    with pytest.raises(ValueError, match="CUDA is not available"):
        backend_for("torch:cuda:0", run_options={"allocator": EXPANDABLE})
    assert os.environ[ko.ALLOC_ENV[0]] == EXPANDABLE
