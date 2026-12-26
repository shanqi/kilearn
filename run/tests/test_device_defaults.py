"""T0: a project's options for a device (its site's `device_defaults`, read through `kilearn_run.device.defaults`): called
when a backend starts and prepares, its options under a recipe's, and its refusal stopping the backend before anything
touches the device."""

from __future__ import annotations

import subprocess
import sys

import pytest

from kilearn_run import site
from kilearn_run.device import backend_for
from kilearn_run.device import defaults as dd
from kilearn_run.testing import isolated_site

pytestmark = pytest.mark.t0


@pytest.fixture
def provider():
    """No site for the test, and the one there was back after it: a registration lasts for the process."""
    with isolated_site():
        yield


def test_without_a_provider_a_backend_starts_with_no_options(provider):
    assert site.current() is None and dd.for_device("mps") == {} and dd.for_device("cpu") == {}
    options = dd.run_options("cpu")
    assert options.record() == {"tf32": False}  # the recipe's own tf32 field is always applied
    assert backend_for("torch:cpu").device_options.record() == {}


def test_a_projects_options_sit_under_the_recipes_and_its_refusal_stops_the_backend(provider):
    seen = []

    def ours(device_type):
        seen.append(device_type)
        if device_type == "cuda":
            raise ValueError("this project no longer honours $OLD_LEVER")
        return {"mps_pool_trim": True, "compile": ("LoRALinear",)} if device_type == "cpu" else {}

    site.register(site.Site(name="a-project", device_defaults=ours))
    site.register(site.Site(name="a-project", device_defaults=ours))  # the same project again: replaced
    assert site.current().name == "a-project"
    assert dd.run_options("cpu").compile == ("LoRALinear",) and dd.run_options("cpu").mps_pool_trim is True
    given = dd.run_options("cpu", {"compile": ["Norm"], "mps_pool_trim": False})
    assert given.compile == ("Norm",) and given.mps_pool_trim is False  # the recipe's record wins key by key
    assert dd.run_options("mps").compile == ()  # another kind of device, the provider's own answer
    backend = backend_for("torch:cpu")
    assert backend.device_options.compile == ("LoRALinear",) and seen[-1] == "cpu"
    with pytest.raises(ValueError, match="OLD_LEVER"):
        dd.for_device("cuda")
    with pytest.raises(ValueError, match="runs for a-project"):
        site.register(site.Site(name="another", device_defaults=lambda device_type: {}))
    site.register(site.Site(name="a-project", device_defaults=lambda device_type: ["compile"]))
    with pytest.raises(TypeError, match="not a mapping"):
        dd.for_device("cpu")
    for bad, says in ((dict(name="a-project", device_defaults=3), "callable or None"), (dict(name=""), "named")):
        with pytest.raises(ValueError, match=says):
            site.Site(**bad)


def test_a_refusing_provider_stops_the_backend_before_it_exists(provider):
    def refuse(device_type):
        raise ValueError("refused on " + device_type)

    site.register(site.Site(name="a-project", device_defaults=refuse))
    with pytest.raises(ValueError, match="refused on cpu"):
        backend_for("torch:cpu")
    with isolated_site():
        assert backend_for("torch:cpu").name == "torch:cpu"  # the negative control: without it the backend starts
    with pytest.raises(ValueError, match="refused on cpu"):  # and it is back after the block
        backend_for("torch:cpu")


def test_the_recipe_fields_map_as_the_backend_always_applied_them(provider):
    plain = dd.run_options("cuda")
    assert plain.recompute is None and plain.tf32 is False and plain.deterministic is None
    every = dd.run_options("cuda", activation_checkpointing=True, deterministic=True, tf32=True)
    assert every.recompute.record() == {"every": 1} and every.tf32 is True and every.deterministic is True
    kept = dd.run_options("cuda", {"recompute": {"keep_every": 3}}, activation_checkpointing=True)
    assert kept.recompute.record() == {"keep_every": 3}
    assert dd.at_start_unset() == {"mps_high_watermark": None, "mps_low_watermark": None, "mps_fp32_rotary": False}


def test_the_device_package_and_its_defaults_load_without_torch():
    code = ("import sys, kilearn_run.site, kilearn_run.device, kilearn_run.device.defaults, kilearn_run.device.passes; "
            "print('torch' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert out == "False"
    code = "import sys, kilearn_run.device as d; d.RunOptions; print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert out == "True"  # the negative control: a name that needs torch brings it when first used
