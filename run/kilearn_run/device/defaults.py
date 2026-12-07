"""A project's options for a device, and the options a recipe's run uses there (run/README.md, "Backends").

A project may have options it wants on a kind of device whenever a recipe says nothing: allocator watermarks it has
measured on its machines, say. They are its site's `device_defaults` (`kilearn_run.site`). A backend asks for them when
it starts on a device, before anything touches the device, and again when it prepares a model; the site may raise to
refuse to run there (an environment the project no longer honours, say). Without a site a backend starts with no
options of a project's.

kilearn-run has one default of its own: on CUDA, the caching allocator's `CUDA_ALLOCATOR` (expandable segments), which
a backend sets as it is built when neither the recipe nor the project gives an allocator and the job's environment
sets none (`PYTORCH_ALLOC_CONF`, `PYTORCH_CUDA_ALLOC_CONF`); CPU and MPS get nothing. A recipe that wants another
gives it (`run_options.allocator`, `"expandable_segments:False"` for the allocator's own default).

`run_options` builds the options a recipe's run uses: the recipe's `run_options` record over the project's defaults
for the device, with the recipe's own `activation_checkpointing`, `deterministic` and `tf32`. This module imports no
torch until `run_options` is called.
"""

from __future__ import annotations

from typing import Mapping

__all__ = ["AT_START", "at_start_unset", "for_device", "run_options"]


# Options a backend applies when it starts and loads, before a recipe is known: a recipe may restate them, not change
# them.
AT_START = ("mps_high_watermark", "mps_low_watermark", "mps_fp32_rotary")

# kilearn-run's allocator on CUDA when nothing else gives one: segments that grow in place, so a long run's changing
# shapes do not fragment the pool into blocks no request fits.
CUDA_ALLOCATOR = "expandable_segments:True"

def for_device(device_type: str) -> dict:
    """The project's options on a kind of device (`cpu`, `mps`, `cuda`), as `RunOptions` fields: its site's
    `device_defaults`, {} without one. The site may refuse by raising."""
    from kilearn_run import site

    return site.device_defaults(device_type)


def run_options(device_type: str, record: Mapping | None = None, *, activation_checkpointing: bool = False,
                deterministic: bool = False, tf32: bool = False):
    """The options a recipe's run uses on `device_type`: its `run_options` record over the project's defaults for the
    device, with the recipe's own fields. `activation_checkpointing` without a `recompute` pattern is every layer;
    `tf32` sets both flags either way; `deterministic: false` leaves torch's setting alone."""
    from kilearn import model as km

    from kilearn_run.device.options import RunOptions

    values = for_device(device_type)
    given = RunOptions.from_record(record or {})
    values.update({name: getattr(given, name) for name in (record or {})})
    if activation_checkpointing and values.get("recompute") is None:
        values["recompute"] = km.Recompute(every=1)
    values["tf32"] = bool(tf32)
    values["deterministic"] = True if deterministic else None
    return RunOptions(**values)


def at_start_unset() -> dict:
    """The `AT_START` options at their defaults: what `prepare` applies in their place, since the backend applied them
    when it started and loaded."""
    from kilearn_run.device.options import RunOptions

    return {name: getattr(RunOptions(), name) for name in AT_START}
