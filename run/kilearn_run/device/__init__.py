"""How a run uses its device (run/README.md, "Backends" and "Run options").

- `options.RunOptions`: the typed options of how a run uses its device, applied in one place and recorded.
- `defaults`: a project's options for a kind of device, and the options a recipe's run uses there.
- `base`: the backend contract (`Backend`, `Loaded`, `Session`); `torch_backend.TorchBackend`, kilearn's loop on one
  PyTorch device; `replicated.ReplicatedBackend`, one replica per device.
- `passes.spread`, `precision`, `profiling`: how a step's passes are spread, the base-dtype check, where a step's time
  goes.

`backend_for(name)` is an explicit table, not a registry. The names below are imported on first use, so that
`kilearn_run.device.passes` and `kilearn_run.device.defaults` load without torch.
"""

from __future__ import annotations

import importlib

_LAZY = {
    "RunOptions": "options", "SDP_BACKENDS": "options", "compile_modules": "options",
    "gated_delta_by_blocks": "options", "rotary_angles_in_fp32": "options", "Backend": "base", "Loaded": "base", "Session": "base",
}

__all__ = ["Backend", "Loaded", "RunOptions", "SDP_BACKENDS", "Session", "backend_for", "compile_modules",
           "first_device", "gated_delta_by_blocks", "rotary_angles_in_fp32"]


def __getattr__(name: str):
    if name in _LAZY:
        value = getattr(importlib.import_module(f"kilearn_run.device.{_LAZY[name]}"), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def backend_for(name: str, *, run_options=None):
    """The backend a recipe names: `torch:cpu`, `torch:mps`, `torch:cuda[:N]`, or `torch:cuda:0,1,...` for a replica on
    each of several devices. `run_options` is the recipe's record, when the backend is built for a recipe: its CUDA
    allocator is applied as the backend is built, before CUDA starts."""
    head = name.split(":")
    if head[0] == "torch":
        from kilearn_run.device.torch_backend import TorchBackend

        if len(head) == 3 and "," in head[2]:  # torch:cuda:0,1,2,3 — a replica per device
            from kilearn_run.device.replicated import ReplicatedBackend

            return ReplicatedBackend([f"{head[1]}:{index}" for index in head[2].split(",")], run_options=run_options)
        return TorchBackend(":".join(head[1:]) or "cpu", run_options=run_options)
    if head[0] == "mlx":
        raise ValueError("the mlx backend has no passing conformance record yet; use torch:mps on this machine")
    raise ValueError(f"unknown backend {name!r}")


def first_device(name: str) -> str:
    """The backend on the first device of a replicated one, the name itself otherwise: `torch:cuda:0,1` trains on
    two cards, and what reads the run afterwards (a probe) answers on one."""
    head = name.split(":")
    if len(head) == 3 and "," in head[2]:
        return ":".join([*head[:2], head[2].split(",")[0]])
    return name
