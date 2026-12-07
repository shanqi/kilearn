"""Where a training step's time goes: the measurement a throughput lever is chosen from.

Two readings of the same step function, each over its own steps, because each one's instrument would disturb the
other's clock:

- **operators**: PyTorch's profiler, self device time per operator over forward, backward and the optimizer;
- **modules**: a hook on every module that waits for the device and reads the clock, giving the forward time spent
  inside each module class. The times are inclusive, so a block's time contains its children's; backward is not
  attributed to modules, and is read as the step's time less the model's own forward.
"""

from __future__ import annotations

import time
from collections import defaultdict
from typing import Callable

import torch
from torch import nn

__all__ = ["modules", "operators"]


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def operators(fn: Callable[[], object], *, device: torch.device, steps: int, top: int = 40) -> dict:
    """`fn` run `steps` times under the profiler: the operators that hold the most device time themselves."""
    from torch.profiler import ProfilerActivity, profile

    activities = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if device.type == "cuda" else [])
    _sync(device)
    t0 = time.perf_counter()
    with profile(activities=activities) as prof:
        for _ in range(steps):
            fn()
        _sync(device)
    seconds = time.perf_counter() - t0
    rows = []
    for e in prof.key_averages():
        own_device = getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0))
        rows.append({"name": e.key, "calls": e.count, "self_device_s": own_device / 1e6,
                     "self_cpu_s": e.self_cpu_time_total / 1e6})
    key = "self_device_s" if device.type == "cuda" else "self_cpu_s"
    rows.sort(key=lambda r: -r[key])
    total = sum(r[key] for r in rows)
    for r in rows:
        r["share"] = r[key] / total if total else 0.0
    return {"steps": steps, "seconds_per_step": seconds / steps, "sorted_by": key, "total_s": total,
            "operators": rows[:top]}


def modules(model: nn.Module, fn: Callable[[], object], *, device: torch.device, steps: int) -> dict:
    """`fn` run `steps` times with a clock on every module's forward: inclusive forward seconds per module class."""
    spent: dict[str, float] = defaultdict(float)
    calls: dict[str, int] = defaultdict(int)
    started: dict[int, list[float]] = defaultdict(list)   # a stack per module: activation checkpointing re-enters
    root = id(model)
    root_time = 0.0

    def before(module, args, kwargs=None):
        _sync(device)
        started[id(module)].append(time.perf_counter())

    def after(module, args, output):
        nonlocal root_time
        _sync(device)
        took = time.perf_counter() - started[id(module)].pop()
        name = type(module).__name__
        spent[name] += took
        calls[name] += 1
        if id(module) == root:
            root_time += took

    handles = []
    for module in model.modules():
        handles.append(module.register_forward_pre_hook(before))
        handles.append(module.register_forward_hook(after))
    try:
        _sync(device)
        t0 = time.perf_counter()
        for _ in range(steps):
            fn()
        _sync(device)
        seconds = time.perf_counter() - t0
    finally:
        for handle in handles:
            handle.remove()
    rows = [{"class": name, "calls": calls[name] // steps, "forward_s": spent[name] / steps,
             "share_of_forward": spent[name] / root_time if root_time else 0.0}
            for name in sorted(spent, key=lambda n: -spent[n])]
    return {"steps": steps, "seconds_per_step_with_hooks": seconds / steps, "forward_s": root_time / steps,
            "outside_forward_s": (seconds - root_time) / steps, "modules": rows}
