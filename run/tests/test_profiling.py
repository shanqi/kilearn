"""T0: the step profiler (`kilearn_run.device.profiling`) reads a step two ways without changing what the step does. Moved
from the downstream project that wrote it (its names are kept)."""

import pytest
import torch
from torch import nn

from kilearn_run.device import profiling

pytestmark = pytest.mark.t0


def _step_on(model: nn.Module):
    x = torch.randn(4, 8)

    def step():
        model.zero_grad()
        model(x).sum().backward()

    return step


def test_operators_rank_by_own_time_and_shares_sum_to_one():
    model = nn.Sequential(nn.Linear(8, 16), nn.Tanh(), nn.Linear(16, 2))
    result = profiling.operators(_step_on(model), device=torch.device("cpu"), steps=2, top=1000)
    assert result["steps"] == 2 and result["sorted_by"] == "self_cpu_s" and result["seconds_per_step"] > 0
    times = [r["self_cpu_s"] for r in result["operators"]]
    assert times == sorted(times, reverse=True)
    assert abs(sum(r["share"] for r in result["operators"]) - 1.0) < 1e-6
    assert any("linear" in r["name"] or "addmm" in r["name"] for r in result["operators"])


def test_modules_are_inclusive_per_class_and_hooks_are_removed():
    model = nn.Sequential(nn.Linear(8, 16), nn.Tanh(), nn.Linear(16, 2))
    result = profiling.modules(model, _step_on(model), device=torch.device("cpu"), steps=3)
    by_class = {r["class"]: r for r in result["modules"]}
    assert by_class["Sequential"]["calls"] == 1 and by_class["Linear"]["calls"] == 2 and by_class["Tanh"]["calls"] == 1
    assert abs(by_class["Sequential"]["share_of_forward"] - 1.0) < 1e-9
    assert by_class["Linear"]["forward_s"] <= by_class["Sequential"]["forward_s"]
    assert result["forward_s"] > 0 and result["outside_forward_s"] > 0   # backward is outside the forward
    assert all(not m._forward_hooks and not m._forward_pre_hooks for m in model.modules())


def test_module_classes_come_by_their_forward_time_the_slowest_first():
    """The table a throughput lever is chosen from reads top down: the root module first (it holds every other), then
    each class by the time its forward took. A slow class named late in the alphabet comes before a fast one named
    early (the negative control of a table in name order)."""

    class Zslow(nn.Module):
        def forward(self, x):
            for _ in range(200):
                x = torch.tanh(x @ torch.eye(x.shape[-1]))
            return x

    class Afast(nn.Module):
        def forward(self, x):
            return x

    model = nn.Sequential(Afast(), Zslow(), nn.Linear(8, 2))
    rows = profiling.modules(model, _step_on(model), device=torch.device("cpu"), steps=2)["modules"]
    times = [r["forward_s"] for r in rows]
    assert times == sorted(times, reverse=True) and rows[0]["class"] == "Sequential"
    names = [r["class"] for r in rows]
    assert names.index("Zslow") < names.index("Afast")
