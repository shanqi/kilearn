"""Routing replay for mixture-of-experts models: the experts a sampler chose, chosen again in the trainer's forward.

A mixture-of-experts layer sends each position to the top k of its experts by its router's scores. A trainer whose
scores differ slightly from the sampler's (other kernels, another precision, a quantized server) chooses other experts
at some positions, and its log-probability of a sampled token is then that of another computation: a gap between
trainer and sampler that no importance weight corrects. Replay gives the trainer the sampler's experts at every
recorded position. Their weights are recomputed from the trainer's own router scores at those experts, the way the
router weighs its own choice (for transformers' top-k routers: a softmax over every expert in fp32, gathered, divided
by its sum when the router normalises its top k), so the router keeps its gradient.

The recording is a batch field, `ROUTED`: an integer tensor [B, T, L, k] beside the input ids. At row b and position t
it holds, for each of the model's L routers in the order the forward runs them, the k experts the sampler chose for
the input token at t. -1 marks a position with no recording (padding; a row's last position, which a sampler never
runs forward). There the trainer chooses its own experts, and its output is exactly what it is without replay.

Only router classes registered in `ROUTERS` are replayed. A recording on a model with none of them is refused, and so
is one whose layer count, width k, expert ids or positions do not fit the model and the batch (`check`).
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator

import torch
from torch import nn

__all__ = ["ROUTED", "ROUTERS", "capture", "check", "replay", "routers", "summary"]

ROUTED = "routed_experts"


def _topk_softmax(router: nn.Module, logits: torch.Tensor, chosen: torch.Tensor) -> torch.Tensor:
    """transformers' top-k router (its forward returns logits, scores, indices): the softmax over every expert in fp32
    at the chosen experts, divided by their sum when it normalises its top k, in the logits' dtype."""
    weights = torch.softmax(logits, dtype=torch.float, dim=-1).gather(-1, chosen)
    if router.norm_topk_prob:
        weights = weights / weights.sum(dim=-1, keepdim=True)
    return weights.to(logits.dtype)


# A router class (by name) -> its weights at given experts. A class is added once a test shows that replaying its own
# choice changes nothing and replaying another choice is the forward with those experts (tests/test_routing.py).
ROUTERS: dict[str, Callable[[nn.Module, torch.Tensor, torch.Tensor], torch.Tensor]] = {
    "Qwen4ExpTextTopKRouter": _topk_softmax,
}


def routers(model: nn.Module) -> list[nn.Module]:
    """The model's replayable routers, in the order its forward runs them (its layers' order)."""
    return [m for m in model.modules() if type(m).__name__ in ROUTERS]


def check(model: nn.Module, batch) -> None:
    """Refuse, before any forward pass, a batch's recording that this model and batch cannot replay."""
    routed = batch.fields.get(ROUTED)
    if routed is None:
        return
    if not isinstance(routed, torch.Tensor) or routed.is_floating_point() or routed.dtype == torch.bool \
            or routed.is_complex() or routed.ndim != 4:
        raise ValueError(f"batch field {ROUTED!r} is an integer tensor [B, T, L, k]: the experts each router chose "
                         "at each position")
    found = routers(model)
    if not found:
        raise ValueError(f"this batch records routing and this model has no router kilearn can replay (it replays "
                         f"{sorted(ROUTERS)}): its forward would choose its own experts and train on another "
                         "computation than the sampler's")
    width = {int(r.top_k) for r in found}
    if tuple(routed.shape[:2]) != tuple(batch.input_ids.shape):
        raise ValueError(f"routing {list(routed.shape[:2])} must match input_ids {list(batch.input_ids.shape)}")
    if routed.shape[2] != len(found):
        raise ValueError(f"routing records {routed.shape[2]} layers; this model has {len(found)} routers")
    if width != {int(routed.shape[3])}:
        raise ValueError(f"routing records {routed.shape[3]} experts a position; this model's routers choose "
                         f"{sorted(width)}")
    if bool((routed < -1).any()):
        raise ValueError("routing holds an expert id below -1: -1 marks no recording, and an expert id is >= 0")
    recorded = routed >= 0
    if bool((recorded.any(-1) & ~recorded.all(-1)).any()):
        raise ValueError("a position's router has some of its k experts recorded and not others: a position is "
                         "recorded whole, or marked -1 whole")
    for layer, router in enumerate(found):
        if bool((routed[:, :, layer] >= int(router.num_experts)).any()):
            raise ValueError(f"routing at layer {layer} names an expert >= its {int(router.num_experts)} experts")
    ordered = routed.sort(dim=-1).values
    if bool(((ordered[..., 1:] == ordered[..., :-1]) & (ordered[..., 1:] >= 0)).any()):
        raise ValueError("routing names an expert twice for one position and layer: a router chooses k distinct "
                         "experts")


@contextlib.contextmanager
def replay(model: nn.Module, routed: torch.Tensor | None, report: dict | None = None) -> Iterator[None]:
    """Inside, the model's routers choose the recorded experts at every recorded position ([B, T, L, k], as `check`
    accepts; None replays nothing). Keep it open over the backward pass too: a checkpointed layer runs its forward
    again there. `report`, if given, counts each router's recorded positions ("positions") and those where its own
    choice was another set of experts ("differ") in its first call with gradient: the policy's forward, not a
    reference's (which runs without one) nor a checkpointed layer's second run in the backward pass."""
    if routed is None:
        yield
        return
    found = routers(model)
    rows, positions = routed.shape[0], routed.shape[1]
    layers = [routed[:, :, layer, :].reshape(rows * positions, -1) for layer in range(routed.shape[2])]
    counted: set[int] = set()

    def hook_for(layer: int, router: nn.Module):
        weights_at = ROUTERS[type(router).__name__]

        def hook(module: nn.Module, inputs, output):
            logits, scores, own = output
            chosen = layers[layer].to(device=own.device, dtype=own.dtype)
            if chosen.shape != own.shape:
                raise ValueError(f"routing replay: router {layer} ran over {own.shape[0]} positions; the recording "
                                 f"has {rows} x {positions}")
            recorded = (chosen[:, :1] >= 0)
            if report is not None and torch.is_grad_enabled() and layer not in counted:
                counted.add(layer)
                with torch.no_grad():
                    other = (own.sort(dim=-1).values != chosen.sort(dim=-1).values).any(-1) & recorded[:, 0]
                    report["positions"] = report.get("positions", 0) + int(recorded.sum())
                    report["differ"] = report.get("differ", 0) + int(other.sum())
            chosen = torch.where(recorded, chosen, own)
            # Where nothing was recorded the router's own scores stand as they were, bit for bit.
            return logits, torch.where(recorded, weights_at(module, logits, chosen), scores), chosen

        return hook

    handles = []
    try:
        for layer, router in enumerate(found):
            handles.append(router.register_forward_hook(hook_for(layer, router)))
        yield
    finally:
        for handle in handles:
            handle.remove()


@contextlib.contextmanager
def capture(model: nn.Module, out: list, *, rows: int) -> Iterator[None]:
    """Record the model's own routing: after forwards over `rows` rows inside, `out` holds one [rows, T, L, k] long
    tensor per forward, a recording `replay` takes (a sampler that is this model, or a test's)."""
    found = routers(model)
    calls: list[torch.Tensor] = []

    def hook(module, inputs, output):
        calls.append(output[2].detach().to("cpu", torch.long))

    handles = [r.register_forward_hook(hook) for r in found]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()
        for start in range(0, len(calls) - len(found) + 1, len(found)):
            layers = torch.stack(calls[start:start + len(found)], dim=1)  # [rows * T, L, k]
            out.append(layers.view(rows, -1, *layers.shape[1:]))


def summary(report: dict) -> dict:
    """A step's replay report: recorded positions over every router call, and the share where the trainer's own
    choice was another set of experts than the sampler's."""
    positions = int(report.get("positions", 0))
    return {"positions": positions, "differ": report.get("differ", 0) / positions if positions else None}
