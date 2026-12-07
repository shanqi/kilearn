"""Learning-rate schedules: a pure function of the step, so a resumed run computes the same value."""

from __future__ import annotations

import math

from kilearn_run.recipe import ScheduleSpec

__all__ = ["lr_at"]


def lr_at(step: int, spec: ScheduleSpec, *, lr: float, total_steps: int) -> float:
    """The learning rate applied at optimizer step `step` (0-based). Warmup rises linearly from 0 to `lr` over
    `warmup_steps` steps (step 0 gets lr / warmup_steps, never 0); the decay then runs to `lr * min_lr_ratio` at the
    last step."""
    if step < 0 or total_steps < 1:
        raise ValueError("step must be nonnegative and total_steps positive")
    if spec.warmup_steps and step < spec.warmup_steps:
        return lr * (step + 1) / spec.warmup_steps
    if spec.kind == "constant":
        return lr
    floor = lr * spec.min_lr_ratio
    span = max(total_steps - spec.warmup_steps - 1, 1)
    progress = min(max(step - spec.warmup_steps, 0) / span, 1.0)
    if spec.kind == "linear":
        return floor + (lr - floor) * (1 - progress)
    if spec.kind == "cosine":
        return floor + (lr - floor) * 0.5 * (1 + math.cos(math.pi * progress))
    raise ValueError(f"unknown schedule {spec.kind!r}")
