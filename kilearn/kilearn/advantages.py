"""Advantages: where OPD and RL differ. Computed on the CPU side from batch data only — never inside the loop."""

from __future__ import annotations

import torch

__all__ = ["grpo", "opd"]


SCALES = ("none", "std")


def grpo(rewards: torch.Tensor, groups: torch.Tensor, loss_mask: torch.Tensor, *, scale: str = "none",
         eps: float = 1e-6) -> torch.Tensor:
    """Per-sequence advantage r − mean(r in its group), on every response token. Dr.GRPO: no division by std.

    rewards [B], groups [B] (which prompt each sample came from), loss_mask [B, T] → advantages [B, T]. A group of
    one, or a group whose rewards are all equal, gets exactly zero.

    `scale` "std" divides by the group's population standard deviation plus `eps`, as the original GRPO does; "none",
    the default, is Dr.GRPO, unchanged.
    """
    if scale not in SCALES:
        raise ValueError(f"grpo's scale is one of {SCALES}, got {scale!r}")
    if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not eps >= 0 or eps == float("inf"):
        raise ValueError("eps must be a finite number >= 0")
    if (rewards.ndim != 1 or groups.shape != rewards.shape or loss_mask.ndim != 2
            or loss_mask.shape[0] != rewards.shape[0]):
        raise ValueError(f"grpo needs rewards [B], groups [B] and loss_mask [B, T] over the same B rows, got "
                         f"{list(rewards.shape)}, {list(groups.shape)} and {list(loss_mask.shape)}")
    adv = torch.empty_like(rewards, dtype=torch.float32)
    for g in groups.unique():
        members = groups == g
        r = rewards[members].float()
        # The null form is exact by construction: the mean of equal floats need not round back to their value, and
        # AdamW turns a 3e-8 advantage into a full-size update (with a mean, 2495 of 18045 equal groups were nonzero).
        centred = torch.zeros_like(r) if bool((r == r[0]).all()) else r - r.mean()
        if scale == "std" and bool(centred.any()):  # an equal group stays exactly zero, whatever eps is
            centred = centred / (r.std(unbiased=False) + eps)
        adv[members] = centred
    return adv[:, None] * loss_mask.float()


def opd(student_logprobs: torch.Tensor, teacher_logprobs: torch.Tensor, loss_mask: torch.Tensor,
        coef: float = 1.0) -> torch.Tensor:
    """Per-token advantage −coef · (log π_student − log π_teacher) at the sampled tokens (reverse KL, on-policy).

    `student_logprobs` are the student's at temperature 1 — `rollout.student_logprobs(batch)` hands over the
    sampler's record only when it sampled at 1; otherwise score with `rollout.logprobs_of(student, batch)`.
    Teacher = student gives zero everywhere — the null form.
    """
    if student_logprobs.shape != teacher_logprobs.shape or student_logprobs.shape != loss_mask.shape:
        raise ValueError("opd needs student_logprobs, teacher_logprobs and loss_mask of one shape [B, T]")
    return -coef * (student_logprobs - teacher_logprobs) * loss_mask.float()
