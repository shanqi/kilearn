"""RL and on-policy distillation into a LoRA adapter — one signal, two advantages.

    .venv/bin/python -m kilearn.examples.adapters.lora_rl

An adapter can be trained with different objectives over the same frozen base. This example demonstrates two signals:

- **RL (GRPO, Dr.GRPO form)**: sample 4 responses per prompt from base + adapter, score them with a verifiable reward,
  advantage = reward − group mean. Negative control: shuffled rewards must not teach the task. On this toy they do
  worse than nothing — reward 0.21 → 0.02 — because noise at an adapter learning rate still moves the policy a long
  way. A flat curve is not what random rewards produce; compare against the control, not against zero.
- **OPD**: sample from base + adapter, score each sampled token with a teacher, advantage = −(log π_student −
  log π_teacher). Null form: teacher = student gives exactly zero update.

Rollouts come from the adapted model itself — on a GPU, vLLM serving the base with this adapter loaded (multi-LoRA),
with only adapter weights synced after each step. The loss masks tokens whose trainer/sampler ratio leaves [0.5, 2],
which bounds the damage from engine numerics.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import torch

from . import _tiny

from kilearn import adapters as ka
from kilearn import advantages as kadv
from kilearn import loop
from kilearn import rollout as kr
from kilearn import signals as ks

PROMPTS, PER_PROMPT, NEW_TOKENS = 8, 4, 6


def prompts(n: int, seed: int) -> torch.Tensor:
    return torch.tensor([s[:4] for s in _tiny.domain_text(n, seed=seed)])


def reward(batch: ks.Batch) -> torch.Tensor:
    """Verifiable: the fraction of response tokens from domain 1."""
    response = batch.labels.masked_fill(~batch.loss_mask, -1)
    hits = ((response >= _tiny.WIDTH) & (response < 2 * _tiny.WIDTH)).sum(1).float()
    return hits / batch.loss_mask.sum(1)


def mean_reward(model) -> float:
    return float(reward(kr.sample(model, prompts(32, seed=999), NEW_TOKENS, seed=999)).mean())


def rl_batches(model, shuffle: bool):
    g = torch.Generator().manual_seed(0)
    for step in range(10_000):
        batch = kr.sample(model, prompts(PROMPTS, seed=step).repeat_interleave(PER_PROMPT, 0), NEW_TOKENS, seed=step)
        r = reward(batch)
        if shuffle:  # the negative control: rewards no longer belong to the samples they score
            r = r[torch.randperm(len(r), generator=g)]
        groups = torch.arange(PROMPTS).repeat_interleave(PER_PROMPT)
        yield kr.with_fields(batch, advantages=kadv.grpo(r, groups, batch.loss_mask))


def opd_batches(student, teacher):
    for step in range(10_000):
        batch = kr.sample(student, prompts(PROMPTS * PER_PROMPT, seed=step), NEW_TOKENS, seed=step)
        teacher_lp = kr.logprobs_of(teacher, batch)
        yield kr.with_fields(batch, advantages=kadv.opd(kr.student_logprobs(batch), teacher_lp, batch.loss_mask))


def adapter(model, lr: float = 3e-2):
    params = ka.LoRA(targets=_tiny.ALL_LINEAR, rank=8, alpha=16.0)
    params.apply(model)
    return params, torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)


def rl(workdir: Path, shuffle: bool = False, steps: int = 30) -> tuple[float, float]:
    model, _ = _tiny.pretrained_base(workdir)
    before = mean_reward(model)
    params, optimizer = adapter(model)
    loop.train(model, params, rl_batches(model, shuffle), [ks.PolicyGradient(aggregation="constant")], "fp32",
               optimizer=optimizer, steps=steps)
    return before, mean_reward(model)


def opd(workdir: Path, steps: int = 30) -> tuple[float, float]:
    """Distill from a frozen teacher carrying an RL-trained adapter. Teacher and student share the same base."""
    teacher, _ = _tiny.pretrained_base(workdir / "teacher")
    params, optimizer = adapter(teacher)
    loop.train(teacher, params, rl_batches(teacher, False), [ks.PolicyGradient(aggregation="constant")], "fp32",
               optimizer=optimizer, steps=steps)
    teacher.eval().requires_grad_(False)

    student, _ = _tiny.pretrained_base(workdir / "student")
    before = mean_reward(student)
    params, optimizer = adapter(student)
    loop.train(student, params, opd_batches(student, teacher), [ks.PolicyGradient()], "fp32",
               optimizer=optimizer, steps=steps)
    return before, mean_reward(student)


def main(workdir: Path) -> dict:
    rl_before, rl_after = rl(workdir / "rl")
    _, shuffled_after = rl(workdir / "shuffled", shuffle=True)
    opd_before, opd_after = opd(workdir / "opd")
    return {"rl_before": rl_before, "rl_after": rl_after, "rl_shuffled_after": shuffled_after,
            "opd_before": opd_before, "opd_after": opd_after}


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        print("  ".join(f"{k} {v:.3f}" for k, v in main(Path(d)).items()))
