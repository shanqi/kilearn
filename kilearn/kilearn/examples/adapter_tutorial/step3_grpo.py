"""Part 3 — reinforcement learning into a LoRA adapter (GRPO), with a shuffled-reward control.

    python step3_grpo.py

The adapter is only a container; the training signal decides what it learns. Here a verifiable reward — the
fraction of generated tokens that come from domain 1 — trains a LoRA over a frozen base:

  sample 4 responses per prompt from base + adapter  →  score each  →  advantage = reward − mean of its group
  →  loss = −advantage · log π(response)  (one on-policy step per batch, so no importance ratio is needed)

Dr. GRPO form: no division by the group's standard deviation, and the loss is summed over response tokens and divided
by a constant, not by each response's length. The control shuffles rewards across samples; it must not teach the task.
"""

from __future__ import annotations

import copy
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model

from . import common

PROMPTS, PER_PROMPT, NEW, PROMPT_LEN = 8, 4, 6, 4


def prompts(n: int, seed: int) -> torch.Tensor:
    return torch.tensor([s[:PROMPT_LEN] for s in common.domain_text(n, seed=seed)])


@torch.no_grad()
def sample(model, prompt_ids: torch.Tensor, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    seqs = prompt_ids.clone()
    for _ in range(NEW):
        probs = torch.softmax(model(input_ids=seqs).logits[:, -1].float(), -1)
        seqs = torch.cat([seqs, torch.multinomial(probs, 1, generator=g)], 1)
    return seqs


def reward(seqs: torch.Tensor) -> torch.Tensor:
    response = seqs[:, PROMPT_LEN:]
    return ((response >= common.WIDTH) & (response < 2 * common.WIDTH)).float().mean(1)


def response_logprob(model, seqs: torch.Tensor) -> torch.Tensor:
    """Sum of log π over each response's tokens, [B]."""
    logp = torch.log_softmax(model(input_ids=seqs[:, :-1]).logits.float(), -1)
    token = logp.gather(-1, seqs[:, 1:, None]).squeeze(-1)
    return token[:, PROMPT_LEN - 1:].sum(1)


def train_grpo(model, steps: int, shuffle: bool, lr: float = 3e-2) -> None:
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    g = torch.Generator().manual_seed(1)
    for step in range(steps):
        model.eval()  # sampling and the gradient pass use the same numerics (no dropout): the policy is on-policy
        seqs = sample(model, prompts(PROMPTS, seed=step).repeat_interleave(PER_PROMPT, 0), seed=step)
        r = reward(seqs)
        if shuffle:
            r = r[torch.randperm(len(r), generator=g)]
        adv = r.view(PROMPTS, PER_PROMPT)
        adv = (adv - adv.mean(1, keepdim=True)).flatten()
        loss = -(adv * response_logprob(model, seqs)).sum() / (len(seqs) * NEW)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()


def mean_reward(model) -> float:
    return float(reward(sample(model.eval(), prompts(32, seed=999), seed=999)).mean())


def main(steps: int = 30) -> dict:
    base = common.pretrained_base()
    out = {"before": mean_reward(base)}
    for name, shuffle in (("after", False), ("after_shuffled_rewards", True)):
        model = get_peft_model(copy.deepcopy(base), LoraConfig(r=8, lora_alpha=16, target_modules="all-linear",
                                                                task_type="CAUSAL_LM"))
        train_grpo(model, steps, shuffle)
        out[name] = mean_reward(model)
    return out


if __name__ == "__main__":
    print("  ".join(f"{k} {v:.3f}" for k, v in main().items()))
