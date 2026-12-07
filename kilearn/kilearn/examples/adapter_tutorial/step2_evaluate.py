"""Part 2 — evaluate an adapter with four columns and a paired gate that can say "inconclusive".

    python step2_evaluate.py

Columns: no adapter · zero adapter (same shape, B = 0 — must equal the base exactly) · the adapter on its task ·
the adapter on text it must not change (locality). The gate compares the same independent items under both models,
requires a predeclared effect resolution, and reports bootstrap uncertainty separately from approximate MDE at
the target power. Its negative control: an adapter trained without replay must be denied on locality.
"""

from __future__ import annotations

import copy
from pathlib import Path

import torch
from peft import get_peft_model

from . import common
from . import step1_sft
from kilearn.examples.paired_gate import gate


def adapter(base, sequences):
    model = get_peft_model(copy.deepcopy(base), step1_sft.lora_config())
    common.train(model, sequences, steps=150, lr=1e-2)
    return model


def main() -> dict:
    protocol = {"effect": 0.1, "alpha": 0.05, "power": 0.8, "min_pairs": 30}  # declare before evaluating
    base = common.pretrained_base()
    task, elsewhere = common.task(64, seed=999), common.domain_text(64, seed=77, domain=2)
    no_adapter, base_elsewhere = common.per_item_loss(base, task), common.per_item_loss(base, elsewhere)

    zero = get_peft_model(copy.deepcopy(base), step1_sft.lora_config())
    assert torch.equal(common.per_item_loss(zero, task), no_adapter), "zero adapter must equal no adapter exactly"

    good = adapter(base, common.task(192, seed=1) + common.domain_text(64, seed=3))  # 25% replay
    no_replay = adapter(base, common.task(256, seed=1))
    return {
        "task": gate(common.per_item_loss(good, task), no_adapter, **protocol),
        "locality": gate(common.per_item_loss(good, elsewhere), base_elsewhere, margin=0.05, **protocol),
        "locality_no_replay": gate(common.per_item_loss(no_replay, elsewhere), base_elsewhere, margin=0.05, **protocol),
        "task_8_items": gate(common.per_item_loss(good, task[:8]), no_adapter[:8], **protocol),  # insufficient support
    }


if __name__ == "__main__":
    for name, r in main().items():
        interval = f"[{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]" if r["ci"] is not None else "unavailable"
        mde = f"{r['mde']:.3f}" if r["mde"] is not None else "unavailable"
        print(f"{name:19} {r['verdict']:13} mean diff {r['mean_diff']:+.3f}  "
              f"95% CI {interval}  approximate MDE {mde}  ({r['reason']})")
