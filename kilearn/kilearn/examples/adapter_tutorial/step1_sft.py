"""Part 1 — a LoRA adapter by SFT, with the controls that make the result believable.

    python step1_sft.py

1. Score the base on the task *and* on text the adapter must not change (the no-adapter and locality columns).
2. Wrap it with PEFT; check a fresh adapter is exactly the base (LoRA's B matrix starts at zero).
3. Train on the task, with and without 25% replay of general text.
4. Save the adapter, reload it onto a fresh copy of the base, and check the reload reproduces the trained model.
"""

from __future__ import annotations

import copy
import tempfile
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model

from . import common

PROBE = torch.arange(0, common.VOCAB, 7)[None, :16]


def lora_config() -> LoraConfig:
    return LoraConfig(
        r=8,
        lora_alpha=16,  # the adapter's scale is alpha / r; alpha = 2r is the common, well-supported choice
        target_modules="all-linear",  # every linear layer, attention and MLP; PEFT leaves the output head out
        lora_dropout=0.0,
        task_type="CAUSAL_LM",
    )


def main(workdir: Path, replay: float = 0.25) -> dict:
    base = common.pretrained_base()
    held_out, elsewhere = common.task(64, seed=999), common.domain_text(64, seed=77, domain=2)
    result = {"base_task": common.loss_on(base, held_out), "base_locality": common.loss_on(base, elsewhere)}

    with torch.no_grad():
        before = base(input_ids=PROBE).logits
    model = get_peft_model(copy.deepcopy(base), lora_config())
    with torch.no_grad():
        assert torch.equal(model(input_ids=PROBE).logits, before), "a fresh adapter must be exactly the base"

    n_replay = int(256 * replay)
    mixture = common.task(256 - n_replay, seed=1) + common.domain_text(n_replay, seed=3)
    losses = common.train(model, mixture, steps=150, lr=1e-2)
    result |= {"adapter_task": common.loss_on(model, held_out), "adapter_locality": common.loss_on(model, elsewhere),
               "train_loss_first": losses[0], "train_loss_last": losses[-1]}

    model.save_pretrained(workdir / "adapter")  # adapter_model.safetensors + adapter_config.json (r, lora_alpha, targets)
    reloaded = PeftModel.from_pretrained(copy.deepcopy(base), workdir / "adapter").eval()
    with torch.no_grad():
        after = model.eval()(input_ids=PROBE).logits
        assert torch.allclose(reloaded(input_ids=PROBE).logits, after, atol=1e-6), "reload must reproduce the model"
        result["adapter_moved_logits_by"] = float((after - before).abs().max())  # the adapter is really applied
    return result


if __name__ == "__main__":
    for replay in (0.0, 0.25):
        with tempfile.TemporaryDirectory() as d:
            print(f"replay {replay:.0%}:", "  ".join(f"{k} {v:.3f}" for k, v in main(Path(d), replay).items()))
