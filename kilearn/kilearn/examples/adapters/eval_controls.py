"""Evaluate an adapter the way its result can be believed: four columns and a gate that can say "inconclusive".

    .venv/bin/python -m kilearn.examples.adapters.eval_controls

The columns, every time:
1. **no adapter** — the base, establishing the task score before adaptation.
2. **zero adapter** — an adapter of the same shape with B = 0. It must equal column 1 exactly; if it doesn't, the
   harness is measuring the harness.
3. **the adapter** — on the task.
4. **locality** — the adapter on text it must not change.

Then a paired gate on per-item differences (same independent items, both models): a bootstrap interval and a
predeclared effect-resolution requirement decide `allow`, `deny` or `inconclusive`. A normal-approximation MDE
includes target power; it is not the interval's half-width. More bootstrap draws do not create more evidence.

The locality experiment has 256 items. With 64, the same adapter resolved the declared 0.1 effect on one processor
and not on another (MDE 0.114 on Apple silicon, under 0.1 on x86-64), and a verdict must not depend on who runs it;
more independent items is the answer to "underpowered", a looser protocol is not. The last column asks the same
experiment to resolve a 0.001 effect, which it cannot, and it says so: resolution is declared, then measured.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import torch

from . import _tiny
from . import lora_sft

from kilearn import adapters as ka
from kilearn import checkpoint as ck
from kilearn import data as kd
from kilearn import loop
from kilearn.examples.paired_gate import gate


@torch.no_grad()
def per_item_loss(model, sequences: list[list[int]]) -> torch.Tensor:
    """One loss per sequence, [N], so two models can be compared item by item."""
    batch = next(kd.TokenStream(sequences, seq_len=16, batch_size=len(sequences), seed=0))
    tlp = loop.token_logprobs(model.eval(), batch)
    return -(tlp * batch.loss_mask).sum(1) / batch.loss_mask.sum(1)


def main(workdir: Path) -> dict:
    protocol = {"effect": 0.1, "alpha": 0.05, "power": 0.8, "min_pairs": 30}  # declare before evaluating
    base, base_manifest = _tiny.pretrained_base(workdir)
    task, elsewhere = _tiny.task(64, seed=999), _tiny.domain_text(256, seed=77, domain=2)
    no_adapter = per_item_loss(base, task)

    zero, _ = ck.load(workdir / "base")
    ka.LoRA(targets=_tiny.ALL_LINEAR, rank=8, alpha=16.0).apply(zero)
    assert torch.equal(per_item_loss(zero, task), no_adapter), "zero adapter must equal no adapter exactly"

    adapted, _ = ck.load(workdir / "base")
    mixture = _tiny.task(192, seed=1) + _tiny.domain_text(64, seed=3)  # 25% replay, as in lora_sft.py
    lora_sft.train_adapter(adapted, mixture)
    no_replay, _ = ck.load(workdir / "base")
    lora_sft.train_adapter(no_replay, _tiny.task(256, seed=1))  # the negative control: the gate must catch this
    base_elsewhere = per_item_loss(base, elsewhere)
    return {
        "task": gate(per_item_loss(adapted, task), no_adapter, **protocol),
        "locality": gate(per_item_loss(adapted, elsewhere), base_elsewhere, margin=0.05, **protocol),
        "locality_no_replay": gate(per_item_loss(no_replay, elsewhere), base_elsewhere, margin=0.05, **protocol),
        "locality_effect_0.001": gate(per_item_loss(adapted, elsewhere), base_elsewhere, margin=0.05,
                                      **{**protocol, "effect": 0.001}),
    }


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        for name, r in main(Path(d)).items():
            interval = f"[{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]" if r["ci"] is not None else "unavailable"
            mde = f"{r['mde']:.3f}" if r["mde"] is not None else "unavailable"
            print(f"{name:22} {r['verdict']:13} mean diff {r['mean_diff']:+.3f}  "
                  f"95% CI {interval}  approximate MDE {mde}  ({r['reason']})")
