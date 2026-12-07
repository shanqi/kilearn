"""One LoRA adapter by SFT, with the controls that make its result believable.

    .venv/bin/python -m kilearn.examples.adapters.lora_sft

The steps, in the order a real run takes them:
1. Load the base strictly and score it — on the task *and* on something the adapter must not change. These are the
   no-adapter column and the locality column every adapter result is read against.
2. Apply the adapter; prove a fresh adapter is the base, bit for bit (B starts at zero).
3. Build the optimizer *after* `apply`, over adapter weights only. `train()` refuses one that doesn't hold them.
4. Train with a replay share of general data in the mixture. Without it the adapter learns the task and damages
   everything else. On this toy both mixtures take the task from 4.34 to 4.12 nats; locality goes 4.47 → 7.54 with
   no replay and stays at 4.35 with 25% replay (run this file to see it).
5. Save in PEFT's layout with a manifest pinning the base; alpha is stored, not assumed by the consumer.
6. Attach onto a fresh copy of the base and reproduce the trained model exactly; the fingerprint proves the adapter
   is applied (an unapplied adapter's fingerprint equals the base's).
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import torch

from . import _tiny

from kilearn import adapters as ka
from kilearn import checkpoint as ck
from kilearn import data as kd
from kilearn import fingerprint as fp
from kilearn import loop
from kilearn import signals as ks


@torch.no_grad()
def logits(model) -> torch.Tensor:
    return model.eval()(input_ids=fp.probes(_tiny.VOCAB, n=4, length=12)).logits


def train_adapter(model, mixture: list[list[int]], steps: int = 120) -> list:
    # Rank and alpha are recorded in the artifact; the effective scale is alpha / rank.
    params = ka.LoRA(targets=_tiny.ALL_LINEAR, rank=8, alpha=16.0)
    params.apply(model)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2, weight_decay=0.0)
    data = kd.TokenStream(mixture, seq_len=16, batch_size=8, seed=0)
    return loop.train(model, params, data, [ks.CrossEntropy()], "fp32", optimizer=optimizer, steps=steps,
                      max_grad_norm=1.0)


def main(workdir: Path, replay: float = 0.25) -> dict:
    model, base_manifest = _tiny.pretrained_base(workdir)
    held_out, elsewhere = _tiny.task(64, seed=999), _tiny.domain_text(64, seed=77, domain=2)
    result = {"base_task": _tiny.loss_on(model, held_out), "base_locality": _tiny.loss_on(model, elsewhere)}

    before = logits(model)
    ka.LoRA(targets=_tiny.ALL_LINEAR, rank=8, alpha=16.0).apply(model)
    assert torch.equal(logits(model), before), "a fresh adapter must be exactly the base"

    n_replay = int(256 * replay)
    mixture = _tiny.task(256 - n_replay, seed=1) + _tiny.domain_text(n_replay, seed=3)  # replay: all domains
    history = train_adapter(model, mixture)
    result |= {"adapter_task": _tiny.loss_on(model, held_out), "adapter_locality": _tiny.loss_on(model, elsewhere)}

    ka.save(model, workdir / "adapter", base_manifest=base_manifest, precision="fp32", step=len(history))
    fresh, _ = ck.load(workdir / "base")
    ka.attach(fresh, workdir / "adapter", base_manifest=base_manifest)  # refuses any other base
    assert torch.equal(logits(fresh), logits(model)), "attach must reproduce the trained adapter exactly"
    result["fingerprint_moved_by"] = fp.max_abs_diff(fp.read(workdir / "adapter"), fp.read(workdir / "base"))
    return result


if __name__ == "__main__":
    for replay in (0.0, 0.25):
        with tempfile.TemporaryDirectory() as d:
            print(f"replay {replay:.0%}:", "  ".join(f"{k} {v:.3f}" for k, v in main(Path(d), replay).items()))
