"""Warm-start a task adapter from a shared adapter, instead of from zero.

    .venv/bin/python -m kilearn.examples.adapters.warm_start

The shared adapter is trained on general text across all domains, saved as an ordinary artifact, then attached as
the starting point for a task adapter — which must have the same rank, alpha and targets. The task adapter is saved
as its own artifact, pinned to the same base.

**Always run the cold start next to it.** A warm start pays only when the shared adapter corrects something every
task needs. On this toy it corrects nothing (the base already
knows general text, and even 2-bit weights cost it only 0.06 nats), and the result shows it: after 20 task steps,
cold 4.115 nats, warm 4.131. The mechanics are the point here; the benefit has to be measured on your base.

The task adapter's manifest names the shared adapter as `lineage.parent`, so a warm start is visible to anything
that reads the artifact; a cold start has no parent.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import torch

from . import _tiny

from kilearn import adapters as ka
from kilearn import checkpoint as ck
from kilearn import data as kd
from kilearn import loop
from kilearn import signals as ks

LORA = ka.LoRA(targets=_tiny.ALL_LINEAR, rank=8, alpha=16.0)  # shared and task adapter must agree on all three


def fit(model, sequences, steps: int) -> None:
    LORA.apply(model)  # on a model that already carries this adapter, apply only re-freezes the base
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    loop.train(model, LORA, kd.TokenStream(sequences, seq_len=16, batch_size=8, seed=0), [ks.CrossEntropy()], "fp32",
               optimizer=optimizer, steps=steps, max_grad_norm=1.0)


def main(workdir: Path, task_steps: int = 20) -> dict:
    model, base_manifest = _tiny.pretrained_base(workdir)
    fit(model, _tiny.domain_text(256, seed=5), steps=60)  # the shared adapter: general text, every domain
    shared = ka.save(model, workdir / "shared", base_manifest=base_manifest, precision="fp32")

    held_out, task = _tiny.task(64, seed=999), _tiny.task(256, seed=1)
    result = {}
    for start in ("cold", "warm"):
        model, _ = ck.load(workdir / "base")
        if start == "warm":
            ka.attach(model, workdir / "shared", base_manifest=base_manifest)
        fit(model, task, steps=task_steps)
        result[f"{start}_task_after_{task_steps}_steps"] = _tiny.loss_on(model, held_out)
    task_manifest = ka.save(model, workdir / "task", base_manifest=base_manifest, precision="fp32",
                            parent=shared["digest"])  # the last fit was the warm one
    result["shared_digest"] = task_manifest["lineage"]["parent"][:12]
    return result


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        print("  ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in main(Path(d)).items()))
