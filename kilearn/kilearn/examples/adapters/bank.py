"""Many adapters in one job: the adapter bank.

    .venv/bin/python -m kilearn.examples.adapters.bank

Four "people", each with their own task (a skew in a different domain), their own rank and alpha, train in one loop
over one frozen base. Rows are tagged with `adapter_id` (1..K; 0 would be a bare-base row that trains nothing). What
makes each adapter independent of the others — per-slot loss normalisation, per-slot gradient clipping, per-slot
optimizer state, per-slot NaN quarantine — lives in `params`, not in the loop.

Then one slot is exported as an ordinary adapter and attached to a fresh base: downstream, a bank-trained adapter is
indistinguishable from one trained alone.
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

# One slot per person. A slot's initial weights depend only on its seed and the module name, never on K or position,
# so adding a person to the bank does not change anyone else's adapter.
SLOTS = (ka.Slot(rank=8, alpha=16.0, seed=1), ka.Slot(rank=4, alpha=8.0, seed=2),
         ka.Slot(rank=8, alpha=16.0, seed=3), ka.Slot(rank=2, alpha=4.0, seed=4))


def people_batches(rows_per_person: int = 4):
    """Each step: every person's rows, tagged with their slot. Each person's mixture carries its own 25% replay of
    general text: replay rows must be routed to *that person's* slot to regularise their adapter — rows routed to
    slot 0 (the bare base) train nothing. Each person's rows keep their order; exactness depends on it."""
    mixtures = [_tiny.task(96, seed=10 + k, domain=k) + _tiny.domain_text(32, seed=50 + k) for k in range(len(SLOTS))]
    streams = [kd.TokenStream(m, seq_len=16, batch_size=rows_per_person, seed=k) for k, m in enumerate(mixtures)]
    while True:
        parts = [next(s) for s in streams]
        ids = torch.cat([torch.full((p.input_ids.shape[0],), k + 1) for k, p in enumerate(parts)])
        cat = lambda f: torch.cat([f(p) for p in parts])
        yield ks.Batch(cat(lambda p: p.input_ids), cat(lambda p: p.labels), cat(lambda p: p.loss_mask),
                       {"adapter_id": ids})


def main(workdir: Path) -> dict:
    model, base_manifest = _tiny.pretrained_base(workdir)
    tasks = [_tiny.task(64, seed=900 + k, domain=k) for k in range(len(SLOTS))]
    before = [_tiny.loss_on(model, t) for t in tasks]

    params = ka.Bank(targets=_tiny.ALL_LINEAR, slots=SLOTS)
    params.apply(model)
    # AdamW is elementwise, so slots cannot couple through it. A cross-parameter optimizer (Muon) would.
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    loop.train(model, params, people_batches(), [ks.CrossEntropy()], "fp32", optimizer=optimizer, steps=120,
               max_grad_norm=1.0)  # the clipping norm is per slot: one person's large gradient clips only them

    # Export person 3 and serve them as an ordinary adapter on a fresh base.
    ka.export(model, 3, workdir / "person3", base_manifest=base_manifest, precision="fp32")
    served, _ = ck.load(workdir / "base")
    ka.attach(served, workdir / "person3", base_manifest=base_manifest)
    after = _tiny.loss_on(served, tasks[2])
    return {"person3_before": before[2], "person3_after_served": after,
            "person1_task_base": before[0], "person1_task_under_person3": _tiny.loss_on(served, tasks[0])}


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        print("  ".join(f"{k} {v:.3f}" for k, v in main(Path(d)).items()))
