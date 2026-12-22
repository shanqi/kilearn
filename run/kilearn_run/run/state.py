"""What resumes a session's training beside its weights (run/README.md, "The runner"): the train state the runner
and the RL trainer write beside an adapter, and read back from a checkpoint folder.

A full checkpoint keeps its train state inside the artifact (`kilearn.checkpoint.save(train_state=)`). An adapter's
is written beside it, as `train_state.pt` (`save_train_state`), hashed into the run's records, and holds what the
adapter alone does not: the optimizer's state, where the data had got to, the step counts, and the fp32 masters of a
base held in bf16 (`adapter_masters`). kilearn's `adapters.save(train_state=)` could keep the same inside the
artifact, masters included; kilearn-run keeps it beside instead, so a checkpoint's artifact holds the adapter that
serves and nothing more, and the resume state (with the KL reference and the gate of an RL trainer) is one format for
both trainers. A backend's `save` refuses a train state for an adapter rather than dropping it.

Kept apart from the runner so that the RL trainer (kilearn_run.stages.rollout) imports this, not the SFT runner.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

import torch
from kilearn import adapters as ka
from kilearn import checkpoint as ck
from kilearn_run.hashing import sha256_file

if TYPE_CHECKING:
    from kilearn_run.device import Session

__all__ = ["adapter_masters", "load_train_state", "save_train_state", "train_state"]

SIDECAR = "train_state.pt"


def train_state(session: Session, *, step: int, run: str | Path, data_position: Any = None) -> dict:
    """What resumes a session's training beside its weights: the optimizer's state, where its data had got to, the
    step, the partitions quarantined, and the run's folder. A full checkpoint's save keeps it inside the artifact; an
    adapter's is written beside it (`save_train_state`), by the runner and by the RL trainer
    (kilearn_run.stages.rollout.RLTrainer.save_state) alike, each adding what it needs to resume (the masters)."""
    return {"optimizer": session.optimizer.state_dict(), "data_position": data_position, "step": step,
            "quarantined": sorted(session.run.quarantined), "run": str(run)}


def adapter_masters(model) -> dict:
    """Each LoRA A and B that trains in a wider dtype than the adapter is written in (on a base held in bf16, its fp32
    master), by its name in `kilearn.adapters.adapter_state`, on the CPU: what a saved adapter alone does not hold to
    resume from exactly. Empty on an fp32 base."""
    return {f"{name}.{ab}.weight": getattr(m, ab).weight.detach().cpu().clone()
            for name, m in ka.adapted_modules(model).items() for ab in ("lora_A", "lora_B")
            if getattr(m, ab).weight.dtype != m.weight.dtype}


def save_train_state(state: Mapping, path: str | Path) -> dict:
    """`state` (`train_state`) written to `path` (torch.save, the sidecar `load_train_state` reads); its file, sha256
    and byte count. Written beside `path` and renamed into place, so a process that dies while writing leaves the
    state it had there before, not half of the new one."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)
    return {"file": str(path), **sha256_file(path)}


def load_train_state(checkpoint_dir: str | Path) -> dict:
    """The resume state of a checkpoint folder written by the runner: beside the adapter for an adapter (its hash is
    in the run's events), inside the artifact for a full checkpoint (verified with it)."""
    checkpoint_dir = Path(checkpoint_dir)
    sidecar = checkpoint_dir / SIDECAR
    if sidecar.exists():
        return torch.load(sidecar, map_location="cpu", weights_only=True)
    return ck.load_train_state(checkpoint_dir / "artifact")
