"""The backend contract (run/README.md, "Backends"). A backend owns where and how the step runs, never what it
computes."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence

from kilearn.loop import Run, StepMetrics
from kilearn.signals import Batch, Signal

from kilearn_run.recipe import OptimizerSpec, ParamsSpec

__all__ = ["Backend", "Loaded", "Session"]


@dataclass
class Loaded:
    """A strictly loaded base on the backend's device, with the manifest that is its identity."""

    model: Any
    manifest: dict  # the kilearn manifest of the artifact
    artifact_dir: Path
    base_dtype: str  # fp32 | bf16: how the base is stored, and therefore held in memory
    seconds: dict = field(default_factory=dict)  # what each phase of the load took: read, map, hash, build, copy, …


@dataclass
class Session:
    """A prepared training session: params applied, optimizer built, admission decided, kilearn run started."""

    loaded: Loaded
    params: Any  # kilearn params choice: Full, Subset, LoRA
    precision: str
    optimizer: Any
    run: Run
    trainable: list[str]  # parameter names the loop may update
    admission: dict  # what admitted the architecture, or the refusal recorded under an experimental policy
    extras: dict = field(default_factory=dict)
    seconds: dict = field(default_factory=dict)  # what each phase of a replicated prepare took: attach, adopt, …


class Backend(Protocol):
    name: str
    replicas: int  # how many forward passes it runs at once; a step's rows are packed for that many (`stream.pack`)
    streams: bool  # it makes a step whose micro-batches come a few at a time (`begin`, `accumulate`, `finish`)

    def facts(self) -> dict:
        """Device, memory, dtype support and library versions, for the run manifest."""
        ...

    def load(self, artifact_dir: str | Path, *, base_dtype: str) -> Loaded: ...

    def prepare(self, loaded: Loaded, *, params: ParamsSpec, precision: str, optimizer: OptimizerSpec,
                admit: Callable[[Any, str], dict], seed: int = 0, start_step: int = 0,
                quarantined: Sequence[str] = (), activation_checkpointing: bool = False,
                deterministic: bool = False, tf32: bool = False, run_options: Mapping | None = None) -> Session:
        """`admit(model, precision)` decides whether the architecture trains under the precision, as kilearn's
        `loop.start(admit=)` does: it returns the record a run keeps, or raises. It must pickle (a module-level
        function, or a `functools.partial` of one) for a replicated backend to send it to its replicas. `seed` decides
        an adapter's initial weights, with the module's name and nothing else. `run_options` is the recipe's
        (`RunOptions` fields, `kilearn_run.device.defaults.run_options`); None is what a recipe without it does."""
        ...

    def step(self, session: Session, micro_batches: Sequence[Batch], signals: Sequence[Signal], *,
             max_grad_norm: float | None, lr: float, gate=None) -> StepMetrics:
        """One optimizer step at `lr`. `gate` (a kilearn.signals.MismatchGate, or None) refuses a step whose trainer
        sits too far from its sampler before anything moves: kilearn's `loop.step(gate=)`, MismatchRefused."""
        ...

    def begin(self, session: Session, signals: Sequence[Signal], *, max_grad_norm: float | None, gate=None):
        """One optimizer step whose micro-batches come a few at a time (kilearn's `loop.begin`): `accumulate` each few
        as they come, then `finish`. Only a backend whose `streams` is true makes one; another refuses it here."""
        ...

    def accumulate(self, session: Session, partial, micro_batches: Sequence[Batch]) -> None:
        """The forward and backward passes of some of the step `begin` started (kilearn's `loop.accumulate`)."""
        ...

    def finish(self, session: Session, partial, *, lr: float) -> StepMetrics:
        """The step `begin` started, made at `lr` once its last micro-batch is in (kilearn's `loop.finish`): the same
        gradient as `step` over all of them, divided by the step's total weight once at the end."""
        ...

    def discard(self, session: Session, partial) -> None:
        """Drop the step `begin` started without making it: its gradients go, nothing moved."""
        ...

    def share(self, session: Session) -> None:
        """What a caller changed in the session outside a step (a start adapter loaded into its model, the KL reference
        it took, `Run.reference_start`) made every copy's: a no-op on one process; a replicated backend copies replica
        0's to the other replicas."""
        ...

    def restore(self, session: Session, state: Mapping) -> None:
        """A saved train state (kilearn_run.run.state.train_state: the optimizer's state, the partitions quarantined,
        the step count) taken back into the session, to resume its run; on every copy, for a replicated backend. The
        adapter's tensors are the caller's to load first, and `share`'s to copy."""
        ...

    def evaluate(self, session: Session, batches: Sequence[Batch]) -> list[float]:
        """Per-example mean loss over target tokens, no gradient, same order as the batches' rows."""
        ...

    def save(self, session: Session, out_dir: str | Path, *, step: int, data_sha256: str | None,
             train_state: Mapping | None, codec: Mapping | None) -> dict:
        """A kilearn artifact: a checkpoint for Full/Subset, with `train_state` inside it; an adapter for LoRA, whose
        train state its caller writes beside it (kilearn_run.run.state), so one passed here is refused, not dropped.
        Returns its manifest."""
        ...

    def synchronize(self) -> None: ...

    def release(self) -> None:
        """Give back the device memory of sessions nothing refers to any more, and start peak statistics again.
        The runner calls it after a run's final checkpoint, before a control loads the base a second time."""
        ...

    def memory(self) -> dict: ...
