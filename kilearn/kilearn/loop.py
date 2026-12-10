"""The one training loop (spec F3).

SFT, CPT, OPD and RL are this loop with different signals. QAT is a precision contract. Adapters are a `params`
choice. Nothing in this file knows which workload is running.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Iterator, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from kilearn import contributions
from kilearn import onboard
from kilearn import params as kp
from kilearn import signals as ks
from kilearn.signals import Batch, Signal, check_batch, check_fields, check_finite

__all__ = ["Run", "StepMetrics", "clip_and_quarantine", "scores", "start", "step", "step_loss", "token_logprobs",
           "train"]


@dataclass(frozen=True)
class StepMetrics:
    step: int
    loss: dict[str, float]  # per signal, normalised (the mean over groups that had weight)
    weight: dict[str, float]  # per signal, total weight this step
    grad_norm: float  # over the partitions that were not quarantined
    quarantined: tuple[str, ...] = ()  # partitions whose gradient went non-finite this step
    masked: dict[str, float] = field(default_factory=dict)  # per signal, the weight the signal itself excluded


def check_max_grad_norm(max_grad_norm) -> None:
    """None clips nothing; a bound must be a finite positive number. Clipping scales a gradient whose norm was already
    found finite, so a bound of 0 trains nothing, a negative one turns every step into ascent and NaN writes NaN
    weights into every partition at once, past the quarantine."""
    if max_grad_norm is None:
        return
    if (isinstance(max_grad_norm, bool) or not isinstance(max_grad_norm, (int, float))
            or not math.isfinite(max_grad_norm) or max_grad_norm <= 0):
        raise ValueError(f"max_grad_norm must be None (no clipping) or a finite positive number, got {max_grad_norm!r}: "
                         "0 trains nothing, a negative bound ascends and NaN writes NaN weights")


def segment_inputs(segment_ids: torch.Tensor, *, sliding_window: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """For rows packing several sequences: an additive attention mask [B, 1, T, T] letting a token attend only to
    earlier tokens of its own segment — and, with `sliding_window`, only to the `sliding_window` most recent of them,
    which is what a sliding-attention layer sees (transformers: `kv_idx > q_idx - sliding_window`) — and positions
    restarting at 0 in each segment. Segments must be contiguous."""
    b, t = segment_ids.shape
    idx = torch.arange(t, device=segment_ids.device)
    starts = torch.ones_like(segment_ids, dtype=torch.bool)
    starts[:, 1:] = segment_ids[:, 1:] != segment_ids[:, :-1]
    ordered = segment_ids.sort(dim=1).values  # a segment is contiguous iff its id starts exactly once in the row
    distinct = 1 + (ordered[:, 1:] != ordered[:, :-1]).sum(1)
    if bool((starts.sum(1) != distinct).any()):
        raise ValueError("segments must be contiguous: a segment id reappears later in its row")
    positions = idx.expand(b, t) - torch.cummax(torch.where(starts, idx, 0), dim=1).values
    allowed = (segment_ids[:, :, None] == segment_ids[:, None, :]) & (idx[None, :] <= idx[:, None])
    if sliding_window is not None:
        allowed = allowed & ((idx[:, None] - idx[None, :]) < sliding_window)
    return torch.where(allowed, 0.0, float("-inf"))[:, None], positions


def segment_masks(config, segment_ids: torch.Tensor) -> tuple[torch.Tensor | dict[str, torch.Tensor], torch.Tensor]:
    """What a packed forward passes as `attention_mask` and `position_ids`.

    transformers 5 lets a 4-D mask stand in for its own — for every layer type alike. So an architecture with
    sliding-attention layers gets one mask per layer type, or a packed segment longer than the window would attend
    across all of itself on those layers: isolated, but not what the model computes alone (or serves).
    """
    layer_types = tuple(getattr(config, "layer_types", None) or ())
    if "sliding_attention" not in layer_types:
        return segment_inputs(segment_ids)
    window = getattr(config, "sliding_window", None)
    if type(window) is not int or window < 1:
        raise ValueError("a sliding-attention layer type needs a positive integer config.sliding_window")
    masks, positions = {}, None
    for layer_type in sorted(set(layer_types)):
        masks[layer_type], positions = segment_inputs(
            segment_ids, sliding_window=window if layer_type == "sliding_attention" else None)
    return masks, positions


def _logits(model: nn.Module, batch: Batch) -> torch.Tensor:
    """The shared forward: [B, T, vocabulary] logits, with the packed row's masks and positions where it has them."""
    if batch.input_ids.ndim != 2 or batch.labels.shape != batch.input_ids.shape:
        raise ValueError("labels must match the input_ids shape [B, T]")
    if batch.labels.dtype != torch.long:
        raise TypeError("labels must be long tensors")
    kwargs = {}
    if "segment_ids" in batch.fields:
        if batch.fields["segment_ids"].shape != batch.input_ids.shape:
            raise ValueError("segment_ids must match input_ids [B, T]")
        kwargs["attention_mask"], kwargs["position_ids"] = segment_masks(getattr(model, "config", None),
                                                                         batch.fields["segment_ids"])
    logits = model(input_ids=batch.input_ids, **kwargs).logits
    if logits.ndim != 3 or logits.shape[:2] != batch.labels.shape:
        raise ValueError("logits must match the labels shape [B, T] with a vocabulary axis")
    if ((batch.labels < 0) | (batch.labels >= logits.shape[-1])).any():
        raise ValueError("labels must contain token IDs in the vocabulary, including masked positions")
    return logits


def _token_logprobs(model: nn.Module, batch: Batch, *, temperature: float = 1.0, teacher_at: Sequence[float] = ()):
    """Shared scoring, including the uncertified probe used to establish G7 support. With `teacher_at`, also the
    student's log-probabilities of the batch's teacher IDs at each of those temperatures, from the same logits."""
    if (isinstance(temperature, bool) or not isinstance(temperature, (int, float))
            or not math.isfinite(temperature) or temperature <= 0):
        raise ValueError("scoring temperature must be a finite positive number")
    logits = _logits(model, batch)
    # Scored at `temperature`: 1 is the policy itself, which is all the loop ever trains; a sampler passes its own, so
    # its record is the distribution it drew from. Dividing by 1.0 is exact, bit for bit.
    logprobs = torch.log_softmax(logits.float() / temperature, dim=-1)
    # Same selection as gather, without its nondeterministic MPS scatter backward. Negative IDs cannot be ignored.
    selected = -F.nll_loss(logprobs.reshape(-1, logits.shape[-1]), batch.labels.reshape(-1),
                           reduction="none").reshape(batch.labels.shape)
    if not teacher_at:
        return selected
    return selected, {t: ks.student_at(logits, batch.teacher, t, logprobs if t == temperature else None)
                      for t in teacher_at}


def scores(model: nn.Module, batch: Batch, *, teacher_at: Sequence[float], params: kp.Whole = kp.Full(),
           precision: str = "fp32") -> tuple[torch.Tensor, dict[float, ks.Sparse]]:
    """token_logprobs at temperature 1, and from the same forward the student's `Sparse` log-probabilities of the
    batch's teacher IDs at each temperature of `teacher_at`: what a distillation signal trains on, and what a
    held-out KL is computed from. Same routing, precision and packing checks as token_logprobs."""
    for t in teacher_at:
        ks.check_teacher(batch, t)
    if "segment_ids" in batch.fields and not onboard.certifies_packing(onboard.require(model, precision)):
        raise ValueError("this architecture's support record does not certify segment isolation (G7)")
    with params.bind(model, batch), kp.compute(precision, model, onboard.fp32_modules(model, precision),
                        onboard.lowered(model, precision)):
        return _token_logprobs(model, batch, teacher_at=tuple(teacher_at))


def token_logprobs(model: nn.Module, batch: Batch, *, params: kp.Whole = kp.Full(),
                   precision: str = "fp32", temperature: float = 1.0) -> torch.Tensor:
    """log p(label), [B, T], with the same routing, precision and packing checks for every public scorer.

    `temperature` is the sampler's: 1 scores the policy itself; a rollout passes the value it sampled at. A packed
    batch requires the architecture's support record (G7). Any contract but fp32 requires its declaration: fp32 is
    the reference and lowers nothing, while a contract that lowers matmuls needs the architecture's fp32 islands,
    and an undeclared architecture is refused rather than run with none (onboard.fp32_modules).
    """
    if "segment_ids" in batch.fields and not onboard.certifies_packing(onboard.require(model, precision)):
        raise ValueError("this architecture's support record does not certify segment isolation (G7)")
    with params.bind(model, batch), kp.compute(precision, model, onboard.fp32_modules(model, precision),
                        onboard.lowered(model, precision)):
        return _token_logprobs(model, batch, temperature=temperature)


def _reference_scores(model: nn.Module, batch: Batch, *, params: kp.Whole, precision: str, full: bool,
                      start: dict | None = None):
    """The reference policy on one micro-batch, without gradient: the base model with every adapter off, or with
    `start` (an `adapters.snapshot`) the adapter as the run began, under the policy's own routing, precision and
    packing. The log-probability of each label [B, T], and with `full` the reference's whole log-softmax at the loss
    positions [N, V] (N = loss positions), float32."""
    from kilearn import adapters  # adapters imports params and model, never the loop; kept local all the same

    reference = adapters.disabled(model) if start is None else adapters.at(model, start)
    with torch.no_grad(), reference, params.bind(model, batch), kp.compute(
            precision, model, onboard.fp32_modules(model, precision), onboard.lowered(model, precision)):
        logprobs = torch.log_softmax(_logits(model, batch).float(), dim=-1)
        selected = -F.nll_loss(logprobs.reshape(-1, logprobs.shape[-1]), batch.labels.reshape(-1),
                               reduction="none").reshape(batch.labels.shape)
        return selected, (logprobs[batch.loss_mask] if full else None)


def _scores_with_reference(model: nn.Module, batch: Batch, *, teacher_at: Sequence[float], params: kp.Whole,
                           precision: str, reference: torch.Tensor, reference_full: torch.Tensor | None):
    """The policy's scores of one micro-batch, as `scores` gives them, and the `Reference` a reference-KL signal
    trains on, from the same forward. The exact KL(policy ‖ reference) is summed over the whole vocabulary at the
    loss positions only, where its weight is; every other position is zero."""
    for t in teacher_at:
        ks.check_teacher(batch, t)
    if "segment_ids" in batch.fields and not onboard.certifies_packing(onboard.require(model, precision)):
        raise ValueError("this architecture's support record does not certify segment isolation (G7)")
    with params.bind(model, batch), kp.compute(precision, model, onboard.fp32_modules(model, precision),
                                                onboard.lowered(model, precision)):
        logits = _logits(model, batch)
        logprobs = torch.log_softmax(logits.float(), dim=-1)
        selected = -F.nll_loss(logprobs.reshape(-1, logits.shape[-1]), batch.labels.reshape(-1),
                               reduction="none").reshape(batch.labels.shape)
        sparse = {t: ks.student_at(logits, batch.teacher, t, logprobs if t == 1.0 else None) for t in teacher_at}
        exact = None
        if reference_full is not None:
            policy = logprobs[batch.loss_mask]
            # The log-ratio is detached: the value is the same, and so is the gradient, Σ_v ∇π(v)·(log π(v) − log
            # π_ref(v)), since the term dropped, Σ_v π(v)·∇log π(v), is ∇Σ_v π(v) = 0. Through log_softmax that term
            # is a rounding remainder, not zero, and AdamW scales any remainder to about the learning rate: a step at
            # policy = reference (an adapter's start) would move every weight. Detached, it is exactly zero there.
            per_position = (policy.exp() * (policy - reference_full.to(policy.device)).detach()).sum(-1)
            exact = selected.new_zeros(batch.labels.shape).masked_scatter(batch.loss_mask, per_position)
        return selected, sparse, ks.Reference(selected, reference.to(selected.device), exact)


def _normaliser(signal: Signal, weights: Sequence[dict], groups: Sequence[torch.Tensor], n: int) -> torch.Tensor:
    """The denominator for one signal in each of `n` groups over the whole step — from the batch alone, before any
    forward pass."""
    per_group = lambda values, g: torch.zeros(n, dtype=torch.float64, device="cpu").index_add_(
        0, g.detach().cpu().flatten(), values.detach().cpu().flatten().double())
    tokens = sum(per_group(w[signal.name], g) for w, g in zip(weights, groups))
    if signal.aggregation in ("token", "sequence"):  # mean over the weight: tokens, or sequences (signals.sequence_weights)
        return tokens
    if signal.aggregation == "constant":  # Dr.GRPO: sequences × positions, independent of response lengths
        slots = sum(per_group(torch.ones(g.shape, device="cpu"), g) for g in groups)  # every position of the group's tokens
        return torch.where(tokens > 0, slots, 0.0)
    raise ValueError(f"signal {signal.name!r} has unknown aggregation {signal.aggregation!r}")


def step_loss(model: nn.Module, micro_batches: Sequence[Batch], signals: Sequence[Signal],
              params: kp.Whole = kp.Full(), precision: str = "fp32", packing: bool = False, *,
              totals: dict | None = None, start: dict | None = None) -> dict:
    """Run forward and backward over one optimizer step. The one visible place loss is aggregated.

    Each signal is normalised by its own total weight over the whole step, counted before the first forward pass,
    within each normalisation group that `params` assigns tokens to (one group, unless it is an adapter bank). So K
    micro-batches of B/K give the same gradient as one batch of B, and one adapter's gradient does not depend on how
    much of the batch the others had. (Across ranks this is where the totals would be all-reduced — the only
    communication the loss needs; the reference loop is one process.)

    `totals` is that case: the caller's step is larger than these micro-batches (they are one rank's of a mesh), and
    it gives each signal's denominator in each group for this call — the whole step's total divided by the number of
    equal parts whose gradients are averaged. A signal's own weight here must have a positive denominator there.

    `start` is where the run began (`adapters.snapshot`, carried as `Run.reference_start`): a reference KL against
    "start" is scored with the adapter set to it. Such a signal without it is refused before any forward pass.
    """
    if not micro_batches:
        raise ValueError("a step needs at least one micro-batch")
    names = [s.name for s in signals]
    against = {getattr(s, "against", None) for s in signals if getattr(s, "reference", None) is not None}
    if "start" in against and start is None:
        raise ValueError("a reference KL against the start needs the run's start (adapters.snapshot, as "
                         "Run.reference_start); without it the step would score some other reference")
    if len(set(names)) != len(names):  # weights, totals and sums are keyed by name: a second "ce" replaces the first
        raise ValueError(f"signal names must be unique within a step, got {names}: each signal is normalised by its "
                         "own weight, and two under one name would share one")
    for batch in micro_batches:
        check_batch(batch)
        if not batch.input_ids.numel():
            raise ValueError("a micro-batch needs at least one row and one position, as [B, T]")
        for s in signals:
            check_fields(s, batch)
            if getattr(s, "temperature", None) is not None:
                ks.check_teacher(batch, s.temperature)
        check_finite(batch)
        if "segment_ids" in batch.fields and not packing:
            raise ValueError("this batch packs several sequences per row, and this run does not allow it: its support "
                             "record does not certify segment isolation (G7), or start() was given packing=False — one "
                             "segment would see another")
        if "segment_ids" in batch.fields and batch.fields["segment_ids"].shape != batch.input_ids.shape:
            raise ValueError("segment_ids must match input_ids [B, T]")
    # Detached normalization and reporting use CPU float64; MPS does not support float64 tensors.
    groups = [params.groups(b).detach().cpu() for b in micro_batches]
    n = 1 + max(int(g.max()) for g in groups)
    weights = [{s.name: s.weight(b) for s in signals} for b in micro_batches]
    for batch, w in zip(micro_batches, weights):
        for name, value in w.items():
            if value.shape != batch.labels.shape:
                raise ValueError(f"signal {name!r} weights must be [B, T] like the labels, got {list(value.shape)}")
            if not torch.isfinite(value).all() or (value < 0).any():
                raise ValueError(f"signal {name!r} weights must be finite and nonnegative")
        if "segment_ids" in batch.fields:
            # Position t predicts the token at t + 1. Where the segment changes between them, that label is the next
            # segment's first token, and a loss there trains one segment's slot on another's text. The
            # row's last label has no position after it and is taken to be its own segment's.
            segments = batch.fields["segment_ids"]
            crossing = (segments[:, 1:] != segments[:, :-1]).cpu()
            for name, value in w.items():
                if bool(((value[:, :-1].detach().cpu() > 0) & crossing).any()):
                    raise ValueError(f"signal {name!r} weights a position of a packed row whose label lies in the next "
                                     "segment: a sequence's last position predicts nothing of its own")
    own = {s.name: _normaliser(s, weights, groups, n) for s in signals}
    if totals is None:
        totals = own
    else:
        if set(totals) != set(own):
            raise ValueError(f"totals were given for {sorted(totals)}; the step's signals are {sorted(own)}")
        totals = {name: torch.as_tensor(totals[name], dtype=torch.float64, device="cpu") for name in own}
        for name, given in totals.items():
            if given.shape != own[name].shape or not bool(torch.isfinite(given).all()) or bool((given < 0).any()):
                raise ValueError(f"signal {name!r}: a step's totals are one finite nonnegative number for each of its "
                                 f"{n} normalisation group(s)")
            if bool(((own[name] > 0) & (given <= 0)).any()):
                raise ValueError(f"signal {name!r} has weight in a group whose given total is zero")
    for s in signals:
        if s.aggregation == "constant" and totals[s.name].any():
            for batch, g in zip(micro_batches, groups):
                if "segment_ids" not in batch.fields and g.unique().numel() > 1:
                    raise ValueError(
                        f"signal {s.name!r}: constant aggregation counts every position of a row as batched, padding "
                        f"included, and a micro-batch pads every row to its longest — here rows of groups "
                        f"{g.unique().tolist()} share one, so one group's denominator would depend on another's row "
                        "lengths. Give each group its own micro-batches, pack the rows (padding is then its own "
                        "segment, routed to the base), or aggregate by token")

    sums = {s.name: torch.zeros(n, dtype=torch.float64, device="cpu") for s in signals}
    masked = {s.name: 0.0 for s in signals}
    teacher_at = sorted({s.temperature for s in signals if getattr(s, "temperature", None) is not None})
    # A signal that declares `reference` (ReferenceKL) is given the policy's and the reference's scores. The reference
    # is scored only when one is present and has weight this step, so a step without one is the step it always was.
    forms = {s.reference for s in signals if getattr(s, "reference", None) is not None and totals[s.name].any()}
    for batch, w, g in zip(micro_batches, weights, groups):
        ref = None
        if forms:
            reference, reference_full = _reference_scores(model, batch, params=params, precision=precision,
                                                          full="exact" in forms,
                                                          start=start if "start" in against else None)
            tlp, sparse, ref = _scores_with_reference(model, batch, teacher_at=teacher_at, params=params,
                                                      precision=precision, reference=reference,
                                                      reference_full=reference_full)
            del reference_full
        else:
            tlp, sparse = (scores(model, batch, teacher_at=teacher_at, params=params, precision=precision)
                           if teacher_at else (token_logprobs(model, batch, params=params, precision=precision), {}))
        # The precision context owns the forward; loss reduction and backward must not inherit caller autocast.
        with torch.autocast(tlp.device.type, enabled=False):
            loss = tlp.new_zeros(())
            for s in signals:
                if not totals[s.name].any():  # nothing to learn from this signal this step: contributes exactly zero
                    continue
                # A signal that declares a temperature is given the student's log-probabilities of the teacher's
                # IDs at it; one that declares a reference, the policy's and the reference's scores; every other
                # signal, the label's.
                per_token = s.loss(ref if getattr(s, "reference", None) is not None
                                   else sparse.get(getattr(s, "temperature", None), tlp), batch)
                if per_token.shape != batch.labels.shape:  # a [B, 1] loss would broadcast over every weighted token
                    raise ValueError(f"signal {s.name!r} loss must be per token, [B, T] like the labels "
                                     f"{list(batch.labels.shape)}, got {list(per_token.shape)}")
                excluded = s.excluded(tlp, batch)
                if excluded.shape != batch.labels.shape or excluded.dtype != torch.bool:
                    raise ValueError(f"signal {s.name!r} excluded() must be a bool [B, T] tensor like the labels")
                masked[s.name] += float((w[s.name].detach().cpu().double() * excluded.cpu()).sum())
                weighted = per_token * w[s.name]
                denominator = totals[s.name][g].to(device=weighted.device, dtype=weighted.dtype)
                sums[s.name].index_add_(0, g.flatten(), weighted.detach().cpu().flatten().double())
                loss = loss + (weighted / torch.where(denominator > 0, denominator, 1.0).to(weighted.dtype)).sum()
            if loss.requires_grad:
                loss.backward()
    # A routed slot can have a zero gradient from a masked loss while a neighbor trains. AdamW would still apply
    # its decay and stored momentum; only grad=None leaves both its parameters and optimizer state untouched.
    active_groups = {g for total in totals.values() for g in (total > 0).nonzero().flatten().tolist()}
    partition_groups = params.partition_groups(model)
    for name, ps in params.partitions(model).items():
        if partition_groups[name] not in active_groups:
            for p in ps:
                p.grad = None
    losses = {}
    for name, total in totals.items():
        active = total > 0
        losses[name] = float((sums[name][active] / total[active]).mean()) if active.any() else 0.0
    # `weight` is what the signal was given; `masked` is the part of it the signal itself left out.
    return {"loss": losses, "weight": {name: float(t.sum()) for name, t in totals.items()}, "masked": masked}


def _clip_and_quarantine(params: kp.Whole, model: nn.Module, max_grad_norm: float | None,
                         quarantined: set[str], step: int) -> tuple[float, tuple[str, ...]]:
    """Per partition: a non-finite gradient quarantines it for the rest of the run (its gradient is dropped and it
    stops training); otherwise it is clipped by its own norm. The run stops only when nothing is left to train.

    The unit is the partition, and a non-finite forward reaches every partition whose tokens share a row with it: in
    an unpacked bank that is the diverging slot alone; in a packed row, attention over NaN keys makes every segment's
    output NaN, so the row's slots are quarantined together — pack only what you would quarantine together.
    """
    partitions = params.partitions(model)
    squares, new = 0.0, []
    for name, ps in partitions.items():
        grads = [p.grad for p in ps if p.grad is not None]
        if name in quarantined or not grads:
            continue
        norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in grads]))
        if not torch.isfinite(norm):
            new.append(name)
            continue
        if max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_([p for p in ps if p.grad is not None], max_grad_norm)
        squares += float(norm) ** 2
    if new and quarantined.union(new) >= partitions.keys():
        raise FloatingPointError(f"non-finite gradient norm at step {step} in {new}; nothing left to train")
    for name in new:
        for p in partitions[name]:
            p.grad = None
            p.requires_grad_(False)
    quarantined.update(new)
    return squares ** 0.5, tuple(new)


def clip_and_quarantine(model: nn.Module, run: Run, *,
                        max_grad_norm: float | None = None) -> tuple[float, tuple[str, ...]]:
    """The gradient half of `step()`, for a caller that makes a step's gradients its own way (e.g. summed across
    processes) and must then treat them exactly as `step()` does: per partition, a non-finite gradient quarantines it
    for the rest of `run` (its gradient is dropped and it stops training), and a finite one is clipped by its own
    norm. Returns the step's gradient norm over the finite partitions and the partitions quarantined now.

    The bound is checked as `step()` checks it (`check_max_grad_norm`). The caller then steps the optimizer, reports
    the returned partitions as the step's `StepMetrics.quarantined`, and advances `run.next_step`, as `step()` does.
    """
    check_max_grad_norm(max_grad_norm)
    return _clip_and_quarantine(run.params, model, max_grad_norm, run.quarantined, run.next_step)


@dataclass
class Run:
    """What a run carries from one step to the next. Set by start(), advanced by step()."""

    params: kp.Whole
    precision: str
    packing: bool  # packed rows allowed: what admitted the run certifies segment isolation (G7), see start()
    next_step: int = 0
    quarantined: set = field(default_factory=set)
    admission: Any = None  # what admitted the run: start()'s `admit` returned it; by default, the support record
    contributions: list = field(default_factory=list)  # what installed packages contributed (kilearn.contributions)
    # adapters.snapshot of the adapter as the run began, for a reference KL against "start". A resumed run is given
    # the original start again (a snapshot of the adapter it began from), not the adapter it resumes.
    reference_start: dict | None = None


def start(model: nn.Module, params: kp.Whole, precision: str, optimizer: torch.optim.Optimizer, *,
          start_step: int = 0, quarantined: Iterable[str] = (),
          admit: Callable[[nn.Module, str], Any] | None = None, packing: bool | None = None) -> Run:
    """Every check a run needs before its first step: the precision contract, admission, the trainable parameters,
    and an optimizer that holds all of them.

    `quarantined` names the partitions an earlier run of these parameters quarantined (StepMetrics.quarantined,
    persisted with the step): they stay frozen, so a resumed run cannot revive a diverged adapter from its stale
    momentum. Quarantine lasts for the rest of the run, and a resume continues the run.

    `admit` is the admission policy: called once as `admit(model, precision)` after the precision check and before
    any parameter changes, it raises to refuse the run, and what it returns is kept as `Run.admission`. None is
    kilearn's own: `onboard.require`, the support record on these pins. A caller with its own policy (another records
    directory, a recorded refusal instead of a raised one) passes it here rather than copying start().

    `packing` says whether this run may train packed rows (several sequences in one row, `segment_ids`). Only what
    admitted the run can allow it: rows are packed only when the returned record certifies segment isolation (G7,
    `onboard.certifies_packing`), so an injected policy that returns anything else admits unpacked rows only. None
    packs exactly when the record certifies it; False refuses packed rows whatever the record says; True requires the
    certification and refuses to start without it. A caller can narrow packing, never widen it.
    """
    if packing is not None and type(packing) is not bool:
        raise ValueError(f"packing is None, True or False, got {packing!r}")
    kp.assert_realized(model, precision)
    if admit is None:
        # an architecture is supported only while its gate passes on these pins
        record = onboard.require(model, precision)
    else:
        record = admit(model, precision)
    certified = onboard.certifies_packing(record)
    if packing and not certified:
        raise ValueError("packing=True, and what admitted this run does not certify segment isolation (G7): "
                         "train unpacked rows, or admit the run with a record whose every gate run passed G7")
    trainable = params.apply(model)
    if not trainable:
        raise ValueError("no parameters to train")
    partitions = params.partitions(model)
    quarantined = set(quarantined)
    unknown = sorted(quarantined - partitions.keys())
    if unknown:
        raise ValueError(f"quarantined partitions {unknown} are not partitions of these params")
    if quarantined >= partitions.keys():
        raise ValueError("every partition is quarantined; nothing left to train")
    for name in quarantined:
        for p in partitions[name]:
            p.requires_grad_(False)
    members = [id(p) for name, ps in partitions.items() if name not in quarantined for p in ps]
    expected = {id(p) for p in model.parameters() if p.requires_grad}
    if len(members) != len(set(members)) or set(members) != expected:
        raise ValueError("optimizer partitions must contain every trainable parameter exactly once, and no others")
    partition_groups = params.partition_groups(model)
    if partition_groups.keys() != partitions.keys() or any(type(g) is not int or g < 0
                                                          for g in partition_groups.values()):
        raise ValueError("each optimizer partition must name its nonnegative integer normalization group")
    # A trainable parameter the optimizer doesn't hold is silently never updated — the adapter that did nothing.
    held = {id(p) for group in optimizer.param_groups for p in group["params"]}
    orphans = sorted(n for n, p in model.named_parameters() if p.requires_grad and id(p) not in held)
    if orphans:
        raise ValueError(f"{len(orphans)} trainable parameters are not in the optimizer, e.g. {orphans[:3]} — "
                         "build the optimizer after params.apply(model)")
    model.train()
    return Run(params, precision, certified if packing is None else packing, start_step, quarantined,
               admission=record, contributions=contributions.load())


def step(model: nn.Module, run: Run, micro_batches: Sequence[Batch], signals: Sequence[Signal],
         optimizer: torch.optim.Optimizer, *, max_grad_norm: float | None = None,
         totals: dict | None = None) -> StepMetrics:
    """One optimizer step. The unit a caller drives — train() is a loop of these, and so would a service be.
    `totals`: see `step_loss`; a mesh's step gives them when its ranks' weights differ."""
    check_max_grad_norm(max_grad_norm)
    optimizer.zero_grad(set_to_none=True)
    out = step_loss(model, micro_batches, signals, run.params, run.precision, run.packing, totals=totals,
                    start=run.reference_start)
    norm, new = clip_and_quarantine(model, run, max_grad_norm=max_grad_norm)
    optimizer.step()  # a parameter with no gradient — an absent or quarantined partition — is left untouched
    metrics = StepMetrics(step=run.next_step, loss=out["loss"], weight=out["weight"], grad_norm=norm, quarantined=new,
                          masked=out["masked"])
    run.next_step += 1
    return metrics


def train(
    model: nn.Module,
    params: kp.Whole,
    data: Iterator[Batch],
    signals: Sequence[Signal],
    precision: str,
    *,
    optimizer: torch.optim.Optimizer,
    steps: int,
    micro_batches: int = 1,
    max_grad_norm: float | None = None,
    start_step: int = 0,
    quarantined: Iterable[str] = (),
) -> list[StepMetrics]:
    check_max_grad_norm(max_grad_norm)  # before start() changes which parameters train
    run = start(model, params, precision, optimizer, start_step=start_step, quarantined=quarantined)
    return [step(model, run, [next(data) for _ in range(micro_batches)], signals, optimizer, max_grad_norm=max_grad_norm)
            for _ in range(steps)]
