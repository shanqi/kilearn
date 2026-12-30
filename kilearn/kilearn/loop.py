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

from kilearn import contributions
from kilearn import onboard
from kilearn import params as kp
from kilearn import routing as kr
from kilearn import signals as ks
from kilearn.scoring import (_chunked_scores, _reference_chunked, _reference_scores, _scores_with_reference, _scoring,
                             _token_logprobs, check_head_chunk, scores, token_logprobs)
from kilearn.signals import Batch, Signal, check_batch, check_fields, check_finite

__all__ = ["MismatchRefused", "Partial", "Run", "StepMetrics", "accumulate", "begin", "check_gate", "check_head_chunk",
           "clip_and_quarantine", "finish", "scores", "start", "step", "step_loss", "token_logprobs", "train"]


@dataclass(frozen=True)
class StepMetrics:
    step: int
    loss: dict[str, float]  # per signal, normalised (the mean over groups that had weight)
    # per signal, the step's denominator: its total weight, or under "constant" aggregation its positions
    weight: dict[str, float]
    grad_norm: float  # over the partitions that were not quarantined
    quarantined: tuple[str, ...] = ()  # partitions whose gradient went non-finite this step
    # per signal, the part of `weight` the signal itself excluded, in weight's unit: masked / weight is its share
    masked: dict[str, float] = field(default_factory=dict)
    # per policy-gradient signal, how far the trainer sat from the sampler as the step began (signals.mismatch_summary)
    mismatch: dict[str, dict] = field(default_factory=dict)
    # when the step replayed a sampler's routing (kilearn.routing): its positions, and where the trainer would have
    # chosen other experts (routing.summary)
    routing: dict = field(default_factory=dict)


class MismatchRefused(ValueError):
    """A step the gate refused (`step(gate=)`): nothing moved, the parameters, the optimizer's state and the step count
    are as they were. `failures` says which bounds, `mismatch` what the step measured."""

    def __init__(self, step: int, failures: Sequence[str], mismatch: dict):
        super().__init__(f"step {step} refused before its update, the trainer too far from the sampler: "
                         + "; ".join(failures))
        self.step, self.failures, self.mismatch = step, list(failures), mismatch


def check_gate(gate, signals: Sequence[Signal]) -> None:
    """None gates nothing; a gate is a `signals.MismatchGate`, and some signal of the step must measure a mismatch
    (a policy gradient), or no step could pass it."""
    if gate is None:
        return
    if not isinstance(gate, ks.MismatchGate):
        raise ValueError(f"a step's gate is a signals.MismatchGate or None, got {type(gate).__name__}")
    if not any(callable(getattr(s, "mismatch", None)) for s in signals):
        raise ValueError("a mismatch gate bounds a policy gradient's trainer against its sampler, and no signal of "
                         "this step measures one")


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
              totals: dict | None = None, start: dict | None = None, head_chunk: int | None = None,
              partial: Partial | None = None) -> dict:
    """Run forward and backward over one optimizer step. The one visible place loss is aggregated.

    Each signal is normalised by its own total weight over the whole step, counted before the first forward pass,
    within each normalisation group that `params` assigns tokens to (one group, unless it is an adapter bank). So K
    micro-batches of B/K give the same gradient as one batch of B, and one adapter's gradient does not depend on how
    much of the batch the others had. (Across ranks this is where the totals would be all-reduced — the only
    communication the loss needs; the reference loop is one process.)

    `packing` is what admitted the run (`Run.packing`, see start()): without it a packed row is refused; with it the
    step's scorers take it at its word and do not ask kilearn's own records again, as the public scorers do.

    `totals` is that case: the caller's step is larger than these micro-batches (they are one rank's of a mesh), and
    it gives each signal's denominator in each group for this call — the whole step's total divided by the number of
    equal parts whose gradients are averaged. A signal's own weight here must have a positive denominator there.

    `start` is where the run began (`adapters.snapshot`, carried as `Run.reference_start`): a reference KL against
    "start" is scored with the adapter set to it. Such a signal without it is refused before any forward pass.

    `head_chunk` (None: every position, the model's own forward) scores only the positions some signal weighs, the
    output layer applied `head_chunk` rows at a time (the chunked head, above): the same loss and gradients, without
    the batch's [B, T, V] log-softmax held to the backward pass. A run takes it from what admitted it (G9, `start`).

    `partial` is a step whose micro-batches come a few at a time, before its size is known (`Partial`, `begin`,
    `accumulate`, `finish`): these passes add each signal's raw weighted loss (every denominator 1) and their counts to
    it, and its `finish` makes the means. No `totals` with it.
    """
    check_head_chunk(head_chunk)
    if not micro_batches:
        raise ValueError("a step needs at least one micro-batch")
    names = [s.name for s in signals]
    if partial is not None and names != [s.name for s in partial.signals]:
        raise ValueError(f"a partial step's passes score its own signals {[s.name for s in partial.signals]}, "
                         f"not {names}")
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
        kr.check(model, batch)  # a recording this model cannot replay is refused before any forward pass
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
    if partial is not None:  # the step's size is not known yet: raw sums now (every denominator 1), means at finish()
        totals = partial._count(own, n, given=totals)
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
    # A policy gradient's trainer against its sampler at the tokens it weighs, from the forward the step trains on.
    measured = {s.name: torch.zeros(6, dtype=torch.float64) for s in signals
                if callable(getattr(s, "mismatch", None)) and totals[s.name].any()}
    teacher_at = sorted({s.temperature for s in signals if getattr(s, "temperature", None) is not None})
    replayed: dict = {}
    if partial is not None:  # these passes add to what the step's earlier ones summed, counted and measured
        sums, masked, measured, replayed = partial.sums, partial.masked, partial.measured, partial.replayed
    # A signal that declares `reference` (ReferenceKL) is given the policy's and the reference's scores. The reference
    # is scored only when one is present and has weight this step, so a step without one is the step it always was.
    forms = {s.reference for s in signals if getattr(s, "reference", None) is not None and totals[s.name].any()}
    for batch, w, g in zip(micro_batches, weights, groups):
        # A sampler's routing, when the batch records one, is replayed over the forward and the backward alike.
        with kr.replay(model, batch.fields.get(kr.ROUTED), replayed):
            ref = None
            scored = None
            if head_chunk is not None:
                # The positions some signal weighs: the loss is Σ per-token loss × weight, so nothing else enters it.
                scored = torch.zeros(batch.labels.shape, dtype=torch.bool, device=batch.labels.device)
                for value in w.values():
                    scored |= value.detach().to(scored.device) > 0
            if forms and scored is not None:
                reference, reference_rows = _reference_chunked(model, batch, scored, params=params, precision=precision,
                                                               full="exact" in forms,
                                                               start=start if "start" in against else None,
                                                               head_chunk=head_chunk)
                tlp, sparse, exact = _chunked_scores(model, batch, scored, teacher_at=teacher_at, params=params,
                                                     precision=precision, head_chunk=head_chunk,
                                                     reference_rows=reference_rows)
                ref = ks.Reference(tlp, reference.to(tlp.device), exact)
                del reference_rows
            elif scored is not None:
                tlp, sparse, _ = _chunked_scores(model, batch, scored, teacher_at=teacher_at, params=params,
                                                 precision=precision, head_chunk=head_chunk)
            elif forms:
                reference, reference_full = _reference_scores(model, batch, params=params, precision=precision,
                                                              full="exact" in forms,
                                                              start=start if "start" in against else None)
                tlp, sparse, ref = _scores_with_reference(model, batch, teacher_at=teacher_at, params=params,
                                                          precision=precision, reference=reference,
                                                          reference_full=reference_full)
                del reference_full
            else:  # the run's packing was checked above, as `packing`: what admitted it, not kilearn's own records
                with _scoring(model, batch, params, precision):
                    tlp, sparse = (_token_logprobs(model, batch, teacher_at=tuple(teacher_at)) if teacher_at
                                   else (_token_logprobs(model, batch), {}))
            # The precision context owns the forward; loss reduction and backward must not inherit caller autocast.
            with torch.autocast(tlp.device.type, enabled=False):
                loss = tlp.new_zeros(())
                for s in signals:
                    if not totals[s.name].any():  # nothing to learn from this signal this step: it contributes 0
                        continue
                    # A signal that declares a temperature is given the student's log-probabilities of the teacher's
                    # IDs at it; one that declares a reference, the policy's and the reference's scores; every other
                    # signal, the label's.
                    per_token = s.loss(ref if getattr(s, "reference", None) is not None
                                       else sparse.get(getattr(s, "temperature", None), tlp), batch)
                    if per_token.shape != batch.labels.shape:  # a [B, 1] loss would broadcast over every weighted token
                        raise ValueError(f"signal {s.name!r} loss must be per token, [B, T] like the labels "
                                         f"{list(batch.labels.shape)}, got {list(per_token.shape)}")
                    if scored is not None:
                        # An unscored position holds 0 for its scores, and a signal may make anything of that (exp of a
                        # large ratio): its loss is 0 there, as its weight is, so no inf × 0 reaches the step's sums.
                        per_token = torch.where(scored.to(per_token.device), per_token, 0.0)
                    excluded = s.excluded(tlp, batch)
                    if excluded.shape != batch.labels.shape or excluded.dtype != torch.bool:
                        raise ValueError(f"signal {s.name!r} excluded() must be a bool [B, T] tensor like the labels")
                    masked[s.name] += float((w[s.name].detach().cpu().double() * excluded.cpu()).sum())
                    if s.name in measured:
                        measured[s.name] += s.mismatch(tlp, batch, w[s.name])
                    weighted = per_token * w[s.name]
                    denominator = totals[s.name][g].to(device=weighted.device, dtype=weighted.dtype)
                    sums[s.name].index_add_(0, g.flatten(), weighted.detach().cpu().flatten().double())
                    loss = loss + (weighted / torch.where(denominator > 0, denominator, 1.0).to(weighted.dtype)).sum()
                if loss.requires_grad:
                    loss.backward()
    routed = any(kr.ROUTED in b.fields for b in micro_batches)
    if partial is not None:  # finish() divides by the step's totals, drops what is inactive and makes the means
        partial.passes += len(micro_batches)
        partial.routed = partial.routed or routed
        return {"passes": partial.passes}
    _drop_inactive(model, params, totals)
    return _summary(signals, totals, sums, _masked_as_weight(signals, masked, weights, own), measured, replayed,
                    routed=routed)


def _masked_as_weight(signals: Sequence[Signal], masked: dict, weights: Sequence[dict], own: dict) -> dict:
    """Each signal's masked weight in the unit of its reported `weight`. The two are one unit already, except under
    constant aggregation: its `weight` is the step's denominator, positions (prompt and padding included), while what
    the signal excluded is summed over its weight. There each unit of weight counts as positions / weight, so that
    masked / weight is the share of the signal's weight it excluded, 1.0 when it excluded all of it. Only the report
    changes: the loss and the gradient never read it."""
    out = dict(masked)
    for s in signals:
        if s.aggregation == "constant":
            given = sum(float(w[s.name].detach().cpu().double().sum()) for w in weights)
            if given > 0:
                out[s.name] = masked[s.name] / given * float(own[s.name].sum())
    return out


def _drop_inactive(model: nn.Module, params: kp.Whole, totals: dict) -> None:
    """A routed slot can have a zero gradient from a masked loss while a neighbor trains. AdamW would still apply its
    decay and stored momentum; only grad=None leaves both its parameters and optimizer state untouched."""
    active_groups = {g for total in totals.values() for g in (total > 0).nonzero().flatten().tolist()}
    partition_groups = params.partition_groups(model)
    for name, ps in params.partitions(model).items():
        if partition_groups[name] not in active_groups:
            for p in ps:
                p.grad = None


def _summary(signals: Sequence[Signal], totals: dict, sums: dict, masked: dict, measured: dict, replayed: dict, *,
             routed: bool) -> dict:
    """A step's report from what its passes summed: each signal's normalised loss, weight, masked weight, the policy
    gradient's mismatch and the routing it replayed."""
    losses = {}
    for name, total in totals.items():
        active = total > 0
        losses[name] = float((sums[name][active] / total[active]).mean()) if active.any() else 0.0
    # `weight` is what the signal was given; `masked` is the part of it the signal itself left out.
    out = {"loss": losses, "weight": {name: float(t.sum()) for name, t in totals.items()}, "masked": masked}
    if measured:  # a step with no policy gradient returns what it always did
        caps = {s.name: getattr(s, "cap", None) for s in signals}
        out["mismatch"] = {name: ks.mismatch_summary(m, truncation=caps[name] is not None)
                           for name, m in measured.items()}
    if routed:  # a step without a recording returns what it always did
        out["routing"] = kr.summary(replayed)
    return out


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
    # The chunked head's rows (step_loss), or None for the model's own forward: set by start() where what admitted the
    # run certifies it (G9).
    head_chunk: int | None = None


def start(model: nn.Module, params: kp.Whole, precision: str, optimizer: torch.optim.Optimizer, *,
          start_step: int = 0, quarantined: Iterable[str] = (),
          admit: Callable[[nn.Module, str], Any] | None = None, packing: bool | None = None,
          head_chunk: int | None = None) -> Run:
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

    `head_chunk` scores each step at the positions its signals weigh only, the output layer applied that many rows at
    a time (step_loss); None scores every position with the model's own forward. Like packing, only what admitted the
    run can allow it: the returned record must certify the architecture's output-layer split (G9,
    `onboard.certifies_head`), or the run is refused before anything changes.
    """
    if packing is not None and type(packing) is not bool:
        raise ValueError(f"packing is None, True or False, got {packing!r}")
    check_head_chunk(head_chunk)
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
    if head_chunk is not None and not onboard.certifies_head(record):
        raise ValueError("head_chunk is set, and what admitted this run does not certify the architecture's "
                         "output-layer split (G9): train with head_chunk=None, or admit the run with a record whose "
                         "every gate run passed G9 under the split declared now (onboard.HEADS)")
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
    _no_cudnn_attention()
    return Run(params, precision, certified if packing is None else packing, start_step, quarantined,
               admission=record, contributions=contributions.load(), head_chunk=head_chunk)


def _no_cudnn_attention() -> None:
    """A run never trains through SDPA's cuDNN attention: start() turns it off for the process.

    On a Blackwell GPU (sm100; torch 2.14 with its CUDA 13 cuDNN), cuDNN's backward of a masked attention call gave dq
    non-finite at a few (position, head) spots of one call, 15 of 7,808 in a Qwen 4 sparse-attention layer, its output
    and dk and dv finite and its finite dq within 1e-8 of the math backend's; remade on the same inputs and incoming
    gradient, it gave the same spots again, and the memory-efficient and math backends gave none. SDPA prefers cuDNN for
    a masked call wherever it can run one, and a step cannot tell a wrong gradient from a right one until one is
    non-finite and stops the run (clip_and_quarantine), so training leaves the choice to the others: memory-efficient
    attention, flash where there is no mask, math.

    Process-wide, as SDPA's backend choice is: a context around the step would not reach activation recompute, which
    runs the forward again in the backward pass after the step's contexts have closed, and on autograd's threads. It
    changes nothing off CUDA, and forward-only scoring outside a run keeps whatever the process chose."""
    torch.backends.cuda.enable_cudnn_sdp(False)


def step(model: nn.Module, run: Run, micro_batches: Sequence[Batch], signals: Sequence[Signal],
         optimizer: torch.optim.Optimizer, *, max_grad_norm: float | None = None,
         totals: dict | None = None, gate: ks.MismatchGate | None = None) -> StepMetrics:
    """One optimizer step. The unit a caller drives — train() is a loop of these, and so would a service be.
    `totals`: see `step_loss`; a mesh's step gives them when its ranks' weights differ.

    `gate` (None: none) bounds how far the trainer sits from the sampler at the policy gradient's tokens, measured in
    the forward the step trains on: a step outside it raises `MismatchRefused` after the backward pass and before
    anything moves (its gradients are dropped; no clipping, quarantine, update or step count)."""
    check_max_grad_norm(max_grad_norm)
    check_gate(gate, signals)
    optimizer.zero_grad(set_to_none=True)
    out = step_loss(model, micro_batches, signals, run.params, run.precision, run.packing, totals=totals,
                    start=run.reference_start, head_chunk=run.head_chunk)
    return _update(model, run, out, optimizer, max_grad_norm=max_grad_norm, gate=gate)


def _update(model: nn.Module, run: Run, out: dict, optimizer: torch.optim.Optimizer, *,
            max_grad_norm: float | None, gate: ks.MismatchGate | None) -> StepMetrics:
    """A step's gradients made (`out` is what step_loss reported): the gate, clipping and quarantine, the update and
    the step count."""
    mismatch = out.get("mismatch", {})
    if gate is not None:
        failures = gate.failures(mismatch)
        if failures:
            optimizer.zero_grad(set_to_none=True)
            raise MismatchRefused(run.next_step, failures, mismatch)
    norm, new = clip_and_quarantine(model, run, max_grad_norm=max_grad_norm)
    optimizer.step()  # a parameter with no gradient — an absent or quarantined partition — is left untouched
    metrics = StepMetrics(step=run.next_step, loss=out["loss"], weight=out["weight"], grad_norm=norm, quarantined=new,
                          masked=out["masked"], mismatch=mismatch, routing=out.get("routing", {}))
    run.next_step += 1
    return metrics


class Partial:
    """One optimizer step whose micro-batches come a few at a time, before the step's size is known: `begin`, then
    `accumulate` as each few come, then `finish`. A trainer can then run the forward and backward passes of a step's
    first rows while its last ones are still being made (an RL round's groups, as each is sampled).

    Each signal is normalised by its total weight over the whole step, as in `step`; the total is known only at the
    end, so the passes add each signal's raw weighted loss (every denominator 1) and its weight, and `finish` divides
    the summed gradients by the total. In exact arithmetic that is `step`'s gradient over the same micro-batches; in
    floating point it is rounded once at the end instead of at each token, and summed in the order the micro-batches
    came. The same micro-batches in the same order give the same bytes however long apart they came.

    One division is exact only when it is every signal's: every signal that has weight must have the same total (one
    aggregation, by token or by sequence, over one weight, such as a policy gradient and its reference KL), and the
    parameters one normalisation group (an adapter or the whole model, not a bank). Anything else is refused before the
    forward pass of the call that shows it, or at `finish` before anything moves.

    Several processes can share a step's micro-batches, each holding the same parameters and its own `begin` and
    `accumulate`: what the passes add is a sum over micro-batches in any grouping, so `finish(reduce=)` sums it over
    the processes before its one division, and every process then makes the same update."""

    def __init__(self, signals: Sequence[Signal], *, gate: ks.MismatchGate | None = None,
                 max_grad_norm: float | None = None):
        check_max_grad_norm(max_grad_norm)
        check_gate(gate, signals)
        for s in signals:
            if s.aggregation not in ("token", "sequence"):
                raise ValueError(f"signal {s.name!r}: a step made a few micro-batches at a time divides by its total "
                                 f"weight at the end, which holds for aggregation by token or by sequence, not "
                                 f"{s.aggregation!r} (its denominator counts positions without weight too)")
        self.signals, self.gate, self.max_grad_norm = tuple(signals), gate, max_grad_norm
        self.totals = {s.name: torch.zeros(1, dtype=torch.float64) for s in signals}
        # What the passes add into, as step_loss makes them for a whole step; `measured` holds every policy gradient,
        # and finish() keeps those with weight.
        self.sums = {s.name: torch.zeros(1, dtype=torch.float64) for s in signals}
        self.masked = {s.name: 0.0 for s in signals}
        self.measured = {s.name: torch.zeros(6, dtype=torch.float64) for s in signals
                         if callable(getattr(s, "mismatch", None))}
        self.replayed: dict = {}
        self.passes, self.routed, self.finished = 0, False, False

    def _count(self, own: dict, n: int, *, given: dict | None) -> dict:
        """Add one call's weights (step_loss's `own`) to the step's totals; the call's denominators: 1 for a signal
        with weight in it, 0 (skipped, as `step` skips a signal without weight) for one without."""
        if self.finished:
            raise ValueError("this step is finished: begin another")
        if given is not None:
            raise ValueError("a step made a few micro-batches at a time counts its own totals: give no totals")
        if n != 1:
            raise ValueError(f"these micro-batches hold {n} normalisation groups (an adapter bank's): a step made a "
                             "few micro-batches at a time divides by one total at its end, which holds for one group "
                             "only")
        weighed = {name: t for name, t in own.items() if t.any()}
        first = next(iter(weighed.values()), None)
        if any(not torch.equal(t, first) for t in weighed.values()):
            raise ValueError(f"the signals' weights differ in these micro-batches "
                             f"{ {name: float(t.sum()) for name, t in weighed.items()} }: one division at the end is "
                             "exact only when every signal with weight has the same total")
        for name, t in own.items():
            self.totals[name] += t
        return {name: (t > 0).to(torch.float64) for name, t in own.items()}


def begin(optimizer: torch.optim.Optimizer, signals: Sequence[Signal], *, gate: ks.MismatchGate | None = None,
          max_grad_norm: float | None = None) -> Partial:
    """A step whose micro-batches come a few at a time (`Partial`), its gradients starting from nothing. `gate` and
    `max_grad_norm` are `step`'s, checked now and applied at `finish`."""
    partial = Partial(signals, gate=gate, max_grad_norm=max_grad_norm)
    optimizer.zero_grad(set_to_none=True)
    return partial


def accumulate(model: nn.Module, run: Run, partial: Partial, micro_batches: Sequence[Batch]) -> None:
    """The forward and backward passes of some of a step's micro-batches (`begin`), run as `step` runs them: the
    run's packing, its start for a reference KL against it, its chunked head. A call that raises ends the step (some
    of its passes may be in it, others not): begin another."""
    if partial.finished:
        raise ValueError("this step is finished: begin another")
    if any(p.requires_grad and p.dtype == torch.float16 for p in model.parameters()):
        raise ValueError("a step made a few micro-batches at a time sums raw gradients before its one division, which "
                         "can overflow fp16 parameters' gradients: train them by `step`")
    groups = set(run.params.partition_groups(model).values())
    if len(groups) > 1:
        raise ValueError(f"these parameters have {len(groups)} normalisation groups (an adapter bank): a step made a "
                         "few micro-batches at a time divides by one total at its end, which holds for one group only")
    try:
        step_loss(model, micro_batches, partial.signals, run.params, run.precision, run.packing, partial=partial,
                  start=run.reference_start, head_chunk=run.head_chunk)
    except BaseException:  # some of these passes may be summed and counted, others not: the step cannot be finished
        partial.finished = True
        raise


def finish(model: nn.Module, run: Run, partial: Partial, optimizer: torch.optim.Optimizer, *,
           reduce: Callable[[list[torch.Tensor]], None] | None = None) -> StepMetrics:
    """The step `begin` started, once its last micro-batch is in: the summed gradients divided by the step's total
    weight, then as `step`: the gate (MismatchRefused, nothing moved), clipping and quarantine, the update and the
    step count.

    `reduce`, for a step whose micro-batches several processes shared (`Partial`): a function that sums a list of
    tensors in place over those processes (`torch.distributed.all_reduce` on each, say), which every one of them calls
    here together. It is given the gradients and everything the passes counted (weights, sums, masked weight, mismatch,
    replayed routing, passes); after it each process holds the step's sums, and the rest is the one-process `finish`,
    the same on every process, refusals included. The step is finished once they are summed, whatever follows."""
    if partial.finished:
        raise ValueError("this step is finished: begin another")
    if reduce is not None:
        partial.finished = True  # its sums become the step's: summed again, they would count twice
        _reduce(model, partial, reduce)
    if not partial.passes:
        raise ValueError("a step needs at least one micro-batch")
    weighed = [t for t in partial.totals.values() if t.any()]
    if any(not torch.equal(t, weighed[0]) for t in weighed[1:]):
        optimizer.zero_grad(set_to_none=True)
        raise ValueError(f"the signals' total weights differ "
                         f"{ {name: float(t.sum()) for name, t in partial.totals.items()} }: one division at the end "
                         "is exact only when every signal with weight has the same total; nothing moved")
    partial.finished = True
    if weighed:
        total = float(weighed[0][0])
        for p in model.parameters():
            if p.grad is not None:
                p.grad.div_(total)
    _drop_inactive(model, run.params, partial.totals)
    measured = {name: m for name, m in partial.measured.items() if partial.totals[name].any()}
    out = _summary(partial.signals, partial.totals, partial.sums, partial.masked, measured, partial.replayed,
                   routed=partial.routed)
    return _update(model, run, out, optimizer, max_grad_norm=partial.max_grad_norm, gate=partial.gate)


def _reduce(model: nn.Module, partial: Partial, reduce: Callable[[list[torch.Tensor]], None]) -> None:
    """`finish(reduce=)`: this process's share of the step summed with the others'. The trainable parameters'
    gradients go as one float32 tensor (a parameter without a gradient here adds zeros) with a count of the processes
    that had one, so a parameter none of them had a gradient for keeps none, as in one process; what the passes
    counted goes as one float64 tensor, laid out by the signals' order, the same in every process."""
    params = [p for p in model.parameters() if p.requires_grad]
    device = params[0].device if params else torch.device("cpu")
    grads = torch.cat([p.grad.detach().flatten().float().to(device) if p.grad is not None
                       else torch.zeros(p.numel(), dtype=torch.float32, device=device) for p in params]) \
        if params else torch.zeros(0, dtype=torch.float32, device=device)
    held = torch.tensor([float(p.grad is not None) for p in params], dtype=torch.float32, device=device)
    names = [s.name for s in partial.signals]
    measured = [n for n in names if n in partial.measured]
    report = partial.replayed
    counted = torch.cat([partial.totals[n].flatten() for n in names] + [partial.sums[n].flatten() for n in names]
                        + [torch.tensor([partial.masked[n] for n in names], dtype=torch.float64)]
                        + [partial.measured[n].flatten() for n in measured]
                        + [torch.tensor([report.get("positions", 0), report.get("differ", 0), partial.passes,
                                         float(partial.routed)], dtype=torch.float64)])
    counted = counted.to(device=device if device.type != "mps" else "cpu")  # no float64 on that device
    reduce([grads, held, counted])
    offset = 0
    for p, has in zip(params, held.tolist()):
        p.grad = grads[offset:offset + p.numel()].view_as(p).to(device=p.device, dtype=p.dtype) if has else None
        offset += p.numel()
    counted = counted.cpu()
    at = 0

    def take(n: int) -> torch.Tensor:
        nonlocal at
        at += n
        return counted[at - n:at].clone()

    for n in names:
        partial.totals[n] = take(partial.totals[n].numel())
    for n in names:
        partial.sums[n] = take(partial.sums[n].numel())
    partial.masked = dict(zip(names, take(len(names)).tolist()))
    for n in measured:
        partial.measured[n] = take(6)
    positions, differ, passes, routed = take(4).tolist()
    partial.replayed = {"positions": int(positions), "differ": int(differ)} if report or positions else {}
    partial.passes, partial.routed = int(passes), bool(routed)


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
    head_chunk: int | None = None,
) -> list[StepMetrics]:
    check_max_grad_norm(max_grad_norm)  # before start() changes which parameters train
    run = start(model, params, precision, optimizer, start_step=start_step, quarantined=quarantined,
                head_chunk=head_chunk)
    return [step(model, run, [next(data) for _ in range(micro_batches)], signals, optimizer, max_grad_norm=max_grad_norm)
            for _ in range(steps)]
