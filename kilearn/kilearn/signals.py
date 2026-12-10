"""Batches and signals (spec F3). A signal says what each token's loss is and how much it counts."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import ClassVar, Mapping, NamedTuple, Protocol

import torch

__all__ = ["Batch", "CrossEntropy", "ForwardKL", "MixedKL", "PolicyGradient", "Reference", "ReferenceKL", "Signal",
           "Sparse", "Weighted", "check_batch", "check_finite", "check_teacher", "distillation"]


AGGREGATIONS = ("token", "constant", "sequence")


def sequence_weights(batch: "Batch") -> torch.Tensor:
    """[B, T]: each loss position's share of its own sequence, 1 / (that sequence's loss positions), and 0 off the
    mask. A sequence is a row, or a (row, segment) of a packed row. Summed over a step these weights count the
    sequences that have a loss position, so the "sequence" aggregation is the mean over sequences of each sequence's
    own token mean, the same however the sequences are split over micro-batches or packed into rows."""
    mask = batch.loss_mask.float()
    segments = batch.fields.get("segment_ids")
    if segments is None:
        count = mask.sum(1, keepdim=True)
        return mask / count.clamp_min(1.0)
    out = torch.zeros_like(mask)
    for row in range(mask.shape[0]):
        ids = segments[row].long()
        counts = torch.zeros(int(ids.max()) + 1, dtype=mask.dtype, device=mask.device).index_add_(0, ids, mask[row])
        out[row] = mask[row] / counts[ids].clamp_min(1.0)
    return out


def _aggregated(signal, batch: "Batch") -> torch.Tensor:
    """A signal's per-token weight under its aggregation: the mask, or for "sequence" each position's share of its
    sequence."""
    return sequence_weights(batch) if signal.aggregation == "sequence" else batch.loss_mask.float()


@dataclass(frozen=True)
class Teacher:
    """A teacher's next-token distribution at every position, kept sparse: its K most probable token IDs, their
    log-probabilities, and the mass of everything else as one bucket. All at `temperature`, from the teacher's full
    vocabulary, on the same prefix the student scores: position t is about the token `labels[t]` stands for."""

    ids: torch.Tensor  # [B, T, K] long, distinct within a position
    logprobs: torch.Tensor  # [B, T, K] float, log p of each ID
    tail: torch.Tensor  # [B, T] float, the probability of all other IDs together, in [0, 1]
    temperature: float


class Sparse(NamedTuple):
    """The student's side of a `Teacher`, from the student's own full-vocabulary normalization."""

    logprobs: torch.Tensor  # [B, T, K], log q of each teacher ID
    tail: torch.Tensor  # [B, T], log of the mass q gives every other ID; -inf when the IDs are the whole vocabulary


@dataclass(frozen=True)
class Batch:
    input_ids: torch.Tensor  # [B, T] long
    labels: torch.Tensor  # [B, T] long, the target at each position (already shifted)
    loss_mask: torch.Tensor  # [B, T] bool
    fields: Mapping[str, torch.Tensor] = field(default_factory=dict)  # signal-specific inputs, finite everywhere
    teacher: Teacher | None = None  # sparse teacher targets, validated apart from the [B, T] fields (check_teacher)


class Signal(Protocol):
    name: str  # unique within a step: weights, totals and reported losses are keyed by it
    required_fields: tuple[str, ...]  # per-token inputs, each a [B, T] tensor like the labels
    aggregation: str  # one of AGGREGATIONS: how the loop normalises this signal's loss (F3, "Aggregation")
    # Optional `temperature`: a signal that declares one takes, as the first argument of loss(), the student's
    # `Sparse` log-probabilities of the batch's teacher IDs at that temperature instead of the label's (F3).

    def weight(self, batch: Batch) -> torch.Tensor:
        """Finite, nonnegative per-token weight [B, T], from the batch alone — never from the model."""
        ...

    def loss(self, token_logprobs: torch.Tensor, batch: Batch) -> torch.Tensor:
        """Per-token loss [B, T], unreduced."""
        ...

    def excluded(self, token_logprobs: torch.Tensor, batch: Batch) -> torch.Tensor:
        """Bool [B, T]: the positions this signal itself leaves out of its loss whatever their weight (a ratio band),
        so that the loop can report the weight it dropped. A signal that excludes nothing returns all False."""
        ...


def check_batch(batch: Batch) -> None:
    """A batch is long input ids, long labels and a bool loss mask, all [B, T]. A float or integer mask would weight
    a token by its value — 0.5 by half, 2 twice — through every signal that reads it as a weight."""
    tensors = {"input_ids": batch.input_ids, "labels": batch.labels, "loss_mask": batch.loss_mask}
    wrong = sorted(name for name, value in tensors.items() if not isinstance(value, torch.Tensor))
    if wrong:
        raise TypeError(f"batch {wrong} must be tensors")
    if batch.input_ids.ndim != 2 or any(value.shape != batch.input_ids.shape for value in tensors.values()):
        raise ValueError(f"input_ids, labels and loss_mask must share one [B, T] shape, got "
                         f"{ {name: list(value.shape) for name, value in tensors.items()} }")
    if batch.labels.dtype != torch.long:
        raise TypeError("labels must be long tensors")
    if batch.loss_mask.dtype != torch.bool:
        raise TypeError(f"loss_mask must be a bool tensor, got {batch.loss_mask.dtype}: a mask is not a weight — a "
                        "signal's weight() is where a token counts for more or less")
    # One device for everything a step reads. A mask or a field left on the CPU beside tokens on a card passes
    # every CPU test and stops the first accelerator step, after the forward, with torch's message and not ours.
    tensors.update({f"fields[{name!r}]": v for name, v in batch.fields.items() if isinstance(v, torch.Tensor)})
    if batch.teacher is not None:
        tensors.update({f"teacher.{name}": getattr(batch.teacher, name) for name in ("ids", "logprobs", "tail")
                        if isinstance(getattr(batch.teacher, name), torch.Tensor)})
    devices = {name: str(value.device) for name, value in tensors.items()}
    if len(set(devices.values())) > 1:
        raise ValueError(f"every tensor of a batch must be on one device, got {devices}")


def check_fields(signal: Signal, batch: Batch) -> None:
    """A missing input raises. There are no defaults (a default of zeros once trained against a phantom teacher).
    An undeclared aggregation raises too: a misspelt attribute must not fall back to the token mean. A required
    field must be a [B, T] tensor: one of another shape would broadcast, and a [1, T] field give every row row 0's
    values. A signal must say what it excludes, or a masked step reports weight it never trained."""
    missing = [f for f in signal.required_fields if f not in batch.fields]
    if missing:
        raise KeyError(f"signal {signal.name!r} requires batch fields {missing}; refusing to substitute defaults")
    aggregation = getattr(signal, "aggregation", None)
    if aggregation not in AGGREGATIONS:
        raise ValueError(f"signal {signal.name!r} must declare its aggregation as one of {AGGREGATIONS}, "
                         f"got {aggregation!r}")
    if not callable(getattr(signal, "excluded", None)):
        raise TypeError(f"signal {signal.name!r} must declare excluded(token_logprobs, batch): the positions it leaves "
                        "out of its loss, so that the step can count them")
    for name in signal.required_fields:
        value = batch.fields[name]
        if not isinstance(value, torch.Tensor) or value.shape != batch.labels.shape:
            shape = list(value.shape) if isinstance(value, torch.Tensor) else type(value).__name__
            raise ValueError(f"signal {signal.name!r} field {name!r} must be a [B, T] tensor like the labels "
                             f"{list(batch.labels.shape)}, got {shape}: it would broadcast")


def check_finite(batch: Batch) -> None:
    """Every floating-point field is finite everywhere, masked positions included. A non-finite input is a data
    error, not a divergence: refused before the forward pass, it reaches no gradient. Inside the step it could not be
    contained — a zero weight does not stop NaN coming back through a derivative such as exp'(NaN)."""
    for name, value in batch.fields.items():
        if isinstance(value, torch.Tensor) and value.is_floating_point() and not torch.isfinite(value).all():
            raise ValueError(f"batch field {name!r} must be finite everywhere, masked positions included")


# What the stored masses of a teacher may miss of 1. An exact fp32 sidecar misses 1e-6. One stored as FP16
# log-probabilities moves each log p by up to 2^-11 of itself, so the masses by at most 2^-11 · Σ p·|log p| — the
# entropy of the kept part, a few nats: 3e-3 at six. A sidecar from another temperature, another model's top IDs
# with these masses, or probabilities stored as log-probabilities, misses by tenths.
TEACHER_MASS_TOLERANCE = 1e-2


def check_teacher(batch: Batch, temperature: float) -> None:
    """A batch's teacher targets are what a distillation signal at `temperature` may train against: present, at
    that temperature, [B, T, K] with distinct nonnegative IDs, log-probabilities and a tail that are a distribution
    at every position, masked ones included. Refused before the forward pass. That the IDs are in the vocabulary
    is checked against the student's logits (student_at)."""
    teacher = batch.teacher
    if not isinstance(teacher, Teacher):
        raise KeyError("this signal needs batch.teacher, the sparse teacher targets; refusing to train without one")
    if teacher.temperature != temperature:
        raise ValueError(f"the teacher targets were taken at temperature {teacher.temperature!r} and the signal "
                         f"distils at {temperature!r}: top-K masses at one temperature do not give the tail at another")
    ids, logprobs, tail = teacher.ids, teacher.logprobs, teacher.tail
    if (ids.dtype != torch.long or ids.ndim != 3 or ids.shape[:2] != batch.labels.shape or ids.shape[2] < 1
            or logprobs.shape != ids.shape or not logprobs.is_floating_point()
            or tail.shape != batch.labels.shape or not tail.is_floating_point()):
        raise ValueError(f"teacher targets must be long ids [B, T, K], float logprobs [B, T, K] and a float tail "
                         f"[B, T] for labels {list(batch.labels.shape)}, got {list(ids.shape)}, "
                         f"{list(logprobs.shape)}, {list(tail.shape)}")
    ordered = ids.sort(dim=-1).values
    if bool((ids < 0).any()) or bool((ordered[..., 1:] == ordered[..., :-1]).any()):
        raise ValueError("teacher ids must be nonnegative and distinct within a position: a repeated id counts its "
                         "mass twice")
    if not bool(torch.isfinite(logprobs).all()) or bool((logprobs > 0).any()):
        raise ValueError("teacher logprobs must be finite log-probabilities (<= 0) everywhere, masked positions "
                         "included")
    if not bool(torch.isfinite(tail).all()) or bool(((tail < 0) | (tail > 1)).any()):
        raise ValueError("the teacher tail is a probability in [0, 1]: the mass of every id not listed")
    # In float64 on the CPU, as the loop's own totals are: MPS has no float64.
    total = logprobs.detach().cpu().double().exp().sum(-1) + tail.detach().cpu().double()
    worst = float((total - 1).abs().max())
    if worst > TEACHER_MASS_TOLERANCE:
        raise ValueError(f"teacher masses must sum to 1 at every position with their tail; the worst is off by "
                         f"{worst:.3g} (allowed {TEACHER_MASS_TOLERANCE})")


class _Rest(torch.autograd.Function):
    """log Σ exp(logq) over the IDs that are not listed, at every position: a log-sum-exp of `logq` with the listed
    IDs masked out. Written as `logsumexp(logq.scatter(ids, −inf))` the masked copy — the whole vocabulary at
    every position, a gigabyte per thousand positions at 250,000 tokens — is held from the forward to the backward
    pass. Here it is made a piece at a time and dropped, and the backward pass writes the gradient out:
    exp(logq − rest) on an unlisted ID, zero on a listed one."""

    ELEMENTS = 1 << 26  # of the vocabulary × positions masked at one time

    @staticmethod
    def forward(ctx, logq, ids):
        flat, index = logq.flatten(0, -2), ids.flatten(0, -2)
        rows = max(1, _Rest.ELEMENTS // flat.shape[1])
        rest = flat.new_empty(flat.shape[0])
        for start in range(0, flat.shape[0], rows):
            part = slice(start, start + rows)
            rest[part] = torch.logsumexp(flat[part].scatter(-1, index[part], -math.inf), dim=-1)
        ctx.save_for_backward(logq, ids, rest)  # logq is its own log-softmax's saved output: no new copy
        return rest.reshape(logq.shape[:-1])

    @staticmethod
    def backward(ctx, gradient):
        logq, ids, rest = ctx.saved_tensors
        flat, index, incoming = logq.flatten(0, -2), ids.flatten(0, -2), gradient.flatten()
        rows = max(1, _Rest.ELEMENTS // flat.shape[1])
        out = torch.empty_like(flat)
        for start in range(0, flat.shape[0], rows):
            part = slice(start, start + rows)
            share = (flat[part] - rest[part, None]).exp_().mul_(incoming[part, None])
            out[part] = share.scatter_(-1, index[part], 0.0)
        return out.reshape(logq.shape), None


def student_at(logits: torch.Tensor, teacher: Teacher, temperature: float,
               logprobs: torch.Tensor | None = None) -> Sparse:
    """The student's log-probabilities of the teacher's IDs and of everything else, at `temperature`, normalized
    over the student's whole vocabulary. The tail is a log-sum-exp over the IDs that are not listed, not one minus
    the listed mass: when the student puts nearly everything on the teacher's IDs the subtraction has no digits left.
    `logprobs` is the student's log-softmax at this temperature where the caller already has it: at a vocabulary of
    250,000 a second one is a gigabyte per thousand positions, held until the backward pass."""
    vocab = logits.shape[-1]
    if bool((teacher.ids >= vocab).any()):
        raise ValueError(f"teacher ids must be token IDs in the student's vocabulary of {vocab}")
    logq = torch.log_softmax(logits.float() / temperature, dim=-1) if logprobs is None else logprobs
    ids = teacher.ids.to(logq.device)
    if ids.shape[-1] == vocab:  # nothing is left over: the student gives the rest no mass
        if bool((teacher.tail > 0).any()):
            raise ValueError("the teacher lists every id of the vocabulary and still has a tail")
        return Sparse(logq.gather(-1, ids), logq.new_full(ids.shape[:2], -math.inf))
    return Sparse(logq.gather(-1, ids), _Rest.apply(logq, ids))


@dataclass(frozen=True)
class ForwardKL:
    """Distillation: KL(teacher ‖ student) at `temperature`, exact on the teacher's K IDs plus one bucket for the
    rest. A lower bound of the dense KL, equal to it when every ID is listed. Renormalizing over the listed IDs
    alone would hide the mass the student leaks into the rest; the bucket keeps it in the loss.

    The loss is in nats at the signal's temperature and carries no T² and no mixing weight: `Weighted` applies
    those (see `distillation`)."""

    temperature: float
    name: ClassVar[str] = "kl"
    required_fields: ClassVar[tuple[str, ...]] = ()
    aggregation: ClassVar[str] = "token"

    def __post_init__(self):
        if (isinstance(self.temperature, bool) or not isinstance(self.temperature, (int, float))
                or not math.isfinite(self.temperature) or self.temperature <= 0):
            raise ValueError("a distillation temperature must be a finite positive number")

    def weight(self, batch: Batch) -> torch.Tensor:
        return batch.loss_mask.float()

    def loss(self, student: Sparse, batch: Batch) -> torch.Tensor:
        if not isinstance(student, Sparse):
            raise TypeError("ForwardKL takes the student's Sparse log-probabilities of the teacher's ids: the loop "
                            "passes them to a signal that declares `temperature`")
        teacher = batch.teacher
        logp = teacher.logprobs.to(student.logprobs.device, torch.float32)
        tail = teacher.tail.to(student.tail.device, torch.float32)
        listed = (logp.exp() * (logp - student.logprobs)).sum(-1)
        # A bucket the teacher gives no mass contributes zero, whatever the student gives it. Mass the teacher
        # gives a bucket the student has emptied is an infinite loss, and stays one.
        rest = torch.where(tail > 0, tail * (tail.clamp_min(torch.finfo(torch.float32).tiny).log() - student.tail), 0.0)
        return listed + rest

    def excluded(self, token_logprobs: torch.Tensor, batch: Batch) -> torch.Tensor:
        return torch.zeros_like(batch.loss_mask)


@dataclass(frozen=True)
class MixedKL:
    """Distillation by a mix of the two directions of the KL, on the same K + 1 buckets as `ForwardKL`:
    (1 − r)·KL(teacher ‖ student) + r·KL(student ‖ teacher), r = `reverse`. The forward direction covers the
    teacher's mass (mean-seeking); the reverse direction is the student's own expectation of how far it is from the
    teacher, and pulls it onto the teacher's modes. r = 0.5 is the even mix; r = the teacher's confidence on the
    training data (`teacher_confidence`) is the confidence-weighted mix of BitDistiller's CAKLD, where a confident
    teacher leans the loss to the reverse side.

    The reverse direction over the buckets is Σ_i q_i (log q_i − log p_i) + q_rest (log q_rest − log p_rest). A rest
    bucket the student leaves empty contributes zero. One the teacher left empty (p_rest = 0, every listed ID) would
    be infinite wherever the student puts mass there; it is taken at the smallest positive fp32 instead, a large
    finite pull (87 nats a unit of mass), as `ForwardKL` takes the log of an empty teacher bucket. Named "kl" as
    `ForwardKL` is, so a run's logged losses keep their keys; the held-out reading stays the forward KL.

    `reverse` = "confidence" sets the share position by position instead: r_t = the teacher's probability of the
    token that comes next at t (`label_probability`; 0 where it is not among the K IDs). Where the teacher is sure of
    the next token the loss leans to the reverse direction, where it is unsure to the forward one; a constant r_t is
    `MixedKL` at that constant, to the arithmetic."""

    temperature: float
    reverse: float | str
    name: ClassVar[str] = "kl"
    required_fields: ClassVar[tuple[str, ...]] = ()
    aggregation: ClassVar[str] = "token"

    def __post_init__(self):
        ForwardKL(self.temperature)  # the same check of the temperature
        if self.reverse == CONFIDENCE:
            return
        if (isinstance(self.reverse, bool) or not isinstance(self.reverse, (int, float))
                or not math.isfinite(self.reverse) or not 0 <= self.reverse <= 1):
            raise ValueError(f"the reverse share of a mixed KL is a number in [0, 1] or {CONFIDENCE!r}")

    def weight(self, batch: Batch) -> torch.Tensor:
        return batch.loss_mask.float()

    def loss(self, student: Sparse, batch: Batch) -> torch.Tensor:
        forward = ForwardKL(self.temperature).loss(student, batch)
        teacher, tiny = batch.teacher, torch.finfo(torch.float32).tiny
        logp = teacher.logprobs.to(student.logprobs.device, torch.float32)
        log_rest = teacher.tail.to(student.tail.device, torch.float32).clamp_min(tiny).log()
        listed = (student.logprobs.exp() * (student.logprobs - logp)).sum(-1)
        q_rest = student.tail.exp()
        # Where the student's rest is empty (its tail -inf: the IDs are the whole vocabulary) the term is 0; the tail
        # is replaced there before the product, so no -inf meets the 0 and no NaN reaches the gradient.
        rest = q_rest * (torch.where(q_rest > 0, student.tail, 0.0) - log_rest)
        r = (label_probability(teacher, batch.labels).to(forward.device, torch.float32) if self.reverse == CONFIDENCE
             else self.reverse)
        return (1.0 - r) * forward + r * (listed + rest)

    def excluded(self, token_logprobs: torch.Tensor, batch: Batch) -> torch.Tensor:
        return torch.zeros_like(batch.loss_mask)


CONFIDENCE = "confidence"  # MixedKL's share taken position by position from the teacher's confidence


def label_probability(teacher: Teacher, labels: torch.Tensor) -> torch.Tensor:
    """[B, T]: the teacher's probability of the token that comes next in the text, at every position. A label that is
    not among the teacher's K IDs gets 0: its probability is somewhere in the rest bucket and not known."""
    hit = teacher.ids == labels.unsqueeze(-1).to(teacher.ids.device)
    return torch.where(hit, teacher.logprobs.exp(), 0.0).sum(-1)


def teacher_confidence(teacher: Teacher, labels: torch.Tensor, mask: torch.Tensor) -> tuple[float, int]:
    """BitDistiller's γ for a batch, as a sum and a count: `label_probability` summed over the positions `mask` keeps.
    A label outside the K IDs counts 0, so the mean is a lower bound (by at most the rest's mass at those positions)."""
    p = label_probability(Teacher(teacher.ids, teacher.logprobs.double(), teacher.tail, teacher.temperature), labels)
    keep = mask.to(p.device)
    return float(p[keep].sum()), int(keep.sum())


@dataclass(frozen=True)
class Weighted:
    """A signal with its per-token loss multiplied by `coefficient`, and nothing else changed: its weights, and so
    its denominator, are the signal's own. This is how two objectives are mixed. Scaling a signal's weights instead
    would do nothing: each signal is normalised by its own total weight, and the factor would cancel."""

    signal: Signal
    coefficient: float

    def __post_init__(self):
        if (isinstance(self.coefficient, bool) or not isinstance(self.coefficient, (int, float))
                or not math.isfinite(self.coefficient) or self.coefficient < 0):
            raise ValueError("a signal's coefficient must be a finite nonnegative number")

    name = property(lambda self: self.signal.name)
    required_fields = property(lambda self: self.signal.required_fields)
    aggregation = property(lambda self: self.signal.aggregation)
    temperature = property(lambda self: getattr(self.signal, "temperature", None))
    reference = property(lambda self: getattr(self.signal, "reference", None))
    against = property(lambda self: getattr(self.signal, "against", None))

    def weight(self, batch: Batch) -> torch.Tensor:
        return self.signal.weight(batch)

    def loss(self, scores, batch: Batch) -> torch.Tensor:
        return self.coefficient * self.signal.loss(scores, batch)

    def excluded(self, token_logprobs: torch.Tensor, batch: Batch) -> torch.Tensor:
        return self.signal.excluded(token_logprobs, batch)


def distillation(lam: float, temperature: float, reverse: float = 0.0) -> tuple[Weighted, Weighted]:
    """(1 − λ)·CE at temperature 1 + λ·T²·KL at T, each mean over its own weighted tokens. With `reverse` > 0 the KL
    is `MixedKL`, that share of it the reverse direction; at 0 it is `ForwardKL` itself, the signal it always was."""
    if isinstance(lam, bool) or not isinstance(lam, (int, float)) or not 0 <= lam <= 1:
        raise ValueError("lambda must be a number in [0, 1]")
    kl = ForwardKL(temperature) if reverse == 0 else MixedKL(temperature, reverse)
    return (Weighted(CrossEntropy(), 1.0 - lam), Weighted(kl, lam * temperature ** 2))


@dataclass(frozen=True)
class CrossEntropy:
    """Next-token cross-entropy: SFT and CPT. `aggregation` "token" (the default) is the mean over every loss token of
    the step; "sequence" the mean over sequences of each sequence's own token mean."""

    aggregation: str = "token"
    name: ClassVar[str] = "ce"
    required_fields: ClassVar[tuple[str, ...]] = ()

    def __post_init__(self):
        if self.aggregation not in ("token", "sequence"):
            raise ValueError("cross-entropy aggregates by token or by sequence")

    def weight(self, batch: Batch) -> torch.Tensor:
        return _aggregated(self, batch)

    def loss(self, token_logprobs: torch.Tensor, batch: Batch) -> torch.Tensor:
        return -token_logprobs

    def excluded(self, token_logprobs: torch.Tensor, batch: Batch) -> torch.Tensor:
        return torch.zeros_like(batch.loss_mask)


@dataclass(frozen=True)
class PolicyGradient:
    """One signal for OPD and RL. They differ only in the advantage, which is computed outside the loop.

    The ratio r is taken against the sampler's own logprobs — the logprobs of the distribution it actually drew from,
    at its temperature. `form` says how r is bounded:

    - "masked" (the default): tokens whose ratio leaves [low, high] are masked out (token-level masked importance
      sampling), which bounds the damage from a trainer/sampler numerics mismatch. An excluded token contributes
      exactly zero, however far the sampler disagreed. The loss is −A·r.
    - "ppo": the clipped surrogate −min(r·A, clip(r, low, high)·A), with low ≤ 1 ≤ high (for example 0.8 and 1.28,
      an asymmetric "clip-higher" range). A token has no gradient only past the bound its advantage favours: A > 0 and
      r > high, or A < 0 and r < low; on the other side the unclipped term is the smaller and trains. The log-ratio
      is clamped to ±20 before exp(), as in the usual implementations, so an overflowing finite ratio is clipped,
      not masked. The aggregation (token, sequence, constant) is the same in both forms.
    """

    name: ClassVar[str] = "pg"
    required_fields: ClassVar[tuple[str, ...]] = ("advantages", "sampler_logprobs")
    low: float = 0.5
    high: float = 2.0
    aggregation: str = "token"
    form: str = "masked"

    FORMS: ClassVar[tuple[str, ...]] = ("masked", "ppo")
    LOG_RATIO_CLAMP: ClassVar[float] = 20.0

    def __post_init__(self):
        if self.aggregation not in AGGREGATIONS:
            raise ValueError(f"aggregation must be one of {AGGREGATIONS}")
        if self.form not in self.FORMS:
            raise ValueError(f"form must be one of {self.FORMS}, got {self.form!r}")
        bounds = (self.low, self.high)
        if (any(isinstance(b, bool) or not isinstance(b, (int, float)) or not math.isfinite(b) for b in bounds)
                or not 0 < self.low <= self.high):
            raise ValueError("the ratio band must satisfy 0 < low <= high, both finite: an inverted band keeps no "
                             "token and trains nothing")
        if self.form == "ppo" and not (self.low <= 1.0 <= self.high and self.low < self.high):
            # At r = 1 (the first step on fresh samples) a range that leaves out 1 clips every token on one side.
            raise ValueError("the ppo ratio band must hold 1 (low <= 1 <= high, low < high): the policy starts at "
                             "ratio 1, and a band without it clips from the first step")

    def weight(self, batch: Batch) -> torch.Tensor:
        # A log-probability is never positive. A record in another convention — the NLL, sign flipped, or plain
        # probabilities — is finite, so it passes check_finite, and then leaves the band at every token: the step
        # would report its full weight and train nothing. Refused here, before the forward pass.
        record = batch.fields["sampler_logprobs"]
        if isinstance(record, torch.Tensor) and bool((record > 0).any()):
            raise ValueError(f"sampler_logprobs must be log-probabilities (<= 0), got values up to "
                             f"{float(record.max()):.4g}: a negative log-likelihood or a probability is another "
                             "convention, and every token would leave the ratio band")
        return _aggregated(self, batch)

    def _keep(self, log_ratio: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():  # the mask is a detached decision; an overflowed ratio may decide it but never trains
            ratio = torch.exp(log_ratio)
            return (ratio >= self.low) & (ratio <= self.high)

    def _clipped(self, log_ratio: torch.Tensor, advantages: torch.Tensor) -> torch.Tensor:
        """Where the ppo surrogate takes the clipped term and so gives no gradient (detached)."""
        with torch.no_grad():
            ratio = torch.exp(log_ratio.clamp(-self.LOG_RATIO_CLAMP, self.LOG_RATIO_CLAMP))
            return ((advantages > 0) & (ratio > self.high)) | ((advantages < 0) & (ratio < self.low))

    def excluded(self, token_logprobs: torch.Tensor, batch: Batch) -> torch.Tensor:
        log_ratio = token_logprobs.detach() - batch.fields["sampler_logprobs"]
        if self.form == "ppo":
            return self._clipped(log_ratio, batch.fields["advantages"])
        return ~self._keep(log_ratio)

    def loss(self, token_logprobs: torch.Tensor, batch: Batch) -> torch.Tensor:
        log_ratio = token_logprobs - batch.fields["sampler_logprobs"]
        if self.form == "ppo":
            return self._ppo_loss(log_ratio, batch.fields["advantages"])
        keep = self._keep(log_ratio)
        # A finite but excluded log-ratio never enters exp() on the gradient path: exp(100) is inf, and inf × 0 is
        # NaN. Fields are finite (check_finite), so a non-finite log-ratio comes from the model; it
        # becomes NaN here, so that −inf — whose exp would be a harmless 0 — fails as loudly as +inf and NaN do,
        # through the loop's quarantine.
        finite = torch.isfinite(log_ratio)
        exponent = torch.where(keep, log_ratio, torch.where(finite, torch.zeros_like(log_ratio),
                                                            torch.full_like(log_ratio, float("nan"))))
        return -batch.fields["advantages"] * torch.exp(exponent) * keep

    def _ppo_loss(self, log_ratio: torch.Tensor, advantages: torch.Tensor) -> torch.Tensor:
        # A non-finite log-ratio comes from the model (fields are checked finite): NaN, so the loop's quarantine sees
        # it; a clamp alone would turn +inf into a quietly clipped token.
        finite = torch.isfinite(log_ratio)
        bounded = torch.where(finite, log_ratio.clamp(-self.LOG_RATIO_CLAMP, self.LOG_RATIO_CLAMP),
                              torch.full_like(log_ratio, float("nan")))
        ratio = torch.exp(bounded)
        return -torch.minimum(ratio * advantages, ratio.clamp(self.low, self.high) * advantages)


class Reference(NamedTuple):
    """What a signal that declares `reference` is given in place of the label's log-probabilities: from one
    micro-batch, the policy's log-probability of each label (with its gradient), the reference policy's (the base
    with every adapter off, without gradient), and where a signal asks for it the exact KL(policy ‖ reference) over
    the whole vocabulary at every loss position (with its gradient; zero at the other positions)."""

    policy: torch.Tensor  # [B, T]
    reference: torch.Tensor  # [B, T], detached
    exact: torch.Tensor | None  # [B, T], or None when no signal of the step asked for the exact form


REFERENCE_FORMS = ("exact", "k3")
REFERENCE_POLICIES = ("base", "start")


@dataclass(frozen=True)
class ReferenceKL:
    """A KL penalty to the reference policy at every loss token. `against` says which: "base" (the default), the base
    model with the adapter off; or "start", the adapter as it was when the run began (the caller takes its
    `adapters.snapshot` and the loop is given it), so a run that starts from a trained adapter is held near that
    adapter rather than pulled back to the base. From a fresh adapter (lora_B = 0) the two are the same policy.

    `form` "exact" is KL(policy ‖ reference) at each position, summed over the whole vocabulary from both models'
    full distributions: Σ_v π(v) (log π(v) − log π_ref(v)). "k3" is Schulman's estimate of the same divergence from
    the sampled token alone: with r = log π_ref(label) − log π(label), exp(r) − r − 1, unbiased under on-policy
    samples and never negative. `clip` bounds r to [−clip, clip] before exp (k3 only), as some trainers do; None
    leaves it unbounded.

    Off by default: a step without this signal is the step it always was, to the bit, and the loop scores no
    reference for it. Mixed with a policy gradient through `Weighted`, its coefficient is the KL's beta; each is
    normalised by its own weight, so the beta is per token of the mean, not of the sum."""

    form: str = "exact"
    clip: float | None = None
    aggregation: str = "token"
    against: str = "base"
    name: ClassVar[str] = "kl_ref"
    required_fields: ClassVar[tuple[str, ...]] = ()

    def __post_init__(self):
        if self.form not in REFERENCE_FORMS:
            raise ValueError(f"a reference KL's form is one of {REFERENCE_FORMS}, got {self.form!r}")
        if self.against not in REFERENCE_POLICIES:
            raise ValueError(f"a reference KL is against one of {REFERENCE_POLICIES}, got {self.against!r}")
        if self.aggregation not in AGGREGATIONS:
            raise ValueError(f"aggregation must be one of {AGGREGATIONS}")
        if self.clip is not None:
            if self.form != "k3":
                raise ValueError("clip bounds k3's log-ratio; the exact form has no ratio to bound")
            if (isinstance(self.clip, bool) or not isinstance(self.clip, (int, float)) or not math.isfinite(self.clip)
                    or self.clip <= 0):
                raise ValueError("a k3 clip must be a finite positive number")

    @property
    def reference(self) -> str:
        """The loop scores the batch under the reference too, and the full distribution only for "exact"."""
        return self.form

    def weight(self, batch: Batch) -> torch.Tensor:
        return _aggregated(self, batch)

    def loss(self, scores: Reference, batch: Batch) -> torch.Tensor:
        if not isinstance(scores, Reference):
            raise TypeError("ReferenceKL takes the loop's Reference scores: the loop passes them to a signal that "
                            "declares `reference`")
        if self.form == "exact":
            if scores.exact is None:
                raise ValueError("the exact reference KL was asked for and the loop did not compute it")
            return scores.exact
        log_ratio = scores.reference.detach() - scores.policy
        if self.clip is not None:
            log_ratio = log_ratio.clamp(-self.clip, self.clip)
        return torch.exp(log_ratio) - log_ratio - 1.0

    def excluded(self, token_logprobs: torch.Tensor, batch: Batch) -> torch.Tensor:
        return torch.zeros_like(batch.loss_mask)
