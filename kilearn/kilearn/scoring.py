"""The loop's scorers: log p(label) from the model's own forward, the reference policy's and the chunked head's, with a
packed row's masks and positions. Internal: kilearn.loop exports scores, token_logprobs and check_head_chunk."""

from __future__ import annotations

import math
from contextlib import contextmanager
from typing import Sequence

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as _checkpoint

from kilearn import onboard, params as kp, signals as ks
from kilearn.signals import Batch

__all__: list[str] = []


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


def _forward_inputs(model: nn.Module, batch: Batch) -> dict:
    """What every forward of the batch is given beside its input IDs: the packed row's masks and positions where it
    has them. The labels are checked here, before any forward."""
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
    return kwargs


def _logits(model: nn.Module, batch: Batch) -> torch.Tensor:
    """The shared forward: [B, T, vocabulary] logits, with the packed row's masks and positions where it has them."""
    kwargs = _forward_inputs(model, batch)
    logits = model(input_ids=batch.input_ids, **kwargs).logits
    if logits.ndim != 3 or logits.shape[:2] != batch.labels.shape:
        raise ValueError("logits must match the labels shape [B, T] with a vocabulary axis")
    if ((batch.labels < 0) | (batch.labels >= logits.shape[-1])).any():
        raise ValueError("labels must contain token IDs in the vocabulary, including masked positions")
    return logits


def _selected(logprobs: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """log p(label) [...] from a log-softmax [..., V]: the same selection as gather, without its nondeterministic MPS
    scatter backward. Negative IDs cannot be ignored."""
    return -F.nll_loss(logprobs.reshape(-1, logprobs.shape[-1]), labels.reshape(-1),
                       reduction="none").reshape(labels.shape)


@contextmanager
def _scoring(model: nn.Module, batch: Batch, params: kp.Whole, precision: str):
    """What every forward of a batch runs under: `params` routed by the batch, and the contract's compute with the
    architecture's fp32 islands and lowered modules."""
    with params.bind(model, batch), kp.compute(precision, model, onboard.fp32_modules(model, precision),
                                                onboard.lowered(model, precision)):
        yield


def _check_packed(model: nn.Module, batch: Batch, precision: str) -> None:
    """A public scorer, called outside a run: a packed batch needs the architecture's own support record to certify
    segment isolation (G7). A step inside a run takes its run's admission instead (step_loss's `packing`), which may
    come from another records directory (start's `admit`)."""
    if "segment_ids" in batch.fields and not onboard.certifies_packing(onboard.require(model, precision)):
        raise ValueError("this architecture's support record does not certify segment isolation (G7)")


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
    selected = _selected(logprobs, batch.labels)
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
    _check_packed(model, batch, precision)
    with _scoring(model, batch, params, precision):
        return _token_logprobs(model, batch, teacher_at=tuple(teacher_at))


def token_logprobs(model: nn.Module, batch: Batch, *, params: kp.Whole = kp.Full(),
                   precision: str = "fp32", temperature: float = 1.0) -> torch.Tensor:
    """log p(label), [B, T], with the same routing, precision and packing checks for every public scorer.

    `temperature` is the sampler's: 1 scores the policy itself; a rollout passes the value it sampled at. A packed
    batch requires the architecture's support record (G7). Any contract but fp32 requires its declaration: fp32 is
    the reference and lowers nothing, while a contract that lowers matmuls needs the architecture's fp32 islands,
    and an undeclared architecture is refused rather than run with none (onboard.fp32_modules).
    """
    _check_packed(model, batch, precision)
    with _scoring(model, batch, params, precision):
        return _token_logprobs(model, batch, temperature=temperature)


def _reference_scores(model: nn.Module, batch: Batch, *, params: kp.Whole, precision: str, full: bool,
                      start: dict | None = None):
    """The reference policy on one micro-batch, without gradient: the base model with every adapter off, or with
    `start` (an `adapters.snapshot`) the adapter as the run began, under the policy's own routing, precision and
    packing. The log-probability of each label [B, T], and with `full` the reference's whole log-softmax at the loss
    positions [N, V] (N = loss positions), float32."""
    from kilearn import adapters  # adapters imports params and model, never the loop; kept local all the same

    reference = adapters.disabled(model) if start is None else adapters.at(model, start)
    with torch.no_grad(), reference, _scoring(model, batch, params, precision):
        logprobs = torch.log_softmax(_logits(model, batch).float(), dim=-1)
        return _selected(logprobs, batch.labels), (logprobs[batch.loss_mask] if full else None)


def _scores_with_reference(model: nn.Module, batch: Batch, *, teacher_at: Sequence[float], params: kp.Whole,
                           precision: str, reference: torch.Tensor, reference_full: torch.Tensor | None):
    """The policy's scores of one micro-batch, as `scores` gives them, and the `Reference` a reference-KL signal
    trains on, from the same forward. The exact KL(policy ‖ reference) is summed over the whole vocabulary at the
    loss positions only, where its weight is; every other position is zero."""
    for t in teacher_at:
        ks.check_teacher(batch, t)
    with _scoring(model, batch, params, precision):
        logits = _logits(model, batch)
        logprobs = torch.log_softmax(logits.float(), dim=-1)
        selected = _selected(logprobs, batch.labels)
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


# --- the chunked head: scores at the positions a step trains, a few rows at a time -------------------------------
#
# The scorers above make the logits of every position of every row, [B, T, V], and keep their float32 log-softmax
# until the backward pass: at a vocabulary of 250,000 that is a gigabyte per thousand positions, twice, most of it at
# positions no signal weighs (a prompt, padding). With `head_chunk` a step runs the network that feeds the output layer
# (onboard.HEADS) on the whole batch, picks the hidden states of the positions some signal weighs, and applies the
# model's own output layer to them `head_chunk` rows at a time. Each chunk's logits and log-softmax are made again in
# the backward pass (activation checkpointing), so a step holds one chunk's, [head_chunk, V], not the batch's. A
# position no signal weighs is not scored: it holds 0, and its per-token loss is 0 whatever a signal makes of that.
# The split is certified per architecture and contract by the gate (G9): the step's loss and every gradient as the
# model's own forward gives them.
#
# On a mesh (kilearn/mesh.py) the model is the root of torch's fully_shard, and its own forward hooks gather the
# parameters no block holds (embedding, final norm, output layer). The backbone called apart from that forward would
# read this rank's shard of them, so the mesh gives the root the backbone as a forward method under this name, run
# inside the root's hooks; the chunked head reaches the backbone through it where the model has it.
HIDDEN = "kilearn_hidden"


def check_head_chunk(head_chunk) -> None:
    """None scores the whole vocabulary at every position (the model's own forward); a positive integer is the rows
    of the chunked head."""
    if head_chunk is not None and (isinstance(head_chunk, bool) or not isinstance(head_chunk, int) or head_chunk < 1):
        raise ValueError(f"head_chunk is None (every position scored by the model's own forward) or a positive number "
                         f"of rows, got {head_chunk!r}")


def _split(model: nn.Module, *, exact_reference: bool):
    """The network that feeds the output layer, the output layer, and the final logit cap, as the architecture
    declares them (onboard.head_split). Refused where the chunked head would not score what the model does."""
    from kilearn import adapters  # adapters imports params and model, never the loop; kept local all the same

    backbone, head, softcap = onboard.head_split(model)
    if isinstance(head, adapters.BankLinear):
        raise ValueError("the output layer carries an adapter bank, which routes by [B, T] position; the chunked head "
                         "gives it loss positions only: train without head_chunk")
    if exact_reference and isinstance(head, adapters.LoRALinear):
        raise ValueError("the exact reference KL with head_chunk scores the reference's output layer chunk by chunk "
                         "inside the policy's backward, and this output layer carries an adapter the reference sets "
                         "otherwise: use the k3 form, or train without head_chunk")
    return backbone, head, softcap


def _capped(logits: torch.Tensor, softcap: float | None) -> torch.Tensor:
    """The final logit cap as the model's own forward applies it, in the output layer's dtype: tanh(x / cap) · cap."""
    if softcap is None:
        return logits
    return torch.tanh(logits / softcap) * softcap


def _hidden(model: nn.Module, backbone: nn.Module, batch: Batch) -> torch.Tensor:
    """The last hidden states [B, T, H], from the same inputs the model's own forward is given: through the root's
    forward method (HIDDEN) on a mesh, from the backbone itself otherwise."""
    kwargs = _forward_inputs(model, batch)
    through_root = getattr(model, HIDDEN, None)
    if through_root is not None:
        hidden = through_root(input_ids=batch.input_ids, **kwargs)
    else:
        hidden = backbone(input_ids=batch.input_ids, **kwargs).last_hidden_state
    if hidden.ndim != 3 or hidden.shape[:2] != batch.labels.shape:
        raise ValueError("the hidden states must match the labels shape [B, T] with a feature axis")
    return hidden


def _vocabulary(head: nn.Module, hidden: torch.Tensor, device: torch.device) -> int:
    """The output layer's width, read from the layer itself on no rows."""
    with torch.no_grad():
        return head(hidden.new_zeros((0, hidden.shape[-1])).to(device)).shape[-1]


def _head_device(head: nn.Module, fallback: torch.device) -> torch.device:
    """Where the output layer is: a model split over devices may keep it apart from its last layer."""
    weight = next(head.parameters(), None)
    return fallback if weight is None else weight.device


def _head_scores(head: nn.Module, softcap: float | None, rows: torch.Tensor, labels: torch.Tensor,
                 reference_rows: torch.Tensor | None, teacher: tuple, teacher_at: tuple):
    """One chunk of scored positions: the model's own output layer on their hidden states [n, H], and from its logits
    what the scorers give at those positions — log p(label) [n], the exact KL to the reference [n] when its hidden
    states are given, and the student's (log-probabilities [n, K], tail [n]) of the teacher's IDs at each temperature
    of `teacher_at`. The same operations, in the same order, as the scorers above."""
    logits = _capped(head(rows), softcap)
    logprobs = torch.log_softmax(logits.float(), dim=-1)
    selected = _selected(logprobs, labels)
    exact = None
    if reference_rows is not None:
        with torch.no_grad():
            reference = torch.log_softmax(_capped(head(reference_rows), softcap).float(), dim=-1)
        # Detached as in _scores_with_reference: exactly zero gradient where the policy is the reference.
        exact = (logprobs.exp() * (logprobs - reference).detach()).sum(-1)
    sparse = []
    for t in teacher_at:
        ids, teacher_logprobs, tail, temperature = teacher
        part = ks.student_at(logits, ks.Teacher(ids, teacher_logprobs, tail, temperature), t,
                             logprobs if t == 1.0 else None)
        sparse.append((part.logprobs, part.tail))
    return selected, exact, sparse


def _chunks(total: int, head_chunk: int) -> list[slice]:
    """The chunks of `total` scored positions; one empty chunk when there are none, so that a micro-batch no signal
    weighs still runs the output layer and gives every parameter it reaches a gradient (zero), as the model's own
    forward does."""
    return [slice(start, start + head_chunk) for start in range(0, max(total, 1), head_chunk)]


def _placed(scored: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    """`values` of the scored positions, in their row-major order, at those positions of a zero tensor [B, T, ...]."""
    shape = (*scored.shape, *values.shape[1:])
    where = scored.reshape(*scored.shape, *(1,) * (values.dim() - 1)).expand(shape)
    return values.new_zeros(shape).masked_scatter(where, values)


def _reference_chunked(model: nn.Module, batch: Batch, scored: torch.Tensor, *, params: kp.Whole, precision: str,
                       full: bool, start: dict | None, head_chunk: int):
    """`_reference_scores` with the chunked head: the reference's log-probability of each scored label [B, T] (0
    elsewhere), and with `full` its hidden states at the scored positions [N, H] — what the exact KL recomputes the
    reference's distribution from, chunk by chunk, instead of the reference's [N, V] log-softmax held to the
    backward pass."""
    from kilearn import adapters

    reference = adapters.disabled(model) if start is None else adapters.at(model, start)
    with torch.no_grad(), reference, _scoring(model, batch, params, precision):
        backbone, head, softcap = _split(model, exact_reference=full)
        hidden = _hidden(model, backbone, batch)
        device = _head_device(head, hidden.device)
        rows = hidden[scored.to(hidden.device)].to(device)
        labels = batch.labels[scored.to(batch.labels.device)].to(device)
        selected = torch.cat([_head_scores(head, softcap, rows[part], labels[part], None, (), ())[0]
                              for part in _chunks(rows.shape[0], head_chunk)])
        home = batch.labels.device
        return _placed(scored.to(home), selected.to(home)), (rows if full else None)


def _chunked_scores(model: nn.Module, batch: Batch, scored: torch.Tensor, *, teacher_at: Sequence[float],
                    params: kp.Whole, precision: str, head_chunk: int, reference_rows: torch.Tensor | None = None):
    """The policy's scores of one micro-batch with the chunked head, at the `scored` positions [B, T] and 0 elsewhere:
    log p(label) [B, T], the student's `Sparse` at each temperature of `teacher_at`, and with `reference_rows` (from
    `_reference_chunked`) the exact KL to the reference [B, T]. The checks of `scores`, on the whole batch: a
    teacher's IDs and every label are in the vocabulary at every position, masked ones included."""
    for t in teacher_at:
        ks.check_teacher(batch, t)
    with _scoring(model, batch, params, precision):
        backbone, head, softcap = _split(model, exact_reference=reference_rows is not None)
        hidden = _hidden(model, backbone, batch)
        device = _head_device(head, hidden.device)
        vocabulary = _vocabulary(head, hidden, device)
        if bool(((batch.labels < 0) | (batch.labels >= vocabulary)).any()):
            raise ValueError("labels must contain token IDs in the vocabulary, including masked positions")
        teacher = ()
        if teacher_at:
            whole = batch.teacher
            if bool((whole.ids >= vocabulary).any()):
                raise ValueError(f"teacher ids must be token IDs in the student's vocabulary of {vocabulary}")
            if whole.ids.shape[-1] == vocabulary and bool((whole.tail > 0).any()):
                raise ValueError("the teacher lists every id of the vocabulary and still has a tail")
            at = scored.to(whole.ids.device)
            teacher = (whole.ids[at].to(device), whole.logprobs[at].to(device), whole.tail[at].to(device),
                       whole.temperature)
        rows = hidden[scored.to(hidden.device)].to(device)
        labels = batch.labels[scored.to(batch.labels.device)].to(device)
        pieces = []
        for part in _chunks(rows.shape[0], head_chunk):
            chunk_teacher = tuple(x[part] for x in teacher[:3]) + teacher[3:] if teacher else ()
            pieces.append(_checkpoint(
                _head_scores, head, softcap, rows[part], labels[part],
                None if reference_rows is None else reference_rows[part], chunk_teacher, tuple(teacher_at),
                use_reentrant=False))
        # Back on the batch's device, where the step's weights are: an output layer on another device than its
        # network (a model split over two) scores there, and the loss is assembled here.
        home = batch.labels.device
        place = scored.to(home)
        joined = lambda values: torch.cat(values).to(home)
        selected = _placed(place, joined([p[0] for p in pieces]))
        exact = None if reference_rows is None else _placed(place, joined([p[1] for p in pieces]))
        sparse = {t: ks.Sparse(_placed(place, joined([p[2][i][0] for p in pieces])),
                               _placed(place, joined([p[2][i][1] for p in pieces])))
                  for i, t in enumerate(teacher_at)}
        return selected, sparse, exact
