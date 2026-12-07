"""A reference sampler for CPU and tests. A rollout engine for real runs would sit behind the same interface; none is built here.

It returns the sampled tokens together with the sampler's own logprobs, which the policy-gradient signal needs for its
importance ratio: the logprobs of the sampled tokens under the distribution the sampler actually drew from, at its
temperature. They are computed by a teacher-forced pass after sampling, so they come from the same code
path as the trainer's — at temperature 1 on CPU the ratio is exactly 1, and at any other temperature it is the exact
importance weight of the policy against the tempered sampler. On a real engine it is not exact, and that gap is what
the masked ratio and the mismatch monitor exist for. OPD's advantage reads the student's logprobs at temperature 1,
so `student_logprobs(batch)` hands over the sampler's record only when it sampled at 1.

What this sampler does not do, by design: no KV cache (every step re-reads the prefix), no padding (prompts are one
rectangular tensor, so they are equal in length), no routing of an adapter bank (export the slot and attach it).
"""

from __future__ import annotations

import math

import torch
from torch import nn

from kilearn import adapters as ka
from kilearn import loop, onboard, params as kp
from kilearn.signals import Batch

__all__ = ["logprobs_of", "sample", "student_logprobs", "with_fields"]


@torch.no_grad()
def sample(model: nn.Module, prompts: torch.Tensor, max_new_tokens: int, *, seed: int,
           temperature: float = 1.0, precision: str = "fp32", eos_token_id: int | None = None) -> Batch:
    """Sample `max_new_tokens` continuations of each prompt. prompts [B, P] → Batch over the full sequences, with the
    loss mask on response positions only and, in its fields, `sampler_logprobs`: those of the distribution sampled
    from, at `temperature`, and `sampler_temperature` [B]. With `eos_token_id`, positions after a row's first EOS
    carry no loss (the EOS itself does). Generation and scoring share the explicit precision contract, independent
    of caller autocast. The draw uses a generator on the prompts' device, so the same seed gives one device's stream."""
    if (isinstance(temperature, bool) or not isinstance(temperature, (int, float))
            or not math.isfinite(temperature) or temperature <= 0):
        raise ValueError("sampling temperature must be a finite positive number")
    if ka.bank_modules(model):
        raise ValueError("the reference sampler does not route an adapter bank: export the slot and attach it, or "
                         "sample the bare base")
    was_training = model.training
    model.eval()
    try:
        g = torch.Generator(device=prompts.device).manual_seed(seed)
        seqs = prompts.clone()
        with kp.compute(precision, model, onboard.fp32_modules(model, precision),
                        onboard.lowered(model, precision)):
            for _ in range(max_new_tokens):
                logits = model(input_ids=seqs).logits[:, -1].float() / temperature
                nxt = torch.multinomial(torch.softmax(logits, dim=-1), 1, generator=g)
                seqs = torch.cat([seqs, nxt], dim=1)

        input_ids, labels = seqs[:, :-1], seqs[:, 1:]
        loss_mask = torch.zeros_like(labels, dtype=torch.bool)
        loss_mask[:, prompts.shape[1] - 1:] = True  # predictions of the generated tokens
        if eos_token_id is not None:
            ended = seqs[:, prompts.shape[1]:] == eos_token_id
            after = (ended.cumsum(1) - ended.long()) > 0  # strictly after a row's first EOS
            loss_mask[:, prompts.shape[1] - 1:] &= ~after
        batch = Batch(input_ids, labels, loss_mask)
        return Batch(input_ids, labels, loss_mask,
                     {"sampler_logprobs": logprobs_of(model, batch, precision=precision, temperature=temperature),
                      "sampler_temperature": torch.full((len(seqs),), float(temperature), device=seqs.device)})
    finally:
        model.train(was_training)


@torch.no_grad()
def logprobs_of(model: nn.Module, batch: Batch, *, params: kp.Whole = kp.Full(),
                precision: str = "fp32", temperature: float = 1.0) -> torch.Tensor:
    """Teacher-forced logprobs with the trainer's packing, routing and precision contract.

    Pass the bank as `params` when scoring an adapter bank. Packed batches require a passing G7 support record.
    `temperature` is the sampler's: 1 scores the policy itself; the value a rollout sampled at reproduces the
    distribution it drew from.
    """
    was_training = model.training
    model.eval()
    try:
        return loop.token_logprobs(model, batch, params=params, precision=precision, temperature=temperature)
    finally:
        model.train(was_training)


def student_logprobs(batch: Batch) -> torch.Tensor:
    """The sampler's own logprobs, read as the student's for OPD's advantage.

    They are the student's only at temperature 1, so a batch that records another temperature is refused; score it
    with `logprobs_of(student, batch)` instead. A batch that records no temperature is not from `sample` and is
    refused too — a tempered record read as the policy would be silently wrong by exactly the tempering.
    """
    temperature = batch.fields.get("sampler_temperature")
    if temperature is None:
        raise KeyError("the batch records no sampler_temperature; score the student with logprobs_of(student, batch)")
    if not bool((temperature == 1.0).all()):
        raise ValueError("OPD needs the student's logprobs at temperature 1, and this batch was sampled at "
                         f"{sorted(set(temperature.tolist()))}: score it with logprobs_of(student, batch)")
    return batch.fields["sampler_logprobs"]


def with_fields(batch: Batch, **fields: torch.Tensor) -> Batch:
    return Batch(batch.input_ids, batch.labels, batch.loss_mask, {**batch.fields, **fields})
