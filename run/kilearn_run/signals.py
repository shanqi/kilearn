"""kilearn-run's signals, beside kilearn's (`kilearn.signals`): PairPreference and SoftTargets (run/README.md, "The runner").

`PairPreference` trains on pairs of replies to one prompt: a chosen one (the consensus pick of several samples, say)
and a rejected one (the sample least like the others). A student trained by cross-entropy on picks alone did not keep
the pick's gain, so this says which of two of its own drafts is the better one.

For a pair, with S the sum of the reply's token log-probabilities under the model:

    loss = -log sigmoid(beta * (S_chosen - S_rejected))  +  ce * (mean token NLL of the chosen reply)

The first term is the Bradley-Terry / DPO ranking loss without a reference model: a run warm-starts from the student
(`params.init`), and the cross-entropy term keeps it a model of the picks. A pair is two rows of one forward pass,
chosen then rejected (`kilearn_run.data.stream.PairStream`); the batch field `pair_role` is +1 at one position of a
chosen row and -1 at one of a rejected row. kilearn wants a per-token loss and normalises by weight, so a pair's whole
loss sits on the chosen row's marked position with weight 1: the step's loss is the mean over its pairs, however the
pairs are split over forward passes and replicas.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import torch
import torch.nn.functional as F
from kilearn import spec
from kilearn.signals import Batch

from kilearn_run.data.stream import PAIR_ROLE, SOFT_WEIGHT

__all__ = ["PairPreference", "SoftTargets"]


def pair_sums(token_logprobs: torch.Tensor, batch: Batch) -> tuple[torch.Tensor, torch.Tensor]:
    """Per row: the sum of the reply's token log-probabilities, and how many tokens it has. Checks the pair layout."""
    role = batch.fields[PAIR_ROLE].sum(1)
    if role.numel() % 2 or not bool((role[0::2] == 1).all()) or not bool((role[1::2] == -1).all()):
        raise ValueError("a pair batch holds rows two by two, chosen (+1) then rejected (-1); this one does not")
    mask = batch.loss_mask.to(token_logprobs.dtype)
    return (token_logprobs * mask).sum(1), mask.sum(1).clamp(min=1)


@dataclass(frozen=True)
class PairPreference:
    """Chosen over rejected (a ranking loss on the two replies' log-probabilities) plus cross-entropy on the chosen."""

    beta: float = 0.1
    ce: float = 1.0
    name: ClassVar[str] = "pair"
    required_fields: ClassVar[tuple[str, ...]] = (PAIR_ROLE,)
    aggregation: ClassVar[str] = "token"

    def weight(self, batch: Batch) -> torch.Tensor:
        return (batch.fields[PAIR_ROLE] > 0).float()

    def loss(self, token_logprobs: torch.Tensor, batch: Batch) -> torch.Tensor:
        total, count = pair_sums(token_logprobs, batch)
        margin = total[0::2] - total[1::2]
        per_pair = -F.logsigmoid(self.beta * margin) + self.ce * (-total[0::2] / count[0::2])
        per_row = torch.stack([per_pair, torch.zeros_like(per_pair)], dim=1).reshape(-1)
        return (batch.fields[PAIR_ROLE] > 0).to(token_logprobs.dtype) * per_row[:, None]

    def excluded(self, token_logprobs: torch.Tensor, batch: Batch) -> torch.Tensor:
        return torch.zeros_like(batch.loss_mask)


@dataclass(frozen=True)
class SoftTargets:
    """Cross-entropy to a teacher's probabilities.

    A soft set gives each target token the teacher's candidates and their probabilities (`kilearn_run.data.soft`),
    and its stream writes a batch row for each rank of candidate: that candidate as the row's label and its
    probability as `soft_weight`. The loss of a row's position is the model's negative log-probability of its label,
    weighted by that probability, so over an example's rows a position's loss is

        - sum over candidates j of  p_teacher(j) * log p_model(j)

    and kilearn's token aggregation divides the step's total by the sum of the weights, which is the number of target
    positions: the step's loss is the mean soft cross-entropy a target token. With one candidate a position this is
    plain cross-entropy."""

    name: ClassVar[str] = "soft"
    required_fields: ClassVar[tuple[str, ...]] = (SOFT_WEIGHT,)
    aggregation: ClassVar[str] = "token"

    def weight(self, batch: Batch) -> torch.Tensor:
        return batch.fields[SOFT_WEIGHT].float()

    def loss(self, token_logprobs: torch.Tensor, batch: Batch) -> torch.Tensor:
        return -token_logprobs

    def excluded(self, token_logprobs: torch.Tensor, batch: Batch) -> torch.Tensor:
        return torch.zeros_like(batch.loss_mask, dtype=torch.bool)


# What each signal trains on, in kilearn's signal registry (kilearn.spec): the runner's check of a recipe's signals against
# its set is kilearn's `spec.check_stream`, and `spec.registered()` names who registered them. Registering the same
# class again under the same `by` does nothing.
BY = "kilearn-run.signals/2026-12-05"
spec.register_stream("pairs", made_by="chosen and rejected replies to one prompt, read two rows at a time "
                     "(kilearn_run.data.pairs, kilearn_run.data.stream.PairStream)", by=BY)
spec.register_stream("soft", made_by="rows whose labels carry a teacher's probabilities (data.soft, "
                     "data.stream.SoftStream)", by=BY)
spec.register_signal(PairPreference, streams=("pairs",), by=BY)
spec.register_signal(SoftTargets, streams=("soft",), by=BY)
