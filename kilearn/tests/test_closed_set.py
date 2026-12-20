"""T0: the closed-set cross-entropy (signals.ClosedSet). Values come from torch's own label-smoothed cross-entropy on
the candidates' logits and from the definitions in float64; the loop runs on a table of logits, so a gradient is a
gradient with respect to logits. Each claim has a negative control."""

import math

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from kilearn import loop
from kilearn import signals as ks
from kilearn import spec

pytestmark = pytest.mark.t0

VOCAB = 12
LOGITS = torch.tensor([[0.3, -1.2, 2.0, 0.1, -0.4, 1.1, 0.0, -2.0, 0.7, 0.2, -0.9, 1.5],
                       [1.0, 0.5, -0.3, 2.2, -1.1, 0.4, 0.9, -0.2, 0.0, -1.5, 0.6, 0.8],
                       [-0.5, 0.2, 0.3, -0.1, 1.7, -0.6, 0.4, 1.2, -1.0, 0.1, 0.5, -0.3]], dtype=torch.float64)
CANDIDATES = [[2, 5, 7, 11], [3, 0, 6, 8], [4, 7, 1, 9]]
LABELS = [5, 3, 9]  # slots 1, 0, 3


class Table(nn.Module):
    """A model whose logits at a position are a row of a table, chosen by the input token."""

    def __init__(self, logits: torch.Tensor):
        super().__init__()
        self.table = nn.Parameter(logits.clone().float())

    def forward(self, input_ids):
        return type("Out", (), {"logits": self.table[input_ids]})


def _batch(candidates=CANDIDATES, labels=LABELS, avoid=None, mask=None):
    rows, k = len(candidates), len(candidates[0])
    ids = torch.tensor(candidates)[:, None, :]
    teacher = ks.Teacher(ids, torch.full((rows, 1, k), -math.log(k)), torch.zeros(rows, 1), 1.0)
    fields = {} if avoid is None else {ks.AVOID: torch.tensor(avoid)[:, None]}
    loss_mask = torch.ones(rows, 1, dtype=torch.bool) if mask is None else torch.tensor(mask)[:, None]
    return ks.Batch(torch.arange(rows)[:, None], torch.tensor(labels)[:, None], loss_mask, fields, teacher)


def _reference(logits, smoothing=0.0, avoid=0.0, slots=None, anchor=0.0, mask=None):
    """The written formula in float64 with torch's own functions: label-smoothed cross-entropy on the candidates'
    logits, plus `avoid` * -log(1 - p(avoided)) on the rows that name one, plus `anchor` * the full-vocabulary
    cross-entropy of the label; each a mean over the loss positions."""
    keep = torch.ones(len(LABELS), dtype=torch.bool) if mask is None else torch.tensor(mask)
    cand = torch.tensor(CANDIDATES)
    sub = logits.gather(-1, cand)
    target = torch.tensor([row.index(y) for row, y in zip(CANDIDATES, LABELS)])
    ce = F.cross_entropy(sub, target, label_smoothing=smoothing, reduction="none")
    if avoid:
        p = sub.softmax(-1).gather(-1, torch.tensor(slots).clamp_min(0)[:, None]).squeeze(-1)
        ce = ce + avoid * torch.where(torch.tensor(slots) >= 0, -torch.log1p(-p), 0.0)
    if anchor:
        ce = ce + anchor * F.cross_entropy(logits, torch.tensor(LABELS), reduction="none")
    return ce[keep].mean()


def _grad(logits, **kw):
    leaf = logits.clone().requires_grad_(True)
    _reference(leaf, **kw).backward()
    return leaf.grad.float()


def test_the_loss_is_torch_label_smoothed_cross_entropy_on_the_candidates_and_so_is_its_gradient():
    for smoothing in (0.0, 0.04, 0.3):
        model = Table(LOGITS)
        out = loop.step_loss(model, [_batch()], [ks.ClosedSet(smoothing=smoothing)])
        assert out["loss"]["closed_set"] == pytest.approx(float(_reference(LOGITS, smoothing)), abs=1e-6)
        torch.testing.assert_close(model.table.grad, _grad(LOGITS, smoothing=smoothing), atol=1e-6, rtol=0)
    # Negative control: smoothing moves the value.
    assert abs(float(_reference(LOGITS, 0.04)) - float(_reference(LOGITS, 0.0))) > 1e-3


def test_mass_outside_the_set_neither_counts_nor_trains():
    model = Table(LOGITS)
    loop.step_loss(model, [_batch()], [ks.ClosedSet(smoothing=0.04)])
    outside = torch.ones_like(model.table.grad, dtype=torch.bool)
    outside.scatter_(-1, torch.tensor(CANDIDATES), False)
    assert float(model.table.grad[outside].abs().max()) < 1e-8  # zero but for float32 rounding of the normalizers
    # Moving every non-candidate logit leaves the loss where it was; moving a candidate's does not.
    shifted = LOGITS.clone()
    shifted[outside] += 3.0
    same = loop.step_loss(Table(shifted), [_batch()], [ks.ClosedSet(smoothing=0.04)])["loss"]["closed_set"]
    assert same == pytest.approx(float(_reference(LOGITS, 0.04)), abs=1e-6)
    moved = LOGITS.clone()
    moved[0, 7] += 3.0
    other = loop.step_loss(Table(moved), [_batch()], [ks.ClosedSet(smoothing=0.04)])["loss"]["closed_set"]
    assert abs(other - same) > 1e-2


def test_the_avoided_candidate_adds_its_penalty_on_the_rows_that_name_one_over_every_loss_position():
    slots = [2, -1, 0]  # rows 0 and 2 name an avoided candidate; row 1 does not
    model = Table(LOGITS)
    out = loop.step_loss(model, [_batch(avoid=slots)], [ks.ClosedSet(smoothing=0.04, avoid=2.5)])
    want = _reference(LOGITS, 0.04, avoid=2.5, slots=slots)
    assert out["loss"]["closed_set"] == pytest.approx(float(want), abs=1e-6)
    torch.testing.assert_close(model.table.grad, _grad(LOGITS, smoothing=0.04, avoid=2.5, slots=slots), atol=1e-6,
                               rtol=0)
    # Negative controls: the penalty is not zero here, and it is divided by all three positions, not the two named.
    plain = float(_reference(LOGITS, 0.04))
    assert float(want) - plain > 1e-2
    flagged = _reference(LOGITS, 0.04, avoid=2.5, slots=slots) * 3 - plain * 3
    assert float(want) != pytest.approx(plain + float(flagged) / 2, abs=1e-4)


def test_the_penalty_stays_finite_when_the_avoided_candidate_takes_nearly_all_the_mass():
    logits = LOGITS.clone()
    logits[0, 11] = 60.0  # slot 3 of row 0: p(avoided) = 1 - 1e-26, where 1 - p has no digits left
    model = Table(logits)
    out = loop.step_loss(model, [_batch(avoid=[3, -1, -1])], [ks.ClosedSet(avoid=1.0)])
    sub = logits[0, CANDIDATES[0]]
    exact = -(torch.logsumexp(sub[:3], 0) - torch.logsumexp(sub, 0))
    assert math.isfinite(out["loss"]["closed_set"]) and bool(torch.isfinite(model.table.grad).all())
    assert out["loss"]["closed_set"] == pytest.approx(float(_reference(logits[:, :], 0.0) * 3 + exact) / 3, rel=1e-5)


def test_a_floor_clamps_the_mass_left_beside_the_avoided_candidate_as_torch_clamp_does():
    """avoid_floor f: the penalty is -log(max(1 - p, f)), with no gradient through it where 1 - p < f, as
    -log(torch.clamp(1 - p, min=f)) has it; where 1 - p is above the floor nothing changes."""
    logits = LOGITS.clone()
    logits[0, 11] = 20.0  # row 0's avoided slot 3: 1 - p ~ 1e-8, under a floor of 1e-6
    slots = [3, -1, 0]
    floor = 1e-6

    def written(leaf):
        sub = leaf.gather(-1, torch.tensor(CANDIDATES))
        target = torch.tensor([row.index(y) for row, y in zip(CANDIDATES, LABELS)])
        ce = F.cross_entropy(sub, target, label_smoothing=0.02, reduction="none")
        p = sub.softmax(-1).gather(-1, torch.tensor(slots).clamp_min(0)[:, None]).squeeze(-1)
        pen = -torch.log(torch.clamp(1.0 - p, min=floor))
        return (ce + 2.5 * torch.where(torch.tensor(slots) >= 0, pen, 0.0)).mean()

    model = Table(logits)
    out = loop.step_loss(model, [_batch(avoid=slots)], [ks.ClosedSet(smoothing=0.02, avoid=2.5, avoid_floor=floor)])
    leaf = logits.clone().requires_grad_(True)
    want = written(leaf)
    want.backward()
    assert out["loss"]["closed_set"] == pytest.approx(float(want), rel=1e-5)
    torch.testing.assert_close(model.table.grad, leaf.grad.float(), atol=1e-6, rtol=0)
    # Negative control: unclamped, row 0's penalty is ~18.4 nats, not 13.8, and it trains.
    exact = loop.step_loss(Table(logits), [_batch(avoid=slots)], [ks.ClosedSet(smoothing=0.02, avoid=2.5)])
    assert exact["loss"]["closed_set"] - out["loss"]["closed_set"] > 2.5 * 4 / 3 * 0.9
    with pytest.raises(ValueError, match="floor"):
        ks.ClosedSet(avoid=1.0, avoid_floor=1.0)


def test_masked_positions_count_for_nothing_and_their_labels_are_not_checked():
    mask = [True, False, True]
    labels = [5, 1, 9]  # row 1's label is not a candidate: masked, so allowed
    model = Table(LOGITS)
    out = loop.step_loss(model, [_batch(labels=labels, mask=mask)], [ks.ClosedSet(smoothing=0.04)])
    assert out["loss"]["closed_set"] == pytest.approx(float(_reference(LOGITS, 0.04, mask=mask)), abs=1e-6)
    assert float(model.table.grad[1].abs().max()) == 0.0


def test_beside_a_weighted_cross_entropy_the_step_trains_the_sum():
    model = Table(LOGITS)
    signals = [ks.ClosedSet(smoothing=0.04, avoid=2.5), ks.Weighted(ks.CrossEntropy(), 0.05)]
    slots = [2, -1, 0]
    out = loop.step_loss(model, [_batch(avoid=slots)], signals)
    assert out["loss"]["closed_set"] + out["loss"]["ce"] == pytest.approx(  # a Weighted loss is reported weighted
        float(_reference(LOGITS, 0.04, avoid=2.5, slots=slots, anchor=0.05)), abs=1e-6)
    torch.testing.assert_close(model.table.grad, _grad(LOGITS, smoothing=0.04, avoid=2.5, slots=slots, anchor=0.05),
                               atol=1e-6, rtol=0)


def test_split_over_micro_batches_the_step_is_the_same():
    slots = [2, -1, 0]
    whole = Table(LOGITS)
    a = loop.step_loss(whole, [_batch(avoid=slots)], [ks.ClosedSet(smoothing=0.04, avoid=2.5)])["loss"]["closed_set"]
    parts = Table(LOGITS)
    b = _batch(avoid=slots)
    halves = [ks.Batch(b.input_ids[s], b.labels[s], b.loss_mask[s], {k: v[s] for k, v in b.fields.items()},
                       ks.Teacher(b.teacher.ids[s], b.teacher.logprobs[s], b.teacher.tail[s], 1.0))
              for s in (slice(0, 1), slice(1, 3))]
    c = loop.step_loss(parts, halves, [ks.ClosedSet(smoothing=0.04, avoid=2.5)])["loss"]["closed_set"]
    assert a == pytest.approx(c, abs=1e-6)
    torch.testing.assert_close(whole.table.grad, parts.table.grad, atol=1e-6, rtol=0)


def test_refusals():
    for bad in (-0.1, 1.0, float("nan"), True):
        with pytest.raises(ValueError, match="smoothing"):
            ks.ClosedSet(smoothing=bad)
    for bad in (-1.0, float("inf"), True):
        with pytest.raises(ValueError, match="avoided"):
            ks.ClosedSet(avoid=bad)
    with pytest.raises(ValueError, match="label must be one of"):
        loop.step_loss(Table(LOGITS), [_batch(labels=[5, 1, 9])], [ks.ClosedSet()])
    with pytest.raises(ValueError, match="not the label"):  # avoiding the label's own slot pulls both ways
        loop.step_loss(Table(LOGITS), [_batch(avoid=[1, -1, -1])], [ks.ClosedSet(avoid=1.0)])
    with pytest.raises(ValueError, match="not the label"):
        loop.step_loss(Table(LOGITS), [_batch(avoid=[4, -1, -1])], [ks.ClosedSet(avoid=1.0)])
    with pytest.raises(KeyError, match="avoid_slot"):
        loop.step_loss(Table(LOGITS), [_batch()], [ks.ClosedSet(avoid=1.0)])
    one = ks.Batch(torch.zeros(1, 1, dtype=torch.long), torch.tensor([[2]]), torch.ones(1, 1, dtype=torch.bool), {},
                   ks.Teacher(torch.tensor([[[2]]]), torch.zeros(1, 1, 1), torch.zeros(1, 1), 1.0))
    with pytest.raises(ValueError, match="at least two"):
        loop.step_loss(Table(LOGITS), [one], [ks.ClosedSet()])
    with pytest.raises(KeyError, match="teacher"):
        loop.step_loss(Table(LOGITS), [ks.Batch(torch.arange(3)[:, None], torch.tensor(LABELS)[:, None],
                                                torch.ones(3, 1, dtype=torch.bool))], [ks.ClosedSet()])


def test_it_is_an_interface_signal_on_rows():
    assert spec.TYPES["ClosedSet"] is ks.ClosedSet and spec.SIGNALS["ClosedSet"] == ("rows",)
    spec.check_stream([ks.ClosedSet(0.04, 2.5), ks.Weighted(ks.CrossEntropy(), 0.05)], "rows")
    with pytest.raises(ValueError, match="do not train on"):
        spec.check_stream([ks.ClosedSet()], "rollouts")
    assert spec.from_spec(spec.to_spec(ks.ClosedSet(0.04, 2.5, 1e-6))) == ks.ClosedSet(0.04, 2.5, 1e-6)
