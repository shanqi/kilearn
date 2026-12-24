"""T0: teacher targets and the bucketed forward KL (spec F3, "Distillation"). Values are computed by
hand or in float64 from the definitions; the loop is run on a table of logits so that a gradient is a gradient with
respect to logits. Each claim has a negative control."""

import math

import pytest
import torch
from torch import nn

from kilearn import data as kd
from kilearn import loop
from kilearn import model as km
from kilearn import params as kp
from kilearn import signals as ks
from kilearn import spec
from kilearn import teacher as kt

from kilearn.testing import sequences, tiny_config

pytestmark = pytest.mark.t0

TEACHER = [0.50, 0.30, 0.15, 0.05]
STUDENT = [0.40, 0.10, 0.20, 0.30]
BUCKETED, DENSE = 0.2578973159, 0.3084151779  # nats: IDs 0 and 1 kept and the rest as one bucket; all four kept


class Table(nn.Module):
    """A model whose logits at a position are a row of a table, chosen by the input token."""

    def __init__(self, logits: torch.Tensor):
        super().__init__()
        self.table = nn.Parameter(logits.clone().float())

    def forward(self, input_ids):
        return type("Out", (), {"logits": self.table[input_ids]})


def _teacher(probs, keep, temperature=1.0, rows=1):
    p = torch.tensor(probs, dtype=torch.float64)
    ids = torch.tensor(keep).expand(rows, 1, len(keep)).clone()
    tail = 1.0 - float(p[keep].sum())
    return ks.Teacher(ids, p[keep].log().float().expand(rows, 1, len(keep)).clone(),
                      torch.full((rows, 1), max(tail, 0.0)), temperature)


def _batch(teacher, rows=1, mask=True):
    ids = torch.arange(rows)[:, None]
    return ks.Batch(ids, torch.zeros(rows, 1, dtype=torch.long), torch.full((rows, 1), mask), {}, teacher)


def _table(probs=STUDENT, rows=1):
    return Table(torch.tensor(probs, dtype=torch.float64).log().expand(rows, len(probs)))


def test_the_bucketed_kl_and_its_gradient_are_the_hand_computed_values():
    model = _table()
    out = loop.step_loss(model, [_batch(_teacher(TEACHER, [0, 1]))], [ks.ForwardKL(1.0)])
    assert out["loss"]["kl"] == pytest.approx(BUCKETED, abs=1e-7)
    # d/dlogit: q − p on a kept ID; on another ID its share of the student's tail minus the same share of the teacher's.
    torch.testing.assert_close(model.table.grad[0], torch.tensor([-0.10, -0.20, 0.12, 0.18]), atol=1e-6, rtol=0)
    # Every ID kept: the dense KL, and no bucket left.
    dense = _table()
    assert loop.step_loss(dense, [_batch(_teacher(TEACHER, [0, 1, 2, 3]))], [ks.ForwardKL(1.0)])["loss"]["kl"] == \
        pytest.approx(DENSE, abs=1e-7)
    assert BUCKETED < DENSE  # the bucket merges outcomes: a lower bound
    # Negative control: normalizing the kept IDs alone, on each side, is another number and hides the leak.
    p, q = torch.tensor(TEACHER[:2]) / 0.8, torch.tensor(STUDENT[:2]) / 0.5
    assert abs(float((p * (p / q).log()).sum()) - BUCKETED) > 0.05


def test_identical_distributions_give_zero_loss_and_exactly_zero_gradient():
    for keep in ([0, 1], [3, 1, 0], [0, 1, 2, 3]):
        model = _table(TEACHER)
        out = loop.step_loss(model, [_batch(_teacher(TEACHER, keep))], [ks.ForwardKL(1.0)])
        assert abs(out["loss"]["kl"]) < 1e-7 and float(model.table.grad.abs().max()) < 1e-7


def test_the_direction_and_the_ids_matter():
    forward = loop.step_loss(_table(), [_batch(_teacher(TEACHER, [0, 1, 2, 3]))], [ks.ForwardKL(1.0)])["loss"]["kl"]
    # Reversed: KL(student ‖ teacher), 0.3959 nats by the definition.
    reverse = loop.step_loss(_table(TEACHER), [_batch(_teacher(STUDENT, [0, 1, 2, 3]))], [ks.ForwardKL(1.0)])["loss"]["kl"]
    assert reverse == pytest.approx(sum(q * math.log(q / p) for p, q in zip(TEACHER, STUDENT)), abs=1e-6)
    assert abs(forward - reverse) > 0.05
    # Two teacher IDs swapped, their masses left where they were: another distribution, another loss.
    teacher = _teacher(TEACHER, [0, 1])
    swapped = ks.Teacher(teacher.ids.flip(-1), teacher.logprobs, teacher.tail, 1.0)
    assert abs(loop.step_loss(_table(), [_batch(swapped)], [ks.ForwardKL(1.0)])["loss"]["kl"] - BUCKETED) > 0.1


def test_a_bucket_the_teacher_leaves_empty_contributes_nothing():
    teacher = ks.Teacher(torch.tensor([[[0, 1]]]), torch.tensor([[[0.6, 0.4]]]).log(), torch.zeros(1, 1), 1.0)
    out = loop.step_loss(_table(), [_batch(teacher)], [ks.ForwardKL(1.0)])
    assert out["loss"]["kl"] == pytest.approx(0.6 * math.log(0.6 / 0.4) + 0.4 * math.log(0.4 / 0.1), abs=1e-6)


def test_a_tiny_student_tail_is_a_sum_over_the_rest_not_one_minus_the_kept_mass():
    """The student gives the two unlisted IDs 1e-9 and 3e-9. In fp32, one minus the listed mass has no digits
    left; the log-sum-exp over the unlisted IDs is exact to fp32."""
    logits = torch.tensor([[0.0, 0.0, math.log(2e-9), math.log(6e-9)]])
    student = ks.student_at(logits[None], ks.Teacher(torch.tensor([[[0, 1]]]), torch.zeros(1, 1, 2), torch.zeros(1, 1), 1.0), 1.0)
    assert float(student.tail) == pytest.approx(math.log(4e-9), abs=1e-5)
    listed = torch.log_softmax(logits, -1)[0, :2].exp().sum()
    assert float(1 - listed) == 0.0  # negative control: the subtraction lost the tail entirely


def test_the_students_tail_keeps_no_masked_copy_and_has_the_masked_log_sum_exps_gradient(monkeypatch):
    """The tail is the log-sum-exp of the student's log-probabilities with the listed IDs masked out. Written
    that way the masked copy — the vocabulary at every position — lives until the backward pass; `_Rest` makes it
    a piece at a time and writes the gradient out. Same values, same gradient, in pieces of any size."""
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(3, 5, 11, dtype=torch.float64, generator=g, requires_grad=True)
    ids = torch.stack([torch.randperm(11, generator=g)[:4] for _ in range(15)]).reshape(3, 5, 4)
    teacher = ks.Teacher(ids, torch.zeros(3, 5, 4), torch.zeros(3, 5), 1.0)
    masked = lambda x: torch.logsumexp(torch.log_softmax(x, -1).scatter(-1, ids, -math.inf), dim=-1)
    for elements in (1 << 26, 11, 40):  # one piece, one position a piece, several
        monkeypatch.setattr(ks._Rest, "ELEMENTS", elements)
        student = ks.student_at(logits, teacher, 1.0, torch.log_softmax(logits, -1))
        assert student.tail.grad_fn.name() == "_RestBackward"
        torch.testing.assert_close(student.tail, masked(logits), rtol=1e-12, atol=1e-12)
        weights = torch.randn(3, 5, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
        mine, = torch.autograd.grad((student.tail * weights).sum(), logits)
        reference, = torch.autograd.grad((masked(logits) * weights).sum(), logits)
        torch.testing.assert_close(mine, reference, rtol=1e-10, atol=1e-12)
    assert torch.autograd.gradcheck(lambda x: ks._Rest.apply(torch.log_softmax(x, -1), ids), (logits,))
    # What it saves for the backward pass: the log-probabilities it was given, the IDs, its own output. No copy.
    logq = torch.log_softmax(logits, -1)
    saved = ks._Rest.apply(logq, ids).grad_fn.saved_tensors
    assert [tuple(t.shape) for t in saved] == [(3, 5, 11), (3, 5, 4), (15,)] and saved[0] is logq


def test_temperature_scales_the_student_and_must_match_the_teachers():
    logits = torch.tensor([[2.0, 0.0, -1.0, 0.5]])
    hot = torch.softmax(logits.double() / 2.0, -1)[0].tolist()
    model = Table(logits)
    out = loop.step_loss(model, [_batch(_teacher(hot, [0, 3], temperature=2.0))], [ks.ForwardKL(2.0)])
    assert abs(out["loss"]["kl"]) < 1e-7  # the student at T = 2 is this teacher
    with pytest.raises(ValueError, match="temperature"):
        loop.step_loss(model, [_batch(_teacher(hot, [0, 3], temperature=1.0))], [ks.ForwardKL(2.0)])
    for bad in (0.0, -1.0, math.inf, True):
        with pytest.raises(ValueError, match="temperature"):
            ks.ForwardKL(bad)


def _grads(signals, teacher=None, rows=4):
    model = Table(torch.randn(rows, 6, generator=torch.Generator().manual_seed(0)))
    g = torch.Generator().manual_seed(1)
    p = torch.softmax(torch.randn(rows, 6, dtype=torch.float64, generator=g) / 2.0, -1)
    top = p.topk(3, dim=-1)
    teacher = ks.Teacher(top.indices[:, None], top.values.log().float()[:, None], (1 - top.values.sum(-1)).float()[:, None], 2.0)
    batch = ks.Batch(torch.arange(rows)[:, None], torch.tensor([[1], [2], [0], [5]]),
                     torch.tensor([[True], [True], [False], [True]]), {}, teacher)
    out = loop.step_loss(model, [batch], signals)
    return model.table.grad.clone(), out


def test_lambda_mixes_the_two_normalized_objectives():
    """(1 − λ)·CE + λ·T²·KL, each a mean over its own weighted tokens. λ = 0 is the CE step to the bit, λ = 1 is
    T² times the KL step, and λ = 0.5 is half of each."""
    ce, _ = _grads([ks.CrossEntropy()])
    kl, _ = _grads([ks.ForwardKL(2.0)])
    assert torch.equal(_grads(ks.distillation(0.0, 2.0))[0], ce)
    torch.testing.assert_close(_grads(ks.distillation(1.0, 2.0))[0], 4.0 * kl, rtol=1e-6, atol=1e-8)
    half, out = _grads(ks.distillation(0.5, 2.0))
    torch.testing.assert_close(half, 0.5 * ce + 2.0 * kl, rtol=1e-6, atol=1e-8)
    assert out["weight"] == {"ce": 3.0, "kl": 3.0}  # the mixing weight is not in the denominators
    assert float((ce - kl).abs().max()) > 1e-2 and not ce[2].any() and not kl[2].any()  # the masked row trains nothing
    for bad in (-0.1, 1.1, True):
        with pytest.raises(ValueError, match="lambda"):
            ks.distillation(bad, 1.0)
    for bad in (-1.0, math.nan):
        with pytest.raises(ValueError, match="coefficient"):
            ks.Weighted(ks.CrossEntropy(), bad)


def test_negative_control_scaling_the_weights_instead_cancels():
    """Each signal is divided by its own total weight, so a λ put in the weights divides itself out."""
    class ScaledWeights(ks.CrossEntropy):
        def weight(self, batch):
            return 0.25 * batch.loss_mask.float()

    assert torch.equal(_grads([ScaledWeights()])[0], _grads([ks.CrossEntropy()])[0])
    assert not torch.equal(_grads([ks.Weighted(ks.CrossEntropy(), 0.25)])[0], _grads([ks.CrossEntropy()])[0])


def test_cross_entropy_alone_does_not_read_a_teacher_that_is_attached():
    with_teacher, _ = _grads([ks.CrossEntropy()])
    model = Table(torch.randn(4, 6, generator=torch.Generator().manual_seed(0)))
    batch = ks.Batch(torch.arange(4)[:, None], torch.tensor([[1], [2], [0], [5]]),
                     torch.tensor([[True], [True], [False], [True]]))
    loop.step_loss(model, [batch], [ks.CrossEntropy()])
    assert torch.equal(model.table.grad, with_teacher)


def test_an_all_masked_step_updates_nothing():
    model = _table()
    out = loop.step_loss(model, [_batch(_teacher(TEACHER, [0, 1]), mask=False)], list(ks.distillation(0.5, 1.0)))
    assert out["loss"] == {"ce": 0.0, "kl": 0.0} and model.table.grad is None


def test_teacher_targets_are_refused_unless_they_are_a_distribution_at_every_position():
    good = _teacher(TEACHER, [0, 1])
    signals = [ks.ForwardKL(1.0)]
    cases = {
        "needs batch.teacher": None,
        "distinct": ks.Teacher(torch.tensor([[[1, 1]]]), good.logprobs, good.tail, 1.0),
        "nonnegative": ks.Teacher(torch.tensor([[[-1, 1]]]), good.logprobs, good.tail, 1.0),
        "must be long ids": ks.Teacher(good.ids[:, :, :1], good.logprobs, good.tail, 1.0),
        "finite log-probabilities": ks.Teacher(good.ids, good.logprobs.exp(), good.tail, 1.0),
        "in \\[0, 1\\]": ks.Teacher(good.ids, good.logprobs, torch.tensor([[1.5]]), 1.0),
        "sum to 1": ks.Teacher(good.ids, good.logprobs, torch.tensor([[0.5]]), 1.0),  # 0.5 + 0.3 + 0.5
        "student's vocabulary": ks.Teacher(torch.tensor([[[0, 4]]]), good.logprobs, good.tail, 1.0),
    }
    for match, teacher in cases.items():
        model = _table()
        with pytest.raises((ValueError, KeyError), match=match):
            loop.step_loss(model, [_batch(teacher)], signals)
        assert model.table.grad is None
    # Masked positions are held to the same rule: a weight of zero does not stop NaN coming back through a derivative.
    bad = ks.Teacher(good.ids, torch.full((1, 1, 2), math.nan), good.tail, 1.0)
    with pytest.raises(ValueError, match="finite"):
        loop.step_loss(_table(), [_batch(bad, mask=False)], signals)
    with pytest.raises(ValueError, match="still has a tail"):
        ks.student_at(torch.zeros(1, 1, 2), ks.Teacher(torch.tensor([[[0, 1]]]), torch.zeros(1, 1, 2), torch.full((1, 1), 0.1), 1.0), 1.0)
    with pytest.raises(TypeError, match="Sparse"):
        ks.ForwardKL(1.0).loss(torch.zeros(1, 1), _batch(good))
    with pytest.raises(TypeError, match="cannot cross the interface"):
        spec.batch_to_spec(_batch(good))
    assert spec.from_spec(spec.to_spec(ks.distillation(0.5, 2.0))) == ks.distillation(0.5, 2.0)


# --- on the tiny model: a teacher taken from a model, the null form, micro-batches, the sidecar ----------------


def _rows(n=8, length=17, seed=0):
    return torch.randint(0, 256, (n, length), generator=torch.Generator().manual_seed(seed))


def test_a_model_distilled_from_itself_has_zero_loss_and_a_null_gradient(model):
    """Position by position, the teacher's targets are about the same next token the student scores: with the
    teacher a copy of the student the KL is zero everywhere — a one-token shift between the two would not be."""
    rows = _rows()
    teacher = kt.targets(model, kt.rows_batch(rows), k=16, temperature=2.0)
    assert teacher.ids.shape == (8, 16, 16) and bool((teacher.tail > 0).all())
    out = loop.step_loss(model, [kt.rows_batch(rows, teacher)], [ks.ForwardKL(2.0)])
    assert abs(out["loss"]["kl"]) < 1e-6
    assert max(float(p.grad.abs().max()) for p in model.parameters() if p.grad is not None) < 1e-5
    # Negative control: the same targets one position late are a real loss.
    late = ks.Teacher(teacher.ids.roll(1, 1), teacher.logprobs.roll(1, 1), teacher.tail.roll(1, 1), 2.0)
    assert loop.step_loss(model, [kt.rows_batch(rows, late)], [ks.ForwardKL(2.0)])["loss"]["kl"] > 1e-4  # 5.6e-4
    assert model.training  # targets() put the modes back


def test_one_batch_equals_two_micro_batches_for_the_mixed_objective(config):
    rows = _rows()
    teacher_model = km.build(config, seed=1)
    teacher = kt.targets(teacher_model, kt.rows_batch(rows), k=8, temperature=1.0)
    part = lambda sl: kt.rows_batch(rows[sl], ks.Teacher(teacher.ids[sl], teacher.logprobs[sl], teacher.tail[sl], 1.0))
    signals = list(ks.distillation(0.5, 1.0))
    whole, split = km.build(config, seed=0), km.build(config, seed=0)
    one = loop.step_loss(whole, [part(slice(0, 8))], signals)
    two = loop.step_loss(split, [part(slice(0, 3)), part(slice(3, 8))], signals)
    assert one["loss"]["kl"] == pytest.approx(two["loss"]["kl"], rel=1e-6) and one["loss"]["kl"] > 1e-4
    for a, b in zip(whole.parameters(), split.parameters()):
        torch.testing.assert_close(a.grad, b.grad, rtol=1e-4, atol=1e-7)


def test_a_sidecar_is_read_only_against_its_rows_and_its_teacher(model, tmp_path):
    rows = _rows()
    teacher = kt.targets(model, kt.rows_batch(rows), k=32, temperature=1.0)
    path = tmp_path / "teacher.safetensors"
    header = kt.save(path, teacher, rows=rows, teacher_digest="a" * 64, vocab_size=256)
    assert header["k"] == 32 and header["rows"] == [8, 17] and kt.header(path) == header
    back = kt.load(path, rows=rows, teacher_digest="a" * 64)
    assert torch.equal(back.ids, teacher.ids) and back.ids.dtype == torch.long and back.logprobs.dtype == torch.float32
    ks.check_teacher(kt.rows_batch(rows, back), 1.0)
    student = km.build(tiny_config(), seed=1)
    exact = loop.step_loss(student, [kt.rows_batch(rows, teacher)], [ks.ForwardKL(1.0)])["loss"]["kl"]
    stored = loop.step_loss(student, [kt.rows_batch(rows, back)], [ks.ForwardKL(1.0)])["loss"]["kl"]
    # FP16 log-probabilities move this KL by 3e-6 (measured), where the KL itself is 3.8e-3. Held to 1e-4.
    assert exact > 1e-3 and abs(exact - stored) < 1e-4
    select = torch.tensor([5, 2])
    assert torch.equal(kt.load(path, rows=rows, teacher_digest="a" * 64, select=select).ids, teacher.ids[select])
    other = rows.clone()
    other[0, 0] += 1
    with pytest.raises(ValueError, match="other token rows"):
        kt.load(path, rows=other, teacher_digest="a" * 64)
    with pytest.raises(ValueError, match="is from teacher"):
        kt.load(path, rows=rows, teacher_digest="b" * 64)
    with pytest.raises(ValueError, match="vocabulary"):
        kt.save(tmp_path / "x.safetensors", teacher, rows=rows, teacher_digest="a" * 64, vocab_size=10)
    with pytest.raises(ValueError, match="exceeds the vocabulary"):
        kt.targets(model, kt.rows_batch(rows), k=257, temperature=1.0)
    full = kt.targets(model, kt.rows_batch(rows), k=256, temperature=1.0)
    assert not full.tail.any() and loop.step_loss(student, [kt.rows_batch(rows, full)], [ks.ForwardKL(1.0)])["loss"]["kl"] >= exact


def _reverse_by_hand(p, q, keep):
    """KL(student ‖ teacher) on the kept IDs and one bucket for the rest, in float64 from the definition."""
    listed = sum(q[i] * math.log(q[i] / p[i]) for i in keep)
    p_rest, q_rest = 1 - sum(p[i] for i in keep), 1 - sum(q[i] for i in keep)
    return listed + (q_rest * math.log(q_rest / p_rest) if q_rest > 0 else 0.0)


def test_the_mixed_kl_is_the_hand_computed_mix_of_the_two_directions_on_the_buckets():
    """(1 − r)·KL(teacher ‖ student) + r·KL(student ‖ teacher), both on the teacher's IDs and one bucket: at r = 0 the
    forward KL to the digit, at r = 1 the reverse one from the definition, between them the mix. Every ID kept: the
    dense reverse KL. The reverse direction is another number than the forward one (negative control)."""
    reverse = _reverse_by_hand(TEACHER, STUDENT, [0, 1])
    loss = lambda r, keep=(0, 1): loop.step_loss(_table(), [_batch(_teacher(TEACHER, list(keep)))], [ks.MixedKL(1.0, r)])["loss"]["kl"]
    assert loss(0.0) == pytest.approx(BUCKETED, abs=1e-7)
    assert loss(1.0) == pytest.approx(reverse, abs=1e-6)
    for r in (0.5, 0.3):
        assert loss(r) == pytest.approx((1 - r) * BUCKETED + r * reverse, abs=1e-6)
    assert loss(1.0, (0, 1, 2, 3)) == pytest.approx(sum(q * math.log(q / p) for p, q in zip(TEACHER, STUDENT)), abs=1e-6)
    # On these two buckets the two directions happen to be close (0.2590 and 0.2579); over all four IDs they are not.
    assert abs(loss(1.0, (0, 1, 2, 3)) - DENSE) > 0.05 and abs(reverse - BUCKETED) > 1e-3


def test_the_mixed_kls_gradient_is_the_float64_gradient_of_its_definition():
    """The gradient with respect to the logits, through the student's tail (`_Rest`), against autograd on the
    definition in float64 over random students, teachers and IDs, several positions and a mask. Identical
    distributions give zero loss and zero gradient at any share."""
    g = torch.Generator().manual_seed(3)
    logits = torch.randn(4, 9, dtype=torch.float64, generator=g)
    p = torch.softmax(torch.randn(4, 9, dtype=torch.float64, generator=g), -1)
    top = p.topk(3, dim=-1)
    teacher = ks.Teacher(top.indices[:, None], top.values.log().float()[:, None], (1 - top.values.sum(-1)).float()[:, None], 1.0)
    mask = torch.tensor([[True], [True], [False], [True]])
    batch = ks.Batch(torch.arange(4)[:, None], torch.zeros(4, 1, dtype=torch.long), mask, {}, teacher)
    for r in (0.0, 0.5, 0.8, 1.0):
        model = Table(logits)
        out = loop.step_loss(model, [batch], [ks.MixedKL(1.0, r)])
        x = logits.clone().requires_grad_(True)
        q = torch.softmax(x, -1)
        kept_p, kept_q = top.values, q.gather(-1, top.indices)
        p_rest, q_rest = 1 - kept_p.sum(-1), 1 - kept_q.sum(-1)
        forward = (kept_p * (kept_p / kept_q).log()).sum(-1) + p_rest * (p_rest / q_rest).log()
        backward = (kept_q * (kept_q / kept_p).log()).sum(-1) + q_rest * (q_rest / p_rest).log()
        per = (1 - r) * forward + r * backward
        reference = per[mask[:, 0]].mean()
        want, = torch.autograd.grad(reference, x)
        assert out["loss"]["kl"] == pytest.approx(float(reference), abs=1e-6)
        torch.testing.assert_close(model.table.grad.double(), want, atol=2e-6, rtol=0)
    for keep in ([0, 1], [0, 1, 2, 3]):
        model = _table(TEACHER)
        out = loop.step_loss(model, [_batch(_teacher(TEACHER, keep))], [ks.MixedKL(1.0, 0.5)])
        assert abs(out["loss"]["kl"]) < 1e-7 and float(model.table.grad.abs().max()) < 1e-6


def test_the_mixed_kls_empty_buckets_are_finite_and_its_share_is_checked():
    """Every ID listed: the student's rest is empty (its tail −inf) and contributes 0, with no NaN in the gradient. A
    teacher bucket left empty where the student has mass is a large finite pull, not an infinity. The share is a
    number in [0, 1]; the temperature is checked as the forward KL's is."""
    model = _table()
    out = loop.step_loss(model, [_batch(_teacher(TEACHER, [0, 1, 2, 3]))], [ks.MixedKL(1.0, 0.5)])
    assert math.isfinite(out["loss"]["kl"]) and bool(torch.isfinite(model.table.grad).all())
    empty = ks.Teacher(torch.tensor([[[0, 1]]]), torch.tensor([[[0.6, 0.4]]]).log(), torch.zeros(1, 1), 1.0)
    model = _table()
    out = loop.step_loss(model, [_batch(empty)], [ks.MixedKL(1.0, 1.0)])
    assert math.isfinite(out["loss"]["kl"]) and out["loss"]["kl"] > 40 and bool(torch.isfinite(model.table.grad).all())
    for bad in (-0.1, 1.5, math.nan, True):
        with pytest.raises(ValueError, match="reverse share"):
            ks.MixedKL(1.0, bad)
    with pytest.raises(ValueError, match="temperature"):
        ks.MixedKL(0.0, 0.5)


def test_distillation_takes_a_reverse_share_and_is_the_forward_kl_without_one():
    """`distillation(λ, T)` is what it was: its KL is a `ForwardKL`. With a reverse share it is a `MixedKL` of that
    share, under the same name, mixing weight and T². A mixed KL crosses the interface as data and comes back the same."""
    assert type(ks.distillation(0.5, 2.0)[1].signal) is ks.ForwardKL and ks.distillation(0.5, 2.0, 0.0) == ks.distillation(0.5, 2.0)
    mixed = ks.distillation(0.5, 2.0, 0.25)
    assert mixed[1].signal == ks.MixedKL(2.0, 0.25) and mixed[1].coefficient == 2.0 and mixed[1].name == "kl"
    assert spec.from_spec(spec.to_spec(mixed)) == mixed
    kl, _ = _grads([ks.MixedKL(2.0, 0.25)])
    torch.testing.assert_close(_grads(ks.distillation(1.0, 2.0, 0.25))[0], 4.0 * kl, rtol=1e-6, atol=1e-8)


def test_the_teachers_confidence_is_its_mean_probability_of_the_next_token():
    """BitDistiller's γ: the teacher's probability of each position's label, over the positions the mask keeps. A
    label among the teacher's IDs counts its probability; one outside them counts 0 (a lower bound)."""
    ids = torch.tensor([[[3, 1], [0, 2]], [[1, 0], [2, 3]]])
    p = torch.tensor([[[0.6, 0.3], [0.5, 0.25]], [[0.7, 0.2], [0.4, 0.4]]])
    teacher = ks.Teacher(ids, p.log(), 1 - p.sum(-1), 1.0)
    labels = torch.tensor([[1, 3], [0, 2]])  # 0.3; not listed, 0; 0.2; 0.4
    mask = torch.tensor([[True, True], [True, False]])
    total, count = ks.teacher_confidence(teacher, labels, mask)
    assert count == 3 and total == pytest.approx(0.3 + 0.0 + 0.2, abs=1e-7)


@pytest.mark.parametrize("device", ["mps", "cuda"])
def test_the_teachers_confidence_on_a_device_is_the_cpus(device):
    """γ is summed in float64, which MPS does not hold: there the teacher's IDs and log-probabilities go to the host
    first (moved, then cast), and on any device the sum and the count are the CPU's."""
    if not (torch.backends.mps.is_available() if device == "mps" else torch.cuda.is_available()):
        pytest.skip(f"no {device} here")
    g = torch.Generator().manual_seed(0)
    ids = torch.stack([torch.randperm(50, generator=g)[:8] for _ in range(4 * 16)]).view(4, 16, 8)
    logprobs = torch.log_softmax(torch.randn(4, 16, 9, generator=g), -1)
    teacher = ks.Teacher(ids, logprobs[..., :8], logprobs[..., 8].exp(), 1.0)
    listed = torch.rand(4, 16, generator=g) < 0.7  # a label among the teacher's IDs, or one that may not be
    labels = torch.where(listed, ids[..., 0], torch.randint(0, 50, (4, 16), generator=g))
    mask = torch.rand(4, 16, generator=g) < 0.8
    on = ks.Teacher(ids.to(device), teacher.logprobs.to(device), teacher.tail.to(device), 1.0)
    taken = ks.teacher_confidence(on, labels.to(device), mask.to(device))
    assert taken == pytest.approx(ks.teacher_confidence(teacher, labels, mask), rel=1e-12)


def test_a_share_set_position_by_position_is_the_teachers_probability_of_the_next_token():
    """`MixedKL(T, "confidence")`: at each position the reverse share is the teacher's probability of the label there
    (`label_probability`), 0 where the label is not among its IDs. Where that probability is one constant c the loss
    and its gradient are `MixedKL(T, c)`'s to the arithmetic: label 1 (0.3) gives the mix at 0.3, an unlisted label
    the forward KL. Over positions with other labels, the loss and gradient are the float64 definition with each
    position's own share."""
    for label, c in ((1, 0.3), (0, 0.5), (3, 0.0)):
        batch = ks.Batch(torch.zeros(1, 1, dtype=torch.long), torch.tensor([[label]]), torch.ones(1, 1, dtype=torch.bool),
                         {}, _teacher(TEACHER, [0, 1]))
        mine, constant = _table(), _table()
        a = loop.step_loss(mine, [batch], [ks.MixedKL(1.0, "confidence")])["loss"]["kl"]
        b = loop.step_loss(constant, [batch], [ks.MixedKL(1.0, c) if c else ks.ForwardKL(1.0)])["loss"]["kl"]
        assert a == pytest.approx(b, abs=1e-7) and torch.allclose(mine.table.grad, constant.table.grad, atol=1e-7, rtol=0)
    assert float(ks.label_probability(_teacher(TEACHER, [0, 1]), torch.tensor([[1]]))) == pytest.approx(0.3, abs=1e-7)
    g = torch.Generator().manual_seed(5)
    logits = torch.randn(4, 9, dtype=torch.float64, generator=g)
    p = torch.softmax(torch.randn(4, 9, dtype=torch.float64, generator=g), -1)
    top = p.topk(3, dim=-1)
    teacher = ks.Teacher(top.indices[:, None], top.values.log().float()[:, None], (1 - top.values.sum(-1)).float()[:, None], 1.0)
    labels = torch.stack([top.indices[0, 0], top.indices[1, 2], torch.tensor(next(i for i in range(9) if i not in top.indices[2])),
                          top.indices[3, 1]])[:, None]
    batch = ks.Batch(torch.arange(4)[:, None], labels, torch.ones(4, 1, dtype=torch.bool), {}, teacher)
    model = Table(logits)
    out = loop.step_loss(model, [batch], [ks.MixedKL(1.0, "confidence")])
    x = logits.clone().requires_grad_(True)
    q = torch.softmax(x, -1)
    kept_p, kept_q = top.values, q.gather(-1, top.indices)
    p_rest, q_rest = 1 - kept_p.sum(-1), 1 - kept_q.sum(-1)
    forward = (kept_p * (kept_p / kept_q).log()).sum(-1) + p_rest * (p_rest / q_rest).log()
    backward = (kept_q * (kept_q / kept_p).log()).sum(-1) + q_rest * (q_rest / p_rest).log()
    r = torch.where(top.indices == labels, kept_p, 0.0).sum(-1)
    assert r[2] == 0 and bool((r[[0, 1, 3]] > 0).all())
    reference = ((1 - r) * forward + r * backward).mean()
    want, = torch.autograd.grad(reference, x)
    assert out["loss"]["kl"] == pytest.approx(float(reference), abs=1e-6)
    torch.testing.assert_close(model.table.grad.double(), want, atol=2e-6, rtol=0)
    assert spec.from_spec(spec.to_spec(ks.distillation(1.0, 1.0, "confidence"))) == ks.distillation(1.0, 1.0, "confidence")
    with pytest.raises(ValueError, match="reverse share"):
        ks.MixedKL(1.0, "confident")
