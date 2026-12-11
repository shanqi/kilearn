"""PolicyGradient(form="tis"): the ratio against the step's own forward, the trainer-against-sampler mismatch corrected
apart by a detached weight min(exp(trainer − sampler), cap); the mismatch each step measures; and MismatchGate, which
refuses a step whose trainer sits too far from its sampler before anything moves."""

import json
import math

import pytest
import torch

from kilearn import loop
from kilearn import params as kp
from kilearn import rollout as kr
from kilearn import signals as ks
from kilearn import spec
from kilearn.testing import VOCAB

pytestmark = pytest.mark.t0

TIS = ks.PolicyGradient(form="tis", cap=2.0)

# Four tokens at ratio 1 (the step's own forward) with known trainer − sampler differences, the numbers of a published
# hand-computed check: weights 0.5, 1.5, and 3 and 4 truncated to the cap 2.
DELTAS = [math.log(0.5), math.log(1.5), math.log(3.0), math.log(4.0)]
ADVANTAGES = [1.0, -1.0, 2.0, -0.5]
WEIGHTS = [0.5, 1.5, 2.0, 2.0]
# loss = −Σ w·A / 4; d loss / d log p = −w·A / 4
CLOSED_LOSS = -(0.5 - 1.5 + 4.0 - 1.0) / 4
CLOSED_GRAD = [-0.5 / 4, 1.5 / 4, -4.0 / 4, 1.0 / 4]


def _four(signal=TIS, dtype=torch.float64):
    trainer = torch.full((1, 4), -1.0, dtype=dtype, requires_grad=True)
    sampler = trainer.detach() - torch.tensor([DELTAS], dtype=dtype)
    batch = ks.Batch(torch.zeros(1, 4, dtype=torch.long), torch.zeros(1, 4, dtype=torch.long),
                     torch.ones(1, 4, dtype=torch.bool),
                     {"advantages": torch.tensor([ADVANTAGES], dtype=dtype), "sampler_logprobs": sampler})
    loss = signal.loss(trainer, batch).sum() / 4
    (grad,) = torch.autograd.grad(loss, trainer)
    return loss, grad[0], trainer, batch


def test_the_tis_loss_and_gradient_match_the_hand_computed_check():
    loss, grad, trainer, batch = _four()
    assert float(loss) == pytest.approx(CLOSED_LOSS, abs=1e-15)
    assert grad.tolist() == pytest.approx(CLOSED_GRAD, abs=1e-15)
    assert not TIS.excluded(trainer, batch).any()  # the two truncated tokens still train, at the cap


def test_the_weight_is_detached_so_the_gradient_is_not_the_loss_values_derivative():
    """exp(trainer − sampler) moves with the trainer; the weight must not carry that into the gradient. Below the cap
    a carried weight would double the gradient (d/dlp of w·A·r is 2·w·A at r = 1): the closed form is half of that."""
    _, grad, _, _ = _four()
    assert float(grad[0]) == pytest.approx(-0.5 / 4, abs=1e-15) and float(grad[1]) == pytest.approx(1.5 / 4, abs=1e-15)


def test_the_mismatch_sums_and_summary_match_the_hand_computed_check():
    _, _, trainer, batch = _four()
    sums = TIS.mismatch(trainer, batch, TIS.weight(batch))
    summary = ks.mismatch_summary(sums, truncation=True)
    mean = sum(DELTAS) / 4
    assert summary["tokens"] == 4
    assert summary["mean_ratio"] == pytest.approx((0.5 + 1.5 + 3.0 + 4.0) / 4, abs=1e-12)
    assert summary["delta_mean"] == pytest.approx(mean, abs=1e-12)
    assert summary["delta_std"] == pytest.approx(math.sqrt(sum((d - mean) ** 2 for d in DELTAS) / 4), abs=1e-12)
    assert summary["k3"] == pytest.approx(sum(math.exp(d) - 1 - d for d in DELTAS) / 4, abs=1e-12)
    assert summary["truncated_share"] == pytest.approx(0.5, abs=1e-12)
    # A form without a cap truncates nothing, and says so with None rather than 0
    masked = ks.PolicyGradient()
    assert ks.mismatch_summary(masked.mismatch(trainer, batch, masked.weight(batch)),
                               truncation=False)["truncated_share"] is None


def test_the_mismatch_counts_only_the_positions_the_signal_weighs():
    _, _, trainer, batch = _four()
    weight = torch.tensor([[1.0, 0.0, 1.0, 0.0]], dtype=torch.float64)
    summary = ks.mismatch_summary(TIS.mismatch(trainer, batch, weight), truncation=True)
    assert summary["tokens"] == 2 and summary["mean_ratio"] == pytest.approx((0.5 + 3.0) / 2, abs=1e-12)


def test_inside_the_masked_band_the_tis_form_trains_as_the_masked_form_does():
    """At one step per batch the two forms differ only where a ratio leaves [0.5, 2]: inside it, w = r."""
    trainer = torch.full((1, 3), -1.2, dtype=torch.float64, requires_grad=True)
    batch = ks.Batch(torch.zeros(1, 3, dtype=torch.long), torch.zeros(1, 3, dtype=torch.long),
                     torch.ones(1, 3, dtype=torch.bool),
                     {"advantages": torch.tensor([[1.0, -1.0, 0.5]], dtype=torch.float64),
                      "sampler_logprobs": trainer.detach() - torch.tensor([[0.3, -0.4, 0.6]], dtype=torch.float64)})
    (a,) = torch.autograd.grad(TIS.loss(trainer, batch).sum(), trainer)
    (b,) = torch.autograd.grad(ks.PolicyGradient().loss(trainer, batch).sum(), trainer)
    assert a[0].tolist() == pytest.approx(b[0].tolist(), abs=1e-15)


def test_negative_control_past_the_band_the_masked_form_drops_a_token_the_tis_form_trains_at_the_cap():
    trainer = torch.full((1, 1), -1.0, dtype=torch.float64, requires_grad=True)
    batch = ks.Batch(torch.zeros(1, 1, dtype=torch.long), torch.zeros(1, 1, dtype=torch.long),
                     torch.ones(1, 1, dtype=torch.bool),
                     {"advantages": torch.ones(1, 1, dtype=torch.float64),
                      "sampler_logprobs": torch.full((1, 1), -2.0, dtype=torch.float64)})  # r = e > 2
    (tis,) = torch.autograd.grad(TIS.loss(trainer, batch).sum(), trainer)
    (masked,) = torch.autograd.grad(ks.PolicyGradient().loss(trainer, batch).sum(), trainer)
    assert float(tis) == pytest.approx(-2.0, abs=1e-15) and float(masked) == 0.0


def test_a_non_finite_log_probability_from_the_model_is_nan_in_the_tis_form():
    lp = torch.tensor([[float("inf"), float("-inf"), float("nan"), -1.0]])
    batch = ks.Batch(torch.zeros(1, 4, dtype=torch.long), torch.zeros(1, 4, dtype=torch.long),
                     torch.ones(1, 4, dtype=torch.bool),
                     {"advantages": torch.ones(1, 4), "sampler_logprobs": torch.full((1, 4), -1.0)})
    loss = TIS.loss(lp, batch)
    assert torch.isnan(loss[0, :3]).all() and float(loss[0, 3]) == -1.0


def test_a_finite_overflowing_difference_is_clamped_and_capped_not_nan():
    lp = torch.tensor([[-0.1]], dtype=torch.float32, requires_grad=True)
    batch = ks.Batch(torch.zeros(1, 1, dtype=torch.long), torch.zeros(1, 1, dtype=torch.long),
                     torch.ones(1, 1, dtype=torch.bool),
                     {"advantages": torch.ones(1, 1), "sampler_logprobs": torch.tensor([[-100.1]])})
    loss = TIS.loss(lp, batch)
    (grad,) = torch.autograd.grad(loss.sum(), lp)
    assert float(loss) == pytest.approx(-2.0) and float(grad) == pytest.approx(-2.0)


def test_a_weight_far_below_one_is_clamped_as_the_published_trainer_clamps_it():
    """d = −30: the weight is exp(−20), not exp(−30), the trainer the form is checked against clamping d to ±20."""
    lp = torch.tensor([[-1.0]], dtype=torch.float64, requires_grad=True)
    batch = ks.Batch(torch.zeros(1, 1, dtype=torch.long), torch.zeros(1, 1, dtype=torch.long),
                     torch.ones(1, 1, dtype=torch.bool),
                     {"advantages": torch.ones(1, 1, dtype=torch.float64),
                      "sampler_logprobs": torch.tensor([[29.0]], dtype=torch.float64)})  # not a log-probability:
    # the clamp is all that is checked here, so the record need not be one
    assert float(TIS.loss(lp, batch)) == pytest.approx(-math.exp(-20.0), rel=1e-12)


@pytest.mark.parametrize("kwargs,match", [
    ({"form": "tis"}, "needs cap"),
    ({"form": "tis", "cap": 0.0}, "needs cap"),
    ({"form": "tis", "cap": -1.0}, "needs cap"),
    ({"form": "tis", "cap": float("inf")}, "needs cap"),
    ({"form": "tis", "cap": True}, "needs cap"),
    ({"form": "tis", "cap": 2.0, "low": 0.8, "high": 1.28}, "takes no ratio band"),
    ({"cap": 2.0}, "the masked form has none"),
    ({"form": "ppo", "low": 0.8, "high": 1.28, "cap": 2.0}, "the ppo form has none"),
])
def test_a_tis_form_without_a_cap_or_with_a_band_and_a_cap_elsewhere_are_refused(kwargs, match):
    with pytest.raises(ValueError, match=match):
        ks.PolicyGradient(**kwargs)


def test_the_tis_form_round_trips_through_json_and_an_older_spec_without_cap_still_loads():
    assert spec.from_spec(json.loads(json.dumps(spec.to_spec(TIS)))) == TIS
    old = {"type": "PolicyGradient", "low": 0.5, "high": 2.0, "aggregation": "token", "form": "masked"}
    assert spec.from_spec(old) == ks.PolicyGradient()


# --- the step: measured mismatch, and the gate --------------------------------------------------------------------


def _prompts(n=4, length=3, seed=1):
    return torch.randint(0, VOCAB, (n, length), generator=torch.Generator().manual_seed(seed))


def _rollout(model, skew=0.0, seed=1):
    batch = kr.sample(model, _prompts(seed=seed), max_new_tokens=6, seed=0)
    adv = torch.tensor([[1.0], [-1.0], [0.5], [-0.5]]) * batch.loss_mask.float()
    return kr.with_fields(batch, advantages=adv, sampler_logprobs=batch.fields["sampler_logprobs"] - skew)


def test_a_step_reports_the_mismatch_its_own_forward_measured(model):
    """Sampled by the model itself the record agrees with the trainer (d = 0); a record 0.3 nat low reads d = 0.3."""
    fresh = loop.step_loss(model, [_rollout(model)], [TIS])["mismatch"]["pg"]
    assert fresh["tokens"] == 24 and fresh["delta_mean"] == pytest.approx(0.0, abs=1e-5)
    assert fresh["truncated_share"] == 0.0 and fresh["mean_ratio"] == pytest.approx(1.0, abs=1e-5)
    model.zero_grad(set_to_none=True)
    skewed = loop.step_loss(model, [_rollout(model, skew=0.3)], [TIS])["mismatch"]["pg"]
    assert skewed["delta_mean"] == pytest.approx(0.3, abs=1e-5) and skewed["delta_std"] == pytest.approx(0, abs=1e-5)


def test_the_mismatch_is_the_same_however_the_step_is_split_into_micro_batches(model):
    batch = _rollout(model, skew=0.2)
    halves = [ks.Batch(batch.input_ids[i:i + 2], batch.labels[i:i + 2], batch.loss_mask[i:i + 2],
                       {k: v[i:i + 2] for k, v in batch.fields.items()}) for i in (0, 2)]
    one = loop.step_loss(model, [batch], [TIS])["mismatch"]["pg"]
    model.zero_grad(set_to_none=True)
    two = loop.step_loss(model, halves, [TIS])["mismatch"]["pg"]
    assert one["tokens"] == two["tokens"]
    for key in ("mean_ratio", "delta_mean", "delta_std", "k3"):
        assert one[key] == pytest.approx(two[key], abs=1e-12)


def test_a_weighted_policy_gradient_is_measured_and_a_step_without_one_reports_none(model):
    batch = _rollout(model)
    weighted = loop.step_loss(model, [batch], [ks.Weighted(TIS, 0.5)])["mismatch"]
    assert weighted["pg"]["tokens"] == 24 and weighted["pg"]["truncated_share"] == 0.0  # its cap is seen through
    model.zero_grad(set_to_none=True)
    assert "mismatch" not in loop.step_loss(model, [batch], [ks.CrossEntropy()])  # the output it always had


def test_a_step_inside_the_gate_trains_and_reports_its_mismatch(model):
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    run = loop.start(model, kp.Full(), "fp32", opt)
    before = [p.detach().clone() for p in model.parameters()]
    metrics = loop.step(model, run, [_rollout(model)], [TIS], opt, gate=ks.MismatchGate())
    assert run.next_step == 1 and metrics.mismatch["pg"]["tokens"] == 24
    assert any(not torch.equal(p, b) for p, b in zip(model.parameters(), before))


def test_a_step_outside_the_gate_is_refused_before_anything_moves(model):
    """A record one nat low (a sampler serving other weights): d = 1 at every token, mean ratio e, far past every
    bound. The step raises after its backward pass, and the parameters, the optimizer's state, the gradients and the
    step count are as they were."""
    opt = torch.optim.AdamW(model.parameters(), lr=0.1)
    run = loop.start(model, kp.Full(), "fp32", opt)
    before = [p.detach().clone() for p in model.parameters()]
    with pytest.raises(loop.MismatchRefused, match="refused before its update") as refused:
        loop.step(model, run, [_rollout(model, skew=1.0)], [TIS], opt, gate=ks.MismatchGate())
    assert any("|mean ratio - 1|" in f for f in refused.value.failures)
    assert any("truncated share" in f for f in refused.value.failures)
    assert refused.value.mismatch["pg"]["delta_mean"] == pytest.approx(1.0, abs=1e-5)
    assert refused.value.step == 0 and run.next_step == 0
    assert all(torch.equal(p, b) for p, b in zip(model.parameters(), before))
    assert all(p.grad is None for p in model.parameters()) and not opt.state


def test_negative_control_the_same_step_without_a_gate_trains(model):
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    run = loop.start(model, kp.Full(), "fp32", opt)
    metrics = loop.step(model, run, [_rollout(model, skew=1.0)], [TIS], opt)
    assert run.next_step == 1 and metrics.mismatch["pg"]["delta_mean"] == pytest.approx(1.0, abs=1e-5)


def test_a_gate_needs_a_policy_gradient_and_is_a_mismatch_gate(model):
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    run = loop.start(model, kp.Full(), "fp32", opt)
    with pytest.raises(ValueError, match="no signal of this step measures one"):
        loop.step(model, run, [_rollout(model)], [ks.CrossEntropy()], opt, gate=ks.MismatchGate())
    with pytest.raises(ValueError, match="MismatchGate or None"):
        loop.step(model, run, [_rollout(model)], [TIS], opt, gate={"ratio": 0.025})
    assert run.next_step == 0


# --- MismatchGate's own arithmetic, on the published per-step numbers ---------------------------------------------


def _summary(mean_ratio, delta_mean, delta_std, k3, truncated_share, tokens=100):
    return {"pg": {"tokens": tokens, "mean_ratio": mean_ratio, "delta_mean": delta_mean, "delta_std": delta_std,
                   "k3": k3, "truncated_share": truncated_share}}


STEP1 = _summary(0.998, -0.002, 0.09, 0.006, 0.001)
STEP2_DRIFT = _summary(0.995, -0.005, 0.12, 0.021, 0.002)  # k3 past 3x step 1's 0.006


def test_the_gate_tightens_to_three_times_the_first_passing_step_and_catches_later_drift():
    gate = ks.MismatchGate()
    assert gate.failures(STEP1) == []
    tight = gate.calibrated(STEP1)
    assert tight.kl == pytest.approx(0.018, abs=1e-12)  # 3 x max(|-0.002|, 0.006, floor 0.005)
    assert tight.ratio == pytest.approx(0.015, abs=1e-12)  # 3 x max(0.002, floor 0.005)
    assert tight.std == pytest.approx(0.27, abs=1e-12)  # 3 x max(0.09, floor 0.08)
    assert tight.truncated == 0.05 and tight.multiple is None
    assert tight.failures(STEP1) == []
    assert tight.failures(STEP2_DRIFT) == ["pg: kl 0.021 > 0.018"]
    assert gate.failures(STEP2_DRIFT) == []  # the untightened gate would have let it through


def test_the_gate_never_loosens_past_its_own_bounds():
    loose = _summary(1.02, 0.02, 0.30, 0.02, 0.0)
    tight = ks.MismatchGate().calibrated(loose)
    assert (tight.ratio, tight.kl, tight.std) == (0.025, 0.025, 0.35)


@pytest.mark.parametrize("summary,expected", [
    (_summary(1.03, 0.0, 0.1, 0.0, 0.0), "|mean ratio - 1| 0.03 > 0.025"),
    (_summary(1.0, -0.03, 0.1, 0.0, 0.0), "kl 0.03 > 0.025"),
    (_summary(1.0, 0.0, 0.4, 0.0, 0.0), "delta std 0.4 > 0.35"),
    (_summary(1.0, 0.0, 0.1, 0.0, 0.06), "truncated share 0.06 > 0.05"),
    (_summary(float("nan"), 0.0, 0.1, 0.0, 0.0), "|mean ratio - 1| nan > 0.025"),
])
def test_each_bound_refuses_on_its_own_and_nan_passes_none(summary, expected):
    assert ks.MismatchGate().failures(summary) == [f"pg: {expected}"]


def test_a_form_without_truncation_is_not_held_to_the_truncated_bound():
    assert ks.MismatchGate().failures(_summary(1.0, 0.0, 0.1, 0.0, None)) == []


def test_a_step_that_measured_nothing_fails_the_gate():
    assert ks.MismatchGate().failures({}) == ["no policy-gradient token was measured this step"]
    assert ks.MismatchGate().failures(_summary(None, None, None, None, None, tokens=0)) == [
        "no policy-gradient token was measured this step"]


def test_a_gate_is_calibrated_once_and_only_on_a_step_that_passed():
    with pytest.raises(ValueError, match="did not"):
        ks.MismatchGate().calibrated(_summary(1.5, 0.4, 0.1, 0.1, 0.0))
    with pytest.raises(ValueError, match="no multiple"):
        ks.MismatchGate().calibrated(STEP1).calibrated(STEP1)


@pytest.mark.parametrize("kwargs", [{"ratio": 0.0}, {"kl": -0.1}, {"std": float("nan")}, {"truncated": True},
                                    {"multiple": 0.5}, {"multiple": float("inf")}, {"floors": (0.005, 0.005)},
                                    {"floors": (0.005, 0.0, 0.08)}, {"floors": (0.005, -1.0, 0.08)}])
def test_a_gate_with_a_bound_that_nothing_or_everything_passes_is_refused(kwargs):
    with pytest.raises(ValueError, match="mismatch gate"):
        ks.MismatchGate(**kwargs)
