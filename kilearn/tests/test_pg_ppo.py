"""PolicyGradient(form="ppo"): the clipped surrogate −min(r·A, clip(r, low, high)·A) beside the default masked form."""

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

PPO = ks.PolicyGradient(form="ppo", low=0.80, high=1.28)

# Six tokens through every branch at the range [0.80, 1.28] (the numbers of a published closed-form check):
#   0: A=+1, r=1.25 inside            -> trains     3: A=-1, r=0.85 inside            -> trains
#   1: A=+1, r=1.35 above, A favours  -> no grad    4: A=-1, r=0.75 below, A favours  -> no grad
#   2: A=+1, r=0.70 below, unclipped  -> trains     5: A=-1, r=1.35 above, unclipped  -> trains
RATIOS = [1.25, 1.35, 0.70, 0.85, 0.75, 1.35]
ADVANTAGES = [1.0, 1.0, 1.0, -1.0, -1.0, -1.0]
# d loss / d log p at each token, the loss averaged over the 6 tokens: −r·A/6 where the token trains, else 0
CLOSED_FORM = [-1.25 / 6, 0.0, -0.70 / 6, 0.85 / 6, 0.0, 1.35 / 6]


def _six(signal, ratios=RATIOS, dtype=torch.float64):
    old = torch.full((1, len(ratios)), -1.0, dtype=dtype)
    cur = (old + torch.log(torch.tensor([ratios], dtype=dtype))).requires_grad_(True)
    batch = ks.Batch(torch.zeros(1, len(ratios), dtype=torch.long), torch.zeros(1, len(ratios), dtype=torch.long),
                     torch.ones(1, len(ratios), dtype=torch.bool),
                     {"advantages": torch.tensor([ADVANTAGES], dtype=dtype), "sampler_logprobs": old})
    loss = signal.loss(cur, batch).sum() / len(ratios)
    (grad,) = torch.autograd.grad(loss, cur)
    return loss, grad[0], signal.excluded(cur, batch)[0], cur, batch


def test_the_clipped_surrogate_matches_the_closed_form_on_every_branch():
    loss, grad, excluded, _, _ = _six(PPO)
    assert grad.tolist() == pytest.approx(CLOSED_FORM, abs=1e-15)
    assert excluded.tolist() == [False, True, False, False, True, False]  # exactly the tokens without a gradient
    # value: −mean of min(r·A, clip(r)·A) = −(1.25 + 1.28 + 0.70 − 0.85 − 0.80 − 1.35)/6
    assert float(loss) == pytest.approx(-(1.25 + 1.28 + 0.70 - 0.85 - 0.80 - 1.35) / 6, abs=1e-15)


def test_the_closed_form_gradient_agrees_with_finite_differences():
    _, grad, _, cur, batch = _six(PPO)
    eps = 1e-6
    for i in range(cur.shape[1]):
        bump = torch.zeros_like(cur)
        bump[0, i] = eps
        up = PPO.loss((cur + bump).detach(), batch).sum() / 6
        down = PPO.loss((cur - bump).detach(), batch).sum() / 6
        assert float(grad[i]) == pytest.approx(float(up - down) / (2 * eps), abs=1e-8)


def test_negative_control_the_masked_form_trains_the_two_tokens_the_clip_stops():
    """The default form keeps r = 1.35 and 0.75 (inside [0.5, 2]) and trains them, so the forms differ exactly there."""
    _, grad, excluded, _, _ = _six(ks.PolicyGradient())
    assert grad[1] != 0 and grad[4] != 0 and not excluded.any()
    assert grad[[0, 2, 3, 5]].tolist() == pytest.approx([CLOSED_FORM[i] for i in (0, 2, 3, 5)], abs=1e-15)


def test_a_reply_and_a_long_script_get_the_same_per_token_gradient_under_token_aggregation():
    """Token aggregation divides by the step's tokens, not each sequence's: a 25-token reply and a 500-token
    script at ratio 1 and A = 1 both give −1/525 per token."""
    lp = torch.full((2, 500), -0.5, dtype=torch.float64, requires_grad=True)
    mask = torch.zeros(2, 500, dtype=torch.bool)
    mask[0, :25] = True
    mask[1, :] = True
    batch = ks.Batch(torch.zeros(2, 500, dtype=torch.long), torch.zeros(2, 500, dtype=torch.long), mask,
                     {"advantages": torch.ones(2, 500, dtype=torch.float64),
                      "sampler_logprobs": torch.full((2, 500), -0.5, dtype=torch.float64)})
    weight = PPO.weight(batch)
    loss = (PPO.loss(lp, batch) * weight).sum() / weight.sum()
    (grad,) = torch.autograd.grad(loss, lp)
    assert float(grad[0, 0]) == float(grad[1, 0]) == pytest.approx(-1 / 525, abs=1e-15)


def _prompts(n=4, length=3, seed=1):
    return torch.randint(0, VOCAB, (n, length), generator=torch.Generator().manual_seed(seed))


def _grads(model):
    return [p.grad.detach().clone() for p in model.parameters() if p.grad is not None]


def test_on_fresh_samples_the_ppo_form_equals_the_masked_form_exactly(model):
    """At ratio 1 every token is inside both ranges, and both losses are −A·r: same loss, same gradient, bit for bit."""
    batch = kr.sample(model, _prompts(), max_new_tokens=6, seed=0)
    adv = torch.tensor([[1.0], [-1.0], [0.5], [-0.5]]) * batch.loss_mask.float()
    batch = kr.with_fields(batch, advantages=adv)
    a = loop.step_loss(model, [batch], [ks.PolicyGradient()])
    ga = _grads(model)
    model.zero_grad(set_to_none=True)
    b = loop.step_loss(model, [batch], [ks.PolicyGradient(form="ppo", low=0.8, high=1.28)])
    gb = _grads(model)
    assert a["loss"]["pg"] == b["loss"]["pg"] and a["masked"] == b["masked"] == {"pg": 0.0}
    assert len(ga) == len(gb) > 0 and all(torch.equal(x, y) for x, y in zip(ga, gb))


def test_the_step_counts_the_weight_the_clip_stopped(model):
    """Rows with A > 0 whose record is 1 nat low (r = e > 1.28) are clipped: exactly their tokens are counted as
    masked. Rows with A < 0 at the same skew are not (the unclipped term is the smaller), and train."""
    batch = kr.sample(model, _prompts(4, 3, seed=2), max_new_tokens=6, seed=0)
    adv = torch.tensor([[1.0], [-1.0], [1.0], [-1.0]]) * batch.loss_mask.float()
    skewed = kr.with_fields(batch, sampler_logprobs=batch.fields["sampler_logprobs"] - 1.0, advantages=adv)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    metrics = loop.step(model, loop.start(model, kp.Full(), "fp32", opt), [skewed], [PPO], opt)
    assert metrics.masked == {"pg": float(batch.loss_mask[[0, 2]].sum())} and metrics.weight == {"pg": 24.0}


def test_a_non_finite_log_ratio_from_the_model_is_nan_in_the_ppo_form():
    """A clamp alone would turn +inf into a quietly clipped token; it must reach the loop's quarantine as NaN."""
    lp = torch.tensor([[float("inf"), float("-inf"), float("nan"), -1.0]])
    batch = ks.Batch(torch.zeros(1, 4, dtype=torch.long), torch.zeros(1, 4, dtype=torch.long),
                     torch.ones(1, 4, dtype=torch.bool),
                     {"advantages": torch.ones(1, 4), "sampler_logprobs": torch.full((1, 4), -1.0)})
    loss = PPO.loss(lp, batch)
    assert torch.isnan(loss[0, :3]).all() and float(loss[0, 3]) == -1.0


def test_a_finite_overflowing_ratio_is_clamped_and_clipped_not_nan():
    """r = e^100 with A > 0: the clamp keeps exp() finite, the clip takes the bound, and there is no gradient."""
    lp = torch.tensor([[-0.1]], dtype=torch.float32, requires_grad=True)
    batch = ks.Batch(torch.zeros(1, 1, dtype=torch.long), torch.zeros(1, 1, dtype=torch.long),
                     torch.ones(1, 1, dtype=torch.bool),
                     {"advantages": torch.ones(1, 1), "sampler_logprobs": torch.tensor([[-100.1]])})
    loss = PPO.loss(lp, batch)
    (grad,) = torch.autograd.grad(loss.sum(), lp)
    assert float(loss) == pytest.approx(-1.28) and float(grad) == 0.0 and bool(PPO.excluded(lp, batch).all())


@pytest.mark.parametrize("low,high", [(1.1, 1.5), (0.5, 0.9), (1.0, 1.0)])
def test_a_ppo_range_without_ratio_one_is_refused(low, high):
    with pytest.raises(ValueError, match="must hold 1"):
        ks.PolicyGradient(form="ppo", low=low, high=high)


def test_an_unknown_form_is_refused_and_the_default_is_unchanged():
    with pytest.raises(ValueError, match="form must be one of"):
        ks.PolicyGradient(form="clip")
    assert ks.PolicyGradient().form == "masked" and ks.PolicyGradient(low=1.1, high=1.5).form == "masked"


def test_the_ppo_form_round_trips_through_json():
    assert spec.from_spec(json.loads(json.dumps(spec.to_spec(PPO)))) == PPO
    assert math.isclose(spec.from_spec(spec.to_spec(PPO)).high, 1.28)
