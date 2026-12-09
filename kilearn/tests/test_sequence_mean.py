"""T0: the "sequence" aggregation and std-scaled GRPO advantages, against the per-sequence formulas they stand for.

The original GRPO, and trainers written after it, average each sequence's token losses first and then average over
sequences, and divide a group's advantages by its standard deviation. kilearn's default stays Dr.GRPO (token or
constant aggregation, no division); these options let a run reproduce the other form exactly."""

import pytest
import torch
import torch.nn.functional as F

from kilearn import adapters as ka
from kilearn import advantages as kadv
from kilearn import loop
from kilearn import rollout as kr
from kilearn import signals as ks

from kilearn.testing import VOCAB

pytestmark = pytest.mark.t0

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "out_proj", "gate_proj", "up_proj", "down_proj")


def _moved(model, seed=3, scale=0.05):
    ka.LoRA(TARGETS, rank=4, alpha=8.0).apply(model)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for m in ka.adapted_modules(model).values():
            m.lora_B.weight.copy_(torch.randn(m.lora_B.weight.shape, generator=g) * scale)
    return model


def _sampled(model, seed=0):
    """Eight samples of uneven length: the mask of each row is cut at its own place, so sequence and token means
    differ."""
    prompts = torch.randint(0, VOCAB, (8, 4), generator=torch.Generator().manual_seed(seed))
    batch = kr.sample(model, prompts, max_new_tokens=8, seed=seed)
    mask = batch.loss_mask.clone()
    for row in range(8):
        on = mask[row].nonzero().flatten()
        mask[row, on[1 + row % 6:]] = False
    return ks.Batch(batch.input_ids, batch.labels, mask, dict(batch.fields))


def _grads(model):
    return {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


def _per_sequence_grpo(model, batch, adv_per_row, beta):
    """Loss as a per-sequence GRPO trainer writes it: for each sequence, -adv * mean log p + beta * mean k3 (log-ratio
    clamped to [-10, 10]), the sum divided by the number of sequences."""
    logits = model(input_ids=batch.input_ids).logits.float()
    lp = F.log_softmax(logits, -1).gather(-1, batch.labels.unsqueeze(-1)).squeeze(-1)
    with torch.no_grad(), ka.disabled(model):
        ref = F.log_softmax(model(input_ids=batch.input_ids).logits.float(), -1)
        ref = ref.gather(-1, batch.labels.unsqueeze(-1)).squeeze(-1)
    n = batch.input_ids.shape[0]
    total = lp.new_zeros(())
    for row in range(n):
        m = batch.loss_mask[row]
        tok = lp[row][m]
        r = (ref[row][m] - tok).clamp(-10.0, 10.0)
        total = total + (-(adv_per_row[row] * tok.mean()) + beta * (r.exp() - r - 1.0).mean()) / n
    return total


def test_std_scaled_advantages_are_r_minus_mean_over_population_std_plus_eps():
    rewards = torch.tensor([1.0, 0.0, 0.5, 0.5, 2.0, 2.0, 2.0, 2.0])
    groups = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
    mask = torch.ones(8, 3, dtype=torch.bool)
    adv = kadv.grpo(rewards, groups, mask, scale="std")[:, 0]
    r = rewards[:4]
    expected = (r - r.mean()) / (r.std(unbiased=False) + 1e-6)
    torch.testing.assert_close(adv[:4], expected)
    assert torch.count_nonzero(adv[4:]) == 0  # an equal group gets exactly zero, as before
    torch.testing.assert_close(kadv.grpo(rewards, groups, mask)[:, 0][:4], r - r.mean())  # the default: Dr.GRPO
    with pytest.raises(ValueError):
        kadv.grpo(rewards, groups, mask, scale="max")


def test_sequence_aggregation_with_std_advantages_and_k3_equals_the_per_sequence_grpo_gradient(model):
    _moved(model)
    batch = _sampled(model)
    rewards = torch.tensor([1.0, 0.0, 0.5, 0.25, 0.0, 1.0, 1.0, 0.0])
    groups = torch.arange(8) // 4
    adv = kadv.grpo(rewards, groups, batch.loss_mask, scale="std")
    batch = kr.with_fields(batch, advantages=adv)
    signals = [ks.PolicyGradient(aggregation="sequence"),
               ks.Weighted(ks.ReferenceKL("k3", clip=10.0, aggregation="sequence"), 0.04)]
    loop.step_loss(model, [batch], signals)
    ours = _grads(model)
    model.zero_grad(set_to_none=True)
    _per_sequence_grpo(model, batch, adv.sum(1) / batch.loss_mask.sum(1), 0.04).backward()
    for n, g in _grads(model).items():
        torch.testing.assert_close(ours[n], g, rtol=1e-4, atol=1e-9)


def test_negative_control_token_aggregation_differs_from_the_per_sequence_gradient(model):
    _moved(model)
    batch = _sampled(model)
    adv = kadv.grpo(torch.tensor([1.0, 0.0, 0.5, 0.25, 0.0, 1.0, 1.0, 0.0]), torch.arange(8) // 4, batch.loss_mask,
                    scale="std")
    batch = kr.with_fields(batch, advantages=adv)
    loop.step_loss(model, [batch], [ks.PolicyGradient()])
    ours = _grads(model)
    model.zero_grad(set_to_none=True)
    _per_sequence_grpo(model, batch, adv.sum(1) / batch.loss_mask.sum(1), 0.0).backward()
    assert any(not torch.allclose(ours[n], g, rtol=1e-3, atol=1e-7) for n, g in _grads(model).items())


def test_sequence_cross_entropy_is_the_mean_of_each_examples_token_mean(model):
    _moved(model)
    batch = _sampled(model)
    out = loop.step_loss(model, [batch], [ks.CrossEntropy("sequence")])
    ours = _grads(model)
    model.zero_grad(set_to_none=True)
    logits = model(input_ids=batch.input_ids).logits.float()
    per_row = [F.cross_entropy(logits[row][batch.loss_mask[row]], batch.labels[row][batch.loss_mask[row]])
               for row in range(8)]
    direct = torch.stack(per_row).mean()
    direct.backward()
    assert out["loss"]["ce"] == pytest.approx(float(direct), rel=1e-5)
    for n, g in _grads(model).items():
        torch.testing.assert_close(ours[n], g, rtol=1e-4, atol=1e-9)


@pytest.mark.parametrize("signal", [ks.CrossEntropy("sequence"), ks.PolicyGradient(aggregation="sequence"),
                                    ks.ReferenceKL("exact", aggregation="sequence")])
def test_sequence_aggregation_is_the_same_over_any_micro_batch_split(model, signal):
    _moved(model)
    batch = _sampled(model)
    adv = kadv.grpo(torch.arange(8, dtype=torch.float32), torch.arange(8) // 4, batch.loss_mask)
    batch = kr.with_fields(batch, advantages=adv)
    loop.step_loss(model, [batch], [signal])
    whole = _grads(model)
    model.zero_grad(set_to_none=True)
    parts = [ks.Batch(batch.input_ids[s], batch.labels[s], batch.loss_mask[s],
                      {k: v[s] for k, v in batch.fields.items()}) for s in (slice(0, 3), slice(3, 8))]
    loop.step_loss(model, parts, [signal])
    for n, g in _grads(model).items():
        torch.testing.assert_close(g, whole[n], rtol=1e-5, atol=1e-8)


def test_sequence_weights_split_a_packed_row_by_segment():
    mask = torch.tensor([[True, True, False, True, True, True, False]])
    segments = torch.tensor([[0, 0, 0, 1, 1, 1, 2]])
    batch = ks.Batch(torch.zeros(1, 7, dtype=torch.long), torch.zeros(1, 7, dtype=torch.long), mask,
                     {"segment_ids": segments})
    torch.testing.assert_close(ks.sequence_weights(batch),
                               torch.tensor([[0.5, 0.5, 0.0, 1 / 3, 1 / 3, 1 / 3, 0.0]]))


def test_cross_entropy_by_default_is_the_token_mean_it_always_was_and_refuses_constant():
    assert ks.CrossEntropy() == ks.CrossEntropy("token")
    with pytest.raises(ValueError):
        ks.CrossEntropy("constant")
