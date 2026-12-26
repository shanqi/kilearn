"""T0: the KL to the reference policy (signals.ReferenceKL), on the one loop."""

import math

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


def _prompts(n=8, length=4, seed=0):
    return torch.randint(0, VOCAB, (n, length), generator=torch.Generator().manual_seed(seed))


def _moved(model, seed=3, scale=0.05):
    """A LoRA whose update is not zero, so the policy and the reference differ."""
    ka.LoRA(TARGETS, rank=4, alpha=8.0).apply(model)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for m in ka.adapted_modules(model).values():
            m.lora_B.weight.copy_(torch.randn(m.lora_B.weight.shape, generator=g) * scale)
    return model


def _batch(model, seed=0):
    batch = kr.sample(model, _prompts(seed=seed), max_new_tokens=6, seed=seed)
    adv = kadv.grpo(torch.arange(8, dtype=torch.float32), torch.arange(8) // 4, batch.loss_mask)
    return kr.with_fields(batch, advantages=adv)


def _grads(model):
    return {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


def _direct_exact(model, batch):
    """KL(policy ‖ base) by hand: two forwards, the base one with every lora_B zeroed in a copy of the weights."""
    saved = {n: m.lora_B.weight.detach().clone() for n, m in ka.adapted_modules(model).items()}
    with torch.no_grad():
        for m in ka.adapted_modules(model).values():
            m.lora_B.weight.zero_()
        base = model(input_ids=batch.input_ids).logits.float()
        for n, m in ka.adapted_modules(model).items():
            m.lora_B.weight.copy_(saved[n])
    logits = model(input_ids=batch.input_ids).logits.float()
    lp, lq = F.log_softmax(logits, -1), F.log_softmax(base, -1)
    per = (lp.exp() * (lp - lq)).sum(-1)
    mask = batch.loss_mask.float()
    return (per * mask).sum() / mask.sum()


def test_disabled_gives_the_base_and_restores_the_adapter_even_on_an_exception(model):
    x = _prompts(n=2)
    base = model(input_ids=x).logits
    _moved(model)
    adapted = model(input_ids=x).logits
    assert not torch.allclose(adapted, base)
    with ka.disabled(model):
        torch.testing.assert_close(model(input_ids=x).logits, base, rtol=0, atol=0)
    torch.testing.assert_close(model(input_ids=x).logits, adapted, rtol=0, atol=0)
    with pytest.raises(RuntimeError):
        with ka.disabled(model):
            raise RuntimeError("inside")
    assert all("adapter_off" not in m.__dict__ for m in ka.adapted_modules(model).values())
    torch.testing.assert_close(model(input_ids=x).logits, adapted, rtol=0, atol=0)


def test_the_exact_form_equals_a_direct_full_vocabulary_kl_in_value_and_gradient(model):
    _moved(model)
    batch = _batch(model)
    out = loop.step_loss(model, [batch], [ks.ReferenceKL("exact")])
    via_loop = _grads(model)
    model.zero_grad(set_to_none=True)
    direct = _direct_exact(model, batch)
    direct.backward()
    assert out["loss"]["kl_ref"] == pytest.approx(float(direct), rel=1e-5, abs=1e-9)
    assert float(direct) > 0
    for n, g in _grads(model).items():
        torch.testing.assert_close(via_loop[n], g, rtol=1e-4, atol=1e-8)


def test_k3_equals_the_schulman_formula_on_the_same_tensors():
    g = torch.Generator().manual_seed(0)
    policy = -torch.rand(3, 7, generator=g) * 5
    reference = -torch.rand(3, 7, generator=g) * 5
    mask = torch.rand(3, 7, generator=g) > 0.3
    batch = ks.Batch(torch.zeros(3, 7, dtype=torch.long), torch.zeros(3, 7, dtype=torch.long), mask)
    scores = ks.Reference(policy, reference, None)
    r = (reference - policy).clamp(-10.0, 10.0)
    torch.testing.assert_close(ks.ReferenceKL("k3", clip=10.0).loss(scores, batch), r.exp() - r - 1.0)
    r = reference - policy
    torch.testing.assert_close(ks.ReferenceKL("k3").loss(scores, batch), r.exp() - r - 1.0)
    assert bool((ks.ReferenceKL("k3").loss(scores, batch) >= 0).all())


def test_the_k3_clip_binds_on_both_sides():
    """Log-ratios of -19 and +19 under clip 10 are scored at -10 and +10; the test above draws |r| <= 5, where the
    clip never binds. Without the clip, or with one side of it, k3 at +19 is e^19 - 20 instead of e^10 - 11."""
    policy = torch.tensor([[-1.0, -20.0, -1.0, -2.0]])
    reference = torch.tensor([[-20.0, -1.0, -1.5, -2.0]])  # r = -19, +19, -0.5, 0
    batch = ks.Batch(torch.zeros(1, 4, dtype=torch.long), torch.zeros(1, 4, dtype=torch.long),
                     torch.ones(1, 4, dtype=torch.bool))
    scores = ks.Reference(policy, reference, None)
    got = ks.ReferenceKL("k3", clip=10.0).loss(scores, batch)
    expected = torch.tensor([[math.exp(-10.0) + 10.0 - 1.0, math.exp(10.0) - 10.0 - 1.0,
                              math.exp(-0.5) + 0.5 - 1.0, 0.0]])
    torch.testing.assert_close(got, expected)
    unclipped = ks.ReferenceKL("k3").loss(scores, batch)  # negative control: the clip changes both ends, nothing else
    assert bool((got[0, :2] != unclipped[0, :2]).all()) and torch.equal(got[0, 2:], unclipped[0, 2:])


def test_k3_through_the_loop_equals_the_formula_with_the_base_scored_with_the_adapter_off(model):
    _moved(model)
    batch = _batch(model)
    out = loop.step_loss(model, [batch], [ks.ReferenceKL("k3")])
    policy = loop.token_logprobs(model, batch)
    with ka.disabled(model):
        reference = loop.token_logprobs(model, batch)
    r = (reference - policy).detach()
    mask = batch.loss_mask
    assert out["loss"]["kl_ref"] == pytest.approx(float((r.exp() - r - 1)[mask].mean()), rel=1e-5)


@pytest.mark.parametrize("form", ["exact", "k3"])
def test_null_form_a_fresh_adapter_is_the_reference_and_the_kl_is_zero_with_no_gradient(model, form):
    ka.LoRA(TARGETS, rank=4, alpha=8.0).apply(model)  # lora_B = 0: the policy is the base
    out = loop.step_loss(model, [_batch(model)], [ks.ReferenceKL(form)])
    assert out["loss"]["kl_ref"] == pytest.approx(0.0, abs=1e-7)
    # Exactly zero, not merely small: AdamW divides a gradient by its own running size, so any remainder here becomes
    # a step of about the learning rate on every weight (the exact form left one through log_softmax until the
    # log-ratio was detached in scoring._scores_with_reference).
    for name, g in _grads(model).items():
        assert int(torch.count_nonzero(g)) == 0, name


def test_negative_control_a_moved_adapter_gives_a_positive_kl_and_a_gradient(model):
    _moved(model)
    out = loop.step_loss(model, [_batch(model)], [ks.ReferenceKL("exact")])
    assert out["loss"]["kl_ref"] > 1e-6
    assert any(float(g.abs().max()) > 1e-8 for g in _grads(model).values())


def test_without_a_reference_signal_the_step_never_switches_adapters_off(model, monkeypatch):
    _moved(model)
    batch = _batch(model)
    calls = []
    real = ka.disabled
    monkeypatch.setattr(ka, "disabled", lambda m: calls.append(1) or real(m))
    loop.step_loss(model, [batch], [ks.PolicyGradient()])
    assert calls == []
    loop.step_loss(model, [batch], [ks.PolicyGradient(), ks.Weighted(ks.ReferenceKL("k3"), 0.04)])
    assert calls == [1]


@pytest.mark.parametrize("form", ["exact", "k3"])
def test_policy_gradient_with_a_reference_kl_one_batch_equals_two_micro_batches(model, form):
    _moved(model)
    batch = _batch(model)
    signals = [ks.PolicyGradient(), ks.Weighted(ks.ReferenceKL(form), 0.04)]
    loop.step_loss(model, [batch], signals)
    whole = _grads(model)
    model.zero_grad(set_to_none=True)
    halves = [ks.Batch(batch.input_ids[s], batch.labels[s], batch.loss_mask[s],
                       {k: v[s] for k, v in batch.fields.items()}) for s in (slice(0, 4), slice(4, 8))]
    loop.step_loss(model, halves, signals)
    for n, g in _grads(model).items():
        torch.testing.assert_close(g, whole[n], rtol=1e-5, atol=1e-8)


def test_the_kl_adds_beta_times_its_own_gradient_to_the_policy_gradient(model):
    _moved(model)
    batch = _batch(model)
    loop.step_loss(model, [batch], [ks.PolicyGradient()])
    pg = _grads(model)
    model.zero_grad(set_to_none=True)
    loop.step_loss(model, [batch], [ks.ReferenceKL("exact")])
    kl = _grads(model)
    model.zero_grad(set_to_none=True)
    loop.step_loss(model, [batch], [ks.PolicyGradient(), ks.Weighted(ks.ReferenceKL("exact"), 0.04)])
    for n, g in _grads(model).items():
        torch.testing.assert_close(g, pg[n] + 0.04 * kl[n], rtol=1e-4, atol=1e-8)


@pytest.mark.parametrize("kwargs", [{"form": "forward"}, {"form": "exact", "clip": 10.0}, {"form": "k3", "clip": 0.0},
                                    {"form": "k3", "clip": math.inf}, {"form": "k3", "aggregation": "sum"}])
def test_a_bad_reference_kl_is_refused(kwargs):
    with pytest.raises(ValueError):
        ks.ReferenceKL(**kwargs)
