"""T0: a reference KL against the adapter as the run began (ReferenceKL(against="start"), adapters.snapshot/at)."""

import pytest
import torch
import torch.nn.functional as F

from kilearn import adapters as ka
from kilearn import advantages as kadv
from kilearn import loop
from kilearn import model as km
from kilearn import rollout as kr
from kilearn import signals as ks
from kilearn import spec

from kilearn.testing import VOCAB

pytestmark = pytest.mark.t0

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "out_proj", "gate_proj", "up_proj", "down_proj")


def _prompts(n=8, length=4, seed=0):
    return torch.randint(0, VOCAB, (n, length), generator=torch.Generator().manual_seed(seed))


def _move(model, seed=3, scale=0.05):
    """Add a random step to every lora_B, so the adapter is somewhere else than it was."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for m in ka.adapted_modules(model).values():
            m.lora_B.weight.add_(torch.randn(m.lora_B.weight.shape, generator=g) * scale)


def _trained(model):
    """A LoRA that is not fresh (lora_B != 0): the adapter a run starts from when it continues a trained one."""
    ka.LoRA(TARGETS, rank=4, alpha=8.0).apply(model)
    _move(model)
    return model


def _batch(model, seed=0):
    batch = kr.sample(model, _prompts(seed=seed), max_new_tokens=6, seed=seed)
    adv = kadv.grpo(torch.arange(8, dtype=torch.float32), torch.arange(8) // 4, batch.loss_mask)
    return kr.with_fields(batch, advantages=adv)


def _grads(model):
    return {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


def _lora(model):
    return {n: t.detach().clone() for n, t in ka._lora_tensors(model).items()}


def test_at_gives_the_snapshot_bit_for_bit_and_puts_the_policy_back_even_on_an_exception(model):
    _trained(model)
    x = _prompts(n=2)
    snap = ka.snapshot(model)
    at_start = model(input_ids=x).logits
    _move(model, seed=7)
    moved, tensors = model(input_ids=x).logits, _lora(model)
    assert not torch.allclose(moved, at_start)
    with ka.at(model, snap):
        torch.testing.assert_close(model(input_ids=x).logits, at_start, rtol=0, atol=0)
    assert all(torch.equal(tensors[n], t) for n, t in _lora(model).items())
    torch.testing.assert_close(model(input_ids=x).logits, moved, rtol=0, atol=0)
    with pytest.raises(RuntimeError):
        with ka.at(model, snap):
            raise RuntimeError("inside")
    assert all(torch.equal(tensors[n], t) for n, t in _lora(model).items())


def test_a_snapshot_is_a_copy_and_does_not_follow_the_adapter(model):
    _trained(model)
    snap = ka.snapshot(model)
    before = {n: t.clone() for n, t in snap.items()}
    _move(model, seed=7)
    assert all(torch.equal(before[n], t) for n, t in snap.items())
    assert any(not torch.equal(snap[n], t) for n, t in _lora(model).items())


def test_a_snapshot_of_another_adapter_is_refused_and_the_model_is_left_as_it_was(config, model):
    _trained(model)
    tensors = _lora(model)
    other = km.build(config, dtype=torch.float32, seed=0)
    ka.LoRA(TARGETS, rank=8, alpha=16.0).apply(other)
    with pytest.raises(ValueError, match="snapshot"):
        with ka.at(model, ka.snapshot(other)):
            pass
    snap = ka.snapshot(model)
    missing = dict(list(snap.items())[1:])
    with pytest.raises(ValueError, match="missing"):
        with ka.at(model, missing):
            pass
    half = {n: t.half() for n, t in snap.items()}
    with pytest.raises(ValueError):
        with ka.at(model, half):
            pass
    assert all(torch.equal(tensors[n], t) for n, t in _lora(model).items())


def test_a_model_without_an_adapter_or_with_a_bank_has_no_snapshot(config, model):
    with pytest.raises(ValueError, match="no LoRA"):
        ka.snapshot(model)
    banked = km.build(config, dtype=torch.float32, seed=0)
    slots = (ka.Slot(rank=4, alpha=8.0, seed=1), ka.Slot(rank=2, alpha=4.0, seed=2))
    ka.Bank(("q_proj", "v_proj"), slots).apply(banked)
    with pytest.raises(ValueError, match="bank"):
        ka.snapshot(banked)


@pytest.mark.parametrize("form", ["exact", "k3"])
def test_null_form_from_a_trained_adapter_the_kl_to_its_start_is_zero_with_no_gradient(model, form):
    """The run starts from a trained adapter: against its start the KL is exactly zero and gives no gradient at all,
    so the first steps are the policy gradient alone (AdamW would turn any remainder into a step on every weight)."""
    _trained(model)
    batch = _batch(model)
    out = loop.step_loss(model, [batch], [ks.ReferenceKL(form, against="start")], start=ka.snapshot(model))
    assert out["loss"]["kl_ref"] == 0.0
    grads = _grads(model)
    assert grads and all(int(torch.count_nonzero(g)) == 0 for g in grads.values())


@pytest.mark.parametrize("form", ["exact", "k3"])
def test_negative_control_against_the_base_the_same_trained_adapter_is_pulled_back(model, form):
    _trained(model)
    batch = _batch(model)
    out = loop.step_loss(model, [batch], [ks.ReferenceKL(form)], start=ka.snapshot(model))
    assert out["loss"]["kl_ref"] > 1e-6
    assert any(float(g.abs().max()) > 1e-8 for g in _grads(model).values())


def test_after_the_adapter_moves_the_kl_is_the_direct_full_vocabulary_kl_to_the_start(model):
    _trained(model)
    snap = ka.snapshot(model)
    batch = _batch(model)  # sampled at the start, as a run's first round is
    with torch.no_grad():
        start_logits = model(input_ids=batch.input_ids).logits.float()
    _move(model, seed=7)
    out = loop.step_loss(model, [batch], [ks.ReferenceKL("exact", against="start")], start=snap)
    via_loop = _grads(model)
    model.zero_grad(set_to_none=True)
    lp, lq = F.log_softmax(model(input_ids=batch.input_ids).logits.float(), -1), F.log_softmax(start_logits, -1)
    mask = batch.loss_mask.float()
    direct = ((lp.exp() * (lp - lq)).sum(-1) * mask).sum() / mask.sum()
    direct.backward()
    assert float(direct) > 1e-6
    assert out["loss"]["kl_ref"] == pytest.approx(float(direct), rel=1e-5, abs=1e-9)
    for n, g in _grads(model).items():
        torch.testing.assert_close(via_loop[n], g, rtol=1e-4, atol=1e-8)


def test_k3_against_the_start_is_the_formula_with_the_start_scored_from_the_snapshot(model):
    _trained(model)
    snap = ka.snapshot(model)
    batch = _batch(model)
    with torch.no_grad():
        reference = loop.token_logprobs(model, batch)
    _move(model, seed=7)
    out = loop.step_loss(model, [batch], [ks.ReferenceKL("k3", against="start")], start=snap)
    with torch.no_grad():
        policy = loop.token_logprobs(model, batch)
    r = reference - policy
    assert out["loss"]["kl_ref"] == pytest.approx(float((r.exp() - r - 1)[batch.loss_mask].mean()), rel=1e-5)


def test_with_the_policy_gradient_one_batch_equals_two_micro_batches(model):
    _trained(model)
    snap = ka.snapshot(model)
    batch = _batch(model)
    _move(model, seed=7)
    signals = [ks.PolicyGradient(), ks.Weighted(ks.ReferenceKL("exact", against="start"), 0.04)]
    loop.step_loss(model, [batch], signals, start=snap)
    whole = _grads(model)
    model.zero_grad(set_to_none=True)
    halves = [ks.Batch(batch.input_ids[s], batch.labels[s], batch.loss_mask[s],
                       {k: v[s] for k, v in batch.fields.items()}) for s in (slice(0, 4), slice(4, 8))]
    loop.step_loss(model, halves, signals, start=snap)
    for n, g in _grads(model).items():
        torch.testing.assert_close(g, whole[n], rtol=1e-5, atol=1e-8)


def test_against_the_start_without_one_is_refused_before_any_forward(model, monkeypatch):
    _trained(model)
    batch = _batch(model)
    calls = []
    monkeypatch.setattr(model, "forward", lambda *a, **k: calls.append(1))
    for signal in (ks.ReferenceKL("exact", against="start"), ks.Weighted(ks.ReferenceKL("k3", against="start"), 0.04)):
        with pytest.raises(ValueError, match="start"):
            loop.step_loss(model, [batch], [ks.PolicyGradient(), signal])
    assert calls == []


def test_the_step_reads_the_start_the_run_carries(model):
    _trained(model)
    params = ka.LoRA(TARGETS, rank=4, alpha=8.0)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    run = loop.start(model, params, "fp32", optimizer)
    assert run.reference_start is None
    batch = _batch(model)
    signal = [ks.ReferenceKL("exact", against="start")]
    with pytest.raises(ValueError, match="start"):
        loop.step(model, run, [batch], signal, optimizer)
    run.reference_start = ka.snapshot(model)
    first = loop.step(model, run, [batch], [ks.PolicyGradient(), ks.Weighted(signal[0], 0.04)], optimizer)
    assert first.loss["kl_ref"] == 0.0
    second = loop.step(model, run, [batch], signal, optimizer)
    assert second.loss["kl_ref"] > 0  # the first step moved the adapter away from where the run began


def test_against_is_base_or_start_and_survives_the_spec():
    with pytest.raises(ValueError, match="against"):
        ks.ReferenceKL(against="init")
    for signal in (ks.ReferenceKL(), ks.ReferenceKL("k3", clip=10.0, against="start"),
                   ks.Weighted(ks.ReferenceKL(against="start"), 0.04)):
        assert spec.from_spec(spec.to_spec(signal)) == signal
    assert ks.ReferenceKL().against == "base"
    assert ks.Weighted(ks.ReferenceKL(against="start"), 0.04).against == "start"
