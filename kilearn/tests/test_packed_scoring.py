"""Packed isolation must hold through teacher scoring and optimizer updates, too."""

import dataclasses

import pytest
import torch

from kilearn import adapters as ka
from kilearn import advantages, loop, model as km, onboard, params as kp, rollout, signals as ks
from kilearn.cli import onboard as onboard_cli

pytestmark = pytest.mark.t0


@pytest.fixture
def gemma(tmp_path):
    onboard_cli.write_shrunk("gemma-4-12b", tmp_path)
    return km.build(onboard.resolve(tmp_path)[2], seed=0)


def _batch(first_seed=1):
    first = torch.randint(0, 256, (1, 6), generator=torch.Generator().manual_seed(first_seed))
    second = torch.randint(0, 256, (1, 8), generator=torch.Generator().manual_seed(2))
    ids = torch.cat([first, second], 1)
    labels = torch.cat([first.roll(-1, 1), second.roll(-1, 1)], 1)
    mask = torch.ones_like(ids, dtype=torch.bool)
    mask[:, [5, 13]] = False
    return ks.Batch(ids, labels, mask, {"segment_ids": torch.tensor([[0] * 6 + [1] * 8])})


@pytest.mark.parametrize("score", [loop.token_logprobs, rollout.logprobs_of])
def test_every_public_scorer_isolates_packed_text_and_matches_running_alone(gemma, score):
    gemma.eval()
    batch = _batch()
    alone = ks.Batch(batch.input_ids[:, 6:], batch.labels[:, 6:], batch.loss_mask[:, 6:])
    a, b = score(gemma, batch), score(gemma, _batch(3))
    assert torch.equal(a[:, 6:], b[:, 6:])
    torch.testing.assert_close(a[:, 6:], score(gemma, alone), rtol=0, atol=1e-4)


@pytest.mark.parametrize("score", [loop.token_logprobs, rollout.logprobs_of])
def test_public_scorers_refuse_uncertified_packing_before_forward(model, score):
    calls = []
    handle = model.register_forward_pre_hook(lambda *args: calls.append(True))
    try:
        with pytest.raises(ValueError, match="does not certify segment isolation"):
            score(model, _batch())
    finally:
        handle.remove()
    assert calls == []


def test_teacher_scoring_restores_mode_on_invalid_segments(gemma):
    gemma.train()
    batch = _batch()
    bad = torch.tensor([[0, 1, 0] + [1] * 11])
    with pytest.raises(ValueError, match="contiguous"):
        rollout.logprobs_of(gemma, dataclasses.replace(batch, fields={"segment_ids": bad}))
    assert gemma.training


def _opd_step(model, first_seed):
    teacher = km.build(model.config, seed=5)
    batch = _batch(first_seed)
    sampler_lp = rollout.logprobs_of(model, batch)
    teacher_lp = rollout.logprobs_of(teacher, batch)
    # Train only the second segment, using teacher targets produced by the public scoring API.
    mask = batch.loss_mask & (batch.fields["segment_ids"] == 1)
    batch = rollout.with_fields(dataclasses.replace(batch, loss_mask=mask), sampler_logprobs=sampler_lp,
                               advantages=advantages.opd(sampler_lp, teacher_lp, mask))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0)
    run = loop.start(model, kp.Full(), "fp32", opt)
    metrics = loop.step(model, run, [batch], [ks.PolicyGradient()], opt)
    return {n: p.detach().clone() for n, p in model.named_parameters()}, metrics


def test_packed_teacher_targets_and_public_opd_update_ignore_other_persons_text(gemma):
    before = {n: p.detach().clone() for n, p in gemma.named_parameters()}
    first, m1 = _opd_step(gemma, 1)
    other, m2 = _opd_step(km.build(gemma.config, seed=0), 3)
    assert any(not torch.equal(before[n], p) for n, p in first.items())
    assert all(torch.equal(p, other[n]) for n, p in first.items())
    assert m1.loss == m2.loss and m1.grad_norm == m2.grad_norm and m1.grad_norm > 0


def test_public_teacher_and_trainer_scoring_share_bank_routing(gemma):
    bank = ka.Bank(("q_proj", "v_proj"), (ka.Slot(2, 4, 1), ka.Slot(2, 4, 2)))
    bank.apply(gemma)
    batch = rollout.with_fields(_batch(), adapter_id=torch.tensor([[1] * 6 + [2] * 8]))
    opt = torch.optim.AdamW([p for p in gemma.parameters() if p.requires_grad], lr=1e-2)
    loop.train(gemma, bank, iter([batch]), [ks.CrossEntropy()], "fp32", optimizer=opt, steps=1)
    assert all(any(torch.count_nonzero(m.lora_B[k]) for m in ka.bank_modules(gemma).values()) for k in (0, 1))
    gemma.eval()
    teacher_lp = rollout.logprobs_of(gemma, batch, params=bank)
    trainer_lp = loop.token_logprobs(gemma, batch, params=bank)
    assert torch.equal(teacher_lp, trainer_lp)
    bare = rollout.with_fields(batch, adapter_id=torch.zeros_like(batch.fields["adapter_id"]))
    swapped = rollout.with_fields(batch, adapter_id=3 - batch.fields["adapter_id"])
    assert not torch.equal(teacher_lp, rollout.logprobs_of(gemma, bare, params=bank))
    assert not torch.equal(teacher_lp, rollout.logprobs_of(gemma, swapped, params=bank))
    changed = rollout.with_fields(_batch(3), adapter_id=batch.fields["adapter_id"])
    assert torch.equal(teacher_lp[:, 6:], rollout.logprobs_of(gemma, changed, params=bank)[:, 6:])
    assert all(m.adapter_id is None for m in ka.bank_modules(gemma).values())
