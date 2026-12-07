"""Precision contexts must preserve model ownership and enforce their declared compute dtype."""

import copy
from types import SimpleNamespace

import pytest
import torch

from kilearn import loop
from kilearn import onboard
from kilearn import params as kp
from kilearn import rollout
from kilearn import signals as ks

pytestmark = pytest.mark.t0


def _batch():
    ids = torch.randint(0, 256, (2, 9), generator=torch.Generator().manual_seed(17))
    return ks.Batch(ids[:, :-1], ids[:, 1:], torch.ones(2, 8, dtype=torch.bool))


def _step(model, precision):
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    run = loop.start(model, kp.Full(), precision, opt)
    return loop.step(model, run, [_batch()], [ks.CrossEntropy()], opt)


@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_a_teacher_copied_after_bf16_training_is_independent_during_rollout(model, precision):
    _step(model, "bf16")
    teacher = copy.deepcopy(model)
    batch = _batch()
    before = rollout.logprobs_of(teacher, batch, precision=precision)
    sample_before = rollout.sample(teacher, batch.input_ids[:, :3], 3, seed=7)
    with torch.no_grad():
        model.model.layers[0].linear_attn.in_proj_qkv.weight.add_(0.25)
    assert not torch.equal(rollout.logprobs_of(model, batch, precision=precision), before), "the original must change"
    assert torch.equal(rollout.logprobs_of(teacher, batch, precision=precision), before)
    sample_after = rollout.sample(teacher, batch.input_ids[:, :3], 3, seed=7)
    assert torch.equal(sample_after.input_ids, sample_before.input_ids)
    assert torch.equal(sample_after.fields["sampler_logprobs"], sample_before.fields["sampler_logprobs"])


def test_backward_through_a_copy_updates_only_its_own_recurrent_parameters(model):
    _step(model, "bf16")
    model.zero_grad(set_to_none=True)
    copied = copy.deepcopy(model)
    original_state = {n: p.detach().clone() for n, p in model.named_parameters()}
    _step(copied, "bf16")
    assert all(p.grad is None for p in model.parameters())
    for layer in copied.model.layers[:3]:
        assert all(p.grad is not None for p in layer.linear_attn.parameters())
        assert any(torch.count_nonzero(p.grad) for p in layer.linear_attn.parameters())
    assert all(torch.equal(p, original_state[n]) for n, p in model.named_parameters())
    assert any(not torch.equal(p, original_state[n]) for n, p in copied.named_parameters()
               if ".linear_attn." in n)


def test_repeated_compute_and_copies_preserve_a_declared_linear_island():
    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 2))
    x = torch.randn(3, 4, generator=torch.Generator().manual_seed(31))
    with torch.no_grad():
        reference = model(x)
        for _ in range(3):
            with kp.compute("bf16", model, ("Linear",)):
                assert torch.equal(model(x), reference)
            model = copy.deepcopy(model)
    model.zero_grad(set_to_none=True)
    with kp.compute("bf16", model, ("Linear",)):
        model(x).sum().backward()
    assert all(p.grad is not None and torch.count_nonzero(p.grad) for p in model.parameters())


def test_parameterless_fp32_islands_remain_copy_safe_under_bf16():
    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.ReLU())
    x = torch.randn(3, 4, generator=torch.Generator().manual_seed(9))
    with kp.compute("bf16", model, ("ReLU",)):
        expected = model(x).detach()
    assert expected.dtype == torch.float32
    copied = copy.deepcopy(model)
    with kp.compute("bf16", copied, ("ReLU",)):
        actual = copied(x)
        assert torch.equal(actual, expected)
        # Keyword-only tensor inputs must provide the device, too.
        assert torch.equal(copied[1](input=x.bfloat16()), x.bfloat16().float().relu())
    actual.sum().backward()
    assert all(p.grad is None for p in model.parameters())
    assert all(p.grad is not None and torch.count_nonzero(p.grad) for p in copied.parameters())


def test_public_fp32_step_overrides_and_restores_ambient_autocast(model):
    reference = copy.deepcopy(model)
    expected = _step(reference, "fp32")
    observed = []
    projection = model.model.layers[3].self_attn.q_proj
    handle = projection.register_forward_hook(lambda module, args, result: observed.append(result.dtype))
    try:
        with torch.autocast("cpu", dtype=torch.bfloat16):
            actual = _step(model, "fp32")
            assert (torch.ones(2, 2) @ torch.ones(2, 2)).dtype == torch.bfloat16
    finally:
        handle.remove()
    assert observed == [torch.float32]
    assert actual.loss == expected.loss
    assert all(torch.equal(p, q) for p, q in zip(model.parameters(), reference.parameters()))


class _SamplerProbe(torch.nn.Module):
    def __init__(self, fail=False):
        super().__init__()
        self.projection = torch.nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            self.projection.weight.copy_(torch.tensor([[0.1, 0.2], [0.3, 0.4]]))
        self.forwards = []
        self.fail = fail

    def forward(self, input_ids):
        if self.fail:
            raise RuntimeError("sampler probe failure")
        logits = self.projection(torch.ones(*input_ids.shape, 2))
        self.forwards.append((self.training, logits.detach().clone()))
        return SimpleNamespace(logits=logits)


@pytest.mark.parametrize(("precision", "dtype"), [("fp32", torch.float32), ("bf16", torch.bfloat16)])
@pytest.mark.parametrize("training", [True, False])
def test_sampling_records_the_actual_unit_temperature_distribution_under_outer_autocast(precision, dtype, training,
                                                                                      monkeypatch):
    monkeypatch.setitem(onboard.DECLARATIONS, "_SamplerProbe", onboard.Declaration())  # no fp32 islands, declared
    model = _SamplerProbe().train(training)
    options = {} if precision == "fp32" else {"precision": precision}
    with torch.autocast("cpu", dtype=torch.bfloat16):
        batch = rollout.sample(model, torch.tensor([[0]]), 1, seed=0, **options)
        assert (torch.ones(2, 2) @ torch.ones(2, 2)).dtype == torch.bfloat16
    assert model.training is training
    assert len(model.forwards) == 2  # generation, followed by teacher-forced scoring
    assert all(not was_training and logits.dtype == dtype for was_training, logits in model.forwards)
    sampled_logits = model.forwards[0][1].float()
    actual = sampled_logits.log_softmax(-1).gather(-1, batch.labels[..., None]).squeeze(-1)
    assert torch.equal(batch.fields["sampler_logprobs"], actual)


@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_sampling_restores_mode_and_autocast_when_forward_fails(precision, monkeypatch):
    monkeypatch.setitem(onboard.DECLARATIONS, "_SamplerProbe", onboard.Declaration())
    model = _SamplerProbe(fail=True).train()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        with pytest.raises(RuntimeError, match="sampler probe failure"):
            rollout.sample(model, torch.tensor([[0]]), 1, seed=0, precision=precision)
        assert (torch.ones(2, 2) @ torch.ones(2, 2)).dtype == torch.bfloat16
    assert model.training
