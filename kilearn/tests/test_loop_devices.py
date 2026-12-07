"""Reference normalization transfers are explicit; optional hardware cases exercise actual device tensors."""

import copy
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from kilearn import loop, params as kp, signals as ks


class _TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(16, 8)
        self.output = torch.nn.Linear(8, 16)

    def forward(self, input_ids):
        return SimpleNamespace(logits=self.output(self.embedding(input_ids)))


class _WeightedLoss:
    name = "weighted"
    required_fields = ("weights",)

    def __init__(self, aggregation):
        self.aggregation = aggregation

    def weight(self, batch):
        return batch.fields["weights"]

    def loss(self, logprobs, batch):
        return -logprobs

    def excluded(self, logprobs, batch):
        return torch.zeros_like(batch.loss_mask)


def _batch(device="cpu"):
    ids = torch.tensor([[1, 3, 5, 7, 9], [2, 4, 6, 8, 10], [5, 4, 3, 2, 1]], device="cpu")
    mask = torch.tensor([[1, 1, 0, 0, 0], [1, 1, 1, 1, 1], [1, 1, 1, 0, 0]], device="cpu", dtype=torch.bool)
    weights = mask.float() * torch.tensor([[0.5], [2.0], [1.0]], device="cpu")
    return ks.Batch(ids.to(device), ids.roll(-1, 1).to(device), mask.to(device), {"weights": weights.to(device)})


def _rows(batch, rows):
    return ks.Batch(batch.input_ids[rows], batch.labels[rows], batch.loss_mask[rows],
                    {key: value[rows] for key, value in batch.fields.items()})


def _available(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA hardware unavailable")
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS hardware unavailable")


@pytest.mark.parametrize("device", ["cpu", "cuda", "mps"])
@pytest.mark.parametrize("aggregation", ["token", "constant"])
def test_weighted_microbatches_match_manual_objective_on_the_actual_device(device, aggregation):
    _available(device)
    torch.manual_seed(17)
    model = _TinyModel().to(device)
    reference = copy.deepcopy(model)
    batch, signal = _batch(device), _WeightedLoss(aggregation)
    weights = batch.fields["weights"]
    denominator = weights.sum() if aggregation == "token" else weights.numel()
    expected = (-loop.token_logprobs(reference, batch) * weights).sum() / denominator
    expected.backward()
    result = loop.step_loss(model, [_rows(batch, slice(0, 1)), _rows(batch, slice(1, None))], [signal], kp.Full())
    assert result["loss"][signal.name] == pytest.approx(float(expected.detach().cpu()), rel=2e-6)
    assert sum(float(p.grad.detach().cpu().abs().sum()) for p in model.parameters()) > 0.1
    for actual, wanted in zip(model.parameters(), reference.parameters()):
        # This bounds reduction-order roundoff, far below the >1e-3 aggregation control below.
        torch.testing.assert_close(actual.grad.cpu(), wanted.grad.cpu(), rtol=3e-5, atol=2e-7)


def test_wrong_microbatch_means_are_a_nonvacuous_negative_control():
    torch.manual_seed(17)
    correct = _TinyModel()
    wrong = copy.deepcopy(correct)
    batch, signal = _batch(), _WeightedLoss("token")
    parts = [_rows(batch, slice(0, 1)), _rows(batch, slice(1, None))]
    loop.step_loss(correct, parts, [signal])
    for part in parts:
        weights = part.fields["weights"]
        (-loop.token_logprobs(wrong, part) * weights).sum().div(weights.sum() * len(parts)).backward()
    assert max(float((a.grad - b.grad).abs().max()) for a, b in zip(correct.parameters(), wrong.parameters())) > 1e-3


def test_cpu_reductions_do_not_follow_the_process_default_device():
    torch.manual_seed(17)
    expected_model = _TinyModel()
    actual_model = copy.deepcopy(expected_model)
    batch, signal = _batch(), _WeightedLoss("constant")
    expected = loop.step_loss(expected_model, [batch], [signal])
    with torch.device("meta"):
        actual = loop.step_loss(actual_model, [batch], [signal])
    assert actual == expected
    for a, b in zip(actual_model.parameters(), expected_model.parameters()):
        assert torch.equal(a.grad, b.grad)


@pytest.mark.parametrize("device", ["cpu", "cuda", "mps"])
def test_null_weights_leave_every_gradient_absent_on_device(device):
    _available(device)
    model = _TinyModel().to(device)
    batch = _batch(device)
    batch = replace(batch, fields={"weights": torch.zeros_like(batch.fields["weights"])})
    result = loop.step_loss(model, [batch], [_WeightedLoss("token")])
    assert result == {"loss": {"weighted": 0.0}, "weight": {"weighted": 0.0}, "masked": {"weighted": 0.0}}
    assert all(p.grad is None for p in model.parameters())


@pytest.mark.parametrize("device", ["cuda", "mps"])
def test_the_reference_sampler_draws_on_the_models_device(device):
    _available(device)
    from kilearn import model as km
    from kilearn import rollout as kr
    from kilearn.testing import VOCAB, tiny_config

    model = km.build(tiny_config(), seed=0).to(device)
    prompts = torch.randint(0, VOCAB, (2, 4), generator=torch.Generator().manual_seed(0)).to(device)
    batch = kr.sample(model, prompts, max_new_tokens=2, seed=0)
    assert batch.input_ids.device.type == device and tuple(batch.fields["sampler_logprobs"].shape) == (2, 5)
