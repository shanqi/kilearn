"""NLL selection preserves gather's token values/gradients without its nondeterministic MPS backward."""

import copy
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from kilearn import loop
from kilearn.signals import Batch


class _Logits(torch.nn.Module):
    def __init__(self, values):
        super().__init__()
        self.values = torch.nn.Parameter(values)

    def forward(self, input_ids):
        return SimpleNamespace(logits=self.values)


def _batch():
    ids = torch.tensor([[1, 2, 3, 4, 5], [5, 4, 3, 2, 1]])
    # Repeated labels and a noncontiguous layout must retain one independent target per position.
    labels = torch.tensor([[2, 1], [2, 4], [2, 4], [3, 4], [3, 6]]).t()
    mask = torch.tensor([[True, False, True, True, False], [False, True, True, False, True]])
    return Batch(ids, labels, mask)


@pytest.mark.parametrize("masked", [False, True])
def test_public_logprob_values_and_gradients_match_gather_with_repeated_labels(masked):
    values = torch.randn(2, 5, 7, generator=torch.Generator().manual_seed(41))
    model = _Logits(values.clone())
    reference = values.clone().requires_grad_()
    batch = _batch()
    actual = loop.token_logprobs(model, batch)
    expected = torch.log_softmax(reference.float(), -1).gather(-1, batch.labels[..., None]).squeeze(-1)
    assert actual.shape == batch.labels.shape and actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    # Mixed signs and magnitudes exercise the full vector-Jacobian product, rather than just a constant sum.
    weights = torch.tensor([[0.5, -2, 1, 0.25, 3], [2, 0.75, -1.5, 1, 0.125]])
    if masked:
        weights *= batch.loss_mask
    (actual * weights).sum().backward()
    (expected * weights).sum().backward()
    assert float(model.values.grad.abs().max()) > 0.1
    torch.testing.assert_close(model.values.grad, reference.grad, rtol=0, atol=0)
    if masked:
        assert torch.count_nonzero(model.values.grad[~batch.loss_mask]) == 0
        assert (actual[~batch.loss_mask] < 0).all(), "scoring must still return valid logprobs at masked positions"


@pytest.mark.parametrize("bad", [-100, -1, 7])
def test_invalid_token_ids_are_rejected_even_at_masked_positions(bad):
    batch = _batch()
    labels = batch.labels.clone()
    labels[0, 1] = bad  # This position is masked out; -100 must not become NLL's ignored target.
    with pytest.raises(ValueError, match="labels.*vocabulary"):
        loop.token_logprobs(_Logits(torch.zeros(2, 5, 7)), replace(batch, labels=labels))


@pytest.mark.parametrize("dtype", [torch.float32, torch.int32, torch.uint8, torch.bool])
def test_labels_require_long_dtype(dtype):
    batch = _batch()
    with pytest.raises(TypeError, match="labels.*long"):
        loop.token_logprobs(_Logits(torch.zeros(2, 5, 7)), replace(batch, labels=batch.labels.to(dtype)))


@pytest.mark.parametrize("shape", [(10,), (1, 10), (2, 5, 1)])
def test_equal_element_count_does_not_make_a_label_shape_valid(shape):
    batch = _batch()
    with pytest.raises(ValueError, match="labels.*shape"):
        loop.token_logprobs(_Logits(torch.zeros(2, 5, 7)), replace(batch, labels=batch.labels.reshape(shape)))


def test_flattening_does_not_hide_a_mismatched_model_output_shape():
    with pytest.raises(ValueError, match="logits.*labels.*shape"):
        loop.token_logprobs(_Logits(torch.zeros(1, 10, 7)), _batch())


def test_strict_mps_qwen_scoring_backward_matches_cpu_and_repeats(model):
    if not torch.backends.mps.is_available():
        pytest.skip("MPS hardware unavailable")
    strict = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        cpu = model.eval()
        device_model = copy.deepcopy(cpu).to("mps")
        batch = _batch()
        weights = batch.loss_mask.float()
        logits = cpu(input_ids=batch.input_ids).logits.float()
        reference = torch.log_softmax(logits, -1).gather(-1, batch.labels[..., None]).squeeze(-1)
        (reference * weights).sum().backward()
        device_batch = Batch(batch.input_ids.to("mps"), batch.labels.to("mps"), batch.loss_mask.to("mps"))
        first = None
        for _ in range(2):
            device_model.zero_grad(set_to_none=True)
            actual = loop.token_logprobs(device_model, device_batch)
            assert actual.device.type == "mps"
            (actual * weights.to("mps")).sum().backward()
            torch.mps.synchronize()
            delta = (actual.detach().cpu() - reference.detach()).abs()
            # These are the existing declared accelerator profile bounds, not tolerances fitted to this test.
            assert float(delta.mean()) <= 1e-4 and float(delta.max()) <= 1e-3
            gradients = [p.grad.detach().cpu().clone() for p in device_model.parameters()]
            assert max(float(g.abs().max()) for g in gradients) > 0.01
            for gradient, parameter in zip(gradients, cpu.parameters()):
                torch.testing.assert_close(gradient, parameter.grad, rtol=1e-3, atol=1e-5)
            if first is not None:
                for gradient, prior in zip(gradients, first):
                    torch.testing.assert_close(gradient, prior, rtol=0, atol=0)
            first = gradients
    finally:
        torch.use_deterministic_algorithms(strict, warn_only=warn_only)
