"""T0: packing several people's sequences in one row (the adapters spec, "Packing"). Allowed only for an
architecture whose support record certifies segment isolation (G7). Each claim has a negative control."""

import tempfile
from pathlib import Path

import pytest
import torch

import kilearn
from kilearn import adapters as ka
from kilearn import loop
from kilearn import model as km
from kilearn import onboard
from kilearn import scoring
from kilearn import signals as ks
from kilearn.testing import patched

pytestmark = pytest.mark.t0

TARGETS = ("q_proj", "v_proj", "down_proj")
A, B = ka.Slot(rank=4, alpha=8.0, seed=1), ka.Slot(rank=2, alpha=4.0, seed=2)


def _gemma():

    from kilearn.cli import onboard as script

    with tempfile.TemporaryDirectory() as d:
        script.write_shrunk("gemma-4-12b", Path(d))
        _, _, config, _, _ = onboard.resolve(Path(d))
    return km.build(config, seed=0)


def _packed(first: torch.Tensor, second: torch.Tensor, adapter_ids=(1, 2)) -> ks.Batch:
    """Two people in one row. The loss never crosses the boundary: the first segment's last token has no target."""
    ids = torch.cat([first, second])[None]
    labels = torch.cat([first[1:], first[-1:], second[1:], second[-1:]])[None]
    mask = torch.ones_like(ids, dtype=torch.bool)
    mask[0, len(first) - 1] = mask[0, -1] = False
    segments = torch.cat([torch.zeros(len(first), dtype=torch.long), torch.ones(len(second), dtype=torch.long)])[None]
    adapter = torch.cat([torch.full((len(first),), adapter_ids[0]), torch.full((len(second),), adapter_ids[1])])[None]
    return ks.Batch(ids, labels, mask, {"segment_ids": segments, "adapter_id": adapter})


def _tokens(seed, n):
    return torch.randint(0, 256, (n,), generator=torch.Generator().manual_seed(seed))


def test_the_positions_restart_and_the_mask_is_block_causal():
    mask, positions = scoring.segment_inputs(torch.tensor([[0, 0, 0, 1, 1]]))
    assert positions.tolist() == [[0, 1, 2, 0, 1]]
    allowed = (mask[0, 0] == 0).int().tolist()
    assert allowed == [[1, 0, 0, 0, 0], [1, 1, 0, 0, 0], [1, 1, 1, 0, 0], [0, 0, 0, 1, 0], [0, 0, 0, 1, 1]]


def test_non_contiguous_segments_are_refused():
    with pytest.raises(ValueError, match="contiguous"):
        scoring.segment_inputs(torch.tensor([[0, 1, 0]]))


def test_g7_certifies_gemma_and_refuses_qwen(model):
    gemma, qwen = onboard.g7(_gemma()), onboard.g7(model)
    assert gemma["passed"] and gemma["leak"] == 0.0
    assert not qwen["passed"] and qwen["leak"] > 1e-3  # the linear-attention recurrence runs across the boundary


def test_g7_negative_control_a_mask_that_ignores_segments_leaks():
    real = scoring.segment_inputs
    with patched(scoring, segment_inputs=lambda s, **kw: real(torch.zeros_like(s), **kw)):
        assert not onboard.g7(_gemma())["passed"]


def test_g7_negative_control_a_mask_that_is_not_causal_inside_a_segment_drifts():
    """Isolated but wrong: no leak across segments, yet tokens see their own segment's future. (Positions that fail
    to restart would not do it: RoPE is relative, and an isolated segment only sees itself — measured, no drift.)"""
    real = scoring.segment_inputs

    def not_causal(s, **kw):
        mask, positions = real(s, **kw)
        same = s[:, :, None] == s[:, None, :]
        return torch.where(same, 0.0, float("-inf"))[:, None], positions

    with patched(scoring, segment_inputs=not_causal):
        result = onboard.g7(_gemma())
    assert result["leak"] == 0.0 and not result["passed"]


def test_train_refuses_packed_rows_for_an_architecture_whose_segments_leak(model):
    params = ka.Bank(("q_proj", "v_proj"), (A, B))
    params.apply(model)
    batch = _packed(_tokens(1, 8), _tokens(2, 8))
    with pytest.raises(ValueError, match="does not certify segment isolation"):
        loop.train(model, params, iter([batch]), [ks.CrossEntropy()], "fp32",
                   optimizer=torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.1), steps=1)


def _second_persons_gradient(first: torch.Tensor) -> dict:
    model = _gemma()
    params = ka.Bank(TARGETS, (A, B))
    params.apply(model)
    batch = _packed(first, _tokens(2, 9))
    loop.step_loss(model, [batch], [ks.CrossEntropy()], params, packing=True)
    return {f"{n}.{ab}": getattr(m, ab)[1].grad.clone() for n, m in ka.bank_modules(model).items()
            for ab in ("lora_A", "lora_B")}


def test_in_a_packed_row_one_persons_adapter_gradient_does_not_depend_on_the_other_persons_text():
    """The privacy property, at the gradient: change person 1's tokens, and person 2's adapter gradient is
    bit-for-bit the same."""
    one, other = _second_persons_gradient(_tokens(1, 7)), _second_persons_gradient(_tokens(3, 7))
    assert any(torch.count_nonzero(g) for g in one.values())
    assert all(torch.equal(one[n], other[n]) for n in one)


def test_negative_control_without_the_segment_mask_the_gradient_leaks():
    real = scoring.segment_inputs
    with patched(scoring, segment_inputs=lambda s, **kw: real(torch.zeros_like(s), **kw)):
        one, other = _second_persons_gradient(_tokens(1, 7)), _second_persons_gradient(_tokens(3, 7))
    assert not all(torch.equal(one[n], other[n]) for n in one)


def test_train_accepts_packed_rows_for_a_certified_architecture():
    model = _gemma()
    params = ka.Bank(TARGETS, (A, B))
    params.apply(model)
    batches = iter([_packed(_tokens(i, 8), _tokens(i + 50, 9)) for i in range(3)])
    history = loop.train(model, params, batches, [ks.CrossEntropy()], "fp32",
                         optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2),
                         steps=3)
    assert len(history) == 3 and not any(h.quarantined for h in history)


def test_an_adapter_id_that_changes_inside_a_segment_is_refused():
    batch = _packed(_tokens(1, 4), _tokens(2, 4))
    bad = dict(batch.fields, adapter_id=torch.tensor([[1, 1, 2, 2, 2, 2, 2, 2]]))
    with pytest.raises(ValueError, match="constant within each segment"):
        ka.Bank(TARGETS, (A, B)).groups(ks.Batch(batch.input_ids, batch.labels, batch.loss_mask, bad))


def test_g7_a_leak_far_below_any_tolerance_is_still_a_leak():
    """Isolation is exact or it is not: a 1e-9-scale influence of one person's text on another's passes any tolerance."""
    real = scoring._token_logprobs

    def leaky(model, batch):
        out = real(model, batch)
        if "segment_ids" in batch.fields:
            first = batch.fields["segment_ids"] == 0
            out = out + 1e-9 * (batch.input_ids * first).sum(1, keepdim=True).float() * ~first
        return out

    # On kilearn: the loop binds the scorer too (its step calls it), and patched(scoring, ...) refuses that copy.
    with patched(kilearn, _token_logprobs=leaky):
        result = onboard.g7(_gemma())
    assert 0 < result["leak"] < 1e-4 and result["vs_alone"] < 1e-4 and not result["passed"]


def test_the_sliding_mask_keeps_only_the_window_inside_a_segment():
    mask, _ = scoring.segment_inputs(torch.tensor([[0, 0, 0, 0, 0]]), sliding_window=2)
    allowed = (mask[0, 0] == 0).int().tolist()
    assert allowed == [[1, 0, 0, 0, 0], [1, 1, 0, 0, 0], [0, 1, 1, 0, 0], [0, 0, 1, 1, 0], [0, 0, 0, 1, 1]]


def _gemma_with_window(window: int):
    from kilearn.cli import onboard as script

    with tempfile.TemporaryDirectory() as d:
        script.write_shrunk("gemma-4-12b", Path(d))
        _, _, config, _, _ = onboard.resolve(Path(d))
    return km.build(type(config).from_dict({**config.to_dict(), "sliding_window": window}), seed=0).eval()


def _drift_beyond_the_window(model) -> float:
    first, second = _tokens(1, 10), _tokens(2, 12)  # the second segment is longer than a window of 4
    ids = torch.cat([first, second])[None]
    segments = torch.cat([torch.zeros(10, dtype=torch.long), torch.ones(12, dtype=torch.long)])[None]
    packed = ks.Batch(ids, ids, torch.ones_like(ids, dtype=torch.bool), {"segment_ids": segments})
    alone = ks.Batch(second[None], second[None], torch.ones(1, 12, dtype=torch.bool))
    with torch.no_grad():
        drift = scoring._token_logprobs(model, packed)[0, 10:] - scoring._token_logprobs(model, alone)[0]
        return float(drift.abs().max())


def test_a_segment_longer_than_the_sliding_window_scores_as_it_does_alone():
    """transformers takes a 4-D mask for every layer type alike, so one block-causal mask let a packed segment attend
    across all of itself on sliding layers: isolated from its neighbour, but not what the model computes alone. One
    mask per layer type."""
    assert _drift_beyond_the_window(_gemma_with_window(4)) < 1e-4


def test_negative_control_one_mask_for_every_layer_type_drifts_beyond_the_window():
    with patched(scoring, segment_masks=lambda config, s: scoring.segment_inputs(s)):
        assert _drift_beyond_the_window(_gemma_with_window(4)) > 1e-2


def test_g7_probes_beyond_the_window_so_it_sees_a_mask_that_ignores_layer_types():
    model = _gemma_with_window(16)
    result = onboard.g7(model)
    assert result["passed"] and result["probe"] == {"first": 10, "second": 24, "sliding_window": 16}
    with patched(scoring, segment_masks=lambda config, s: scoring.segment_inputs(s)):
        assert not onboard.g7(model)["passed"]


# --- a loss position whose label lies in the next segment -----------------------------------------------------------


def _packed_the_ordinary_way(first: torch.Tensor, second: torch.Tensor) -> ks.Batch:
    """Labels are the row shifted by one and every real token carries loss, so the first segment's last position
    predicts the second segment's first token, routed to the first person's slot."""
    row = torch.cat([first, second, torch.zeros(1, dtype=torch.long)])  # one trailing pad, as ShardStream pads
    ids, labels = row[:-1][None], row[1:][None]
    mask = torch.ones_like(ids, dtype=torch.bool)
    mask[0, -1] = False  # the row's last label is padding
    segments = torch.cat([torch.zeros(len(first)), torch.ones(len(second))]).long()[None]
    adapter = torch.cat([torch.full((len(first),), 1), torch.full((len(second),), 2)])[None]
    return ks.Batch(ids, labels, mask, {"segment_ids": segments, "adapter_id": adapter})


def test_a_loss_on_the_position_that_predicts_the_next_segment_is_refused():
    """Accepted before the fix, and person 1's slot gradient then moved by up to 0.49 with person 2's first token."""
    model = _gemma()
    params = ka.Bank(TARGETS, (A, B))
    params.apply(model)
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.1)
    run = loop.start(model, params, "fp32", opt)
    calls = []
    with model.register_forward_pre_hook(lambda *_: calls.append(True)):
        with pytest.raises(ValueError, match="label lies in the next segment"):
            loop.step(model, run, [_packed_the_ordinary_way(_tokens(1, 8), _tokens(2, 9))], [ks.CrossEntropy()], opt)
    assert not calls and run.next_step == 0


def _first_persons_gradient(second: torch.Tensor) -> dict:
    model = _gemma()
    params = ka.Bank(TARGETS, (A, B))
    params.apply(model)
    loop.step_loss(model, [_packed(_tokens(1, 8), second)], [ks.CrossEntropy()], params, packing=True)
    return {f"{n}.{ab}": getattr(m, ab)[0].grad.clone() for n, m in ka.bank_modules(model).items()
            for ab in ("lora_A", "lora_B")}


def test_negative_control_with_the_boundary_unweighted_the_next_persons_first_token_moves_nothing():
    """The same row with the boundary position given no loss (as ShardStream's per-example masks do): person 1's slot
    gradient is the same bit for bit whatever person 2's first token is."""
    second = _tokens(2, 9)
    changed = second.clone()
    changed[0] = (changed[0] + 7) % 256
    one, other = _first_persons_gradient(second), _first_persons_gradient(changed)
    assert any(torch.count_nonzero(g) for g in one.values())
    assert all(torch.equal(one[n], other[n]) for n in one)
