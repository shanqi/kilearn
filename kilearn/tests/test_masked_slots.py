"""No objective weight means no optimizer update, including old momentum and decay."""

import copy
import dataclasses

import pytest
import torch

from kilearn import adapters as ka, loop, params as kp, rollout, signals as ks

pytestmark = pytest.mark.t0


def _batch(masked=False, seed=0):
    ids = torch.randint(0, 256, (2, 8), generator=torch.Generator().manual_seed(seed))
    mask = torch.ones_like(ids, dtype=torch.bool)
    if masked:
        mask[0] = False
    return ks.Batch(ids, ids.roll(-1, 1), mask, {"adapter_id": torch.tensor([1, 2])})


def _setup(model):
    bank = ka.Bank(("q_proj", "v_proj", "in_proj_qkv", "out_proj", "down_proj"),
                   (ka.Slot(4, 8, 11), ka.Slot(2, 4, 20)))
    bank.apply(model)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2, weight_decay=0.1)
    return bank, opt, loop.start(model, bank, "fp32", opt)


def _snapshot(ps, opt):
    return [(p.detach().clone(), copy.deepcopy(opt.state.get(p, {}))) for p in ps]


def _assert_unchanged(before, ps, opt):
    for (value, state), p in zip(before, ps):
        assert torch.equal(value, p)
        current = opt.state.get(p, {})
        assert current.keys() == state.keys()
        assert all(torch.equal(v, current[k]) if isinstance(v, torch.Tensor) else v == current[k]
                   for k, v in state.items())
        assert p.grad is None


@pytest.mark.parametrize("warm", [False, True])
@pytest.mark.parametrize("split", [False, True])
def test_masked_slot_preserves_weights_and_optimizer_state_while_neighbor_trains(model, warm, split):
    bank, opt, run = _setup(model)
    if warm:
        loop.step(model, run, [_batch()], [ks.CrossEntropy()], opt)
    slots = bank.partitions(model)
    before = _snapshot(slots["slot1"], opt)
    active_before = _snapshot(slots["slot2"], opt)
    batch = _batch(masked=True, seed=1)
    parts = [dataclasses.replace(batch, input_ids=batch.input_ids[i:i + 1], labels=batch.labels[i:i + 1],
                                 loss_mask=batch.loss_mask[i:i + 1], fields={"adapter_id": torch.tensor([i + 1])})
             for i in range(2)] if split else [batch]
    loop.step(model, run, parts, [ks.CrossEntropy()], opt, max_grad_norm=0.05)
    _assert_unchanged(before, slots["slot1"], opt)
    assert any(not torch.equal(old[0], p) for old, p in zip(active_before, slots["slot2"]))


@pytest.mark.parametrize("aggregation", ["token", "constant"])
def test_masked_policy_gradient_slot_is_untouched_after_warmup(model, aggregation):
    bank, opt, run = _setup(model)
    loop.step(model, run, [_batch()], [ks.CrossEntropy()], opt)
    ps = bank.partitions(model)["slot1"]
    before = _snapshot(ps, opt)
    batch = _batch(masked=True, seed=1)
    batch = rollout.with_fields(batch, sampler_logprobs=rollout.logprobs_of(model, batch, params=bank),
                                advantages=torch.ones_like(batch.labels, dtype=torch.float32))
    # Under constant aggregation each slot takes its own micro-batch: one shared by two slots is refused.
    parts = [batch] if aggregation == "token" else [
        ks.Batch(batch.input_ids[i:i + 1], batch.labels[i:i + 1], batch.loss_mask[i:i + 1],
                 {k: v[i:i + 1] for k, v in batch.fields.items()}) for i in range(2)]
    loop.step(model, run, parts, [ks.PolicyGradient(aggregation=aggregation)], opt)
    _assert_unchanged(before, ps, opt)


def test_activity_in_a_later_microbatch_keeps_the_slot_trainable(model):
    bank, opt, run = _setup(model)
    ps = bank.partitions(model)["slot1"]
    before = _snapshot(ps, opt)
    loop.step(model, run, [_batch(masked=True), _batch(seed=1)], [ks.CrossEntropy()], opt)
    assert any(not torch.equal(old[0], p) for old, p in zip(before, ps))
    assert all(p.grad is not None for p in ps)


class _SecondSignal(ks.CrossEntropy):
    name = "unmasked"

    def weight(self, batch):
        return torch.ones_like(batch.loss_mask, dtype=torch.float32)


def test_weight_from_another_signal_keeps_the_slot_trainable(model):
    bank, opt, run = _setup(model)
    ps = bank.partitions(model)["slot1"]
    before = _snapshot(ps, opt)
    loop.step(model, run, [_batch(masked=True)], [ks.CrossEntropy(), _SecondSignal()], opt)
    assert any(not torch.equal(old[0], p) for old, p in zip(before, ps))


@pytest.mark.parametrize("defect", ["missing", "duplicate", "foreign"])
def test_start_requires_every_trainable_parameter_in_exactly_one_partition(model, defect):
    class Broken(kp.Full):
        def partitions(self, model):
            ps = list(model.parameters())
            if defect == "missing":
                ps = ps[1:]
            elif defect == "duplicate":
                ps += ps[:1]
            else:
                ps += [torch.nn.Parameter(torch.ones(1))]
            return {"model": ps}

    with pytest.raises(ValueError, match="partition"):
        loop.start(model, Broken(), "fp32", torch.optim.AdamW(model.parameters()))


@pytest.mark.parametrize("aggregation", ["token", "constant"])
@pytest.mark.parametrize("bad_weight", [float("nan"), float("inf"), -1.0])
def test_invalid_signal_weight_is_not_treated_as_an_inactive_slot(model, aggregation, bad_weight):
    class InvalidWeight(ks.CrossEntropy):
        def weight(self, batch):
            weights = super().weight(batch)
            weights[0] = bad_weight
            return weights

    signal = InvalidWeight()
    object.__setattr__(signal, "aggregation", aggregation)
    bank, opt, run = _setup(model)
    loop.step(model, run, [_batch()], [ks.CrossEntropy()], opt)
    partitions = bank.partitions(model)
    before = {name: _snapshot(ps, opt) for name, ps in partitions.items()}
    calls = []
    with model.register_forward_pre_hook(lambda *_: calls.append(True)):
        with pytest.raises(ValueError, match="weights must be finite and nonnegative"):
            loop.step(model, run, [_batch()], [signal], opt)
    assert not calls and run.next_step == 1
    for name, ps in partitions.items():
        _assert_unchanged(before[name], ps, opt)
