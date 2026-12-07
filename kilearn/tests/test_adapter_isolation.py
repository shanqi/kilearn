"""T0: routing and adapter composition are refused before an unsafe public training step."""

import pytest
import torch

from kilearn import adapters as ka
from kilearn import loop
from kilearn import model as km
from kilearn import onboard
from kilearn import signals as ks


pytestmark = pytest.mark.t0
SLOTS = (ka.Slot(rank=2, alpha=4.0, seed=1), ka.Slot(rank=2, alpha=4.0, seed=2))


def _start(model, params):
    params.apply(model)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.01)
    return loop.start(model, params, "fp32", optimizer), optimizer


def _batch(routes, segments=None):
    rows = routes.shape[0]
    ids = torch.arange(1, rows * 8 + 1).reshape(rows, 8)
    fields = {"adapter_id": routes}
    if segments is not None:
        fields["segment_ids"] = segments
    return ks.Batch(ids, (ids + 1) % 256, torch.ones_like(ids, dtype=torch.bool), fields)


def _snapshot(model):
    return (
        {name: id(module) for name, module in model.named_modules()},
        {name: (id(p), p.requires_grad, p.detach().clone()) for name, p in model.named_parameters()},
    )


def _assert_unchanged(model, before):
    modules, parameters = before
    assert {name: id(module) for name, module in model.named_modules()} == modules
    assert set(dict(model.named_parameters())) == set(parameters)
    for name, p in model.named_parameters():
        identity, trainable, value = parameters[name]
        assert id(p) == identity and p.requires_grad == trainable
        assert torch.equal(p, value), name


@pytest.mark.parametrize("routes", [
    torch.tensor([1.9, 2.9]),
    torch.tensor([-0.2, 1.9]),
    torch.tensor([1.0, 2.0]),
    torch.tensor([True, False]),
    torch.tensor([1 + 0j, 2 + 0j]),
])
def test_step_rejects_noninteger_routing_without_coercion(model, routes):
    run, optimizer = _start(model, ka.Bank(("q_proj", "v_proj"), SLOTS))
    before = _snapshot(model)
    with pytest.raises(ValueError, match="adapter_id must have an integer dtype"):
        loop.step(model, run, [_batch(routes)], [ks.CrossEntropy()], optimizer)
    _assert_unchanged(model, before)
    assert not optimizer.state and run.next_step == 0


@pytest.mark.parametrize("first", [0, 1])
def test_step_requires_segments_when_a_row_changes_adapter(model, first):
    run, optimizer = _start(model, ka.Bank(("q_proj", "v_proj"), SLOTS))
    batch = _batch(torch.tensor([[first] * 4 + [2] * 4]))
    # Masking away the second person's loss does not isolate attention or recurrence.
    batch.loss_mask[:, 4:] = False
    before = _snapshot(model)
    forwards = []
    with model.register_forward_pre_hook(lambda *_: forwards.append(True)):
        with pytest.raises(ValueError, match="constant within each row.*segment_ids"):
            loop.step(model, run, [batch], [ks.CrossEntropy()], optimizer)
    assert not forwards and not optimizer.state and run.next_step == 0
    _assert_unchanged(model, before)


def test_uniform_token_routes_match_row_routes_in_a_public_step(config):
    row_routes = torch.tensor([0, 1, 2], dtype=torch.int32)
    token_routes = row_routes[:, None].expand(3, 8).to(torch.int16)
    states = []
    for routes in (row_routes, token_routes):
        model = km.build(config, seed=0)
        params = ka.Bank(("q_proj", "v_proj"), SLOTS)
        run, optimizer = _start(model, params)
        metrics = loop.step(model, run, [_batch(routes)], [ks.CrossEntropy()], optimizer)
        assert metrics.weight["ce"] == 24 and not metrics.quarantined
        assert params.partition_groups(model) == {"slot1": 1, "slot2": 2}
        assert all(any(torch.count_nonzero(m.lora_B[k]) for m in ka.bank_modules(model).values()) for k in range(2))
        states.append({name: value.detach().clone() for name, value in model.state_dict().items()})
    assert states[0].keys() == states[1].keys()
    assert all(torch.equal(states[0][name], states[1][name]) for name in states[0])


@pytest.fixture
def packed_model(tmp_path):
    from kilearn.cli import onboard as script

    script.write_shrunk("gemma-4-12b", tmp_path)
    _, _, config, _, _ = onboard.resolve(tmp_path)
    return km.build(config, seed=0)


@pytest.mark.parametrize("valid", [True, False])
def test_public_step_enforces_one_adapter_per_certified_segment(packed_model, valid):
    params = ka.Bank(("q_proj", "v_proj"), SLOTS)
    run, optimizer = _start(packed_model, params)
    assert run.packing
    routes = torch.tensor([[1, 1, 1, 1, 2, 2, 2, 2]])
    if not valid:
        routes[0, 2] = 2
    batch = _batch(routes, torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]]))
    batch.loss_mask[0, 3] = batch.loss_mask[0, -1] = False
    before = _snapshot(packed_model)
    if valid:
        metrics = loop.step(packed_model, run, [batch], [ks.CrossEntropy()], optimizer)
        assert metrics.weight["ce"] == 6 and run.next_step == 1
        assert all(any(torch.count_nonzero(m.lora_B[k]) for m in ka.bank_modules(packed_model).values())
                   for k in range(2))
    else:
        with pytest.raises(ValueError, match="constant within each segment"):
            loop.step(packed_model, run, [batch], [ks.CrossEntropy()], optimizer)
        _assert_unchanged(packed_model, before)
        assert not optimizer.state and run.next_step == 0


@pytest.mark.parametrize("bank_first", [False, True])
def test_start_refuses_mixed_adapter_kinds_before_mutating_the_model(model, bank_first):
    bank = ka.Bank(("v_proj",), SLOTS)
    lora = ka.LoRA(("q_proj",), rank=2, alpha=4.0)
    first, second = (bank, lora) if bank_first else (lora, bank)
    first.apply(model)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.01)
    before = _snapshot(model)
    with pytest.raises(ValueError, match="LoRA and adapter banks cannot be mixed"):
        loop.start(model, second, "fp32", optimizer)
    _assert_unchanged(model, before)
    assert not optimizer.state


@pytest.mark.parametrize("bank_first", [False, True])
def test_step_refuses_a_model_made_mixed_after_start(model, bank_first):
    params = ka.Bank(("q_proj",), SLOTS) if bank_first else ka.LoRA(("q_proj",), rank=2, alpha=4.0)
    run, optimizer = _start(model, params)
    # Simulate malformed externally restored modules; normal attachment now rejects this composition.
    name, base = next((name, module) for name, module in model.named_modules()
                      if name.endswith("v_proj") and isinstance(module, torch.nn.Linear))
    replacement = ka.LoRALinear(base, rank=2, alpha=4.0) if bank_first else ka.BankLinear(base, SLOTS, name)
    parent, attr = name.rsplit(".", 1)
    setattr(model.get_submodule(parent), attr, replacement)
    before = _snapshot(model)
    forwards = []
    with model.register_forward_pre_hook(lambda *_: forwards.append(True)):
        with pytest.raises(ValueError, match="LoRA and adapter banks cannot be mixed"):
            loop.step(model, run, [_batch(torch.tensor([1]))], [ks.CrossEntropy()], optimizer)
    assert not forwards and not optimizer.state and run.next_step == 0
    _assert_unchanged(model, before)
