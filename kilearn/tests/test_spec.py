"""T0: the training-API option (decision D2) — the interface is data, and the step is
the unit. Nothing here builds a service; it keeps one possible."""

import json

import pytest
import torch

from kilearn import adapters as ka
from kilearn import data as kd
from kilearn import loop
from kilearn import model as km
from kilearn import params as kp
from kilearn import signals as ks
from kilearn import spec

from kilearn.testing import sequences, tiny_config

pytestmark = pytest.mark.t0

EXAMPLES = [
    kp.Full(), kp.Subset(("model.norm.weight",)), ka.LoRA(("q_proj", "v_proj"), rank=4, alpha=8.0),
    ka.LoRA(("q_proj", "gate_proj"), rank=4, alpha=8.0, overrides=(ka.Override("gate_proj", rank=16, alpha=32.0),
                                                                   ka.Override("layers.0.*", rank=2, alpha=4.0))),
    ka.Bank(("q_proj",), (ka.Slot(rank=4, alpha=8.0, seed=1), ka.Slot(rank=2, alpha=4.0, seed=2))),
    ks.CrossEntropy(), ks.PolicyGradient(low=0.4, high=2.5, aggregation="constant"),
]


@pytest.mark.parametrize("obj", EXAMPLES, ids=lambda o: type(o).__name__ + "-mixed" * bool(getattr(o, "overrides", ())))
def test_every_interface_type_round_trips_through_json(obj):
    assert spec.from_spec(json.loads(json.dumps(spec.to_spec(obj)))) == obj


def test_a_batch_round_trips_bit_for_bit():
    b = next(kd.TokenStream(sequences(8), seq_len=16, batch_size=2, seed=0))
    b = ks.Batch(b.input_ids, b.labels, b.loss_mask, {"advantages": torch.randn(2, 16), "adapter_id": torch.tensor([1, 2])})
    back = spec.batch_from_spec(json.loads(json.dumps(spec.batch_to_spec(b))))
    for name in ("input_ids", "labels", "loss_mask"):
        assert torch.equal(getattr(back, name), getattr(b, name)) and getattr(back, name).dtype == getattr(b, name).dtype
    assert all(torch.equal(back.fields[k], v) for k, v in b.fields.items())


def test_an_unregistered_type_is_refused():
    """A request can never make the loop import or call arbitrary code."""
    with pytest.raises(KeyError, match="not a registered"):
        spec.from_spec({"type": "system", "command": "rm -rf /"})


def test_an_unknown_field_is_refused():
    with pytest.raises(TypeError):
        spec.from_spec({"type": "PolicyGradient", "low": 0.5, "clip": 9})


def test_a_python_object_cannot_cross():
    with pytest.raises(TypeError, match="cannot cross"):
        spec.to_spec(lambda x: x)


def _run(drive):
    torch.manual_seed(0)
    model = km.build(tiny_config(), seed=0)
    kp.Full().apply(model)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    data = kd.TokenStream(sequences(32), seq_len=16, batch_size=4, seed=0)
    drive(model, opt, data)
    return {n: t.clone() for n, t in model.state_dict().items()}


def test_a_client_driving_steps_from_specs_is_bit_identical_to_train():
    """What a service would do: decode each request, run one step. It must be train(), exactly."""
    def by_train(model, opt, data):
        loop.train(model, kp.Full(), data, [ks.CrossEntropy()], "fp32", optimizer=opt, steps=3, max_grad_norm=1.0)

    def by_client(model, opt, data):
        params = spec.from_spec(json.loads(json.dumps(spec.to_spec(kp.Full()))))
        signals = spec.from_spec(json.loads(json.dumps(spec.to_spec([ks.CrossEntropy()]))))
        run = loop.start(model, params, "fp32", opt)
        for _ in range(3):
            request = json.dumps(spec.batch_to_spec(next(data)))  # the wire
            loop.step(model, run, [spec.batch_from_spec(json.loads(request))], signals, opt, max_grad_norm=1.0)

    a, b = _run(by_train), _run(by_client)
    assert all(torch.equal(a[n], b[n]) for n in a)


def test_an_unregistered_dataclass_cannot_be_sent_either():
    import dataclasses

    @dataclasses.dataclass(frozen=True)
    class Sneaky:
        payload: str = "x"

    with pytest.raises(TypeError, match="not a registered"):
        spec.to_spec(Sneaky())


@pytest.mark.parametrize("alpha", [float("inf"), float("nan")])
def test_a_non_finite_number_cannot_cross_the_interface(alpha):
    """JSON has no NaN or Infinity. Python's json writes them anyway, and a client in another language refuses the
    text — so the boundary refuses them in both directions, before anything downstream can."""
    with pytest.raises(ValueError, match="non-finite"):
        spec.to_spec(ka.LoRA(("q_proj",), rank=4, alpha=alpha))
    with pytest.raises(ValueError, match="non-finite"):
        spec.from_spec({"type": "LoRA", "targets": ["q_proj"], "rank": 4, "alpha": alpha})


def test_negative_control_a_finite_alpha_round_trips():
    assert spec.from_spec(spec.to_spec(ka.LoRA(("q_proj",), rank=4, alpha=8.5))) == ka.LoRA(("q_proj",), 4, 8.5)


def test_a_loss_mask_that_is_not_bool_is_refused_at_the_interface():
    """The bool-mask check through the JSON interface: float32 and int64 cross the wire, and a mask in either is a weight in disguise."""
    ids = torch.randint(0, 256, (2, 12), generator=torch.Generator().manual_seed(1))
    good = ks.Batch(ids, ids.roll(-1, 1), torch.ones_like(ids, dtype=torch.bool))
    assert torch.equal(spec.batch_from_spec(json.loads(json.dumps(spec.batch_to_spec(good)))).loss_mask, good.loss_mask)
    for mask in (torch.full(ids.shape, 0.5), torch.full(ids.shape, 2, dtype=torch.int64)):
        wire = json.loads(json.dumps(spec.batch_to_spec(ks.Batch(ids, ids.roll(-1, 1), mask))))
        with pytest.raises(TypeError, match="loss_mask must be a bool tensor"):
            spec.batch_from_spec(wire)
