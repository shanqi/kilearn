"""A bank slot's initial bytes and its routing do not depend on the device the base lives on (the adapters spec)."""

import pytest
import torch

from kilearn import adapters as ka
from kilearn import model as km
from kilearn import signals as ks
from kilearn.testing import tiny_config

SLOTS = (ka.Slot(rank=4, alpha=8.0, seed=11), ka.Slot(rank=2, alpha=4.0, seed=12))


def _available(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA hardware unavailable")
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS hardware unavailable")


def _bank(device, slots=SLOTS):
    model = km.build(tiny_config(), seed=0).to(device)
    params = ka.Bank(("q_proj", "v_proj"), slots)
    params.apply(model)
    return model, params


def _first_slot(model):
    return next(iter(ka.bank_modules(model).values())).lora_A[0]


@pytest.mark.parametrize("device", ["cuda", "mps"])
def test_a_slot_starts_from_the_same_bytes_on_every_device(device):
    """A slot's initial weights depend only on its seed and the module name — so a bank started on an accelerator is
    the bank started on the CPU, and bank-equals-alone holds across devices."""
    _available(device)
    cpu, _ = _bank("cpu")
    other, _ = _bank(device)
    for name, module in ka.bank_modules(cpu).items():
        for k in range(len(SLOTS)):
            assert torch.equal(module.lora_A[k], ka.bank_modules(other)[name].lora_A[k].cpu())


def test_negative_control_another_seed_gives_other_bytes():
    cpu, _ = _bank("cpu")
    reseeded, _ = _bank("cpu", (ka.Slot(rank=4, alpha=8.0, seed=99), SLOTS[1]))
    assert not torch.equal(_first_slot(cpu), _first_slot(reseeded))


@pytest.mark.parametrize("device", ["cuda", "mps"])
def test_routing_ids_follow_the_weights_to_their_device(device):
    """A batch assembled on the CPU routes a bank that lives on an accelerator."""
    _available(device)
    model, params = _bank(device)
    ids = torch.randint(0, 64, (2, 8), generator=torch.Generator().manual_seed(1))
    batch = ks.Batch(ids, ids, torch.ones_like(ids, dtype=torch.bool), {"adapter_id": torch.tensor([1, 2])})
    with params.bind(model, batch), torch.no_grad():
        logits = model(input_ids=ids.to(device)).logits
    assert logits.shape == (2, 8, model.config.vocab_size)


def test_a_bank_that_was_never_applied_cannot_be_routed():
    """Scoring with params=bank on a bare model would silently score the base instead of refusing."""
    model = km.build(tiny_config(), seed=0)
    ids = torch.zeros(1, 4, dtype=torch.long)
    batch = ks.Batch(ids, ids, torch.ones_like(ids, dtype=torch.bool), {"adapter_id": torch.tensor([1])})
    with pytest.raises(ValueError, match="no adapter bank"):
        with ka.Bank(("q_proj",), SLOTS).bind(model, batch):
            pass
