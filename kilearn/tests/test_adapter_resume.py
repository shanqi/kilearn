"""T0: adapter and bank runs resume exactly through the public path, as full-parameter runs do.

The orchestrator recipe of the building guide's §3 with params = LoRA or Bank: save the adapter (or every slot of the bank)
with its train state, rebuild everything from disk, and the resumed run is bit for bit the uninterrupted one.
"""

import pytest
import torch

from kilearn import adapters as ka
from kilearn import checkpoint as ck
from kilearn import data as kd
from kilearn import loop
from kilearn import model as km
from kilearn import signals as ks

from kilearn.testing import sequences

pytestmark = pytest.mark.t0

TARGETS = ("q_proj", "v_proj", "in_proj_qkv", "out_proj")
KINDS = {"lora": lambda: ka.LoRA(TARGETS, rank=4, alpha=8.0),
         "mixed": lambda: ka.LoRA(TARGETS, rank=4, alpha=8.0, overrides=(ka.Override("q_proj", 8, 8.0),
                                                                         ka.Override("layers.0.*", 2, 6.0))),
         "bank": lambda: ka.Bank(TARGETS, (ka.Slot(4, 8.0, 1), ka.Slot(2, 4.0, 2)))}


def _stream(kind, start=0):
    stream = kd.TokenStream(sequences(32), seq_len=16, batch_size=2, seed=5, start=start)
    for batch in stream:
        if kind == "bank":
            batch = ks.Batch(batch.input_ids, batch.labels, batch.loss_mask, {"adapter_id": torch.tensor([1, 2])})
        yield batch, stream


def _start(base_dir, kind, restore=None):
    model, base = ck.load(base_dir)
    params = KINDS[kind]()
    if restore is not None:
        (ka.load_bank if kind == "bank" else ka.attach)(model, restore, base_manifest=base)
    params.apply(model)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2, weight_decay=0.1)
    return model, base, params, optimizer


def _steps(model, run, optimizer, data, n):
    position = None
    for _ in range(n):
        batch, stream = next(data)
        position = stream.position
        loop.step(model, run, [batch], [ks.CrossEntropy()], optimizer, max_grad_norm=1.0)
    return position


def _adapter(model):
    return {n: t.detach().clone() for n, t in ka.adapter_state(model).items()}


def _optimizer_tensors(optimizer):
    return [v for state in optimizer.state_dict()["state"].values() for v in state.values() if isinstance(v, torch.Tensor)]


@pytest.fixture
def base_dir(config, tmp_path):
    ck.save(km.build(config, seed=0), tmp_path / "base", precision="fp32")
    return tmp_path / "base"


def _uninterrupted(base_dir, kind):
    torch.manual_seed(0)  # a standalone LoRA draws its initial weights from the global RNG (A10, not repaired here)
    model, _, params, optimizer = _start(base_dir, kind)
    run = loop.start(model, params, "fp32", optimizer)
    _steps(model, run, optimizer, _stream(kind), 4)
    return _adapter(model), _optimizer_tensors(optimizer)


def _interrupted(base_dir, kind, out, *, restore_optimizer=True):
    torch.manual_seed(0)
    model, base, params, optimizer = _start(base_dir, kind)
    run = loop.start(model, params, "fp32", optimizer)
    position = _steps(model, run, optimizer, _stream(kind), 2)
    save = ka.save_bank if kind == "bank" else ka.save
    save(model, out, base_manifest=base, precision="fp32", step=run.next_step,
         train_state={"optimizer": optimizer.state_dict(), "data_position": position, "quarantined": [],
                      "step": run.next_step})
    del model, optimizer, run
    model, _, params, optimizer = _start(base_dir, kind, restore=out)  # everything from disk
    state = ka.load_train_state(out, restore_rng=True)
    if restore_optimizer:
        optimizer.load_state_dict(state["optimizer"])
    run = loop.start(model, params, "fp32", optimizer, start_step=state["step"], quarantined=state["quarantined"])
    _steps(model, run, optimizer, _stream(kind, start=state["data_position"]), 2)
    return _adapter(model), _optimizer_tensors(optimizer)


@pytest.mark.parametrize("kind", ["lora", "mixed", "bank"])
def test_an_adapter_run_resumes_bit_for_bit_from_disk(base_dir, tmp_path, kind):
    """Before the fix, checkpoint.save refused a model with an adapter, adapters.save took no train state, and nothing
    put K slots back into a bank, so neither run could resume."""
    whole, whole_state = _uninterrupted(base_dir, kind)
    resumed, resumed_state = _interrupted(base_dir, kind, tmp_path / f"{kind}-step2")
    assert whole.keys() == resumed.keys() and all(torch.equal(whole[n], resumed[n]) for n in whole)
    assert len(whole_state) == len(resumed_state) and all(torch.equal(a, b) for a, b in zip(whole_state, resumed_state))


@pytest.mark.parametrize("kind", ["lora", "mixed", "bank"])
def test_negative_control_resuming_without_the_optimizer_state_diverges(base_dir, tmp_path, kind):
    whole, _ = _uninterrupted(base_dir, kind)
    resumed, _ = _interrupted(base_dir, kind, tmp_path / f"{kind}-step2", restore_optimizer=False)
    assert not all(torch.equal(whole[n], resumed[n]) for n in whole)


def test_a_bank_loads_into_a_model_that_already_carries_it_and_keeps_its_parameters(base_dir, tmp_path):
    """An optimizer built before the load still holds the bank's parameters: the saved values are copied in."""
    model, base, params, optimizer = _start(base_dir, "bank")
    _steps(model, loop.start(model, params, "fp32", optimizer), optimizer, _stream("bank"), 1)
    trained = _adapter(model)
    ka.save_bank(model, tmp_path / "bank", base_manifest=base, precision="fp32")
    fresh, base, params, optimizer = _start(base_dir, "bank")  # a fresh bank, and an optimizer over it
    held = [id(p) for group in optimizer.param_groups for p in group["params"]]
    assert not all(torch.equal(t, trained[n]) for n, t in _adapter(fresh).items())
    ka.load_bank(fresh, tmp_path / "bank", base_manifest=base)
    assert [id(p) for p in fresh.parameters() if p.requires_grad] == held
    assert all(torch.equal(t, trained[n]) for n, t in _adapter(fresh).items())


def test_bank_and_adapter_resume_refusals(config, base_dir, tmp_path):
    model, base, params, optimizer = _start(base_dir, "bank")
    ka.save_bank(model, tmp_path / "bank", base_manifest=base, precision="fp32")
    with pytest.raises(ValueError, match="no declared kiln_train_state"):
        ka.load_train_state(tmp_path / "bank")
    with pytest.raises(ValueError, match="is a bank, not an adapter"):
        ka.attach(ck.load(base_dir)[0], tmp_path / "bank", base_manifest=base)
    ck.save(km.build(config, seed=1), tmp_path / "other", precision="fp32")
    other, other_base = ck.load(tmp_path / "other")
    with pytest.raises(ValueError, match="trained on base"):
        ka.load_bank(other, tmp_path / "bank", base_manifest=other_base)
    with pytest.raises(ValueError, match="different specification"):  # a bank of other slots is not this bank
        fresh, base = ck.load(base_dir)
        ka.Bank(TARGETS, (ka.Slot(4, 8.0, 9),)).apply(fresh)
        ka.load_bank(fresh, tmp_path / "bank", base_manifest=base)
    lora, base, _, _ = _start(base_dir, "lora")
    ka.save(lora, tmp_path / "lora", base_manifest=base, precision="fp32", step=2, train_state={"step": 2})
    (tmp_path / "lora" / ck.TRAIN_STATE_FILE).write_bytes(b"replaced")
    with pytest.raises(ValueError, match="kiln_train_state"):  # verified before it is deserialized
        ka.load_train_state(tmp_path / "lora")
    with pytest.raises(ValueError, match="step"):
        ka.save(lora, tmp_path / "lora-bad", base_manifest=base, precision="fp32", step=2, train_state={"step": 3})
    assert not (tmp_path / "lora-bad").exists()
