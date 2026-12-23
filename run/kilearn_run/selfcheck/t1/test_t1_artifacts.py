"""t1: what a run writes from the device comes back onto it. A checkpoint (fp32, and a bf16 base held in its stored
dtype) loads onto the device to the bit; an adapter saved from the device attaches to the outputs it had; and an RL
trainer resumed from the adapter and train state it saved (the optimizer's state, and on a bf16 base the fp32
masters) makes the step the trainer that never stopped makes, its optimizer state back on the device."""

from __future__ import annotations

import random

import pytest
import torch

from kilearn import adapters as ka
from kilearn import checkpoint as ck
from kilearn import loop
from kilearn import model as km
from kilearn import onboard
from kilearn import params as kp
from kilearn import signals as ks
from kilearn.testing import tiny_config

pytestmark = pytest.mark.t1

IDS = [[3, 7, 11, 13, 17, 19, 23, 29], [2, 4, 8, 16, 32, 64, 128, 255]]

# The accelerator gate's bound for a resume on the same device and kernels (kilearn/fixtures/accelerator/
# mps_tiny_fp32.json): rtol 1e-5, atol 1e-6. A resume on the CPU is exact (test_rl.py); here it is exact too unless
# the device is CUDA, whose atomic adds may sum in another order from one run to the next.
RESUME_RTOL, RESUME_ATOL = 1e-5, 1e-6


def _logits(model, device) -> torch.Tensor:
    with torch.no_grad(), km.in_mode(model, training=False):
        return model(input_ids=torch.tensor(IDS, device=device)).logits.float().cpu()


def _scores(model, precision: str) -> torch.Tensor:
    """Each next token's log-probability under the precision contract, as an artifact's fingerprint computes it."""
    from kilearn import fingerprint as fp

    with torch.no_grad():
        return fp.compute(model, torch.tensor(IDS), precision=precision)


@pytest.mark.parametrize("dtype", ["fp32", "bf16"])
def test_a_checkpoint_saved_from_the_device_loads_back_onto_it_to_the_bit(device, tmp_path, dtype):
    """fp32: a model a step has moved on the device; bf16: a base stored in bf16 with its fp32 islands, held in its
    stored dtype (`stored_dtypes`). Every tensor comes back on the device, as it was, and scores the same under the
    precision contract."""
    from kilearn_run.device.precision import realize_islands

    model = km.build(tiny_config(), dtype=torch.float32 if dtype == "fp32" else torch.bfloat16, seed=0)
    if dtype == "bf16":
        realize_islands(model, onboard.fp32_modules(model, "bf16"))
        model.requires_grad_(False)
        kp.hold_base(model, torch.bfloat16)
    model.to(device)
    if dtype == "fp32":
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        run = loop.start(model, kp.Full(), "fp32", optimizer, admit=lambda m, p: {})
        ids = torch.tensor(IDS, device=device)
        loop.step(model, run, [ks.Batch(ids[:, :-1], ids[:, 1:], torch.ones_like(ids[:, 1:], dtype=torch.bool))],
                  [ks.CrossEntropy()], optimizer)
    ck.save(model, tmp_path / "checkpoint", precision=dtype)
    loaded, _ = ck.load(tmp_path / "checkpoint", device=device, stored_dtypes=dtype == "bf16")
    want, got = km.stored_state(model), km.stored_state(loaded)
    assert want.keys() == got.keys()
    for name, t in want.items():
        assert got[name].device.type == device.type and got[name].dtype == t.dtype, name
        assert torch.equal(got[name].cpu(), t.cpu()), name
    assert torch.equal(_scores(loaded, dtype), _scores(model, dtype))


def test_an_adapter_saved_from_the_device_attaches_to_the_outputs_it_had(device, tmp_path, tiny_base):
    """A LoRA moved on the device, saved, and attached to the base loaded onto the device again: its tensors are
    there, as they were, and the logits are the adapted model's, to the bit."""
    model, manifest = ck.load(tiny_base, device=device)
    ka.LoRA(("q_proj", "v_proj", "in_proj_qkv", "out_proj"), rank=4, alpha=8.0).apply(model)
    g = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for m in ka.adapted_modules(model).values():
            m.lora_B.weight.add_((torch.randn(m.lora_B.weight.shape, generator=g) * 0.05).to(device))
    ka.save(model, tmp_path / "adapter", base_manifest=manifest, precision="fp32")
    fresh, _ = ck.load(tiny_base, device=device)
    ka.attach(fresh, tmp_path / "adapter", base_manifest=manifest)
    want, got = ka.adapter_state(model), ka.adapter_state(fresh)
    assert want.keys() == got.keys() and want
    assert all(got[n].device.type == device.type and torch.equal(got[n].cpu(), t.cpu()) for n, t in want.items())
    assert torch.equal(_logits(fresh, device), _logits(model, device))
    assert not torch.equal(_logits(fresh, device), _logits(ck.load(tiny_base, device=device)[0], device))


def _rows(trainer, n, seed):
    """Rows of the trainer's own sampling (an on-policy sampler): its log-probabilities at the sampled tokens."""
    from kilearn_run.rl import trainer as rl

    model = trainer.loaded.model
    device = next(model.parameters()).device
    rng, out = random.Random(seed), []
    for i in range(n):
        ids = [rng.randrange(4, 200) for _ in range(12)]
        sampled = [False] * 6 + [True] * 6
        batch = rl.collate([rl.Row(ids, sampled, [0.0] * 6, "t", 0.0, i)])
        batch = ks.Batch(batch.input_ids.to(device), batch.labels.to(device), batch.loss_mask.to(device))
        with torch.no_grad(), km.in_mode(model, training=False):
            lp = loop.token_logprobs(model, batch, precision=trainer.recipe.precision)[0].float().cpu()
        own = [float(v) for v in lp[batch.loss_mask[0].cpu()]]
        out.append(rl.Row(ids, sampled, own, "t", 0.0, i, 0.5 if i % 2 == 0 else -0.5))
    return rl.RoundRows(out, {})


@pytest.mark.parametrize("dtype", ["fp32", "bf16"])
def test_a_trainer_resumed_from_what_it_saved_on_the_device_makes_the_step_it_would_have_made(
        pg_kind, device, tmp_path, word_tokenizer, tiny_base, bf16_base, dtype, record_property):
    """An RL trainer on the device steps once, saves its adapter and train state, and steps again. A second trainer,
    built as the first was, resumes from what was saved: its optimizer state is the first's, on the device, its
    adapter (on a bf16 base, the fp32 masters) the first's, and its next step the first's second step."""
    from kilearn_run import recipe as rc
    from kilearn_run.device import backend_for
    from kilearn_run.rl.trainer import RLTrainer
    from kilearn_run.testing import adapter_recipe

    base = tiny_base if dtype == "fp32" else bf16_base
    recipe = rc.with_overrides(adapter_recipe(
        tmp_path, word_tokenizer, signals=[{"kind": "pg"}], base=str(base), precision=dtype, base_dtype=dtype,
        activation_checkpointing=False, batch={"rows": 4, "micro_batches": 1, "seq_len": 64, "positions": 256}),
        {"admission": "experimental"})
    first = RLTrainer(recipe, backend_for(f"torch:{device}"))
    rows, later = _rows(first, 6, seed=0), _rows(first, 6, seed=1)
    first.step(rows, lr=1e-2)
    first.save(tmp_path / "saved")
    first.save_state(tmp_path / "saved" / "train_state.pt", run=tmp_path)
    held = {n: t.detach().cpu().clone() for n, t in first.session.optimizer.state_dict()["state"][0].items()
            if isinstance(t, torch.Tensor)}
    first.step(later, lr=1e-2)
    want = {n: t.detach().float().cpu() for n, t in ka.adapter_state(first.loaded.model).items()}

    second = RLTrainer(recipe, backend_for(f"torch:{device}"))
    taken = second.resume(tmp_path / "saved", tmp_path / "saved" / "train_state.pt")
    assert taken["state"]["step"] == 1 and (taken["state"]["masters"] > 0) == (dtype == "bf16")
    state = second.session.optimizer.state_dict()["state"][0]
    for name, t in held.items():
        assert state[name].device.type == (device.type if t.dim() else state[name].device.type), name
        assert torch.equal(state[name].cpu(), t), name
    second.step(later, lr=1e-2)
    got = {n: t.detach().float().cpu() for n, t in ka.adapter_state(second.loaded.model).items()}
    assert got.keys() == want.keys() and want
    exact = all(torch.equal(got[n], t) for n, t in want.items())
    record_property("resumed_step_exact", exact)
    if device.type != "cuda":
        assert exact
    for n, t in want.items():
        torch.testing.assert_close(got[n], t, rtol=RESUME_RTOL, atol=RESUME_ATOL, msg=n)
