"""t1: a training step on the device (kilearn.loop). The step there is the CPU's step, to the accelerator gate's
bounds, on the tiny model with full attention only (the CPU can run it where flash-linear-attention is installed); on
the tiny model as it is (three linear-attention layers to one full), a step made part by part is `step`'s, and the
chunked head is the model's own forward, to the bounds the CPU tests state for those claims; the reference sampler
draws on the model's device; and an RL step's largest tensor stays far below the positions x vocabulary table that a
forward of every position's logits makes, a number the record keeps."""

from __future__ import annotations

import copy
import math

import pytest
import torch

from kilearn import adapters as ka
from kilearn import loop
from kilearn import model as km
from kilearn import onboard
from kilearn import params as kp
from kilearn import signals as ks
from kilearn.testing import VOCAB, tiny_config

pytestmark = pytest.mark.t1

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "out_proj", "gate_proj", "up_proj", "down_proj")
FULL_TARGETS = tuple(t for t in TARGETS if t not in ("in_proj_qkv", "out_proj"))  # no linear attention to adapt
PG_KL = [ks.Weighted(ks.PolicyGradient(form="tis", cap=2.0), 1.0),
         ks.Weighted(ks.ReferenceKL(form="exact", against="start"), 0.04)]

# The accelerator gate's bounds for one device against the CPU (kilearn/fixtures/accelerator/mps_tiny_fp32.json): a
# log-probability within 1e-4 on average, a gradient within rtol 1e-3, atol 1e-5.
GATE_LOSS, GATE_RTOL, GATE_ATOL = 1e-4, 1e-3, 1e-5


def _on(batch: ks.Batch, device) -> ks.Batch:
    """The batch with every tensor on `device`."""
    teacher = batch.teacher
    if teacher is not None:
        teacher = ks.Teacher(teacher.ids.to(device), teacher.logprobs.to(device), teacher.tail.to(device),
                             teacher.temperature)
    return ks.Batch(batch.input_ids.to(device), batch.labels.to(device), batch.loss_mask.to(device),
                    {k: v.to(device) for k, v in batch.fields.items()}, teacher)


def _batch(rows=3, length=12, prompt=4, seed=0, vocab=VOCAB) -> ks.Batch:
    """Rows whose first `prompt` positions are a prompt (not weighed), uneven completions, the last row unweighed."""
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, vocab, (rows, length + 1), generator=g)
    mask = torch.zeros(rows, length, dtype=torch.bool)
    for r in range(rows - 1):
        mask[r, prompt:prompt + 2 + int(torch.randint(0, length - prompt - 1, (1,), generator=g))] = True
    return ks.Batch(ids[:, :-1], ids[:, 1:], mask)


def _with_pg_fields(model, batch: ks.Batch, seed=1) -> ks.Batch:
    """Advantages, and sampler log-probabilities near the model's own (in the ratio band, not equal to it); at the
    prompt far off (-60), where nothing is weighed. Read on the model's device, given back on the batch's."""
    device = batch.input_ids.device
    with torch.no_grad():
        own = loop.token_logprobs(model, _on(batch, next(model.parameters()).device)).float().cpu()
    g = torch.Generator().manual_seed(seed)
    mask = batch.loss_mask.cpu()
    sampler = (own + 0.05 * torch.randn(own.shape, generator=g)).clamp(max=0.0)
    sampler = torch.where(mask, sampler, torch.full_like(sampler, -60.0))
    advantages = torch.randn(mask.shape[0], 1, generator=g).expand(*mask.shape) * mask
    fields = {"advantages": advantages.contiguous(), "sampler_logprobs": sampler}
    return ks.Batch(batch.input_ids, batch.labels, batch.loss_mask, {k: v.to(device) for k, v in fields.items()})


def _moved_lora(model, seed=3, *, apply=True, targets=TARGETS):
    """A LoRA on every projection, its B moved from zero, so the adapter is in the forward."""
    params = ka.LoRA(targets, rank=4, alpha=8.0)
    if apply:
        params.apply(model)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for m in ka.adapted_modules(model).values():
            m.lora_B.weight.add_((torch.randn(m.lora_B.weight.shape, generator=g) * 0.05).to(m.lora_B.weight.device))
    return params


def _grads(model) -> dict:
    return {n: p.grad.detach().float().cpu().clone() for n, p in model.named_parameters() if p.grad is not None}


def _close(got: dict, want: dict, *, rtol: float, atol, what: str) -> float:
    """Every gradient of `want` in `got`, within rtol and atol (a number, or a function of the wanted tensor); the
    largest gap measured, for the record."""
    assert got.keys() == want.keys() and want, what
    worst = 0.0
    for n, g in want.items():
        bound = atol(g) if callable(atol) else atol
        torch.testing.assert_close(got[n], g, rtol=rtol, atol=bound, msg=lambda m, n=n: f"{what} {n}: {m}")
        worst = max(worst, float((got[n] - g).abs().max()))
    return worst


# --- the device's step against the CPU's ----------------------------------------------------------------------------

def _full_attention():
    """The tiny Qwen3.5 with full attention in every layer: no linear attention, so the CPU runs it wherever."""
    config = tiny_config()
    config.layer_types = ["full_attention"] * config.num_hidden_layers
    return config


@pytest.mark.parametrize("what", ["full-ce", "lora-pg-kl"])
def test_a_step_on_the_device_is_the_steps_the_cpu_makes(device, what, record_property):
    """One `loop.step` of the same model and micro-batches on the CPU and on the device: the same loss, weight and
    gradient norm, and every gradient and updated parameter to the gate's bounds (an SGD step, so a parameter moves
    by its gradient)."""
    made = {}
    for where in ("cpu", device):
        model = km.build(_full_attention(), dtype=torch.float32, seed=0)
        if what == "full-ce":
            params, signals, start = kp.Full(), [ks.CrossEntropy()], None
        else:
            params = _moved_lora(model, targets=FULL_TARGETS)
            start = ka.snapshot(model)
            _moved_lora(model, seed=4, apply=False)
            signals = PG_KL
        model.to(where)
        if start is not None:
            start = {n: t.to(where) for n, t in start.items()}
        batches = [_batch(seed=s) for s in range(3)]
        if what != "full-ce":
            batches = [_with_pg_fields(model, b, seed=10 + i) for i, b in enumerate(batches)]
        optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.5)
        run = loop.start(model, params, "fp32", optimizer, admit=lambda m, p: {})
        run.reference_start = start
        m = loop.step(model, run, [_on(b, where) for b in batches], signals, optimizer, max_grad_norm=1.0)
        made[str(where)] = (m, _grads(model), {n: p.detach().float().cpu().clone()
                                                 for n, p in model.named_parameters() if p.requires_grad})
    (cpu, cpu_grads, cpu_after), (dev, dev_grads, dev_after) = made["cpu"], made[str(device)]
    assert cpu.weight == dev.weight and cpu.masked == dev.masked
    for name, value in cpu.loss.items():
        assert math.isfinite(dev.loss[name]) and dev.loss[name] == pytest.approx(value, abs=GATE_LOSS), name
    assert dev.grad_norm == pytest.approx(cpu.grad_norm, rel=GATE_RTOL)
    worst = _close(dev_grads, cpu_grads, rtol=GATE_RTOL, atol=GATE_ATOL, what="gradient")
    _close(dev_after, cpu_after, rtol=GATE_RTOL, atol=GATE_ATOL, what="updated parameter")
    record_property("max_gradient_gap", worst)
    record_property("loss_gap", max(abs(dev.loss[n] - cpu.loss[n]) for n in cpu.loss))


# --- a step made part by part, on the device ------------------------------------------------------------------------

def _adapted(device):
    """The tiny model on the device with a LoRA moved from its start (the KL's reference), and an AdamW over it."""
    model = km.build(tiny_config(), dtype=torch.float32, seed=0)
    params = _moved_lora(model)
    start = ka.snapshot(model)
    _moved_lora(model, seed=4, apply=False)
    model.to(device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    run = loop.start(model, params, "fp32", optimizer, admit=lambda m, p: {})
    run.reference_start = {n: t.to(device) for n, t in start.items()}
    return model, run, optimizer


@pytest.mark.parametrize("splits", [(5,), (1, 4), (2, 2, 1)], ids=["whole", "1+4", "2+2+1"])
def test_a_step_made_part_by_part_is_the_steps_gradient_on_the_device(device, splits, record_property):
    """`begin`, `accumulate` as the micro-batches come (`splits` of them a call), `finish`: the step's gradient to
    the rounding test_partial_step allows (rtol 1e-4, atol 1e-6 of the largest), and its loss and gradient norm."""
    model, run, optimizer = _adapted(device)
    batches = [_on(_with_pg_fields(model, _batch(seed=s), seed=20 + s), device) for s in range(5)]
    reference = copy.deepcopy(model)
    stepped = loop.step(model, run, batches, PG_KL, optimizer)
    by_step = _grads(model)
    model2 = reference
    optimizer2 = torch.optim.AdamW([p for p in model2.parameters() if p.requires_grad], lr=1e-2)
    run2 = loop.start(model2, run.params, "fp32", optimizer2, admit=lambda m, p: {})
    run2.reference_start = run.reference_start
    partial = loop.begin(optimizer2, PG_KL)
    at = 0
    for n in splits:
        loop.accumulate(model2, run2, partial, batches[at:at + n])
        at += n
    made = loop.finish(model2, run2, partial, optimizer2)
    by_parts = _grads(model2)
    worst = _close(by_parts, by_step, rtol=1e-4, atol=lambda g: 1e-6 * float(g.abs().max()) + 1e-12,
                   what="part by part")
    assert made.loss == pytest.approx(stepped.loss, rel=1e-5)
    assert made.weight == stepped.weight
    assert made.grad_norm == pytest.approx(stepped.grad_norm, rel=1e-5)
    record_property("max_gradient_gap", worst)


# --- the chunked head, on the device ---------------------------------------------------------------------------------

def _teacher(shape, k=4, temperature=2.0, seed=2) -> ks.Teacher:
    g = torch.Generator().manual_seed(seed)
    p = torch.softmax(torch.randn(*shape, VOCAB, generator=g, dtype=torch.float64) / temperature, -1)
    top = p.topk(k, -1)
    return ks.Teacher(top.indices, top.values.log().float(), (1 - top.values.sum(-1)).clamp_min(0).float(), temperature)


def _scored(model, batches, signals, head_chunk, params, **kwargs):
    model.zero_grad(set_to_none=True)
    out = loop.step_loss(model, batches, signals, params, "fp32", False, head_chunk=head_chunk, **kwargs)
    return out, _grads(model)


@pytest.mark.parametrize("what", ["ce", "pg-kl-exact", "pg-ppo-kl-k3", "distillation"])
def test_the_chunked_head_is_the_models_own_forward_on_the_device(device, what, record_property):
    """The same step with the output layer three rows at a time and with the model's own forward at every position:
    every loss, weight and masked weight, and every gradient, to G9's bounds (onboard.G9_LOSS, G9_GRADIENT of the
    largest), which the support records certify on the CPU."""
    model = km.build(tiny_config(), dtype=torch.float32, seed=0)
    params, kwargs = kp.Full(), {}
    batch = _batch()
    if what == "ce":
        signals = [ks.CrossEntropy()]
    elif what == "distillation":
        batch = ks.Batch(batch.input_ids, batch.labels, batch.loss_mask, {}, _teacher(batch.labels.shape))
        signals = list(ks.distillation(0.5, 2.0, reverse=0.3))
    else:
        params = _moved_lora(model)
        pg = (ks.PolicyGradient() if what == "pg-kl-exact" else ks.PolicyGradient(form="ppo", low=0.8, high=1.28))
        kl = ks.ReferenceKL(form="exact" if what == "pg-kl-exact" else "k3")
        signals = [ks.Weighted(pg, 1.0), ks.Weighted(kl, 0.1)]
    model.to(device)
    if what.startswith("pg"):
        batch = _with_pg_fields(model, batch)
    batches = [_on(batch, device)]
    whole, at_whole = _scored(model, batches, signals, None, params, **kwargs)
    chunked, at_chunks = _scored(model, batches, signals, 3, params, **kwargs)
    for name in whole["loss"]:
        assert math.isfinite(chunked["loss"][name])
        assert chunked["loss"][name] == pytest.approx(whole["loss"][name], rel=onboard.G9_LOSS, abs=1e-7), name
    assert chunked["weight"] == whole["weight"] and chunked["masked"] == whole["masked"]
    worst = _close(at_chunks, at_whole, rtol=0, atol=lambda g: onboard.G9_GRADIENT * float(g.abs().max()) + 1e-12,
                   what="chunked head")
    record_property("max_gradient_gap", worst)


# --- the reference sampler ------------------------------------------------------------------------------------------

def test_the_sampler_draws_on_the_models_device_and_scores_what_it_draws(device):
    """kilearn.rollout.sample on the device: what it draws is on the model's device, its log-probabilities are the
    model's own at the drawn tokens (to the gate's log-probability bound), and a seed draws the same tokens again."""
    from kilearn import rollout as kr

    model = km.build(tiny_config(), dtype=torch.float32, seed=0).to(device)
    prompt = torch.tensor([[3, 5, 7, 9]], device=device)
    drawn = kr.sample(model, prompt, 6, seed=11, temperature=1.0)
    again = kr.sample(model, prompt, 6, seed=11, temperature=1.0)
    assert drawn.input_ids.device.type == device.type
    assert torch.equal(drawn.input_ids.cpu(), again.input_ids.cpu()) and torch.equal(drawn.labels.cpu(),
                                                                                      again.labels.cpu())
    with torch.no_grad():
        own = loop.token_logprobs(model, drawn).float()
    given = drawn.fields["sampler_logprobs"].float()
    mask = drawn.loss_mask
    assert mask.any()
    assert float((own[mask] - given[mask]).abs().max()) < 10 * GATE_LOSS


# --- the largest tensor of an RL step -------------------------------------------------------------------------------

class _Largest(torch.utils._python_dispatch.TorchDispatchMode):
    """The largest tensor any operation makes while it is on, in bytes, and its shape."""

    def __init__(self):
        super().__init__()
        self.bytes, self.shape = 0, None

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        for t in (out if isinstance(out, (tuple, list)) else (out,)):
            if isinstance(t, torch.Tensor) and t.numel() * t.element_size() > self.bytes:
                self.bytes, self.shape = t.numel() * t.element_size(), tuple(t.shape)
        return out


ROWS, LENGTH, WIDE_VOCAB, HEAD_CHUNK = 4, 128, 16384, 64  # 512 positions by a vocabulary of 16,384


def test_an_rl_steps_largest_tensor_is_a_chunk_of_the_head_not_every_positions_logits(device, record_property):
    """One RL step's forward and backward (a policy gradient on a LoRA, `step_loss`) at 4 rows x 128 positions x a
    vocabulary of 16,384, where the logits of every position are 32 MiB in fp32. With the chunked head (64 rows at a
    time) no tensor of the step is a quarter of that; with the model's own forward, the control, one is all of it.
    On CUDA the allocator's peak above the model is kept too, and bounded the same way."""
    config = tiny_config()
    config.vocab_size = WIDE_VOCAB
    model = km.build(config, dtype=torch.float32, seed=0)
    params = _moved_lora(model)
    model.to(device)
    batch = _with_pg_fields(model, _batch(rows=ROWS, length=LENGTH, prompt=8, vocab=WIDE_VOCAB))
    batches = [_on(batch, device)]
    table = ROWS * LENGTH * WIDE_VOCAB * 4  # every position's logits, fp32
    signals = [ks.PolicyGradient()]
    seen = {}
    for head_chunk in (HEAD_CHUNK, None):
        model.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            held = torch.cuda.memory_allocated(device)
        with _Largest() as largest:
            loop.step_loss(model, batches, signals, params, "fp32", False, head_chunk=head_chunk)
        peak = None
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            peak = torch.cuda.max_memory_allocated(device) - held
        seen[head_chunk] = (largest.bytes, largest.shape, peak)
    (chunked, shape, peak), (whole, _, whole_peak) = seen[HEAD_CHUNK], seen[None]
    record_property("positions_x_vocab_fp32_bytes", table)
    record_property("largest_tensor_bytes_chunked", chunked)
    record_property("largest_tensor_shape_chunked", list(shape))
    record_property("largest_tensor_bytes_whole_forward", whole)
    assert whole >= table  # the control: a forward of every position's logits makes one tensor of all of them
    assert chunked < table / 4, (chunked, shape)
    if peak is not None:
        record_property("cuda_peak_bytes_chunked", peak)
        record_property("cuda_peak_bytes_whole_forward", whole_peak)
        assert whole_peak >= table and peak < table, (peak, whole_peak)
