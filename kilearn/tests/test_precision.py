"""T0: the precision contracts (the precision spec). bf16 = fp32 master weights and optimizer state, bf16 matmuls,
and fp32 wherever the reference computes in fp32. Each claim has a negative control."""

import pytest
import torch

from kilearn import data as kd
from kilearn import loop
from kilearn import model as km
from kilearn import onboard
from kilearn import params as kp
from kilearn import signals as ks

from kilearn.testing import sequences, tiny_config

pytestmark = pytest.mark.t0

TOLERANCE = 2e-3  # max per-step loss gap, bf16 contract vs fp32: measured 1e-4; stored-bf16 weights reach 1.75e-2


def _losses(precision, *, stored_bf16=False, lr=1e-4, steps=40):
    model = km.build(tiny_config(), seed=0)
    if stored_bf16:  # the trap the contract refuses — weights and compute in bf16 — driven by hand to show why
        model.to(torch.bfloat16)
        precision = "fp32"  # no autocast: everything runs in the stored dtype
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    data = kd.TokenStream(sequences(64), seq_len=16, batch_size=8, seed=0)
    out = []
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        out.append(loop.step_loss(model, [next(data)], [ks.CrossEntropy()], precision=precision)["loss"]["ce"])
        opt.step()
    return out


def _gap(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


def test_the_bf16_contract_really_computes_in_bf16(model):
    ids = torch.randint(0, 256, (4, 16), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        fp32 = model.eval()(input_ids=ids).logits
        with kp.compute("bf16", model, onboard.fp32_modules(model)):
            bf16 = model(input_ids=ids).logits
    assert bf16.dtype == torch.bfloat16
    assert 1e-4 < float((fp32 - bf16.float()).abs().max()) < 1e-2  # engaged, and small


def test_bf16_training_tracks_fp32():
    assert _gap(_losses("fp32"), _losses("bf16")) < TOLERANCE


def test_negative_control_weights_stored_in_bf16_do_not_track_fp32():
    """Why the contract keeps fp32 masters: stored in bf16, the run drifts by ~9x the tolerance in 40 steps."""
    assert _gap(_losses("fp32"), _losses("bf16", stored_bf16=True)) > 5 * TOLERANCE


def test_an_update_smaller_than_bf16_precision_is_lost():
    """The mechanism: one AdamW step of 1e-5 on weights near 1.0 (bf16 spacing there is 2^-7)."""
    for dtype, moved in ((torch.float32, True), (torch.bfloat16, False)):
        w = torch.nn.Parameter(torch.ones(1000, dtype=dtype))
        w.grad = torch.ones_like(w)
        torch.optim.AdamW([w], lr=1e-5, weight_decay=0.0).step()
        assert bool((w != 1).all()) is moved


def _linear_attention(model):
    return next(m for m in model.modules() if type(m).__name__ == "Qwen3_5GatedDeltaNet")


def test_the_declared_fp32_island_is_exact_under_bf16(config):
    """The linear-attention block computes exactly as in fp32, although the rest of the model runs in bf16."""
    model = km.build(config, seed=0)
    layer = _linear_attention(model)
    x = torch.randn(2, 16, config.hidden_size, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        reference = layer(x)
        with kp.compute("bf16", model, onboard.fp32_modules(model)):
            island = layer(x)
    assert torch.equal(island, reference)


def test_negative_control_without_the_island_the_block_is_not_fp32(config):
    model = km.build(config, seed=0)
    layer = _linear_attention(model)
    x = torch.randn(2, 16, config.hidden_size, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        reference = layer(x)
        with kp.compute("bf16", model, fp32_modules=()):
            lowered = layer(x)
    assert not torch.equal(lowered.float(), reference)


def test_under_autocast_the_recurrence_reports_fp32_but_computes_in_bf16():
    """Why the island is declared, not detected: every tensor the recurrence returns says float32, and its casts to
    float32 are there — but autocast lowers the matmuls inside. A dtype check passes; the state is off by ~4e-3."""
    import transformers.models.qwen3_5.modeling_qwen3_5 as mq

    g = torch.Generator().manual_seed(0)
    q, k, v = (torch.randn(2, 128, 4, 32, generator=g) for _ in range(3))
    decay, beta = -torch.rand(2, 128, 4, generator=g), torch.rand(2, 128, 4, generator=g)
    run = lambda: mq.torch_chunk_gated_delta_rule(q, k, v, decay, beta, output_final_state=True,
                                                   use_qk_l2norm_in_kernel=True)
    _, reference = run()
    with torch.autocast("cpu", torch.bfloat16):
        _, state = run()
        with torch.autocast("cpu", enabled=False):
            _, island = run()
    assert state.dtype == torch.float32 and float((state - reference).abs().max()) > 1e-3
    assert torch.equal(island, reference)


def test_train_under_bf16_needs_its_own_record(model, tmp_path, monkeypatch):
    fp32_only = tmp_path / "records"
    fp32_only.mkdir()
    fp32_record = onboard.record_path("Qwen3_5ForCausalLM", "fp32")
    (fp32_only / fp32_record.name).write_text(fp32_record.read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(onboard, "RECORDS", fp32_only)
    with pytest.raises(onboard.NotOnboarded, match="not onboarded for 'bf16'"):
        loop.train(model, kp.Full(), iter([]), [ks.CrossEntropy()], "bf16",
                   optimizer=torch.optim.AdamW(model.parameters(), lr=1e-3), steps=1)


def test_train_under_bf16_keeps_fp32_masters(model):
    params = kp.Full()
    params.apply(model)
    data = kd.TokenStream(sequences(8), seq_len=16, batch_size=2, seed=0)
    history = loop.train(model, params, data, [ks.CrossEntropy()], "bf16",
                         optimizer=torch.optim.AdamW(model.parameters(), lr=1e-3), steps=2)
    assert all(p.dtype == torch.float32 for p in model.parameters())  # masters stay fp32
    assert history[-1].loss["ce"] > 0


def _losses_under(outer, steps=8):
    """bf16 training through the loop, inside `outer`, on the fixed G8 task."""
    from kilearn import loop
    from kilearn import model as km
    from kilearn import signals as ks
    from kilearn.testing import tiny_config

    model = km.build(tiny_config(), dtype=torch.float32, seed=0)
    ids = torch.randint(0, model.config.vocab_size, (8, 17), generator=torch.Generator().manual_seed(0))
    batch = ks.Batch(ids[:, :-1], ids[:, 1:], torch.ones(8, 16, dtype=torch.bool))
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    losses = []
    with outer:
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            losses.append(loop.step_loss(model, [batch], [ks.CrossEntropy()], precision="bf16")["loss"]["ce"])
            opt.step()
    return losses


def test_bf16_training_under_an_enclosing_autocast_context_is_the_same_training():
    """autocast's weight-cast cache clears only when the outermost context exits: under an enclosing context, even a
    disabled one, every step after the first ran on the first step's cast weights. The contract turns the cache off."""
    import contextlib

    plain = _losses_under(contextlib.nullcontext())
    enclosed = _losses_under(torch.autocast("cpu", enabled=False))
    assert enclosed == plain and plain[-1] < 0.9 * plain[0]


def test_negative_control_the_cast_cache_under_an_enclosing_context_freezes_the_weights():
    """The hazard the contract closes, shown with torch alone: with the cache on, the loss stops moving."""
    model = torch.nn.Linear(4, 4)
    opt = torch.optim.SGD(model.parameters(), lr=0.5)
    x, y = torch.eye(4), torch.full((4, 4), 2.0)
    losses = []
    with torch.autocast("cpu", enabled=False):
        for _ in range(4):
            opt.zero_grad()
            with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=True):
                out = model(x)
            loss = (out.float() - y).pow(2).mean()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
    assert losses[1] == losses[2] == losses[3]  # the cast weight never changes; only the first step's copy is used


# --- bf16-narrow: the island narrowed to what needs fp32 (params.CONTRACTS, onboard.LOWERED_IN_ISLANDS) -----------

def _narrow(model):
    return kp.compute("bf16-narrow", model, onboard.fp32_modules(model, "bf16-narrow"),
                      onboard.lowered(model, "bf16-narrow"))


def test_bf16_narrow_lowers_the_declared_projections_and_keeps_the_recurrence_in_fp32(config, monkeypatch):
    """The three projections run in bf16; the recurrence still receives fp32 tensors with autocast off."""
    import transformers.models.qwen3_5.modeling_qwen3_5 as mq

    model = km.build(config, seed=0)
    layer = _linear_attention(model)
    seen, original = [], mq.torch_chunk_gated_delta_rule

    def watch(q, k, v, *args, **kwargs):
        seen.append((q.dtype, k.dtype, v.dtype, torch.is_autocast_enabled("cpu")))
        return original(q, k, v, *args, **kwargs)

    monkeypatch.setattr(mq, "torch_chunk_gated_delta_rule", watch)
    x = torch.randn(2, 16, config.hidden_size, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        reference = layer(x)
        seen.clear()
        with _narrow(model):
            narrow = layer(x)
    assert seen and all(s == (torch.float32, torch.float32, torch.float32, False) for s in seen)
    assert narrow.dtype == torch.float32
    gap = float((narrow - reference).abs().max())
    assert 1e-5 < gap < 1e-2  # engaged (the projections are bf16), and small


def test_the_projections_really_run_at_bf16_under_bf16_narrow(config, monkeypatch):
    import torch.nn.functional as F

    model = km.build(config, seed=0)
    layer = _linear_attention(model)
    dtypes, original = [], F.linear

    def watch(x, w, b=None):
        out = original(x, w, b)
        dtypes.append(out.dtype)
        return out

    monkeypatch.setattr(F, "linear", watch)
    x = torch.randn(2, 16, config.hidden_size, generator=torch.Generator().manual_seed(1))
    with torch.no_grad(), _narrow(model):
        layer(x)
    # in_proj_qkv, in_proj_z, out_proj lowered; in_proj_b and in_proj_a stay fp32 inside the island
    assert dtypes.count(torch.bfloat16) == 3 and dtypes.count(torch.float32) == 2, dtypes


def test_after_bf16_narrow_the_bf16_island_is_exact_again(config):
    """A wrapped child keeps its wrapper; under any other contract it must run as before it was wrapped."""
    model = km.build(config, seed=0)
    layer = _linear_attention(model)
    x = torch.randn(2, 16, config.hidden_size, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        reference = layer(x)
        with _narrow(model):
            layer(x)
        with kp.compute("bf16", model, onboard.fp32_modules(model)):
            island = layer(x)
        plain = layer(x)
    assert torch.equal(island, reference) and torch.equal(plain, reference)


def test_a_narrow_contract_without_its_lowered_children_is_refused(model):
    with pytest.raises(ValueError, match="narrows the fp32 islands"):
        kp.compute("bf16-narrow", model, onboard.fp32_modules(model, "bf16-narrow"))


def test_lowered_children_of_a_class_that_is_not_an_island_are_refused(model):
    with pytest.raises(ValueError, match="not fp32 islands"):
        kp.compute("bf16-narrow", model, (), {"Qwen3_5GatedDeltaNet": ("in_proj_qkv",)})


def test_only_a_narrow_contract_lowers_anything(model):
    assert onboard.lowered(model, "bf16") == {} and onboard.lowered(model, "fp32") == {}
    assert onboard.lowered(model, "bf16-narrow") == {"Qwen3_5GatedDeltaNet": ("in_proj_qkv", "in_proj_z", "out_proj")}


def test_bf16_narrow_training_tracks_fp32():
    assert _gap(_losses("fp32"), _losses("bf16-narrow")) < TOLERANCE


def test_bf16_narrow_gradients_reach_every_lowered_projection(config):
    model = km.build(config, seed=0)
    ids = torch.randint(0, config.vocab_size, (2, 16), generator=torch.Generator().manual_seed(0))
    with _narrow(model):
        loss = model(input_ids=ids, labels=ids).loss
    loss.float().backward()
    layer = _linear_attention(model)
    for name in ("in_proj_qkv", "in_proj_z", "out_proj", "in_proj_a"):
        grad = getattr(layer, name).weight.grad
        assert grad is not None and grad.dtype == torch.float32 and float(grad.abs().sum()) > 0


def test_bf16_narrow_recomputes_what_its_forward_lowered(config):
    """Activation recompute runs in the backward pass, after the forward's context has closed: it must lower the same
    projections, or torch's checkpoint refuses the recomputed tensors (bf16 saved, fp32 recomputed: seen on the
    27B, 2026-11-17) — and its gradients are those of the pass without recompute."""
    ids = torch.randint(0, config.vocab_size, (2, 16), generator=torch.Generator().manual_seed(0))
    grads = []
    for checkpointing in (False, True):
        model = km.build(config, seed=0)
        if checkpointing:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.train()
        with _narrow(model):
            loss = model(input_ids=ids, labels=ids).loss
        loss.float().backward()
        grads.append(_linear_attention(model).in_proj_qkv.weight.grad.clone())
    torch.testing.assert_close(grads[1], grads[0], rtol=0, atol=0)


def test_a_lowered_child_runs_in_fp32_when_its_island_was_entered_without_autocast(config):
    """Lowering follows the autocast the island was entered under, which is what recompute restores; with no
    autocast (an evaluation outside any contract), the island is the fp32 island it was before."""
    model = km.build(config, seed=0)
    layer = _linear_attention(model)
    x = torch.randn(2, 16, config.hidden_size, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        reference = layer(x)
        with _narrow(model):
            pass
        assert torch.equal(layer(x), reference)
