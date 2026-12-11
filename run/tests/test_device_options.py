"""T0: run options (`kilearn_run.device.RunOptions`, run/README.md, "Run options").

A downstream project set how its runs used the device through environment variables read deep in its backend and
through edits to installed wheels, outside the digest that names its experiments. These tests hold the typed
options to their rules: the defaults change nothing, the record is canonical and round-trips, each option does
what it says on the process or the model, an option for one kind of device acts only there, and one source decides
each allocator setting. Each check has a negative control."""

from __future__ import annotations

import json
import os
import sys
import types

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from kilearn import model as km
from kilearn.testing import tiny_config
from kilearn_run.device import RunOptions, compile_modules, gated_delta_by_blocks, rotary_angles_in_fp32
from kilearn_run.device import options as ko

pytestmark = pytest.mark.t0

ENV = (*ko.ALLOC_ENV, ko.MPS_HIGH_ENV, ko.MPS_LOW_ENV)
FULL = RunOptions(recompute=km.Recompute(keep_every=3), sdp_backends=("math", "flash", "efficient"), tf32=True,
                  deterministic=True, allocator="expandable_segments:True", compile=("Qwen3_5RMSNorm", "Qwen3_5MLP"),
                  mps_fp32_rotary=True, mps_gated_delta_blocks=True, mps_high_watermark=0.93, mps_low_watermark=0.8,
                  mps_pool_trim=True, head_chunk=128)


def _process():
    """Everything process-wide the options can touch."""
    return {"sdp": {name: getattr(torch.backends.cuda, flag)() for name, flag in (
                ("cudnn", "cudnn_sdp_enabled"), ("efficient", "mem_efficient_sdp_enabled"),
                ("flash", "flash_sdp_enabled"), ("math", "math_sdp_enabled"))},
            "tf32": (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32),
            "deterministic": (torch.are_deterministic_algorithms_enabled(),
                              torch.is_deterministic_algorithms_warn_only_enabled()),
            "env": {name: os.environ.get(name) for name in ENV}}


@pytest.fixture(autouse=True)
def restored(monkeypatch):
    """Each test leaves the process as it found it: the flags are set back, the environment by monkeypatch, and the
    MPS memory fraction is never really set (a spy records the calls)."""
    before = _process()
    for name in ENV:
        monkeypatch.delenv(name, raising=False)
    fractions = []
    monkeypatch.setattr(torch.mps, "set_per_process_memory_fraction", fractions.append)
    yield fractions
    for name, enable in ko.SDP_BACKENDS.items():
        enable(before["sdp"][name])
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = before["tf32"]
    torch.use_deterministic_algorithms(before["deterministic"][0], warn_only=before["deterministic"][1])


def _model():
    return km.build(tiny_config(), seed=0)


def _model_state(model):
    layers = [m for m in model.modules() if type(m).__name__.endswith("DecoderLayer")]
    return {"recompute": [bool(m.gradient_checkpointing) for m in layers],
            "instance_forwards": sum("forward" in vars(m) for m in model.modules()),
            "class_forwards": {type(m): type(m).forward for m in model.modules()},
            "hooks": sum(len(m._forward_pre_hooks) for m in model.modules())}


# --- the defaults and the record ---------------------------------------------------------------------------------


@pytest.mark.parametrize("device", ["cpu", "mps", "cuda"])
def test_the_default_options_change_nothing(device):
    """No torch flag, no environment variable and no module changes under `RunOptions()`, on any kind of device (no
    device is used: there is nothing to apply), and the step wrapper adds no hook."""
    model, process = _model(), _process()
    state = _model_state(model)
    facts = RunOptions().apply(model, device)
    with RunOptions().around_step(model, device) as stats:
        assert _model_state(model)["hooks"] == state["hooks"]
    assert facts == {"device_type": device, "applied": [], "skipped": []} and stats["early_trims"] == 0
    assert _process() == process and _model_state(model) == state
    # The negative control: one option that is not its default does change the snapshot.
    RunOptions(tf32=not torch.backends.cuda.matmul.allow_tf32).apply(model, device)
    assert _process() != process


def test_the_record_holds_what_differs_from_the_defaults_in_plain_json_and_reads_back():
    assert RunOptions().record() == {}
    assert RunOptions(recompute=km.Recompute(keep_every=3), sdp_backends=("math", "flash", "efficient")).record() == {
        "recompute": {"keep_every": 3}, "sdp_backends": ["efficient", "flash", "math"]}
    record = FULL.record()
    assert json.loads(json.dumps(record, sort_keys=True)) == record and set(record) == {
        "recompute", "sdp_backends", "tf32", "deterministic", "allocator", "compile", "mps_fp32_rotary",
        "mps_gated_delta_blocks", "mps_high_watermark", "mps_low_watermark", "mps_pool_trim", "head_chunk"}
    assert RunOptions.from_record(record) == FULL and RunOptions.from_record({}) == RunOptions()
    # Names are sets: another order is the same option and the same record.
    assert RunOptions(sdp_backends=["flash", "math"]) == RunOptions(sdp_backends=("math", "flash"))
    assert RunOptions(compile=("B", "A")).record() == {"compile": ["A", "B"]}
    # The negative control: options that differ in one field have other records.
    assert RunOptions(recompute=km.Recompute(every=3)).record() != RunOptions(recompute=km.Recompute(keep_every=3)).record()
    with pytest.raises(ValueError, match="no field"):
        RunOptions.from_record({"ckpt_keep": 3})


@pytest.mark.parametrize("field,value,message", [
    ("sdp_backends", "math", "collection of names"), ("sdp_backends", (), "at least one"),
    ("sdp_backends", ("math", "math"), "twice"), ("sdp_backends", ("fast",), "unknown"),
    ("tf32", 1, "True, False or None"), ("deterministic", "yes", "True, False or None"),
    ("allocator", "", "allocator"), ("allocator", 3, "allocator"),
    ("compile", ("A", "A"), "twice"), ("compile", ("",), "collection of names"), ("compile", "Abc", "collection of names"),
    ("mps_high_watermark", -0.1, "fraction"), ("mps_high_watermark", True, "fraction"),
    ("mps_low_watermark", float("nan"), "fraction"), ("mps_fp32_rotary", 1, "True or False"),
    ("mps_pool_trim", None, "True or False"), ("mps_gated_delta_blocks", "yes", "True or False"),
    ("recompute", {"every": 1}, "Recompute"),
    ("head_chunk", 0, "positive number of rows"), ("head_chunk", True, "positive number of rows"),
    ("head_chunk", "128", "positive number of rows")])
def test_malformed_options_are_refused(field, value, message):
    with pytest.raises(ValueError, match=message):
        RunOptions(**{field: value})


def test_well_formed_options_are_taken():  # the negative control of the refusals above
    assert RunOptions(mps_high_watermark=0, mps_low_watermark=0.8).mps_low_watermark == 0.8  # a high of 0 is no limit
    assert RunOptions(mps_high_watermark=1, mps_low_watermark=1).mps_high_watermark == 1.0
    with pytest.raises(ValueError, match="at most"):
        RunOptions(mps_high_watermark=0.5, mps_low_watermark=0.8)


# --- the process-wide options ------------------------------------------------------------------------------------


def test_sdp_backends_decide_which_kernels_attention_may_use():
    """The flags reach torch's dispatch: on CPU, with only cuDNN's kernel allowed nothing can run, and with only the
    math kernel it runs. The downstream setting "no cuDNN attention" is the other three."""
    q = torch.randn(1, 2, 8, 16)
    facts = RunOptions(sdp_backends=("cudnn",)).apply_process("cpu")
    assert facts["applied"] == ["sdp_backends"]
    with pytest.raises(RuntimeError, match="No viable backend"):
        F.scaled_dot_product_attention(q, q, q)
    RunOptions(sdp_backends=("math",)).apply_process("cpu")  # the negative control: an allowed CPU kernel runs
    assert F.scaled_dot_product_attention(q, q, q).shape == q.shape
    RunOptions(sdp_backends=("efficient", "flash", "math")).apply_process("cpu")
    assert _process()["sdp"] == {"cudnn": False, "efficient": True, "flash": True, "math": True}


def test_tf32_sets_both_flags_and_deterministic_sets_torch_s_switch():
    RunOptions(tf32=True, deterministic=True).apply_process("cpu")
    assert _process()["tf32"] == (True, True) and torch.are_deterministic_algorithms_enabled()
    RunOptions(tf32=False, deterministic=False).apply_process("cpu")
    assert _process()["tf32"] == (False, False) and not torch.are_deterministic_algorithms_enabled()
    before = _process()
    RunOptions(sdp_backends=("math",)).apply_process("cpu")  # the negative control: None leaves both as they are
    assert _process()["tf32"] == before["tf32"] and _process()["deterministic"] == before["deterministic"]


def test_the_cuda_allocator_setting_is_set_once_from_one_source(monkeypatch):
    options = RunOptions(allocator="expandable_segments:True")
    facts = options.apply_process("cpu")  # another kind of device: skipped, the environment untouched
    assert facts["skipped"] == ["allocator"] and _process()["env"] == dict.fromkeys(ENV)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    assert options.apply_process("cuda:0")["applied"] == ["allocator"]
    assert os.environ["PYTORCH_ALLOC_CONF"] == "expandable_segments:True"
    options.apply_process("cuda:0")  # again: the same value is the same source
    monkeypatch.delenv("PYTORCH_ALLOC_CONF")
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:False")
    with pytest.raises(ValueError, match="one source"):
        options.apply_process("cuda:0")
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # the control: agreeing is accepted
    options.apply_process("cuda:0")
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF")
    monkeypatch.delenv("PYTORCH_ALLOC_CONF")
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    with pytest.raises(ValueError, match="CUDA has started"):
        options.apply_process("cuda:0")


def test_the_mps_watermarks_are_set_in_the_environment_and_the_high_one_through_torch(restored, monkeypatch):
    options = RunOptions(mps_high_watermark=0.93, mps_low_watermark=0.8)
    assert options.apply_process("cpu")["skipped"] == ["mps_high_watermark", "mps_low_watermark"]
    assert restored == [] and _process()["env"] == dict.fromkeys(ENV)  # the control: off MPS nothing moves
    assert options.apply_process("mps")["applied"] == ["mps_high_watermark", "mps_low_watermark"]
    assert (os.environ[ko.MPS_HIGH_ENV], os.environ[ko.MPS_LOW_ENV]) == ("0.93", "0.8") and restored == [0.93]
    RunOptions(mps_low_watermark=0.8).apply_process("mps")
    assert restored == [0.93]  # only the high one has a call
    monkeypatch.setenv(ko.MPS_LOW_ENV, "0.5")
    with pytest.raises(ValueError, match="one source"):
        options.apply_process("mps")


# --- the model options -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("pattern,layers", [({"keep_every": 2}, [1, 3]), ({"every": 2}, [0, 2]), ({"every": 1}, [0, 1, 2, 3])])
def test_the_recompute_pattern_is_applied_and_read_back(pattern, layers):
    model = _model()
    facts = RunOptions(recompute=km.Recompute(**pattern)).apply(model, "cpu")
    assert facts["recomputed_layers"] == layers == list(km.recomputed(model)) and facts["applied"] == ["recompute"]


def test_compile_replaces_each_named_class_s_forward_with_one_shared_compiled_function():
    """Every module of a named class gets the class's one compiled function, and nothing else changes; a misspelt
    class and an instance that already has a forward of its own are refused. (Nothing is called: the compilation
    itself happens at the first call, and is torch's.)"""
    model = _model()
    facts = RunOptions(compile=("Qwen3_5MLP", "Qwen3_5RMSNorm")).apply(model, "cpu")
    assert facts["compiled_modules"] == {"Qwen3_5MLP": 4, "Qwen3_5RMSNorm": 11}
    mlps = [m for m in model.modules() if type(m).__name__ == "Qwen3_5MLP"]
    assert all("forward" in vars(m) for m in mlps) and len({m.forward.__func__ for m in mlps}) == 1
    others = [m for m in model.modules() if type(m).__name__ not in ("Qwen3_5MLP", "Qwen3_5RMSNorm")]
    assert not any("forward" in vars(m) for m in others)  # the control: what is not named keeps its class forward
    with pytest.raises(ValueError, match="already has an instance forward"):
        compile_modules(model, ["Qwen3_5MLP"])
    with pytest.raises(ValueError, match="does not have"):
        compile_modules(_model(), ["Qwen3_5Mlp"])


@pytest.fixture
def rotary_class(monkeypatch):
    """The model's rotary class, its forward put back after the test: the wrapper is set on the class."""
    cls = next(type(m) for m in _model().modules() if type(m).__name__.endswith("RotaryEmbedding"))
    monkeypatch.setattr(cls, "forward", cls.forward)
    return cls


def test_the_mps_rotary_wrapper_acts_on_mps_only_and_wraps_a_class_once(rotary_class):
    model, original = _model(), rotary_class.forward
    assert RunOptions(mps_fp32_rotary=True).apply(model, "cpu")["skipped"] == ["mps_fp32_rotary"]
    assert rotary_class.forward is original  # the control: off MPS the class is left alone
    assert rotary_angles_in_fp32(model) == [rotary_class.__name__] and rotary_class.forward is not original
    assert rotary_angles_in_fp32(model) == []  # once
    rotary = next(m for m in model.modules() if type(m) is rotary_class)
    x, positions = torch.randn(1, 4, 8), torch.arange(4).expand(3, 1, 4)  # this model's rotary takes 3 rows of positions
    with torch.autocast("cpu", dtype=torch.bfloat16):  # off MPS the wrapper changes nothing, autocast or not
        assert all(torch.equal(a, b) for a, b in zip(rotary(x, positions), original(rotary, x, positions)))


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")
def test_on_mps_the_wrapper_computes_the_angles_in_fp32_under_a_bf16_autocast(rotary_class):
    """Under MPS autocast the unwrapped angles come out of a bf16 product: far from the same module's fp32 angles on
    the CPU at positions in the hundreds. Wrapped, they are fp32's."""
    model = _model()
    rotary = next(m for m in model.modules() if type(m) is rotary_class)
    x, positions = torch.randn(1, 1000, 8), torch.arange(1000).expand(3, 1, 1000)
    reference, _ = rotary(x, positions)  # fp32 on the CPU, no autocast
    model.to("mps")

    def error():
        with torch.autocast("mps", dtype=torch.bfloat16):
            cos, _ = rotary(x.to("mps"), positions.to("mps"))
        return float((cos.float().cpu() - reference).abs().max())

    before = error()
    facts = RunOptions(mps_fp32_rotary=True).apply(model, "mps")
    after = error()
    assert facts["mps_fp32_rotary"] == [rotary_class.__name__]
    assert after < 1e-3 < before  # the control is `before`: the same call, unwrapped


def test_the_pool_is_trimmed_around_a_step_on_mps_only(monkeypatch):
    """Inside a step, a forward finds the pool over the low watermark and empties it; after the step it is emptied
    always. Off MPS, or without the option, there is no hook and no call. (The allocator is simulated: the memory
    the driver holds is read from a list.)"""
    held, emptied = [10, 90, 10], []
    monkeypatch.setattr(torch.mps, "driver_allocated_memory", lambda: held.pop(0))
    monkeypatch.setattr(torch.mps, "recommended_max_memory", lambda: 100)
    monkeypatch.setattr(torch.mps, "synchronize", lambda: None)
    monkeypatch.setattr(torch.mps, "empty_cache", lambda: emptied.append(True))
    model, x = nn.Linear(4, 4), torch.randn(2, 4)
    for options, device in ((RunOptions(mps_pool_trim=True, mps_low_watermark=0.5), "cpu"),
                            (RunOptions(mps_low_watermark=0.5), "mps")):  # the negative controls
        with options.around_step(model, device):
            assert not model._forward_pre_hooks
            model(x)
    assert emptied == [] and len(held) == 3
    with RunOptions(mps_pool_trim=True, mps_low_watermark=0.5).around_step(model, "mps") as stats:
        model(x)  # 10 held: under 50, kept
        model(x)  # 90 held: over, emptied early
    assert not model._forward_pre_hooks and emptied == [True, True] and held == []
    assert stats == {"early_trims": 1, "peak_driver_allocated_bytes": 90}


def test_applying_the_full_set_on_cpu_says_what_acted_and_what_belongs_to_another_device(rotary_class):
    facts = FULL.apply(_model(), "cpu")
    assert facts["applied"] == ["sdp_backends", "tf32", "deterministic", "recompute", "compile"]
    assert facts["skipped"] == ["allocator", "mps_high_watermark", "mps_low_watermark", "mps_fp32_rotary",
                                "mps_gated_delta_blocks", "mps_pool_trim"]


# --- the gated delta rule by blocks (mps_gated_delta_blocks) -------------------------------------------------------

@pytest.fixture
def qwen_module(monkeypatch):
    """transformers' Qwen3.5 module, its gated delta rule put back after the test."""
    import transformers.models.qwen3_5.modeling_qwen3_5 as mq

    monkeypatch.setattr(mq, ko.GATED_DELTA, getattr(mq, ko.GATED_DELTA))
    return mq


def _rule_inputs(seed, length=150, decay=0.5, correlated=0.0, beta_min=0.0, heads=3, k_dim=32, v_dim=24):
    """A gated delta rule's inputs as transformers hands them over (keys and values per value head). `correlated`
    pulls every key of a head toward one direction; with beta near 1 and slow decay that is the hard case."""
    g = torch.Generator().manual_seed(seed)
    shared = 3 * torch.randn(1, 1, heads, k_dim, generator=g)
    return dict(query=torch.randn(2, length, heads, k_dim, generator=g),
                key=(1 - correlated) * torch.randn(2, length, heads, k_dim, generator=g) + correlated * shared,
                value=torch.randn(2, length, heads, v_dim, generator=g),
                g=-decay * torch.rand(2, length, heads, generator=g),
                beta=beta_min + (1 - beta_min) * torch.rand(2, length, heads, generator=g),
                initial_state=torch.randn(2, heads, k_dim, v_dim, generator=g))


def _run_rule(rule, inputs, device="cpu"):
    """The rule's output and final state, and the gradients of a fixed weighting of both for every input."""
    given = {name: x.detach().clone().to(device).requires_grad_(True) for name, x in inputs.items()}  # own leaves
    out, state = rule(given["query"], given["key"], given["value"], given["g"], given["beta"],
                      initial_state=given["initial_state"], output_final_state=True, use_qk_l2norm_in_kernel=True)
    g = torch.Generator().manual_seed(99)
    weights = (torch.randn(out.shape, generator=g).to(device), torch.randn(state.shape, generator=g).to(device))
    ((out.float() * weights[0]).sum() + (state * weights[1]).sum()).backward()
    return {"out": out, "state": state, **{f"d{name}": x.grad for name, x in given.items()}}


def _gap(a, b):
    """The largest relative difference over every tensor of two `_run_rule` results."""
    return max(float((a[n].detach().cpu().double() - b[n].detach().cpu().double()).norm()
                     / b[n].detach().cpu().double().norm()) for n in b)


@pytest.mark.parametrize("case", [
    dict(), dict(decay=0.02), dict(decay=1e-6), dict(decay=16.0), dict(length=128), dict(length=40),
    dict(decay=0.02, correlated=0.9, beta_min=0.9), dict(decay=1e-6, correlated=0.97, beta_min=0.95)],
    ids=["random", "slow-decay", "no-decay", "strong-decay", "whole-chunks", "one-short-chunk",
         "correlated-keys-slow-decay", "correlated-keys-no-decay"])
def test_by_blocks_the_rule_computes_what_transformers_computes(qwen_module, case):
    """Output, final state and every input's gradient, against transformers' own function in fp32 on the CPU: equal
    to fp32 rounding, the hard cases (keys pulled together, beta near 1, no decay) included. The control: the same
    comparison sees a 1% change in beta."""
    inputs = _rule_inputs(0, **case)
    reference = _run_rule(getattr(qwen_module, ko.GATED_DELTA), inputs)
    by_blocks = _run_rule(lambda *a, **k: ko._chunk_gated_delta_by_blocks(*a, chunk_size=64, **k), inputs)
    assert all(torch.isfinite(x).all() for x in by_blocks.values())
    assert _gap(by_blocks, reference) < 5e-5
    nudged = _run_rule(getattr(qwen_module, ko.GATED_DELTA), {**inputs, "beta": inputs["beta"] * 0.99})
    assert _gap(nudged, reference) > 1e-3


def test_the_block_inverse_is_the_inverse_where_the_doubling_product_overflows():
    """(I + L)^-1 by blocks, against torch's inverse in fp64, at every size up to a chunk. With L all ones below the
    diagonal (keys pulled together, beta 1, no decay) the true inverse is small (1 on the diagonal, -1 below it) but
    the product of (I + (-L)^(2^j)) passes through L^32, entries near 10^17, and in fp32 comes out nowhere near it:
    the reason for the blocks."""
    g = torch.Generator().manual_seed(0)
    for size in (1, 2, 4, 8, 16, 32, 64):
        lower = torch.randn(3, size, size, generator=g, dtype=torch.float64).tril(-1) * 0.3
        expected = torch.linalg.inv(torch.eye(size, dtype=torch.float64) + lower)
        assert torch.allclose(ko._unit_lower_inverse(lower), expected, rtol=0, atol=1e-10)
    ones = torch.ones(64, 64).tril(-1)
    exact = torch.eye(64) - torch.ones(64, 64).tril(-1).triu(-1)  # 1 on the diagonal, -1 just below it
    assert torch.allclose(ko._unit_lower_inverse(ones), exact, atol=1e-6)
    eye, power, product = torch.eye(64), -ones, torch.eye(64) - ones
    for _ in range(5):
        power = power @ power
        product = product @ (eye + power)
    assert not torch.allclose(product, exact, atol=1.0)


def test_the_gated_delta_option_acts_on_mps_only_and_replaces_a_module_rule_once(qwen_module):
    """Off MPS the option leaves transformers alone. On MPS it replaces the rule in the module that defines the
    layer, once; the replacement is transformers' own function for tensors off MPS (equal bit for bit), and a model
    with no gated-delta-rule layer changes nothing."""
    model, original = _model(), getattr(qwen_module, ko.GATED_DELTA)
    assert RunOptions(mps_gated_delta_blocks=True).apply(model, "cpu")["skipped"] == ["mps_gated_delta_blocks"]
    assert getattr(qwen_module, ko.GATED_DELTA) is original  # the control: off MPS the module is left alone
    assert gated_delta_by_blocks(nn.Linear(4, 4)) == [] and getattr(qwen_module, ko.GATED_DELTA) is original
    facts = RunOptions(mps_gated_delta_blocks=True).apply(model, "mps")
    assert facts["mps_gated_delta_blocks"] == [qwen_module.__name__] and "mps_gated_delta_blocks" in facts["applied"]
    wrapped = getattr(qwen_module, ko.GATED_DELTA)
    assert wrapped is not original and wrapped.__wrapped__ is original
    assert gated_delta_by_blocks(model) == [qwen_module.__name__] and getattr(qwen_module, ko.GATED_DELTA) is wrapped
    inputs = _rule_inputs(1)
    with torch.no_grad():
        ours = wrapped(*(inputs[n] for n in ("query", "key", "value", "g", "beta")), output_final_state=True)
        theirs = original(*(inputs[n] for n in ("query", "key", "value", "g", "beta")), output_final_state=True)
    assert all(torch.equal(a, b) for a, b in zip(ours, theirs))


def test_a_gated_delta_layer_whose_module_has_no_rule_is_refused(monkeypatch):
    """If transformers stops computing the layer through the named function, the option would do nothing: refused."""
    module = types.ModuleType("transformers_without_the_rule")
    layer = type("SomeGatedDeltaNet", (nn.Module,), {"__module__": module.__name__})
    monkeypatch.setitem(sys.modules, module.__name__, module)
    with pytest.raises(ValueError, match="would do nothing"):
        gated_delta_by_blocks(nn.Sequential(layer()))
    module.torch_chunk_gated_delta_rule = lambda *a, **k: None  # the control: with the function there, it is taken
    assert gated_delta_by_blocks(nn.Sequential(layer())) == [module.__name__]


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")
def test_on_mps_the_rule_runs_by_blocks_and_trains_what_transformers_trains(qwen_module, monkeypatch):
    """On MPS the replacement computes by blocks, not through transformers' function, except for packed sequences;
    a training forward and backward of the model gives the same loss and gradients as transformers' rule, to the
    GPU's fp32 rounding. The control: the same comparison sees a model built from another seed."""
    calls = []
    original = getattr(qwen_module, ko.GATED_DELTA)
    monkeypatch.setattr(qwen_module, ko.GATED_DELTA, lambda *a, **k: calls.append(1) or original(*a, **k))

    def train(seed=0):
        model = km.build(tiny_config(), seed=seed).to("mps")
        ids = torch.randint(0, 256, (2, 150), generator=torch.Generator().manual_seed(0)).to("mps")
        loss = model(input_ids=ids, labels=ids).loss
        loss.backward()
        return {"loss": loss.detach().reshape(1), **{n: p.grad for n, p in model.named_parameters()
                                                       if "linear_attn" in n and p.grad is not None}}

    reference = train()
    assert calls  # transformers' function ran
    gated_delta_by_blocks(km.build(tiny_config(), seed=0))
    calls.clear()
    by_blocks = train()
    assert not calls  # on MPS the blocks ran in its place
    assert _gap(by_blocks, reference) < 1e-4
    assert _gap(train(seed=1), reference) > 1e-2
    inputs = {n: x.to("mps") for n, x in _rule_inputs(2).items()}
    with torch.no_grad():
        getattr(qwen_module, ko.GATED_DELTA)(*(inputs[n] for n in ("query", "key", "value", "g", "beta")),
                                             cu_seqlens=torch.tensor([0, 70, 150], device="mps"))
    assert calls == [1]  # packed sequences: transformers' function

