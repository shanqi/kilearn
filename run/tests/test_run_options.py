"""T0: a recipe's `run_options` (`RunOptions` fields in the recipe and its digest) and what a backend does with them
(`kilearn_run.device.defaults.run_options`, `prepare`). Moved from the downstream project that wrote them (their names
are kept)."""

import copy

import pytest
import torch
from kilearn import model as km
from kilearn.testing import tiny_config

from kilearn_run import recipe as rc
from kilearn_run.device import backend_for
from kilearn_run.device import defaults as dd

pytestmark = pytest.mark.t0

OPT = rc.OptimizerSpec(kind="adamw", lr=1e-3, betas=(0.9, 0.95), weight_decay=0.0, eps=1e-8)
FULL = rc.ParamsSpec(kind="full", targets=None, rank=None, alpha=None)

# test_recipe.py's valid recipe and its variants, kept here too so that each file runs alone
VALID = {
    "name": "tiny-copy",
    "base": "base/artifact",
    "data": "data/compiled",
    "backend": "torch:cpu",
    "precision": "fp32",
    "base_dtype": "fp32",
    "admission": "strict",
    "params": {"kind": "full", "targets": None, "rank": None, "alpha": None},
    "signals": [{"kind": "ce"}],
    "optimizer": {"kind": "adamw", "lr": 1.0e-2, "betas": [0.9, 0.95], "weight_decay": 0.0, "eps": 1.0e-8},
    "schedule": {"kind": "cosine", "warmup_steps": 5, "min_lr_ratio": 0.1},
    "steps": 60,
    "batch": {"rows": 8, "micro_batches": 2, "seq_len": 32, "positions": None},
    "max_grad_norm": 1.0,
    "seed": 0,
    "eval": {"every": 20, "split": "test", "rows": 16},
    "checkpoint": {"every": 30, "keep": 1},
    "controls": ["shuffled_labels"],
    "activation_checkpointing": False,
    "deterministic": False,
    "tf32": False,
    "length_grouping": False,
}


def variant(**changes):
    data = copy.deepcopy(VALID)
    for dotted, value in changes.items():
        cursor = data
        parts = dotted.split("__")
        for p in parts[:-1]:
            cursor = cursor[p]
        cursor[parts[-1]] = value
    return data


@pytest.fixture
def sdp_flags():
    """The SDP kernel flags are the process's: put them back after a test sets them."""
    held = (torch.backends.cuda.cudnn_sdp_enabled(), torch.backends.cuda.mem_efficient_sdp_enabled(),
            torch.backends.cuda.flash_sdp_enabled(), torch.backends.cuda.math_sdp_enabled())
    yield
    for enable, on in zip((torch.backends.cuda.enable_cudnn_sdp, torch.backends.cuda.enable_mem_efficient_sdp,
                           torch.backends.cuda.enable_flash_sdp, torch.backends.cuda.enable_math_sdp), held):
        enable(on)


def test_a_recipe_without_run_options_has_the_digest_it_had():
    plain = rc.from_dict(VALID)
    assert "run_options" not in plain.to_dict() and plain.run_options == {}
    assert rc.from_dict(variant(run_options={})).digest == plain.digest
    assert rc.from_dict(plain.to_dict()) == plain


def test_every_run_option_given_is_in_the_digest_and_written_one_way():
    def digest(**options):
        return rc.from_dict(variant(activation_checkpointing=True, run_options=options)).digest

    base = rc.from_dict(variant(activation_checkpointing=True)).digest
    compiled = digest(compile=["Qwen3_5RMSNorm", "LoRALinear"])
    assert compiled == digest(compile=["LoRALinear", "Qwen3_5RMSNorm"]) != base  # names are sorted
    assert digest(recompute={"keep_every": 3}) not in (base, digest(recompute={"keep_every": 2}), compiled)
    assert digest(sdp_backends=["math", "flash", "efficient"]) == digest(sdp_backends=["efficient", "flash", "math"])
    # a key given is kept even at kilearn-run's default: on MPS it overrides a project's default
    kept = rc.from_dict(variant(run_options={"mps_pool_trim": False}))
    assert kept.run_options == {"mps_pool_trim": False} and kept.digest != rc.from_dict(VALID).digest
    assert rc.from_dict(kept.to_dict()) == kept
    # a sweep can set them as a whole
    assert rc.with_overrides(rc.from_dict(VALID), {"run_options": {"compile": ["LoRALinear"]}}).run_options == {
        "compile": ["LoRALinear"]}


@pytest.mark.parametrize("options, says", [
    ({"compile_all": True}, "no field"),                           # a misspelt option is refused by name
    ({"compile": "LoRALinear"}, "collection of names"),
    ({"sdp_backends": ["cudnn", "turbo"]}, "unknown"),
    ({"tf32": True}, "fields of their own"),                       # one place each: the recipe's own tf32 field
    ({"deterministic": True}, "fields of their own"),
    ({"recompute": {"keep_every": 3}}, "activation_checkpointing: true"),
    ({"recompute": {"keep_every": 1}}, "2 or more"),
    ("compile", "mapping"),
])
def test_run_options_are_refused_by_name(options, says):
    with pytest.raises(rc.RecipeError, match=says):
        rc.from_dict(variant(run_options=options))


def test_keep_every_recomputes_exactly_the_layers_the_old_lever_did():
    """A downstream lever "keep every K-th layer" turned every layer's checkpointing on, then off for layers 0, K,
    2K, ... (i % K != 0 recomputes), counting transformers' GradientCheckpointingLayers in module order;
    `recompute: {keep_every: K}` recomputes exactly those."""
    from transformers.modeling_layers import GradientCheckpointingLayer

    def layers(model):
        return [m for m in model.modules() if isinstance(m, GradientCheckpointingLayer)]

    config = tiny_config().to_dict()
    config.update(num_hidden_layers=7, layer_types=["linear_attention"] * 3 + ["full_attention"] + [
        "linear_attention"] * 3)
    for keep in (2, 3):
        old = km.build(config, seed=0)
        old.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        for i, layer in enumerate(layers(old)):
            layer.gradient_checkpointing = i % keep != 0
        new = km.build(config, seed=0)
        km.recompute_layers(new, **dd.run_options("cpu", {"recompute": {"keep_every": keep}},
                                                  activation_checkpointing=True).recompute.record())
        assert [m.gradient_checkpointing for m in layers(new)] == [m.gradient_checkpointing for m in layers(old)]
        assert km.recomputed(new) == tuple(i for i in range(7) if i % keep)


def test_prepare_applies_a_recipe_s_run_options_and_records_them(tiny_base, admit, sdp_flags):
    backend = backend_for("torch:cpu")
    plain = backend.prepare(backend.load(tiny_base, base_dtype="fp32"), params=FULL, precision="fp32",
                            optimizer=OPT, admit=admit,
                            activation_checkpointing=True)
    assert km.recomputed(plain.loaded.model) == (0, 1, 2, 3)  # every layer, as before
    assert "run_options" not in backend.facts()  # a recipe without run_options keeps the facts it had
    given = {"recompute": {"keep_every": 2}, "sdp_backends": ["efficient", "flash", "math"]}
    session = backend.prepare(backend.load(tiny_base, base_dtype="fp32"), params=FULL, precision="fp32",
                              optimizer=OPT, admit=admit,
                              activation_checkpointing=True, run_options=given)
    assert km.recomputed(session.loaded.model) == (1, 3)
    assert not torch.backends.cuda.cudnn_sdp_enabled() and torch.backends.cuda.flash_sdp_enabled()
    facts = backend.facts()
    assert facts["run_options"] == given
    assert facts["run_options_applied"]["recomputed_layers"] == [1, 3]
    assert {"recompute", "sdp_backends", "tf32"} <= set(facts["run_options_applied"]["applied"])

