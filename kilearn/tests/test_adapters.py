"""T0: LoRA adapters — training, export in PEFT's layout, and attachment (the adapters spec)."""

import json

import pytest
import torch
from transformers import AutoModelForCausalLM

from kilearn import adapters as ka
from kilearn import checkpoint as ck
from kilearn import data as kd
from kilearn import loop
from kilearn import model as km
from kilearn import signals as ks

from kilearn.testing import sequences

pytestmark = pytest.mark.t0

# Both attention kinds of Qwen3.5 (full: q/k/v/o; linear: in_proj_qkv/out_proj) and the MLP.
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "out_proj", "gate_proj", "up_proj", "down_proj")


def _logits(model):
    ids = torch.randint(0, model.config.vocab_size, (4, 12), generator=torch.Generator().manual_seed(5))
    with torch.no_grad():
        return model.eval()(input_ids=ids).logits


@pytest.fixture
def base(config, tmp_path):
    ck.save(km.build(config, seed=0), tmp_path / "base", precision="fp32")
    model, manifest = ck.load(tmp_path / "base")
    return model, manifest


def _train_adapter(model, steps=10, alpha=32.0, params=None):
    params = params or ka.LoRA(TARGETS, rank=4, alpha=alpha)
    params.apply(model)  # the adapter weights must exist before the optimizer is built
    data = kd.TokenStream(sequences(16), seq_len=16, batch_size=4, seed=0)
    return loop.train(model, params, data, [ks.CrossEntropy()], "fp32",
                      optimizer=torch.optim.AdamW(model.parameters(), lr=1e-2), steps=steps)


def test_a_fresh_adapter_is_exactly_the_base(base):
    model, _ = base
    before = _logits(model)
    ka.LoRA(TARGETS, rank=4, alpha=32.0).apply(model)
    assert torch.equal(_logits(model), before)


def test_base_parameter_names_are_unchanged(base):
    model, _ = base
    names_before = set(km.stored_state(model))
    ka.LoRA(TARGETS, rank=4, alpha=32.0).apply(model)
    names_after = set(km.stored_state(model))
    assert names_before <= names_after
    assert all(".lora_" in n for n in names_after - names_before)


def test_training_moves_only_the_adapter(base):
    model, _ = base
    frozen = {n: t.clone() for n, t in km.stored_state(model).items()}
    history = _train_adapter(model)
    assert history[-1].loss["ce"] < history[0].loss["ce"]
    state = km.stored_state(model)
    assert all(torch.equal(state[n], frozen[n]) for n in frozen)  # every base weight bit-identical
    assert any(torch.count_nonzero(t) for n, t in ka.adapter_state(model).items() if ".lora_B." in n)


def test_a_target_that_matches_nothing_raises(base):
    model, _ = base
    with pytest.raises(KeyError, match="no_such_proj"):
        ka.LoRA(("q_proj", "no_such_proj"), rank=4, alpha=8.0).apply(model)


def test_save_and_attach_reproduce_the_adapted_model_exactly(base, config, tmp_path):
    model, base_manifest = base
    _train_adapter(model)
    manifest = ka.save(model, tmp_path / "adapter", base_manifest=base_manifest, precision="fp32")
    assert manifest["adapter"]["alpha"] == 32.0 and manifest["adapter"]["base_compat_key"] == base_manifest["digest"]

    fresh, _ = ck.load(tmp_path / "base")
    ka.attach(fresh, tmp_path / "adapter", base_manifest=base_manifest)
    assert torch.equal(_logits(fresh), _logits(model))


def test_an_adapter_is_refused_on_a_different_base(base, config, tmp_path):
    model, base_manifest = base
    _train_adapter(model, steps=2)
    ka.save(model, tmp_path / "adapter", base_manifest=base_manifest, precision="fp32")
    ck.save(km.build(config, seed=1), tmp_path / "other", precision="fp32")
    other, other_manifest = ck.load(tmp_path / "other")
    with pytest.raises(ValueError, match="trained on base"):
        ka.attach(other, tmp_path / "adapter", base_manifest=other_manifest)


def test_peft_reproduces_kilearn_exactly(base, tmp_path):
    """The independent loader for adapters: PEFT on HF's own base must give Kilearn's output. vLLM loads this layout."""
    from peft import PeftModel

    model, base_manifest = base
    _train_adapter(model)
    ka.save(model, tmp_path / "adapter", base_manifest=base_manifest, precision="fp32")
    hf_base = AutoModelForCausalLM.from_pretrained(str(tmp_path / "base"), dtype=torch.float32)
    peft_model = PeftModel.from_pretrained(hf_base, str(tmp_path / "adapter"))
    torch.testing.assert_close(_logits(peft_model), _logits(model), rtol=0, atol=1e-6)


def test_negative_control_peft_with_the_wrong_alpha_does_not_match(base, tmp_path):
    """If alpha didn't matter, the check above would pass for the scale-1.0-trained, 0.5-exported failure."""
    from peft import PeftModel

    model, base_manifest = base
    _train_adapter(model)
    ka.save(model, tmp_path / "adapter", base_manifest=base_manifest, precision="fp32")
    path = tmp_path / "adapter" / ka.CONFIG_FILE
    cfg = json.loads(path.read_text(encoding="utf-8"))
    cfg["lora_alpha"] = cfg["lora_alpha"] / 2
    path.write_text(json.dumps(cfg), encoding="utf-8")
    hf_base = AutoModelForCausalLM.from_pretrained(str(tmp_path / "base"), dtype=torch.float32)
    peft_model = PeftModel.from_pretrained(hf_base, str(tmp_path / "adapter"))
    assert float((_logits(peft_model) - _logits(model)).abs().max()) > 1e-4
    # …and Kilearn's own attach refuses the edited config outright.
    fresh, _ = ck.load(tmp_path / "base")
    with pytest.raises(ValueError, match="alpha"):
        ka.attach(fresh, tmp_path / "adapter", base_manifest=base_manifest)


def test_the_adapter_fingerprint_differs_from_the_base(base, tmp_path):
    """The fingerprint proves the adapter ran — the 'adapter never applied on device' incident."""
    from kilearn import fingerprint as fp

    model, base_manifest = base
    _train_adapter(model)
    ka.save(model, tmp_path / "adapter", base_manifest=base_manifest, precision="fp32")
    assert fp.max_abs_diff(fp.read(tmp_path / "adapter"), fp.read(tmp_path / "base")) > 1e-3


def test_a_base_checkpoint_cannot_be_saved_with_an_adapter_attached(base, tmp_path):
    model, _ = base
    ka.LoRA(TARGETS, rank=4, alpha=32.0).apply(model)
    with pytest.raises(ValueError, match="never merged"):
        ck.save(model, tmp_path / "merged", precision="fp32")


def test_an_optimizer_built_before_the_adapter_is_refused(base):
    """The incident this suite reproduced on its first run: the optimizer held only the frozen base, so the adapter
    trained for ten steps and never changed. The loop must refuse rather than train nothing."""
    model, _ = base
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)  # built before LoRA weights exist
    data = kd.TokenStream(sequences(16), seq_len=16, batch_size=4, seed=0)
    with pytest.raises(ValueError, match="not in the optimizer"):
        loop.train(model, ka.LoRA(TARGETS, rank=4, alpha=32.0), data, [ks.CrossEntropy()], "fp32",
                   optimizer=optimizer, steps=1)


def test_a_warm_started_adapter_names_the_adapter_it_continued_from(base, tmp_path):
    """lineage.parent is the warm start's provenance. attach() does not care; a registry does."""
    model, manifest = base
    _train_adapter(model, steps=2)
    shared = ka.save(model, tmp_path / "shared", base_manifest=manifest, precision="fp32")
    assert shared["lineage"]["parent"] is None
    _train_adapter(model, steps=2)
    task = ka.save(model, tmp_path / "task", base_manifest=manifest, precision="fp32", parent=shared["digest"])
    assert task["lineage"]["parent"] == shared["digest"] and task["digest"] != shared["digest"]
    with pytest.raises(ValueError, match="parent"):
        ka.save(model, tmp_path / "bad", base_manifest=manifest, precision="fp32", parent=123)


# Mixed ranks (the adapters spec, "Mixed ranks"): one adapter, another rank and alpha where an override selects.
# The three ways to select: one kind of module in every layer, every target under one block, one module in full. Each
# group's scale (alpha / rank) differs from the adapter's own 2.0, so an alpha lost on the way out shows.
MIXED = ka.LoRA(TARGETS, rank=4, alpha=8.0, overrides=(ka.Override("gate_proj", rank=8, alpha=24.0),
                                                       ka.Override("layers.3.self_attn.*", rank=2, alpha=5.0),
                                                       ka.Override("model.layers.0.mlp.up_proj", rank=1, alpha=1.5)))


def _expected(name):
    if name.endswith(".gate_proj"):
        return 8, 24.0
    if ".layers.3.self_attn." in name:
        return 2, 5.0
    return (1, 1.5) if name == "model.layers.0.mlp.up_proj" else (4, 8.0)


def _ranks(model):
    return {n: (m.rank, m.alpha) for n, m in ka.adapted_modules(model).items()}


def test_an_override_gives_the_modules_it_selects_another_rank(base):
    model, _ = base
    before = _logits(model)
    MIXED.apply(model)
    ranks = _ranks(model)
    assert len(ranks) == 22 and all(pair == _expected(n) for n, pair in ranks.items())
    assert sorted(set(ranks.values())) == [(1, 1.5), (2, 5.0), (4, 8.0), (8, 24.0)]
    for name, module in ka.adapted_modules(model).items():
        assert module.lora_A.weight.shape == (module.rank, module.in_features)
        assert module.lora_B.weight.shape == (module.out_features, module.rank)
        assert module.scale == module.alpha / module.rank
    assert torch.equal(_logits(model), before)  # every rank starts at the base


def test_a_mixed_rank_adapter_saves_and_attaches_exactly(base, tmp_path):
    model, base_manifest = base
    history = _train_adapter(model, params=MIXED)
    assert history[-1].loss["ce"] < history[0].loss["ce"]
    state = ka.adapter_state(model)
    assert all(torch.count_nonzero(t) for n, t in state.items() if ".lora_B." in n)  # every rank trained
    manifest = ka.save(model, tmp_path / "adapter", base_manifest=base_manifest, precision="fp32")

    info = manifest["adapter"]  # the rank most modules have, and each other module named in full
    overridden = sorted(n for n in _ranks(model) if _expected(n) != (4, 8.0))
    assert (info["rank"], info["alpha"]) == (4, 8.0) and len(overridden) == 9
    assert info["overrides"] == [{"pattern": n, "rank": _expected(n)[0], "alpha": _expected(n)[1]} for n in overridden]
    config = json.loads((tmp_path / "adapter" / ka.CONFIG_FILE).read_text(encoding="utf-8"))
    assert (config["r"], config["lora_alpha"]) == (4, 8.0)
    assert config["rank_pattern"] == {n.replace(".", "\\."): _expected(n)[0] for n in overridden}
    assert config["alpha_pattern"] == {n.replace(".", "\\."): _expected(n)[1] for n in overridden}

    fresh, _ = ck.load(tmp_path / "base")
    ka.attach(fresh, tmp_path / "adapter", base_manifest=base_manifest)
    assert _ranks(fresh) == _ranks(model) and torch.equal(_logits(fresh), _logits(model))
    # the attached adapter is the one MIXED describes, so a run that resumes with MIXED continues it…
    assert sorted(MIXED.apply(fresh)) == sorted(ka.adapter_state(fresh))
    # …and it saves as the artifact it was read from
    again = ka.save(fresh, tmp_path / "again", base_manifest=base_manifest, precision="fp32")
    assert again["adapter"] == info and again["tensors"] == manifest["tensors"]


def test_peft_reproduces_a_mixed_rank_adapter_exactly(base, tmp_path):
    """The independent loader again: PEFT reads each module's rank and alpha from rank_pattern and alpha_pattern."""
    from peft import PeftModel

    model, base_manifest = base
    _train_adapter(model, params=MIXED)
    ka.save(model, tmp_path / "adapter", base_manifest=base_manifest, precision="fp32")
    hf_base = AutoModelForCausalLM.from_pretrained(str(tmp_path / "base"), dtype=torch.float32)
    peft_model = PeftModel.from_pretrained(hf_base, str(tmp_path / "adapter"))
    loaded = {n.removeprefix("base_model.model."): (m.r["default"], m.lora_alpha["default"])
              for n, m in peft_model.named_modules() if hasattr(m, "lora_A")}
    assert loaded == _ranks(model)
    torch.testing.assert_close(_logits(peft_model), _logits(model), rtol=0, atol=1e-6)


def test_negative_control_peft_without_the_alpha_patterns_does_not_match(base, tmp_path):
    """If the per-module alphas did not matter, the check above would pass for an export that dropped them."""
    from peft import PeftModel

    model, base_manifest = base
    _train_adapter(model, params=MIXED)
    ka.save(model, tmp_path / "adapter", base_manifest=base_manifest, precision="fp32")
    path = tmp_path / "adapter" / ka.CONFIG_FILE
    cfg = json.loads(path.read_text(encoding="utf-8"))
    del cfg["alpha_pattern"]
    path.write_text(json.dumps(cfg), encoding="utf-8")
    hf_base = AutoModelForCausalLM.from_pretrained(str(tmp_path / "base"), dtype=torch.float32)
    peft_model = PeftModel.from_pretrained(hf_base, str(tmp_path / "adapter"))
    assert float((_logits(peft_model) - _logits(model)).abs().max()) > 1e-4
    fresh, _ = ck.load(tmp_path / "base")  # …and Kilearn's own attach refuses the edited config outright
    with pytest.raises(ValueError, match="adapter_config.json"):
        ka.attach(fresh, tmp_path / "adapter", base_manifest=base_manifest)
    assert not ka.adapted_modules(fresh)


@pytest.mark.parametrize("overrides, error, match", [
    ((ka.Override("no_such_proj", 8, 16.0),), KeyError, "no_such_proj"),
    ((ka.Override("embed_tokens", 8, 16.0),), KeyError, "selects no targeted module"),  # in the model, not a target
    ((ka.Override("layers.9.*", 8, 16.0),), KeyError, "layers.9"),
    ((ka.Override("gate_proj", 8, 16.0), ka.Override("layers.0.*", 2, 4.0)), ValueError, "both select"),
    ((ka.Override("gate_proj", 8, 16.0), ka.Override("gate_proj", 8, 16.0)), ValueError, "both select"),
    ((ka.Override("gate_proj", 0, 16.0),), ValueError, "rank"),
    ((ka.Override("gate_proj", 8.0, 16.0),), ValueError, "rank"),
    ((ka.Override("gate_proj", 8, float("inf")),), ValueError, "finite"),
    ((ka.Override("", 8, 16.0),), ValueError, "nonempty pattern"),
    ((("gate_proj", 8, 16.0),), ValueError, "Override"),
], ids=["no-match", "not-a-target", "no-such-layer", "overlap", "twice", "rank-0", "rank-float", "alpha-inf", "empty",
        "not-an-override"])
def test_an_override_that_cannot_be_honoured_is_refused_before_anything_changes(base, overrides, error, match):
    model, _ = base
    names = set(km.stored_state(model))
    with pytest.raises(error, match=match):
        ka.LoRA(TARGETS, rank=4, alpha=8.0, overrides=overrides).apply(model)
    assert not ka.adapted_modules(model) and set(km.stored_state(model)) == names


def test_a_mixed_rank_adapter_is_reapplied_only_as_itself(base):
    model, _ = base
    names = MIXED.apply(model)
    state = {n: t.clone() for n, t in ka.adapter_state(model).items()}
    assert MIXED.apply(model) == names  # the same specification again changes nothing
    same = ka.LoRA(TARGETS, rank=4, alpha=8.0, overrides=(  # other patterns that give every module the same rank
        ka.Override("mlp.gate_proj", 8, 24.0), ka.Override("model.layers.3.self_attn.?_proj", 2, 5.0),
        ka.Override("layers.0.mlp.up_proj", 1, 1.5)))
    assert same.apply(model) == names
    assert all(torch.equal(t, state[n]) for n, t in ka.adapter_state(model).items())
    for other in (ka.LoRA(TARGETS, rank=4, alpha=8.0),
                  ka.LoRA(TARGETS, rank=4, alpha=8.0, overrides=MIXED.overrides[:2]),
                  ka.LoRA(TARGETS, rank=4, alpha=8.0, overrides=(ka.Override("gate_proj", 8, 16.0),
                                                                 *MIXED.overrides[1:]))):
        with pytest.raises(ValueError, match="different specification"):
            other.apply(model)
    assert _ranks(model) == {n: _expected(n) for n in _ranks(model)}


def test_an_adapter_of_one_rank_is_the_artifact_it_always_was(base, tmp_path):
    model, base_manifest = base
    _train_adapter(model, steps=2)
    manifest = ka.save(model, tmp_path / "adapter", base_manifest=base_manifest, precision="fp32")
    assert set(manifest["adapter"]) == {"rank", "alpha", "targets", "moe_layout", "base_compat_key"}
    config = json.loads((tmp_path / "adapter" / ka.CONFIG_FILE).read_text(encoding="utf-8"))
    assert set(config) == {"peft_type", "task_type", "r", "lora_alpha", "target_modules", "lora_dropout", "bias",
                           "fan_in_fan_out", "use_rslora", "base_model_name_or_path"}


def test_an_artifact_records_the_rank_most_modules_have_and_names_the_others_in_full():
    def modules(**ranks):
        return {n.replace("_", "."): ka.LoRALinear(torch.nn.Linear(4, 4), r, 2.0 * r) for n, r in ranks.items()}

    assert ka._specification(modules(a_x=4, b_x=4, c_x=8)) == (4, 8.0, (ka.Override("c.x", 8, 16.0),))
    assert ka._specification(modules(a_x=8, b_x=8, c_x=4)) == (8, 16.0, (ka.Override("c.x", 4, 8.0),))
    assert ka._specification(modules(a_x=8, b_x=4)) == (4, 8.0, (ka.Override("a.x", 8, 16.0),))  # of equals, the smaller
    assert ka._specification(modules(a_x=4, b_x=4)) == (4, 8.0, ())
    # PEFT reads an override as the end of a module's name: a module whose whole name ends another's cannot be
    # given a rank of its own in this layout, and saying so beats an artifact PEFT would read differently
    with pytest.raises(ValueError, match="in full"):
        ka._specification(modules(x=2, a_x=4, b_x=4))
    assert ka._specification(modules(x=4, a_x=4, b_x=2)) == (4, 8.0, (ka.Override("b.x", 2, 4.0),))
