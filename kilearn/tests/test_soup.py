"""T0: the soup, one adapter whose update is the weighted mean of several adapters' updates, exactly (adapters.soup)."""

import json

import pytest
import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM

from kilearn import adapters as ka
from kilearn import checkpoint as ck
from kilearn import fingerprint as fp
from kilearn import model as km
from kilearn import onboard
from kilearn import params as kp
from kilearn.testing import tiny_config

pytestmark = pytest.mark.t0

TARGETS = ("q_proj", "v_proj", "in_proj_qkv", "out_proj", "gate_proj", "down_proj")
WEIGHTS = (0.50, 0.35, 0.15)


def _logits(model):
    ids = torch.randint(0, model.config.vocab_size, (4, 12), generator=torch.Generator().manual_seed(5))
    with torch.no_grad():
        return model.eval()(input_ids=ids).logits


@pytest.fixture
def base(tmp_path):
    ck.save(km.build(tiny_config(), seed=0), tmp_path / "base", precision="fp32")
    return tmp_path / "base"


def _loaded(path):
    return ck.load(path)


def _adapter(path, out, seed, params=None, near=None, scale=1.0):
    """An adapter of `params` drawn from `seed`, B off zero so it changes the model; with `near`, the tensors of
    another adapter moved a little (`scale`), as the next checkpoint of the same run is."""
    model, manifest = _loaded(path)
    torch.manual_seed(seed)
    (params or ka.LoRA(TARGETS, rank=4, alpha=8.0)).apply(model)
    g = torch.Generator().manual_seed(seed + 100)
    with torch.no_grad():
        for name, module in ka.adapted_modules(model).items():
            for ab in ("lora_A", "lora_B"):
                w = getattr(module, ab).weight
                if near is None:
                    if ab == "lora_B":
                        w.copy_(torch.randn(w.shape, generator=g) * 0.2)
                else:
                    w.copy_(near[f"{ka.PEFT_PREFIX}{name}.{ab}.weight"] + scale * torch.randn(w.shape, generator=g))
    ka.save(model, out, base_manifest=manifest, precision="fp32", step=seed)
    return out


def _sources(base, tmp_path, n=3, **kw):
    return [_adapter(base, tmp_path / f"a{i}", seed=i + 1, **kw) for i in range(n)]


def _merged(base, sources, weights):
    """The base with sum_i w_i scale B_i A_i added to each targeted weight, in fp32: the mean of the updates."""
    model, _ = _loaded(base)
    for src, w in zip(sources, weights):
        manifest, stored = ka.verify(src)
        alphas = {o["pattern"]: o["alpha"] for o in manifest["adapter"].get("overrides", ())}  # full module names
        for name, module in model.named_modules():
            key = f"{ka.PEFT_PREFIX}{name}.lora_A.weight"
            if key in stored:
                a, b = stored[key], stored[f"{ka.PEFT_PREFIX}{name}.lora_B.weight"]
                scale = alphas.get(name, manifest["adapter"]["alpha"]) / a.shape[0]
                with torch.no_grad():
                    module.weight += w * scale * (b @ a)
    return model


def _ab_averaged(base, sources, weights):
    """The other soup: A and B each averaged on its own, which is not the mean of the updates."""
    model, _ = _loaded(base)
    ka.LoRA(TARGETS, rank=4, alpha=8.0).apply(model)
    stored = [load_file(str(s / ka.WEIGHTS_FILE)) for s in sources]
    with torch.no_grad():
        for name, module in ka.adapted_modules(model).items():
            for ab in ("lora_A", "lora_B"):
                key = f"{ka.PEFT_PREFIX}{name}.{ab}.weight"
                getattr(module, ab).weight.copy_(sum(w * s[key] for w, s in zip(weights, stored)))
    return model


def _souped(base, tmp_path, sources, weights=WEIGHTS, **kw):
    model, manifest = _loaded(base)
    written = ka.soup(model, sources, weights, tmp_path / "soup", base_manifest=manifest, precision="fp32", **kw)
    fresh, _ = _loaded(base)
    ka.attach(fresh, tmp_path / "soup", base_manifest=manifest)
    return written, fresh


def test_the_soup_is_the_weighted_mean_of_the_updates(base, tmp_path):
    sources = _sources(base, tmp_path)
    written, souped = _souped(base, tmp_path, sources)
    torch.testing.assert_close(_logits(souped), _logits(_merged(base, sources, WEIGHTS)), rtol=0, atol=2e-5)
    # Its rank is three times the sources', its alpha too: the same scale.
    assert (written["adapter"]["rank"], written["adapter"]["alpha"]) == (12, 24.0)
    assert written["lineage"]["parent"] is None and written["lineage"]["step"] == 0
    assert written["lineage"]["soup"] == [{"digest": ka.verify(s)[0]["digest"], "step": i + 1, "weight": w}
                                          for i, (s, w) in enumerate(zip(sources, WEIGHTS))]


def test_negative_control_averaging_a_and_b_is_not_the_mean_of_separate_runs(base, tmp_path):
    """If the check above could not tell the two soups apart, it would pass for the other one."""
    sources = _sources(base, tmp_path)
    exact = _logits(_merged(base, sources, WEIGHTS))
    assert float((_logits(_ab_averaged(base, sources, WEIGHTS)) - exact).abs().max()) > 1e-3


def test_checkpoints_of_one_run_soup_exactly_and_close_to_averaging_a_and_b(base, tmp_path):
    first = _adapter(base, tmp_path / "c0", seed=1)
    near = load_file(str(first / ka.WEIGHTS_FILE))
    sources = [first] + [_adapter(base, tmp_path / f"c{i}", seed=i + 1, near=near, scale=1e-3) for i in (1, 2)]
    _, souped = _souped(base, tmp_path, sources)
    exact = _logits(_merged(base, sources, WEIGHTS))
    torch.testing.assert_close(_logits(souped), exact, rtol=0, atol=2e-5)
    gap = float((_logits(_ab_averaged(base, sources, WEIGHTS)) - exact).abs().max())
    assert gap < 1e-3  # the cross terms are small this close together, and not zero
    assert gap > 0


def test_peft_reproduces_the_soup_exactly(base, tmp_path):
    """The independent loader: PEFT on HF's own base gives the soup's output. vLLM loads this layout."""
    from peft import PeftModel

    sources = _sources(base, tmp_path)
    _, souped = _souped(base, tmp_path, sources)
    hf_base = AutoModelForCausalLM.from_pretrained(str(base), dtype=torch.float32)
    peft_model = PeftModel.from_pretrained(hf_base, str(tmp_path / "soup"))
    torch.testing.assert_close(_logits(peft_model), _logits(souped), rtol=0, atol=1e-6)


def test_a_mixed_rank_soup_keeps_each_modules_scale(base, tmp_path):
    mixed = ka.LoRA(TARGETS, rank=4, alpha=8.0, overrides=(ka.Override("gate_proj", rank=8, alpha=24.0),
                                                           ka.Override("model.layers.3.self_attn.q_proj", 2, 5.0)))
    sources = _sources(base, tmp_path, n=2, params=mixed)
    written, souped = _souped(base, tmp_path, sources, weights=(0.25, 0.75))
    torch.testing.assert_close(_logits(souped), _logits(_merged(base, sources, (0.25, 0.75))), rtol=0, atol=2e-5)
    ranks = {n: (m.rank, m.alpha) for n, m in ka.adapted_modules(souped).items()}
    assert ranks["model.layers.3.self_attn.q_proj"] == (4, 10.0)
    assert {r for n, r in ranks.items() if n.endswith("gate_proj")} == {(16, 48.0)}
    assert written["adapter"]["rank"] == 8 and written["adapter"]["alpha"] == 16.0


def test_the_models_own_adapter_is_back_once_the_soup_is_written(base, tmp_path):
    """A trainer soups its run's checkpoints on the model it is training: that model's adapter, its parameters, what
    trains and the RNG are as they were."""
    sources = _sources(base, tmp_path)
    model, manifest = _loaded(base)
    torch.manual_seed(9)
    ka.LoRA(TARGETS, rank=4, alpha=8.0).apply(model)
    with torch.no_grad():
        for module in ka.adapted_modules(model).values():
            module.lora_B.weight.normal_()
    before, params = _logits(model), dict(model.named_parameters())
    grads = {n: p.requires_grad for n, p in params.items()}
    rng = torch.get_rng_state()
    ka.soup(model, sources, WEIGHTS, tmp_path / "soup", base_manifest=manifest, precision="fp32")
    assert torch.equal(torch.get_rng_state(), rng)
    after = dict(model.named_parameters())
    assert after.keys() == params.keys() and all(after[n] is params[n] for n in params)
    assert {n: p.requires_grad for n, p in after.items()} == grads
    assert torch.equal(_logits(model), before)
    # …and the soup is the soup, not the model's adapter: its fingerprint is the merged mean's.
    reference = fp.verify(tmp_path / "soup", ka.verify(tmp_path / "soup")[0]["fingerprint"])
    ids = fp.probe_ids(tmp_path / "soup", ka.verify(tmp_path / "soup")[0]["fingerprint"])
    torch.testing.assert_close(fp.compute(_merged(base, sources, WEIGHTS), ids), reference, rtol=0, atol=2e-5)


def test_on_a_held_base_the_soup_is_written_as_it_serves(tmp_path):
    """A bf16 base held in its dtype: the soup's A and B are in the layer's dtype, as every adapter on it is. Each A
    is a source's as it served; each weighted B is rounded once."""
    model = km.build(tiny_config(), dtype=torch.bfloat16, seed=0)
    for module in model.modules():  # a released bf16 model as imported: its fp32 islands in fp32
        if type(module).__name__ in onboard.fp32_modules(model, "bf16"):
            module.float()
    kp.hold_base(model.requires_grad_(False), torch.bfloat16)
    ck.save(model, tmp_path / "base", precision="bf16")
    sources = []
    for i in range(3):
        m, manifest = ck.load(tmp_path / "base", stored_dtypes=True)
        torch.manual_seed(i + 1)
        ka.LoRA(("q_proj", "v_proj"), rank=4, alpha=8.0).apply(m)
        g = torch.Generator().manual_seed(i + 100)
        with torch.no_grad():
            for module in ka.adapted_modules(m).values():
                module.lora_B.weight.copy_(torch.randn(module.lora_B.weight.shape, generator=g) * 0.2)
        m.requires_grad_(False)
        ka.save(m, tmp_path / f"a{i}", base_manifest=manifest, precision="bf16")
        sources.append(tmp_path / f"a{i}")
    held, manifest = ck.load(tmp_path / "base", stored_dtypes=True)
    written = ka.soup(held, sources, WEIGHTS, tmp_path / "soup", base_manifest=manifest, precision="bf16")
    stored = load_file(str(tmp_path / "soup" / ka.WEIGHTS_FILE))
    assert {t.dtype for t in stored.values()} == {torch.bfloat16}
    parts = [load_file(str(s / ka.WEIGHTS_FILE)) for s in sources]
    for key, t in stored.items():
        if ".lora_A." in key:
            assert torch.equal(t, torch.cat([p[key] for p in parts], 0))
        else:
            want = torch.cat([w * p[key].float() for w, p in zip(WEIGHTS, parts)], 1)
            assert torch.equal(t, want.bfloat16())
    served, again = ck.load(tmp_path / "base", stored_dtypes=True)
    ka.attach(served, tmp_path / "soup", base_manifest=again)
    served.requires_grad_(False)
    ids = fp.probe_ids(tmp_path / "soup", written["fingerprint"])
    assert torch.equal(fp.compute(served, ids, precision="bf16"), fp.verify(tmp_path / "soup", written["fingerprint"]))


def test_the_factors_soup_keeps_the_rank_and_averages_each_factor(base, tmp_path):
    """form="factors": A = sum_i w_i A_i and B = sum_i w_i B_i, summed in fp32 in the sources' order, the rank and
    alpha the sources'. It is the A/B-averaging soup the negative control above tells apart from the exact one."""
    sources = _sources(base, tmp_path)
    written, souped = _souped(base, tmp_path, sources, form="factors")
    assert (written["adapter"]["rank"], written["adapter"]["alpha"]) == (4, 8.0)
    assert written["lineage"]["soup_form"] == "factors" and len(written["lineage"]["soup"]) == 3
    stored = load_file(str(tmp_path / "soup" / ka.WEIGHTS_FILE))
    parts = [load_file(str(s / ka.WEIGHTS_FILE)) for s in sources]
    for key, t in stored.items():
        want = parts[0][key].float() * WEIGHTS[0]
        for w, p in zip(WEIGHTS[1:], parts[1:]):
            want.add_(p[key].float(), alpha=w)
        assert torch.equal(t, want)
    torch.testing.assert_close(_logits(souped), _logits(_ab_averaged(base, sources, WEIGHTS)), rtol=0, atol=2e-5)
    (tmp_path / "x").mkdir()
    exact, _ = _souped(base, tmp_path / "x", sources)
    assert exact["lineage"]["soup_form"] == "exact"


def test_on_a_held_base_the_factors_soup_rounds_each_factor_once(tmp_path):
    """On a bf16 base held in its dtype, each averaged A and B is the fp32 sum of the sources' as they serve, rounded
    once to bf16: a soup of PEFT folders made the same way gives the same bytes."""
    model = km.build(tiny_config(), dtype=torch.bfloat16, seed=0)
    for module in model.modules():
        if type(module).__name__ in onboard.fp32_modules(model, "bf16"):
            module.float()
    kp.hold_base(model.requires_grad_(False), torch.bfloat16)
    ck.save(model, tmp_path / "base", precision="bf16")
    sources = []
    for i in range(3):
        m, manifest = ck.load(tmp_path / "base", stored_dtypes=True)
        torch.manual_seed(i + 1)
        ka.LoRA(("q_proj", "v_proj"), rank=4, alpha=8.0).apply(m)
        g = torch.Generator().manual_seed(i + 100)
        with torch.no_grad():
            for module in ka.adapted_modules(m).values():
                module.lora_B.weight.copy_(torch.randn(module.lora_B.weight.shape, generator=g) * 0.2)
        m.requires_grad_(False)
        ka.save(m, tmp_path / f"a{i}", base_manifest=manifest, precision="bf16")
        sources.append(tmp_path / f"a{i}")
    held, manifest = ck.load(tmp_path / "base", stored_dtypes=True)
    ka.soup(held, sources, WEIGHTS, tmp_path / "soup", base_manifest=manifest, precision="bf16", form="factors")
    stored = load_file(str(tmp_path / "soup" / ka.WEIGHTS_FILE))
    parts = [load_file(str(s / ka.WEIGHTS_FILE)) for s in sources]
    for key, t in stored.items():
        want = parts[0][key].float() * WEIGHTS[0]
        for w, p in zip(WEIGHTS[1:], parts[1:]):
            want.add_(p[key].float(), alpha=w)
        assert t.dtype == torch.bfloat16 and torch.equal(t, want.bfloat16())


def test_an_unknown_soup_form_is_refused(base, tmp_path):
    with pytest.raises(ValueError, match="form"):
        _souped(base, tmp_path, _sources(base, tmp_path), form="svd")


@pytest.mark.parametrize("weights, match", [
    ((0.5, 0.3, 0.1), "sum to 1"),
    ((0.5, 0.6, -0.1), "positive"),
    ((0.5, 0.5, 0.0), "positive"),
    ((0.5, 0.5, float("nan")), "finite"),
    ((0.5, 0.5), "one weight per adapter"),
    ((True, 0.0, 0.0), "numbers"),
])
def test_weights_that_are_not_a_mean_are_refused(base, tmp_path, weights, match):
    sources = _sources(base, tmp_path)
    model, manifest = _loaded(base)
    with pytest.raises(ValueError, match=match):
        ka.soup(model, sources, weights, tmp_path / "soup", base_manifest=manifest, precision="fp32")
    assert not (tmp_path / "soup").exists()


def test_what_cannot_be_souped_is_refused_before_anything_is_written(base, tmp_path):
    sources = _sources(base, tmp_path)
    model, manifest = _loaded(base)

    def refused(match, srcs, weights=WEIGHTS, on=model):
        with pytest.raises(ValueError, match=match):
            ka.soup(on, srcs, weights, tmp_path / "soup", base_manifest=manifest, precision="fp32")
        assert not (tmp_path / "soup").exists()

    refused("two adapters or more", sources[:1], (1.0,))
    refused("appears twice", [sources[0], sources[0], sources[1]])
    other_rank = _adapter(base, tmp_path / "r8", seed=7, params=ka.LoRA(TARGETS, rank=8, alpha=16.0))
    refused("specification", [sources[0], sources[1], other_rank])
    other_targets = _adapter(base, tmp_path / "qv", seed=8, params=ka.LoRA(("q_proj", "v_proj"), 4, 8.0))
    refused("specification", [sources[0], sources[1], other_targets])

    ck.save(km.build(tiny_config(), seed=1), tmp_path / "other", precision="fp32")
    foreign = _adapter(tmp_path / "other", tmp_path / "foreign", seed=9)
    refused("trained on base", [sources[0], sources[1], foreign])

    ka.LoRA(("up_proj",), rank=2, alpha=2.0).apply(model)  # a LoRA the soup does not cover
    refused("outside the soup's targets", sources)

    banked, _ = _loaded(base)
    ka.Bank(TARGETS, (ka.Slot(4, 8.0, 0), ka.Slot(4, 8.0, 1))).apply(banked)
    refused("banks cannot be mixed", sources, on=banked)


def test_an_edited_source_is_refused(base, tmp_path):
    sources = _sources(base, tmp_path)
    path = sources[1] / ka.CONFIG_FILE
    cfg = json.loads(path.read_text(encoding="utf-8"))
    cfg["lora_alpha"] = 4.0
    path.write_text(json.dumps(cfg), encoding="utf-8")
    model, manifest = _loaded(base)
    with pytest.raises(ValueError, match="hash"):
        ka.soup(model, sources, WEIGHTS, tmp_path / "soup", base_manifest=manifest, precision="fp32")
