"""The Qwen 4 family (transformers' qwen4_exp, Qwen/Qwen4-35B-A3B): its declaration against the release configuration,
the experts and n-gram table merged as transformers' loader merges them, the sparse-attention selector that receives
no gradient by design, packed rows refused until G7 passes, and LoRA on each group of its non-expert linears."""

import json

import pytest
import torch
from transformers import AutoModelForCausalLM

from kilearn import adapters as ka
from kilearn import data as kd
from kilearn import loop
from kilearn import model as km
from kilearn import onboard
from kilearn import signals as ks
from kilearn.cli import onboard as script
from kilearn.testing import sequences

pytestmark = pytest.mark.t0

QWEN4 = "Qwen4ExpForCausalLM"
RELEASE = "qwen4-35b-a3b"

# The groups a study compares, by the last part of a module's name (how adapter targets select).
GROUPS = {
    "attention": ("q_proj", "k_proj", "v_proj", "o_proj"),
    "deltanet": ("in_proj_qkv", "in_proj_z", "out_proj"),
    "shared": ("gate_proj", "up_proj", "down_proj", "shared_expert_gate"),
}
GROUPS["all-non-expert"] = tuple(t for targets in GROUPS.values() for t in targets)


def _release(tmp_path, edit=None):
    raw = json.loads((script.FIXTURES / RELEASE / "release_config.json").read_text(encoding="utf-8"))
    release = onboard.RELEASES[raw["architectures"][0]]
    raw[release.text_config] = script.SHRINK[RELEASE](raw[release.text_config])
    if edit:
        edit(raw)
    (tmp_path / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    return tmp_path


def _model(tmp_path):
    """The shrunk release's text model, written by HF and loaded by kilearn's strict load."""
    (tmp_path / "release").mkdir()
    checkpoint = script.write_shrunk(RELEASE, tmp_path / "release")
    _, _, config, _, _ = onboard.resolve(checkpoint)
    model = km.build(config)
    tensors, _ = onboard.transform(onboard.read_hf(checkpoint), onboard.DECLARATIONS[QWEN4], config.model_type)
    state = km.stored_state(model)
    km.load_state_strict(model, {n: t.to(state[n].dtype) for n, t in tensors.items()})  # stored in bf16, as released
    return model, checkpoint


def test_g0_the_release_is_fully_accounted_for(tmp_path):
    result = onboard.g0(_release(tmp_path), onboard.DECLARATIONS[QWEN4])
    assert result["passed"], result


@pytest.mark.parametrize("key,value", [("mamba_ssm_dtype", "bfloat16"), ("full_attention_interval", 2)])
def test_g0_a_release_that_contradicts_a_hardcoded_value_fails(tmp_path, key, value):
    def edit(raw):
        raw["text_config"][key] = value

    assert not onboard.g0(_release(tmp_path, edit), onboard.DECLARATIONS[QWEN4])["passed"]


def test_g0_a_key_this_class_never_reads_fails(tmp_path):
    def edit(raw):
        raw["text_config"]["indexer_temperature"] = 0.5  # nothing in the class reads it

    result = onboard.g0(_release(tmp_path, edit), onboard.DECLARATIONS[QWEN4])
    assert not result["passed"] and "indexer_temperature" in result["undeclared"]


def test_the_experts_and_the_ngram_table_load_as_transformers_loads_them(tmp_path):
    """HF saves one tensor per expert; the class holds each layer's experts stacked. kilearn's strict load merges
    them by transformers' own rules: the same tensors, bit for bit, as transformers' from_pretrained gives."""
    ours, checkpoint = _model(tmp_path)
    saved = onboard.read_hf(checkpoint)
    assert any(".mlp.experts.0.gate_proj.weight" in n for n in saved)  # as saved: one tensor per expert
    assert any(".ngram_embedding.shard_1.weight" in n for n in saved)  # and the n-gram table in shards
    theirs = AutoModelForCausalLM.from_pretrained(checkpoint, dtype=torch.float32)
    a, b = km.stored_state(ours), km.stored_state(theirs)
    assert a.keys() == b.keys()
    assert all(torch.equal(a[n], b[n]) for n in a)
    assert a[next(n for n in a if n.endswith("mlp.experts.gate_up_proj"))].dim() == 3


def test_a_missing_expert_is_refused(tmp_path):
    checkpoint = script.write_shrunk(RELEASE, tmp_path)
    tensors = onboard.read_hf(checkpoint)
    del tensors[next(n for n in tensors if n.endswith("mlp.experts.1.down_proj.weight"))]
    with pytest.raises(ValueError, match="none missing"):
        onboard.transform(tensors, onboard.DECLARATIONS[QWEN4], "qwen4_exp_text")


def test_the_selector_is_declared_to_receive_no_gradient_and_g8_names_it_otherwise(tmp_path, monkeypatch):
    model, _ = _model(tmp_path)
    declared = onboard.no_gradient(model)
    assert declared and all(".self_attn.indexer." in n for n in declared)
    assert onboard.g8(model, steps=5)["no_gradient"] == []
    monkeypatch.setattr(onboard, "NO_GRADIENT", {})  # negative control: without the declaration G8 fails on it
    result = onboard.g8(model, steps=5)
    assert not result["passed"] and result["no_gradient"] == sorted(declared)


def test_the_record_carries_the_selector_and_require_refuses_a_change(tmp_path, monkeypatch):
    model, _ = _model(tmp_path)
    record = onboard.require(model, "fp32")
    assert record["no_gradient"] == onboard.NO_GRADIENT[QWEN4]
    monkeypatch.setitem(onboard.NO_GRADIENT, QWEN4, {"self_attn.indexer": "reworded"})
    with pytest.raises(onboard.NotOnboarded, match="no gradient by design changed"):
        onboard.require(model, "fp32")


def test_packed_rows_are_refused_until_g7_passes(tmp_path):
    model, _ = _model(tmp_path)
    assert not onboard.certifies_packing(onboard.require(model, "fp32"))
    ids = torch.randint(0, model.config.vocab_size, (1, 12))
    batch = ks.Batch(ids, ids, torch.ones_like(ids, dtype=torch.bool), {"segment_ids": torch.tensor([[0] * 6 + [1] * 6])})
    with pytest.raises(ValueError, match=r"does not certify segment isolation \(G7\)"):
        loop.step_loss(model, [batch], [ks.CrossEntropy()], precision="fp32")


def test_the_deltanet_layers_run_as_fp32_islands(tmp_path):
    model, _ = _model(tmp_path)
    assert onboard.fp32_modules(model, "bf16") == ("Qwen4ExpTextGatedDeltaNet",)
    layers = [m for m in model.modules() if type(m).__name__ == "Qwen4ExpTextGatedDeltaNet"]
    assert len(layers) == sum(t == "linear_attention" for t in model.config.layer_types) > 0


@pytest.mark.parametrize("group", sorted(GROUPS))
def test_lora_on_a_group_adapts_exactly_its_linears(tmp_path, group):
    model, _ = _model(tmp_path)
    targets = GROUPS[group]
    expected = sorted(n for n, m in model.named_modules()
                      if isinstance(m, torch.nn.Linear) and n.rsplit(".", 1)[-1] in targets)
    assert all(".experts." not in n and ".indexer." not in n for n in expected)
    ka.LoRA(targets, rank=4, alpha=8.0).apply(model)
    assert sorted(ka.adapted_modules(model)) == expected
    if group == "attention":
        assert all(".self_attn." in n for n in expected)
    if group == "deltanet":
        assert all(".linear_attn." in n for n in expected)
    if group == "shared":
        assert all(".mlp.shared_expert" in n for n in expected)


def test_the_router_is_not_a_linear_and_naming_it_is_refused(tmp_path):
    model, _ = _model(tmp_path)
    assert type(model.model.layers[0].mlp.gate).__name__ == "Qwen4ExpTextTopKRouter"
    with pytest.raises(KeyError, match="match no nn.Linear"):
        ka.LoRA(("gate",), rank=4, alpha=8.0).apply(model)


def test_training_all_non_expert_moves_only_the_adapter(tmp_path):
    model, _ = _model(tmp_path)
    before = {n: t.clone() for n, t in km.stored_state(model).items()}
    params = ka.LoRA(GROUPS["all-non-expert"], rank=4, alpha=8.0)
    params.apply(model)  # the adapter weights exist before the optimizer is built
    data = kd.TokenStream(sequences(16), seq_len=16, batch_size=4, seed=0)
    history = loop.train(model, params, data, [ks.CrossEntropy()], "fp32",
                         optimizer=torch.optim.AdamW(model.parameters(), lr=1e-2), steps=5)
    assert history[-1].loss["ce"] < history[0].loss["ce"]
    after = km.stored_state(model)
    assert all(torch.equal(before[n], after[n]) for n in before)  # the base, experts and table untouched
    moved = [n for n, p in ka.adapter_state(model).items() if n.endswith("lora_B.weight") and torch.count_nonzero(p)]
    assert moved


# --- the n-gram table in host memory ------------------------------------------------------------------------------

TABLE = "ple.ple_embedding.ngram_embedding"


def _fresh(tmp_path, name):
    folder = tmp_path / name
    folder.mkdir()
    return _model(folder)[0]


def test_the_ngram_table_is_declared_to_stay_in_host_memory(tmp_path):
    model = _fresh(tmp_path, "m")
    held = onboard.host_resident(model)
    assert held and all(n.endswith("." + TABLE) for n in held)
    assert len(held) == len(model.config.ple_layer_ids)  # one table a per-layer-embedding layer


def test_placing_the_model_moves_everything_but_the_table(tmp_path):
    """`meta` stands in for an accelerator: every parameter and buffer moves there but the declared table's."""
    model = _fresh(tmp_path, "m")
    held = onboard.host_resident(model)
    km.place(model, "meta", host=held)
    on_host = {n for n, t in [*model.named_parameters(), *model.named_buffers()] if t.device.type == "cpu"}
    assert on_host == {f"{h}.weight" for h in held}
    negative = _fresh(tmp_path, "n")  # negative control: placed without the declaration, the table moves too
    km.place(negative, "meta")
    assert all(t.device.type == "meta" for t in (*negative.parameters(), *negative.buffers()))


def test_a_declared_table_that_is_not_a_lookup_is_refused(tmp_path, monkeypatch):
    model = _fresh(tmp_path, "m")
    monkeypatch.setitem(onboard.HOST_RESIDENT, QWEN4, {"ple.key_proj": "a linear, not a table"})
    with pytest.raises(onboard.NotOnboarded, match="not a lookup table"):
        onboard.host_resident(model)


@pytest.mark.parametrize("device", ["cuda", "mps"])
def test_a_load_onto_a_device_keeps_the_table_on_the_host(tmp_path, device):
    from kilearn import checkpoint as ck

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA hardware unavailable")
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS hardware unavailable")
    model = _fresh(tmp_path, "m")
    ck.save(model, tmp_path / "artifact", precision="fp32")
    loaded, _ = ck.load(tmp_path / "artifact", device=device)
    assert {t.device.type for t in loaded.parameters()} == {"cpu", device}
    on_host = {n for n, t in [*loaded.named_parameters(), *loaded.named_buffers()] if t.device.type == "cpu"}
    assert on_host == {f"{h}.weight" for h in onboard.host_resident(loaded)}
    table = next(n for n in on_host)
    assert torch.equal(dict(loaded.named_parameters())[table], dict(model.named_parameters())[table])


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS hardware unavailable")
def test_with_the_table_on_the_host_the_model_computes_as_on_one_device(tmp_path, monkeypatch):
    """And the baseline admits it (onboard.require), where a model on two devices is otherwise refused."""
    model = _fresh(tmp_path, "m")
    ids = torch.randint(0, model.config.vocab_size, (2, 16), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        want = model(input_ids=ids).logits
    km.place(model, "mps", host=onboard.host_resident(model))
    assert dict(model.named_parameters())[f"{onboard.host_resident(model)[0]}.weight"].device.type == "cpu"
    with torch.no_grad():
        got = model(input_ids=ids.to("mps")).logits.cpu()
    assert torch.allclose(got, want, rtol=1e-4, atol=1e-5), float((got - want).abs().max())
    assert onboard.require(model, "fp32")["architecture"] == QWEN4
    monkeypatch.setitem(onboard.HOST_RESIDENT, QWEN4, {})  # negative control: undeclared, two devices are refused
    with pytest.raises(onboard.NotOnboarded, match="single device"):
        onboard.require(model, "fp32")
