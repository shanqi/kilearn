"""T0: the onboarding gate and the support record (the onboarding spec). Every gate has a negative control."""

import dataclasses
import json
import subprocess
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, LlamaConfig

from kilearn import data as kd
from kilearn import loop
from kilearn import model as km
from kilearn import onboard
from kilearn import params as kp
from kilearn import signals as ks

from kilearn.testing import kilearn_records, patched, sequences, tiny_config

pytestmark = pytest.mark.t0

QWEN = "Qwen3_5ForCausalLM"


def _hf_checkpoint(path: Path, config=None, config_edit=None, tensor_edit=None) -> Path:
    """An HF checkpoint written by HF itself (save_pretrained), optionally edited the way real releases differ."""
    torch.manual_seed(0)
    AutoModelForCausalLM.from_config(config or tiny_config()).save_pretrained(path)
    if config_edit:
        raw = json.loads((path / "config.json").read_text(encoding="utf-8"))
        config_edit(raw)
        (path / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    if tensor_edit:
        f = path / "model.safetensors"
        tensors = load_file(str(f))
        tensor_edit(tensors)
        save_file(tensors, str(f), metadata={"format": "pt"})
    return path


def _gate(path, **kw):
    """The gate's evidence for this checkpoint: {"gates": ..., "passed": ...}."""
    return onboard.gate(path, "fp32", source="test", write=False, **kw)["evidence"]["test"]


def test_the_test_architecture_passes(tmp_path):
    record = _gate(_hf_checkpoint(tmp_path))
    assert record["passed"], record["gates"]
    assert record["gates"]["G1"]["loaded"] > 0 and record["gates"]["G1"]["dropped"] == 0


# G0 — config coverage


def test_g0_a_key_the_model_never_reads_fails(tmp_path):
    """A Gemma-style softcap set on an architecture that has none: accepted by HF, silently ignored."""
    g0 = _gate(_hf_checkpoint(tmp_path, config_edit=lambda c: c.update(final_logit_softcapping=30.0)))["gates"]["G0"]
    assert not g0["passed"] and g0["undeclared"] == ["final_logit_softcapping"]


def test_g0_an_unread_nested_key_fails(tmp_path):
    """A YaRN factor under rope_type "default": the scaling a long-context release relies on, never applied."""
    edit = lambda c: c["rope_parameters"].update(factor=4.0)
    g0 = _gate(_hf_checkpoint(tmp_path, config_edit=edit))["gates"]["G0"]
    assert not g0["passed"] and g0["undeclared"] == ["rope_parameters.factor"]


def test_g0_a_mirror_that_disagrees_with_what_the_model_reads_fails(tmp_path):
    """HF keeps rope_parameters and silently drops the top-level value on a conflict."""
    g0 = _gate(_hf_checkpoint(tmp_path, config_edit=lambda c: c.update(partial_rotary_factor=0.5)))["gates"]["G0"]
    assert not g0["passed"] and "partial_rotary_factor=0.5" in g0["mirror_conflicts"][0]


def test_g0_vacuous_tracking_is_caught(tmp_path, monkeypatch):
    """If something read every key (a to_dict() in a constructor), coverage would pass vacuously. The canary says so."""
    original = onboard._consumed
    monkeypatch.setattr(onboard, "_consumed", lambda config: original(config) | set(vars(config)))
    g0 = _gate(_hf_checkpoint(tmp_path))["gates"]["G0"]
    assert not g0["passed"] and g0["tracking_vacuous"]


# G1 — name identity


def _extra_head(tensors):
    tensors["mtp.fc.weight"] = torch.zeros(32, 64)  # an extra head a release ships and the HF class has no module for


def _without(monkeypatch, **empty):
    monkeypatch.setitem(onboard.DECLARATIONS, QWEN, dataclasses.replace(onboard.DECLARATIONS[QWEN], **empty))


def test_g1_an_extra_tensor_fails_unless_its_drop_is_declared(tmp_path, monkeypatch):
    path = _hf_checkpoint(tmp_path, tensor_edit=_extra_head)
    g1 = _gate(path)["gates"]["G1"]  # the real declaration drops mtp.*
    assert g1["passed"] and g1["dropped"] == 1  # passes, and says what it dropped
    _without(monkeypatch, drop={})
    g1 = _gate(path)["gates"]["G1"]
    assert not g1["passed"] and any("mtp.fc.weight" in m for m in g1["mismatches"])


def test_g1_a_missing_tensor_fails(tmp_path):
    g1 = _gate(_hf_checkpoint(tmp_path, tensor_edit=lambda t: t.pop("model.norm.weight")))["gates"]["G1"]
    assert not g1["passed"] and any("missing" in m and "model.norm.weight" in m for m in g1["mismatches"])


def test_g1_a_wrong_shape_fails(tmp_path):
    """A transposed non-square weight. (A transposed *square* one has the right shape: G1 cannot see it — the
    fingerprint and G2's value parity do.)"""
    def transpose(t):
        t["model.layers.0.mlp.down_proj.weight"] = t["model.layers.0.mlp.down_proj.weight"].T.contiguous()
    g1 = _gate(_hf_checkpoint(tmp_path, tensor_edit=transpose))["gates"]["G1"]
    assert not g1["passed"] and any("shape" in m for m in g1["mismatches"])


def test_g1_a_prefixed_release_loads_only_through_a_declared_rename(tmp_path, monkeypatch):
    """Multimodal releases nest the text model (model.language_model.*); the rename must be declared, not guessed."""
    def nest(t):
        for n in [n for n in t if n.startswith("model.")]:
            t["model.language_model." + n.removeprefix("model.")] = t.pop(n)
    path = _hf_checkpoint(tmp_path, tensor_edit=nest)
    assert _gate(path)["gates"]["G1"]["passed"]  # the real declaration renames it
    _without(monkeypatch, rename={})
    assert not _gate(path)["gates"]["G1"]["passed"]


def test_g1_loads_the_checkpoint_values_exactly(tmp_path):
    path = _hf_checkpoint(tmp_path)
    model = km.build(tiny_config(), seed=7)  # different random weights
    assert onboard.g1(path, onboard.DECLARATIONS[QWEN], model)["passed"]
    written = onboard.read_hf(path)
    assert all(torch.equal(t, written[n]) for n, t in km.stored_state(model).items())


# G8 — learning sanity


def test_g8_a_parameter_that_gets_no_gradient_fails(model):
    """A module the forward never uses — a mis-read layer_types, a dead branch — trains nothing and says nothing."""
    model.model.unused = torch.nn.Linear(4, 4)
    g8 = onboard.g8(model)
    assert g8["final_loss"] < 0.5 * g8["first_loss"]  # it learned: the unused parameter is the only reason to fail
    assert not g8["passed"] and g8["no_gradient"] == ["model.unused.bias", "model.unused.weight"]


def test_g8_a_run_that_does_not_learn_fails(model, monkeypatch):
    """Wrong loss masking: an inverted mask, so the loss never sees a label. (Scaling the weight would not do it —
    the loop normalises by total weight.)"""
    monkeypatch.setattr(ks.CrossEntropy, "weight", lambda self, b: (~b.loss_mask).float())
    assert not onboard.g8(model)["passed"]


def test_g8_a_loss_outside_the_band_of_the_previous_record_fails(model):
    """After a pin bump, learning must match the last passing record, not merely happen."""
    g8 = onboard.g8(model, reference=1.0)
    assert g8["final_loss"] < 0.5 and not g8["passed"]


# The record, and train() refusing without one


def _one_step(model, precision="fp32"):
    params = kp.Full()
    params.apply(model)
    data = kd.TokenStream(sequences(8), seq_len=16, batch_size=2, seed=0)
    return loop.train(model, params, data, [ks.CrossEntropy()], precision,
                      optimizer=torch.optim.SGD(model.parameters(), lr=0.1), steps=1)


def test_train_refuses_an_architecture_that_was_never_onboarded():
    llama = km.build(LlamaConfig(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                 num_attention_heads=2, num_key_value_heads=1), seed=0)
    with pytest.raises(onboard.NotOnboarded, match="LlamaForCausalLM is not onboarded"):
        _one_step(llama)


def test_train_refuses_a_failed_record(model, tmp_path):
    record = json.loads(onboard.record_path(QWEN, "fp32").read_text(encoding="utf-8"))
    next(iter(record["evidence"].values()))["gates"]["G1"]["passed"] = False
    onboard.record_path(QWEN, "fp32", tmp_path).write_text(json.dumps(record), encoding="utf-8")
    with kilearn_records(tmp_path), pytest.raises(onboard.NotOnboarded, match="failed onboarding gates"):
        _one_step(model)


def test_train_refuses_after_a_pin_bump(model):
    """The refusal names the pins it compared: the bumped ones, not the real ones."""
    bumped = {**onboard.pins(), "transformers": "99.0.0"}
    with patched(onboard, pins=lambda: bumped), pytest.raises(onboard.NotOnboarded,
                                                              match=r"other pins than .*'transformers': '99\.0\.0'"):
        _one_step(model)


def test_train_refuses_after_the_declaration_changes(model, monkeypatch):
    _without(monkeypatch, drop={})
    with pytest.raises(onboard.NotOnboarded, match="declaration changed"):
        _one_step(model)


@pytest.mark.parametrize("precision", ["fp32", "bf16", "bf16-narrow"])
def test_a_released_configuration_and_the_27bs_output_gate_key_are_admitted(tmp_path, precision):
    """Two keys a real Qwen configuration carries and the tiny one does not. `rope_parameters.mrope_section` is
    read by the model, and the records hold evidence gated on the release's own configuration. `output_gate_type`
    (Qwen3.8-27B) is read by nothing — the gated norm applies SiLU whatever it says — so it is declared as the
    value the class hardcodes: a configuration that says swish is admitted, one that says anything else is not."""
    script = _script()
    (tmp_path / "release").mkdir()
    _, _, config, _, _ = onboard.resolve(script.write_shrunk("qwen3.5-0.8b-base", tmp_path / "release"))
    assert "mrope_section" in config.rope_parameters and not hasattr(config, "output_gate_type")
    model = km.build(config, seed=0)
    record = onboard.require(model, precision)
    model.config.output_gate_type = "swish"
    assert onboard.require(model, precision) == record
    model.config.output_gate_type = "relu"
    with pytest.raises(onboard.NotOnboarded, match="output_gate_type='relu' but the class hardcodes 'swish'"):
        onboard.require(model, precision)
    # Negative control: undeclared, the key is one no gated configuration was seen to read.
    model.config.output_gate_type = "swish"
    declaration = onboard.DECLARATIONS[QWEN]
    undeclared = dataclasses.replace(declaration, fixed={k: v for k, v in declaration.fixed.items() if k != "output_gate_type"})
    assert onboard._uncertified_keys(model.config, record, undeclared) == ["output_gate_type"]
    assert onboard._uncertified_keys(model.config, record, declaration) == []


def _script():

    from kilearn.cli import onboard as script

    return script


# The check below re-runs the whole gate once per committed record: the slowest test in T0, and one that grows with
# every record. T0 re-runs these six, one for each thing a record can differ in — the reference contract, lowered
# compute with narrowed fp32 islands, two-bit weights in a rotated basis, two-bit weights with the vocabulary tables
# on a grid in bf16 on a released configuration, the second architecture, and the third, whose experts are merged on
# load and whose record declares parameters that receive no gradient — and conftest.py deselects the other cases. With KILEARN_ALL_RECORDS=1 every case runs: `make records`, and the Records workflow, a job of its own on every pull
# request and every push to main.
T0_RECORDS = [(QWEN, "tiny", "fp32"), (QWEN, "tiny", "bf16-narrow"), (QWEN, "tiny", "w2-h32-fp32"),
              (QWEN, "qwen3.5-0.8b-base", "w2-h32-v4-bf16"), ("Gemma4UnifiedForCausalLM", "gemma-4-12b", "fp32"),
              ("Qwen4ExpForCausalLM", "qwen4-35b-a3b", "fp32")]


@pytest.mark.t0_records(T0_RECORDS)
@pytest.mark.parametrize("arch,make,precision", [(QWEN, "tiny", "fp32"), (QWEN, "tiny", "bf16"),
                                                 (QWEN, "tiny", "bf16-narrow"),
                                                 (QWEN, "tiny", "w2-fp32"), (QWEN, "tiny", "w2-h32-fp32"),
                                                 (QWEN, "tiny", "w2-h32-bf16"), (QWEN, "qwen3.5-0.8b-base", "w2-h32-bf16"),
                                                 (QWEN, "qwen3.5-0.8b-base", "fp32"),
                                                 (QWEN, "qwen3.5-0.8b-base", "bf16"),
                                                 (QWEN, "qwen3.5-0.8b-base", "bf16-narrow"),
                                                 (QWEN, "qwen3.5-0.8b-base", "w2-fp32"),
                                                 (QWEN, "qwen3.5-0.8b-base", "w2-h32-fp32"),
                                                 (QWEN, "tiny", "w2-h32-v4-fp32"), (QWEN, "tiny", "w2-h32-v4-bf16"),
                                                 (QWEN, "qwen3.5-0.8b-base", "w2-h32-v4-fp32"),
                                                 (QWEN, "qwen3.5-0.8b-base", "w2-h32-v4-bf16"),
                                                 ("Gemma4UnifiedForCausalLM", "gemma-4-12b", "fp32"),
                                                 ("Qwen4ExpForCausalLM", "qwen4-35b-a3b", "fp32"),
                                                 ("Qwen4ExpForCausalLM", "qwen4-35b-a3b", "bf16"),
                                                 ("Qwen4ExpForCausalLM", "qwen4-35b-a3b", "bf16-narrow")])
def test_the_committed_record_is_what_the_gate_produces_now(tmp_path, arch, make, precision):
    """The checked-in record is evidence, so it must be reproducible: re-run the gate and compare everything."""
    script = _script()
    if make == "tiny":
        checkpoint, source = script.write_tiny(tmp_path), script.TINY_SOURCE
    else:
        checkpoint, source = script.write_shrunk(make, tmp_path), script.shrunk_source(make)
    fresh = onboard.gate(checkpoint, precision, source=source, write=False)
    committed = json.loads(onboard.record_path(arch, precision).read_text(encoding="utf-8"))
    # To the digit on the machine that measured the record; on another machine floating point does not reproduce,
    # so the measured numbers are held to the gates' own resolution and everything else to the digit.
    assert onboard.reproduces(fresh["evidence"][source], committed["evidence"][source]) == []
    assert fresh["declaration"] == committed["declaration"]
    assert fresh.get("w2") == committed.get("w2") == (onboard.W2_LINEARS[arch] if kp.contract(precision).w2 else None)
    # the per-architecture declarations a record carries, as the gate writes them now
    assert fresh.get("no_gradient") == committed.get("no_gradient") == onboard.NO_GRADIENT.get(arch)
    assert fresh.get("host_resident") == committed.get("host_resident") == onboard.HOST_RESIDENT.get(arch)
    assert set(fresh["evidence"][source]["measured_on"]) == {"system", "machine", "cpu", "threads"}


def test_t0_re_runs_its_own_records_and_the_full_check_re_runs_every_record(monkeypatch):
    """The selection in conftest.py, on this file. A selection that dropped one of T0's records, or a full check that
    dropped any record, would pass by checking nothing; one that dropped none would put every record back in T0."""
    check = test_the_committed_record_is_what_the_gate_produces_now
    every = next(m for m in check.pytestmark if m.name == "parametrize").args[1]

    class Collected:
        def pytest_collection_finish(self, session):
            self.cases = [tuple(i.callspec.params[n] for n in ("arch", "make", "precision")) for i in session.items
                          if i.originalname == check.__name__]

    def collected() -> list:
        seen = Collected()
        arguments = ["--collect-only", "-q", "-s", "-p", "no:cacheprovider", "-p", "no:faulthandler",
                     "--import-mode=importlib", __file__]
        assert pytest.main(arguments, plugins=[seen]) == pytest.ExitCode.OK
        return seen.cases

    monkeypatch.delenv("KILEARN_ALL_RECORDS", raising=False)
    assert sorted(collected()) == sorted(T0_RECORDS) and len(set(T0_RECORDS)) == len(T0_RECORDS) < len(every)
    monkeypatch.setenv("KILEARN_ALL_RECORDS", "1")
    assert collected() == every


def _entry(**gates) -> dict:
    """A synthetic evidence entry in the record's shape, carrying the Qwen3.5 tiny fp32 record's numbers."""
    base = {"G0": {"passed": True, "read": ["hidden_size", "vocab_size"], "unread": ["model_type"], "undeclared": [],
                   "mirror_conflicts": [], "tracking_vacuous": False},
            "G1": {"passed": True, "loaded": 56, "dropped": 0, "mismatches": [], "buffers": []},
            "G7": {"passed": False, "leak": 0.011221885681152344, "vs_alone": 0.009072303771972656,
                   "probe": {"first": 10, "second": 12, "sliding_window": None}},
            "G8": {"passed": True, "no_gradient": [], "first_loss": 5.5385, "final_loss": 0.0686, "reference": 0.0686}}
    return {"config_sha256": "f" * 64, "pins": {"torch": "2.14.0+default", "transformers": "5.17.0", "safetensors": "0.8.0"},
            "measured_on": {"system": "Darwin", "machine": "arm64", "cpu": "Apple M5", "threads": 10},
            "scope": dict(onboard.CPU_SCOPE), "gates": {g: {**v, **gates.get(g, {})} for g, v in base.items()},
            "passed": True}


def test_a_record_reproduces_to_the_digit_on_the_machine_that_measured_it():
    committed = _entry()
    assert onboard.reproduces(_entry(), committed) == []
    assert onboard.reproduces(_entry(G8={"final_loss": 0.0687}), committed) == ["gates.G8.final_loss: 0.0687 != 0.0686"]
    assert onboard.reproduces(_entry(G7={"leak": 0.01122140884399414}), committed) == [
        "gates.G7.leak: 0.01122140884399414 != 0.011221885681152344"]
    assert onboard.reproduces(_entry(G0={"read": ["hidden_size"]}), committed) != []
    # The same release built differently is another machine as far as floating point cares — and still the release.
    other_build = {**_entry(G8={"final_loss": 0.0687}),
                   "pins": {"torch": "2.14.0+cpu", "transformers": "5.17.0", "safetensors": "0.8.0"}}
    assert onboard.reproduces(other_build, committed) == []
    bumped = {**other_build, "pins": {**other_build["pins"], "torch": "2.15.0+cpu"}}
    assert onboard.reproduces(bumped, committed) == ["pins.torch: '2.15.0' != '2.14.0'"]


def test_on_another_machine_the_measured_numbers_are_held_to_the_gates_resolution():
    """What the first Linux run of the suite measured against records written on Apple silicon (x86-64, two threads):
    G7's leak and vs_alone moved by 5e-7, Gemma's G8 final loss by 3.4%, and nothing else. Within the gates' own
    resolution the record reproduces; beyond it, or anywhere structural, it does not."""
    committed = _entry()
    linux = {"system": "Linux", "machine": "x86_64", "cpu": "AMD EPYC 9V74 80-Core Processor", "threads": 2}
    on_linux = lambda **gates: {**_entry(**gates), "measured_on": linux}
    moved = on_linux(G7={"leak": 0.01122140884399414, "vs_alone": 0.00907278060913086}, G8={"final_loss": 0.0686 * 1.034})
    assert onboard.reproduces(moved, committed) == []
    beyond = onboard.reproduces(on_linux(G7={"leak": 0.011221885681152344 + 2e-4}), committed)
    assert len(beyond) == 1 and beyond[0].startswith("gates.G7.leak: ") and "another machine" in beyond[0]
    assert onboard.reproduces(on_linux(G7={"vs_alone": 0.009072303771972656 + 2e-4}), committed) != []
    assert onboard.reproduces(on_linux(G8={"first_loss": 5.5385 * 1.02}), committed) != []
    assert onboard.reproduces(on_linux(G8={"final_loss": 0.0686 * 1.11}), committed) != []
    assert onboard.reproduces(on_linux(G8={"passed": False}), committed) != []  # a verdict is structural
    assert onboard.reproduces(on_linux(G8={"reference": 0.07}), committed) != []  # so is the reference it was held to
    assert onboard.reproduces(on_linux(G0={"read": ["hidden_size"]}), committed) != []
    assert onboard.reproduces(on_linux(G1={"loaded": 57}), committed) != []
    # An entry written before machines were recorded is held to the resolution, never to the digit.
    old = {k: v for k, v in committed.items() if k != "measured_on"}
    assert onboard.reproduces(_entry(G8={"final_loss": 0.0687}), old) == []
    assert onboard.reproduces(_entry(G8={"final_loss": 0.08}), old) != []


# The real release: Qwen/Qwen3.5-0.8B-Base's text config and tensor names, saved as fixtures (no weights, no network)

RELEASE = Path(__file__).parent / "fixtures" / "qwen3.5-0.8b-base"


def _release_config(tmp_path, edit=None) -> Path:
    """The real text config, shortened to 4 layers and a small vocabulary so the forward is fast. Only values change;
    every key — what G0 checks — is the release's own. (At full size G0 takes ~20 s and gives the same result.)"""
    raw = json.loads((RELEASE / "config.json").read_text(encoding="utf-8"))
    raw.update(num_hidden_layers=4, layer_types=raw["layer_types"][:4], vocab_size=256)
    if edit:
        edit(raw)
    (tmp_path / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    return tmp_path


def test_g0_the_real_release_config_is_fully_accounted_for(tmp_path):
    g0 = onboard.g0(_release_config(tmp_path), onboard.DECLARATIONS[QWEN])
    assert g0["passed"], g0
    assert {"attn_output_gate", "mamba_ssm_dtype", "rope_parameters.mrope_interleaved"} <= set(g0["unread"])


@pytest.mark.parametrize("key,value", [("mamba_ssm_dtype", "bfloat16"), ("attn_output_gate", False),
                                       ("mlp_only_layers", [0, 2])])
def test_g0_a_release_that_contradicts_a_hardcoded_value_fails(tmp_path, key, value):
    """The class ignores these keys, so a release that changes one gets the wrong model with no error from HF."""
    g0 = onboard.g0(_release_config(tmp_path, lambda c: c.update({key: value})), onboard.DECLARATIONS[QWEN])
    assert not g0["passed"] and any(key in c for c in g0["mirror_conflicts"])


def _meta_model():
    from transformers import AutoConfig

    with torch.device("meta"):  # exact names and shapes, no memory
        return AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(RELEASE))


def test_g1_the_real_release_names_match_exactly_after_the_declared_transforms():
    names = json.loads((RELEASE / "tensor_names.json").read_text(encoding="utf-8"))["names"]
    kept, dropped = onboard.transform(dict.fromkeys(names), onboard.DECLARATIONS[QWEN])
    assert set(kept) == set(dict(_meta_model().named_parameters()))
    assert len(dropped) == 168 and all(n.startswith(("mtp.", "model.visual.")) for n in dropped)


def test_g1_negative_control_the_real_release_without_its_declaration_does_not_match():
    names = json.loads((RELEASE / "tensor_names.json").read_text(encoding="utf-8"))["names"]
    kept, _ = onboard.transform(dict.fromkeys(names), onboard.Declaration())
    params = set(dict(_meta_model().named_parameters()))
    assert not params & set(kept)  # not one name lines up without the rename


# The second family: google/gemma-4-12B — its release config and every tensor's name, shape and dtype, as fixtures

GEMMA = "Gemma4UnifiedForCausalLM"
GEMMA_RELEASE = Path(__file__).parent / "fixtures" / "gemma-4-12b"  # every tensor (tensors.json): test data
GEMMA_CONFIG = Path(onboard.__file__).parent / "fixtures" / "gemma-4-12b" / "release_config.json"  # the gate's


def _gemma_release(tmp_path, edit=None) -> Path:
    raw = json.loads(GEMMA_CONFIG.read_text(encoding="utf-8"))
    raw["text_config"] = _script().SHRINK["gemma-4-12b"](raw["text_config"])  # sizes only: the keys stay the release's
    if edit:
        edit(raw)
    (tmp_path / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    return tmp_path


def test_g0_the_gemma_release_is_fully_accounted_for(tmp_path):
    g0 = onboard.g0(_gemma_release(tmp_path), onboard.DECLARATIONS[GEMMA])
    assert g0["passed"], g0
    assert {"enable_moe_block", "global_head_dim", "hidden_size_per_layer_input"} <= set(g0["unread"])


@pytest.mark.parametrize("key,value", [("enable_moe_block", True), ("hidden_size_per_layer_input", 256)])
def test_g0_a_gemma_release_turning_on_a_feature_this_class_lacks_fails(tmp_path, key, value):
    """The E2B/E4B releases use per-layer inputs and the 26B uses MoE; this class silently has neither."""
    g0 = onboard.g0(_gemma_release(tmp_path, lambda r: r["text_config"].update({key: value})), onboard.DECLARATIONS[GEMMA])
    assert not g0["passed"] and any(key in c for c in g0["mirror_conflicts"])


def test_g0_an_undeclared_wrapper_key_fails(tmp_path):
    """A release that adds a modality: the wrapper's keys are declared too, so a new one is refused."""
    g0 = onboard.g0(_gemma_release(tmp_path, lambda r: r.update(depth_config={})), onboard.DECLARATIONS[GEMMA])
    assert not g0["passed"] and g0["undeclared"] == ["release.depth_config"]


def _gemma_meta():
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "config.json").write_text(GEMMA_CONFIG.read_text(encoding="utf-8"), encoding="utf-8")
        arch, _, config, _, _ = onboard.resolve(Path(d))
    with torch.device("meta"):
        return arch, AutoModelForCausalLM.from_config(config)


def test_g1_the_gemma_release_names_and_shapes_match_after_the_declared_transforms():
    """Including the global-attention layers: head_dim 512, one KV head, no v_proj (attention_k_eq_v)."""
    arch, model = _gemma_meta()
    assert arch == GEMMA
    release = json.loads((GEMMA_RELEASE / "tensors.json").read_text(encoding="utf-8"))["tensors"]
    kept, dropped = onboard.transform({n: v["shape"] for n, v in release.items()}, onboard.DECLARATIONS[GEMMA])
    expected = {n: list(t.shape) for n, t in model.state_dict().items() if n != "lm_head.weight"}  # tied
    assert kept == expected
    assert len(dropped) == 11 and "model.layers.5.self_attn.v_proj.weight" not in kept
    assert kept["model.layers.5.self_attn.q_proj.weight"] == [8192, 3840]


def test_g1_negative_control_a_wrong_global_head_dim_changes_the_shapes(tmp_path):
    """global_head_dim is not read by the model (it is translated at construction), so G1 is what checks it."""
    raw = json.loads(GEMMA_CONFIG.read_text(encoding="utf-8"))
    raw["text_config"]["global_head_dim"] = 256
    (tmp_path / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    _, _, config, _, _ = onboard.resolve(tmp_path)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config)
    assert list(model.state_dict()["model.layers.5.self_attn.q_proj.weight"].shape) != [8192, 3840]


def test_g1_reports_gemma_layer_scalars_as_loaded_but_never_trained():
    record = json.loads(onboard.record_path(GEMMA, "fp32").read_text(encoding="utf-8"))
    (evidence,) = record["evidence"].values()
    assert evidence["gates"]["G1"]["buffers"] == [f"model.layers.{i}.layer_scalar" for i in range(6)]


def test_g0_a_wrapper_that_disagrees_with_its_text_model_fails(tmp_path):
    """The release says untied, the text model says tied: which one HF builds depends on the path taken."""
    g0 = onboard.g0(_gemma_release(tmp_path, lambda r: r.update(tie_word_embeddings=False)), onboard.DECLARATIONS[GEMMA])
    assert not g0["passed"] and any("release.tie_word_embeddings" in c for c in g0["mirror_conflicts"])


def test_a_contract_that_lowers_matmuls_requires_the_architecture_to_be_onboarded():
    """fp32 is the reference and needs no declaration. bf16 needs the architecture's fp32 islands, which only
    onboarding declares — an undeclared architecture must not run with none, silently."""
    from types import SimpleNamespace

    from kilearn import loop
    from kilearn import signals as ks

    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = torch.nn.Embedding(16, 8)
            self.output = torch.nn.Linear(8, 16)

        def forward(self, input_ids):
            return SimpleNamespace(logits=self.output(self.embedding(input_ids)))

    toy, ids = Toy(), torch.randint(0, 16, (1, 6), generator=torch.Generator().manual_seed(0))
    batch = ks.Batch(ids, ids, torch.ones_like(ids, dtype=torch.bool))
    assert tuple(loop.token_logprobs(toy, batch).shape) == (1, 6)
    with pytest.raises(onboard.NotOnboarded):
        loop.token_logprobs(toy, batch, precision="bf16")
    with pytest.raises(onboard.NotOnboarded, match="undeclared"):
        onboard.fp32_modules(toy, "bf16")
    assert onboard.fp32_modules(toy) == ()


def test_require_refuses_a_configuration_key_no_gated_configuration_was_seen_to_read(config):
    """G0 certifies the configurations the gate ran. A key this configuration adds — a YaRN factor the model does not
    read under the default rope type — would be an option silently unapplied. Refused until gated."""
    from kilearn import model as km

    config.rope_parameters = {**config.rope_parameters, "factor": 4.0}
    with pytest.raises(onboard.NotOnboarded, match="rope_parameters.factor"):
        onboard.require(km.build(config, seed=0), "fp32")


def test_negative_control_the_gated_configurations_are_admitted(model):
    assert onboard.require(model, "fp32")["passed"]
    assert onboard.require(model, "bf16")["passed"]


def test_evidence_that_did_not_record_its_reads_admits_no_configuration(model, tmp_path):
    """An older record, or an edited one, carries no G0 read list: it is evidence of its gates, not an admission."""
    record = json.loads(onboard.record_path(QWEN, "fp32").read_text(encoding="utf-8"))
    for evidence in record["evidence"].values():
        evidence["gates"]["G0"].pop("read", None)
    onboard.record_path(QWEN, "fp32", tmp_path).write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(onboard.NotOnboarded, match="no gated configuration was seen to read"):
        onboard.require(model, "fp32", records=tmp_path)


def test_a_record_admits_the_same_release_built_differently_and_refuses_another_release(model):
    """The committed records were written with torch 2.14.0+default (a uv build); a PyPI install reports 2.14.0. A
    fresh clone must train on those records; a different release must still re-gate. The admission must have read the
    other build: where the real pins are the record's own build, they are admitted whatever a local tag does."""
    real = onboard.pins()
    asked = []

    def another_build():
        asked.append("pins")
        return {**real, "torch": real["torch"].split("+", 1)[0] + "+another_build"}

    with patched(onboard, pins=another_build):
        assert onboard.require(model, "fp32")["passed"]
    assert asked
    another_release = {**real, "torch": "2.99.0"}
    with patched(onboard, pins=lambda: another_release), pytest.raises(onboard.NotOnboarded,
                                                                       match=r"other pins than .*'torch': '2\.99\.0'"):
        onboard.require(model, "fp32")


def test_a_narrow_record_carries_its_lowered_children_and_is_refused_when_they_change(model, monkeypatch):
    record = json.loads(onboard.record_path(QWEN, "bf16-narrow").read_text(encoding="utf-8"))
    assert record["lowered"] == {"Qwen3_5GatedDeltaNet": dict(onboard.LOWERED_IN_ISLANDS[QWEN]["Qwen3_5GatedDeltaNet"])}
    onboard.require(model, "bf16-narrow")
    monkeypatch.setitem(onboard.LOWERED_IN_ISLANDS, QWEN,
                        {"Qwen3_5GatedDeltaNet": {"in_proj_qkv": "only one", "in_proj_z": "and two"}})
    with pytest.raises(onboard.NotOnboarded, match="lowered island children changed"):
        onboard.require(model, "bf16-narrow")


def test_a_bf16_record_carries_no_lowered_children():
    assert "lowered" not in json.loads(onboard.record_path(QWEN, "bf16").read_text(encoding="utf-8"))
