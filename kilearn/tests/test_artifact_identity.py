"""Content and execution identities, including the independent runtime boundary."""

import copy
import json
import sys
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from kilearn import checkpoint as ck, fingerprint as fp, manifest as mf, model as km, params as kp, onboard
from kilearn.cli import check_engine
from kilearn.testing import patched

pytestmark = pytest.mark.t0


@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_fingerprint_uses_its_declared_precision_under_ambient_autocast(model, tmp_path, precision):
    ids = fp.probes(model.config.vocab_size)
    model.eval()
    with torch.no_grad(), kp.compute(precision, model, onboard.fp32_modules(model)):
        logits = model(input_ids=ids).logits.float()
    expected = logits[:, :-1].log_softmax(-1).gather(-1, ids[:, 1:, None]).squeeze(-1)
    model.train()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        descriptor = fp.write(model, tmp_path, precision=precision)
        assert (torch.ones(2, 2) @ torch.ones(2, 2)).dtype == torch.bfloat16
    assert descriptor["precision"] == precision and model.training
    assert torch.equal(fp.verify(tmp_path, descriptor), expected)
    assert torch.equal(fp.probe_ids(tmp_path, descriptor), ids)
    other = fp.compute(model, ids, precision="bf16" if precision == "fp32" else "fp32")
    assert not torch.equal(expected, other), "the two execution contracts must differ on this model"


@pytest.mark.parametrize("change", ["values", "ids", "dtype", "shape", "recipe", "missing"])
def test_fingerprint_verifies_inputs_values_and_recipe(model, tmp_path, change):
    descriptor = fp.write(model, tmp_path)
    path = tmp_path / fp.FILE
    tensors = load_file(str(path))
    if change == "values":
        tensors["logprobs"][0, 0] += 0.1
    elif change == "ids":
        tensors["probe_ids"][0, 0] += 1
    elif change == "dtype":
        tensors["logprobs"] = tensors["logprobs"].double()
    elif change == "shape":
        tensors["logprobs"] = tensors["logprobs"].flatten()
    elif change == "recipe":
        descriptor["probes"]["seed"] += 1
    else:
        path.unlink()
    if change != "missing":
        save_file(tensors, str(path))
    with pytest.raises((ValueError, FileNotFoundError), match="fingerprint|No such file"):
        fp.verify(tmp_path, descriptor)


def test_engine_checker_consumes_recorded_inputs_and_precision(model, tmp_path, monkeypatch):
    descriptor = fp.write(model, tmp_path, precision="bf16")
    seen = {}

    class Engine:
        def __init__(self, **kwargs):
            seen.update(kwargs)

        def generate(self, requests, params):
            seen["requests"] = requests
            return [SimpleNamespace(prompt_token_ids=r["prompt_token_ids"], finished=True,
                                    prompt_logprobs=[None] + [{token: SimpleNamespace(logprob=-1.0)}
                                                              for token in r["prompt_token_ids"][1:]]) for r in requests]

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=Engine, SamplingParams=lambda **kw: kw))
    result = check_engine.engine_fingerprint(tmp_path, descriptor)
    assert seen["dtype"] == "bfloat16"
    assert [r["prompt_token_ids"] for r in seen["requests"]] == fp.probe_ids(tmp_path, descriptor).tolist()
    assert list(result.shape) == descriptor["shape"]


def test_fingerprint_consumer_uses_verified_probe_snapshot(model, tmp_path):
    descriptor = fp.write(model, tmp_path)
    expected = fp.probes(model.config.vocab_size)
    original = fp.load_file
    changed = False

    def replace_after_read(path):
        nonlocal changed
        tensors = original(path)
        if not changed:
            changed = True
            altered = {name: t.clone() for name, t in tensors.items()}
            altered["probe_ids"][0, 0] += 1
            replacement = tmp_path / "replacement.safetensors"
            save_file(altered, str(replacement))
            replacement.replace(path)
        return tensors

    with patched(fp, load_file=replace_after_read):
        ids = fp.probe_ids(tmp_path, descriptor)
    # the spy was fingerprint's read, and it replaced the file that read verified: a patch that reached no reader would
    # leave the file as written, and the ids would match without checking anything
    assert changed and load_file(str(tmp_path / fp.FILE))["probe_ids"][0, 0] == expected[0, 0] + 1
    assert torch.equal(ids, expected)


def test_model_identity_is_stable_after_hf_config_serialization_but_sensitive_to_behavior(model, tmp_path):
    before = km.config_sha256(model.config)
    model.config.save_pretrained(tmp_path)
    written = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    assert km.config_sha256(written) == before
    model.config._name_or_path = "another/location"
    assert km.config_sha256(model.config) == before
    model.config.attention_dropout = 0.2
    assert km.config_sha256(model.config) != before


@pytest.mark.parametrize("field", ["lineage", "fingerprint", "files", "kind"])
def test_manifest_differ_covers_the_whole_artifact_and_run_identity(field):
    before = mf.build({}, kind="checkpoint", architecture="Tiny", config={}, precision="fp32", lineage={"step": 0})
    after = copy.deepcopy(before)
    after[field] = "changed" if field == "kind" else {"changed": True}
    after["digest"] = mf.digest(after)
    assert [(m.kind, m.name) for m in mf.diff(before, after)] == [("field", field)]
    assert before["digest"] != after["digest"]


def test_legacy_identity_cannot_silently_claim_new_verification(tmp_path):
    manifest = mf.build({}, kind="checkpoint", architecture="Tiny", config={}, precision="fp32", lineage={})
    manifest["schema"] = "kiln.manifest/1"
    manifest["digest"] = mf.digest(manifest)
    (tmp_path / mf.MANIFEST_FILE).write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="re-export"):
        mf.read(tmp_path)


def test_auxiliary_file_identity_is_verified_and_cannot_escape_the_artifact(tmp_path):
    path = tmp_path / "state"
    path.write_bytes(b"before")
    files = {"state": mf.file_entry(path)}
    mf.verify_files(tmp_path, files)
    path.write_bytes(b"after")
    with pytest.raises(ValueError, match="content mismatch"):
        mf.verify_files(tmp_path, files)
    for name in ("../state", str(path.resolve())):
        with pytest.raises(ValueError, match="unsafe"):
            mf.verify_files(tmp_path, {name: files["state"]})


def test_actual_base_identity_checks_contents_and_realized_config_before_use(model, tmp_path):
    base = ck.save(model, tmp_path / "base", precision="fp32")
    km.verify_base(model, base)
    other = copy.deepcopy(model)
    with torch.no_grad():
        other.model.norm.weight[0] += 0.01
    with pytest.raises(km.StrictLoadError, match="content"):
        km.verify_base(other, base)
    model.config.attention_dropout = 0.2
    with pytest.raises(km.StrictLoadError, match="runtime_config_sha256"):
        km.verify_base(model, base)


@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_artifact_cannot_claim_a_precision_contract_its_weights_do_not_realize(model, tmp_path, precision):
    model.to(torch.bfloat16)
    with pytest.raises(ValueError, match="master weights"):
        ck.save(model, tmp_path / "bad", precision=precision)
    assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_saving_a_fingerprint_preserves_mixed_module_modes(model, tmp_path, precision):
    model.train()
    model.model.layers[0].eval()
    before = {name: module.training for name, module in model.named_modules()}
    fp.write(model, tmp_path, precision=precision)
    assert {name: module.training for name, module in model.named_modules()} == before


@pytest.mark.parametrize("field", ["runtime", "fp32_modules"])
def test_fingerprint_requires_its_execution_metadata(model, tmp_path, field):
    descriptor = fp.write(model, tmp_path)
    del descriptor[field]
    with pytest.raises(ValueError, match="runtime versions"):
        fp.verify(tmp_path, descriptor)


def test_saved_artifact_resolves_for_onboarding_and_uses_only_its_model_weights(model, tmp_path):
    before = copy.deepcopy(model.config.to_dict())
    artifact = tmp_path / "checkpoint"
    manifest = ck.save(model, artifact, precision="fp32")
    assert model.config.to_dict() == before
    architecture, _, config, undeclared, conflicts = onboard.resolve(artifact)
    assert architecture == manifest["model"]["architecture"] and not undeclared and not conflicts
    # The fingerprint sidecar must never be read as model weights during ordinary onboarding.
    rebuilt = km.build(config)
    assert onboard.g1(artifact, onboard.DECLARATIONS[architecture], rebuilt)["passed"]
    km.verify_base(rebuilt, manifest)
