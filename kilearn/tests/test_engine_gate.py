"""CPU controls for the serving gate; no test here claims a real vLLM/CUDA measurement."""

import contextlib
import copy
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from kilearn import checkpoint as ck, cli, fingerprint as fp, manifest as mf
from kilearn.cli import check_engine as gate
from kilearn.testing import patched

pytestmark = pytest.mark.t0


@pytest.fixture
def artifacts(model, tmp_path):
    good, bad = tmp_path / "good", tmp_path / "bad"
    manifest = ck.save(model, good, precision="fp32")
    altered = copy.deepcopy(model)
    with torch.no_grad():
        altered.model.norm.weight.add_(1)
    negative = ck.save(altered, bad, precision="fp32")
    return good, bad, manifest, negative


def _stub_outputs(requests):
    return [SimpleNamespace(prompt_token_ids=r["prompt_token_ids"], finished=True,
                            prompt_logprobs=[None] + [{token: SimpleNamespace(logprob=-1.0)}
                                                      for token in r["prompt_token_ids"][1:]]) for r in requests]


@pytest.mark.parametrize("defect", ["missing_row", "extra_row", "wrong_ids", "unfinished", "short_positions",
                                    "first_position", "missing_token", "nan", "infinite", "positive", "boolean"])
def test_engine_output_cannot_silently_drop_or_substitute_probe_positions(model, tmp_path, monkeypatch, defect):
    descriptor = fp.write(model, tmp_path)

    class Engine:
        def __init__(self, **kwargs):
            assert kwargs["tensor_parallel_size"] == 1 and not kwargs["enable_prefix_caching"]
            assert kwargs["logprobs_mode"] == "raw_logprobs"

        def generate(self, requests, params):
            outputs = _stub_outputs(requests)
            if defect == "missing_row":
                outputs.pop()
            elif defect == "extra_row":
                outputs.append(outputs[-1])
            elif defect == "wrong_ids":
                outputs[0].prompt_token_ids = outputs[0].prompt_token_ids[::-1]
            elif defect == "unfinished":
                outputs[0].finished = False
            elif defect == "short_positions":
                outputs[0].prompt_logprobs.pop()
            elif defect == "first_position":
                outputs[0].prompt_logprobs[0] = {}
            elif defect == "missing_token":
                outputs[0].prompt_logprobs[1] = {}
            else:
                value = {"nan": float("nan"), "infinite": -float("inf"), "positive": 0.1, "boolean": False}[defect]
                outputs[0].prompt_logprobs[1] = {requests[0]["prompt_token_ids"][1]: SimpleNamespace(logprob=value)}
            return outputs

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=Engine, SamplingParams=lambda **kwargs: kwargs))
    with pytest.raises(ValueError, match="engine"):
        gate.engine_fingerprint(tmp_path, descriptor)


@contextlib.contextmanager
def _stub_gate(reference, *, good=None, bad=None):
    seen = []

    def run(artifact, reference_dir, descriptor, workspace, name, runtime):
        seen.append((artifact, reference_dir, descriptor, name))
        if name == "positive":
            return reference.clone() if good is None else good.clone()
        return reference + 1 if bad is None else bad.clone()

    with patched(cli, runtime_identity=lambda: {"engine": "CPU test double", "measured_cuda": False}, _engine_run=run):
        yield seen


def _check(good, bad):
    return gate.check(good, bad, mean_tolerance=0.01, max_tolerance=0.1,
                      rationale="Synthetic unit-test bounds only; not a hardware calibration.")


class EngineReached(Exception):
    """The check asked for the engine."""


@contextlib.contextmanager
def _engine_unreachable(good, bad):
    """Asking for the engine raises EngineReached inside the block. A check of a compatible pair is seen to ask for it
    first, so a patch that reaches no reader fails here instead of letting a refusal pass that never needed it."""
    def reached():
        raise EngineReached
    with patched(cli, runtime_identity=reached):
        with pytest.raises(EngineReached):
            _check(good, bad)
        yield


def test_qualifying_report_requires_good_match_and_bad_artifact_rejection(artifacts):
    good, bad, manifest, negative = artifacts
    reference = fp.verify(good, manifest["fingerprint"])
    with _stub_gate(reference) as seen:
        result = _check(good, bad)
    assert result["status"] == "passed"
    assert result["artifact_digest"] == manifest["digest"]
    assert result["negative_artifact_digest"] == negative["digest"]
    assert result["positive"]["within_bounds"] and not result["negative"]["within_bounds"]
    assert result["negative"]["changed_tensors"] == ["model.norm.weight"]
    assert result["reference"] == manifest["fingerprint"]
    assert all(reference_dir == good and descriptor == manifest["fingerprint"] for _, reference_dir, descriptor, _ in seen)
    assert seen[1][0] == bad
    assert result["tokenization"]["tested"] is False
    assert result["runtime"]["measured_cuda"] is False
    assert result["digest"] == mf.sha256_bytes(mf.canonical_json({k: v for k, v in result.items() if k != "digest"}))


def test_one_severe_position_cannot_hide_in_a_small_mean(artifacts):
    good, bad, manifest, _ = artifacts
    reference = fp.verify(good, manifest["fingerprint"])
    changed = reference.clone()
    changed[0, 0] += 1.0
    with _stub_gate(reference, good=changed):
        result = _check(good, bad)
    assert result["positive"]["mean_abs_logprob"] < 0.01
    assert result["positive"]["max_abs_logprob"] > 0.1
    assert result["status"] == "failed"


def test_an_insensitive_negative_control_prevents_qualification(artifacts):
    good, bad, manifest, _ = artifacts
    reference = fp.verify(good, manifest["fingerprint"])
    with _stub_gate(reference, bad=reference):
        result = _check(good, bad)
    assert result["positive"]["within_bounds"] and result["negative"]["within_bounds"]
    assert result["status"] == "failed"


@pytest.mark.parametrize("defect", ["one_row", "flat", "nan", "infinite", "wrong_dtype"])
def test_comparison_refuses_broadcasting_and_invalid_engine_tensors(artifacts, defect):
    good, bad, manifest, _ = artifacts
    reference = fp.verify(good, manifest["fingerprint"])
    actual = reference.clone()
    if defect == "one_row":
        actual = actual[:1]
    elif defect == "flat":
        actual = actual.flatten()
    elif defect == "wrong_dtype":
        actual = actual.double()
    else:
        actual[0, 0] = float("nan") if defect == "nan" else -float("inf")
    with _stub_gate(reference, good=actual), pytest.raises(ValueError, match="exact reference shape"):
        _check(good, bad)


@pytest.mark.parametrize(("mean", "maximum", "rationale"), [
    (float("nan"), 0.1, "reason"), (0.01, float("inf"), "reason"), (-1, 0.1, "reason"),
    (0.01, 0, "reason"), (True, 1, "reason"), (0.1, 0.01, "reason"), (0.01, 0.1, " "),
])
def test_invalid_or_unexplained_tolerance_is_refused_before_engine(artifacts, mean, maximum, rationale):
    good, bad, _, _ = artifacts
    with _engine_unreachable(good, bad), pytest.raises(ValueError, match="bounds"):
        gate.check(good, bad, mean_tolerance=mean, max_tolerance=maximum, rationale=rationale)


def test_same_weights_are_not_a_negative_control(artifacts):
    good, bad, _, _ = artifacts
    with _engine_unreachable(good, bad), pytest.raises(ValueError, match="different model weights"):
        _check(good, good)


@pytest.mark.parametrize("identity", ["model", "precision", "tokenizer_sha256", "chat_codec_sha256"])
def test_negative_control_must_share_model_precision_and_declared_tokenization(artifacts, model, tmp_path, identity):
    good, bad, _, negative = artifacts
    with _engine_unreachable(good, bad):  # before the pair is made incompatible
        if identity in {"model", "precision"}:
            altered = copy.deepcopy(model)
            with torch.no_grad():
                altered.model.norm.weight.add_(1)
            if identity == "model":
                altered.config.max_position_embeddings += 1
            bad = tmp_path / "incompatible"
            ck.save(altered, bad, precision="bf16" if identity == "precision" else "fp32")
        else:
            negative[identity] = "a" * 64
            negative["digest"] = mf.digest(negative)
            (bad / mf.MANIFEST_FILE).write_text(json.dumps(negative), encoding="utf-8")
        with pytest.raises(ValueError, match=f"same {identity}"):
            _check(good, bad)


def test_source_artifact_changed_during_measurement_cannot_qualify(artifacts):
    good, bad, manifest, _ = artifacts
    reference = fp.verify(good, manifest["fingerprint"])
    with _stub_gate(reference):
        run = gate._engine_run

        def changed(*args):
            output = run(*args)
            if args[4] == "negative":
                (good / "config.json").write_text("{}", encoding="utf-8")
            return output

        with patched(cli, _engine_run=changed), pytest.raises(ValueError):
            _check(good, bad)
    assert (good / "config.json").read_text(encoding="utf-8") == "{}"  # the negative run changed it


def test_engine_view_excludes_fingerprint_and_launches_an_isolated_worker(artifacts, tmp_path, monkeypatch):
    good, _, manifest, _ = artifacts
    reference = fp.verify(good, manifest["fingerprint"])
    workspace = tmp_path / "work"
    workspace.mkdir()

    def subprocess_run(command, **kwargs):
        assert command[:4] == [sys.executable, "-I", "-B", "-c"]
        assert command[4] == gate.WORKER and Path(command[5]) == Path(gate.__file__).resolve().parents[2]
        job = json.loads(Path(command[-1]).read_text(encoding="utf-8"))
        serving = Path(job["artifact"])
        assert {p.name for p in serving.iterdir()} == {ck.WEIGHTS_FILE, "config.json"}
        assert all((serving / name).read_bytes() == (good / name).read_bytes() for name in (ck.WEIGHTS_FILE, "config.json"))
        assert job["reference"] == str(good)
        save_file({"logprobs": reference}, job["output"])
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", subprocess_run)
    result = gate._engine_run(good, good, manifest["fingerprint"], workspace, "positive", {"stub": True})
    assert torch.equal(result, reference)


def test_cli_reports_unavailable_engine_without_cpu_fallback(artifacts, tmp_path, monkeypatch, capsys):
    good, bad, _, _ = artifacts
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    report = tmp_path / "blocked.json"
    code = gate.main([str(good), "--negative-artifact", str(bad), "--mean-tolerance", "0.01",
                      "--max-tolerance", "0.1", "--rationale", "test only", "--report", str(report)])
    result = json.loads(report.read_text(encoding="utf-8"))
    assert code == 2 and result["status"] == "blocked"
    assert "no engine measurement ran" in result["error"]
    assert json.loads(capsys.readouterr().out) == result


@pytest.mark.parametrize("escape", [False, True])
def test_worker_bootstrap_uses_copied_package_and_refuses_import_escape(tmp_path, escape):
    root = tmp_path / "copy"
    shutil.copytree(Path(gate.__file__).resolve().parents[1], root / "kilearn",
                    ignore=shutil.ignore_patterns("__pycache__"))
    source = "print('copied-worker-source')\n"
    if escape:
        source += "import types,sys\nx=types.ModuleType('kilearn.foreign')\nx.__file__='/foreign.py'\nsys.modules[x.__name__]=x\n"
    source += "raise SystemExit(0)\n"
    (root / "kilearn/cli/check_engine.py").write_text(source, encoding="utf-8")
    result = subprocess.run([sys.executable, "-I", "-B", "-c", gate.WORKER, str(root), "--help"],
                            cwd=tmp_path, capture_output=True, text=True, encoding="utf-8", timeout=30)
    assert "copied-worker-source" in result.stdout
    assert result.returncode == (6 if escape else 0), result.stderr
