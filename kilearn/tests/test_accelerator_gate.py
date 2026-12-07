"""Qualification is exact, nonvacuous and cannot turn a CPU protocol run into accelerator evidence."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from kilearn import checkpoint as ck, manifest as mf
from kilearn.cli import accelerator_gate as gate


def profile():
    path = Path(gate.__file__).parents[1] / "fixtures/accelerator/mps_tiny_fp32.json"
    value = json.loads(path.read_text(encoding="utf-8"))
    value.update(device="cpu", batch_size=1, sequence_length=4, warmup_steps=1, measured_steps=3, resume_steps=2, threads=1)
    return value


@pytest.mark.parametrize("key,value", [("precision", "bf16"), ("device", "meta"), ("device", "mps:1"),
                                      ("batch_size", True), ("sequence_length", 0), ("warmup_steps", 0),
                                      ("measured_steps", 2), ("resume_steps", 1), ("seed", -1), ("rationale", "")])
def test_invalid_profile_cannot_create_a_report_or_artifact(tmp_path, key, value):
    spec = profile()
    spec[key] = value
    with pytest.raises((TypeError, ValueError, RuntimeError)):
        gate.run(spec, tmp_path / "run")
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("value", [True, 0, -1, float("nan"), float("inf")])
def test_gate_bounds_must_be_explicit_finite_positive_numbers(value):
    spec = profile()
    spec["bounds"]["logprob_max"] = value
    with pytest.raises(ValueError):
        gate.validate_profile(spec)


def test_missing_or_unknown_profile_fields_and_model_configurations_are_refused():
    for change in ({"extra": 3}, {"model": {"kind": "tiny_qwen3_5", "seed": True}},
                   {"optimizer": {"name": "SGD", "lr": 0.001, "weight_decay": 0.01}}):
        with pytest.raises(ValueError):
            gate.validate_profile(profile() | change)
    spec = profile()
    del spec["bounds"]["gradient_rtol"]
    with pytest.raises(ValueError):
        gate.validate_profile(spec)


@pytest.mark.parametrize("bad", [torch.zeros(1, 1), torch.empty(0), torch.full((2, 3), float("nan")),
                                torch.full((2, 3), float("inf"))])
def test_logprob_comparison_never_broadcasts_or_accepts_unavailable_values(bad):
    assert not gate.compare_values(torch.zeros(2, 3), bad, mean_bound=0.01, max_bound=0.1)["passed"]


def test_one_bad_token_cannot_hide_below_the_mean_threshold():
    reference = torch.zeros(100, 32)
    actual = reference.clone()
    actual[0, 0] = 0.5
    result = gate.compare_values(reference, actual, mean_bound=0.01, max_bound=0.1)
    assert result["mean_abs"] < 0.01 and not result["passed"]
    assert gate.compare_values(reference, reference.clone(), mean_bound=0.01, max_bound=0.1)["passed"]


@pytest.mark.parametrize("variable,value", [("WORLD_SIZE", "2"), ("PYTORCH_ENABLE_MPS_FALLBACK", "1")])
def test_fallback_and_distributed_execution_cannot_qualify(tmp_path, monkeypatch, variable, value):
    monkeypatch.setenv(variable, value)
    result = gate.run(profile(), tmp_path / "run")
    assert not result["passed"] and result["status"] == "unavailable"
    assert set(result["stages"]) == {"preflight"}


def test_a_cpu_gate_on_a_torch_built_with_cuda_needs_no_cublas_setting_and_a_cuda_gate_still_does(monkeypatch):
    """A torch built with CUDA (a GPU node's kit) ran no CPU gate: the preflight asked every gate for cuBLAS's
    workspace setting. Only a CUDA gate runs cuBLAS."""
    monkeypatch.setattr(torch.backends.cuda, "is_built", lambda: True)
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    held = (torch.get_num_threads(), torch.are_deterministic_algorithms_enabled(),
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32, torch.backends.cudnn.benchmark)
    try:
        assert gate._configure(profile()) == torch.device("cpu")
        with pytest.raises(ValueError, match="set CUBLAS_WORKSPACE_CONFIG=:4096:8 before a CUDA gate"):
            gate._configure(profile() | {"device": "cuda:0"})  # the negative control: a CUDA gate is still asked
    finally:  # _configure sets process-wide flags: put back what the other tests run under
        torch.set_num_threads(held[0])
        torch.use_deterministic_algorithms(held[1])
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = held[2], held[3]
        torch.backends.cudnn.benchmark = held[4]


def test_unavailable_accelerator_has_a_failure_receipt_without_cpu_substitution(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    spec = profile() | {"device": "mps"}
    result = gate.run(spec, tmp_path / "run")
    assert result["status"] == "unavailable" and not result["passed"]
    assert not (tmp_path / "run/initial-artifact").exists()
    saved = json.loads((tmp_path / "run/report.json").read_text(encoding="utf-8"))
    assert saved["report_id"] == gate._hash({k: v for k, v in saved.items() if k != "report_id"})


def test_cpu_protocol_exercises_actual_training_process_resume_and_independent_serving(tmp_path):
    spec = profile()
    result = gate.run(spec, tmp_path / "run")
    assert result["status"] == "cpu_validation_only", result
    assert not result["passed"] and not result["distributed_verified"]
    assert set(result["stages"]) == set(gate.STAGES)
    assert all(stage["passed"] for stage in result["stages"].values()), result["stages"]
    resume = result["stages"]["resume"]["branches"]
    assert resume["none"]["all_match"]
    assert not resume["optimizer"]["matches"]["model"]
    assert not resume["rng"]["matches"]["trajectory"]
    serving = result["stages"]["serving"]
    assert serving["greedy_token_ids_match"] and not serving["negative_control"]["passed"]
    assert not serving["tokenizer_and_chat_template_tested"] and not serving["kv_cache_tested"]
    trained = ck.verify(tmp_path / "run/trained-artifact")
    assert trained["digest"] == serving["artifact_digest"]
    assert result["profile_sha256"] == gate._hash(spec)
    assert result["environment"]["device"] == "cpu"


def test_failed_device_stage_is_retained_and_does_not_claim_pass(tmp_path, monkeypatch):
    def failure(*args, **kwargs):
        raise RuntimeError("injected unsupported accelerator operation")
    monkeypatch.setattr(gate, "_correctness", failure)
    result = gate.run(profile(), tmp_path / "run")
    assert not result["passed"] and result["status"] == "failed"
    assert result["stages"]["correctness"]["error_type"] == "RuntimeError"


def test_resume_worker_refuses_changed_profile_before_loading_state(tmp_path, monkeypatch):
    request = {"profile": profile(), "profile_sha256": "0" * 64, "implementation": gate._implementation()}
    path = tmp_path / "request.json"
    path.write_text(json.dumps(request), encoding="utf-8")
    monkeypatch.setattr(ck, "load", lambda *args: pytest.fail("profile must be checked before checkpoint access"))
    with pytest.raises(ValueError, match="profile or implementation"):
        gate._resume_worker(path)


def test_existing_gate_directory_cannot_be_overwritten(tmp_path):
    path = tmp_path / "report.json"
    path.write_text("previous evidence", encoding="utf-8")
    with pytest.raises(FileExistsError):
        gate.run(profile(), tmp_path)
    assert path.read_text(encoding="utf-8") == "previous evidence"


def test_nested_resume_comparison_checks_optimizer_rng_shapes_and_nonfinite_values():
    reference = {"optimizer": {0: torch.ones(2)}, "step": 3, "rng": torch.tensor([1, 2], dtype=torch.uint8)}
    assert gate._same_tree(reference, copy.deepcopy(reference), atol=1e-6, rtol=1e-5)
    for key, value in (("optimizer", {0: torch.ones(1)}), ("step", True), ("rng", torch.tensor([2, 1], dtype=torch.uint8)),
                       ("optimizer", {0: torch.full((2,), float("nan"))})):
        assert not gate._same_tree(reference, reference | {key: value}, atol=1e-6, rtol=1e-5)


def test_disabled_determinism_cannot_qualify_even_when_all_measurement_stages_claim_success(tmp_path, monkeypatch):
    # This tests only the decision boundary; synthetic stage records are never hardware evidence.
    monkeypatch.setattr(gate, "_configure", lambda _: torch.device("mps"))
    monkeypatch.setattr(gate, "_environment", lambda _: {"test_only": True})
    original_to = torch.nn.Module.to
    def cpu_for_policy_test(self, *args, **kwargs):
        return original_to(self, "cpu")
    monkeypatch.setattr(torch.nn.Module, "to", cpu_for_policy_test)
    for name in ("_correctness", "_performance", "_resume", "_serving"):
        monkeypatch.setattr(gate, name, lambda *a, **k: {"passed": True, "test_only": True})
    result = gate.run(profile() | {"device": "mps", "deterministic_algorithms": False}, tmp_path / "run")
    assert result["status"] == "diagnostic_only" and not result["passed"]


@pytest.mark.parametrize("failure", ["memory", "throughput"])
def test_performance_requires_both_declared_resource_bounds(tmp_path, monkeypatch, failure):
    # Actual CPU optimizer work with controlled measurement inputs; no device result is claimed.
    spec = profile()
    model = gate._build(spec)
    optimizer = gate._optimizer(model, spec)
    run = gate.loop.start(model, gate.kp.Full(), "fp32", optimizer)
    original_batch = gate._batch
    monkeypatch.setattr(gate, "_batch", lambda p, i, d, v: original_batch(p, i, torch.device("cpu"), v))
    monkeypatch.setattr(gate, "_synchronize", lambda _: None)
    memory = spec["bounds"]["max_observed_memory_bytes"] + 1 if failure == "memory" else 1
    monkeypatch.setattr(gate, "_memory", lambda _: {"driver_allocated_bytes": memory})
    if failure == "throughput":
        spec["bounds"]["min_supervised_tokens_per_second"] = 1e30
    result = gate._performance(model, optimizer, run, spec, SimpleNamespace(type="mps"))
    assert not result["passed"] and result["supervised_tokens_per_second"] > 0


def test_a_forward_only_match_cannot_hide_broken_training_gradients():
    spec = profile()
    original = gate._build(spec)
    broken = copy.deepcopy(original)
    for parameter in broken.parameters():
        parameter.register_hook(lambda gradient: torch.zeros_like(gradient))
    result = gate._correctness(original, broken, spec, torch.device("cpu"))
    assert result["forward"]["passed"] and not result["gradient_passed"] and not result["passed"]


def test_resume_cannot_pass_when_omission_controls_are_insensitive(tmp_path, monkeypatch):
    spec = profile()
    model = gate._build(spec)
    optimizer = gate._optimizer(model, spec)
    run = gate.loop.start(model, gate.kp.Full(), "fp32", optimizer)
    gate._advance(model, optimizer, run, spec, torch.device("cpu"), 2)
    captured = {}
    snapshot = gate._snapshot
    def remember(*args):
        value = snapshot(*args)
        captured["value"] = value
        return value
    def insensitive_worker(command, **kwargs):
        request = json.loads(Path(command[-1]).read_text(encoding="utf-8"))
        torch.save(captured["value"], request["output"])
    monkeypatch.setattr(gate, "_snapshot", remember)
    monkeypatch.setattr(gate.subprocess, "run", insensitive_worker)
    result = gate._resume(model, optimizer, run, spec, torch.device("cpu"), tmp_path, "a" * 64,
                          gate._implementation(), {"test_only": True})
    assert result["branches"]["none"]["all_match"]
    assert result["branches"]["optimizer"]["all_match"] and result["branches"]["rng"]["all_match"]
    assert not result["passed"]
