"""Public contract behavior: immutable identity, strict input and execution compatibility."""
from copy import deepcopy
from dataclasses import FrozenInstanceError
import json
import os
import subprocess
import sys

import pytest

from kilearn_cloud import (
    ArtifactRef, ContractError, ExecutionReceipt, ExecutionRequest, ServingSpec,
    TargetSpec, TrainingSpec, contract_schema, parse_document,
)


def artifact(kind, digit):
    return {"schema": "kiln.cloud.artifact/1", "kind": kind, "digest": digit * 64}


def resources(device="cpu"):
    return {"device": device, "nodes": 1, "accelerators": int(device != "cpu"),
            "cpu_cores": 2, "memory_bytes": 2**30,
            "accelerator_memory_bytes": 0 if device == "cpu" else 8 * 2**30}


def training(device="cpu"):
    return {
        "schema": "kiln.cloud.training/1",
        "runtime": {"source_digest": "1" * 64, "environment_digest": "2" * 64,
                    "image_digest": None if device == "cpu" else "3" * 64},
        "base": artifact("checkpoint", "4"), "data": artifact("dataset", "5"),
        "tokenizer": artifact("tokenizer", "6"), "chat_template": artifact("chat_template", "7"),
        "params": {"type": "Full"}, "signals": [{"type": "CrossEntropy"}],
        "optimizer": {"type": "AdamW", "lr": 0.001, "betas": [0.9, 0.999], "eps": 1e-8,
                      "weight_decay": 0.01, "amsgrad": False},
        "precision": "fp32", "seed": 17, "batch_size": 4, "sequence_length": 16,
        "micro_batches": 2, "steps": 3, "max_grad_norm": 1.0,
        "deterministic_algorithms": True, "resume": None, "resources": resources(device),
    }


def serving():
    source = training("cuda")
    return {
        "schema": "kiln.cloud.serving/1", "runtime": source["runtime"],
        "base": source["base"], "adapter": None, "tokenizer": source["tokenizer"],
        "chat_template": source["chat_template"], "precision": "fp32",
        "engine": {"name": "vllm", "version": "0.0.1", "attention_backend": "FLASH_ATTN",
                   "max_model_length": 128, "tensor_parallel_size": 1, "use_kv_cache": True},
        "generation": {"mode": "greedy", "max_new_tokens": 16, "temperature": 0,
                       "top_p": 1, "top_k": 0, "seed": 17},
        "replicas": 1, "readiness": {"verify_artifact": True, "verify_fingerprint": True,
                                    "probe": artifact("dataset", "8"), "timeout_seconds": 60},
        "resources": resources("cuda"),
    }


def target(provider="local"):
    local = provider == "local"
    return {
        "schema": "kiln.cloud.target/1", "name": provider + "-test", "provider": provider,
        "backend": "process" if local else "kubernetes", "region": None if local else "test-region",
        "cluster": None if local else "test-cluster", "namespace": None if local else "kilearn-tests",
        "service_account": None if local else "worker", "image_repository": None if local else "registry.example/kilearn",
        "artifact_root": {"local": "file:///tmp/kilearn-artifacts", "s3": "s3://test-bucket/artifacts",
                          "gs": "gs://test-bucket/artifacts"}[provider],
        "accelerator_model": None if local else "test-gpu", "resources": resources("cpu" if local else "cuda"),
    }


def request(provider="local", workload=None):
    workload = workload or training("cpu" if provider == "local" else "cuda")
    destination = target(provider)
    refs = [workload[k] for k in ("base", "tokenizer", "chat_template")]
    if "data" in workload:
        refs.append(workload["data"])
    else:
        refs.append(workload["readiness"]["probe"])
        if workload["adapter"]:
            refs.append(workload["adapter"])
    if workload.get("resume"):
        refs.append(workload["resume"]["checkpoint"])
    return {"schema": "kiln.cloud.request/1", "workload": workload, "target": destination,
            "submission_key": "test-submission", "inputs": [
                {"artifact": ref, "uri": f"{destination['artifact_root']}/{ref['kind']}/{ref['digest']}"}
                for ref in refs]}


def receipt():
    job = request()
    return {"schema": "kiln.cloud.receipt/1", "request": job, "attempt_id": "attempt-1",
            "status": "succeeded", "started_at": "2026-10-28T10:00:00-07:00",
            "finished_at": "2026-10-28T17:01:00Z",
            "observed": {**job["workload"]["runtime"], "python_version": "3.13.0",
                         "engine_version": None, "device": "cpu", "accelerator_model": None,
                         "accelerators": 0, "driver_version": None, "runtime_version": None},
            "outputs": [artifact("checkpoint", "9")], "evidence": [artifact("evidence", "a")], "error": None}


def changed(value, path, replacement):
    result = deepcopy(value)
    parent = result
    for key in path[:-1]:
        parent = parent[key]
    parent[path[-1]] = replacement
    return result


@pytest.mark.parametrize("factory", [lambda: artifact("checkpoint", "a"), training, serving, target, request, receipt])
def test_public_documents_round_trip_without_loss(factory):
    original = factory()
    document = parse_document(original)
    assert parse_document(document.to_json()) == document
    assert type(document).from_dict(document.to_dict()) == document
    assert document.to_dict() == original
    assert len(document.digest) == 64


def test_artifact_content_identity_is_not_rehashed_manifest_identity():
    reference = ArtifactRef(artifact("checkpoint", "a"))
    assert reference.content_digest == "a" * 64
    assert reference.digest != reference.content_digest


def test_extremely_large_json_integer_uses_the_public_error_contract():
    payload = '{"schema":"kiln.cloud.artifact/1","kind":"checkpoint","digest":' + '1' * 5000 + '}'
    for parser in (ArtifactRef.from_json, parse_document):
        with pytest.raises(ContractError):
            parser(payload)


@pytest.mark.parametrize("path,value", [
    (("schema",), "kiln.cloud.training/2"), (("base", "digest"), "a" * 63),
    (("base", "kind"), "dataset"), (("base", "digest"), "a" * 64 + "\n"), (("seed",), True), (("steps",), 0),
    (("steps",), "3"), (("steps",), 2**53), (("precision",), "fp16"),
    (("resources", "nodes"), 2), (("resources", "nodes"), True), (("resources", "accelerators"), 1),
    (("resources", "memory_bytes"), False), (("micro_batches",), 3),
    (("signals",), [{"type": "CrossEntropy"}, {"type": "CrossEntropy"}]),
    (("signals",), [{"type": "os.system", "command": "echo bad"}]),
    (("signals",), [{"type": "PolicyGradient", "low": 2, "high": 3, "aggregation": "token"}]),
    (("optimizer", "lr"), float("nan")), (("optimizer", "lr"), float("inf")),
    (("optimizer", "betas"), [0.9]), (("optimizer", "betas"), [0.9, 1]),
    (("params",), {"type": "Subset", "names": []}),
    (("params",), {"type": "LoRA", "targets": ["q_proj", "q_proj"], "rank": 4, "alpha": 8}),
    (("params",), {"type": "Bank", "targets": ["q_proj"], "slots": []}),
])
def test_training_rejects_invalid_or_unsupported_configuration(path, value):
    with pytest.raises(ContractError):
        TrainingSpec(changed(training(), path, value))


@pytest.mark.parametrize("path", [(), ("runtime",), ("optimizer",), ("base",), ("resources",)])
def test_unknown_fields_are_not_silently_stripped(path):
    value = training()
    inner = value
    for key in path:
        inner = inner[key]
    inner["unrecognized"] = "SECRET_MUST_NOT_APPEAR"
    with pytest.raises(ContractError) as error:
        TrainingSpec(value)
    assert "SECRET_MUST_NOT_APPEAR" not in str(error.value)


@pytest.mark.parametrize("field", ["runtime", "base", "data", "params", "optimizer", "resume"])
def test_required_fields_cannot_take_implicit_defaults(field):
    value = training()
    del value[field]
    with pytest.raises(ContractError):
        TrainingSpec(value)


@pytest.mark.parametrize("payload", [
    '{"schema":"kiln.cloud.artifact/1","schema":"kiln.cloud.artifact/1"}',
    '{"schema":"kiln.cloud.training/1","optimizer":{"lr":NaN}}',
    '{"schema":"kiln.cloud.training/1","optimizer":{"lr":Infinity}}',
    '{"schema":"kiln.cloud.training/1","optimizer":{"lr":1e999}}',
    '[]', 'null', '{"schema":"unknown/1"}',
])
def test_wire_parser_rejects_ambiguous_or_unknown_documents(payload):
    with pytest.raises(ContractError):
        parse_document(payload)


def test_validated_document_owns_its_nested_state():
    value = training()
    document = TrainingSpec(value)
    identity = document.workload_id
    value["optimizer"]["lr"] = 2
    document.to_dict()["base"]["digest"] = "f" * 64
    with pytest.raises(FrozenInstanceError):
        document._json = "{}"
    assert document.workload_id == identity
    assert document.to_dict()["optimizer"]["lr"] == 0.001
    copy = contract_schema()
    copy["$defs"].clear()
    assert TrainingSpec(training()).workload_id == identity


def test_identity_is_stable_across_json_order_numbers_and_processes(tmp_path):
    original = training()
    reordered = dict(reversed(list(original.items())))
    reordered["max_grad_norm"] = 1
    document = TrainingSpec(original)
    assert TrainingSpec(reordered).workload_id == document.workload_id
    code = "import sys; from kilearn_cloud import parse_document; print(parse_document(sys.stdin.read()).digest)"
    observed = []
    for seed in ("1", "42"):
        run = subprocess.run([sys.executable, "-I", "-c", code], input=document.to_json(), text=True,
                             capture_output=True, check=True, cwd=tmp_path, env={**os.environ, "PYTHONHASHSEED": seed})
        observed.append(run.stdout.strip())
    assert observed == [document.workload_id] * 2


@pytest.mark.parametrize("path,value", [
    (("base", "digest"), "f" * 64), (("data", "digest"), "f" * 64),
    (("tokenizer", "digest"), "f" * 64), (("chat_template", "digest"), "f" * 64),
    (("optimizer", "lr"), 0.002), (("runtime", "source_digest"), "f" * 64),
    (("runtime", "environment_digest"), "f" * 64), (("seed",), 18),
    (("params",), {"type": "LoRA", "targets": ["q_proj"], "rank": 4, "alpha": 8}),
    (("resume",), {"checkpoint": artifact("checkpoint", "b"), "state_digest": "c" * 64,
                    "step": 2, "data_position_digest": "d" * 64}),
])
def test_training_identity_changes_with_behavior_or_content(path, value):
    assert TrainingSpec(changed(training(), path, value)).workload_id != TrainingSpec(training()).workload_id


def test_adapter_slot_order_is_part_of_identity():
    value = training()
    value["params"] = {"type": "Bank", "targets": ["q_proj"], "slots": [
        {"type": "Slot", "rank": 4, "alpha": 8, "seed": 17},
        {"type": "Slot", "rank": 8, "alpha": 16, "seed": 19},
    ]}
    first = TrainingSpec(value)
    value["params"]["slots"].reverse()
    assert TrainingSpec(value).workload_id != first.workload_id


@pytest.mark.parametrize("path,value", [
    (("generation", "max_new_tokens"), 128), (("generation", "temperature"), 0.1),
    (("generation", "mode"), "sample"), (("engine", "tensor_parallel_size"), 2), (("engine", "tensor_parallel_size"), True),
    (("engine", "version"), "latest"), (("engine", "attention_backend"), "eager"),
    (("readiness", "verify_artifact"), False), (("readiness", "verify_fingerprint"), False),
    (("resources",), resources("cpu")),
])
def test_serving_configuration_is_explicit_and_consistent(path, value):
    with pytest.raises(ContractError):
        ServingSpec(changed(serving(), path, value))


@pytest.mark.parametrize("path,value", [
    (("generation", "seed"), 18), (("engine", "version"), "0.0.2"),
    (("engine", "use_kv_cache"), False), (("adapter",), artifact("adapter", "d")),
])
def test_serving_identity_includes_generation_engine_and_adapter(path, value):
    assert ServingSpec(changed(serving(), path, value)).workload_id != ServingSpec(serving()).workload_id


def test_provider_change_preserves_workload_but_changes_execution_identity():
    first = ExecutionRequest(request("s3"))
    second = ExecutionRequest(request("gs"))
    assert first.workload_id == second.workload_id
    assert first.target_id != second.target_id
    assert first.digest != second.digest
    retry = ExecutionRequest(changed(first.to_dict(), ("submission_key",), "another-submission"))
    assert retry.workload_id == first.workload_id
    assert retry.digest != first.digest


@pytest.mark.parametrize("path,value", [
    (("backend",), "process"), (("provider",), "aws"), (("namespace",), "Uppercase"),
    (("service_account",), None), (("image_repository",), "registry.example/kilearn:latest"),
    (("artifact_root",), "gs://test-bucket/artifacts"), (("accelerator_model",), None),
    (("resources",), resources("cpu")),
])
def test_cloud_targets_refuse_inconsistent_provider_configuration(path, value):
    with pytest.raises(ContractError):
        TargetSpec(changed(target("s3"), path, value))


@pytest.mark.parametrize("path,value", [
    (("workload", "runtime", "image_digest"), None),
    (("target", "resources", "cpu_cores"), 1),
    (("target", "resources", "accelerator_memory_bytes"), 1),
])
def test_request_reconciles_workload_and_target(path, value):
    with pytest.raises(ContractError):
        ExecutionRequest(changed(request("gs"), path, value))


@pytest.mark.parametrize("mutation", ["missing", "extra", "duplicate", "wrong_digest", "same_location"])
def test_input_bindings_must_be_complete_unambiguous_and_content_bound(mutation):
    value = request()
    if mutation == "missing":
        value["inputs"].pop()
    elif mutation == "extra":
        value["inputs"].append({"artifact": artifact("dataset", "e"), "uri": "file:///tmp/kilearn-artifacts/extra"})
    elif mutation == "duplicate":
        value["inputs"].append(deepcopy(value["inputs"][0]))
    elif mutation == "wrong_digest":
        value["inputs"][0]["artifact"] = artifact("checkpoint", "e")
    else:
        value["inputs"][1]["uri"] = value["inputs"][0]["uri"]
    with pytest.raises(ContractError):
        ExecutionRequest(value)


@pytest.mark.parametrize("uri", [
    "file:///tmp/kilearn-artifacts/../secret", "file:///tmp/kilearn-artifacts-elsewhere/weights",
    "file:///tmp/kilearn-artifacts/%2e%2e/secret", "file://host/tmp/kilearn-artifacts/file",
    "s3://user:secret@test-bucket/artifacts/file", "https://example.com/file",
    "file:///tmp/kilearn-artifacts/file?token=secret", "file:///tmp/kilearn-artifacts/file#part",
])
def test_input_locations_cannot_escape_the_selected_artifact_root(uri):
    with pytest.raises(ContractError):
        ExecutionRequest(changed(request(), ("inputs", 0, "uri"), uri))


def test_receipt_orders_instants_instead_of_wall_clock_strings():
    value = receipt()
    assert ExecutionReceipt(value).request_id == ExecutionRequest(value["request"]).digest
    # Lexically later time, but one minute before the actual start.
    value["finished_at"] = "2026-10-28T16:59:00Z"
    with pytest.raises(ContractError):
        ExecutionReceipt(value)


@pytest.mark.parametrize("path,value", [
    (("started_at",), "2026-10-28T10:00:00"), (("finished_at",), "2026-02-30T17:01:00Z"),
    (("observed", "source_digest"), "f" * 64), (("observed", "environment_digest"), "f" * 64),
    (("observed", "engine_version"), "unexpected-engine"), (("outputs",), []),
    (("evidence",), []), (("error",), {"code": "ERROR", "message": "failed"}),
    (("status",), "pending"), (("status",), "failed"),
])
def test_receipt_cannot_report_inconsistent_success(path, value):
    with pytest.raises(ContractError):
        ExecutionReceipt(changed(receipt(), path, value))


def test_failed_attempt_can_record_observed_runtime_mismatch_without_claiming_success():
    value = receipt()
    value.update(status="failed", outputs=[], evidence=[], error={"code": "RUNTIME_MISMATCH", "message": "wrong runtime"})
    value["observed"]["environment_digest"] = "f" * 64
    failed = ExecutionReceipt(value)
    value["attempt_id"] = "attempt-2"
    retry = ExecutionReceipt(value)
    assert failed.workload_id == retry.workload_id
    assert failed.request_id == retry.request_id
    assert failed.digest != retry.digest


def test_importing_contracts_does_not_import_training_or_provider_sdks(tmp_path):
    script = "import sys; import kilearn_cloud; assert not {'torch', 'kilearn', 'boto3', 'google.cloud'} & sys.modules.keys()"
    subprocess.run([sys.executable, "-I", "-c", script], check=True, cwd=tmp_path)


@pytest.mark.parametrize("provider", ["local", "s3", "gs"])
def test_complete_requests_accept_each_declared_provider(provider):
    assert ExecutionRequest(request(provider)).target_id == TargetSpec(target(provider)).target_id


def test_failed_receipt_can_record_failure_before_runtime_start():
    value = receipt()
    value.update(status="failed", observed=None, outputs=[], evidence=[],
                 error={"code": "START_FAILED", "message": "worker did not start"})
    assert ExecutionReceipt(value).to_dict()["observed"] is None
    value.update(status="succeeded", error=None)
    with pytest.raises(ContractError):
        ExecutionReceipt(value)


def test_successful_training_requires_the_requested_kind_of_output():
    value = receipt()
    value["outputs"] = [artifact("dataset", "9")]
    with pytest.raises(ContractError):
        ExecutionReceipt(value)
    value["outputs"] = [artifact("adapter", "9")]
    with pytest.raises(ContractError):
        ExecutionReceipt(value)


def test_serving_receipt_binds_deployed_artifact_and_observed_engine():
    value = receipt()
    value["request"] = request("s3", serving())
    value["observed"] = {
        **value["request"]["workload"]["runtime"], "python_version": "3.13.0",
        "engine_version": "0.0.1", "device": "cuda", "accelerator_model": "test-gpu",
        "accelerators": 1, "driver_version": "test-driver", "runtime_version": "test-runtime",
    }
    value["outputs"] = [value["request"]["workload"]["base"]]
    assert ExecutionReceipt(value).workload_id == ServingSpec(serving()).workload_id
    with pytest.raises(ContractError):
        ExecutionReceipt(changed(value, ("observed", "engine_version"), "0.0.2"))
    with pytest.raises(ContractError):
        ExecutionReceipt(changed(value, ("outputs",), [artifact("checkpoint", "f")]))


@pytest.mark.parametrize("bad", ["line\nfeed", "tab\there", "\x00null", "\ud800"])
def test_strings_reject_controls_and_invalid_unicode(bad):
    with pytest.raises(ContractError):
        TargetSpec(changed(target("s3"), ("cluster",), bad))


@pytest.mark.parametrize("original,replacement", [
    ('"seed": 17', '"seed": 18, "seed": 17'),
    ('"lr": 0.001', '"lr": 0.002, "lr": 0.001'),
])
def test_duplicate_keys_are_refused_in_otherwise_valid_documents(original, replacement):
    payload = json.dumps(training()).replace(original, replacement)
    with pytest.raises(ContractError):
        TrainingSpec.from_json(payload)
    with pytest.raises(ContractError):
        parse_document(payload)


@pytest.mark.parametrize("number", ["NaN", "Infinity", "-Infinity", "1e999"])
def test_nonfinite_wire_values_are_refused_in_otherwise_valid_documents(number):
    payload = json.dumps(training()).replace('"lr": 0.001', '"lr": ' + number)
    with pytest.raises(ContractError):
        TrainingSpec.from_json(payload)


@pytest.mark.parametrize("container", ["object", "array"])
def test_cyclic_input_is_a_contract_error(container):
    value = training()
    if container == "object":
        value["params"] = value
    else:
        cycle = []
        cycle.append(cycle)
        value["signals"] = cycle
    with pytest.raises(ContractError, match="cyclic"):
        TrainingSpec(value)


@pytest.mark.parametrize("provider,uri", [
    ("local", "file:/tmp/kilearn-artifacts/weights"),
    ("local", "file:///tmp/kilearn-artifacts//weights"),
    ("s3", "S3://test-bucket/artifacts/weights"),
    ("s3", "s3://[invalid/artifacts/weights"),
])
def test_artifact_bindings_refuse_ambiguous_uri_spellings(provider, uri):
    value = request(provider)
    value["inputs"][0]["uri"] = uri
    with pytest.raises(ContractError):
        ExecutionRequest(value)


@pytest.mark.parametrize("timestamp", ["2026-10-29T20:01:00+01:99", "2026-10-29T20:01:00-00:00"])
def test_receipt_refuses_invalid_or_unknown_timezone_offsets(timestamp):
    value = receipt()
    value["finished_at"] = timestamp
    with pytest.raises(ContractError, match="timestamp"):
        ExecutionReceipt(value)
