"""CPU architecture evidence is explicitly scoped and never presented as measured accelerator qualification."""

import json

import pytest
import torch

from kilearn import onboard
from kilearn.cli.onboard import write_tiny

pytestmark = pytest.mark.t0
SCOPE = {"kind": "architecture_config_baseline", "device_type": "cpu", "world_size": 1}


def _record(model):
    return json.loads(onboard.record_path(type(model).__name__, "fp32").read_text(encoding="utf-8"))


def _write(record, model, directory):
    onboard.record_path(type(model).__name__, "fp32", directory).write_text(json.dumps(record), encoding="utf-8")


@pytest.mark.parametrize("field", ("schema", "architecture", "precision", "scope", "world_size", "required"))
def test_admission_checks_the_record_identity_and_measurement_scope(model, tmp_path, field):
    assert onboard.require(model, "fp32")["passed"] is True
    record = _record(model)
    if field == "schema":
        record.pop("schema", None)
    elif field == "scope":
        record["scope"] = {**SCOPE, "device_type": "mps"}
    elif field == "world_size":
        record["scope"] = {**SCOPE, "world_size": True}
    elif field == "required":
        record["required"] = ["G0"]
    else:
        record[field] = "a different contract"
    _write(record, model, tmp_path)
    with pytest.raises(onboard.NotOnboarded):
        onboard.require(model, "fp32", records=tmp_path)


@pytest.mark.parametrize("field", ("scope", "gate_passed", "evidence_passed", "record_passed"))
def test_each_evidence_entry_must_have_cpu_scope_and_literal_pass_results(model, tmp_path, field):
    record = _record(model)
    evidence = next(iter(record["evidence"].values()))
    if field == "scope":
        evidence["scope"] = {**SCOPE, "device_type": "cuda"}
    elif field == "gate_passed":
        evidence["gates"]["G0"]["passed"] = "false"
    elif field == "evidence_passed":
        evidence["passed"] = 1
    else:
        record["passed"] = "true"
    _write(record, model, tmp_path)
    with pytest.raises(onboard.NotOnboarded):
        onboard.require(model, "fp32", records=tmp_path)


@pytest.mark.parametrize("placement", ("meta", "mixed"))
def test_baseline_admission_refuses_unmaterialized_or_mixed_tensors(model, placement):
    if placement == "meta":
        model.to("meta")
    else:
        model.register_buffer("unmeasured_buffer", torch.empty(1, device="meta"))
    with pytest.raises(onboard.NotOnboarded, match="materialized|single device"):
        onboard.require(model, "fp32")


@pytest.mark.parametrize("evidence", ({}, {"test": {"gates": {"G7": {"passed": "false"}}}},
                                         {"test": {"gates": {"G7": {"passed": 1}}}}))
def test_packing_needs_nonempty_literal_true_results(evidence):
    assert not onboard.certifies_packing({"evidence": evidence})
    assert onboard.certifies_packing({"evidence": {"test": {"gates": {"G7": {"passed": True}}}}})


def test_gate_records_cpu_scope_even_under_a_different_default_device(tmp_path):
    checkpoint = write_tiny(tmp_path)
    with torch.device("meta"):
        result = onboard.gate(checkpoint, "fp32", source="scoped-test", records=tmp_path / "records", write=False)
    assert result["schema"] == "kiln.support/2"
    assert result["scope"] == SCOPE and result["evidence"]["scoped-test"]["scope"] == SCOPE
    assert result["passed"] is True


def test_gate_cannot_hide_failed_retained_evidence_behind_a_stale_summary(model, tmp_path):
    records = tmp_path / "records"
    records.mkdir()
    previous = _record(model)
    next(iter(previous["evidence"].values()))["gates"]["G1"]["passed"] = False
    assert previous["passed"] is True
    _write(previous, model, records)
    result = onboard.gate(write_tiny(tmp_path / "checkpoint"), "fp32", source="new-test", records=records, write=False)
    assert result["evidence"]["new-test"]["passed"] is True
    assert result["passed"] is False
