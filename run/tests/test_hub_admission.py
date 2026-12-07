"""Admission under a policy against kilearn's support records, the project's own folder first, and `write_shrunk` for a
CPU gate of a release (kilearn_run.hub.admission). What the project chooses (its folder, the name it is recorded under,
its declarations' name) is passed in and recorded as given."""

import json
from pathlib import Path

import pytest
import torch
from kilearn import model as km
from kilearn import onboard
from kilearn.testing import tiny_config
from safetensors.torch import save_file

from kilearn_run.hub import admission

pytestmark = pytest.mark.t0

RELEASES = Path(onboard.__file__).parent / "fixtures"  # release configs kilearn ships for its own gates


@pytest.fixture(scope="module")
def project_records(tmp_path_factory) -> Path:
    """The tiny architecture gated in fp32 into a project's own records folder."""
    root = tmp_path_factory.mktemp("project")
    checkpoint = root / "checkpoint"
    checkpoint.mkdir()
    model = km.build(tiny_config(), dtype=torch.float32, seed=0)
    model.config.architectures = [type(model).__name__]
    model.config.save_pretrained(checkpoint)
    save_file({n: t.contiguous() for n, t in km.stored_state(model).items()}, str(checkpoint / "model.safetensors"))
    record = admission.gate(checkpoint, "fp32", source="tiny (the project's gate)", records=root / "support")
    assert record["passed"]
    return root / "support"


def tiny():
    return km.build(tiny_config(), dtype=torch.float32, seed=0)


def test_strict_admits_from_the_projects_records_under_its_label(project_records):
    admitted = admission.admit(tiny(), "fp32", policy="strict", records=project_records, label="example",
                               declarations="example.declarations/1")
    assert admitted == {"policy": "strict", "admitted": True, "records": "example",
                        "directory": str(project_records), "architecture": "Qwen3_5ForCausalLM",
                        "precision": "fp32", "evidence": ["tiny (the project's gate)"],
                        "declaration_extensions": "example.declarations/1"}


def test_kilearns_own_records_admit_when_the_projects_folder_has_none(tmp_path):
    for records in (tmp_path / "empty", None):  # an empty folder, or none: kilearn's package
        admitted = admission.admit(tiny(), "fp32", policy="strict", records=records, label="example")
        assert admitted["records"] == "kilearn" and admitted["directory"] == str(onboard.RECORDS)
        assert admitted["declaration_extensions"] is None


@pytest.fixture
def contributed(tmp_path, monkeypatch):
    """A records directory an installed package contributes (kilearn.contributions), holding a copy of kilearn's own fp32
    record of the tiny architecture with its evidence renamed, so the record read can be told apart."""
    from kilearn import contributions

    folder = tmp_path / "contributed"
    folder.mkdir()
    name = "Qwen3_5ForCausalLM.fp32.json"
    record = json.loads((onboard.RECORDS / name).read_text(encoding="utf-8"))
    record["evidence"] = {f"contributed copy of {source}": e for source, e in record["evidence"].items()}
    (folder / name).write_text(json.dumps(record), encoding="utf-8")
    monkeypatch.setattr(contributions, "records", lambda: [folder])
    return folder


def test_kilearns_own_record_admits_before_a_contributed_one(tmp_path, contributed):
    """A contribution adds records, it never shadows kilearn's own: with the project's folder empty, kilearn's record
    admits, not the contributed copy (which kilearn's `require` reads first when asked for the project's folder)."""
    kilearns = json.loads((onboard.RECORDS / "Qwen3_5ForCausalLM.fp32.json").read_text(encoding="utf-8"))
    for records in (tmp_path / "empty", None):
        admitted = admission.admit(tiny(), "fp32", policy="strict", records=records, label="example")
        assert admitted["records"] == "kilearn" and admitted["directory"] == str(onboard.RECORDS)
        assert admitted["evidence"] == sorted(kilearns["evidence"])


def test_a_contributed_record_is_recorded_with_the_folder_it_was_read_from(tmp_path, contributed, monkeypatch):
    """Where neither the project's folder nor kilearn's package holds a record, a contributed one admits, and the run's
    admission names the contributed folder, not the project's."""
    monkeypatch.setattr(onboard, "RECORDS", tmp_path / "kilearn-has-none")
    admitted = admission.admit(tiny(), "fp32", policy="strict", records=tmp_path / "empty", label="example")
    assert admitted["records"] == "contributed" and admitted["directory"] == str(contributed)
    assert all(source.startswith("contributed copy of ") for source in admitted["evidence"])


def _kilearns_record_failed(tmp_path, monkeypatch):
    """kilearn's package holding its fp32 record of the tiny architecture with failed evidence, as a gate after a pin
    bump would write it."""
    name = "Qwen3_5ForCausalLM.fp32.json"
    record = json.loads((onboard.RECORDS / name).read_text(encoding="utf-8"))
    for evidence in record["evidence"].values():
        evidence["passed"] = False
    (tmp_path / "kilearns").mkdir()
    (tmp_path / "kilearns" / name).write_text(json.dumps(record), encoding="utf-8")
    monkeypatch.setattr(onboard, "RECORDS", tmp_path / "kilearns")


def test_a_contributed_record_never_admits_what_kilearns_own_record_refuses(tmp_path, contributed, monkeypatch):
    """kilearn's own record decides for kilearn's package as require() reads it: a contributed copy that would pass comes
    after it and is not read, under strict and experimental alike, with the project's folder empty or none."""
    _kilearns_record_failed(tmp_path, monkeypatch)
    for records in (None, tmp_path / "empty"):
        with pytest.raises(onboard.NotOnboarded, match="kilearn: .*failed onboarding gates"):
            admission.admit(tiny(), "fp32", policy="strict", records=records, label="example")
        refused = admission.admit(tiny(), "fp32", policy="experimental", records=records, label="example")
        assert refused["admitted"] is False and not any(r.startswith("contributed") for r in refused["refused"])


def test_a_project_record_that_refuses_still_falls_back_to_kilearns_own(tmp_path, project_records, monkeypatch):
    """The project's folder first, then kilearn's package, as before: a project's record that refuses (its evidence
    failed) leaves kilearn's own record to admit, and with neither admitting, each says why (two refusals)."""
    name = "Qwen3_5ForCausalLM.fp32.json"
    record = json.loads((project_records / name).read_text(encoding="utf-8"))
    for evidence in record["evidence"].values():
        evidence["passed"] = False
    (tmp_path / "bad").mkdir()
    (tmp_path / "bad" / name).write_text(json.dumps(record), encoding="utf-8")
    assert admission.admit(tiny(), "fp32", policy="strict", records=tmp_path / "bad", label="example")["records"] == "kilearn"
    monkeypatch.setattr(onboard, "RECORDS", tmp_path / "kilearn-has-none")  # the project's refuses, kilearn has none
    refused = admission.admit(tiny(), "fp32", policy="experimental", records=tmp_path / "bad", label="example")
    assert [r.split(":")[0] for r in refused["refused"]] == ["example", "kilearn"]
    assert "failed onboarding gates" in refused["refused"][0] and "no support record" in refused["refused"][1]


def test_experimental_records_every_refusal_and_strict_raises_with_them(tmp_path):
    model = torch.nn.Linear(2, 2)  # an architecture nobody declares or gated
    refused = admission.admit(model, "fp32", policy="experimental", records=tmp_path, label="example")
    assert refused["admitted"] is False and refused["policy"] == "experimental"
    assert [r.split(":")[0] for r in refused["refused"]] == ["example", "kilearn"]
    with pytest.raises(onboard.NotOnboarded) as error:
        admission.admit(model, "fp32", policy="strict", records=tmp_path, label="example")
    assert str(error.value) == "; ".join(refused["refused"])


def test_a_policy_other_than_strict_or_experimental_is_refused(project_records):
    with pytest.raises(ValueError, match="strict or experimental, got 'lenient'"):
        admission.admit(tiny(), "fp32", policy="lenient", records=project_records)


def test_a_shrunk_release_keeps_every_config_key_and_gates(tmp_path):
    release = tmp_path / "release"
    release.mkdir()
    raw = json.loads((RELEASES / "qwen3.5-0.8b-base" / "release_config.json").read_text(encoding="utf-8"))
    (release / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    shrunk = admission.write_shrunk(release, tmp_path / "shrunk")
    cfg = json.loads((shrunk / "config.json").read_text(encoding="utf-8"))
    assert set(cfg) == set(raw) and set(cfg["text_config"]) == set(raw["text_config"])
    assert cfg["text_config"]["hidden_size"] == 64 and cfg["text_config"]["num_hidden_layers"] == 4
    assert cfg["text_config"]["layer_types"] == raw["text_config"]["layer_types"][:4]
    record = admission.gate(shrunk, "fp32", source="test shrunk", records=tmp_path / "support")
    evidence = record["evidence"]["test shrunk"]
    assert evidence["gates"]["G0"]["passed"], evidence["gates"]["G0"]
    assert evidence["gates"]["G1"]["passed"] and evidence["gates"]["G8"]["passed"], evidence["gates"]


def test_a_shrunk_gemma4_release_keeps_its_layer_pattern_and_the_global_head(tmp_path):
    release = tmp_path / "release"
    release.mkdir()
    raw = json.loads((RELEASES / "gemma-4-12b" / "release_config.json").read_text(encoding="utf-8"))
    (release / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    shrunk = admission.write_shrunk(release, tmp_path / "shrunk")
    text = json.loads((shrunk / "config.json").read_text(encoding="utf-8"))["text_config"]
    assert set(text) == set(raw["text_config"])  # sizes changed, no key added or lost
    assert text["layer_types"] == raw["text_config"]["layer_types"][:6] and text["num_hidden_layers"] == 6
    assert text["global_head_dim"] == 2 * text["head_dim"] == 32 and text["vocab_size"] == 256
    record = admission.gate(shrunk, "fp32", source="test shrunk", records=tmp_path / "support")
    assert record["evidence"]["test shrunk"]["gates"]["G0"]["passed"], record["evidence"]["test shrunk"]["gates"]
