"""Malformed uploads report problems; governance remains valid after content is physically removed."""

import copy
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

import pytest

from kilearn import records as kr

pytestmark = pytest.mark.t0
NOW = datetime(2023, 9, 1, tzinfo=timezone.utc)
AT = {"at": "2023-08-01T00:00:00Z", "precision": "second", "clock": "ingest", "tz_known": True}


def bundle():
    return [json.loads(line) for line in (Path(kr.__file__).parent / "schemas/examples/bundle.jsonl")
            .read_text(encoding="utf-8").split("\n") if line]


def record(records, rid):
    return next(r for r in records if r["id"] == rid)


def tombstone(target, person="p_ada", id="ts_delete"):
    return {"schema": "kiln.tombstone/1", "id": id, "person": person, "targets": [target],
            "reason": "user_request", "at": copy.deepcopy(AT)}


@pytest.mark.parametrize("schema", ([], {}, None, 0, True, "kiln.unknown/1"))
def test_invalid_schema_discriminators_return_structured_problems(schema):
    report = kr.validate([{"schema": schema, "id": "msg_bad"}])
    assert not report.ok and report.problems[0].rule == "schema.unknown_type"
    assert json.loads(json.dumps(asdict(report)))["problems"]


@pytest.mark.parametrize("rid,field", (("p_ada", "created"), ("cg_ada_1", "granted"),
                                       ("src_chat_export_1", "received"), ("se_volley_june", "started"),
                                       ("msg_volley_june_0", "time"), ("as_ada_record_1", "valid_from"),
                                       ("as_ada_record_2", "derived_by")))
def test_impossible_calendar_values_are_reported_before_cross_record_checks(rid, field):
    records = bundle()
    target = record(records, rid)[field]
    if field == "derived_by":
        target = target["at"]
    target["at"] = "2023-99-31T25:61:00+99:00"
    report = kr.validate(records)
    assert not report.ok and any(p.record == rid and p.rule == "time.invalid" for p in report.problems)


@pytest.mark.parametrize("value", (float("nan"), float("inf"), -float("inf")))
def test_nonfinite_python_values_are_not_valid_json_records(value):
    records = bundle()
    record(records, "as_ada_hamster")["value"] = value
    report = kr.validate(records)
    assert not report.ok and any(p.rule == "json.nonfinite" for p in report.problems)


@pytest.mark.parametrize("payload", ('{"schema":[],"id":"x"}\n', '{"schema":{},"id":"x"}\n',
                                     '{"value":NaN}\n', '{"schema":"bad","schema":"kiln.person/1"}\n'))
def test_malformed_jsonl_cli_returns_a_report_without_a_traceback(tmp_path, payload):
    path = tmp_path / "invalid.jsonl"
    path.write_text(payload, encoding="utf-8")
    result = subprocess.run([sys.executable, "-B", "-m", "kilearn.records", "validate", str(path)],
                            cwd=Path(kr.__file__).resolve().parents[1], capture_output=True, text=True, encoding="utf-8")
    assert result.returncode == 1 and "Traceback" not in result.stderr
    assert json.loads(result.stdout)["ok"] is False


def test_invalid_utf8_returns_a_read_problem(tmp_path):
    path = tmp_path / "invalid.jsonl"
    path.write_bytes(b"\xff")
    records, problems = kr.read_jsonl(path)
    assert not records and problems and problems[0].rule == "json.encoding"


def test_excessively_nested_json_returns_a_read_problem(tmp_path):
    path = tmp_path / "deep.jsonl"
    # past the JSON decoder's own nesting limit on every supported Python: 3.12 and 3.13 refuse 10,000, while 3.14's
    # decoder counts C stack, not depth, and parses 50,000 on a Mac
    depth = 1_000_000
    path.write_text("[" * depth + "0" + "]" * depth + "\n", encoding="utf-8")
    records, problems = kr.read_jsonl(path)
    assert not records and problems and problems[0].rule == "json.invalid"


@pytest.mark.parametrize("upload", (None, False, 3))
def test_noniterable_uploads_return_a_structured_problem(upload):
    report = kr.validate(upload)
    assert not report.ok and report.problems[0].rule == "input.invalid"


@pytest.mark.parametrize("inactive", ("deleted", "hypothetical", "ironic"))
def test_only_active_factual_assertions_occupy_the_single_value_slot(inactive):
    records = bundle()
    old = record(records, "as_ada_hamster")
    replacement = copy.deepcopy(old)
    replacement.update(id="as_replacement", value="replacement")
    records.append(replacement)
    if inactive == "deleted":
        records.append(tombstone(old["id"]))
    else:
        old["epistemic"] = inactive
    report = kr.validate(records)
    assert report.ok, report.problems
    selected, refused = kr.usable_for(records, "retrieval", NOW)
    assert replacement["id"] in {r["id"] for r in selected}
    assert old["id"] not in {r["id"] for r in selected}
    assert any(p.record == old["id"] for p in refused)


@pytest.mark.parametrize("level", ("source", "session"))
@pytest.mark.parametrize("denial", ("revoked", "expired", "purpose"))
def test_message_fact_and_feedback_require_each_ancestor_grant(level, denial):
    records = bundle()
    message = record(records, "msg_volley_net_ninjas_0")
    ancestor = record(records, message[level])
    grant = copy.deepcopy(record(records, "cg_ada_1"))
    grant["id"] = "cg_ancestor"
    ancestor["consent"] = grant["id"]
    records.append(grant)
    wanted = {message["id"], "as_ada_record_2", "fb_ada_2"}
    assert wanted <= {r["id"] for r in kr.usable_for(records, "retrieval", NOW)[0]}
    if denial == "purpose":
        grant["purposes"] = ["personal_training"]
    else:
        grant["revoked" if denial == "revoked" else "expires"] = copy.deepcopy(AT)
    assert kr.validate(records).ok
    selected, refused = kr.usable_for(records, "retrieval", NOW)
    assert not wanted & {r["id"] for r in selected}
    assert wanted <= {p.record for p in refused}


def test_context_outputs_and_their_facts_are_deleted_with_the_context():
    records = bundle()
    assistant = record(records, "msg_volley_net_ninjas_1")
    assistant["context"] = ["msg_volley_june_0"]
    records.append(tombstone("msg_volley_june_0"))
    report = kr.validate(records)
    assert report.ok, report.problems
    assert assistant["id"] in report.deleted and "fb_ada_1" in report.deleted


def test_context_permission_propagates_to_outputs_facts_and_feedback():
    records = bundle()
    context = record(records, "msg_volley_june_0")
    output = record(records, "msg_volley_net_ninjas_1")
    output["context"] = [context["id"]]
    grant = copy.deepcopy(record(records, "cg_ada_1"))
    grant["id"] = "cg_context"
    context["consent"] = grant["id"]
    records.append(grant)
    fact = copy.deepcopy(record(records, "as_ada_hamster"))
    fact.update(id="as_output", subject="output.summary", stance="assistant_said", evidence=[output["id"]])
    feedback = copy.deepcopy(record(records, "fb_ada_2"))
    feedback.update(id="fb_output", target=fact["id"])
    records.extend([fact, feedback])
    assert kr.validate(records).ok
    wanted = {output["id"], "fb_ada_1", fact["id"], feedback["id"]}
    assert wanted <= {r["id"] for r in kr.usable_for(records, "retrieval", NOW)[0]}
    grant["revoked"] = copy.deepcopy(AT)
    assert not wanted & {r["id"] for r in kr.usable_for(records, "retrieval", NOW)[0]}


@pytest.mark.parametrize("target", ("msg_volley_june_0", "as_ada_record_1"))
def test_context_evidence_cycles_report_and_refuse_instead_of_recursing(target):
    records = bundle()
    record(records, "msg_volley_june_0")["context"] = [target]
    report = kr.validate(records)
    assert not report.ok and any(p.rule == "dependency.cycle" for p in report.problems)
    with pytest.raises(kr.InvalidRecords, match="dependency.cycle"):  # usable_for validates first
        kr.usable_for(records, "retrieval", NOW)


def split_sources():
    records = bundle()
    source = copy.deepcopy(record(records, "src_chat_export_1"))
    source["id"] = "src_later"
    source["raw"]["sha256"] = "b" * 64
    records.append(source)
    record(records, "se_volley_net_ninjas")["source"] = source["id"]
    for rid in ("msg_volley_net_ninjas_0", "msg_volley_net_ninjas_1"):
        message = record(records, rid)
        message["source"] = source["id"]
        message["raw"]["sha256"] = source["raw"]["sha256"]
    assert kr.validate(records).ok
    return records


@pytest.mark.parametrize("target", ("as_ada_record_1", "src_chat_export_1"))
def test_purging_old_fact_or_source_preserves_unchanged_successor_with_content_free_markers(target):
    records = split_sources() + [tombstone(target)]
    before = copy.deepcopy(records)
    report = kr.validate(records)
    assert report.ok and "as_ada_record_1" in report.deleted
    purged = kr.purge(records)
    assert records == before
    assert not set(report.deleted) & {r["id"] for r in purged}
    assert kr.validate(purged).ok
    assert record(purged, "as_ada_record_2") == record(before, "as_ada_record_2")
    markers = record(purged, "ts_delete")["purged"]
    assert {"id": "as_ada_record_1", "schema": "kiln.assertion/1"} in markers
    assert all(set(marker) == {"id", "schema"} for marker in markers)
    assert kr.purge(purged) == purged
    assert "as_ada_record_2" in {r["id"] for r in kr.usable_for(purged, "retrieval", NOW)[0]}


def test_person_purge_keeps_only_content_free_deletion_authority():
    records = bundle() + [tombstone("p_ada")]
    purged = kr.purge(records)
    assert len(purged) == 1 and purged[0]["schema"] == "kiln.tombstone/1"
    assert {"id": "p_ada", "schema": "kiln.person/1"} in purged[0]["purged"]
    assert kr.validate(purged).ok and kr.usable_for(purged, "retrieval", NOW)[0] == []


@pytest.mark.parametrize("defect", ("owner", "type", "live_collision", "context", "bare_target"))
def test_purged_markers_cannot_forge_ownership_type_or_live_reference_resolution(defect):
    records = kr.purge(bundle() + [tombstone("as_ada_record_1")])
    old = record(records, "ts_delete")
    if defect == "owner":
        bob = copy.deepcopy(record(records, "p_ada"))
        bob["id"] = "p_bob"
        records.append(bob)
        old["person"] = "p_bob"
    elif defect == "type":
        old["purged"][0]["schema"] = "kiln.message/1"
    elif defect == "live_collision":
        records.append(copy.deepcopy(record(bundle(), "as_ada_record_1")))
    elif defect == "context":
        record(records, "msg_volley_net_ninjas_1")["context"] = ["as_ada_record_1"]
    else:
        old.pop("purged")
    report = kr.validate(records)
    assert not report.ok
    expected = {"owner": "ref.other_person", "type": "purge.type", "live_collision": "purge.live_target",
                "context": "ref.missing", "bare_target": "ref.missing"}[defect]
    assert any(p.rule == expected for p in report.problems)


def test_conflicting_tombstone_ownership_is_refused_even_before_target_arrives():
    records = bundle()
    bob = copy.deepcopy(record(records, "p_ada"))
    bob["id"] = "p_bob"
    records.extend([bob, tombstone("as_not_seen"), tombstone("as_not_seen", "p_bob", "ts_bob")])
    report = kr.validate(records)
    assert not report.ok and any(p.rule == "ref.other_person" for p in report.problems)


def test_unsupported_partial_head_purge_fails_without_rewriting_input_or_its_split():
    records = bundle()
    session = record(records, "se_volley_june")
    messages = sorted((r for r in records if r.get("session") == session["id"]), key=lambda r: r["seq"])
    old_split = session["split"]
    for i in range(1000):
        text = f"remaining turn {i}"
        if kr.split_of(kr.split_key(session["person"], session["started"], text)) != old_split:
            messages[1]["content"] = [{"type": "text", "text": text}]
            break
    records.append(tombstone(messages[0]["id"]))
    assert kr.validate(records).ok
    before = copy.deepcopy(records)
    with pytest.raises(ValueError, match="split.mismatch"):
        kr.purge(records)
    assert records == before
