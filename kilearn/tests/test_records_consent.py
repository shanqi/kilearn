"""Feedback needs both its own permission and permission to reuse its target's content."""

import copy
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

from kilearn import records as kr

pytestmark = pytest.mark.t0
NOW = datetime(2023, 9, 1, tzinfo=timezone.utc)
DENIALS = ("revoked", "expires", "purpose", "future")


def independent_grants(kind):
    rows, problems = kr.read_jsonl(Path(kr.__file__).parent / "schemas/examples/bundle.jsonl")
    assert not problems
    by_id = {r["id"]: r for r in rows}
    feedback = by_id["fb_ada_2" if kind == "fact" else "fb_ada_1"]
    if kind == "output":
        # A training-split output lets the same boundary be tested for personal training too.
        feedback["target"] = "msg_volley_june_1"
        feedback["edit"]["before"] = kr.text_of(by_id[feedback["target"]])
    target = by_id[feedback["target"]]
    source = by_id[target["evidence"][0]] if kind == "fact" else target
    grants = {}
    for name, record in (("feedback", feedback), ("target", source)):
        grant = copy.deepcopy(by_id["cg_ada_1"])
        grant["id"] = f"cg_{name}"
        rows.append(grant)
        record["consent"] = grant["id"]
        grants[name] = grant
    assert kr.validate(rows).ok
    return rows, feedback, target, source, grants


def deny(grant, restriction, purpose):
    if restriction == "purpose":
        grant["purposes"].remove(purpose)
    else:
        key = "granted" if restriction == "future" else restriction
        grant[key] = {"at": "2099-01-01T00:00:00Z" if restriction == "future" else "2023-08-01T00:00:00Z",
                      "precision": "second", "clock": "ingest", "tz_known": True}


CASES = [(kind, purpose) for kind in ("fact", "output") for purpose in ("retrieval", "evaluation")]
CASES.append(("output", "personal_training"))


@pytest.mark.parametrize("kind,purpose", CASES)
@pytest.mark.parametrize("restricted", ("feedback", "target"))
@pytest.mark.parametrize("restriction", DENIALS)
def test_feedback_and_target_grants_are_both_required(kind, purpose, restricted, restriction):
    rows, feedback, target, source, grants = independent_grants(kind)
    allowed, _ = kr.usable_for(rows, purpose, NOW)
    assert {feedback["id"], target["id"]} <= {r["id"] for r in allowed}

    deny(grants[restricted], restriction, purpose)
    assert kr.validate(rows).ok
    allowed, refused = kr.usable_for(rows, purpose, NOW)
    allowed_ids = {r["id"] for r in allowed}
    refusals = {p.record: p for p in refused}
    assert feedback["id"] not in allowed_ids
    assert grants[restricted]["id"] in refusals[feedback["id"]].detail
    assert refusals[feedback["id"]].rule == f"purpose.{purpose}"
    if restricted == "feedback":
        assert {target["id"], source["id"]} <= allowed_ids
    else:
        assert not {target["id"], source["id"]} & allowed_ids


@pytest.mark.parametrize("kind,restricted", (("fact", "feedback"), ("output", "target")))
@pytest.mark.parametrize("restriction", DENIALS)
def test_usable_cli_reports_the_independent_grant_refusal(tmp_path, kind, restricted, restriction):
    rows, feedback, target, _, grants = independent_grants(kind)
    deny(grants[restricted], restriction, "retrieval")
    assert kr.validate(rows).ok
    path = tmp_path / "independent-grants.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    # Run the same package as the test, including a copied package under the mutation harness.
    result = subprocess.run([sys.executable, "-B", "-m", "kilearn.records", "usable", str(path),
                             "--purpose", "retrieval"], cwd=Path(kr.__file__).resolve().parents[1],
                            capture_output=True, text=True,
                            encoding="utf-8", check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(result.stdout)
    refused = {p["record"]: p for p in report["refused"]}
    assert feedback["id"] in refused
    assert grants[restricted]["id"] in refused[feedback["id"]]["detail"]
    assert (target["id"] in refused) == (restricted == "target")


@pytest.mark.parametrize("purpose", kr.TRAINING)
def test_own_training_permission_cannot_make_fact_feedback_trainable(purpose):
    rows, feedback, target, _, grants = independent_grants("fact")
    for grant in grants.values():
        if purpose not in grant["purposes"]:
            grant["purposes"].append(purpose)
    assert kr.validate(rows).ok
    allowed, _ = kr.usable_for(rows, purpose, NOW)
    assert not {feedback["id"], target["id"]} & {r["id"] for r in allowed}
