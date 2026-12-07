"""Training data identity follows content, authorization and provenance rather than record names."""

from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

import pytest

from kilearn import records as kr


pytestmark = pytest.mark.t0
NOW = datetime(2026, 10, 26, tzinfo=timezone.utc)
VERSIONS = {"connector": "chat-export 0.1", "compiler": "1", "codec": "abc", "seed": 0}


def _records():
    records, problems = kr.read_jsonl(Path(kr.__file__).parent / "schemas/examples/bundle.jsonl")
    assert not problems and kr.validate(records).ok
    return records


def _selected(records):
    return kr.usable_for(records, "personal_training", NOW)[0]


def _digest(records):
    assert kr.validate(records).ok
    return kr.selection_digest(_selected(records), records, "personal_training", NOW, VERSIONS)


def _record(records, rid):
    return next(r for r in records if r["id"] == rid)


def test_selected_message_content_changes_identity_without_renaming_records():
    original = _records()
    changed = deepcopy(original)
    _record(changed, "msg_volley_june_3")["content"][0]["text"] = "No hamster here, just my cat Miso."
    assert [r["id"] for r in _selected(original)] == [r["id"] for r in _selected(changed)]
    assert _digest(original) != _digest(changed)


@pytest.mark.parametrize("change", [
    lambda rs: _record(rs, "cg_ada_1")["terms"].update(version="2026-10"),
    lambda rs: _record(rs, "cg_ada_1").update(purposes=["retrieval", "personal_training"]),
    lambda rs: _record(rs, "cg_ada_1").update(expires={"at": "2027-01-01T00:00:00Z", "precision": "second",
                                                    "clock": "ingest", "tz_known": True}),
    lambda rs: _record(rs, "src_chat_export_1")["connector"].update(version="0.2"),
    lambda rs: _record(rs, "se_volley_june").update(title="Corrected provenance"),
])
def test_referenced_authorization_and_provenance_change_identity(change):
    original = _records()
    changed = deepcopy(original)
    change(changed)
    assert _selected(original) == _selected(changed)
    assert _digest(original) != _digest(changed)


def test_an_assertion_identity_includes_the_content_of_its_evidence():
    records = _records()
    assertion = _record(records, "as_ada_hamster")
    before = kr.selection_digest([assertion], records, "retrieval", NOW, VERSIONS)
    _record(records, "msg_volley_june_3")["content"][0]["text"] = "No hamster lives here; my cat is called Miso."
    assert kr.validate(records).ok
    assert before != kr.selection_digest([assertion], records, "retrieval", NOW, VERSIONS)


def test_complete_tombstones_are_hashed_even_after_target_content_is_purged():
    records = _records() + [{"schema": "kiln.tombstone/1", "id": "ts_removed", "person": "p_ada",
                            "targets": ["msg_removed"], "reason": "user_request",
                            "at": {"at": "2026-10-01T00:00:00Z", "precision": "second",
                                   "clock": "ingest", "tz_known": True}}]
    changed = deepcopy(records)
    changed[-1]["targets"] = ["msg_another_removed"]
    assert _selected(records) == _selected(changed)
    assert _digest(records) != _digest(changed)


def test_record_and_object_key_reordering_does_not_change_identity():
    def reorder(value):
        if isinstance(value, dict):
            return {k: reorder(v) for k, v in reversed(list(value.items()))}
        if isinstance(value, list):
            return [reorder(v) for v in value]
        return value
    records = _records()
    selected = _selected(records)
    before = kr.selection_digest(selected, records, "personal_training", NOW, VERSIONS)
    after = kr.selection_digest(list(reversed(reorder(selected))), list(reversed(reorder(records))),
                                "personal_training", NOW, reorder(VERSIONS))
    assert before == after


def test_message_content_part_order_remains_semantic():
    records = _records()
    message = _record(records, "msg_volley_june_3")
    message["content"] = [{"type": "text", "text": "first"}, {"type": "text", "text": "second"}]
    before = _digest(records)
    message["content"].reverse()
    assert before != _digest(records)
