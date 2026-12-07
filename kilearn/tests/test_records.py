"""T0: user-provided records (spec F10). The example upload is valid; each rule has a negative
control that breaks exactly that rule and must be refused with that rule's code."""

import copy
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from kilearn import records as kr

pytestmark = pytest.mark.t0

EXAMPLE = Path(kr.__file__).parent / "schemas" / "examples" / "bundle.jsonl"
NOW = datetime(2023, 9, 1, tzinfo=timezone.utc)
AT = {"at": "2023-08-01T00:00:00-07:00", "precision": "second", "clock": "ingest", "tz_known": True}


def bundle() -> list[dict]:
    return [json.loads(line) for line in EXAMPLE.read_text(encoding="utf-8").splitlines()]


def by_id(rs, rid):
    return next(r for r in rs if r["id"] == rid)


def rules(rs) -> set[str]:
    return {p.rule for p in kr.validate(rs).problems}


def _broken(edit):
    rs = bundle()
    edit(rs)
    return rules(rs)


def tombstone(**kw) -> dict:
    return {"schema": "kiln.tombstone/1", "id": "ts_1", "person": "p_ada", "reason": "user_request", "at": AT, **kw}


def ids(rs) -> set[str]:
    return {r["id"] for r in rs}


J0, J2, J3, N0, N1 = ("msg_volley_june_0", "msg_volley_june_2", "msg_volley_june_3", "msg_volley_net_ninjas_0",
                      "msg_volley_net_ninjas_1")


def test_the_example_upload_is_valid_and_holds_both_splits():
    report = kr.validate(bundle())
    assert report.ok, report.problems
    assert {s["split"] for s in bundle() if s["schema"] == "kiln.session/1"} == {"train", "eval"}


def test_the_schema_file_is_itself_valid_json_schema():
    from jsonschema import Draft202012Validator

    Draft202012Validator.check_schema(kr.SCHEMA)


CASES = {
    "schema.unknown_type": lambda rs: rs.append({"schema": "kiln.photo/1", "id": "x"}),
    "schema.invalid": lambda rs: by_id(rs, J0).update(mood="happy"),  # an unknown field is refused
    "id.duplicate": lambda rs: rs.append(copy.deepcopy(by_id(rs, J0))),
    "ref.missing": lambda rs: by_id(rs, J0).update(session="se_nowhere"),
    "seq.duplicate": lambda rs: by_id(rs, "msg_volley_june_1").update(seq=0),
    "lineage.raw_mismatch": lambda rs: by_id(rs, J0)["raw"].update(sha256="0" * 64),
    "labels.third_party_unflagged": lambda rs: by_id(rs, J2).pop("labels"),
    "split.mismatch": lambda rs: by_id(rs, "se_volley_june").update(split="eval"),
    "feedback.not_an_output": lambda rs: by_id(rs, "fb_ada_1").update(target=N0),
    "feedback.not_a_fact": lambda rs: by_id(rs, "fb_ada_2").update(target=N1),
    "feedback.before_mismatch": lambda rs: by_id(rs, "fb_ada_1")["edit"].update(before="words the assistant never wrote"),
    "governance.stance_evidence": lambda rs: by_id(rs, "as_ada_record_2").update(evidence=[N1]),
    "time.valid_order": lambda rs: by_id(rs, "as_ada_record_1")["valid_to"].update(at="2023-01-01T00:00:00-07:00"),
    "supersession.subject": lambda rs: by_id(rs, "as_ada_record_1").update(subject="volleyball_team.name"),
    "supersession.two_current": lambda rs: by_id(rs, "as_ada_record_2").pop("supersedes"),
    # a late import: the "new" value rests on a message older than the one it supersedes
    "supersession.order": lambda rs: by_id(rs, N0)["time"].update(at="2023-06-01T08:00:00-07:00"),
    "supersession.weaker_stance": lambda rs: by_id(rs, "as_ada_record_2").update(stance="inferred"),
    "tombstone.forbidden_subject": lambda rs: rs.append(tombstone(forbid_subjects=["pets.hamster"])),
    "tombstone.target_type": lambda rs: rs.extend([tombstone(targets=["as_ada_hamster"]),
                                                    {**tombstone(targets=["ts_1"]), "id": "ts_2"}]),
    # consent stamped without its zone: compared "as if UTC", a revocation could be ignored for up to 14 hours
    "consent.zone": lambda rs: by_id(rs, "cg_ada_1")["granted"].update(at="2023-06-01T09:00", tz_known=False),
}


@pytest.mark.parametrize("rule", sorted(CASES))
def test_each_rule_refuses_its_negative_control(rule):
    assert rule in _broken(CASES[rule])


def test_ids_are_typed_by_their_prefix_so_a_wrong_kind_of_reference_is_refused():
    assert "schema.invalid" in _broken(lambda rs: by_id(rs, J0).update(session="cg_ada_1"))


def test_another_persons_records_cannot_be_referenced():
    def cross(rs):
        rs += [{**copy.deepcopy(by_id(rs, "p_ada")), "id": "p_bob"},
               {**copy.deepcopy(by_id(rs, "cg_ada_1")), "id": "cg_bob_1", "person": "p_bob"}]
        by_id(rs, J0)["consent"] = "cg_bob_1"  # Ada's message under Bob's consent
    assert "ref.other_person" in _broken(cross)


def test_a_time_needs_its_zone_or_an_honest_unknown():
    assert "schema.invalid" in _broken(lambda rs: by_id(rs, J0)["time"].update(at="2023-06-16T19:02:00"))
    assert "schema.invalid" not in _broken(lambda rs: by_id(rs, J0)["time"].update(at="2023-06-16T19:02:00",
                                                                                  tz_known=False))


def test_an_assistant_turn_names_its_model_even_if_unknown():
    assert "schema.invalid" in _broken(lambda rs: by_id(rs, N1)["author"].pop("model"))
    assert "schema.invalid" not in _broken(lambda rs: by_id(rs, N1)["author"].update(model={"id": "unknown"}))


def test_supersession_cycles_are_refused():
    assert "supersession.cycle" in _broken(lambda rs: by_id(rs, "as_ada_record_1").update(supersedes="as_ada_record_2"))


def test_a_many_valued_fact_may_have_several_current_values():
    """Books read, two dentists: several current values are right when the relation is many-valued."""
    def two(rs):
        for a in ("as_ada_record_1", "as_ada_record_2"):
            by_id(rs, a).update(cardinality="many", subject="books.read")
        by_id(rs, "as_ada_record_2").pop("supersedes")
    assert "supersession.two_current" not in _broken(two)


def test_status_is_derived_never_stored():
    rs = bundle()
    rs.append({"schema": "kiln.feedback/1", "id": "fb_x", "person": "p_ada", "kind": "retract",
               "target": "as_ada_hamster", "time": AT, "consent": "cg_ada_1"})
    s = kr.status({r["id"]: (kr.TYPES[r["schema"]], r) for r in rs})
    assert (s["as_ada_record_1"], s["as_ada_record_2"], s["as_ada_hamster"]) == ("superseded", "current", "retracted")
    assert "as_ada_hamster" not in ids(kr.usable_for(rs, "retrieval", NOW)[0])


# Deletion cascades: a tombstone removes its targets and everything that depends on them.


@pytest.mark.parametrize("target,also_gone", [
    ("se_volley_net_ninjas", {N0, N1, "fb_ada_1", "as_ada_record_2", "fb_ada_2"}),
    ("cg_ada_1", {J0, N0, "fb_ada_1", "as_ada_record_1", "src_chat_export_1"}),
    ("p_ada", {J0, "se_volley_june", "src_chat_export_1", "as_ada_hamster"}),
])
def test_deleting_a_parent_deletes_everything_below_it(target, also_gone):
    rs = bundle() + [tombstone(targets=[target])]
    report = kr.validate(rs)
    assert report.ok and also_gone <= set(report.deleted)
    usable, _ = kr.usable_for(rs, "retrieval", NOW)
    assert not also_gone & ids(usable)


def test_deleting_a_message_names_the_derived_records_to_rebuild():
    report = kr.validate(bundle() + [tombstone(targets=[N0])])
    assert "as_ada_record_2" in report.must_rebuild and "fb_ada_2" in report.must_rebuild  # the 5-2 fact, its confirm


# Purposes.


def test_facts_about_the_person_never_train():
    for purpose in kr.TRAINING:
        usable, refused = kr.usable_for(bundle(), purpose, NOW)
        assert not any(r["schema"] == "kiln.assertion/1" for r in usable)
    assert any(r["schema"] == "kiln.assertion/1" for r in kr.usable_for(bundle(), "retrieval", NOW)[0])


def test_raw_personal_data_never_enters_population_training():
    rs = bundle()
    by_id(rs, "cg_ada_1")["purposes"].append("population_training")  # even with consent
    usable, refused = kr.usable_for(rs, "population_training", NOW)
    assert not usable and all("shared artifact" in p.detail or "never trains" in p.detail for p in refused)


def test_a_purpose_the_consent_does_not_name_is_refused():
    rs = bundle()
    by_id(rs, "cg_ada_1")["purposes"] = ["retrieval"]
    usable, refused = kr.usable_for(rs, "personal_training", NOW)
    assert not usable and any("does not name" in p.detail for p in refused)


def test_a_revoked_consent_stops_every_use():
    rs = bundle()
    by_id(rs, "cg_ada_1")["revoked"] = AT
    assert not [r for r in kr.usable_for(rs, "retrieval", NOW)[0] if r["schema"] == "kiln.message/1"]
    assert kr.usable_for(rs, "retrieval", datetime(2023, 7, 1, tzinfo=timezone.utc))[0]  # before revocation: usable


def test_training_never_sees_a_held_out_session_or_another_persons_words():
    rs = bundle()
    train = ids(kr.usable_for(rs, "personal_training", NOW)[0])
    held_out = {r["id"] for r in rs if r["schema"] == "kiln.message/1" and r["session"] == "se_volley_net_ninjas"}
    assert train, "the example must leave something trainable, or this test passes vacuously"
    assert held_out and not held_out & train
    assert J2 not in train  # Sam's words
    assert held_out <= ids(kr.usable_for(rs, "retrieval", NOW)[0])  # held out from training, not from reading


def test_another_persons_words_train_as_context_only_when_the_consent_says_so():
    """A reply pair — what the other person wrote, then what the person wrote back — is the training unit of a
    per-person adapter. Under v1 the other person's turn was refused outright and the reply trained with no
    lead-in. Now the consent may admit it as context; it still never carries loss."""
    rs = bundle()
    assert J2 not in ids(kr.usable_for(rs, "personal_training", NOW)[0])  # the default: never
    by_id(rs, "cg_ada_1")["context_from_others"] = True
    assert kr.validate(rs).ok
    assert J2 in ids(kr.usable_for(rs, "personal_training", NOW)[0])
    v = {"connector": "chat-export 0.1.0", "codec": "sha…", "seed": 0}
    with_others = kr.selection_digest(kr.usable_for(rs, "personal_training", NOW)[0], rs, "personal_training", NOW, v)
    without = kr.selection_digest(kr.usable_for(bundle(), "personal_training", NOW)[0], bundle(), "personal_training", NOW, v)
    assert with_others != without  # the grant and the words are both in what the run was allowed to use
    by_id(rs, J2)["author"] = {"kind": "assistant", "model": {"id": "example-assistant-v1"}}  # a turn that could carry loss
    usable, refused = kr.usable_for(rs, "personal_training", NOW)
    assert J2 not in ids(usable)
    assert "context only, never a target" in next(p.detail for p in refused if p.record == J2)
    assert J2 in ids(kr.usable_for(bundle(), "retrieval", NOW)[0])  # reading never needed the grant


def test_credentials_are_never_used():
    rs = bundle()
    by_id(rs, J3)["labels"] = {"sensitivity": ["credentials"]}
    assert J3 not in ids(kr.usable_for(rs, "retrieval", NOW)[0])


def test_the_split_follows_content_not_position():
    """A connector revision that renumbers sessions cannot move one between splits."""
    s = by_id(bundle(), "se_volley_june")
    key = kr.split_key("p_ada", s["started"], "Our volleyball team is 3-2 so far!")
    assert kr.split_of(key) == s["split"]
    renumbered = [{**r, "id": "se_1"} if r["id"] == "se_volley_june" else
                  ({**r, "session": "se_1"} if r.get("session") == "se_volley_june" else r) for r in bundle()]
    assert kr.validate(renumbered).ok


def test_the_split_share_is_what_it_says():
    share = sum(kr.split_of(kr.split_key("p_x", {"at": f"t{i}"}, "")) == "eval" for i in range(10_000)) / 10_000
    assert abs(share - kr.EVAL_PERCENT / 100) < 0.01


def test_the_selection_digest_changes_with_what_a_run_was_allowed_to_use():
    rs = bundle()
    usable = kr.usable_for(rs, "personal_training", NOW)[0]
    v = {"connector": "chat-export 0.1.0", "codec": "sha…", "seed": 0}
    d = kr.selection_digest(usable, rs, "personal_training", NOW, v)
    assert d == kr.selection_digest(list(reversed(usable)), rs, "personal_training", NOW, v)  # order-free
    deleted = rs + [tombstone(targets=[J3])]
    assert d != kr.selection_digest(kr.usable_for(deleted, "personal_training", NOW)[0], deleted,
                                    "personal_training", NOW, v)
    assert d != kr.selection_digest(usable, rs, "personal_training", NOW, {**v, "seed": 1})


@pytest.mark.parametrize("edit", [
    lambda rs: by_id(rs, J0)["raw"].update(sha256=by_id(rs, J0)["raw"]["sha256"] + "\n"),  # a digest
    lambda rs: by_id(rs, "p_ada").update(locale="en-US\n"),  # a language tag
    lambda rs: by_id(rs, J0)["time"].update(at=by_id(rs, J0)["time"]["at"] + "\n"),  # a time
], ids=["digest", "locale", "time"])
def test_a_value_with_a_trailing_newline_does_not_match_its_pattern(edit):
    # JSON Schema's `$` ends the string; Python's also matches before a final newline. The control: unchanged, valid.
    assert rules(bundle()) == set()
    assert "schema.invalid" in _broken(edit)


WORDS = "only Ada would write this sentence"  # a person's words, put where the schema refuses them


@pytest.mark.parametrize("edit", [
    lambda rs: by_id(rs, J2)["content"][0].update(text=WORDS, lang=5),  # a content part fails oneOf, whole
    lambda rs: by_id(rs, J2)["content"][0].update(text=[WORDS]),  # the text itself has the wrong type
    lambda rs: by_id(rs, J2).update(content=[{"type": "text", "text": WORDS, "extra": 1}]),  # an unknown key
    lambda rs: by_id(rs, J2)["author"].update(kind=WORDS),  # a closed list given free text
    lambda rs: by_id(rs, "fb_ada_1")["edit"].update(before={"text": WORDS}),  # an edit's text as an object
    lambda rs: by_id(rs, "se_volley_june").update(title=["League night", WORDS]),  # a title as a list
], ids=["content-part", "text-type", "extra-key", "author-kind", "edit-before", "title"])
def test_a_schema_refusal_never_repeats_a_persons_words(edit, capsys):
    rs = bundle()
    edit(rs)
    problems = kr.validate(rs).problems
    refused = [p for p in problems if p.rule == "schema.invalid"]
    assert refused and not any(WORDS in p.detail for p in problems), [p.detail for p in problems]
    assert all(p.detail.split(":", 1)[0] for p in refused)  # each still says where


def test_a_schema_refusal_still_names_a_short_value_from_a_closed_list_and_a_number():
    rs = bundle()
    by_id(rs, "cg_ada_1")["purposes"] = ["retrieval", "learn"]  # a purpose: a short value of a closed vocabulary
    by_id(rs, J2)["seq"] = -3
    details = " ".join(p.detail for p in kr.validate(rs).problems)
    assert "'learn' is not one of" in details and "-3" in details


def test_the_cli_exits_non_zero_on_a_bad_upload(tmp_path, capsys):
    assert kr.main(["validate", str(EXAMPLE)]) == 0
    bad = tmp_path / "bad.jsonl"
    bad.write_text(EXAMPLE.read_text(encoding="utf-8") + "not json\n", encoding="utf-8")
    assert kr.main(["validate", str(bad)]) == 1
    assert "json.invalid" in capsys.readouterr().out


def test_text_with_unicode_line_separators_round_trips_through_a_file(tmp_path):
    """U+2028, U+2029 and \\x85 are legal inside JSON strings; a JSONL reader must not split on them."""
    rs = bundle()
    by_id(rs, J3)["content"][0]["text"] = "No hamster\u2028here,\u2029just\x85Luna."
    path = tmp_path / "upload.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rs), encoding="utf-8")
    back, problems = kr.read_jsonl(path)
    assert not problems and back == rs


# Found by the 2026-09-28 fact-check: each of these passed silently before its fix.


def test_feedback_on_a_fact_never_trains_and_follows_its_facts_evidence():
    """A confirm is about a fact: it trains no more than the fact does, and it inherits the fact's refusals."""
    rs = bundle()
    for purpose in kr.TRAINING:
        assert "fb_ada_2" not in ids(kr.usable_for(rs, purpose, NOW)[0])
    assert "fb_ada_2" in ids(kr.usable_for(rs, "retrieval", NOW)[0])
    deleted = rs + [tombstone(targets=[N0])]  # the fact's evidence is deleted, so its confirm goes with it
    assert "fb_ada_2" not in ids(kr.usable_for(deleted, "retrieval", NOW)[0])


def test_a_correction_targets_an_assistant_message_or_a_fact_only():
    def on_the_users_own_words(rs):
        rs.append({"schema": "kiln.feedback/1", "id": "fb_c", "person": "p_ada", "kind": "correction", "target": J0,
                   "time": AT, "consent": "cg_ada_1", "correction": {"text": "actually 4-2"}})
    assert "feedback.not_an_output" in _broken(on_the_users_own_words)

    def on_a_fact(rs):
        rs.append({"schema": "kiln.feedback/1", "id": "fb_c", "person": "p_ada", "kind": "correction",
                   "target": "as_ada_hamster", "time": AT, "consent": "cg_ada_1", "correction": {"text": "I have one"}})
    assert "feedback.not_an_output" not in _broken(on_a_fact)


def test_deleting_a_fact_and_forbidding_it_again_in_one_tombstone_is_valid():
    rs = bundle() + [tombstone(targets=["as_ada_hamster"], forbid_subjects=["pets.hamster"])]
    assert kr.validate(rs).ok


def test_a_tombstone_may_outlive_the_records_it_deleted():
    """Once the targets are purged, the tombstone stays — it is the record that they existed and were deleted."""
    rs = [r for r in bundle() if r["id"] != "as_ada_hamster"] + [tombstone(targets=["as_ada_hamster"])]
    assert kr.validate(rs).ok


def test_the_context_a_turn_was_written_under_must_resolve_and_stay_within_the_person():
    assert "ref.missing" in _broken(lambda rs: by_id(rs, N1).update(context=["msg_nowhere"]))
    assert kr.validate([*bundle()[:0], *[{**r, "context": [J0]} if r["id"] == N1 else r for r in bundle()]]).ok


def test_a_hypothetical_is_never_retrieved_as_a_fact():
    rs = bundle()
    by_id(rs, "as_ada_hamster")["epistemic"] = "hypothetical"
    assert "as_ada_hamster" not in ids(kr.usable_for(rs, "retrieval", NOW)[0])


def test_a_consent_is_not_used_before_it_is_granted():
    rs = bundle()
    by_id(rs, "cg_ada_1")["granted"] = {"at": "2030-01-01T00:00:00Z", "precision": "second", "clock": "ingest",
                                        "tz_known": True}
    assert not [r for r in kr.usable_for(rs, "retrieval", NOW)[0] if r["schema"] == "kiln.message/1"]


def test_a_superseded_fact_stays_retrievable_so_the_reader_sees_the_change():
    """Deliberate: the history of a fact is what answers "what did I say before?" — status is derived and exposed."""
    assert "as_ada_record_1" in ids(kr.usable_for(bundle(), "retrieval", NOW)[0])


def test_usable_for_validates_first_so_a_fact_with_missing_evidence_is_never_usable():
    """Eligibility follows references: with its evidence message absent, the hamster assertion was usable for
    retrieval with no consent checked at all — even after the person's only consent was revoked."""
    rs = [r for r in bundle() if r["id"] != J3]
    assert "as_ada_hamster" in {a["evidence"][0] and a["id"] for a in rs if a["schema"] == "kiln.assertion/1"}
    with pytest.raises(kr.InvalidRecords, match="ref.missing"):
        kr.usable_for(rs, "retrieval", NOW)


def test_negative_control_a_valid_upload_is_still_usable():
    assert kr.usable_for(bundle(), "retrieval", NOW)[0]


def test_an_unreadable_upload_is_a_refusal_not_an_empty_one(tmp_path):
    rows, problems = kr.read_jsonl(tmp_path / "missing.jsonl")
    assert rows == [] and [p.rule for p in problems] == ["io.read"]
