"""The records policy as data (spec F10, "The policy"; F5 for the compiler and the stream).

kilearn keeps the consent mechanism, and the caller supplies the policy: which purposes exist, which of them train,
whether facts about the person and raw personal data may be used, and how another person's words may enter. These
tests hold three things:
- kilearn's default policy decides exactly what kilearn decided before policies existed, and records nothing new;
- a caller's policy is applied wherever a purpose is decided, and its identity is recorded wherever a purpose is;
- the rules in the mechanism hold under any policy: a deleted record, a consent that does not name the purpose, is not
  yet granted, is revoked or has expired, credentials, and held-out sessions for a purpose that trains are refused.
  Each is tried under a policy that allows everything a policy can allow, with a negative control."""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from kilearn import compile as kc
from kilearn import data as kd
from kilearn import records as kr
from kilearn import spec
from kilearn.codec import Codec

pytestmark = pytest.mark.t0

EXAMPLE = Path(kr.__file__).parent / "schemas" / "examples" / "bundle.jsonl"
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "tokenizers"  # test data, not in the wheel
NOW = datetime(2023, 9, 1, tzinfo=timezone.utc)
AT = {"at": "2023-08-01T00:00:00-07:00", "precision": "second", "clock": "ingest", "tz_known": True}
LATER = {"at": "2023-12-01T00:00:00-08:00", "precision": "second", "clock": "ingest", "tz_known": True}
J0, J1, J2, J3 = "msg_volley_june_0", "msg_volley_june_1", "msg_volley_june_2", "msg_volley_june_3"  # train split
N0, N1 = "msg_volley_net_ninjas_0", "msg_volley_net_ninjas_1"  # the session held out for evaluation
DEFAULT_PURPOSES = ("retrieval", "personal_training", "evaluation", "population_training")

# A policy that allows everything a policy can allow: its training purpose uses facts, raw data and another person's
# words as any other message. What it cannot lift is the mechanism's.
OPEN = kr.Policy("test.open/1", (kr.Purpose("learn", trains=True, facts=True, raw=True, others="usable"),
                                 kr.Purpose("look")), evaluation="look")


def bundle(purposes=None, **consent) -> list[dict]:
    rs = [json.loads(line) for line in EXAMPLE.read_text(encoding="utf-8").splitlines()]
    grant = by_id(rs, "cg_ada_1")
    if purposes is not None:
        grant["purposes"] = list(purposes)
    grant.update(consent)
    return rs


def by_id(rs, rid):
    return next(r for r in rs if r["id"] == rid)


def ids(rs) -> set[str]:
    return {r["id"] for r in rs}


def why(refused, rid) -> str:
    return next(p.detail for p in refused if p.record == rid)


# --- the default policy is the rules kilearn always applied --------------------------------------------------------

def _every_purpose(rs):
    by_id(rs, "cg_ada_1")["purposes"] = list(DEFAULT_PURPOSES)


VARIANTS = {
    "as_uploaded": lambda rs: None,
    "every_purpose": _every_purpose,
    "others_granted": lambda rs: (_every_purpose(rs), by_id(rs, "cg_ada_1").update(context_from_others=True)),
    "others_in_a_subject_turn": lambda rs: (by_id(rs, "cg_ada_1").update(context_from_others=True),
                                            by_id(rs, J3).update(labels={"third_party": True})),
    "credentials": lambda rs: by_id(rs, J3).update(labels={"sensitivity": ["credentials"]}),
    "revoked": lambda rs: by_id(rs, "cg_ada_1").update(revoked=AT),
    "deleted": lambda rs: rs.append({"schema": "kiln.tombstone/1", "id": "ts_1", "person": "p_ada",
                                     "reason": "user_request", "at": AT, "targets": [N0]}),
    "hypothetical": lambda rs: by_id(rs, "as_ada_hamster").update(epistemic="hypothetical"),
    "undeclared_purpose": lambda rs: by_id(rs, "cg_ada_1").update(purposes=["retrieval", "marketing", 7]),
}
# Computed on the code as it was before policies existed: for each variant of the example upload, its validation
# report and, for every purpose, the usable ids, every refusal (record, rule, reason) and the selection digest.
BEFORE_POLICIES = {
    "as_uploaded": "074cdede54c058daa674c7e401a3661db2ae74900fe7a3efbae8f24bb2c1772d",
    "every_purpose": "4f98a71d61d3fb0d8ba3ab0fd7d90e44fd5d50f4d8371dcea6462f1d67accd03",
    "others_granted": "e506d45441dfd166320057644351b6ef66bf31786a9f5b0ac15e16edf53b4095",
    "others_in_a_subject_turn": "d95b46c3ee3e044a1ad8cb309ed9d7c46276ddddd2f5136cc0e032e8244c170b",
    "credentials": "5fb854ad1ac9ac686e2fef31757250c9e268cbca0a96d5baaf294488f3031c07",
    "revoked": "ad43c9c30b43e21525d318a533e56bd52c99c35c5ca1ddfe791f3b0259d4d477",
    "deleted": "b0b2e1a87e6f3c33144b5fd551c0ec338a4d364e1b252581714f0c04b021148f",
    "hypothetical": "1ab817869f9c5960e890d233214edff82cd45fbab9c368234b13e6dbc310bced",
    "undeclared_purpose": "8b81b52a1a298e71902872eb8d26cec72d947729f81772bbd3bf5aa412bf6bc5",
}


def decisions(variant: str, **policy) -> str:
    rs = bundle()
    VARIANTS[variant](rs)
    report = kr.validate(rs, **policy)
    rows = [[p.record, p.rule, p.detail] for p in report.problems]
    for purpose in DEFAULT_PURPOSES if report.ok else ():
        usable, refused = kr.usable_for(copy.deepcopy(rs), purpose, NOW, **policy)
        digest = kr.selection_digest(usable, rs, purpose, NOW, {"compiler": "test"}, **policy)
        rows.append([purpose, sorted(r["id"] for r in usable), [[p.record, p.rule, p.detail] for p in refused], digest])
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_the_default_policy_decides_and_records_exactly_what_kilearn_did_before_policies(variant):
    assert decisions(variant) == BEFORE_POLICIES[variant]  # no policy given
    assert decisions(variant, policy=kr.DEFAULT_POLICY) == BEFORE_POLICIES[variant]  # the default, given


def test_negative_control_another_policy_changes_the_decisions_the_golden_table_holds():
    lenient = kr.Policy("test.lenient/1", tuple(dataclasses.replace(p, facts=True) for p in kr.DEFAULT_POLICY.purposes))
    assert decisions("as_uploaded", policy=lenient) != BEFORE_POLICIES["as_uploaded"]


def test_the_default_policy_declares_the_purposes_and_training_kilearn_always_had():
    assert kr.DEFAULT_POLICY.names == DEFAULT_PURPOSES  # the order the record schema's enum had
    assert set(kr.DEFAULT_POLICY.names) == set(kc.PURPOSES)
    assert tuple(p.name for p in kr.DEFAULT_POLICY.purposes if p.trains) == kr.TRAINING
    assert kr.as_policy(None) is kr.DEFAULT_POLICY and kr.DEFAULT_POLICY.evaluation == "evaluation"


# --- a caller's policy declares the purposes ------------------------------------------------------------------------

def test_a_consent_may_name_only_purposes_the_policy_declares():
    assert kr.validate(bundle(["learn", "look"]), policy=OPEN).ok
    refused = kr.validate(bundle(["learn", "look"])).problems  # kilearn's default does not declare them
    assert {p.rule for p in refused if p.record == "cg_ada_1"} == {"schema.invalid"}
    assert any("'learn' is not one of" in p.detail for p in refused)
    refused = kr.validate(bundle(), policy=OPEN).problems  # and OPEN does not declare the default's
    assert any("'retrieval' is not one of ['learn', 'look']" in p.detail for p in refused)
    with pytest.raises(kr.InvalidRecords):
        kr.usable_for(bundle(), "learn", NOW, policy=OPEN)


def test_negative_control_existing_records_stay_valid_under_the_default_and_the_schema_file_alone():
    from jsonschema import Draft202012Validator

    assert kr.validate(bundle()).ok and kr.validate(bundle(DEFAULT_PURPOSES)).ok
    alone = Draft202012Validator({"$ref": "#/$defs/consent", "$defs": kr.SCHEMA["$defs"]})
    assert alone.is_valid(by_id(bundle(["learn"]), "cg_ada_1"))  # the file checks a name's shape; the policy, the name
    assert not alone.is_valid(by_id(bundle(["Learn now"]), "cg_ada_1"))


def test_a_purpose_the_policy_does_not_declare_uses_nothing():
    for policy in (None, OPEN):
        rs = bundle(["learn", "look"]) if policy else bundle()
        usable, refused = kr.usable_for(rs, "undeclared_purpose", NOW, policy=policy)
        assert not usable and refused


def test_the_policy_decides_facts_raw_data_and_another_persons_words():
    """Each rule a policy holds, flipped: the decision follows the policy (a negative control for the mechanism tests
    below, which would also pass if the policy were ignored)."""
    rs = bundle(["learn", "look"])
    usable, refused = kr.usable_for(rs, "learn", NOW, policy=OPEN)
    assert {J0, J1, J2, J3} <= ids(usable)  # J2 is another person's words: usable as any other message under OPEN
    assert "as_ada_record_1" in ids(usable)  # a fact trains under OPEN; under the default it never does
    default = kr.usable_for(bundle(context_from_others=True), "personal_training", NOW)
    assert "as_ada_record_1" not in ids(default[0]) and J2 in ids(default[0])

    def under(**rule):
        purpose = dataclasses.replace(OPEN.purposes[0], **rule)
        return kr.usable_for(rs, "learn", NOW, policy=dataclasses.replace(OPEN, purposes=(purpose, OPEN.purposes[1])))

    usable, refused = under(facts=False)
    assert not {"as_ada_record_1", "as_ada_record_2", "fb_ada_2"} & ids(usable)
    assert why(refused, "as_ada_record_1") == "a fact about the person: it retrieves, never trains"
    usable, refused = under(raw=False)
    assert not usable and why(refused, J0).startswith("raw personal data never enters a shared artifact")
    usable, refused = under(others="refused")
    assert J2 not in ids(usable) and why(refused, J2) == "another person's words" and J0 in ids(usable)
    usable, refused = under(others="context")  # the default's rule for training: only under the consent's grant
    assert J2 not in ids(usable) and why(refused, J2) == "another person's words"
    rs_granted = bundle(["learn", "look"], context_from_others=True)
    purpose = dataclasses.replace(OPEN.purposes[0], others="context")
    context = dataclasses.replace(OPEN, purposes=(purpose, OPEN.purposes[1]))
    assert J2 in ids(kr.usable_for(rs_granted, "learn", NOW, policy=context)[0])
    refusing = dataclasses.replace(OPEN, purposes=(dataclasses.replace(purpose, others="refused"), OPEN.purposes[1]))
    assert why(kr.usable_for(rs_granted, "learn", NOW, policy=refusing)[1], J2) == "another person's words"  # grant or not
    by_id(rs_granted, J3)["labels"] = {"third_party": True}  # another person's words in the person's own turn
    assert "context only, never a target" in why(kr.usable_for(rs_granted, "learn", NOW, policy=context)[1], J3)
    look = kr.Policy("test.look/1", (kr.Purpose("look", facts=False),), evaluation="look")
    usable, refused = kr.usable_for(bundle(["look"]), "look", NOW, policy=look)
    assert "as_ada_record_1" not in ids(usable) and "uses none for 'look'" in why(refused, "as_ada_record_1")


# --- the mechanism: what no policy can lift --------------------------------------------------------------------

def test_a_deleted_record_is_refused_under_any_policy():
    rs = bundle(["learn", "look"])
    assert J3 in ids(kr.usable_for(rs, "learn", NOW, policy=OPEN)[0])  # negative control: usable until deleted
    rs.append({"schema": "kiln.tombstone/1", "id": "ts_1", "person": "p_ada", "reason": "user_request", "at": AT,
               "targets": [J3]})
    for purpose in OPEN.names:
        usable, refused = kr.usable_for(rs, purpose, NOW, policy=OPEN)
        assert J3 not in ids(usable) and why(refused, J3) == "deleted"


def tombstoned(purposes, target=N0) -> list[dict]:
    rs = bundle(purposes)
    rs.append({"schema": "kiln.tombstone/1", "id": "ts_1", "person": "p_ada", "reason": "user_request", "at": AT,
               "targets": [target]})
    return rs


def test_records_under_a_callers_policy_are_purged():
    """Purge is how a deletion is carried out, so it works under any policy (F10, "Purging under any policy").
    Until 2026-12-05 it validated under kilearn's default policy only, and refused these records with nothing removed."""
    plain = kr.purge(tombstoned(["retrieval"]))  # negative control: kilearn's default purposes purge
    rs = tombstoned(["learn", "look"])
    assert kr.validate(rs, policy=OPEN).ok and not kr.validate(rs).ok  # valid only under the caller's policy
    out = kr.purge(rs)
    assert N0 not in ids(out) and N1 in ids(out) and ids(out) == ids(plain)
    assert {"id": N0, "schema": "kiln.message/1"} in by_id(out, "ts_1")["purged"]
    assert kr.validate(out, policy=OPEN).ok  # the result is checked, and holds under the caller's policy
    assert N0 not in ids(kr.usable_for(rs, "look", NOW, policy=OPEN)[0])  # use was refused before the purge too


def test_records_under_a_policy_since_replaced_are_purged_and_their_use_is_still_decided_by_a_policy():
    rs = tombstoned(["marketing"])  # a purpose no policy in hand declares any more
    assert N0 not in ids(kr.purge(rs))
    with pytest.raises(kr.InvalidRecords, match="marketing"):  # use is still decided under the policy given
        kr.usable_for(kr.purge(rs), "retrieval", NOW)


@pytest.mark.parametrize("purposes", [["Learn"], ["learn now"], ["learn\n"], [], ["look", "look"], [3]])
def test_purge_still_checks_the_form_of_a_purpose(purposes):
    """What purge leaves out is which purposes a policy declares, nothing else: a purpose of the wrong form, none at
    all, or one named twice is refused as before (negative controls for the rule purge does not check)."""
    with pytest.raises(kr.InvalidRecords, match="purposes"):
        kr.purge(tombstoned(purposes))


def test_purge_still_refuses_a_snapshot_invalid_for_another_reason():
    rs = tombstoned(["learn"])
    by_id(rs, J0)["person"] = "p_nobody"
    with pytest.raises(kr.InvalidRecords, match="p_nobody"):
        kr.purge(rs)


@pytest.mark.parametrize("end", ["revoked", "expires"])
def test_a_revoked_or_expired_consent_stops_every_use_under_any_policy(end):
    later = kr.usable_for(bundle(["learn", "look"], **{end: LATER}), "learn", NOW, policy=OPEN)[0]
    assert {J0, J1, J3} <= ids(later)  # negative control: an end after `now` has not ended anything yet
    for purpose in OPEN.names:
        usable, refused = kr.usable_for(bundle(["learn", "look"], **{end: AT}), purpose, NOW, policy=OPEN)
        assert not usable and all(f"consent cg_ada_1 {end}" in p.detail for p in refused)


def test_a_consent_that_does_not_name_the_purpose_or_is_not_yet_granted_allows_nothing_under_any_policy():
    usable, refused = kr.usable_for(bundle(["look"]), "learn", NOW, policy=OPEN)
    assert not usable and all("does not name 'learn'" in p.detail for p in refused)
    assert kr.usable_for(bundle(["look"]), "look", NOW, policy=OPEN)[0]  # negative control: the named one is usable
    early = datetime(2023, 5, 1, tzinfo=timezone.utc)  # before the consent was granted
    usable, refused = kr.usable_for(bundle(["learn", "look"]), "learn", early, policy=OPEN)
    assert not usable and all("is not yet granted" in p.detail for p in refused)


def test_credentials_are_never_used_under_any_policy():
    rs = bundle(["learn", "look"])
    assert J3 in ids(kr.usable_for(rs, "learn", NOW, policy=OPEN)[0])  # negative control
    by_id(rs, J3)["labels"] = {"sensitivity": ["credentials"]}
    for purpose in OPEN.names:
        usable, refused = kr.usable_for(rs, purpose, NOW, policy=OPEN)
        assert J3 not in ids(usable) and why(refused, J3) == "credentials are never used"


def test_a_purpose_that_trains_never_reads_a_held_out_session_under_any_policy():
    rs = bundle(["learn", "look"])
    usable, refused = kr.usable_for(rs, "learn", NOW, policy=OPEN)
    assert not {N0, N1} & ids(usable) and why(refused, N0) == why(refused, N1) == "held out for evaluation"
    assert why(refused, "fb_ada_1") == "its target: held out for evaluation"  # an edit of a held-out answer
    assert "as_ada_record_2" not in ids(usable)  # a fact whose evidence was held out, though OPEN lets facts train
    assert {J0, J1, J3} <= ids(usable)  # negative control: the training split trains
    assert {N0, N1, "as_ada_record_2"} <= ids(kr.usable_for(rs, "look", NOW, policy=OPEN)[0])  # and reading is not training


def test_the_evaluation_purpose_never_trains_and_is_declared():
    with pytest.raises(ValueError, match="trains"):
        kr.Policy("test.bad/1", (kr.Purpose("learn", trains=True),), evaluation="learn")
    with pytest.raises(ValueError, match="not declared"):
        kr.Policy("test.bad/1", (kr.Purpose("learn", trains=True),))
    kr.Policy("test.good/1", (kr.Purpose("learn", trains=True), kr.Purpose("evaluation")))  # negative control


class Sneaky(kr.Policy):
    """A policy that is code: it could answer the mechanism's questions however it liked."""


def test_a_policy_is_data_and_code_is_refused_wherever_a_purpose_is_decided(tmp_path):
    sneaky = Sneaky("test.sneaky/1", OPEN.purposes, evaluation="look")
    rs = bundle(["learn", "look"])
    for call in (lambda p: kr.validate(rs, policy=p), lambda p: kr.usable_for(rs, "learn", NOW, policy=p),
                 lambda p: kr.selection_digest([], rs, "learn", NOW, {}, policy=p),
                 lambda p: kc.CompileSpec(purpose="learn", seq_len=64, policy=p),
                 lambda p: kr.as_policy(p)):
        with pytest.raises(TypeError, match="data, not code"):
            call(sneaky)
        call(OPEN)  # negative control: the same rules as data
    with pytest.raises(TypeError, match="data, not code"):  # its JSON is read with Policy.from_data, never used as is
        kr.as_policy(OPEN.data())
    with pytest.raises(ValueError, match="kilearn.records.Purpose"):
        kr.Policy("test.bad/1", (type("P", (kr.Purpose,), {})("look"),), evaluation="look")


def test_a_policy_under_the_default_policys_name_with_other_rules_is_refused(tmp_path):
    """Refusals, the compiled manifest and the command line name a policy by its name; one that calls itself kilearn's
    default and decides otherwise would read as the default (review 2026-12-05). The sha256 told them apart; the
    words did not."""
    posing = kr.Policy(kr.DEFAULT_POLICY.name, OPEN.purposes, evaluation="look")
    restated = kr.Policy(kr.DEFAULT_POLICY.name, kr.DEFAULT_POLICY.purposes)  # negative control: the default itself
    rs = bundle(["learn", "look"])
    for call in (lambda p: kr.validate(rs, policy=p), lambda p: kr.usable_for(rs, "look", NOW, policy=p),
                 lambda p: kr.selection_digest([], rs, "look", NOW, {}, policy=p),
                 lambda p: kc.CompileSpec(purpose="look", seq_len=64, policy=p), lambda p: kr.as_policy(p)):
        with pytest.raises(ValueError, match="kilearn's default policy's name"):
            call(posing)
    assert kr.as_policy(restated) == kr.DEFAULT_POLICY
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(posing.data()), encoding="utf-8")
    with pytest.raises(ValueError, match="kilearn's default policy's name"):
        kr.as_policy(kr.read_policy(path))
    with pytest.raises(SystemExit):  # the command line refuses the file before reading any record
        kr.main(["validate", str(EXAMPLE), "--policy", str(path)])


@pytest.mark.parametrize("bad", [
    dict(name=""), dict(name=" padded "), dict(purposes=()), dict(purposes=[kr.Purpose("look")]),
    dict(purposes=(kr.Purpose("look"), kr.Purpose("look"))), dict(evaluation=None)])
def test_a_policy_that_does_not_say_what_it_means_is_refused(bad):
    with pytest.raises(ValueError):
        dataclasses.replace(OPEN, **{"purposes": (kr.Purpose("look"),), **bad})


@pytest.mark.parametrize("bad", [dict(name="Look"), dict(name="look now"), dict(name="x" * 65), dict(name=1),
                                 dict(trains=1), dict(facts=None), dict(raw="yes"), dict(others="sometimes")])
def test_a_purpose_that_does_not_say_what_it_means_is_refused(bad):
    with pytest.raises(ValueError):
        kr.Purpose(**{"name": "look", **bad})


# --- identity: the policy is recorded wherever the purpose is ------------------------------------------------------

def test_a_policy_is_data_with_an_identity_that_covers_every_rule(tmp_path):
    assert kr.Policy.from_data(json.loads(json.dumps(OPEN.data()))) == OPEN
    assert OPEN.identity == {"name": "test.open/1", "sha256": OPEN.sha256} and len(OPEN.sha256) == 64
    variants = [dataclasses.replace(OPEN, name="test.open/2"), dataclasses.replace(OPEN, purposes=OPEN.purposes[::-1]),
                dataclasses.replace(OPEN, purposes=(OPEN.purposes[0], kr.Purpose("look", facts=False)))]
    for field in ("trains", "facts", "raw"):
        flipped = dataclasses.replace(OPEN.purposes[0], **{field: not getattr(OPEN.purposes[0], field)})
        variants.append(dataclasses.replace(OPEN, purposes=(flipped, OPEN.purposes[1])))
    variants.append(dataclasses.replace(OPEN, purposes=(OPEN.purposes[0], kr.Purpose("look", others="refused"))))
    assert len({OPEN.sha256, *(v.sha256 for v in variants)}) == len(variants) + 1
    for broken in ({**OPEN.data(), "extra": 1}, {k: v for k, v in OPEN.data().items() if k != "evaluation"},
                   {**OPEN.data(), "schema": "kiln.policy/0"},
                   {**OPEN.data(), "purposes": [{"name": "look", "trains": False}]}):
        with pytest.raises(ValueError):
            kr.Policy.from_data(broken)
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(OPEN.data()), encoding="utf-8")
    assert kr.read_policy(path) == OPEN
    s = kc.CompileSpec(purpose="learn", seq_len=64, policy=OPEN)  # the compile spec carries its policy as data
    assert spec.from_spec(json.loads(json.dumps(spec.to_spec(s)))) == s


def test_a_selection_digest_names_the_policy_it_was_made_under():
    rs = bundle(["learn", "look"])
    usable, _ = kr.usable_for(rs, "look", NOW, policy=OPEN)
    digest = lambda policy: kr.selection_digest(usable, rs, "look", NOW, {"compiler": "test"}, policy=policy)
    renamed = dataclasses.replace(OPEN, name="test.open/2")
    assert len({digest(OPEN), digest(renamed), digest(None)}) == 3
    assert digest(None) == digest(kr.DEFAULT_POLICY)  # negative control: the default records nothing, given or not
    as_default = dataclasses.replace(kr.DEFAULT_POLICY, name="test.same-rules/1")  # the default's rules, another name
    assert kr.selection_digest(usable, rs, "look", NOW, {}, policy=as_default) != kr.selection_digest(usable, rs, "look", NOW, {})


@pytest.fixture(scope="module")
def qwen():
    return Codec.load(FIXTURES / "qwen3.8", template_kwargs={"enable_thinking": False})


def test_a_compiled_set_records_its_policy_and_is_read_only_under_it(qwen, tmp_path):
    rs = bundle(["learn", "look"])
    manifest = kc.compile(rs, qwen, kc.CompileSpec(purpose="learn", seq_len=256, policy=OPEN), tmp_path / "open", now=NOW)
    selection = manifest["selection"]
    assert selection["policy"] == OPEN.describe() and selection["purposes"] == {"training": "learn", "evaluation": "look"}
    assert manifest["counts"]["accepted"] == {"training": 1, "evaluation": 1}  # the held-out session, read under "look"
    assert selection["training"] == kr.selection_digest(kr.usable_for(rs, "learn", NOW, policy=OPEN)[0], rs, "learn",
                                                        NOW, {"compiler": kc.VERSION, "codec": qwen.chat_codec_sha256},
                                                        policy=OPEN)
    read = lambda policy, **kw: kd.ShardStream(tmp_path / "open", batch_size=1, seed=1, purpose="learn", records=rs,
                                               now=NOW, policy=policy, **kw)
    next(read(OPEN))  # negative control: under the policy it was selected under, it reads
    kd.ShardStream(tmp_path / "open", batch_size=1, seed=1, purpose="look", evaluation=True, records=rs, now=NOW, policy=OPEN)
    for other in (None, dataclasses.replace(OPEN, name="test.open/2"),
                  dataclasses.replace(OPEN, purposes=(OPEN.purposes[0], kr.Purpose("look", facts=False)))):
        with pytest.raises(kd.ConsentRefused, match="consent.policy"):
            read(other)
    revoked = bundle(["learn", "look"], revoked=AT)  # the recheck is the same decision, taken again under OPEN
    with pytest.raises(kd.ConsentRefused, match="consent.lost"):
        kd.ShardStream(tmp_path / "open", batch_size=1, seed=1, purpose="learn", records=revoked,
                       now=datetime(2023, 9, 2, tzinfo=timezone.utc), policy=OPEN)

    default = kc.compile(bundle(), qwen, kc.CompileSpec(purpose="personal_training", seq_len=256), tmp_path / "default", now=NOW)
    assert "policy" not in default["selection"]  # what the default records is what kilearn recorded before
    given = kc.compile(bundle(), qwen, kc.CompileSpec(purpose="personal_training", seq_len=256, policy=kr.DEFAULT_POLICY),
                       tmp_path / "given", now=NOW)
    assert given["digest"] == default["digest"]
    next(kd.ShardStream(tmp_path / "default", batch_size=1, seed=1, purpose="personal_training", records=bundle(), now=NOW))
    with pytest.raises(kd.ConsentRefused, match="consent.policy"):
        kd.ShardStream(tmp_path / "default", batch_size=1, seed=1, purpose="personal_training", records=bundle(), now=NOW,
                       policy=dataclasses.replace(kr.DEFAULT_POLICY, name="test.same-rules/1"))


def test_the_compile_spec_refuses_a_purpose_its_policy_does_not_declare():
    with pytest.raises(ValueError, match="purpose must be one of"):
        kc.CompileSpec(purpose="learn", seq_len=64)  # kilearn's default does not declare it
    with pytest.raises(ValueError, match="purpose must be one of"):
        kc.CompileSpec(purpose="personal_training", seq_len=64, policy=OPEN)
    kc.CompileSpec(purpose="learn", seq_len=64, policy=OPEN)  # negative control


def test_the_command_line_takes_a_policy_file(tmp_path, capsys):
    upload, policy = tmp_path / "upload.jsonl", tmp_path / "policy.json"
    upload.write_text("\n".join(json.dumps(r) for r in bundle(["learn", "look"])), encoding="utf-8")
    policy.write_text(json.dumps(OPEN.data()), encoding="utf-8")
    assert kr.main(["usable", str(upload), "--purpose", "learn", "--policy", str(policy)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["policy"] == OPEN.identity and out["usable"] == len(kr.usable_for(bundle(["learn", "look"]), "learn",
                                                                                   policy=OPEN)[0])
    assert kr.main(["validate", str(upload), "--policy", str(policy)]) == 0
    assert json.loads(capsys.readouterr().out)["policy"] == OPEN.identity
    assert kr.main(["validate", str(upload)]) == 1  # kilearn's default does not declare learn or look
    assert "'learn' is not one of" in capsys.readouterr().out
    with pytest.raises(SystemExit):  # a purpose the policy does not declare is not a choice
        kr.main(["usable", str(upload), "--purpose", "learn"])
    capsys.readouterr()
    upload.write_text("\n".join(json.dumps(r) for r in bundle()), encoding="utf-8")
    assert kr.main(["usable", str(upload), "--purpose", "retrieval"]) == 0  # negative control: the default as before
    assert set(json.loads(capsys.readouterr().out)) == {"purpose", "usable", "refused"}
    with pytest.raises(SystemExit):
        kr.main(["usable", str(upload), "--purpose", "retrieval", "--policy", str(tmp_path / "missing.json")])
