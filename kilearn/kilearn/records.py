"""Validate records people provide (spec F10), and decide what each may be used for.

    python -m kilearn.records validate upload.jsonl          # a report; non-zero exit if anything is refused
    python -m kilearn.records usable upload.jsonl --purpose personal_training
    python -m kilearn.records usable upload.jsonl --purpose a_declared_purpose --policy policy.json

The JSON Schema (kilearn/schemas/records.schema.json) checks each record alone. This module checks what spans records —
references, lineage, write governance, supersession, splits — and what each record may be used for. Every refusal is
reported with its reason; nothing is dropped silently.

What a purpose may use is split in two. The mechanism here holds the rules no policy can lift: a deleted record, a
consent that does not name the purpose, is not yet granted, or is revoked or expired, and credentials are never used,
and a purpose that trains never reads a session held out for evaluation. A `Policy`, data the caller supplies, declares
the purposes and decides the rest: which purposes train, whether facts about the person may be used, whether raw
personal data may be used at all, and how another person's words may enter. kilearn's default policy is the rules kilearn
has always applied (`DEFAULT_POLICY`).
"""

from __future__ import annotations

import argparse
import copy
import functools
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from jsonschema import Draft202012Validator, ValidationError
from jsonschema import validators as _jsonschema_validators

__all__ = ["DEFAULT_POLICY", "InvalidRecords", "PARENTS", "Policy", "Purpose", "as_policy", "consent_ends", "main",
           "purge", "read_jsonl", "selection_digest", "split_key", "split_of", "text_of", "usable_for", "validate"]


SCHEMA = json.loads((Path(__file__).parent / "schemas" / "records.schema.json").read_text(encoding="utf-8"))
TYPES = {f"kiln.{name}/1": name for name in
         ("person", "source", "consent", "session", "message", "feedback", "assertion", "tombstone")}
ID_PREFIX = dict(person="p_", source="src_", consent="cg_", session="se_", message="msg_", feedback="fb_",
                 assertion="as_", tombstone="ts_")

EVAL_PERCENT = 10  # sessions held out from training, chosen at ingest from content that does not change
TRAINING = ("personal_training", "population_training")  # the training purposes of kilearn's default policy
# Which author an assertion's stance requires of every message it rests on (write governance).
STANCE_AUTHOR = {"user_said": "subject", "user_confirmed_inference": "subject", "assistant_said": "assistant",
                 "other_said": "other_person"}
# A weaker stance never supersedes what the person said themselves.
WEAK = {"user_confirmed_inference", "assistant_said", "other_said", "observed", "inferred"}
# Feedback on an output targets an assistant message; feedback on a fact targets an assertion; a correction may be
# either.
ON_OUTPUT, ON_FACT, EITHER = {"edit", "rating", "preference"}, {"confirm", "retract"}, {"correction"}
# Said, but never a fact: kept for audit, never retrieved or trained on.
NOT_A_FACT = {"hypothetical", "ironic"}
# Fields that refer to another record, by record type (the target's type is fixed by its id prefix).
REFS = {
    "source": ("person", "consent"),
    "consent": ("person",),
    "session": ("person", "source", "consent"),
    "message": ("person", "source", "session", "consent", "context"),
    "feedback": ("person", "target", "consent"),
    "assertion": ("person", "evidence", "supersedes"),
    "tombstone": ("person",),
}
# What a record depends on: deleting any of these deletes it too.
PARENTS = {"source": ("person", "consent"), "consent": ("person",), "session": ("person", "source", "consent"),
           "message": ("person", "source", "session", "consent", "context"), "feedback": ("person", "target", "consent"),
           "assertion": ("person", "evidence")}


@dataclass(frozen=True)
class Problem:
    record: str  # the record's id, or "line N" if it has none
    rule: str
    detail: str


@dataclass
class Report:
    counts: dict = field(default_factory=dict)
    problems: list = field(default_factory=list)
    deleted: list = field(default_factory=list)  # every record a tombstone removes, directly or through a parent
    must_rebuild: list = field(default_factory=list)  # derived records resting on something deleted

    @property
    def ok(self) -> bool:
        return not self.problems


class InvalidRecords(ValueError):
    """An operation refused a record snapshot; the structured report remains available to its caller."""

    def __init__(self, report: Report):
        self.report = report
        super().__init__("; ".join(f"{p.rule} ({p.record}): {p.detail}" for p in report.problems[:3]))


# --- the policy: which purposes exist, and what each may use, as data the caller supplies --------------------------

POLICY_SCHEMA = "kiln.policy/1"
PURPOSE_NAME = re.compile(r"[a-z][a-z0-9_]{0,63}")  # the same shape the record schema allows in a consent's purposes
OTHERS = ("usable", "context", "refused")  # how another person's words (a message labelled third_party) may enter


@dataclass(frozen=True)
class Purpose:
    """A purpose a policy declares, and what the policy lets it use (spec F10, "The policy").

    - `trains`: what it selects teaches a model. The mechanism then refuses every session held out for evaluation;
      no policy can lift that.
    - `facts`: facts about the person (assertions, and feedback on one) may be used. kilearn's default policy lets the
      purposes that retrieve and evaluate use them, and no purpose that trains: a fact retrieves, never trains.
    - `raw`: raw personal data may be used at all. False refuses every record that carries it, and so everything that
      rests on one: kilearn's default policy has a shared artifact (population training) read nothing raw.
    - `others`: another person's words, a message labelled `third_party`. "usable" as any other message; "context"
      only under a consent that grants `context_from_others`, and only in an `other_person` turn (the context the
      person wrote in: the compiler also proves they never carry loss); "refused" never.
    """

    name: str
    trains: bool = False
    facts: bool = True
    raw: bool = True
    others: str = "usable"

    def __post_init__(self):
        if type(self.name) is not str or not PURPOSE_NAME.fullmatch(self.name):
            raise ValueError(f"a purpose is named in lower case, letters, digits and _ (at most 64), got {self.name!r}")
        for flag in ("trains", "facts", "raw"):
            if type(getattr(self, flag)) is not bool:
                raise ValueError(f"purpose {self.name}: {flag} must be true or false")
        if type(self.others) is not str or self.others not in OTHERS:
            raise ValueError(f"purpose {self.name}: others must be one of {OTHERS}, got {self.others!r}")


@dataclass(frozen=True)
class Policy:
    """The purposes a caller's records may be used for, and what each may use: data, never code, named and hashed.

    `evaluation` is the purpose the held-out split is read under (the compiler selects its evaluation set with it); it
    must be declared and must not train. A policy decides nothing the mechanism refuses: deletion, a consent that does
    not name the purpose or has ended, credentials, and held-out sessions for a purpose that trains stay refused under
    any policy. Its identity (`identity`: name and sha256 of its data) is recorded wherever a purpose is, unless it is
    kilearn's default policy, which records nothing: so what the default records is what kilearn has always recorded."""

    name: str
    purposes: tuple[Purpose, ...]
    evaluation: str = "evaluation"

    def __post_init__(self):
        if type(self.name) is not str or not self.name.strip() or self.name != self.name.strip():
            raise ValueError(f"a policy has a name, with its version (e.g. 'example.policy/1'), got {self.name!r}")
        if type(self.purposes) is not tuple or not self.purposes:
            raise ValueError(f"policy {self.name}: purposes must be a non-empty tuple of Purpose")
        if any(type(p) is not Purpose for p in self.purposes):
            raise ValueError(f"policy {self.name}: every purpose must be a kilearn.records.Purpose")
        names = [p.name for p in self.purposes]
        if len(set(names)) != len(names):
            raise ValueError(f"policy {self.name}: a purpose is declared once, got {names}")
        evaluation = self.purpose(self.evaluation) if type(self.evaluation) is str else None
        if evaluation is None:
            raise ValueError(f"policy {self.name}: the evaluation purpose {self.evaluation!r} is not declared")
        if evaluation.trains:
            raise ValueError(f"policy {self.name}: the evaluation purpose {self.evaluation!r} trains; held-out "
                             "sessions are read under it, and a purpose that trains never reads them")

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(p.name for p in self.purposes)

    def purpose(self, name: str) -> Purpose | None:
        return next((p for p in self.purposes if p.name == name), None)

    def data(self) -> dict:
        """The policy as JSON data (`kiln.policy/1`): what `from_data` reads and what its digest covers."""
        return {"schema": POLICY_SCHEMA, "name": self.name, "evaluation": self.evaluation,
                "purposes": [asdict(p) for p in self.purposes]}

    @classmethod
    def from_data(cls, data) -> "Policy":
        """A policy from its JSON data, every field stated: an unknown or a missing one is refused, never defaulted."""
        if not isinstance(data, dict) or data.get("schema") != POLICY_SCHEMA:
            raise ValueError(f"a policy is a JSON object with schema {POLICY_SCHEMA!r}")
        if set(data) != {"schema", "name", "evaluation", "purposes"}:
            raise ValueError(f"a policy has exactly schema, name, evaluation and purposes, got {sorted(data)}")
        if not isinstance(data["purposes"], list):
            raise ValueError("a policy's purposes are a list")
        purposes = []
        for p in data["purposes"]:
            if not isinstance(p, dict) or set(p) != {"name", "trains", "facts", "raw", "others"}:
                raise ValueError(f"a purpose states exactly name, trains, facts, raw and others, got {p!r}")
            purposes.append(Purpose(**p))
        return cls(data["name"], tuple(purposes), data["evaluation"])

    @property
    def sha256(self) -> str:
        canonical = json.dumps(self.data(), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @property
    def identity(self) -> dict:
        return {"name": self.name, "sha256": self.sha256}

    def describe(self) -> dict:
        """What a compiled set records of the policy that selected it: its data and its digest."""
        return {**self.data(), "sha256": self.sha256}


# kilearn's default policy: the rules kilearn applied before policies were supplied, decision for decision. Its purposes keep
# the order of the record schema's former enum, so a consent naming an undeclared purpose is refused in the same words.
DEFAULT_POLICY = Policy("kiln.records.default/1", (
    Purpose("retrieval"),
    Purpose("personal_training", trains=True, facts=False, others="context"),
    Purpose("evaluation"),
    Purpose("population_training", trains=True, facts=False, raw=False, others="context"),
), evaluation="evaluation")
# An undeclared purpose: no consent can name one (validation refuses it), so everything is refused for it.
_UNDECLARED = Purpose("undeclared")


def as_policy(policy: Policy | None) -> Policy:
    """`policy`, or kilearn's default policy for None. Anything but a `Policy` is refused: a policy is data, and a
    subclass could carry code into the decisions the mechanism makes. So is a policy under the default's name with
    other rules: refusals, the compiled manifest and the command line name a policy by its name."""
    if policy is None:
        return DEFAULT_POLICY
    if type(policy) is not Policy:
        raise TypeError(f"a policy is a kilearn.records.Policy (data, not code), got {type(policy).__name__}")
    if policy.name == DEFAULT_POLICY.name and policy != DEFAULT_POLICY:
        raise ValueError(f"{policy.name} is kilearn's default policy's name, and this policy has other rules: a "
                         "caller's policy has a name of its own")
    return policy


def read_policy(path: str | Path) -> Policy:
    """A policy from a JSON file (`kiln.policy/1`)."""
    return Policy.from_data(json.loads(Path(path).read_text(encoding="utf-8")))


@functools.lru_cache(maxsize=None)
def _anchored(pattern: str) -> re.Pattern:
    """A schema pattern as JSON Schema reads it (ECMA-262): a final `$` is the end of the string. Python's `$` also
    matches before a final newline, so `^[a-z][a-z0-9_]{0,63}$` let a purpose "learn\\n" through, and every id, digest,
    time and language pattern of the records schema the same way."""
    return re.compile(pattern[:-1] + r"\Z" if pattern.endswith("$") and not pattern.endswith(r"\$") else pattern)


def _pattern(validator, pattern, instance, schema):
    if validator.is_type(instance, "string") and not _anchored(pattern).search(instance):
        yield ValidationError(f"{instance!r} does not match {pattern!r}")


# The records schema's validator, with `pattern` read as JSON Schema means it (`_anchored`).
_Validator = _jsonschema_validators.extend(Draft202012Validator, {"pattern": _pattern})


@functools.lru_cache(maxsize=32)
def _validators(purposes: tuple[str, ...] | None) -> dict:
    """The per-type validators under a policy: a consent's purposes must be ones the policy declares. None checks a
    purpose's form only, as the schema file states it: what `purge` checks, under no policy."""
    defs = copy.deepcopy(SCHEMA["$defs"])
    if purposes is not None:
        defs["consent"]["properties"]["purposes"]["items"] = {"enum": list(purposes)}
    return {name: _Validator({"$ref": f"#/$defs/{name}", "$defs": defs}) for name in TYPES.values()}


_VALIDATORS = _validators(DEFAULT_POLICY.names)
# Deletion is the mechanism, which holds under any policy: which purposes a policy declares decides use, never what a
# tombstone removes, so purge checks every rule but that one (spec F10, "Purging under any policy").
_PURGE_VALIDATORS = _validators(None)


def split_key(person: str, started: dict, first_text: str) -> str:
    """What a session's split is computed from: content that neither a connector revision nor a growing session
    changes (ids are assigned by position, and sessions gain messages)."""
    return hashlib.sha256(f"{person}\n{started['at']}\n{first_text}".encode()).hexdigest()


def split_of(key: str) -> str:
    return "eval" if int(key[:8], 16) % 100 < EVAL_PERCENT else "train"


def text_of(message: dict) -> str:
    return "\n".join(p.get("text", "") for p in message["content"])


def _when(t: dict) -> datetime:
    """For ordering only: a time without a known zone is compared as if UTC."""
    d = datetime.fromisoformat(t["at"])
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


def _refs(r: dict, name: str) -> list[str]:
    v = r.get(name)
    return v if isinstance(v, list) else ([v] if v else [])


def deleted_ids(by_id: dict) -> set[str]:
    """Everything a tombstone removes: its targets, and — transitively — everything that depends on them."""
    gone = {t for kind, r in by_id.values() if kind == "tombstone" for t in r.get("targets", [])}
    gone.update(p["id"] for kind, r in by_id.values() if kind == "tombstone" for p in r.get("purged", []))
    changed = True
    while changed:
        changed = False
        for rid, (kind, r) in by_id.items():
            if rid not in gone and any(p in gone for f in PARENTS.get(kind, ()) for p in _refs(r, f)):
                gone.add(rid)
                changed = True
    return gone


def status(by_id: dict) -> dict[str, str]:
    """Each assertion's status, derived — records are never rewritten: retracted if the person retracted it,
    superseded if another assertion supersedes it, current otherwise."""
    retracted = {r["target"] for k, r in by_id.values() if k == "feedback" and r["kind"] == "retract"}
    superseded = {r["supersedes"] for k, r in by_id.values() if k == "assertion" and "supersedes" in r}
    return {rid: "retracted" if rid in retracted else "superseded" if rid in superseded else "current"
            for rid, (k, _) in by_id.items() if k == "assertion"}


def validate(records: Iterable[dict], *, policy: Policy | None = None) -> Report:
    """Every record against the schema and every rule that spans records. A consent's purposes must be ones the
    policy declares (kilearn's default policy for None): a consent naming another is refused, as the schema refuses it."""
    return _validate(records, _validators(as_policy(policy).names))


# What a schema refusal may repeat of the value it refuses. jsonschema's own message repeats the value whole, and for a
# message's content, an edit, a correction or a title that value is the person's words: a refusal is printed and kept
# in logs, which are read where the records themselves may not be. So a refusal names where, which rule and what the
# schema asks for; it repeats a value only when that value cannot hold a person's text: a number, a boolean or null; a
# value refused by a closed list (`enum`, `const`: a purpose, a kind, a reason) when it is one word of at most 64
# characters, as those are; or nothing of the value at all (`required` and `additionalProperties` name keys).
_KEYS_ONLY = frozenset({"required", "additionalProperties", "dependentRequired"})
_CLOSED = frozenset({"enum", "const"})
_WORD = re.compile(r"[A-Za-z0-9_.:/+-]{1,64}")
_SCHEMA_SIDE = frozenset({"type", "pattern", "format", "minLength", "maxLength", "minItems", "maxItems", "uniqueItems",
                          "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "enum", "const"})


def _schema_detail(e) -> str:
    """One schema refusal as a problem's detail, without repeating a person's words (see `_KEYS_ONLY`)."""
    where = "/".join(map(str, e.path)) or "(record)"
    value = e.instance
    if (e.validator in _KEYS_ONLY or value is None or isinstance(value, (bool, int, float))
            or (e.validator in _CLOSED and isinstance(value, str) and _WORD.fullmatch(value))):
        return f"{where}: {e.message}"
    shown = {dict: "an object", list: "a list", str: "a string"}.get(type(value), "a value")
    asks = f" {e.validator_value!r}" if e.validator in _SCHEMA_SIDE else ""
    return f"{where}: {shown} that fails the schema's {e.validator!r} rule{asks} (the value is not repeated here)"


def _validate(records: Iterable[dict], validators: dict) -> Report:
    """`validate` with the per-type validators given: `purge` gives ones that check no purpose against a policy."""
    report, by_id, kinds, problems = Report(), {}, Counter(), []
    add = lambda rid, rule, detail: problems.append(Problem(rid, rule, detail))
    try:
        records = iter(records)
    except TypeError:
        report.problems = [Problem("upload", "input.invalid", "records must be an iterable of JSON objects")]
        return report

    # 1. Each record alone, against the schema.
    for n, r in enumerate(records, 1):
        rid = r.get("id") if isinstance(r, dict) and isinstance(r.get("id"), str) else f"line {n}"
        discriminator = r.get("schema") if isinstance(r, dict) else None
        kind = TYPES.get(discriminator) if isinstance(discriminator, str) else None
        if kind is None:
            add(rid, "schema.unknown_type", f"'schema' must be one of {sorted(TYPES)}")
            continue
        try:
            errors = sorted(validators[kind].iter_errors(r), key=lambda e: tuple(map(str, e.path)))
        except (TypeError, ValueError, RecursionError) as error:
            add(rid, "schema.invalid", f"record cannot be validated: {error}")
            continue
        for e in errors:
            add(rid, "schema.invalid", _schema_detail(e))
        if errors:
            continue
        invalid = False
        pending = [((), r)]
        while pending:
            path, value = pending.pop()
            if isinstance(value, float) and not math.isfinite(value):
                add(rid, "json.nonfinite", f"{'/'.join(path)}: JSON numbers must be finite")
                invalid = True
            elif isinstance(value, dict):
                if {"at", "precision", "clock", "tz_known"} <= value.keys():
                    try:
                        _when(value)
                    except (TypeError, ValueError, OverflowError) as error:
                        add(rid, "time.invalid", f"{'/'.join(path)}: {error}")
                        invalid = True
                pending.extend(((*path, str(k)), v) for k, v in value.items())
            elif isinstance(value, list):
                pending.extend(((*path, str(i)), v) for i, v in enumerate(value))
        if invalid:
            continue
        if kind == "consent":  # consent is stamped by the system: a zone-less time compared "as if UTC" can ignore a
            for when in ("granted", "expires", "revoked"):  # revocation for up to 14 hours
                if when in r and r[when].get("tz_known") is not True:
                    add(rid, "consent.zone", f"{when}: a consent time must carry its zone (tz_known true)")
        if r["id"] in by_id:
            add(r["id"], "id.duplicate", "an id names exactly one record")
            continue
        by_id[r["id"]] = (kind, r)
        kinds[kind] += 1
    report.counts = dict(kinds)
    of = lambda kind: [r for k, r in by_id.values() if k == kind]
    get = lambda rid: by_id.get(rid, (None, None))

    # Purge receipts retain only record identity/type and the deleting person's ownership. They never restore
    # content or authorize a new record under a physically purged identity.
    purged, owners = {}, {}
    for tomb in of("tombstone"):
        for target in tomb.get("targets", []) + [p["id"] for p in tomb.get("purged", [])]:
            if target in owners and owners[target] != tomb["person"]:
                add(tomb["id"], "ref.other_person", f"deletion ownership for {target} conflicts with another person's")
            owners[target] = tomb["person"]
        for marker in tomb.get("purged", []):
            target, original = marker["id"], TYPES[marker["schema"]]
            if not target.startswith(ID_PREFIX[original]):
                add(tomb["id"], "purge.type", f"purged {target} is not a {original}")
            if original == "person" and target != tomb["person"]:
                add(tomb["id"], "ref.other_person", "a purged person identity must be the tombstone's owner")
            if target in by_id:
                add(tomb["id"], "purge.live_target", f"purged identity {target} is present as a live record")
            if target in purged and purged[target] != (tomb["person"], original):
                add(tomb["id"], "purge.type", f"conflicting purged ownership/type for {target}")
            purged[target] = (tomb["person"], original)

    # 2. References resolve, and never into another person's records.
    for kind, r in by_id.values():
        for fname in REFS.get(kind, ()):
            for target in _refs(r, fname):
                t = get(target)[1]
                if t is None:  # the kind is already right: an id's prefix is its type, checked by the schema
                    receipt = purged.get(target)
                    allowed = ((kind, fname) == ("assertion", "supersedes") and receipt and receipt[1] == "assertion"
                               or (kind, fname) == ("tombstone", "person") and receipt and receipt[1] == "person")
                    if not allowed:
                        add(r["id"], "ref.missing", f"{fname} → {target} is not in this upload")
                    elif receipt[0] != r["person"]:
                        add(r["id"], "ref.other_person", f"{fname} → {target} was owned by another person")
                elif t.get("person", t["id"]) != r["person"]:
                    add(r["id"], "ref.other_person", f"{fname} → {target} belongs to another person")
        if kind == "tombstone":  # its targets may already be purged — but never another person's, nor a tombstone
            for target in r.get("targets", []):
                if target.startswith(ID_PREFIX["tombstone"]):
                    add(r["id"], "tombstone.target_type", f"targets → {target}: a tombstone is deletion authority, "
                                                           "never a target")
                t = get(target)[1]
                if t is not None and t.get("person", t["id"]) != r["person"]:
                    add(r["id"], "ref.other_person", f"targets → {target} belongs to another person")

    # Context may refer to an assertion whose evidence is a message. Reject cycles across these types before
    # eligibility can recurse through them. Kahn's algorithm also handles long chains without Python recursion.
    dependencies = {rid: {p for field in PARENTS.get(kind, ()) for p in _refs(r, field) if p in by_id}
                    for rid, (kind, r) in by_id.items()}
    children = defaultdict(set)
    for rid, parents in dependencies.items():
        for parent in parents:
            children[parent].add(rid)
    ready = [rid for rid, parents in dependencies.items() if not parents]
    while ready:
        parent = ready.pop()
        for child in children[parent]:
            dependencies[child].discard(parent)
            if not dependencies[child]:
                ready.append(child)
    for rid, parents in dependencies.items():
        if parents:
            add(rid, "dependency.cycle", "record depends on a cyclic context/evidence chain")

    # 3. Messages: order within a session, lineage to the upload, third parties flagged.
    seen, first = defaultdict(set), {}
    for m in of("message"):
        if m["seq"] in seen[m["session"]]:
            add(m["id"], "seq.duplicate", f"seq {m['seq']} appears twice in {m['session']}")
        seen[m["session"]].add(m["seq"])
        if m["session"] not in first or m["seq"] < first[m["session"]]["seq"]:
            first[m["session"]] = m
        src = get(m["source"])[1]
        if src and src["raw"]["sha256"] != m["raw"]["sha256"]:
            add(m["id"], "lineage.raw_mismatch", "its raw pointer is not into its source's upload")
        if m["author"]["kind"] == "other_person" and not m.get("labels", {}).get("third_party"):
            add(m["id"], "labels.third_party_unflagged", "another person's words must be labelled third_party")

    # 4. Sessions: the split is what the content says.
    for s in of("session"):
        head = first.get(s["id"])
        want = split_of(split_key(s["person"], s["started"], text_of(head) if head else ""))
        if s["split"] != want:
            add(s["id"], "split.mismatch", f"split must be {want!r} (kilearn.records.split_key)")

    # 5. Feedback: on an output, or on a fact — and an edit starts from what was actually said.
    for f in of("feedback"):
        tkind, t = get(f["target"])
        if t is None:
            continue
        on_output = tkind == "message" and t["author"]["kind"] == "assistant"
        if (f["kind"] in ON_OUTPUT and not on_output) or (f["kind"] in EITHER and tkind == "message" and not on_output):
            add(f["id"], "feedback.not_an_output", f"{f['kind']} targets an assistant message or an assertion"
                if f["kind"] in EITHER else f"{f['kind']} targets an assistant message")
        if f["kind"] in ON_FACT and tkind != "assertion":
            add(f["id"], "feedback.not_a_fact", f"{f['kind']} targets an assertion")
        if f["kind"] == "edit" and tkind == "message" and f["edit"]["before"] != text_of(t):
            add(f["id"], "feedback.before_mismatch", "edit.before is not the text of the message it edits")

    # 6. Assertions: write governance, and supersession as a sound, forward-moving chain.
    derived = status(by_id)

    def evidence_time(a: dict) -> datetime | None:
        times = [_when(get(m)[1]["time"]) for m in a["evidence"] if get(m)[0] == "message"]
        return max(times) if times else None

    for a in of("assertion"):
        need = STANCE_AUTHOR.get(a["stance"])
        for mid in a["evidence"]:
            mkind, m = get(mid)
            if need and mkind == "message" and m["author"]["kind"] != need:
                add(a["id"], "governance.stance_evidence",
                    f"stance {a['stance']!r} rests on {mid}, written by {m['author']['kind']!r}")
        if "valid_from" in a and "valid_to" in a and _when(a["valid_from"]) > _when(a["valid_to"]):
            add(a["id"], "time.valid_order", "valid_from is after valid_to")
        okind, old = get(a.get("supersedes"))
        if okind == "assertion":
            if (old["subject"], old["cardinality"]) != (a["subject"], a["cardinality"]):
                add(a["id"], "supersession.subject", f"supersedes {old['id']}, which is about {old['subject']!r}")
            new_t, old_t = evidence_time(a), evidence_time(old)
            if new_t and old_t and new_t < old_t:
                add(a["id"], "supersession.order",
                    "rests on older evidence than what it supersedes: a late import must not supersede a newer fact")
            if a["stance"] in WEAK and old["stance"] == "user_said":
                add(a["id"], "supersession.weaker_stance",
                    f"a {a['stance']!r} claim cannot supersede what the person said themselves")
    for a in of("assertion"):
        chain, cur = [], a
        while get(cur.get("supersedes"))[0] == "assertion":
            if cur["id"] in chain:
                add(a["id"], "supersession.cycle", " → ".join(chain + [cur["id"]]))
                break
            chain.append(cur["id"])
            cur = get(cur["supersedes"])[1]
    gone = deleted_ids(by_id)
    current = Counter((a["person"], a["subject"]) for a in of("assertion")
                      if a["cardinality"] == "one" and derived[a["id"]] == "current"
                      and a["id"] not in gone and a["epistemic"] not in NOT_A_FACT)
    for (person, subject), n in current.items():
        if n > 1:
            add(f"{person}:{subject}", "supersession.two_current", f"{n} current values for single-valued {subject!r}")

    # 7. Deletion: what is gone, what must be rebuilt, and facts the person forbade.
    forbidden = {(t["person"], s) for t in of("tombstone") for s in t.get("forbid_subjects", [])}
    for a in of("assertion"):
        if (a["person"], a["subject"]) in forbidden and a["id"] not in gone:  # the deleted fact itself is fine
            add(a["id"], "tombstone.forbidden_subject",
                f"the person deleted {a['subject']!r}; it may not be derived again")
    report.deleted = sorted(gone & by_id.keys())
    report.must_rebuild = sorted(rid for rid in report.deleted if get(rid)[0] in ("assertion", "feedback"))

    report.problems = problems
    return report


def usable_for(records: list[dict], purpose: str, now: datetime | None = None, *,
               policy: Policy | None = None) -> tuple[list[dict], list[Problem]]:
    """The messages, feedback and assertions that may be used for `purpose` now, and why each other one may not.

    The mechanism, under any policy:
    - Nothing deleted is used, and nothing without a consent that names the purpose, is granted, and has not been
      revoked or expired. Nothing uses credentials. A purpose that trains never sees a session held out for evaluation.
    - Feedback needs its own consent and an eligible target, including every evidence message behind a fact. A
      retracted fact, or one said only hypothetically or ironically, is never used as a fact.

    The policy (`policy`, kilearn's default policy for None) decides the rest, per purpose. Under the default:
    - A fact about the person retrieves; it never trains.
    - Raw personal data never enters a shared artifact: population training reads nothing here until an
      aggregation boundary exists.
    - Another person's words never carry loss: they enter a training example only as the context the person wrote
      in, only when the consent says so (`context_from_others`), and only in an `other_person` turn.
    A purpose the policy does not declare is refused everything: no valid consent can name it.

    The upload is validated first, under the same policy: an invalid one raises InvalidRecords. Eligibility reads
    references and consent, so on unvalidated input a fact whose evidence was missing could have been usable with no
    consent checked at all.
    """
    policy = as_policy(policy)
    use = policy.purpose(purpose) or _UNDECLARED
    records = list(records)
    report = validate(records, policy=policy)
    if not report.ok:
        raise InvalidRecords(report)
    now = now or datetime.now(timezone.utc)
    by_id = {r["id"]: (TYPES[r["schema"]], r) for r in records}
    gone = deleted_ids(by_id)
    derived = status(by_id)
    usable, refused = [], []
    checking, reasons = set(), {}

    def why_not(kind: str, r: dict) -> str | None:
        if r["id"] in reasons:
            return reasons[r["id"]]
        if r["id"] in checking:
            return "cyclic context/evidence dependency"
        checking.add(r["id"])
        try:
            reasons[r["id"]] = reason_for(kind, r)
            return reasons[r["id"]]
        finally:
            checking.remove(r["id"])

    def reason_for(kind: str, r: dict) -> str | None:
        if r["id"] in gone:
            return "deleted"
        if kind == "assertion":
            if not use.facts:
                return ("a fact about the person: it retrieves, never trains" if use.trains
                        else f"a fact about the person: {policy.name} uses none for {purpose!r}")
            if r["epistemic"] in NOT_A_FACT:
                return f"{r['epistemic']}: kept for audit, never used as a fact"
            if derived[r["id"]] == "retracted":
                return "retracted by the person"
            if any(m not in by_id for m in r["evidence"]):  # validation makes this unreachable; it stays a refusal
                return "evidence: no evidence record"
            reasons = [why_not(*by_id[m]) for m in r["evidence"]]
            return next((f"evidence: {x}" for x in reasons if x), None)
        if kind in ("person", "tombstone"):
            return None  # identity/deletion metadata has no independent grant
        if not use.raw:
            return "raw personal data never enters a shared artifact (an aggregation boundary is not yet defined)"
        consent = r if kind == "consent" else by_id.get(r["consent"], (None, None))[1]
        if consent is None:
            return "no consent record"
        if purpose not in consent["purposes"]:
            return f"consent {consent['id']} does not name {purpose!r}"
        if _when(consent["granted"]) > now:
            return f"consent {consent['id']} is not yet granted"
        for end in ("revoked", "expires"):
            if end in consent and _when(consent[end]) <= now:
                return f"consent {consent['id']} {end}"
        for field in (("source", "session") if kind == "message" else ("source",) if kind == "session" else ()):
            ancestor = by_id.get(r[field])
            if ancestor is None:
                return f"no {field} record"
            why = why_not(*ancestor)
            if why:
                return f"its {field}: {why}"
        if kind == "message":
            for target in r.get("context", []):
                dependency = by_id.get(target)
                if dependency is None:
                    return "no context record"
                why = why_not(*dependency)
                if why:
                    return f"its context: {why}"
        if kind == "feedback":
            target = by_id.get(r["target"])
            if target is None:
                return "no target record"
            why = why_not(*target)
            return f"its target: {why}" if why else None
        message = r
        if "credentials" in message.get("labels", {}).get("sensitivity", []):
            return "credentials are never used"
        if use.trains:  # fixed in the mechanism: whatever a policy says, a session held out for evaluation never trains
            if by_id.get(message.get("session"), (None, {}))[1].get("split") == "eval":
                return "held out for evaluation"
        if message.get("labels", {}).get("third_party") and use.others != "usable":
            if use.others == "refused" or not consent.get("context_from_others"):
                return "another person's words"
            if message["author"]["kind"] != "other_person":
                return f"another person's words in a {message['author']['kind']!r} turn: context only, never a target"
        return None

    for r in records:
        kind = TYPES[r["schema"]]
        if kind in ("message", "feedback", "assertion"):
            reason = why_not(kind, r)
            (refused.append(Problem(r["id"], f"purpose.{purpose}", reason)) if reason else usable.append(r))
    return usable, refused


def purge(records: Iterable[dict]) -> list[dict]:
    """Physically remove a validated deletion closure, retaining only content-free ownership/type receipts.

    Source/person deletion is supported. Granular deletion refuses if its surviving records would be invalid
    (for example, removing the split-defining first message). Inputs and surviving supersession links are unchanged.
    Raw/blob removal and derived-artifact replacement belong to the caller's storage transaction.

    It works under any policy and takes none: every rule is checked, on the input and on the result, except which
    purposes a consent may name, which decides use (`usable_for`, under the caller's policy), never deletion. So
    records uploaded under a caller's policy, or under one it has since replaced, purge as kilearn's default ones do.
    """
    records = list(records)
    report = _validate(records, _PURGE_VALIDATORS)
    if not report.ok:
        raise InvalidRecords(report)
    by_id = {r["id"]: (TYPES[r["schema"]], r) for r in records}
    gone = deleted_ids(by_id)
    if any(kind == "tombstone" and rid in gone for rid, (kind, _) in by_id.items()):
        raise ValueError("purge cannot remove deletion authority tombstones")
    result = copy.deepcopy([r for r in records if r["id"] not in gone])
    for tomb in (r for r in result if r["schema"] == "kiln.tombstone/1"):
        closure = deleted_ids({rid: item for rid, item in by_id.items()
                               if item[0] != "tombstone" or rid == tomb["id"]})
        markers = {p["id"]: p for p in tomb.get("purged", [])}
        for rid in closure & by_id.keys():
            original = by_id[rid][1]
            markers[rid] = {"id": rid, "schema": original["schema"]}
        if markers:
            tomb["purged"] = [markers[rid] for rid in sorted(markers)]
    checked = _validate(result, _PURGE_VALIDATORS)
    if not checked.ok:
        raise InvalidRecords(checked)
    return result


def consent_ends(selected: Iterable[str], records: list[dict]) -> datetime | None:
    """The earliest instant at which a consent behind the `selected` record ids ends — an expiry, or a revocation
    already recorded for a later time — following every reference that eligibility follows (sources, sessions,
    context records, feedback targets). A selection made before it stops holding at it, whatever was derived from it;
    None when no consent behind the selection ends."""
    by_id = {r["id"]: r for r in records}
    pending, seen = list(selected), set()
    while pending:
        rid = pending.pop()
        if rid in seen or rid not in by_id:
            continue
        seen.add(rid)
        record = by_id[rid]
        pending.extend(ref for name in REFS.get(TYPES[record["schema"]], ()) for ref in _refs(record, name))
    ends = [_when(by_id[rid][end]) for rid in seen if by_id[rid]["schema"] == "kiln.consent/1"
            for end in ("expires", "revoked") if end in by_id[rid]]
    return min(ends) if ends else None


def selection_digest(usable: list[dict], records: list[dict], purpose: str, now: datetime, versions: dict, *,
                     policy: Policy | None = None) -> str:
    """Version 2 of `lineage.data_sha256`: selected content and its authorization/provenance envelope.

    Record collections and object keys are order-free. Arrays inside records retain their semantic order (for
    example, message content parts). The envelope follows references and includes feedback/successors affecting
    those records, plus every complete tombstone, including deletion requests for already-purged records.
    Callers supply validated records and the selection evaluated at `now`; this does not make a new selection.
    The policy the selection was made under is part of it: any policy but kilearn's default adds its identity, so the
    same records selected under two policies never share a digest, and a default selection's digest is unchanged.
    """
    by_id = {r["id"]: r for r in records}
    relevant = {r["id"] for r in usable} | {r["id"] for r in records if r["schema"] == "kiln.tombstone/1"}
    while True:
        expanded = set(relevant)
        for rid in relevant:
            if rid in by_id:
                record = by_id[rid]
                expanded.update(ref for field in REFS.get(TYPES[record["schema"]], ()) for ref in _refs(record, field))
        expanded.update(r["id"] for r in records
                        if (r["schema"] == "kiln.feedback/1" and r["target"] in relevant)
                        or (r["schema"] == "kiln.assertion/1" and r.get("supersedes") in relevant))
        if expanded == relevant:
            break
        relevant = expanded
    body = {"definition": "kiln.selection/2", "purpose": purpose, "now": now.isoformat(), "versions": versions,
            "selected": sorted(usable, key=lambda r: r["id"]),
            "authorization_and_provenance": [by_id[rid] for rid in sorted(relevant) if rid in by_id]}
    if as_policy(policy) != DEFAULT_POLICY:
        body["policy"] = policy.identity
    canonical = json.dumps(body, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def read_jsonl(path: str | Path) -> tuple[list[dict], list[Problem]]:
    records, problems = [], []
    try:
        text = Path(path).read_text(encoding="utf-8")
    except UnicodeError as error:
        return [], [Problem(str(path), "json.encoding", str(error))]
    except OSError as error:
        return [], [Problem(str(path), "io.read", str(error))]

    def unique_fields(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key {key!r}")
            result[key] = value
        return result

    def finite_constant(value):
        raise ValueError(f"non-finite JSON number {value}")
    # JSONL lines end at "\n" only: splitlines() would also break on U+2028, \x85 and others, which are legal inside
    # JSON strings — and real chat text contains them (25 LongMemEval-S records; splitlines() broke 110 lines).
    for n, line in enumerate(text.split("\n"), 1):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line, object_pairs_hook=unique_fields, parse_constant=finite_constant))
        except (ValueError, RecursionError) as e:
            problems.append(Problem(f"line {n}", "json.invalid", str(e)))
    return records, problems


def main(argv: list[str] | None = None) -> int:
    # The policy declares which purposes exist, so it is read before the purpose is parsed.
    early = argparse.ArgumentParser(prog="python -m kilearn.records", add_help=False)
    early.add_argument("--policy")
    known, _ = early.parse_known_args(argv)
    try:
        policy = DEFAULT_POLICY if known.policy is None else as_policy(read_policy(known.policy))
    except (OSError, ValueError) as error:
        early.error(f"--policy {known.policy}: {error}")
    policy_help = "a policy file (kiln.policy/1) declaring the purposes and what each may use; kilearn's default if omitted"
    ap = argparse.ArgumentParser(prog="python -m kilearn.records")
    sub = ap.add_subparsers(dest="command", required=True)
    v = sub.add_parser("validate", help="check an upload; exit 1 if anything is refused")
    v.add_argument("files", nargs="+")
    v.add_argument("--policy", help=policy_help)
    u = sub.add_parser("usable", help="which records may be used for a purpose")
    u.add_argument("files", nargs="+")
    u.add_argument("--purpose", required=True, choices=list(policy.names))
    u.add_argument("--policy", help=policy_help)
    args = ap.parse_args(argv)
    shown = {} if policy == DEFAULT_POLICY else {"policy": policy.identity}  # the default's output is unchanged
    records, problems = [], []
    for f in args.files:
        r, p = read_jsonl(f)
        records += r
        problems += p
    report = validate(records, policy=policy)
    report.problems = problems + report.problems
    if args.command == "validate":
        print(json.dumps({"ok": report.ok, **shown, **asdict(report)}, indent=1, default=str))
        return 0 if report.ok else 1
    if not report.ok:  # a purpose is only decided over an upload that validates
        print(json.dumps({"ok": False, **shown, "problems": [asdict(p) for p in report.problems]}, indent=1))
        return 1
    usable, refused = usable_for(records, args.purpose, policy=policy)
    print(json.dumps({"purpose": args.purpose, **shown, "usable": len(usable), "refused": [asdict(x) for x in refused]},
                     indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
