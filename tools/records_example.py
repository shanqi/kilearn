"""Write the example upload (kilearn/schemas/examples/bundle.jsonl) — one person, every record type but a deletion.
Hashes and splits are computed, not typed. Re-run after a schema change; the tests validate it.

    .venv/bin/python tools/records_example.py kilearn/kilearn/schemas/examples/bundle.jsonl

A tool of the source checkout, not part of the kilearn package."""

import argparse
import hashlib
import json
from pathlib import Path

from kilearn.records import split_key, split_of

RAW = hashlib.sha256(b"example chat export, exactly as uploaded").hexdigest()
P, SRC, CG = "p_ada", "src_chat_export_1", "cg_ada_1"
ASSISTANT = {"id": "example-assistant-v1"}
DERIVED = {"code": "recall.extract@0.1", "model": "Qwen3.5-4B-MLX-4bit",
           "at": {"at": "2023-07-21T10:05:00-07:00", "precision": "second", "clock": "ingest", "tz_known": True}}


def t(at: str, precision: str = "minute", tz: bool = True, clock: str = "source") -> dict:
    return {"at": at, "precision": precision, "clock": clock, "tz_known": tz}


def msg(i: int, session: str, kind: str, text: str, at: str, **extra) -> dict:
    author = {"kind": kind, **({"model": ASSISTANT} if kind == "assistant" else {}),
              **({"ref": extra.pop("ref")} if "ref" in extra else {})}
    return {"schema": "kiln.message/1", "id": f"msg_{session[3:]}_{i}", "person": P, "source": SRC, "session": session,
            "seq": i, "author": author, "time": t(at), "content": [{"type": "text", "text": text, "lang": "en"}],
            "raw": {"sha256": RAW, "pointer": f"conversations/{session}/messages/{i}"}, "consent": CG, **extra}


def session(sid: str, title: str, started: str, first_text: str) -> dict:
    split = split_of(split_key(P, t(started), first_text))
    return {"schema": "kiln.session/1", "id": sid, "person": P, "source": SRC, "title": title, "started": t(started),
            "split": split, "consent": CG}


S1, S2 = "se_volley_june", "se_volley_net_ninjas"
FIRST2 = "The Net Ninjas are doing well, we're 5-2 now."
# The second session's start minute is chosen so that its split is "eval": the example must hold both splits.
MINUTE = next(m for m in range(15, 60) if split_of(split_key(P, t(f"2023-06-30T08:{m:02d}:00-07:00"), FIRST2)) == "eval")
AT2 = f"2023-06-30T08:{MINUTE:02d}:00-07:00"
REPLY2 = "You are on a great run, Ada — five wins from seven."

records = [
    {"schema": "kiln.person/1", "id": P, "created": t("2023-06-01T09:00:00-07:00", clock="ingest"),
     "timezone": "America/Los_Angeles", "locale": "en-US"},
    {"schema": "kiln.consent/1", "id": CG, "person": P, "purposes": ["retrieval", "personal_training", "evaluation"],
     "granted": t("2023-06-01T09:00:00-07:00", clock="ingest"), "terms": {"name": "kiln-personal", "version": "2026-09"}},
    {"schema": "kiln.source/1", "id": SRC, "person": P, "connector": {"name": "chat-export", "version": "0.1.0"},
     "origin": "synthetic", "raw": {"sha256": RAW, "bytes": 48213, "media_type": "application/json"},
     "received": t("2023-07-21T10:00:00-07:00", "second", clock="ingest"), "consent": CG},
    session(S1, "League night", "2023-06-16T19:02:00-07:00", "Our volleyball team is 3-2 so far!"),
    msg(0, S1, "subject", "Our volleyball team is 3-2 so far!", "2023-06-16T19:02:00-07:00"),
    msg(1, S1, "assistant", "Nice start to the season. What's next?", "2023-06-16T19:02:30-07:00"),
    msg(2, S1, "other_person", "Ada, bring the spare ball on Thursday.", "2023-06-16T19:05:00-07:00",
        ref="contact_sam", labels={"third_party": True}),
    msg(3, S1, "subject", "No hamster here, just my cat Luna.", "2023-06-16T19:07:00-07:00"),
    session(S2, "Weekend plans", AT2, FIRST2),
    msg(0, S2, "subject", FIRST2, AT2),
    msg(1, S2, "assistant", REPLY2, AT2),
    {"schema": "kiln.feedback/1", "id": "fb_ada_1", "person": P, "kind": "edit", "target": f"msg_{S2[3:]}_1",
     "time": t(AT2), "consent": CG, "edit": {"before": REPLY2, "after": "Great run — 5-2!"}},
    {"schema": "kiln.assertion/1", "id": "as_ada_record_1", "person": P, "subject": "volleyball_team.record",
     "value": "3-2", "polarity": "positive", "stance": "user_said", "epistemic": "asserted", "cardinality": "one",
     "evidence": [f"msg_{S1[3:]}_0"], "valid_from": t("2023-06-16T19:02:00-07:00"), "valid_to": t(AT2),
     "derived_by": DERIVED},
    {"schema": "kiln.assertion/1", "id": "as_ada_record_2", "person": P, "subject": "volleyball_team.record",
     "value": "5-2", "polarity": "positive", "stance": "user_said", "epistemic": "asserted", "cardinality": "one",
     "evidence": [f"msg_{S2[3:]}_0"], "valid_from": t(AT2), "supersedes": "as_ada_record_1", "derived_by": DERIVED},
    {"schema": "kiln.feedback/1", "id": "fb_ada_2", "person": P, "kind": "confirm", "target": "as_ada_record_2",
     "time": t("2023-07-21T10:10:00-07:00"), "consent": CG},
    {"schema": "kiln.assertion/1", "id": "as_ada_hamster", "person": P, "subject": "pets.hamster", "value": True,
     "polarity": "negative", "stance": "user_said", "epistemic": "asserted", "cardinality": "one",
     "evidence": [f"msg_{S1[3:]}_3"], "derived_by": DERIVED},
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?", default=Path("bundle.jsonl"))
    args = parser.parse_args()
    args.output.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    print(f"wrote {len(records)} records to {args.output} (second session starts at minute {MINUTE}, split eval)")


if __name__ == "__main__":
    main()
