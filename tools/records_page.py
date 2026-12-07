"""Build docs/records.html — the records spec as a page — from the real artifacts, so its numbers cannot drift:
the record table from the schema, the example from the validated bundle, the report by running the validator, and
every rule checked to exist in the validator and in the tests.

    .venv/bin/python tools/records_page.py  # from the repository root; writes kilearn/docs/records.html

The page is built from a source checkout (kilearn/records.py, tests/, docs/), so this is a tool of the checkout, not
part of the kilearn package.
"""

from __future__ import annotations

import html
import json
from dataclasses import asdict
from pathlib import Path

from kilearn import records as kr

ROOT = Path(__file__).resolve().parents[1] / "kilearn"  # the kilearn project: kilearn/records.py, tests/, docs/

BUNDLE = ROOT / "kilearn" / "schemas" / "examples" / "bundle.jsonl"
OUT = ROOT / "docs" / "records.html"

# rule code, what it refuses, why it matters
RULES = [
    ("json.invalid", "a line that is not JSON", "a JSONL line ends at \\n only"),
    ("schema.unknown_type", "a record whose type is not one of the eight", "only registered types cross the boundary"),
    ("schema.invalid", "a record the schema rejects — including any field it does not know",
     "an unknown field is where data silently goes to die"),
    ("ref.other_person", "a reference into another person's data", "one person's upload can never touch another's"),
    ("ref.missing", "a reference that does not resolve", "lineage must be complete for deletion to be real"),
    ("lineage.raw_mismatch", "a message whose raw pointer is not into its own source",
     "every record traces to the bytes it came from"),
    ("governance.stance_evidence", "“the user said” resting on words the user did not write",
     "an assistant's old hallucination must never become a fact about the person"),
    ("supersession.weaker_stance", "an inference, a confirmed inference or someone else's claim superseding what "
     "the person said", "the inverted-guard failure: a model's guess the user nodded at replaces their own words"),
    ("supersession.order", "a newer claim resting on older evidence", "a late import must never supersede a newer fact"),
    ("supersession.two_current", "two current values of a single-valued fact",
     "facts are superseded, never overwritten — many-valued facts (books read) may hold several"),
    ("supersession.cycle", "a supersession chain that loops", "history must have an order"),
    ("supersession.subject", "superseding a fact about something else", "a chain is about one fact"),
    ("tombstone.forbidden_subject", "re-deriving a fact the person deleted",
     "deletion that the next extraction pass undoes is not deletion"),
    ("labels.third_party_unflagged", "another person's words, unlabelled", "they may help retrieval; training shows them only as context, under consent, and never learns them"),
    ("split.mismatch", "a session whose split is not what its content says",
     "held-out data is fixed at ingest; a connector revision cannot move it"),
    ("feedback.not_an_output", "an edit, rating, preference or correction on anything but an assistant's message "
     "(a correction may also target a fact)",
     "an edit is a labelled preference pair"),
    ("feedback.not_a_fact", "a confirm or retract on anything but an assertion", "the person is the oracle for their facts"),
    ("feedback.before_mismatch", "an edit whose “before” is not what the assistant said",
     "a preference pair must be consistent"),
    ("seq.duplicate", "two messages at one position in a session", "order is part of the record"),
    ("id.duplicate", "two records under one id", "an id names exactly one record"),
    ("time.valid_order", "a fact valid until before it began", "validity windows are data"),
    ("time.invalid", "an impossible calendar value or offset in any timestamp",
     "a time that cannot be ordered can neither authorize nor expire anything"),
    ("consent.zone", "a consent granted, expiring or revoked at a time without a known zone",
     "consent is stamped by the system; a zone compared as if UTC can ignore a revocation for up to 14 hours"),
    ("tombstone.target_type", "a tombstone that targets a tombstone",
     "a tombstone is deletion authority; purging it would unmake a deletion"),
    ("dependency.cycle", "a cycle through context, evidence or other dependencies",
     "eligibility and deletion recurse through them; a cycle has no answer"),
    ("purge.type", "a purge receipt whose id and type disagree, or that conflicts with another receipt",
     "a receipt is content-free identity; it must still be the right identity"),
    ("purge.live_target", "a purge receipt for an identity that is present as a live record",
     "an identity recorded as physically purged never returns"),
    ("json.nonfinite", "a number that is NaN or infinite", "JSON has no such numbers; another reader refuses the text"),
    ("json.encoding", "a file that is not valid UTF-8", "bytes that are not text are not records"),
    ("input.invalid", "an upload that is not an iterable of JSON objects", "the validator reports its own input; it never guesses"),
    ("io.read", "a file that cannot be read", "an unreadable upload is a refusal, not an empty one"),
]
PURPOSES = [
    ("retrieval", "consent names it, not revoked or expired; not deleted; not credentials; a fact not retracted"),
    ("evaluation", "the same — the whole history is readable context at evaluation time"),
    ("personal_training", "the same, and never a fact about the person or a held-out session; another person's words only as context, only under a consent with context_from_others, never carrying loss"),
    ("population_training", "nothing raw: personal data never enters a shared model except through an aggregation "
                            "boundary — not yet defined, so today everything is refused"),
]
AVOID = [
    ("Facts about a person in model weights", "on 72 stale-versus-corrected conflicts an adapter returned neither answer "
     "72 times — facts retrieve (DESIGN-SPINE)"),
    ("Chunking at ingest", "the right unit depended on the benchmark — it is a derivation choice, not storage"),
    ("Tokens or loss masks as the stored form", "they belong to a tokenizer; store roles and text, compile later"),
    ("Overwriting facts, or their status", "supersede them; status is derived from the chain"),
    ("A free-form metadata field", "the place data is silently dropped or silently trusted"),
    ("Guessing a missing time zone", "record tz_known: false"),
    ("Native ids as canonical ids", "LongMemEval reuses them across people and within one person"),
    ("One raw file for many people", "deletion must be able to reach one person"),
    ("Memories without evidence", "every assertion names the messages it rests on"),
]
CONTRACT = [
    ("Tokens are compiled, never stored", "the chat codec pinned by sha256, on every derived view and artifact; "
     "rollouts are their own derived record"),
    ("Loss on assistant tokens only", "verified by decoding the masked tokens of every example"),
    ("Train and serve tokenize identically", "token for token, padding side included; every message round-trips"),
    ("Context goes with the output", "or the model learns to answer without reading it"),
    ("Never truncate a target turn", "cut context from the left, or drop the example — counted"),
    ("Count everything", "per person, source and reason, reconciled with the purpose refusals"),
    ("Probes rest on held-out evidence", "or scoring a trained adapter measures memorization"),
]
DECISIONS = [
    ("Minors", "not modelled", "decide v1 scope and consent requirements before accepting records"),
    ("Per-person keys, region, retention clocks", "not modelled — needed before real multi-user data",
     "design storage and artifact lineage around deletion and retention before deployment"),
    ("Deletion SLA", "none stated", "choose a service commitment and measure propagation through artifacts"),
    ("Personal data in population training", "refused entirely", "requires consent, a privacy boundary, and a stream bounded by the deletion SLA"),
    ("Other people's words in personal training", "refused", "retain this restriction until an approved policy specifies permitted uses"),
    ("Evaluation split", "10% of sessions", "evaluate a private tier and date-gated slice; measure leakage and per-person sample size"),
]

def _tool(name: str):
    """A sibling module in tools/ (not a package), loaded once by path."""
    import importlib.util
    import sys

    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module  # before executing it: its dataclasses look their module up
        spec.loader.exec_module(module)
    return sys.modules[name]


def check_rules(root: Path = ROOT) -> None:
    """Every rule code the validator can emit is on the page, and every rule on the page exists in the validator and
    is named by a test (any test file: the lifecycle and connector tests own some rules)."""
    import re

    root = Path(root)
    if not (root / "tests").is_dir():
        raise SystemExit(f"{root} is not a source checkout (no tests/); pass the checkout as root")
    code = (root / "kilearn" / "records.py").read_text(encoding="utf-8")
    tests = "\n".join(p.read_text(encoding="utf-8") for p in sorted((root / "tests").glob("test_*.py")))
    emitted = {c for c in re.findall(r'"([a-z_]+\.[a-z_]+)"', code) if not c.startswith("purpose.")}
    missing = emitted - {r for r, *_ in RULES}
    if missing:
        raise SystemExit(f"the validator emits {sorted(missing)} but the page does not list them")
    for rule, *_ in RULES:
        if f'"{rule}"' not in code and rule != "schema.invalid":
            raise SystemExit(f"rule {rule} is on the page but not in kilearn/records.py")
        if f'"{rule}"' not in tests and rule != "json.invalid":
            raise SystemExit(f"rule {rule} is on the page but no test names it")


def record_mutations() -> int:
    return sum(label.startswith("records:") for label, *_ in _tool("mutation_check").MUTATIONS)


def records_table() -> str:
    rows = []
    for name in kr.TYPES.values():
        d = kr.SCHEMA["$defs"][name]
        req = [f for f in d["required"] if f not in ("schema", "id")]
        opt = [f for f in d["properties"] if f not in d["required"]]
        rows.append(f"<tr><td><code>{name}</code></td><td>{html.escape(d.get('description', ''))}</td>"
                    f"<td>{', '.join(f'<code>{f}</code>' for f in req)}</td>"
                    f"<td class='muted'>{', '.join(f'<code>{f}</code>' for f in opt) or '—'}</td></tr>")
    return "\n".join(rows)


def pretty(record: dict) -> str:
    """One top-level field a line; nested values compact — readable, and still exactly the record."""
    lines = [f'  "{k}": {json.dumps(v, ensure_ascii=False, separators=(", ", ": "))}' for k, v in record.items()]
    return html.escape("{\n" + ",\n".join(lines) + "\n}")


def main(out: Path | None = None, root: Path = ROOT) -> None:
    root = Path(root)
    check_rules(root)
    bundle_path = root / "kilearn" / "schemas" / "examples" / "bundle.jsonl"
    bundle = [json.loads(line) for line in bundle_path.read_text(encoding="utf-8").split("\n") if line.strip()]
    report = kr.validate(bundle)
    if not report.ok:
        raise SystemExit(f"the example upload is invalid: {report.problems[:3]}")
    usable, refused = kr.usable_for(bundle, "personal_training")
    pick = lambda rid: next(r for r in bundle if r["id"] == rid)
    examples = [
        ("A message — one verbatim turn, its lineage, its consent", pick("msg_volley_june_0")),
        ("Another person's words — labelled; context at most, never a target", pick("msg_volley_june_2")),
        ("Feedback — the person's edit, a preference pair for free", pick("fb_ada_1")),
        ("Feedback on a fact — the person confirms what is held about them", pick("fb_ada_2")),
        ("An assertion, derived — superseding the older one", pick("as_ada_record_2")),
        ("A negative — “no hamster” is a claim, “never mentioned” is not", pick("as_ada_hamster")),
    ]
    rule_rows = "\n".join(f"<tr><td><code>{r}</code></td><td>{html.escape(what)}</td><td class='muted'>{html.escape(why)}</td></tr>"
                          for r, what, why in RULES)
    purpose_rows = "\n".join(f"<tr><td><code>{p}</code></td><td>{html.escape(rule)}</td></tr>" for p, rule in PURPOSES)
    contract_rows = "\n".join(f"<tr><td><b>{html.escape(a)}</b></td><td class='muted'>{html.escape(b)}</td></tr>"
                              for a, b in CONTRACT)
    decision_rows = "\n".join(f"<tr><td><b>{html.escape(a)}</b></td><td>{html.escape(b)}</td><td class='muted'>"
                              f"{html.escape(c)}</td></tr>" for a, b, c in DECISIONS)
    avoid_rows = "\n".join(f"<li><b>{html.escape(a)}</b> — {html.escape(b)}</li>" for a, b in AVOID)
    example_html = "\n".join(f"<figure><figcaption>{html.escape(t)}</figcaption><pre>{pretty(r)}</pre></figure>"
                             for t, r in examples)
    report_json = pretty({"ok": report.ok, **asdict(report)})
    refusal = next(p for p in refused)

    page = TEMPLATE.format(
        css=CSS, records=records_table(), rules=rule_rows, purposes=purpose_rows, avoid=avoid_rows,
        contract=contract_rows, decisions=decision_rows,
        examples=example_html, report=report_json, n_types=len(kr.TYPES), n_rules=len(RULES), n_extra=len(RULES) - 3,
        usable=len(usable), refused=len(refused), refusal=html.escape(f"{refusal.record}: {refusal.detail}"),
        n_record_mutations=record_mutations(),
        eval_percent=kr.EVAL_PERCENT,
    )
    target = Path(out) if out is not None else root / "docs" / "records.html"
    target.write_text(page, encoding="utf-8")
    print(f"wrote {target}")


CSS = """
@page { size: letter portrait; margin: 0.5in; }
:root { color-scheme: light; --bg: #fcfcfb; --fg: #0b0b0b; --fg2: #52514e; --muted: #898781; --line: #e1e0d9;
  --axis: #c3c2b7; --card: rgba(11,11,11,0.035); --accent: #2a78d6; --code: #f1f0ec; }
@media (prefers-color-scheme: dark) { :root:where(:not([data-theme="light"])) { color-scheme: dark; --bg: #1a1a19;
  --fg: #fff; --fg2: #c3c2b7; --muted: #898781; --line: #2c2c2a; --axis: #383835; --card: rgba(255,255,255,0.04);
  --accent: #3987e5; --code: #232322; } }
html, body { margin: 0; background: var(--bg); color: var(--fg); }
body { font: 14px/1.5 system-ui, "Segoe UI", Helvetica, Arial, sans-serif;
  -webkit-print-color-adjust: exact; print-color-adjust: exact; }
.wrap { max-width: 980px; margin: 0 auto; padding: 30px 28px 48px; }
h1 { font-size: 24px; margin: 0 0 4px; letter-spacing: -0.01em; }
h2 { font-size: 16px; margin: 30px 0 10px; }
.sub { color: var(--fg2); margin: 0 0 18px; }
.thesis { border-left: 3px solid var(--accent); padding: 4px 0 4px 14px; font-size: 15.5px; margin: 0 0 22px; }
code, pre { font: 12.3px/1.45 ui-monospace, SFMono-Regular, Menlo, monospace; }
code { background: var(--code); padding: 1px 4px; border-radius: 4px; }
.layers { display: grid; grid-template-columns: 1fr auto 1fr auto 1fr; align-items: stretch; gap: 8px; }
.layer { border: 1px solid var(--line); border-radius: 10px; padding: 12px 14px; background: var(--card); }
.layer h3 { margin: 0 0 4px; font-size: 14px; } .layer p { margin: 0; font-size: 12.8px; color: var(--fg2); }
.arrow { align-self: center; color: var(--muted); font-size: 20px; }
table { width: 100%; border-collapse: collapse; font-size: 12.8px; }
th { text-align: left; font-size: 10.5px; text-transform: uppercase; letter-spacing: .05em; color: var(--fg2);
  font-weight: 600; border-bottom: 1px solid var(--axis); padding: 0 10px 6px 0; }
td { padding: 7px 10px 7px 0; border-bottom: 1px solid var(--line); vertical-align: top; }
.muted { color: var(--fg2); }
.tiles { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; }
.tile { border: 1px solid var(--line); border-radius: 8px; padding: 10px 12px; }
.tile .v { font-size: 22px; font-weight: 650; font-variant-numeric: tabular-nums; }
.tile .k { font-size: 11px; text-transform: uppercase; letter-spacing: .05em; color: var(--fg2); }
.tile .n { font-size: 12px; color: var(--fg2); }
.examples { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
figure { margin: 0; border: 1px solid var(--line); border-radius: 8px; overflow: hidden; break-inside: avoid; }
figcaption { font-size: 12.5px; font-weight: 600; padding: 8px 12px; border-bottom: 1px solid var(--line); }
pre { margin: 0; padding: 10px 12px; background: var(--code); white-space: pre-wrap; overflow-wrap: anywhere; }
.two { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }
ul.avoid { margin: 0; padding-left: 18px; } ul.avoid li { margin: 0 0 5px; font-size: 13px; }
.lesson { border: 1px solid var(--line); border-radius: 8px; padding: 10px 14px; margin-top: 10px; font-size: 13px; }
.lesson b { color: var(--fg); }
.note { font-size: 12.5px; color: var(--fg2); }
@media print { :root { --bg: #fff; } .wrap { padding: 0; } h2 { break-after: avoid; } tr, .layers, .tiles { break-inside: avoid; } }
@media screen and (max-width: 760px) { .layers { grid-template-columns: 1fr; } .arrow { display: none; }
  .tiles, .examples, .two { grid-template-columns: 1fr 1fr; } }
"""

TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>kilearn — records: the data people provide</title><style>{css}</style></head>
<body><div class="wrap">

<h1>Records — the data people provide</h1>
<p class="sub">kilearn spec F10 · schema <code>kilearn/schemas/records.schema.json</code> · validator <code>kilearn/records.py</code> ·
generated by <code>tools/records_page.py</code> from the schema and the validated example.</p>

<p class="thesis"><b>Store what people give exactly as given. Normalize it into one small model of who said what,
when, how, under what consent. Derive everything else — indexes, memories, training data, probes — as views that
remember what they came from. Facts about a person retrieve; they never train.</b></p>

<h2>Three layers</h2>
<div class="layers">
  <div class="layer"><h3>1 · Raw</h3><p>The upload exactly as delivered. Immutable and content-hashed — what
    reprocessing reads when a connector improves, and what deletion targets.</p></div>
  <div class="arrow">→</div>
  <div class="layer"><h3>2 · Canonical</h3><p>{n_types} record types. Strict schema, unknown fields refused, lossless for
    text, never chunked. Connectors map each source format here.</p></div>
  <div class="arrow">→</div>
  <div class="layer"><h3>3 · Derived</h3><p>Retrieval index, assertions, digests, training examples, probes. Each names
    the records and the code or model it came from — rebuildable, destroyable.</p></div>
</div>

<h2>The record types</h2>
<table><thead><tr><th>Type</th><th>What it is</th><th>Required</th><th>Optional</th></tr></thead>
<tbody>{records}</tbody></table>
<p class="note">One JSON object per line; <code>schema</code> names the type (<code>kiln.message/1</code>). Ids are typed
by prefix — <code>p_ src_ cg_ se_ msg_ fb_ as_ ts_</code> — so a reference to the wrong kind of record fails the schema.
A time is <code>{{at, precision, clock, tz_known}}</code>: with a known zone <code>at</code> carries its offset; without,
it is the source's local time, and the uncertainty is recorded rather than guessed.</p>

<h2>What an upload looks like</h2>
<div class="examples">{examples}</div>
<p class="note">From <code>kilearn/schemas/examples/bundle.jsonl</code>: one person, two sessions, a third party's message,
an edit, the person confirming a fact, a supersession chain (3-2 → 5-2) and a negative. Whether a fact is current is
derived from the chain, never stored. The page is only built if the example validates.</p>

<h2>What the validator refuses — {n_rules} rule codes</h2>
<table><thead><tr><th>Rule</th><th>Refuses</th><th>Why</th></tr></thead><tbody>{rules}</tbody></table>
<p class="note"><code>json.invalid</code>, <code>schema.unknown_type</code> and <code>schema.invalid</code> are one record
at a time; the other {n_extra} span records, which a schema cannot express. Each rule has a negative control in
<code>tests/test_records.py</code> that breaks exactly that rule and must be refused with its code, and
{n_record_mutations} mutations in <code>tools/mutation_check.py</code> delete or invert a records rule in a copy of
the code and require a test to fail. One survived on first run — an evaluation-split leak — because the example had no
evaluation session; it now has one, and the test asserts both splits are present. Purpose refusals carry the code
<code>purpose.&lt;purpose&gt;</code>.</p>

<h2>Purposes under kilearn's default policy — checked every time something is derived</h2>
<div class="two">
<table><thead><tr><th>Purpose</th><th>A record is usable only if</th></tr></thead><tbody>{purposes}</tbody></table>
<div><p class="note" style="margin-top:0"><code>kilearn.records.usable_for(records, purpose, policy=None)</code> returns
the usable records and every refusal with its reason — nothing is dropped silently. The purposes and what each may use
are a policy the caller supplies (<code>kilearn.records.Policy</code>); with none, kilearn's default policy decides as this
table says. Deletion, consent that does not name the purpose or has ended, credentials and held-out sessions for
training are refused under any policy. For the example, personal training may use
<b>{usable}</b> records and refuses <b>{refused}</b>, e.g. <code>{refusal}</code>.</p>
<p class="note">A <code>tombstone</code> deletes its targets <b>and everything that depends on them</b>: a person's
records; everything under a consent, source or session; a message's feedback and every assertion resting on it. It
may forbid a fact from being extracted again, and it outlives its targets once they are purged. A superseded fact
stays retrievable — its history answers "what did I say before?" — while a retracted or hypothetical one does not. The evaluation split holds {eval_percent}% of sessions out of <i>training</i>, chosen at ingest
from their content, so it cannot drift; at evaluation time the whole history is still readable.</p></div>
</div>

<h2>Validating an upload</h2>
<pre>python -m kilearn.records validate upload.jsonl            # a report; exit 1 if anything is refused
python -m kilearn.records usable upload.jsonl --purpose personal_training</pre>
<p class="note">The report for the example upload:</p>
<pre>{report}</pre>

<h2>The derivation contract — for the training compiler</h2>
<table><thead><tr><th>Rule</th><th>How it is kept</th></tr></thead><tbody>{contract}</tbody></table>
<p class="note">Each rule has an incident behind it. The compiler, <code>kilearn.compile</code>, is built from
them.</p>

<h2>Decisions that are not engineering's to make</h2>
<table><thead><tr><th>Decision</th><th>Today</th><th>Required decision or measurement</th></tr></thead><tbody>{decisions}</tbody></table>

<h2>What not to do</h2>
<ul class="avoid">{avoid}</ul>

<h2>Not yet</h2>
<p class="note">Documents, email and calendar connectors; attachments beyond a hash; identity resolution (derived);
the training-API task payloads (D2) and their dry-run compiler — and the connector for the first real corpus.</p>

</div></body></html>
"""

if __name__ == "__main__":
    main()
