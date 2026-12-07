"""The compiler: from validated, purpose-filtered records to content-addressed token shards (spec F5).

A pure function of its inputs: the same records, codec, spec and `now` give the same shard digests on any machine.
Every candidate ends in exactly one bucket — accepted, or dropped with one reason — and the counts reconcile with the
purpose refusals, so an unexplained drop fails the derivation. Loss falls on the target role's tokens only, and the
compiler decodes the masked tokens of every example to prove it.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Mapping

import torch
from safetensors.torch import save_file

from kilearn import checkpoint as ck
from kilearn import manifest as mf
from kilearn import records as kr
from kilearn.codec import Codec, CodecError, Rendered, Turn

__all__ = ["CompileError", "CompileSpec", "DROPS", "compile", "read"]


SCHEMA = "kiln.compiled/2"  # 2: the consent each split rests on, and the records it was compiled from
VERSION = "kiln.compile/2"  # 2: windows of whole exchanges; a target trains only with its complete lead-in
MANIFEST_FILE = "kiln_compiled.json"
SELECTION_FILE = "kiln_selection.json"  # the record ids each split was compiled from, rechecked when it is read
TARGET = "assistant"  # version 1 compiles the assistant role only (F5, decision 2)
PURPOSES = ("retrieval", "evaluation", "personal_training", "population_training")  # kilearn's default policy's
TRAINING_SHARD, EVALUATION_SHARD = "shard", "eval"
# Every way a candidate example can be dropped. A drop under any other name fails the compilation: the counts must
# reconcile (F5 rule 10). `target.none` counts sessions, not examples, and is reported beside the drops.
DROPS = ("target.too_long", "target.orphaned", "context.too_long", "lead_in.incomplete", "duplicate.within_person",
         "contaminated.eval", "roundtrip.failed", "render.failed", "boundary.unstable", "turn.unlocated",
         "content.attachment", "text.control_token")
# The codec's refusals of one turn: the turn is removed and counted, and the session is cut where it was.
TURN_REFUSALS = ("render.failed", "boundary.unstable", "turn.unlocated", "text.control_token")


class CompileError(ValueError):
    def __init__(self, code: str, detail: str):
        self.code = code
        super().__init__(f"{code}: {detail}")


@dataclass(frozen=True)
class CompileSpec:
    """What a compilation is, as data (D2): registered in kilearn/spec.py, so a request can name one without code."""

    purpose: str
    seq_len: int
    seed: int = 0
    dropout: float | None = None  # the rate at which each context line is omitted, decided per (seed, record id)
    mixture: tuple[tuple[str, float], ...] | None = None  # declared share per source id; realised shares are asserted
    mixture_tolerance: float = 0.05
    empty_sources: tuple[str, ...] = ()  # sources declared allowed to contribute nothing
    shard_rows: int = 1024
    target: str = TARGET
    policy: kr.Policy | None = None  # the purposes and what each may use; None is kilearn's default policy

    def __post_init__(self):
        policy = kr.as_policy(self.policy)  # a Policy or None; anything else is refused
        declared = PURPOSES if policy == kr.DEFAULT_POLICY else policy.names
        if self.purpose not in declared:  # a purpose the policy does not declare
            raise ValueError(f"purpose must be one of {declared}, got {self.purpose!r}")
        if type(self.seq_len) is not int or self.seq_len < 2:
            raise ValueError("seq_len must be an integer of at least 2")
        if type(self.seed) is not int:
            raise ValueError("seed must be an integer")
        if self.dropout is not None and not (isinstance(self.dropout, (int, float)) and 0 <= self.dropout < 1):
            raise ValueError("dropout must be a rate in [0, 1) or None")
        if self.mixture is not None:
            shares = dict(self.mixture)
            if len(shares) != len(self.mixture) or any(not isinstance(v, (int, float)) or v < 0 for v in shares.values()):
                raise ValueError("mixture names each source once with a nonnegative share")
            if abs(sum(shares.values()) - 1.0) > 1e-9:
                raise ValueError("mixture shares must sum to 1")
        if not 0 <= self.mixture_tolerance < 1:
            raise ValueError("mixture_tolerance must be in [0, 1)")
        if type(self.shard_rows) is not int or self.shard_rows < 1:
            raise ValueError("shard_rows must be a positive integer")
        if self.target != TARGET:
            raise ValueError(f"version 1 compiles the {TARGET!r} role only; another target role is a spec change")


@dataclass
class _Example:
    person: str
    session: str
    source: str
    window: int
    targets: list[str]  # message ids whose tokens carry loss
    keys: list[str]  # the normalised text of each target, for dedup and decontamination
    ids: list[int]
    loss: list[bool]
    dropped_context: list[str]
    records: list[str]  # every record rendered into the example: its messages and their context records
    turns: list[Turn]  # what was rendered, and its segments: for the serving check, never written
    segments: list


@dataclass
class _Entry:
    """One turn of a session as the compiler sees it: a message, or the context turn before one. A removed turn keeps
    its place, so that nothing is compiled across the gap it leaves: refused for the purpose by usable_for
    (`removed` is "purpose", reported beside the counts), or by the compiler or the codec under a code in DROPS."""

    role: str  # a record author kind, or "context"
    text: str | None  # None for an attachment, which version 1 does not compile
    owner: str | None  # the message behind the turn; None for a context turn
    records: tuple[str, ...]  # the records the turn renders
    removed: str | None = None


def _normalise(text: str) -> str:
    """The dedup key only — never applied to compiled text (F5 rule 5)."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip().casefold()


def _drops(seed: int, record_id: str, rate: float) -> bool:
    digest = hashlib.sha256(f"{seed}:{record_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2 ** 64 < rate


def _content_text(message: dict) -> str | None:
    """A message's text when every part of it is text; None when it holds an attachment. Flattened, an image between
    two texts vanished, an image before the text unlocated the question, and a PDF the assistant sent was trained as
    words it wrote — uncounted. Version 1 compiles text only."""
    if any(part.get("type") != "text" for part in message["content"]):
        return None
    return kr.text_of(message)


def _context_line(record: dict) -> str | None:
    kind = kr.TYPES[record["schema"]]
    if kind == "assertion":
        value = record["value"]
        sign = " (negative)" if record.get("polarity") == "negative" else ""
        return f"- {record['subject']}: {value}{sign}"
    if kind == "message":
        text = _content_text(record)
        return None if text is None else f"- {record['author']['kind']}: {text}"
    raise CompileError("context.kind", f"a {kind} record cannot be rendered as context")


def _checked(codec: Codec, entry: _Entry, counts: Counter) -> _Entry:
    """Remove, and count once, a turn whose text cannot be compiled as it is: an attachment, a text the tokenizer
    cannot give back (F5 rule 4), or one that would become the template's control tokens."""
    if entry.text is None:
        entry.removed = "content.attachment"
    elif not codec.roundtrips(entry.text):
        entry.removed = "roundtrip.failed"
    elif codec.control_tokens(entry.text):
        entry.removed = "text.control_token"
    if entry.removed:
        counts[entry.removed] += 1
    return entry


def _entries(codec: Codec, messages: list[dict], usable: set[str], by_id: Mapping[str, dict], spec: CompileSpec,
             counts: Counter) -> tuple[list[_Entry], list[str]]:
    """The turns of one session in order — every message it holds, usable or not — with a context turn before any
    message that carries context. Returns them and the context record ids dropped by dropout."""
    entries, dropped = [], []
    for message in messages:
        if message["id"] not in usable:  # refused by usable_for: a gap, not a turn to splice around
            entries.append(_Entry(message["author"]["kind"], None, message["id"], (message["id"],), "purpose"))
            continue
        lines, shown = [], []
        for rid in message.get("context") or []:
            if spec.dropout is not None and _drops(spec.seed, rid, spec.dropout):
                dropped.append(rid)
                continue
            lines.append(_context_line(by_id[rid]))
            shown.append(rid)
        if lines:
            text = None if None in lines else "What is known:\n" + "\n".join(lines)
            entries.append(_checked(codec, _Entry("context", text, None, tuple(shown)), counts))
        entries.append(_checked(codec, _Entry(message["author"]["kind"], _content_text(message), message["id"],
                                              (message["id"],)), counts))
    return entries, dropped


def _windows(codec: Codec, entries: list[_Entry], spec: CompileSpec, counts: Counter) -> list[tuple[Rendered, list[int]]]:
    """Consecutive windows of at most seq_len tokens made of whole exchanges — the turns since the previous target
    (its lead-in), then the target — each rendered as its own conversation.

    A target trains only after its complete lead-in. An exchange that lost a turn of its lead-in is dropped
    (`lead_in.incomplete`), and no window spans a removed turn. A window opens only on an exchange whose lead-in holds
    a user turn; a target with no lead-in of its own follows the exchange before it in the same window, or is dropped
    (`target.orphaned`). An exchange that does not fit after the window opens the next one; one that does not fit
    alone is dropped: `target.orphaned` when its lead-in alone is over the budget (each lead-in turn over it alone is
    also counted, `context.too_long`), `target.too_long` otherwise. A turn the codec refuses is removed and counted
    under its code. Turns after a session's last target answer nothing and are never compiled.
    """
    out: list[tuple[Rendered, list[int]]] = []
    window: list[int] = []
    rendered: Rendered | None = None

    def close() -> None:
        nonlocal window, rendered
        if window:
            out.append((rendered, window))
        window, rendered = [], None

    def render(indexes: list[int]) -> Rendered:
        return codec.render([Turn(entries[k].role, entries[k].text) for k in indexes], target=spec.target)

    def size(indexes: list[int]) -> int | None:
        try:
            return len(render(indexes).ids)
        except CodecError as error:
            if error.code not in TURN_REFUSALS:
                raise
            return None

    def refused(prefix: list[int], unit: list[int], error: CodecError) -> tuple[int, str]:
        """The first turn of `unit` the codec refuses after `prefix`, and the code it refuses it under."""
        for j in range(len(unit)):
            try:
                render(prefix + unit[:j + 1])
            except CodecError as inner:
                if inner.code not in TURN_REFUSALS:
                    raise
                return unit[j], inner.code
        raise error

    lead: list[int] = []
    for k, entry in enumerate(entries):
        if entry.role != spec.target:
            lead.append(k)
            continue
        unit, lead = lead + [k], []
        if entry.removed:  # the target itself is gone, counted where it was removed
            close()
            continue
        if any(entries[j].removed for j in unit[:-1]):
            counts["lead_in.incomplete"] += 1
            close()
            continue
        opens = any(codec.options["roles"].get(entries[j].role) == "user" for j in unit[:-1])
        while True:
            if not window and not opens:  # no user turn of its own, and no exchange before it to follow
                counts["target.orphaned"] += 1
                break
            try:
                candidate = render(window + unit)
            except CodecError as error:
                if error.code not in TURN_REFUSALS:
                    raise
                if window and opens:  # it may open the next window instead
                    close()
                    continue
                at, code = refused(window, unit, error)
                entries[at].removed = code
                counts[code] += 1
                if at != k:
                    counts["lead_in.incomplete"] += 1
                close()
                break
            if len(candidate.ids) > spec.seq_len:
                if window and opens:  # the exchange opens the next window
                    close()
                    continue
                if window:  # a target without a lead-in of its own that does not fit after the one it follows
                    counts["target.orphaned"] += 1
                    close()
                    break
                lead_in = unit[:-1]
                lead_size = size(lead_in)
                if lead_size is not None and lead_size > spec.seq_len:
                    counts["context.too_long"] += sum(1 for j in lead_in if (size([j]) or 0) > spec.seq_len)
                    counts["target.orphaned"] += 1
                else:
                    counts["target.too_long"] += 1
                break
            window, rendered = window + unit, candidate
            break
    close()
    return out


def _session_examples(codec: Codec, person: str, session: str, source: str, messages: list[dict], usable: set[str],
                      by_id: Mapping[str, dict], spec: CompileSpec, counts: Counter) -> list[_Example]:
    if not any(m["id"] in usable and m["author"]["kind"] == spec.target for m in messages):
        counts["target.none"] += 1
        return []
    entries, dropped = _entries(codec, messages, usable, by_id, spec, counts)
    examples = []
    for window, (rendered, indexes) in enumerate(_windows(codec, entries, spec, counts)):
        loss = [False] * len(rendered.ids)
        targets, keys, records = [], [], set()
        for segment, k in zip(rendered.segments, indexes):  # segments and the window's turns correspond
            records.update(entries[k].records)
            if segment.loss is None:
                continue
            a, b = segment.loss
            if not 0 <= a < b <= len(rendered.ids):
                raise CompileError("mask.mismatch", f"example {session}/{window}: a loss span lies outside the example")
            for t in range(a, b):
                loss[t] = True
            targets.append(entries[k].owner)
            keys.append(_normalise(kr.text_of(by_id[entries[k].owner])))
        examples.append(_Example(person, session, source, window, targets, keys, rendered.ids, loss, list(dropped),
                                 sorted(records), [Turn(entries[k].role, entries[k].text) for k in indexes],
                                 rendered.segments))
    return examples


def _verify_masks(codec: Codec, examples: list[_Example], by_id: Mapping[str, dict]) -> None:
    """Decode the loss-masked tokens of every example: they equal each target's text plus the end of turn, in order.
    This is the independent proof of F5 rule 3; the compilation fails on the first disagreement. Another person's
    words (a message labelled `third_party`) may be in the example as context, never among its targets."""
    eot = codec.end_of_turn(codec.options["roles"][TARGET])
    for example in examples:
        for mid in example.targets:
            if by_id[mid].get("labels", {}).get("third_party"):
                raise CompileError("mask.third_party", f"example {example.session}/{example.window}: loss would fall on "
                                                       f"another person's words ({mid})")
        masked = [i for i, t in zip(example.ids, example.loss) if t]
        expected = "".join(kr.text_of(by_id[mid]) + eot for mid in example.targets)
        if codec.decode(masked) != expected:
            raise CompileError("mask.mismatch", f"example {example.session}/{example.window}: the masked tokens do not decode to the target text")


def _verify_serving(codec: Codec, examples: list[_Example]) -> None:
    """For every target of every example, what a serving engine sends before it — the turns before it rendered with
    the generation prompt — is exactly what the example holds before it (F5 rule 4). The codec's load probe
    refuses a configuration that fails this on its own conversation; here every example is proved, and the compilation
    fails on the first disagreement."""
    for example in examples:
        try:
            codec.check_serving(example.turns, Rendered(example.ids, example.segments, ""))
        except CodecError as error:
            raise CompileError("serving.mismatch", f"example {example.session}/{example.window}: {error}") from None


def _pad(rows: list[list], fill, dtype) -> torch.Tensor:
    width = max(len(r) for r in rows)
    out = torch.full((len(rows), width), fill, dtype=dtype)
    for i, r in enumerate(rows):
        out[i, : len(r)] = torch.tensor(r, dtype=dtype)
    return out


def compile(records: Iterable[dict], codec: Codec, spec: CompileSpec, out_dir: str | Path, *,
            now: datetime | None = None) -> dict:
    """Compile `records` for `spec.purpose` through `codec` into `out_dir`: shards, sidecars, and kiln_compiled.json,
    written last. Returns the manifest. The evaluation split is compiled beside the training set, never into it,
    selected under the policy's evaluation purpose. Both are selected under `spec.policy` (kilearn's default for None),
    and a policy other than the default is recorded beside the purposes (`selection.policy`)."""
    records = list(records)
    now = now or datetime.now(timezone.utc)
    policy = kr.as_policy(spec.policy)
    usable, refused = kr.usable_for(records, spec.purpose, now, policy=policy)  # validates first; refuses an invalid upload
    evaluation_usable, _ = kr.usable_for(records, policy.evaluation, now, policy=policy)
    by_id = {r["id"]: r for r in records}
    sessions = {r["id"]: r for r in records if kr.TYPES[r["schema"]] == "session"}

    def grouped(messages: Iterable[dict]) -> dict[str, list[dict]]:
        by_session = defaultdict(list)
        for m in messages:
            if kr.TYPES[m["schema"]] == "message":
                by_session[m["session"]].append(m)
        return {sid: sorted(ms, key=lambda m: m["seq"]) for sid, ms in sorted(by_session.items())}

    # A session's examples are built from every message it holds, so that a turn usable_for refused leaves a gap
    # instead of joining the turns on either side; a session is compiled when any of it is usable.
    every = grouped(records)
    ids = {"training": {r["id"] for r in usable}, "evaluation": {r["id"] for r in evaluation_usable}}
    training = {sid: ms for sid, ms in every.items()
                if sessions[sid]["split"] == "train" and any(m["id"] in ids["training"] for m in ms)}
    evaluation = {sid: ms for sid, ms in every.items()
                  if sessions[sid]["split"] == "eval" and any(m["id"] in ids["evaluation"] for m in ms)}
    source_of = {sid: next(m for m in ms if m["id"] in ids[name])["source"]  # the first usable message's, as before
                 for name, group in (("training", training), ("evaluation", evaluation)) for sid, ms in group.items()}
    counts: Counter = Counter()
    candidates_per_source: Counter = Counter()
    sets = {}
    for name, group in (("training", training), ("evaluation", evaluation)):
        examples = []
        for sid, messages in group.items():
            session = sessions[sid]
            produced = _session_examples(codec, session["person"], sid, source_of[sid], messages, ids[name], by_id, spec,
                                         counts)
            if name == "training":
                candidates_per_source[source_of[sid]] += len(produced)
            examples.extend(produced)
        sets[name] = examples
    # Dedup within a person (training and evaluation alike), then decontaminate training against evaluation.
    for name, examples in sets.items():
        seen, kept = set(), []
        for e in sorted(examples, key=lambda e: (e.person, e.session, e.window)):
            key = (e.person, tuple(e.keys))
            if key in seen:
                counts["duplicate.within_person"] += 1
                continue
            seen.add(key)
            kept.append(e)
        sets[name] = kept
    held_out = {k for e in sets["evaluation"] for k in e.keys}
    clean = []
    for e in sets["training"]:
        if any(k in held_out for k in e.keys):
            counts["contaminated.eval"] += 1
        else:
            clean.append(e)
    sets["training"] = clean
    for examples in sets.values():
        _verify_masks(codec, examples, by_id)
        _verify_serving(codec, examples)

    # Sentinels and mixtures, over the training set.
    per_source: dict[str, dict] = {}
    for sid in training:
        src = source_of[sid]
        per_source.setdefault(src, {"accepted": 0, "candidates": candidates_per_source[src], "sentinel": candidates_per_source[src] > 0})
    for e in sets["training"]:
        per_source[e.source]["accepted"] += 1
    empty = sorted(src for src, v in per_source.items() if not v["sentinel"] and src not in spec.empty_sources)
    if empty:
        raise CompileError("source.empty", f"sources contributed no example and were not declared empty: {empty}")
    declared = dict(spec.mixture) if spec.mixture else None
    total = sum(v["accepted"] for v in per_source.values())
    for src, v in per_source.items():
        v["declared_share"] = declared.get(src) if declared else None
        v["realised_share"] = v["accepted"] / total if total else 0.0
    if declared is not None:
        unknown = sorted(set(declared) - set(per_source)) + sorted(set(per_source) - set(declared))
        if unknown:
            raise CompileError("mixture.unrealised", f"mixture names sources the selection does not have, or misses some: {unknown}")
        off = {src: (v["declared_share"], v["realised_share"]) for src, v in per_source.items()
               if abs(v["declared_share"] - v["realised_share"]) > spec.mixture_tolerance}
        if off:
            raise CompileError("mixture.unrealised", f"realised shares differ from the declared ones beyond {spec.mixture_tolerance}: {off}")

    accepted = {name: len(examples) for name, examples in sets.items()}
    dropped = {k: v for k, v in sorted(counts.items()) if k != "target.none"}
    if unexplained := sorted(set(dropped) - set(DROPS)):
        raise CompileError("counts.unreconciled", f"examples were dropped under names the manifest cannot account for: {unexplained}")
    candidates = accepted["training"] + accepted["evaluation"] + sum(counts[c] for c in DROPS)
    versions = {"compiler": VERSION, "codec": codec.chat_codec_sha256}
    selection = {
        "purpose": spec.purpose, "now": now.isoformat(),
        # The purpose each split was selected under: a reader declares the purpose it reads for, and the stream refuses
        # any other. The evaluation split is selected under the evaluation purpose, as it always was.
        "purposes": {"training": spec.purpose, "evaluation": policy.evaluation},
        "training": kr.selection_digest(usable, records, spec.purpose, now, versions, policy=policy),
        "evaluation": kr.selection_digest(evaluation_usable, records, policy.evaluation, now, versions, policy=policy),
        "refused_by_purpose": dict(Counter(p.rule for p in refused)),
    }
    if policy != kr.DEFAULT_POLICY:  # the policy that selected both splits; the default records nothing, as before
        selection["policy"] = policy.describe()
    # What each split may be read under, and until when: the records compiled into it, rechecked against the current
    # records when it is read, and the earliest end of a consent behind them.
    selected = {name: sorted({rid for e in examples for rid in e.records}) for name, examples in sets.items()}
    ends = {name: kr.consent_ends(chosen, records) for name, chosen in selected.items()}
    selection["valid_until"] = {name: end.astimezone(timezone.utc).isoformat() if end else None
                                for name, end in ends.items()}

    def write(tmp: Path) -> dict:
        shards, sidecars = {"training": [], "evaluation": []}, {}
        for name, prefix in (("training", TRAINING_SHARD), ("evaluation", EVALUATION_SHARD)):
            examples = sorted(sets[name], key=lambda e: (e.person, e.session, e.window))
            for index in range(0, len(examples), spec.shard_rows):
                chunk = examples[index: index + spec.shard_rows]
                file, sidecar = f"{prefix}-{index // spec.shard_rows:05d}.safetensors", f"{prefix}-{index // spec.shard_rows:05d}.json"
                save_file({"input_ids": _pad([e.ids for e in chunk], 0, torch.int32),
                           "loss_mask": _pad([e.loss for e in chunk], False, torch.bool),
                           "lengths": torch.tensor([len(e.ids) for e in chunk], dtype=torch.int32)}, str(tmp / file))
                rows = [{"person": e.person, "session": e.session, "source": e.source, "window": e.window,
                         "targets": e.targets, "dropped_context": e.dropped_context} for e in chunk]
                (tmp / sidecar).write_text(json.dumps(rows, indent=0, ensure_ascii=False), encoding="utf-8")
                shards[name].append({"file": file, **mf.file_entry(tmp / file), "examples": len(chunk),
                                     "tokens": sum(len(e.ids) for e in chunk), "target_tokens": sum(sum(e.loss) for e in chunk)})
                sidecars[sidecar] = mf.file_entry(tmp / sidecar)
        (tmp / SELECTION_FILE).write_text(json.dumps(selected, indent=0, ensure_ascii=False), encoding="utf-8")
        manifest = {
            "schema": SCHEMA,
            "codec": {**codec.identity, "options": codec.options},
            "compiler": {"version": VERSION, "seq_len": spec.seq_len, "seed": spec.seed, "target_role": spec.target,
                         "dropout": spec.dropout, "mixture": [list(pair) for pair in spec.mixture] if spec.mixture else None,
                         "mixture_tolerance": spec.mixture_tolerance, "empty_sources": list(spec.empty_sources),
                         "shard_rows": spec.shard_rows},
            "selection": selection,
            "shards": shards["training"], "evaluation": {"shards": shards["evaluation"], "sessions": len(evaluation)},
            "sidecars": sidecars,
            "selected": {"file": SELECTION_FILE, **mf.file_entry(tmp / SELECTION_FILE)},
            "counts": {"candidates": candidates, "accepted": accepted, "dropped": dropped,
                       "sessions_without_target": counts["target.none"],
                       "context_dropped": sum(len(e.dropped_context) for s in sets.values() for e in s)},
            "per_source": per_source,
        }
        manifest["digest"] = mf.digest(manifest)
        return manifest

    return ck.write_atomically(out_dir, write, manifest_file=MANIFEST_FILE)


def read(compiled_dir: str | Path) -> dict:
    """The manifest, with its digest, schema and every declared file verified before anything is read from it."""
    compiled_dir = Path(compiled_dir)
    path = compiled_dir / MANIFEST_FILE
    if not path.exists():
        raise FileNotFoundError(f"no {MANIFEST_FILE} in {compiled_dir}: refusing to read a compiled set without a manifest")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema") != SCHEMA:
        raise ValueError(f"unsupported compiled-set schema {manifest.get('schema')!r}; recompile with {SCHEMA}")
    if mf.digest(manifest) != manifest.get("digest"):
        raise ValueError("compiled-set digest mismatch: the manifest was edited or corrupted")
    files = {s["file"]: {"sha256": s["sha256"], "bytes": s["bytes"]} for s in manifest["shards"] + manifest["evaluation"]["shards"]}
    files[manifest["selected"]["file"]] = {"sha256": manifest["selected"]["sha256"], "bytes": manifest["selected"]["bytes"]}
    mf.verify_files(compiled_dir, {**files, **manifest["sidecars"]})
    return manifest


def selection_ids(compiled_dir: str | Path, manifest: Mapping, split: str) -> list[str]:
    """The record ids a split of a read set was compiled from: its declared selection file, whose bytes are checked
    against the manifest as they are parsed."""
    payload = (Path(compiled_dir) / manifest["selected"]["file"]).read_bytes()
    if {"sha256": mf.sha256_bytes(payload), "bytes": len(payload)} != {k: manifest["selected"][k] for k in ("sha256", "bytes")}:
        raise ValueError(f"compiled-set file content mismatch: {manifest['selected']['file']}")
    return json.loads(payload.decode("utf-8"))[split]
