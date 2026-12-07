"""The chat compiler: conversations → a compiled set, through kilearn's codec (run/README.md, "Data").

Every conversation is rendered by the model's own tokenizer and chat template, pinned by hash. Loss falls on the
assistant turns' text plus the template's end of turn and nowhere else, and the compiler proves it by decoding the
masked tokens of every example and comparing them with the target text (`mask.mismatch` fails the compilation).
Nothing is cut inside a conversation: one longer than `seq_len` is dropped and counted. The compiled set is a pure
function of its inputs: the same conversations, codec and spec give the same shard digests anywhere.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

from kilearn.codec import Codec, CodecError, Turn

from kilearn_run.data import compiled
from kilearn_run.data.compiled import DatasetError, Example

__all__ = ["ChatSpec", "Conversation", "ROLES", "compile"]


VERSION = "kiln.chat/1"
ROLES = {"user": "subject", "assistant": "assistant", "system": "system"}  # chat roles → kilearn's record roles
DROPS = ("too_long", "render.failed", "render.mismatch", "turn.unlocated", "boundary.unstable", "text.empty",
         "role.unknown", "no_target")


@dataclass(frozen=True)
class Conversation:
    id: str
    split: str
    messages: tuple[Mapping[str, str], ...]  # {"role": user|assistant|system, "content": text}
    meta: Mapping = None  # type: ignore[assignment]

    def __post_init__(self):
        if not isinstance(self.id, str) or not self.id:
            raise DatasetError("conversation.id", "a conversation needs an id")
        if not self.messages:
            raise DatasetError("conversation.empty", f"{self.id} has no messages")
        for m in self.messages:
            if set(m) != {"role", "content"} or m["role"] not in ROLES:
                raise DatasetError("conversation.message", f"{self.id}: a message is {{role, content}} with role in "
                                                           f"{sorted(ROLES)}")
        object.__setattr__(self, "messages", tuple(dict(m) for m in self.messages))
        object.__setattr__(self, "meta", dict(self.meta or {}))


@dataclass(frozen=True)
class ChatSpec:
    seq_len: int  # the longest example admitted; a conversation that renders longer is dropped and counted
    max_drop_rate: float  # the share of conversations that may be dropped before the compilation fails
    shard_rows: int = 1024

    def __post_init__(self):
        if type(self.seq_len) is not int or self.seq_len < 2:
            raise DatasetError("spec.seq_len", "seq_len must be an integer of at least 2")
        if not isinstance(self.max_drop_rate, (int, float)) or not 0 <= self.max_drop_rate <= 1:
            raise DatasetError("spec.max_drop_rate", "max_drop_rate is a share in [0, 1]")


def render(codec: Codec, conversation: Conversation) -> Example:
    """One conversation to one example, its mask proved by decoding."""
    turns = [Turn(ROLES[m["role"]], m["content"]) for m in conversation.messages]
    rendered = codec.render(turns, target="assistant")
    mask = [False] * len(rendered.ids)
    expected = []
    for turn, segment in zip(turns, rendered.segments):
        if segment.loss is not None:
            a, b = segment.loss
            for k in range(a, b):
                mask[k] = True
            expected.append(turn.text + codec.end_of_turn("assistant"))
    if not expected:
        raise CodecError("no_target", f"{conversation.id} has no assistant turn")
    decoded = codec.decode([t for t, m in zip(rendered.ids, mask) if m])
    if decoded != "".join(expected):
        raise DatasetError("mask.mismatch", f"{conversation.id}: the masked tokens decode to {decoded[:80]!r}, not the "
                                            f"target text {''.join(expected)[:80]!r}")
    meta = {"id": conversation.id, "split": conversation.split, **conversation.meta}
    return Example(tuple(rendered.ids), tuple(mask), meta)


def compile(conversations: Iterable[Conversation], codec: Codec, spec: ChatSpec, out_dir: str | Path, *,
            source: Mapping, location: Mapping | None = None) -> dict:
    """Compile to `out_dir`. Conversations are ordered by (split, id), so shard digests depend on no iteration order.
    `location` names where the inputs were on this machine; the tokenizer's folder is added to it."""
    ordered = sorted(conversations, key=lambda c: (c.split, c.id))
    ids = [c.id for c in ordered]
    if len(set(ids)) != len(ids):
        raise DatasetError("conversation.duplicate_id", "conversation ids must be unique within a set")
    splits: dict[str, list[Example]] = {}
    drops: Counter = Counter()
    dropped_ids: dict[str, list[str]] = {}
    for c in ordered:
        try:
            example = render(codec, c)
        except CodecError as error:
            drops[error.code] += 1
            dropped_ids.setdefault(error.code, []).append(c.id)
            continue
        if len(example.ids) > spec.seq_len:
            drops["too_long"] += 1
            dropped_ids.setdefault("too_long", []).append(c.id)
            continue
        splits.setdefault(c.split, []).append(example)
    unknown = sorted(set(drops) - set(DROPS))
    if unknown:
        raise DatasetError("counts.unreconciled", f"drops under names the manifest cannot account for: {unknown}")
    candidates = len(ordered)
    accepted = sum(len(v) for v in splits.values())
    if candidates and sum(drops.values()) / candidates > spec.max_drop_rate:
        raise DatasetError("drops.exceeded", f"dropped {sum(drops.values())} of {candidates} conversations "
                                             f"({dict(drops)}), above the declared rate {spec.max_drop_rate}")
    if accepted == 0:
        raise DatasetError("dataset.empty", "no conversation compiled")
    assert candidates == accepted + sum(drops.values())
    codec_record = {"tokenizer_sha256": codec.tokenizer_sha256, "chat_codec_sha256": codec.chat_codec_sha256,
                    "options": compiled.plain(codec.options)}
    compiler = {"version": VERSION, "seq_len": spec.seq_len, "max_drop_rate": spec.max_drop_rate,
                "shard_rows": spec.shard_rows, "target_role": "assistant", "roles": dict(ROLES)}
    counts = {"candidates": candidates, "accepted": {k: len(v) for k, v in splits.items()},
              "dropped": dict(sorted(drops.items())), "dropped_ids": {k: v[:50] for k, v in dropped_ids.items()}}
    location = {**dict(location or {}), "tokenizer": str(codec.directory)}
    return compiled.write(out_dir, splits=splits, codec=codec_record, source=source, compiler=compiler, counts=counts,
                          shard_rows=spec.shard_rows, location=location)
