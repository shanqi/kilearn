"""Compile a pair set: for each prompt a chosen reply and a rejected one (`kilearn_run/signals.py`).

A pair set is an ordinary compiled set (`kiln.dataset/1`) with two rows for each pair, `<pair>#c` then `<pair>#r`.
The chat compiler orders rows by (split, id), so the two are adjacent, chosen first. Their sidecar records carry
`pair` and `role`, and the manifest's source says `pairs: true`, which is how the runner knows to read it two rows at
a time (`data/stream.py`, `PairStream`). A pair is left out whole when either of its rows cannot be compiled, so no
row is ever without its partner.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

from kilearn.codec import Codec, CodecError

from kilearn_run.data import chat
from kilearn_run.data.compiled import DatasetError

__all__ = ["Pair", "compile"]


@dataclass(frozen=True)
class Pair:
    id: str  # no '#': the rows are <id>#c and <id>#r
    split: str
    prompt: tuple[Mapping[str, str], ...]  # the messages before the reply (system, user, ...)
    chosen: str
    rejected: str
    meta: Mapping = None  # type: ignore[assignment]


def conversations(pair: Pair) -> tuple[chat.Conversation, chat.Conversation]:
    if not isinstance(pair.id, str) or not pair.id or "#" in pair.id:
        raise DatasetError("pair.id", f"a pair id is a nonempty string without '#', got {pair.id!r}")
    if pair.chosen == pair.rejected:
        raise DatasetError("pair.same", f"{pair.id}: the chosen and the rejected reply are the same text")
    out = []
    for tag, role, text in (("c", "chosen", pair.chosen), ("r", "rejected", pair.rejected)):
        out.append(chat.Conversation(id=f"{pair.id}#{tag}", split=pair.split,
                                     messages=tuple(pair.prompt) + ({"role": "assistant", "content": text},),
                                     meta={**dict(pair.meta or {}), "pair": pair.id, "role": role}))
    return out[0], out[1]


def compile(pairs: Iterable[Pair], codec: Codec, spec: chat.ChatSpec, out_dir: str | Path, *,  # noqa: A001
            source: Mapping) -> dict:
    """Compile the pairs to `out_dir` and return the manifest; `counts.pairs` says how many were left out and why."""
    kept, drops = [], Counter()
    for pair in pairs:
        both = conversations(pair)
        reason = None
        for c in both:
            try:
                if len(chat.render(codec, c).ids) > spec.seq_len:
                    reason = "too_long"
            except CodecError as error:
                reason = error.code
        if reason:
            drops[reason] += 1
            continue
        kept += both
    if not kept:
        raise DatasetError("dataset.empty", "no pair compiled")
    left_out = sum(drops.values())
    if left_out / (left_out + len(kept) // 2) > spec.max_drop_rate:
        raise DatasetError("drops.exceeded", f"left out {left_out} of {left_out + len(kept) // 2} pairs "
                                             f"({dict(drops)}), above the declared rate {spec.max_drop_rate}")
    whole = chat.ChatSpec(seq_len=spec.seq_len, max_drop_rate=0.0, shard_rows=spec.shard_rows + spec.shard_rows % 2)
    return chat.compile(kept, codec, whole, out_dir,
                        source={**dict(source), "pairs": True, "pairs_kept": len(kept) // 2,
                                "pairs_left_out": dict(sorted(drops.items()))})
