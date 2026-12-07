"""A soft set: conversations whose answers a teacher wrote, with the teacher's probabilities for each token it wrote.

Context baking: the teacher is the base model with the facts in its prompt; the student is the same model with an adapter
and without them. For every token of the teacher's answer the teacher also says which other tokens it nearly wrote and
how likely each was. Training on those probabilities, and not on the written token alone, is distillation:

    loss at a position = - sum over the kept candidates j of  p_teacher(j) * log p_student(j)

which is the cross-entropy to the teacher's distribution cut to its likeliest candidates and renormalised (the
Kullback-Leibler divergence to it, plus a constant).

kilearn hands a signal the model's log-probability of one label a position, so a candidate beyond the written token needs
a row of its own: the same input tokens, that candidate as the label where it has one, and its probability as the
weight (`data/stream.py`, `SoftStream`; `kilearn_run/signals.py`, `SoftTargets`). A set is compiled for at most `rows`
candidates a position, so a training example costs up to `rows` forward rows.

The teacher's tokens must be the tokens the compiler renders for its answer: a model can write a word in pieces the
tokenizer would not choose. Where they differ the example keeps its hard labels (every target token with probability
one) and is counted as `unaligned`; nothing is dropped for it.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from kilearn.codec import Codec, CodecError

from kilearn_run.data import chat
from kilearn_run.data.compiled import DatasetError

__all__ = ["Taught", "compile"]


@dataclass(frozen=True)
class Taught:
    """A conversation that ends with the teacher's answer, and for each token the teacher wrote, in order, the token's
    id and its candidates as (token id, log-probability); the end-of-turn token may be among them or not."""

    conversation: chat.Conversation
    tokens: Sequence[tuple[int, Sequence[tuple[int, float]]]]


def soften(ids: Sequence[int], mask: Sequence[bool], tokens, *, rows: int, min_p: float) -> tuple[list, bool]:
    """For each target token of an example, [[token id, probability], ...]: the example's own token first, then the
    teacher's other candidates, likeliest first, at most `rows` in all, none under `min_p`, summing to one. False
    with every target at probability one when the teacher's tokens are not the example's."""
    targets = [t for t, m in enumerate(mask) if m]
    hard = [[[int(ids[t]), 1.0]] for t in targets]
    if len(tokens) > len(targets) or any(int(written) != int(ids[t]) for (written, _), t in zip(tokens, targets)):
        return hard, False
    soft = []
    for (written, candidates), t in zip(tokens, targets):
        p = {}
        for token, logprob in candidates:
            if not math.isfinite(logprob) or logprob > 1e-6:
                raise DatasetError("soft.logprob",
                                   f"a candidate's log-probability must be finite and at most 0, got {logprob}")
            p[int(token)] = max(p.get(int(token), 0.0), math.exp(min(logprob, 0.0)))
        own = p.pop(int(written), None)
        if own is None:
            raise DatasetError("soft.written", "the token the teacher wrote must be among its candidates")
        others = sorted(((q, token) for token, q in p.items() if q >= min_p), reverse=True)[:rows - 1]
        total = own + sum(q for q, _ in others)
        soft.append([[int(written), own / total]] + [[token, q / total] for q, token in others])
    return soft + hard[len(soft):], True


def compile(taught: Iterable[Taught], codec: Codec, spec: chat.ChatSpec, out_dir: str | Path, *, rows: int = 3,  # noqa: A001
            min_p: float = 0.01, source: Mapping) -> dict:
    """Compile to `out_dir` and return the manifest. `source.soft` says how many candidates a position may have
    (`rows`), how many examples took the teacher's probabilities (`aligned`) and how many kept hard labels."""
    if type(rows) is not int or rows < 1:
        raise ValueError("rows must be a positive integer")
    if not 0 < min_p < 1:
        raise ValueError("min_p must be between 0 and 1")
    conversations, counts, positions, candidates = [], Counter(), 0, 0
    for item in taught:
        c = item.conversation
        if sum(m["role"] == "assistant" for m in c.messages) != 1 or c.messages[-1]["role"] != "assistant":
            raise DatasetError("soft.turns", f"{c.id}: a soft example ends with its one assistant turn, the teacher's")
        try:
            example = chat.render(codec, c)
        except CodecError:
            conversations.append(c)  # the chat compiler drops and counts it under its own name
            continue
        soft, aligned = soften(example.ids, example.target_mask, item.tokens, rows=rows, min_p=min_p)
        counts["aligned" if aligned else "unaligned"] += 1
        positions += len(soft)
        candidates += sum(len(s) for s in soft)
        conversations.append(chat.Conversation(id=c.id, split=c.split, messages=c.messages,
                                               meta={**dict(c.meta or {}), "soft": soft}))
    record = {"rows": rows, "min_p": min_p, "aligned": counts["aligned"], "unaligned": counts["unaligned"],
              "target_positions": positions, "candidates": candidates}
    return chat.compile(conversations, codec, spec, out_dir, source={**dict(source), "soft": record})
