"""Text measures of a generated draft against the text it stands in for, and an interval over people.

A draft is read as words (casefolded, apostrophes kept): how many it has, the longest run of consecutive words it
shares with the real text (reproduction of held-out text), how much it repeats itself (repeated 4-grams), and how many
words it shares with the real text as multisets (unigram F1). `share_interval` is the 95% bootstrap interval of a mean
over people, resampling people with replacement, so each person counts once however many drafts they have.
"""

from __future__ import annotations

import random
import re
from collections import Counter
from typing import Mapping, Sequence

__all__ = ["measures", "overlap", "repeated_ngrams", "share_interval", "shared_run", "words"]


def words(text: str) -> list[str]:
    return re.findall(r"[\w'’]+", text.casefold())


def shared_run(a: Sequence[str], b: Sequence[str]) -> int:
    """The longest run of consecutive words two texts share (reproduction of held-out text)."""
    best, previous = 0, [0] * (len(b) + 1)
    for x in a:
        current = [0] * (len(b) + 1)
        for j, y in enumerate(b, 1):
            if x == y:
                current[j] = previous[j - 1] + 1
                best = max(best, current[j])
        previous = current
    return best


def repeated_ngrams(tokens: Sequence[str], n: int = 4) -> float:
    grams = [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]
    if not grams:
        return 0.0
    counts = Counter(grams)
    return sum(c - 1 for c in counts.values()) / len(grams)


def measures(draft: str, reply: str) -> dict:
    d, r = words(draft), words(reply)
    return {"words": len(d), "reply_words": len(r), "shared_run": shared_run(d, r),
            "shared_run_share": round(shared_run(d, r) / max(len(r), 1), 3),
            "repeated_4grams": round(repeated_ngrams(d), 3),
            "empty": not d}


def overlap(draft: str, reply: str) -> float:
    """Unigram F1 between a draft's words and the real reply's, as multisets: 1 for the same words, 0 for none
    shared. It counts what is said with how it is said; two adapters trained on the same facts differ in the how."""
    a, b = Counter(words(draft)), Counter(words(reply))
    shared = sum((a & b).values())
    return 2 * shared / (sum(a.values()) + sum(b.values())) if shared else 0.0


def share_interval(per_person: Mapping[str, float], *, draws: int = 2000, seed: int = 0) -> tuple[float, float]:
    """A 95% interval of the mean over people, resampling people with replacement (people weighted equally).

    One of three bootstraps, kept apart so the intervals already recorded stay comparable: this one draws
    `random.Random(seed).choice` and takes the sorted means at int(0.025 B) and int(0.975 B) - 1;
    `evals.stats.bootstrap` draws `randrange` and takes them at int(a (B - 1)); `run.convergence.paired_bootstrap`
    draws numpy's `default_rng(seed).integers` and interpolates (`np.percentile`). Do not merge them."""
    values = list(per_person.values())
    if len(values) < 2:
        return (min(values), max(values)) if values else (0.0, 0.0)
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(values) for _ in values) / len(values) for _ in range(draws))
    return means[int(0.025 * draws)], means[int(0.975 * draws) - 1]
