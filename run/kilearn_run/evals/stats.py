"""Paired statistics for comparing two models on the same questions: one place, used by every gate and table.

  mcnemar     the exact two-sided sign test on the discordant questions (b better, c worse): the chance of a split
              at least this uneven if each discordant question were a fair coin
  wilcoxon    the two-sided signed-rank test on per-question differences (zeros dropped, ties given their mean rank):
              exact over all 2^n sign flips up to `exact_up_to` differences, else the normal approximation with the
              tie correction and a continuity correction
  bootstrap   the standard error and percentile interval of a mean difference, resampling questions (or whole
              clusters of questions, which are right or wrong together more often than not) with replacement
  percentile  the nearest-rank percentile of a list (a latency table's p50 and p95): one of the values, never an
              interpolation between two

Every function returns full precision; a report rounds. The bootstrap is Python's own generator drawn one index at a
time, so the same seed gives the same interval on any machine and in any release of numpy.
"""

from __future__ import annotations

import math
import random
import statistics
from collections.abc import Hashable, Sequence

__all__ = ["bootstrap", "mcnemar", "percentile", "wilcoxon"]

ZERO = 1e-12  # a difference this small is no difference; two this close are a tie


def mcnemar(b: int, c: int) -> float:
    """Exact two-sided McNemar (sign) test: 2 P(X <= min(b, c)) for X ~ Binomial(b + c, 1/2), at most 1; 1 when
    there is no discordant question."""
    if b < 0 or c < 0:
        raise ValueError(f"discordant counts are not negative: {b}, {c}")
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2.0 * tail)


def wilcoxon(diffs: Sequence[float], *, exact_up_to: int = 25) -> float:
    """Two-sided Wilcoxon signed-rank p-value of `diffs` (module docstring); 1 when every difference is zero."""
    nz = [float(d) for d in diffs if abs(d) > ZERO]
    n = len(nz)
    if n == 0:
        return 1.0
    # Mean ranks of |d|, doubled so they stay whole numbers: positions i+1..j share (i + 1 + j) / 2.
    order = sorted(range(n), key=lambda k: abs(nz[k]))
    doubled, ties = [0] * n, []
    i = 0
    while i < n:
        j = i + 1
        while j < n and abs(abs(nz[order[j]]) - abs(nz[order[i]])) <= ZERO:
            j += 1
        for pos in range(i, j):
            doubled[order[pos]] = i + 1 + j
        ties.append(j - i)
        i = j
    positive = sum(r for r, d in zip(doubled, nz) if d > 0)
    observed = min(positive, sum(doubled) - positive)
    if n <= exact_up_to:
        ways: dict[int, int] = {0: 1}  # sign flips by their doubled positive rank sum
        for r in doubled:
            nxt = dict(ways)
            for s, count in ways.items():
                nxt[s + r] = nxt.get(s + r, 0) + count
            ways = nxt
        return min(1.0, 2.0 * sum(c for s, c in ways.items() if s <= observed) / 2 ** n)
    w = observed / 2.0
    mean = n * (n + 1) / 4.0
    var = n * (n + 1) * (2 * n + 1) / 24.0 - sum(t * (t * t - 1) for t in ties) / 48.0
    if var <= 0.0:
        return 1.0
    z = (abs(w - mean) - 0.5) / math.sqrt(var)
    return 1.0 if z <= 0.0 else min(1.0, math.erfc(z / math.sqrt(2.0)))


def bootstrap(values: Sequence[float], *, clusters: Sequence[Hashable] | None = None, resamples: int = 10_000,
              seed: int = 0, level: float = 0.95) -> tuple[float, float, float]:
    """(standard error, low, high) of the mean of `values` over `resamples` resamples with replacement: of the values,
    or, with `clusters` (one label per value), of whole clusters, each resample's mean then its drawn values' sum over
    their count. The interval is the sorted means at int(a (B - 1)) and int((1 - a) (B - 1)), a = (1 - level) / 2;
    the error their population standard deviation. No value: (0, 0, 0); one cluster: (0, mean, mean).

    One of four bootstraps, kept apart so the intervals already recorded stay comparable: this one draws
    `random.Random(seed).randrange` one index at a time; `run.convergence.paired_bootstrap` (the verdict's C2 and C4)
    draws numpy's `default_rng(seed).integers` and interpolates (`np.percentile`); `evals.text.share_interval` draws
    `random.Random(seed).choice` and takes the sorted means at int(0.025 B) and int(0.975 B) - 1; `evals.arms.compare`
    draws tasks, templates and each arm's runs from numpy's `default_rng(seed)` in chunks of 500 resamples and
    interpolates. Do not merge them."""
    if resamples < 1 or not 0.0 < level < 1.0:
        raise ValueError(f"resamples is at least 1 and level in (0, 1): {resamples}, {level}")
    values = [float(v) for v in values]
    if clusters is not None and len(clusters) != len(values):
        raise ValueError(f"{len(clusters)} cluster labels for {len(values)} values")
    if clusters is None:
        sums, sizes = values, None
    else:
        index: dict[Hashable, int] = {}
        sums, sizes = [], []
        for v, c in zip(values, clusters):
            k = index.setdefault(c, len(index))
            if k == len(sums):
                sums.append(0.0)
                sizes.append(0)
            sums[k] += v
            sizes[k] += 1
    m = len(sums)
    if m == 0:
        return 0.0, 0.0, 0.0
    if m == 1:
        mean = sums[0] / (sizes[0] if sizes else 1)
        return 0.0, mean, mean
    rng = random.Random(seed)
    means = []
    if sizes is None:
        inv = 1.0 / m
        for _ in range(resamples):
            s = 0.0
            for _ in range(m):
                s += sums[rng.randrange(m)]
            means.append(s * inv)
    else:
        for _ in range(resamples):
            s, size = 0.0, 0
            for _ in range(m):
                k = rng.randrange(m)
                s += sums[k]
                size += sizes[k]
            means.append(s / size)
    means.sort()
    a = (1.0 - level) / 2.0
    return statistics.pstdev(means), means[int(a * (resamples - 1))], means[int((1.0 - a) * (resamples - 1))]


def percentile(values: Sequence[float], q: float) -> float | None:
    """The nearest-rank `q` quantile of `values` (0 <= q <= 1): the smallest value that at least a `q` share of them
    are at or below, the sorted values at ceil(q n) - 1 (the smallest for q at or below 1/n); None for no value."""
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"q is a share in [0, 1]: {q}")
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return None
    return ordered[min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))]
