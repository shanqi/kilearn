"""Calibration of a closed choice read from a model's logits: one row of logits per question, one of them the right
choice. How sure a model is when it picks, how often it is right at that confidence, and the one temperature that
brings the two together on held-out rows.

  softmax          the probabilities of a row of logits at a temperature (floored at MIN_TEMPERATURE), the largest
                   logit subtracted first so no exponential overflows
  nll              the mean negative log-likelihood of the right choices (each probability floored at MIN_PROBABILITY)
  fit_temperature  the temperature in [lo, hi] with the smallest nll: a golden-section search over log temperature,
                   `steps` narrowings, the middle of the last bracket
  brier            a row's squared distance from the right choice: the sum over choices of (p - 1 if right else p)^2
  ece              expected calibration error: the confidences put in equal-width bins over [0, 1] (the last bin holds
                   1.0), and the gap between each bin's accuracy and its mean confidence, weighed by its share

Every function returns full precision; a report rounds. Pure Python, summed in a fixed order: the same numbers on any
machine.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

__all__ = ["MIN_PROBABILITY", "MIN_TEMPERATURE", "brier", "ece", "fit_temperature", "nll", "softmax"]

MIN_TEMPERATURE = 1e-4  # a smaller temperature is this one: logits divided by zero are no distribution
MIN_PROBABILITY = 1e-12  # a right choice given no chance at all costs -log of this, not infinity


def softmax(logits: Sequence[float], temperature: float = 1.0) -> list[float]:
    """The probabilities of `logits` divided by `temperature`."""
    t = max(float(temperature), MIN_TEMPERATURE)
    scaled = [float(x) / t for x in logits]
    m = max(scaled)
    exps = [math.exp(x - m) for x in scaled]
    s = sum(exps)
    return [e / s for e in exps]


def nll(rows: Sequence[Sequence[float]], targets: Sequence[int], temperature: float = 1.0) -> float:
    """The mean negative log-likelihood of `targets` (the right choice's index in each row) at `temperature`; 0.0 for
    no rows."""
    if len(rows) != len(targets):
        raise ValueError(f"{len(rows)} rows of logits for {len(targets)} targets")
    if not rows:
        return 0.0
    total = 0.0
    for logits, target in zip(rows, targets):
        p_t = max(softmax(logits, temperature)[int(target)], MIN_PROBABILITY)
        total += -math.log(p_t)
    return total / len(rows)


def fit_temperature(
    rows: Sequence[Sequence[float]], targets: Sequence[int], *, lo: float = 0.05, hi: float = 10.0, steps: int = 60
) -> float:
    """The temperature in [lo, hi] that minimizes `nll` on these rows (held out from what the logits were trained on);
    1.0 for no rows. A golden-section search over log temperature: each of `steps` narrowings keeps the part of the
    bracket with the smaller nll, and the answer is the middle of the last one."""
    if len(rows) != len(targets):
        raise ValueError(f"{len(rows)} rows of logits for {len(targets)} targets")
    if not 0 < lo < hi:
        raise ValueError(f"a temperature bracket is 0 < lo < hi, not lo={lo}, hi={hi}")
    if not rows:
        return 1.0
    a = math.log(lo)
    b = math.log(hi)
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    c = b - phi * (b - a)
    d = a + phi * (b - a)
    fc = nll(rows, targets, math.exp(c))
    fd = nll(rows, targets, math.exp(d))
    for _ in range(steps):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = nll(rows, targets, math.exp(c))
        else:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = nll(rows, targets, math.exp(d))
    return float(math.exp(0.5 * (a + b)))


def brier(probs: Sequence[float], target: int) -> float:
    """One row's Brier score: the squared distance of `probs` from the right choice `target` (0 when it is certain and
    right, 2 when it is certain and wrong)."""
    return sum((p - (1.0 if i == target else 0.0)) ** 2 for i, p in enumerate(probs))


def ece(confidences: Sequence[float], corrects: Sequence[int], bins: int = 15) -> float:
    """Expected calibration error of picks made at `confidences` (each in [0, 1]) that were right where `corrects` is
    1: over `bins` equal-width bins, each bin's share of the picks times the gap between its accuracy and its mean
    confidence. 0.0 for no picks. A bin holds its low edge and not its high one, except the last, which holds 1.0."""
    n = len(confidences)
    if n != len(corrects):
        raise ValueError(f"{n} confidences for {len(corrects)} outcomes")
    if bins < 1:
        raise ValueError(f"ece needs at least one bin, not {bins}")
    if any(not 0.0 <= c <= 1.0 for c in confidences):
        raise ValueError("a confidence is a probability, in [0, 1]")
    if n == 0:
        return 0.0
    total = 0.0
    for b in range(bins):
        lo = b / bins
        hi = (b + 1) / bins
        idxs = [i for i, c in enumerate(confidences) if (lo <= c <= hi if b == bins - 1 else lo <= c < hi)]
        if idxs:
            acc = sum(corrects[i] for i in idxs) / len(idxs)
            conf = sum(confidences[i] for i in idxs) / len(idxs)
            total += (len(idxs) / n) * abs(acc - conf)
    return float(total)
