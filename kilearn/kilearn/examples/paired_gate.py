"""A conservative paired-loss gate for the examples, not a certified population evaluation service.

Declare the effect resolution, decision margin, confidence and target power before looking at results.
Items must be independent sampling units; repeated answers from one person are not independent items.
The bootstrap interval and normal-approximation MDE describe different quantities (see gate's contract).
"""

from __future__ import annotations

import math
from numbers import Integral, Real
from statistics import NormalDist

import torch


def _real(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number")
    try:
        value = float(value)
    except (OverflowError, ValueError) as error:
        raise ValueError(f"{name} must be a finite real number") from error
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite real number")
    return value


def _integer(name: str, value: int, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def gate(candidate: torch.Tensor, reference: torch.Tensor, *, effect: float, margin: float = 0.0,
         alpha: float = 0.05, power: float = 0.8, min_pairs: int = 30, samples: int = 2000,
         seed: int = 0) -> dict:
    """Compare paired per-item losses, candidate minus reference (lower is better).

    `effect` is a predeclared positive distance from `margin` the experiment must resolve, in loss units;
    it is not selected from the observed mean. `margin=0` tests improvement, positive margins allow a
    specified regression. The percentile bootstrap uses a two-sided 1-alpha interval. Approximate MDE is
    (z[1-alpha/2] + z[power]) * paired_sample_sd / sqrt(n): normal planning sensitivity, not a guarantee
    of attained power. Bootstrap draws improve Monte Carlo stability, not experimental sample size.

    At least `min_pairs` independent pairs (policy floor 30) and nondegenerate differences are required
    for any decision. Allow requires the whole interval below margin AND MDE <= effect; clear harm may
    be denied even when resolution is insufficient for the smaller declared effect. Otherwise return
    inconclusive. Constant differences require an exact structural check or another experiment, rather
    than a zero-width bootstrap being treated as statistical evidence. These assumptions need separate
    calibration for heavy tails, multiple comparisons, clustered items or repeated model-selection runs.

    Samples must be >=1000 and contribute at least 20 nominal draws to each interval tail. Computation
    uses detached float64 CPU copies and a local generator; it does not change input tensors or global RNG.
    `ci95` is retained for the default alpha only; use `ci` and `confidence` for other confidence levels.
    """
    effect, margin = _real("effect", effect), _real("margin", margin)
    alpha, power = _real("alpha", alpha), _real("power", power)
    if effect <= 0 or not 0 < alpha < 0.5 or not 0.5 < power < 1:
        raise ValueError("effect must be positive, 0 < alpha < 0.5, and 0.5 < power < 1")
    min_pairs, samples = _integer("min_pairs", min_pairs, 30), _integer("samples", samples, 1000)
    seed = _integer("seed", seed, 0)
    if seed > 2**63 - 1 or samples * alpha / 2 < 20:
        raise ValueError("seed must fit a signed 64-bit integer and samples must supply >=20 draws per tail")
    for value in (candidate, reference):
        if (not isinstance(value, torch.Tensor) or value.layout != torch.strided or value.ndim != 1
                or value.numel() == 0 or value.dtype == torch.bool or value.is_complex() or value.is_quantized
                or value.device.type == "meta"):
            raise ValueError("losses must be nonempty one-dimensional real tensors")
    if candidate.shape != reference.shape:
        raise ValueError("candidate and reference must contain the same paired items, with equal shapes")
    # moved, then cast: one move and cast to float64 of a tensor on MPS gives wrong values (torch 2.14)
    candidate, reference = (value.detach().to("cpu", copy=True).to(torch.float64)
                            for value in (candidate, reference))
    if not torch.isfinite(candidate).all() or not torch.isfinite(reference).all():
        raise ValueError("paired losses must be finite")
    diff = candidate - reference
    n, mean = len(diff), float(diff.mean())
    sd = float(diff.std(correction=1)) if n > 1 else 0.0
    if not torch.isfinite(diff).all() or not math.isfinite(mean) or not math.isfinite(sd):
        raise ValueError("paired differences and their statistics must remain finite")
    critical = NormalDist().inv_cdf(1 - alpha / 2)
    mde = (critical + NormalDist().inv_cdf(power)) * (sd / math.sqrt(n)) if sd > 0 else None
    if mde is not None and not math.isfinite(mde):
        raise ValueError("MDE must remain finite")
    result = {"verdict": "inconclusive", "reason": "insufficient_pairs", "mean_diff": mean,
              "n_pairs": n, "min_pairs": min_pairs, "margin": margin, "effect": effect,
              "confidence": 1 - alpha, "target_power": power, "samples": samples, "seed": seed,
              "ci": None, "ci95": None, "ci_half_width": None, "mde": mde,
              "adequate_resolution": False}
    if n < min_pairs:
        return result
    if sd == 0:
        return result | {"reason": "degenerate_differences"}

    generator = torch.Generator(device="cpu").manual_seed(seed)
    means = torch.empty(samples, dtype=torch.float64, device="cpu")
    chunk = max(1, 1_000_000 // n)  # keep resampled-index storage bounded for large evaluations
    for start in range(0, samples, chunk):
        count = min(chunk, samples - start)
        indices = torch.randint(n, (count, n), generator=generator, device="cpu")
        means[start:start + count] = diff[indices].mean(1)
    lo, hi = torch.quantile(means, torch.tensor([alpha / 2, 1 - alpha / 2], dtype=torch.float64, device="cpu")).tolist()
    if not math.isfinite(lo) or not math.isfinite(hi):
        raise ValueError("bootstrap interval must remain finite")
    interval = (lo, hi)
    result.update(ci=interval, ci95=interval if alpha == 0.05 else None, ci_half_width=(hi - lo) / 2)
    if lo == hi:
        return result | {"reason": "degenerate_bootstrap"}
    result["adequate_resolution"] = mde <= effect
    if lo > margin:
        return result | {"verdict": "deny", "reason": "clear_regression"}
    if not result["adequate_resolution"]:
        return result | {"reason": "underpowered"}
    if hi < margin:
        return result | {"verdict": "allow", "reason": "within_margin"}
    return result | {"reason": "interval_crosses_margin"}
