"""The verdict: did this run learn, and in the right direction (run/README.md, "The verdict")?

Computed from the run folder alone, against numbers it names. Four checks:

  C1 train trend     the last window's mean is below the first window's by more than twice the standard error of
                     that difference, the step-to-step spread being the last window's; and log-loss over the second
                     half does not trend upward (Mann–Kendall, two-sided 5%). A sign test on the slope would fail
                     half of the runs that have reached their plateau; the robust slope is reported beside the test.
                     The decrease is a difference of two window means, so its noise is the spread over √(w/2) and
                     not the spread of single steps: a set that mixes two kinds of example has steps that differ by
                     their composition (one such run: 0.1156 → 0.0649 over 515 steps at a spread of 0.0442, held-out
                     0.221 → 0.063, judged FLAT by the single-step rule)
  C2 held-out        the paired bootstrap interval of (last − first) per-example held-out losses lies below zero
  C3 health          every gradient norm finite, nothing quarantined, the learning rate followed its schedule, no
                     failure during training (a failure after the final checkpoint that `conclude` later resumed is a
                     failure of the conclusion, counted and printed apart: the training it judges had ended)
  C4 task probe      (optional, when probe events exist) the paired interval of (after − before) excludes zero;
                     a before and an after are paired only when they drew the same items the same way

Verdict: CONVERGING when C1–C3 pass; DIVERGING when the loss rises, a held-out loss is not finite or C3 fails; FLAT
when nothing moved beyond noise; INCONCLUSIVE when there is too little to decide (fewer than MIN_STEPS steps, fewer
than two evaluations), or when a shuffled-labels control learned too — a control that learns means the pipeline
measures something other than learning, and the main run's verdict waits until that is explained.
"""

from __future__ import annotations

import json
import math
import statistics
from typing import Any, Mapping, Sequence

import numpy as np
from kilearn_run.run.folder import RunFolder

__all__ = ["summarize", "task_probe", "verdict"]


MIN_STEPS = 20
Z_TREND = 1.96  # the two-sided 5% point of the Mann–Kendall statistic
WINDOW_SHARE = 0.1  # first and last windows, as a share of the steps; at least MIN_WINDOW steps each
MIN_WINDOW = 5
BOOTSTRAP = 10_000
SEED = 0


def theil_sen_slope(y: Sequence[float], max_points: int = 400) -> float | None:
    """The median of pairwise slopes: robust to spikes. Subsampled evenly above `max_points`."""
    y = [v for v in y if v is not None and math.isfinite(v)]
    if len(y) < 3:
        return None
    if len(y) > max_points:
        idx = np.linspace(0, len(y) - 1, max_points).round().astype(int)
        xs, ys = idx.tolist(), [y[i] for i in idx]
    else:
        xs, ys = list(range(len(y))), y
    slopes = [(ys[j] - ys[i]) / (xs[j] - xs[i]) for i in range(len(xs)) for j in range(i + 1, len(xs))]
    return statistics.median(slopes)


def mann_kendall_z(y: Sequence[float], max_points: int = 400) -> float | None:
    """The Mann–Kendall trend statistic, normal-approximated: the count of later-above-earlier pairs minus the count
    of later-below-earlier pairs, over its standard deviation under no trend. Above `Z_TREND` is an upward trend."""
    y = [v for v in y if v is not None and math.isfinite(v)]
    if len(y) < 3:
        return None
    if len(y) > max_points:
        y = [y[i] for i in np.linspace(0, len(y) - 1, max_points).round().astype(int)]
    a = np.asarray(y, dtype=float)
    n = len(a)
    s = float(np.sign(a[None, :] - a[:, None])[np.triu_indices(n, k=1)].sum())
    return float((s - np.sign(s)) / math.sqrt(n * (n - 1) * (2 * n + 5) / 18))


def paired_bootstrap(after: Sequence[float], before: Sequence[float], *, draws: int = BOOTSTRAP,
                     seed: int = SEED) -> dict:
    """The mean of (after − before) with a 95% percentile bootstrap interval over the pairs.

    One of three bootstraps, kept apart so the C2 and C4 intervals runs have recorded stay comparable: this one
    draws numpy's `default_rng(seed).integers` and interpolates its ends (`np.percentile`); `evals.stats.bootstrap`
    draws `random.Random(seed).randrange` and takes the sorted means at int(a (B - 1)); `evals.text.share_interval`
    draws `random.Random(seed).choice` and takes them at int(0.025 B) and int(0.975 B) - 1. Do not merge them."""
    if len(after) != len(before) or len(after) < 2:
        raise ValueError("paired samples of one length, at least two")
    diff = np.asarray(after, dtype=float) - np.asarray(before, dtype=float)
    if not np.isfinite(diff).all():
        raise ValueError("per-example losses must be finite")
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), size=(draws, len(diff)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": float(diff.mean()), "ci95": [float(lo), float(hi)], "pairs": int(len(diff)), "draws": draws}


def train_trend(losses: Sequence[float]) -> dict:
    values = [v for v in losses if v is not None and math.isfinite(v)]
    n = len(values)
    if n < MIN_STEPS:
        return {"passed": None, "reason": f"{n} steps with a finite loss, fewer than {MIN_STEPS}"}
    w = max(MIN_WINDOW, int(n * WINDOW_SHARE))
    first, last = values[:w], values[-w:]
    first_mean, last_mean = statistics.fmean(first), statistics.fmean(last)
    # the noise the decrease must clear is the last window's: the first window is where a run falls fastest. The
    # decrease is a difference of two means of w steps, so its standard error is that spread times √(2/w)
    spread = statistics.pstdev(last)
    decrease_se = spread * math.sqrt(2 / w)
    second_half = [math.log(v) for v in values[n // 2:] if v > 0]
    slope, z = theil_sen_slope(second_half), mann_kendall_z(second_half)
    decrease = first_mean - last_mean
    rising = z is not None and z > Z_TREND
    passed = slope is not None and decrease > 2 * decrease_se and not rising
    diverging = (slope is not None and slope > 0 and last_mean > first_mean + 2 * spread)
    return {"passed": passed, "diverging": diverging, "first_window_mean": first_mean, "last_window_mean": last_mean,
            "decrease": decrease, "decrease_se": decrease_se, "window_spread": spread, "window": w,
            "log_loss_slope_second_half": slope,
            "second_half_trend_z": z, "second_half_rising": rising, "steps": n}


def heldout_change(evals: Sequence[Mapping]) -> dict:
    """From the first to the last evaluation of one split, paired on the same items."""
    if len(evals) < 2:
        return {"passed": None, "reason": f"{len(evals)} evaluation(s); two are needed"}
    first, last = evals[0], evals[-1]
    if any(x is None for e in evals for x in e["losses"]):  # a non-finite loss is recorded as null (RunFolder)
        return {"passed": False, "non_finite": True, "reason": "a held-out loss is not finite"}
    if len(first["losses"]) != len(last["losses"]):
        return {"passed": None, "reason": "the evaluations scored different numbers of items"}
    boot = paired_bootstrap(last["losses"], first["losses"])
    return {"passed": boot["ci95"][1] < 0, "first_step": first["step"], "last_step": last["step"],
            "first_mean": float(np.mean(first["losses"])), "last_mean": float(np.mean(last["losses"])),
            "difference": boot, "evaluations": len(evals)}


def health(metrics: Sequence[Mapping], events: Sequence[Mapping], expected_lr: Mapping[int, float] | None) -> dict:
    norms = [m.get("grad_norm") for m in metrics]
    non_finite = [m["step"] for m, g in zip(metrics, norms) if g is None or not math.isfinite(g)]
    quarantined = sorted({q for m in metrics for q in (m.get("quarantined") or [])})
    lr_mismatch = []
    if expected_lr:
        for m in metrics:
            want = expected_lr.get(m["step"])
            if want is not None and not math.isclose(m["lr"], want, rel_tol=1e-9, abs_tol=1e-15):
                lr_mismatch.append(m["step"])
    kinds = [e.get("kind") for e in events]
    finals = [i for i, e in enumerate(events) if e.get("kind") == "checkpoint" and e.get("final")]
    resumed = [i for i, k in enumerate(kinds) if k == "conclude_resumed"]
    after_training = [i for i, k in enumerate(kinds)
                      if k == "failure" and finals and resumed and finals[0] < i < resumed[-1]]
    failures = [i for i, k in enumerate(kinds) if k == "failure" and i not in after_training]
    return {"passed": not non_finite and not quarantined and not lr_mismatch and not failures,
            "non_finite_grad_steps": non_finite[:20], "quarantined": quarantined, "lr_mismatch_steps": lr_mismatch[:20],
            "failures": len(failures), "failures_after_training_resumed": len(after_training)}


def task_probe(events: Sequence[Mapping]) -> dict | None:
    probes = [e for e in events if e.get("kind") == "probe"]
    if not probes:
        return None
    before = [p for p in probes if p.get("when") == "before"]
    after = [p for p in probes if p.get("when") == "after"]
    if not before or not after:
        return {"passed": None, "reason": "a probe needs a before and an after on the same items"}
    b, a = before[-1], after[-1]
    if b.get("draw") != a.get("draw"):  # a probe's items are drawn one way or another (`probes.drawn`)
        return {"passed": None, "reason": "before and after drew their items differently"}
    if b.get("items") != a.get("items") or len(b["scores"]) != len(a["scores"]):
        return {"passed": None, "reason": "before and after scored different items"}
    boot = paired_bootstrap(a["scores"], b["scores"])
    return {"passed": boot["ci95"][0] > 0, "name": a.get("name"), "before_mean": float(np.mean(b["scores"])),
            "after_mean": float(np.mean(a["scores"])), "difference": boot}


def verdict(folder: RunFolder, *, control: RunFolder | None = None,
            expected_lr: Mapping[int, float] | None = None) -> dict:
    metrics, events = folder.metrics(), folder.events()
    signals = sorted({k for m in metrics for k in (m.get("loss") or {})})
    c1 = {s: train_trend([m["loss"].get(s) for m in metrics]) for s in signals}
    evals_by_split: dict[str, list] = {}
    for e in events:
        if e.get("kind") == "eval":
            evals_by_split.setdefault(e["split"], []).append(e)
    c2 = {split: heldout_change(evs) for split, evs in evals_by_split.items()}
    c3 = health(metrics, events, expected_lr)
    c4 = task_probe(events)
    control_result = None
    if control is not None:
        control_events = control.events()
        control_evals: dict[str, list] = {}
        for e in control_events:
            if e.get("kind") == "eval":
                control_evals.setdefault(e["split"], []).append(e)
        control_result = {"run": str(control.path), "heldout": {s: heldout_change(v) for s, v in control_evals.items()},
                          "train": {s: train_trend([m["loss"].get(s) for m in control.metrics()]) for s in signals},
                          "excess": {}}
        # A control may improve held-out loss too: it learns the targets' marginal (format tokens, frequent words).
        # What must hold is that the main run learned *more*, item by item: (main change − control change) < 0.
        for split, evs in evals_by_split.items():
            cevs = control_evals.get(split, [])
            ends = evs[:1] + evs[-1:] + cevs[:1] + cevs[-1:]
            sizes = {len(e["losses"]) for e in ends}
            draws = {json.dumps(e.get("draw"), sort_keys=True) for e in ends}  # item by item: drawn alike
            finite = all(x is not None for e in ends for x in e["losses"])
            if len(evs) >= 2 and len(cevs) >= 2 and len(sizes) == 1 and len(draws) == 1 and finite:
                main_change = np.asarray(evs[-1]["losses"]) - np.asarray(evs[0]["losses"])
                control_change = np.asarray(cevs[-1]["losses"]) - np.asarray(cevs[0]["losses"])
                boot = paired_bootstrap(main_change.tolist(), control_change.tolist())
                control_result["excess"][split] = {"passed": boot["ci95"][1] < 0, "difference": boot,
                                                   "main_change": float(main_change.mean()),
                                                   "control_change": float(control_change.mean())}
            else:
                why = "a held-out loss is not finite" if not finite else \
                    "the control drew its held-out rows otherwise than the main run" if len(draws) > 1 else \
                    "the control's evaluations do not pair with the main run's"
                control_result["excess"][split] = {"passed": None, "reason": why}
        control_result["learned_heldout"] = any(r.get("passed") for r in control_result["heldout"].values())
        excess = control_result["excess"]
        control_result["main_exceeds_control"] = bool(excess) and all(r.get("passed") is True for r in excess.values())

    c1_passed = [r["passed"] for r in c1.values()]
    c2_passed = [r["passed"] for r in c2.values()]
    reasons = []
    if len(metrics) < MIN_STEPS:
        reasons.append(f"{len(metrics)} steps, fewer than {MIN_STEPS}")
    if not c2 or any(p is None for p in c2_passed):
        reasons.append("fewer than two held-out evaluations")
    if control_result is not None and not control_result["main_exceeds_control"]:
        reasons.append("the main run's held-out improvement does not exceed the shuffled-labels control's beyond "
                       "its interval: what was learned is what label-shuffled training learns")
    if (any(r.get("diverging") for r in c1.values()) or any(r.get("non_finite") for r in c2.values())
            or not c3["passed"]):
        state = "DIVERGING"
    elif reasons:
        state = "INCONCLUSIVE"
    elif all(c1_passed) and all(c2_passed):
        state = "CONVERGING"
    else:
        state = "FLAT"
    task = None  # the task probe, when one ran: IMPROVED, REGRESSED or UNRESOLVED, beside the optimization verdict
    if c4 is not None and c4.get("passed") is not None:
        lo, hi = c4["difference"]["ci95"]
        task = "IMPROVED" if lo > 0 else "REGRESSED" if hi < 0 else "UNRESOLVED"
    return {"verdict": state, "task": task, "reasons": reasons, "C1_train_trend": c1, "C2_heldout": c2, "C3_health": c3,
            "C4_task_probe": c4, "control": control_result, "steps": len(metrics)}


def summarize(verdict_result: Mapping[str, Any]) -> str:
    """One paragraph a person can read, naming the numbers the verdict used."""
    v = verdict_result
    parts = [f"{v['verdict']} after {v['steps']} steps."]
    for s, r in v["C1_train_trend"].items():
        if r.get("passed") is None:
            parts.append(f"C1 {s}: {r['reason']}.")
        else:
            parts.append(f"C1 {s}: loss {r['first_window_mean']:.4f} → {r['last_window_mean']:.4f} "
                         f"(spread {r['window_spread']:.4f}"
                         + (f", standard error {r['decrease_se']:.4f}" if "decrease_se" in r else "")
                         + f", slope {r['log_loss_slope_second_half']:+.2e}/step"
                         + (f", trend z {r['second_half_trend_z']:+.2f}" if r.get("second_half_trend_z") is not None
                            else "") + "): "
                         f"{'pass' if r['passed'] else 'fail'}.")
    for split, r in v["C2_heldout"].items():
        if "reason" in r:
            parts.append(f"C2 {split}: {r['reason']}.")
        else:
            d = r["difference"]
            parts.append(f"C2 {split}: {r['first_mean']:.4f} → {r['last_mean']:.4f}, difference {d['mean']:+.4f} "
                         f"(95% {d['ci95'][0]:+.4f} to {d['ci95'][1]:+.4f}, {d['pairs']} items): "
                         f"{'pass' if r['passed'] else 'fail'}.")
    h = v["C3_health"]
    later = h.get("failures_after_training_resumed", 0)
    parts.append(f"C3: {'pass' if h['passed'] else 'fail'} (non-finite {len(h['non_finite_grad_steps'])}, "
                 f"quarantined {h['quarantined']}, lr mismatches {len(h['lr_mismatch_steps'])}, "
                 f"failures {h.get('failures', 0)}"
                 + (f"; {later} more after the final checkpoint, concluded since" if later else "") + ").")
    if v.get("C4_task_probe"):
        p = v["C4_task_probe"]
        if p.get("passed") is None:
            parts.append(f"C4: {p['reason']}.")
        else:
            d = p["difference"]
            parts.append(f"C4 {p['name']}: {p['before_mean']:.3f} → {p['after_mean']:.3f} (95% {d['ci95'][0]:+.3f} to "
                         f"{d['ci95'][1]:+.3f}): task {v.get('task', 'UNRESOLVED')}.")
    if v.get("control"):
        c = v["control"]
        for split, r in c["excess"].items():
            if r.get("passed") is None:
                parts.append(f"Control (shuffled labels), {split}: {r['reason']}.")
            else:
                d = r["difference"]
                parts.append(f"Control (shuffled labels), {split}: held-out change main {r['main_change']:+.4f} vs "
                             f"control {r['control_change']:+.4f}; excess {d['mean']:+.4f} (95% {d['ci95'][0]:+.4f} to "
                             f"{d['ci95'][1]:+.4f}): {'pass' if r['passed'] else 'fail'}.")
    if v["reasons"]:
        parts.append("Reasons: " + "; ".join(v["reasons"]) + ".")
    return " ".join(parts)
