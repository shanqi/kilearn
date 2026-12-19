"""T0: calibration of a closed choice (kilearn_run.evals.calibration) on cases worked by hand."""

import math
import random

import pytest

from kilearn_run.evals import calibration as cal

pytestmark = pytest.mark.t0


def test_softmax_divides_by_the_temperature_and_never_overflows():
    assert cal.softmax([0.0, 0.0]) == [0.5, 0.5]
    assert cal.softmax([2.0, 0.0], 2.0) == cal.softmax([1.0, 0.0])
    assert cal.softmax([1.0, 0.0]) == pytest.approx([math.e / (math.e + 1), 1 / (math.e + 1)], rel=1e-15)
    assert cal.softmax([1000.0, 0.0]) == [1.0, 0.0]  # the largest logit comes off first: exp(1000) never taken
    assert cal.softmax([1.0, 0.0], 0.0) == cal.softmax([1.0, 0.0], cal.MIN_TEMPERATURE)
    assert sum(cal.softmax([3.0, -1.0, 0.5, 2.0], 0.7)) == pytest.approx(1.0, abs=1e-15)


def test_nll_is_the_mean_cost_of_the_right_choices():
    assert cal.nll([], []) == 0.0
    assert cal.nll([[0.0, 0.0]], [0]) == pytest.approx(math.log(2), rel=1e-15)
    # Two rows: the right choice at e/(e+1), then at 1/(e+1).
    want = (math.log(1 + 1 / math.e) + math.log(math.e + 1)) / 2
    assert cal.nll([[1.0, 0.0], [1.0, 0.0]], [0, 1]) == pytest.approx(want, rel=1e-15)
    assert cal.nll([[1000.0, 0.0]], [1]) == -math.log(cal.MIN_PROBABILITY)  # floored, not infinite
    with pytest.raises(ValueError):
        cal.nll([[0.0, 0.0]], [0, 1])


def test_fit_temperature_goes_to_the_bracket_edge_a_single_row_asks_for():
    # One row, picked right: the surer the better, so the smallest temperature. Picked wrong: the largest. (Near an
    # edge the nll is flat to the last bit, and a tie narrows from below: the fit stops about one part in 1e8 short.)
    assert cal.fit_temperature([[1.0, 0.0]], [0]) == pytest.approx(0.05, rel=1e-6)
    assert cal.fit_temperature([[1.0, 0.0]], [1]) == pytest.approx(10.0, rel=1e-6)
    assert cal.fit_temperature([[1.0, 0.0]], [0], lo=0.5, hi=2.0) == pytest.approx(0.5, rel=1e-6)
    assert cal.fit_temperature([], []) == 1.0
    for lo, hi in ((0.0, 1.0), (2.0, 1.0), (1.0, 1.0)):
        with pytest.raises(ValueError):
            cal.fit_temperature([[1.0, 0.0]], [0], lo=lo, hi=hi)


def test_fit_temperature_finds_the_temperature_the_choices_were_drawn_at():
    rng = random.Random(7)
    for true_t in (0.5, 2.0):
        rows, targets = [], []
        for _ in range(3000):
            logits = [rng.gauss(0.0, 3.0) for _ in range(4)]
            probs = cal.softmax(logits, true_t)
            rows.append(logits)
            targets.append(rng.choices(range(4), weights=probs)[0])
        fit = cal.fit_temperature(rows, targets)
        assert fit == pytest.approx(true_t, rel=0.1)
        # The least nll of a fine grid over the whole bracket is no smaller than the fit's.
        grid = [math.exp(math.log(0.05) + k * (math.log(10.0) - math.log(0.05)) / 400) for k in range(401)]
        best = min(cal.nll(rows, targets, t) for t in grid)
        assert cal.nll(rows, targets, fit) <= best + 1e-12


def test_brier_is_the_squared_distance_from_the_right_choice():
    assert cal.brier([1.0, 0.0], 0) == 0.0
    assert cal.brier([1.0, 0.0], 1) == 2.0
    assert cal.brier([0.5, 0.5], 0) == 0.5
    assert cal.brier([0.7, 0.2, 0.1], 1) == pytest.approx(0.49 + 0.64 + 0.01, rel=1e-15)


def test_ece_weighs_each_bins_gap_by_its_share():
    assert cal.ece([], []) == 0.0
    assert cal.ece([0.9, 0.9], [1, 0]) == pytest.approx(0.4, rel=1e-15)  # one bin: right half the time at 0.9
    # Two bins: 0.95 right twice (gap 0.05), 0.25 right once in four (gap 0); shares 2/6 and 4/6.
    assert cal.ece([0.95, 0.95, 0.25, 0.25, 0.25, 0.25], [1, 1, 1, 0, 0, 0]) == pytest.approx(0.05 / 3, rel=1e-12)
    # A confidence of 1.0 is in the last bin; 0.0 in the first; a bin's high edge is the next bin's.
    assert cal.ece([1.0], [1]) == 0.0 and cal.ece([1.0], [0]) == 1.0
    assert cal.ece([0.0], [0]) == 0.0
    # Two bins: 0.25 alone in the low one (gap 0.25), 0.5 alone in the high one (gap 0.5), each half the picks.
    assert cal.ece([0.25, 0.5], [0, 1], bins=2) == 0.375
    assert cal.ece([0.4, 0.6], [0, 1], bins=1) == 0.0
    for confidences, corrects, bins in (([0.5], [1, 0], 15), ([0.5], [1], 0), ([1.5], [1], 15), ([-0.1], [0], 15)):
        with pytest.raises(ValueError):
            cal.ece(confidences, corrects, bins)
