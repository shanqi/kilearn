"""T0: text measures of a generated draft against the real text (`kilearn_run.evals.text`). The first two tests moved
from a downstream project's tests of its personal-reply probe (their names are kept); the interval over people is
tested here for the first time."""

import pytest

from kilearn_run.evals import text as pp

pytestmark = pytest.mark.t0


def test_measures_read_reproduction_and_repetition():
    m = pp.measures("Good. Marcus", "Good. Marcus")
    assert m["shared_run"] == 2 and m["shared_run_share"] == 1.0 and not m["empty"]
    m = pp.measures("I can cover the morning, Evan. I can cover the morning, Evan.", "I can cover the morning. Marcus")
    assert m["shared_run"] == 5 and m["repeated_4grams"] > 0
    assert pp.measures("", "x")["empty"] and pp.shared_run([], ["a"]) == 0


def test_overlap_is_unigram_f1_with_the_real_reply():
    assert pp.overlap("Good. Marcus", "Good. Marcus") == 1.0
    assert pp.overlap("Nothing shared here", "Good. Marcus") == 0.0
    assert pp.overlap("", "Good. Marcus") == 0.0
    assert pp.overlap("good good marcus", "Good. Marcus") == pytest.approx(2 * 2 / (3 + 2))  # counted as multisets


def test_the_interval_over_people_resamples_people_with_replacement_and_is_seeded():
    assert pp.share_interval({}) == (0.0, 0.0)
    assert pp.share_interval({"one": 0.25}) == (0.25, 0.25)  # one person: no interval to draw
    assert pp.share_interval({"a": 1.0, "b": 0.0}) == (0.0, 1.0)  # two people: one drawn twice, either way
    people = {f"p{i}": i / 8 for i in range(9)}  # nine people, their shares 0, 1/8, ..., 1
    low, high = pp.share_interval(people)
    assert (low, high) == (0.2777777777777778, 0.7083333333333334)  # the 50th and the 1,950th of 2,000 sorted means
    assert pp.share_interval(people) == (low, high)  # the same seed draws the same people
    assert pp.share_interval(people, seed=1) == (0.2916666666666667, 0.7083333333333334)
    assert pp.share_interval(people, draws=400) == (0.2638888888888889, 0.6944444444444444)
