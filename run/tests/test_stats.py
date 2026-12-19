"""T0: paired statistics (kilearn_run.evals.stats) on cases worked by hand."""

import math
import random

import pytest

from kilearn_run.evals import stats

pytestmark = pytest.mark.t0


def test_mcnemar_is_the_exact_two_sided_sign_test():
    assert stats.mcnemar(0, 0) == 1.0 and stats.mcnemar(1, 0) == 1.0 and stats.mcnemar(5, 5) == 1.0
    assert stats.mcnemar(0, 25) == 2 / 2 ** 25
    assert stats.mcnemar(3, 1) == stats.mcnemar(1, 3) == 2 * (1 + 4) / 16
    assert stats.mcnemar(12, 30) == pytest.approx(2 * sum(math.comb(42, i) for i in range(13)) / 2 ** 42, rel=1e-15)
    with pytest.raises(ValueError):
        stats.mcnemar(-1, 2)


def test_wilcoxon_exact_on_small_samples():
    assert stats.wilcoxon([]) == 1.0 and stats.wilcoxon([0.0, 1e-13]) == 1.0
    assert stats.wilcoxon([1, 2, 3, 4, 5]) == 2 / 32  # every sign positive: 1 of 32 flips is as extreme
    # W+ = 10, W- = 5: the sign flips whose positive rank sum is at most 5 are {}, 5 singles and {1,2}, {1,3}, {1,4},
    # {2,3}: 10 of 32.
    assert stats.wilcoxon([1, 2, 3, 4, -5]) == stats.wilcoxon([-1, -2, -3, -4, 5]) == 2 * 10 / 32
    # Ties: |d| 1, 1, 2 have mean ranks 1.5, 1.5, 3; W+ = 4.5, W- = 1.5. Flips with a positive sum of at most 1.5: the
    # empty one and each single 1.5, 3 of 8.
    assert stats.wilcoxon([1, -1, 2]) == 2 * 3 / 8


def test_wilcoxon_uses_the_normal_approximation_past_the_exact_limit():
    r = random.Random(3)
    diffs = [r.choice([-1.0, -0.5, 0.5, 1.0, 1.0]) for _ in range(40)]
    exact = stats.wilcoxon(diffs, exact_up_to=40)
    normal = stats.wilcoxon(diffs)
    assert normal != exact and normal == pytest.approx(exact, abs=0.02)
    # By hand, 20 differences of +1 and 10 of -1: all tied at rank 15.5, so W = 10 x 15.5 = 155 against a mean of
    # 30 x 31 / 4 = 232.5; the variance 30 x 31 x 61 / 24 less the ties' 30 (30^2 - 1) / 48; half a rank of continuity.
    z = (232.5 - 155 - 0.5) / math.sqrt(30 * 31 * 61 / 24 - 30 * (30 ** 2 - 1) / 48)
    assert stats.wilcoxon([1.0] * 20 + [-1.0] * 10) == pytest.approx(math.erfc(z / math.sqrt(2)), rel=1e-12)


def test_bootstrap_of_values_and_of_clusters():
    assert stats.bootstrap([]) == (0.0, 0.0, 0.0) and stats.bootstrap([0.25]) == (0.0, 0.25, 0.25)
    assert stats.bootstrap([1.0] * 9, resamples=100) == (0.0, 1.0, 1.0)
    values = [1.0, 0.0, 0.0, 1.0, 1.0, -1.0, 0.0, 1.0]
    se, low, high = stats.bootstrap(values, resamples=4000, seed=5)
    # The mean's standard error, sqrt(var / n): var = 5/8 - (3/8)^2 = 31/64.
    assert low < sum(values) / 8 < high and se == pytest.approx(math.sqrt(31 / 64 / 8), rel=0.05)
    assert stats.bootstrap(values, resamples=4000, seed=5) == (se, low, high)  # the seed fixes it
    # Half ones, half zeros: the mean 0.5 with a standard error of 0.05, so the 95% interval is close to 0.5 +- 0.1,
    # well inside the range of the resampled means.
    assert stats.bootstrap([0.0] * 50 + [1.0] * 50, resamples=2000, seed=1)[1:] == (0.4, 0.6)
    # Clusters move together: an interval over them is wider than one over their members taken one by one.
    tied = [v for v in values for _ in range(5)]
    narrow = stats.bootstrap(tied, resamples=4000, seed=5)
    wide = stats.bootstrap(tied, clusters=[i // 5 for i in range(40)], resamples=4000, seed=5)
    assert wide[0] > 2 * narrow[0] and wide[1] <= narrow[1] and wide[2] >= narrow[2]
    assert stats.bootstrap([0.5, 0.5], clusters=["a", "a"]) == (0.0, 0.5, 0.5)
    with pytest.raises(ValueError, match="cluster labels"):
        stats.bootstrap([1.0, 2.0], clusters=["a"])
    with pytest.raises(ValueError):
        stats.bootstrap([1.0, 2.0], resamples=0)



def test_percentile_is_the_nearest_rank():
    assert stats.percentile([], 0.5) is None
    assert stats.percentile([7], 0.0) == stats.percentile([7], 1.0) == 7.0
    ten = [10, 1, 9, 2, 8, 3, 7, 4, 6, 5]
    assert stats.percentile(ten, 0.5) == 5.0  # ceil(5) - 1: the fifth smallest, not 5.5
    assert stats.percentile(ten, 0.95) == 10.0 and stats.percentile(ten, 0.91) == 10.0
    assert stats.percentile(ten, 0.9) == 9.0
    assert stats.percentile(ten, 0.0) == stats.percentile(ten, 0.1) == 1.0 and stats.percentile(ten, 1.0) == 10.0
    assert stats.percentile([3, 1, 2], 0.5) == 2.0 and stats.percentile([4, 1, 3, 2], 0.5) == 2.0
    for q in (-0.01, 1.01, 50):
        with pytest.raises(ValueError):
            stats.percentile(ten, q)


def test_percentile_is_a_value_at_least_q_of_them_reach():
    rng = random.Random(11)
    for _ in range(500):
        values = [rng.choice([0.5, 1, 2, 2, 3.25, 10, 100]) * rng.randint(1, 4) for _ in range(rng.randint(1, 40))]
        q = rng.choice([0.0, 0.05, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0, rng.random()])
        p = stats.percentile(values, q)
        assert p in values
        assert sum(v <= p for v in values) >= q * len(values)  # at least a q share at or below it
        assert all(sum(v <= x for v in values) < q * len(values) for x in values if x < p)  # and none smaller is
