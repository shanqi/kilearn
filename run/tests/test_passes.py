"""T0: spreading a step's forward passes over devices that run at once (`kilearn_run.device.passes.spread`)."""

from __future__ import annotations

import pytest

from kilearn_run.device.passes import spread

pytestmark = pytest.mark.t0


def test_the_largest_pass_goes_first_to_the_share_with_least_so_far():
    sizes = [5, 9, 2, 7, 3]
    assert spread(sizes, 2) == [[1, 4, 2], [3, 0]]  # 9+3+2 = 14 against 7+5 = 12
    assert sorted(i for share in spread(sizes, 3) for i in share) == list(range(5))
    loads = [sum(sizes[i] for i in share) for share in spread(sizes, 2)]
    assert max(loads) - min(loads) <= max(sizes)


def test_ties_go_to_the_first_share_and_the_first_pass_and_idle_shares_are_empty():
    assert spread([4, 4, 4, 4], 2) == [[0, 2], [1, 3]]
    assert spread([1], 3) == [[0], [], []]
    assert spread([], 2) == [[], []]
