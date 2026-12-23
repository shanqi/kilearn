"""T0: an episode's recorded calls as training rows (`kilearn_run.rl.rows.episode_rows`)."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from kilearn_run.rl.rows import episode_rows
from kilearn_run.serve import Call, routed

pytestmark = pytest.mark.t0


def _call(prompt, completion, *, lps=None, **kw):
    return Call(prompt_ids=list(prompt), completion_ids=list(completion),
                logprobs=lps if lps is not None else [-0.5 - i / 10 for i in range(len(completion))], **kw)


def _rows(calls, **kw):
    counts = {}
    rows = episode_rows(calls, group="task", reward=1.0, episode=3, counts=counts, **kw)
    return rows, counts


def test_a_call_that_extends_the_row_joins_it_and_keeps_every_sampled_span():
    a = _call([1, 2], [10, 11])
    b = _call([1, 2, 10, 11, 50], [12])  # the tool's token 50, then the model's 12
    (row,), counts = _rows([a, b])
    assert row.ids == [1, 2, 10, 11, 50, 12]
    assert row.sampled == [False, False, True, True, False, True]
    assert row.sampler_logprobs == [-0.5, -0.6, -0.5] and row.calls == [0, 1]
    assert (row.group, row.reward, row.episode) == ("task", 1.0, 3)
    assert counts["merged"] == 1 and counts["active"] == counts["expected"] == 3 and counts["count_mismatch"] == 0


def test_a_rewritten_prompt_starts_a_row_of_its_own():
    rows, counts = _rows([_call([1, 2], [10]), _call([1, 9], [11])])
    assert [r.ids for r in rows] == [[1, 2, 10], [1, 9, 11]] and counts["merged"] == 0


def test_a_call_that_does_not_train_is_left_out_and_breaks_the_chain():
    calls = [_call([1], [10]), _call([5], [6], role="helper", trains=False), _call([1, 10, 7], [11])]
    rows, counts = _rows(calls)
    assert [r.ids for r in rows] == [[1, 10], [1, 10, 7, 11]]
    assert counts["not_policy"] == 1 and counts["policy"] == 2


def test_masked_tokens_stay_as_context_and_a_row_with_nothing_sampled_is_dropped():
    rows, _ = _rows([_call([1], [10, 11, 12], completion_mask=[1, 0, 1])])
    assert rows[0].sampled == [False, True, False, True] and rows[0].sampler_logprobs == [-0.5, -0.7]
    rows, counts = _rows([_call([1], [10], completion_mask=[0])])
    assert rows == [] and counts["active"] == counts["expected"] == 0


def test_a_call_cut_at_its_length_limit_still_trains_and_is_counted():
    rows, counts = _rows([_call([1, 2], [10, 11], finish="length"), _call([1, 2, 10, 11, 3], [12])])
    assert [r.ids for r in rows] == [[1, 2, 10, 11, 3, 12]] and counts["length_finish"] == 1


def test_a_long_row_is_cut_and_ends_its_chain():
    calls = [_call([1, 2, 3], [10, 11, 12]), _call([1, 2, 3, 10, 11, 12], [13])]
    rows, counts = _rows(calls, max_len=5)
    # the first is cut after 11 and ends its chain; the second, cut too, keeps no sampled token and is dropped
    assert [r.ids for r in rows] == [[1, 2, 3, 10, 11]] and rows[0].truncated
    assert rows[0].sampler_logprobs == [-0.5, -0.6]
    assert counts["truncated"] == 2 and counts["truncated_active"] == 2 and counts["merged"] == 0
    assert counts["active"] == counts["expected"] == 2 and counts["count_mismatch"] == 0


def test_a_merge_past_the_limit_starts_a_new_row():
    rows, counts = _rows([_call([1, 2], [10]), _call([1, 2, 10], [11, 12])], max_len=4)
    assert [r.ids for r in rows] == [[1, 2, 10], [1, 2, 10, 11]] and counts["merged"] == 0


@pytest.mark.parametrize("change, counter", [
    ({"lps": [-0.5, float("nan")]}, "nonfinite"),
    ({"lps": [-0.5]}, "mismatch"),
    ({"lps": []}, "missing"),
    ({"completion_mask": [1]}, "mismatch"),
    ({"completion_mask": [1, 2]}, "mismatch"),
    ({"usage": {"completion_tokens": 3}}, "usage_mismatch"),
    ({"version": "old"}, "version_mismatch"),
    ({"model": "other"}, "version_mismatch"),
    ({"served_model": "other"}, "version_mismatch"),
    ({"sampling": {"top_p": 0.9}}, "sampling_mismatch"),
])
def test_a_call_whose_record_is_not_exact_or_not_on_policy_is_left_out(change, counter):
    good = _call([1], [10, 11], version="v1", model="pol", sampling={"top_p": 1.0, "temperature": 1.0})
    kw = {"version": "v1", "model": "pol", "sampling": {"top_p": 1.0, "temperature": 1}}
    lps = change.pop("lps", None)
    bad = _call([1], [10, 11], lps=lps, **{"version": "v1", "model": "pol",
                                           "sampling": {"top_p": 1.0, "temperature": 1.0}, **change})
    rows, counts = _rows([good, bad], **kw)
    assert len(rows) == 1 and rows[0].calls == [0] and counts[counter] == 1


def test_a_negative_id_is_refused():
    rows, counts = _rows([_call([1, -2], [10])])
    assert rows == [] and counts["mismatch"] == 1


def _table(n, seed=0, layers=2, k=2):
    rng = np.random.default_rng(seed)
    return np.stack([np.stack([rng.permutation(6)[:k] for _ in range(layers)]) for _ in range(n)]).astype(np.uint8)


def test_routing_is_required_kept_and_splits_rows_where_it_differs():
    t1 = _table(2, seed=1)  # [1, 2] + [10]: 2 forwarded positions
    t2 = np.concatenate([t1, _table(2, seed=2)])  # the same so far, then 2 more
    calls = [_call([1, 2], [10], routed_experts=routed.encode(t1)),
             _call([1, 2, 10, 7], [11], routed_experts=routed.encode(t2))]
    (row,), counts = _rows(calls, routing=True)
    assert np.array_equal(row.routing, t2) and counts["routing_valid"] == 2 and counts["merged"] == 1
    other = t2.copy()
    other[0] = _table(1, seed=9)[0] if not np.array_equal(_table(1, seed=9)[0], t2[0]) else _table(1, seed=8)[0]
    calls[1] = _call([1, 2, 10, 7], [11], routed_experts=routed.encode(other))
    rows, counts = _rows(calls, routing=True)
    assert len(rows) == 2 and counts["routing_split"] == 1


def test_routing_missing_short_or_never_written_is_refused():
    for bad, counter in ((None, "routing_missing"), (routed.encode(_table(1)), "routing_mismatch"),
                         (routed.encode(np.zeros((2, 2, 2), dtype=np.uint8)), "routing_mismatch")):
        rows, counts = _rows([_call([1, 2], [10], routed_experts=bad)], routing=True)
        assert rows == [] and counts[counter] == 1


@pytest.mark.parametrize("module", ["kilearn_run.rl.rows", "kilearn_run.stages.rows"])
def test_rows_import_no_torch(module):
    """The rows, and the re-export at their old path, load no torch: a sampling node need not have it."""
    code = f"import sys, {module}; print('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          check=True).stdout.strip() == "False"
