"""T0: data order is a pure function of (seed, index), resumable, and every drop is counted."""

import pytest
import torch

from kilearn import data as kd

from kilearn.testing import sequences

pytestmark = pytest.mark.t0


def test_order_is_a_pure_function_of_seed_and_index():
    assert [kd.order(10, 5, i) for i in range(30)] == [kd.order(10, 5, i) for i in range(30)]
    assert [kd.order(10, 5, i) for i in range(10)] != [kd.order(10, 6, i) for i in range(10)]


def test_each_epoch_is_a_permutation():
    for epoch in range(3):
        assert sorted(kd.order(10, 5, epoch * 10 + i) for i in range(10)) == list(range(10))


def test_resuming_at_an_index_reproduces_the_stream():
    full = kd.TokenStream(sequences(), seq_len=16, batch_size=4, seed=2)
    batches = [next(full) for _ in range(5)]
    resumed = kd.TokenStream(sequences(), seq_len=16, batch_size=4, seed=2, start=8)  # after 2 batches of 4
    for expected in batches[2:]:
        assert torch.equal(next(resumed).input_ids, expected.input_ids)


def test_labels_are_inputs_shifted_by_one():
    b = next(kd.TokenStream([[1, 2, 3, 4, 5]], seq_len=8, batch_size=1, seed=0))
    assert b.input_ids[0, :4].tolist() == [1, 2, 3, 4]
    assert b.labels[0, :4].tolist() == [2, 3, 4, 5]
    assert b.loss_mask[0].tolist() == [True] * 4 + [False] * 4


def test_N6_drops_are_counted_and_raise_by_default():
    """The flat_map incident: a source silently yielding nothing. Here a too-long sequence must not vanish quietly."""
    stream = kd.TokenStream([list(range(40))] + sequences(8), seq_len=16, batch_size=4, seed=0)
    with pytest.raises(kd.DropLimitExceeded, match="too_long"):
        for _ in range(4):
            next(stream)


def test_a_sequence_of_exactly_seq_len_plus_one_tokens_is_kept_and_one_more_is_dropped():
    """seq_len positions predict seq_len + 1 tokens: such a sequence fills its row and is kept, not dropped."""
    full = next(kd.TokenStream([list(range(1, 18))], seq_len=16, batch_size=1, seed=0))
    assert full.input_ids[0].tolist() == list(range(1, 17)) and full.labels[0].tolist() == list(range(2, 18))
    assert bool(full.loss_mask.all())
    with pytest.raises(kd.DropLimitExceeded, match="too_long"):  # negative control: one token more is too long
        next(kd.TokenStream([list(range(1, 19))], seq_len=16, batch_size=1, seed=0))


def test_drops_within_an_explicit_budget_are_counted():
    stream = kd.TokenStream([list(range(40))] + sequences(8), seq_len=16, batch_size=4, seed=0, max_drops=10)
    for _ in range(4):
        next(stream)
    assert stream.drops["too_long"] >= 1


def test_the_stream_draws_each_epochs_permutation_once_and_agrees_with_order():
    seqs = sequences(32)
    stream = kd.TokenStream(seqs, seq_len=16, batch_size=1, seed=7)
    assert [stream._at(i) for i in range(70)] == [kd.order(len(seqs), 7, i) for i in range(70)]  # three epochs


def test_a_bounded_stream_ends_loudly_instead_of_cycling():
    stream = kd.TokenStream(sequences(8), seq_len=16, batch_size=4, seed=0, epochs=1)
    next(stream), next(stream)
    with pytest.raises(kd.DataExhausted, match="1 epoch"):
        next(stream)


def test_the_sequences_a_bounded_stream_ends_on_that_fill_no_batch_are_counted():
    """10 sequences in batches of 4: two full batches, and the last 2 sequences fill none. They are not trained, as
    before, and no longer vanish uncounted: the stream and its DataExhausted say how many."""
    stream = kd.TokenStream(sequences(10), seq_len=16, batch_size=4, seed=0, epochs=1)
    assert [len(next(stream).input_ids) for _ in range(2)] == [4, 4] and stream.unbatched == 0
    with pytest.raises(kd.DataExhausted, match="last 2 sequence"):
        next(stream)
    assert stream.unbatched == 2 and stream.position == 10 and not stream.drops
    with pytest.raises(kd.DataExhausted, match="1 epoch"):  # the end stays loud
        next(stream)
    even = kd.TokenStream(sequences(8), seq_len=16, batch_size=4, seed=0, epochs=1)  # negative control: none left
    next(even), next(even)
    with pytest.raises(kd.DataExhausted) as end:
        next(even)
    assert even.unbatched == 0 and "not trained" not in str(end.value)


def test_resume_state_carries_the_drop_count_so_the_budget_continues():
    """Resume state is (position, drops): passed back, the budget continues; dropped on the floor, it restarts."""
    from collections import Counter

    seqs = [list(range(40))] + sequences(8)  # the long sequence is dropped once per epoch
    first = kd.TokenStream(seqs, seq_len=16, batch_size=4, seed=0, max_drops=1)
    while not first.drops:
        next(first)

    resumed = kd.TokenStream(seqs, seq_len=16, batch_size=4, seed=0, max_drops=1, start=first.position,
                             drops=Counter(first.drops))
    batches = 0
    with pytest.raises(kd.DropLimitExceeded):
        while True:  # the next epoch drops the long sequence again, and the continued budget is already spent
            next(resumed)
            batches += 1
    forgotten = kd.TokenStream(seqs, seq_len=16, batch_size=4, seed=0, max_drops=1, start=first.position)
    for _ in range(batches + 1):  # the same stretch of the stream, with the count dropped on the floor
        next(forgotten)
    assert forgotten.drops["too_long"] == 1  # the budget silently restarted
