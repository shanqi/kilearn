"""T0: the task probe's reading and decoding (`kilearn_run.evals.probes`): the answer a reply gives, a stored measurement
scored again, staged greedy decoding, and a batch decoded in halves. Moved from a downstream project (their names are
kept)."""

import pytest
import torch

from kilearn_run.evals import probes

pytestmark = pytest.mark.t0


def test_the_final_number_reads_gsm8k_answers_and_falls_back_to_the_last_number():
    assert probes.final_number("so the total is 18.\n#### 18") == "18"
    assert probes.final_number("#### 1,234") == "1234"
    assert probes.final_number("#### 3\nassistant\n#### 7") == "3"  # the first answer, not a runaway turn's
    assert probes.first_turn("x #### 3<|im_end|>\nassistant\nmore", "<|im_end|>\n") == "x #### 3"
    assert probes.final_number("She has 5 apples and 3 pears, 8 fruits in all.") == "8"
    assert probes.final_number("no digits here") is None
    assert probes.same_number("18", "18.0") and not probes.same_number("18", "19") and not probes.same_number(None, "1")


def test_a_stored_measurement_is_scored_again_from_its_replies():
    stored = {"scores": [0.0, 1.0], "mean": 0.5,
              "replies": [{"gold": "1,080", "got": "1080"}, {"gold": "3", "got": "4"}]}
    again = probes.rescored(stored)
    assert again["scores"] == [1.0, 0.0] and again["mean"] == 0.5 and stored["scores"] == [0.0, 1.0]


def test_decoding_in_stages_drops_finished_rows_and_gives_each_row_the_same_reply():
    from kilearn import model as km
    from kilearn.testing import tiny_config

    config = tiny_config()
    model = km.build(config, dtype=torch.float32, seed=0).eval()
    torch.manual_seed(3)
    pad, budget, width = 0, 20, 9
    ids = torch.randint(1, config.vocab_size, (6, width))
    mask = torch.ones(6, width, dtype=torch.long)
    for row, padded in enumerate([0, 2, 5, 1, 0, 3]):  # prompts of different lengths, padded on the left
        ids[row, :padded], mask[row, :padded] = pad, 0

    def decode(stage, stop_ids):
        with torch.no_grad():
            return [r.tolist() for r in probes.greedy(model, ids, mask, max_new_tokens=budget, pad_id=pad,
                                                      stop_ids=stop_ids, stage=stage)]

    def reply(tokens, stop_ids):  # up to and with the first stop token: what follows it is padding
        ends = [i for i, t in enumerate(tokens) if t in stop_ids]
        return tokens[:ends[0] + 1] if ends else tokens

    free = decode(0, [config.vocab_size - 1])
    assert all(len(r) == budget for r in free)
    counts = {t: sum(t in r for r in free) for r in free for t in r}
    stop = max(counts, key=lambda t: (counts[t] < len(free), counts[t]))  # a token most rows reach, not all
    whole = [reply(r, [stop]) for r in decode(0, [stop])]
    lengths = sorted(len(r) for r in whole)
    assert lengths[0] < 4 and lengths[-1] == budget and len(set(lengths)) > 3  # rows end in different stages
    for stage in (1, 4, 7, budget, 64):
        assert [reply(r, [stop]) for r in decode(stage, [stop])] == whole


def test_a_batch_that_does_not_fit_is_decoded_in_halves_in_order():
    sizes = []

    def decode(chunk):
        sizes.append(len(chunk))
        if len(chunk) > 3:
            raise torch.OutOfMemoryError("too many rows")
        return [x * 10 for x in chunk]

    assert probes.in_halves(decode, list(range(10))) == [x * 10 for x in range(10)]
    assert sizes == [10, 5, 2, 3, 5, 2, 3]
    assert probes.in_halves(decode, [1, 2]) == [10, 20]

    def never(chunk):
        raise torch.OutOfMemoryError("one row is too many")

    try:
        probes.in_halves(never, [1, 2])
    except torch.OutOfMemoryError:
        pass
    else:
        raise AssertionError("one row that does not fit is an error")
