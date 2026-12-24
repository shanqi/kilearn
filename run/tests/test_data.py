"""T0: the chat compiler (`kilearn_run.data.chat`), compiled sets (`kilearn_run.data.compiled`) and their streams
(`kilearn_run.data.stream`): what carries loss, what a set's digest holds, how a stream orders, resumes, groups by length
and packs under a positions budget. Moved from a downstream project (their names are kept)."""

import dataclasses
from pathlib import Path

import pytest
import torch
from kilearn.codec import Codec
from kilearn.data import DataExhausted, permutation

from kilearn_run.data import chat, compiled
from kilearn_run.data.stream import Stream, collate, shuffled_labels

pytestmark = pytest.mark.t0

# kilearn's vendored tokenizers: test data in kilearn/tests/fixtures, not in the wheel
TOKENIZERS = Path(__file__).resolve().parents[2] / "kilearn" / "tests" / "fixtures" / "tokenizers"

QWEN_TOKENIZER = TOKENIZERS / "qwen3.8"


def conversations(n: int, split: str, words=("hello", "there", "friend", "how", "are", "you")):
    out = []
    for i in range(n):
        k = 1 + i % 3
        text = " ".join(words[(i + j) % len(words)] for j in range(k))
        messages = ({"role": "user", "content": text}, {"role": "assistant", "content": text})
        out.append(chat.Conversation(id=f"{split}-{i:03d}", split=split, messages=messages))
    return out


def test_the_masked_tokens_decode_to_the_target_text_plus_the_end_of_turn(word_tokenizer):
    codec = Codec.load(word_tokenizer)
    example = chat.render(codec, conversations(1, "train")[0])
    masked = [t for t, m in zip(example.ids, example.target_mask) if m]
    assert codec.decode(masked) == "hello" + codec.end_of_turn("assistant")
    assert not example.target_mask[0]  # the user turn carries no loss


@pytest.mark.skipif(not QWEN_TOKENIZER.is_dir(), reason="kilearn's tokenizer fixtures are in its checkout's kilearn/tests/fixtures, "
                    "which a staged copy (the mutation runner's) does not have")
def test_the_real_qwen_tokenizer_compiles_with_loss_on_the_assistant_turn_only(tmp_path):
    # thinking off, as every pipeline here compiles Qwen; kilearn refuses a reasoning effort, which trains after an
    # empty think block but serves an open one
    with pytest.raises(Exception, match="codec.serving"):
        Codec.load(QWEN_TOKENIZER, template_kwargs={"reasoning_effort": "low"})
    codec = Codec.load(QWEN_TOKENIZER, template_kwargs={"enable_thinking": False})
    c = chat.Conversation(id="a", split="train", messages=(
        {"role": "user", "content": "What is 2+3?"}, {"role": "assistant", "content": "2+3 = 5.\n#### 5"}))
    example = chat.render(codec, c)
    masked = codec.decode([t for t, m in zip(example.ids, example.target_mask) if m])
    assert masked == "2+3 = 5.\n#### 5" + codec.end_of_turn("assistant")
    assert "<think>" not in masked  # the template's empty reasoning block is in the segment, outside the loss
    manifest = chat.compile([c], codec, chat.ChatSpec(seq_len=256, max_drop_rate=0.0), tmp_path / "set",
                            source={"kind": "test"})
    assert manifest["splits"]["train"]["examples"] == 1 and manifest["counts"]["dropped"] == {}


def test_too_long_conversations_are_dropped_and_counted_and_the_rate_is_enforced(word_tokenizer, tmp_path):
    codec = Codec.load(word_tokenizer)
    convs = conversations(12, "train")
    spec = chat.ChatSpec(seq_len=10, max_drop_rate=1.0)
    manifest = chat.compile(convs, codec, spec, tmp_path / "loose", source={"kind": "test"})
    dropped = manifest["counts"]["dropped"].get("too_long", 0)
    assert dropped > 0 and manifest["counts"]["accepted"]["train"] + dropped == 12
    with pytest.raises(compiled.DatasetError, match="drops.exceeded"):
        chat.compile(convs, codec, chat.ChatSpec(seq_len=10, max_drop_rate=0.0), tmp_path / "strict",
                     source={"kind": "test"})


def test_the_compiled_set_is_a_pure_function_of_its_inputs(word_tokenizer, tmp_path):
    codec = Codec.load(word_tokenizer)
    spec = chat.ChatSpec(seq_len=64, max_drop_rate=0.0)
    a = chat.compile(conversations(10, "train"), codec, spec, tmp_path / "a", source={"kind": "test"})
    b = chat.compile(reversed(conversations(10, "train")), codec, spec, tmp_path / "b", source={"kind": "test"})
    assert a["digest"] == b["digest"]
    shards = lambda m: [s["sha256"] for s in m["splits"]["train"]["shards"]]  # noqa: E731
    assert shards(a) == shards(b)


def test_an_edited_manifest_or_a_rewritten_shard_is_refused(word_tokenizer, tmp_path):
    codec = Codec.load(word_tokenizer)
    out = tmp_path / "set"
    chat.compile(conversations(4, "train"), codec, chat.ChatSpec(seq_len=64, max_drop_rate=0.0), out, source={})
    compiled.read(out)
    shard = out / "train-00000.safetensors"
    data = bytearray(shard.read_bytes())
    data[-1] ^= 1
    shard.write_bytes(bytes(data))
    with pytest.raises(compiled.DatasetError, match="dataset.shard"):
        compiled.read(out)
    manifest_path = out / compiled.MANIFEST
    text = manifest_path.read_text(encoding="utf-8").replace('"candidates": 4', '"candidates": 5')
    manifest_path.write_text(text, encoding="utf-8")
    with pytest.raises(compiled.DatasetError, match="dataset.digest"):
        compiled.read(out, verify_shards=False)


def test_the_stream_orders_by_seed_shifts_the_mask_resumes_and_ends_loudly(word_tokenizer, tmp_path):
    codec = Codec.load(word_tokenizer)
    out = tmp_path / "set"
    chat.compile(conversations(10, "train") + conversations(3, "test"), codec,
                 chat.ChatSpec(seq_len=64, max_drop_rate=0.0), out, source={})
    stream = Stream(out, split="train", batch_size=4, seed=7, epochs=1)
    first = next(stream)
    order = permutation(10, 7, 0)[:4].tolist()
    expected_rows = [stream.row(r) for r in order]
    assert first.input_ids.shape[0] == 4
    assert first.labels[0, : len(expected_rows[0][0]) - 1].tolist() == expected_rows[0][0][1:]
    # the stored mask marks target tokens; the batch's mask marks the positions that predict them, one earlier
    assert first.loss_mask[0].tolist()[: len(expected_rows[0][1]) - 1] == expected_rows[0][1][1:]
    assert stream.position == 4
    resumed = Stream(out, split="train", batch_size=4, seed=7, start=4, epochs=1)
    second, second_again = next(stream), next(resumed)
    assert torch.equal(second.input_ids, second_again.input_ids)
    next(stream)  # the short last batch
    with pytest.raises(DataExhausted):
        next(stream)
    fixed = Stream(out, split="test", batch_size=2, seed=0).fixed(3)
    assert sum(b.input_ids.shape[0] for b in fixed) == 3


def test_collate_refuses_an_example_longer_than_the_recipe_seq_len():
    with pytest.raises(ValueError, match="exceeds"):
        collate([([1, 2, 3, 4, 5], [False, False, True, True, True])], seq_len=4)


def test_shuffled_labels_keep_the_targets_marginal_and_are_deterministic():
    batch = collate([([5, 6, 7, 8, 9, 10], [False, False, True, True, True, True])])
    a = shuffled_labels(batch, seed=1, step=3)
    b = shuffled_labels(batch, seed=1, step=3)
    assert torch.equal(a.labels, b.labels)
    assert sorted(a.labels[batch.loss_mask].tolist()) == sorted(batch.labels[batch.loss_mask].tolist())
    assert torch.equal(a.labels[~batch.loss_mask], batch.labels[~batch.loss_mask])


def test_length_grouping_sorts_within_blocks_and_still_sees_every_example_once(word_tokenizer, tmp_path):
    codec = Codec.load(word_tokenizer)
    out = tmp_path / "set"
    chat.compile(conversations(40, "train"), codec, chat.ChatSpec(seq_len=64, max_drop_rate=0.0), out, source={})
    plain = Stream(out, split="train", batch_size=4, seed=3, epochs=1)
    grouped = Stream(out, split="train", batch_size=4, seed=3, epochs=1, length_grouping=True, grouping_batches=5)
    seen_plain, seen_grouped, widths_plain, widths_grouped = [], [], [], []
    for stream, seen, widths in ((plain, seen_plain, widths_plain), (grouped, seen_grouped, widths_grouped)):
        try:
            while True:
                b = next(stream)
                widths.append(b.input_ids.shape[1])
                seen.extend(tuple(lab[m].tolist()) for lab, m in zip(b.labels, b.loss_mask))  # the target text ids
        except DataExhausted:
            pass
    assert sorted(seen_plain) == sorted(seen_grouped) and len(seen_grouped) == 40
    assert sum(widths_grouped) <= sum(widths_plain)  # less padding, never more
    again = Stream(out, split="train", batch_size=4, seed=3, epochs=1, length_grouping=True, grouping_batches=5)
    assert torch.equal(next(again).input_ids, Stream(out, split="train", batch_size=4, seed=3, epochs=1,
                                                      length_grouping=True, grouping_batches=5).__next__().input_ids)


def test_a_length_grouped_stream_resumes_mid_block_and_does_not_order_batches_by_length(word_tokenizer, tmp_path):
    codec = Codec.load(word_tokenizer)
    out = tmp_path / "set"
    chat.compile(conversations(40, "train"), codec, chat.ChatSpec(seq_len=64, max_drop_rate=0.0), out, source={})

    def stream(start=0):
        return Stream(out, split="train", batch_size=4, seed=3, epochs=2, start=start, length_grouping=True,
                      grouping_batches=5)

    whole = stream()
    batches, positions = [], []
    for _ in range(20):  # two epochs of 40 examples: four blocks of five batches
        batches.append(next(whole))
        positions.append(whole.position)
    assert positions == [4 * (i + 1) for i in range(20)]
    with pytest.raises(DataExhausted):
        next(whole)
    for done in (1, 3, 5, 7, 12, 19):  # resumed after `done` batches, mid-block and at a block boundary
        resumed = stream(start=positions[done - 1])
        for expected in batches[done:done + 3]:
            got = next(resumed)
            assert torch.equal(got.input_ids, expected.input_ids) and torch.equal(got.loss_mask, expected.loss_mask)
    widths = [b.input_ids.shape[1] for b in batches]
    assert widths[0] == max(widths[:5])  # the run's first batch is its block's longest
    blocks = [widths[k:k + 5] for k in range(0, 20, 5)]
    assert any(block != sorted(block, reverse=True) for block in blocks)  # not handed out longest to shortest
    with pytest.raises(ValueError, match="batch boundary"):
        next(stream(start=2))


def test_packing_fits_the_budget_in_the_fewest_batches_and_keeps_every_row():
    rows = [([i] * n, [False] + [True] * (n - 1)) for i, n in enumerate([9, 3, 5, 3, 8, 2, 4, 3])]
    from kilearn_run.data.stream import pack

    batches = pack(rows, positions=20, seq_len=16)
    shapes = [tuple(b.input_ids.shape) for b in batches]
    assert shapes == [(2, 8), (4, 4), (2, 2)]  # [9, 8], [5, 4, 3, 3], [3, 2]; a batch holds one token fewer per row
    assert all((b.input_ids.shape[1] + 1) * b.input_ids.shape[0] <= 20 for b in batches)
    seen = sorted(int(row[0]) for b in batches for row in b.input_ids)
    assert seen == list(range(8))  # every row once
    assert sum(int(b.loss_mask.sum()) for b in batches) == sum(n - 1 for n in [9, 3, 5, 3, 8, 2, 4, 3])
    assert len(pack(rows, positions=9 * 8, seq_len=16)) == 1  # a budget that holds the step is one forward pass
    assert [b.input_ids.shape[0] for b in pack(rows, positions=4, seq_len=16)][:2] == [1, 1]  # wider than the budget
    with pytest.raises(ValueError, match="seq_len"):
        pack(rows, positions=20, seq_len=8)


def test_packing_for_several_passes_at_once_makes_even_batches_in_a_multiple_of_them():
    from kilearn_run.data.stream import pack

    lengths = [40, 38, 33, 30, 28, 26, 25, 22, 20, 19, 18, 17, 15, 14, 12, 12, 11, 10, 9, 9, 8, 8, 7, 6]
    rows = [([i] * n, [False] + [True] * (n - 1)) for i, n in enumerate(lengths)]

    def size(b):
        return b.input_ids.shape[0] * (b.input_ids.shape[1] + 1)

    def held(batches):
        return sorted(int(row[0]) for b in batches for row in b.input_ids)

    fewest = pack(rows, positions=120, seq_len=64)
    assert pack(rows, positions=120, seq_len=64, passes=1)[0].input_ids.shape == fewest[0].input_ids.shape
    assert len(fewest) == 5 and max(size(b) for b in fewest) == 120  # five in turn, filled to the budget
    # four at once: five would make one replica run two, so eight smaller ones, two a replica
    even = pack(rows, positions=120, seq_len=64, passes=4)
    assert len(even) == 8 and held(even) == held(fewest) == list(range(len(rows)))
    assert max(size(b) for b in even) < max(size(b) for b in fewest)
    # a budget that holds the step in four: four even passes, none near the budget, where the fewest is three
    roomy = pack(rows, positions=240, seq_len=64, passes=4)
    assert len(pack(rows, positions=240, seq_len=64)) == 3 and len(roomy) == 4
    assert max(size(b) for b in roomy) <= 160 and held(roomy) == held(fewest)
    # no size smaller than the one chosen holds the rows in that many batches
    smallest = max(size(b) for b in roomy)
    assert len(pack(rows, positions=smallest - 1, seq_len=64)) > 4
    # more passes at once than rows: a row each; and a row wider than the budget is still a batch of its own
    assert [b.input_ids.shape[0] for b in pack(rows[:3], positions=120, seq_len=64, passes=8)] == [1, 1, 1]
    assert [b.input_ids.shape[0] for b in pack(rows, positions=30, seq_len=64, passes=4)][:2] == [1, 1]
    with pytest.raises(ValueError, match="passes"):
        pack(rows, positions=120, seq_len=64, passes=0)


def test_a_step_under_a_positions_budget_holds_the_rows_of_the_step_without_one(word_tokenizer, tmp_path):
    codec = Codec.load(word_tokenizer)
    out = tmp_path / "set"
    chat.compile(conversations(40, "train"), codec, chat.ChatSpec(seq_len=64, max_drop_rate=0.0), out, source={})

    def stream():
        return Stream(out, split="train", batch_size=2, seed=3, epochs=1, length_grouping=True, grouping_batches=8)

    def targets(batches):
        return sorted(tuple(lab[m].tolist()) for b in batches for lab, m in zip(b.labels, b.loss_mask))

    plain, packed = stream(), stream()
    for _ in range(5):  # 5 steps of 4 micro-batches of 2 rows: the whole split
        a, b = plain.step(4), packed.step(4, positions=64)
        assert targets(a) == targets(b) and plain.position == packed.position
        assert len(a) == 4 and len(b) < 4
        assert all(x.input_ids.shape[0] * (x.input_ids.shape[1] + 1) <= 64 for x in b)
    with pytest.raises(DataExhausted):
        packed.step(4, positions=64)
    # the evaluation's fixed items are packed to the same budget, and say which item each row is
    held = Stream(out, split="train", batch_size=8, seed=3)
    plain, order = held.fixed(20), held.fixed_order(20, positions=64)
    under = held.fixed(20, positions=64)
    assert [b.input_ids.shape[0] for b in plain] == [8, 8, 4] and held.fixed_order(20) == list(range(20))
    assert all(x.input_ids.shape[0] * (x.input_ids.shape[1] + 1) <= 64 for x in under) and len(under) > 3
    assert sorted(order) == list(range(20)) and targets(under) == targets(plain)
    rows = [(lab[m].tolist()) for b in under for lab, m in zip(b.labels, b.loss_mask)]
    assert [rows[order.index(i)] for i in range(20)] == [lab[m].tolist() for b in plain
                                                         for lab, m in zip(b.labels, b.loss_mask)]


def test_the_held_out_rows_may_be_drawn_across_a_key_and_are_the_same_rows_under_a_budget(word_tokenizer, tmp_path):
    """`eval.draw`: a split sorted by id is not read from its first stratum only. The rows are `compiled.draw`'s,
    batched in canonical order, or packed under a positions budget as the first rows are; a key the split lacks is
    refused."""
    codec = Codec.load(word_tokenizer)
    out = tmp_path / "set"
    held = [dataclasses.replace(c, meta={"part": "early" if i < 12 else "late"})
            for i, c in enumerate(conversations(16, "test"))]
    chat.compile(conversations(4, "train") + held, codec, chat.ChatSpec(seq_len=64, max_drop_rate=0.0), out,
                 source={})
    stream = Stream(out, split="test", batch_size=4, seed=0)
    draw = {"by": "part", "seed": 0}
    positions, record = Stream.drawn(out, stream.manifest, "test", 8, draw)
    assert record == {"kind": "stratified", "by": "part", "seed": 0, "strata": {"early": 6, "late": 2}}
    assert positions == compiled.draw(compiled.metas_of(out, stream.manifest, "test"), 8, by="part")[0]
    assert positions == sorted(positions) and positions[-1] >= 12  # the first 8 rows would all be early
    assert stream.fixed_order(8, draw=draw) == positions and stream.fixed_order(8) == list(range(8))
    assert sorted(stream.fixed_order(8, positions=64, draw=draw)) == positions

    def targets(batches):
        return sorted(tuple(lab[m].tolist()) for b in batches for lab, m in zip(b.labels, b.loss_mask))

    rows = [stream.row(r)[:2] for r in positions]
    assert targets(stream.fixed(8, draw=draw)) == targets([collate(rows[:4]), collate(rows[4:])])
    assert targets(stream.fixed(8, positions=64, draw=draw)) == targets(stream.fixed(8, draw=draw))
    assert targets(stream.fixed(8, draw=draw)) != targets(stream.fixed(8))
    with pytest.raises(compiled.DatasetError, match="has no 'subject' to be drawn by"):
        stream.fixed(8, draw={"by": "subject", "seed": 0})


def test_the_same_data_compiled_from_another_folder_has_the_same_digest(word_tokenizer, tmp_path):
    # until 2026-12-05 (an earlier schema) the tokenizer's folder was part of the digest: the
    # same data compiled on a Mac and on the cluster had two digests, and so did the lineage of every checkpoint
    # trained on it
    import shutil

    moved = tmp_path / "elsewhere" / "tok"
    shutil.copytree(word_tokenizer, moved)
    spec = chat.ChatSpec(seq_len=64, max_drop_rate=0.0)
    a = chat.compile(conversations(6, "train"), Codec.load(word_tokenizer), spec, tmp_path / "a",
                     source={"kind": "test"}, location={"source": "/one/folder"})
    b = chat.compile(conversations(6, "train"), Codec.load(moved), spec, tmp_path / "b",
                     source={"kind": "test"}, location={"source": "/another/folder"})
    assert a["schema"] == b["schema"] == compiled.SCHEMA and "directory" not in a["codec"]
    assert a["digest"] == b["digest"]
    assert compiled.location_of(compiled.read(tmp_path / "b")) == {"source": "/another/folder", "tokenizer": str(moved)}
    # negative control: what the set holds is still in its digest
    c = chat.compile(conversations(6, "train"), Codec.load(moved), spec, tmp_path / "c", source={"kind": "other"})
    assert c["digest"] != a["digest"]


def test_a_codec_record_carrying_a_folder_is_refused_and_location_is_checked(word_tokenizer, tmp_path):
    example = chat.render(Codec.load(word_tokenizer), conversations(1, "train")[0])
    common = dict(splits={"train": [example]}, source={}, compiler={}, counts={})
    with pytest.raises(compiled.DatasetError, match="codec.directory"):
        compiled.write(tmp_path / "a", codec={"tokenizer_sha256": "x", "directory": "/somewhere"}, **common)
    with pytest.raises(compiled.DatasetError, match="location"):
        compiled.write(tmp_path / "b", codec={"tokenizer_sha256": "x"}, location={"tokenizer": 3}, **common)
    m = compiled.write(tmp_path / "c", codec={"tokenizer_sha256": "x"}, location={"answers": ["/a", "/b"]}, **common)
    assert compiled.location_of(m) == {"answers": ["/a", "/b"]}
