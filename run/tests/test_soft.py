"""T0: the soft set (`kilearn_run.data.soft`), its stream and the soft signal (`kilearn_run.signals`): training on a
teacher's probabilities for the tokens it wrote. Moved from a downstream project (their names are kept)."""

import math

import pytest
import torch
from kilearn.codec import Codec
from kilearn.signals import Batch

from kilearn_run import recipe as rc
from kilearn_run.data import chat, compiled, soft
from kilearn_run.data.stream import SOFT_WEIGHT, SoftIds, SoftStream, Stream, collate
from kilearn_run.device import backend_for
from kilearn_run.device.replicated import ReplicatedBackend
from kilearn_run.run.runner import Runner
from kilearn_run.signals import SoftTargets
from kilearn_run.testing import VALID, variant

pytestmark = pytest.mark.t0

WORDS = ("hello", "there", "friend", "how", "are", "you", "today", "fine", "thanks")
P_WRITTEN = 0.7
FLOOR = -(P_WRITTEN * math.log(P_WRITTEN) + (1 - P_WRITTEN) * math.log(1 - P_WRITTEN))   # 0.611 nats


def word_id(codec, word: str) -> int:
    return codec.tokenizer.encode(word, add_special_tokens=False)[0]


def taught_task(codec, n: int, split: str, seed: int):
    """The teacher repeats the user's words, and at every word it nearly wrote that word's neighbour instead: 0.7
    for the word, 0.3 for the next in WORDS. A student that learns the probabilities ends at their entropy, 0.611
    nats a word; one that learns only the written words would go to zero."""
    g = torch.Generator().manual_seed(seed)
    token = {w: word_id(codec, w) for w in WORDS}
    out = []
    for i in range(n):
        k = int(torch.randint(1, 5, (1,), generator=g))
        idx = torch.randint(0, len(WORDS), (k,), generator=g).tolist()
        text = " ".join(WORDS[j] for j in idx)
        c = chat.Conversation(id=f"{split}-{i:04d}", split=split,
                              messages=({"role": "user", "content": text}, {"role": "assistant", "content": text}))
        tokens = [(token[WORDS[j]], [(token[WORDS[j]], math.log(P_WRITTEN)),
                                     (token[WORDS[(j + 1) % len(WORDS)]], math.log(1 - P_WRITTEN))]) for j in idx]
        out.append(soft.Taught(c, tokens))
    return out


def soft_set(tmp_path, word_tokenizer, n=64, held=8, rows=2):
    codec = Codec.load(word_tokenizer)
    data = tmp_path / "soft"
    manifest = soft.compile(taught_task(codec, n, "train", 1) + taught_task(codec, held, "test", 2), codec,
                            chat.ChatSpec(seq_len=32, max_drop_rate=0.0), data, rows=rows, source={"kind": "soft-task"})
    return data, manifest


def test_soften_keeps_the_written_token_first_and_the_likeliest_others_summing_to_one():
    ids, mask = [9, 9, 5, 6, 2], [False, False, True, True, True]
    tokens = [(5, [(7, math.log(0.2)), (5, math.log(0.5)), (8, math.log(0.25)), (4, math.log(0.004))]),
              (6, [(6, math.log(0.999))])]
    out, aligned = soft.soften(ids, mask, tokens, rows=3, min_p=0.01)
    assert aligned and [[t for t, _ in s] for s in out] == [[5, 8, 7], [6], [2]]   # 4 is under min_p; 2 was not taught
    assert [p for _, p in out[0]] == pytest.approx([0.5 / 0.95, 0.25 / 0.95, 0.2 / 0.95])
    assert out[1] == [[6, 1.0]] and out[2] == [[2, 1.0]]
    two, _ = soft.soften(ids, mask, tokens, rows=2, min_p=0.01)
    assert [t for t, _ in two[0]] == [5, 8] and sum(p for _, p in two[0]) == pytest.approx(1.0)


def test_a_teacher_that_wrote_other_tokens_leaves_hard_labels():
    ids, mask = [9, 5, 6], [False, True, True]
    out, aligned = soft.soften(ids, mask, [(5, [(5, -0.1)]), (7, [(7, -0.1)])], rows=3, min_p=0.01)
    assert not aligned and out == [[[5, 1.0]], [[6, 1.0]]]
    longer = [(5, [(5, -0.1)])] * 3
    assert soft.soften(ids, mask, longer, rows=3, min_p=0.01) == ([[[5, 1.0]], [[6, 1.0]]], False)
    with pytest.raises(compiled.DatasetError, match="soft.written"):
        soft.soften(ids, mask, [(5, [(7, -0.1)])], rows=3, min_p=0.01)
    with pytest.raises(compiled.DatasetError, match="soft.logprob"):
        soft.soften(ids, mask, [(5, [(5, 0.5)])], rows=3, min_p=0.01)


def test_collate_writes_a_row_for_each_rank_of_candidate():
    a = SoftIds([3, 4, 5, 6, 7])
    a.soft = [[[6, 0.7], [9, 0.2], [8, 0.1]], [[7, 1.0]]]
    b = SoftIds([3, 6, 7])
    b.soft = [[[6, 0.6], [5, 0.4]], [[7, 1.0]]]
    batch = collate([(a, [False, False, False, True, True]), (b, [False, True, True])])
    assert batch.input_ids.shape == (5, 4)                                   # three rows for a, two for b
    assert batch.input_ids[0].tolist() == batch.input_ids[1].tolist() == batch.input_ids[2].tolist()
    assert [row[2] for row in batch.labels[:3].tolist()] == [6, 9, 8]        # the three candidates for token 6
    assert [row[3] for row in batch.labels[:3].tolist()] == [7, 7, 7]        # one candidate: later ranks keep the label
    w = batch.fields[SOFT_WEIGHT]
    assert w[:3, 2].tolist() == pytest.approx([0.7, 0.2, 0.1]) and w[:3, 3].tolist() == [1.0, 0.0, 0.0]
    assert w[3:, 0].tolist() == pytest.approx([0.6, 0.4]) and batch.labels[3:, 0].tolist() == [6, 5]
    assert w.sum().item() == pytest.approx(4.0)                              # one for each target token
    assert bool(((w > 0) <= batch.loss_mask).all())
    wrong = SoftIds([3, 4, 5])
    wrong.soft = [[[9, 1.0]]]
    with pytest.raises(ValueError, match="own token first"):
        collate([(wrong, [False, False, True])])


def test_the_soft_loss_is_the_cross_entropy_to_the_candidates_probabilities():
    weight = torch.tensor([[0.0, 0.7, 1.0], [0.0, 0.3, 0.0]])
    batch = Batch(input_ids=torch.zeros(2, 3, dtype=torch.long), labels=torch.zeros(2, 3, dtype=torch.long),
                  loss_mask=torch.tensor([[False, True, True], [False, True, True]]), fields={SOFT_WEIGHT: weight})
    tlp = torch.log(torch.tensor([[0.9, 0.5, 0.8], [0.9, 0.25, 0.8]]))
    s = SoftTargets()
    total = (s.loss(tlp, batch) * s.weight(batch)).sum().item()
    assert total == pytest.approx(-(0.7 * math.log(0.5) + 0.3 * math.log(0.25) + math.log(0.8)))
    assert s.weight(batch).sum().item() == 2.0 and not bool(s.excluded(tlp, batch).any())
    assert s.name == "soft" and s.aggregation == "token" and s.required_fields == (SOFT_WEIGHT,)


def test_a_soft_recipe_is_declared_by_its_signal_and_takes_no_pair_settings():
    assert rc.from_dict(variant(signals=[{"kind": "soft"}], controls=[])).signals[0].kind == "soft"
    with pytest.raises(rc.RecipeError, match="pair signal"):
        rc.from_dict(variant(signals=[{"kind": "soft", "beta": 0.5}], controls=[]))
    assert rc.from_dict(VALID).digest == rc.from_dict(variant()).digest      # older recipes keep their digest


def test_a_soft_set_trains_on_candidate_rows_and_is_evaluated_plain(tmp_path, word_tokenizer):
    data, manifest = soft_set(tmp_path, word_tokenizer)
    record = manifest["source"]["soft"]
    assert record["rows"] == 2 and record["aligned"] == 72 and record["unaligned"] == 0
    assert record["candidates"] > record["target_positions"]
    stream = SoftStream(data, split="train", batch_size=4, seed=0)
    assert stream.rows_per_unit == 2 and stream.n == 64
    batch = next(stream)
    assert batch.input_ids.shape[0] == 8 and batch.input_ids[0].tolist() == batch.input_ids[1].tolist()
    w = batch.fields[SOFT_WEIGHT]
    pair_sum = w[0::2] + w[1::2]
    assert bool(((pair_sum == 0) | ((pair_sum - 1).abs() < 1e-6)).all())     # a position's weights sum to one
    assert w.sum().item() == pytest.approx(batch.loss_mask[0::2].sum().item())
    assert bool((w[1::2].sum(1) > 0).all()) and bool((batch.labels[0::2] != batch.labels[1::2]).any())
    packed = stream.step(2, positions=40)
    assert all(b.input_ids.shape[0] * b.input_ids.shape[1] <= 40 for b in packed)
    plain = stream.fixed(8)
    assert sum(b.input_ids.shape[0] for b in plain) == 8 and not plain[0].fields
    with pytest.raises(compiled.DatasetError, match="dataset.soft"):
        SoftStream(tmp_path / "missing-soft", split="train", batch_size=4, seed=0, manifest={
            **manifest, "source": {"kind": "plain"}})
    assert Stream(data, split="test", batch_size=4, seed=0).n == 8


def test_an_unaligned_example_is_kept_with_hard_labels_and_counted(tmp_path, word_tokenizer):
    codec = Codec.load(word_tokenizer)
    task = taught_task(codec, 8, "train", 1)
    thanks = word_id(codec, "thanks")
    wrong = soft.Taught(task[0].conversation, [(thanks, [(thanks, -0.1)])] * 9)
    manifest = soft.compile([wrong] + task[1:], codec, chat.ChatSpec(seq_len=32, max_drop_rate=0.0), tmp_path / "s",
                            rows=2, source={"kind": "soft-task"})
    assert manifest["source"]["soft"]["unaligned"] == 1 and manifest["source"]["soft"]["aligned"] == 7
    assert manifest["counts"]["accepted"] == {"train": 8}
    with pytest.raises(compiled.DatasetError, match="soft.turns"):
        two = chat.Conversation(id="x", split="train", messages=task[0].conversation.messages * 2)
        soft.compile([soft.Taught(two, [])], codec, chat.ChatSpec(seq_len=32, max_drop_rate=0.0), tmp_path / "t",
                     source={"kind": "soft-task"})


def soft_recipe(tmp_path, word_tokenizer, **changes):
    from kilearn_run.testing import bf16_base

    data, _ = soft_set(tmp_path, word_tokenizer)
    settings = dict(base=str(bf16_base(tmp_path, word_tokenizer)), data=str(data), precision="bf16", base_dtype="bf16",
                    steps=4, controls=[], signals=[{"kind": "soft"}], optimizer__lr=2e-2,
                    params={"kind": "lora", "targets": ["q_proj", "v_proj", "in_proj_qkv"], "rank": 4, "alpha": 8.0},
                    batch={"rows": 8, "micro_batches": 2, "seq_len": 32, "positions": 48},
                    schedule={"kind": "cosine", "warmup_steps": 2, "min_lr_ratio": 0.1},
                    eval={"every": 2, "split": "test", "rows": 8}, checkpoint={"every": 2, "keep": 1},
                    length_grouping=True)
    return rc.from_dict(variant(**{**settings, **changes}))


def evals(folder):
    return [e for e in folder.events() if e["kind"] == "eval"]


def constant_task(codec, n: int, split: str, seed: int):
    """Whatever the user says, the teacher answers "fine thanks", and at each of the two words it gave the word 0.7
    and one other word 0.3. The best a student can do is those probabilities: 0.611 nats a word under the soft loss,
    and -log 0.7 = 0.357 on the written words. A student of the written words alone would head for zero on both."""
    g = torch.Generator().manual_seed(seed)
    fine, thanks, hello, there = (word_id(codec, w) for w in ("fine", "thanks", "hello", "there"))
    tokens = [(fine, [(fine, math.log(P_WRITTEN)), (hello, math.log(1 - P_WRITTEN))]),
              (thanks, [(thanks, math.log(P_WRITTEN)), (there, math.log(1 - P_WRITTEN))])]
    out = []
    for i in range(n):
        said = WORDS[int(torch.randint(0, len(WORDS), (1,), generator=g))]
        c = chat.Conversation(id=f"{split}-{i:04d}", split=split,
                              messages=({"role": "user", "content": said},
                                        {"role": "assistant", "content": "fine thanks"}))
        out.append(soft.Taught(c, tokens))
    return out


@pytest.mark.slow
def test_a_soft_run_learns_the_teachers_probabilities_not_only_its_words(tmp_path, word_tokenizer, tiny_base,
                                                                         tiny_records):
    codec = Codec.load(word_tokenizer)
    data = tmp_path / "soft"
    soft.compile(constant_task(codec, 256, "train", 1) + constant_task(codec, 16, "test", 2), codec,
                 chat.ChatSpec(seq_len=32, max_drop_rate=0.0), data, rows=2, source={"kind": "soft-task"})
    recipe = rc.from_dict(variant(base=str(tiny_base), data=str(data), steps=80, controls=[], optimizer__lr=2e-2,
                                  signals=[{"kind": "soft"}], length_grouping=True,
                                  schedule={"kind": "cosine", "warmup_steps": 6, "min_lr_ratio": 0.1},
                                  batch={"rows": 16, "micro_batches": 2, "seq_len": 32, "positions": 192},
                                  eval={"every": 40, "split": "test", "rows": 16}, checkpoint={"every": 0, "keep": 1}))
    run = Runner(recipe, tmp_path / "runs", backend=backend_for("torch:cpu"), name="learn",
                 records_dir=tiny_records).run()
    assert run.status["state"] == "finished"
    metrics = run.metrics()
    assert len(metrics) == 80 and metrics[0]["loss"]["soft"] > 3
    targets = metrics[0]["weight"]["soft"] / 16                # a step's weight is its 16 examples' target tokens
    assert targets in (2, 3) and all(m["weight"]["soft"] == metrics[0]["weight"]["soft"] for m in metrics)
    last = sum(m["loss"]["soft"] for m in metrics[-10:]) / 10
    floor = 2 * FLOOR / targets                                # two split words; the turn's end is certain
    assert 0.9 * floor < last < 1.25 * floor                   # it ends at the probabilities' entropy, not at zero
    e = evals(run)
    assert [x["step"] for x in e] == [0, 40, 80] and all(x["items"] == 16 for x in e)
    hard = 2 * -math.log(P_WRITTEN) / targets                  # the written words, as evaluation reads any set
    assert e[0]["mean"] > 3 and 0.75 * hard < e[-1]["mean"] < 1.35 * hard


@pytest.mark.slow
def test_the_soft_signal_needs_a_soft_set_and_a_soft_set_the_soft_signal(tmp_path, word_tokenizer, tiny_records):
    recipe = soft_recipe(tmp_path, word_tokenizer, signals=[{"kind": "ce"}])
    with pytest.raises(ValueError, match="soft set"):
        Runner(recipe, tmp_path / "runs", backend=backend_for("torch:cpu"), name="x", records_dir=tiny_records).run()


@pytest.mark.slow
def test_two_replicas_take_the_soft_steps_one_process_takes(tmp_path, word_tokenizer, tiny_records):
    recipe = soft_recipe(tmp_path, word_tokenizer)
    one = Runner(recipe, tmp_path / "runs", backend=backend_for("torch:cpu"), name="one",
                 records_dir=tiny_records).run()
    backend = ReplicatedBackend(["cpu", "cpu"])
    try:
        two = Runner(recipe, tmp_path / "runs", backend=backend, name="two", records_dir=tiny_records).run()
    finally:
        backend.close()
    for x, y in zip(one.metrics(), two.metrics()):
        assert y["weight"]["soft"] == pytest.approx(x["weight"]["soft"])
        assert y["loss"]["soft"] == pytest.approx(x["loss"]["soft"], rel=1e-3)
        assert y["grad_norm"] == pytest.approx(x["grad_norm"], rel=1e-2)
    for x, y in zip(evals(one), evals(two)):
        assert y["mean"] == pytest.approx(x["mean"], rel=1e-3)
