"""T0: the pair set (`kilearn_run.data.pairs`), its stream and the pair signal (`kilearn_run.signals`): chosen over rejected
replies. Moved from a downstream project (their names are kept)."""

import math

import pytest
import torch
from kilearn.codec import Codec
from kilearn.signals import Batch

from kilearn_run import recipe as rc
from kilearn_run.data import chat, compiled, pairs
from kilearn_run.data.stream import PAIR_ROLE, PairIds, PairStream, Stream, collate
from kilearn_run.device import backend_for
from kilearn_run.device.replicated import ReplicatedBackend
from kilearn_run.run.runner import Runner
from kilearn_run.signals import PairPreference
from kilearn_run.testing import VALID, copy_task, variant

pytestmark = pytest.mark.t0

WORDS = ("hello", "there", "friend", "how", "are", "you", "today", "fine", "thanks")


def pair_task(n: int, split: str, seed: int):
    """Chosen replies are made of five of the words, rejected ones of the other four, as many of them: which of a
    pair is which can be told from the words alone, so a tiny model learns it in a few dozen steps."""
    g = torch.Generator().manual_seed(seed)
    out = []
    for i in range(n):
        k = int(torch.randint(1, 5, (1,), generator=g))
        idx = torch.randint(0, len(WORDS), (k,), generator=g).tolist()
        out.append(pairs.Pair(id=f"{split}-{i:04d}", split=split,
                              prompt=({"role": "user", "content": " ".join(WORDS[j] for j in idx)},),
                              chosen=" ".join(WORDS[j % 5] for j in idx), rejected=" ".join(WORDS[5 + j % 4] for j in idx)))
    return out


def pair_set(tmp_path, word_tokenizer, n=64, held=8):
    codec = Codec.load(word_tokenizer)
    data = tmp_path / "pairs"
    manifest = pairs.compile(pair_task(n, "train", 1) + pair_task(held, "test", 2), codec,
                             chat.ChatSpec(seq_len=32, max_drop_rate=0.0), data, source={"kind": "pair-task"})
    return data, manifest


def test_collate_writes_a_pair_as_two_rows_chosen_then_rejected():
    ids = PairIds([3, 4, 5, 6, 7])
    ids.alt = ([3, 4, 5, 9, 9, 9, 8], [False, False, False, True, True, True, True])
    other = PairIds([3, 4, 6])
    other.alt = ([3, 4, 7], [False, False, True])
    batch = collate([(ids, [False, False, False, True, True]), (other, [False, False, True])])
    assert batch.input_ids.shape == (4, 6) and batch.loss_mask.dtype == torch.bool
    assert batch.labels[0].tolist() == [4, 5, 6, 7, 0, 0] and batch.labels[1].tolist() == [4, 5, 9, 9, 9, 8]
    role = batch.fields[PAIR_ROLE]
    assert role.sum(1).tolist() == [1.0, -1.0, 1.0, -1.0] and role.abs().sum().item() == 4
    assert role[0, 2] == 1 and role[1, 2] == -1 and role[2, 1] == 1 and role[3, 1] == -1  # each row's first loss position


def test_the_pair_loss_is_the_ranking_loss_plus_cross_entropy_on_the_chosen_reply():
    mask = torch.tensor([[False, True, True], [False, True, False], [True, True, True], [False, False, True]])
    role = torch.tensor([[0, 1, 0], [0, -1, 0], [1, 0, 0], [0, 0, -1]], dtype=torch.float32)
    batch = Batch(torch.zeros(4, 3, dtype=torch.long), torch.zeros(4, 3, dtype=torch.long), mask, {PAIR_ROLE: role})
    tlp = torch.tensor([[-9.0, -1.0, -2.0], [-9.0, -5.0, -9.0], [-0.5, -0.5, -1.0], [-9.0, -9.0, -0.25]], requires_grad=True)
    signal = PairPreference(beta=0.5, ce=2.0)
    loss = signal.loss(tlp, batch)
    first = -math.log(1 / (1 + math.exp(-0.5 * (-3.0 - -5.0)))) + 2.0 * (3.0 / 2)
    second = -math.log(1 / (1 + math.exp(-0.5 * (-2.0 - -0.25)))) + 2.0 * (2.0 / 3)
    assert loss.shape == (4, 3) and loss[0, 1].item() == pytest.approx(first) and loss[2, 0].item() == pytest.approx(second)
    assert loss.sum().item() == pytest.approx(first + second)                      # nothing anywhere else
    assert signal.weight(batch).tolist() == [[0, 1, 0], [0, 0, 0], [1, 0, 0], [0, 0, 0]]
    (loss * signal.weight(batch)).sum().backward()
    assert tlp.grad[1, 1] > 0 and tlp.grad[0, 1] < 0 and tlp.grad[1, 0] == 0       # rejected down, chosen up, masked untouched
    swapped = Batch(batch.input_ids, batch.labels, mask, {PAIR_ROLE: -role})
    with pytest.raises(ValueError, match="chosen"):
        signal.loss(tlp, swapped)


def test_a_pair_recipe_declares_its_settings_and_old_recipes_keep_their_digest():
    assert rc.from_dict(VALID).to_dict() == {**VALID, "optimizer": {**VALID["optimizer"], "betas": [0.9, 0.95]}}
    recipe = rc.from_dict(variant(signals=[{"kind": "pair", "beta": 0.1, "ce": 1.0}], controls=[]))
    assert recipe.to_dict()["signals"] == [{"kind": "pair", "beta": 0.1, "ce": 1.0}]
    for bad in ([{"kind": "pair"}], [{"kind": "pair", "beta": 0, "ce": 1.0}], [{"kind": "pair", "beta": 0.1, "ce": -1}],
                [{"kind": "ce", "beta": 0.1}]):
        with pytest.raises(rc.RecipeError):
            rc.from_dict(variant(signals=bad))
    lora = {"kind": "lora", "targets": ["q_proj"], "rank": 4, "alpha": 8.0}
    assert "init" not in rc.from_dict(variant(params=lora, precision="bf16", base_dtype="bf16")).to_dict()["params"]
    warm = rc.from_dict(variant(params={**lora, "init": "/runs/a/checkpoints/final/artifact"}, precision="bf16", base_dtype="bf16"))
    assert warm.to_dict()["params"]["init"] == "/runs/a/checkpoints/final/artifact"
    with pytest.raises(rc.RecipeError, match="init"):
        rc.from_dict(variant(params={"kind": "full", "targets": None, "rank": None, "alpha": None, "init": "x"}))


def test_a_pair_set_is_read_two_rows_at_a_time_and_a_pair_never_splits(tmp_path, word_tokenizer):
    data, manifest = pair_set(tmp_path, word_tokenizer)
    assert manifest["source"]["pairs"] is True and manifest["splits"]["train"]["examples"] == 128
    stream = PairStream(data, split="train", batch_size=4, seed=0, seq_len=32, length_grouping=True, grouping_batches=4)
    assert stream.n == 64
    for passes in (1, 2):
        batches = stream.step(2, positions=40, passes=passes)       # 8 pairs under a budget of 40 positions a pass
        assert sum(b.input_ids.shape[0] for b in batches) == 16 and len(batches) > 1
        for b in batches:
            assert b.input_ids.shape[0] % 2 == 0 and b.input_ids.numel() <= 40
            assert b.fields[PAIR_ROLE].sum(1).tolist() == [1.0, -1.0] * (b.input_ids.shape[0] // 2)
            prompt = b.loss_mask.int().argmax(1)                    # both rows of a pair share the prompt
            for k in range(0, b.input_ids.shape[0], 2):
                assert prompt[k] == prompt[k + 1]
                assert b.input_ids[k, : prompt[k] + 1].tolist() == b.input_ids[k + 1, : prompt[k] + 1].tolist()
    assert stream.position == 16
    held = PairStream(data, split="test", batch_size=4, seed=0, seq_len=32)
    fixed = held.fixed(8, positions=40)
    assert sum(b.input_ids.shape[0] for b in fixed) == 16 and len(held.fixed_order(8, positions=40)) == 8
    # a held-out draw counts pairs and reads each pair's chosen row: one stratum of chosen rows, none of rejected
    positions, record = PairStream.drawn(data, manifest, "test", 4, {"by": "role", "seed": 0})
    assert record["strata"] == {"chosen": 4} and max(positions) < held.n
    assert held.fixed_order(4, draw={"by": "role", "seed": 0}) == positions
    plain = tmp_path / "plain"
    chat.compile(copy_task(8, "train", 1), Codec.load(word_tokenizer), chat.ChatSpec(seq_len=32, max_drop_rate=0.0),
                 plain, source={"kind": "copy-task"})
    with pytest.raises(compiled.DatasetError, match="pairs"):
        PairStream(plain, split="train", batch_size=4, seed=0)
    assert Stream(data, split="train", batch_size=4, seed=0).n == 128  # as a plain set it is still its 128 rows


def test_a_pair_that_cannot_be_compiled_is_left_out_whole(tmp_path, word_tokenizer):
    codec = Codec.load(word_tokenizer)
    long = pairs.Pair(id="train-long", split="train", prompt=({"role": "user", "content": "hello"},), chosen="hello",
                      rejected=" ".join(["there"] * 40))
    with pytest.raises(compiled.DatasetError, match="drops.exceeded"):
        pairs.compile(pair_task(8, "train", 1) + [long], codec, chat.ChatSpec(seq_len=32, max_drop_rate=0.0),
                      tmp_path / "a", source={})
    manifest = pairs.compile(pair_task(8, "train", 1) + [long], codec, chat.ChatSpec(seq_len=32, max_drop_rate=0.5),
                             tmp_path / "b", source={})
    assert manifest["splits"]["train"]["examples"] == 16 and manifest["source"]["pairs_left_out"] == {"too_long": 1}
    with pytest.raises(compiled.DatasetError, match="pair.same"):
        pairs.compile([pairs.Pair("x", "train", ({"role": "user", "content": "hello"},), "hello", "hello")], codec,
                      chat.ChatSpec(seq_len=32, max_drop_rate=0.0), tmp_path / "c", source={})


def pair_recipe(tmp_path, word_tokenizer, **changes):
    from kilearn_run.testing import bf16_base

    data, _ = pair_set(tmp_path, word_tokenizer)
    settings = dict(base=str(bf16_base(tmp_path, word_tokenizer)), data=str(data), precision="bf16", base_dtype="bf16",
                    steps=30, controls=[], signals=[{"kind": "pair", "beta": 0.5, "ce": 1.0}], optimizer__lr=2e-2,
                    params={"kind": "lora", "targets": ["q_proj", "v_proj", "in_proj_qkv"], "rank": 4, "alpha": 8.0},
                    batch={"rows": 8, "micro_batches": 2, "seq_len": 32, "positions": 48},
                    schedule={"kind": "cosine", "warmup_steps": 2, "min_lr_ratio": 0.1},
                    eval={"every": 10, "split": "test", "rows": 8}, checkpoint={"every": 15, "keep": 1},
                    length_grouping=True)
    return rc.from_dict(variant(**{**settings, **changes}))


def evals(folder):
    return [e for e in folder.events() if e["kind"] == "eval"]


@pytest.mark.slow
@pytest.mark.parametrize("ce", [0.0, 1.0])  # the ranking term alone, then with cross-entropy on the chosen reply
def test_a_pair_run_learns_to_give_the_chosen_reply_more_probability(tmp_path, word_tokenizer, tiny_base, tiny_records, ce):
    data, _ = pair_set(tmp_path, word_tokenizer, n=256, held=16)
    recipe = rc.from_dict(variant(base=str(tiny_base), data=str(data), steps=60, controls=[], optimizer__lr=2e-2,
                                  signals=[{"kind": "pair", "beta": 0.5, "ce": ce}], length_grouping=True,
                                  schedule={"kind": "cosine", "warmup_steps": 6, "min_lr_ratio": 0.1},
                                  batch={"rows": 16, "micro_batches": 2, "seq_len": 32, "positions": 96},
                                  eval={"every": 20, "split": "test", "rows": 16}, checkpoint={"every": 0, "keep": 1}))
    run = Runner(recipe, tmp_path / "runs", backend=backend_for("torch:cpu"), name="learn", records_dir=tiny_records).run()
    assert run.status["state"] == "finished"
    metrics = run.metrics()
    assert len(metrics) == 60 and metrics[0]["weight"]["pair"] == 16 and metrics[-1]["loss"]["pair"] < metrics[0]["loss"]["pair"]
    e = evals(run)
    assert [x["step"] for x in e] == [0, 20, 40, 60] and all(x["items"] == 16 for x in e)
    assert abs(e[0]["pair_margin"]) < 1 and e[-1]["pair_margin"] > 3 and e[-1]["pair_accuracy"] == 1.0
    if ce:
        assert e[-1]["mean"] < e[0]["mean"] - 1                           # the chosen reply's own loss fell too


@pytest.mark.slow
def test_a_pair_run_starts_from_a_trained_adapter(tmp_path, word_tokenizer, tiny_records):
    import dataclasses

    recipe = pair_recipe(tmp_path, word_tokenizer, steps=6, eval={"every": 3, "split": "test", "rows": 8},
                         checkpoint={"every": 3, "keep": 1})
    first = Runner(recipe, tmp_path / "runs", backend=backend_for("torch:cpu"), name="first", records_dir=tiny_records).run()
    e = evals(first)
    assert first.status["state"] == "finished" and e[-1]["mean"] != pytest.approx(e[0]["mean"], rel=1e-4)
    adapter = first.path / "checkpoints" / "final" / "artifact"
    warm = dataclasses.replace(recipe, steps=2, params=dataclasses.replace(recipe.params, init=str(adapter)))
    second = Runner(warm, tmp_path / "runs", backend=backend_for("torch:cpu"), name="second", records_dir=tiny_records).run()
    assert evals(second)[0]["mean"] == pytest.approx(e[-1]["mean"], rel=1e-3)        # it starts where the first ended
    assert evals(second)[0]["pair_margin"] == pytest.approx(e[-1]["pair_margin"], rel=1e-3)
    assert second.manifest["recipe"]["params"]["init"] == str(adapter)


@pytest.mark.slow
def test_the_pair_signal_needs_a_pair_set_and_a_pair_set_the_pair_signal(tmp_path, word_tokenizer, tiny_records):
    recipe = pair_recipe(tmp_path, word_tokenizer, signals=[{"kind": "ce"}])
    with pytest.raises(ValueError, match="pair set"):
        Runner(recipe, tmp_path / "runs", backend=backend_for("torch:cpu"), name="x", records_dir=tiny_records).run()


def test_a_recipe_whose_signals_the_set_cannot_train_is_refused_before_the_model_loads(tmp_path, word_tokenizer):
    """The pair set and a recipe without the pair signal: refused once the set is read, with no model loaded (the
    backend here cannot load one) and no run folder made."""
    class Unloadable:
        def load(self, *args, **kwargs):
            raise AssertionError("the model was loaded before the recipe was refused")

    recipe = pair_recipe(tmp_path, word_tokenizer, signals=[{"kind": "ce"}])
    with pytest.raises(ValueError, match="pair set"):
        Runner(recipe, tmp_path / "runs", backend=Unloadable(), name="x").run()
    assert not (tmp_path / "runs" / "x").exists()


@pytest.mark.slow
def test_two_replicas_take_the_pair_steps_one_process_takes(tmp_path, word_tokenizer, tiny_records):
    recipe = pair_recipe(tmp_path, word_tokenizer, steps=4, eval={"every": 2, "split": "test", "rows": 8},
                         checkpoint={"every": 2, "keep": 1})
    one = Runner(recipe, tmp_path / "runs", backend=backend_for("torch:cpu"), name="one", records_dir=tiny_records).run()
    backend = ReplicatedBackend(["cpu", "cpu"])
    try:
        two = Runner(recipe, tmp_path / "runs", backend=backend, name="two", records_dir=tiny_records).run()
    finally:
        backend.close()
    for x, y in zip(one.metrics(), two.metrics()):
        assert y["weight"]["pair"] == x["weight"]["pair"] == 8
        assert y["loss"]["pair"] == pytest.approx(x["loss"]["pair"], rel=1e-3)
        assert y["grad_norm"] == pytest.approx(x["grad_norm"], rel=1e-2)
    for x, y in zip(evals(one), evals(two)):
        assert y["mean"] == pytest.approx(x["mean"], rel=1e-3)
        assert y["pair_margin"] == pytest.approx(x["pair_margin"], abs=5e-3)  # a difference of sums near zero
        assert y["pair_accuracy"] == x["pair_accuracy"]


def test_which_signal_trains_on_which_set_is_kilearn_s_registry(monkeypatch):
    from types import SimpleNamespace

    from kilearn import spec
    from kilearn_run import signals as ls
    from kilearn_run.data.stream import PairStream, SoftStream, Stream
    from kilearn_run.recipe import SignalSpec
    from kilearn_run.run.runner import stream_class

    assert spec.registered()["signals"] == {"PairPreference": ls.BY, "SoftTargets": ls.BY}
    specs = {"ce": SignalSpec("ce"), "pair": SignalSpec("pair", beta=0.1, ce=0.0), "soft": SignalSpec("soft")}
    sets = {"rows": {"source": {}}, "pairs": {"source": {"pairs": True}}, "soft": {"source": {"soft": True}}}
    trains = {("rows", ("ce",)): Stream, ("pairs", ("pair",)): PairStream, ("soft", ("soft",)): SoftStream}

    def stream(set_name, kinds):
        return stream_class(SimpleNamespace(signals=[specs[k] for k in kinds], controls=()), sets[set_name])

    for set_name in sets:
        for kinds in (("ce",), ("pair",), ("soft",), ("ce", "pair"), ("ce", "soft"), ("pair", "soft")):
            if (set_name, kinds) in trains:
                assert stream(set_name, kinds) is trains[set_name, kinds]
            else:  # the pair rule is said first, as before the registry
                says = "pair" if set_name == "pairs" or kinds == ("pair",) or (set_name == "rows" and "pair" in kinds) \
                    else "soft"
                with pytest.raises(ValueError, match=f"this set is (a|not a) {says} set"):
                    stream(set_name, kinds)
    # the decision is the registry's: a pair signal registered for plain rows too would train on them
    monkeypatch.setitem(spec.SIGNALS, "PairPreference", ("pairs", "rows"))
    assert stream("rows", ("ce", "pair")) is Stream
