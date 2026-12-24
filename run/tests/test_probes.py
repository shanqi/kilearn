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


# MATH's test split: its problems per subject, in the order its ids sort (`hendrycks_math.conversations`)
MATH_TEST = {"algebra": 1187, "counting_and_probability": 474, "geometry": 479, "intermediate_algebra": 903,
             "number_theory": 540, "prealgebra": 871, "precalculus": 546}


def math_metas(sizes=MATH_TEST):
    return [{"id": f"math-test-{subject}-{i:05d}", "subject": subject} for subject, n in sizes.items()
            for i in range(n)]


def test_a_stratified_draw_gives_each_subject_its_share_of_the_items_from_a_seed():
    from kilearn_run.data import compiled

    metas = math_metas()
    first, how = compiled.draw(metas, 200)
    assert first == list(range(200)) and how == {"kind": "first"}
    assert {metas[p]["subject"] for p in first} == {"algebra"}  # what a MATH probe of 200 was
    taken, how = compiled.draw(metas, 200, by="subject")
    # 200 × 1187/5000 = 47.48 → 47, ... : 196 in whole shares, and the four left go to the largest remainders,
    # .96 (counting), .84 and .84 (prealgebra, then precalculus, a tie to the one met first) and .6 (number theory)
    assert how == {"kind": "stratified", "by": "subject", "seed": 0, "strata": {
        "algebra": 47, "counting_and_probability": 19, "geometry": 19, "intermediate_algebra": 36,
        "number_theory": 22, "prealgebra": 35, "precalculus": 22}}
    assert len(taken) == 200 and taken == sorted(set(taken))  # positions, in the split's order
    for subject, k in how["strata"].items():
        assert sum(metas[p]["subject"] == subject for p in taken) == k
    assert [metas[p]["id"] for p in taken[:3]] != [m["id"] for m in metas[:3]]  # not a stratum's first problems
    assert compiled.draw(metas, 200, by="subject") == (taken, how)  # a pure function of its arguments
    other, _ = compiled.draw(metas, 200, by="subject", seed=1)
    assert other != taken and len(other) == 200
    backwards = metas[::-1]  # the same problems in another order: the same ones drawn, at their own positions
    assert {backwards[p]["id"] for p in compiled.draw(backwards, 200, by="subject")[0]} == \
        {metas[p]["id"] for p in taken}
    everything, how = compiled.draw(metas, 9000, by="subject")
    assert everything == list(range(5000)) and how["strata"]["algebra"] == 1187
    assert compiled.draw(metas, 0, by="subject")[0] == [] and compiled.draw([], 5, by="subject")[0] == []
    with pytest.raises(compiled.DatasetError, match="has no 'level' to be drawn by"):
        compiled.draw(metas, 10, by="level")
    with pytest.raises(compiled.DatasetError, match="read alike as text"):  # one key in the record, two strata
        compiled.draw([{"id": "a", "level": 1}, {"id": "b", "level": "1"}], 2, by="level")


def math_set(tmp_path, word_tokenizer, sizes):
    """A compiled set shaped like MATH's test split (its ids, subjects and source), in a tiny word vocabulary."""
    from kilearn.codec import Codec
    from kilearn_run.data import chat
    from kilearn_run.sources import hendrycks_math

    convs = [chat.Conversation(id=m["id"], split="test",
                               messages=({"role": "user", "content": "how are you"},
                                         {"role": "assistant", "content": "fine thanks"}),
                               meta={"subject": m["subject"], "final_answer": "1", "group": "Level 1"})
             for m in math_metas(sizes)]
    out = tmp_path / "math" / "compiled"
    out.parent.mkdir()
    chat.compile(convs, Codec.load(word_tokenizer), chat.ChatSpec(seq_len=64, max_drop_rate=0.0), out,
                 source={"kind": "hub", "name": hendrycks_math.NAME, "repo": hendrycks_math.REPO})
    return out


SMALL = {subject: n // 25 for subject, n in MATH_TEST.items()}  # 200 problems in MATH's proportions


def test_a_maths_probe_draws_its_items_across_the_subjects(tmp_path, word_tokenizer):
    from kilearn_run.sources import hendrycks_math

    data = math_set(tmp_path, word_tokenizer, SMALL)
    assert {m["subject"] for m in probes.items(data, split="test", n=20)} == {"algebra"}  # the first 20 by id
    first, how = probes.drawn(data, split="test", n=20)
    assert how == {"kind": "first"} and first == probes.items(data, split="test", n=20)
    assert hendrycks_math.STRATUM == "subject"
    drawn, how = probes.drawn(data, split="test", n=20, by=hendrycks_math.STRATUM)
    assert how["strata"] == {"algebra": 5, "counting_and_probability": 2, "geometry": 2, "intermediate_algebra": 4,
                             "number_theory": 2, "prealgebra": 3, "precalculus": 2}
    assert {m["subject"] for m in drawn} == set(SMALL) and all("final_answer" in m for m in drawn)


def test_c4_pairs_a_before_and_an_after_only_when_they_drew_their_items_alike():
    from kilearn_run.run import convergence

    items, draw = ["a", "b", "c"], {"kind": "stratified", "by": "subject", "seed": 0, "strata": {"x": 3}}
    before = {"kind": "probe", "when": "before", "items": items, "scores": [0.0, 0.0, 1.0], "draw": draw}
    after = {"kind": "probe", "when": "after", "items": items, "scores": [1.0, 1.0, 1.0], "draw": draw}
    assert convergence.task_probe([before, after])["passed"] is not None
    reseeded = after | {"draw": draw | {"seed": 1}}  # every item taken either way: the same items, another draw
    assert convergence.task_probe([before, reseeded]) == {
        "passed": None, "reason": "before and after drew their items differently"}
    first = {k: v for k, v in after.items() if k != "draw"}  # a probe of the first items records no draw
    assert convergence.task_probe([before, first])["reason"] == "before and after drew their items differently"


def test_a_probe_records_its_draw_and_caches_its_base_under_it(tmp_path, word_tokenizer, capsys):
    import json
    import shutil
    import types

    from kilearn.testing import patched

    import kilearn_run.device
    from kilearn_run import cli
    from kilearn_run.hashing import sha256_json
    from kilearn_run.run.folder import RunFolder
    from kilearn_run.sources import hendrycks_math

    data = math_set(tmp_path, word_tokenizer, SMALL)
    base = tmp_path / "base" / "artifact"
    shutil.copytree(word_tokenizer, base.parent / "tokenizer")  # a probe reads the codec beside the base
    folder = RunFolder.create(tmp_path / "runs" / "math", {
        "recipe": {"data": str(data), "backend": "torch:cpu", "precision": "fp32", "base_dtype": "fp32",
                   "params": {"kind": "full"}}, "base": {"path": str(base), "digest": "b" * 64}})
    folder.write_summary({"final_checkpoint": str(tmp_path / "runs" / "math" / "final"), "final_step": 4})
    loaded = []

    def backend_for(name, run_options=None):
        def load(path, *, base_dtype):
            loaded.append(path)
            return types.SimpleNamespace(model="final" if "final" in str(path) else "base", manifest={})

        return types.SimpleNamespace(load=load, device="cpu", release=lambda: None)

    def exact_match(model, codec, task, data_dir, items, **kwargs):  # the final model gets every other one right
        scores = [float(model == "final" and i % 2 == 0) for i in range(len(items))]
        return {"name": "math_exact_match", "task": task.NAME, "items": [m["id"] for m in items], "scores": scores,
                "mean": sum(scores) / len(scores),
                "replies": [{"id": m["id"], "got": str(int(x)), "gold": "1"} for m, x in zip(items, scores)]}

    with patched(kilearn_run.device, backend_for=backend_for), patched(probes, exact_match=exact_match):
        cache = tmp_path / "cache"
        probe = ["probe", str(folder.path), "--data", str(tmp_path), "--items", "20", "--before-cache", str(cache)]
        assert cli.main(probe) == 0
        report = json.loads((folder.path / "probes" / "math_exact_match.json").read_text())
        assert report["setting"]["draw"] == {"kind": "stratified", "by": "subject", "seed": 0}
        assert len({i.split("-")[2] for i in report["items"]}) == 7  # every subject, not the first 20 problems' one
        assert report["before"]["draw"]["strata"]["algebra"] == 5 and report["C4"]["name"] == "math_exact_match"
        events = [e for e in folder.events() if e["kind"] == "probe"]
        assert [e["draw"]["seed"] for e in events] == [0, 0]
        key = sha256_json({"setting": report["setting"], "items": report["items"]})
        assert sorted(p.name for p in cache.iterdir()) == [f"{key}.json"]
        assert cli.main(probe + ["--draw-seed", "1"]) == 0  # another draw: its own items, its own base measurement
        assert len(list(cache.iterdir())) == 2 and len([p for p in loaded if "final" not in str(p)]) == 2
        assert cli.main(probe) == 0  # the first draw again: its base is read from the cache
        assert len([p for p in loaded if "final" not in str(p)]) == 2
    with patched(hendrycks_math, STRATUM=None), pytest.raises(SystemExit, match="names no STRATUM"):
        cli.main(probe + ["--draw-seed", "1"])  # a task without one: a seed would draw nothing other
    capsys.readouterr()
