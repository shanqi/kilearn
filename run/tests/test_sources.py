"""T0: GSM8K as a source (`kilearn_run.sources.gsm8k`), with and without the answer-line instruction, and a teacher's
answers as targets (`kilearn_run.sources.teacher_answers`). Moved from a downstream project (their names are kept)."""

import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from kilearn_run.data.compiled import DatasetError
from kilearn_run.hashing import sha256_file
from kilearn_run.sources import gsm8k, teacher_answers

pytestmark = pytest.mark.t0


@pytest.fixture
def gsm8k_dir(tmp_path):
    """A folder shaped like the fetched dataset: two Parquet files and the pins that name their hashes."""
    root = tmp_path / "gsm8k"
    root.mkdir()
    pins = {"repo": gsm8k.REPO, "revision": gsm8k.REVISION, "files": {}}
    for remote, split in gsm8k.SPLITS.items():
        n = 40 if split == "train" else 6
        table = pa.table({"question": [f"what is {i} plus {i} ?" for i in range(n)],
                          "answer": [f"{i} + {i} = {2 * i}\n#### {2 * i:,}" for i in range(n)]})
        path = root / gsm8k.local_name(remote)
        pq.write_table(table, path)
        pins["files"][remote] = sha256_file(path)
    (root / "pins.json").write_text(json.dumps(pins))
    return root


def write_shard(folder, k, n, rows, *, teacher="t" * 64, instruction=gsm8k.ANSWER_LINE):
    folder.mkdir(exist_ok=True)
    name = teacher_answers.shard_name("train", k, n)
    text = "".join(json.dumps(r) + "\n" for r in rows)
    (folder / f"{name}.jsonl").write_text(text)
    (folder / f"{name}.json").write_text(json.dumps({
        "teacher": {"digest": teacher, "artifact": "/somewhere"}, "setting": {"instruction": instruction},
        "shard": [k, n], "answered": len(rows), "rows_sha256": sha256_file(folder / f"{name}.jsonl")}))


def answered(i, *, reply=None, stopped=True):
    reply = f"twice {i} is {2 * i}.\n#### {2 * i}" if reply is None else reply
    return {"id": f"gsm8k-train-{i:05d}", "gold": f"{2 * i:,}", "got": gsm8k.final_number(reply),
            "correct": gsm8k.same_number(gsm8k.final_number(reply), str(2 * i)), "reply": reply,
            "stopped_at_end_of_turn": stopped}


def test_the_instruction_is_appended_to_the_question_and_recorded_in_the_source(gsm8k_dir):
    bare = list(gsm8k.conversations(gsm8k_dir))
    asked = list(gsm8k.conversations(gsm8k_dir, instruction=gsm8k.ANSWER_LINE))
    assert [c.id for c in bare] == [c.id for c in asked] and len(bare) == 46
    assert asked[0].messages[0]["content"] == bare[0].messages[0]["content"] + "\n\n" + gsm8k.ANSWER_LINE
    assert asked[0].messages[1] == bare[0].messages[1]
    assert "instruction" not in gsm8k.source_record(gsm8k_dir)
    assert gsm8k.source_record(gsm8k_dir, instruction=gsm8k.ANSWER_LINE)["instruction"] == gsm8k.ANSWER_LINE


def test_a_gold_answer_written_with_a_comma_is_the_same_number():
    assert gsm8k.same_number("1080", "1,080") and gsm8k.same_number("1,080.0", "1080")
    assert not gsm8k.same_number("108", "1,080")


def test_only_replies_that_ended_their_turn_with_the_right_answer_line_become_targets(gsm8k_dir, tmp_path):
    answers = tmp_path / "answers"
    rows = [answered(i) for i in range(40)]
    rows[3] = answered(3, reply="twice 3 is 7.\n#### 7")              # wrong
    rows[5] = answered(5, reply="twice 5 is 10, so the answer is 10")  # right number, no answer line
    rows[7] = answered(7, stopped=False)                              # cut off
    write_shard(answers, 0, 2, rows[0::2])
    write_shard(answers, 1, 2, rows[1::2])
    record, by_id = teacher_answers.read(answers)
    assert record["answered"] == 40 and record["kept"] == 37 and len(record["files"]) == 2
    convs = list(teacher_answers.conversations(gsm8k_dir, answers, heldout_every=8))
    by_split = {s: [c for c in convs if c.split == s] for s in ("train", "heldout", "test")}
    assert len(by_split["test"]) == 6 and len(by_split["heldout"]) == 4 and len(by_split["train"]) == 33
    ids = {c.id for c in by_split["train"]} | {c.id for c in by_split["heldout"]}
    assert not ids & {"gsm8k-train-00003", "gsm8k-train-00005", "gsm8k-train-00007"}
    first = by_split["train"][0]
    assert first.messages[0]["content"].endswith(gsm8k.ANSWER_LINE)
    assert first.messages[1]["content"] == by_id[first.id]["reply"] and first.meta["source"] == "gsm8k-answers"
    assert by_split["test"][0].messages[0]["content"].endswith(gsm8k.ANSWER_LINE)  # the probe's prompt
    source = teacher_answers.source_record(gsm8k_dir, answers, heldout_every=8)
    assert source["kind"] == "teacher-answers" and source["instruction"] == gsm8k.ANSWER_LINE
    assert source["teacher"]["digest"] == "t" * 64 and source["of"]["revision"] == gsm8k.REVISION


def test_a_second_teacher_answers_only_where_the_first_has_no_target(gsm8k_dir, tmp_path):
    first, second = tmp_path / "self", tmp_path / "teacher"
    rows = [answered(i) for i in range(40)]
    rows[3] = answered(3, reply="twice 3 is 7.\n#### 7")
    rows[5] = answered(5, reply="twice 5 is 11.\n#### 11")
    write_shard(first, 0, 1, rows)
    other = [answered(i, reply=f"{i} and {i} make {2 * i}.\n#### {2 * i}") for i in range(40)]
    other[5] = answered(5, stopped=False)  # neither teacher has a target for question 5
    write_shard(second, 0, 1, other, teacher="u" * 64)
    convs = {c.id: c for c in teacher_answers.conversations(gsm8k_dir, [first, second], heldout_every=8)
             if c.split != "test"}
    assert len(convs) == 39 and "gsm8k-train-00005" not in convs
    assert convs["gsm8k-train-00003"].meta["teacher"] == 1 and "3 and 3 make 6" in \
        convs["gsm8k-train-00003"].messages[1]["content"]
    assert convs["gsm8k-train-00004"].meta["teacher"] == 0 and "twice 4 is 8" in \
        convs["gsm8k-train-00004"].messages[1]["content"]
    source = teacher_answers.source_record(gsm8k_dir, [first, second], heldout_every=8)
    assert source["answered"] == 40 and source["kept"] == 39 and source["kept_from"] == [38, 1]
    assert [t["teacher"]["digest"] for t in source["teachers"]] == ["t" * 64, "u" * 64]
    alone = list(teacher_answers.conversations(gsm8k_dir, first, heldout_every=8))
    assert "teacher" not in alone[0].meta and alone == list(
        teacher_answers.conversations(gsm8k_dir, [first], heldout_every=8))
    write_shard(second, 0, 1, other, teacher="u" * 64, instruction="another request")
    with pytest.raises(DatasetError) as error:
        teacher_answers.read_teachers([first, second])
    assert error.value.code == "answers.instruction"


def test_every_teacher_gives_each_distinct_reply_as_an_example_and_holds_out_by_question(gsm8k_dir, tmp_path):
    first, second = tmp_path / "one", tmp_path / "two"
    rows = [answered(i) for i in range(40)]
    rows[3] = answered(3, reply="twice 3 is 7.\n#### 7")
    write_shard(first, 0, 1, rows)
    other = [answered(i, reply=f"{i} and {i} make {2 * i}.\n#### {2 * i}") for i in range(40)]
    other[4] = answered(4)                 # the first teacher's reply, word for word: one example
    other[5] = answered(5, stopped=False)  # only the first teacher has a target
    write_shard(second, 0, 1, other, teacher="u" * 64)
    convs = [c for c in teacher_answers.conversations(gsm8k_dir, [first, second], heldout_every=8, every_teacher=True)
             if c.split != "test"]
    assert len(convs) == 39 + 38 and len({c.id for c in convs}) == len(convs)
    by_question = {}
    for c in convs:
        by_question.setdefault(c.id.split("+")[0], []).append(c)
    assert len(by_question) == 40 and {len(v) for v in by_question.values()} == {1, 2}
    assert all(len({c.split for c in v}) == 1 for v in by_question.values())  # a question is trained on or held out
    assert sum(1 for v in by_question.values() if v[0].split == "heldout") == 5
    assert [c.meta["teacher"] for c in by_question["gsm8k-train-00003"]] == [1]
    assert [c.id for c in by_question["gsm8k-train-00006"]] == ["gsm8k-train-00006", "gsm8k-train-00006+t1"]
    assert len(by_question["gsm8k-train-00004"]) == 1 and len(by_question["gsm8k-train-00005"]) == 1
    source = teacher_answers.source_record(gsm8k_dir, [first, second], heldout_every=8, every_teacher=True)
    assert source["every_teacher"] and source["questions"] == 40 and source["kept_from"] == [39, 38]
    assert "every_teacher" not in teacher_answers.source_record(gsm8k_dir, [first, second], heldout_every=8)


def test_a_second_pass_is_asked_only_what_the_first_left_without_a_target(gsm8k_dir, tmp_path):
    first, again = tmp_path / "first", tmp_path / "again"
    rows = [answered(i) for i in range(40)]
    rows[3] = answered(3, reply="twice 3 is 7.\n#### 7")  # wrong
    rows[7] = answered(7, stopped=False)                  # cut off: more new tokens may finish it
    write_shard(first, 0, 2, rows[0::2])
    write_shard(first, 1, 2, rows[1::2])
    have = teacher_answers.targets(first)
    assert len(have) == 38 and not have & {"gsm8k-train-00003", "gsm8k-train-00007"}
    write_shard(again, 0, 1, [answered(3, reply="twice 3 is 7.\n#### 7"), answered(7)])  # only the two were asked
    assert teacher_answers.targets([first, again]) == have | {"gsm8k-train-00007"}
    convs = {c.id: c for c in teacher_answers.conversations(gsm8k_dir, [first, again], heldout_every=8)
             if c.split != "test"}
    assert len(convs) == 39 and convs["gsm8k-train-00007"].meta["teacher"] == 1
    source = teacher_answers.source_record(gsm8k_dir, [first, again], heldout_every=8)
    assert source["answered"] == 40 and source["kept_from"] == [38, 1]


def test_incomplete_edited_or_mixed_answers_are_refused(gsm8k_dir, tmp_path):
    answers = tmp_path / "answers"
    rows = [answered(i) for i in range(8)]
    write_shard(answers, 0, 2, rows[0::2])
    with pytest.raises(DatasetError) as error:
        teacher_answers.read(answers)
    assert error.value.code == "answers.shards"
    write_shard(answers, 1, 2, rows[1::2], teacher="u" * 64)
    with pytest.raises(DatasetError) as error:
        teacher_answers.read(answers)
    assert error.value.code == "answers.mixed"
    write_shard(answers, 1, 2, rows[1::2])
    assert teacher_answers.read(answers)[0]["answered"] == 8
    path = answers / "train-1of2.jsonl"
    path.write_text(path.read_text().replace("twice 1 is 2", "twice 1 is 3"))
    with pytest.raises(DatasetError) as error:
        teacher_answers.read(answers)
    assert error.value.code == "answers.hash"
    with pytest.raises(DatasetError) as error:
        teacher_answers.read(tmp_path / "nowhere")
    assert error.value.code == "answers.none"


SETTING = {"instruction": gsm8k.ANSWER_LINE, "max_new_tokens": 512, "precision": "bf16", "base_dtype": "bf16",
           "template_kwargs": {}, "decoding": "greedy", "split": "train"}


def refused(code, folder, shard, **asked):
    with pytest.raises(DatasetError) as error:
        teacher_answers.asked(folder, "train", shard, **asked)
    assert error.value.code == code
    return str(error.value)


def test_a_shard_records_its_teacher_and_setting_before_its_first_row_and_a_resume_must_match(tmp_path):
    folder, teacher = tmp_path / "answers", {"digest": "a" * 64, "artifact": "/models/a"}
    teacher_answers.asked(folder, "train", "train-0of2", teacher=teacher, setting=SETTING)
    record = json.loads((folder / "asked-train-0of2.json").read_text())
    assert record == {"teacher": teacher, "setting": SETTING}
    teacher_answers.asked(folder, "train", "train-0of2", teacher=teacher, setting=dict(SETTING))  # the same: on
    teacher_answers.asked(folder, "train", "train-0of2", teacher={"digest": "a" * 64, "artifact": "/moved/a"},
                          setting=SETTING)  # the same teacher in another folder: a digest, not a path, is a teacher
    teacher_answers.asked(folder, "train", "train-0of2", teacher=teacher, setting=SETTING | {"max_new_tokens": 768})
    assert json.loads((folder / "asked-train-0of2.json").read_text())["setting"]["max_new_tokens"] == 768
    teacher_answers.asked(folder, "train", "train-0of2", teacher=teacher, setting=SETTING)  # nothing answered: anew
    (folder / "train-0of2.jsonl").write_text(json.dumps(answered(0)) + "\n")  # its first row: the record holds
    why = refused("answers.asked", folder, "train-0of2", teacher=teacher,
                  setting=SETTING | {"max_new_tokens": 768, "stage": 32})
    assert "setting.max_new_tokens 512 → 768; setting.stage absent → 32" in why and "asked-train-0of2.json" in why
    why = refused("answers.asked", folder, "train-0of2", teacher={"digest": "b" * 64, "artifact": "/models/a"},
                  setting=SETTING)
    assert f"teacher.digest {'a' * 12}… → {'b' * 12}…" in why
    adapter = {"digest": "c" * 64, "artifact": "/runs/r/final", "base": teacher}
    refusal = refused("answers.asked", folder, "train-0of2", teacher=adapter, setting=SETTING)
    assert "teacher.base absent → " in refusal
    # another shard of the split, begun or resumed, agrees with the shards before it, not only at compile time
    why = refused("answers.asked", folder, "train-1of2", teacher={"digest": "b" * 64}, setting=SETTING)
    assert "asked-train-0of2.json" in why and not (folder / "asked-train-1of2.json").exists()
    teacher_answers.asked(folder, "train", "train-1of2", teacher=teacher, setting=SETTING)
    teacher_answers.asked(folder, "test", "test-0of1", teacher=teacher, setting=SETTING | {"split": "test"})
    assert sorted(p.name for p in folder.iterdir()) == ["asked-test-0of1.json", "asked-train-0of2.json",
                                                        "asked-train-1of2.json", "train-0of2.jsonl"]
    # a shard with no rows begins again only in agreement with the split's others
    why = refused("answers.asked", folder, "train-1of2", teacher=teacher, setting=SETTING | {"max_new_tokens": 768})
    assert "asked-train-0of2.json" in why


def test_a_folder_answered_before_shards_recorded_their_teacher_is_checked_against_its_finished_shards(tmp_path):
    folder = tmp_path / "answers"
    write_shard(folder, 0, 2, [answered(i) for i in range(0, 8, 2)])  # finished: its record names "t" * 64
    teacher = {"digest": "t" * 64, "artifact": "/elsewhere"}
    setting = {"instruction": gsm8k.ANSWER_LINE}
    assert "teacher.digest" in refused("answers.asked", folder, "train-0of2", teacher={"digest": "u" * 64},
                                       setting=setting)  # was: the record rewritten in the new teacher's name
    assert "train-0of2.json" in refused("answers.asked", folder, "train-1of2", teacher={"digest": "u" * 64},
                                        setting=setting)
    teacher_answers.asked(folder, "train", "train-1of2", teacher=teacher, setting=setting)
    (folder / "train-0of3.jsonl").write_text(json.dumps(answered(1)) + "\n")  # begun, never finished, unrecorded
    why = refused("answers.unrecorded", folder, "train-0of3", teacher=teacher, setting=setting)
    assert "train-0of3.jsonl has rows and nothing records" in why
    (folder / "train-0of3.jsonl").write_text("")  # an empty one says nothing either way
    teacher_answers.asked(folder, "train", "train-0of3", teacher=teacher, setting=setting)


def test_the_readers_of_an_answers_folder_pass_over_the_shards_records(tmp_path):
    from kilearn_run.evals import scoring

    folder = tmp_path / "answers"
    teacher_answers.asked(folder, "train", "train-0of1", teacher={"digest": "t" * 64}, setting=SETTING)
    with pytest.raises(DatasetError) as error:
        teacher_answers.read(folder)  # begun is not finished
    assert error.value.code == "answers.none"
    assert scoring.task_in(folder, "train") is None
    write_shard(folder, 0, 1, [answered(i) for i in range(4)])
    assert teacher_answers.read(folder)[0]["answered"] == 4 and scoring.task_in(folder, "train") is gsm8k


def test_answers_refuses_a_resume_with_another_setting_or_teacher_before_it_loads_the_model(
        gsm8k_dir, tmp_path, tiny_base, word_tokenizer, capsys):
    import shutil
    import types

    import torch
    from kilearn import checkpoint as ck
    from kilearn import manifest as mf
    from kilearn import model as km
    from kilearn.codec import Codec
    from kilearn.testing import patched, tiny_config

    import kilearn_run.device
    from kilearn_run import cli
    from kilearn_run.evals import probes

    shutil.copytree(word_tokenizer, tiny_base.parent / "tokenizer")  # `answers` reads the codec beside the artifact
    other = tmp_path / "other" / "artifact"  # another teacher: the tiny model from another seed
    other.parent.mkdir()
    ck.save(km.build(tiny_config(), dtype=torch.float32, seed=1), other, precision="fp32",
            codec=Codec.load(word_tokenizer).identity)
    shutil.copytree(word_tokenizer, other.parent / "tokenizer")
    loads, asked, stop_after = [], [], []

    def backend_for(name, run_options=None):
        def load(artifact, *, base_dtype):
            loads.append(str(artifact))
            return types.SimpleNamespace(model=None, manifest=mf.read(artifact))

        return types.SimpleNamespace(load=load, device="cpu", release=lambda: None)

    def answer(model, codec, questions, **kwargs):  # every reply right, a batch of two at a time
        for k in range(0, len(questions), 2):
            if stop_after and len(asked) >= stop_after[0]:
                raise KeyboardInterrupt  # the job is stopped between two batches
            asked.extend(q[0] for q in questions[k:k + 2])
            yield [{"id": qid, "gold": gold, "got": gold, "correct": True, "reply": f"#### {gold}",
                    "stopped_at_end_of_turn": True, "stop_ids": [1]} for qid, _, gold in questions[k:k + 2]]

    with patched(kilearn_run.device, backend_for=backend_for), patched(probes, answer=answer):
        out = tmp_path / "answers"

        def run(artifact, *more):
            return cli.main(["answers", str(artifact), "--data", str(gsm8k_dir), "--out", str(out), "--split", "test",
                             "--backend", "torch:cpu", "--precision", "fp32", "--base-dtype", "fp32",
                             "--batch-size", "2", *more])

        stop_after.append(2)
        with pytest.raises(KeyboardInterrupt):
            run(tiny_base)
        record = json.loads((out / "asked-test-0of1.json").read_text())
        assert record["teacher"]["digest"] == mf.read(tiny_base)["digest"]
        assert record["setting"]["max_new_tokens"] == 512
        assert len((out / "test-0of1.jsonl").read_text().splitlines()) == 2 and not (out / "test-0of1.json").exists()
        stop_after.clear()
        with pytest.raises(DatasetError, match=r"setting\.max_new_tokens 512 → 768"):
            run(tiny_base, "--max-new-tokens", "768")
        with pytest.raises(DatasetError, match=r"teacher\.digest"):
            run(other)
        assert loads == [str(tiny_base)]  # both refused before a model was loaded
        assert run(tiny_base) == 0  # the same teacher and setting: it goes on where it stopped
        rows = [json.loads(line) for line in (out / "test-0of1.jsonl").read_text().splitlines()]
        assert sorted(r["id"] for r in rows) == sorted(set(asked)) and len(rows) == len(asked) == 6
        assert json.loads((out / "test-0of1.json").read_text())["teacher"]["digest"] == mf.read(tiny_base)["digest"]
        with pytest.raises(DatasetError, match=r"teacher\.digest"):
            run(other)  # a finished shard keeps its teacher: its record is not rewritten in another's name

    def changed(name, run_options=None):  # the artifact's files changed between its manifest's read and its load
        loaded = types.SimpleNamespace(model=None, manifest={"digest": "z" * 64})
        return types.SimpleNamespace(load=lambda artifact, *, base_dtype: loaded, device="cpu", release=lambda: None)

    out = tmp_path / "again"
    with patched(kilearn_run.device, backend_for=changed), patched(probes, answer=answer):
        with pytest.raises(SystemExit, match="the teacher loaded is"):
            run(tiny_base)
    assert not (out / "test-0of1.jsonl").exists()
    capsys.readouterr()
