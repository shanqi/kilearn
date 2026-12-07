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
