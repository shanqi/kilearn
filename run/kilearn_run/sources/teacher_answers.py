"""A task with a teacher's answers as the targets: the questions of the train split, each answered by a model
(a CLI's `answers` command), kept when the reply ended its turn and its `####` line is the dataset's answer. The task
is GSM8K unless another is named (`task`, a registered task of `kilearn_run.sources`); what is said of GSM8K below holds for
each.

Training on GSM8K's own worked answers teaches their terse format, and a strong base reasons worse in that format
than in its own words. Here the target is reasoning a model actually produced and got right:
the base's own (self-distillation) or a larger model's (distillation). The rejected rows are not repaired.

An answers folder holds, per shard K of N of a split:

    <split>-<K>of<N>.jsonl   one row per question: id, gold, got, correct, reply, stopped_at_end_of_turn
    <split>-<K>of<N>.json    the teacher artifact's digest, the decoding setting, counts, the rows file's SHA-256

A set compiled from it has three splits: `train` and `heldout` from the kept train rows (every `heldout_every`-th
kept row is held out, so the held-out loss is on the same kind of target), and `test`, GSM8K's test split with the
same instruction in the prompt, whose ids the task probe reads. Conversation ids are GSM8K's own.

Several folders are several teachers in order of preference: a question's target is the first teacher's reply that
is a target. The base's own answers first and a second model's after them is self-distillation repaired where the
base was wrong, the only rows of such a set that teach the base an answer it did not already give.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterator

from kilearn_run.hashing import sha256_file

from kilearn_run.data.chat import Conversation
from kilearn_run.data.compiled import DatasetError
from kilearn_run.sources import gsm8k

__all__ = ["conversations", "read"]


SHARD = re.compile(r"^(?P<split>[a-z]+)-(?P<k>\d+)of(?P<n>\d+)\.json$")


def shard_name(split: str, k: int, n: int) -> str:
    return f"{split}-{k}of{n}"


def kept(row: dict, task=gsm8k) -> bool:
    """A reply is a target when it ended its turn and states the dataset's answer on a `####` line."""
    reply = row["reply"]
    return bool(row["stopped_at_end_of_turn"]) and "####" in reply and \
        task.same_answer(task.read_answer(reply), row["gold"])


def read(answers_dir: str | Path, *, split: str = "train", task=gsm8k) -> tuple[dict, dict[str, dict]]:
    """Every shard of the split, verified: complete (K = 0..N-1), one teacher, one setting, the task's own answers
    (a setting names its task unless it is GSM8K), hashes as recorded, no id twice. Returns the record for the
    set's manifest and the rows by id."""
    answers_dir = Path(answers_dir)
    metas = {}
    for path in sorted(answers_dir.glob(f"{split}-*of*.json")):
        found = SHARD.match(path.name)
        if found:
            metas[(int(found["k"]), int(found["n"]))] = json.loads(path.read_text(encoding="utf-8"))
    if not metas:
        raise DatasetError("answers.none", f"no finished {split} shard in {answers_dir}")
    counts = {n for _, n in metas}
    if len(counts) != 1 or sorted(k for k, _ in metas) != list(range(next(iter(counts)))):
        raise DatasetError("answers.shards", f"{answers_dir} holds shards {sorted(metas)}; a split needs K = 0..N-1 "
                                             "of one N")
    first = metas[min(metas)]
    if first["setting"].get("task", gsm8k.NAME) != task.NAME:
        raise DatasetError("answers.task", f"{answers_dir} answers {first['setting'].get('task', gsm8k.NAME)}, "
                                           f"not {task.NAME}")
    rows: dict[str, dict] = {}
    files = {}
    for (k, n), meta in sorted(metas.items()):
        if meta["teacher"]["digest"] != first["teacher"]["digest"] or meta["setting"] != first["setting"]:
            raise DatasetError("answers.mixed", f"shard {k} of {n} was answered by another teacher or setting")
        path = answers_dir / f"{shard_name(split, k, n)}.jsonl"
        if not path.exists() or sha256_file(path) != meta["rows_sha256"]:
            raise DatasetError("answers.hash", f"{path.name} is missing or differs from its record")
        files[path.name] = meta["rows_sha256"]
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["id"] in rows:
                raise DatasetError("answers.duplicate", f"{row['id']} was answered twice")
            rows[row["id"]] = row
    record = {"teacher": first["teacher"], "setting": first["setting"], "files": files, "answered": len(rows),
              "kept": sum(kept(r, task) for r in rows.values())}
    return record, rows


def read_teachers(answers, task=gsm8k) -> list[tuple[dict, dict[str, dict]]]:
    """One folder or several in order of preference, each verified; all were asked with one instruction, since
    the set's test prompts carry it."""
    folders = [answers] if isinstance(answers, (str, Path)) else list(answers)
    if not folders:
        raise DatasetError("answers.none", "no answers folder was named")
    teachers = [read(folder, task=task) for folder in folders]
    if len({record["setting"]["instruction"] for record, _ in teachers}) != 1:
        raise DatasetError("answers.instruction", "the teachers were asked with different instructions")
    return teachers


def targets(answers, *, split: str = "train", task=gsm8k) -> set[str]:
    """The ids that have a target in these folders. A second pass (the same teacher with more new tokens, or
    another teacher) asks only the questions outside this set (`answers --without-target-in`). Its
    folder then follows the first in `compile --answers`, and holds the rows the first pass could not give."""
    folders = [answers] if isinstance(answers, (str, Path)) else list(answers)
    return {i for folder in folders for i, row in read(folder, split=split, task=task)[1].items()
            if kept(row, task)}


def choose(teachers: list[tuple[dict, dict[str, dict]]], conversation_id: str,
           task=gsm8k) -> tuple[int, dict] | None:
    """The first teacher, in the order given, whose reply to the question is a target."""
    for index, (_, rows) in enumerate(teachers):
        row = rows.get(conversation_id)
        if row is not None and kept(row, task):
            return index, row
    return None


def replies(teachers: list[tuple[dict, dict[str, dict]]], conversation_id: str,
            task=gsm8k) -> list[tuple[int, dict]]:
    """Every teacher's target for the question, in the order given, a reply two teachers share once: several worked
    solutions of one question (`compile gsm8k-answers --every-teacher`)."""
    found, seen = [], set()
    for index, (_, rows) in enumerate(teachers):
        row = rows.get(conversation_id)
        if row is not None and kept(row, task) and row["reply"].strip() not in seen:
            seen.add(row["reply"].strip())
            found.append((index, row))
    return found


def source_record(data_dir: str | Path, answers, *, heldout_every: int, every_teacher: bool = False,
                  task=gsm8k) -> dict:
    teachers = read_teachers(answers, task)
    head = {"kind": "teacher-answers", "of": task.verify(data_dir),
            "instruction": teachers[0][0]["setting"]["instruction"], "heldout_every": heldout_every}
    if len(teachers) == 1:
        return {**head, **teachers[0][0]}
    ids = sorted({i for _, rows in teachers for i in rows})
    head = {**head, "teachers": [record for record, _ in teachers], "answered": len(ids)}
    if every_teacher:
        found = [replies(teachers, i, task) for i in ids]
        chosen = [index for per_question in found for index, _ in per_question]
        head = {**head, "every_teacher": True, "questions": sum(1 for per_question in found if per_question)}
    else:
        chosen = [found[0] for found in (choose(teachers, i, task) for i in ids) if found is not None]
    return {**head, "kept": len(chosen), "kept_from": [chosen.count(index) for index in range(len(teachers))]}


def conversations(data_dir: str | Path, answers, *, heldout_every: int = 16, limit_per_split: int | None = None,
                  every_teacher: bool = False, task=gsm8k) -> Iterator[Conversation]:
    """The test split as it is, and the train questions that have a target: the first teacher's that has one, or
    with `every_teacher` each teacher's distinct reply as an example of its own (`<id>+t<index>` after the first).
    Every Nth such question is held out, with all its replies, so no held-out question is trained on."""
    if heldout_every < 2:
        raise DatasetError("answers.heldout", "heldout_every is at least 2")
    teachers = read_teachers(answers, task)
    instruction = teachers[0][0]["setting"]["instruction"]
    taken = {"train": 0, "heldout": 0}
    position = 0
    for conv in task.conversations(data_dir, instruction=instruction):
        if conv.split == "test":
            if limit_per_split is None or conv.meta["row"] < limit_per_split:
                yield conv
            continue
        if every_teacher:
            found = replies(teachers, conv.id, task)
        else:
            found = [first] if (first := choose(teachers, conv.id, task)) is not None else []
        if not found:
            continue
        split = "heldout" if position % heldout_every == heldout_every - 1 else "train"
        position += 1
        for nth, (index, row) in enumerate(found):
            if not task.same_answer(row["gold"], conv.meta["final_answer"]):
                raise DatasetError("answers.gold", f"{conv.id}: the answers file's gold is not the dataset's")
            if limit_per_split is not None and taken[split] >= limit_per_split:
                continue
            taken[split] += 1
            meta = {"source": f"{task.NAME}-answers", "row": conv.meta["row"],
                    "final_answer": conv.meta["final_answer"]}
            if "group" in conv.meta:
                meta["group"] = conv.meta["group"]
            if len(teachers) > 1:  # a one-teacher set stays the set it was before several teachers could be named
                meta["teacher"] = index
            yield Conversation(id=conv.id if nth == 0 else f"{conv.id}+t{index}", split=split,
                               messages=(conv.messages[0], {"role": "assistant", "content": row["reply"].strip()}),
                               meta=meta)
