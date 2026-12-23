"""A task with a teacher's answers as the targets: the questions of the train split, each answered by a model
(a CLI's `answers` command), kept when the reply ended its turn and its `####` line is the dataset's answer. The task
is GSM8K unless another is named (`task`, a registered task of `kilearn_run.sources`); what is said of GSM8K below holds for
each.

Training on GSM8K's own worked answers teaches their terse format, and a strong base reasons worse in that format
than in its own words. Here the target is reasoning a model actually produced and got right:
the base's own (self-distillation) or a larger model's (distillation). The rejected rows are not repaired.

An answers folder holds, per shard K of N of a split:

    <split>-<K>of<N>.jsonl        one row per question: id, gold, got, correct, reply, stopped_at_end_of_turn
    <split>-<K>of<N>.json         the teacher artifact's digest, the decoding setting, counts, the rows file's
                                  SHA-256, written when the shard is finished
    asked-<split>-<K>of<N>.json   the teacher and the setting, written before the shard's first row (`asked`): a
                                  shard begun or resumed with another teacher or setting than any shard of the
                                  split records is refused (one with no rows yet may begin again)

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
from collections.abc import Mapping
from pathlib import Path
from typing import Iterator

from kilearn_run.files import write_json
from kilearn_run.hashing import sha256_file

from kilearn_run.data.chat import Conversation
from kilearn_run.data.compiled import DatasetError
from kilearn_run.sources import gsm8k

__all__ = ["conversations", "read"]


SHARD = re.compile(r"^(?P<split>[a-z]+)-(?P<k>\d+)of(?P<n>\d+)\.json$")
ASKED = re.compile(r"^asked-(?P<split>[a-z]+)-(?P<k>\d+)of(?P<n>\d+)\.json$")


def shard_name(split: str, k: int, n: int) -> str:
    return f"{split}-{k}of{n}"


def asked_path(answers_dir: str | Path, shard: str) -> Path:
    """Where a shard (`shard_name`) records the teacher and the setting it is answered with."""
    return Path(answers_dir) / f"asked-{shard}.json"


_ABSENT = object()


def _who(teacher: Mapping) -> dict:
    """What a teacher is: its digest, and with an adapter its base's; not where its folder was."""
    base = teacher.get("base")
    return {"digest": teacher.get("digest"), **({"base": base.get("digest")} if isinstance(base, Mapping) else {})}


def _differences(recorded: Mapping, now: Mapping) -> list[str]:
    """`teacher.digest 1a2b3c4d5e6f… → 9f8e7d6c5b4a…`, one per field that differs, the recorded value first."""
    def shown(value) -> str:
        if value is _ABSENT:
            return "absent"
        return f"{value[:12]}…" if isinstance(value, str) and len(value) == 64 else json.dumps(value)

    out = []
    for part, a, b in (("teacher", _who(recorded["teacher"]), _who(now["teacher"])),
                       ("setting", recorded["setting"], now["setting"])):
        for key in sorted(set(a) | set(b)):
            if a.get(key, _ABSENT) != b.get(key, _ABSENT):
                out.append(f"{part}.{key} {shown(a.get(key, _ABSENT))} → {shown(b.get(key, _ABSENT))}")
    return out


def asked(answers_dir: str | Path, split: str, shard: str, *, teacher: Mapping, setting: Mapping) -> None:
    """Record, or check, the teacher and the setting a shard (`shard_name`) of a split is answered with, before it
    answers a question: `asked-<split>-<K>of<N>.json`, written before its first row.

    A shard begun or resumed is compared with its own record and with every other shard's of the split, begun or
    finished, and refused with another teacher (its digest, and an adapter's base's) or another setting, naming each
    difference: one shard's rows are never answered by two teachers, and a split's shards agree before they are
    answered rather than when they are compiled. A shard begun before the record existed is checked against its
    finished record; one that has rows and no record of either kind is refused, since nothing says who answered
    them. A shard that has answered nothing under its own record (stopped before its first row) may begin again
    with another teacher or setting, agreeing with the split's other shards: its record is replaced."""
    answers_dir = Path(answers_dir)
    now = json.loads(json.dumps({"teacher": dict(teacher), "setting": dict(setting)}))  # as a file reads back
    own, finished, rows = asked_path(answers_dir, shard), answers_dir / f"{shard}.json", answers_dir / f"{shard}.jsonl"
    answered = rows.exists() and bool(rows.read_text(encoding="utf-8").strip())
    if not own.exists() and not finished.exists() and answered:
        raise DatasetError("answers.unrecorded", f"{rows} has rows and nothing records the teacher and setting that "
                                                 "answered them (it was begun before answers folders recorded "
                                                 "them): move it away to answer the shard again")
    unused = own.exists() and not finished.exists() and not answered  # recorded, and nothing answered under it
    others = sorted(p for p in answers_dir.glob(f"*{split}-*of*.json")
                    if (found := ASKED.match(p.name) or SHARD.match(p.name)) and found["split"] == split)
    for path in [p for p in (own, finished) if p.exists() and not (p == own and unused)] + \
            [p for p in others if p not in (own, finished)]:
        differences = _differences(json.loads(path.read_text(encoding="utf-8")), now)
        if differences:
            raise DatasetError("answers.asked", f"{shard} differs from what {path} records: "
                                                f"{'; '.join(differences)}. Answer into another folder, or with the "
                                                "recorded teacher and setting")
    if not own.exists() or unused:
        answers_dir.mkdir(parents=True, exist_ok=True)
        write_json(own, now, indent=1)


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
