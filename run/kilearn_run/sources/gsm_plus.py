"""GSM-Plus (`qintongli/GSM-Plus`, CC BY-SA 4.0) as a test set: every question of GSM8K's test split rewritten eight
ways, 10,552 questions. It has no train split. A model trained on GSM8K's train questions is measured here on
questions it has not seen in forms it has not seen, which is what GSM8K's own test split stopped showing once the
base models passed 0.91 on it.

The eight rewrites of a question are eight consecutive rows, in GSM8K's test order: numerical substitution, digit
expansion, integer-decimal-fraction conversion, adding operation, reversing operation, problem understanding,
distraction insertion, critical thinking. A row's group is its rewrite. The last of them removes a quantity the
question needs, and its answer is `None`: it asks whether a model notices, not whether it computes, so it is scored
apart (`APART`) and the headline is the seven rewrites that have a number for an answer, 9,233 questions.

The questions are asked with GSM8K's answer-line instruction, the one the adapters were trained with. An answer is
read from the `####` line as GSM8K's is, with two additions the data needs: a fraction (`1/3`, 28 answers) is a
number, and an answer line with no number on it says the question has no answer.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterator

from kilearn_run.data.chat import Conversation
from kilearn_run.data.compiled import DatasetError
from kilearn_run.sources import gsm8k, hub

__all__ = ["NAME", "REPO", "conversations", "read_answer", "same_answer", "source_record", "verify"]


NAME = "gsm-plus"
REPO = "qintongli/GSM-Plus"
REVISION = "3b708db57b96a16e8e3368ed2956990c0809440e"  # the repository commit, pinned 2026-11-10
FILES = {
    "data/test-00000-of-00001.jsonl": {
        "sha256": "885c279bfa9cde767ea23f79fd462d566fa0dbf6af9f2dcf30c75aa94f3d4041", "bytes": 13317152},
}
SPLITS = {"data/test-00000-of-00001.jsonl": "test"}
ANSWER_LINE = gsm8k.ANSWER_LINE
REWRITES = 8  # rows per GSM8K test question
NO_ANSWER = "None"  # the dataset's answer where a needed quantity was removed
APART = ("critical thinking",)
VALUE = re.compile(r"-?\d[\d,]*(?:\.\d+)?(?:\s*/\s*\d[\d,]*(?:\.\d+)?)?")


def read_answer(text: str) -> str | None:
    """The answer a reply gives: the number or fraction on its first `####` line, `None` (the dataset's word) when
    that line has no number, else the last number in the text."""
    if "####" in text:
        tail = text.split("####", 1)[1].strip()
        line = tail.splitlines()[0] if tail else ""
        found = VALUE.search(line)
        if found:
            return re.sub(r"[,\s]", "", found.group(0))
        if line:
            return NO_ANSWER
    return gsm8k.final_number(text)


def value(answer: str) -> float | None:
    """A written number or fraction as a number; None for anything else."""
    try:
        top, _, bottom = answer.replace(",", "").partition("/")
        return float(top) / float(bottom) if bottom else float(top)
    except (ValueError, ZeroDivisionError):
        return None


def same_answer(got: str | None, gold: str | None) -> bool:
    """Both say there is no answer, or both are the same number (to 1e-6, GSM8K's rule)."""
    if got is None or gold is None:
        return False
    if NO_ANSWER in (got.strip(), gold.strip()):
        return got.strip() == gold.strip()
    a, b = value(got), value(gold)
    return a is not None and b is not None and abs(a - b) < 1e-6


def cluster(conversation_id: str) -> int:
    """The GSM8K test question a row was rewritten from: the unit a score's interval resamples."""
    return int(conversation_id.rsplit("-", 1)[1]) // REWRITES


def verify(data_dir: str | Path) -> dict:
    return hub.verify(data_dir, name=NAME, repo=REPO, revision=REVISION, files=FILES)


def source_record(data_dir: str | Path, *, instruction: str | None = None) -> dict:
    record = verify(data_dir)
    return record if not instruction else record | {"instruction": instruction}


def conversations(data_dir: str | Path, *, limit_per_split: int | None = None,
                  instruction: str | None = None) -> Iterator[Conversation]:
    """Every row as a test conversation: the rewritten question, the dataset's worked solution. `seed` in the meta
    is the row of GSM8K's test split the question was rewritten from."""
    data_dir = Path(data_dir)
    verify(data_dir)
    for remote, split in SPLITS.items():
        lines = (data_dir / hub.local_name(remote)).read_text(encoding="utf-8").splitlines()
        seed_question = None
        for i, line in enumerate(lines):
            if limit_per_split is not None and i >= limit_per_split:
                break
            row = json.loads(line)
            question, solution, answer = row["question"], row["solution"], row["answer"]
            if not all(isinstance(x, str) and x.strip() for x in (question, solution, answer)):
                raise DatasetError("source.row", f"{split} row {i} has an empty question, solution or answer")
            if i % REWRITES == 0:
                seed_question = row["seed_question"]
            elif row["seed_question"] != seed_question:
                raise DatasetError("source.row", f"{split} row {i} is not a rewrite of the question before it")
            yield Conversation(id=f"gsm-plus-{split}-{i:05d}", split=split,
                               messages=({"role": "user", "content": hub.prompt(question.strip(), instruction)},
                                         {"role": "assistant", "content": solution.strip()}),
                               meta={"source": NAME, "row": i, "final_answer": answer.strip(),
                                     "group": row["perturbation_type"], "seed": i // REWRITES})
