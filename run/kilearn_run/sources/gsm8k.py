"""GSM8K (`openai/gsm8k`, the `main` configuration) as chat SFT: the question is the user turn, the worked answer the
assistant turn. The dataset is read from its Parquet files at a pinned repository revision, each checked by SHA-256
against the pins below before a row is read. GSM8K's answers end in `#### <number>`, which the task probe reads.

The dataset's own prompts are the bare questions. A model that was not trained on GSM8K's answer format replies in
its own words, and the last number in such a reply is often not its answer ("160 minutes (2 hours 40 minutes)"), so
a comparison of a base with a trained model needs both to be asked for the answer line: `ANSWER_LINE` is that
request, appended to the question when a set is compiled with it and when a probe asks with it.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterator

import pyarrow.parquet as pq

from kilearn_run.data.chat import Conversation
from kilearn_run.data.compiled import DatasetError
from kilearn_run.sources import hub
from kilearn_run.sources.hub import local_name, prompt  # noqa: F401  (kept importable from this module)

__all__ = ["NAME", "REPO", "conversations", "read_answer", "same_answer", "source_record", "verify"]


NAME = "gsm8k"
REPO = "openai/gsm8k"
REVISION = "740312add88f781978c0658806c59bc2815b9866"  # the repository commit, pinned 2026-11-08
FILES = {  # file → (sha256, bytes); written by a fetch of these pins (`hub`), checked on every read
    "main/train-00000-of-00001.parquet": None,
    "main/test-00000-of-00001.parquet": None,
}
SPLITS = {"main/train-00000-of-00001.parquet": "train", "main/test-00000-of-00001.parquet": "test"}
ANSWER_LINE = "Finish with the final answer alone on the last line, in the form: #### <number>"
NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
APART: tuple[str, ...] = ()  # groups scored apart from the headline; GSM8K has no groups


def final_number(text: str) -> str | None:
    """The answer a GSM8K reply gives: the number after the first `####`, else the last number in the text."""
    if "####" in text:
        tail = text.split("####", 1)[1]
        found = NUMBER.search(tail)
        if found:
            return found.group(0).replace(",", "").strip()
    numbers = NUMBER.findall(text)
    return numbers[-1].replace(",", "") if numbers else None


def same_number(a: str | None, b: str | None) -> bool:
    if a is None or b is None:
        return False
    try:
        return abs(float(a.replace(",", "")) - float(b.replace(",", ""))) < 1e-6
    except ValueError:
        return a == b


def verify(data_dir: str | Path) -> dict:
    """Check the pinned revision and every file's hash as recorded by the fetch; return the source record."""
    return hub.verify(data_dir, name=NAME, repo=REPO, revision=REVISION, files=FILES)


def source_record(data_dir: str | Path, *, instruction: str | None = None) -> dict:
    """The verified source record a compiled set carries; the instruction is part of what the set is."""
    record = verify(data_dir)
    return record if not instruction else record | {"instruction": instruction}


def conversations(data_dir: str | Path, *, limit_per_split: int | None = None,
                  instruction: str | None = None) -> Iterator[Conversation]:
    data_dir = Path(data_dir)
    verify(data_dir)
    for remote, split in SPLITS.items():
        table = pq.read_table(data_dir / local_name(remote), columns=["question", "answer"])
        questions, answers = table.column("question").to_pylist(), table.column("answer").to_pylist()
        for i, (q, a) in enumerate(zip(questions, answers)):
            if limit_per_split is not None and i >= limit_per_split:
                break
            if not isinstance(q, str) or not q.strip() or not isinstance(a, str) or not a.strip():
                raise DatasetError("source.row", f"{split} row {i} has an empty question or answer")
            yield Conversation(id=f"gsm8k-{split}-{i:05d}", split=split,
                               messages=({"role": "user", "content": prompt(q.strip(), instruction)},
                                         {"role": "assistant", "content": a.strip()}),
                               meta={"source": "gsm8k", "row": i, "final_answer": final_answer(a)})


def final_answer(answer: str) -> str:
    """The number after GSM8K's `####` marker, as the dataset writes it (digits, commas kept)."""
    marker = "####"
    if marker not in answer:
        raise DatasetError("source.answer", "a GSM8K answer ends in '#### <number>'")
    return answer.rsplit(marker, 1)[1].strip()


read_answer, same_answer = final_number, same_number  # the task interface (`sources/__init__.py`)
