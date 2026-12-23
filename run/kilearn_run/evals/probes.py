"""Task probes: a before/after measurement on the same items, for the verdict's C4 (`kilearn_run.run.convergence`).

The probe is exact match on a task (`kilearn_run.sources`; GSM8K was the first): the question rendered through the
artifact's own codec with the generation prompt (the same prefix the trained example started with, which
`kilearn_run.data.chat` proves), greedy decoding, and the answer on the `####` line compared with the dataset's by the
task's own rule. A probe is an *evaluation*, so it uses the model's own `generate`
with a KV cache, outside kilearn's loop; it changes nothing and records every reply.

Scores are 0 or 1 per item; the verdict pairs before and after on the same items (paired bootstrap). A benchmark
harness on a serving runtime scores a task properly, at scale; this probe is the training-time check that the artifact
learned the task's format and some of its answers, not the benchmark result.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Iterator, Sequence

import torch
from kilearn.codec import Codec
from kilearn_run.data import compiled
from kilearn_run.run.folder import RunFolder
from kilearn_run.sources import gsm8k

__all__ = ["answer", "drawn", "exact_match", "first_turn", "greedy", "in_halves", "items", "record"]


final_number, same_number = gsm8k.final_number, gsm8k.same_number  # the answer format is the source's


def first_turn(text: str, end_of_turn: str) -> str:
    """The reply up to the template's end of turn. Generation stops at that token, but a model that fails to emit
    it runs on into further turns; what counts as its answer is the first turn only."""
    marker = end_of_turn.strip()
    return text.split(marker, 1)[0] if marker and marker in text else text


def items(set_dir: str | Path, *, split: str, n: int) -> list[dict]:
    """The first `n` examples of the split, with the question text and gold answer from their meta."""
    manifest = compiled.read(set_dir, verify_shards=False)
    out = []
    for example in compiled.examples_of(set_dir, manifest, split):
        if len(out) >= n:
            break
        out.append(example.meta)
    return out


def drawn(set_dir: str | Path, *, split: str, n: int, by: str | None = None, seed: int = 0) -> tuple[list[dict], dict]:
    """`n` examples of the split, with the question text and gold answer from their meta, and how they were drawn
    (`compiled.draw`): the first `n` without `by`; with it (a task's `STRATUM`, MATH's `subject`), stratified by
    that meta key from `seed`. The draw is part of the probe's identity: a probe records it, a base measurement is
    cached under it, and C4 pairs a before and an after only when it is the same."""
    if not by:
        return items(set_dir, split=split, n=n), {"kind": "first"}
    metas = compiled.metas_of(set_dir, compiled.read(set_dir, verify_shards=False), split)
    positions, how = compiled.draw(metas, n, by=by, seed=seed)
    return [metas[p] for p in positions], how


def greedy(model, input_ids: torch.Tensor, attention_mask: torch.Tensor, *, max_new_tokens: int, pad_id: int,
           stop_ids: Sequence[int], stage: int = 0) -> list[torch.Tensor]:
    """Each row's new tokens under greedy decoding with the model's own `generate`.

    `generate` decodes every row of a batch until the last one stops, so one long reply holds a whole batch to the
    token budget: on GSM8K's test split a reply is about 300 tokens and one in thirty runs to 768, and most batches
    of 32 hold such a reply. With `stage` set, decoding goes `stage` tokens at a time: the rows that reached a stop
    token leave the batch, and `generate` continues the others from the cache it returned, its rows selected as beam
    search selects them (`reorder_cache`). A row is decoded by the same calls with the same cache either way; what
    changes is the batch it is computed in, which is what a different `batch_size` changes too."""
    width = input_ids.shape[1]
    if not stage:
        out = model.generate(input_ids=input_ids, attention_mask=attention_mask, max_new_tokens=max_new_tokens,
                             do_sample=False, pad_token_id=pad_id, eos_token_id=list(stop_ids))
        return list(out[:, width:])
    stops = torch.tensor(list(stop_ids), device=input_ids.device)
    replies: list[torch.Tensor | None] = [None] * input_ids.shape[0]
    alive = torch.arange(input_ids.shape[0], device=input_ids.device)
    cache = None
    while True:
        taken = input_ids.shape[1] - width
        out = model.generate(input_ids=input_ids, attention_mask=attention_mask, past_key_values=cache,
                             max_new_tokens=min(stage, max_new_tokens - taken), do_sample=False,
                             pad_token_id=pad_id, eos_token_id=list(stop_ids), return_dict_in_generate=True)
        sequences = out.sequences
        stopped = torch.isin(sequences[:, input_ids.shape[1]:], stops).any(dim=1)
        if sequences.shape[1] - width >= max_new_tokens:
            stopped[:] = True  # the budget is spent: what is left is cut off
        for row in torch.nonzero(stopped).flatten().tolist():
            replies[int(alive[row])] = sequences[row, width:]
        keep = torch.nonzero(~stopped).flatten()
        if keep.numel() == 0:
            return replies
        grown = sequences.shape[1] - attention_mask.shape[1]
        attention_mask = torch.cat([attention_mask, attention_mask.new_ones(attention_mask.shape[0], grown)], dim=1)
        input_ids, attention_mask, alive = sequences[keep], attention_mask[keep], alive[keep]
        cache = out.past_key_values
        cache.reorder_cache(keep)


def in_halves(decode, chunk: Sequence) -> list:
    """`decode(chunk)`, or where a batch does not fit the card's memory, its two halves decoded in turn (and theirs).

    A batch's memory is its rows times their length, and a task's long replies arrive together: MATH's 27B batches
    of 256 fit on an H200 for the short questions and not for the long ones, and a process that dies
    there loads the model again. One row that does not fit is an error."""
    pending, rows = [chunk], []
    while pending:
        part = pending.pop(0)
        try:
            rows += decode(part)
            continue
        except torch.OutOfMemoryError:
            if len(part) < 2:
                raise
        if torch.cuda.is_available():  # outside the handler: the failed batch's tensors are released by now
            torch.cuda.empty_cache()
        print(f"out of memory at {len(part)} rows: decoding them in two halves", flush=True)
        pending[:0] = [part[:len(part) // 2], part[len(part) // 2:]]
    return rows


@torch.no_grad()
def answer(model, codec: Codec, questions: Sequence[tuple[str, str, str]], *, device, max_new_tokens: int,
           batch_size: int, precision: str, stage: int = 0, task=gsm8k) -> Iterator[list[dict]]:
    """Greedy replies to `(id, user text, gold)` questions, one list of rows per batch, in the order given, each
    read and compared with its gold by the task's rule.

    Generation stops at the template's end of turn, not only at the tokenizer's eos: for Qwen the two differ
    (<|im_end|> ends a turn, <|endoftext|> a document), and a reply that ran on past its turn is not its answer.
    `stage` decodes that many tokens at a time and drops the finished rows in between (`greedy`). A batch that
    does not fit the card's memory is decoded in halves (`in_halves`)."""
    from kilearn import onboard
    from kilearn import params as kp

    tokenizer = codec.tokenizer
    tokenizer.padding_side = "left"
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    end_of_turn = codec.end_of_turn("assistant")
    eot_ids = tokenizer(end_of_turn.strip(), add_special_tokens=False)["input_ids"]
    stop_ids = sorted({tokenizer.eos_token_id, *eot_ids[:1]} - {None})
    was_training = model.training
    model.eval()

    def decode(chunk):
        prompts = [tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                                 add_generation_prompt=True, **codec.options["template_kwargs"])
                   for _, text, _ in chunk]
        encoded = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        with kp.compute(precision, model, onboard.fp32_modules(model, precision),
                        onboard.lowered(model, precision)):
            out = greedy(model, encoded["input_ids"], encoded["attention_mask"], max_new_tokens=max_new_tokens,
                         pad_id=pad_id, stop_ids=stop_ids, stage=stage)
        rows = []
        for (qid, _, gold), row in zip(chunk, out):
            raw = tokenizer.decode(row, skip_special_tokens=False)
            text = first_turn(raw, end_of_turn).replace(tokenizer.pad_token or "", "")
            if tokenizer.eos_token:
                text = text.replace(tokenizer.eos_token, "")
            got = task.read_answer(text)
            rows.append({"id": qid, "gold": gold, "got": got, "correct": task.same_answer(got, gold), "reply": text,
                         "stopped_at_end_of_turn": end_of_turn.strip() in raw, "stop_ids": stop_ids})
        return rows

    try:
        for k in range(0, len(questions), batch_size):
            yield in_halves(decode, questions[k:k + batch_size])
    finally:
        model.train(was_training)


def exact_match(model, codec: Codec, task, data_dir: str | Path, probe_items: Sequence[dict], *, device,
                max_new_tokens: int = 320, batch_size: int = 8, precision: str = "bf16",
                instruction: str | None = None, stage: int = 0) -> dict:
    """Greedy answers to the probe items' questions; returns per-item scores and every reply. `instruction` is
    appended to each question (`hub.prompt`): the prompt of a set compiled with it, or the request for the answer
    line that makes a free-form reply readable."""
    asked = {conv.id: (conv.messages[0]["content"], conv.meta["final_answer"])
             for conv in task.conversations(data_dir, instruction=instruction)}
    questions = [(m["id"], *asked[m["id"]]) for m in probe_items]
    scores, replies, stop_ids = [], [], []
    for rows in answer(model, codec, questions, device=device, max_new_tokens=max_new_tokens, batch_size=batch_size,
                       precision=precision, stage=stage, task=task):
        for row in rows:
            stop_ids = row.pop("stop_ids")
            scores.append(1.0 if row.pop("correct") else 0.0)
            replies.append(row | {"reply": row["reply"][:2000]})
    name = f"{task.NAME}_exact_match".replace("-", "_") + ("_answer_line" if instruction else "")
    return {"name": name, "task": task.NAME, "items": [m["id"] for m in probe_items], "scores": scores,
            "mean": sum(scores) / max(len(scores), 1), "replies": replies, "max_new_tokens": max_new_tokens,
            "stopped_at_end_of_turn": sum(r["stopped_at_end_of_turn"] for r in replies), "stop_ids": stop_ids,
            "answer_lines": sum("####" in r["reply"] for r in replies)}


def rescored(result: dict) -> dict:
    """A stored measurement scored again from its replies by the current rule, so a cached base and a fresh run
    are always read the same way (gold answers written with a comma were unreadable under an earlier rule). A
    measurement names its task unless it is GSM8K's from before tasks were named."""
    from kilearn_run import sources

    task = sources.task(result.get("task", gsm8k.NAME))
    scores = [1.0 if task.same_answer(r["got"], r["gold"]) else 0.0 for r in result["replies"]]
    return result | {"scores": scores, "mean": sum(scores) / max(len(scores), 1)}


def record(folder: RunFolder, result: dict, *, when: str, step: int) -> None:
    """Write a probe event the verdict reads (`when` is before or after), with the draw of a probe whose items were
    not the first n (`drawn`)."""
    drew = {"draw": result["draw"]} if "draw" in result else {}  # absent for the first n, as before draws
    folder.event("probe", step=step, when=when, name=result["name"], items=result["items"], scores=result["scores"],
                 mean=result["mean"], replies=result["replies"], **drew)


def ids_of(probe_items: Iterable[dict]) -> list[str]:
    return [m["id"] for m in probe_items]
