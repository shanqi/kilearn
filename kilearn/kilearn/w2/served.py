"""The rows of an on-policy stage written by a serving engine (vLLM, llama.cpp's llama-server) in place of the
student's own sampler, in the same --rollouts folder, so the trainers do not change.

Three kinds of process share the folder, as `policy.write` describes, with the writing split in two:

    the engine side   `w2_policy ... --serve --servers URL ...`: for each round, the student version that writes it
                      is put on the servers (`--reload`, a command the caller provides: export the version dense,
                      restart the servers on it), and every row of every part of the round is sent to them at once,
                      the longest limits first; each part's replies land in `served/` as one file when its last
                      reply is back. No model is held: the servers hold it.
    the scorers       `w2_policy ... --write --served`: today's writers without the sampling. A scorer reads its
                      part's replies, reads them with the kiln student (the record each token's ratio is taken
                      against) and with the teacher (the opd advantage, or the checker and the anchor), and writes
                      the step's part file exactly as a writer does.
    the trainers      unchanged: the step files are the files they read today.

The engine draws at temperature 1 from the student exported dense (`w2_export plain`: the same function to fp32
rounding, rounded to bf16), with nothing truncating the distribution, one seed a row, each row to its own part's
limit, ending only at --eos. With --stop-loops the reply is read as it is written and kilearn's own `looping` check
stops it every 8 tokens, as the kiln sampler does; the row keeps its loop and has not ended.

The record a trainer's importance ratio is taken against (`sampler_logprobs`) is the kiln student's own teacher-forced
log-probability of each drawn token (`policy.read_logprobs`), not the engine's: the same read opd already makes for its
advantage, under the contract the trainers train under. The engine's own log-probability of each token is kept beside
it (`engine_logprobs`), and each part's log says how far the two are: the mean of log p_engine − log p_kiln over the
drawn tokens (an estimate of KL(engine ‖ kiln): how far off-policy the engine's text is) and its mean absolute value.
"""

from __future__ import annotations

import http.client
import json
import math
import os
import queue
import subprocess
import threading
import time
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from kilearn import manifest as mf
from kilearn import signals as ks
from kilearn.w2 import distill
from kilearn.w2 import policy as kpol

__all__ = ["ENGINES", "Job", "LlamaServer", "OpenAICompletions", "REPLIES", "Reply", "SERVED", "ServedSampler",
           "batches_of", "generate", "held_file", "loop_cut", "read_replies", "replies_file", "request_seed", "serve",
           "write_replies"]

REPLIES = "kiln.served_replies/1"
SERVED = "served"  # the engine side's folder inside --rollouts
LOOP_EVERY = 8  # tokens between two loop checks, as `policy.sample_groups` checks


@dataclass
class Reply:
    """One row as the engine wrote it: the drawn tokens (the end token included when the row ended), the engine's
    log-probability of each (NaN where the engine gave none), whether it ended at --eos, whether the loop stop
    halted it, and how it stopped: "end", "limit", "loop", or "other" (the engine stopped for its own reason, such
    as an end-of-generation token that is not --eos: kept as written, not ended)."""

    tokens: list[int]
    logprobs: list[float]
    ended: bool
    halted: bool
    stop: str
    seconds: float = 0.0


def request_seed(base: int, row: int) -> int:
    """The engine's seed for row `row` of a part whose kiln seed is `base`: a row's own, under 2^31 (llama.cpp takes
    32 bits)."""
    return (base * 1_000_003 + row) % (2 ** 31)


def loop_cut(tokens: Sequence[int], ends: Iterable[int] = ()) -> int | None:
    """Where the kiln sampler's loop stop would have halted a row that wrote `tokens`: the first count of tokens, a
    multiple of 8, at which the row has not yet ended and `policy.looping` holds of its tokens so far; None if never.
    (The kiln sampler marks a row ended by the token it has just drawn before it looks for a loop.)"""
    ends = set(ends)
    first_end = next((i for i, t in enumerate(tokens) if t in ends), None)
    for n in range(LOOP_EVERY, len(tokens) + 1, LOOP_EVERY):
        if first_end is not None and first_end < n:
            return None
        if kpol.looping(tokens[max(0, n - kpol.LOOP_TAIL):n]):
            return n
    return None


def _finish(tokens: list[int], logprobs: list[float], ends: Sequence[int], limit: int, stop_loops: bool,
            seconds: float) -> Reply:
    """A reply as the kiln sampler keeps a row: to its first end token, or to where the loop stop halts it, or to its
    limit."""
    ends = list(ends)
    logprobs = list(logprobs[:len(tokens)]) + [math.nan] * max(0, len(tokens) - len(logprobs))
    first = next((i for i, t in enumerate(tokens) if t in ends), None)
    if first is not None:
        tokens, logprobs = tokens[:first + 1], logprobs[:first + 1]
    if stop_loops:
        cut = loop_cut(tokens, ends)
        if cut is not None:
            return Reply(tokens[:cut], logprobs[:cut], False, True, "loop", seconds)
    tokens, logprobs = tokens[:limit], logprobs[:limit]
    ended = bool(tokens) and tokens[-1] in ends
    return Reply(tokens, logprobs, ended, False, "end" if ended else ("limit" if len(tokens) >= limit else "other"), seconds)


class _Stream:
    """A server's answer read line by line as it is written (server-sent events): `chunks()` yields each event's
    JSON, and `close()` drops the connection, which the server takes as the request's end (both servers cancel it)."""

    def __init__(self, url: str, body: dict, timeout: float, headers: dict | None = None):
        parts = urllib.parse.urlsplit(url)
        if parts.scheme != "http":
            raise ValueError(f"{url}: an engine is reached over plain http on its own network")
        self.connection = http.client.HTTPConnection(parts.hostname, parts.port or 80, timeout=timeout)
        self.connection.request("POST", parts.path, json.dumps(body), {"Content-Type": "application/json", **(headers or {})})
        self.response = self.connection.getresponse()
        if self.response.status != 200:
            said = self.response.read()[:400].decode("utf-8", "replace")
            self.close()
            raise EngineError(f"{url}: HTTP {self.response.status}: {said}")

    def chunks(self):
        if "text/event-stream" not in (self.response.getheader("Content-Type") or ""):
            yield json.loads(self.response.read())
            return
        while True:
            line = self.response.readline()
            if not line:
                return
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                return
            yield json.loads(data)

    def close(self) -> None:
        try:
            self.connection.close()
        except OSError:
            pass


class EngineError(RuntimeError):
    """An engine failed a request, or answered it with something a row cannot be made of."""


def _get(url: str, timeout: float) -> dict:
    parts = urllib.parse.urlsplit(url)
    connection = http.client.HTTPConnection(parts.hostname, parts.port or 80, timeout=timeout)
    try:
        connection.request("GET", parts.path)
        response = connection.getresponse()
        body = response.read()
        if response.status != 200:
            raise EngineError(f"{url}: HTTP {response.status}")
        return json.loads(body)
    finally:
        connection.close()


class _Engine:
    """What both servers share: a base URL, how a request is read as it is written, and the loop stop."""

    name = "engine"

    def __init__(self, url: str, *, model: str = "", timeout: float = 7200.0, stream: bool = True):
        self.url, self.model, self.timeout, self.stream = url.rstrip("/"), model, timeout, stream

    def identity(self) -> list[str]:
        """The names the server serves its model under (its OpenAI-compatible /v1/models): the reload hook names the
        model after the version it put there (`version_name`), and a server that serves another is not written from."""
        return [str(entry.get("id")) for entry in _get(self.url + "/v1/models", 30.0).get("data", [])]

    def _read(self, path: str, body: dict, parse: Callable[[dict], tuple[list[int], list[float], str | None]],
              ends: Sequence[int], limit: int, stop_loops: bool) -> Reply:
        began = time.monotonic()
        stream = _Stream(self.url + path, body, self.timeout)
        tokens: list[int] = []
        logprobs: list[float] = []
        checked, ended = 0, False
        try:
            for chunk in stream.chunks():
                more, values, said = parse(chunk)
                tokens += more
                logprobs += values
                # The kiln sampler's check at every multiple of 8 tokens while the row has not ended; on a loop the
                # connection is dropped, which ends the request on the server.
                while stop_loops and not ended and checked + LOOP_EVERY <= len(tokens):
                    ended = any(t in ends for t in tokens[checked:checked + LOOP_EVERY])
                    checked += LOOP_EVERY
                    if not ended and kpol.looping(tokens[max(0, checked - kpol.LOOP_TAIL):checked]):
                        return _finish(tokens[:checked], logprobs[:checked], ends, limit, stop_loops,
                                       time.monotonic() - began)
                if said is not None:
                    break
        finally:
            stream.close()
        return _finish(tokens, logprobs, ends, limit, stop_loops, time.monotonic() - began)


class LlamaServer(_Engine):
    """llama.cpp's llama-server, its native /completion: the prompt as token IDs, `samplers` cut to the temperature
    alone (the distribution then drawn from is the model's softmax at temperature 1) and every other sampler set to
    leave it, a seed a request, the drawn token's probability before any sampler (`n_probs`, not post-sampling) and
    the token IDs written. llama-server ends a reply at any end-of-generation token of its vocabulary; a reply that
    ends on one that is not --eos is kept as written and has not ended (`Reply.stop` "other")."""

    name = "llama"

    def generate(self, prompt: Sequence[int], limit: int, seed: int, ends: Sequence[int], stop_loops: bool) -> Reply:
        body = {"prompt": [int(t) for t in prompt], "n_predict": int(limit), "seed": int(seed), "temperature": 1.0,
                "samplers": ["temperature"], "top_k": 0, "top_p": 1.0, "min_p": 0.0, "typical_p": 1.0,
                "repeat_penalty": 1.0, "repeat_last_n": 0, "presence_penalty": 0.0, "frequency_penalty": 0.0,
                "dry_multiplier": 0.0, "xtc_probability": 0.0, "top_n_sigma": -1.0, "mirostat": 0,
                "dynatemp_range": 0.0, "n_probs": 1, "post_sampling_probs": False, "return_tokens": True,
                "cache_prompt": False, "ignore_eos": False, "stream": self.stream}

        def parse(chunk: dict):
            more = [int(t) for t in chunk.get("tokens") or []]
            entries = chunk.get("completion_probabilities") or []
            values = [float(e["logprob"]) if isinstance(e.get("logprob"), (int, float)) else math.nan for e in entries]
            if entries and len(entries) == len(more) and any(e.get("id") not in (None, t) for e, t in zip(entries, more)):
                raise EngineError(f"{self.url}: the probabilities name other tokens than the ones written")
            said = None
            if chunk.get("stop"):
                said = {"eos": "end", "limit": "limit"}.get(chunk.get("stop_type"), "other")
            return more, values, said

        return self._read("/completion", body, parse, ends, limit, stop_loops)


class OpenAICompletions(_Engine):
    """An OpenAI-compatible /v1/completions server (vLLM): the prompt as token IDs, temperature 1 with no top-k,
    top-p or min-p and no penalties, a seed a request, `ignore_eos` with --eos as the only stop tokens (so a reply ends
    exactly where the kiln sampler's would), the drawn token's log-probability (`logprobs: 0`) and the token IDs
    (`return_token_ids`, or tokens written as "token_id:N"). `model` is the served name the reload hook gave the
    version; a server serving another name refuses the request."""

    name = "openai"

    def generate(self, prompt: Sequence[int], limit: int, seed: int, ends: Sequence[int], stop_loops: bool) -> Reply:
        body = {"model": self.model, "prompt": [int(t) for t in prompt], "max_tokens": int(limit), "seed": int(seed),
                "temperature": 1.0, "top_p": 1.0, "top_k": -1, "min_p": 0.0, "presence_penalty": 0.0,
                "frequency_penalty": 0.0, "repetition_penalty": 1.0, "logprobs": 0, "ignore_eos": True,
                "stop_token_ids": [int(t) for t in ends], "skip_special_tokens": False, "return_token_ids": True,
                "return_tokens_as_token_ids": True, "stream": self.stream}

        def parse(chunk: dict):
            choice = (chunk.get("choices") or [{}])[0]
            lp = choice.get("logprobs") or {}
            named = [int(str(t).split(":", 1)[1]) for t in lp.get("tokens") or [] if str(t).startswith("token_id:")]
            more = [int(t) for t in choice.get("token_ids") or []] or named
            values = [float(v) if isinstance(v, (int, float)) else math.nan for v in lp.get("token_logprobs") or []]
            said = None
            if choice.get("finish_reason"):
                said = "limit" if choice["finish_reason"] == "length" else "end"
                reason = choice.get("stop_reason")
                if said == "end" and isinstance(reason, int) and reason in ends and (not more or more[-1] != reason):
                    more, values = more + [reason], values + [math.nan]  # a server that leaves its stop token out
            return more, values, said

        return self._read("/v1/completions", body, parse, ends, limit, stop_loops)


ENGINES = {"llama": LlamaServer, "openai": OpenAICompletions}


def version_name(version: int) -> str:
    """The name a reload hook serves student version `version` under."""
    return f"kiln-v{version:06d}"


# --- many rows over many servers -------------------------------------------------------------------------------------


@dataclass(order=True)
class Job:
    """One row to write: sent in order of `order` (the longest limits first), its reply handed to `done(key, reply)`."""

    order: tuple
    key: tuple = field(compare=False)
    prompt: list[int] = field(compare=False)
    limit: int = field(compare=False)
    seed: int = field(compare=False)


def generate(engines: Sequence, slots: int, jobs: Sequence[Job], ends: Sequence[int], stop_loops: bool,
             done: Callable[[tuple, Reply], None], *, retries: int = 2, say: Callable[[dict], None] | None = None) -> None:
    """Every job's reply, `slots` requests at a time on each engine, the jobs taken in their order: continuous
    batching on the server keeps each slot busy whatever the others write. A request that fails is sent again up to
    `retries` more times (to any engine); one that fails beyond that fails the call once the requests in flight are
    back. `done` is called from the workers, one reply at a time."""
    if slots < 1 or not engines:
        raise ValueError("at least one engine and one slot")
    work: queue.PriorityQueue = queue.PriorityQueue()
    for job in sorted(jobs):
        work.put((job, 0))
    failed: list[BaseException] = []
    lock = threading.Lock()

    def worker(engine) -> None:
        while not failed:
            try:
                job, tries = work.get_nowait()
            except queue.Empty:
                return
            try:
                reply = engine.generate(job.prompt, job.limit, job.seed, ends, stop_loops)
            except (OSError, EngineError, http.client.HTTPException, ValueError) as error:
                if tries < retries:
                    if say:
                        with lock:
                            say({"event": "retry", "row": list(job.key), "engine": engine.url, "error": repr(error)[:300]})
                    work.put((job, tries + 1))
                    time.sleep(min(30.0, 2.0 * 2 ** tries))
                    continue
                failed.append(error)
                return
            try:
                with lock:
                    done(job.key, reply)
            except BaseException as error:  # noqa: BLE001 - a part that cannot be written fails the call, not a thread
                failed.append(error)
                return

    threads = [threading.Thread(target=worker, args=(engine,), daemon=True) for engine in engines for _ in range(slots)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if failed:
        raise EngineError(f"a row failed beyond {retries} retries: {failed[0]!r}") from failed[0]


# --- a part's replies as a file ----------------------------------------------------------------------------------------


def replies_file(folder: str | Path, step: int, part: int) -> Path:
    return Path(folder) / SERVED / f"step-{step:06d}.part-{part:02d}.replies.safetensors"


def held_file(folder: str | Path, version: int) -> Path:
    return Path(folder) / SERVED / f"held-v{version:06d}.replies.safetensors"


def write_replies(path: str | Path, picks: Sequence[int], samples: int, replies: Sequence[Reply], header: dict) -> None:
    """A part's replies, row r of prompt picks[r // samples], in one file that appears whole under its name."""
    if len(replies) != len(picks) * samples:
        raise ValueError(f"{len(replies)} replies for {len(picks)} prompts of {samples} rows")
    lengths = torch.tensor([len(r.tokens) for r in replies], dtype=torch.long)
    tensors = {"picks": torch.tensor(list(picks), dtype=torch.long), "lengths": lengths,
               "tokens": torch.tensor([t for r in replies for t in r.tokens], dtype=torch.int32).reshape(-1),
               "engine_logprobs": torch.tensor([v for r in replies for v in r.logprobs], dtype=torch.float32).reshape(-1),
               "ended": torch.tensor([r.ended for r in replies], dtype=torch.uint8),
               "halted": torch.tensor([r.halted for r in replies], dtype=torch.uint8),
               "other": torch.tensor([r.stop == "other" for r in replies], dtype=torch.uint8),
               "seconds": torch.tensor([r.seconds for r in replies], dtype=torch.float32)}
    record = {"schema": REPLIES, "samples": samples, **header}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + f".part{os.getpid()}")
    save_file(tensors, str(part), metadata={"kiln_served_replies": json.dumps(record, sort_keys=True)})
    os.replace(part, path)


def read_replies(path: str | Path) -> tuple[list[int], list[Reply], dict]:
    """A part's picks, its replies in row order and its record."""
    with safe_open(str(path), framework="pt") as f:
        raw = (f.metadata() or {}).get("kiln_served_replies")
        if raw is None or json.loads(raw).get("schema") != REPLIES:
            raise ValueError(f"{path} is not a part's served replies ({REPLIES})")
        t = {name: f.get_tensor(name) for name in f.keys()}
    record = json.loads(raw)
    bounds = [0, *torch.cumsum(t["lengths"], 0).tolist()]
    tokens, values = t["tokens"].tolist(), t["engine_logprobs"].tolist()
    replies = [Reply(tokens[a:b], values[a:b], bool(e), bool(h), "loop" if h else ("end" if e else ("other" if o else "limit")),
                     float(s))
               for a, b, e, h, o, s in zip(bounds, bounds[1:], t["ended"].tolist(), t["halted"].tolist(),
                                           t["other"].tolist(), t["seconds"].tolist())]
    return t["picks"].tolist(), replies, record


def batches_of(prompts: kpol.Prompts, picks: Sequence[int], samples: int, replies: Sequence[Reply], device) -> list[ks.Batch]:
    """The replies as the kiln sampler returns its rows (`policy.sample_staged`): one batch a prompt over its own
    unpadded prompt, rows right-padded to the group's longest, the loss mask on each row's written tokens, the
    sampler's temperature 1, and the engine's log-probability of each written token (0 where it gave none). The
    record (`sampler_logprobs`) is left at zero: the scorer reads it with the student."""
    batches = []
    for g, index in enumerate(picks):
        prompt = prompts.ids[index, :int(prompts.length[index])]
        n, mine = len(prompt), replies[g * samples:(g + 1) * samples]
        if any(not r.tokens for r in mine):
            raise ValueError(f"prompt {index}: a reply with no token; the kiln sampler writes at least one")
        width = n + max(len(r.tokens) for r in mine)
        full = torch.zeros((samples, width), dtype=torch.long)
        mask = torch.zeros((samples, width - 1), dtype=torch.bool)
        engine = torch.zeros((samples, width - 1), dtype=torch.float32)
        for i, reply in enumerate(mine):
            k = len(reply.tokens)
            full[i, :n], full[i, n:n + k] = prompt, torch.tensor(reply.tokens, dtype=torch.long)
            mask[i, n - 1:n - 1 + k] = True
            engine[i, n - 1:n - 1 + k] = torch.nan_to_num(torch.tensor(reply.logprobs, dtype=torch.float32), nan=0.0)
        batches.append(ks.Batch(full[:, :-1].to(device), full[:, 1:].to(device), mask.to(device),
                                {"sampler_logprobs": torch.zeros_like(engine).to(device),
                                 "sampler_temperature": torch.ones(samples, device=device),
                                 "engine_logprobs": engine.to(device)}))
    return batches


class ServedSampler:
    """The scorer's sampler (`policy.rollouts(sampler=...)`, `policy.evaluate(sampler=...)`): the rows of one served
    file, made into the kiln sampler's batches and read with the student, whose teacher-forced log-probability of each
    written token becomes the record (`sampler_logprobs`) and `student_logprobs`. Refuses a file of another step,
    part, version, run or prompts. `stats` holds, over the tokens whose engine log-probability is known, their count,
    the sum of log p_engine − log p_kiln and of its absolute value, and its largest absolute value."""

    def __init__(self, path: Path, *, expect: dict, wait_minutes: float):
        self.path, self.expect, self.wait_minutes = Path(path), expect, wait_minutes
        self.stats = {"engine_tokens": 0, "engine_gap": 0.0, "engine_abs": 0.0, "engine_largest": 0.0,
                      "engine_other_end": 0, "engine_seconds": 0.0}
        self._read = None

    def _load(self):
        if self._read is None:
            kpol._wait_for(self.path, self.wait_minutes, "served replies")
            picks, replies, record = read_replies(self.path)
            differ = {k: (record.get(k), v) for k, v in self.expect.items() if record.get(k) != v}
            if differ:
                raise ValueError(f"{self.path} is not this part's replies: (found, expected) {differ}")
            self._read = (picks, replies, record)
        return self._read

    def __call__(self, student, prompts: kpol.Prompts, picks, samples: int, max_new_tokens: int, staging, *, seed: int,
                 precision: str, eos_token_id, stop_loops: bool) -> list[ks.Batch]:
        held, replies, record = self._load()
        if record["samples"] != samples or not set(int(p) for p in picks) <= set(held):
            raise ValueError(f"{self.path} holds prompts {held[:4]}... of {record['samples']} rows; asked for "
                             f"{list(picks)[:4]}... of {samples}")
        at = {p: i for i, p in enumerate(held)}
        mine = [r for p in picks for r in replies[at[int(p)] * samples:(at[int(p)] + 1) * samples]]
        device = next(student.parameters()).device
        batches = batches_of(prompts, [int(p) for p in picks], samples, mine, device)
        for g, batch in enumerate(batches):
            read = kpol.read_logprobs(student, precision, batch) * batch.loss_mask
            known = batch.loss_mask.clone()
            for i, reply in enumerate(mine[g * samples:(g + 1) * samples]):
                lost = [j for j, v in enumerate(reply.logprobs) if math.isnan(v)]
                if lost:
                    n = int(batch.loss_mask[i].nonzero()[0])
                    known[i, [n + j for j in lost]] = False
            gap = (batch.fields["engine_logprobs"] - read)[known].double()
            self.stats["engine_tokens"] += int(known.sum())
            self.stats["engine_gap"] += float(gap.sum())
            self.stats["engine_abs"] += float(gap.abs().sum())
            self.stats["engine_largest"] = max(self.stats["engine_largest"], float(gap.abs().max()) if len(gap) else 0.0)
            batch.fields["sampler_logprobs"] = read
            batch.fields["student_logprobs"] = read.clone()  # a field of its own: a step file holds each tensor once
        self.stats["engine_other_end"] += sum(r.stop == "other" for r in mine)
        self.stats["engine_seconds"] = max(self.stats["engine_seconds"], max((r.seconds for r in mine), default=0.0))
        return batches


# --- the engine side ------------------------------------------------------------------------------------------------


ORDERS = ("limit", "step")


def _rows(prompts: kpol.Prompts, picks: Sequence[int], samples: int, limit_of: Callable[[int], int], base: int,
          key: tuple, first: int, order: str = "limit") -> list[Job]:
    """The jobs of one part (or one block of held-out prompts), in the order they are sent: the held-out rows first
    (`first` 0), then by "limit", the longest limits of the whole round first (a round's longest reply bounds it, so
    it should start first), or by "step", the round's first step first (its parts are the first a trainer reads)."""
    if order not in ORDERS:
        raise ValueError(f"the order rows are sent in is one of {ORDERS}")
    jobs = []
    for g, index in enumerate(picks):
        prompt = prompts.ids[index, :int(prompts.length[index])].tolist()
        for i in range(samples):
            row, limit = g * samples + i, limit_of(index)
            rank = (first, -limit, key, row) if order == "limit" else (first, key, -limit, row)
            jobs.append(Job(rank, key + (row,), prompt, limit, request_seed(base, row)))
    return jobs


def serve(args, *, engines: Sequence | None = None, reload: Callable[[int, Path], None] | None = None) -> list[dict]:
    """The engine side of a run (`--serve`): for each round, the student version that writes it on the servers, and
    every row of the round's parts not yet written (as a part file or as replies) sent to them, longest limits first;
    a part's replies land as one file when its last row is back. On each version the first writer reads
    (`policy.read_here`), the held-out prompts' rows first (`held_file`), with seeds that are the same for every
    version. Returns the records it logged.

    `engines` (default: one `ENGINES[--engine]` a URL of --servers) and `reload` (default: the --reload command, run
    with KILN_VERSION, KILN_VERSION_DIR and KILN_SERVED_NAME in its environment; it returns when the servers serve the
    version under that name) are for a caller that brings its own."""
    if not args.rollouts or not (engines or args.servers):
        raise ValueError("the engine side needs --rollouts and --servers (or engines)")
    engines = list(engines) if engines is not None else [
        ENGINES[args.engine](url, model="", timeout=getattr(args, "engine_timeout", 7200.0)) for url in args.servers]
    prompts, held = (kpol.read_prompts(path, args.max_prompt_tokens) for path in (args.prompts, args.held_out))
    under, folder, parts = kpol._written_under(args, prompts), Path(args.rollouts), kpol.step_parts(args)
    ends, staging, held_staging = kpol.end_ids(args.eos), kpol.staging_of(args, prompts), kpol.staging_of(args, held)
    student = mf.read(args.student)["digest"]
    log = Path(args.log)
    log.parent.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    began = time.monotonic()

    def emit(record: dict) -> None:
        record = {**record, "seconds": round(time.monotonic() - began, 3)}
        records.append(record)
        with log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, sort_keys=True) + "\n")

    emit({"event": "start", "engine": getattr(args, "engine", None), "servers": [e.url for e in engines],
          "slots": args.engine_slots, "settings": under, "steps": args.steps, "refresh": args.refresh})
    kpol._wait_for(kpol.run_file(folder), args.wait_minutes, "run record")
    run = json.loads(kpol.run_file(folder).read_text(encoding="utf-8"))
    if run.get("schema") != kpol.RUN or run["student"] != student or run["settings"] != json.loads(json.dumps(under)):
        raise ValueError(f"{folder} is another run's: another student or other settings than this engine side's")

    def version_dir(version: int) -> Path:
        return Path(args.student) if version == 0 else kpol.version_folder(folder, version)

    def put(version: int) -> None:
        """Version `version` on every server, under its name."""
        if version != 0:
            kpol._wait_for(version_dir(version) / distill.GATHERED_FILE, args.wait_minutes, "student version")
        clock = time.monotonic()
        if reload is not None:
            reload(version, version_dir(version))
        elif getattr(args, "reload", None):
            env = {**os.environ, "KILN_VERSION": str(version), "KILN_VERSION_DIR": str(version_dir(version)),
                   "KILN_SERVED_NAME": version_name(version), "KILN_ROLLOUTS": str(folder)}
            subprocess.run(args.reload, shell=True, check=True, env=env)
        name = version_name(version)
        for engine in engines:
            engine.model = name
            if reload is None and getattr(args, "reload", None) and name not in engine.identity():
                raise EngineError(f"{engine.url} serves {engine.identity()} after the reload, not {name}")
        emit({"event": "loaded", "version": version, "reload_seconds": round(time.monotonic() - clock, 3)})

    def header(version: int, **more) -> dict:
        return {"version": version, "settings": json.loads(json.dumps(under)), "student": student,
                "engine": getattr(args, "engine", None) or type(engines[0]).__name__, "served_name": version_name(version),
                **more}

    def write_round(version: int, todo: list[tuple[int, int]], held_too: bool) -> None:
        jobs, pending, got = [], {}, {}
        if held_too:
            count = min(args.eval_prompts, len(held.ids))
            limit = lambda i: kpol._limit_of(i, args.max_new_tokens, held_staging)
            for at in range(0, count, kpol.EVAL_TOGETHER):  # the evaluation's own blocks and seeds
                block = list(range(at, min(at + kpol.EVAL_TOGETHER, count)))
                jobs += _rows(held, block, args.eval_samples, limit, kpol.EVAL_SEED + at, ("held", at), 0)
            pending[("held",)] = len(range(count)) * args.eval_samples
        for step, part in todo:
            picks = kpol._picks(prompts, args, step)[part::parts]
            limit = lambda i: kpol._limit_of(i, args.max_new_tokens, staging)
            jobs += _rows(prompts, picks, args.samples, limit, kpol.part_seed(args, step, part), ("part", step, part), 1,
                          getattr(args, "serve_order", "limit"))
            pending[("part", step, part)] = len(picks) * args.samples
        clock = time.monotonic()

        def done(key: tuple, reply: Reply) -> None:
            whose = ("held",) if key[0] == "held" else key[:3]
            got.setdefault(whose, {})[key] = reply
            if len(got[whose]) < pending[whose]:
                return
            mine = got.pop(whose)
            if whose == ("held",):
                count = min(args.eval_prompts, len(held.ids))
                ordered = [mine[("held", at, (i - at) * args.eval_samples + s)] for at in range(0, count, kpol.EVAL_TOGETHER)
                           for i in range(at, min(at + kpol.EVAL_TOGETHER, count)) for s in range(args.eval_samples)]
                write_replies(held_file(folder, version), list(range(count)), args.eval_samples, ordered,
                              header(version, held=True))
                emit({"event": "held", "version": version, "rows": len(ordered), **_tally(ordered),
                      "write_seconds": round(time.monotonic() - clock, 3)})
                return
            _, step, part = whose
            picks = kpol._picks(prompts, args, step)[part::parts]
            ordered = [mine[("part", step, part, r)] for r in range(len(picks) * args.samples)]
            write_replies(replies_file(folder, step, part), picks, args.samples, ordered,
                          header(version, step=step, part=part, parts=parts))
            emit({"event": "replies", "step": step, "part": part, "version": version, "rows": len(ordered),
                  **_tally(ordered), "write_seconds": round(time.monotonic() - clock, 3)})

        generate(engines, args.engine_slots, jobs, ends, args.stop_loops, done, say=emit)

    loaded, served_held = None, set()
    for start in range(0, args.steps, args.refresh):
        version = kpol.written_by(start, args.refresh, args.lag)
        round_steps = range(start, min(args.steps, start + args.refresh))
        todo = [(s, p) for s in round_steps for p in range(parts)
                if not kpol.step_file(folder, s, p if parts > 1 else None).exists() and not replies_file(folder, s, p).exists()]
        held_too = (version not in served_held and kpol.read_here(args, version) and not held_file(folder, version).exists()
                    and not kpol.step_file(folder, start, 0 if parts > 1 else None).exists())
        if not todo and not held_too:
            continue
        if version != loaded:
            put(version)
            loaded = version
        write_round(version, todo, held_too)
        served_held.add(version)
    for version in kpol.versions(args.steps, args.refresh):  # the versions no round was written from, the end among them
        gone = version and not kpol.version_folder(folder, version).exists() and any(
            kpol.version_folder(folder, later).exists() for later in kpol.versions(args.steps, args.refresh) if later > version)
        if version in served_held or gone or not kpol.read_here(args, version) or held_file(folder, version).exists():
            continue
        put(version)
        write_round(version, [], True)
        served_held.add(version)
    emit({"event": "end", "steps": args.steps})
    return records


def _tally(replies: Sequence[Reply]) -> dict:
    n = max(1, len(replies))
    return {"tokens": sum(len(r.tokens) for r in replies), "ended": sum(r.ended for r in replies) / n,
            "halted": sum(r.halted for r in replies) / n, "other_end": sum(r.stop == "other" for r in replies),
            "longest_seconds": round(max((r.seconds for r in replies), default=0.0), 3)}
