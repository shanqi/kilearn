"""How fast a served model reads a prompt and writes its reply, by context depth, and how much memory its server
holds: measured on any OpenAI-compatible server, from outside it.

  stream_timing    one streamed chat completion: time to the first token, the reading speed (prompt tokens over that
                   time) and the writing speed (completion tokens after the first over the time after it)
  speed_by_depth   the median of a few such requests at each context depth, the prompt synthetic text of about that
                   many tokens (the server's tokens per character measured first), each repeat salted so no cached
                   prefix is reused
  memory           the server's process tree's memory before and while it reads a long prompt: macOS's footprint
                   tool where there is one (what the system charges the process), else the resident set (ps)

Nothing here imports torch. Numbers are full precision; a report rounds.
"""

from __future__ import annotations

import json
import random
import re
import statistics
import subprocess
import threading
import time
from collections.abc import Mapping, Sequence
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request

from kilearn_run.serve import opener

__all__ = ["DEPTHS", "memory", "speed_by_depth", "stream_timing", "synthetic_text", "tree_memory"]

DEPTHS = (2048, 8192, 32768)
_SYLLABLES = ("ka", "lo", "mi", "ten", "ra", "so", "vu", "ne", "pi", "dor", "shi", "an", "el", "ux", "qua", "bri",
              "mon", "zel")
_SUMMARY = re.compile(r"Summary Footprint:\s*(\d+)\s*B")
_LINE = re.compile(r"(?<!Summary )Footprint:\s*(\d+)\s*B")
_PEAK = re.compile(r"phys_footprint_peak:\s*(\d+)")


def synthetic_text(words: int, *, seed: int = 7) -> str:
    """`words` made-up words from a fixed 2,048-word vocabulary of syllables, a few ending a sentence: text with no
    meaning and no repeats a cache could exploit."""
    r = random.Random(seed)
    vocab = ["".join(r.choice(_SYLLABLES) for _ in range(r.randint(1, 4))) for _ in range(2048)]
    return " ".join(r.choice(vocab) + ("." if r.random() < 0.08 else "") for _ in range(words))


def _chat_url(base_url: str) -> str:
    url = base_url.rstrip("/")
    if url.endswith("/chat/completions"):
        return url
    return f"{url}/chat/completions" if url.endswith("/v1") else f"{url}/v1/chat/completions"


def stream_timing(base_url: str, model: str, prompt: str, *, max_tokens: int = 64,
                  extra: Mapping[str, Any] | None = None, api_key: str | None = None,
                  timeout: float = 300.0) -> dict[str, Any]:
    """One streamed chat completion of `prompt` (greedy, `extra` merged into the request) timed from the client. A
    server that reports no usage is estimated: four characters a prompt token, one token a streamed chunk."""
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": 0.0, "stream": True, "stream_options": {"include_usage": True}, **(extra or {})}
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = Request(_chat_url(base_url), method="POST", data=json.dumps(body).encode(), headers=headers)
    t0 = time.perf_counter()
    first, chunks, prompt_tokens, completion_tokens = None, 0, None, None
    try:
        with opener().open(req, timeout=timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    event = json.loads(data)
                except json.JSONDecodeError:
                    continue
                usage = event.get("usage")
                if isinstance(usage, dict):
                    prompt_tokens = usage.get("prompt_tokens") if isinstance(usage.get("prompt_tokens"), int) \
                        else prompt_tokens
                    completion_tokens = usage.get("completion_tokens") \
                        if isinstance(usage.get("completion_tokens"), int) else completion_tokens
                choices = event.get("choices") or []
                delta = (choices[0].get("delta") or {}) if choices and isinstance(choices[0], dict) else {}
                if delta.get("content") or delta.get("reasoning_content") or delta.get("tool_calls"):
                    first = first if first is not None else time.perf_counter()
                    chunks += 1
    except (HTTPError, URLError, OSError) as err:
        raise RuntimeError(f"streamed request failed: {err}") from err
    end = time.perf_counter()
    first = end if first is None else first
    ttft, decode = max(1e-6, first - t0), max(1e-6, end - first)
    read = prompt_tokens if prompt_tokens is not None else max(1, len(prompt) // 4)
    wrote = completion_tokens if completion_tokens is not None else max(1, chunks)
    after_first = max(1, wrote - 1) if wrote > 1 else wrote
    return {"prompt_tokens": read, "completion_tokens": wrote, "ttft_s": ttft, "decode_s": decode,
            "prefill_tps": read / ttft, "decode_tps": after_first / decode, "usage_reported": prompt_tokens is not None}


def _chars_per_token(base_url: str, model: str, text: str, **kw) -> float:
    sample = text[:4096]
    timing = stream_timing(base_url, model, sample, max_tokens=4, **kw)
    return max(1.5, min(8.0, len(sample) / max(1, int(timing["prompt_tokens"]))))


def speed_by_depth(base_url: str, model: str, *, depths: Sequence[int] = DEPTHS, repeats: int = 3,
                   decode_tokens: int = 64, extra: Mapping[str, Any] | None = None, api_key: str | None = None,
                   timeout: float = 300.0) -> dict[str, Any]:
    """Reading and writing speed at each depth (module docstring): the median of `repeats` requests. Returns each
    depth's row and the deepest's speeds."""
    kw = {"extra": extra, "api_key": api_key, "timeout": timeout}
    deepest = max(depths)
    text = synthetic_text(max(8000, int(deepest * 1.4)), seed=7)
    per_token = _chars_per_token(base_url, model, text, **kw)
    if len(text) < int(deepest * per_token) + 4096:
        text = synthetic_text(int((deepest * per_token + 4096) / 4) + 2048, seed=11)
    rows = []
    for i, depth in enumerate(depths):
        reads, writes, ttfts = [], [], []
        for rep in range(max(1, repeats)):
            prompt = f"[depth {depth} repeat {rep} {i}] " + text[:max(64, int(depth * per_token))] + \
                     "\n\nSummarize the text above in a short paragraph."
            t = stream_timing(base_url, model, prompt, max_tokens=decode_tokens, **kw)
            reads.append(t["prefill_tps"])
            writes.append(t["decode_tps"])
            ttfts.append(t["ttft_s"])
        rows.append({"depth": int(depth), "prefill_tps": statistics.median(reads),
                     "decode_tps": statistics.median(writes), "ttft_s": statistics.median(ttfts)})
    return {"depths": rows, "chars_per_token": per_token, "deepest": rows[-1]}


def _tree(pid: int) -> list[int]:
    """`pid` and every process under it (ps), breadth first."""
    try:
        out = subprocess.run(["/bin/ps", "-axo", "pid=,ppid="], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.TimeoutExpired):
        return [pid]
    children: dict[int, list[int]] = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
            children.setdefault(int(parts[1]), []).append(int(parts[0]))
    order, queue, seen = [pid], [pid], {pid}
    while queue:
        for child in children.get(queue.pop(0), ()):
            if child not in seen:
                seen.add(child)
                order.append(child)
                queue.append(child)
    return order


def tree_memory(pid: int) -> dict[str, Any]:
    """The memory of `pid`'s process tree now: {"bytes", "peak_bytes", "source"}. macOS's footprint tool when it
    answers (its summary, else the sum of its per-process lines; the peak its phys_footprint_peak lines), else the
    resident set from ps; None where neither answers."""
    pids = _tree(pid)
    try:
        cmd = ["/usr/bin/footprint", *[a for p in pids for a in ("-p", str(p))], "-f", "bytes", "--noCategories"]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        if res.returncode == 0:
            summary = _SUMMARY.search(res.stdout)
            lines = [int(m.group(1)) for m in _LINE.finditer(res.stdout)]
            now = int(summary.group(1)) if summary else (sum(lines) if lines else None)
            peaks = [int(m.group(1)) for m in _PEAK.finditer(res.stdout)]
            if now is not None:
                return {"bytes": now, "peak_bytes": sum(peaks) if peaks else None, "source": "footprint"}
    except (OSError, subprocess.TimeoutExpired):
        pass
    try:
        res = subprocess.run(["/bin/ps", "-o", "rss=", "-p", ",".join(map(str, pids))], capture_output=True,
                             text=True, timeout=5)
        kib = [int(v) for v in res.stdout.split() if v.isdigit()]
        if kib:
            return {"bytes": sum(kib) * 1024, "peak_bytes": None, "source": "rss"}
    except (OSError, subprocess.TimeoutExpired):
        pass
    return {"bytes": None, "peak_bytes": None, "source": None}


def memory(pid: int, base_url: str, model: str, *, fill_depth: int = 32768, every: float = 0.5,
           extra: Mapping[str, Any] | None = None, api_key: str | None = None,
           timeout: float = 300.0) -> dict[str, Any]:
    """The server's memory (tree_memory) after loading and at its highest while it reads a `fill_depth`-token prompt,
    sampled every `every` seconds. Returns both and where they came from."""
    kw = {"extra": extra, "api_key": api_key, "timeout": timeout}
    loaded = tree_memory(pid)
    peak = [max(loaded["bytes"] or 0, 0)]
    stop = threading.Event()

    def poll() -> None:
        while not stop.is_set():
            m = tree_memory(pid)
            peak[0] = max(peak[0], m["bytes"] or 0, m["peak_bytes"] or 0)
            stop.wait(every)

    sampler = threading.Thread(target=poll, daemon=True)
    sampler.start()
    try:
        text = synthetic_text(max(8000, int(fill_depth * 1.2)), seed=19)
        per_token = _chars_per_token(base_url, model, text, **kw)
        stream_timing(base_url, model, f"[memory {fill_depth}] " + text[:max(64, int(fill_depth * per_token))] +
                      "\n\nReply OK.", max_tokens=16, **kw)
        last = tree_memory(pid)
        peak[0] = max(peak[0], last["bytes"] or 0, last["peak_bytes"] or 0)
    finally:
        stop.set()
        sampler.join(timeout=2.0)
    return {"after_load_bytes": loaded["bytes"], "peak_bytes": peak[0] or None, "source": loaded["source"],
            "fill_depth": fill_depth}
