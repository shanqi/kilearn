"""T0: serving speed and memory (kilearn_run.evals.serving) against a streaming stand-in server on a free port."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from kilearn_run.evals import serving

pytestmark = pytest.mark.t0


class Streamer:
    """Streams `n` one-token chunks after a first-token delay that grows with the prompt; reports usage (a token per
    four characters) unless told not to. Records each request's body."""

    def __init__(self, *, usage=True, n=5, per_char=2e-6, gap=0.004):
        self.bodies, owner = [], self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                owner.bodies.append(body)
                prompt = body["messages"][0]["content"]
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                time.sleep(len(prompt) * per_char)
                for i in range(n):
                    chunk = {"choices": [{"delta": {"content": f"w{i} "}}]}
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                    self.wfile.flush()
                    time.sleep(gap)
                if usage:
                    u = {"choices": [], "usage": {"prompt_tokens": len(prompt) // 4, "completion_tokens": n}}
                    self.wfile.write(f"data: {json.dumps(u)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"

    def close(self):
        self.httpd.shutdown()


def test_one_streamed_request_is_timed_from_its_usage_or_estimated_without_it():
    s = Streamer()
    try:
        t = serving.stream_timing(s.url, "m", "x" * 400, max_tokens=5, extra={"reasoning_effort": "low"})
    finally:
        s.close()
    assert (t["prompt_tokens"], t["completion_tokens"], t["usage_reported"]) == (100, 5, True)
    assert t["decode_tps"] == pytest.approx(4 / t["decode_s"]) and t["prefill_tps"] == pytest.approx(100 / t["ttft_s"])
    assert s.bodies[0]["reasoning_effort"] == "low" and s.bodies[0]["stream"] and s.bodies[0]["temperature"] == 0.0
    quiet = Streamer(usage=False, n=3)
    try:
        t = serving.stream_timing(quiet.url, "m", "y" * 80)
    finally:
        quiet.close()
    assert (t["prompt_tokens"], t["completion_tokens"], t["usage_reported"]) == (20, 3, False)


def test_speed_by_depth_salts_each_repeat_and_reads_deeper_prompts_slower_to_the_first_token():
    s = Streamer(per_char=4e-6)
    try:
        out = serving.speed_by_depth(s.url, "m", depths=(256, 4096), repeats=2, decode_tokens=5)
    finally:
        s.close()
    assert [r["depth"] for r in out["depths"]] == [256, 4096] and out["deepest"]["depth"] == 4096
    assert out["chars_per_token"] == 4.0
    prompts = [b["messages"][0]["content"] for b in s.bodies[1:]]
    assert len(prompts) == 4 and len({p[:40] for p in prompts}) == 4  # every repeat its own prefix
    assert len(prompts[2]) > 10 * len(prompts[0]) and out["depths"][1]["ttft_s"] > out["depths"][0]["ttft_s"]


def test_memory_reads_a_process_tree():
    child = subprocess.Popen([sys.executable, "-c", "import time; x = bytearray(64 << 20); time.sleep(30)"])
    try:
        time.sleep(1.0)
        m = serving.tree_memory(os.getpid())
        assert m["source"] in ("footprint", "rss") and m["bytes"] > 64 << 20  # the child's 64 MiB is counted
        s = Streamer()
        try:
            out = serving.memory(os.getpid(), s.url, "m", fill_depth=512, every=0.05)
        finally:
            s.close()
        assert out["peak_bytes"] >= out["after_load_bytes"] > 0 and out["fill_depth"] == 512
    finally:
        child.kill()
        child.wait()
    assert serving.tree_memory(99_999_999) == {"bytes": None, "peak_bytes": None, "source": None}  # no such process


def test_synthetic_text_is_fixed_by_its_seed():
    a, b = serving.synthetic_text(50, seed=7), serving.synthetic_text(50, seed=7)
    assert a == b and len(a.split()) == 50 and a != serving.synthetic_text(50, seed=8)
