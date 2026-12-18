"""A scripted model: an OpenAI-compatible stand-in that answers each chat completion with the next step of a script.

An environment runs its episode against it exactly as against a real server, so a task's reference answer (its
oracle), a do-nothing reply and a known-wrong one can be played through the environment's own tools and graded by its
own grader (`kilearn_run.evals.verifier`).

A step is an assistant message: {"content": ...} and/or {"tool_calls": [{"name", "arguments"} or OpenAI's
{"function": {"name", "arguments"}}]}, with optional "reasoning_content", "delay_ms", and the recorded fields a
server returns for training ("prompt_token_ids", "completion_token_ids", "completion_logprobs", "routed_experts",
"finish_reason"). Steps are played in order, the last repeated once the script runs out. A step with "match_user" is
routed instead: the first step whose "match_user" is in the latest user message (case ignored), and whose
"has_tool_result" / "tool_result_count" match the tool results after it, answers; a script with routed steps serves
overlapping conversations without a race. A step may also be a function of (request body, index): the step's place
in a script played in order (the last one's, once repeated), the call's number in a routed script. The index also
names tool calls that carry no id (call_<index>_<n>).

A script answers over HTTP (`start`, `policy`) or in the caller's own process (`call`, for a relay route's `reply`):
the same reply, and a `Call` holding only what the step recorded (a step that recorded no tokens leaves them None).

`user_text` reads the user's own words out of a user message (a project whose prompts wrap the user's words in an
envelope strips it here); `render` fills a step from the conversation before it is sent (placeholders a script cannot
know ahead, such as ids a tool returned). `answer` takes the requests a script answers itself rather than with a step
(a program that also asks its model things no script plays, such as scoring a list of options): it sees every request
first, and a reply it returns (a chat completion as JSON) is sent as it is, the script not moving; None plays a step.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from kilearn_run.serve import Call, Policy

__all__ = ["Script", "Step"]

Step = Mapping[str, Any] | Callable[[Mapping[str, Any], int], Mapping[str, Any]]
RECORDED = ("prompt_token_ids", "completion_token_ids", "completion_logprobs", "routed_experts", "finish_reason")


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(str(p.get("text", "")) for p in content if isinstance(p, dict))
    return ""


class Script:
    """The stand-in server (module docstring). Use as a context manager, or `start()` and `close()`; `policy()` is
    where an episode sends its calls. `requests` keeps every request body in arrival order."""

    def __init__(self, steps: Sequence[Step], *, model: str = "script",
                 user_text: Callable[[str], str] = lambda s: s,
                 render: Callable[[Mapping[str, Any], Sequence[Mapping[str, Any]]], Mapping[str, Any]] | None = None,
                 answer: Callable[[Mapping[str, Any]], Mapping[str, Any] | None] | None = None):
        self.steps, self.model, self.user_text, self.render = list(steps), model, user_text, render
        self.answer = answer
        self.routed = any(isinstance(s, Mapping) and "match_user" in s for s in self.steps)
        self.requests: list[dict[str, Any]] = []
        self._turn, self._lock, self._httpd = 0, threading.Lock(), None

    # ------------------------------------------------------------------------------------------------------ steps

    def _latest_user(self, messages: Sequence[Mapping[str, Any]]) -> tuple[str, int]:
        at, text = -1, ""
        for i, m in enumerate(messages):
            if m.get("role") == "user" and isinstance(m.get("content"), (str, list)):
                at, text = i, _text(m.get("content"))
        tools = sum(1 for m in messages[at + 1:] if m.get("role") == "tool") if at >= 0 else 0
        return self.user_text(text), tools

    @property
    def played(self) -> int:
        """How many requests the script has answered (or selected a step for)."""
        with self._lock:
            return self._turn

    def select(self, body: Mapping[str, Any]) -> tuple[int, Step | None]:
        """The step that answers `body`, and its index (module docstring), as `reply` would choose it; the script
        moves on as if it had answered. A check can walk a conversation through a script this way without playing
        it."""
        with self._lock:
            index = self._turn
            self._turn += 1
        if not self.steps:
            return index, None
        if not self.routed:
            index = min(index, len(self.steps) - 1)
            return index, self.steps[index]
        user, tools = self._latest_user(body.get("messages") or [])
        user = user.lower()
        for step in self.steps:
            if not isinstance(step, Mapping) or "match_user" not in step:
                continue
            needle = str(step["match_user"]).lower()
            if (needle and needle not in user) or \
                    ("tool_result_count" in step and int(step["tool_result_count"]) != tools) or \
                    ("has_tool_result" in step and bool(step["has_tool_result"]) != (tools > 0)):
                continue
            return index, step
        unrouted = [s for s in self.steps if not isinstance(s, Mapping) or "match_user" not in s]
        return index, unrouted[0] if unrouted else self.steps[-1]

    def reply(self, body: Mapping[str, Any]) -> dict[str, Any]:
        """The chat completion the script answers `body` with."""
        return self._answer(body)[0]

    def call(self, body: Mapping[str, Any]) -> tuple[dict[str, Any], Call]:
        """The reply to `body` and its `Call`: the tokens, log-probabilities, routed experts and finish reason the step
        recorded (None where it recorded none), the reply's usage, and the script's model."""
        reply, recorded = self._answer(body)
        return reply, Call(prompt_ids=recorded.get("prompt_token_ids"),
                           completion_ids=recorded.get("completion_token_ids"),
                           logprobs=recorded.get("completion_logprobs"), trains=False,
                           model=str(body.get("model") or self.model), served_model=self.model,
                           finish=recorded.get("finish_reason"), routed_experts=recorded.get("routed_experts"),
                           usage=dict(reply.get("usage") or {}))

    def _answer(self, body: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        with self._lock:
            self.requests.append(dict(body))
        own = self.answer(body) if self.answer is not None else None
        if own is not None:
            return dict(own), {}
        index, step = self.select(body)
        raw = step(body, index) if callable(step) else (step or {})
        if raw.get("delay_ms"):
            time.sleep(float(raw["delay_ms"]) / 1000.0)
        if self.render is not None:
            raw = self.render(raw, body.get("messages") or [])
        msg: dict[str, Any] = {"role": "assistant"}
        if raw.get("tool_calls"):
            msg["content"] = raw.get("content")
            msg["tool_calls"] = []
            for k, call in enumerate(raw["tool_calls"]):
                fn = call.get("function", call)
                args = fn.get("arguments", {})
                msg["tool_calls"].append({"id": call.get("id") or f"call_{index}_{k}", "type": "function",
                                          "function": {"name": fn["name"], "arguments": args if isinstance(args, str)
                                                       else json.dumps(args)}})
        else:
            msg["content"] = str(raw.get("content", ""))
        if isinstance(raw.get("reasoning_content"), str):
            msg["reasoning_content"] = raw["reasoning_content"]
        prompt_ids, completion_ids = raw.get("prompt_token_ids"), raw.get("completion_token_ids")
        # Usage without recorded tokens is an estimate, about four characters a token.
        asked, said = len(json.dumps(body.get("messages") or [])), len(json.dumps(msg))
        read = len(prompt_ids) if isinstance(prompt_ids, list) else max(1, asked // 4)
        wrote = len(completion_ids) if isinstance(completion_ids, list) else max(1, said // 4)
        total = read + wrote if isinstance(prompt_ids, list) and isinstance(completion_ids, list) \
            else max(2, (asked + said) // 4)
        choice: dict[str, Any] = {"index": 0, "message": msg,
                                  "finish_reason": raw.get("finish_reason") or
                                  ("tool_calls" if msg.get("tool_calls") else "stop")}
        out: dict[str, Any] = {"id": f"script-{index}", "object": "chat.completion", "model": self.model,
                               "choices": [choice],
                               "usage": {"prompt_tokens": read, "completion_tokens": wrote, "total_tokens": total}}
        if isinstance(prompt_ids, list):
            out["prompt_token_ids"] = prompt_ids
        if isinstance(completion_ids, list):
            choice["token_ids"] = completion_ids
        if isinstance(raw.get("completion_logprobs"), list):
            choice["logprobs"] = {"content": [{"logprob": float(v)} for v in raw["completion_logprobs"]]}
        if raw.get("routed_experts") is not None:
            choice["routed_experts"] = raw["routed_experts"]
        return out, {k: raw[k] for k in RECORDED if raw.get(k) is not None}

    # ----------------------------------------------------------------------------------------------------- server

    def start(self) -> "Script":
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, code: int, payload: Any) -> None:
                data = json.dumps(payload).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path.rstrip("/").endswith("/models"):
                    self._send(200, {"object": "list", "data": [{"id": owner.model, "object": "model"}]})
                else:
                    self._send(404, {"error": "not found"})

            def do_POST(self):
                if not self.path.rstrip("/").endswith("/chat/completions"):
                    self._send(404, {"error": "not found"})
                    return
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                self._send(200, owner.reply(body))

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        # A 10 ms poll, as the relay's: `close` waits for the loop to see it, half a second at the default, which a
        # verifier pays on every control of every task.
        threading.Thread(target=self._httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
        return self

    @property
    def base_url(self) -> str:
        if self._httpd is None:
            raise RuntimeError("the script is not started")
        return f"http://127.0.0.1:{self._httpd.server_address[1]}/v1"

    def policy(self, **kw: Any) -> Policy:
        return Policy(base_url=self.base_url, model=self.model, **kw)

    def close(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None

    def __enter__(self) -> "Script":
        return self.start()

    def __exit__(self, *exc: Any) -> None:
        self.close()
