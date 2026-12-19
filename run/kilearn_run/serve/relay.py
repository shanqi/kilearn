"""A recording relay: an OpenAI-compatible endpoint on the loopback that an agent program calls in place of its model,
which sends each call on to a server and records it exactly.

An environment whose episodes run a program of their own (an agent that makes its model calls itself) cannot call
`serve.chat`; it points the program at a `Relay` instead. For each chat request the relay asks `route(request)` where
the call goes and what it is: the policy's own call (captured, under the policy's sampling, and trained on), another
model's (a helper, a background job: captured or not, never trained on), a call answered without a server (a scripted
model, for tests and fixtures), or one refused. It sends the call on (`serve.complete`: as one reply, or streamed and
put back together), records an `Exchange` with the server's exact tokens, and answers the program as it asked: a JSON
reply, or the same message as server-sent events. A call the server fails is answered 502 and kept as a `Failure`
(its status, what the server said, how many calls came before it), from which an environment can tell a server's
fault from its policy's.

What the program receives may differ from what the model wrote: `deliver(message, route)` can replace a message (a
tool call a safety rule refuses, say), and the exchange records both. Everything specific to one program (which of its
requests are which, the fields it needs rewritten) lives in the route and deliver functions its environment passes.
"""

from __future__ import annotations

import dataclasses
import http.client
import http.server
import json
import logging
import secrets
import threading
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from kilearn_run.serve import Call, Policy, ServeError, _headers, _http_failure, complete, opener

__all__ = ["Exchange", "Failure", "Relay", "Route", "sse"]

_log = logging.getLogger(__name__)
GONE = (BrokenPipeError, ConnectionResetError)  # a client that hung up before its answer was written


@dataclass(frozen=True)
class Route:
    """Where one request goes and what its call is.

    `target` is the server and model it goes to, as one reply or, with `stream`, streamed and put back together;
    `reply(request)`, instead, answers without a server, returning the reply (an OpenAI chat completion) and its
    `Call`. `refuse` answers HTTP 400 with that message, nothing sent. `raw` sends the request as it is (no capture;
    `fields` and `drop` still apply) and hands the server's answer back as it is, without recording it; `answer`
    (request) answers with that JSON object itself, no server and no record (a program's own extension a test or
    fixture serves). `fields` are set on the request before it goes, `drop` removed. `meta` is kept on the exchange
    (anything the environment wants beside the call: the request's options, a schema's name). `after(request, reply)`
    is called with every reply that came back. `failure` is the message a program gets when the server fails."""

    role: str = "policy"
    trains: bool = True
    capture: bool = True
    target: Policy | None = None
    reply: Callable[[dict[str, Any]], tuple[dict[str, Any], Call]] | None = None
    refuse: str | None = None
    raw: bool = False
    record: bool = True
    fields: Mapping[str, Any] = field(default_factory=dict)
    drop: Sequence[str] = ()
    meta: Mapping[str, Any] = field(default_factory=dict)
    after: Callable[[dict[str, Any], dict[str, Any]], None] | None = None
    stream: bool = False
    answer: Callable[[dict[str, Any]], dict[str, Any]] | None = None
    failure: str = "upstream failure"


@dataclass
class Exchange:
    """One recorded call: the request's messages and tools as the program sent them, the message the model wrote,
    what the program received instead (when `deliver` changed it, and why), and the call's tokens."""

    index: int
    started: float
    seconds: float
    messages: list[Any]
    tools: list[Any]
    message: dict[str, Any]
    call: Call
    delivered: dict[str, Any] | None = None
    blocked: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        out = dataclasses.asdict(self)
        out["call"] = self.call.to_json()
        return out


@dataclass
class Failure:
    """A call the server failed (after any retries): whose call it was (`role`; a path for other requests), how it
    failed (`kind`, `status` and `body` as `ServeError` gives them), what was said, and how many exchanges, and how
    many of the policy's own, were recorded before it (a failure before the policy said anything is the server's)."""

    role: str
    kind: str
    status: int | None
    message: str
    body: str
    exchanges_before: int
    policy_before: int

    def to_json(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def sse(model: str, message: Mapping[str, Any], usage: Mapping[str, Any]) -> bytes:
    """A whole assistant message as OpenAI chat.completion.chunk events: one delta with the message, one with the
    finish reason and usage, then [DONE]."""
    cid, created = f"chatcmpl-{uuid.uuid4().hex[:12]}", int(time.time())
    delta: dict[str, Any] = {"role": "assistant"}
    if message.get("content") is not None:
        delta["content"] = message["content"]
    if message.get("reasoning_content"):
        delta["reasoning_content"] = message["reasoning_content"]
    tool_calls = message.get("tool_calls") or []
    if tool_calls:
        delta["tool_calls"] = [{"index": i, "id": tc["id"], "type": "function",
                                "function": {"name": tc["function"]["name"],
                                             "arguments": tc["function"]["arguments"]}}
                               for i, tc in enumerate(tool_calls)]
    finish = "tool_calls" if tool_calls else "stop"
    chunks = [{"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
               "choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
              {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
               "choices": [{"index": 0, "delta": {}, "finish_reason": finish}], "usage": dict(usage)}]
    text = "".join(f"data: {json.dumps(c, ensure_ascii=False)}\n\n" for c in chunks) + "data: [DONE]\n\n"
    return text.encode()


class Relay:
    """The relay (module docstring), listening on 127.0.0.1 at a free port from creation until `close()`.

    `route(request)` decides each chat request's `Route`. `deliver(message, route)` returns what the program receives
    and why it differs (None when it does not). `models` are the ids `/v1/models` lists. `stream_default` is the
    answer's form when a request does not say (`stream`), and the first of `models` the model an answer names when the
    request named none. `raw_paths` are other POST paths sent on as they are to `upstream` (a server's own endpoints a
    program uses). The program must send `Authorization: Bearer <token>` unless `open_`. `retries` applies to every
    forwarded call. `failures` keeps every call a server failed. A client that hangs up before its answer is written
    is no error: it is counted (`gone`), with one debug line, and its exchange stays recorded."""

    def __init__(self, route: Callable[[dict[str, Any]], Route], *, models: Sequence[str] = (),
                 deliver: Callable[[dict[str, Any], Route], tuple[dict[str, Any], str | None]] | None = None,
                 stream_default: bool = False, raw_paths: Sequence[str] = (), upstream: Policy | None = None,
                 retries: int = 3, open_: bool = False):
        self.route, self.deliver, self.models = route, deliver, list(models)
        self.stream_default, self.raw_paths, self.upstream = stream_default, tuple(raw_paths), upstream
        self.retries, self.open = retries, open_
        self.token = secrets.token_hex(24)
        self.exchanges: list[Exchange] = []
        self.failures: list[Failure] = []
        self.errors: list[str] = []
        self.refused = 0
        self.gone = 0
        self.in_flight = 0
        self.last_activity = time.monotonic()
        self.probed = threading.Event()
        self._lock = threading.Lock()
        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self._server.daemon_threads = True
        self.base_url = f"http://127.0.0.1:{self._server.server_port}/v1"
        self._thread = threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.01},
                                        daemon=True)
        self._thread.start()

    # -- state the environment reads

    def quiet_for(self) -> float:
        """Seconds since the last request ended, 0 while one is in flight (an episode is over when its program has
        been quiet long enough)."""
        with self._lock:
            return 0.0 if self.in_flight else time.monotonic() - self.last_activity

    def calls(self) -> list[Call]:
        with self._lock:
            return [e.call for e in self.exchanges]

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)

    def __enter__(self) -> "Relay":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # -- one request

    def _begin(self) -> float:
        with self._lock:
            self.in_flight += 1
            self.last_activity = time.monotonic()
            return self.last_activity

    def _end(self) -> None:
        with self._lock:
            self.in_flight = max(0, self.in_flight - 1)
            self.last_activity = time.monotonic()

    def _error(self, text: str) -> None:
        """Something that went wrong in the relay itself (not the server's failure)."""
        with self._lock:
            self.errors.append(text)

    def _gone(self, path: str, exc: BaseException) -> None:
        """A client went away before its answer was written: counted, one debug line, no traceback."""
        with self._lock:
            self.gone += 1
            n = self.gone
        _log.debug("relay: a client hung up before the answer to %s (%s; %d so far)", path, type(exc).__name__, n)

    def _failed(self, role: str, exc: ServeError) -> None:
        with self._lock:
            self.failures.append(Failure(
                role=role, kind=exc.kind, status=exc.status, message=str(exc)[:400], body=exc.body,
                exchanges_before=len(self.exchanges),
                policy_before=sum(1 for e in self.exchanges if e.call.role == "policy")))

    def _fail(self, route: Route, exc: ServeError) -> tuple[int, str, bytes]:
        self._failed(route.role, exc)
        return 502, "application/json", json.dumps({"error": {"message": route.failure}}).encode()

    def _chat(self, request: dict[str, Any]) -> tuple[int, str, bytes]:
        route = self.route(request)
        if route.refuse is not None:
            with self._lock:
                self.refused += 1
            return 400, "application/json", json.dumps(
                {"error": {"type": "invalid_request_error", "message": route.refuse}}).encode()
        started = self._begin()
        try:
            body = {k: v for k, v in request.items() if k not in set(route.drop)}
            body.update(route.fields)
            try:
                if route.answer is not None:
                    answered = route.answer(body)
                    if route.after is not None:
                        route.after(request, answered)
                    return 200, "application/json", json.dumps(answered).encode()
                if route.raw:
                    if route.target is None:
                        raise ValueError("a raw route needs a target")
                    body.setdefault("model", route.target.model)
                    status, ctype, data = _raw_post(route.target, "/v1/chat/completions", json.dumps(body).encode())
                    if route.after is not None:
                        try:
                            parsed = json.loads(data)
                        except ValueError:
                            parsed = {}
                        route.after(request, parsed if isinstance(parsed, dict) else {})
                    return status, ctype, data
                if route.reply is not None:
                    reply, call = route.reply(body)
                elif route.target is not None:
                    reply, call = complete(route.target, body, role=route.role, trains=route.trains,
                                           capture=route.capture, retries=self.retries, stream=route.stream)
                else:
                    raise ValueError("a route without a target, a reply or an answer")
            except ServeError as exc:
                return self._fail(route, exc)
            if route.after is not None:
                route.after(request, reply)
            choice = (reply.get("choices") or [{}])[0]
            message = dict(choice.get("message") or {"role": "assistant", "content": ""})
            delivered, blocked = (self.deliver(message, route) if self.deliver else (message, None))
            if route.record:
                with self._lock:
                    self.exchanges.append(Exchange(
                        index=len(self.exchanges), started=started, seconds=round(time.monotonic() - started, 3),
                        messages=json.loads(json.dumps(request.get("messages") or [])),
                        tools=json.loads(json.dumps(request.get("tools") or [])), message=message, call=call,
                        delivered=None if delivered == message else delivered, blocked=blocked,
                        meta=dict(route.meta)))
            usage = {k: v for k, v in (reply.get("usage") or {}).items()
                     if k in ("prompt_tokens", "completion_tokens", "total_tokens")}
            model = str(request.get("model") or (self.models[0] if self.models else ""))
            if request.get("stream", self.stream_default):
                return 200, "text/event-stream", sse(model, delivered, usage)
            finish = "tool_calls" if delivered.get("tool_calls") else "stop"
            return 200, "application/json", json.dumps(
                {"id": f"chatcmpl-{uuid.uuid4().hex[:12]}", "object": "chat.completion", "created": int(time.time()),
                 "model": model, "choices": [{"index": 0, "message": delivered, "finish_reason": finish}],
                 "usage": usage}).encode()
        finally:
            self._end()

    def _handler(self):
        relay = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_args: Any) -> None:
                pass

            def handle(self) -> None:
                try:
                    super().handle()
                except GONE as exc:  # hung up while its request was read: nothing to answer
                    self.close_connection = True
                    relay._gone(getattr(self, "path", "?"), exc)

            def _send(self, status: int, ctype: str, data: bytes) -> None:
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", ctype)
                    if ctype == "text/event-stream":
                        self.send_header("Cache-Control", "no-cache")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except GONE as exc:  # the client went away first: nobody to answer, and no relay error
                    self.close_connection = True
                    relay._gone(self.path, exc)

            def _json(self, status: int, payload: Any) -> None:
                self._send(status, "application/json", json.dumps(payload).encode())

            def _allowed(self) -> bool:
                if relay.open or self.headers.get("Authorization") == f"Bearer {relay.token}":
                    return True
                self._json(401, {"error": {"message": "unauthorized"}})
                return False

            def do_GET(self) -> None:
                if not self._allowed():
                    return
                if self.path.rstrip("/") == "/v1/models":
                    relay.probed.set()
                    return self._json(200, {"object": "list",
                                            "data": [{"id": m, "object": "model"} for m in relay.models]})
                if self.path.startswith("/v1/models/"):
                    relay.probed.set()
                    return self._json(200, {"id": self.path.rsplit("/", 1)[-1], "object": "model"})
                self._json(404, {"error": {"message": "not found"}})

            def do_POST(self) -> None:
                if not self._allowed():
                    return
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b"{}"
                if self.path in relay.raw_paths and relay.upstream is not None:
                    relay._begin()
                    try:
                        return self._send(*_raw_post(relay.upstream, self.path, raw))
                    except ServeError as exc:
                        relay._failed(self.path, exc)
                        return self._json(502, {"error": {"message": "upstream failure"}})
                    finally:
                        relay._end()
                if not self.path.endswith("/chat/completions"):
                    return self._json(404, {"error": {"message": f"unsupported path {self.path}"}})
                try:
                    request = json.loads(raw.decode("utf-8"))
                except ValueError:
                    return self._json(400, {"error": {"message": "malformed json"}})
                if not isinstance(request, dict):
                    return self._json(400, {"error": {"message": "a chat request is a JSON object"}})
                try:
                    self._send(*relay._chat(request))
                except Exception as exc:  # noqa: BLE001 - the program gets an answer; the error is kept
                    relay._error(f"relay: {type(exc).__name__}: {exc}")
                    self._json(500, {"error": {"message": "relay failure"}})

        return Handler


def _raw_post(target: Policy, path: str, data: bytes) -> tuple[int, str, bytes]:
    """POST `data` to `path` on `target`'s server as it is (once: a raw request may not be safe to repeat); the
    server's status, type and body back as they are. An error status fails the call (`ServeError`), as for any other
    call: the program is answered 502 and the failure kept."""
    root = target.base_url.rstrip("/")
    root = root[:-3] if root.endswith("/v1") else root
    try:
        with opener().open(urllib.request.Request(root + path, data=data, method="POST", headers=_headers(target)),
                           timeout=target.timeout) as resp:
            return resp.status, resp.headers.get("Content-Type", "application/json"), resp.read()
    except urllib.error.HTTPError as exc:
        raise _http_failure(exc, path) from exc
    except (urllib.error.URLError, http.client.HTTPException, OSError) as exc:
        raise ServeError(f"{path}: {type(exc).__name__}: {exc}") from exc
