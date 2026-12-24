"""Serving: what a model call on an OpenAI-compatible server recorded, and a small client that records it.

A policy is served by a server (vLLM and others that speak the OpenAI chat API); an environment's episode makes calls
to it. For training on those calls, each must be recorded exactly as the server saw and wrote it: the prompt's token
ids, the completion's token ids, the server's log-probability of each completion token, and, for a mixture-of-experts
model replaying its routing, the experts it chose. `Call` is that record; `chat` makes one chat call and returns the
reply with its `Call`. A call may go as a stream (some servers and programs behave differently when streamed): the
events are put back together into the same reply, tokens and all (`read_stream`).

Which calls are the policy's own (and so train) is the caller's to say, by `role` and `trains`: an episode may also
call other models (a frozen helper adapter, a background job) whose tokens must never enter a policy step.

This package imports no torch: rollout hosts and tests use it without a training stack.
"""

from __future__ import annotations

import dataclasses
import http.client
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

__all__ = ["Call", "Policy", "SAMPLING_KEYS", "ServeError", "chat", "complete", "opener", "read_completion",
           "read_stream"]


class ServeError(RuntimeError):
    """A server failed a call. `kind` says how: "http" (the server answered an error: `status`, and the start of what
    it said in `body`), "connection" (no answer: refused, dropped, timed out, unreadable) or "reply" (an answer
    without what was asked for). Whether a failure is the server's or the policy's is the caller's to decide, from
    these."""

    def __init__(self, message: str, *, kind: str = "connection", status: int | None = None, body: str = ""):
        super().__init__(message)
        self.kind, self.status, self.body = kind, status, body


@dataclass(frozen=True)
class Policy:
    """Where an episode's policy calls go: a server's OpenAI-compatible base URL (`.../v1`), the model or adapter name
    it serves the policy under, the sampling settings every policy call uses, and the version of the weights served
    (recorded with each call, so a step can refuse rows sampled from other weights)."""

    base_url: str
    model: str
    version: str = ""
    sampling: Mapping[str, Any] = field(default_factory=dict)
    api_key: str | None = None
    timeout: float = 600.0


@dataclass
class Call:
    """One model call as the server saw and answered it.

    `prompt_ids` and `completion_ids` are the server's own token ids (no re-tokenization); `logprobs` has one entry
    per completion token. `routed_experts` is the server's encoded routing (see `kilearn.routing`), or None. `role`
    names whose call it is ("policy" for the policy's own); `trains` says whether its completion may train, and
    `completion_mask`, when given, which of its completion tokens (1) do. `version` is the policy version the caller
    asked for; `served_model` the name the reply carried."""

    prompt_ids: list[int] | None
    completion_ids: list[int] | None
    logprobs: list[float] | None
    role: str = "policy"
    trains: bool = True
    completion_mask: list[int] | None = None
    model: str = ""
    served_model: str = ""
    version: str = ""
    finish: str | None = None
    sampling: dict[str, Any] = field(default_factory=dict)
    routed_experts: Any = None
    usage: dict[str, int] = field(default_factory=dict)
    seconds: float = 0.0

    def to_json(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> "Call":
        names = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(set(data) - names)
        if unknown:
            raise ValueError(f"a call record has fields this version does not know: {', '.join(unknown)}")
        return cls(**dict(data))


def _ints(value: Any) -> list[int] | None:
    if isinstance(value, list) and all(isinstance(x, int) and not isinstance(x, bool) for x in value):
        return list(value)
    return None


def _token_id(entry: Mapping[str, Any]) -> int | None:
    """A log-probability entry's token id: its `token_id`, or the id in a token written as "token_id:<n>" (what vLLM
    writes when asked for `return_tokens_as_token_ids`)."""
    raw = entry.get("token_id")
    if isinstance(raw, int) and not isinstance(raw, bool):
        return raw
    token = entry.get("token")
    if isinstance(token, str) and token.startswith("token_id:"):
        tail = token.split(":", 1)[1].strip()
        if tail.lstrip("-").isdigit():
            return int(tail)
    return None


def _logprob_entries(content: Any) -> tuple[list[int], list[float], bool]:
    """The ids and log-probabilities of `logprobs.content` entries, and whether every entry gave both."""
    ids: list[int] = []
    values: list[float] = []
    every = True
    for entry in content if isinstance(content, list) else []:
        if not isinstance(entry, dict):
            continue
        value = entry.get("logprob")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            values.append(float(value))
        token = _token_id(entry)
        if token is None:
            every = False
        else:
            ids.append(token)
    return ids, values, every and len(ids) == len(values) > 0


def read_completion(reply: Mapping[str, Any]) -> tuple[list[int] | None, list[int] | None, list[float] | None, Any]:
    """The prompt ids, completion ids, completion log-probabilities and routed experts of a chat reply, as vLLM writes
    them when asked (`return_token_ids`, `logprobs`): prompt ids at the top or on the choice, the completion's ids on
    the choice (or, when it has none, from its log-probability entries when every entry names its token), one
    `logprobs.content` entry per completion token. Missing parts are None."""
    choice = (reply.get("choices") or [{}])[0]
    if not isinstance(choice, dict):
        choice = {}
    prompt = _ints(reply.get("prompt_token_ids"))
    if prompt is None:
        prompt = _ints(choice.get("prompt_token_ids"))
    completion = _ints(choice.get("token_ids"))
    ids, values, every = _logprob_entries((choice.get("logprobs") or {}).get("content"))
    if completion is None and every:
        completion = ids
    routed = choice.get("routed_experts")
    if routed is None:
        routed = reply.get("routed_experts")
    if isinstance(routed, str) and not routed:
        routed = None
    return prompt, completion, values or None, routed


def read_stream(text: str) -> dict[str, Any]:
    """A streamed chat reply (server-sent `chat.completion.chunk` events) put back together as the one reply the
    server would have sent unstreamed: the message (its content, reasoning and tool calls joined across chunks; a tool
    call without an id is named call_<n>), the finish reason, usage, the served model, and the tokens: prompt ids,
    completion ids (the chunks' own, or else their log-probability entries' when every entry names its token),
    log-probabilities and routed experts, where `read_completion` reads them."""
    content: list[str] = []
    reasoning: list[str] = []
    tools: dict[int, dict[str, Any]] = {}
    usage: dict[str, int] = {}
    prompt: list[int] | None = None
    explicit: list[int] = []
    entries: list[dict[str, Any]] = []
    every = True
    routed: Any = None
    finish: str | None = None
    model: str | None = None
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if not data or data == "[DONE]":
            continue
        try:
            chunk = json.loads(data)
        except ValueError:
            continue
        if not isinstance(chunk, dict):
            continue
        if isinstance(chunk.get("model"), str) and chunk["model"]:
            model = chunk["model"]
        if prompt is None:
            prompt = _ints(chunk.get("prompt_token_ids"))
        if isinstance(chunk.get("usage"), dict):
            usage.update({k: v for k, v in chunk["usage"].items()
                          if k in ("prompt_tokens", "completion_tokens", "total_tokens") and isinstance(v, int)})
        for choice in chunk.get("choices") or []:
            if prompt is None:
                prompt = _ints(choice.get("prompt_token_ids"))
            if isinstance(choice.get("finish_reason"), str):
                finish = choice["finish_reason"]
            if isinstance(choice.get("routed_experts"), str) and choice["routed_experts"]:
                routed = choice["routed_experts"]
            ids = _ints(choice.get("token_ids"))
            if ids:
                explicit.extend(ids)
            part = (choice.get("logprobs") or {}).get("content")
            if part:
                _, values, chunk_every = _logprob_entries(part)
                if values:
                    entries.extend(e for e in part if isinstance(e, dict))
                    every = every and chunk_every
            delta = choice.get("delta") or {}
            if isinstance(delta.get("content"), str):
                content.append(delta["content"])
            if isinstance(delta.get("reasoning_content"), str):
                reasoning.append(delta["reasoning_content"])
            for tc in delta.get("tool_calls") or []:
                slot = tools.setdefault(int(tc.get("index", 0)),
                                        {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                if tc.get("id"):
                    slot["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    slot["function"]["name"] += fn["name"]
                if fn.get("arguments"):
                    slot["function"]["arguments"] += fn["arguments"]
    message: dict[str, Any] = {"role": "assistant"}
    if tools:
        calls = [tools[k] for k in sorted(tools)]
        for i, call in enumerate(calls):
            call["id"] = call["id"] or f"call_{i}"
        message["content"] = "".join(content) if content else None
        message["tool_calls"] = calls
    else:
        message["content"] = "".join(content)
    if reasoning:
        message["reasoning_content"] = "".join(reasoning)
    choice_out: dict[str, Any] = {"index": 0, "message": message, "finish_reason": finish}
    if explicit:
        choice_out["token_ids"] = explicit
    if entries:
        # A chunk whose entries did not all name their token makes the ids unusable as a whole; marking one entry
        # unnamed keeps read_completion from taking them.
        choice_out["logprobs"] = {"content": entries if every else [{"logprob": e.get("logprob")} for e in entries]}
    if routed is not None:
        choice_out["routed_experts"] = routed
    out: dict[str, Any] = {"object": "chat.completion", "choices": [choice_out], "usage": usage}
    if model is not None:
        out["model"] = model
    if prompt is not None:
        out["prompt_token_ids"] = prompt
    return out


SAMPLING_KEYS = ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty",
                 "repetition_penalty", "seed", "max_tokens")
RETRIED = (429, 500, 502, 503, 504)
USER_AGENT = "kilearn-run"
_sleep = time.sleep  # tests patch it with `patched(serve, ...)`, which reaches only the modules of this package


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *_args: Any) -> None:
        return None


def opener() -> urllib.request.OpenerDirector:
    """The opener every call to a server uses: no proxy from the environment, and no redirects followed. A redirect
    would carry the request's Authorization header to whatever host it names; it fails the call instead (an HTTP
    error with the redirect's status)."""
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())


def _headers(target: Policy) -> dict[str, str]:
    out = {"Content-Type": "application/json", "User-Agent": USER_AGENT}
    if target.api_key:
        out["Authorization"] = f"Bearer {target.api_key}"
    return out


def _http_failure(exc: urllib.error.HTTPError, what: str) -> ServeError:
    try:
        said = exc.read()
        body = said.decode("utf-8", "replace")[:500] if isinstance(said, bytes) else str(said or "")[:500]
    except Exception:  # noqa: BLE001 - what the server said is kept when it can be read
        body = ""
    return ServeError(f"{what}: HTTP {exc.code} {body[:300]!r}", kind="http", status=int(exc.code), body=body)


def _post(target: Policy, body: Mapping[str, Any], *, retries: int) -> dict[str, Any]:
    """POST a chat request to `target`'s server; a busy or failing server (HTTP 429 or 5xx, a dropped connection, an
    unreadable answer) is tried again up to `retries` more times, each later than the last (at most 12 s apart). A
    streamed answer (server-sent events) is put back together (`read_stream`), whether or not it was asked for."""
    url = target.base_url.rstrip("/")
    url = url if url.endswith("/chat/completions") else url + "/chat/completions"
    data = json.dumps(body).encode()
    for attempt in range(retries + 1):
        last = attempt == retries
        try:
            with opener().open(urllib.request.Request(url, data=data, method="POST", headers=_headers(target)),
                               timeout=target.timeout) as response:
                text = response.read().decode("utf-8", "replace")
                if "text/event-stream" in response.headers.get("Content-Type", "") or \
                        text.lstrip().startswith("data:"):
                    return read_stream(text)
                reply = json.loads(text)
                if not isinstance(reply, dict):
                    raise ValueError("a reply that is not a JSON object")
                return reply
        except urllib.error.HTTPError as exc:
            if last or exc.code not in RETRIED:
                raise _http_failure(exc, str(body.get("model"))) from exc
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError, ValueError) as exc:
            if last:
                raise ServeError(f"{body.get('model')}: {type(exc).__name__}: {exc}") from exc
        _sleep(min(12.0, 1.5 * 2**attempt))
    raise AssertionError("unreachable")


def complete(target: Policy, body: Mapping[str, Any], *, role: str = "policy", trains: bool = True,
             capture: bool = True, retries: int = 0, stream: bool = False) -> tuple[dict[str, Any], Call]:
    """One chat request to `target`'s server, and the `Call` it recorded. The body is sent as given, with
    `target.model` where it names none, except: `stream` says whether the answer comes as events (with usage asked
    for, unless the body asks otherwise) or as one reply; `capture` asks for token ids and log-probabilities; and a
    call that `trains` carries `target.sampling` over anything the body says (a policy step needs the sampler's own
    distribution) and records `target.version`. A training call must capture."""
    if trains and not capture:
        raise ValueError("a call that trains must capture its tokens")
    sent = {**body, "stream": bool(stream)}
    if stream:
        sent.setdefault("stream_options", {"include_usage": True})
    else:
        sent.pop("stream_options", None)
    sent.setdefault("model", target.model)
    if capture:
        sent.update(logprobs=True, return_token_ids=True, return_tokens_as_token_ids=True)
    if trains:
        sent.update(target.sampling)
    t0 = time.monotonic()
    reply = _post(target, sent, retries=retries)
    choices = reply.get("choices") or []
    if not choices:
        raise ServeError(f"{sent['model']}: a reply without choices", kind="reply")
    prompt, completion, logprobs, routed = read_completion(reply)
    call = Call(prompt_ids=prompt, completion_ids=completion, logprobs=logprobs, role=role, trains=trains,
                model=str(sent["model"]), served_model=str(reply.get("model") or ""),
                version=target.version if trains else "", finish=choices[0].get("finish_reason"),
                sampling={k: sent[k] for k in SAMPLING_KEYS if k in sent}, routed_experts=routed,
                usage=dict(reply.get("usage") or {}), seconds=round(time.monotonic() - t0, 3))
    return reply, call


def chat(policy: Policy, messages: Sequence[Mapping[str, Any]], *, tools: Sequence[Mapping[str, Any]] | None = None,
         role: str = "policy", trains: bool | None = None, model: str | None = None,
         extra: Mapping[str, Any] | None = None, retries: int = 0) -> tuple[dict[str, Any], Call]:
    """One chat call to `policy`'s server, its tokens captured; the reply's first message and its `Call`. `model`
    calls another name on the same server (a helper adapter): such a call records `role` as given and trains only if
    `trains` says so (by default only the policy's own calls train, under the policy's sampling). `extra` adds
    request fields."""
    name = model or policy.model
    own = name == policy.model and role == "policy"
    body: dict[str, Any] = {"model": name, "messages": list(messages), **({"tools": list(tools)} if tools else {}),
                            **dict(extra or {})}
    reply, call = complete(policy, body, role=role, trains=own if trains is None else bool(trains), retries=retries)
    return dict(reply["choices"][0].get("message") or {}), call
