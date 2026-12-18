"""Serving: what a model call on an OpenAI-compatible server recorded, and a small client that records it.

A policy is served by a server (vLLM and others that speak the OpenAI chat API); an environment's episode makes calls
to it. For training on those calls, each must be recorded exactly as the server saw and wrote it: the prompt's token
ids, the completion's token ids, the server's log-probability of each completion token, and, for a mixture-of-experts
model replaying its routing, the experts it chose. `Call` is that record; `chat` makes one non-streaming chat call and
returns the reply with its `Call`.

Which calls are the policy's own (and so train) is the caller's to say, by `role` and `trains`: an episode may also
call other models (a frozen helper adapter, a background job) whose tokens must never enter a policy step.

This package imports no torch: rollout hosts and tests use it without a training stack.
"""

from __future__ import annotations

import dataclasses
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

__all__ = ["Call", "Policy", "SAMPLING_KEYS", "ServeError", "chat", "complete", "read_completion"]


class ServeError(RuntimeError):
    """A server failed a call (a transport error, an HTTP error, or a reply without what was asked for)."""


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


def read_completion(reply: Mapping[str, Any]) -> tuple[list[int] | None, list[int] | None, list[float] | None, Any]:
    """The prompt ids, completion ids, completion log-probabilities and routed experts of a non-streaming chat reply,
    as vLLM writes them when asked (`return_token_ids`, `logprobs`): prompt ids at the top or on the choice, the
    completion's ids on the choice, one `logprobs.content` entry per completion token. Missing parts are None."""
    choice = (reply.get("choices") or [{}])[0]
    prompt = _ints(reply.get("prompt_token_ids"))
    if prompt is None:
        prompt = _ints(choice.get("prompt_token_ids"))
    completion = _ints(choice.get("token_ids"))
    logprobs = None
    content = (choice.get("logprobs") or {}).get("content")
    if isinstance(content, list):
        logprobs = [float(item["logprob"]) for item in content]
    routed = choice.get("routed_experts", reply.get("routed_experts"))
    return prompt, completion, logprobs, routed


SAMPLING_KEYS = ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty",
                 "repetition_penalty", "seed", "max_tokens")
RETRIED = (429, 500, 502, 503, 504)
_sleep = time.sleep  # tests replace it


def _post(target: Policy, body: Mapping[str, Any], *, retries: int) -> dict[str, Any]:
    """POST a chat request to `target`'s server; a busy or failing server (HTTP 429 or 5xx, a dropped connection)
    is tried again up to `retries` more times, each later than the last (at most 12 s apart)."""
    url = target.base_url.rstrip("/")
    url = url if url.endswith("/chat/completions") else url + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if target.api_key:
        headers["Authorization"] = f"Bearer {target.api_key}"
    data = json.dumps(body).encode()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for attempt in range(retries + 1):
        last = attempt == retries
        try:
            with opener.open(urllib.request.Request(url, data=data, method="POST", headers=headers),
                             timeout=target.timeout) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as exc:
            if last or exc.code not in RETRIED:
                raise ServeError(f"{body.get('model')}: HTTP {exc.code} {exc.read()[:300]!r}") from exc
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            if last:
                raise ServeError(f"{body.get('model')}: {exc}") from exc
        _sleep(min(12.0, 1.5 * 2**attempt))
    raise AssertionError("unreachable")


def complete(target: Policy, body: Mapping[str, Any], *, role: str = "policy", trains: bool = True,
             capture: bool = True, retries: int = 0) -> tuple[dict[str, Any], Call]:
    """One non-streaming chat request to `target`'s server, and the `Call` it recorded. The body is sent as given,
    with `target.model` where it names none, except: `capture` asks for token ids and log-probabilities, and a call
    that `trains` carries `target.sampling` over anything the body says (a policy step needs the sampler's own
    distribution) and records `target.version`. A training call must capture."""
    if trains and not capture:
        raise ValueError("a call that trains must capture its tokens")
    sent = {**body, "stream": False}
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
        raise ServeError(f"{sent['model']}: a reply without choices")
    prompt, completion, logprobs, routed = read_completion(reply)
    call = Call(prompt_ids=prompt, completion_ids=completion, logprobs=logprobs, role=role, trains=trains,
                model=str(sent["model"]), served_model=str(reply.get("model", "")),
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
