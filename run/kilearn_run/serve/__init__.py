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

__all__ = ["Call", "Policy", "ServeError", "chat", "read_completion"]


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


def chat(policy: Policy, messages: Sequence[Mapping[str, Any]], *, tools: Sequence[Mapping[str, Any]] | None = None,
         role: str = "policy", trains: bool | None = None, model: str | None = None,
         extra: Mapping[str, Any] | None = None) -> tuple[dict[str, Any], Call]:
    """One chat call to `policy`'s server, with token ids and log-probabilities asked for; the reply's first choice's
    message and the `Call` it recorded. `model` calls another name on the same server (a helper adapter): such a
    call records `role` as given and trains only if `trains` says so (default: only the policy's own calls train).
    Policy calls carry the policy's sampling settings; `extra` adds request fields."""
    name = model or policy.model
    own = name == policy.model and role == "policy"
    body: dict[str, Any] = {"model": name, "messages": list(messages), "logprobs": True, "return_token_ids": True}
    if own:
        body.update(policy.sampling)
    if tools:
        body["tools"] = list(tools)
    body.update(extra or {})
    request = urllib.request.Request(policy.base_url.rstrip("/") + "/chat/completions",
                                     data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json",
                                              **({"Authorization": f"Bearer {policy.api_key}"} if policy.api_key
                                                 else {})})
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=policy.timeout) as response:
            reply = json.loads(response.read())
    except urllib.error.HTTPError as exc:
        raise ServeError(f"{name}: HTTP {exc.code} {exc.read()[:300]!r}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise ServeError(f"{name}: {exc}") from exc
    seconds = time.monotonic() - t0
    choices = reply.get("choices") or []
    if not choices:
        raise ServeError(f"{name}: a reply without choices")
    prompt, completion, logprobs, routed = read_completion(reply)
    call = Call(prompt_ids=prompt, completion_ids=completion, logprobs=logprobs, role=role,
                trains=own if trains is None else bool(trains), model=name,
                served_model=str(reply.get("model", "")), version=policy.version if own else "",
                finish=choices[0].get("finish_reason"), sampling=dict(policy.sampling) if own else {},
                routed_experts=routed, usage=dict(reply.get("usage") or {}), seconds=round(seconds, 3))
    return dict(choices[0].get("message") or {}), call
