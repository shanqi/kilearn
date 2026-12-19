"""A vLLM server that serves a policy as a LoRA adapter, changed between rounds without a restart.

`Server` lists, loads and unloads adapters (vLLM's runtime LoRA endpoints, with `VLLM_ALLOW_RUNTIME_LORA_UPDATING`),
swaps one for the next, and empties the prefix cache. Each round serves its adapter under a name of its own (`step_name`)
and empties the cache after the swap: a cached prefix computed with the last round's weights, or its recorded routing,
must never answer for the new ones.

`probe_logprobs` is the check made once before a run's first episode, that the log-probabilities the server returns
are the ones a policy step needs: the same prompt sampled at two temperatures, with nothing truncating the
distribution. Log-probabilities of the distribution sampled from (vLLM's `processed_logprobs`) move with the temperature:
a gap between two tokens scales by T_low / T_high; raw ones (`raw_logprobs`) do not move. With the trainer's own
log-probabilities for the same prompt, the probe also checks that no top-p, top-k or min-p cut the server's distribution
(its top tokens would then carry more probability than the trainer gives them).

`check_startup` reads the server's startup log (and `Server.info`'s record) for what it was actually started with: the
engine's own configuration line, not the command line's echo of the arguments given. A run that needs routing needs
the engine to return it; a model's generation_config.json must not have replaced vLLM's default sampling; the
log-probabilities must be the mode asked for; prefix caching, where the caller states it, must be as stated.
"""

from __future__ import annotations

import json
import math
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Mapping

from kilearn_run.serve import opener, routed

__all__ = ["MODES", "NEUTRAL", "ProbeError", "Server", "StartupError", "check_startup", "probe_logprobs", "step_name"]

MODES = ("processed_logprobs", "raw_logprobs")
# Sampling that leaves the model's distribution as it is: on-policy rows need the sampler's own probabilities.
NEUTRAL: dict[str, Any] = {"temperature": 1.0, "top_p": 1.0, "top_k": -1, "min_p": 0.0, "presence_penalty": 0.0,
                           "frequency_penalty": 0.0, "repetition_penalty": 1.0}


class ProbeError(RuntimeError):
    """The server's log-probabilities, or its routing, are not what a policy step needs."""


class StartupError(RuntimeError):
    """The server was not started with the settings a policy's rows need (its startup log, or /server_info, says)."""


def _commit(version: str | None) -> str | None:
    """The git commit in a development build's version string (`0.1.dev26393+gf247de72b`), or None."""
    found = re.search(r"\+g([0-9a-f]{6,40})", version or "")
    return found.group(1) if found else None


def step_name(base: str, index: int) -> str:
    """The name the adapter of round `index` is served under: its own name each round, so nothing cached under the
    last name can answer for it."""
    return f"{base}-s{int(index):04d}"


class Server:
    """An OpenAI-compatible vLLM server at `base_url` (`http://host:port`, with or without `/v1`). Requests go
    straight to it (proxy settings in the environment are not used) and stay there: a redirect is not followed
    (`kilearn_run.serve.opener`)."""

    def __init__(self, base_url: str, *, api_key: str | None = None, timeout: float = 30.0):
        root = base_url.rstrip("/")
        self.root = root[:-3] if root.endswith("/v1") else root
        self.api_key, self.timeout = api_key, timeout
        self._open = opener().open

    @property
    def base_url(self) -> str:
        return self.root + "/v1"

    def request(self, method: str, path: str, payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """One request; `path` from the server's root (`/v1/models`, `/reset_prefix_cache`). A JSON object back as
        it is, other JSON under "value", text (vLLM's adapter endpoints answer in text) under "message"."""
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        body = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(self.root + path, data=body, method=method, headers=headers)
        with self._open(req, timeout=self.timeout) as resp:
            raw = resp.read().decode("utf-8", "replace").strip()
        if not raw:
            return {}
        try:
            parsed = json.loads(raw)
        except ValueError:
            return {"message": raw}
        return parsed if isinstance(parsed, dict) else {"value": parsed}

    def models(self) -> list[str]:
        data = self.request("GET", "/v1/models").get("data") or []
        return [str(m["id"]) for m in data if isinstance(m, dict) and m.get("id")]

    def wait_ready(self, *, timeout: float = 300.0, poll: float = 2.0) -> list[str]:
        """The served models, once the server lists any; TimeoutError after `timeout` seconds."""
        deadline, last = time.monotonic() + timeout, None
        while time.monotonic() < deadline:
            try:
                found = self.models()
                if found:
                    return found
            except (urllib.error.URLError, OSError, ValueError) as exc:
                last = exc
            time.sleep(poll)
        raise TimeoutError(f"{self.root} listed no model within {timeout:.0f} s: {last}")

    def info(self) -> dict[str, Any]:
        """What the server says it is (`/version`, `/server_info`), with the git commit of a development build's
        version string; empty where it says nothing. For a run's records, never a reason to stop."""
        out: dict[str, Any] = {}
        for path in ("/version", "/server_info"):
            try:
                got = self.request("GET", path)
            except (urllib.error.URLError, OSError, ValueError):
                continue
            if path == "/server_info" and got:
                out["server_info"] = got
            if got.get("version") and "version" not in out:
                out["version"] = str(got["version"])
        commit = _commit(out.get("version"))
        if commit:
            out["git_commit"] = commit
        return out

    def load(self, name: str, path: str | Path) -> None:
        self.request("POST", "/v1/load_lora_adapter", {"lora_name": name, "lora_path": str(Path(path).resolve())})

    def unload(self, name: str, *, missing_ok: bool = True) -> bool:
        """Unload `name`; False when the server did not have it (and `missing_ok`)."""
        try:
            self.request("POST", "/v1/unload_lora_adapter", {"lora_name": name})
            return True
        except urllib.error.HTTPError as exc:
            if missing_ok and exc.code in (400, 404):
                return False
            raise

    def reset_prefix_cache(self, *, attempts: int = 5, delay: float = 0.5) -> None:
        """Empty the prefix cache, or raise. Only an explicit `"success": true` counts; a request still holding cache
        blocks gets a few tries, each later than the last. A server without the endpoint fails at once."""
        last = ""
        for attempt in range(1, max(1, attempts) + 1):
            try:
                got = self.request("POST", "/reset_prefix_cache")
            except urllib.error.HTTPError as exc:
                if exc.code in (400, 404, 405):
                    raise RuntimeError(f"{self.root} has no /reset_prefix_cache (HTTP {exc.code})") from exc
                last = f"HTTP {exc.code}"
            except (urllib.error.URLError, OSError) as exc:
                last = str(exc)
            else:
                if got.get("success") is True:
                    return
                last = f"answered {got!r}"
            if attempt < attempts:
                time.sleep(delay * attempt)
        raise RuntimeError(f"{self.root} did not empty its prefix cache after {attempts} tries: {last}")

    def swap(self, name: str, path: str | Path, *, previous: str | None = None, reset_cache: bool = True) -> list[str]:
        """Serve the adapter at `path` as `name` in place of `previous`. A new name is loaded before the old one goes,
        so the server always has a policy; the same name is unloaded first. The cache is emptied after, and the
        server must then list `name`. Returns the models it lists."""
        if previous is None or previous == name:
            self.unload(name)
            self.load(name, path)
        else:
            self.load(name, path)
            self.unload(previous)
        if reset_cache:
            self.reset_prefix_cache()
        listed = self.models()
        if name not in listed:
            raise RuntimeError(f"{self.root} loaded {name!r} but does not list it: {listed}")
        return listed


def _first_token(reply: Mapping[str, Any]) -> tuple[dict[str, float], list[int], bool, Any]:
    """The first sampled position's log-probabilities by token (the sampled one and its top alternatives), the
    prompt's ids, whether the reply carried token ids, and its routing."""
    choices = reply.get("choices") or []
    if not choices:
        raise ProbeError("the probe's reply has no choices")
    choice = choices[0]
    content = (choice.get("logprobs") or {}).get("content") or []
    if not content:
        raise ProbeError("the probe's reply has no logprobs.content")
    first = content[0]
    found = {str(first["token"]): float(first["logprob"])}
    if not math.isfinite(found[str(first["token"])]):
        raise ProbeError("the probe's sampled token has a log-probability that is not finite")
    for item in first.get("top_logprobs") or []:
        value = float(item["logprob"])
        if math.isfinite(value) and value > -1e6:
            found[str(item["token"])] = value
    prompt = reply.get("prompt_token_ids") or choice.get("prompt_token_ids") or []
    prompt = [int(t) for t in prompt] if isinstance(prompt, list) else []
    routing = choice.get("routed_experts", reply.get("routed_experts"))
    return found, prompt, bool(prompt) and bool(choice.get("token_ids")), routing


def _token_id(token: str) -> int | None:
    raw = token[len("token_id:"):] if token.startswith("token_id:") else token
    return int(raw) if raw.isdigit() else None


def probe_logprobs(server: Server, model: str, *, mode: str = "processed_logprobs",
                   sampling: Mapping[str, Any] = NEUTRAL, temps: tuple[float, float] = (1.0, 2.0),
                   gap_tol: float = 0.08, raw_tol: float = 1e-2, top: int = 20,
                   trainer_logprobs: Callable[..., Mapping[int, float]] | None = None, mass_tol: float = 0.03,
                   routing: bool = False,
                   prompt: str = "Pick one random digit from 0 to 9 and reply with only that digit.",
                   extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Check that `model` on `server` returns `mode` log-probabilities under `sampling` (module docstring); raise
    ProbeError when it does not, else return what was measured.

    `trainer_logprobs(prompt_ids, temperature)` (with `routed_experts=` when `routing`) gives the trainer's
    log-probability of each token id at the first position; given it, the server's top tokens must carry the same
    probability mass within `mass_tol`. Without it, a cut is looked for by asking for top_k=2: the top token's
    log-probability must rise. `routing` requires the server's routing on both calls, written (`routed.distinct`) and
    one row per prompt position. `extra` adds request fields (a chat template's options, say)."""
    if mode not in MODES:
        raise ValueError(f"mode is one of {', '.join(MODES)}, not {mode!r}")
    low, high = temps
    if not 0.0 < low < high:
        raise ValueError(f"temps are 0 < low < high, got {temps}")
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "stream": False, "max_tokens": 1,
            "logprobs": True, "top_logprobs": int(top), "return_token_ids": True, "return_tokens_as_token_ids": True,
            "seed": 0, **dict(sampling), **dict(extra or {})}

    def ask(**changes: Any):
        return _first_token(server.request("POST", "/v1/chat/completions", {**body, **changes}))

    at_low, _, ids_low, routing_low = ask(temperature=float(low))
    at_high, prompt_ids, ids_high, routing_high = ask(temperature=float(high))

    decoded = None
    if routing:
        if routing_low is None or routing_high is None:
            raise ProbeError("the server returned no routed experts (start vLLM with --enable-return-routed-experts)")
        for name, raw in (("low", routing_low), ("high", routing_high)):
            if not routed.distinct(raw):
                raise ProbeError(f"the routing at the {name} temperature has rows that were never written")
        decoded = routed.decode(routing_high)
        if prompt_ids and decoded.shape[0] != len(prompt_ids):
            raise ProbeError(f"the routing has {decoded.shape[0]} rows for {len(prompt_ids)} prompt tokens")

    shared = sorted(set(at_low) & set(at_high), key=lambda t: at_low[t], reverse=True)
    if not shared:
        raise ProbeError(f"no token is among the top ones at both T={low} and T={high}")
    first = shared[0]
    moved = abs(at_high[first] - at_low[first])
    # The pair furthest apart, so that small noise in the logits cannot swing the ratio of their gaps.
    second = shared[-1] if len(shared) >= 2 and abs(at_low[first] - at_low[shared[-1]]) > 1e-2 else None
    gap_low = ratio = None
    if second is not None:
        gap_low = at_low[first] - at_low[second]
        ratio = (at_high[first] - at_high[second]) / gap_low
        expected = low / high if mode == "processed_logprobs" else 1.0
        if abs(ratio - expected) > gap_tol:
            raise ProbeError(f"the gap between two tokens scaled by {ratio:.4f} from T={low} to T={high}; "
                             f"{mode} scales it by {expected:.4f} (+/- {gap_tol})")
    elif mode == "processed_logprobs" and moved <= raw_tol:
        raise ProbeError(f"the top token's log-probability did not move from T={low} to T={high}: these are not "
                         "processed log-probabilities")
    if mode == "raw_logprobs" and moved > raw_tol:
        raise ProbeError(f"the top token's log-probability moved by {moved:.4f} with the temperature: these are "
                         "not raw log-probabilities")

    measured: dict[str, Any] = {"mass_checked": False, "cut_checked": False}
    if mode == "processed_logprobs":
        if trainer_logprobs is not None:
            by_id = {i: v for t, v in at_high.items() if (i := _token_id(t)) is not None}
            if not prompt_ids:
                raise ProbeError("the reply has no prompt token ids to give the trainer")
            if len(by_id) < 2:
                raise ProbeError("the reply has fewer than two top tokens as ids")
            theirs = (trainer_logprobs(prompt_ids, float(high), routed_experts=decoded) if routing
                      else trainer_logprobs(prompt_ids, float(high)))
            served_mass = sum(math.exp(v) for v in by_id.values())
            trainer_mass = sum(math.exp(float(theirs[i])) for i in by_id)
            mass_ratio = served_mass / max(trainer_mass, 1e-12)
            if abs(mass_ratio - 1.0) > mass_tol:
                raise ProbeError(f"the server's top {len(by_id)} tokens carry {served_mass:.5f} of the probability, "
                                 f"the trainer gives them {trainer_mass:.5f}: the sampler cuts its distribution, "
                                 "or serves another model")
            measured.update(mass_checked=True, served_mass=round(served_mass, 6),
                            trainer_mass=round(trainer_mass, 6), mass_ratio=round(mass_ratio, 6),
                            tokens_compared=len(by_id))
        elif len(shared) >= 2:
            if len(at_high) < 3:
                raise ProbeError(f"only {len(at_high)} top tokens at T={high} with nothing cutting: something cuts")
            if sum(math.exp(at_high[t]) for t in shared[:2]) < 0.999:
                cut, _, _, _ = ask(temperature=float(high), top_k=2, top_p=1.0, min_p=0.0)
                if first not in cut:
                    raise ProbeError("the top token is missing under top_k=2")
                if cut[first] <= at_high[first] + 1e-4:
                    raise ProbeError("the top token's log-probability did not rise under top_k=2: the server "
                                     "returns log-probabilities from before sampling, or ignores top_k")
                measured["cut_checked"] = True

    return {"ok": True, "mode": mode, "model": model, "temps": [float(low), float(high)], "token": first,
            "second": second, "gap_low": None if gap_low is None else round(gap_low, 6),
            "gap_ratio": None if ratio is None else round(ratio, 6), "lp_low": round(at_low[first], 6),
            "lp_high": round(at_high[first], 6), "token_ids": ids_low and ids_high,
            "routing": None if decoded is None else list(decoded.shape), "sampling": dict(sampling), **measured}


def _flag(info: Mapping[str, Any] | None, key: str, sections: tuple[str, ...]) -> bool | None:
    """A true/false setting `/server_info` reports (`Server.info`'s record), at its top or in one of `sections`."""
    found = (info or {}).get("server_info")
    if not isinstance(found, Mapping):
        return None
    for place in (found, *(found.get(s) for s in sections)):
        if isinstance(place, Mapping) and isinstance(place.get(key), bool):
            return place[key]
    return None


def _values(log: str, key: str) -> list[str]:
    """Every value the log gives `key`, as `'key': 'value'` (the arguments' echo) or `key=value` (engine config)."""
    found = re.findall(rf"""(?:['"]{key}['"]\s*:\s*['"]([^'"]+)['"]|\b{key}=['"]?([A-Za-z0-9_.-]+)['"]?)""", log)
    return sorted({a or b for a, b in found})


def check_startup(log: str, *, mode: str = "processed_logprobs", routing: bool = False,
                  prefix_caching: bool | None = None, info: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Check what a vLLM server was started with, from its startup log and `info` (`Server.info()`'s record, whose
    /server_info counts where the log is silent); raise StartupError naming every problem, else return what was read.

    - `routing`: the engine returns each token's routing: its configuration line has
      `AuxOutputConfig(enable_return_routed_experts=True ...)` (the arguments' echo alone is not enough), or /server_info
      says so; nowhere says False.
    - `prefix_caching` (None: not checked): the engine configuration's `enable_prefix_caching` is the one given, and
      nothing says the other. vLLM returns routing through the prefix cache's connector, so `routing` needs it True.
    - sampling: `generation_config` is 'vllm' wherever the log gives it, and vLLM did not report that a model's
      generation_config.json overrode its default sampling (that would sample off the policy's distribution).
    - `mode`: the log gives `logprobs_mode` as `mode` and nothing else; for vLLM's default ('raw_logprobs') it may give
      none.
    """
    if mode not in MODES:
        raise ValueError(f"mode is one of {', '.join(MODES)}, not {mode!r}")
    if routing and prefix_caching is False:
        raise ValueError("routing needs prefix caching: vLLM returns routing through its prefix cache's connector")
    problems: list[str] = []
    if routing:
        said = _flag(info, "enable_return_routed_experts", ("aux_output_config", "vllm_config"))
        if said is False or re.search(
                r"\benable_return_routed_experts=False\b|['\"]enable_return_routed_experts['\"]\s*:\s*False\b", log):
            problems.append("enable_return_routed_experts=False: the engine does not return routing")
        elif not (said or re.search(r"AuxOutputConfig\([^)]*\benable_return_routed_experts=True\b", log)):
            problems.append("the engine's configuration does not show AuxOutputConfig(enable_return_routed_experts=True)")
    wanted = True if routing else prefix_caching
    if wanted is not None:
        said = _flag(info, "enable_prefix_caching", ("cache_config", "vllm_config"))
        other = re.search(rf"\benable_prefix_caching={not wanted}\b|['\"]enable_prefix_caching['\"]\s*:\s*{not wanted}\b", log)
        if said is (not wanted) or other:
            problems.append(f"enable_prefix_caching={not wanted}: prefix caching must be {'on' if wanted else 'off'}")
        elif not (said is wanted or re.search(rf"\benable_prefix_caching={wanted}\b", log)):
            problems.append(f"the engine's configuration does not show enable_prefix_caching={wanted}")
    if "Default vLLM sampling parameters have been overridden" in log:
        problems.append("Default vLLM sampling parameters have been overridden (a model's generation_config.json)")
    given = _values(log, "generation_config")
    if given != ["vllm"]:
        problems.append(f"generation_config is not 'vllm' alone (the log gives {given})")
    given = _values(log, "logprobs_mode")
    if (given != [mode]) if mode != "raw_logprobs" else any(v != mode for v in given):
        problems.append(f"logprobs_mode is not {mode!r} alone (the log gives {given})")
    if problems:
        raise StartupError("vLLM was not started as a policy's rows need: " + "; ".join(problems))
    version = (info or {}).get("version")
    if version is None:
        found = re.search(r"Initializing a V1 LLM engine \(v([^)\s]+)\)", log)
        version = found.group(1) if found else None
    return {"routing": routing, "prefix_caching": wanted, "generation_config": "vllm", "logprobs_mode": mode,
            "version": version, "git_commit": _commit(version)}
