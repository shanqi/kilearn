"""Training rows, and how an episode's recorded calls (`kilearn_run.serve.Call`) become them.

A row is a token sequence the model was conditioned on and sampled from, exactly as the server saw it: its ids, which
of them the model sampled (those carry loss), the server's log-probability of each sampled token, and, for a
mixture-of-experts sampler, the experts it chose at every position it ran forward. `episode_rows` builds an episode's
rows from its calls with no re-tokenization:

- Only calls that train make rows. Any other call (another model's, one whose record fails a check below) is left out
  and counted, and the next call starts a row of its own.
- A call extends the row before it when its prompt starts with that row's ids (the model saw its own tokens
  unchanged, then whatever came back), the result fits in `max_len`, and, with routing, the two routings agree on the
  row so far. Otherwise it starts a row: its prompt, then its output. Every sampled span keeps exactly the prefix the
  server conditioned on.
- A call is left out when its record is not exact: ids or log-probabilities missing, one log-probability per output
  token not given, a negative id, a log-probability that is not finite, a completion mask of the wrong length or
  values, the server's usage counts not matching the ids, routing (when required) missing, not one row per forwarded
  position or never written; or when it was not sampled from the policy asked for (`model`, `version`) or under the
  sampling asked for (`sampling`).
- A new row longer than `max_len` is cut there (its routing too) and ends its chain; a row with no sampled token is
  dropped. The completion mask's zeros stay in the row as context.

The counts say what happened to every call; `active` (sampled tokens placed) must equal `expected`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from kilearn_run.serve import Call, routed

__all__ = ["COUNTS", "RoundRows", "Row", "episode_rows"]


@dataclass
class Row:
    """One training row: ids, which of them the model sampled, and per sampled token the server's log-probability."""

    ids: list[int]
    sampled: list[bool]
    sampler_logprobs: list[float]  # one per sampled token, in order
    group: str  # the task
    reward: float
    episode: int
    advantage: float = 0.0
    # The experts a mixture-of-experts sampler chose (kilearn.routing): an integer [len(ids) - 1, layers, k], one entry
    # per position it ran forward (all but the last), or None. A step replays it, all of its rows or none of them.
    routing: Any = None
    calls: list[int] = field(default_factory=list)  # the episode's call indices the row holds
    truncated: bool = False
    finishes: list[str] = field(default_factory=list)

    @property
    def active(self) -> int:
        return sum(self.sampled)


@dataclass
class RoundRows:
    rows: list[Row]
    counts: dict = field(default_factory=dict)


COUNTS = ("calls", "policy", "not_policy", "merged", "missing", "mismatch", "nonfinite", "usage_mismatch",
          "version_mismatch", "sampling_mismatch", "length_finish", "routing_valid", "routing_missing",
          "routing_mismatch", "routing_split", "truncated", "truncated_active", "captured", "expected", "active",
          "count_mismatch")


def _int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _same(actual: Any, expected: Any) -> bool:
    if isinstance(actual, bool) or isinstance(expected, bool):
        return actual is expected
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        return math.isfinite(float(actual)) and abs(float(actual) - float(expected)) <= 1e-6
    return actual == expected


def _check(call: Call, counts: dict, *, model: str | None, version: str | None,
           sampling: Mapping[str, Any] | None, routing: bool) -> tuple[list[int], list[int], list[float], list[int],
                                                                       np.ndarray | None] | None:
    """The call's prompt, completion, log-probabilities, mask and routing when its record is exact and on policy;
    None (counted) otherwise."""
    if (model and call.model and call.model != model) or \
            (call.served_model and ((model and call.served_model != model) or
                                    (call.model and call.served_model != call.model))) or \
            (version and call.version and call.version != version):
        counts["version_mismatch"] += 1
        counts["mismatch"] += 1
        return None
    if sampling is not None and any(k in call.sampling and not _same(call.sampling[k], v) for k, v in sampling.items()):
        counts["sampling_mismatch"] += 1
        counts["mismatch"] += 1
        return None
    if call.finish == "length":
        counts["length_finish"] += 1
    prompt, completion, lps = call.prompt_ids, call.completion_ids, call.logprobs
    if not prompt or not completion or not lps:
        counts["missing"] += 1
        return None
    if len(completion) != len(lps) or any(not _int(t) or t < 0 for t in (*prompt, *completion)):
        counts["mismatch"] += 1
        return None
    try:
        lps = [float(v) for v in lps]
    except (TypeError, ValueError):
        counts["mismatch"] += 1
        return None
    if not all(math.isfinite(v) for v in lps):
        counts["nonfinite"] += 1
        counts["mismatch"] += 1
        return None
    mask = call.completion_mask
    if mask is None:
        mask = [1] * len(completion)
    elif len(mask) != len(completion) or any(not (isinstance(m, bool) or (_int(m) and m in (0, 1))) for m in mask):
        counts["mismatch"] += 1
        return None
    mask = [1 if m else 0 for m in mask]
    u = call.usage or {}
    if any(_int(u.get(k)) and u[k] != n for k, n in (("prompt_tokens", len(prompt)),
                                                     ("completion_tokens", len(completion)),
                                                     ("total_tokens", len(prompt) + len(completion)))):
        counts["usage_mismatch"] += 1
        counts["mismatch"] += 1
        return None
    table = None
    if routing:
        if call.routed_experts is None:
            counts["routing_missing"] += 1
            counts["missing"] += 1
            return None
        try:
            table = routed.decode(call.routed_experts)
        except (TypeError, ValueError):
            table = None
        if table is None or table.shape[0] != len(prompt) + len(completion) - 1 or not routed.distinct(table):
            counts["routing_mismatch"] += 1
            counts["mismatch"] += 1
            return None
        counts["routing_valid"] += 1
    return list(prompt), list(completion), lps, mask, table


def _routing_agrees(a: np.ndarray | None, b: np.ndarray | None, n: int) -> bool:
    if a is None or b is None or a.shape[1:] != b.shape[1:] or a.shape[0] < n or b.shape[0] < n:
        return False
    return bool(np.array_equal(a[:n], b[:n]))


def episode_rows(calls: Sequence[Call], *, group: str, reward: float, episode: int, max_len: int = 24576,
                 routing: bool = False, model: str | None = None, version: str | None = None,
                 sampling: Mapping[str, Any] | None = None, counts: dict | None = None) -> list[Row]:
    """An episode's calls as rows (module docstring). `model` and `version` are the policy the calls must have been
    sampled from, `sampling` the settings they must have been sampled under (each checked where the call recorded
    it); `routing` requires every call's routing and keeps it on the rows. `counts`, when given, is added to."""
    tally = dict.fromkeys(COUNTS, 0)
    rows: list[Row] = []
    current: Row | None = None
    for index, call in enumerate(calls):
        tally["calls"] += 1
        if not call.trains:
            tally["not_policy"] += 1
            current = None
            continue
        tally["policy"] += 1
        checked = _check(call, tally, model=model, version=version, sampling=sampling, routing=routing)
        if checked is None:
            current = None
            continue
        prompt, completion, lps, mask, table = checked
        tally["captured"] += len(completion)
        active = sum(mask)
        sampled_part = [m == 1 for m in mask]
        lps_part = [lp for lp, m in zip(lps, mask) if m]
        total = len(prompt) + len(completion)
        extends = current is not None and prompt[: len(current.ids)] == current.ids and total <= max_len
        if extends and (current.routing is not None or table is not None):
            if not _routing_agrees(table, current.routing, len(current.ids) - 1):
                extends = False
                tally["routing_split"] += 1
        if extends:
            gap = len(prompt) - len(current.ids)
            current.ids.extend(prompt[len(current.ids):] + completion)
            current.sampled.extend([False] * gap + sampled_part)
            current.sampler_logprobs.extend(lps_part)
            if table is not None:
                current.routing = table
            current.calls.append(index)
            if isinstance(call.finish, str):
                current.finishes.append(call.finish)
            tally["merged"] += 1
            tally["expected"] += active
            continue
        ids = prompt + completion
        sampled = [False] * len(prompt) + sampled_part
        truncated = len(ids) > max_len
        if truncated:
            dropped = sum(sampled[max_len:])
            ids, sampled = ids[:max_len], sampled[:max_len]
            lps_part = lps_part[: len(lps_part) - dropped]
            table = table[: max_len - 1] if table is not None else None
            tally["truncated"] += 1
            tally["truncated_active"] += dropped
            active -= dropped
        tally["expected"] += active
        row = Row(ids=ids, sampled=sampled, sampler_logprobs=lps_part, group=group, reward=reward, episode=episode,
                  routing=table, calls=[index], truncated=truncated,
                  finishes=[call.finish] if isinstance(call.finish, str) else [])
        if row.active > 0 and not row.sampled[0]:
            rows.append(row)
            current = None if truncated else row
        else:
            current = None
    tally["active"] = sum(r.active for r in rows)
    if tally["active"] != tally["expected"]:
        tally["count_mismatch"] += 1
    if counts is not None:
        for k, v in tally.items():
            counts[k] = counts.get(k, 0) + v
    return rows
