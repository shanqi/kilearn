"""The interface as data (decision D2).

Everything a caller hands the loop — the params choice, the signals, the batches — round-trips through plain JSON, so
the loop could one day sit behind a training API without changing. Only registered types can be named: a spec can
never make the loop import or call arbitrary code.

Signals are registered with the stream their batches come from (spec F3, "Registering a signal"): kilearn
declares its own, and a caller declares a signal kilearn does not have through `register_signal`, in its own process,
never by writing to the tables. A request still names only what is registered.
"""

from __future__ import annotations

import dataclasses
import json
import math
from typing import Any, Iterable, Sequence

import torch

from kilearn import adapters as ka
from kilearn import compile as kc
from kilearn import params as kp
from kilearn import records as kr
from kilearn import signals as ks

__all__ = ["SIGNALS", "STREAMS", "batch_from_spec", "batch_to_spec", "check_stream", "from_spec", "register_signal",
           "register_stream", "registered", "streams_of", "to_spec"]


TYPES = {t.__name__: t for t in (kp.Full, kp.Subset, ka.LoRA, ka.Override, ka.Bank, ka.Slot, ks.CrossEntropy,
                                 ks.PolicyGradient, ks.ReferenceKL, ks.ForwardKL, ks.MixedKL, ks.ClosedSet, ks.Weighted,
                                 kc.CompileSpec, kr.Policy, kr.Purpose)}
DTYPES = {"int64": torch.int64, "bool": torch.bool, "float32": torch.float32}

# The streams a step's batches come from, each with what makes it. A stream (or collate) decides what a batch's rows
# are, and a signal trains only on the streams it declares, so a run whose signals need different data is refused
# before its first step (check_stream) instead of training one signal on rows that mean something else to it.
STREAMS: dict[str, str] = {
    "rows": "token rows of a dataset (data.TokenStream, data.ShardStream); a teacher's targets ride along "
            "(Batch.teacher) for a signal that reads them",
    "rollouts": "sampled rows with their advantages and the sampler's logprobs (rollout.sample, advantages); a "
                "teacher's targets ride along for a signal that reads them",
}
# Each signal type, by its interface name, and the streams it trains on. `Weighted` is the signal it weights.
SIGNALS: dict[str, tuple[str, ...]] = {"CrossEntropy": ("rows",), "ForwardKL": ("rows", "rollouts"),
                                       "MixedKL": ("rows", "rollouts"), "PolicyGradient": ("rollouts",),
                                       "ReferenceKL": ("rows", "rollouts"), "ClosedSet": ("rows",)}
# What callers registered beyond kilearn's own, and who registered it (register_stream, register_signal). A name is
# registered once: kilearn's own wins, and when kilearn later declares a name itself, the caller's entry is refused.
REGISTERED: dict[str, dict[str, str]] = {"signals": {}, "streams": {}}


def _by(by: str) -> str:
    if not isinstance(by, str) or not by.strip():
        raise ValueError("name who registers this, and after which review, in `by` (e.g. 'example.signals/2026-12-05')")
    return by


def register_stream(name: str, *, made_by: str, by: str) -> None:
    """Declare a stream (or collate) kilearn does not have: `made_by` says what makes its batches, for whoever reads
    a run that used it. Registering the same stream again under the same `by` does nothing; any other entry under a
    declared name is refused, so kilearn's own streams keep their meaning."""
    _by(by)
    if not isinstance(name, str) or not name.strip():
        raise ValueError("a stream is named by a nonempty string")
    if not isinstance(made_by, str) or not made_by.strip():
        raise ValueError(f"stream {name!r}: say what makes its batches in `made_by`")
    if name in STREAMS:
        if REGISTERED["streams"].get(name) == by and STREAMS[name] == made_by:
            return
        raise ValueError(f"stream {name!r} is already declared by {REGISTERED['streams'].get(name, 'kilearn')}")
    STREAMS[name] = made_by
    REGISTERED["streams"][name] = by


def register_signal(signal: type, *, streams: Iterable[str], by: str) -> None:
    """Make a signal type kilearn does not have an interface type, trained on the declared `streams` only.

    `signal` is a dataclass with the signal methods (weight, loss, excluded), named on the interface by its class
    name. Every stream must already be declared (register_stream for one kilearn does not have). Registering the same
    signal with the same streams again under the same `by` does nothing; any other entry under a registered name, by
    kilearn or by anyone, is refused."""
    _by(by)
    if not isinstance(signal, type) or not dataclasses.is_dataclass(signal):
        raise TypeError("register_signal() takes a dataclass type: only a dataclass crosses the interface as data")
    missing = [m for m in ("weight", "loss", "excluded") if not callable(getattr(signal, m, None))]
    if missing:
        raise TypeError(f"{signal.__name__} is not a signal: it has no {missing} (kilearn.signals.Signal)")
    streams = tuple(dict.fromkeys(streams))
    if not streams:
        raise ValueError(f"{signal.__name__}: declare the streams its batches come from")
    unknown = [s for s in streams if s not in STREAMS]
    if unknown:
        raise ValueError(f"{signal.__name__}: streams {unknown} are not declared; register_stream() them first")
    name = signal.__name__
    if name in TYPES:
        if REGISTERED["signals"].get(name) == by and TYPES[name] is signal and SIGNALS[name] == streams:
            return
        raise ValueError(f"{name} is already registered by {REGISTERED['signals'].get(name, 'kilearn')}: a name is "
                         "registered once, and kilearn's own wins over a caller's")
    TYPES[name] = signal
    SIGNALS[name] = streams
    REGISTERED["signals"][name] = by


def streams_of(signal: Any) -> tuple[str, ...]:
    """The streams a signal trains on, as its registered type declares them; a `Weighted` signal's are those of the
    signal it weights. A signal whose type is not registered, or is another class under a registered name, raises."""
    while isinstance(signal, ks.Weighted):
        signal = signal.signal
    name = type(signal).__name__
    if TYPES.get(name) is not type(signal) or name not in SIGNALS:
        raise KeyError(f"{name} is not a registered signal; register_signal() it with the streams it trains on")
    return SIGNALS[name]


def check_stream(signals: Sequence[Any], stream: str) -> None:
    """Refuse a step whose batches come from `stream` unless every signal trains on that stream."""
    if stream not in STREAMS:
        raise ValueError(f"{stream!r} is not a declared stream; known: {sorted(STREAMS)}")
    refused = {type(s).__name__: list(streams_of(s)) for s in signals if stream not in streams_of(s)}
    if refused:
        raise ValueError(f"these signals do not train on {stream!r} batches (each with the streams it does): {refused}")


def registered() -> dict:
    """What callers registered through register_stream() and register_signal(), with who registered each: for a
    run's manifest. kilearn's own entries are not listed."""
    return json.loads(json.dumps(REGISTERED))


def to_spec(obj: Any) -> Any:
    """A registered dataclass, or a tuple/list/scalar of them, as JSON-able data."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        name = type(obj).__name__
        if TYPES.get(name) is not type(obj):
            raise TypeError(f"{name} is not a registered interface type")
        return {"type": name, **{f.name: to_spec(getattr(obj, f.name)) for f in dataclasses.fields(obj)}}
    if isinstance(obj, (tuple, list)):
        return [to_spec(x) for x in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        raise ValueError("a non-finite number cannot cross the interface: JSON has no NaN or Infinity")
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    raise TypeError(f"{type(obj).__name__} cannot cross the interface")


def from_spec(spec: Any) -> Any:
    """The inverse of to_spec. An unregistered type or an unknown field raises."""
    if isinstance(spec, dict):
        spec = dict(spec)
        name = spec.pop("type", None)
        if name not in TYPES:
            raise KeyError(f"{name!r} is not a registered interface type; known: {sorted(TYPES)}")
        return TYPES[name](**{k: from_spec(v) for k, v in spec.items()})
    if isinstance(spec, list):
        return tuple(from_spec(x) for x in spec)
    if isinstance(spec, float) and not math.isfinite(spec):
        raise ValueError("a non-finite number cannot cross the interface: JSON has no NaN or Infinity")
    return spec


def _tensor(t: torch.Tensor) -> dict:
    dtype = str(t.dtype).removeprefix("torch.")
    if dtype not in DTYPES:
        raise TypeError(f"tensor dtype {dtype} cannot cross the interface; allowed: {sorted(DTYPES)}")
    return {"dtype": dtype, "shape": list(t.shape), "data": t.flatten().tolist()}


def _from_tensor(d: dict) -> torch.Tensor:
    return torch.tensor(d["data"], dtype=DTYPES[d["dtype"]]).reshape(d["shape"])


def batch_to_spec(b: ks.Batch) -> dict:
    if b.teacher is not None:  # [B, T, K] targets have no wire form yet; dropping them would train without a teacher
        raise TypeError("a batch with teacher targets cannot cross the interface yet")
    return {"input_ids": _tensor(b.input_ids), "labels": _tensor(b.labels), "loss_mask": _tensor(b.loss_mask),
            "fields": {k: _tensor(v) for k, v in b.fields.items()}}


def batch_from_spec(d: dict) -> ks.Batch:
    """A batch from the wire, refused at the boundary unless it is one the loop would take (a bool loss mask,
    long labels, one [B, T] shape): a float mask is a weight in disguise."""
    batch = ks.Batch(_from_tensor(d["input_ids"]), _from_tensor(d["labels"]), _from_tensor(d["loss_mask"]),
                     {k: _from_tensor(v) for k, v in d["fields"].items()})
    ks.check_batch(batch)
    return batch
