"""Checks a stream runs on the set it reads (run/README.md, "Data").

A project may need a stream to refuse a set, or to stop part way through it: a set compiled from people's records,
say, is read only while their consent holds. It registers a `ReadCheck`. A stream runs every registered check whose
`applies(manifest)` holds: `at_start` when the stream is made, which may refuse and returns what the check keeps, and
`before_batch` with that before every batch, which may refuse. Checks run in the order they were registered. A set
no check applies to is read with none, except a set that holds rows compiled from people's records (kilearn's F10
records): its `source` has kind `records`, or names one anywhere inside it, as a set built from other sets names
theirs (a mixture). Such a set is read only under a check that applies to it, and with none it is refused
(`consent.unchecked`, as kilearn's own reader refuses a records set read without the current records). A check is
code a project registers in its own process, so its absence must not read as permission.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from kilearn.data import ConsentRefused

__all__ = ["CHECKS", "RECORDS", "ReadCheck", "before_batch", "from_records", "register", "start"]

RECORDS = "records"  # the `source.kind` of a set compiled from people's records: read only under a check


def from_records(source: Any) -> bool:
    """Whether a set's `source` is people's records, or names records anywhere inside it: a set built from other
    sets keeps their sources in its own, and holds their rows."""
    if isinstance(source, Mapping):
        return source.get("kind") == RECORDS or any(from_records(value) for value in source.values())
    if isinstance(source, (list, tuple)):
        return any(from_records(value) for value in source)
    return False


@dataclass(frozen=True)
class ReadCheck:
    name: str
    applies: Callable[[Mapping], bool]  # (the set's manifest) -> whether this set is read under the check
    at_start: Callable[..., Any]  # (set_dir, manifest, split, *, records, now) -> what before_batch is given
    before_batch: Callable[[Any, datetime | None], None]  # (what at_start returned, now); raises to refuse
    by: str


CHECKS: dict[str, ReadCheck] = {}


def register(check: ReadCheck) -> None:
    """Run `check` on every stream from now on. The same check again changes nothing; another one under a name
    already taken is refused."""
    if not isinstance(check, ReadCheck):
        raise TypeError(f"register takes a ReadCheck, got {type(check).__name__}")
    if not check.name or not check.by:
        raise ValueError("a read check has a name and says who registered it (`by`)")
    held = CHECKS.get(check.name)
    if held is not None and held != check:
        raise ValueError(f"read check {check.name!r} is already registered by {held.by}")
    CHECKS[check.name] = check


def start(set_dir: str | Path, manifest: Mapping, split: str, *, records: Sequence[dict] | None = None,
          now: datetime | None = None) -> list[tuple[ReadCheck, Any]]:
    """Every check that applies to this set, run as the stream is made, with what each keeps for the batches. A set
    compiled from people's records that no check applies to is refused."""
    applying = [check for check in CHECKS.values() if check.applies(manifest)]
    if not applying and from_records(manifest.get("source")):
        raise ConsentRefused("consent.unchecked", "this set was compiled from people's records and no read check "
                                                  "applies to it in this process: it is read only while their "
                                                  "consent holds, so import the project that registers its consent "
                                                  "check (kilearn_run.data.checks.register) before reading it")
    return [(check, check.at_start(set_dir, manifest, split, records=records, now=now)) for check in applying]


def before_batch(started: Sequence[tuple[ReadCheck, Any]], now: datetime | None = None) -> None:
    """Every started check, before a batch is read."""
    for check, kept in started:
        check.before_batch(kept, now)
