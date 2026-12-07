"""Contracts and support records an installed package contributes to kilearn: the `kilearn.contracts` entry point.

A package that defines precision contracts kilearn does not define, and keeps the support records gated under them,
declares one entry point in the group `kilearn.contracts`, for example in its pyproject.toml:

    [project.entry-points."kilearn.contracts"]
    studies = "example_project.contracts:contribution"

It names a `Contribution`, or a function that returns one. kilearn loads every entry point of the group once per
process, the first time it is asked for a contract it does not define, reads a checkpoint's declarations
(`onboard.resolve`, so a gate sees what a package's import declares from its start) or looks for a support record
(`load()`):

- Each contract is registered through `params.register_contract`, with `by` naming the distribution, its version and
  the entry point. So the registry's rules hold for a contribution as for any caller: a name kilearn defines is never
  taken, a name is defined once, and a record written under a contributed contract holds its definition
  (`onboard.contract_entry`), so the record is refused under any other.
- The records directory is searched by `onboard.require` after the directory it is given, or kilearn's own when it is
  given none (`onboard.record_dirs`): a contribution adds records, it never shadows kilearn's.

Loading is all or nothing and never quiet. An entry point that fails to import or to run, that gives something other
than a Contribution (contracts by name, an absolute records path), whose contract the registry refuses, or whose
records directory does not exist stops kilearn with a `ContributionError` naming the distribution and the entry point;
no contract defined during the failed load stays defined (a package's own `register_contract` calls included), and the
next lookup tries again and fails the same way. One thread loads at a time: a lookup from another thread waits for it,
for `WAIT` seconds at most. A thread that waits longer may hold what the load needs (it is importing a module the
load imports, whose import looks a contract up), so it goes on as a lookup made during the load does, without the
contributions, rather than wait for ever. `loaded()` says which packages contributed what; a run started by
`loop.start` keeps it among its facts (`Run.contributions`).
"""

from __future__ import annotations

import importlib.metadata as metadata
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

from kilearn import params as kp

__all__ = ["Contribution", "ContributionError", "load", "loaded"]


GROUP = "kilearn.contracts"


@dataclass(frozen=True)
class Contribution:
    """What one entry point gives kilearn: contracts by name, and the directory of the support records gated under
    them (or under any contract) that `onboard.require` may admit a model with."""

    contracts: Mapping[str, kp.Contract] = field(default_factory=dict)
    records: str | Path | None = None


class ContributionError(RuntimeError):
    """An entry point of the `kilearn.contracts` group could not be loaded or used."""


_LOADED: list[dict] | None = None  # None until load() has run to its end in this process
_RECORDS: list[Path] = []
_LOCK = threading.RLock()  # one load at a time; the loading thread's own lookups re-enter
WAIT = 60.0  # seconds a lookup waits for another thread's load before it goes on without the contributions


def _entry_points() -> list:
    """The group's entry points, in a fixed order: by distribution name, then entry point name."""
    found = metadata.entry_points(group=GROUP)
    return sorted(found, key=lambda ep: ((ep.dist.name if ep.dist is not None else ""), ep.name))


def _source(ep) -> tuple[str, str | None, str | None]:
    dist = ep.dist
    name, version = (dist.name, dist.version) if dist is not None else (None, None)
    where = f"{name} {version}" if dist is not None else ep.value
    return f"{where} ({GROUP} entry point {ep.name})", name, version


def load() -> list[dict]:
    """Load every entry point of the group, once per process, and say what each contributed (`loaded()`)."""
    if not _LOCK.acquire(timeout=WAIT):  # another thread's load, waiting perhaps on a module this thread imports
        return loaded()
    try:
        return _load()
    finally:
        _LOCK.release()


def _load() -> list[dict]:
    global _LOADED
    if _LOADED is not None:
        return loaded()
    _LOADED = []  # while loading: a lookup made by a contribution itself does not start a second load
    found, directories = [], []
    defined = dict(kp.CONTRACTS), dict(kp.REGISTERED_CONTRACTS)  # what a failed load puts back
    try:
        for ep in _entry_points():
            source, distribution, version = _source(ep)
            try:
                given = ep.load()
                contribution = given if isinstance(given, Contribution) else given() if callable(given) else given
            except Exception as error:
                raise ContributionError(f"{source} failed to load: {type(error).__name__}: {error}") from error
            if not isinstance(contribution, Contribution):
                raise ContributionError(f"{source} gives {type(contribution).__name__}, not a kilearn.contributions."
                                        "Contribution")
            if not isinstance(contribution.contracts, Mapping) or not all(isinstance(n, str)
                                                                           for n in contribution.contracts):
                raise ContributionError(f"{source}: its contracts are not a mapping of names to contracts")
            for name, contract in sorted(contribution.contracts.items()):
                try:
                    kp.register_contract(name, contract, by=source)
                except (TypeError, ValueError) as error:
                    raise ContributionError(f"{source}: its contract {name!r} is refused: {error}") from error
            records = None
            if contribution.records is not None:
                if not isinstance(contribution.records, (str, Path)):
                    raise ContributionError(f"{source}: its records directory is not a path: "
                                            f"{contribution.records!r}")
                records = Path(contribution.records)
                if not records.is_absolute():  # a relative one would be read from wherever the process started
                    raise ContributionError(f"{source}: its records directory {records} is not an absolute path")
                if not records.is_dir():
                    raise ContributionError(f"{source}: its records directory {records} is not a directory")
                directories.append(records)
            found.append({"source": source, "distribution": distribution, "version": version, "entry_point": ep.name,
                          "contracts": sorted(contribution.contracts),
                          "records": None if records is None else str(records)})
    except BaseException:
        for table, before in zip((kp.CONTRACTS, kp.REGISTERED_CONTRACTS), defined):  # all or nothing: every
            table.clear()  # contract defined during the load, through the entry point or by the package's import
            table.update(before)
        _LOADED = None  # not done: the next lookup loads again, and fails again the same way
        raise
    _RECORDS[:] = directories
    _LOADED = found
    return loaded()


def loaded() -> list[dict]:
    """What each package contributed, in loading order: its source, distribution, version and entry point, the names
    of its contracts and its records directory. Empty before `load()` has run, or when nothing is installed."""
    return [dict(entry, contracts=list(entry["contracts"])) for entry in (_LOADED or [])]


def records() -> list[Path]:
    """The records directories the installed packages contribute, in loading order (loads them first)."""
    load()
    return list(_RECORDS)
