"""What both sides of an RL run read and write to record the run and resume it (`kilearn_run.rl.rounds`): the run's
settings and what each side ran on (init/run.json), the resumes recorded under resumes/, the rounds trained, and the
wait for each side of an earlier run to have ended. The training side's own part of a resume (taking the trainer's state back, setting aside
what the run left) is in `kilearn_run.rl.training`. Nothing here imports torch; comparing a side's settings with the
record's imports only a module the record names, where a callable or class it names differs from today's as text.
"""

from __future__ import annotations

import importlib
import inspect
import json
import time
from pathlib import Path
from typing import Any, Callable, Mapping

from kilearn_run import site
from kilearn_run.rl.folder import Folder, _ended_itself, _held, _Look, _lose, _read_json, _who, _write_json

__all__: list[str] = []


RUN_SCHEMA = "kilearn.rl.run/1"


def _settings(obj: Any) -> Any:
    """`obj.settings()` (plain data: what it was built with) where it has one, else None."""
    settings = getattr(obj, "settings", None)
    return settings() if callable(settings) else None


def _environment() -> dict[str, Any]:
    """The software this process runs (`kilearn_run.site.environment()`: Python, the platform, the pinned packages,
    and kilearn's, kilearn-run's and the project's code by commit and digest). It loads no torch."""
    return site.environment()


def _record_run(folder: Folder, side: str, settings: Mapping[str, Any], ran: Mapping[str, Any]) -> None:
    """init/run.json gains `side`'s settings, and what it ran on (`ran`): its software under "environment", by side,
    and the rest as it is ("backend" for the training side, "server" for the sampling side). The training side writes
    before init/TRAINED and the sampling side only after it, so the two never write it at once. A resume compares the
    settings only: what a side runs on may change across a resume, which records its own (resumes/NNN/)."""
    path = folder.init / "run.json"
    try:
        held = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        held = {"schema": RUN_SCHEMA}
    held[side] = dict(settings)
    ran = dict(ran)
    held.setdefault("environment", {})[side] = ran.pop("environment")
    held.update(ran)
    _write_json(path, held)


def _plain(settings: Mapping[str, Any]) -> dict:
    """Settings as init/run.json holds them once written and read back."""
    return json.loads(json.dumps(dict(settings), sort_keys=True, default=float))


# Where each side's settings name a callable or a class as `groups.described` writes it ("module.qualname"; a
# functools.partial as {"function", "args", "keywords"}), by key path. The sampling side's are its publish step and
# probe (`Rollouts.settings`), its sampler's signal and curriculum (`GroupSampler.settings`: the curriculum's class,
# where it has no settings of its own) and that curriculum's evolver's class (`Curriculum.settings`); the training
# side's are its publish step and its refusals' classes (`train_rounds`).
_NAMED = {
    "sampling": {("publish",), ("probe",), ("sampler", "signal"), ("sampler", "curriculum"),
                 ("sampler", "curriculum", "evolver")},
    "training": {("publish",), ("refused",)},
}
_NOWHERE = object()


def _found(name: str) -> Any:
    """What a "module.qualname" `described` wrote is today: its packages and module imported in turn, then its
    qualname walked, a submodule imported only where its package does not have the name yet. _NOWHERE where it names
    a function's local ("<locals>", "<lambda>"), which no walk reaches, or a module fails to import, or the walk
    finds nothing."""
    if "<" in name:
        return _NOWHERE
    parts = name.split(".")
    try:
        found = importlib.import_module(parts[0])
        for i in range(1, len(parts)):
            if inspect.ismodule(found) and not hasattr(found, parts[i]):
                importlib.import_module(".".join(parts[: i + 1]))
            found = getattr(found, parts[i])
    except Exception:  # noqa: BLE001 - a name that does not import, or raises as it does, names nothing here
        return _NOWHERE
    return found


def _same_object(a: Any, b: Any) -> bool:
    if inspect.ismethod(a) and inspect.ismethod(b):  # a classmethod is bound anew each time it is looked up
        return a.__func__ is b.__func__ and a.__self__ is b.__self__
    return a is b


def _same_named(held: Any, today: Any) -> bool:
    """Whether two callables or classes as `described` wrote them are the same: the same text, or two names that are
    today one object (`_found`), so one moved behind a re-export at its old name still is. A partial's function is
    compared so and its arguments as they are; a list of them (the refusals) one by one."""
    if held == today:
        return True
    if isinstance(held, str) and isinstance(today, str):
        now = _found(today)  # first: today's module is imported already, as the run's callable lives there
        return now is not _NOWHERE and _same_object(_found(held), now)
    if isinstance(held, dict) and isinstance(today, dict) and set(held) == set(today) == {"function", "args",
                                                                                         "keywords"}:
        return (held["args"] == today["args"] and held["keywords"] == today["keywords"]
                and _same_named(held["function"], today["function"]))
    if isinstance(held, list) and isinstance(today, list) and len(held) == len(today):
        return all(_same_named(a, b) for a, b in zip(held, today))
    return False


def _same(held: Any, today: Any, at: tuple[str, ...], named: set[tuple[str, ...]]) -> bool:
    if held == today:
        return True
    if at in named and _same_named(held, today):
        return True
    if (isinstance(held, Mapping) and isinstance(today, Mapping) and set(held) == set(today)
            and any(path[: len(at)] == at for path in named if len(path) > len(at))):
        return all(_same(held[k], today[k], (*at, k), named) for k in held)
    return False


def _differ(held: Mapping[str, Any], settings: Mapping[str, Any], side: str) -> list[str]:
    """The keys of `side`'s settings that differ from those init/run.json holds: by plain equality, but a callable or
    a class the side names (`_NAMED`) is the same where its recorded name is today the same object (`_same_named`).
    A name is imported only where the two differ as text, and only in those places."""
    named = _NAMED[side]
    return sorted(k for k in set(held) | set(settings) if not _same(held.get(k), settings.get(k), (k,), named))


def _resume_dir(folder: Folder, k: int) -> Path:
    return folder.root / "resumes" / f"{k:03d}"


def _resumes(folder: Folder) -> list[int]:
    """The resumes the training side recorded (resumes/NNN/resume.json), in order."""
    root = folder.root / "resumes"
    if not root.is_dir():
        return []
    return sorted(int(p.name) for p in root.iterdir() if p.name.isdigit() and (p / "resume.json").exists())


def _unclaimed(folder: Folder) -> int | None:
    """The latest resume the sampling side has not taken up yet (no resumes/NNN/sampling.json), or None."""
    k = max(_resumes(folder), default=None)
    return k if k is not None and not (_resume_dir(folder, k) / "sampling.json").exists() else None


def _last_trained(folder: Folder) -> int:
    """The last round trained, every round before it trained too: -1 when only round 0's adapter (init) is saved."""
    r = -1
    while (folder.round(r + 1) / "TRAINED").exists():
        r += 1
    return r


def _wait_trained(folder: Folder, r: int) -> Path | None:
    """Round r's adapter, as `Folder.wait`: its SAVED marker (written once the adapter is saved, before the
    trainer's state and the round's record are), its TRAINED (a run whose training side writes no SAVED), or REFUSED;
    None when the run stops first. A stop ends the wait only where round r is not among the rounds the training side
    trained, as it recorded them when it ended (ENDED.training's "trained"). Round r's markers are there once it is
    trained; they may show on this host after the STOP that side wrote at its end (a round's folder and the rounds
    folder are refreshed apart on a shared file system), so the wait goes on for them. TimeoutError after the
    folder's timeout."""
    d, t0 = folder.round(r), time.monotonic()
    while True:
        got = folder.wait(d / "SAVED", d / "TRAINED", d / "REFUSED")
        if got is not None or int((folder.ended("training") or {}).get("trained") or 0) <= r:
            return got
        if time.monotonic() - t0 > folder.timeout:
            raise TimeoutError(f"round {r}: the training side ended with it trained (ENDED.training), and "
                               f"{d / 'TRAINED'} not there after {folder.timeout:.0f} s")
        time.sleep(folder.poll)


def _sampling_started(folder: Folder) -> bool:
    """Whether the run's sampling side started: it holds records, or it recorded its settings (init/run.json), which
    it does as soon as round 0's adapter is there, before it serves and probes it, or a process holds that side (its
    heartbeat, ALIVE.sampling) for the run, not to resume it."""
    if _held(folder, "sampling"):
        return True
    holder = folder.alive("sampling")
    if holder is not None and not holder.get("resuming"):
        return True
    try:
        return "sampling" in _read_json(folder.init / "run.json")
    except FileNotFoundError:
        return False


def _not_ended(folder: Folder, side: str, look: _Look, log: Callable[[str], None]) -> str | None:
    """Why `side` of the earlier run has not ended (what to wait for), or None once it has. It has ended when it wrote
    ENDED.<side> and no process of that run holds the side any more (a process holding it to resume the run does not
    count). It has also ended when its heartbeat went stale while this looked (`Folder.stale`): it is marked ended,
    "lost", and the run STOPs, so the other side ends too."""
    root, holder = folder.root, folder.alive(side)
    if holder is not None and holder.get("resuming"):
        holder = None  # it holds the side to resume the run: the earlier run's ended before it could hold it
    if holder is None:
        if folder.ended(side) is not None:
            return None
        return (f"waiting for the {side} side of the run in {root} to end: it holds no heartbeat (ALIVE.{side}) and has "
                f"not ended (ENDED.{side}). A side from before heartbeats ends at STOP; one killed without a word never "
                "writes it, so mark it once it is gone (Folder.mark_ended)")
    if _ended_itself(folder, side, holder):
        return None  # it ended, and is taking its heartbeat away
    if look.see(holder) == "stale" and _lose(folder, side, holder, by="a resume", log=log):
        folder.stop()
        return None
    return (f"waiting for the {side} side of the run in {root} to end: {_who(holder)} holds it (ALIVE.{side})"
            + ("" if look.beating else ", no beat seen yet")
            + f"; it ends at STOP, or counts as lost once its heartbeat has not changed for "
              f"{folder._lost_after(holder):.0f} s")


def _wait_ended(folder: Folder, log: Callable[[str], None]) -> None:
    """Wait for each side of the earlier run to have ended (`_not_ended`): the training side, and the sampling side
    where it started (`_sampling_started`). A side killed without a word is found lost once its heartbeat has not
    changed for the folder's `stale` seconds; one from before heartbeats is waited for until it is marked ended by hand
    (Folder.mark_ended). A run that is running is refused (RuntimeError): one not stopped, each of whose sides has
    ended or beats, a beat seen of one at least. TimeoutError after the folder's timeout."""
    sides = ["training"] + (["sampling"] if _sampling_started(folder) else [])
    looks = {side: _Look(folder) for side in sides}
    t0, said = time.monotonic(), {}
    while True:
        waiting = {side: why for side in sides if (why := _not_ended(folder, side, looks[side], log)) is not None}
        if not waiting:
            return
        beating = [side for side in waiting if looks[side].beating]
        if beating and len(beating) == len(waiting) and not folder.stopped:
            holder = folder.alive(beating[0]) or {}
            raise RuntimeError(f"the {' and '.join(beating)} side of the run in {folder.root} is running: "
                               f"{_who(holder)} beats (ALIVE.{beating[0]}) and the run is not stopped. Stop it "
                               "(Folder.stop), then resume once it has ended")
        for side, why in waiting.items():
            if said.get(side) != why:
                said[side] = why
                log(why)
        if time.monotonic() - t0 > folder.timeout:
            raise TimeoutError(f"the {' and '.join(waiting)} side of the run in {folder.root} has not ended after "
                               f"{folder.timeout:.0f} s: stop it (Folder.stop), or, if it was killed before it kept a "
                               "heartbeat, mark it ended (Folder.mark_ended), then resume")
        time.sleep(folder.poll)
