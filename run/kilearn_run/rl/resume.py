"""What both sides of an RL run read and write to record the run and resume it (`kilearn_run.rl.rounds`): the run's
settings (init/run.json), the resumes recorded under resumes/, the rounds trained, and the wait for each side of an
earlier run to have ended. The training side's own part of a resume (taking the trainer's state back, setting aside
what the run left) is in `kilearn_run.rl.training`. Nothing here imports torch.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Mapping

from kilearn_run.rl.folder import Folder, _ended_itself, _held, _Look, _lose, _read_json, _who, _write_json

__all__: list[str] = []


RUN_SCHEMA = "kilearn.rl.run/1"


def _settings(obj: Any) -> Any:
    """`obj.settings()` (plain data: what it was built with) where it has one, else None."""
    settings = getattr(obj, "settings", None)
    return settings() if callable(settings) else None


def _record_run(folder: Folder, side: str, settings: Mapping[str, Any]) -> None:
    """init/run.json gains `side`'s settings. The training side writes before init/TRAINED and the sampling side
    only after it, so the two never write it at once."""
    path = folder.init / "run.json"
    try:
        held = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        held = {"schema": RUN_SCHEMA}
    held[side] = dict(settings)
    _write_json(path, held)


def _plain(settings: Mapping[str, Any]) -> dict:
    """Settings as init/run.json holds them once written and read back."""
    return json.loads(json.dumps(dict(settings), sort_keys=True, default=float))


def _differ(held: Mapping[str, Any], settings: Mapping[str, Any]) -> list[str]:
    return sorted(k for k in set(held) | set(settings) if held.get(k) != settings.get(k))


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
    """Round r's TRAINED or REFUSED, as `Folder.wait`: None when the run stops first. A stop ends the wait only where
    round r is not among the rounds the training side trained, as it recorded them when it ended (ENDED.training's
    "trained"). Round r's TRAINED is there when it is; it may show on this host after the STOP that side wrote at its
    end (a round's folder and the rounds folder are refreshed apart on a shared file system), so the wait goes on for
    it. TimeoutError after the folder's timeout."""
    d, t0 = folder.round(r), time.monotonic()
    while True:
        got = folder.wait(d / "TRAINED", d / "REFUSED")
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
