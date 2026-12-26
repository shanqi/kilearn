"""A rounds folder's protocol (`kilearn_run.rl.rounds`): its paths and markers, each side's heartbeat, and what each
side writes there.

The two sides of an RL run share nothing but the folder. `Folder` holds its paths and the markers either side writes
(STOP, FAILED, REFUSED, ENDED.<side>) and waits for what the other side writes. `_Live` is one process's hold on its
side, the heartbeat ALIVE.<side>, beaten from a thread of its own; `_Look` is how a process sees another's heartbeat.
`_held` and `_starts_empty` find an earlier run's records of a side. The folder's layout, and how the two sides use
it, is in `kilearn_run.rl.rounds`. Nothing here imports torch.
"""

from __future__ import annotations

import json
import os
import socket
import threading
import time
import traceback
import uuid
from pathlib import Path
from typing import Any, Callable, Mapping

from kilearn_run.files import write_json

__all__ = ["Folder"]


STALE = 120.0  # seconds: the least a heartbeat goes unchanged before its side counts as lost (Folder's `stale`)


class Folder:
    """A rounds folder's paths and markers. `poll` is how often a side looks for what the other writes; `timeout` how
    long it waits for something new before it gives up (TimeoutError). A side that sees STOP or FAILED stops at once,
    the sampling side in the middle of a round too (`Rollouts.run`).
    A side writes STOP as it ends after all its rounds too, so the other, asked for more, stops at once.

    While a side runs, its process holds the side's heartbeat, ALIVE.<side> (`alive`: a token, pid, host and start
    time; the last beat and how many). It is refreshed every `beat` seconds (5 polls by default) from a thread of its
    own, so a side blocked in a long step (a server's load, a probe, a long update) still beats. A side whose
    heartbeat has not changed for `stale` seconds is lost: it was killed without a word (kill -9, a lost machine). The
    seconds are counted by the clock of the process looking, so a clock on another host never counts. The other side
    marks it ended ("lost", ENDED.<side>) and STOPs the run, and a resume counts it ended with no marking by hand.

    `stale` defaults to 120 s or 10 beats, whichever is longer, and must be at least 3 beats. Three things can hold
    a live side's beats up: a paused process, a stalled file system, or a long call that keeps Python's interpreter
    lock. Another host may also see a file's new content only once its cached attributes expire (60 s at most on a
    default NFS mount). A process that holds a side another process holds does not run (one process a side). A side
    whose holder still beats is waited for as before, up to `timeout` for something new. Keep `stale` below `timeout`,
    or a dead side's peer gives up on the timeout first."""

    def __init__(self, root: str | Path, *, poll: float = 1.0, timeout: float = 7200.0, beat: float | None = None,
                 stale: float | None = None):
        self.root, self.poll, self.timeout = Path(root), float(poll), float(timeout)
        self.beat = 5.0 * self.poll if beat is None else float(beat)
        self.stale = max(STALE, 10.0 * self.beat) if stale is None else float(stale)
        if not self.beat > 0 or not self.stale >= 3 * self.beat:
            raise ValueError(f"a heartbeat beats every beat > 0 seconds and goes stale after at least 3 beats: beat "
                             f"{self.beat}, stale {self.stale}")

    def _lost_after(self, holder: Mapping[str, Any] | None = None) -> float:
        """How long `holder`'s heartbeat may go unchanged before its side counts as lost: `stale`, or 3 of the beats
        it says it makes, when those are longer (a side started with a slower beat)."""
        every = (holder or {}).get("every")
        return max(self.stale, 3.0 * float(every)) if isinstance(every, (int, float)) else self.stale

    @property
    def init(self) -> Path:
        return self.root / "init"

    def round(self, r: int) -> Path:
        return self.root / f"{r:03d}"

    @property
    def stopped(self) -> bool:
        """STOP or FAILED is there: the run ends."""
        return (self.root / "STOP").exists() or (self.root / "FAILED").exists()

    @property
    def failed(self) -> str | None:
        """What FAILED says (the side that died, its error and traceback), or None when no side died."""
        try:
            return (self.root / "FAILED").read_text(encoding="utf-8")
        except FileNotFoundError:
            return None

    def stop(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "STOP").touch()

    def fail(self, side: str, error: BaseException) -> None:
        """`side` ("sampling" or "training") died of `error`: FAILED (which side, the error, its traceback), then
        STOP, so the other side stops at once instead of waiting out its timeout. The first FAILED stays."""
        self.root.mkdir(parents=True, exist_ok=True)
        text = (f"{side}: {type(error).__name__}: {error}\n\n"
                + "".join(traceback.format_exception(type(error), error, error.__traceback__)))
        if not (self.root / "FAILED").exists():
            tmp = self.root / f"FAILED.{side}.tmp"
            tmp.write_text(text, encoding="utf-8")
            os.replace(tmp, self.root / "FAILED")
        self.stop()

    def refuse(self, d: Path) -> None:
        (d / "REFUSED").touch()
        self.stop()

    def mark_ended(self, side: str, ended: str = "marked by hand", **record: Any) -> None:
        """`side` ("training" or "sampling") has ended: ENDED.<side>, how ("rounds", "stopped", "refused", "failed")
        and `record`. Each side writes its own as it ends, whatever ends it, with its process (token, pid, host),
        then takes its heartbeat away. A resume waits for both (`train_rounds(resume=True)`), so it never moves what
        a side still running writes. A side killed without a word (kill -9, a lost machine) writes none; its
        heartbeat goes stale, and whoever finds it so marks it ended, "lost". Mark a side by hand, once it is gone,
        only where it kept no heartbeat (a run started before heartbeats existed)."""
        if side not in _OWN:
            raise ValueError(f"a rounds folder's sides are {sorted(_OWN)}, not {side!r}")
        _write_json(self.root / f"ENDED.{side}", {"side": side, "ended": ended, "time": _now(), **record})

    def ended(self, side: str) -> dict | None:
        """What ENDED.<side> says (`mark_ended`), or None while that side has not ended."""
        try:
            return json.loads((self.root / f"ENDED.{side}").read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None

    def alive(self, side: str) -> dict | None:
        """What ALIVE.<side> says: the process holding that side (token, pid, host, started), its last beat ("beat"),
        how many it has made ("beats") and how often it beats ("every"); "resuming" while it waits to take up a
        resume. None when no process holds the side; {} for one not readable whole."""
        try:
            return json.loads((self.root / f"ALIVE.{side}").read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (ValueError, UnicodeDecodeError):  # written by a file system without hard links, and not whole yet
            return {}

    def wait(self, *done: Path) -> Path | None:
        """The first of `done` to appear; None when the folder is stopped first. TimeoutError after `timeout`."""
        t0 = time.monotonic()
        while True:
            for p in done:
                if p.exists():
                    return p
            if self.stopped:
                return None
            if time.monotonic() - t0 > self.timeout:
                raise TimeoutError(f"none of {[str(p) for p in done]} after {self.timeout:.0f} s")
            time.sleep(self.poll)

    def wait_soup(self, *, log: Callable[[str], None] = print) -> dict | None:
        """The training side's soup record, soup/soup.json (`train_rounds(soup_every=...)`): the rounds, weights,
        form and digest of soup/adapter (soup/peft for the "served" form), or "skipped" and why. None when there is
        none to wait for: the run's training settings (init/run.json) ask for no soup, the training side ended
        without one (any end but after all its rounds: ENDED.training "stopped", "refused", "failed" or "lost"), or a
        side died (FAILED).
        Unlike `wait`, a STOP does not end it. The sampling side STOPs the run as it ends after all its rounds, and
        the training side soups after that, once its last round is trained: soup.json, then ENDED.training, then its
        own STOP. Another host may see ENDED.training before soup.json (the soup folder and the rounds folder are
        refreshed apart on a shared file system), so the wait goes on for a training side that ended after all its
        rounds. A training side killed without a word while it soups (its heartbeat unchanged for the folder's
        `stale` seconds) is marked lost, as the other side's heartbeat thread marks it while that side runs: None.
        TimeoutError after `timeout`."""
        soup, t0, look = self.root / "soup" / "soup.json", time.monotonic(), _Look(self)
        while True:
            if soup.exists():
                return _read_json(soup)
            ended = self.ended("training")
            if self.failed is not None or (ended is not None and ended.get("ended") != "rounds"):
                return None
            try:
                training = _read_json(self.init / "run.json").get("training")
            except (FileNotFoundError, ValueError):  # not there yet, or not whole yet
                training = None
            if isinstance(training, dict) and training.get("soup_every") is None:
                return None
            if ended is None:
                holder = self.alive("training")
                if holder and look.see(holder) == "stale" and _lose(self, "training", holder, by="sampling", log=log):
                    continue  # ENDED.training "lost" now: the next look ends the wait
            if time.monotonic() - t0 > self.timeout:
                after = ", though the training side ended after all its rounds (ENDED.training)" if ended else ""
                raise TimeoutError(f"no {soup} after {self.timeout:.0f} s{after}")
            time.sleep(self.poll)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, payload, sort_keys=True, default=float)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# ---------------------------------------------------------------------------------------------------------- liveness


def _write_whole(path: Path, payload: Any) -> None:
    """`payload` as JSON at `path`, written whole under a name of this writer's own, then renamed over it."""
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex[:12]}.tmp")
    tmp.write_text(json.dumps(payload, sort_keys=True, default=float) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _create_whole(path: Path, payload: Any) -> bool:
    """`payload` as JSON at `path` where nothing is there yet, written whole beside it and linked into place; False,
    nothing written, where something is. A file system without hard links gets an exclusive create instead, which a
    reader may find not yet whole."""
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex[:12]}.tmp")
    text = json.dumps(payload, sort_keys=True, default=float) + "\n"
    tmp.write_text(text, encoding="utf-8")
    try:
        os.link(tmp, path)
        return True
    except FileExistsError:
        return False
    except OSError:
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            return False
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        return True
    finally:
        tmp.unlink(missing_ok=True)


def _who(holder: Mapping[str, Any]) -> str:
    return f"pid {holder.get('pid')} on {holder.get('host')} (started {holder.get('started')})"


def _drop(folder: Folder, side: str, token: str | None) -> None:
    """ALIVE.<side> taken away, where it is still the heartbeat of the process with `token`."""
    held = folder.alive(side)
    if held is not None and held.get("token") == token:
        (folder.root / f"ALIVE.{side}").unlink(missing_ok=True)


def _ended_itself(folder: Folder, side: str, holder: Mapping[str, Any]) -> bool:
    """Whether `holder`, the process holding `side`, has written its own ENDED.<side>: it is taking its heartbeat
    away."""
    ended = folder.ended(side)
    return (ended is not None and holder.get("token") is not None and ended.get("token") == holder.get("token")
            and ended.get("ended") != "lost")


class _Look:
    """One side's heartbeat as this process sees it: when its beats last changed, by this process's clock
    (time.monotonic), so a clock on another host never counts."""

    def __init__(self, folder: Folder):
        self.folder = folder
        self.key: tuple | None = None
        self.since = 0.0
        self.beating = False  # its beats changed while this process looked

    def see(self, holder: Mapping[str, Any]) -> str:
        """"new" (a holder not seen before), "beating" (it beat since the last look), "same", or "stale" (no beat for
        the folder's bound, `Folder._lost_after`)."""
        key, now = (holder.get("token"), holder.get("beats")), time.monotonic()
        if key != self.key:
            new = self.key is None or self.key[0] != key[0]
            self.key, self.since, self.beating = key, now, not new
            return "new" if new else "beating"
        return "stale" if now - self.since > self.folder._lost_after(holder) else "same"


def _lose(folder: Folder, side: str, holder: Mapping[str, Any], *, by: str, log: Callable[[str], None]) -> bool:
    """`side`'s holder (`holder`, as ALIVE.<side> said) is lost: ENDED.<side> says so, where no ENDED.<side> is there
    yet, and its heartbeat goes. False, nothing done, where ALIVE.<side> no longer holds it (another look found it
    first, or another process holds the side)."""
    held = folder.alive(side)
    if held is None or held.get("token") != holder.get("token"):
        return False
    after = folder._lost_after(holder)
    _create_whole(folder.root / f"ENDED.{side}", {
        "side": side, "ended": "lost", "time": _now(), "noticed_by": by, "after_s": after,
        "last_beat": holder.get("beat"), **{k: holder.get(k) for k in ("token", "pid", "host", "started", "beats")}})
    _drop(folder, side, holder.get("token"))
    log(f"the {side} side is lost: {_who(holder)} last beat at {holder.get('beat')}, none for {after:.0f} s")
    return True


class _Live:
    """This process's hold on one side of a rounds folder: its heartbeat, ALIVE.<side>. It is claimed before the
    side writes anything (`claim`: refused while another process holds the side and beats), beaten every
    `Folder.beat` seconds from a thread of its own, and taken away once the side has written its ENDED.<side>
    (`close`). From the same thread, once `watch` is called, it looks at the other side's heartbeat: the process the
    other side ran with is gone when its heartbeat went stale (it is marked ended, "lost"), when another look marked
    it lost, or when another process holds that side now. The run then STOPs. A side whose own heartbeat another
    process has taken (it was found lost and is not) stops at its next round (`check`), the sampling side in the
    middle of one, and writes nothing more."""

    def __init__(self, folder: Folder, side: str, log: Callable[[str], None]):
        self.folder, self.side, self.log = folder, side, log
        self.token = uuid.uuid4().hex
        self.path = folder.root / f"ALIVE.{side}"
        self.record: dict[str, Any] | None = None
        self.taken = self.ended = self.running = False
        self._lock = threading.Lock()
        self._halt = threading.Event()
        self._thread: threading.Thread | None = None
        self._peer: str | None = None
        self._following: str | None = None
        self._look = _Look(folder)
        self._failing = False  # said once: a beat could not be written

    def identity(self) -> dict[str, Any]:
        return {"token": self.token, "pid": os.getpid(), "host": socket.gethostname()}

    def claim(self, *, resuming: bool = False) -> None:
        """Hold the side, or refuse (RuntimeError, nothing written) while another process holds it and beats. A
        holder that has ended is waited out; one whose heartbeat goes stale while this looks (`Folder.stale`) is
        marked lost, and the side is this process's."""
        folder = self.folder
        folder.root.mkdir(parents=True, exist_ok=True)
        now = _now()
        self.record = {"side": self.side, **self.identity(), "started": now, "beat": now, "beats": 0,
                       "every": folder.beat, "resuming": resuming}
        look, said = _Look(folder), False
        while not _create_whole(self.path, self.record):
            holder = folder.alive(self.side)
            if holder is None:  # it went between the two looks
                continue
            seen = look.see(holder)
            if seen == "beating":
                self.record = None
                raise RuntimeError(f"the {self.side} side of {folder.root} is held by a process that is running: "
                                   f"{_who(holder)} beats (ALIVE.{self.side}); one process a side")
            if seen == "stale":
                _lose(folder, self.side, holder, by=f"a {self.side} side starting", log=self.log)
                continue
            if _ended_itself(folder, self.side, holder):
                _drop(folder, self.side, holder.get("token"))
                continue
            if not said:
                said = True
                self.log(f"the {self.side} side of {folder.root} is held by {_who(holder)}, last beat at "
                         f"{holder.get('beat')}: waiting up to {folder._lost_after(holder):.0f} s to see whether it "
                         "still beats")
            time.sleep(folder.poll)
        self._thread = threading.Thread(target=self._beating, name=f"rounds-{self.side}-heartbeat", daemon=True)
        self._thread.start()

    def resumed(self) -> None:
        """This side has taken up its resume: it is the run's side now, no longer one waiting to resume it."""
        with self._lock:
            if self.record is not None and not self.taken:
                self.record = {**self.record, "resuming": False}
                _write_whole(self.path, self.record)

    def watch(self, peer: str) -> None:
        """Look at `peer`'s heartbeat at every beat from now on, and stop the run when the process it runs with is
        gone."""
        self.running, self._peer = True, peer

    def holds(self) -> bool:
        """Whether ALIVE.<side> is still this process's."""
        if self.record is None or self.taken:
            return False
        held = self.folder.alive(self.side)
        return held is not None and held.get("token") == self.token

    def check(self) -> None:
        """RuntimeError when this side's heartbeat is no longer this process's (read now, not at the last beat)."""
        if not self.holds():
            raise RuntimeError(f"ALIVE.{self.side} in {self.folder.root} is no longer this process's: it was found "
                               f"lost, or another process holds the {self.side} side; this one stops and writes "
                               "nothing more")

    def close(self) -> None:
        """Stop beating, and take the heartbeat away: once ENDED.<side> is written, or when the side never ran. A
        side that ran and could not write it keeps its heartbeat, which goes stale: it is found lost."""
        self._halt.set()
        if self._thread is not None:
            self._thread.join(timeout=max(10.0, 2 * self.folder.beat))
        with self._lock:
            if self.record is not None and not self.taken and (self.ended or not self.running):
                _drop(self.folder, self.side, self.token)

    def _beating(self) -> None:
        while not self._halt.wait(self.folder.beat):
            try:
                self._beat()
                if self._peer is not None and not self.taken:
                    self._look_at_peer()
            except Exception as error:  # noqa: BLE001 - a file system that fails a beat: the next one tries again
                if not self._failing:
                    self._failing = True
                    self.log(f"the {self.side} side's heartbeat: {type(error).__name__}: {error}; trying again")
            if self.taken:
                return

    def _beat(self) -> None:
        with self._lock:
            if self._halt.is_set() or self.record is None:
                return
            held = self.folder.alive(self.side)
            if held is None or held.get("token") != self.token:
                self.taken = True
                self.log(f"ALIVE.{self.side} is no longer this process's ("
                         + ("taken away" if held is None else f"held by {_who(held)}")
                         + f"): the {self.side} side was found lost, or another process holds it; this one stops")
                return
            self.record = {**self.record, "beat": _now(), "beats": self.record["beats"] + 1}
            _write_whole(self.path, self.record)

    def _look_at_peer(self) -> None:
        peer = self._peer
        assert peer is not None
        if self._following is None:
            holder = self.folder.alive(peer)
            if holder is None or holder.get("resuming"):
                return
            self._following = holder.get("token")
        ended = self.folder.ended(peer)
        if ended is not None and ended.get("token") == self._following:
            self._peer = None
            if ended.get("ended") != "lost":
                return  # it ended itself
            why = "is lost"
        else:
            holder = self.folder.alive(peer)
            if holder is None:
                return
            if holder.get("token") != self._following:
                why = f"is held by another process now, {_who(holder)}"
            elif self._look.see(holder) == "stale" and _lose(self.folder, peer, holder, by=self.side, log=self.log):
                why = "is lost"
            else:
                return
        self._peer = None
        self.log(f"the {peer} side this {self.side} side ran with {why}: the run stops")
        self.folder.stop()


# What each side writes, in init/ and in every round folder: a folder holding any of them holds an earlier run's.
_OWN = {"training": ("TRAINED", "adapter", "step.json"),
        "sampling": ("served.json", "probe.json", "rollout.json", "ROLLED", "parts")}


def _held(folder: Folder, side: str) -> list[str]:
    """The records of `side` a rounds folder already holds (init/ and round folders first, then done.json or soup/)."""
    root = folder.root
    if not root.is_dir():
        return []
    dirs = ["init"] + sorted(p.name for p in root.iterdir() if p.is_dir() and p.name.isdigit())
    held = [f"{d}/{name}" for d in dirs for name in _OWN[side] if (root / d / name).exists()]
    tail = "done.json" if side == "sampling" else "soup"
    return held + ([tail] if (root / tail).exists() else [])


def _starts_empty(folder: Folder, side: str) -> None:
    """Refuse a rounds folder that holds `side`'s records already (FileExistsError), before anything is written, so a
    folder another run is using is left alone."""
    held = _held(folder, side)
    if not held:
        return
    what = ", ".join(held[:4]) + (f" and {len(held) - 4} more" if len(held) > 4 else "")
    raise FileExistsError(f"{folder.root} already holds {side} records ({what}): a run starts in a rounds folder of "
                          "its own, or resumes there (resume=True)")
