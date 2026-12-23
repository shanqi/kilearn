"""RL rounds over a rounds folder: the sampling side and the training side of one run, each its own process.

The sampling side serves the policy (a LoRA adapter on an OpenAI-compatible server such as vLLM), collects each step's
groups (`kilearn_run.rl.groups`) and writes their rows; the training side makes one update a round from those rows
(or a few, `train_rounds(updates=)`) and saves the adapter the sampling side serves next. They share nothing but the folder (one run's, started empty), so
the trainer can run on its own devices while the sampling side stays one process, and either can be stopped by a STOP
file.

The two sides overlap within a round, and the update stays the one made on all of the round's rows: each group that
trains is written as a part of the round as soon as it settles (in draw order, `GroupSampler.collect`'s `on_group`),
and the training side runs the forward and backward passes of each part as it lands (`RoundParts`, `RLTrainer.begin`)
while the sampler is still drawing, then makes the update once the round is rolled. A round so takes about the longer
of its sampling and its training instead of their sum; the next round still samples the adapter its predecessor made,
so the run is as on-policy as it was. `train_rounds(overlap=False)` waits for the whole round first: the same bytes,
later.

    init/run.json                                 both: the run's settings, plain data ("training", then "sampling")
    init/adapter, init/load.json, init/TRAINED   training: round 0's adapter (the start adapter, untrained)
    init/served.json, init/probe.json             sampling: what it served as round 0's policy; the server's probe
    NNN/served.json                               sampling: the policy round NNN sampled from (name, version, digest)
    NNN/parts/PPP.jsonl, NNN/parts/PPP.npz        sampling: the training rows, checked against that policy: part PPP is
                                                  the PPP-th group that trains, in draw order, written whole (its
                                                  routing first, then its rows) as soon as the group settles
    NNN/groups.jsonl                              sampling: every group drawn (task, family, status, passes, rewards)
    NNN/tasks.jsonl                               sampling: each task the curriculum added this round (id, the group
                                                  it came from, the step, the task as the environment's task_to_json
                                                  writes it; `read_tasks`); only for an environment with that hook
    NNN/curriculum.json                           sampling: the curriculum's state after the round (`state()`: each
                                                  task's, the round-robin cursor, its generator's), where it has one
    NNN/episodes.jsonl                            sampling: every kept try's calls (the last `keep_episodes` rounds)
    NNN/rollout.json, NNN/ROLLED                  sampling: the round's counts and parts; its rows are complete
    NNN/adapter, NNN/step.json, NNN/TRAINED       training: the round's update(s) and the adapter after them
    init/train_state.pt, NNN/train_state.pt       training: what resumes the trainer beside the adapter (its
                                                  optimizer's state, its step counts, its masters, KL reference and
                                                  gate: RLTrainer.save_state), saved with it after the round's last
                                                  update, where the trainer keeps one, hashed in load.json and
                                                  step.json ("train_state"); the latest round's only, unless
                                                  train_rounds(keep_train_states=True)
    NNN/REFUSED, STOP                             either: the round was refused, the run ends
    FAILED, STOP                                  either: that side died (which side, its error, its traceback); the
                                                  other stops at once rather than wait out the folder's timeout
    ALIVE.training, ALIVE.sampling                each its own: that side's heartbeat while it runs (its process:
                                                  token, pid, host, start; its last beat), beaten from a thread every
                                                  Folder.beat seconds, taken away once the side has ended
    ENDED.training, ENDED.sampling                each its own: that side has ended, and how (Folder.mark_ended); or
                                                  either, with STOP: the other side's heartbeat went stale, "lost"
    ENDED.<side> "rounds", STOP                   each its own: that side ended after all its rounds, and STOPs the
                                                  run, so the other side, asked for more, stops at once
    soup/adapter or soup/peft, soup/soup.json     training: the late/mid/early soup, when asked
    done.json                                     sampling: how the run ended
    resumes/NNN/resume.json, resumes/NNN/set_aside/   training: a resume (where, from what) and what it set aside
    resumes/NNN/sampling.json                     sampling: it took that resume up

Each side starts in a rounds folder that holds none of its own records (an earlier run's rounds): either refuses
one that does with FileExistsError, before it writes anything, unless it is told to resume the run there
(resume=True).

One process runs each side, and each keeps a heartbeat while it runs (Folder). Before it writes anything, a side
holds ALIVE.<side>; a second process for the same side of one folder is refused (RuntimeError) while the first
beats. The heartbeat is beaten from a thread of the side's own, so a side blocked in a long step (a server's load, a
probe, a long update) keeps beating. The same thread looks at the other side's heartbeat. A side killed without a
word (kill -9, a lost machine) writes no FAILED, but its heartbeat stops changing. Once it has not changed for the
folder's `stale` seconds (120 s by default), counted by the looking process's own clock, the side is lost. The other
side marks it ended, "lost" (ENDED.<side>), and STOPs the run, so it stops waiting at once rather than wait out the
folder's timeout.

A side that ends after all its rounds STOPs the run too, once it has written ENDED.<side>. The other side, asked
for more rounds than this one makes, then stops at once rather than wait out the folder's timeout for a round that
never comes: a sampling side so stopped ends with done.json "training ended", a training side "stopped". A STOP after
done.json so marks a normal end as well. The training side's STOP may show on another host before the last TRAINED it
wrote does (a round's folder and the rounds folder are refreshed apart on a shared file system), so the sampling side
waits on for a round that ENDED.training counts among those it trained.

A run that ended before its last round (a side died, or was stopped) resumes in its folder, each side started again
with resume=True and built as it was (the same settings, refused otherwise). The training side waits for both sides
of the earlier run to have ended: ENDED.<side> written and the side's heartbeat gone, or its heartbeat stale (a side
killed without a word: it is marked lost then, with no marking by hand; only a run from before heartbeats needs
Folder.mark_ended). A side of the earlier run that still beats in a run not stopped is running: the resume is
refused. The training side then takes back its last trained round's adapter and state (`RLTrainer.resume`: the run's
optimizer state, step counts, masters, KL reference and gate, checked against the round's record), sets aside what
the run left after that round (resumes/NNN/set_aside: how it ended, what of the next round the trainer wrote, and that
round itself unless it was rolled whole), and records the resume, which the sampling side waits for. The sampling side
takes back the curriculum after the last round rolled (its curriculum.json and the tasks it had added, tasks.jsonl,
`Curriculum.restore`), serves the last trained adapter under the name the run served it, and goes on: a round rolled
whole before the resume trains as it is, any other is rolled again. Every step is then the step the run would have
made: the same seeds (a function of the step), the same draws, the same trainer to the bit, so a resumed run gives the
bytes of one that never stopped, where the server samples the same for the same request.

Round r is step r + 1 of the sampler (its task seeds and draws). A round the sampler finds corrupt (a try whose calls
are not exact) is refused before it is rolled, and the training side drops what it had added of it; one the trainer's
gate refuses moves nothing. Either way the round is marked REFUSED and the run STOPs. A round with nothing to learn
from saves the same adapter; the sampling side sees the same tensors and keeps serving them under the name they have.

The sampling side imports no torch, and serving each round's adapter with the default publish (a copy, its digest
read by kilearn.tensorfile) loads none either; `peft_publisher` exports with kilearn.peft, which does.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import shutil
import socket
import threading
import time
import traceback
import uuid
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from kilearn_run.files import write_json
from kilearn_run.hashing import sha256_file
from kilearn_run.rl.groups import GroupSampler, StepTries, described
from kilearn_run.serve import Policy
from kilearn_run.serve.vllm import Server, step_name
from kilearn_run.stages.rows import RoundRows, Row

__all__ = ["Folder", "RoundParts", "Rollouts", "SOUP_WEIGHTS", "checkpoint_rounds", "cosine_lr", "peft_publisher",
           "read_part", "read_rows", "read_tasks", "soup_picks", "tensor_digest", "train_rounds", "write_part",
           "write_rows"]

SOUP_WEIGHTS = (0.50, 0.35, 0.15)  # late, mid, early


# ------------------------------------------------------------------------------------------------------------ folder


STALE = 120.0  # seconds: the least a heartbeat goes unchanged before its side counts as lost (Folder's `stale`)


class Folder:
    """A rounds folder's paths and markers. `poll` is how often a side looks for what the other writes; `timeout` how
    long it waits for something new before it gives up (TimeoutError). A side that sees STOP or FAILED stops at once.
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
    process has taken (it was found lost and is not) stops at its next round (`check`) and writes nothing more."""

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


def _plain(settings: Mapping[str, Any]) -> dict:
    """Settings as init/run.json holds them once written and read back."""
    return json.loads(json.dumps(dict(settings), sort_keys=True, default=float))


def _differ(held: Mapping[str, Any], settings: Mapping[str, Any]) -> list[str]:
    return sorted(k for k in set(held) | set(settings) if held.get(k) != settings.get(k))


RUN_SCHEMA = "kilearn.rl.run/1"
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


# ------------------------------------------------------------------------------------------------------------ resume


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


def _set_aside(folder: Folder, r: int, to: Path) -> tuple[list[str], bool]:
    """Move what the run left after its last trained round `r` into `to` (their paths kept): how it ended (STOP,
    FAILED, done.json, ENDED.<side>), a soup, the training side's records of round r + 1 (it never finished it), and
    round r + 1 itself unless it was rolled whole (ROLLED, not REFUSED: its rows were sampled from round r's adapter
    and train as they are). Rounds after it cannot have started; any that did go too. Returns the paths moved and
    whether round r + 1 was kept."""
    moved: list[str] = []

    def move(path: Path) -> None:
        if path.exists():
            rel = path.relative_to(folder.root)
            (to / rel).parent.mkdir(parents=True, exist_ok=True)
            os.replace(path, to / rel)
            moved.append(rel.as_posix())

    for name in ("STOP", "FAILED", "done.json", "soup"):
        move(folder.root / name)
    nxt = folder.round(r + 1)
    kept = (nxt / "ROLLED").exists() and not (nxt / "REFUSED").exists()
    if kept:
        for name in ("adapter", "step.json", "train_state.pt", "train_state.pt.tmp", "TRAINED"):
            move(nxt / name)
    later = sorted(int(p.name) for p in folder.root.iterdir() if p.is_dir() and p.name.isdigit())
    for n in later:
        if n > r + 1 or (n == r + 1 and not kept):
            move(folder.round(n))
    for name in ("ENDED.training", "ENDED.sampling"):  # last: a resume that dies before here can be started again
        move(folder.root / name)
    return moved, kept


def _resume_training(folder: Folder, trainer, settings: Mapping[str, Any], *, live: _Live,
                     log: Callable[[str], None]) -> dict:
    """Resume the training side of the run in `folder` (`train_rounds(resume=True)`): checked first, nothing written
    until every check passed but this side's heartbeat, which it holds once both sides of the earlier run have ended
    (`live`); then the trainer takes back its last trained round's adapter and state, what the run left after that
    round is set aside, and the resume is recorded (resumes/NNN/resume.json), which the sampling side waits for.
    Returns that record."""
    try:
        run = _read_json(folder.init / "run.json")
    except FileNotFoundError:
        raise ValueError(f"{folder.root} holds training records but no init/run.json: not a run this side can "
                         "resume") from None
    held = run.get("training")
    if run.get("schema") != RUN_SCHEMA or held is None:
        raise ValueError(f"{folder.root}/init/run.json is not a {RUN_SCHEMA} record with training settings")
    want = _plain(settings)
    differ = _differ(held, want)
    if differ:
        raise ValueError(f"a resumed run is the run it was: these training settings differ from init/run.json's: "
                         f"{differ}")
    if not (folder.init / "TRAINED").exists():
        raise ValueError(f"nothing to resume in {folder.root}: round 0's adapter was never saved (no init/TRAINED); "
                         "start a new rounds folder")
    rounds, soup_every = int(want["rounds"]), want.get("soup_every")

    def last_trained() -> int:
        r = _last_trained(folder)
        if r >= rounds - 1 and (soup_every is None or (folder.root / "soup" / "soup.json").exists()):
            raise ValueError(f"nothing to resume in {folder.root}: all {rounds} rounds are trained"
                             + ("" if soup_every is None else ", and souped"))
        return r

    last_trained()  # a run that finished is refused at once
    _wait_ended(folder, log)
    live.claim(resuming=True)  # one process resumes the training side: a second one is refused here
    r = last_trained()  # read again: a side still ending may train a round, and drop the state before it, meanwhile
    d = folder.init if r < 0 else folder.round(r)
    record = _read_json(d / ("load.json" if r < 0 else "step.json")).get("train_state")
    state_path: Path | None = None
    if callable(getattr(trainer, "save_state", None)):
        if record is None:
            raise ValueError(f"{d.name} was saved without the trainer's state (its record holds no train_state): "
                             "this run cannot be resumed to the bit")
        state_path = d / record["file"]
        if not state_path.exists():
            raise ValueError(f"{state_path} is not there: the state of the last round trained is needed to resume")
        found = sha256_file(state_path)
        if found["sha256"] != record["sha256"]:
            raise ValueError(f"{state_path} is not the state that round recorded: sha256 {found['sha256'][:12]}, "
                             f"recorded {record['sha256'][:12]}")
    resume = getattr(trainer, "resume", None)
    if not callable(resume):
        raise TypeError(f"{type(trainer).__name__} cannot take back a saved adapter and state (no `resume`)")
    taken = resume(d / "adapter", state_path)
    live.check()  # still this side's, before anything moves
    made = folder.root / "resumes"
    k = max((int(p.name) for p in made.iterdir() if p.name.isdigit()), default=0) + 1 if made.is_dir() else 1
    to = _resume_dir(folder, k)
    to.mkdir(parents=True)  # before anything moves: a sampling side told to resume sees a resume under way
    moved, kept = _set_aside(folder, r, to / "set_aside")
    out = {"resume": k, "round": r + 1, "from": d.name, "rolled": kept, "set_aside": moved, "time": _now(),
           "trainer": taken}
    try:
        _write_json(to / "resume.json", out)  # last: the sampling side waits for it
    except BaseException:
        for name in ("ENDED.training", "ENDED.sampling"):  # the sides ended as they had: the run resumes again
            if (to / "set_aside" / name).exists():
                os.replace(to / "set_aside" / name, folder.root / name)
        raise
    live.resumed()
    log(f"resumed at round {r + 1:03d} from {d.name}'s adapter and state" + (", its rows kept" if kept else "")
        + (f"; set aside {len(moved)} paths in {to}" if moved else ""))
    return out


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


# -------------------------------------------------------------------------------------------------------------- rows

ROW_FIELDS = [f.name for f in dataclasses.fields(Row) if f.name != "routing"]


def _write(jsonl: Path, npz: Path, rows: Sequence[Row]) -> None:
    """Rows as jsonl, and their routing (row i's table as "r{i}") as npz when they carry it; the routing first, and
    the rows renamed into place last, so rows that can be read are whole."""
    jsonl.parent.mkdir(parents=True, exist_ok=True)
    tables = {f"r{i}": row.routing for i, row in enumerate(rows) if row.routing is not None}
    if tables:
        import numpy as np

        tmp = npz.with_name(npz.stem + ".tmp.npz")
        np.savez(tmp, **tables)
        os.replace(tmp, npz)
    tmp = jsonl.with_name(jsonl.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps({k: getattr(row, k) for k in ROW_FIELDS}) + "\n")
    os.replace(tmp, jsonl)


def _read(jsonl: Path, npz: Path) -> list[Row]:
    rows = [Row(**json.loads(line)) for line in jsonl.read_text(encoding="utf-8").splitlines() if line]
    if npz.exists():
        import numpy as np

        with np.load(npz) as tables:
            for i, row in enumerate(rows):
                if f"r{i}" in tables:
                    row.routing = tables[f"r{i}"]
    return rows


def write_rows(d: Path, rows: Sequence[Row]) -> None:
    """A round's rows in one piece: rows.jsonl, and routing.npz when they carry routing (the layout before parts)."""
    _write(d / "rows.jsonl", d / "routing.npz", rows)


def write_part(d: Path, index: int, rows: Sequence[Row]) -> None:
    """Part `index` of round folder `d`: one group's rows (parts/PPP.jsonl, parts/PPP.npz), written whole."""
    _write(d / "parts" / f"{index:03d}.jsonl", d / "parts" / f"{index:03d}.npz", rows)


def read_part(d: Path, index: int) -> list[Row]:
    return _read(d / "parts" / f"{index:03d}.jsonl", d / "parts" / f"{index:03d}.npz")


def read_rows(d: Path) -> list[Row]:
    """A rolled round's rows, in order: its parts (as many as rollout.json says), or its rows.jsonl."""
    if not (d / "rows.jsonl").exists():
        rollout = json.loads((d / "rollout.json").read_text(encoding="utf-8"))
        return [row for p in range(int(rollout["parts"])) for row in read_part(d, p)]
    return _read(d / "rows.jsonl", d / "routing.npz")


def read_tasks(d: Path, env) -> list[Any]:
    """The tasks the curriculum added in round folder `d` (its tasks.jsonl), in order, read back with the
    environment's task_from_json; [] when it added none."""
    path = Path(d) / "tasks.jsonl"
    if not path.exists():
        return []
    if not callable(getattr(env, "task_from_json", None)):
        raise ValueError(f"environment {getattr(env, 'NAME', env)!r} has no task_from_json to read {path} with")
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return [env.task_from_json(line["task"]) for line in lines]


class RoundParts:
    """Round `r`'s rows as the training side reads them: iterating gives each part's rows in order, each as soon as it
    is written (`overlap`) or, without it, once the round is rolled. After the last, `rollout` is the round's record
    (rollout.json), or None when the round was refused or the run stopped first. A round written in one piece
    (rows.jsonl, no parts in its record) comes as one part. `waited` is the seconds spent waiting for the sampler;
    `rolled_at` the time.monotonic() at which the round was seen rolled. TimeoutError when nothing new came for the
    folder's timeout."""

    def __init__(self, folder: Folder, r: int, *, overlap: bool = True):
        self.folder, self.r, self.overlap = folder, int(r), bool(overlap)
        self.rollout: dict | None = None
        self.waited = 0.0
        self.rolled_at: float | None = None
        self.parts = 0

    def __iter__(self):
        d = self.folder.round(self.r)
        if not self.overlap:
            t0 = time.monotonic()
            got = self.folder.wait(d / "ROLLED", d / "REFUSED")
            self.waited += time.monotonic() - t0
            if got is None or got.name == "REFUSED":
                return
            self.rolled_at = time.monotonic()
        since = time.monotonic()
        while True:
            if (d / "parts" / f"{self.parts:03d}.jsonl").exists():
                rows = read_part(d, self.parts)
                self.parts += 1
                yield rows
                since = time.monotonic()
                continue
            if (d / "ROLLED").exists():
                if self.rolled_at is None:
                    self.rolled_at = time.monotonic()
                record = json.loads((d / "rollout.json").read_text(encoding="utf-8"))
                if record.get("parts") is None and (d / "rows.jsonl").exists():  # a round in one piece
                    self.parts += 1
                    yield read_rows(d)
                    self.rollout = record
                    return
                expected = int(record.get("parts") or 0)
                if self.parts < expected:  # written before ROLLED, and not visible yet on every file system
                    if time.monotonic() - since > self.folder.timeout:
                        raise TimeoutError(f"round {self.r}: rolled with {expected} parts, and part {self.parts} not "
                                           f"there after {self.folder.timeout:.0f} s")
                    t0 = time.monotonic()
                    time.sleep(self.folder.poll)
                    self.waited += time.monotonic() - t0
                    continue
                if self.parts > expected:
                    raise RuntimeError(f"round {self.r}: {self.parts} parts read, and its record says {expected}")
                self.rollout = record
                return
            if (d / "REFUSED").exists() or self.folder.stopped:
                return
            if time.monotonic() - since > self.folder.timeout:
                raise TimeoutError(f"round {self.r}: nothing new after part {self.parts} for "
                                   f"{self.folder.timeout:.0f} s")
            t0 = time.monotonic()
            time.sleep(self.folder.poll)
            self.waited += time.monotonic() - t0


def tensor_digest(adapter_dir: str | Path) -> str:
    """The digest of an adapter folder's tensors: kilearn.tensorfile.digest, kilearn.peft's (names, dtypes, shapes,
    bytes; not the header's notes), of each *.safetensors file, by name. The same for the same weights, whatever the
    step that wrote them. Read without torch."""
    from kilearn import tensorfile

    files = sorted(Path(adapter_dir).rglob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"{adapter_dir} holds no .safetensors")
    if len(files) == 1:
        return tensorfile.digest(files[0])
    h = hashlib.sha256()
    for p in files:
        h.update(p.relative_to(adapter_dir).as_posix().encode() + b"\0" + tensorfile.digest(p).encode())
    return h.hexdigest()


def peft_publisher(*, names=None, template: Mapping[str, Any] | None = None, targets: str | None = None,
                   dtype: str = "bf16", metadata: Mapping[str, str] | None = None,
                   expected: set[str] | None = None) -> Callable[[Path, Path], dict[str, Any]]:
    """A `publish` for Rollouts that writes each round's adapter as a PEFT folder a server loads (kilearn.peft.export:
    verified in full, under the server's `names`, in `dtype`, with `template` as its config); its digest the folder's
    tensors'."""
    from kilearn import peft

    def publish(adapter_dir: Path, out_dir: Path) -> dict[str, Any]:
        info = peft.export(adapter_dir, out_dir, names=names or peft.Names(), template=template, targets=targets,
                           dtype=dtype, metadata=metadata, expected=expected)
        return {**info, "dir": info["out_dir"], "digest": info["tensor_sha256"]}

    return publish


# ---------------------------------------------------------------------------------------------------------- sampling


def _copy_published(adapter_dir: Path, out_dir: Path) -> dict[str, Any]:
    shutil.rmtree(out_dir, ignore_errors=True)
    shutil.copytree(adapter_dir, out_dir)
    return {"dir": str(out_dir), "digest": tensor_digest(out_dir)}


class Rollouts:
    """The sampling side (module docstring). `server` serves the policy; it was started with the start adapter as
    `name`, and each round's adapter is served as `step_name(name, index)`. `publish(adapter_dir, out_dir)` turns the
    trainer's adapter into what the server loads (its tensor names, dtype, format) and returns at least {"dir",
    "digest"}; the default copies it. `sampling` is the policy's sampling settings (what a training call sends and its
    rows are checked against). `probe(server, name)`, when given, runs once on round 0's policy and its result is
    written to init/probe.json (kilearn_run.serve.vllm.probe_logprobs, for one). Served copies go to `served_dir`; the
    last `keep` stay. `reset_cache` empties the server's prefix cache at every swap (needed when routing is replayed:
    a cached prefix's routing is the old adapter's)."""

    def __init__(self, folder: Folder, sampler: GroupSampler, server: Server, *, name: str, served_dir: str | Path,
                 sampling: Mapping[str, Any] | None = None, publish: Callable[[Path, Path], Mapping] | None = None,
                 probe: Callable[[Server, str], Any] | None = None, reset_cache: bool = False, keep: int = 2,
                 keep_episodes: int | None = None, api_key: str | None = None, timeout: float = 600.0,
                 log: Callable[[str], None] = print):
        if keep_episodes is not None and keep_episodes < 1:
            raise ValueError(f"keep_episodes is None or at least 1, got {keep_episodes!r}")
        self.folder, self.sampler, self.server, self.name = folder, sampler, server, name
        self.served_dir, self.sampling = Path(served_dir), dict(sampling or {})
        self.publish = publish or _copy_published
        self.probe, self.reset_cache, self.keep = probe, bool(reset_cache), max(2, int(keep))
        self.keep_episodes, self.api_key, self.timeout, self.log = keep_episodes, api_key, timeout, log
        self.served: dict[str, Any] | None = None
        self._ring: list[Path] = []
        self._ids_only = False  # said once: the environment keeps the tasks its curriculum adds by id only

    def settings(self) -> dict[str, Any]:
        """What this side was built with, as plain data (init/run.json): the sampler's and curriculum's settings, the
        served name and sampling, the server swap's; no key, server address or path."""
        return {"name": self.name, "sampling": dict(self.sampling), "reset_cache": self.reset_cache, "keep": self.keep,
                "keep_episodes": self.keep_episodes, "timeout": self.timeout, "publish": described(self.publish),
                "probe": None if self.probe is None else described(self.probe), "sampler": _settings(self.sampler)}

    def policy(self) -> Policy:
        assert self.served is not None
        return Policy(base_url=self.server.base_url, model=self.served["name"], version=self.served["version"],
                      sampling=dict(self.sampling), api_key=self.api_key, timeout=self.timeout)

    def serve(self, adapter_dir: Path, index: int) -> dict[str, Any]:
        """Publish `adapter_dir` and serve it as the step name for `index` in place of the one served before. The same
        tensors as those served keep their name and nothing is loaded."""
        out = self.served_dir / f"step_{index:04d}"
        info = dict(self.publish(Path(adapter_dir), out))
        if self.served is not None and info["digest"] == self.served["digest"]:
            if Path(info["dir"]) != Path(self.served["dir"]):
                shutil.rmtree(info["dir"], ignore_errors=True)
            return {**self.served, "unchanged_from": str(adapter_dir)}
        name = step_name(self.name, index)
        previous = self.served["name"] if self.served else self.name
        t0 = time.monotonic()
        self.server.swap(name, info["dir"], previous=previous, reset_cache=self.reset_cache)
        self.served = {"name": name, "version": f"{name}@{info['digest'][:12]}", "digest": info["digest"],
                       "dir": info["dir"], "from": str(adapter_dir), "index": index,
                       "swap_s": round(time.monotonic() - t0, 3)}
        self._ring.append(Path(info["dir"]))
        while len(self._ring) > self.keep:
            shutil.rmtree(self._ring.pop(0), ignore_errors=True)
        return self.served

    def roll(self, r: int) -> tuple[dict[str, Any], StepTries]:
        """Collect round `r` (step r + 1) against the served policy and write it (module docstring): each group that
        trains as a part as soon as it settles, then the round's records and ROLLED."""
        d = self.folder.round(r)
        d.mkdir(parents=True, exist_ok=True)
        _write_json(d / "served.json", self.served)
        parts: list[str] = []

        def landed(group) -> None:  # the training side starts on it at once
            write_part(d, len(parts), group.rows)
            parts.append(group.task)

        tries = self.sampler.collect(r + 1, self.policy(), stop=None, on_group=landed)
        with (d / "groups.jsonl").open("w", encoding="utf-8") as f:
            for g in tries.groups:
                line = {"task": g.task, "family": g.family, "status": g.status, "passed": g.passed,
                        "graduated": g.graduated, "rewards": g.rewards, "advantages": g.advantages,
                        "kinds": [t.kind for t in g.tries], "retried": [len(t.retried) for t in g.tries],
                        "seconds": [t.episode.seconds for t in g.tries], "rows": len(g.rows),
                        "evolved": g.evolved, "problems": g.problems}
                if any(t.error for t in g.tries):  # what a grader raised, where one did
                    line["grade_errors"] = [t.error for t in g.tries]
                f.write(json.dumps(line) + "\n")
        self._record_curriculum(d, tries, step=r + 1)
        rows = tries.rows
        record = {"round": r, "step": r + 1, "policy": self.served["name"], "version": self.served["version"],
                  "groups": len(tries.groups), "contributing": len(tries.contributing()), "rows": len(rows),
                  "active_tokens": sum(row.active for row in rows), "seconds": tries.seconds,
                  **tries.counts, "row_counts": tries.rows_counts, "corrupt": tries.corrupt, "parts": len(parts)}
        if not tries.corrupt and parts != [g.task for g in tries.contributing()]:
            raise RuntimeError(f"round {r}: the parts written ({len(parts)}) are not the groups that train "
                               f"({len(tries.contributing())}) in draw order")
        if tries.corrupt:
            _write_json(d / "rollout.json", record)
            self.folder.refuse(d)
            return record, tries
        if self.keep_episodes is not None:
            with (d / "episodes.jsonl").open("w", encoding="utf-8") as f:
                for g in tries.contributing():
                    for t in g.tries:
                        f.write(json.dumps(t.episode.to_json()) + "\n")
            old = self.folder.round(r - self.keep_episodes) / "episodes.jsonl"
            if r >= self.keep_episodes and old.exists():
                old.unlink()
        _write_json(d / "rollout.json", record)
        (d / "ROLLED").touch()
        return record, tries

    def _record_curriculum(self, d: Path, tries: StepTries, *, step: int) -> None:
        """The tasks the curriculum added this round, in full where the environment can write them (tasks.jsonl),
        and its state after the round (curriculum.json), where it has one."""
        env, curriculum = getattr(self.sampler, "env", None), getattr(self.sampler, "curriculum", None)
        made = [g for g in tries.groups if g.evolved_task is not None]
        to_json = getattr(env, "task_to_json", None)
        if made and callable(to_json):
            with (d / "tasks.jsonl").open("w", encoding="utf-8") as f:
                for g in made:
                    f.write(json.dumps({"id": g.evolved, "parent": g.task, "step": step,
                                        "task": to_json(g.evolved_task)}) + "\n")
        elif made and not self._ids_only:
            self._ids_only = True
            self.log(f"environment {getattr(env, 'NAME', env)!r} has no task_to_json: the tasks its curriculum adds "
                     "are recorded by id only (groups.jsonl's \"evolved\")")
        state = getattr(curriculum, "state", None)
        if callable(state):
            _write_json(d / "curriculum.json", state())

    def run(self, rounds: int, *, resume: bool = False) -> list[dict[str, Any]]:
        """Serve round 0's adapter once the trainer has saved it, then each round: roll, wait for the update, serve
        it. Ends after `rounds`, at STOP, at FAILED (the training side died), or at a refused round. Returns each
        round's record (the rounds this call rolled). An error that ends this side writes FAILED and STOP
        (Folder.fail) before it goes on, so the training side stops at once; however it ends, it writes ENDED.sampling
        (Folder.mark_ended), then takes its heartbeat away. After all its rounds it STOPs the run too, so a training
        side asked for more stops at once. One asked for fewer ends first: this side then stops, as at STOP, and
        done.json says "training ended". A folder that holds sampling records already is refused,
        unless `resume` (module docstring): then this side waits for the training side's resume and goes on from it.
        The sampling settings go into init/run.json once round 0's adapter is there.
        Before it writes anything this side holds its heartbeat, ALIVE.sampling, beaten from a thread (Folder): a
        second process for the sampling side of one folder is refused (RuntimeError) while the first beats. The same
        thread looks at the training side's heartbeat. When the trainer this side runs with is lost (killed without
        a word: its heartbeat has not changed for the folder's `stale` seconds), it is marked ended, "lost", and the
        run STOPs. This side then stops at once, as at FAILED, and done.json says "training lost"."""
        live = _Live(self.folder, "sampling", self.log)
        try:
            resumed = None
            if resume and (_held(self.folder, "sampling") or self.folder.ended("training") is not None
                           or _unclaimed(self.folder) is not None or (self.folder.root / "resumes").is_dir()):
                resumed = self._claim(rounds, live)
            else:
                _starts_empty(self.folder, "sampling")
                live.claim()
            live.watch("training")
            ended = "failed"
            try:
                out, ended = self._run(rounds, resumed, live)
                return out
            except BaseException as error:
                if live.holds():  # a side another process holds now writes nothing more
                    self.folder.fail("sampling", error)
                raise
            finally:
                if live.holds():
                    self.folder.mark_ended("sampling", ended, **live.identity(),
                                           **({"resume": resumed["resume"]} if resumed else {}))
                    live.ended = True
                    if ended == "rounds":  # a normal end STOPs the run: a training side asked for more stops at once
                        self.folder.stop()
        finally:
            live.close()

    def _claim(self, rounds: int, live: _Live) -> dict[str, Any]:
        """A resumed run's sampling side: its settings checked against init/run.json's (refused, ValueError, when they
        differ: nothing written), then its heartbeat held (`live`, "resuming": refused while another process holds
        the sampling side), the training side's resume waited for (resumes/NNN/resume.json, one this side has not
        claimed: TimeoutError after the folder's timeout) and claimed (resumes/NNN/sampling.json). Returns the
        training side's record."""
        try:
            held = _read_json(self.folder.init / "run.json").get("sampling")
        except FileNotFoundError:
            held = None
        if held is not None:
            differ = _differ(held, _plain({**self.settings(), "rounds": rounds}))
            if differ:
                raise ValueError(f"a resumed run is the run it was: these sampling settings differ from "
                                 f"init/run.json's: {differ}")
        try:
            done = _read_json(self.folder.root / "done.json")
        except FileNotFoundError:
            done = None
        if done is not None and done.get("ended") == "rounds" and _unclaimed(self.folder) is None:
            raise ValueError(f"nothing to resume in {self.folder.root}: the sampling side rolled all its rounds "
                             f"(done.json)")
        live.claim(resuming=True)
        t0, said = time.monotonic(), False
        while True:
            k = _unclaimed(self.folder)
            if k is not None:
                d = _resume_dir(self.folder, k)
                try:
                    fd = os.open(d / "sampling.json", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                except FileExistsError:  # another sampling side took it first
                    fd = None
                if fd is not None:
                    record = _read_json(d / "resume.json")
                    with os.fdopen(fd, "w", encoding="utf-8") as f:
                        json.dump({"round": record["round"], "rolled": record["rolled"], "time": _now()}, f,
                                  sort_keys=True)
                    live.resumed()
                    return record
            if not said:
                said = True
                self.log(f"waiting for the training side to resume the run in {self.folder.root}")
            if time.monotonic() - t0 > self.folder.timeout:
                raise TimeoutError(f"the training side did not resume the run in {self.folder.root} within "
                                   f"{self.folder.timeout:.0f} s (no new resumes/NNN/resume.json)")
            time.sleep(self.folder.poll)

    def _restore(self, last: int) -> None:
        """The curriculum as it was after round `last` (its curriculum.json, and the tasks it had added: each round's
        tasks.jsonl up to it, `read_tasks`), for a resumed run; nothing for `last` < 0, a curriculum that has drawn
        nothing. Refused (ValueError) where the round's state was not kept or the curriculum cannot take it back."""
        if last < 0:
            return
        curriculum = getattr(self.sampler, "curriculum", None)
        path = self.folder.round(last) / "curriculum.json"
        if not path.exists():
            raise ValueError(f"{path} is not there: the curriculum's state after the last round rolled is needed to "
                             "resume (a curriculum without `state` keeps none)")
        restore = getattr(curriculum, "restore", None)
        if not callable(restore):
            raise ValueError(f"the curriculum {type(curriculum).__name__} cannot take back its state (no `restore`)")
        env = getattr(self.sampler, "env", None)
        added = [task for n in range(last + 1) for task in read_tasks(self.folder.round(n), env)]
        restore(_read_json(path), added)

    def _serve_again(self, r: int) -> None:
        """Serve the adapter of round `r` (init's for -1) as the run served it after that round, for a resumed run:
        under the name and from the served copy recorded then (round r's next.json; init's served.json), its digest
        checked against the record's, in place of whatever the server holds under that name (a server that kept
        running has it; one started again has the start adapter, which goes, as it went when round 0's was served).
        Where the earlier run ended before it recorded that, it is served as `serve` would have served it, and
        recorded."""
        d = self.folder.init if r < 0 else self.folder.round(r)
        recorded = d / ("served.json" if r < 0 else "next.json")
        if recorded.exists():
            record = {k: v for k, v in _read_json(recorded).items() if k != "unchanged_from"}
            index, unchanged = int(record["index"]), None
        elif r < 0:  # the run ended before it recorded serving round 0's adapter
            record, index, unchanged = None, 0, None
        else:
            before = {k: v for k, v in _read_json(d / "served.json").items() if k != "unchanged_from"}
            record, index, unchanged = None, r + 1, before
        out = self.served_dir / f"step_{index:04d}"
        shutil.rmtree(out, ignore_errors=True)
        info = dict(self.publish(d / "adapter", out))
        if record is None:
            if unchanged is not None and info["digest"] == unchanged["digest"]:  # the same tensors keep their name
                record = unchanged
            else:
                name = step_name(self.name, index)
                record = {"name": name, "version": f"{name}@{info['digest'][:12]}", "digest": info["digest"],
                          "from": str(d / "adapter"), "index": index}
        elif info["digest"] != record["digest"]:
            raise RuntimeError(f"{d / 'adapter'} published has digest {info['digest'][:12]}, and the run served it "
                               f"as {record['digest'][:12]} ({recorded})")
        t0 = time.monotonic()
        self.server.swap(record["name"], info["dir"], previous=None, reset_cache=self.reset_cache)
        unload = getattr(self.server, "unload", None)
        if callable(unload):  # what a server that kept running may still hold: the start, the policy served before
            for name in sorted({self.name, *([unchanged["name"]] if unchanged is not None else [])} - {record["name"]}):
                unload(name)
        self.served = {**record, "dir": info["dir"], "swap_s": round(time.monotonic() - t0, 3)}
        self._ring = [Path(info["dir"])]
        if not recorded.exists():
            same = unchanged is not None and record is unchanged
            _write_json(recorded, {**self.served, "unchanged_from": str(d / "adapter")} if same else self.served)

    def _ended(self) -> str:
        """Why a stopped run ended, for done.json: "stop", the side that failed, "training lost", or "training ended"
        (it trained all its rounds, fewer than this side's)."""
        failed = self.folder.failed
        if failed is None:
            training = self.folder.ended("training") or {}
            if training.get("ended") == "rounds":
                self.log(f"the run stopped: the training side ended after its {training.get('trained')} rounds")
                return "training ended"
            return "training lost" if training.get("ended") == "lost" else "stop"
        self.log(f"the run stopped: {failed.splitlines()[0]}")
        return f"{failed.split(':', 1)[0]} failed"

    def _run(self, rounds: int, resumed: Mapping[str, Any] | None,
             live: _Live) -> tuple[list[dict[str, Any]], str]:
        out: list[dict[str, Any]] = []
        init = self.folder.init
        if resumed is not None and _held(self.folder, "sampling"):
            start, rolled = int(resumed["round"]), bool(resumed["rolled"])
            self._restore(start if rolled else start - 1)
            self._serve_again(start - 1)
            if rolled and _read_json(self.folder.round(start) / "served.json")["name"] != self.served["name"]:
                raise RuntimeError(f"round {start} was sampled from {self.folder.round(start) / 'served.json'}'s "
                                   f"policy, not {self.served['name']}: its rows cannot train in this run")
            self.log(f"resumed at round {start:03d}, serving {self.served['name']}"
                     + (", its rows kept" if rolled else ""))
        else:
            if self.folder.wait(init / "TRAINED") is None:
                return out, "stopped"
            _record_run(self.folder, "sampling", {**self.settings(), "rounds": rounds})
            self.serve(init / "adapter", 0)
            if self.probe is not None:
                _write_json(init / "probe.json", self.probe(self.server, self.served["name"]))
            _write_json(init / "served.json", self.served)
            start, rolled = 0, False
        ended = "rounds"
        for r in range(start, rounds):
            live.check()
            if not (rolled and r == start):  # a round kept whole from before the resume trains as it is
                if self.folder.stopped:
                    ended = self._ended()
                    break
                rec, tries = self.roll(r)
                out.append(rec)
                if tries.corrupt:
                    ended = f"round {r} corrupt"
                    self.log(f"round {r:03d}: refused, {len(tries.corrupt)} corrupt: {tries.corrupt[:2]}")
                    break
                self.log(f"round {r:03d}: {rec['contributing']} groups, {rec['rows']} rows, "
                         f"{rec['active_tokens']} sampled tokens, {rec['seconds']:.0f} s, served {rec['policy']}")
            got = _wait_trained(self.folder, r)
            if got is None or got.name == "REFUSED":
                ended = self._ended() if got is None else f"round {r} refused"
                break
            _write_json(self.folder.round(r) / "next.json", self.serve(self.folder.round(r) / "adapter", r + 1))
        total = start + int(rolled) + len(out)
        _write_json(self.folder.root / "done.json", {"rounds": total, "ended": ended, "served": self.served,
                                                     **({"resume": resumed["resume"]} if resumed else {})})
        return out, ended


# ---------------------------------------------------------------------------------------------------------- training


def cosine_lr(step: int, steps: int, lr: float, *, warmup: int = 0, floor: float = 0.0) -> float:
    """The rate at `step` (from 0) of `steps`: a linear warm-up over `warmup` steps to `lr`, then a cosine down to
    `floor` x `lr` at the last step's end, held there after it."""
    if not 0 <= floor <= 1 or warmup < 0:
        raise ValueError("a cosine's floor is in [0, 1] and its warm-up is a nonnegative number of steps")
    if steps <= 0:
        return lr
    if step < warmup:
        return lr * (step + 1) / warmup
    progress = min(1.0, max(0.0, (step - warmup) / max(1, steps - warmup)))
    return lr * (floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress)))


def checkpoint_rounds(applied: Sequence[bool], every: int) -> list[int]:
    """The rounds that made the `every`-th, 2·`every`-th, ... update, and the last round if it made one. A round that
    moved nothing is never a checkpoint and does not count."""
    if isinstance(every, bool) or not isinstance(every, int) or every < 1:
        raise ValueError("a soup's checkpoint interval is a positive whole number of rounds")
    out, made = [], 0
    for r, a in enumerate(applied):
        made += bool(a)
        if a and (made % every == 0 or r == len(applied) - 1):
            out.append(r)
    return out


def soup_picks(saved: Sequence) -> tuple:
    """(late, mid, early) of a run's checkpoints in order: the last, about two thirds of the way, about one third,
    all different. [5, 10, 15, 20] gives (20, 15, 10)."""
    n = len(saved)
    if n < 3:
        raise ValueError(f"a soup of late, mid and early checkpoints needs three saved, not {n}")
    mid = min(n - 2, max(1, (2 * n) // 3))
    early = min(mid - 1, max(0, n // 3))
    return saved[n - 1], saved[mid], saved[early]


def train_rounds(folder: Folder, trainer, *, rounds: int, lr: float, schedule: Mapping[str, Any] | None = None,
                 null: bool = False, soup_every: int | None = None, soup_form: str = "exact",
                 publish: Callable[[Path, Path], Mapping] | None = None,
                 refused: tuple[type[BaseException], ...] | None = None, overlap: bool = True, updates: int = 1,
                 resume: bool = False, keep_train_states: bool = False,
                 log: Callable[[str], None] = print) -> list[dict]:
    """The training side (module docstring). `trainer` is a kilearn_run.stages.rollout.RLTrainer (or one with its
    begin, gap, save and soup). Each round's update is made a part at a time (`RLTrainer.begin`, RoundUpdate): with
    `overlap`, each part's forward and backward passes as soon as it is written, while the round is still sampled;
    without, once the round is rolled. The two give the same bytes. Each round's step.json adds "parts", "waited"
    (seconds spent waiting for the sampler) and "after_rolled" (seconds from seeing the round rolled to its adapter
    saved: what the overlap leaves of training). `schedule` ({"warmup", "floor", "rounds"}): round n trains at
    cosine_lr(made, rounds, lr, ...), `made` the updates before it, over the schedule's "rounds" when given, else the
    run's; None: one rate.
    `null` zeroes every advantage (the adapter must not move): a trainer whose recipe has weight decay is refused, as
    AdamW's decay moves the adapter with every gradient zero. `refused` are the exceptions with which the trainer
    refuses a round: the round is marked REFUSED, the run stops, and it is raised. None, the default, takes the
    trainer's own (`trainer.refusals`: an RLTrainer's are kilearn.loop.MismatchRefused, its mismatch gate's); () none.
    Any other error that ends this side writes FAILED and STOP (Folder.fail) before it goes on, so the sampling side
    stops at once; when the sampling side stops or dies first, this side returns the rounds it trained. However it
    ends, it writes ENDED.training (Folder.mark_ended), then takes its heartbeat away. After all its rounds it STOPs
    the run too, so a sampling side asked for more stops at once. One asked for fewer ends first, and STOPs: this side
    then returns the rounds it trained, and ends "stopped".
    Before it writes anything this side holds its heartbeat, ALIVE.training, beaten from a thread, so a long step
    keeps it beating (Folder). A second process for the training side of one folder is refused (RuntimeError) while
    the first beats. The same thread looks at the sampling side's heartbeat. When the sampler this side runs with is
    lost (killed without a word: its heartbeat has not changed for the folder's `stale` seconds), it is marked ended,
    "lost", and the run STOPs: this side stops waiting at once and returns the rounds it trained.
    A folder that holds training records already is refused, unless `resume`: then the run in it resumes after its
    last trained round (module docstring), with the trainer's `resume`, and this returns the rounds trained since.
    The resume waits for both sides of the earlier run to have ended, and counts a side whose heartbeat went stale as
    ended, "lost", with no marking by hand. A side of it that still beats in a run that is not stopped is running:
    refused (RuntimeError). The training settings (these and the trainer's `settings()`) go into init/run.json before
    round 0's adapter is saved; a resumed run's must equal them.
    Where the trainer keeps its optimizer's state (`save_state`), train_state.pt is written beside each adapter and
    its hash recorded in that round's step.json (init's in load.json); once it is, the one before it is removed, so
    the folder holds the latest only (each is about twice the adapter, in fp32, and nothing reads the older ones).
    `keep_train_states` keeps every round's.
    `soup_every`: once the last round is trained, the late, mid and early checkpoints (checkpoint_rounds,
    soup_picks) are souped 0.50 / 0.35 / 0.15 in `soup_form`: "exact" or "factors" into soup/adapter
    (kilearn.adapters.soup: the mean of their updates at three times the rank, or of their A and B at their rank), or
    "served": each published as the server takes it (`publish`, by default a bf16 PEFT folder, peft_publisher) into
    soup/served/NNN, and those folders' A and B averaged into soup/peft (kilearn.peft.soup). "served" averages what
    was served, rounded as it was; "factors" averages the trainer's own tensors (fp32 where the model keeps a layer in
    fp32) and rounds once, so the two may differ by a 16-bit step there.
    `updates` (default 1) is how many updates a round makes on its rows. Each after the first runs all of the round's
    rows again, part by part in the order they came, at the round's rate, once the first is made: so the overlap
    hides the first only. Those later updates are made without the trainer's gate (`RLTrainer.begin(gated=False)`):
    the trainer has moved from the sampler on purpose, and the policy gradient's ratio to the sampler's
    log-probabilities measures that move, which its band bounds (the "ppo" clip, the "masked" band). The "tis" form
    takes its ratio against each step's own forward, 1 at every step, so a later update would be bounded by nothing:
    refused. step.json keeps the first update's record as it was and adds "again", the later updates' records (their
    "masked_share" is the share of tokens the band took out). "updates" still counts the rounds that moved: the
    schedule's rate and the soup's checkpoints count rounds, whatever a round made."""
    if soup_form not in ("exact", "factors", "served"):
        raise ValueError(f"a soup's form is exact, factors or served, not {soup_form!r}")
    if isinstance(updates, bool) or not isinstance(updates, int) or updates < 1:
        raise ValueError(f"updates is how many updates a round makes, a whole number >= 1, not {updates!r}")
    if updates > 1 and getattr(getattr(trainer, "signal", None), "form", None) == "tis":
        raise ValueError("more than one update a round needs a ratio the later updates can leave: the tis form's is "
                         "against each step's own forward, 1 at every step, so nothing would bound them. Use the "
                         "ppo form (its clip) or the masked form (its band)")
    if soup_every is not None:
        checkpoint_rounds([], soup_every)  # a bad interval is refused before anything runs
    decay = getattr(getattr(getattr(trainer, "recipe", None), "optimizer", None), "weight_decay", 0.0)
    if null and decay:
        raise ValueError(f"a null run must not move the adapter, and AdamW's decoupled weight decay ({decay}) moves "
                         "it with every advantage zero: give the null run's recipe optimizer.weight_decay 0")
    refusals = tuple(getattr(trainer, "refusals", ())) if refused is None else tuple(refused)
    settings = {"rounds": rounds, "lr": lr, "schedule": None if schedule is None else dict(schedule), "null": null,
                "soup_every": soup_every, "soup_form": soup_form, "overlap": overlap, "updates": updates,
                "publish": None if publish is None else described(publish), "refused": [described(t) for t in refusals],
                "keep_train_states": keep_train_states, "trainer": _settings(trainer)}
    live = _Live(folder, "training", log)
    try:
        resumed = None
        if resume and _held(folder, "training"):
            resumed = _resume_training(folder, trainer, settings, live=live, log=log)
        else:
            _starts_empty(folder, "training")
            live.claim()
        live.watch("sampling")
        marked: list[BaseException] = []  # a refusal this side marked REFUSED: the run ended, nothing died
        ended = "failed"
        try:
            out = _train_rounds(folder, trainer, settings, rounds=rounds, lr=lr, schedule=schedule, null=null,
                                soup_every=soup_every, soup_form=soup_form, publish=publish, refusals=refusals,
                                marked=marked, overlap=overlap, updates=updates, keep_train_states=keep_train_states,
                                resumed=resumed, live=live, log=log)
            ended = "rounds" if _last_trained(folder) >= rounds - 1 else "stopped"
            return out
        except BaseException as error:
            if any(error is m for m in marked):
                ended = "refused"
            elif live.holds():  # a side another process holds now writes nothing more
                folder.fail("training", error)
            raise
        finally:
            if live.holds():
                folder.mark_ended("training", ended, trained=_last_trained(folder) + 1, **live.identity(),
                                  **({"resume": resumed["resume"]} if resumed else {}))
                live.ended = True
                if ended == "rounds":  # a normal end STOPs the run: a sampling side asked for more stops at once
                    folder.stop()
    finally:
        live.close()


def _save_state(trainer, d: Path, folder: Folder) -> dict | None:
    """The trainer's optimizer state beside the adapter it just saved in `d` (d/train_state.pt), where it keeps one
    (`save_state`); its record: the file's name in `d`, sha256 and bytes."""
    save = getattr(trainer, "save_state", None)
    if not callable(save):
        return None
    info = save(d / "train_state.pt", run=folder.root)
    return {"file": "train_state.pt", "sha256": info["sha256"], "bytes": info["bytes"]}


def _drop_state(earlier: Path | None, keep: bool) -> None:
    """The optimizer state saved beside an earlier adapter, removed once a later one is written and recorded, unless
    every round's is kept (`keep`)."""
    if earlier is not None and not keep:
        (earlier / "train_state.pt").unlink(missing_ok=True)


def _train_rounds(folder: Folder, trainer, settings: Mapping[str, Any], *, rounds: int, lr: float,
                  schedule: Mapping[str, Any] | None, null: bool, soup_every: int | None, soup_form: str,
                  publish: Callable[[Path, Path], Mapping] | None, refusals: tuple[type[BaseException], ...],
                  marked: list[BaseException], overlap: bool, updates: int, keep_train_states: bool,
                  resumed: Mapping[str, Any] | None, live: _Live, log: Callable[[str], None]) -> list[dict]:
    init = folder.init
    if resumed is None:
        init.mkdir(parents=True, exist_ok=True)
        _record_run(folder, "training", settings)
        trainer.save(init / "adapter")
        kept = _save_state(trainer, init, folder)
        _write_json(init / "load.json", {**getattr(trainer, "seconds", {}), "init": getattr(trainer, "init", None),
                                         **({"train_state": kept} if kept else {})})
        (init / "TRAINED").touch()
        last_state = init if kept else None  # where the latest optimizer state was saved
        start = 0
    else:  # the rounds trained before, as their records say: what the schedule and the soup count
        start = int(resumed["round"])
        d = init if start == 0 else folder.round(start - 1)
        last_state = d if (d / "train_state.pt").exists() else None
    applied: list[bool] = ["skipped" not in _read_json(folder.round(n) / "step.json") for n in range(start)]
    out: list[dict] = []
    for r in range(start, rounds):
        live.check()
        d = folder.round(r)
        made = sum(applied)
        rate = lr if schedule is None else cosine_lr(made, int(schedule.get("rounds") or rounds), lr,
                                                     warmup=int(schedule.get("warmup", 0)),
                                                     floor=float(schedule.get("floor", 0.0)))
        update = trainer.begin(drop_zero=not null)
        parts = RoundParts(folder, r, overlap=overlap)
        gapped: list[Row] = []  # the rows the trainer's gap reads, kept where it is read
        held: list[list[Row]] = []  # the round's parts as they came, for its later updates
        for rows in parts:
            if null:
                for row in rows:
                    row.advantage = 0.0
            if r == 0 or null:
                gapped.extend(rows)
            if updates > 1:
                held.append(rows)
            update.add(rows)
        if parts.rollout is None:  # refused by the sampler, or stopped: nothing moves
            update.discard()
            if folder.failed is not None:
                log(f"round {r:03d}: not trained, {folder.failed.splitlines()[0]}")
            elif (folder.ended("sampling") or {}).get("ended") == "lost":
                log(f"round {r:03d}: not trained, the sampling side is lost (no heartbeat)")
            elif (folder.ended("sampling") or {}).get("ended") == "rounds":
                log(f"round {r:03d}: not trained, the sampling side ended after its rounds (done.json)")
            return out
        rollout = parts.rollout
        counts = dict(rollout.get("row_counts") or {})
        if null:
            counts["null"] = True
        rec: dict = {"round": r, "policy": rollout.get("policy"), "rows": update.rows}
        if r == 0 or null:
            rec["gap"] = trainer.gap(RoundRows(rows=gapped, counts=counts))
        try:
            rec.update(update.finish(lr=rate, counts=counts))
        except refusals as why:
            rec.update(lr=rate, refused=list(getattr(why, "failures", [str(why)])),
                       mismatch=getattr(why, "mismatch", None))
            _write_json(d / "step.json", rec)
            folder.refuse(d)
            marked.append(why)
            raise
        if updates > 1 and "skipped" not in rec:
            again = []
            for _ in range(updates - 1):
                more = trainer.begin(drop_zero=not null, gated=False)
                for rows in held:
                    more.add(rows)
                again.append(more.finish(lr=rate))
            rec["again"] = again
        applied.append("skipped" not in rec)
        rec["updates"] = sum(applied)
        trainer.save(d / "adapter")  # the same adapter when the round moved nothing
        kept = _save_state(trainer, d, folder)
        if kept:
            rec["train_state"] = kept
        rec.update(waited=round(parts.waited, 3), after_rolled=round(time.monotonic() - parts.rolled_at, 3))
        _write_json(d / "step.json", rec)
        (d / "TRAINED").touch()
        if kept:  # this round's state is written, recorded and trained: the one before it goes (`keep_train_states`)
            _drop_state(last_state, keep_train_states)  # after TRAINED, so a resume always finds the latest's
            last_state = d
        more = f", then loss {[a.get('loss') for a in rec['again']]}" if rec.get("again") else ""
        log(f"round {r:03d}: {update.rows} rows, lr {rate:.3g}, loss {rec.get('loss')}{more}, updates {rec['updates']}")
        out.append(rec)
    if soup_every is not None:
        picked_from = checkpoint_rounds(applied, soup_every)
        soup = folder.root / "soup"
        soup.mkdir(parents=True, exist_ok=True)
        if len(picked_from) < 3:
            info: dict = {"skipped": f"{len(picked_from)} rounds to pick from, fewer than three",
                          "rounds": picked_from}
        else:
            picks = soup_picks(picked_from)
            adapters = [folder.round(p) / "adapter" for p in picks]
            if soup_form == "served":
                from kilearn import peft

                published = [dict((publish or peft_publisher())(a, soup / "served" / f"{p:03d}"))
                             for a, p in zip(adapters, picks)]
                made = peft.soup([d["dir"] for d in published], SOUP_WEIGHTS, soup / "peft")
                written = {"digest": made["tensor_sha256"], "adapter": {"rank": published[0].get("rank")}}
            else:
                written = trainer.soup(adapters, SOUP_WEIGHTS, soup / "adapter", form=soup_form)
            info = {"rounds": list(picks), "steps": [sum(applied[: p + 1]) for p in picks],
                    "weights": list(SOUP_WEIGHTS), "form": soup_form, "digest": written.get("digest"),
                    "rank": (written.get("adapter") or {}).get("rank")}
        _write_json(soup / "soup.json", info)
    return out
