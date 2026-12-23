"""The sampling side of an RL run (`kilearn_run.rl.rounds`): `Rollouts` serves each round's adapter, collects the
round's groups against it and writes their rows. What turns the trainer's adapter into what the server loads (the
publish step: `tensor_digest`, `peft_publisher`, the default copy) is in `kilearn_run.rl.rounds`, where a run's
record names it.

The sampling side imports no torch, and serving each round's adapter with the default publish (a copy, its digest
read by kilearn.tensorfile) loads none either; `peft_publisher` exports with kilearn.peft, which does.
"""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping

from kilearn_run.rl.folder import Folder, _held, _Live, _now, _read_json, _starts_empty, _write_json
from kilearn_run.rl.groups import GroupSampler, StepTries, described
from kilearn_run.rl.parts import read_tasks, write_part
from kilearn_run.rl.resume import (_differ, _environment, _plain, _record_run, _resume_dir, _settings, _unclaimed,
                                   _wait_trained)
from kilearn_run.rl.rounds import _copy_published
from kilearn_run.serve import Policy
from kilearn_run.serve.vllm import Server, step_name

__all__ = ["Rollouts"]


class Rollouts:
    """The sampling side (`rl.rounds`). `server` serves the policy; it was started with the start adapter as
    `name`, and each round's adapter is served as `step_name(name, index)`. `publish(adapter_dir, out_dir)` turns the
    trainer's adapter into what the server loads (its tensor names, dtype, format) and returns at least {"dir",
    "digest"}; the default copies it. `sampling` is the policy's sampling settings (what a training call sends and its
    rows are checked against). `probe(server, name)`, when given, runs once on round 0's policy and its result is
    written to init/probe.json (kilearn_run.serve.vllm.probe_logprobs, for one). `startup`, when given, is what the
    server was started with as `kilearn_run.serve.vllm.check_startup` read it (whoever started the server checks it):
    init/run.json records it, as plain data, beside what the server says it is (its `info()`). Served copies go to
    `served_dir`; the last `keep` stay. `reset_cache` empties the server's prefix cache at every swap (needed when routing is replayed:
    a cached prefix's routing is the old adapter's)."""

    def __init__(self, folder: Folder, sampler: GroupSampler, server: Server, *, name: str, served_dir: str | Path,
                 sampling: Mapping[str, Any] | None = None, publish: Callable[[Path, Path], Mapping] | None = None,
                 probe: Callable[[Server, str], Any] | None = None, startup: Mapping[str, Any] | None = None,
                 reset_cache: bool = False, keep: int = 2, keep_episodes: int | None = None, api_key: str | None = None,
                 timeout: float = 600.0, log: Callable[[str], None] = print):
        if keep_episodes is not None and keep_episodes < 1:
            raise ValueError(f"keep_episodes is None or at least 1, got {keep_episodes!r}")
        try:
            self.startup = None if startup is None else _plain(startup)
        except (TypeError, ValueError):
            raise ValueError(f"startup is check_startup's record, plain data; got {startup!r}") from None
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

    def _ran(self) -> dict[str, Any]:
        """What this side runs on, as plain data (init/run.json, and a resume's resumes/NNN/sampling.json): its software
        (`kilearn_run.site.environment()`) and the server: what it says it is (`info()`, where it has one: what it says
        and nothing of its address or key; never a reason to stop) and what it was started with (`startup`)."""
        info = getattr(self.server, "info", None)
        return {"environment": _environment(),
                "server": {"info": info() if callable(info) else None, "startup": self.startup}}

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

    def roll(self, r: int, *, stop: threading.Event | None = None) -> tuple[dict[str, Any], StepTries]:
        """Collect round `r` (step r + 1) against the served policy and write it (`rl.rounds`): each group that
        trains as a part as soon as it settles, then the round's records and ROLLED. `stop`, once set, ends the
        round where it is (`GroupSampler.collect`: no try starts and no group settles after it; the tries running
        are waited for): nothing more is written, no records and no ROLLED, and the record returned says
        "stopped"."""
        d = self.folder.round(r)
        d.mkdir(parents=True, exist_ok=True)
        _write_json(d / "served.json", self.served)
        parts: list[str] = []

        def landed(group) -> None:  # the training side starts on it at once
            write_part(d, len(parts), group.rows)
            parts.append(group.task)

        tries = self.sampler.collect(r + 1, self.policy(), stop=stop, on_group=landed)
        if tries.stopped:
            return {"round": r, "step": r + 1, "stopped": True, "groups": len(tries.groups), "parts": len(parts),
                    "seconds": tries.seconds}, tries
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
        round's record (the rounds this call rolled). At STOP or FAILED it stops at once, in the middle of a round
        too: a thread looks for them at every poll while a round is rolled, and the round ends where it is (`roll`'s
        `stop`), not rolled; a resume rolls it again. An error that ends this side writes FAILED and STOP
        (Folder.fail) before it goes on, so the training side stops at once; however it ends, it writes ENDED.sampling
        (Folder.mark_ended), then takes its heartbeat away. After all its rounds it STOPs the run too, so a training
        side asked for more stops at once. One asked for fewer ends first: this side then stops, as at STOP, and
        done.json says "training ended". A folder that holds sampling records already is refused,
        unless `resume` (`rl.rounds`): then this side waits for the training side's resume and goes on from it.
        The sampling settings go into init/run.json once round 0's adapter is there, with what this side runs on, never
        compared: its software (under "environment", "sampling") and the server ("server": `info()` and `startup`).
        A resume records its own, which may differ, in resumes/NNN/sampling.json.
        Before it writes anything this side holds its heartbeat, ALIVE.sampling, beaten from a thread (Folder): a
        second process for the sampling side of one folder is refused (RuntimeError) while the first beats. The same
        thread looks at the training side's heartbeat. When the trainer this side runs with is lost (killed without
        a word: its heartbeat has not changed for the folder's `stale` seconds), it is marked ended, "lost", and the
        run STOPs. This side then stops at once, as at FAILED, and done.json says "training lost". A sampling side
        whose own heartbeat another process has taken stops at once too, in the middle of a round, and writes
        nothing more."""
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
            differ = _differ(held, _plain({**self.settings(), "rounds": rounds}), "sampling")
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
        ran = self._ran()  # before the heartbeat: an error here writes nothing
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
                        json.dump({"round": record["round"], "rolled": record["rolled"], "time": _now(), **ran}, f,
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
        A server that kept running may also hold round r + 1's adapter, served at its SAVED marker by a run that ended
        before it was trained (the resume set it aside): its name goes too. Where the earlier run ended before it
        recorded serving round r's, it is served as `serve` would have served it, and recorded."""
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
        if callable(unload):  # what a server that kept running may still hold: the start, the policy served before,
            # and the next round's adapter, served at its SAVED marker before the run ended with it untrained
            held = {self.name, step_name(self.name, r + 2), *([unchanged["name"]] if unchanged is not None else [])}
            for name in sorted(held - {record["name"]}):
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
            _record_run(self.folder, "sampling", {**self.settings(), "rounds": rounds}, self._ran())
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
                with _stopping(self.folder, live) as stop:
                    rec, tries = self.roll(r, stop=stop)
                if tries.stopped:
                    live.check()  # a side another process holds now writes nothing more
                    self.log(f"round {r:03d}: stopped midway (groups settled: {rec['groups']}, parts written: "
                             f"{rec['parts']}); not rolled")
                    ended = self._ended()
                    break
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


@contextmanager
def _stopping(folder: Folder, live: _Live) -> Iterator[threading.Event]:
    """An Event set once this side must stop where it is (`Rollouts.roll`'s `stop`): the run is stopped (STOP or
    FAILED), or this side's heartbeat is no longer this process's (`_Live`). A thread of its own looks at every poll
    of the folder while the block runs."""
    stop, done = threading.Event(), threading.Event()

    def look() -> None:
        while not done.wait(folder.poll):
            try:
                if live.taken or folder.stopped:
                    stop.set()
                    return
            except OSError:  # a file system that fails a look: the next one tries again
                pass

    thread = threading.Thread(target=look, name="rounds-sampling-stop", daemon=True)
    thread.start()
    try:
        yield stop
    finally:
        done.set()
        thread.join()
