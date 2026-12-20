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
    init/train_state.pt, NNN/train_state.pt       training: the optimizer's state beside the adapter, saved with it
                                                  after the round's last update, where the trainer keeps one
                                                  (RLTrainer.save_state), hashed in load.json and step.json
                                                  ("train_state"); the latest round's only, unless
                                                  train_rounds(keep_train_states=True)
    NNN/REFUSED, STOP                             either: the round was refused, the run ends
    FAILED, STOP                                  either: that side died (which side, its error, its traceback); the
                                                  other stops at once rather than wait out the folder's timeout
    soup/adapter or soup/peft, soup/soup.json     training: the late/mid/early soup, when asked
    done.json                                     sampling: how the run ended

Each side starts in a rounds folder that holds none of its own records (an earlier run's rounds): either refuses
one that does with FileExistsError, before it writes anything. Resuming a run in its folder is not implemented
(resume=True raises NotImplementedError when there is something to resume).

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
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from kilearn_run.rl.groups import GroupSampler, StepTries, described
from kilearn_run.serve import Policy
from kilearn_run.serve.vllm import Server, step_name
from kilearn_run.stages.rows import RoundRows, Row

__all__ = ["Folder", "RoundParts", "Rollouts", "SOUP_WEIGHTS", "checkpoint_rounds", "cosine_lr", "peft_publisher",
           "read_part", "read_rows", "read_tasks", "soup_picks", "tensor_digest", "train_rounds", "write_part",
           "write_rows"]

SOUP_WEIGHTS = (0.50, 0.35, 0.15)  # late, mid, early


# ------------------------------------------------------------------------------------------------------------ folder


class Folder:
    """A rounds folder's paths and markers. `poll` is how often a side looks for what the other writes; `timeout` how
    long it waits for something new before it gives up (TimeoutError). A side that sees STOP or FAILED stops at once."""

    def __init__(self, root: str | Path, *, poll: float = 1.0, timeout: float = 7200.0):
        self.root, self.poll, self.timeout = Path(root), float(poll), float(timeout)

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
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, sort_keys=True, default=float) + "\n", encoding="utf-8")
    tmp.replace(path)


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


def _starts_empty(folder: Folder, side: str, resume: bool) -> None:
    """Refuse a rounds folder that holds `side`'s records already: FileExistsError, or with `resume`,
    NotImplementedError. Nothing is written either way, so a folder another run is using is left alone."""
    held = _held(folder, side)
    if not held:
        return
    what = ", ".join(held[:4]) + (f" and {len(held) - 4} more" if len(held) > 4 else "")
    if resume:
        raise NotImplementedError(f"{folder.root} holds an earlier run's {side} records ({what}); resuming a run in "
                                  "its rounds folder is not implemented: start a new rounds folder")
    raise FileExistsError(f"{folder.root} already holds {side} records ({what}): a run starts in a rounds folder of "
                          "its own (resuming one, resume=True, is not implemented)")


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
        round's record. An error that ends this side writes FAILED and STOP (Folder.fail) before it goes on, so the
        training side stops at once. A folder that holds sampling records already is refused (module docstring;
        `resume`). The sampling settings go into init/run.json once round 0's adapter is there."""
        _starts_empty(self.folder, "sampling", resume)
        try:
            return self._run(rounds)
        except BaseException as error:
            self.folder.fail("sampling", error)
            raise

    def _ended(self) -> str:
        """Why a stopped run ended, for done.json: "stop", or the side that failed."""
        failed = self.folder.failed
        if failed is None:
            return "stop"
        self.log(f"the run stopped: {failed.splitlines()[0]}")
        return f"{failed.split(':', 1)[0]} failed"

    def _run(self, rounds: int) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        init = self.folder.init
        if self.folder.wait(init / "TRAINED") is None:
            return out
        _record_run(self.folder, "sampling", {**self.settings(), "rounds": rounds})
        self.serve(init / "adapter", 0)
        if self.probe is not None:
            _write_json(init / "probe.json", self.probe(self.server, self.served["name"]))
        _write_json(init / "served.json", self.served)
        ended = "rounds"
        for r in range(rounds):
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
            got = self.folder.wait(self.folder.round(r) / "TRAINED", self.folder.round(r) / "REFUSED")
            if got is None or got.name == "REFUSED":
                ended = self._ended() if got is None else f"round {r} refused"
                break
            _write_json(self.folder.round(r) / "next.json", self.serve(self.folder.round(r) / "adapter", r + 1))
        _write_json(self.folder.root / "done.json", {"rounds": len(out), "ended": ended, "served": self.served})
        return out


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
    stops at once; when the sampling side stops or dies first, this side returns the rounds it trained.
    A folder that holds training records already is refused (module docstring; `resume`). The training settings (these
    and the trainer's `settings()`) go into init/run.json before round 0's adapter is saved.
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
    _starts_empty(folder, "training", resume)
    marked: list[BaseException] = []  # a refusal this side marked REFUSED: the run ended, nothing died
    try:
        return _train_rounds(folder, trainer, rounds=rounds, lr=lr, schedule=schedule, null=null,
                             soup_every=soup_every, soup_form=soup_form, publish=publish, refusals=refusals,
                             marked=marked, overlap=overlap, updates=updates, keep_train_states=keep_train_states,
                             log=log)
    except BaseException as error:
        if not any(error is m for m in marked):
            folder.fail("training", error)
        raise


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


def _train_rounds(folder: Folder, trainer, *, rounds: int, lr: float, schedule: Mapping[str, Any] | None,
                  null: bool, soup_every: int | None, soup_form: str, publish: Callable[[Path, Path], Mapping] | None,
                  refusals: tuple[type[BaseException], ...], marked: list[BaseException], overlap: bool,
                  updates: int, keep_train_states: bool, log: Callable[[str], None]) -> list[dict]:
    init = folder.init
    init.mkdir(parents=True, exist_ok=True)
    _record_run(folder, "training", {
        "rounds": rounds, "lr": lr, "schedule": None if schedule is None else dict(schedule), "null": null,
        "soup_every": soup_every, "soup_form": soup_form, "overlap": overlap, "updates": updates,
        "publish": None if publish is None else described(publish), "refused": [described(t) for t in refusals],
        "keep_train_states": keep_train_states, "trainer": _settings(trainer)})
    trainer.save(init / "adapter")
    kept = _save_state(trainer, init, folder)
    _write_json(init / "load.json", {**getattr(trainer, "seconds", {}), "init": getattr(trainer, "init", None),
                                     **({"train_state": kept} if kept else {})})
    (init / "TRAINED").touch()
    last_state = init if kept else None  # where the latest optimizer state was saved
    applied: list[bool] = []
    out: list[dict] = []
    for r in range(rounds):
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
        if kept:  # this round's state is written and recorded: the one before it goes (`keep_train_states`)
            _drop_state(last_state, keep_train_states)
            last_state = d
        (d / "TRAINED").touch()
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
