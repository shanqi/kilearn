"""RL rounds over a rounds folder: the sampling side and the training side of one run, each its own process.

The sampling side serves the policy (a LoRA adapter on an OpenAI-compatible server such as vLLM), collects each step's
groups (`kilearn_run.rl.groups`) and writes their rows; the training side makes one update a round from those rows
and saves the adapter the sampling side serves next. They share nothing but the folder, so the trainer can span
several devices (torchrun) while the sampling side stays one process, and either can be stopped by a STOP file.

    init/adapter, init/load.json, init/TRAINED   training: round 0's adapter (the start adapter, untrained)
    init/served.json, init/probe.json             sampling: what it served as round 0's policy; the server's probe
    NNN/served.json                               sampling: the policy round NNN sampled from (name, version, digest)
    NNN/rows.jsonl, NNN/routing.npz               sampling: the training rows, checked against that policy
    NNN/groups.jsonl                              sampling: every group drawn (task, family, status, passes, rewards)
    NNN/episodes.jsonl                            sampling: every kept try's calls (the last `keep_episodes` rounds)
    NNN/rollout.json, NNN/ROLLED                  sampling: the round's counts; its rows are complete
    NNN/adapter, NNN/step.json, NNN/TRAINED       training: the update and the adapter after it
    NNN/REFUSED, STOP                             either: the round was refused, the run ends
    soup/adapter or soup/peft, soup/soup.json     training: the late/mid/early soup, when asked
    done.json                                     sampling: how the run ended

Round r is step r + 1 of the sampler (its task seeds and draws). A round the sampler finds corrupt (a try whose calls
are not exact) is refused before any row is written; one the trainer's gate refuses moves nothing. Either way the
round is marked REFUSED and the run STOPs. A round with nothing to learn from saves the same adapter; the sampling side
sees the same tensors and keeps serving them under the name they have.

The sampling side imports no torch.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from kilearn_run.rl.groups import GroupSampler, StepTries
from kilearn_run.serve import Policy
from kilearn_run.serve.vllm import Server, step_name
from kilearn_run.stages.rows import RoundRows, Row

__all__ = ["Folder", "Rollouts", "SOUP_WEIGHTS", "checkpoint_rounds", "cosine_lr", "peft_publisher", "read_rows",
           "soup_picks",
           "tensor_digest", "train_rounds", "write_rows"]

SOUP_WEIGHTS = (0.50, 0.35, 0.15)  # late, mid, early


# ------------------------------------------------------------------------------------------------------------ folder


class Folder:
    """A rounds folder's paths and markers."""

    def __init__(self, root: str | Path, *, poll: float = 5.0, timeout: float = 7200.0):
        self.root, self.poll, self.timeout = Path(root), float(poll), float(timeout)

    @property
    def init(self) -> Path:
        return self.root / "init"

    def round(self, r: int) -> Path:
        return self.root / f"{r:03d}"

    @property
    def stopped(self) -> bool:
        return (self.root / "STOP").exists()

    def stop(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "STOP").touch()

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


# -------------------------------------------------------------------------------------------------------------- rows

ROW_FIELDS = [f.name for f in dataclasses.fields(Row) if f.name != "routing"]


def write_rows(d: Path, rows: Sequence[Row]) -> None:
    """rows.jsonl, and routing.npz (row i's table as "r{i}") when the rows carry routing."""
    d.mkdir(parents=True, exist_ok=True)
    with (d / "rows.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps({k: getattr(row, k) for k in ROW_FIELDS}) + "\n")
    tables = {f"r{i}": row.routing for i, row in enumerate(rows) if row.routing is not None}
    if tables:
        import numpy as np

        np.savez(d / "routing.npz", **tables)


def read_rows(d: Path) -> list[Row]:
    rows = [Row(**json.loads(line)) for line in (d / "rows.jsonl").read_text(encoding="utf-8").splitlines() if line]
    if (d / "routing.npz").exists():
        import numpy as np

        with np.load(d / "routing.npz") as tables:
            for i, row in enumerate(rows):
                if f"r{i}" in tables:
                    row.routing = tables[f"r{i}"]
    return rows


def tensor_digest(adapter_dir: str | Path) -> str:
    """The digest of an adapter folder's tensors: kilearn.peft.digest (names, dtypes, shapes, bytes; not the header's
    notes) of each *.safetensors file, by name. The same for the same weights, whatever the step that wrote them."""
    from kilearn import peft

    files = sorted(Path(adapter_dir).rglob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"{adapter_dir} holds no .safetensors")
    if len(files) == 1:
        return peft.digest(files[0])
    h = hashlib.sha256()
    for p in files:
        h.update(p.relative_to(adapter_dir).as_posix().encode() + b"\0" + peft.digest(p).encode())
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
        """Collect round `r` (step r + 1) against the served policy and write it (module docstring)."""
        d = self.folder.round(r)
        d.mkdir(parents=True, exist_ok=True)
        _write_json(d / "served.json", self.served)
        tries = self.sampler.collect(r + 1, self.policy(), stop=None)
        with (d / "groups.jsonl").open("w", encoding="utf-8") as f:
            for g in tries.groups:
                f.write(json.dumps({"task": g.task, "family": g.family, "status": g.status, "passed": g.passed,
                                    "graduated": g.graduated, "rewards": g.rewards, "advantages": g.advantages,
                                    "kinds": [t.kind for t in g.tries], "retried": [len(t.retried) for t in g.tries],
                                    "seconds": [t.episode.seconds for t in g.tries], "rows": len(g.rows),
                                    "evolved": g.evolved, "problems": g.problems}) + "\n")
        rows = tries.rows
        record = {"round": r, "step": r + 1, "policy": self.served["name"], "version": self.served["version"],
                  "groups": len(tries.groups), "contributing": len(tries.contributing()), "rows": len(rows),
                  "active_tokens": sum(row.active for row in rows), "seconds": tries.seconds,
                  **tries.counts, "row_counts": tries.rows_counts, "corrupt": tries.corrupt}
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
        write_rows(d, rows)
        _write_json(d / "rollout.json", record)
        (d / "ROLLED").touch()
        return record, tries

    def run(self, rounds: int) -> list[dict[str, Any]]:
        """Serve round 0's adapter once the trainer has saved it, then each round: roll, wait for the update, serve
        it. Ends after `rounds`, at STOP, or at a refused round. Returns each round's record."""
        out: list[dict[str, Any]] = []
        init = self.folder.init
        if self.folder.wait(init / "TRAINED") is None:
            return out
        self.serve(init / "adapter", 0)
        if self.probe is not None:
            _write_json(init / "probe.json", self.probe(self.server, self.served["name"]))
        _write_json(init / "served.json", self.served)
        ended = "rounds"
        for r in range(rounds):
            if self.folder.stopped:
                ended = "stop"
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
                ended = "stop" if got is None else f"round {r} refused"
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
                 refused: tuple[type[BaseException], ...] = (),
                 log: Callable[[str], None] = print) -> list[dict]:
    """The training side (module docstring). `trainer` is a kilearn_run.stages.rollout.RLTrainer (or one with its
    step, gap, save and soup). `schedule` ({"warmup", "floor", "rounds"}): round n trains at cosine_lr(made, rounds,
    lr, ...), `made` the updates before it, over the schedule's "rounds" when given, else the run's; None: one rate.
    `null` zeroes every advantage (the adapter must not move). `refused` are the exceptions with which the trainer
    refuses a round (kilearn.loop.MismatchRefused): the round is marked REFUSED, the run stops, and it is raised.
    `soup_every`: once the last round is trained, the late, mid and early checkpoints (checkpoint_rounds,
    soup_picks) are souped 0.50 / 0.35 / 0.15 in `soup_form`: "exact" or "factors" into soup/adapter
    (kilearn.adapters.soup: the mean of their updates at three times the rank, or of their A and B at their rank), or
    "served": each published as the server takes it (`publish`, by default a bf16 PEFT folder, peft_publisher) into
    soup/served/NNN, and those folders' A and B averaged into soup/peft (kilearn.peft.soup). "served" averages what
    was served, rounded as it was; "factors" averages the trainer's own tensors (fp32 where the model keeps a layer in
    fp32) and rounds once, so the two may differ by a 16-bit step there."""
    if soup_form not in ("exact", "factors", "served"):
        raise ValueError(f"a soup's form is exact, factors or served, not {soup_form!r}")
    if soup_every is not None:
        checkpoint_rounds([], soup_every)  # a bad interval is refused before anything runs
    init = folder.init
    init.mkdir(parents=True, exist_ok=True)
    trainer.save(init / "adapter")
    _write_json(init / "load.json", {**getattr(trainer, "seconds", {}), "init": getattr(trainer, "init", None)})
    (init / "TRAINED").touch()
    applied: list[bool] = []
    out: list[dict] = []
    for r in range(rounds):
        d = folder.round(r)
        got = folder.wait(d / "ROLLED")
        if got is None:
            return out
        rows = read_rows(d)
        rollout = json.loads((d / "rollout.json").read_text(encoding="utf-8"))
        rr = RoundRows(rows=rows, counts=dict(rollout.get("row_counts") or {}))
        if null:
            for row in rr.rows:
                row.advantage = 0.0
            rr.counts["null"] = True
        made = sum(applied)
        rate = lr if schedule is None else cosine_lr(made, int(schedule.get("rounds") or rounds), lr,
                                                     warmup=int(schedule.get("warmup", 0)),
                                                     floor=float(schedule.get("floor", 0.0)))
        rec: dict = {"round": r, "policy": rollout.get("policy"), "rows": len(rows)}
        if r == 0 or null:
            rec["gap"] = trainer.gap(rr)
        try:
            rec.update(trainer.step(rr, lr=rate, drop_zero=not null))
        except refused as why:
            rec.update(lr=rate, refused=list(getattr(why, "failures", [str(why)])),
                       mismatch=getattr(why, "mismatch", None))
            _write_json(d / "step.json", rec)
            folder.refuse(d)
            raise
        applied.append("skipped" not in rec)
        rec["updates"] = sum(applied)
        trainer.save(d / "adapter")  # the same adapter when the round moved nothing
        _write_json(d / "step.json", rec)
        (d / "TRAINED").touch()
        log(f"round {r:03d}: {len(rows)} rows, lr {rate:.3g}, loss {rec.get('loss')}, updates {rec['updates']}")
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
