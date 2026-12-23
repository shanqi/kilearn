"""A round's rows in a rounds folder (`kilearn_run.rl.rounds`): the sampling side writes each group that trains as a
part of its round as soon as it settles, and the training side reads the parts as they land (`RoundParts`). Nothing
here imports torch; rows that carry routing are written and read with numpy.
"""

from __future__ import annotations

import dataclasses
import json
import os
import time
from pathlib import Path
from typing import Any, Sequence

from kilearn_run.rl.folder import Folder
from kilearn_run.stages.rows import Row

__all__ = ["RoundParts", "read_part", "read_rows", "read_tasks", "write_part", "write_rows"]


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
