"""The run folder (run/README.md, "The run folder"): the only interface between a run, the dashboard, the verdict and a person.

    runs/<run-id>/
      manifest.json   written before step 0, never overwritten
      metrics.jsonl   one line per optimizer step
      events.jsonl    evaluations, checkpoints, resumes, refusals, the verdict
      status.json     running | finished | failed | stopped, with a heartbeat
      summary.json    written once at the end; amended only with what it replaces kept inside
      checkpoints/    the runner's checkpoints
      probes/         task probe reports
      resumes/NNN/    what a stopped attempt wrote after the checkpoint a resume went on from (Runner.resume)

Runs are immutable like artifacts: a folder that exists is refused. Every text file is UTF-8 JSON; a line is written
whole and flushed, so a reader (the dashboard, on another machine) never sees half a record.
"""

from __future__ import annotations

import datetime as dt
import json
import math
from pathlib import Path
from typing import Any, Iterator

from kilearn_run.files import write_json

__all__ = ["RunFolder", "find_runs", "now_iso", "run_id"]


MANIFEST, METRICS, EVENTS = "manifest.json", "metrics.jsonl", "events.jsonl"
STATUS, SUMMARY = "status.json", "summary.json"
STATES = ("running", "finished", "failed", "stopped")


def now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def run_id(name: str, when: dt.datetime | None = None) -> str:
    when = when or dt.datetime.now(dt.timezone.utc)
    return f"{when.strftime('%Y%m%dT%H%M%SZ')}-{name}"


def _write_json(path: Path, data: Any) -> None:
    """Whole-file write through a temporary name, so a reader never sees a partial status."""
    write_json(path, data, indent=1, sort_keys=True, newline=False)


class RunFolder:
    """A run's folder, opened for writing by the runner, or for reading by anyone."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._metrics = None
        self._events = None

    # --- writing ---------------------------------------------------------------------------------------------------

    @classmethod
    def create(cls, path: str | Path, manifest: dict) -> "RunFolder":
        path = Path(path)
        if path.exists():
            raise FileExistsError(f"{path} exists; runs are immutable, choose a new run folder")
        path.mkdir(parents=True)
        folder = cls(path)
        _write_json(folder.path / MANIFEST, {**manifest, "created": now_iso()})
        folder.set_status("running", step=0)
        return folder

    def _append(self, name: str, record: dict) -> None:
        line = json.dumps(record, sort_keys=True, allow_nan=False) + "\n"
        with (self.path / name).open("a", encoding="utf-8") as f:
            f.write(line)
            f.flush()

    def metric(self, **record: Any) -> None:
        """One optimizer step's measurements. Non-finite numbers, at any depth, are recorded as null, never as NaN
        text."""
        self._append(METRICS, _finite(record))

    def event(self, kind: str, **data: Any) -> None:
        """One event. Non-finite numbers, at any depth, are recorded as null."""
        self._append(EVENTS, {"time": now_iso(), "kind": kind, **_finite(data)})

    def set_status(self, state: str, *, step: int, detail: str | None = None) -> None:
        if state not in STATES:
            raise ValueError(f"state must be one of {STATES}, got {state!r}")
        _write_json(self.path / STATUS, {"state": state, "step": step, "heartbeat": now_iso(), "detail": detail})

    def heartbeat(self, step: int) -> None:
        self.set_status("running", step=step)

    def write_summary(self, summary: dict) -> None:
        target = self.path / SUMMARY
        if target.exists():
            raise FileExistsError(f"{target} exists; a summary is written once")
        _write_json(target, {**summary, "written": now_iso()})

    def amend_summary(self, summary: dict, *, reason: str) -> None:
        """Replace the summary and keep what it replaces inside the new one: a judgement made again is a record too."""
        previous = self.summary
        if previous is None:
            raise FileNotFoundError(f"{self.path} has no summary to amend")
        earlier = previous.pop("supersedes", [])
        _write_json(self.path / SUMMARY, {**summary, "written": now_iso(),
                                          "supersedes": [{**previous, "reason": reason}, *earlier]})

    # --- reading ---------------------------------------------------------------------------------------------------

    @property
    def manifest(self) -> dict:
        return json.loads((self.path / MANIFEST).read_text(encoding="utf-8"))

    @property
    def status(self) -> dict:
        return json.loads((self.path / STATUS).read_text(encoding="utf-8"))

    @property
    def summary(self) -> dict | None:
        target = self.path / SUMMARY
        return json.loads(target.read_text(encoding="utf-8")) if target.exists() else None

    def metrics(self) -> list[dict]:
        return list(_read_jsonl(self.path / METRICS))

    def events(self) -> list[dict]:
        return list(_read_jsonl(self.path / EVENTS))


def _read_jsonl(path: Path) -> Iterator[dict]:
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                return  # a line still being written by the run; the next read sees it whole


def _finite(value: Any) -> Any:
    """`value` with every non-finite float in it, at any depth of dicts, lists and tuples, as None (JSON's null): an
    evaluation's per-item losses are a list."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(v) for v in value]
    return value


def find_runs(roots: list[Path]) -> list[RunFolder]:
    """Every run folder under the given roots: a directory holding a manifest.json."""
    found = []
    for root in roots:
        if not root.exists():
            continue
        for manifest in sorted(root.rglob(MANIFEST)):
            found.append(RunFolder(manifest.parent))
    return found
