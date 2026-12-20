"""T0: the run folder (`kilearn_run.run.folder`): the one interface between a run and what reads it. Created once, a
metrics line and an event per record, whole-file status and summary, and a reader that never sees half a line."""

from __future__ import annotations

import datetime as dt
import json
import math

import pytest

from kilearn_run.run import RunFolder, find_runs, run_id
from kilearn_run.run import folder as rf

pytestmark = pytest.mark.t0


def test_a_run_folder_is_created_once_with_its_manifest_and_a_running_status(tmp_path):
    folder = RunFolder.create(tmp_path / "r", {"name": "r", "seed": 0})
    assert folder.manifest["name"] == "r" and folder.manifest["created"].endswith("Z")
    assert folder.status["state"] == "running" and folder.status["step"] == 0
    with pytest.raises(FileExistsError, match="immutable"):
        RunFolder.create(tmp_path / "r", {"name": "again"})
    assert RunFolder(tmp_path / "r").manifest["name"] == "r"  # the first manifest stands


def test_metrics_and_events_are_whole_lines_with_non_finite_numbers_as_null(tmp_path):
    folder = RunFolder.create(tmp_path / "r", {})
    folder.metric(step=0, loss={"ce": float("nan")}, grad_norm=float("inf"), lr=1e-3)
    folder.metric(step=1, loss={"ce": 2.5}, grad_norm=-math.inf, lr=1e-3)
    folder.event("checkpoint", step=1, path="ckpt", seconds=float("nan"))
    metrics = folder.metrics()
    assert metrics[0] == {"step": 0, "loss": {"ce": None}, "grad_norm": None, "lr": 1e-3}
    assert metrics[1]["grad_norm"] is None and metrics[1]["loss"] == {"ce": 2.5}
    (event,) = folder.events()
    assert event["kind"] == "checkpoint" and event["seconds"] is None and event["time"].endswith("Z")
    for line in (tmp_path / "r" / rf.METRICS).read_text(encoding="utf-8").splitlines():
        assert "NaN" not in line and "Infinity" not in line and json.loads(line)


def test_a_non_finite_number_inside_a_list_is_recorded_as_null_too(tmp_path):
    """An evaluation's per-item losses are a list: one that is not finite is null there, not a refused write that
    would end the run."""
    folder = RunFolder.create(tmp_path / "r", {})
    folder.event("eval", step=0, split="test", mean=float("nan"), losses=[1.0, float("nan"), -math.inf],
                 parts=({"a": [float("inf"), 2]}, 3))
    folder.metric(step=0, loss={"ce": [0.5, float("nan")]})
    (event,) = folder.events()
    assert event["mean"] is None and event["losses"] == [1.0, None, None] and event["parts"] == [{"a": [None, 2]}, 3]
    assert folder.metrics() == [{"step": 0, "loss": {"ce": [0.5, None]}}]


def test_a_reader_skips_a_line_still_being_written(tmp_path):
    folder = RunFolder.create(tmp_path / "r", {})
    folder.metric(step=0, loss=1.0)
    with (tmp_path / "r" / rf.METRICS).open("a", encoding="utf-8") as f:
        f.write('{"step": 1, "lo')  # the run is half way through its next line
    assert folder.metrics() == [{"step": 0, "loss": 1.0}]
    assert RunFolder(tmp_path / "missing").metrics() == []
    with (tmp_path / "r" / rf.METRICS).open("a", encoding="utf-8") as f:
        f.write('\n{"step": 2, "loss": 3.0}\n')  # a whole line after the broken one: the reader stops at the break
    assert folder.metrics() == [{"step": 0, "loss": 1.0}]


def test_status_takes_only_the_known_states(tmp_path):
    folder = RunFolder.create(tmp_path / "r", {})
    folder.heartbeat(7)
    assert folder.status["state"] == "running" and folder.status["step"] == 7
    folder.set_status("finished", step=9, detail="done")
    assert folder.status == {**folder.status, "state": "finished", "step": 9, "detail": "done"}
    with pytest.raises(ValueError, match="state must be one of"):
        folder.set_status("paused", step=9)
    assert not list((tmp_path / "r").glob("*.tmp"))  # written through a temporary name, which is gone


def test_a_whole_file_write_keeps_the_callers_format_and_never_leaves_part_of_a_file(tmp_path):
    """kilearn_run.files: each caller's json.dumps arguments and closing newline, through `<name>.tmp`; a value that
    cannot be written leaves the file as it was and no temporary file."""
    from kilearn_run.files import write_json, write_text

    data = {"b": 1.5, "a": [None, "é"]}
    target = tmp_path / "x.json"
    write_json(target, data, indent=1, sort_keys=True, newline=False)
    assert target.read_text(encoding="utf-8") == json.dumps(data, indent=1, sort_keys=True)
    write_json(target, data, default=float)
    assert target.read_text(encoding="utf-8") == json.dumps(data) + "\n"
    with pytest.raises(TypeError):
        write_json(target, {"x": object()})
    assert target.read_text(encoding="utf-8") == json.dumps(data) + "\n" and not list(tmp_path.glob("*.tmp"))
    assert write_text(tmp_path / "t.txt", "line\n").read_text(encoding="utf-8") == "line\n"


def test_a_summary_is_written_once_and_an_amendment_keeps_what_it_replaces(tmp_path):
    folder = RunFolder.create(tmp_path / "r", {})
    assert folder.summary is None
    with pytest.raises(FileNotFoundError, match="no summary to amend"):
        folder.amend_summary({"verdict": "x"}, reason="r")
    folder.write_summary({"verdict": "converged"})
    with pytest.raises(FileExistsError, match="written once"):
        folder.write_summary({"verdict": "again"})
    folder.amend_summary({"verdict": "not converged"}, reason="the control was read again")
    folder.amend_summary({"verdict": "converged"}, reason="third look")
    summary = folder.summary
    assert summary["verdict"] == "converged"
    assert [s["verdict"] for s in summary["supersedes"]] == ["not converged", "converged"]
    assert [s["reason"] for s in summary["supersedes"]] == ["third look", "the control was read again"]
    assert "supersedes" not in summary["supersedes"][0]  # one flat list, newest first


def test_runs_are_found_by_their_manifest_and_named_by_their_start(tmp_path):
    for name in ("b", "a", "deep/c"):
        RunFolder.create(tmp_path / "runs" / name, {"name": name})
    (tmp_path / "runs" / "not-a-run").mkdir()
    found = find_runs([tmp_path / "runs", tmp_path / "absent"])
    assert [f.manifest["name"] for f in found] == ["a", "b", "deep/c"]
    when = dt.datetime(2026, 12, 5, 22, 30, 1, tzinfo=dt.timezone.utc)
    assert run_id("tiny", when) == "20261205T223001Z-tiny"
