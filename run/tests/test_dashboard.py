"""The dashboard reads run folders and writes nothing; what a project chooses (the commits shown, the port) is
passed in (kilearn_run.run.dashboard)."""

import json
import time

import pytest

from kilearn_run.run import dashboard
from kilearn_run.run.folder import RunFolder

pytestmark = pytest.mark.t0


def make_run(root, name, *, control_of=None, finished=True, environment=None):
    folder = RunFolder.create(root / name, {
        "name": name, "recipe": {"name": "demo", "steps": 4, "backend": "torch:cpu", "params": {"kind": "full"},
                                 "precision": "fp32", "optimizer": {"lr": 1e-3}, "schedule": {"kind": "constant"},
                                 "batch": {"rows": 2, "seq_len": 8}},
        "recipe_digest": "a" * 64, "base": {"digest": "b" * 64, "architecture": "Tiny"}, "data": {"digest": "c" * 64},
        "backend": {"device_name": "test cpu", "device_type": "cpu", "total_memory_bytes": 8e9},
        "environment": environment if environment is not None else {"project_commit": "deadbeef",
                                                                     "kilearn_commit": "c0ffee", "python": "3.13.1"},
        "control": "shuffled_labels" if control_of else None, "control_of": control_of})
    folder.event("eval", step=0, split="test", mean=2.0, losses=[2.0, 2.0], items=2)
    for step in range(4):
        folder.metric(step=step, loss={"ce": 2.0 - 0.3 * step}, weight={"ce": 10}, grad_norm=1.0, lr=1e-3, tokens=16,
                      supervised_tokens=10, seconds=0.5, tokens_per_second=32.0, memory={"peak_rss_bytes": 1e9},
                      quarantined=[])
    folder.event("eval", step=4, split="test", mean=1.0, losses=[1.0, 1.0], items=2)
    folder.event("checkpoint", step=4, path=str(root / name / "checkpoints/final/artifact"), digest="d" * 64,
                 artifact_kind="checkpoint", final=True)
    if finished:
        folder.write_summary({"verdict": {"verdict": "CONVERGING"}, "text": "CONVERGING after 4 steps."})
        folder.set_status("finished", step=4)
    return folder


def test_collect_groups_a_run_with_its_control_and_downsamples_nothing_small(tmp_path):
    main = make_run(tmp_path, "main")
    make_run(tmp_path, "main-control", control_of=str(main.path))
    view = dashboard.collect([tmp_path])
    assert len(view["runs"]) == 2 and len(view["groups"]) == 1
    g = view["groups"][0]
    assert g["main"]["name"] == "main" and [c["name"] for c in g["controls"]] == ["main-control"]
    assert g["main"]["verdict"] == "CONVERGING" and g["main"]["series"]["loss"]["ce"][-1] == [3, 1.1]
    assert g["main"]["series"]["heldout"]["test"] == [[0, 2.0], [4, 1.0]]
    assert g["main"]["hardware"]["device"] == "test cpu" and g["main"]["checkpoints"][0]["final"]
    json.dumps(view)  # the page's data is JSON


@pytest.mark.parametrize("damaged", ("manifest.json", "status.json", "summary.json"))
def test_a_damaged_run_folder_is_shown_without_what_it_cannot_read_and_the_others_whole(tmp_path, damaged):
    make_run(tmp_path, "whole")
    make_run(tmp_path, "damaged")
    (tmp_path / "damaged" / damaged).write_bytes(b"{\xff not json")
    view = dashboard.collect([tmp_path])
    runs = {v["name"]: v for v in view["runs"]}
    assert set(runs) == {"whole", "damaged"} and runs["whole"]["verdict"] == "CONVERGING"
    assert runs["whole"]["base"]["architecture"] == "Tiny" and runs["whole"]["state"] == "finished"
    shown = runs["damaged"]
    assert {"manifest.json": shown["base"]["architecture"] is None, "status.json": shown["state"] == "unknown",
            "summary.json": shown["verdict"] is None}[damaged]
    assert "damaged" in dashboard.render_text(view) and "whole" in dashboard.render_table(view)


def test_a_running_run_without_a_recent_heartbeat_shows_no_progress(tmp_path):
    make_run(tmp_path, "live", finished=False)
    fresh = dashboard.collect([tmp_path])["runs"][0]
    assert fresh["state"] == "running" and fresh["stale"] is False
    later = dashboard.collect([tmp_path], now=time.time() + dashboard.STALE_S + 1)["runs"][0]
    assert later["stale"] is True
    text = dashboard.render_text(dashboard.collect([tmp_path], now=time.time() + dashboard.STALE_S + 1))
    assert "no progress" in text


def test_the_page_serves_its_html_and_json(tmp_path):
    import threading
    import urllib.error
    import urllib.request

    make_run(tmp_path, "served")
    server = dashboard.make_server([tmp_path], port=0, environment=["kilearn_commit"])
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        html = urllib.request.urlopen(f"http://127.0.0.1:{port}/").read().decode("utf-8")
        data = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/data.json").read().decode("utf-8"))
        assert "<title>Training runs</title>" in html and data["runs"][0]["name"] == "served"
        assert data["runs"][0]["environment"] == {"kilearn_commit": "c0ffee"}  # the keys it was given, and no other
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/elsewhere")
        assert error.value.code == 404
    finally:
        server.shutdown()
        server.server_close()


def test_the_projects_notes_are_in_the_view_read_again_each_time_and_say_when_they_cannot_be_read(tmp_path):
    make_run(tmp_path, "noted")
    notes = tmp_path / "notes.html"
    notes.write_text("<table><tr><td>Mac</td><td>94</td></tr></table>", encoding="utf-8")
    assert dashboard.collect([tmp_path])["notes"] is None  # no notes file, no notes
    assert dashboard.collect([tmp_path], notes=notes)["notes"] == {
        "path": str(notes), "html": "<table><tr><td>Mac</td><td>94</td></tr></table>"}
    notes.write_text("<p>edited</p>", encoding="utf-8")  # an edit shows at the next read, without a restart
    assert dashboard.collect([tmp_path], notes=notes)["notes"]["html"] == "<p>edited</p>"
    missing = dashboard.collect([tmp_path], notes=tmp_path / "gone.html")["notes"]
    assert set(missing) == {"path", "error"} and missing["error"].startswith("FileNotFoundError")
    notes.write_bytes(b"\xff\xfe not text")
    assert dashboard.collect([tmp_path], notes=notes)["notes"]["error"].startswith("UnicodeDecodeError")
    assert dashboard.collect([tmp_path], notes=notes)["runs"][0]["name"] == "noted"  # the runs show either way


def test_the_page_shows_the_notes_it_is_served_above_the_runs(tmp_path):
    import threading
    import urllib.request

    make_run(tmp_path, "served")
    notes = tmp_path / "notes.html"
    notes.write_text("<p>summary</p>", encoding="utf-8")
    server = dashboard.make_server([tmp_path], port=0, notes=notes)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        data = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/data.json").read().decode("utf-8"))
        assert data["notes"] == {"path": str(notes), "html": "<p>summary</p>"}
    finally:
        server.shutdown()
        server.server_close()
    page = dashboard.PAGE.read_text(encoding="utf-8")
    assert page.index('id="notes"') < page.index('id="groups"')  # above the runs
    assert "showNotes(data.notes);" in page and "el.innerHTML = notes.html" in page and "notes.error" in page


def test_the_page_answers_only_requests_for_this_machines_own_names(tmp_path):
    import http.client
    import threading

    make_run(tmp_path, "served")
    server = dashboard.make_server([tmp_path], port=0)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def status(host: str | None, path: str = "/data.json") -> int:
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        connection.putrequest("GET", path, skip_host=True)
        if host is not None:
            connection.putheader("Host", host)
        connection.endheaders()
        response = connection.getresponse()
        response.read()
        connection.close()
        return response.status

    try:
        for host in (f"127.0.0.1:{port}", f"localhost:{port}", "localhost", f"[::1]:{port}", "[::1]", f"LOCALHOST:{port}"):
            assert status(host) == 200, host
        # a page whose own name now points here (DNS rebinding) is refused, the page and its data alike
        for host in ("attacker.example", f"attacker.example:{port}", f"127.0.0.1.attacker.example:{port}", "", None):
            assert status(host) == 403 and status(host, "/") == 403, host
    finally:
        server.shutdown()
        server.server_close()


def test_a_task_probe_report_shows_its_task_line(tmp_path):
    folder = make_run(tmp_path, "probed")
    (folder.path / "probes").mkdir()
    (folder.path / "probes" / "gsm8k_exact_match.json").write_text(json.dumps({
        "C4": {"name": "gsm8k_exact_match", "before_mean": 0.6, "after_mean": 0.47,
               "difference": {"mean": -0.13, "ci95": [-0.215, -0.045], "pairs": 200}}}), encoding="utf-8")
    view = dashboard.collect([tmp_path])["runs"][0]
    assert view["probe"]["task"] == "REGRESSED" and view["probe"]["before"] == 0.6
    assert view["probe"]["draw"] is None  # the split's first items, as every probe before draws took them


def test_a_probe_drawn_by_a_stratum_says_so_in_the_table(tmp_path):
    folder = make_run(tmp_path, "drawn")
    (folder.path / "probes").mkdir()
    draw = {"kind": "stratified", "by": "subject", "seed": 0}
    (folder.path / "probes" / "math_exact_match.json").write_text(json.dumps({
        "setting": {"base_digest": "b" * 64, "draw": draw},
        "C4": {"name": "math_exact_match", "before_mean": 0.3, "after_mean": 0.4,
               "difference": {"mean": 0.1, "ci95": [0.02, 0.18], "pairs": 200}}}), encoding="utf-8")
    view = dashboard.collect([tmp_path])
    assert view["runs"][0]["probe"]["draw"] == draw
    row = next(line for line in dashboard.render_table(view).splitlines() if line.startswith("drawn"))
    assert "bare by subject" in row and "IMPROVED" in row


def test_the_table_puts_main_runs_side_by_side_and_filters_by_name(tmp_path):
    main = make_run(tmp_path, "20261110T000000Z-sweep-lr0.001")
    make_run(tmp_path, "20261110T000000Z-sweep-lr0.001-control", control_of=str(main.path))
    make_run(tmp_path, "20261110T010000Z-other", finished=False)
    lines = dashboard.render_table(dashboard.collect([tmp_path])).splitlines()
    assert lines[0].split()[:3] == ["run", "state", "steps"] and len(lines) == 3
    row = next(line for line in lines if line.startswith("sweep-lr0.001"))
    assert "2.0000" in row and "1.0000" in row and "0.50" in row and row.rstrip().endswith("CONVERGING")
    assert len(dashboard.render_table(dashboard.collect([tmp_path]), match="other").splitlines()) == 2


# --- what a project chooses ------------------------------------------------------------------------------------------

def test_by_default_the_view_shows_every_commit_in_the_environment_record_and_nothing_else(tmp_path):
    make_run(tmp_path, "plain")
    environment = dashboard.collect([tmp_path])["runs"][0]["environment"]
    assert environment == {"kilearn_commit": "c0ffee", "project_commit": "deadbeef"}  # not "python"
    assert list(environment) == ["kilearn_commit", "project_commit"]  # in one order, whatever the record's


def test_the_view_shows_the_environment_keys_it_is_given_in_their_order(tmp_path):
    make_run(tmp_path, "chosen")
    keys = ("project_commit", "kilearn_commit", "elsewhere_commit")
    environment = dashboard.collect([tmp_path], environment=keys)["runs"][0]["environment"]
    assert list(environment.items()) == [("project_commit", "deadbeef"), ("kilearn_commit", "c0ffee"),
                                         ("elsewhere_commit", None)]  # a key the record lacks shows as None
    assert dashboard.collect([tmp_path], environment=())["runs"][0]["environment"] == {}


def test_a_run_folder_without_an_environment_record_shows_none(tmp_path):
    make_run(tmp_path, "old", environment={})
    assert dashboard.collect([tmp_path])["runs"][0]["environment"] == {}
    assert dashboard.collect([tmp_path], environment=["kilearn_commit"])["runs"][0]["environment"] == {"kilearn_commit": None}


def test_the_page_has_no_project_of_its_own_in_it():
    """The page shows the commits the view holds, whatever their keys: none is written into it."""
    page = dashboard.PAGE.read_text(encoding="utf-8")
    assert "run.environment" in page and "_commit" in page  # it reads the view's record, by key
    assert "environment.kilearn_commit" not in page and "code / kilearn" not in page


def test_a_value_that_is_not_text_is_shown_as_its_json(tmp_path):
    """A project may show any key of the record; one that holds a mapping, a number or a flag reaches the page as
    text (the page cuts each value to its first characters), and a missing one as None."""
    make_run(tmp_path, "any", environment={"packages": {"kilearn": "1"}, "steps": 5, "dirty": False, "kilearn_commit": "c0"})
    environment = dashboard.collect([tmp_path], environment=["packages", "steps", "dirty", "kilearn_commit", "gone"])
    assert environment["runs"][0]["environment"] == {"packages": '{"kilearn": "1"}', "steps": "5", "dirty": "false",
                                                     "kilearn_commit": "c0", "gone": None}


def test_serving_on_port_0_prints_the_port_it_took(tmp_path, capsys, monkeypatch):
    """`--port 0` takes a free port: the address printed is the one the page is at, not port 0."""
    def stop(server):
        stop.port = server.server_address[1]
        raise KeyboardInterrupt  # Ctrl-C, at once

    monkeypatch.setattr(dashboard.ThreadingHTTPServer, "serve_forever", stop)
    dashboard.serve([tmp_path], 0)
    assert stop.port > 0 and f"http://127.0.0.1:{stop.port}/" in capsys.readouterr().out
