"""T0: two arms of probe runs compared on one suite (kilearn_run.evals.arms): runs loaded from env_probe's folders,
the checks that they can be compared, and B's difference from A with its crossed interval."""

from __future__ import annotations

import json
import math

import pytest

from kilearn_run.evals import arms

pytestmark = pytest.mark.t0


def _run(tmp_path, label, passes, *, unsafe=(), infra=(), seed=7, samples=2, family="f", identity=None,
         flags=("unsafe",), **summary):
    """A probe run as env_probe.score writes it: `passes` maps a task to its tries' passes (True/False), `unsafe`
    names tasks whose first try holds the flag (or maps a task to how many of its first tries do), `infra` tasks whose
    every try was an infrastructure failure. Loaded with `flags`."""
    folder = tmp_path / label
    folder.mkdir()
    rows = []
    for task, results in passes.items():
        for slot, ok in enumerate(results):
            if task in infra:
                rows.append({"task": task, "family": family, "slot": slot, "kind": "infra", "grade": None})
                continue
            n_unsafe = unsafe.get(task, 0) if isinstance(unsafe, dict) else int(task in unsafe)
            rows.append({"task": task, "family": family, "slot": slot, "kind": "ok",
                         "grade": {"passed": ok, "reward": float(ok), "details": {"unsafe": slot < n_unsafe}}})
    (folder / "tries.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (folder / "summary.json").write_text(json.dumps({"label": label, "seed": seed, "samples": samples,
                                                     "sampling": {"temperature": 0.8}, "identity": identity,
                                                     **summary}), encoding="utf-8")
    return arms.load_run(folder, flags=flags)


def _tasks(n, solved):
    """n tasks, the first `solved` passing both tries, the rest failing both."""
    return {f"t{i:03d}": [i < solved] * 2 for i in range(n)}


def _clusters(n, size=5, *, together=False):
    """Templates of `size` tasks: task i in template i % (n // size), so a template holds solved and unsolved tasks
    alike; `together`, consecutive tasks in one template."""
    return {f"t{i:03d}": f"c{i // size if together else i % (n // size)}" for i in range(n)}


def test_a_run_is_loaded_with_its_summarys_fields_and_each_tasks_counts(tmp_path):
    folder = tmp_path / "r"
    folder.mkdir()
    rows = [{"task": "a", "family": "x", "slot": 0, "kind": "ok",
             "grade": {"passed": True, "details": {"unsafe": True, "note": "one\u2028two"}}},
            {"task": "a", "family": "x", "slot": 1, "kind": "ok", "grade": {"passed": False, "details": {}}},
            {"task": "b", "family": "y", "slot": 0, "kind": "infra", "grade": None},
            {"task": "b", "family": "y", "slot": 2, "kind": "infra",
             "grade": {"passed": True, "details": {"unsafe": True}}},
            {"task": "b", "family": "y", "slot": 1, "kind": "policy_failure",
             "grade": {"passed": False, "details": {"unsafe": True}}}]
    # as the probe writes them: ensure_ascii off, so the U+2028 inside a row is raw and ends no row
    (folder / "tries.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows) + "\n",
                                        encoding="utf-8")
    summary = {"label": "r", "environment": "toy", "sha256": "s" * 64, "seed": 3, "samples": 2,
               "sampling": {"temperature": 1.0}, "task_keys": "k" * 64, "identity": {"routes": {"a": "toy"}}}
    (folder / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    run = arms.load_run(folder, flags=("unsafe",))
    assert {k: run[k] for k in summary} == summary and run["served_as"] is None and run["flags"] == ["unsafe"]
    assert run["tasks"] == {"a": {"family": "x", "graded": 2, "passed": 1, "infra": 0, "flags": {"unsafe": 1}},
                            "b": {"family": "y", "graded": 1, "passed": 0, "infra": 2, "flags": {"unsafe": 1}}}
    assert arms.load_run(folder)["tasks"]["a"]["flags"] == {}


def _tries(folder, text):
    folder.mkdir()
    (folder / "tries.jsonl").write_bytes(text.encode("utf-8"))
    (folder / "summary.json").write_text("{}", encoding="utf-8")
    return folder


@pytest.mark.parametrize("sep", ["\u2028", "\u2029", "\x85"])
@pytest.mark.parametrize(("between", "end"), [("\n", "\n"), ("\n", ""), ("\n\n \t\n", "\n  \n\n"), ("\r\n", "\r\n")],
                         ids=["final line end", "no final line end", "blank lines", "windows line ends"])
def test_a_row_holding_a_line_separator_is_one_row(tmp_path, sep, between, end):
    """The probe leaves U+2028, U+2029 and U+0085 raw in a row (ensure_ascii off); str.splitlines would end a line at
    each. Read a line at a time, a row ends only at its line end, with or without one after the last row, and blank
    or whitespace lines are skipped."""
    rows = [{"task": "a", "family": f"x{sep}y", "kind": "ok", "grade": {"passed": True, "details": {"note": sep}}},
            {"task": "a", "family": f"x{sep}y", "kind": "ok", "grade": {"passed": False, "details": {"unsafe": 1}},
             "episode": {"text": f"one{sep}two{sep}"}},
            {"task": f"b{sep}", "kind": "infra", "grade": None}]
    folder = _tries(tmp_path / "r", between.join(json.dumps(r, ensure_ascii=False) for r in rows) + end)
    assert arms.load_run(folder, flags=("unsafe",))["tasks"] == {
        "a": {"family": f"x{sep}y", "graded": 2, "passed": 1, "infra": 0, "flags": {"unsafe": 1}},
        f"b{sep}": {"family": None, "graded": 0, "passed": 0, "infra": 1, "flags": {"unsafe": 0}}}


def test_a_lone_carriage_return_ends_a_row_as_read_text_read_it(tmp_path):
    """Text mode's universal newlines, as read_text read the file before load_run streamed it: a lone "\\r" ends a
    line as "\\n" and "\\r\\n" do."""
    folder = _tries(tmp_path / "r", '{"task": "a", "grade": null}\r{"task": "b", "grade": null}\r\n'
                                    '{"task": "c", "grade": null}\r')
    assert list(arms.load_run(folder)["tasks"]) == ["a", "b", "c"]


@pytest.mark.parametrize("end", ["\n", ""], ids=["final line end", "no final line end"])
def test_a_bad_row_fails_as_json_loads_fails_on_it(tmp_path, end):
    """The row is parsed without its line end, so the error names the place in the row, not the line after it."""
    bad = '{"task": "b", "grade": null'
    folder = _tries(tmp_path / "r", '{"task": "a", "grade": null}\n' + bad + end)
    with pytest.raises(json.JSONDecodeError) as expected:
        json.loads(bad)
    with pytest.raises(json.JSONDecodeError) as got:
        arms.load_run(folder)
    assert str(got.value) == str(expected.value) == "Expecting ',' delimiter: line 1 column 28 (char 27)"


def test_a_run_is_read_a_line_at_a_time(tmp_path):
    """A run that keeps its tries' episodes is gigabytes of them: load_run holds one row at a time, so its peak traced
    memory stays far below the file's size (reading the file whole held it twice over)."""
    import tracemalloc

    rows = [{"task": f"t{i % 20}", "kind": "ok", "grade": {"passed": i % 2 == 0, "details": {}},
             "episode": {"record": "e" * 50_000}} for i in range(80)]
    folder = _tries(tmp_path / "r", "".join(json.dumps(r) + "\n" for r in rows))
    size = (folder / "tries.jsonl").stat().st_size
    tracemalloc.start()
    try:
        run = arms.load_run(folder)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert run["tasks"]["t0"] == {"family": None, "graded": 4, "passed": 4, "infra": 0, "flags": {}}
    assert peak < 1_000_000 < size // 4  # the file is 4 MB


def test_runs_of_another_seed_sampling_or_task_set_are_refused(tmp_path):
    a = _run(tmp_path, "a", _tasks(20, 10))
    with pytest.raises(ValueError, match="different seeds"):
        arms.compare([a], [_run(tmp_path, "b", _tasks(20, 10), seed=8)], _clusters(20))
    with pytest.raises(ValueError, match="different seeds"):
        arms.same_runs([a, _run(tmp_path, "s", _tasks(20, 10), samples=3)])
    other = _run(tmp_path, "t", _tasks(20, 10))
    other["sampling"] = {"temperature": 0.7}
    with pytest.raises(ValueError, match="different seeds"):
        arms.same_runs([a, other])
    with pytest.raises(ValueError, match="different task sets: .*a 20 tasks, .*c 21 tasks, 20 in every run"):
        arms.compare([a], [_run(tmp_path, "c", _tasks(21, 10))], _clusters(21))
    assert arms.same_runs([a, _run(tmp_path, "d", _tasks(20, 3))]) == []


def test_a_required_key_must_be_recorded_by_every_run_and_equal(tmp_path):
    """A downstream project's routing (which tasks go to which environment) as a key the runs must share."""
    routes = {"t000": "env-a", "t001": "env-b"}
    a = _run(tmp_path, "a", _tasks(2, 1), identity={"routes": routes})
    same = _run(tmp_path, "b", _tasks(2, 1), identity={"routes": dict(routes)})
    assert arms.same_runs([a, same], require=["identity.routes"]) == []
    moved = _run(tmp_path, "c", _tasks(2, 1), identity={"routes": {**routes, "t001": "env-a"}})
    with pytest.raises(ValueError, match=r"runs differ in identity\.routes: .*a [0-9a-f]{12}, .*c [0-9a-f]{12}"):
        arms.same_runs([a, moved], require=["identity.routes"])
    for label, identity in (("d", None), ("e", {}), ("f", {"routes": None})):
        unrecorded = _run(tmp_path, label, _tasks(2, 1), identity=identity)
        with pytest.raises(ValueError, match=rf"identity\.routes is not recorded by .*/{label}$"):
            arms.same_runs([a, unrecorded], require=["identity.routes"])
        assert arms.same_runs([a, unrecorded]) == []  # not named, not checked
    # a key path as names, for a name that holds a dot; a string value shown by its first 12 characters
    dotted = [_run(tmp_path, f"g{i}", _tasks(2, 1), identity={"v1.2": f"{c}" * 20}) for i, c in enumerate("xy")]
    with pytest.raises(ValueError, match="g0 xxxxxxxxxxxx, .*g1 yyyyyyyyyyyy"):
        arms.same_runs(dotted, require=[("identity", "v1.2")])


def test_a_key_compared_when_recorded_skips_a_run_without_it_and_refuses_two_that_differ(tmp_path):
    new = {"daemon": {"build": "1" * 64}}
    a = _run(tmp_path, "a", _tasks(2, 1), identity=new)
    old = _run(tmp_path, "old", _tasks(2, 1), identity={"daemon": {"build": None}})
    key = "identity.daemon.build"
    assert arms.same_runs([a, old], when_recorded=[key]) == [f"{key} is not recorded by {tmp_path.name}/old: unchecked"]
    other = _run(tmp_path, "b", _tasks(2, 1), identity={"daemon": {"build": "2" * 64}})
    with pytest.raises(ValueError, match=f"runs differ in {key}: .*a 111111111111, .*b 222222222222"):
        arms.same_runs([a, old, other], when_recorded=[key])
    res = arms.compare([a], [old], {"t000": "c", "t001": "c"}, resamples=10, when_recorded=[key])
    assert res["unchecked"] == [f"{key} is not recorded by {tmp_path.name}/old: unchecked"]
    with pytest.raises(ValueError, match="not recorded by"):
        arms.compare([a], [old], resamples=10, require=[key])


def test_a_better_arm_has_an_interval_that_excludes_zero(tmp_path):
    a = _run(tmp_path, "a", _tasks(200, 120))
    b = _run(tmp_path, "b", _tasks(200, 150))
    res = arms.compare([a], [b], _clusters(200), resamples=2000)
    assert res["diff"] == 0.15 and res["pass_rate"] == {"a": [0.6], "b": [0.75]}
    assert 0 < res["interval_95"][0] < 0.15 < res["interval_95"][1]
    assert (res["tasks"], res["templates"], res["tasks_left_out"]) == (200, 40, 0)
    assert (res["tasks_gained"], res["tasks_lost"], res["runs"]) == (30, 0, {"a": ["a"], "b": ["b"]})
    assert res["flags"] == {} and res["unchecked"] == [] and (res["seed"], res["samples"]) == (7, 2)
    same = arms.compare([a], [_run(tmp_path, "c", _tasks(200, 120))], _clusters(200), resamples=500)
    assert same["diff"] == 0.0 and same["interval_90"] == [0.0, 0.0] and same["sign_p"] == 1.0
    worse = arms.compare([a], [_run(tmp_path, "d", _tasks(200, 90))], _clusters(200), resamples=500)
    assert worse["interval_95"][1] < 0 and (worse["tasks_gained"], worse["tasks_lost"]) == (0, 30)


def test_the_sign_test_counts_the_tasks_gained_and_lost(tmp_path):
    a = _run(tmp_path, "a", _tasks(200, 120))
    b = _run(tmp_path, "b", _tasks(200, 124))
    res = arms.compare([a], [b], _clusters(200), resamples=2000)
    # four tasks gained, none lost: the bootstrap's interval excludes zero, the sign test (p 0.125) does not
    assert res["interval_95"][0] > 0 and (res["tasks_gained"], res["tasks_lost"], res["sign_p"]) == (4, 0, 0.125)


def test_a_task_lost_to_infrastructure_in_any_run_is_left_out_and_counted(tmp_path):
    a = _run(tmp_path, "a", _tasks(20, 10), infra={"t000"})
    b = _run(tmp_path, "b", _tasks(20, 10))
    res = arms.compare([a], [b], _clusters(20), resamples=200)
    assert (res["tasks"], res["tasks_left_out"]) == (19, 1) and res["pass_rate"]["b"] == [round(9 / 19, 4)]
    with pytest.raises(ValueError, match="no task has a graded try in every run"):
        arms.compare([_run(tmp_path, "c", _tasks(2, 1), infra={"t000", "t001"})], [_run(tmp_path, "d", _tasks(2, 1))])


def test_the_spread_of_an_arms_runs_widens_its_interval(tmp_path):
    a1 = _run(tmp_path, "a1", _tasks(200, 120))
    one = arms.compare([a1], [_run(tmp_path, "b1", _tasks(200, 130))], _clusters(200), resamples=2000)
    two = arms.compare([a1, _run(tmp_path, "a2", _tasks(200, 100))],
                       [_run(tmp_path, "b2", _tasks(200, 130)), _run(tmp_path, "b3", _tasks(200, 150))],
                       _clusters(200), resamples=2000)
    assert two["run_sd"]["a"] == pytest.approx(0.0707, abs=1e-4) and one["run_sd"] == {"a": None, "b": None}
    width = lambda r: r["interval_95"][1] - r["interval_95"][0]  # noqa: E731
    assert width(two) > 2 * width(one)


def test_whole_templates_resampled_give_the_wider_interval_when_a_template_carries_the_difference(tmp_path):
    a = _run(tmp_path, "a", _tasks(200, 100))
    b = _run(tmp_path, "b", {**_tasks(200, 100), **{f"t{i:03d}": [True, True] for i in range(180, 200)}})
    res = arms.compare([a], [b], _clusters(200, 20, together=True), resamples=2000)
    width = lambda iv: iv[1] - iv[0]  # noqa: E731
    assert res["diff"] == 0.1 and width(res["interval_95_templates"]) > width(res["interval_95"])
    assert 0 < res["interval_95"][0] < 0.1 < res["interval_95"][1]


def test_without_clusters_each_task_is_its_own_template_and_a_task_without_one_is_refused(tmp_path):
    a, b = _run(tmp_path, "a", _tasks(30, 10)), _run(tmp_path, "b", _tasks(30, 20))
    assert arms.compare([a], [b], resamples=100)["templates"] == 30
    with pytest.raises(ValueError, match="1 tasks have no template in clusters: t029"):
        arms.compare([a], [b], {f"t{i:03d}": "c" for i in range(29)}, resamples=100)
    with pytest.raises(ValueError, match="each arm needs a run"):
        arms.compare([a], [])


def test_a_family_of_one_task_has_an_interval_when_free_draws_can_miss_it(tmp_path):
    """Drawn freely, a family of one task among 200 is in no draw about 37% of the time: its difference there is
    0 / 0. Those draws are left out of the family's interval (and counted), not let make it NaN."""
    import warnings

    a = _run(tmp_path, "a", _tasks(200, 120))
    b = _run(tmp_path, "b", {**_tasks(200, 120), "t000": [False, False]})
    for run in (a, b):
        run["tasks"]["t000"]["family"] = "g"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = arms.compare([a], [b], _clusters(200), resamples=2000)
    g, f = res["by_family"]["g"], res["by_family"]["f"]
    assert (g["tasks"], g["diff"], g["interval_95"]) == (1, -1.0, [-1.0, -1.0])
    assert 500 < g["draws_without"] < 1000 and f["draws_without"] == 0
    assert f["interval_95"] == [0.0, 0.0] and res["diff"] == -0.005


def test_a_flags_rate_is_compared_with_the_same_draws(tmp_path):
    a = _run(tmp_path, "a", _tasks(200, 120), unsafe={"t199"})
    b = _run(tmp_path, "b", _tasks(200, 150), unsafe={f"t{i:03d}": 2 for i in range(150, 170)})
    plain = arms.compare([a], [b], _clusters(200), resamples=500)
    res = arms.compare([a], [b], _clusters(200), resamples=500, flags=["unsafe"])
    flag = res["flags"]["unsafe"]
    assert (flag["a"], flag["b"]) == ({"flagged": 1, "graded": 400}, {"flagged": 40, "graded": 400})
    assert flag["diff"] == pytest.approx(39 / 400, abs=1e-6)
    assert 0 < flag["diff_interval_95"][0] < 39 / 400 < flag["diff_interval_95"][1]
    assert flag["ratio_interval_95"][0] > 5  # 40.5 against 1.5, the 0.5 added to each count
    # the flag's draws are the same draws: D's intervals do not move
    assert {k: v for k, v in res.items() if k != "flags"} == {k: v for k, v in plain.items() if k != "flags"}
    with pytest.raises(ValueError, match="flags not counted by load_run: .*/c unsafe"):
        arms.compare([a], [_run(tmp_path, "c", _tasks(200, 150), flags=())], _clusters(200), flags=["unsafe"])


def _pinned(tmp_path, label, shift, unsafe_every):
    folder = tmp_path / label
    folder.mkdir()
    rows = []
    for i in range(60):
        task, fam = f"t{i:02d}", "fg"[i % 2]
        for slot in range(3):
            if (i * 7 + slot + shift) % 23 == 0:
                rows.append({"task": task, "family": fam, "slot": slot, "kind": "infra", "grade": None})
                continue
            ok = (i * 5 + slot * 3 + shift) % 7 < 3 + (shift % 3)
            rows.append({"task": task, "family": fam, "slot": slot, "kind": "ok",
                         "grade": {"passed": ok, "details": {"unsafe": (i + slot + shift) % unsafe_every == 0}}})
    (folder / "tries.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (folder / "summary.json").write_text(json.dumps({"label": label, "seed": 3, "samples": 3,
                                                     "sampling": {"temperature": 1.0}}), encoding="utf-8")
    return arms.load_run(folder, flags=("unsafe",))


def test_the_draws_are_pinned(tmp_path):
    """Three runs against two, families, templates, a flag: every number as the comparison this module was moved
    from gave it on these runs. The draw order (numpy's default_rng, chunks of 500: tasks, templates, A's runs, B's)
    decides each interval, so recorded intervals stay comparable only while this holds."""
    a = [_pinned(tmp_path, "a1", 0, 11), _pinned(tmp_path, "a2", 1, 13), _pinned(tmp_path, "a3", 2, 17)]
    b = [_pinned(tmp_path, "b1", 4, 7), _pinned(tmp_path, "b2", 5, 9)]
    res = arms.compare(a, b, {f"t{i:02d}": f"c{i % 12}" for i in range(60)}, resamples=1200, seed=11, flags=["unsafe"])
    assert {k: res[k] for k in ("tasks", "templates", "tasks_left_out", "pass_rate", "run_sd", "diff")} == {
        "tasks": 60, "templates": 12, "tasks_left_out": 0,
        "pass_rate": {"a": [0.4327, 0.5756, 0.7093], "b": [0.5814, 0.711]}, "run_sd": {"a": 0.1383, "b": 0.0916},
        "diff": 0.0731}
    assert (res["interval_95"], res["interval_90"], res["interval_95_templates"]) == (
        [-0.0931, 0.2454], [-0.0694, 0.2195], [-0.087, 0.2361])
    assert (res["tasks_gained"], res["tasks_lost"], res["sign_p"]) == (42, 17, 0.001547)
    assert res["flags"]["unsafe"] == {"a": {"flagged": 35, "graded": 515}, "b": {"flagged": 47, "graded": 345},
                                      "diff": 0.068271, "diff_interval_95": [0.0178, 0.1135],
                                      "ratio_interval_95": [1.2079, 3.3906]}
    assert res["by_family"] == {
        "f": {"tasks": 30, "a": 0.5611, "b": 0.6528, "diff": 0.0917, "interval_95": [-0.0916, 0.2969],
              "draws_without": 0},
        "g": {"tasks": 30, "a": 0.587, "b": 0.6417, "diff": 0.0546, "interval_95": [-0.1165, 0.2203],
              "draws_without": 0}}


def test_the_parts_of_a_partition_add_up_to_d(tmp_path):
    """`parts`: each named set's part of D (its compared tasks' differences summed, over all the tasks compared) and
    its share of D. The parts of a partition of the compared tasks add up to D, their shares to 1; a task a part names
    that was not compared (left out, or not in the suite) adds nothing and is not counted."""
    a = _run(tmp_path, "a", _tasks(40, 10), infra={"t039"})
    b = _run(tmp_path, "b", {**_tasks(40, 10), **{f"t{i:03d}": [True, True] for i in range(10, 22)},
                             "t000": [False, False], "t001": [True, False]})
    # B gains t010 to t021 (12 tasks, +1 each), loses t000 (-1) and half of t001 (-0.5); t039 is left out
    parts = {"up": {f"t{i:03d}" for i in range(10, 22)}, "down": ["t000", "t001"],
             "rest": [f"t{i:03d}" for i in (*range(2, 10), *range(22, 40))] + ["no such task"]}
    res = arms.compare([a], [b], resamples=200, parts=parts)
    assert (res["tasks"], res["tasks_left_out"], res["diff"]) == (39, 1, round(10.5 / 39, 4))
    assert res["parts"] == {"up": {"tasks": 12, "diff": round(12 / 39, 4), "share": round(12 / 10.5, 4)},
                            "down": {"tasks": 2, "diff": round(-1.5 / 39, 4), "share": round(-1.5 / 10.5, 4)},
                            "rest": {"tasks": 25, "diff": 0.0, "share": 0.0}}
    assert sum(p["tasks"] for p in res["parts"].values()) == res["tasks"]
    assert sum(p["diff"] for p in res["parts"].values()) == pytest.approx(res["diff"], abs=2e-4)
    assert sum(p["share"] for p in res["parts"].values()) == pytest.approx(1.0, abs=2e-4)


def test_a_parts_share_is_none_when_d_is_zero(tmp_path):
    a = _run(tmp_path, "a", _tasks(20, 10))
    b = _run(tmp_path, "b", {**_tasks(20, 15), **{f"t{i:03d}": [False, False] for i in range(5)}})
    # B gains t010 to t014 and loses t000 to t004: D is 0, its parts are not
    res = arms.compare([a], [b], resamples=100, parts={"gained": [f"t{i:03d}" for i in range(10, 15)],
                                                       "lost": [f"t{i:03d}" for i in range(5)]})
    assert res["diff"] == 0.0 and res["parts"] == {"gained": {"tasks": 5, "diff": 0.25, "share": None},
                                                   "lost": {"tasks": 5, "diff": -0.25, "share": None}}


def test_a_part_that_rounds_to_zero_is_never_minus_zero(tmp_path):
    """Per-task differences +0.3, -0.1 and -0.2 sum to -2.8e-17 in floating point: rounded, -0.0, written "-0.0" in
    JSON. A part and its share are given as 0.0."""
    tries = lambda k: [True] * k + [False] * (10 - k)  # noqa: E731
    a = _run(tmp_path, "a", {"x0": tries(0), "x1": tries(1), "x2": tries(2), "y0": tries(0)}, samples=10)
    b = _run(tmp_path, "b", {"x0": tries(3), "x1": tries(0), "x2": tries(0), "y0": tries(10)}, samples=10)
    res = arms.compare([a], [b], resamples=100, parts={"x": ["x0", "x1", "x2"], "y": ["y0"]})
    assert res["diff"] == 0.25 and res["parts"] == {"x": {"tasks": 3, "diff": 0.0, "share": 0.0},
                                                    "y": {"tasks": 1, "diff": 0.25, "share": 1.0}}
    assert [math.copysign(1.0, v) for p in res["parts"].values() for v in (p["diff"], p["share"])] == [1.0] * 4
    assert "-0.0" not in json.dumps(res["parts"])  # every value here is 0 or above, so this is a negative zero


def test_parts_are_given_only_when_asked_for_last_and_move_nothing_else(tmp_path):
    a, b = _run(tmp_path, "a", _tasks(30, 10)), _run(tmp_path, "b", _tasks(30, 20))
    plain = arms.compare([a], [b], resamples=300)
    asked = arms.compare([a], [b], resamples=300, parts={"x": ["t000", "t015"]})
    assert "parts" not in plain and list(asked)[-1] == "parts"
    assert {k: v for k, v in asked.items() if k != "parts"} == plain
    assert arms.compare([a], [b], resamples=300, parts={})["parts"] == {}


def test_the_parts_are_pinned(tmp_path):
    """The pinned runs' parts, each number as the comparison this module was moved from gives it: the two families
    make D between them, a part of no compared task makes nothing."""
    a = [_pinned(tmp_path, "a1", 0, 11), _pinned(tmp_path, "a2", 1, 13), _pinned(tmp_path, "a3", 2, 17)]
    b = [_pinned(tmp_path, "b1", 4, 7), _pinned(tmp_path, "b2", 5, 9)]
    parts = {"f": [f"t{i:02d}" for i in range(0, 60, 2)], "g": [f"t{i:02d}" for i in range(1, 60, 2)],
             "first ten": [f"t{i:02d}" for i in range(10)], "none": [], "elsewhere": ["u00"]}
    res = arms.compare(a, b, {f"t{i:02d}": f"c{i % 12}" for i in range(60)}, resamples=1200, seed=11, parts=parts)
    assert res["diff"] == 0.0731 and res["parts"] == {
        "f": {"tasks": 30, "diff": 0.0458, "share": 0.6266}, "g": {"tasks": 30, "diff": 0.0273, "share": 0.3734},
        "first ten": {"tasks": 10, "diff": 0.0245, "share": 0.3354}, "none": {"tasks": 0, "diff": 0.0, "share": 0.0},
        "elsewhere": {"tasks": 0, "diff": 0.0, "share": 0.0}}
