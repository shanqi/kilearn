"""T0: the tasks beside GSM8K (`kilearn_run.sources`): GSM-Plus and MATH as sources, their answer rules, teacher answers
on any task, and the scores of answers folders on any task (`kilearn_run.evals.scoring`). Moved from a downstream project
(their names are kept)."""

import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from kilearn_run import sources
from kilearn_run.data.compiled import DatasetError
from kilearn_run.evals import scoring
from kilearn_run.hashing import sha256_file
from kilearn_run.sources import gsm8k, gsm_plus, hub, teacher_answers
from kilearn_run.sources import hendrycks_math as hm

pytestmark = pytest.mark.t0

REWRITES = ("numerical substitution", "digit expansion", "integer-decimal-fraction conversion", "adding operation",
            "reversing operation", "problem understanding", "distraction insertion", "critical thinking")


def pinned(root, task, monkeypatch, written):
    """Write pins.json for the files of a fixture and make them the hashes the task names in code."""
    files = {remote: sha256_file(root / hub.local_name(remote)) for remote in written}
    (root / "pins.json").write_text(json.dumps({"repo": task.REPO, "revision": task.REVISION, "files": files}))
    monkeypatch.setattr(task, "FILES", files)
    return root


@pytest.fixture
def plus_dir(tmp_path, monkeypatch):
    """Three GSM8K questions, each rewritten eight ways; the last rewrite has no answer."""
    root = tmp_path / "gsm-plus"
    root.mkdir()
    remote = next(iter(gsm_plus.FILES))
    rows = []
    for seed in range(3):
        for k, rewrite in enumerate(REWRITES):
            answer = "None" if rewrite == "critical thinking" else "1/2" if k == 2 else str(10 * seed + k)
            rows.append({"question": f"question {seed} rewritten as {rewrite}?", "solution": f"work\n#### {answer}",
                         "answer": answer, "perturbation_type": rewrite, "seed_question": f"question {seed}?",
                         "seed_solution": "work\n#### 1", "seed_answer": "1"})
    (root / hub.local_name(remote)).write_text("".join(json.dumps(r) + "\n" for r in rows))
    return pinned(root, gsm_plus, monkeypatch, [remote])


@pytest.fixture
def math_dir(tmp_path, monkeypatch):
    """Every subject with three train problems and two test problems; one train solution has an empty box."""
    root = tmp_path / "math"
    root.mkdir()
    for remote in hm.FILES:
        subject, split = remote.split("/")[0], remote.split("/")[1].split("-")[0]
        n = 3 if split == "train" else 2
        solutions = [f"First $\\boxed{{{i}}}$ is not it; it is $\\boxed{{\\frac{{{i + 1}}}{{2}}}}$." for i in range(n)]
        if split == "train" and subject == "algebra":
            solutions[1] = "So there are $\\boxed{}$ of them."
        table = pa.table({"problem": [f"{subject} problem {i}?" for i in range(n)],
                          "level": [f"Level {i + 1}" for i in range(n)], "type": [subject] * n,
                          "solution": solutions})
        pq.write_table(table, root / hub.local_name(remote))
    return pinned(root, hm, monkeypatch, list(hm.FILES))


def test_every_task_has_the_names_the_commands_use():
    for task in sources.TASKS.values():
        for name in ("NAME", "REPO", "REVISION", "FILES", "ANSWER_LINE", "APART", "verify", "source_record",
                     "conversations", "read_answer", "same_answer"):
            assert hasattr(task, name), (task.NAME, name)
    assert sources.task("math") is hm
    assert sources.task_of({"kind": "teacher-answers", "of": {"repo": gsm_plus.REPO}}) is gsm_plus
    assert sources.task_of({"repo": gsm8k.REPO}) is gsm8k
    with pytest.raises(DatasetError, match="source.unknown"):
        sources.task("gsm9k")


def test_gsm_plus_is_a_test_split_grouped_by_rewrite_and_clustered_by_question(plus_dir):
    convs = list(gsm_plus.conversations(plus_dir, instruction=gsm_plus.ANSWER_LINE))
    assert len(convs) == 24 and {c.split for c in convs} == {"test"}
    assert convs[9].id == "gsm-plus-test-00009" and convs[9].meta["group"] == "digit expansion"
    assert convs[9].meta["seed"] == 1 and gsm_plus.cluster(convs[9].id) == 1
    assert convs[9].messages[0]["content"].endswith(gsm8k.ANSWER_LINE)  # asked as the adapters were trained
    assert convs[7].meta["final_answer"] == "None" and convs[2].meta["final_answer"] == "1/2"


def test_a_gsm_plus_row_out_of_its_block_of_rewrites_is_refused(plus_dir, monkeypatch):
    remote = next(iter(gsm_plus.FILES))
    path = plus_dir / hub.local_name(remote)
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[1:]) + "\n")
    pinned(plus_dir, gsm_plus, monkeypatch, [remote])
    with pytest.raises(DatasetError, match="source.row"):
        list(gsm_plus.conversations(plus_dir))


def test_a_gsm_plus_answer_is_a_number_a_fraction_or_none():
    assert gsm_plus.read_answer("so\n#### 1/3") == "1/3"
    assert gsm_plus.read_answer("so\n#### $1,234.50") == "1234.50"
    assert gsm_plus.read_answer("#### **18** dollars") == "18"
    assert gsm_plus.read_answer("#### Cannot be determined") == "None"
    assert gsm_plus.read_answer("it is 18 in total") == "18"  # no answer line: the last number, as GSM8K
    assert gsm_plus.read_answer("no idea") is None
    assert gsm_plus.same_answer("0.5", "1/2") and gsm_plus.same_answer("1,000", "1000")
    assert gsm_plus.same_answer("None", "None")
    assert not gsm_plus.same_answer("18", "None") and not gsm_plus.same_answer("None", "18")
    assert not gsm_plus.same_answer("0.33", "1/3") and not gsm_plus.same_answer(None, "18")


def test_math_takes_the_last_box_as_gold_and_ends_the_solution_with_the_answer_line(math_dir):
    convs = list(hm.conversations(math_dir, instruction=hm.ANSWER_LINE))
    train = [c for c in convs if c.split == "train"]
    assert len(convs) == 7 * 5 - 1 and len(train) == 7 * 3 - 1  # the problem with an empty box is left out
    first = next(c for c in convs if c.id == "math-test-geometry-00001")
    assert first.meta == {"source": "math", "row": 1, "final_answer": "\\frac{2}{2}", "group": "Level 2",
                          "subject": "geometry"}
    assert first.messages[1]["content"].endswith("\n#### \\frac{2}{2}")
    assert first.messages[0]["content"] == f"geometry problem 1?\n\n{hm.ANSWER_LINE}"
    assert hm.same_answer(hm.read_answer(first.messages[1]["content"]), first.meta["final_answer"])


@pytest.mark.parametrize("got, gold", [
    ("$\\frac12$", "\\frac{1}{2}"), ("0.5", "\\frac{1}{2}"), ("\\boxed{10}", "10"), ("10\\text{ cm}", "10"),
    ("x = 3", "3"), ("1,000", "1000"), ("(1,2)", "(1, 2)"), ("\\dfrac{\\sqrt2}{2}", "\\frac{\\sqrt{2}}{2}"),
    ("\\text{east}", "east"), ("3/4", "\\frac{3}{4}"), ("90^\\circ", "90"), ("**5**", "5"),
    ("\\(\\frac{7}{2}\\)", "3.5"), ("-\\frac{1}{2}", "-0.5"), ("5.", "5"),
    ("-112, 8", "8,-112"), ("(1,4.5)", "(1,\\frac{9}{2})"), ("D", "(D)"), ("<answer>(1,1)</answer>", "(1,1)"),
    ("25", "25\\text{ km}"), ("15", "15\\text{cm}^2"), ("14916", "14{,}916"), ("100100_b", "100100"),
    ("\\frac{\\sqrt{6}}{3}", "\\frac{\\sqrt{6}}3"), ("36\u221a3", "36\\sqrt{3}"),
    ("12 cm", "12"), ("4343", "4343_6"), ("(-\\infty,-6/7)", "(-\\infty,-\\frac{6}{7})"), ("-3/2", "-\\frac{3}{2}"),
    ("137\\frac{1}{2} miles", "137\\frac{1}{2}"), ("(-\u221e,-7)\u222a(1,2)", "(-\\infty,-7)\\cup(1,2)"),
    ("\\begin{bmatrix}1/2\\\\0\\end{bmatrix}", "\\begin{pmatrix}\\frac{1}{2}\\\\0\\end{pmatrix}"),
    ("\\left(-\\infty, 2\\right]", "(-\\infty,2]"),
])
def test_math_answers_in_two_writings_are_the_same(got, gold):
    assert hm.same_answer(got, gold)


@pytest.mark.parametrize("got, gold", [("12", "13"), ("(1,2)", "(12)"), ("\\frac{1}{2}", "\\frac{1}{3}"),
                                       ("(1,2)", "(2,1)"), ("[0,1)", "[0,1]"), ("4343_8", "4343_6"), ("12x", "12"),
                                       ("1,2", "1,2,3"), ("5i", "5"), ("2\\pi", "2"),
                                       ("x+1", "x-1"), (None, "1")])
def test_math_answers_that_differ_are_not_the_same(got, gold):
    assert not hm.same_answer(got, gold)


def test_a_math_answer_is_read_from_the_last_answer_line_or_the_last_box():
    assert hm.read_answer("#### Step 1\nwork\n#### $\\frac{1}{2}$\n") == "$\\frac{1}{2}$"
    assert hm.read_answer("thus $\\boxed{\\frac{3}{4}}$.") == "\\frac{3}{4}"
    assert hm.read_answer("thus $\\boxed 7$") == "7"
    assert hm.read_answer("nothing") is None


def test_a_folder_whose_pins_are_not_the_hashes_in_code_is_refused(plus_dir, monkeypatch):
    remote = next(iter(gsm_plus.FILES))
    monkeypatch.setattr(gsm_plus, "FILES", {remote: {"sha256": "0" * 64, "bytes": 1}})
    with pytest.raises(DatasetError, match="source.hash"):
        gsm_plus.verify(plus_dir)


def shard(folder, split, rows, *, task, digest, base=None):
    folder.mkdir(parents=True)
    name = teacher_answers.shard_name(split, 0, 1)
    (folder / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    teacher = {"digest": digest, "artifact": "/somewhere"} | ({"base": {"digest": base}} if base else {})
    setting = {"instruction": task.ANSWER_LINE, "max_new_tokens": 2048} | (
        {} if task is gsm8k else {"task": task.NAME})
    (folder / f"{name}.json").write_text(json.dumps({
        "teacher": teacher, "setting": setting, "shard": [0, 1], "answered": len(rows),
        "rows_sha256": sha256_file(folder / f"{name}.jsonl")}))


def reply_row(conv, reply, *, stopped=True):
    return {"id": conv.id, "gold": conv.meta["final_answer"], "got": "stale", "correct": False, "reply": reply,
            "stopped_at_end_of_turn": stopped, "group": conv.meta["group"]}


def test_teacher_answers_of_math_become_a_set_and_answers_of_another_task_are_refused(math_dir, tmp_path):
    train = [c for c in hm.conversations(math_dir, instruction=hm.ANSWER_LINE) if c.split == "train"]
    rows = [reply_row(c, f"my own way.\n#### ${c.meta['final_answer']}$") for c in train[:6]]
    rows[2]["reply"] = "wrong.\n#### 99"
    shard(tmp_path / "answers", "train", rows, task=hm, digest="t" * 64)
    record = teacher_answers.source_record(math_dir, tmp_path / "answers", heldout_every=4, task=hm)
    assert record["kept"] == 5 and record["of"]["repo"] == hm.REPO and sources.task_of(record) is hm
    convs = list(teacher_answers.conversations(math_dir, tmp_path / "answers", heldout_every=4, task=hm))
    kept = [c for c in convs if c.split != "test"]
    assert [c.split for c in kept] == ["train", "train", "train", "heldout", "train"]
    assert kept[0].meta["source"] == "math-answers" and kept[0].meta["group"] == "Level 1"
    assert kept[0].messages[1]["content"].startswith("my own way.")
    assert sum(c.split == "test" for c in convs) == 14
    with pytest.raises(DatasetError, match="answers.task"):
        teacher_answers.read(tmp_path / "answers", task=gsm8k)


def test_a_score_reads_replies_by_todays_rule_and_pairs_an_adapter_with_its_base_by_digest(plus_dir, tmp_path):
    convs = list(gsm_plus.conversations(plus_dir))
    right = {c.id: f"#### {c.meta['final_answer']}" for c in convs}
    base = [reply_row(c, right[c.id] if gsm_plus.cluster(c.id) == 0 else "#### 77777") for c in convs]
    base[1] = reply_row(convs[1], "and so on and on", stopped=False)
    base[3] = reply_row(convs[3], "I would say many")
    adapted = [reply_row(c, right[c.id] if gsm_plus.cluster(c.id) != 2 else "#### 77777") for c in convs]
    root = tmp_path / "test-2048"
    shard(root / "base", "test", base, task=gsm_plus, digest="b" * 64)
    shard(root / "base-tuned", "test", adapted, task=gsm_plus, digest="a" * 64, base="b" * 64)
    (root / "half-done").mkdir()
    result = scoring.table(root)
    scored = result["models"]["base"]
    assert scored["n"] == 21 and scored["cut"] == 1 and scored["no_line"] == 1 and scored["wrong"] == 14
    assert scored["exact"] == pytest.approx(5 / 21)
    assert scored["groups"]["critical thinking"] == {"n": 3, "exact": pytest.approx(1 / 3), "cut": 0, "no_line": 0,
                                                     "wrong": 2}
    assert result["models"]["base-tuned"]["exact"] == pytest.approx(14 / 21)
    pair = result["pairs"]["base-tuned"]
    assert pair["base"] == "base" and pair["n"] == 21 and pair["clusters"] == 3
    assert pair["gain"] == pytest.approx(9 / 21) and pair["better"] == 9 and pair["worse"] == 0
    assert pair["low"] <= pair["gain"] <= pair["high"]
    assert [u["name"] for u in result["unfinished"]] == ["half-done"]
    text = scoring.render(result)
    assert "apart from the headline: critical thinking" in text and "vs base" in text
    assert result["versus"] == [] and "one model against another" not in text


def test_a_score_pairs_any_two_folders_of_one_task_with_one_another(plus_dir, tmp_path):
    convs = list(gsm_plus.conversations(plus_dir))
    right = {c.id: f"#### {c.meta['final_answer']}" for c in convs}
    root = tmp_path / "test-2048"
    for name, wrong_cluster, digest in (("one", 0, "1" * 64), ("two", 2, "2" * 64)):
        rows = [reply_row(c, right[c.id] if gsm_plus.cluster(c.id) != wrong_cluster else "#### 77777") for c in convs]
        shard(root / name, "test", rows, task=gsm_plus, digest=digest, base="b" * 64)
    result = scoring.table(root, versus=(("one", "two"),))
    assert result["pairs"] == {}   # the base they share has no folder here
    (pair,) = result["versus"]
    assert (pair["model"], pair["other"], pair["n"]) == ("one", "two", 21)
    assert pair["gain"] == pytest.approx(0.0) and pair["better"] == 7 and pair["worse"] == 7
    assert pair["low"] < 0 < pair["high"]
    assert "vs two" in scoring.render(result)
    with pytest.raises(DatasetError, match="score.versus"):
        scoring.table(root, versus=(("one", "absent"),))
