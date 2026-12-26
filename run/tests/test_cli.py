"""T0: the `kilearn-run` command (`kilearn_run.cli`): its commands under kilearn-run's name and under a project's (`Settings`),
the project's choices reaching the commands that use them (its records folder and declarations for a gate and an
import, its environment keys and port for the views of runs, its site's admission for a profile), and a run from a
recipe to its verdict through the command line: kilearn-run's own checks."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import yaml
from kilearn import model as km
from kilearn.testing import patched, tiny_config
from kilearn_run import cli, testing
from kilearn_run.data import chat
from safetensors.torch import load_file, save_file

pytestmark = pytest.mark.t0


def run(capsys, *argv, settings=cli.DEFAULT):
    """A command in this process: its exit code (or SystemExit's text), what it printed, and what it printed to
    stderr (argparse's refusals)."""
    try:
        code = cli.main([str(a) for a in argv], settings)
    except SystemExit as stop:
        code = stop.code
    printed = capsys.readouterr()
    return code, printed.out, printed.err


def test_a_project_runs_the_commands_under_its_own_name(capsys, word_tokenizer, tmp_path):
    args = ("compile", "gsm8k-answers", "--data", tmp_path / "gsm8k", "--tokenizer", word_tokenizer,
            "--out", tmp_path / "set", "--seq-len", 64)
    assert run(capsys, *args)[0] == "gsm8k-answers needs --answers DIR, the folder `kilearn-run answers` wrote"
    named = cli.Settings(prog="a-project")
    assert run(capsys, *args, settings=named)[0] == ("gsm8k-answers needs --answers DIR, the folder "
                                                     "`a-project answers` wrote")
    code, _, _ = run(capsys, "compile", "nope", "--data", tmp_path, "--tokenizer", word_tokenizer, "--out",
                  tmp_path / "nope", "--seq-len", 64)
    assert code.startswith("unknown source 'nope'; have gsm8k, gsm8k-answers, gsm-plus, gsm-plus-answers, math")
    assert run(capsys, "--help", settings=named)[1].startswith("usage: a-project ")
    assert not (tmp_path / "set").exists() and not (tmp_path / "nope").exists()


def test_the_commands_a_project_adds_its_own_beside(capsys):
    import argparse

    parser = argparse.ArgumentParser(prog="a-project")
    sub = parser.add_subparsers(dest="command", required=True)
    cli.add_commands(sub, cli.Settings(prog="a-project"))
    sub.add_parser("own").set_defaults(fn=lambda args: print("the project's own") or 0)
    assert parser.parse_args(["own"]).fn(None) == 0 and capsys.readouterr().out == "the project's own\n"
    names = set(sub.choices)
    assert names == {"fetch", "fetch-release", "import-release", "gate", "compile", "answers", "plan", "train",
                     "conclude", "resume", "probe", "score", "parity", "profile", "verdict", "sweep", "status",
                     "dashboard", "own"}


def tiny_release(folder):
    model = km.build(tiny_config(), dtype=torch.float32, seed=0)
    model.config.architectures = [type(model).__name__]
    folder.mkdir()
    model.config.save_pretrained(folder)
    save_file({n: t.contiguous() for n, t in km.stored_state(model).items()}, str(folder / "model.safetensors"))
    return folder


def test_a_gate_writes_into_the_projects_records_after_its_declarations(capsys, tmp_path):
    release = tiny_release(tmp_path / "release")
    gate = ("gate", release, "--precision", "fp32", "--source", "tiny (kilearn-run cli test)")
    code, _, err = run(capsys, *gate)
    assert code == 2 and "the following arguments are required: --records" in err  # kilearn-run alone: name a folder
    order = []
    import kilearn_run.hub
    from kilearn_run.hub import admission

    real = admission.gate
    settings = cli.Settings(records=tmp_path / "support", declarations=lambda: order.append("declarations") or {})
    with patched(kilearn_run.hub, gate=lambda *a, **k: order.append("gate") or real(*a, **k)):
        code, out, _ = run(capsys, *gate, settings=settings)
        shown = json.loads(out)
        assert code == 0 and shown["passed"] and order == ["declarations", "gate"]
        assert shown["record"] == str(tmp_path / "support" / "Qwen3_5ForCausalLM.fp32.json")
        assert json.loads((tmp_path / "support" / "Qwen3_5ForCausalLM.fp32.json").read_text())["passed"]
        code, _, _ = run(capsys, *gate, "--records", tmp_path / "elsewhere", settings=settings)  # given, it wins
    assert code == 0 and (tmp_path / "elsewhere" / "Qwen3_5ForCausalLM.fp32.json").is_file()


def test_an_import_is_handed_the_projects_declarations(capsys, tmp_path):
    import kilearn_run.hub.release  # loaded: patched reaches the modules that are

    seen = {}

    def imported(release_dir, out_dir, **options):
        seen.update(options, folders=(release_dir, out_dir))
        return {"architecture": "A", "dtype": options["dtype"], "loaded_tensors": 1, "dropped_tensors": {},
                "artifact_digest": "d", "codec": {}}

    declarations = dict
    with patched(kilearn_run.hub, import_release=imported):
        code, out, _ = run(capsys, "import-release", tmp_path / "r", tmp_path / "o", "--dtype", "bf16", "--source",
                           "x@1", "--template-kwarg", "enable_thinking=false",
                           settings=cli.Settings(declarations=declarations))
        assert code == 0 and json.loads(out)["dtype"] == "bf16"
        assert seen["declarations"] is declarations and seen["template_kwargs"] == {"enable_thinking": False}
        assert seen["source"] == {"what": "x@1"} and seen["folders"] == (str(tmp_path / "r"), str(tmp_path / "o"))
        run(capsys, "import-release", tmp_path / "r", tmp_path / "o", "--dtype", "fp32", "--source", "x@1")
    assert seen["declarations"] is None  # kilearn's own


def released_with(folder, tokenizer):
    """kilearn's tiny model as a release with these tokenizer files beside it."""
    import shutil

    tiny_release(folder)
    for name in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copy2(tokenizer / name, folder / name)
    return folder


def test_an_import_takes_a_template_variant_by_name_and_records_it(capsys, tmp_path, word_tokenizer, monkeypatch):
    from kilearn.codec import Codec
    from kilearn.testing import WORD_LEVEL_TEMPLATE

    from kilearn_run.hub import templates

    edit = ("{% endfor %}", "{% endfor %}{#- edited -#}")  # renders the same: only the template's hash changes
    monkeypatch.setitem(templates.VARIANTS, "example", templates.Variant(
        of_sha256=templates.sha256(WORD_LEVEL_TEMPLATE), find=edit[0], replace=edit[1], why="a test's own edit"))
    source = released_with(tmp_path / "release", word_tokenizer)
    out = tmp_path / "imported"
    argv = ("import-release", source, out, "--dtype", "fp32", "--source", "tiny@1")
    code, _, _ = run(capsys, *argv, "--template-variant", "nope")  # refused by name before anything is read
    assert code == "unknown template variant 'nope'; have example, gemma4-thinking-off, qwen3.5-thinking-off"
    assert not out.exists()
    code, printed, _ = run(capsys, *argv, "--template-variant", "example")
    record = json.loads((out / "release.json").read_text(encoding="utf-8"))
    assert code == 0 and record["chat_template"]["variant"] == "example"
    assert record["chat_template"]["sha256"] == templates.sha256(WORD_LEVEL_TEMPLATE.replace(*edit))
    codec = Codec.load(out / "tokenizer")  # the edited template, and the identity the import recorded
    assert codec.identity == {k: record["codec"][k] for k in codec.identity} != Codec.load(source).identity
    assert json.loads(printed)["chat_template"] == record["chat_template"]
    assert "--template-variant" in run(capsys, "import-release", "--help")[1]


QWEN35 = Path(__file__).resolve().parents[2] / "kilearn" / "tests" / "fixtures" / "tokenizers" / "qwen3.5"


@pytest.mark.skipif(not QWEN35.is_dir(), reason="kilearn's Qwen3.5 tokenizer fixture is not here")
def test_a_base_with_the_qwen35_template_imports_with_its_variant_and_is_refused_without(capsys, tmp_path):
    """kilearn's tiny model with Qwen3.5's own tokenizer files: the codec the import loads is what is checked."""
    from kilearn.codec import Codec

    source = released_with(tmp_path / "release", QWEN35)
    out = tmp_path / "imported"
    argv = ["import-release", str(source), str(out), "--dtype", "fp32", "--source", "tiny@1", "--template-kwarg",
            "enable_thinking=false"]
    assert cli.program(cli.main, "kilearn-run", argv) == 1
    error = capsys.readouterr().err
    assert error.startswith("kilearn-run: error: codec.serving: ") and error.count("\n") == 1 and not out.exists()
    code, _, _ = run(capsys, *argv, "--template-variant", "qwen3.5-thinking-off")
    record = json.loads((out / "release.json").read_text(encoding="utf-8"))
    assert code == 0 and record["chat_template"]["variant"] == "qwen3.5-thinking-off"
    assert record["codec"]["options"]["template_kwargs"] == {"enable_thinking": False}
    codec = Codec.load(out / "tokenizer", template_kwargs={"enable_thinking": False})  # the train-and-serve check passes on the import
    assert codec.identity == {k: record["codec"][k] for k in codec.identity}


def test_the_views_of_runs_show_the_projects_environment_keys_on_its_port(capsys, tmp_path):
    import socket

    import kilearn_run.run
    from kilearn_run.run import dashboard

    calls, seen = [], []
    real = dashboard.collect

    def served(roots, port, environment=None, notes=None):
        calls.append((roots, port, environment, notes))

    def collected(roots, now=None, environment=None):
        seen.append((roots, now, environment))
        return real(roots, now, environment=environment)

    # the project's port is held open here, so a dashboard the patch missed fails to listen on it, not serves forever
    with socket.create_server((dashboard.HOST, 0)) as held, patched(kilearn_run.run, serve=served, collect=collected):
        port = held.getsockname()[1]
        settings = cli.Settings(environment=("project_commit", "kilearn_commit"), port=port, notes=tmp_path / "n.html")
        assert run(capsys, "dashboard", "--runs", tmp_path, settings=settings)[0] == 0
        assert run(capsys, "dashboard", "--runs", tmp_path, "--port", 0, settings=settings)[0] == 0
        other = ("--notes", tmp_path / "other.html")
        assert run(capsys, "dashboard", "--runs", tmp_path, *other, settings=settings)[0] == 0
        assert calls == [([tmp_path], port, ("project_commit", "kilearn_commit"), tmp_path / "n.html"),
                         ([tmp_path], 0, ("project_commit", "kilearn_commit"), tmp_path / "n.html"),
                         ([tmp_path], port, ("project_commit", "kilearn_commit"), tmp_path / "other.html")]
        del calls[:]
        code, _, err = run(capsys, "dashboard", "--runs", tmp_path)
        assert code == 2 and "the following arguments are required: --port" in err  # kilearn-run alone: name the port
        code, _, err = run(capsys, "dashboard", "--runs", tmp_path, "--port", 65536)
        assert code == 2 and "argument --port: must be at most 65535, got 65536" in err and not calls
        assert run(capsys, "dashboard", "--runs", tmp_path, "--port", 0)[0] == 0
        assert calls == [([tmp_path], 0, None, None)]  # kilearn-run alone: no notes
        assert run(capsys, "status", "--runs", tmp_path, settings=settings)[0] == 0
        assert run(capsys, "status", "--runs", tmp_path, "--table")[0] == 0
    assert seen == [([tmp_path], None, ("project_commit", "kilearn_commit")), ([tmp_path], None, None)]


def test_a_refusal_is_one_line_with_status_1_and_a_bug_keeps_its_traceback(capsys, tmp_path, word_tokenizer,
                                                                          monkeypatch):
    monkeypatch.delenv("KILEARN_RUN_TRACEBACK", raising=False)
    missing, wrong, malformed = tmp_path / "missing.yaml", tmp_path / "wrong.yaml", tmp_path / "malformed.yaml"
    wrong.write_text(yaml.safe_dump(testing.variant(steps="four")), encoding="utf-8")
    malformed.write_text("name: [unclosed\n", encoding="utf-8")
    (tmp_path / "pins").mkdir()
    (tmp_path / "pins" / "pins.json").write_text("{", encoding="utf-8")

    def refused(*argv) -> str:
        assert cli.program(cli.main, "a-project", [str(a) for a in argv]) == 1
        printed = capsys.readouterr()
        assert printed.out == "" and printed.err.startswith("a-project: error: ") and "Traceback" not in printed.err
        return printed.err.removeprefix("a-project: error: ").rstrip("\n")

    assert refused("plan", missing) == f"[Errno 2] No such file or directory: '{missing}'"  # the file, by its path
    assert refused("plan", wrong) == "steps must be a positive integer, got 'four'"  # kilearn-run's own: the words alone
    assert refused("plan", malformed).startswith("ParserError: while parsing")  # anyone else's: named by its type
    assert refused("compile", "gsm8k", "--data", tmp_path / "pins", "--tokenizer", word_tokenizer, "--out",
                   tmp_path / "o", "--seq-len", 8).startswith("JSONDecodeError: ")
    assert not (tmp_path / "o").exists()
    # main itself still raises, for tests and callers that catch; KILEARN_RUN_TRACEBACK=1 keeps a refusal's traceback
    with pytest.raises(FileNotFoundError):
        cli.main(["plan", str(missing)])
    monkeypatch.setenv("KILEARN_RUN_TRACEBACK", "1")
    with pytest.raises(FileNotFoundError):
        cli.program(cli.main, "a-project", ["plan", str(missing)])
    monkeypatch.delenv("KILEARN_RUN_TRACEBACK")

    def bug(argv):
        raise RuntimeError("a bug")

    with pytest.raises(RuntimeError, match="a bug"):  # not a refusal: its traceback is kept
        cli.program(bug, "a-project")
    # the `kilearn-run` console script is `entry`: main under program, with kilearn-run's name
    import importlib.metadata

    (script,) = [e for e in importlib.metadata.entry_points(group="console_scripts") if e.name == "kilearn-run"]
    assert script.value == "kilearn_run.cli:entry"
    monkeypatch.setattr("sys.argv", ["kilearn-run", "plan", str(missing)])
    assert cli.entry() == 1
    assert capsys.readouterr().err == f"kilearn-run: error: [Errno 2] No such file or directory: '{missing}'\n"


def test_a_verdict_refuses_a_folder_with_no_run_in_it(capsys, tmp_path):
    (tmp_path / "empty").mkdir()
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "manifest.json").write_text("{}", encoding="utf-8")
    for folder in (tmp_path / "missing", tmp_path / "empty"):  # either would read as a run of no steps
        assert run(capsys, "verdict", folder) == (f"{folder} is not a run folder: it has no manifest.json", "", "")
        assert run(capsys, "verdict", tmp_path / "run", "--control", folder)[0] == (
            f"{folder} is not a run folder: it has no manifest.json")
        assert run(capsys, "verdict", folder, "--record", "why")[0].startswith(f"{folder} is not a run folder")
    assert sorted(p.name for p in tmp_path.rglob("*")) == ["empty", "manifest.json", "run"]


def test_a_profile_takes_at_least_one_step_and_a_run_stays_in_its_folder(capsys, tmp_path):
    recipe = tmp_path / "tiny.yaml"
    recipe.write_text(yaml.safe_dump(testing.VALID), encoding="utf-8")
    for flag, value, low in (("--steps", 0, 1), ("--warmup", -1, 0), ("--top", 0, 1)):
        code, _, err = run(capsys, "profile", recipe, flag, value)
        assert code == 2 and f"argument {flag}: must be at least {low}, got {value}" in err
    assert run(capsys, "profile", recipe, "--steps", "two")[2].endswith("argument --steps: invalid int value: 'two'\n")
    for name in ("../escaped", "a/b", "..", ".", ""):
        with pytest.raises(ValueError, match="a run's name is one folder under"):
            cli.main(["train", str(recipe), "--out", str(tmp_path / "runs" / "here"), "--name", name])
    assert sorted(p.name for p in tmp_path.rglob("*")) == ["tiny.yaml"]


def test_a_command_line_starts_without_torch():
    """Starting torch takes seconds; parsing arguments takes none. The command module, its `--help`, and the modules a
    project's command line imports at start to register what it adds (tasks, set aliases, read checks, admission,
    the consent refusal) import neither torch nor transformers; a command that writes or reads shards, draws an order
    or admits a model imports them when it does."""
    import subprocess
    import sys

    started = ("import sys, kilearn_run.cli as cli, kilearn_run.recipe, kilearn_run.site, kilearn_run.sources, "
               "kilearn_run.data.compiled, kilearn_run.data.checks, kilearn_run.run.environment, "
               "kilearn_run.hub.admission, kilearn.codec, kilearn.data, kilearn.manifest, kilearn.records\n"
               "try:\n    cli.main(['--help'])\nexcept SystemExit as stop:\n    assert stop.code == 0\n")
    heavy = "print(sorted(m for m in ('torch', 'transformers', 'safetensors.torch') if m in sys.modules))"
    out = subprocess.run([sys.executable, "-c", started + heavy], capture_output=True, text=True, check=True).stdout
    assert out.startswith("usage: kilearn-run ") and out.splitlines()[-1] == "[]"
    # the negative control: the same start, then an order drawn, brings torch with it
    drawn = "import kilearn.data as kd\nkd.permutation(3, 0, 0)\n"
    out = subprocess.run([sys.executable, "-c", started + drawn + heavy], capture_output=True, text=True,
                         check=True).stdout
    assert "'torch'" in out.splitlines()[-1]


def test_a_train_is_refused_before_it_says_where_the_run_is_written(capsys, tmp_path, monkeypatch):
    monkeypatch.delenv("KILEARN_RUN_TRACEBACK", raising=False)
    recipe = tmp_path / "tiny.yaml"
    recipe.write_text(yaml.safe_dump(testing.variant(data=str(tmp_path / "no-set"))), encoding="utf-8")

    def refused(*argv) -> str:
        assert cli.program(cli.main, "kilearn-run", ["train", str(recipe), "--out", str(tmp_path / "runs"), *argv]) == 1
        printed = capsys.readouterr()
        assert printed.out == "", printed.out  # nothing announced: no "run ...: writing runs/<id>" before the refusal
        return printed.err

    assert refused() == f"kilearn-run: error: dataset.manifest: no dataset.json in {tmp_path / 'no-set'}\n"
    (tmp_path / "runs" / "taken").mkdir(parents=True)
    assert refused("--name", "taken") == (f"kilearn-run: error: {tmp_path / 'runs' / 'taken'} exists; runs are "
                                          "immutable\n")
    assert sorted(p.name for p in tmp_path.rglob("*")) == ["runs", "taken", "tiny.yaml"]


@pytest.mark.slow
def test_a_recipe_runs_from_plan_to_verdict_through_the_command_line(capsys, tmp_path, word_tokenizer, tiny_base):
    from kilearn.codec import Codec
    from kilearn_run import site

    codec = Codec.load(word_tokenizer)
    data = tmp_path / "data" / "compiled"
    data.parent.mkdir()
    chat.compile(testing.copy_task(48, "train", 1) + testing.copy_task(8, "test", 2), codec,
                 chat.ChatSpec(seq_len=32, max_drop_rate=0.0), data, source={"kind": "copy-task"})
    recipe = tmp_path / "tiny.yaml"
    shape = testing.variant(base=str(tiny_base), data=str(data), steps=4, controls=[], schedule__warmup_steps=1,
                            eval__every=2, checkpoint__every=2, run_options={"compile": []})  # recorded, inert on CPU
    recipe.write_text(yaml.safe_dump(shape), encoding="utf-8")
    code, out, _ = run(capsys, "plan", recipe)
    plan = json.loads(out)
    assert code == 0 and plan["recipe"] == "tiny-copy" and plan["plan"]["steps"] == 4 and plan["plan"]["evaluations"]
    trained, out, _ = run(capsys, "train", recipe, "--out", tmp_path / "runs", "--name", "tiny")
    assert trained == 2 and out.startswith(f"run tiny: 4 steps on torch:cpu, writing {tmp_path / 'runs' / 'tiny'}")
    assert f"final checkpoint: {tmp_path / 'runs' / 'tiny' / 'checkpoints' / 'final'}" in out
    # the command owns its process: the global generators were seeded from the recipe's seed (0) before the backend
    # was built, the run drew nothing from them, and the checkpoint holds exactly that state; the manifest says so
    import random

    manifest = json.loads((tmp_path / "runs" / "tiny" / "manifest.json").read_text())
    assert manifest["global_rng"] == {"seeded_by": "kilearn-run train", "from": "recipe.seed", "seed": 0,
                                      "python": 0, "numpy": 0, "torch": 0}
    state = torch.load(tmp_path / "runs" / "tiny" / "checkpoints" / "final" / "artifact" / "kiln_train_state.pt",
                       weights_only=True)["rng"]
    assert state["python"] == random.Random(0).getstate()
    assert torch.equal(state["torch_cpu"], torch.Generator().manual_seed(0).get_state())
    summary = json.loads((tmp_path / "runs" / "tiny" / "summary.json").read_text())
    assert summary["verdict"]["verdict"] == "INCONCLUSIVE"  # 4 steps, too few to decide: train exits 2
    code, out, _ = run(capsys, "verdict", tmp_path / "runs" / "tiny", "--json")
    again = json.loads(out[out.index("{"):])
    assert again["steps"] == 4 and code == trained  # the verdict the run recorded, with train's exit status
    assert again == json.loads((tmp_path / "runs" / "tiny" / "summary.json").read_text())["verdict"]
    with pytest.raises(ValueError, match="already concluded"):
        cli.main(["conclude", str(tmp_path / "runs" / "tiny")])
    asked, built = [], []
    real = site.admit_for
    import kilearn_run.device

    build = kilearn_run.device.backend_for
    with (patched(site, admit_for=lambda policy, records_dir=None: asked.append((policy, records_dir))
                  or real(policy, records_dir)),
          patched(kilearn_run.device, backend_for=lambda name, run_options=None: built.append(run_options)
                  or build(name, run_options=run_options))):
        code, _, _ = run(capsys, "profile", recipe, "--warmup", 1, "--steps", 1, "--top", 3, "--out",
                         tmp_path / "p.json")
    profile = json.loads((tmp_path / "p.json").read_text())
    # the recipe's policy, through the project's own records: a profile has no run folder to name
    assert code == 0 and asked == [("strict", None)]
    assert profile["recipe"] == "tiny-copy" and profile["rows_per_step"] == 8
    # the recipe's run options reach the backend as it is built (its CUDA allocator is applied before CUDA starts)
    assert built == [{"compile": []}]


def _global_rng_equal(a: dict, b: dict) -> bool:
    """Two kilearn.checkpoint.capture_rng_state() results hold the same states."""
    def same(x, y):
        if isinstance(x, torch.Tensor) or isinstance(y, torch.Tensor):
            return isinstance(x, torch.Tensor) and isinstance(y, torch.Tensor) and torch.equal(x, y)
        if isinstance(x, (list, tuple)) and isinstance(y, (list, tuple)):
            return len(x) == len(y) and all(same(u, v) for u, v in zip(x, y))
        return x == y

    return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)


def _copy_task_recipe(tmp_path, word_tokenizer, tiny_base) -> Path:
    from kilearn.codec import Codec

    data = tmp_path / "data" / "compiled"
    data.parent.mkdir(exist_ok=True)
    chat.compile(testing.copy_task(16, "train", 1) + testing.copy_task(4, "test", 2), Codec.load(word_tokenizer),
                 chat.ChatSpec(seq_len=32, max_drop_rate=0.0), data, source={"kind": "copy-task"})
    recipe = tmp_path / "tiny.yaml"
    recipe.write_text(yaml.safe_dump(testing.variant(
        base=str(tiny_base), data=str(data), steps=4, controls=[], schedule__warmup_steps=1, eval__every=2,
        checkpoint__every=2, batch__rows=4, seed=7)), encoding="utf-8")
    return recipe


@pytest.mark.slow
def test_two_train_commands_of_one_seed_save_one_rng_state_and_train_as_a_library_runner_does(
        tmp_path, word_tokenizer, tiny_base):
    """`kilearn-run train` in two processes of their own, one recipe and seed: the global generators each checkpoint
    captures are the same (before, they were each process's own entropy). Their losses and weights are those of a
    `Runner` run as a library in this process, which seeds nothing: the run's own generators were seeded already."""
    import os
    import subprocess
    import sys

    from kilearn import checkpoint as ck
    from kilearn_run import recipe as rc
    from kilearn_run.run.runner import Runner

    recipe = _copy_task_recipe(tmp_path, word_tokenizer, tiny_base)
    runs = tmp_path / "runs"
    # The commands run on as many threads as this process, which the suite may have set (kilearn/tests/conftest.py
    # sets one), so the library run and the commands share out their sums alike.
    threads = str(torch.get_num_threads())
    env = {**os.environ, "OMP_NUM_THREADS": threads, "MKL_NUM_THREADS": threads}
    for name in ("first", "second"):
        done = subprocess.run([sys.executable, "-m", "kilearn_run.cli", "train", str(recipe), "--out", str(runs),
                               "--name", name], capture_output=True, text=True, env=env)
        assert done.returncode in (0, 2), done.stderr[-2000:]
    Runner(rc.load(recipe), runs, name="library").run()

    def final(name, what):
        return runs / name / "checkpoints" / "final" / "artifact" / what

    states = {name: ck.load_train_state(runs / name / "checkpoints" / "final" / "artifact")["rng"]
              for name in ("first", "second", "library")}
    assert _global_rng_equal(states["first"], states["second"])
    assert not _global_rng_equal(states["first"], states["library"])  # the library run captured this process's own
    seeded = [json.loads((runs / name / "manifest.json").read_text()).get("global_rng") for name in ("first", "second",
                                                                                                     "library")]
    assert seeded[0] == seeded[1] == {"seeded_by": "kilearn-run train", "from": "recipe.seed", "seed": 7,
                                      "python": 7, "numpy": 7, "torch": 7} and seeded[2] is None
    losses = [[json.loads(line)["loss"] for line in (runs / name / "metrics.jsonl").read_text().splitlines()]
              for name in ("first", "second", "library")]
    # The same to the rounding of the CPU's own kernels: equal on a Mac, and on one CI CPU model (AMD EPYC 9V45) a
    # cross-entropy apart in its twelfth digit. A run seeded with 8 instead of 7 is 2.3e-2 apart in its losses and
    # 5.2e-2 in its weights.
    assert len(losses[0]) == 4
    for other in losses[1:]:
        assert [step.keys() for step in other] == [step.keys() for step in losses[0]]
        assert all(b[k] == pytest.approx(a[k], rel=1e-9) for a, b in zip(losses[0], other, strict=True) for k in a)
    weights = [load_file(str(final(name, "model.safetensors"))) for name in ("first", "second", "library")]
    for other in weights[1:]:
        assert other.keys() == weights[0].keys()
        assert max(float((other[n].double() - weights[0][n].double()).abs().max()) for n in other) <= 1e-5


@pytest.mark.slow
def test_a_runner_used_as_a_library_leaves_the_callers_global_generators_alone(tmp_path, word_tokenizer, tiny_base):
    """A `Runner` in someone else's process seeds nothing and draws nothing from the global generators: the caller's
    state is the same after the run, it is the state the checkpoint captured, and the manifest records no seeding."""
    import random

    import numpy as np
    from kilearn import checkpoint as ck
    from kilearn_run import recipe as rc
    from kilearn_run.run.runner import Runner

    recipe = _copy_task_recipe(tmp_path, word_tokenizer, tiny_base)
    random.seed(4321)  # the caller's own state, not the recipe's seed (7)
    np.random.seed(4321)
    torch.manual_seed(4321)
    random.random(), np.random.random(), torch.rand(1)  # and moved on from there
    before = ck.capture_rng_state()
    folder = Runner(rc.load(recipe), tmp_path / "runs", name="library").run()
    assert _global_rng_equal(ck.capture_rng_state(), before)
    captured = ck.load_train_state(folder.path / "checkpoints" / "final" / "artifact")["rng"]
    assert _global_rng_equal(captured, before)
    assert "global_rng" not in folder.manifest


@pytest.mark.slow
def test_a_conclude_seeds_the_global_generators_for_the_control_it_trains(capsys, tmp_path, word_tokenizer,
                                                                         tiny_base, monkeypatch):
    """`kilearn-run conclude` owns its process as `train` does: before it builds the backend and trains the control
    again, it seeds the global generators from the run's recipe (seed 7), whatever state it found them in; the
    control's manifest says so, and its checkpoint holds exactly that state."""
    import random

    from kilearn import checkpoint as ck
    from kilearn_run import recipe as rc
    from kilearn_run.run.runner import Runner

    recipe = _copy_task_recipe(tmp_path, word_tokenizer, tiny_base)
    recipe.write_text(yaml.safe_dump({**yaml.safe_load(recipe.read_text()), "controls": ["shuffled_labels"]}),
                      encoding="utf-8")

    def control_that_fails(self, control, main):
        raise RuntimeError("the control failed, as far as this test knows")

    with monkeypatch.context() as patched:  # a main run whose control failed after its final checkpoint
        patched.setattr(Runner, "_run_control", control_that_fails)
        with pytest.raises(RuntimeError, match="the control failed"):
            Runner(rc.load(recipe), tmp_path / "runs", name="main").run()
    random.seed(4321)  # the state this process holds, not the recipe's seed
    torch.manual_seed(4321)
    code, out, _ = run(capsys, "conclude", tmp_path / "runs" / "main")
    control = tmp_path / "runs" / "main-control-shuffled_labels"
    assert code in (0, 2) and f"control run: {control}" in out
    assert json.loads((control / "manifest.json").read_text())["global_rng"] == {
        "seeded_by": "kilearn-run conclude", "from": "recipe.seed", "seed": 7, "python": 7, "numpy": 7, "torch": 7}
    state = ck.load_train_state(control / "checkpoints" / "final" / "artifact")["rng"]
    assert state["python"] == random.Random(7).getstate()
    assert torch.equal(state["torch_cpu"], torch.Generator().manual_seed(7).get_state())


@pytest.mark.slow
def test_a_probe_builds_its_backend_with_the_runs_options(capsys, tmp_path, word_tokenizer, tiny_base):
    import shutil

    import kilearn_run.device
    from kilearn.codec import Codec

    codec = Codec.load(word_tokenizer)
    shutil.copytree(word_tokenizer, tiny_base.parent / "tokenizer")  # a probe reads the codec beside the base
    data = tmp_path / "data" / "compiled"
    data.parent.mkdir()
    chat.compile(testing.copy_task(16, "train", 1) + testing.copy_task(4, "test", 2), codec,
                 chat.ChatSpec(seq_len=32, max_drop_rate=0.0), data, source={"kind": "copy-task"})
    recipe = tmp_path / "tiny.yaml"
    recipe.write_text(yaml.safe_dump(testing.variant(
        base=str(tiny_base), data=str(data), steps=2, controls=[], schedule__warmup_steps=1, eval__every=2,
        checkpoint__every=2, batch__rows=4, run_options={"compile": []})), encoding="utf-8")
    run(capsys, "train", recipe, "--out", tmp_path / "runs", "--name", "tiny")
    built = []

    class Stop(Exception):
        pass

    def backend_for(name, run_options=None):
        built.append((name, run_options))
        raise Stop  # what follows needs a task's items, which a copy task has not

    with patched(kilearn_run.device, backend_for=backend_for):
        with pytest.raises(Stop):
            cli.main(["probe", str(tmp_path / "runs" / "tiny"), "--data", str(tmp_path)])
        with pytest.raises(Stop):
            cli.main(["probe", str(tmp_path / "runs" / "tiny"), "--data", str(tmp_path), "--backend", "torch:cpu"])
    assert built == [("torch:cpu", {"compile": []})] * 2


@pytest.mark.parametrize("given, why", [
    ({"environment": "kilearn_commit"}, "environment is a sequence of record keys"),  # not its letters
    ({"environment": ("kilearn_commit", 1)}, "environment is a sequence of record keys"),
    ({"port": 70000}, "port is a port number"),
    ({"port": "8123"}, "port is a port number"),
    ({"port": True}, "port is a port number"),
    ({"prog": ""}, "prog is the program's name"),
    ({"declarations": {"version": "x"}}, "declarations is a callable or None"),
    ({"notes": 3}, "notes is the path of an HTML file"),
    ({"notes": ""}, "notes is the path of an HTML file"),
])
def test_settings_a_project_gives_wrongly_are_refused_when_made(given, why):
    """A project's settings are checked when it makes them, not when a command first reads one: a string given as the
    environment keys would otherwise show one key per letter on the dashboard."""
    with pytest.raises(ValueError, match=why):
        cli.Settings(**given)
    assert cli.Settings(environment=["kilearn_commit"], port=0, prog="a-project").environment == ["kilearn_commit"]
