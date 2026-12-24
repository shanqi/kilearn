"""The `kilearn-run` command: kilearn-run's general commands, for any project built on kilearn and kilearn-run.

    kilearn-run fetch gsm8k --out data/gsm8k                     # a task's pinned files: gsm8k, gsm-plus, math, ...
    kilearn-run fetch-release Qwen/Qwen3.5-0.8B-Base --revision <commit> --out releases/Qwen3.5-0.8B-Base
    kilearn-run import-release RELEASE_DIR OUT_DIR --dtype fp32 --source "Qwen/Qwen3.5-0.8B-Base@<commit>" \\
        --template-variant qwen3.5-thinking-off --template-kwarg enable_thinking=false
    kilearn-run gate RELEASE_DIR --precision bf16 --source "..." --records support
    kilearn-run compile gsm8k --data data/gsm8k --tokenizer ART/tokenizer --out data/gsm8k/compiled --seq-len 1024
    kilearn-run plan RECIPE.yaml
    kilearn-run train RECIPE.yaml --out runs
    kilearn-run conclude RUN_DIR      # controls and verdict for a run that failed after its final checkpoint
    kilearn-run resume RUN_DIR [--gone]   # continue a run that stopped before its final checkpoint, from its latest
    kilearn-run verdict RUN_DIR [--control RUN_DIR]
    kilearn-run parity ARTIFACT --backend torch:cuda:0 --precision bf16 --base-dtype bf16 [--tf32]
    kilearn-run profile RECIPE.yaml [--backend torch:cuda:0]          # where a step's time goes
    kilearn-run probe RUN_DIR --data data/gsm8k --items 200          # C4: exact match before vs after, same items
    kilearn-run answers ARTIFACT --data data/gsm8k --out DIR --shard 0/2 ...   # a teacher's answers as targets
    kilearn-run compile gsm8k-answers --answers DIR ...             # ... compiled: train, heldout, test
    kilearn-run score ROOT [--versus A:B]    # the answers folders under ROOT: exact match, groups, gain over base
    kilearn-run sweep SWEEP.yaml --out recipes/sweeps               # one recipe per point and a <sweep>.sweep.json
    kilearn-run status --runs runs [--table [--match TEXT]]
    kilearn-run dashboard --runs runs --port 8790

A refusal (a file or folder that is missing or wrong, a recipe, record or release that is not what it should be) is
printed as one line, `kilearn-run: error: ...`, with exit status 1; KILEARN_RUN_TRACEBACK=1 prints its traceback instead.

A project built on kilearn-run runs these commands under its own program: its command line makes its parser, adds
kilearn-run's commands with `add_commands(subparsers, Settings(...))` and its own beside them. What a project
registers with kilearn-run (its site, tasks, schema aliases) is in place once the project is imported. Every command
prints what it did or why it refused; nothing downloads, trains or writes without being asked to.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from kilearn_run.files import write_json

__all__ = ["DEFAULT", "Settings", "add_commands", "entry", "key_values", "load_teacher", "main", "program"]


@dataclass(frozen=True)
class Settings:
    """What a project's command line passes kilearn-run's commands; the defaults are the `kilearn-run` program's.

    - `prog`: the program, in the texts that name another of its commands ("the folder `<prog> answers` wrote").
    - `records`: the support records folder `gate` writes into; None makes `gate --records` required.
    - `declarations`: the project's onboarding declarations: a callable that registers them with kilearn and returns
      what it registered (`kilearn_run.hub.release`). `gate` calls it before it reads a release and `import-release`
      hands it to the import, which records what it returned. None: kilearn's own declarations.
    - `environment`: the keys of a run's environment record that the dashboard's page shows, in that order (`status`
      prints without them); None: every `*_commit` key a record holds (`kilearn_run.run.dashboard`).
    - `port`: the dashboard's default port; None makes `dashboard --port` required.
    - `notes`: the dashboard's notes, an HTML file of the project's own shown above the runs and read again with every
      refresh (`dashboard --notes` gives another); None: no notes.
    """

    prog: str = "kilearn-run"
    records: Path | None = None
    declarations: Callable[[], Mapping] | None = None
    environment: Sequence[str] | None = None
    port: int | None = None
    notes: Path | str | None = None

    def __post_init__(self):
        if not isinstance(self.prog, str) or not self.prog:
            raise ValueError(f"Settings.prog is the program's name, got {self.prog!r}")
        if self.declarations is not None and not callable(self.declarations):
            raise ValueError(f"Settings.declarations is a callable or None, got {self.declarations!r}")
        # a string is a sequence of strings too: "kilearn_commit" would show the keys k, i, l, n, ...
        if self.environment is not None and (isinstance(self.environment, str)
                                             or not all(isinstance(key, str) for key in self.environment)):
            raise ValueError(f"Settings.environment is a sequence of record keys or None, got {self.environment!r}")
        if self.port is not None and (isinstance(self.port, bool) or not isinstance(self.port, int)
                                      or not 0 <= self.port <= 65535):
            raise ValueError(f"Settings.port is a port number (0 to 65535) or None, got {self.port!r}")
        if self.notes is not None and (not isinstance(self.notes, (str, Path)) or not str(self.notes)):
            raise ValueError(f"Settings.notes is the path of an HTML file or None, got {self.notes!r}")


DEFAULT = Settings()  # the \`kilearn-run\` program's


def key_values(items: list[str] | None) -> dict:
    """`key=value` arguments as a mapping, each value read as JSON where it is JSON and kept as text otherwise."""
    out = {}
    for item in items or []:
        if "=" not in item:
            raise SystemExit(f"expected key=value, got {item!r}")
        k, v = item.split("=", 1)
        try:
            out[k] = json.loads(v)
        except json.JSONDecodeError:
            out[k] = v
    return out


_kv = key_values


def cmd_fetch(args, settings: Settings) -> int:
    from kilearn_run import sources
    from kilearn_run.sources import hub

    task = sources.task(args.source)
    pins = hub.fetch(args.out, repo=task.REPO, revision=task.REVISION, files=task.FILES)
    for remote, pinned in pins["files"].items():
        print(f"{remote}: {pinned['bytes']} bytes, sha256 {pinned['sha256'][:16]}…")
    print(f"pinned {task.REPO}@{task.REVISION[:12]} in {Path(args.out) / 'pins.json'}")
    return 0


def cmd_fetch_release(args, settings: Settings) -> int:
    from kilearn_run.hub.fetch import fetch_release

    record = fetch_release(args.repo, args.revision, args.out)
    print(f"{args.repo}@{args.revision[:12]}: {len(record['files'])} files, {record['total_bytes']:,} bytes, "
          f"record in {Path(args.out) / 'release-files.json'}")
    return 0


def cmd_import_release(args, settings: Settings) -> int:
    from kilearn_run.hub.release import import_release
    from kilearn_run.hub.templates import VARIANTS

    if args.template_variant is not None and args.template_variant not in VARIANTS:
        raise SystemExit(f"unknown template variant {args.template_variant!r}; have {', '.join(sorted(VARIANTS))}")
    record = import_release(args.release_dir, args.out, dtype=args.dtype, source={"what": args.source},
                            template_variant=args.template_variant,
                            template_kwargs=_kv(args.template_kwarg), declarations=settings.declarations)
    shown = {k: record[k] for k in ("architecture", "dtype", "loaded_tensors", "dropped_tensors", "artifact_digest",
                                    "codec")}
    if args.template_variant is not None:
        shown["chat_template"] = record["chat_template"]
    print(json.dumps(shown, indent=1))
    return 0


def cmd_gate(args, settings: Settings) -> int:
    import tempfile

    from kilearn_run.hub import admission

    if settings.declarations is not None:  # the project's, registered with kilearn before the gate reads the config
        settings.declarations()
    records = Path(args.records)
    if args.shrunk:
        with tempfile.TemporaryDirectory() as tmp:
            shrunk = admission.write_shrunk(args.release_dir, Path(tmp) / "shrunk")
            record = admission.gate(shrunk, args.precision, source=args.source, records=records)
    else:
        record = admission.gate(args.release_dir, args.precision, source=args.source, records=records)
    evidence = record["evidence"][args.source]
    print(json.dumps({"passed": record["passed"], "gates": {g: r.get("passed") for g, r in evidence["gates"].items()},
                      "G0_undeclared": evidence["gates"]["G0"].get("undeclared"),
                      "G1": {k: evidence["gates"]["G1"].get(k) for k in ("loaded", "dropped", "mismatches")},
                      "G8": {k: evidence["gates"]["G8"].get(k) for k in ("first_loss", "final_loss", "no_gradient")},
                      "record": str(records / f"{record['architecture']}.{args.precision}.json")}, indent=1))
    return 0 if record["passed"] else 1


def cmd_compile(args, settings: Settings) -> int:
    from kilearn.codec import Codec
    from kilearn_run import sources
    from kilearn_run.data import chat
    from kilearn_run.sources import teacher_answers

    codec = Codec.load(args.tokenizer, template_kwargs=_kv(args.template_kwarg))
    name = args.source.removesuffix("-answers")
    if name not in sources.TASKS:
        have = ", ".join(f"{t}, {t}-answers" for t in sources.TASKS)
        raise SystemExit(f"unknown source {args.source!r}; have {have}")
    task = sources.task(name)
    if args.source == name:
        instruction = task.ANSWER_LINE if args.answer_line else None
        source = task.source_record(args.data, instruction=instruction)
        convs = task.conversations(args.data, limit_per_split=args.limit, instruction=instruction)
    else:
        if not args.answers:
            raise SystemExit(f"{args.source} needs --answers DIR, the folder `{settings.prog} answers` wrote")
        source = teacher_answers.source_record(args.data, args.answers, heldout_every=args.heldout_every,
                                               every_teacher=args.every_teacher, task=task)
        convs = teacher_answers.conversations(args.data, args.answers, heldout_every=args.heldout_every,
                                              limit_per_split=args.limit, every_teacher=args.every_teacher,
                                              task=task)
    location = {"source": str(args.data)}
    if args.source != name:
        location["answers"] = [str(a) for a in args.answers] if isinstance(args.answers, list) else str(args.answers)
    manifest = chat.compile(convs, codec, chat.ChatSpec(seq_len=args.seq_len, max_drop_rate=args.max_drop_rate),
                            args.out, source=source, location=location)
    splits = {k: {kk: v[kk] for kk in ("examples", "tokens", "target_tokens")} for k, v in manifest["splits"].items()}
    print(json.dumps({"digest": manifest["digest"], "splits": splits, "dropped": manifest["counts"]["dropped"],
                      "codec": manifest["codec"]["chat_codec_sha256"],
                      "source": {k: source[k] for k in ("kind", "instruction", "answered", "kept", "kept_from")
                                 if k in source}}, indent=1))
    return 0


def load_teacher(backend, artifact, adapter, *, base_dtype):
    """The model that answers, and its identity in the shard records: a base artifact, or that base with an
    adapter trained on it attached (kilearn refuses an adapter of another base). With an adapter the teacher's
    digest is the adapter's, so shards answered by the bare base and by the adapted one never mix."""
    loaded = backend.load(artifact, base_dtype=base_dtype)
    teacher = {"digest": loaded.manifest["digest"], "artifact": str(artifact)}
    if adapter is not None:
        from kilearn import adapters as ka

        attached = ka.attach(loaded.model, adapter, base_manifest=loaded.manifest)
        teacher = {"digest": attached["digest"], "artifact": str(adapter), "base": teacher}
    return loaded, teacher


def _teacher_of(artifact, adapter) -> dict:
    """The teacher `load_teacher` will name, from the artifacts' manifests, without loading a weight."""
    from kilearn import manifest as mf

    teacher = {"digest": mf.read(artifact)["digest"], "artifact": str(artifact)}
    return teacher if adapter is None else {"digest": mf.read(adapter)["digest"], "artifact": str(adapter),
                                            "base": teacher}


def cmd_answers(args, settings: Settings) -> int:
    """A model's answers to one split of a task (`--source`, GSM8K unless named): the artifact answers every
    question of the shard greedily, with the task's answer-line instruction in the prompt, and each batch is
    appended to the rows file as it finishes, so a restarted job continues. The teacher and the setting are recorded
    before the first row, and a shard begun or resumed with others than its split records is refused before the
    model loads (`teacher_answers.asked`). The record beside the rows is written last; `compile <task>-answers` and
    `score` read only recorded shards."""
    import torch
    from kilearn.codec import Codec
    from kilearn_run import sources
    from kilearn_run.device import backend_for
    from kilearn_run.evals import probes
    from kilearn_run.hashing import sha256_file
    from kilearn_run.sources import gsm8k, teacher_answers

    task = sources.task(args.source)
    try:
        k, n = (int(x) for x in args.shard.split("/"))
        assert 0 <= k < n
    except (ValueError, AssertionError):
        raise SystemExit(f"--shard is K/N with 0 <= K < N, got {args.shard!r}") from None
    artifact = Path(args.artifact)
    codec = Codec.load(artifact.parent / "tokenizer", template_kwargs=_kv(args.template_kwarg))
    instruction = None if args.no_answer_line else task.ANSWER_LINE
    asked = [c for c in task.conversations(args.data, instruction=instruction) if c.split == args.split]
    if not asked:
        raise SystemExit(f"{task.NAME} has no {args.split} split")
    groups = {c.id: c.meta["group"] for c in asked if "group" in c.meta}
    questions = [(c.id, c.messages[0]["content"], c.meta["final_answer"]) for c in asked][:args.limit]
    second_pass = None
    if args.without_target_in:  # before the shards are cut, so the N jobs of a second pass share its questions
        have = teacher_answers.targets(args.without_target_in, split=args.split, task=task)
        questions = [q for q in questions if q[0] not in have]
        second_pass = {"folders": [str(f) for f in args.without_target_in], "questions": len(questions)}
    questions = [q for i, q in enumerate(questions) if i % n == k]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = teacher_answers.shard_name(args.split, k, n)
    rows_path = out / f"{name}.jsonl"
    setting = {"instruction": instruction, "max_new_tokens": args.max_new_tokens, "precision": args.precision,
               "base_dtype": args.base_dtype, "template_kwargs": _kv(args.template_kwarg), "decoding": "greedy",
               "split": args.split}
    if task is not gsm8k:
        setting["task"] = task.NAME  # absent for GSM8K, so its answers from before tasks were named stay one setting
    if args.stage:
        setting["stage"] = args.stage
    if second_pass is not None:
        setting["without_target_in"] = second_pass
    expected = _teacher_of(artifact, args.adapter)
    teacher_answers.asked(out, args.split, name, teacher=expected, setting=setting)  # refused before the load
    done = set()
    if rows_path.exists():
        done = {json.loads(line)["id"] for line in rows_path.read_text(encoding="utf-8").splitlines()}
    todo = sorted((q for q in questions if q[0] not in done), key=lambda q: (len(q[1]), q[0]))  # like lengths together
    backend = backend_for(args.backend)
    loaded, teacher = load_teacher(backend, artifact, args.adapter, base_dtype=args.base_dtype)
    if teacher != expected:  # the files changed between the manifest's read and the load
        raise SystemExit(f"the teacher loaded is {teacher}, not {expected} as its manifest said a moment before")
    print(f"{name}: {len(todo)} questions to answer ({len(done)} already in {rows_path.name})", flush=True)
    answered = len(done)
    with rows_path.open("a", encoding="utf-8") as handle:
        for rows in probes.answer(loaded.model, codec, todo, device=backend.device,
                                  max_new_tokens=args.max_new_tokens, batch_size=args.batch_size,
                                  precision=args.precision, stage=args.stage, task=task):
            for row in rows:
                row.pop("stop_ids")
                if row["id"] in groups:
                    row["group"] = groups[row["id"]]
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            answered += len(rows)
            if (answered // args.batch_size) % 10 == 0:
                print(f"{name}: {answered} of {len(questions)}", flush=True)
    del loaded
    backend.release()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    rows = [json.loads(line) for line in rows_path.read_text(encoding="utf-8").splitlines()]
    record = {"teacher": teacher, "setting": setting, "shard": [k, n], "answered": len(rows),
              "correct": sum(r["correct"] for r in rows), "kept": sum(teacher_answers.kept(r, task) for r in rows),
              "answer_lines": sum("####" in r["reply"] for r in rows), "rows_sha256": sha256_file(rows_path)}
    write_json(out / f"{name}.json", record, indent=1, newline=False)
    print(json.dumps(record, indent=1))
    return 0


def cmd_plan(args, settings: Settings) -> int:
    from kilearn_run import recipe as rc
    from kilearn_run.data import compiled
    from kilearn_run.run.runner import plan

    recipe = rc.load(args.recipe)
    dataset = compiled.read(recipe.data, verify_shards=False)
    print(json.dumps({"recipe": recipe.name, "digest": recipe.digest, "backend": recipe.backend,
                      "params": recipe.params.kind,
                      "precision": recipe.precision, "base_dtype": recipe.base_dtype, "data_digest": dataset["digest"],
                      "plan": plan(recipe, dataset)}, indent=1))
    return 0


def _seed_process(seed: int, by: str) -> dict:
    """Seed the process's global generators from a recipe's seed: Python's `random`, NumPy's, and torch's default
    generator on every device (`torch.manual_seed`: the CPU's, CUDA's when it starts, MPS's). Only a command that owns
    its process does this; a `Runner` in someone else's process leaves the caller's generators alone. The run draws
    nothing from them (its own generators are seeded from the recipe), so its losses and weights are as without; what
    changes is the global state a checkpoint captures, now the same for two runs of one seed. Returns what the run's
    manifest records (`global_rng`)."""
    import random

    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % 2**32)  # NumPy takes 0 to 2**32 - 1
    torch.manual_seed(seed % 2**64)  # torch takes up to 2**64 - 1
    return {"seeded_by": by, "from": "recipe.seed", "seed": seed,
            "python": seed, "numpy": seed % 2**32, "torch": seed % 2**64}


def _seed_process_for(run_dir, by: str) -> dict:
    """`_seed_process` from the seed of the recipe a run's manifest records: a command that goes on with a run in a
    process of its own (`conclude`, `resume`) seeds it as `train` seeded the run's, before the backend is built."""
    from kilearn_run.recipe import from_record
    from kilearn_run.run.folder import RunFolder

    return _seed_process(from_record(RunFolder(run_dir).manifest["recipe"]).seed, by)


def _concluded(folder, *, control_run: bool = False) -> int:
    """A concluded run's summary printed, and the exit status: 0 if it is CONVERGING, else 2."""
    summary = folder.summary
    print(summary["text"])
    print(f"final checkpoint: {summary['final_checkpoint']}")
    if control_run:
        print(f"control run: {summary['control_run']}")
    return 0 if summary["verdict"]["verdict"] in ("CONVERGING",) else 2


def cmd_train(args, settings: Settings) -> int:
    from kilearn_run import recipe as rc
    from kilearn_run.run.runner import Runner

    recipe = rc.load(args.recipe)
    # this command owns its process: its global generators are seeded from the recipe before the backend is built,
    # and the run's manifest records it, and its control's
    seeded = _seed_process(recipe.seed, f"{settings.prog} train")
    runner = Runner(recipe, args.out, name=args.name, global_rng=seeded)
    # refused before it is announced: a run folder there already, a compiled set missing or wrong, a set the recipe's
    # signals do not train on (the run takes the same refusals again, reading the set once)
    runner.check()
    print(f"run {runner.name}: {recipe.steps} steps on {recipe.backend}, writing {Path(args.out) / runner.name}")
    return _concluded(runner.run())


def cmd_conclude(args, settings: Settings) -> int:
    from kilearn_run.run.runner import Runner

    # this command owns its process and may train a control: its global generators are seeded from the run's recipe,
    # as `train` seeds them, before the backend is built; the control's manifest records it
    seeded = _seed_process_for(args.run, f"{settings.prog} conclude")
    return _concluded(Runner.conclude(args.run, global_rng=seeded), control_run=True)


def cmd_resume(args, settings: Settings) -> int:
    from kilearn_run.run.runner import Runner

    # this command owns its process: its global generators are seeded from the run's recipe, as `train` seeds them,
    # before the backend is built (the resume then takes back those the checkpoint captured); a control records it
    seeded = _seed_process_for(args.run, f"{settings.prog} resume")
    return _concluded(Runner.resume(args.run, gone=args.gone, global_rng=seeded))


def cmd_probe(args, settings: Settings) -> int:
    """C4 for a finished run: exact match on the same held-out items of the task its set was compiled from, base
    vs the run's final artifact.

    The items are the split's first `--items`, or for a task that names a `STRATUM` (MATH: its subject) a draw
    stratified by it from `--draw-seed` (`probes.drawn`), recorded with the measurements, in the cache's key and in
    the report: a probe is compared only with one drawn the same way.

    An adapter run loads its base once: the base answers, the adapter is attached to that same model (kilearn's
    `adapters.attach`, which verifies the base and the adapter's files), and it answers again. `--before-cache`
    names a folder of base measurements keyed by the base artifact's digest, the items and the decoding, so a sweep
    over one base measures the base once; the report says where its before came from."""
    import json
    import os

    import torch
    from kilearn.codec import Codec
    from kilearn_run.device import backend_for, first_device
    from kilearn_run.evals import probes
    from kilearn_run.run import convergence
    from kilearn_run.run.folder import RunFolder

    folder = RunFolder(args.run)
    manifest = folder.manifest
    summary = folder.summary
    if summary is None:
        raise SystemExit("the run has no summary yet; probe a finished run")
    recipe = manifest["recipe"]
    base_dir = Path(manifest["base"]["path"])
    final_dir = Path(summary["final_checkpoint"]) / "artifact"
    tokenizer_dir = base_dir.parent / "tokenizer"
    codec = Codec.load(tokenizer_dir, template_kwargs=_kv(args.template_kwarg))
    # a probe answers on one device: a run trained on replicas is probed on the first of its cards, not loaded
    # onto all of them (a run trained on two cards and probed where one is free would ask for cuda:1); with the
    # run's own options, so its CUDA allocator is applied as the backend is built, before CUDA starts, as in the run
    # (a recipe at its defaults records none)
    backend = backend_for(args.backend or first_device(recipe["backend"]), run_options=recipe.get("run_options"))
    is_adapter = recipe["params"]["kind"] == "lora"
    # the prompt is the compiled set's: a set compiled with an instruction is probed with it; --answer-line asks a
    # run trained on bare questions for the answer line, which is what makes its base's replies readable
    from kilearn_run import sources
    from kilearn_run.data import compiled

    source = compiled.read(recipe["data"], verify_shards=False)["source"]
    task = sources.task_of(source)
    if args.draw_seed and not getattr(task, "STRATUM", None):
        raise SystemExit(f"--draw-seed {args.draw_seed}: {task.NAME} names no STRATUM to draw its items by, so its "
                         "probe takes the split's first items whatever the seed")
    items, draw = probes.drawn(recipe["data"], split=args.split, n=args.items, by=getattr(task, "STRATUM", None),
                               seed=args.draw_seed)
    ids = probes.ids_of(items)
    instruction = source.get("instruction")
    if args.answer_line:
        instruction = task.ANSWER_LINE
    setting = {"base_digest": manifest["base"]["digest"], "max_new_tokens": args.max_new_tokens,
               "precision": recipe["precision"], "template_kwargs": _kv(args.template_kwarg),
               "batch_size": args.batch_size, "split": args.split,
               "probe": f"{task.NAME}_exact_match".replace("-", "_")}
    if instruction:
        setting["instruction"] = instruction  # absent when there is none, so earlier base measurements stay valid
    if args.stage:
        setting["stage"] = args.stage  # absent when decoding is not staged, for the same reason
    drew = {} if draw["kind"] == "first" else {"draw": draw}  # absent for the first items, for the same reason
    if drew:
        setting["draw"] = {k: v for k, v in draw.items() if k != "strata"}  # the strata follow from the rest
    cached = None
    if args.before_cache:
        from kilearn_run.hashing import sha256_json

        cached = Path(args.before_cache) / f"{sha256_json({'setting': setting, 'items': ids})}.json"

    def measure(model) -> dict:
        return probes.exact_match(model, codec, task, args.data, items, device=backend.device,
                                  precision=recipe["precision"], batch_size=args.batch_size,
                                  max_new_tokens=args.max_new_tokens, instruction=instruction,
                                  stage=args.stage) | drew

    results = {}
    if cached is not None and cached.exists():
        results["before"] = probes.rescored(json.loads(cached.read_text("utf-8"))) | {"taken_from": str(cached)}
    loaded = None
    if is_adapter or "before" not in results:
        loaded = backend.load(base_dir, base_dtype=recipe["base_dtype"])
    if "before" not in results:
        results["before"] = measure(loaded.model)
        if cached is not None:
            cached.parent.mkdir(parents=True, exist_ok=True)
            scratch = cached.with_suffix(f".{os.getpid()}.tmp")
            scratch.write_text(json.dumps(results["before"] | {"measured_for": str(folder.path)}, indent=1), "utf-8")
            os.replace(scratch, cached)  # two probes of one base may race; either file is the same measurement
    if is_adapter:
        from kilearn import adapters as ka

        ka.attach(loaded.model, final_dir, base_manifest=loaded.manifest)
    else:
        del loaded
        backend.release()
        loaded = backend.load(final_dir, base_dtype=recipe["base_dtype"])
    results["after"] = measure(loaded.model)
    del loaded
    backend.release()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    for when in ("before", "after"):
        probes.record(folder, results[when], when=when, step=0 if when == "before" else summary["final_step"])
        print(f"{when}: {results[when]['mean']:.3f} exact match on {len(items)} items")
    c4 = convergence.task_probe(folder.events())
    out = folder.path / "probes"
    out.mkdir(exist_ok=True)
    report = {"items": ids, "setting": setting, "before": results["before"], "after": results["after"], "C4": c4}
    write_json(out / f"{results['after']['name']}.json", report, indent=1, newline=False)
    print(json.dumps(c4, indent=1))
    return 0


def cmd_score(args, settings: Settings) -> int:
    """The answers folders under a root, scored: exact match, what went wrong, by group, each adapter against its
    base. Reads files only."""
    from kilearn_run.evals import scoring

    versus = []
    for pair in args.versus:
        model, _, other = pair.partition(":")
        if not model or not other:
            raise SystemExit(f"--versus takes MODEL:OTHER, two folder names under the root; got {pair!r}")
        versus.append((model, other))
    result = scoring.table(args.root, split=args.split, versus=tuple(versus))
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(scoring.render(result))
    return 0


def cmd_parity(args, settings: Settings) -> int:
    """The conformance check behind every throughput lever: recompute the artifact's fingerprint
    on this backend under the given contract and settings, and compare with the reference stored at import."""
    import json

    import torch
    from kilearn import fingerprint as fp
    from kilearn_run.device import backend_for

    backend = backend_for(args.backend)
    torch.backends.cuda.matmul.allow_tf32 = bool(args.tf32)
    torch.backends.cudnn.allow_tf32 = bool(args.tf32)
    loaded = backend.load(args.artifact, base_dtype=args.base_dtype)
    descriptor = loaded.manifest["fingerprint"]
    reference = fp.verify(args.artifact, descriptor)
    ids = fp.probe_ids(args.artifact, descriptor)
    values = fp.compute(loaded.model, ids, precision=args.precision)  # a bf16 base comes back held in bf16
    diff = (values - reference).abs()
    result = {"artifact": str(args.artifact), "digest": loaded.manifest["digest"], "backend": backend.facts(),
              "precision": args.precision, "base_dtype": args.base_dtype, "tf32": bool(args.tf32),
              "reference_precision": descriptor["precision"], "reference_runtime": descriptor["runtime"],
              "max_abs_diff": float(diff.max()), "mean_abs_diff": float(diff.mean()),
              "p99_abs_diff": float(diff.flatten().kthvalue(int(0.99 * diff.numel())).values),
              "probes": descriptor["probes"]["count"], "positions": descriptor["probes"]["length"] - 1}
    print(json.dumps(result, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=1), encoding="utf-8")
    return 0


def cmd_profile(args, settings: Settings) -> int:
    """Where a recipe's step time goes on this backend: a few steps of the recipe's own batches, with no run folder.
    Operators by their own device time (forward, backward, optimizer), then module classes by forward time."""
    import json

    from kilearn_run import recipe as rc
    from kilearn_run import site
    from kilearn_run.data import compiled
    from kilearn_run.data.stream import Stream
    from kilearn_run.device import backend_for, profiling
    from kilearn_run.run.runner import build_signals
    from kilearn_run.run.schedule import lr_at

    recipe = rc.load(args.recipe)
    # the recipe's options, so its CUDA allocator is applied as the backend is built, before CUDA starts, as a run
    # applies it; prepare below applies the rest
    backend = backend_for(args.backend or recipe.backend, run_options=recipe.run_options)
    dataset = compiled.read(recipe.data)
    loaded = backend.load(recipe.base, base_dtype=recipe.base_dtype)
    session = backend.prepare(
        loaded, params=recipe.params, precision=recipe.precision, optimizer=recipe.optimizer,
        admit=site.admit_for(recipe.admission), seed=recipe.seed,
        activation_checkpointing=recipe.activation_checkpointing, deterministic=recipe.deterministic,
        tf32=recipe.tf32, run_options=recipe.run_options)
    micro = recipe.batch.rows // recipe.batch.micro_batches
    train = Stream(recipe.data, split="train", batch_size=micro, seed=recipe.seed, seq_len=recipe.batch.seq_len,
                   model_manifest=loaded.manifest, manifest=dataset, length_grouping=recipe.length_grouping,
                   grouping_batches=16 * recipe.batch.micro_batches)
    signals = build_signals(recipe)
    taken = {"steps": 0, "tokens": 0, "passes": 0}

    def step():
        batches = train.step(recipe.batch.micro_batches, positions=recipe.batch.positions, passes=backend.replicas)
        lr = lr_at(taken["steps"], recipe.schedule, lr=recipe.optimizer.lr, total_steps=recipe.steps)
        backend.step(session, batches, signals, max_grad_norm=recipe.max_grad_norm, lr=lr)
        taken["steps"] += 1
        taken["tokens"] += sum(int(b.input_ids.numel()) for b in batches)
        taken["passes"] += len(batches)

    for _ in range(args.warmup):   # the first steps compile kernels and grow the allocator's pool
        step()
    device = next(loaded.model.parameters()).device
    result = {"recipe": recipe.name, "recipe_digest": recipe.digest, "backend": backend.facts(),
              "rows_per_step": recipe.batch.rows, "micro_batches": recipe.batch.micro_batches,
              "positions": recipe.batch.positions, "warmup_steps": args.warmup,
              "operators": profiling.operators(step, device=device, steps=args.steps, top=args.top),
              "modules": profiling.modules(loaded.model, step, device=device, steps=args.steps),
              "memory": backend.memory(), "tokens_per_step": taken["tokens"] / taken["steps"],
              "forward_passes_per_step": taken["passes"] / taken["steps"]}
    ops, mods = result["operators"], result["modules"]
    print(f"{recipe.name}: {ops['seconds_per_step']:.2f} s per step under the profiler; forward "
          f"{mods['forward_s']:.2f} s and the rest {mods['outside_forward_s']:.2f} s with module clocks")
    print(f"operators by {ops['sorted_by']} (share of {ops['total_s']:.1f} s over {ops['steps']} steps)")
    for r in ops["operators"]:
        print(f"  {r['share']:6.1%}  {r[ops['sorted_by']]:9.3f} s  {r['calls']:7d}  {r['name'][:90]}")
    print("module classes by forward time, inclusive (share of the model's forward)")
    for r in mods["modules"][:args.top]:
        print(f"  {r['share_of_forward']:6.1%}  {r['forward_s']:9.3f} s  {r['calls']:7d}  {r['class']}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=1), encoding="utf-8")
    return 0


def cmd_verdict(args, settings: Settings) -> int:
    from kilearn_run.run import convergence
    from kilearn_run.run.folder import MANIFEST, RunFolder
    from kilearn_run.run.runner import judged, rejudge

    for run in (args.run, args.control):  # a verdict of a folder with no run in it would read as one of no steps
        if run is not None and not (Path(run) / MANIFEST).is_file():
            raise SystemExit(f"{run} is not a run folder: it has no {MANIFEST}")
    if args.record:
        summary = rejudge(args.run, reason=args.record, control=args.control).summary
        replaced = summary["supersedes"][0]
        print(summary["text"])
        print(f"recorded; it follows: {replaced['verdict']['verdict']} ({replaced['written']})")
        result = summary["verdict"]
    else:  # as the run judged it: its recorded control (or --control) and its recipe's schedule
        result = judged(RunFolder(args.run), control=RunFolder(args.control) if args.control else None)
        print(convergence.summarize(result))
        if args.json:
            print(json.dumps(result, indent=1))
    return 0 if result["verdict"] in ("CONVERGING",) else 2  # as `train` exits


def cmd_sweep(args, settings: Settings) -> int:
    from kilearn_run.recipe import sweep as sw

    sweep = sw.load(args.sweep)
    for path in sw.write(sweep, args.out):
        print(path)
    print(f"{len(sweep.points)} point(s) of {sweep.name}: " + ", ".join(p.label for p in sweep.points))
    return 0


def cmd_status(args, settings: Settings) -> int:
    from kilearn_run.run.dashboard import collect, render_table, render_text

    view = collect([Path(r) for r in args.runs], environment=settings.environment)
    print(render_table(view, match=args.match) if args.table else render_text(view))
    return 0


def cmd_dashboard(args, settings: Settings) -> int:
    from kilearn_run.run.dashboard import serve

    serve([Path(r) for r in args.runs], args.port, environment=settings.environment,
          notes=Path(args.notes) if args.notes is not None else None)
    return 0



def _whole(low: int, high: int | None = None):
    """An integer flag's type: a whole number from `low` (to `high`), or argparse's refusal."""
    def parse(text: str) -> int:
        try:
            value = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"invalid int value: {text!r}") from None
        if value < low or (high is not None and value > high):
            raise argparse.ArgumentTypeError(f"must be at least {low}, got {value}" if value < low else
                                             f"must be at most {high}, got {value}")
        return value
    return parse


def _runs(parser: argparse.ArgumentParser, command, settings: Settings) -> None:
    parser.set_defaults(fn=lambda args: command(args, settings))


def add_commands(sub, settings: Settings = DEFAULT) -> None:
    """kilearn-run's commands into `sub`, an `ArgumentParser.add_subparsers()` result; each sets `fn`, which takes
    the parsed arguments and returns the exit code."""
    from kilearn_run.hub.templates import VARIANTS  # names only: the module imports nothing but the standard library

    p = sub.add_parser("fetch", help="download a pinned dataset")
    p.add_argument("source", help="a task: gsm8k, gsm-plus, math, or one a project registered")
    p.add_argument("--out", required=True)
    _runs(p, cmd_fetch, settings)

    p = sub.add_parser("fetch-release", help="download a Hugging Face model release at a pinned commit, with hashes")
    p.add_argument("repo")
    p.add_argument("--revision", required=True, help="the repository commit (40 hex), never a branch")
    p.add_argument("--out", required=True)
    _runs(p, cmd_fetch_release, settings)

    p = sub.add_parser("import-release", help="import a Hugging Face release into a kilearn artifact")
    p.add_argument("release_dir")
    p.add_argument("out")
    p.add_argument("--dtype", choices=("fp32", "bf16"), required=True)
    p.add_argument("--source", required=True, help="what this release is, e.g. Qwen/Qwen3.5-0.8B-Base@dc7cdfe")
    p.add_argument("--template-kwarg", action="append", help="chat-template argument pinned in the codec, key=value")
    p.add_argument("--template-variant", metavar="NAME",
                   help="import this edit of the release's chat template, pinned to its hash, where the release's own "
                        "trains an answer after another prompt than it serves (kilearn_run.hub.templates): "
                        + ", ".join(sorted(VARIANTS)))
    _runs(p, cmd_import_release, settings)

    p = sub.add_parser("gate", help="run kilearn's CPU onboarding gate and write its record into a support records folder")
    p.add_argument("release_dir")
    p.add_argument("--records", default=settings.records, required=settings.records is None,
                   help="the support records folder the record is written to" + (
                       f" (default: {settings.records})" if settings.records is not None else ""))
    p.add_argument("--precision", choices=("fp32", "bf16", "bf16-narrow"), required=True)
    p.add_argument("--source", required=True)
    p.add_argument("--shrunk", action="store_true",
                   help="gate the release's config shrunk to small sizes with random weights (a model too large for "
                        "a CPU gate); the import's strict load is the name identity of the real weights")
    _runs(p, cmd_gate, settings)

    p = sub.add_parser("compile", help="compile a source into token shards through the model's codec")
    p.add_argument("source", help="a task (gsm8k, gsm-plus, math) or its teacher answers (gsm8k-answers, ...)")
    p.add_argument("--data", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seq-len", type=int, required=True)
    p.add_argument("--max-drop-rate", type=float, default=0.0)
    p.add_argument("--limit", type=int, default=None, help="conversations per split, for a smoke set")
    p.add_argument("--template-kwarg", action="append")
    p.add_argument("--answer-line", action="store_true",
                   help="a task: append its request for the '####' answer line to every question")
    p.add_argument("--answers", metavar="DIR", action="append",
                   help=f"<task>-answers: a folder `{settings.prog} answers` wrote; given again, another teacher, used "
                        "where the ones before it have no target for a question")
    p.add_argument("--every-teacher", action="store_true",
                   help="<task>-answers: every teacher's distinct correct reply is an example, so a question can "
                        "have several worked solutions (default: the first teacher's that has one)")
    p.add_argument("--heldout-every", type=int, default=16,
                   help="<task>-answers: every Nth kept train row goes to the heldout split")
    _runs(p, cmd_compile, settings)

    p = sub.add_parser("answers", help="a model's greedy answers to a task's split: a score, or targets for a run")
    p.add_argument("artifact", help="the teacher: a kilearn artifact folder with its tokenizer beside it")
    p.add_argument("--source", default="gsm8k", help="the task: gsm8k (default), gsm-plus or math")
    p.add_argument("--data", required=True, help="the task's source folder (pins.json and its files)")
    p.add_argument("--out", required=True)
    p.add_argument("--split", default="train")
    p.add_argument("--shard", default="0/1", help="K/N: every Nth question starting at K, for N jobs side by side")
    p.add_argument("--limit", type=int, default=None, help="only the first questions of the split, for a smoke run")
    p.add_argument("--stage", type=int, default=0,
                   help="decode this many tokens at a time and drop the finished rows in between; 0 decodes each "
                        "batch until its longest reply ends")
    p.add_argument("--backend", required=True)
    p.add_argument("--precision", choices=("fp32", "bf16", "bf16-narrow"), required=True)
    p.add_argument("--base-dtype", choices=("fp32", "bf16"), required=True)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--template-kwarg", action="append")
    p.add_argument("--no-answer-line", action="store_true", help="ask the bare question")
    p.add_argument("--adapter", default=None,
                   help="an adapter artifact trained on that base (RUN/checkpoints/final/artifact): the teacher "
                        "is the base with it attached")
    p.add_argument("--without-target-in", metavar="DIR", action="append",
                   help="a second pass: ask only the questions that have no target in this answers folder "
                        "(repeatable), for instance again with more new tokens where the replies were cut off")
    _runs(p, cmd_answers, settings)

    p = sub.add_parser("plan", help="what a recipe would run; runs nothing")
    p.add_argument("recipe")
    _runs(p, cmd_plan, settings)

    p = sub.add_parser("train", help="run a recipe")
    p.add_argument("recipe")
    p.add_argument("--out", required=True)
    p.add_argument("--name", default=None)
    _runs(p, cmd_train, settings)

    p = sub.add_parser("conclude",
                       help="finish a run that failed after its final checkpoint: controls, verdict, summary")
    p.add_argument("run")
    _runs(p, cmd_conclude, settings)

    p = sub.add_parser("resume", help="continue a run that stopped before its final checkpoint, from its latest one, "
                                      "in its own folder")
    p.add_argument("run")
    p.add_argument("--gone", action="store_true",
                   help="the run's process is gone though its status still says running (it was killed)")
    _runs(p, cmd_resume, settings)

    p = sub.add_parser("probe", help="C4 for a finished run: exact match, base vs final, same held-out items")
    p.add_argument("run")
    p.add_argument("--data", required=True, help="the source folder of the run's task (pins.json and its files)")
    p.add_argument("--items", type=int, default=200)
    p.add_argument("--split", default="test")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-new-tokens", type=int, default=320)
    p.add_argument("--backend", default=None, help="override the recipe's backend, e.g. torch:cuda:0")
    p.add_argument("--stage", type=int, default=0,
                   help="decode this many tokens at a time and drop the finished rows in between; 0 decodes each "
                        "batch until its longest reply ends")
    p.add_argument("--template-kwarg", action="append")
    p.add_argument("--answer-line", action="store_true",
                   help="ask for the '#### <number>' line even if the run's set was compiled without it; the "
                        "report is then gsm8k_exact_match_answer_line.json")
    p.add_argument("--before-cache", metavar="DIR", default=None,
                   help="a folder of base measurements keyed by base digest, items and decoding: read if present, "
                        "written if not")
    p.add_argument("--draw-seed", type=int, default=0,
                   help="the seed of a draw stratified by the task's STRATUM (MATH: subject); a task without one "
                        "takes the split's first items, and refuses a seed other than 0")
    _runs(p, cmd_probe, settings)

    p = sub.add_parser("score", help="answers folders under a root as a table: exact match, groups, gain over base")
    p.add_argument("root", help="a folder of answers folders, one per model")
    p.add_argument("--split", default="test")
    p.add_argument("--json", default=None, help="also write the table to this file")
    p.add_argument("--versus", action="append", default=[], metavar="MODEL:OTHER",
                   help="also pair two folders with one another on the same questions; may be given more than once")
    _runs(p, cmd_score, settings)

    p = sub.add_parser("parity", help="recompute an artifact's fingerprint on a backend and compare with its reference")
    p.add_argument("artifact")
    p.add_argument("--backend", required=True, help="e.g. torch:cuda:0 or torch:mps")
    p.add_argument("--precision", choices=("fp32", "bf16", "bf16-narrow"), required=True)
    p.add_argument("--base-dtype", choices=("fp32", "bf16"), required=True)
    p.add_argument("--tf32", action="store_true")
    p.add_argument("--out", default=None)
    _runs(p, cmd_parity, settings)

    p = sub.add_parser("profile", help="where a recipe's step time goes: operators and module classes, no run folder")
    p.add_argument("recipe")
    p.add_argument("--backend", help="override the recipe's backend")
    p.add_argument("--warmup", type=_whole(0), default=3)
    p.add_argument("--steps", type=_whole(1), default=3)
    p.add_argument("--top", type=_whole(1), default=40)
    p.add_argument("--out")
    _runs(p, cmd_profile, settings)

    p = sub.add_parser("verdict", help="compute a finished run's verdict again, as the run judges it (exit status 2 "
                                       "unless CONVERGING, as train)")
    p.add_argument("run")
    p.add_argument("--control", default=None, help="judge against this control run, not the one the run records")
    p.add_argument("--json", action="store_true")
    p.add_argument("--record", metavar="REASON", default=None,
                   help="write the verdict into the run: a verdict event and a summary that keeps the one it replaces")
    _runs(p, cmd_verdict, settings)

    p = sub.add_parser("sweep", help="expand a sweep into one recipe per point and a sweep.json")
    p.add_argument("sweep")
    p.add_argument("--out", required=True)
    _runs(p, cmd_sweep, settings)

    p = sub.add_parser("status", help="every run under the given folders, in the terminal")
    p.add_argument("--table", action="store_true", help="main runs side by side: losses, speed, memory, task probe")
    p.add_argument("--match", default="", help="with --table, only runs whose name contains this")
    p.add_argument("--runs", action="append", required=True)
    _runs(p, cmd_status, settings)

    p = sub.add_parser("dashboard", help="the runs on a page at 127.0.0.1")
    p.add_argument("--runs", action="append", required=True)
    p.add_argument("--port", type=_whole(0, 65535), default=settings.port, required=settings.port is None)
    p.add_argument("--notes", default=settings.notes,
                   help="an HTML file shown above the runs, read again with every refresh")
    _runs(p, cmd_dashboard, settings)


def main(argv: list[str] | None = None, settings: Settings = DEFAULT) -> int:
    parser = argparse.ArgumentParser(prog=settings.prog, description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_commands(parser.add_subparsers(dest="command", required=True), settings)
    args = parser.parse_args(argv)
    return args.fn(args)


# What a command raises when its input is not what it should be, as opposed to a bug: a file or folder missing,
# unreadable or in the way (OSError), a value, text or file that is wrong (ValueError: RecipeError, DatasetError,
# CodecError, json's and the codec's decode errors and the commands' own refusals among them), YAML that does not
# parse, a model kilearn refuses to train or load, and data that drops more than its limit. Matched by name in the
# modules already imported, so the command line imports nothing more to tell them apart.
_REFUSALS = (("yaml", "YAMLError"), ("kilearn.onboard", "NotOnboarded"), ("kilearn.model", "StrictLoadError"),
             ("kilearn.data", "DropLimitExceeded"))


def _refused(error: BaseException) -> bool:
    if isinstance(error, (OSError, ValueError)):
        return True
    return any(isinstance(error, kind) for kind in
               (getattr(sys.modules.get(module), name, None) for module, name in _REFUSALS) if isinstance(kind, type))


def program(main: Callable[[list[str] | None], int], prog: str, argv: list[str] | None = None) -> int:
    """What a console script runs: `main(argv)`, with a refusal printed as one line on stderr, `<prog>: error: ...`,
    and exit status 1, as argparse prints a wrong flag (status 2). Anything else is a bug and keeps its traceback;
    KILEARN_RUN_TRACEBACK=1 keeps a refusal's too. `main` itself still raises, for tests and for callers that catch."""
    try:
        return main(argv)
    except Exception as error:
        if os.environ.get("KILEARN_RUN_TRACEBACK") or not _refused(error):
            raise
        what = str(error) if type(error).__module__.startswith("kilearn") or isinstance(error, OSError) \
            else f"{type(error).__name__}: {error}"
        print(f"{prog}: error: {what}", file=sys.stderr)
        return 1


def entry() -> int:
    """The `kilearn-run` console script: `main` under `program`."""
    return program(main, DEFAULT.prog)


if __name__ == "__main__":
    sys.exit(entry())
