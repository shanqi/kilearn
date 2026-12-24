# kilearn-run

Framework services on kilearn. `kilearn-run` depends on kilearn; kilearn never imports `kilearn_run` (`tests/test_layers.py`).
It holds what a training framework needs around kilearn's core: today, recipes and sweeps, the run folder, the record of
the software a run used, the schedule and the verdict, the runner, data and sources, rollouts, evals, a dashboard of
run folders, the device backends and how a run uses its device, model releases from the Hugging Face Hub made into
kilearn artifacts, and a command line over all of them, `kilearn-run`.

```bash
.venv/bin/python -m pip install -e './run[dev]'
.venv/bin/python -m pytest -q run/tests
```

## The command line (`kilearn_run.cli`, `kilearn-run`)

`kilearn-run fetch`, `fetch-release`, `import-release`, `gate`, `compile`, `plan`, `train`, `verdict`, `conclude`,
`resume`, `parity`, `profile`, `probe`, `answers`, `score`, `sweep`, `status` and `dashboard`: each prints what it did
or why it refused, and nothing downloads, trains or writes without being asked to (`kilearn-run --help`, and each
command's).
A refusal (a file or folder that is missing, unreadable or in the way; a recipe, record, release or flag that is
wrong) is one line on stderr, `kilearn-run: error: ...`, with exit status 1, as argparse prints a wrong flag with status
2. Anything else is a bug and keeps its traceback; `KILEARN_RUN_TRACEBACK=1` prints a refusal's traceback too.

A project runs the same commands under its own program and adds its own beside them:

```python
import argparse
from pathlib import Path

from kilearn_run import cli

settings = cli.Settings(prog="a-project", records=Path("support"), declarations=None,  # or the project's
                        environment=("a_project_commit", "kilearn_commit"), port=8790)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="a-project")
    sub = parser.add_subparsers(dest="command", required=True)
    cli.add_commands(sub, settings)  # kilearn-run's commands, under the project's name
    ...                              # the project's own: sub.add_parser(...).set_defaults(fn=...)
    args = parser.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(cli.program(main, "a-project"))  # a refusal as one line, exit status 1
```

- `prog` names the program where a command names another ("the folder `a-project answers` wrote").
- `records` is the support records folder `gate` writes into; without one, `gate --records DIR` is required.
- `declarations` registers the project's onboarding declarations with kilearn before a gate reads a release, and is
  handed to `import-release`, which records what it returned.
- `environment`, `port` and `notes` are the dashboard's: the environment keys a run's row on its page shows, the
  default port, and an HTML file of the project's own shown above the runs (`dashboard --notes` gives another);
  without a port, `dashboard --port` is required. `status` prints without them.
- `Settings` checks its fields when it is made: `prog` a nonempty name, `declarations` a callable or None,
  `environment` a sequence of key names (one string is refused, since it would read as its letters), `port` a whole
  number from 0 to 65535 or None, `notes` a path or None.
- Admission for `train`, `conclude`, `resume` and `profile`, the tasks `fetch`, `compile`, `answers`, `probe` and
  `score` know, and the schema names `plan` reads are what the project registered with kilearn-run (its site, its
  tasks, its aliases), in place once the project is imported.
- `profile` and `probe` build their backend with the recipe's run options (a probe, the run's), as the runner does,
  so a recipe's CUDA allocator is applied as the backend is built, before CUDA starts.
- `cli.program(main, prog)` is what the `kilearn-run` console script runs (`cli.entry`): a project's console script runs
  its own `main` under it, so its commands refuse as kilearn-run's do. `main` itself still raises, for tests and callers
  that catch.

## Recipes (`kilearn_run.recipe`)

A recipe is a training run as data: YAML validated into frozen dataclasses (`load`, `from_dict`). Every field is
declared: there is no default for a required field and no unknown key, so a misspelt field is refused by name and a
recipe that leaves a decision out is refused, not completed with a guess. The canonical JSON digest of the resolved
recipe (`Recipe.digest`) identifies the experiment.

- **Fields added later may be left out,** and their absence means what a recipe meant before they existed, so the
  recipes and digests of earlier runs stay what they were: `run_options` (below), `params.ranks`, `params.init`, and
  `beta` and `ce`, which only the pair signal takes (and requires), `smoothing` and `avoid`, which only the closed_set
  signal takes (and requires), and its optional `avoid_floor`, any signal's `coefficient` (its loss times that,
  kilearn's `Weighted`), and `eval.draw` (below). A recorded recipe is read with `from_record`, which fills a field
  the schema gained after the run with the value that reproduces what the run did.
- **The held-out rows** are the `eval.rows` first rows of `eval.split`, in id order, unless `eval.draw` (`{by: <a
  meta key>, seed: <a whole number>}`) draws them across that key (`compiled.draw`, as a probe draws by a task's
  `STRATUM`: MATH's first test rows by id are all algebra, `by: subject` gives each subject its share). The rows are
  the same at every evaluation; each evaluation's event records the draw and its strata, a shuffled-labels control
  is paired with its run only when they drew alike, and a key the held-out rows lack is refused before the model
  loads (`draw.by`). A pair set draws pairs, by their chosen rows' records.
- **The signal kinds are a registry.** `ce`, `pair`, `soft` and `closed_set` are built in. A project that trains another kind
  through its own loop registers it, `register_signal_kind("name", by="project")`; a recipe then names it like the
  others, and its digest is the one it would have had were the kind built in. `signal_kinds()` lists them with who
  added each.
- **The rules a recipe is checked against:** a bf16-stored base trains adapters only (trainable weights keep fp32
  masters) and not under the fp32 contract; `max_grad_norm` is positive and finite or null; a step's rows divide into
  its micro-batches; a positions budget holds at least one row; signals and controls do not repeat.
- `with_overrides(recipe, {"optimizer.lr": 3e-4})` replaces dotted fields and checks the result again.
- A whole valid recipe to start from, every field in it, is `kilearn_run.testing.VALID` (the tiny copy task's):
  `python -c "import yaml; from kilearn_run import testing; print(yaml.safe_dump(testing.VALID))" > base.yaml`.
- Importing `kilearn_run.recipe` needs no torch, and neither does building a recipe that gives no `run_options`
  (`load`, `from_dict`, its digest). A recipe that gives them imports `RunOptions`, and with it torch, to check them.

## Sweeps (`kilearn_run.recipe.sweep`)

A sweep names a recipe and its points; each point is a whole recipe with its own name (`<sweep>-<label>`), digest and
run folder, and `<sweep>.sweep.json` names them all.

```yaml
name: lr
recipe: base.yaml                                      # relative to this file
fixed: {controls: [], checkpoint.every: 0}             # applied to every point
grid: {optimizer.lr: [5.0e-5, 1.0e-4, 2.0e-4]}         # the product of its axes, labelled by value
points:                                                # fields that move together, labelled by hand
- {label: r16, set: {params.rank: 16, params.alpha: 32.0}}
```

Nothing is defaulted: a sweep with neither a grid nor points is refused, and so is a point that sets no field,
repeats another, or sets a field the sweep fixes. A relative `base`, `data` or `params.init` that a sweep sets is
resolved against the sweep's folder (`recipe.resolved`, as `recipe.load` resolves a recipe's against its own), so a
point written anywhere loads as the recipe, and digest, that sweep.json names.

## The run folder (`kilearn_run.run`)

The only interface between a run and what reads it: the verdict, a dashboard, a person.

```
runs/<run-id>/
  manifest.json   written before step 0, never overwritten
  metrics.jsonl   one line per optimizer step
  events.jsonl    evaluations, checkpoints, resumes, refusals, the verdict
  status.json     running | finished | failed | stopped, with a heartbeat
  summary.json    written once at the end; amended only with what it replaces kept inside
  checkpoints/    the runner's checkpoints (preflight, every N steps, final)
  resumes/NNN/    what a stopped attempt wrote after the checkpoint a resume went on from (`Runner.resume`)
  probes/         task probe reports (`kilearn-run probe`; the verdict reads its events), shown by the dashboard
```

Runs are immutable like artifacts: a folder that exists is refused. Every text file is UTF-8 JSON, non-finite numbers
are written as null, and a line is written whole and flushed, so a reader on another machine never sees half a
record. `find_runs(roots)` finds every folder holding a `manifest.json`.

`kilearn_run.run.environment.environment(project=, root=, marker=, source=, distribution=)` is the record of the
software a run used: Python, the platform, the installed versions of the pinned packages (kilearn and kilearn-run always
among them), and its code. For kilearn, kilearn-run and the project it gives a commit (`<key>_commit`) and a SHA-256 of the
files (`<key>_source_sha256`); the project's name is its key, kilearn's are `kilearn` and `kilearn_run`. `code_from` says where
each came from, which is how its commit was found and what its digest covers:

| `code_from` | commit | digest |
|---|---|---|
| `checkout` (the project's own: `marker` is a folder only it has; `source`, a sequence of paths, is required, and at least one of them must be in the checkout) | git's, "-dirty" when anything under `source` differs | the files under `source`, as they are |
| `git install` | the install record's (direct_url.json) | the installed files |
| `stamped build` (a wheel built from `git archive`: how a kit for a node is built) | the build stamp's | the installed files |
| `unstamped build` (a wheel whose stamp names no commit: built from a working tree, or its stamp removed, edited or unlisted since the install; `unknown` says which) | None | the installed files |
| `editable install`, `not installed` | None | None |

Installed files are every file of the distribution's top-level packages, compiled ones and the build stamp left out,
so one commit has one digest whether it was installed from git or from a stamped wheel; when any differs from what
was installed (the hashes in its RECORD, the stamp's too), was added or is missing, the commit gains "-dirty", so a
kit edited by hand says so. The build stamp is `_build.json` in each package, `{"commit": "$Format:%H$"}` in the checkout
and marked `export-subst` in .gitattributes, so `git archive <commit>` writes the commit in; a project that wants its
own wheels named does the same in its package. Nothing is a silent None: `unknown` names every commit or digest that
is None, with why.

`kilearn_run.files` writes a file whole (`write_json`, `write_text`: through `<name>.tmp`, then renamed), each caller
keeping its own JSON format. `kilearn_run.hashing` has the digests the rest uses: `sha256_json` (kilearn's canonical
JSON), `sha256_text`, and `sha256_file`, which streams a file and gives its size too.

## The schedule and the verdict (`kilearn_run.run.schedule`, `kilearn_run.run.convergence`)

`schedule.lr_at(step, spec, lr=, total_steps=)` is the learning rate at an optimizer step, a pure function of the step
so that a resumed run computes the same value: a linear warmup from `lr / warmup_steps` (never 0), then constant,
linear or cosine decay to `lr * min_lr_ratio` at the last step.

`convergence.verdict(folder, control=, expected_lr=)` decides, from a run folder alone and against numbers it names,
whether the run learned:

| Check | Passes when |
|---|---|
| C1 train trend | the last window's mean is below the first window's by more than twice the standard error of the difference, and log-loss over the second half does not trend upward (Mann–Kendall, two-sided 5%) |
| C2 held-out | the paired bootstrap interval of (last − first) per-example held-out losses lies below zero |
| C3 health | every gradient norm finite, nothing quarantined, the learning rate followed its schedule, no failure in training |
| C4 task probe | (when a probe ran) the paired interval of (after − before) excludes zero; a before and an after are paired only when they drew their items the same way |

CONVERGING when C1–C3 pass; DIVERGING when the loss rises, a held-out loss is not finite (recorded as null) or C3
fails; FLAT when nothing moved beyond noise; INCONCLUSIVE with too little to decide, or when a shuffled-labels control
learned too. `convergence.summarize` is the paragraph a person reads.

## The site (`kilearn_run.site`)

A project built on kilearn-run has a few things that are one per process: the record of the software its runs used, how
it admits an architecture to train, and its options for each kind of device. It registers them together, once:

```python
from kilearn_run import site

site.register(site.Site(name="a-project", environment=environment, admission=admission,
                        device_defaults=device_defaults))   # the project's own functions, below
```

- `environment()` returns the run's environment record (`kilearn_run.run.environment.environment(project=...)` with the
  project's checkout). Without it a run records the software without a project's commit.
- `admission(policy, records_dir)` returns the `admit(model, precision)` a backend's `prepare` takes, for a recipe's
  admission policy and a support-records folder (None: the project's own). It must pickle (a `functools.partial` of a
  module-level function) for replicas. Without it a run admits through kilearn-run's own admission
  (`hub.admission.admit`, below) under the recipe's policy and through the records folder the run is given, and its
  record says so (`"by": "kilearn_run.hub.admission"`).
- `device_defaults(device_type)` returns `RunOptions` fields for a kind of device; a backend calls it when it starts
  and when it prepares, and it may raise to refuse. A replicated backend hands its replicas the options replica 0's
  process resolved, so a site registered where a spawned replica does not import it (in a command's `main`, say)
  still reaches them; a replica whose process has a site of its own uses that.

A second project's site is refused, so which admission or defaults a run got never depends on import order. What a
project adds to open-ended sets goes into their own registries: signal kinds (`recipe.register_signal_kind`), tasks
and connectors (`sources.register`, `sources.register_connector`), read checks (`data.checks.register`), and schema
aliases (`data.compiled.register_alias`).

## Data (`kilearn_run.data`) and sources (`kilearn_run.sources`)

A compiled set is token shards per split with a content-addressed manifest, `dataset.json`, schema `kiln.dataset/1`
(stored format names are kept as first written, so existing files stay readable).
The digest leaves out `location` (where the tokenizer, records and source folders were on the compiling machine), so
the same data compiled elsewhere has the same digest. `read()` verifies the digest and every shard's bytes.

- **Compilers:** `chat` (conversations through kilearn's codec; compiler version `kiln.chat/1`), `pairs` (a chosen and
  a rejected reply, two rows a pair), `soft` (a teacher's probabilities for each token it wrote).
- **Streams:** `stream.Stream` reads one split in a seeded order, resumable by position, with length grouping and a
  positions budget that packs a step's rows into forward passes; `PairStream` and `SoftStream` for pair and soft sets.
- **Aliases:** a set written under another schema name is read through `compiled.register_alias(name, leaves_out=,
  location=, codec_paths=, by=)`: its own digest rule, and where it kept its paths. Only `kiln.dataset/1` is written.
- **Read checks:** `data.checks.register(ReadCheck(name, applies, at_start, before_batch, by))`: a stream runs every
  check whose `applies(manifest)` holds when it is made and before each batch (a set read only while consent holds).
  A set whose `source` is people's records (`kind: records`), or names one anywhere inside it (a mixture holding a
  records set's rows), is refused unless a registered check applies to it (`consent.unchecked`, `checks.from_records`):
  the project that compiled it registers its consent check before reading it.
- **Tasks:** a task is a source that is also a benchmark: a module with every name in `sources.REQUIRED` (`NAME`,
  `REPO`, `REVISION`, `FILES`, `ANSWER_LINE`, `APART`, `verify`, `source_record`, `conversations`, `read_answer`,
  `same_answer`; `cluster` and `STRATUM`, the meta key a probe draws its items across, are optional). GSM8K, GSM-Plus
  and MATH are built in, with a teacher's-answers source over any task; a project adds its own with
  `sources.register(module, by=)`. A task's name may not end in `-answers` (`compile <task>-answers` names its
  teacher's answers), and one repository is read by one task (`task_of` finds a compiled set's task by it).
- **Teacher's answers:** `answers` records each shard's teacher (its digest, and its base's for an adapter) and
  decoding setting in `asked-<split>-<K>of<N>.json` before the shard's first row, and checks them before the model
  loads: a shard begun or resumed with another teacher or setting than any shard of the split records is refused,
  naming what differs (`answers.asked`), and so are rows no record speaks for (`answers.unrecorded`).
- **Connectors:** `sources.register_connector(name, connect, by=)`, a named function from a project's export to kilearn
  records, for a command line to call by name.

## The runner (`kilearn_run.run.runner`)

`Runner(recipe, out_root, backend=, records_dir=)` runs one recipe on one backend into one run folder (schema
`kiln.run/1`): the manifest before step 0, a metrics line per step, evaluations and checkpoints as events, the
verdict as the summary, and the shuffled-labels control as a folder of its own. It builds `ce`, `pair` and `soft`
signals (`kilearn_run.signals`: PairPreference and SoftTargets, registered in kilearn's signal registry); a kind a project
registered for its own loop is refused with what the project said it trains on. `build_signal` also builds
`closed_set` (kilearn's ClosedSet: a cross-entropy over each loss position's candidate tokens, listed in the batch's
teacher), which the runner does not train: a compiled set has no candidates, so a project's loop builds its batches. A recipe whose signals the set
cannot train is refused before the model loads, and a run's `name` is one folder under `out_root` (nonempty, no
`/`, not `.` or `..`); `Runner.check()` takes those refusals, and the folder already there or a compiled set missing,
edited or corrupted, for a caller that says where a run is written before it starts (`kilearn-run train`).
`plan(recipe, dataset)` is what a run makes of a compiled set, as its manifest records it and `kilearn-run plan` prints
it. Admission and the environment record come from the site. `Runner.conclude` finishes a run
whose training completed and whose conclusion did not; `judged` computes a run's verdict again as the run judges it
(its recorded control, its recipe's schedule for C3), and `rejudge` records it. `kilearn-run verdict` prints it (and
records it with `--record`), with exit status 2 unless it is CONVERGING, as `train` exits.

A main run whose training stopped before its final checkpoint (it failed, or its process is gone) resumes in its own
folder from its latest checkpoint: `Runner.resume(run_dir)`, or `kilearn-run resume RUN_DIR`, which exits as `train`
does. The recipe is the one in its manifest, on the same base and compiled set; the weights, the optimizer's state, the
step counts, the data position and the global generators are taken back (an adapter's checkpoint keeps the fp32
masters of a base held in bf16, and the generators, beside it, in the train state `kilearn_run.run.state` writes and
reads for the runner and the RL trainer alike; a backend's `save` refuses a train state for an adapter rather than
drop it), so on the same backend the steps from there are the
ones the run would have made, to the bit. What the stopped attempt wrote after that checkpoint (its metrics, its
events, a checkpoint it did not finish) is set aside under `resumes/NNN/`, a `resumed` event records the resume, and
the run goes on to its final checkpoint, controls and verdict as a run does. Refused before anything is loaded or
written: a control (it is trained again by concluding its main run), a run that has its final checkpoint (`conclude`
it), one without a checkpoint (run the recipe again), and one whose status says it is running, unless `gone`
(`--gone`) says its process is gone.

The global random generators (Python's `random`, NumPy's, torch's on every device) belong to the process's owner.
Every draw a run makes is from a generator of its own, seeded from the recipe, so its losses and weights do not depend
on them; a checkpoint captures them for a resume. Library calls (a `Runner` used in someone else's process, loading,
attaching) leave the caller's globals alone; only the command-line entries, `kilearn-run train`, `conclude` and
`resume` (or a project's program running them), which own their process, seed them from the recipe's `seed` before
the backend is built, and say so to the runner (`Runner(global_rng=)`, `Runner.conclude(global_rng=)`,
`Runner.resume(global_rng=)`). The manifest of a run they train (a control, for `conclude`) records that, and from
what (`global_rng`); two runs of one recipe then save the same RNG state.

`kilearn_run.testing` holds the helpers kilearn-run's own tests share (a valid recipe and its variants, the copy task, a
bf16 base, an admission through gated support records, the signal kinds and the environments put back after a block
with `isolated_signal_kinds` and `isolated_environments`, and the site with `isolated_site`, whose block starts with no
site and so may register another project's); it is part of the package, as `kilearn.testing` is of kilearn's.

## RL (`kilearn_run.rl`)

Reinforcement learning on environments. An environment (`kilearn_run.envs`) runs an episode: the policy, served by an
OpenAI-compatible server, is called as often as the episode needs, and each call is recorded as the server saw it
(`kilearn_run.serve.Call`). A step's groups (`rl.groups`) try each task the curriculum draws K times, grade the tries
and turn the calls of the groups that count into rows (`rl.rows`); the curriculum (`rl.curriculum`) learns which tasks
to draw from how their groups went. Each of these modules' docstrings says how. A suite whose tasks are played in
different ways is one environment through `envs.dispatch.Dispatch`: each task is played, classified and graded on the
environment that suits it, under the sampling and timeout its case asks for, and `describe` records the routing.
`rl.trainer` is the only RL module that imports torch, so the sampling side runs without a training stack. The
trainer and the rows were `kilearn_run.stages.rollout` and `kilearn_run.stages.rows`, which still export the names they
did.

A step draws its tasks in waves by default: each wave's tries all end before the next wave is drawn.
`GroupSampler(window=True)` draws them in a sliding window instead, so the workers do not wait on a wave's slowest
try.
- It holds a task for each mixed group the step still lacks and, past them, at most `ahead` tries (2 x `workers` by
  default) of tasks the step may not need. It draws more as each group settles.
- What it draws and keeps depends on the groups' outcomes in draw order, never on timing.
- Each round's record counts what it drew and dropped: `dropped_groups`, `dropped_tries` and `dropped_ms`.
- The sampler's settings record "window" only when it is on. So a run recorded before the window existed resumes with
  waves, and is refused a window.

`rl.trainer` is one policy step on rollouts: `Row` (ids, the sampled positions, the sampler's log-probabilities,
a reward and an advantage), `collate` and `pack` into kilearn batches, and `RLTrainer`, which keeps the base loaded and one
LoRA adapter with its optimizer across rounds. Turning a rollout system's own records into rows is the caller's. Its
`pg_form` picks the policy gradient's form ("masked", "ppo" with `pg_band`, "tis" with `pg_cap`), and `gate` (a
`kilearn.signals.MismatchGate`) refuses a round whose trainer sits too far from its sampler before anything moves,
tightened once to the first passing round's own measurement. Each round reports what it measured (`mismatch`).
`rl.rounds.train_rounds(updates=N)` makes N updates a round on its rows (1 by default): each after the first runs them
again, ungated (`gated=False`), the ratio to the sampler then bounded by the policy gradient's band (the "ppo" clip or
the "masked" band; the "tis" form, whose ratio is 1 at every step, is refused). On the
replicated backend a whole step (`step`) takes one signal and refuses a gate; a round made a part at a time
(`RLTrainer.begin`, what `rl.rounds.train_rounds` makes) takes a KL beside the policy gradient and the gate there too,
and the trainer shares its start adapter and KL reference with every replica (`share`). A row may carry its sampler's
routing (`Row.routing`, the experts a mixture-of-experts sampler chose at each position it ran forward); a step and the
trainer's scoring replay it (`kilearn.routing`), on all of a step's rows or none, and the round reports how many
positions it replayed and where the trainer would have chosen other experts (`routing`). `RLTrainer.soup` writes the
weighted mean of saved adapters' updates, such as the run's own rounds, as one adapter (`kilearn.adapters.soup`), from
the model it holds, which then trains on as it was.

The two sides of an RL run (`rl.rounds`: the sampling side, `Rollouts.run`, and the training side, `train_rounds`) each
run in a process of their own and share only a rounds folder. Their code is in `rl.sampling` and `rl.training`, and
the folder's protocol in `rl.folder`, `rl.resume` and `rl.parts`; every name stays importable from `rl.rounds`.
What the training side calls on its trainer is `rl.rounds.RoundTrainer`: `begin` (a round's update, a
`TrainerUpdate`: `add` each part, then `finish` or `discard`), `gap`, `save` and `soup`. `RLTrainer` is one, and so is
`testing.rl.FakeTrainer`. What it reads only where a trainer has it is `StatefulTrainer` (`save_state` and `resume`:
a train state beside each adapter, and a resume) and `TrainerDetails` (`settings`, `facts`, `seconds` and `init` for
the run's records, `refusals`, and the `signal` and `recipe` a run's arguments are checked against).

- **What each side ran on.** `init/run.json` holds each side's settings and, beside them, what each side ran on:
  - "environment", by side: its software (`site.environment()`: Python, the platform, the pinned packages, and the
    code by commit and digest). The two sides may run on different machines.
  - "backend": the trainer's `facts()`: its device, memory and library versions. A trainer without `facts` records
    None.
  - "server": what the server says it is (`Server.info()`) and what it was started with (`Rollouts(startup=)`, the
    record `serve.vllm.check_startup` returned to whoever started the server and checked it).
  - A resume compares the settings only. What each side runs on may change across a resume, and each resume records
    its own: `resumes/NNN/resume.json` for the training side, `resumes/NNN/sampling.json` for the sampling side.

- **A round's adapter before its record.** The training side marks a round's adapter `SAVED` as soon as it is
  saved. It then saves the trainer's state and the round's record (`step.json`) and marks the round `TRAINED`.
  - The sampling side serves the adapter at `SAVED`, so its next round starts while the rest is saved. `TRAINED`
    still means all a resume needs of the round is on disk.
  - A run whose training side writes no `SAVED` (one recorded before it) is served at `TRAINED`.
  - A run that ends between the two resumes after the round before. The resume sets aside the adapter served early,
    the record of serving it (`next.json`) and any round sampled from it. A server that kept running unloads it.
- **Heartbeats.** Each side holds a heartbeat there while it runs: `ALIVE.<side>`, with its process (a token, pid,
  host and start time) and its last beat.
  - A thread of the side's own refreshes it every `Folder(beat=)` seconds (5 polls by default). A side blocked in a
    long step (a server's load, a probe, a long update) keeps beating.
  - A second process started for a side that another process holds and beats is refused before it writes anything.
- **A side killed without a word.** A side killed by kill -9 or a lost machine writes no `FAILED`, but its heartbeat
  stops changing.
  - Once it has not changed for `Folder(stale=)` seconds, the side is lost. The seconds are counted by the clock of
    the process looking, so another host's clock never counts.
  - The default is 120 s or 10 beats, whichever is longer, and at least 3 beats. That is twice the 60 s a default NFS
    mount may cache a file's attributes, and leaves room for a stalled file system or a paused process.
  - The other side marks it ended, "lost" (`ENDED.<side>`), and STOPs the run. It stops waiting within that bound
    rather than the folder's `timeout` (2 h).
- **A normal end.** A side that ends after all its rounds writes `ENDED.<side>` "rounds", then `STOP`.
  - If the other side was asked for more rounds, it stops at once rather than wait out the folder's `timeout` for a
    round that never comes. A training side so stopped ends "stopped"; a sampling side's `done.json` says
    "training ended".
  - A `STOP` after `done.json` whose "ended" is "rounds" is a normal end, not a stopped run.
  - On a shared file system the training side's `STOP` may show before the last `TRAINED` it wrote. The sampling side
    keeps waiting for a round that `ENDED.training` counts as trained, so it still serves the last adapter.
- **A stop in the middle of a round.** A side that sees `STOP` or `FAILED` stops at once, the sampling side in the
  middle of a round too.
  - While it rolls a round, a thread looks for them at every poll, and for its own heartbeat taken by another process.
  - The round ends where it is (`GroupSampler.collect(stop=)`): no try starts and no group settles after it. The tries
    already running end first, since an environment's try cannot be cut short.
  - The round is not rolled: no records, no `ROLLED`, and `done.json` counts the rounds before it. A resume sets it
    aside and rolls it again.

An RL run that ended before its last round (a side died, or was stopped) resumes in its rounds folder: each side is
started again with `resume=True` (`rl.rounds.train_rounds`, `Rollouts.run`), built as it was. Each side's settings are
checked against those init/run.json holds, and a side whose settings differ is refused before it writes anything.
A callable or class the record names by module and name (`rl.groups.described`: a publish step, the probe, the
signal, the curriculum's class or its evolver's, the refusals) is the same where the name it recorded imports to
today's: one moved behind a re-export at its old name still resumes. A partial's arguments are compared as they are,
and a function's local (`<locals>`) by its name alone; a name is imported only where the two differ. The training
side waits for both sides of the earlier run to have ended.

- A side has ended once it has written `ENDED.<side>` and taken its heartbeat away. A side whose heartbeat has gone
  stale was killed without a word: the resume marks it lost, with no marking by hand.
- Only a run from before heartbeats needs a side marked by hand (`Folder.mark_ended`).
- A side of the earlier run that still beats while that run is not stopped is running, so the resume is refused.

The training side then takes back its last trained round's adapter and state (`RLTrainer.resume`:
the optimizer's state, the step counts, the fp32 masters of a base held in bf16, the KL reference and the gate), and
sets the rest aside under `resumes/NNN/`; the sampling side takes back the curriculum (`Curriculum.restore`; an
evolver keeps its own state with `state` and `restore`) and serves the last adapter under the name the run gave it.
The resumed run then makes the steps the run would have made, to the bit, where the server samples the same for the
same request (`test_rl_rounds.py`).

`kilearn_run.testing.rl` holds the RL tests' harness:
- `WordsRun`: both sides of a whole run on the tiny model, built as a run's processes build them, on `words_recipe`'s
  recipe. kilearn's trainer runs on the CPU, on a device, or on replicas, and a vLLM stand-in (`LocalServer`) serves
  the toy `words_env`.
- Fakes of a run's parts, with no model and no server: a trainer (`FakeTrainer`), a server (`FakeServer`), and both
  sides on a scripted environment (`both_sides`).

## Evals (`kilearn_run.evals`)

- **The task probe** (`evals.probes`): exact match on a task's items before and after a run, for the verdict's C4.
  `items(set_dir, split=, n=)` takes the first items of a compiled set's split; `drawn(set_dir, split=, n=, by=,
  seed=)` draws them across a task's `STRATUM` instead (MATH's first items by id are all algebra): each subject its
  share of n by largest remainder, within it the items whose SHA-256 of seed and id is smallest (`compiled.draw`).
  `kilearn-run probe` draws so for a task with a `STRATUM` (`--draw-seed`, 0 by default) and records the draw in the
  probe's setting, its cache key and its event, so a before and an after drawn differently are never paired; a task
  without one takes the first items, and its records are what they were. `exact_match` renders each question
  through the artifact's codec, decodes greedily with the model's own `generate` (`greedy`; `stage=` decodes that
  many tokens at a time and drops finished rows), reads the reply by the task's rule and records every reply;
  `record` writes the probe event the verdict reads. `answer` is the same decoding for any `(id, question, gold)`
  list, a batch at a time, and a batch that does not fit the card's memory is decoded in halves (`in_halves`).
- **Scores** (`evals.scoring`): `table(root, split=, versus=)` reads every answers folder under a root, scores each
  again from its replies by today's rule, splits the wrong ones by what went wrong (cut off, no answer line, a wrong
  answer), and pairs each adapted model with its base by digest, and any two folders with one another, by a paired
  bootstrap over questions (or over clusters of questions, where the task has them); `render` is the table as text.
- **Text measures** (`evals.text`): a draft against the real text it stands in for, as words: the longest shared run
  of words, repeated 4-grams, unigram F1 (`overlap`); `share_interval` is the 95% bootstrap interval of a mean over
  people, each counted once.

## Backends (`kilearn_run.device`)

A backend owns where and how kilearn's step runs, never what it computes (`base.Backend`: `facts`, `load`, `prepare`,
`step`, `evaluate`, `save`, `synchronize`, `release`, `memory`; a step a few micro-batches at a time, where `streams`:
`begin`, `accumulate`, `finish`, `discard`; `share`). `backend_for(name)` builds the one a recipe names:

| Name | Backend |
|---|---|
| `torch:cpu`, `torch:mps`, `torch:cuda[:N]` | `torch_backend.TorchBackend`: kilearn's loop on one PyTorch device |
| `torch:cuda:0,1,...` | `replicated.ReplicatedBackend`: a process per device, each running kilearn's `step_loss` on its share of a step's forward passes, one weighted all-reduce a step; the step is the one-process step, and the replicas' parameters are compared before every save. A step a few micro-batches at a time shares each call's passes out the same way, and sums the replicas' shares at `finish` (kilearn's `loop.finish(reduce=)`) |
| `mlx` | refused: a recipe may name it, and it has no passing conformance record yet |

- **`load`** is kilearn's strict load in the stored dtypes (`checkpoint.load(stored_dtypes=True)`): a base stored in bf16
  (its fp32 islands in fp32) comes back held in bf16 and frozen, and `precision.assert_base_dtype` refuses a base in
  another dtype than the recipe declares, never casts it. On a CUDA device that shares the host's memory (it reports
  itself integrated: a DGX Spark's GB10), the weights file is dropped from the page cache once the model is on the
  device (`torch_backend.cool`, `posix_fadvise` `DONTNEED`), and `seconds["drop_cache"]` records it: the read-through
  leaves the whole file cached, and there that cache competes with the run (a 27B load on a Spark left 45-48 GB
  cached and stalled the next adapter save, 2026-12-10). A CUDA backend's facts say so (`shares_host_memory`).
- **`prepare(loaded, params=, precision=, optimizer=, admit=, ...)`** ends in kilearn's `loop.start(admit=)`. Admission
  is the caller's: `admit(model, precision)` returns the record a run keeps or raises, under the project's policy and
  support records. It must pickle (a module-level function or a `functools.partial` of one) so that a replicated
  backend can send it to its replicas; a replicated `prepare` refuses, by name, an `admit` that does not. Rows are
  never packed here.
- **A recipe's CUDA allocator** (`run_options.allocator`) is applied when the backend is built for the recipe,
  `backend_for(name, run_options=recipe.run_options)` (the runner and the rollout trainer do so): CUDA reads it once,
  when it starts, which a `load` does. When the recipe gives none, or the backend is built without a recipe, the
  project's allocator for the device (its site's `device_defaults`) is set then instead. When neither gives one, a
  CUDA backend sets kilearn-run's default, `defaults.CUDA_ALLOCATOR` (`expandable_segments:True`), unless the job's
  environment sets the allocator (`PYTORCH_ALLOC_CONF` or `PYTORCH_CUDA_ALLOC_CONF`), which CUDA then reads as it is;
  CPU and MPS get none. A recipe that wants the allocator's own behaviour says `expandable_segments:False`. `prepare`
  refuses a recipe whose allocator differs from the one applied then (a recipe that gives none runs with the
  default); a backend that applied none when it was built applies a recipe's allocator at `prepare`, as before. A
  CUDA backend's facts name the setting CUDA read and where it came from (`allocator`: `recipe`, `project`,
  `environment` or `kilearn-run`). A backend refused as it is built puts the allocator's environment back as it was,
  so the next backend starts clean.
- **How a run uses its device** is `RunOptions` (below), built by `defaults.run_options` from the recipe's
  `run_options` record, over the project's options for the device, with the recipe's own `activation_checkpointing`,
  `deterministic` and `tf32`.
- **A project's options for a device** are its site's `device_defaults` (`kilearn_run.site`, above), read through
  `defaults.for_device`: a backend calls it when it starts on a device, before anything touches the device, and again
  when it prepares a model. It may raise, to refuse to run. Without a site a backend starts with no options of a
  project's (on CUDA, kilearn-run's allocator default, above). On MPS the allocator watermarks and
  the rotary wrapper are applied at start and load, so a recipe may restate them, not change them.
- `profiling` reads a step two ways, per operator and per module class; `passes.spread` shares a step's passes out
  over devices that run at once; `torch_backend.read_through` reads a weights file through once before it is mapped.
- `import kilearn_run.device` loads no torch: its names are imported on first use.

**Checking a device before it trains** (`kilearn_run.selfcheck`): `python -m kilearn_run.selfcheck --backend
torch:cuda:0,1 --out selfcheck.json` runs the device tier, cases shipped in the wheel, on the devices a recipe's
backend names (`make t1 DEVICE=mps` from a checkout) and writes a record of each case; see
[VERIFICATION.md](../VERIFICATION.md#the-device-tier-t1).

## The dashboard (`kilearn_run.run.dashboard`)

A read-only view of run folders. It reads them and nothing else: it writes nothing and sends nothing anywhere.

```python
from pathlib import Path

from kilearn_run.run import dashboard

view = dashboard.collect([Path("runs")])        # one JSON-able view: each run, its curves, verdict, checkpoints
print(dashboard.render_text(view))              # the same in the terminal
print(dashboard.render_table(view, match="lr")) # main runs side by side, oldest first: how a sweep is read
dashboard.serve([Path("runs")], 8790)           # a page at 127.0.0.1:8790 that reads the view every 10 s
dashboard.serve([Path("runs")], 8790, notes=Path("docs/notes.html"))  # with the project's notes above the runs
```

- A main run and the controls that name it (`control_of`) form one group. A control names its main run by the path
  on the machine that ran it, so groups are made by folder name, and a folder copied back from another machine
  groups the same.
- A run whose status is `running` and whose heartbeat is older than `STALE_S` (180 s) shows as making no progress.
- A task probe's report in the run's `probes/` folder shows as its before and after means and its paired
  difference, `IMPROVED`, `REGRESSED` or `UNRESOLVED` by whether the 95% interval excludes zero.
- What a project chooses is passed in. `port` has no default: the caller picks it, and 0 takes a free one; `serve`
  prints the port it listens on. `environment` names the keys of a run's environment record
  (`kilearn_run.run.environment`) the view shows, in that order. A key the record lacks shows as None, and a value
  that is not text as its JSON. Left out, it is every `*_commit` key the record holds, sorted. A run's file that is
  not JSON (damaged, or not UTF-8) shows as missing, and the other runs show as before.
- `notes` is an HTML fragment of the project's own (a summary table, say), shown above the runs. It is read again
  with every refresh, so an edit shows within 10 s without a restart, and replaced on the page only when it changes,
  so an open `<details>` in it stays open. It is shown as written: it is the project's file, and nothing in it comes
  from a run folder. A notes file that cannot be read (missing, not UTF-8) shows as one line saying why, and the runs
  show as before. The view holds it as `notes`: `{"path", "html"}`, `{"path", "error"}`, or None without one.
- The page answers only a request that names this machine as its host (`127.0.0.1`, `localhost`, `[::1]`), and
  refuses any other with 403: a web page whose own name is pointed at 127.0.0.1 (DNS rebinding) reads nothing.

## Model releases (`kilearn_run.hub`)

A release on the Hugging Face Hub becomes a kilearn artifact in two steps, each with a record of what it did.

```python
from kilearn_run.hub import fetch, release

fetch.fetch_release("Qwen/Qwen3.5-0.8B-Base", "<40-hex commit>", "releases/qwen")  # every file, hashed
fetch.verify_release("releases/qwen")                                             # re-hashed later
release.import_release("releases/qwen", "bases/qwen-fp32", dtype="fp32", source={"what": "Qwen3.5-0.8B-Base@<commit>"},
                       template_kwargs={"enable_thinking": False}, template_variant="qwen3.5-thinking-off")
```

The same import from the command line:

```bash
kilearn-run import-release releases/qwen bases/qwen-fp32 --dtype fp32 --source "Qwen/Qwen3.5-0.8B-Base@<commit>" \
    --template-variant qwen3.5-thinking-off --template-kwarg enable_thinking=false
```

- **Fetch** (`fetch`): the file list and sizes come from the Hub at a pinned commit; a branch name is refused. Every
  file is downloaded, its size and (for LFS files) its SHA-256 checked against the Hub's, and `release-files.json`
  (`kiln.release-files/1`) holds each file's hash and size. `verify_release` re-hashes the files against it; it does
  not read the schema name, so a record a project wrote under its own name verifies the same.
- **Import** (`release`): the release is read as its index declares it, kilearn's onboarding declaration renames and
  drops what it says (a multimodal wrapper's prefix, a vision tower, an MTP head), and the text model is loaded
  strictly: no tensor missing, none unexpected, every shape equal. `dtype` is how the base is stored: fp32 for a
  base that trains, bf16 for a frozen adapter base, its declared fp32 islands kept in fp32. The artifact folder holds
  `artifact/` (the kilearn checkpoint), `tokenizer/` (the codec's files and the release's licence and notices) and
  `release.json` (`kiln.release/1`). Imports are immutable, and a failed one leaves nothing. A project whose
  imports predate the name registers the names it wrote (`release.register_alias(name, by=)`), and `read` reads
  those records as written.
- **Template variants** (`templates`): where a release's own chat template trains an answer after another prompt
  than the one it serves (kilearn's codec refuses that), `import_release(template_variant=)` (on the command line,
  `--template-variant NAME`) imports an edit of it, pinned to the template's SHA-256 and to the text it replaces,
  found exactly once. The template edited is the release's `chat_template.jinja`, or the `chat_template` of its
  `tokenizer_config.json` where it ships no such file, and the edit is the artifact's `chat_template.jinja`.
  `release.json` records both hashes; an unknown name is refused, and nothing is written.
  `gemma4-thinking-off` is Gemma 4's and `qwen3.5-thinking-off` is Qwen3.5's (Qwen3.5-0.8B-Base, whose own template
  no template argument admits): with thinking off, each starts every earlier answer with the empty thinking block
  the generation prompt ends with. For conversations with earlier answers, a serving engine must be given the edited
  template (`--chat-template-file`) to serve exactly what was trained; single-exchange tasks, gsm8k among them, serve
  byte-identically either way.
- **Admission** (`admission`): `admit(model, precision, policy=, records=, label=, declarations=)` passes when kilearn's
  `onboard.require()` finds a support record in the project's folder (`records`, recorded as `label`), in kilearn's
  package, or in a records directory an installed package contributes (`kilearn.contracts`), in that order; the
  admission records the folder its record came from. From kilearn's package on, the first record found decides: a
  contributed record never admits what kilearn's own record refuses. `strict` raises with every refusal; `experimental` records them. `gate(..., records=)` writes a record
  into the project's folder. `write_shrunk(release, out)` writes a release's text model at small sizes with random
  weights, every config key kept, for a CPU gate of a release too large to gate whole. kilearn's own
  `kilearn.cli.onboard --shrunk` does the same for the release configs kilearn ships, with other sizes and weights.

A project's own onboarding declarations (for an architecture kilearn does not declare whole) are passed in:
`import_release(declarations=)` takes a callable, called first, that hands them to kilearn's registry
(`onboard.register`, `onboard.extend`) and returns what the record keeps of them; without it the record holds
`onboard.registered()`. `admit(declarations=)` takes their name, recorded as given.

## Run options (`kilearn_run.device.RunOptions`)

Every option of how a run uses its device is a typed field. It is applied in one place, and recorded in one
canonical form.

| Field | Default | Acts on | What it does |
|---|---|---|---|
| `recompute` | `None` | the model | `kilearn.model.Recompute(every=N)` or `Recompute(keep_every=K)`: which decoder layers make their activations again in the backward pass |
| `sdp_backends` | `None` (torch's flags untouched) | the process | which kernels scaled-dot-product attention may use, of `cudnn`, `efficient`, `flash`, `math`; the others are switched off |
| `tf32` | `None` (untouched) | the process | TensorFloat-32 for fp32 matrix products and cuDNN, both flags set to the value |
| `deterministic` | `None` (untouched) | the process | `torch.use_deterministic_algorithms(value)` |
| `allocator` | `None` | the process, CUDA only | the CUDA caching allocator's settings (`"expandable_segments:True"`), set as `PYTORCH_ALLOC_CONF` |
| `compile` | `()` | the model | the module classes whose forward `torch.compile` fuses, one compiled function a class |
| `mps_fp32_rotary` | `False` | the model, MPS only | rotary embeddings computed with MPS autocast off, as on CUDA |
| `mps_gated_delta_blocks` | `False` | the model, MPS only | the gated delta rule of linear-attention layers (Qwen 3.5, Qwen 4) solves each chunk by a block inverse instead of `torch.linalg.solve_triangular`, which is slow on MPS (`gated_delta_by_blocks`) |
| `mps_high_watermark`, `mps_low_watermark` | `None` | the process, MPS only | the MPS allocator's watermarks, as fractions of `torch.mps.recommended_max_memory()` |
| `mps_pool_trim` | `False` | each step, MPS only | the pool's unused buffers handed back around a step (`around_step`) |
| `head_chunk` | `None` (every position, the model's own forward) | each step | the chunked head: a step scores only the positions its signals weigh, the output layer applied this many rows at a time and made again in the backward pass, so it holds one chunk's logits, not the batch's `[B, T, V]`; taken by `kilearn.loop.start` only where the run's support record certifies the architecture's output-layer split (G9) |

```python
from kilearn.model import Recompute
from kilearn_run.device import RunOptions

options = RunOptions(recompute=Recompute(keep_every=3), sdp_backends=("efficient", "flash", "math"))
options.apply_process("cuda:0")            # before the device is first used: the allocators read their settings once
facts = options.apply(model, "cuda:0")     # apply_process again (idempotent), then the model's options, once
with options.around_step(model, "cuda:0"):
    ...                                    # one training step
digest_part = options.record()             # {"recompute": {"keep_every": 3}, "sdp_backends": ["efficient", "flash", "math"]}
```

### The rules

- **The default is the behaviour without kilearn-run.** `RunOptions()` changes no torch flag, no environment
  variable and no module (tested by snapshotting all of them). The one default a backend adds is on CUDA, the
  allocator's expandable segments when nothing else gives an allocator ("Backends", above); it is not a field's
  default, so a recipe's record and digest are as they were.
- **`record()` holds only the fields that differ from their defaults.** Its values are plain JSON: a pattern as
  `Recompute.record()`, and names as sorted lists. `RunOptions().record()` is `{}`, so a recipe that holds the
  record, and leaves it out when empty, keeps the digest it had. `RunOptions.from_record(r)` gives the same options
  back, and refuses a key that is not a field.
- **A field's meaning never changes.** A new meaning gets a new field, so a record read later means what it meant
  when it was written. Collections of names are sets: `("math", "flash")` and `("flash", "math")` are one option and
  one record.
- **An option for one kind of device acts only on that kind.** The facts list it under `skipped` elsewhere. A recipe
  runs on another machine unchanged, and its facts say what acted.
- **One source for each allocator setting.** If the environment already sets an allocator or MPS watermark to
  another value, it is refused rather than silently overridden. A CUDA allocator setting is refused once CUDA has
  started without it.
- **Model options are applied once per model, in a fixed order:** the recompute pattern, then the MPS rotary wrapper,
  then the MPS gated-delta rule, then compilation. Compiling a class whose instances already have their own forward is refused, and so is a
  class the model does not have.

### In place of environment variables

| Instead of | `RunOptions` |
|---|---|
| a checkpointing flag plus an environment variable "keep every K-th layer" | `recompute=Recompute(every=1)` or `Recompute(keep_every=K)` |
| an environment variable that turns cuDNN's attention off | `sdp_backends=("efficient", "flash", "math")` |
| an environment variable naming classes to compile | `compile=(...)` |
| recipe fields `tf32` and `deterministic` | `tf32=`, `deterministic=`, carried in from the recipe's own fields (which stay recipe fields) |
| `PYTORCH_CUDA_ALLOC_CONF` in a job's environment | `allocator=` |
| MPS watermarks set by the backend at start | `mps_high_watermark=`, `mps_low_watermark=` |
| a rotary wrapper and a pool trim always on, on MPS | `mps_fp32_rotary=True`, `mps_pool_trim=True` |

### The gated delta rule on MPS (`mps_gated_delta_blocks`)

Without flash-linear-attention (as on a Mac), a gated-delta-rule layer runs transformers' `torch_chunk_gated_delta_rule`,
which solves each 64-token chunk's unit lower-triangular system with `torch.linalg.solve_triangular`. On MPS that call
is most of the layer: for one Qwen 3.8 27B layer at 2,560 tokens on an M5 Max, 233 ms of a 234 ms forward, and 568 ms
forward and backward. With the option, each chunk's inverse is formed by recursive 2 x 2 blocks and applied with
matrix products, and the rest is transformers' algorithm: 177 ms forward and backward, and a 64-layer Qwen 3.8 27B LoRA
step about 1.9 times as fast (about 94 tokens a second against 49 at 2,560 a pass; 2026-12-10). Output, final state and
every input's gradient agree with transformers' function to fp32 rounding, including keys pulled together with beta
near 1 and no decay, where a cheaper product form of the inverse overflows fp32 (tested). The function is replaced, once,
in the transformers module that defines the layer, for every model of that module in the process; the replacement calls
transformers' own function for tensors off MPS and for packed sequences (`cu_seqlens`), so nothing changes there.

### What runs where

The tests run on CPU, plus MPS where the machine has it. Four options act only on CUDA, or have effects
measurable only there: `sdp_backends` (beyond CPU's dispatch), `tf32`, `deterministic`, and `allocator`. Their
process effects (flags and environment) are tested everywhere. What they do to a CUDA run is not tested here; check it
with a short run on each GPU kind before depending on them.
