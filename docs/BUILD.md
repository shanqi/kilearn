# Build and validate

For a fresh machine, start with [the new-machine guide](NEW-MACHINE.md); this page is the reference behind it.

The workspace contains three Python distributions: `kilearn`, the optional `kilearn-cloud` contracts package, and `kilearn-run`, the framework services on kilearn (`run/`, [its README](../run/README.md)). `kilearn` imports as `kilearn`, `kilearn-cloud` as `kilearn_cloud` and `kilearn-run` as `kilearn_run`. Stored format names (`kiln.manifest/2`, `kiln_manifest.json` and the others) are kept as first written, so existing files stay readable.

## Dependency boundaries

kilearn's base installation provides the records contract and its validation dependency. Training adds the pinned numerical and model stack. The development extra includes training and test dependencies. The optional cloud package provides execution contracts and depends only on JSON Schema validation; it does not install kilearn, Torch, or cloud SDKs and does not execute workloads. kilearn-run depends on kilearn with its training extra; kilearn never imports `kilearn_run` (`run/tests/test_layers.py`).

Install all three local projects for the complete workspace checks. One command lets the resolver select this workspace's kilearn distribution:

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -e './kilearn[dev]' -e './cloud[dev]' -e './run[dev]'
```

Editable installations support development. Distribution checks must additionally install built wheels in a separate environment and run from an unrelated directory, so source files cannot hide missing package resources or undeclared dependencies.

All three package projects declare an explicit source directory for editable installs. This makes normal imports from
the workspace root resolve to the same runtime packages as isolated imports, including the packaged examples.
After updating packaging metadata in an existing environment, reinstall the editables to refresh their import paths:

```bash
.venv/bin/python -m pip install --no-deps --no-build-isolation -e ./kilearn -e ./cloud -e ./run
```

That refresh command uses the already installed build tools and dependencies; use the full installation command
above for a new environment.

kilearn remains usable without the cloud and run packages. For a core-only development environment, omit
`./cloud[dev]` and `./run[dev]` from the installation and run each package's tests from its own project directory. Conversely,
contract-only development needs just `pip install -e './cloud[dev]'` followed by tests from `cloud/`.
The root commands intentionally require all three packages so the complete workspace is covered.

The reusable isolation check runs all three suites in separate isolated Python processes from a temporary directory:

```bash
make test-isolated
```

Use `--require-wheels` when validating non-editable installations; it also forbids this checkout's own package sources (`kilearn/kilearn`, `cloud/kilearn_cloud`, `run/kilearn_run`), so a test reads a package's files where the wheel installed them. Add `--forbid-root /path/to/unavailable/source` to reject file reads and imports from another checkout during the checks.

## Tests

```bash
make test
```

The root `pytest.ini` collects all three packages and the tools' own tests (`tools/tests`) with importlib mode, so
their identically named test modules do not collide. The root `conftest.py` loads the installed packages before
collection can create namespaces from the outer project directories, and guards kilearn's own support records: a
test that writes, changes or deletes anything in the `support` folder of the kilearn it imported fails, and so does the
run (`tools/records_guard.py`). kilearn's and kilearn-run's test conftests register the same guard, for a run of one
suite alone, which takes the suite's directory as its root and does not load the root `conftest.py`. A test that
leaves a registry changed (a kilearn-run signal kind registered outside `kilearn_run.testing.isolated_signal_kinds()`,
say) fails the same way, and so does the run (`tools/registry_guard.py`, registered by the root conftest and each
suite's).
`.venv/bin/python -m pytest -q` is the equivalent direct command; workspace checks require all three
packages installed. `make test-isolated` runs the same suites against installed packages from a neutral directory
and reports success only when pytest succeeds.

Override the interpreter when needed, and pass extra pytest arguments through `PYTEST_ARGS`:

```bash
make test PYTHON=/absolute/path/to/venv/bin/python PYTEST_ARGS="-p no:cacheprovider --durations=20"
```

The unit suites use tiny models and synthetic records. They do not need a dataset, downloaded model weights, network access or a GPU. Additional dataset, hardware, serving-engine, and real-history evaluations are distinct gates described in the design and package documentation.

## Continuous integration

[`.github/workflows/t0.yml`](../.github/workflows/t0.yml) runs the T0 tier
on GitHub Actions for every push to `main`, every pull request, and on request. Two jobs run in parallel on
Linux without a GPU, so between them the two supported Python versions and the two ways of installing the packages
are both covered at the cost of one, and each of the two runs as eight parts, so sixteen jobs in all, beside `ships`, which decides
what runs, and `tests` (both below). `packages` builds and tests the wheels on
every push to `main`, on a manual run, and on a pull request that changes what the packages ship; on any other pull
request its eight parts start and pass at once without building, so that pull request's work is `suite` (with the
support records, `records.yml`), to halve its share of the account's concurrent jobs. The parts start all the same
because they are required checks: a matrix job skipped as a whole reports none of them by name, and the pull request
would stay blocked with every check green.
A first job, `ships`, decides: for a pull request it reads `git diff --name-status --find-renames` of the merge
commit against the base, and [`tools/what_ships.py`](../tools/what_ships.py) says true when a `pyproject.toml`,
`MANIFEST.in` or `LICENSE` changed, or `tools/verify_installation.py`, `tools/t0_halves.py`, its plan
`tools/t0_parts.json`, the `Makefile` or `t0.yml`, or a file was added, deleted,
renamed, copied or retyped under `kilearn/kilearn/`, `cloud/kilearn_cloud/` or `run/kilearn_run/`. An edit to the body of a
file already shipped runs no wheels; the editable suite runs it. `ships` fails when it cannot decide (a failing
`git diff`, a crash of the tool), so the wheels are never skipped with nothing red. A failure that only the built wheels show could otherwise merge
unseen. A push to `main` is its own concurrency group, its commit, so every merge gets its own run, and a later merge
never replaces it.

Tests run against the installed wheels too, and a test can fail only there: for example, a test that reads a
checkout fixture through a package's path (`onboard.__file__`) passes from the checkout and fails against the wheels.
So a pull request that ships nothing else but adds or changes test files (`test_*.py` under `kilearn/tests/`,
`cloud/tests/` or `run/tests/`) runs a third job, `tests`: it builds the wheels as `packages` does and runs just those
files against them, from a neutral directory (`tools/verify_installation.py --require-wheels --file PATH ...`).
`ships` lists the files. A changed `conftest.py`, `tools/records_guard.py` or `tools/registry_guard.py` (which
the conftests load into every test), or a changed file that `tools/t0_halves.py` spreads over the parts
by case (`BY_CASE`), turns the whole `packages` job on instead, since one job could not hold every test it touches in
twenty minutes. A test finds its own data from its own file (`Path(__file__).parent / "fixtures"`), never through a
package's path.

| Job | Python | Install | Runs |
|---|---|---|---|
| `ships` | the runner's | none | `tools/what_ships.py` on a pull request's diff: whether `packages` runs, and which test files `tests` runs |
| `tests` | 3.13 | the built wheels, as `packages` | `tools/verify_installation.py --require-wheels --file ...`: the pull request's test files, from a neutral directory |

The two that run every test:

| Job | Python | Install | Runs |
|---|---|---|---|
| `suite`, parts 1 to 8 | 3.12, the oldest supported | editable, from the checkout | `make test` from the root with `--part 1/8` to `--part 8/8`, and `--durations=20` so the slowest cases are in the log |
| `packages`, parts 1 to 8 | 3.13 | the built wheels with their `dev` extras, into a clean interpreter | `tools/verify_installation.py --require-wheels --part 1/8` to `8/8`: the three suites from a neutral directory, every import, and every read of a package's file, required to come from the installed wheel |

A test file belongs to exactly one part, and which one is a function of the file's name within its suite
([`tools/t0_halves.py`](../tools/t0_halves.py)): the eight parts of a job together run every test of that install
mode once, a file is in the same part in both install modes, a file's tests stay in one process in their usual
order, and adding a file moves no other. `--part N/M` is the root `conftest.py`'s option and works on any machine;
the log of a run says which part it is, how many tests it holds, and how many of its files the plan does not name.
For eight parts the function is a plan, [`tools/t0_parts.json`](../tools/t0_parts.json), written by
[`tools/t0_plan.py`](../tools/t0_plan.py) from what each test took on CI, so that the parts end together; for any
other count, and for a file added since the plan, it is the hash of the name (a new file goes to one of the parts the
plan keeps for new files). One part failing does not cancel the others.

Each part keeps what its tests took, as an artifact of the run named `t0-times-<job>-part-<N>`: every test's own
seconds, and apart from them each fixture of a wider scope that cost a second or more, and which files use the shared
ones. A shared fixture costs a part its whole set-up once if any of its tests uses it, so the plan keeps the files
that use a costly one (30 s or more) to some parts and puts the rest beside them. Until 2026-12-24 that was the
two-bit shape records (`kilearn/tests/conftest.py`), 110 to 230 s by the runner's processor, which every part set up
while the split was by hash alone (until 2026-12-19) and six of the eight parts after; since then a shape is gated
in the first test of a part that names it (`shape_records`), a few seconds a shape, inside that test's own time.
Since the same fixture does the same work on every runner, the set-ups of the shared fixtures also give each
processor's pace, and the plan is made at the pace of the median runner. When the parts drift apart as files are
added, or one nears its limit, write the plan again from a recent run (a run on `main` builds the wheels, so it has
both jobs):

```bash
gh run download RUN --pattern 't0-times-*' --dir times/   # from the checkout
python3 tools/t0_plan.py times/ --parts 8 --source "T0 run RUN" > tools/t0_parts.json
```

The plan is for one count of parts, the workflow's; `tools/tests/test_t0_halves.py` fails when the two differ. More
parts are the way to bring every part back under its limit when every part has grown: change the matrix, the
`--part` of both jobs and the required checks together, and plan for the new count.

The exception is a file long enough to fill most of a part by itself: the files named in `BY_CASE` in the same tool
have their tests spread over the parts one by one, each test's part a function of the file's name and the test's id
within it, among the parts the plan names for the file (for `test_mesh.py` and `test_w2_pilot.py`, which use the shape
records, the six that set them up) or among all of them. Every test still runs once and in the same part in both install modes; such a file's module fixtures are
built once in each part that runs its tests. These are `test_mesh.py`, `test_mesh_stages.py` and `test_w2_pilot.py`:
kept whole, the part holding `test_w2_pilot.py` took 19 min 22 s of its twenty in the built-wheels job while another
took three. A part that nears its limit because one file has grown
is fixed by naming that file there.

The test step of each job times out at twenty minutes; that is the T0 budget from
[contributing](../kilearn/docs/CONTRIBUTING.md) made a gate, per job. torch is installed from the PyTorch CPU index so the runner does not download the CUDA build; its
`2.14.0+cpu` compares as the release `2.14.0`, which the committed support records admit (`kilearn/kilearn/onboard.py`). The
suite runs with the Hub offline (`HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE`), so a test that reaches for a download
fails rather than fetching. The actions are pinned to commits and are updated by hand; the Python pins change only
with a re-gate.

T0 re-runs the onboarding gate for five of the committed support records, one for each thing a record can differ
in (`T0_RECORDS` in `kilearn/tests/test_onboard.py`), and deselects the other cases of that check: it costs a few
seconds per record and grows with every record. A second workflow,
[`.github/workflows/records.yml`](../.github/workflows/records.yml), re-runs the gate for every record
(`make records`) as a job of its own, in parallel with T0's two and outside the T0 budget: on every pull request,
on every push to `main`, and on request. Its test step has its own limit of fifteen minutes.

A third workflow, [`.github/workflows/boundary.yml`](../.github/workflows/boundary.yml), runs the content boundary
([`tools/content_boundary.py`](../tools/content_boundary.py)) on the same events: no tracked file names a private
path (a home directory, a mount), in its content or its own name, or anything a terms file lists. The tree holds
only those generic rules. Terms specific to the projects that use kilearn (names, the shape of a host name) live in a
JSON terms file outside the tree, named by `--terms FILE` or the environment variable `KILEARN_BOUNDARY_TERMS`; the
tool's docstring gives its form. In CI the workflow writes that file from the repository secret
`CONTENT_BOUNDARY_TERMS` when the secret exists, and otherwise runs the generic rules alone and says so. A terms
file that is named and cannot be read fails the check. A hit from a terms-file rule prints its file, line, column
and the label of the terms file's entry (`words[2]`), never the text it matched; any part of a printed path or
generic hit that a term matches is shown as asterisks. Third-party files pinned by a `NOTICE.json` are skipped
while their bytes match the pin. The check takes the standard library only and runs in seconds, locally as
`python tools/content_boundary.py`; T0's root suite runs it too, with its negative controls
(`tools/tests/test_content_boundary.py`), on synthetic terms.

Not run in CI, by design: the mutation anchors (hours; `make mutation` or the subset recipe in
[the new-machine guide](NEW-MACHINE.md)), the accelerator gate (needs the device), the link checks of a full check round, and anything that needs weights or a dataset. The MPS and CUDA cases skip on
the runner; a Mac runs the MPS cases, and the GPU node the CUDA ones.

## Mutation checks

```bash
make mutation
```

The mutation runner first requires the unmodified copied source to pass. Each subprocess verifies that it imports
the copied kilearn package, then runs pytest with importlib mode. A mutation counts as caught only when pytest reports
a test failure without collection, setup, teardown, or infrastructure errors. A failing baseline, stale mutation,
missing report, or pytest error invalidates the run; it cannot increase the mutation score. Output and JUnit reports
are retained at the log location printed by the runner.

Use `python tools/mutation_check.py --help` for an explicit source root, log directory, and pytest selection.
The runner, its registry and the records page are tools of the checkout, not part of any wheel; kilearn-run's registry is `tools/run_mutation_check.py`, checked by the same runner.

## Artifact and evaluation compatibility

The current writer uses `kiln.manifest/2` and `kiln.fingerprint/2`. Earlier artifact manifests are refused because
they cannot establish the new base/configuration, fingerprint and resume identities. Re-export from a trusted source
with the current writer; editing the old manifest's version is insufficient. `kilearn.manifest` and `kilearn.checkpoint`
define the format and the verified, RNG-aware resume workflow.

## Wheels

```bash
.venv/bin/python -m pip wheel --no-deps --wheel-dir dist ./kilearn ./cloud ./run
python3.13 -m venv /tmp/kilearn-wheel-check
/tmp/kilearn-wheel-check/bin/python -m pip install dist/kilearn-*.whl dist/kilearn_cloud-*.whl dist/kilearn_run-*.whl
```

That installs the base packages, without the training dependencies. For training, also install the wheel's `training` extra and the development dependencies. Package data includes record schemas, model-support declarations, and execution-contract schemas and examples; they are runtime inputs, not optional checkout files.

## Verification

[VERIFICATION.md](../VERIFICATION.md) says how kilearn is checked and how to rerun each check: the suite, the installed
wheels, the support records, the mutation registries, the accelerator gate and the device cases.

## Working-tree boundary

Keep environments, caches, downloaded datasets, weights, and experiment outputs out of version control. The documentation records the design decisions and their uncertainty in the repository itself, so reading it needs no other source.
