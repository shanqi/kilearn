# kilearn on a new machine

What this is: a small PyTorch training core whose outputs are built to be checked: one loop, content-addressed
artifacts with a behavioural fingerprint, strict loading, declared precision contracts, consent-aware data records, and
tests that each carry a negative control and a mutation anchor. It is a core, not a framework: it shards one model
across a process group (`kilearn.mesh`) and has a reference sampler, but no rollout engine and no orchestration.
kilearn-run (`run/`) is a first framework layer on it. The data layer has a codec, a compiler from records to token shards, and a stream over them (F5).

This page gets a fresh clone to a passing suite and says what a pass means. The steps were checked by cloning the
repository into a fresh Python 3.13 environment installed from PyPI.
[VERIFICATION.md](../VERIFICATION.md) lists every check and how to rerun it.

## 1. Prerequisites

| Need | Note |
|---|---|
| CPython 3.12, 3.13 or 3.14; 3.13 is what the maintainer runs | 3.15 installs the records API and kilearn-cloud only: torch 2.14.0, the training pin, has no 3.15 wheels. Any build: the suite and the records do not care where the interpreter came from. Make the venv from the real interpreter: through a `python3.13` that is a symlink into a uv-managed install, `python3.13 -m venv` produced an environment that could not find its standard library. |
| macOS on Apple silicon, or Linux | Windows is not a target. MPS cases run on a Mac; CUDA cases skip unless a GPU is present. |
| About 3 GB of disk and network for the first install | torch 2.14.0, transformers 5.17.0, safetensors 0.8.0, peft 0.21.0 and pytest come from PyPI; the install took 23 s with warm caches. |
| No GPU, no model weights, no dataset | The suite uses tiny random models with the real Qwen3.5, Qwen 4 and Gemma 4 architectures from fixtures in the repository. |

## 2. Install and verify

```bash
git clone <repository URL> kilearn && cd kilearn
python3.13 -m venv .venv
.venv/bin/python -m pip install -e './kilearn[dev]' -e './cloud[dev]' -e './run[dev]'
make test
```

What `make test` should report:

| Where | Expect |
|---|---|
| Mac with MPS | every test passes, apart from skips (cases for hardware the machine lacks) and deselected tests (the other support records' gate re-runs, which `make records` runs), in about 16 to 18 minutes |
| Linux without a GPU | the same tests; MPS cases skip too, as do the locale cases for locales the machine lacks (on GitHub's runners, eight parts of 4 to 10 minutes each, by the runner's processor) |
| GitHub Actions (`.github/workflows/t0.yml`) | the same suite on Linux CPU: Python 3.12, the oldest supported, from the checkout on every push to `main` and every pull request, and the built wheels on Python 3.13 from a neutral directory on every push to `main`, every manual (batch) run and every pull request that changes what the packages ship, each as eight parts in parallel jobs (`--part 1/8` to `--part 8/8`, placed by `tools/t0_parts.json`); each test step under the twenty-minute budget |
| Anything else | A failure is a finding. Do not "fix" the test; read the message — it names the contract it protects. |

Then, once:

```bash
make test-isolated      # the three suites (kilearn, cloud, run) from a neutral directory against the installed packages
make records            # the onboarding gate re-run for every committed support record (`make test` re-runs T0's six)
```

`make mutation` runs every anchor of kilearn's registry against a fresh copy of the source (kilearn-run's registry is
`tools/run_mutation_check.py`); at more than 800 anchors and a full suite per anchor it takes hours, so run it on a
schedule or run a subset (section 6). The baseline must pass first.

## 3. What the support records bind to

Training refuses an architecture without a passing support record for the running pins
(`kilearn/kilearn/support/*.json`). Each record stores the exact versions it was measured on, including a wheel's local
build tag (`torch 2.14.0+default` is the maintainer's uv build). Admission compares *releases*: `2.14.0` from PyPI is
the same release, so the committed records admit it. A different release is refused with
`NotOnboarded: ... measured on other pins`, and that is the correct answer: re-run the gates on the new pins and commit
what they write.

```bash
.venv/bin/python -m kilearn.cli.onboard --tiny                   # Qwen3.5 architecture, tiny random config, fp32
.venv/bin/python -m kilearn.cli.onboard --tiny --precision bf16  # each precision contract has its own record
.venv/bin/python -m kilearn.cli.onboard --shrunk gemma-4-12b     # the Gemma 4 release config, shrunk, random weights
.venv/bin/python -m kilearn.cli.onboard --shrunk qwen4-35b-a3b   # the Qwen 4 35B-A3B release config, shrunk
.venv/bin/python -m kilearn.cli.onboard --tiny --precision NAME --records DIR  # a contract an installed package contributes
```

kilearn's support folder holds records of kilearn's own contracts. A contract an installed package contributes (the
`kilearn.contracts` entry point) is gated into that package's own records folder, `--records DIR`; without it the
command refuses, since a record in kilearn's folder is read before the package's.

Run the bf16 record twice when its reference loss was reset: the second run carries the first as its band reference.
The real-release entry in the Qwen3.5 fp32 record (`Qwen/Qwen3.5-0.8B-Base`) needs the weights and is retained as
evidence of its gates; it admits no configuration by itself.

Admission is also per configuration: a model whose config carries a key no gated configuration was seen to read is
refused (`... keys no gated configuration was seen to read`). Gate that configuration — the gate is the onboarding.

Each evidence entry also names the machine it was measured on (`measured_on`). The reproduction test holds a
record to the digit there and, on any other processor, to the resolution of the gate that measured each number —
floating point sums in another order on another CPU (first seen on x86-64 Linux: G7's leak moved by 5e-7, a G8
final loss by 3%; nothing else did). Regenerate a record on the machine that wrote it, or expect the new machine's
numbers in the diff.

## 4. The map

| Path | What it is | Generated? |
|---|---|---|
| `kilearn/kilearn/` | the core: `loop`, `signals`, `advantages`, `params`, `adapters`, `data`, `codec`, `compile`, `rollout`, `model`, `checkpoint`, `manifest`, `fingerprint`, `onboard`, `records`, `spec`, `mesh`, `contributions`, `teacher`; two-bit weights in `w2` and its `w2.distill`, `w2.sft`, `w2.policy`, `w2.packed`, and in `gguf.ternary`; `testing`, the tiny models the tests and the gate share | no |
| `kilearn/kilearn/cli/` | the onboarding gate, the accelerator gate, an engine check, the two-bit distillation commands and the stages' command lines (`w2_*`) | no |
| `kilearn/kilearn/examples/` | runnable mechanisms with measured controls: adapters, banks, warm start, OPD and RL, an eval gate | no |
| `kilearn/kilearn/support/`, `kilearn/kilearn/schemas/`, `kilearn/kilearn/fixtures/` | support records, the records JSON Schema, the release configs and the MPS profile the gates read — package data, read at runtime | records: by the gate |
| `kilearn/tests/fixtures/` | test data, not in the wheel: the official Qwen3.5, Qwen3.8 and Gemma 4 tokenizers with their provenance (`NOTICE.json`), the releases' tensor lists and text config | no |
| `kilearn/tests/` | the suite; `t0` is the per-commit tier | no |
| `run/` | kilearn-run, the framework services on kilearn (recipes, runs, device backends, evals, model releases, the `kilearn-run` command); kilearn never imports it | no |
| `cloud/` | kilearn-cloud, data-only execution contracts with generic providers (`local`, `s3`, `gs`); kilearn does not import it | no |
| `tools/` | the mutation runner and its registries (`mutation_check.py`, `run_mutation_check.py`), the records page and the example upload's writer, the public API's snapshot (`public_api.py`), the content boundary, the installation check and the CI helpers (`what_ships.py`, `t0_halves.py` and its plan, `t0_plan.py`) | no |
| `artifacts/` | evidence logs; ignored by git on purpose, so every machine keeps its own | yes |

Read in this order: `kilearn/README.md`, `kilearn/docs/CONTRIBUTING.md`, then the module docstrings of `kilearn.loop`,
`kilearn.manifest`, `kilearn.checkpoint`, `kilearn.model`, `kilearn.params`, `kilearn.adapters`, `kilearn.onboard`,
`kilearn.records` and `kilearn.compile`, then [VERIFICATION.md](../VERIFICATION.md). The specifications and design
documents the code names are not part of this repository.

## 5. Rules

- **Nothing fails silently.** No `strict=False`, no default for a missing input, every drop counted, no warn-and-continue.
  A refusal names what it refuses.
- **Every gate has a negative control**, and every repair comes with a mutation anchor that shows the test can fail.
- **Specs first.** Changing an interface means changing its specification (kept outside this repository) and its
  tests, then the code.
- **Text is UTF-8 everywhere**; `kilearn/tests/test_portability.py` enforces it.
- **No machine paths, no personal data, no work addresses in tracked files.** Fixtures are synthetic. `artifacts/` stays out of git.
- **Commit identity is repo-local.** Set `user.name` and `user.email` in this clone's config; the machine's global identity is not assumed to exist.
- **Budgets:** the loop about 1,000 lines, the core about 11k (`kilearn/docs/CONTRIBUTING.md`), the T0 tier under
  twenty minutes on CPU — the T0 workflow's test steps time out there.

## 6. Daily workflow

Run what you touched, then the suite:

```bash
.venv/bin/python -m pytest -q -p no:cacheprovider kilearn/tests/test_loop.py -k normalis
.venv/bin/python -m pytest -q -p no:cacheprovider
```

Run the anchors that cover your change (a label substring picks them; `-x` stops each mutant at its first failure;
with no `timeout`, the baseline, the whole suite, may take up to four hours and each anchor three times what it took):

```bash
.venv/bin/python - <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, "tools")  # the runner is a tool of the checkout, not part of the kilearn package
import mutation_check as m
chosen = [t for t in m.MUTATIONS if "quarantin" in t[0]]
raise SystemExit(m.run(Path(m.ROOT), chosen, pytest_args=("-x", "-p", "no:cacheprovider"),
                       log_dir=Path("artifacts/mutations")))
PY
```

Push, and the T0 workflow runs the suite again on Linux without a GPU (`docs/BUILD.md`, "Continuous integration").
A pull request runs it on Python 3.12 from the checkout; the built wheels, on Python 3.13, run on every push to
`main`, on a manual run (`gh workflow run t0.yml --ref <branch>`), and on a pull request that changes what the
packages ship (`tools/what_ships.py` decides); any other pull request that changes test files runs just those files
against the wheels. A red run on `main` is the first thing to fix.

A change is done when the spec says it, a test checks it against a known-bad input, an anchor shows the test can
fail, and the T0 workflow is green.
The records page regenerates with `python tools/records_page.py`.

## 7. Hardware notes

- The MPS accelerator gate (`kilearn/docs/accelerator-gate.md`) qualifies one exact profile: tiny Qwen3.5, Full fp32,
  eager attention. Nothing else is accelerator-qualified; a CPU-scoped record admits an accelerator model as
  "experimental", which is a decision still open.
- Bank routing uses `index_add`, which has no deterministic MPS kernel: under `torch.use_deterministic_algorithms(True)`
  a bank on MPS raises.
- CUDA is unverified end to end. The code paths exist; the records do not.

## 8. On a GPU machine

The suite's CUDA cases skip until a GPU is present; nothing about the records or the artifacts changes. First things
to run on a node, in order, each one recorded:

1. `make test` — the skipped CUDA cases should now run; a failure there is a CUDA-specific finding. Run it in an
   environment without flash-linear-attention: with it loaded, transformers sends Qwen3.5's linear attention to
   Triton kernels on every device, so kilearn refuses a CPU forward of those layers with that reason
   (`kilearn/kilearn/model.py`), and the CPU cases that run one fail by design.
2. The accelerator gate with a CUDA profile (`kilearn/docs/accelerator-gate.md`; set `CUBLAS_WORKSPACE_CONFIG=:4096:8`
   and keep deterministic algorithms on): forward and gradient parity against the CPU reference, throughput and
   memory against declared bounds, a fresh-process resume, an independent loader reproducing the fingerprint.
3. The G8 learning gate under bf16 on the device, compared with the committed CPU record's loss band.
4. A small end-to-end trial of the whole framework on a real base: records → compiled shards → a short
   training run → an artifact with its fingerprint → attach and score it. Its purpose is to find the bugs that only
   a real base and a real device show, and to fix them there, each with a test and an anchor, before anything
   larger runs. Expect to find some; that is what the trial is for.
5. Only then sharding across a node: the mesh's shard axis (FSDP2, `kilearn.mesh`) is built, distributed checkpoints
   are not. Measure it with the same gate, with the precision contract re-asserted after sharding and per-partition
   clipping and quarantine proved on all ranks.

Keep every receipt under `artifacts/` on that machine.

## 9. When something refuses you

| Message | Meaning | Do |
|---|---|---|
| `NotOnboarded: ... no support record` | the architecture or precision was never gated | run the gate, read its failures |
| `... measured on other pins` | a different release of torch, transformers or safetensors | re-gate on these pins and commit the records |
| `... keys no gated configuration was seen to read` | this config has an option nothing was seen to read | gate this configuration; if the key is a release's, declare it in `onboard.DECLARATIONS` with a reason |
| `... declaration changed` | `DECLARATIONS` differs from the record | re-gate; evidence under another declaration is discarded |
| `strict load refused: missing/unexpected/shape/dtype/content` | the artifact is not the model you built | believe it; the differ's list is the whole truth |
| `artifacts are immutable` | the output directory exists | new directory; artifacts are never overwritten |
| `DropLimitExceeded` / `DataExhausted` | the stream dropped more than its budget, or reached its last epoch | raise the budget deliberately, or decide the run is over |
| `InvalidRecords: ...` | the upload fails a records rule | the problems list names rule, record and reason |
| `batch field ... must be finite everywhere` | a NaN or inf in a signal input | fix the producer; the loop does not quarantine bad data, it refuses it |
| `CodecError: codec.template ...` | the tokenizer directory has no chat template, or its turn endings depend on what follows | a codec is a tokenizer and a template; pin the release's template file beside the tokenizer |
| `CompileError: source.empty` | a source contributed no candidate example | if that is intended, name it in `CompileSpec.empty_sources`; otherwise find out why (the manifest's `dropped` counts say) |
| `CompileError: mask.mismatch` | the decoded loss tokens are not the target text | a codec or template defect; nothing was written. Report it with the template |
| `codec.mismatch` | the compiled set was made with a codec the artifact was not trained with | recompile with the artifact's own tokenizer and template |
| `CodecError: codec.serving` | under these template arguments, serving would send another prompt than training trains after | pick the arguments the release serves with; with the fixtures, Qwen3.8 `enable_thinking=False` and Gemma 4 `enable_thinking=True`. Where no argument is admitted, as for Qwen3.5-0.8B-Base, import the release with its template variant: `kilearn-run import-release ... --template-variant qwen3.5-thinking-off --template-kwarg enable_thinking=false` |
| `ConsentRefused: consent.purpose / consent.unchecked / consent.lost / consent.expired` | the stream was given no purpose or another than the split was selected under, or no current records, or a record the set was compiled from is no longer usable for that purpose, or a consent behind it has ended | pass `purpose=` and `records=`; compile a set for the purpose you read it for; recompile from the current records |
| `ConsentRefused: consent.unchecked` from a kilearn-run stream | the set was compiled from people's records, or holds such a set's rows (a mixture names its records source at any depth), and no read check registered in this process applies to it (`run/kilearn_run/data/checks.py`) | import the project that registers its consent check before reading the set; kilearn-run reads no such set unchecked |
| `RuntimeError: flash-linear-attention is loaded, ...` | a CPU forward of a linear-attention layer in a process where flash-linear-attention is loaded: transformers would send it to Triton, which cannot run CPU tensors | run CPU work (the tests, the onboarding gates, a fingerprint) in an environment without flash-linear-attention |

## 10. What is deliberately not here

In the core: no sharding beyond the mesh's shard axis, no rollout engine, no exports beyond PEFT and the two-bit
exports, no logging sink, no scheduler, no retries (kilearn-run's runner and run folders are the first layer above). The
codec compiles chat records only: no documents, no tool-call turns, no multimodal parts, no rollout records yet. Real-release weights and the LongMemEval files are not in the repository; the suite needs
neither.
