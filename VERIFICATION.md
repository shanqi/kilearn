# Verification

How kilearn is checked, and how to rerun each check. Commands run from the repository root, in the environment the
[README](README.md) installs (`.venv`, the three packages as editables). [The build guide](docs/BUILD.md) has the
details of each install mode and of CI.

## The suite

```bash
make test
```

pytest over `kilearn/tests`, `cloud/tests`, `run/tests` and `tools/tests` (`pytest.ini`), in importlib mode. It needs no
GPU, no model weights, no dataset and no network: the models are tiny random ones with the real architectures, and
the tokenizers and configurations it reads are fixtures in the repository. A gate's test feeds it a known-bad input
that must be refused, beside the good one that must pass. `PYTEST_ARGS="--part N/M"` runs one part of the suite, split
by test file (`tools/t0_halves.py`); the parts together run every test. The suite also compares the packages' public
names with the committed snapshot `docs/public-api.txt` (`make api` rewrites it, [PUBLIC-API.md](docs/PUBLIC-API.md)).

## Installed packages and built wheels

`make test-isolated` (`tools/verify_installation.py`) runs the three suites from a neutral directory, each in its own
process, against the installed packages. Against built wheels in a clean interpreter:

```bash
make wheels
python3.12 -m venv /tmp/kilearn-wheels
wheels=(); for w in dist/*.whl; do wheels+=("$w[dev]"); done
/tmp/kilearn-wheels/bin/python -m pip install "${wheels[@]}"
/tmp/kilearn-wheels/bin/python tools/verify_installation.py --require-wheels
```

`--require-wheels` forbids the checkout's package sources (`kilearn/kilearn`, `cloud/kilearn_cloud`, `run/kilearn_run`), so every
import and every read of a package's file must come from the installed wheel, and it checks that each wheel carries
the licence text and its typing marker. `--file PATH` runs only the named test files; `--part N/M` as above.

## Support records

Training refuses an architecture that has no passing support record for the running pins (`kilearn/kilearn/support/`,
`kilearn.onboard`). A record is evidence, so it must reproduce:

```bash
make records
```

re-runs the onboarding gate for every committed record and compares the result with the record: to the digit on the
machine that measured it, and elsewhere to the resolution of the gate that measured each number. `make test` re-runs
a fixed subset, one record for each thing a record can differ in.

## Mutation registries

A registry entry is a label, a source file, an exact text in it and its replacement: a change that breaks one
behaviour a test is meant to protect. The runner copies the source, requires the unmodified copy to pass, then applies
one entry at a time and runs pytest. An entry counts as caught only when a test fails; a collection, setup or
infrastructure error, a timeout or a missing report invalidates the run instead. An entry whose text is no longer in
its file is stale and also invalidates it, and `tools/tests/test_mutation_registry.py` holds every entry's text to
exactly one occurrence. Exit status: 0 every entry caught, 1 one survived, 2 an invalid run.

```bash
make mutation                                      # kilearn's registry, tools/mutation_check.py
.venv/bin/python tools/run_mutation_check.py      # kilearn-run's registry, checked by the same runner
```

A whole registry runs the suite once per entry and takes hours. Arguments after `--` go to pytest; the logs and JUnit
reports are kept where the runner prints, or under `--log-dir`; [the new-machine guide](docs/NEW-MACHINE.md)
(section 6) runs only the entries a label selects.

## The accelerator gate

```bash
PYTORCH_ENABLE_MPS_FALLBACK=0 WORLD_SIZE=1 .venv/bin/python -m kilearn.cli.accelerator_gate \
  kilearn/kilearn/fixtures/accelerator/mps_tiny_fp32.json NEW_OUTPUT_DIRECTORY
```

One declared model, precision and device: forward and gradient agreement with the CPU, throughput and memory within
the profile's bounds, a resume in a fresh process, and an independent Transformers load that reproduces the trained
model's logprobs; the resume and serving stages each carry negative controls. The receipt is `NEW_OUTPUT_DIRECTORY/report.json`; the command exits
zero only when it passed. A CPU run checks the protocol and never qualifies a device. The checked-in profile is for
MPS; for another device, copy it and set `device`. The suite tests the protocol on the CPU
(`kilearn/tests/test_accelerator_gate.py`). See [the gate's guide](kilearn/docs/accelerator-gate.md).

## CUDA and MPS cases

The device cases (`kilearn/tests/test_*_devices.py` and device-parametrized cases in other kilearn and kilearn-run test files)
run when the device is present and otherwise skip, naming the missing hardware. On a CUDA machine, `make test` runs
them; use an environment without flash-linear-attention, since with it loaded kilearn refuses a CPU forward of Qwen3.5's
linear attention and the CPU cases fail by design. A CUDA accelerator gate needs `CUBLAS_WORKSPACE_CONFIG=:4096:8`
set before launch. On Linux with CUDA and vLLM, `python -m kilearn.cli.check_engine` measures token-ID logprob parity,
with a required known-bad artifact.

## Determinism and bit identity

These are tests in the suite:

- a run saved, restored and continued is the uninterrupted run, bit for bit: full parameters with the RNG of
  stochastic layers (`test_loop.py`, `test_artifact_resume.py`), adapters and banks (`test_adapter_resume.py`);
- an RL run on CPU that died mid-round (either side, on one replica or two) and resumed in its rounds folder gives
  every round's adapter, records and optimizer state of the run that never stopped, and a trainer on a bf16 base
  resumed from its saved state makes the steps it would have made, its fp32 masters included. A side killed without
  a word, its heartbeat left stale, is found lost, and the run resumes with nothing marked by hand to the records of
  the run that never stopped. A round stopped midway is left unrolled, and a resume rolls it again to the same
  records. Each side records what it ran on beside its settings (its software, the trainer's device, the server),
  and a resume on other code, another device or a new server goes on and records its own (`test_rl_rounds.py`);
- a run on CPU (an adapter on a bf16 base, or full parameters) that died after a checkpoint and resumed in its folder
  (`Runner.resume`) gives the metrics, evaluations, final weights, optimizer state, verdict and draws from the global
  generators of the run that never stopped (`test_train.py`);
- the data order is a pure function of seed and index, and resuming at an index reproduces the stream (`test_data.py`);
- a client driving steps from their JSON specifications is bit-identical to `train()` (`test_spec.py`);
- a fresh adapter is exactly the base (`test_adapters.py`), and a bank slot starts from the same bytes on every device
  (`test_adapter_devices.py`);
- a saved artifact round-trips exactly, and a strict load refuses a renamed, dropped, reshaped or changed tensor
  (`test_checkpoint.py`); an independent loader reproduces the training-side fingerprint (`test_skeleton.py`);
- a packed two-bit export reads back as the trained weights, to the bit (`test_w2_export.py`).

## In CI, and not

[`t0.yml`](.github/workflows/t0.yml) runs `make test` on every push to `main` and every pull request, and the built
wheels with `--require-wheels` on every push to `main` and on pull requests that change what the packages ship
(`tools/what_ships.py`). [`records.yml`](.github/workflows/records.yml) runs `make records` on the same events. No CI
job has a GPU, so the CUDA and MPS cases skip there. The mutation registries, the accelerator gate and the engine
parity check run where the time or the hardware is.
