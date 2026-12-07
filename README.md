# kilearn

kilearn is a research project for training open-weight language models and adapters, and for preparing the data they
are trained on. It is written in PyTorch and works with models in the Hugging Face format. It is a general research
project and is not tied to any company.

## Status

Research code, version 0.0.1. Interfaces may change between versions.

The tests run on a CPU, with small random models that have the Qwen3.5, Qwen 4 and Gemma 4 architectures; on a Mac, some
also run on its GPU (MPS). CUDA GPUs, serving engines and full-size models are not covered by the tests. [VERIFICATION.md](VERIFICATION.md) lists what is
checked and what is not.

## Install

Python 3.12, 3.13 or 3.14, on macOS or Linux. From a clone of this repository:

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -e './kilearn[dev]' -e './cloud[dev]' -e './run[dev]'
```

## Run the tests

```bash
make test
```

The tests need no GPU, no model weights, no dataset and no network. They take about 17 minutes on an Apple-silicon
Mac.

## A first example

```bash
.venv/bin/python -m kilearn.examples.adapters.lora_sft
```

This trains a small model for a few steps, then trains a LoRA adapter on it twice: once on task data alone, and once
with 25% general text mixed in. For each, it prints the loss on the task and on general text ("locality"), before and
after the adapter. On a Mac it takes about 15 seconds and prints:

```
replay 0%: base_task 4.344  base_locality 4.468  adapter_task 4.117  adapter_locality 7.538  fingerprint_moved_by 5.919
replay 25%: base_task 4.344  base_locality 4.468  adapter_task 4.118  adapter_locality 4.348  fingerprint_moved_by 5.382
```

Before these lines, transformers prints a note that `flash-linear-attention` is not installed. The example runs on
the CPU and does not need it.

Both adapters lower the task loss. Without the general text, the loss on general text rises from 4.47 to 7.54; with
it, the loss is 4.35, close to the base model's 4.47.

## Packages

- `kilearn` (`kilearn/`): the training loop, adapters, checkpoints, precision settings, checks for new model
  architectures, and the record format for training data.
- `kilearn-run` (`run/`): recipes, run folders, data sources, evaluations and the `kilearn-run` command, on top of
  `kilearn`.
- `kilearn-cloud` (`cloud/`): JSON formats that describe training and serving jobs and their results. It does not run
  jobs.

## Documentation

- [kilearn/README.md](kilearn/README.md): the modules, the examples and the command lines.
- [docs/NEW-MACHINE.md](docs/NEW-MACHINE.md): setting up a machine, and what the test results mean.
- [docs/BUILD.md](docs/BUILD.md): install modes, continuous integration and wheels.
- [VERIFICATION.md](VERIFICATION.md): how each part is checked, and how to rerun the checks.

## Contributing

Outside contributions are not accepted. The repository takes no issues, discussions or pull requests from outside
the project. [kilearn/docs/CONTRIBUTING.md](kilearn/docs/CONTRIBUTING.md) has the rules the code follows.

## License

Apache-2.0, in [LICENSE](LICENSE). The tokenizer files used as test fixtures keep their own licenses
(`kilearn/tests/fixtures/tokenizers/*/NOTICE.json`).
