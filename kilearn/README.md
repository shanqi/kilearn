# kilearn

The training core of the kilearn project: the training loop, adapters, checkpoints, precision settings, the checks for
new model architectures, and the record format for training data.

The measurements below come from the CPU tests. The [accelerator gate](docs/accelerator-gate.md) has been run on one
small Apple MPS configuration. None of this covers GPU training or serving engines: [VERIFICATION.md](../VERIFICATION.md)
says what is checked and how to rerun it.

## Modules

The core is five modules (model, loop, mesh, checkpoint, data); the rest are built on them:

| Module | What it is |
|---|---|
| `kilearn.model` | HF classes under HF names; strict load |
| `kilearn.loop` | `train(model, params, data, signals, precision)`, the one loop: `start()`, then `step()`; its scorers (`scores`, `token_logprobs`) and the chunked head are kept in the internal `kilearn.scoring` |
| `kilearn.mesh` | the mesh's shard axis: one model's weights, gradients and optimizer state sharded across a process group by torch's `fully_shard`; `step` is the loop's step on each rank, with the step's totals shared |
| `kilearn.checkpoint` | artifacts on disk: HF layout, manifest written last, verify, load |
| `kilearn.data` | `TokenStream` over raw sequences and `ShardStream` over compiled sets: order = f(seed, index); every drop counted; packing and routing where certified; consent checked when a set is read |

Around them:

| Module | What it is |
|---|---|
| `kilearn.signals` | `Batch`, `Signal` (what a signal may declare besides, read where the loop uses it: `TeacherSignal`, `ReferenceSignal`, `MismatchSignal`); `CrossEntropy` (SFT, CPT) and `PolicyGradient` (OPD, RL: the masked ratio band, the "ppo" clip, or "tis", truncated importance sampling); `MismatchGate`, bounds on the trainer against the sampler that `loop.step(gate=)` holds a step to before its update; `ForwardKL`, `MixedKL`, `Weighted` and `distillation()` for distillation; `ReferenceKL`, a KL penalty to the base with the adapter off (exact over the vocabulary, or k3). `CrossEntropy`, `PolicyGradient` and `ReferenceKL` average by token (the default) or by sequence (`aggregation="sequence"`: each sequence's token mean, then the mean over sequences) |
| `kilearn.routing` | routing replay for mixture-of-experts models: a batch's `routed_experts` field (the experts a sampler chose, [B, T, layers, k]) is replayed in the step's forward and backward, the weights recomputed from the trainer's own router so it keeps its gradient; -1 leaves a position to the model; `check` refuses a recording the model or batch cannot take before any forward pass; registered routers only (`ROUTERS`: Qwen 4's) |
| `kilearn.advantages` | where OPD and RL differ: `opd` (per token, a teacher) and `grpo` (per sequence, rewards; Dr.GRPO by default, `scale="std"` divides by each group's population standard deviation) |
| `kilearn.params` | `Full`, `Subset`, and the four questions every `params` choice answers; precision contracts (fp32 masters, bf16 matmuls, fp32 islands) |
| `kilearn.adapters` | LoRA and the adapter bank (K adapters in one loop) as `params` choices; PEFT-layout export; attach pinned to its base; `disabled(model)`, every adapter off inside a block (the reference policy of `ReferenceKL`); `soup`, one adapter whose update is the weighted mean of several adapters' updates, exactly (their A and B side by side, so k sources make k times the rank) |
| `kilearn.manifest` | every artifact's identity, lineage and reference; the differ |
| `kilearn.fingerprint` | training-side logprobs every runtime must reproduce |
| `kilearn.onboard` | the onboarding gate (G0, G1, G7, G8, G9), release wrappers, and the support record `train()` requires |
| `kilearn.contributions` | contracts and support records an installed package contributes through the `kilearn.contracts` entry point: registered under the package's name, its records searched after kilearn's own; a package that fails to load stops kilearn |
| `kilearn.spec` | the interface as data: params, signals and batches round-trip through JSON (D2: keeps a training API possible) |
| `kilearn.codec` | the codec (F5): one tokenizer and one chat template pinned by hash; turns → tokens with loss spans, located by position, verified by re-tokenising |
| `kilearn.compile` | the compiler (F5): validated, purpose-filtered records → content-addressed token shards; masks verified by decoding; every drop counted |
| `kilearn.records` | the data people provide: the records schema (F10), the validator, purposes and deletion |
| `kilearn.teacher` | teacher targets for distillation: top-K IDs, log-probabilities and the tail, taken from a frozen model and kept in a sidecar bound to its token rows and its teacher |
| `kilearn.rollout` | a reference sampler for CPU; a serving engine replaces it behind the same interface |
| `kilearn.testing` | the deterministic tiny models and tokenizers the suites, the examples and the onboarding command use; the seams tests change kilearn's hooks and registries through (`patched`, `kilearn_records`, `isolated_onboarding`, `isolated_contracts`: docs/CONTRIBUTING.md, "Test seams") |

Two-bit weights, a precision contract with its own training recipes:

| Module | What it is |
|---|---|
| `kilearn.w2` | two-bit weights as a precision contract: the ten-byte group codec and its plain-Python reference, the signed Hadamard input basis, the hard forward with one trainable scale per group |
| `kilearn.w2.distill` | what a two-bit student's distillation is made of: token rows and their stored teacher targets, held-out KL and CE, the gathered checkpoints of a sharded run, its readings of codes, offsets, signs and rotations, the schedule, a stage's optimizer, the weight average |
| `kilearn.w2.sft` | the SFT stage on a two-bit student and its chat rows (`kiln.chat_rows/1`) |
| `kilearn.w2.policy` | the on-policy stages (OPD, RL) on a two-bit student: the sampler, rollouts, the reverse KL, the rollout step files (`kiln.rollout_step/1`) |
| `kilearn.w2.packed` | the packed export of a two-bit model (`kiln.w2-packed/1`): each two-bit linear's codes, FP16 scales and signs, read back to the bit before it is kept |
| `kilearn.gguf.ternary` | import of a published ternary GGUF (llama.cpp's Qwen3.5 layout, Hadamard-folded) as a model on a two-bit contract, checked against its 16-bit teacher |
| `kilearn.gptq` | GPTQ onto a given affine grid (the grid's scales and minimums stay, only the codes are chosen), with act order and error feedback in full float32; the codes packed into 32-bit words as one bit stream a row (MLX's layout for 2- to 8-bit weights) and back; `kept`, how much of an update a set of codes keeps on the layer's inputs. With `kilearn.peft.deltas`, an adapter folded into a quantized model from the weight its grid was fitted to keeps a sub-step update that the decoded model's own weight rounds away |

The stored format names, such as `kiln.chat_rows/1` or `kiln_manifest.json`, are kept as first written, so existing files stay readable.

The command lines are `kilearn.cli.*` and the examples `kilearn.examples.*` (below). The mesh's shard axis (FSDP2) is
built; expert sharding is not, and needs a multi-GPU machine.

## Run

Run these commands from the repository root.

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -e './kilearn[dev]'
.venv/bin/python -m pytest -q --import-mode=importlib kilearn/tests
```

The `dev` extra installs the pinned training runtime and test dependencies. For training without the test tools,
install `./kilearn[training]`. A plain `pip install ./kilearn` installs only the records API's dependency, so a project that only
validates and reads records does not install PyTorch. Both source and wheel installations include the records schema,
example upload, and reviewed model support records; the source distribution also holds the tests and the docs.

What each module exports is its `__all__`; anything else is private and may change
([the public API](../docs/PUBLIC-API.md), every exported signature in [one file](../docs/public-api.txt)).

The examples and the command lines are modules of the installed package, run with `python -m`. The examples train
tiny models on a CPU in under a minute each, print what they measured, and are run and checked by `tests/test_examples.py` and
`tests/test_tutorial.py`:

```bash
.venv/bin/python -m kilearn.examples.adapters.lora_sft        # SFT into an adapter, with and without replay
.venv/bin/python -m kilearn.examples.adapters.eval_controls   # a paired evaluation gate
.venv/bin/python -m kilearn.examples.adapters.lora_rl         # GRPO and on-policy distillation into adapters
.venv/bin/python -m kilearn.examples.adapters.warm_start      # a shared adapter as the start, against a cold start
.venv/bin/python -m kilearn.examples.adapters.bank            # several adapters in one loop; one slot exported
.venv/bin/python -m kilearn.examples.adapters.field_dropout   # deterministic dropout of optional prompt fields
.venv/bin/python -m kilearn.examples.adapter_tutorial.step1_sft            # the tutorial's four steps
.venv/bin/python -m kilearn.examples.adapter_tutorial.step2_evaluate
.venv/bin/python -m kilearn.examples.adapter_tutorial.step3_grpo
.venv/bin/python -m kilearn.examples.adapter_tutorial.step4_field_dropout
```

The command lines (each takes `--help`):

| Command | What it does |
|---|---|
| `python -m kilearn.cli.onboard` | runs the onboarding gate on a checkpoint and writes its support record (below) |
| `python -m kilearn.cli.accelerator_gate` | measures one exact accelerator configuration ([guide](docs/accelerator-gate.md)) |
| `python -m kilearn.cli.check_engine` | token-ID logprob parity of an artifact on vLLM, with a required known-bad artifact (below) |
| `python -m kilearn.cli.w2_pilot` | two-bit distillation: the teacher's targets for a rows file, its confidence on them, the offsets probe, a sharded run's checkpoint assembled |
| `python -m kilearn.cli.w2_sft` | the SFT stage on a two-bit student |
| `python -m kilearn.cli.w2_policy` | the on-policy stages (`opd`, `rl`) on a two-bit student |
| `python -m kilearn.cli.w2_export` | a trained two-bit student written out, `plain` or `packed` |

The source-maintenance tools are in the repository's `tools/`, not in the package, because they read the checkout:
the records page and the example upload's writer, and the mutation runner, which accepts an explicit checkout root
and verifies each copied source before testing it.

```bash
.venv/bin/python tools/records_page.py
.venv/bin/python tools/records_example.py kilearn/kilearn/schemas/examples/bundle.jsonl
make mutation  # passing baseline, then registered negative controls; pytest errors invalidate the run
```

For an exact single-device training, resume and Transformers eager-serving measurement, see the
[accelerator gate guide](docs/accelerator-gate.md). The first profile targets Apple M5/MPS with tiny Qwen3.5,
Full fp32 parameters and batches of 2 × 16 under strict determinism; it has passed on that device. CPU and
relaxed-determinism diagnostic runs cannot qualify an accelerator.

On Linux with CUDA and vLLM installed, provide a valid known-bad artifact and calibrated bounds explicitly:

```bash
.venv/bin/python -m kilearn.cli.check_engine "$GOOD_ARTIFACT" --negative-artifact "$BAD_ARTIFACT" \
  --mean-tolerance "$MEAN_BOUND" --max-tolerance "$MAX_BOUND" \
  --rationale "$BOUND_RATIONALE" --report /tmp/kilearn-vllm-parity.json
```

The good artifact must match its training-side reference and the different-weight control must fail it.
This establishes token-ID logprob parity only; missing hardware or engine support remains unverified.

After any bump of a pinned package, `train()` refuses until the gate is re-run and its record committed:

```bash
.venv/bin/python -m kilearn.cli.onboard --tiny                              # the test architecture
.venv/bin/python -m kilearn.cli.onboard <hf_dir> <precision> --source "..."  # a real checkpoint
.venv/bin/python -m kilearn.cli.onboard ... --records DIR                   # a contributed contract: its package's folder
```

A contract an installed package contributes is gated into that package's records folder and refused without
`--records`: a record in kilearn's own folder would be read before the package's.

Support records are CPU evidence of an architecture and a configuration; they do not certify an accelerator. A
record's `source` names where its evidence was produced; the tiny config and the release fixtures are in the
installed `kilearn.testing` and `kilearn/fixtures`.

## The end-to-end test

The shortest path through every boundary, on a tiny model with Qwen3.5's architecture (3 linear-attention layers to
1 full-attention layer) under its Hugging Face parameter names:

build → save with manifest → strict load → SFT through the loop → save with lineage → an independent loader
reproduces the training-side fingerprint exactly. Each step also rejects a known-bad input: a renamed, dropped,
transposed or silently cast tensor; a stale layer; a wrong adapter; a tokenizer or codec change; a one-ULP
perturbation; an edited manifest; a missing signal input; a dropped data source; a non-finite gradient; a wrong
precision contract (`tests/test_skeleton.py`).

## Rules

See [`docs/CONTRIBUTING.md`](docs/CONTRIBUTING.md): few concepts, one way to do each thing, raise instead of failing
silently, and a negative control for every gate. Code comments name the interface specifications (F1 to F5, F10, and
the adapters, precision and onboarding specifications) and the decisions D1 to D3; these documents are not part of
this repository, and CONTRIBUTING lists what each covers. Runnable examples are in `kilearn.examples.adapters` and
`kilearn.examples.adapter_tutorial`.

## What the tests check

- OPD and RL are one signal. A teacher identical to the student gives exactly zero update. On the tiny model, OPD
  lowers the reverse KL toward a teacher by more than 30% in 25 steps, and RL raises a verifiable reward by more than
  0.2 while shuffled rewards raise it by less than half as much (`tests/test_rl.py`). A token the ratio mask excludes
  contributes exactly zero even when its ratio overflows float32, and a sampler at a temperature other than 1 records
  the logprobs of the distribution it drew from. The "tis" form (the ratio against the step's own forward, the
  trainer-against-sampler gap corrected by a detached weight min(exp(trainer − sampler), cap)) matches a published
  hand-computed check token for token, and the gate's tightening after the first passing step matches the same
  trainer's numbers (`tests/test_pg_tis.py`). A step outside the gate leaves the parameters, the optimizer state and
  the step count as they were.
- Data. Records compile to token shards through the model's own tokenizer, with the Qwen3.5, Qwen3.8 and Gemma 4
  tokenizers as fixtures (spec F5). The codec pins tokenizer and template by hash, locates every turn by
  position and refuses a boundary it cannot place; the compiler decodes the masked tokens of every example and fails on
  a disagreement, windows at turn boundaries without cutting a turn, dedups within a person, decontaminates training
  against evaluation, checks mixtures, and counts every drop. Windows are whole exchanges, so an answer trains only
  after its complete lead-in, and a removed turn cuts the session. The codec is refused unless it serves what it
  trains, and record text never becomes a control token. The stream resumes by position, refuses a compiled set
  whose codec the artifact was not trained with, reads a set only for the purpose its split was selected under, and
  rechecks consent against the current records. Measured on the fixtures: Gemma 4's template merges consecutive model
  turns (refused), and Qwen3.8's trims whitespace and adds a reasoning-effort system turn unless the codec pins it.
- Adapters. A fresh adapter is bit-identical to the base; training moves only adapter weights; PEFT, loading the
  export onto the Hugging Face base, reproduces kilearn's output; the wrong base, a changed alpha, an unmatched target
  and an optimizer that does not hold the adapter are refused.
- Onboarding. `train()` refuses an architecture with no passing support record for the installed versions. On the
  Qwen3.5-0.8B-Base release, G0 failed at first: 7 config keys the Hugging Face class never reads, 5 of them values
  the class hardcodes (among them the fp32 linear-attention state). They are now declared and checked. G1 matches the
  release's 320 text tensors after a declared rename, and drops 168 (vision, MTP) by declaration. Gemma 4 12B needed
  no new declaration field: its class lacks the MoE and per-layer-input features its config carries (now declared
  off), and G1 checks its global-attention shapes against the real header. Qwen4-35B-A3B is transformers'
  `qwen4_exp` (the release names its type `qwen4_moe`): G0 needed three more declarations, G1 loads a checkpoint
  after transformers' own merges (each layer's experts stacked, the n-gram table joined from its shards), and the
  sparse-attention selector, which picks tokens by a top-k and so receives no gradient, is declared as such
  (`onboard.NO_GRADIENT`) rather than failing G8. Its n-gram table (20.5B weights, read a few rows a token) is
  declared host-resident (`onboard.HOST_RESIDENT`): placed on an accelerator (`model.place`, a checkpoint load onto a
  device, kilearn-run's backends), the model leaves the table in host memory and the rest goes to the card. Its
  sparse-attention selector loops over every query in Python in transformers; where its result is known without the
  loop (the keys fit its token budget, so it keeps every visible token) kilearn takes it directly
  (`model.SHORTCUTS`, proven equal to the loop, logits and gradients, by the tests).
- Precision. bf16 keeps fp32 master weights; stored in bf16, updates below bf16 precision are lost, which a test
  shows. Under bf16 autocast, Qwen3.5's linear-attention recurrence reports float32 but computes in bf16 (state off
  by 4e-3 in 128 tokens); declared fp32 islands make it match fp32 exactly.
- Two-bit weights. `w2-fp32` and `w2-h32-fp32` hold one declared linear on the grid s × {−3, −1, +1, +3} in every
  forward, with an fp32 master and one FP16 scale per 32 inputs. The scale is fitted (10.8% of the weight energy lost
  on Gaussian weights, against 21.2% with the largest magnitude over three). The trained projection, exported to ten
  bytes a group and read back, gives the trained forward exactly, and a scale step below FP16 resolution moves the
  parameter but not the forward. `w2-h32-bf16` runs the same weights with bf16 products and activations; measured
  on the 0.8B configuration, it halves what a full-attention layer keeps for the backward and saves 12% on a
  linear-attention layer.
- Packing several people in one row is checked per architecture (G7). On Gemma 4 a person's adapter gradient is
  bit-identical whatever the other person's text. On Qwen3.5 a mask cannot isolate segments, because the
  linear-attention recurrence runs across the boundary (7.3 nats on the 0.8B-Base weights), so `train()` refuses
  packed rows there, and on Qwen 4 for the same reason. Batches of whole rows up to a positions budget are not
  packing in this sense and run on every architecture.
- The chunked head (`head_chunk`, a run option). A step scores only the positions its signals weigh: the network
  that feeds the output layer runs on the whole batch, and the output layer (with Gemma 4's logit cap) is applied to
  the weighed positions a few rows at a time, each chunk made again in the backward pass. A step then holds one
  chunk's logits, not two float32 `[B, T, V]` tensors; for the exact reference KL the reference is kept as its hidden
  states. The split each architecture declares (`onboard.HEADS`) is measured on every record (G9): the loss and every
  gradient of one step against the model's own forward, with logits scaled into the range the cap bends. In fp32 they
  agree within 1e-5 (loss) and 1e-3 (gradients); under bf16 the output layer's weight gradient is rounded chunk by
  chunk, and each gradient may move twice what the contract itself moves it against fp32. Not with an adapter bank on
  the output layer, nor with the exact reference KL when the output layer carries a LoRA (both refused).
- The adapter bank. K adapters train in one loop with no special case in it. Adapter A in a bank of 1, 8 or 32 is
  bit-for-bit A trained alone on the same batches; a slot absent from a step does not move; a diverging slot is
  quarantined while the others train on, unaffected; an exported slot attaches as an ordinary adapter. The negative
  controls, batch-wide loss normalisation and one clipping norm, move A by more than 100 times the tolerance. (On its
  own rows only, A agrees to 1e-6: CPU matmul kernels are not batch-invariant, even for the base model alone.)

## Planned, not built

- A training API service (D2): the interface is data and the step is the unit, both tested; the service is not built.
- vLLM parity on real hardware (the command requires Linux, CUDA, calibrated bounds and a rejected negative artifact).
- Expert parallelism in the mesh (needs a multi-GPU machine).
- Packing on Qwen3.5 through boundary-resetting kernels, and a grouped-GEMM bank kernel (GPU).
- G8 on real weights above about 2B parameters (CPU memory); accelerator gates for full releases, and gates for other
  engines.
- fp8, int4-experts and fp4-experts; the serving export; for two-bit weights, a full learned rotation, adapters on a
  two-bit linear, and a packed kernel.
