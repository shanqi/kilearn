# Run the single-device accelerator gate

The gate measures one declared model, precision, device and runtime before distributed work begins. Its receipt
covers forward and gradient parity, training performance, fresh-process resume, and independently loaded
Transformers serving. CPU onboarding records remain architecture/configuration baselines.

**Measured:** the strict Apple M5/MPS run passed for the seeded tiny Qwen3.5 fixture, Full fp32 parameters, eager attention, batch size 2 and sequence length 16.
Its runtime was PyTorch 2.14.0, Transformers 5.17.0 and safetensors 0.8.0 on macOS 27.0.1. This result does not
establish full-release, CUDA, other precision, packing or distributed support.
The PyTorch distribution metadata reports `2.14.0+default`; the runtime reports `2.14.0`. Both values and the build
configuration hash are retained in the receipt.

| Measurement | Result from this receipt |
|---|---|
| CPU/device correctness | worst logprob difference 9.54e-7; worst gradient difference 2.98e-8 |
| Training | 1,229.75 supervised tokens/second; median step 20.71 ms |
| MPS memory | maximum sampled driver allocation 21,020,672 bytes (20.05 MiB); no exact peak measurement |
| Resume | model, optimizer, step, RNG and trajectory match; both omitted-state controls rejected |
| Transformers serving | all 2,048 teacher-forced logprobs match exactly; greedy token IDs match; changed-weight control rejected |

The initial strict failure and the relaxed diagnostic remain recorded. Each receipt is under
`artifacts/` on the machine that ran the gate, and stays there: `artifacts/` is not
committed.
The final run uses an equivalent token-logprob selection that supports strict deterministic MPS backward.
CUDA was unavailable, and the vLLM invocation remained blocked.

## Run

From the workspace root, with the pinned training dependencies installed:

```bash
PYTORCH_ENABLE_MPS_FALLBACK=0 WORLD_SIZE=1 .venv/bin/python -m kilearn.cli.accelerator_gate \
  kilearn/kilearn/fixtures/accelerator/mps_tiny_fp32.json /tmp/kilearn-mps-gate
```

The output directory must be new. No model download occurs. The
[checked-in profile](../kilearn/fixtures/accelerator/mps_tiny_fp32.json) contains every required setting:

| Setting | Initial profile |
|---|---|
| Execution | `mps`, `fp32`, `deterministic_algorithms: true`, one device, four CPU threads |
| Model and data | tiny Qwen3.5 seed 17; run seed 991; data seed 20261027; batch 2 × 16; no packing |
| Optimizer and steps | AdamW, learning rate 0.001, weight decay 0.01; 2 warmup, 5 measured, 3 resume steps |
| Forward bounds | mean absolute logprob difference ≤ 0.0001; worst position ≤ 0.001 |
| Gradient and resume bounds | gradient absolute/relative 0.00001/0.001; resume 0.000001/0.00001 |
| Performance bounds | at least 1 supervised token/second; at most 1 GiB observed device allocation |

Declare the complete profile and its tolerance rationale before running. Missing fields, invalid values and
unsupported precision are refused. Changing the model, shape, device, bounds or runtime requires a new receipt.
A local verified kilearn checkpoint can replace the tiny fixture using `model: {"kind": "checkpoint", "path": "..."}`;
that measures a separate configuration. CUDA requires an available selected device with a physical UUID and
`CUBLAS_WORKSPACE_CONFIG=:4096:8` (or `:16:8`) set before launch. Only a CUDA profile requires the variable: a CPU or
MPS gate runs no cuBLAS and runs without it, on a CUDA build of torch too (whose TF32 and cuDNN flags the gate still
turns off).

For a CPU protocol check, copy the profile and set `device` to `cpu`. It exercises training, resume and serving;
a completed CPU run returns `cpu_validation_only`, with `passed: false`. Setting `deterministic_algorithms` to `false`
permits diagnostics only: an accelerator run then remains `diagnostic_only` with `passed: false`. Neither mode
qualifies hardware. An unavailable requested accelerator is reported without substituting CPU execution.

## Read the receipt

`OUTPUT/report.json` records the profile and implementation hashes, initial and trained artifact identities,
runtime configuration, package/build versions, physical device information, stage measurements and negative
controls. Retain the entire output directory, including resume requests, worker logs and checkpoint artifacts.
The command exits zero only for `status: "passed"`; inspect each stage when it returns nonzero.

A pass requires CPU-versus-device forward and gradient agreement, synchronized optimizer steps within the
declared performance bounds, and a fresh-process continuation matching model, optimizer, data position and RNG
state. Omitting optimizer state must change the model; omitting RNG restoration must change the trajectory. The
trajectory records the raw random draw of every step, not only the thresholded loss mask, so that control is
deterministic rather than a coin flip at a small profile. The gate restores the process's determinism setting
when it returns.

The serving stage loads the saved artifact independently through Transformers, compares teacher-forced
logprobs, and checks greedy token IDs against training-side generation. A valid artifact with deliberately
changed weights must fail the original reference. This tests eager token-ID serving without a KV cache;
tokenizer/chat-template behavior and vLLM remain separate measurements.

MPS exposes allocation samples taken around completed steps, not exact within-step peaks. Its 1 GiB bound
applies to the reported sampled driver allocation. CUDA also reports allocator peaks. Timing includes data
creation/transfer and host metric work, while checkpoint and serving work are excluded. These small-fixture
bounds are readiness checks, not capacity estimates for real workloads.

## Separate vLLM parity gate

On Linux with CUDA and vLLM available, set the artifact paths and predeclared, calibrated mean/worst-position
bounds before running:

```bash
.venv/bin/python -m kilearn.cli.check_engine "$GOOD_ARTIFACT" \
  --negative-artifact "$BAD_ARTIFACT" \
  --mean-tolerance "$MEAN_BOUND" --max-tolerance "$MAX_BOUND" \
  --rationale "$BOUND_RATIONALE" --report /tmp/kilearn-vllm-parity.json
```

Both inputs must be valid kilearn artifacts with the same model/configuration, precision, tokenizer/codec identity
and tensor layout. The negative artifact must contain different weights. Both are scored against the good
artifact's training-side probes and reference; the good artifact must pass both bounds and the negative artifact
must fail at least one. The report must be outside both artifacts. This gate tests token-ID logprob parity only;
an unavailable engine produces `blocked` and establishes no serving result.

The gate is `kilearn.cli.accelerator_gate`; the CPU onboarding gate is `kilearn.onboard`.
