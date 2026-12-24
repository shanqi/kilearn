# Execution contracts

`kilearn-cloud` defines strict, versioned JSON documents for training and serving on
local and Kubernetes cloud targets. It provides contracts only: there is no worker,
submission client, storage client or inference service. Importing it requires
JSON Schema support, not kilearn, PyTorch or a cloud SDK.

The schema names (`kiln.cloud.request/1` and the others) are kept as first written, so existing files stay readable.

```bash
.venv/bin/python -m pip install -e './cloud[dev]'
.venv/bin/python -m pytest -q cloud/tests
```

## Public interface

`TrainingSpec`, `ServingSpec`, `TargetSpec`, `ArtifactRef`, `ExecutionRequest` and
`ExecutionReceipt` accept a dictionary, or `from_json(text)`. Every instance owns
an immutable snapshot. `to_dict()` returns a detached copy; `to_json()` returns its
canonical JSON; `digest` is the SHA-256 of those canonical bytes. `parse_document`
dispatches only known schema versions. Invalid input raises `ContractError`.

```python
from importlib.resources import files
from kilearn_cloud import TrainingSpec, TargetSpec, ExecutionRequest

examples = files('kilearn_cloud').joinpath('examples')
work = TrainingSpec.from_json(examples.joinpath('training-cuda.json').read_text())
target = TargetSpec.from_json(examples.joinpath('target-s3.json').read_text())
inputs = [
    {'artifact': work.to_dict()[field],
     'uri': target.to_dict()['artifact_root'] + '/' + field}
    for field in ('base', 'data', 'tokenizer', 'chat_template')
]
request = ExecutionRequest({
    'schema': 'kiln.cloud.request/1',
    'workload': work.to_dict(), 'target': target.to_dict(),
    'submission_key': 'example-training-001', 'inputs': inputs,
})
print(request.workload_id, request.target_id, request.digest)
```

The packaged examples contain **illustrative digests and placement names**, not
existing artifacts, regions, GPU reservations or evidence of execution. Switching
the example target to the `gs` one (`target-gs.json`) also requires changing input
locations to its `gs://` artifact root. The workload remains byte-identical.

## Providers

A target names its provider. kilearn-cloud declares three generic ones: `local` (a process on this machine,
`file://` artifact root), `s3` (a Kubernetes target whose artifacts live under `s3://`) and `gs` (the same, under
`gs://`). A caller that wants its targets to name a specific cloud declares it before building them:

```python
from kilearn_cloud import register_provider, providers

register_provider('example-cloud', artifact_scheme='s3', by='example.providers/1')
providers()['example-cloud']   # {'artifact_scheme': 's3', 'by': 'example.providers/1'}
```

A registered provider is a Kubernetes target held to every rule `s3` and `gs` have (placement fields, one CUDA
device, an image repository, an artifact root under its scheme): registered with `artifact_scheme='s3'`, it accepts
and refuses exactly what `s3` does, and only its name, and so its target identity, differs. A name kilearn-cloud
declares is never redefined, a registered name cannot be registered again differently, and a target naming an
undeclared provider is refused as before. The wire schema checks only the name's form (lowercase letters, digits
and hyphens); which names are declared is a semantic check of this process. Registering changes no identity: a
target's digest is its own canonical bytes. A test that registers a provider does it inside
`kilearn_cloud.testing.isolated_providers()`, which puts the providers back as they were after the block.

## Identity boundaries

| Identity | Contents |
|---|---|
| Artifact content | The referenced digest, independent of its storage location |
| Workload | Source/environment/image digests, all training or serving settings, input content identities, resource requirements and optional resume identity |
| Target | Provider, backend, placement, service account, image repository, artifact root and allocated resources |
| Request | Complete workload, target, submission key and exact input bindings |
| Receipt | Complete request, explicit attempt ID, terminal status, timestamps, observed runtime, outputs, evidence references and any failure reason |

`ArtifactRef.content_digest` is the existing content identity; `ArtifactRef.digest`
is the identity of the reference document itself. Model, export and adapter
references use the existing `kiln.manifest/2` digest, **not a hash of a manifest
including its digest field**. Dataset, tokenizer, chat-template and evidence
references identify exact bytes. A multi-file bundle must have a manifest of
relative paths, file sizes and file SHA-256 values; its exact serialized bytes are
what the reference hashes. References do not assert that the content exists.

The source digest must cover the actual worker and application sources. The
environment digest identifies a pinned runtime/dependency manifest. A cloud
workload additionally requires the OCI image digest (64 lowercase hex characters,
without the `sha256:` prefix); the target supplies the repository. Local process
workloads explicitly use `image_digest: null`. Neither path accepts image tags
as a substitute for a content identity.

Canonical JSON v1 uses UTF-8, sorted object keys, compact separators and no NaN or
Infinity. Integral floats and signed zero normalize to integers. Integer-valued
numbers must fit +/- (2**53 - 1); list order is preserved, including adapter slots.
Duplicate fields, unknown fields, control characters and unrecognized versions
are rejected. All fields are explicit; parsing does not insert hidden defaults.
An identity is a content hash, not a signature or proof of truthful observation.

## Declared scope

- Training declares the existing Full, Subset, LoRA and Bank parameter forms,
  CrossEntropy and PolicyGradient signals, AdamW, and fp32/bf16 precision.
  PolicyGradient inputs still need verified advantages and sampler log probabilities.
- A resume declaration binds a checkpoint/adapter manifest, the complete serialized
  training-state file digest, saved step and canonical data-position digest. The
  future worker must verify and restore optimizer, RNG, data position and loop
  state, and compare the checkpoint with the full requested recipe. `steps` is the
  number of additional optimizer steps; `batch_size` is the effective batch across
  `micro_batches` on one device. There is no implicit restart or partial restore.
- Serving declares an exact engine version, attention backend, model length,
  cache setting, generation settings, replicas and verified readiness probe.
  A successful serving receipt lists the deployed base and any adapter in outputs.
  Such a receipt describes a ready revision at that instant, not future uptime.
- v1 represents one node and at most one accelerator per worker/replica. MPS is
  fp32 only; vLLM declarations require CUDA. Cloud targets use Kubernetes and CUDA;
  local targets use a process. Local serving has one replica. Replicas do not imply
  distributed model execution or model parallelism.
- Requests bind every referenced artifact exactly once, below the target artifact
  root. v1 intentionally accepts only plain absolute `file:///`, `s3://` or `gs://`
  locations without credentials, URL escapes, query strings or traversal. It does
  not perform cross-cloud copying. A submission key is recorded but deduplication
  requires the later execution controller; these classes do not submit anything.
- Receipts are terminal reports: succeeded, failed or cancelled. Failed startup
  may have no observed runtime. Success requires matching requested runtime/device,
  appropriate outputs and evidence references. Failed runs can report mismatched
  runtime observations so the failure can be diagnosed.

The shipped [JSON Schema](kilearn_cloud/schemas/contracts-v1.json) describes the wire
shape. **Use the Python classes for full validation**: resource, provider, artifact
binding, timestamp and receipt consistency checks are also required.

Structural validity does not establish model or adapter compatibility, physical
capacity, GPU correctness, image availability or serving parity. Workers must
verify actual bytes and configuration before modifying state; real targets must
pass their exact accelerator and engine gates. A declared dataset identity also
does not grant permission: current consent, revocation and provenance checks are
required before execution and publication. Those checks belong to a worker and a
storage layer, which are not built.
