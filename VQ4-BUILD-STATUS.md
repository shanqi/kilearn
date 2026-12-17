# Frozen-code grids for a mixture-of-experts model: build status

Branch `vq-aware-qwen4`, cut from `main` at 7720ef5. This file is the branch's hand-over note. It goes
before a merge.

**Goal:** train a model whose weights are already on low-bit grids chosen by a one-shot quantizer, with the codes
held fixed. The parts that train are:

- the codebooks, row scales, and affine scales and minimums;
- the butterfly angles of the input rotation on the expert down projection.

The first target is Qwen 4 35B-A3B (`Qwen4ExpForCausalLM`). The concrete formats, the codec, the start builder, the
exporter, data and Jobs belong to a downstream project. This branch is the generic mechanism only.

## What is done (CPU tests only, no GPU run)

| Piece | What it is | Where |
|---|---|---|
| K1 | A per-site format map: `vq.SiteMap` (regex → `vq.Site`). It refuses an unmatched pattern or a double claim. `vq.check` refuses a model held otherwise. `onboard.FROZEN_CODES` + `onboard.frozen_code_sites` declare which parameters of an architecture may be held, and refuse the router. | `kilearn/w2/vq.py`, `kilearn/onboard.py` |
| K2 | An affine grid `vq.Affine(bits, group)`: decodes to s·q + m. Codes are held; scales and minimums train. Includes a generic min/max fit. | `kilearn/w2/vq.py` |
| K3 | A codebook grid `vq.Codebook(dim, bits, axis, rows_per_table)`: one table of 2^bits vectors per matrix (per expert), vectors cut along the output axis (axis 0) or the input axis, and a scale per output row. With `rows_per_table`, each block of that many output rows has its own table (a fused gate and up projection quantized as two). Includes a generic k-means fit. | `kilearn/w2/vq.py` |
| K4 | Frozen-code gradients. The decode is plain autograd, checked against finite differences for every grid and rotation case. Codes and signs are buffers and get no gradient. | `kilearn/w2/vq.py` |
| K5 | Stacked experts `[E, out, in]`, held as `FrozenCodes` beside the owner (`<attr>_q`). A pre-forward hook puts the decoded weight where the layer reads it, so the transformers class runs unchanged. Between forwards the attribute is a meta placeholder, so no second dense copy is kept. Tested end to end on the shrunk Qwen 4 fixture: forward, backward and an AdamW step on all five kinds. The router stays bit-identical, and the plain export (`vq.to_plain`) is the same function. | `kilearn/w2/vq.py`, `kilearn/onboard.py` |
| K6 | The trainable rotation `vq.Rotation(block, trainable, per_expert)`. Signs are fixed and supplied as data; butterfly angles train (`w2.butterfly`, the same family as the two-bit trained rotation). With all angles at zero, the read is exactly the two-bit signed Hadamard transform (tested against `w2.signed_fwht`). There is one angle set per parameter, or per expert with `per_expert`. The optimizer kinds are `vq.KINDS` (`vq.param_groups`, and `distill.stage_optimizer(lr_vq=...)` → groups `vq_<kind>`). The checkpoint keys are `<param>_q.{codes, codebook, row_scales, affine_scales, affine_mins, signs, angles}`, and they strict-load into a model installed alike. | `kilearn/w2/vq.py`, `kilearn/w2/distill.py` |
| C1 | Save and load. `SiteMap.to_record()` / `SiteMap.from_record()` write a site map as JSON (`kiln.frozen_codes/1`) and read it back to an equal map; the reader refuses another schema, an unknown grid kind, and a site whose fields are not exactly its class's in this code. `vq.install(fit=False)` installs the structure alone. `checkpoint.save(frozen_codes=<record>)` checks the record is the model's and writes it as a declared file of the artifact (`kiln_frozen_codes.json`); `checkpoint.load` reads it and calls `vq.install(fit=False)` before the strict load. Head: cbfc9a6. | `kilearn/w2/vq.py`, `kilearn/checkpoint.py` |

Tests: `kilearn/tests/test_w2_vq.py`, 53 tests, ~6 s on CPU. Run them with:

```
PYTHONPATH=$PWD/kilearn python -m pytest -q kilearn/tests/test_w2_vq.py
```

The existing w2, onboard, Qwen 4 and checkpoint suites still pass on this branch (789 passed, 5 skipped, CPU, 8 min 37 s, at ec48b32;
807 passed, 12 skipped at cbfc9a6 on a Linux machine with neither CUDA nor MPS, where the device tests skip).

**C1, as built:**
- The record is a file of the artifact, declared and hashed in the manifest's `files` like the resume state. The
  manifest schema has no new field, so the stop rule of C1 did not arise. A field in the manifest instead is a small
  change (`manifest.build`, `COMPARED_FIELDS`) if that is preferred; nothing else depends on which.
- Done-when, each with a test: the shrunk Qwen 4 fixture, held experts and trunk after one step on every kind, saves
  and loads to the same logits to the bit (copied, placed with `device=`, and with `stored_dtypes=True`); a record
  that differs from the site classes is refused, in `from_record` and through `checkpoint.load`; a checkpoint
  without the record is written and read as before (no record file, the same manifest fields).
- `checkpoint.save` refuses a held model without its record, a record for a model that holds nothing, and a record
  that is not the model's (`vq.check`). A record this code reads but that is not the tensors' format (other bits, a
  parameter more) is the strict load's to refuse, by shape or by name.
- A load decodes to the dtype the model is built in (the contract's master, or the config's with
  `stored_dtypes=True`): the dtype a layer had when it was held is not stored.

## Open choices (for the downstream format, not decided here)

- **Rotation angles:** one set per stacked parameter (the default here) or one per expert (`per_expert=True`). Per
  expert is 256× the angles and needs the kernel to read a rotation per expert. Both are built and tested.
- **Bias-free affine:** the affine grid always trains a minimum. A format without one would need a flag.

## For a session continuing this branch

**Rules:**
- Work on branch `vq-aware-qwen4` only. Never push to `main`, never merge, and open no pull request unless asked.
- Code and CPU tests only; no GPU.
- No product or company names, data paths or machine names in this repository. Write "a downstream project".
- Extend the existing modules (`w2`, `onboard`, `checkpoint`, `mesh`); never copy one to edit it.
- Commit each piece with its tests passing:

  ```
  PYTHONPATH=$PWD/kilearn python -m pytest -q kilearn/tests/test_w2_vq.py
  ```

  Before pushing, also run `kilearn/tests/test_w2_*.py`, `test_onboard*.py`, `test_qwen4.py` and `test_checkpoint*.py`.
- When a piece needs a decision that is not written here, stop. Write the question under "Open choices" below with
  the options, commit, and push.
- Update this file at the end of every piece: what is done, the head commit, and what is next.

**Already written (K1-K6, C1):** the table above. The interfaces are in `kilearn/w2/vq.py`:

| Interface | What it is |
|---|---|
| `Affine`, `Codebook`, `Rotation`, `Site`, `SiteMap` (`.to_record()`, `.from_record()`) | the formats, the site map, and its JSON record |
| `FrozenCodes` (`.fit`, `.from_codes`, `.stored()`, `forward()`) | one held parameter |
| `install` (`fit=False`: the structure alone), `frozen`, `check`, `to_plain` | holding a model's parameters, and undoing it |
| `checkpoint.save(frozen_codes=...)`, `checkpoint.load`, `checkpoint.read_frozen_codes` | an artifact of a held model, and its record |
| `trained_names`, `param_groups`, `KINDS` | the trainable parts, by optimizer group |
| `rotation_moved`, `grid_bits` | numbers a run logs |
| `onboard.FROZEN_CODES`, `onboard.frozen_code_sites` | which parameters an architecture lets a grid hold |
| `distill.stage_optimizer(lr_vq=...)` | the optimizer groups in a stage |

## Not done yet: the next steps, in order

1. **C1: save and load.** Done (cbfc9a6); see the table and "C1, as built" above.
2. **C2: memory measurement.** The decode of a stacked expert parameter is dense and fp32, for the whole layer, in
   every forward, plus the rotation einsum's temporaries.
   - **Build:** a CPU test or tool that reports the peak bytes of one forward + backward of one MoE layer. Use the
     release config's real expert sizes (`kilearn/kilearn/fixtures/qwen4-35b-a3b/release_config.json`: num_experts,
     moe_intermediate_size, hidden_size) and a short sequence. Report the numbers in this file.
   - **Done when:** the numbers are here, next to the layer's dense bf16 size.
   - **Stop and write the options** if the peak is above ~3× the layer's dense bf16 size. Options: a bf16 decode,
     a decode expert by expert inside the experts' forward, or recompute. Do not pick one alone.
3. **C3: sharding.** Untested with `mesh.shard` (FSDP2). The first pilot runs replicated, so this comes after C1 and
   C2.
   - **Build:** held parameters sharded with their block; codes and signs are buffers and are replicated.
   - **Done when:** one rank equals two on CPU with gloo, in the style of `kilearn/tests/test_mesh.py`: the same loss
     and the same step on a tiny model with held parameters.
4. **Re-assignment (later, after a pilot: do not start it on this branch without a decision).** The codes stay as the start put them. A latent straight-through
   stage, or periodic nearest-entry re-assignment (`vq.nearest` exists), is the step after the frozen-code pilot.
5. **Downstream (not in this repo):** the downstream format's codec and test vectors, a start builder that
   supplies codes through `vq.install(codes=...)` (`FrozenCodes.from_codes`), the exporter to the downstream
   format, data, and the Job.

Nothing on this branch has run on a GPU.
