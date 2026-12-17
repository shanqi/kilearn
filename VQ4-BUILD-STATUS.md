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
| K3 | A codebook grid `vq.Codebook(dim, bits, axis)`: one table of 2^bits vectors per matrix (per expert), vectors cut along the output axis (axis 0) or the input axis, and a scale per output row. Includes a generic k-means fit. | `kilearn/w2/vq.py` |
| K4 | Frozen-code gradients. The decode is plain autograd, checked against finite differences for every grid and rotation case. Codes and signs are buffers and get no gradient. | `kilearn/w2/vq.py` |
| K5 | Stacked experts `[E, out, in]`, held as `FrozenCodes` beside the owner (`<attr>_q`). A pre-forward hook puts the decoded weight where the layer reads it, so the transformers class runs unchanged. Between forwards the attribute is a meta placeholder, so no second dense copy is kept. Tested end to end on the shrunk Qwen 4 fixture: forward, backward and an AdamW step on all five kinds. The router stays bit-identical, and the plain export (`vq.to_plain`) is the same function. | `kilearn/w2/vq.py`, `kilearn/onboard.py` |
| K6 | The trainable rotation `vq.Rotation(block, trainable, per_expert)`. Signs are fixed and supplied as data; butterfly angles train (`w2.butterfly`, the same family as the two-bit trained rotation). With all angles at zero, the read is exactly the two-bit signed Hadamard transform (tested against `w2.signed_fwht`). There is one angle set per parameter, or per expert with `per_expert`. The optimizer kinds are `vq.KINDS` (`vq.param_groups`, and `distill.stage_optimizer(lr_vq=...)` → groups `vq_<kind>`). The checkpoint keys are `<param>_q.{codes, codebook, row_scales, affine_scales, affine_mins, signs, angles}`, and they strict-load into a model installed alike. | `kilearn/w2/vq.py`, `kilearn/w2/distill.py` |

Tests: `kilearn/tests/test_w2_vq.py`, 30 tests, ~1 s on CPU. Run them with:

```
PYTHONPATH=$PWD/kilearn python -m pytest -q kilearn/tests/test_w2_vq.py
```

The existing w2, onboard and Qwen 4 suites still pass on this branch (766 passed, 5 skipped, CPU, 4 min 44 s).

## Open choices (for the downstream format, not decided here)

- **Rotation angles:** one set per stacked parameter (the default here) or one per expert (`per_expert=True`). Per
  expert is 256× the angles and needs the kernel to read a rotation per expert. Both are built and tested.
- **Bias-free affine:** the affine grid always trains a minimum. A format without one would need a flag.

## Not done yet: the next steps, in order

1. **Contract wiring.** Records and `checkpoint.load` know nothing of the frozen-code grids yet. A load must
   `vq.install` the structure (with the site map from the record) before the strict load. That is the frozen-code
   counterpart of the two-bit contract's rebuild. Today the test installs the structure itself and then strict-loads.
2. **Memory at scale.** The decode of a stacked expert parameter is dense, fp32, for the whole layer in every
   forward, plus the rotation einsum's temporaries. This is fine for the first pilot sizes, but it needs a
   measurement on a real layer before a GPU run. A chunked decode (expert by expert) would be the fix if the peak is
   too high. Activation recompute reruns the pre-forward hook, so it composes.
3. **Sharding.** It is untested with `mesh.shard` (FSDP2). The first pilot runs replicated, so this is not needed
   before the pilot.
4. **Re-assignment (later, after a pilot).** The codes stay as the start put them. A latent straight-through
   stage, or periodic nearest-entry re-assignment (`vq.nearest` exists), is the step after the frozen-code pilot.
5. **Downstream (not in this repo):** the downstream format's codec and test vectors, a start builder that
   supplies codes through `vq.install(codes=...)` (`FrozenCodes.from_codes`), the exporter to the downstream
   format, data, and the Job.

Nothing on this branch has run on a GPU.
