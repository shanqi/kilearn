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
| C1 | Save and load. `SiteMap.to_record()` / `SiteMap.from_record()` write a site map as JSON (`kiln.frozen_codes/2` since K7; `/1` at this commit) and read it back to an equal map; the reader refuses another schema, an unknown grid kind, and a site whose fields are not exactly its class's in this code. `vq.install(fit=False)` installs the structure alone. `checkpoint.save(frozen_codes=<record>)` checks the record is the model's and writes it as a declared file of the artifact (`kiln_frozen_codes.json`); `checkpoint.load` reads it and calls `vq.install(fit=False)` before the strict load. Head: cbfc9a6. | `kilearn/w2/vq.py`, `kilearn/checkpoint.py` |
| C2 | Memory measurement. `python -m kilearn.cli.vq_memory` builds one mixture-of-experts layer at a release's real sizes, holds its stacked experts on a site map (nothing is fitted), runs one forward and one backward on a short row on the CPU, and reports the allocator's peak bytes beside the layer's dense bf16 size. `--experts N` measures a layer of fewer experts of the release's size. The numbers are below; **they are above the stop line, so C2 ends in a question** ("Open choices"). Head: 6eddb1b. | `kilearn/cli/vq_memory.py` |
| C3 | Sharding. A model with held parameters is sharded by `mesh.shard` as any model is: the trained parts of a held parameter (tables, scales, minimums, angles) are sharded with the block that owns it, and its codes and signs, which are buffers, are whole on every rank. Two ranks on gloo take the step one process takes. `vq.rotation_moved(model, mesh)` reduces over the ranks; `vq.to_plain` refuses a sharded model. Head: 61c0b8c. | `kilearn/w2/vq.py`, `kilearn/mesh.py` (comments only) |
| K7 | Storage precision. A site can name the precision its format keeps the grid's trained parts in: `vq.Site(grid, rotation, storage=vq.Storage("float16", flush_below=2**-14, scale_floor=2**-14))`. With one, every forward decodes from the kept values (rounded to the dtype, small values flushed to zero, scales floored), and the gradient passes the rounding straight through to the fp32 parameters. `FrozenCodes.kept()` is what an exporter writes; its decode is the trained decode to the bit. The record carries the storage. Head: 5c60c37. | `kilearn/w2/vq.py` |
| K8 | Periodic re-assignment. `vq.reassign(q, grad, alpha=, cap=)` gives a codebook parameter new codes from the gradient of its dense weight; `vq.Reassignment` runs it in rounds over groups of held parameters between optimizer steps, with a gate on a held-out measure and, on a mesh, a reduction of the gradient over the ranks and a checksum of the codes after each round. The gradient is given over its root mean square across the parameter (decided; "Open choices"). Head: df295ca. | `kilearn/w2/vq.py`, `kilearn/mesh.py` (`total_`) |
| K9 | A bf16 decode (C2's answer, with `model.recompute_layers`). `vq.decode_in(model, torch.bfloat16)` makes held codebook parameters decode to the fp32 decode rounded to bf16, to the bit, through a function that keeps nothing of the decode for the backward and sums the gradients of the entries and row scales in fp32. A rotation is applied in bf16. Not part of the format, a record or a checkpoint; `to_plain` decodes in fp32. One layer at the release's sizes peaks at 2.25x its dense bf16 size (was 9.55x). | `kilearn/w2/vq.py`, `kilearn/cli/vq_memory.py` (`--dtype`, `--decode`) |

Tests: `kilearn/tests/test_w2_vq.py`, 122 tests, ~20-40 s on CPU (two of them start ranks as processes). Run them with:

```
PYTHONPATH=$PWD/kilearn python -m pytest -q kilearn/tests/test_w2_vq.py
```

The existing w2, onboard, Qwen 4 and checkpoint suites still pass on this branch (789 passed, 5 skipped, CPU, 8 min 37 s, at ec48b32;
807 passed, 12 skipped at cbfc9a6, 813 passed, 12 skipped at 61c0b8c, 838 passed, 12 skipped at 5c60c37, 864 passed,
12 skipped at df295ca and 865 passed, 12 skipped at 897530f, all on a Linux machine with neither CUDA nor MPS,
where the device tests skip).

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

**C3, as built:**
- `mesh.shard` needed no change. A held parameter's `FrozenCodes` is a child module of the layer that owns the
  parameter, so its trained tensors are in that block's group: gathered whole for the block's forward, decoded
  there by the pre-forward hook, and given back after it. What changed is in `vq`: two functions that read the
  trained tensors outside a forward.
  - `vq.rotation_moved(model, mesh)` takes the run's mesh and returns the largest angle over every rank (a
    collective: every rank calls it at the same point). Without the mesh a sharded model is refused: before, a rank
    answered with the largest angle of its own rows.
  - `vq.to_plain` refuses a sharded model and says what to do: gather the state (`mesh.full_state`), load it into a
    model held alike (`install(fit=False)`), and export that.
- Done-when, with a test in the style of `kilearn/tests/test_mesh.py`: the shrunk Qwen 4 fixture, experts and trunk
  held on all five kinds, two steps with the stage's optimizer (`distill.stage_optimizer(lr_vq=...)`), run three
  ways: alone in one process, as one rank on gloo, and as two ranks. The losses, the gradient norm and every stored
  tensor after the steps are compared.
  - The test's lines are 1e-5 relative on a loss and 5e-4 on a trained tensor, the lines the sharded stages are held
    to. On the CPU this ran on, the three runs agree to the bit (largest difference of a trained tensor: 0.0).
  - Everything that does not train (codes, signs, every plain tensor) must be equal to the bit, and is.
  - Checked on each rank: every trained tensor is sharded; the tables of the 8 experts are cut by expert, 4 and 4;
    the codes and signs are whole; a block's parameters are given back after a forward.
  - The state gathered from the two ranks strict-loads into a model installed with `fit=False`, and that model
    saves and loads through C1's record to the same logits to the bit.
- **Codes are replicated.** Every rank holds every code: 0.39 GiB a layer at 256 experts on the C2 sites, 15.7 GiB
  for 40 layers. `mesh.rows` gives the rows of a stacked parameter a rank holds, if a later step wants a rank to
  work only on its own experts' codes.
- **Not covered:** more than two ranks, a GPU, and a held model inside a stage's own loop (`distill`'s frozen-code
  stage on a mesh). The test drives `loop.start` and `mesh.step` directly.

**K7, as built** (added after C3, at the downstream project's request; it was not in the list below):
- **The gap it closes.** The trained parts (tables, row scales, affine scales and minimums) train in fp32. A format
  that keeps them in float16 rounds them when the file is written, so the written weights were not the trained
  ones: each value moves by up to 2^-11 of itself (4.9e-4), a decoded codebook weight by up to about twice that
  (a scale times an entry), and a value under the flush line goes to zero. Training never saw any of it.
- **What a site says.** `vq.Storage(dtype, flush_below, scale_floor)`: `dtype` is "float16" or "bfloat16", rounded
  to nearest, ties to even. A rounded value smaller in magnitude than `flush_below` is kept as zero. A scale is kept
  as at least `scale_floor`. A value beyond the dtype's range is kept as its largest finite value. A site without a
  storage is as before, to the bit. The storage shows in the site's name (`vec2-u6-ax0+rot128t+f16`).
- **The decode.** Each trained part is read as `kept(p) + (p - p.detach())`: the kept value exactly, with the
  parameter's gradient. The more usual form, `p + (kept(p) - p).detach()`, is not exact in floating point when the
  kept value is far from the parameter (a floored scale), and fails the bit-for-bit test below in three cases.
- **The parameters stay fp32.** A checkpoint holds them, not their kept values, so a resumed run continues from
  where it was. An exporter writes `FrozenCodes.kept()`. Angles are not covered: they are read as they are.
- **Tests** (all CPU):
  - `Storage.kept` against numpy's float16 on 4,110 values, with the flush, the floor, the ties and the range.
  - The one asked for, on six sites (affine, codebook, rotated, stacked, a table per block of rows, axis 1): after
    optimizer steps, the decode equals, bit for bit, the decode of the parameters after their trip through the
    file's precision, done by numpy and read by a module that knows no storage.
  - Each parameter's gradient equals, to the bit, the gradient at the kept values; a flushed entry and a floored
    scale get one too.
  - On the shrunk Qwen 4 fixture with a storage on every site: a step, a save and a load to the same logits to the
    bit, and an export (`kept()` read by a model whose sites name no storage) to the same logits to the bit.
  - Run once by hand and not kept in the suite: C3's two-rank test with a storage on every site. It passed.
- **The record is `kiln.frozen_codes/2`.** A site in a record is now `{grid, rotation, storage}`. A `/1` record is
  refused, not read as "no storage". No `/1` record exists outside this branch's own tests; if one does by now, a
  reader that takes `/1` as no storage is a few lines.
- **For the downstream format to confirm** (the code takes these as parameters, so none is fixed here):
  - the flush is applied after the rounding, so a value just under the line that rounds up to it is kept;
  - a negative or zero scale is kept as the floor;
  - an out-of-range value saturates and is never an infinity;
  - the affine minimums are flushed like table entries and are not floored.
- **Memory:** the rounding makes three temporaries the size of the trained part, not of the weight. C2's numbers
  do not move (not measured again).

**K8, as built** (item 4's periodic re-assignment, on the branch owner's word; the latent straight-through stage
is not built):
- **`vq.reassign(q, grad, *, alpha, cap, parts=None)`**, for a parameter on a codebook grid (an affine grid is
  refused). `grad` is the gradient of the dense weight; it is rotated into the stored basis. For each code vector,
  with d its decode and g the gradient there:
  - the target is t = d − η·g, with η = alpha × the table's median gap between neighbouring entries × the |row
    scale| of each weight;
  - the candidate is the entry whose decode is nearest to t;
  - a vector switches when its candidate is another entry, its gain is above zero, and the gain is among the
    largest cap × (vector count) of its matrix (an expert of a stacked parameter).
  It returns the new codes and, per matrix, `vectors`, `candidates` and `switched`. It changes nothing itself. The
  target is the gradient's and never the nearest entry to a weight: with alpha zero or a zero gradient no code
  changes, whatever the codes are.
- **What the request left open, and what was built:**
  - "The gap between neighbouring entries": for each entry, the distance to its nearest other entry; the median
    over the table's entries. One number per table (per expert).
  - "The move's size": Σ (d − d_new)² / 2η. The gain is then g·(d − d_new) less that, which is the amount by which
    the candidate is nearer to the target than d is, over 2η. It is never below zero for the nearest entry when a
    vector's weights share a row scale.
  - A vector on axis 0 spans rows with different row scales. Its decode, target and distance are taken in weight
    space, each weight with its own scale and its own η.
  - With K7's storage, d and the entries are the kept values, as in a forward.
  - A negative row scale: η uses its magnitude.
- **`vq.Reassignment(model, groups, *, alpha, cap, gradient="rms", measure=None, noise=0.0, mesh=None, turn=0)`**, what a
  training loop calls between steps. `groups` are lists of held parameters' names; the downstream run builds them
  (layers in a few groups, expert codes only).
  - `open()`: the group in turn starts summing its dense gradients. No other group collects anything.
  - `round()`: re-assigns the group from the mean gradient since `open()`, reads `measure()` before and after,
    puts the old codes back when it rose by more than `noise` (or is not a number), and moves the turn on. It
    returns a record: `group`, `backwards`, `vectors`, `candidates`, `switched`, `before`, `after`, `kept`,
    `checksum`.
  - `measure` is the caller's: any function that returns a number to keep low, such as the divergence from a
    teacher on a fixed held-out batch. kilearn does not compute it.
  - The trained parts and the optimizer's state are not touched: codes are buffers. A test compares the
    optimizer's moments before and after a round, to the bit.
  - On a mesh every rank calls `open()` and `round()` at the same points. The gradient is summed over the ranks
    in place (`mesh.total_`, new), the trained parts are read whole, and after the round the ranks compare a
    SHA-256 of the group's codes; a mismatch raises.
  - `turn` is the group next in turn. A resumed run passes the one it saved; kilearn does not store it.
  - When a round is due (the first after so many tokens, then every so many) is the caller's loop's.
- **Tests** (all CPU):
  - the dense gradient rotated in is the autograd gradient of the stored weight, with trained, fixed and
    per-expert rotations;
  - a held parameter sums the dense gradient only while asked, and the sum is no part of its state;
  - alpha 0, a zero gradient and cap 0 each change no code, on six sites, also with two entries alike;
  - a planted gradient switches exactly the vectors it points at, each to its chosen entry, on six sites (stacked,
    rotated, a table per block of rows, axis 1, with a storage);
  - the cap keeps the largest gains of each matrix, with the gains computed apart in the test;
  - on a squared loss whose minimum is another set of codes, one call lands on those codes and a capped call
    lowers the loss;
  - a round changes its group's codes and nothing else; the gate takes a round back; refusals;
  - a layer under `model.recompute_layers` collects the dense gradient a kept forward collects, up to float32
    rounding (bit for bit on the Linux CPU it was built on; 1-2 ulps apart on an Apple CPU, one thread or more);
  - the mesh's part with a mocked mesh (a rank reporting other codes stops the run);
  - one rank equals two on gloo: the shrunk Qwen 4 fixture, experts in two groups of layers, two rounds with a
    held-out measure. Alone, one rank and two ranks switch the same vectors (960, then 420), report the same
    checksum, and gather the same codes.
  - Each of seven deliberate breaks of the code (gradient not rotated, the cap keeping the smallest, η without the
    row scale, a gate that never reverts, no reduction over ranks, any nearest entry switching, collecting
    always) fails at least one test.
- **Memory:** a parameter that collects keeps one more fp32 tensor of its weight's size from `open()` to
  `round()`. At the release's sizes that is 2.0 GiB for a layer's `gate_up_proj` and 1.0 GiB for its `down_proj`
  (computed from the shapes, not measured), on every rank, for every layer of the group in turn, on top of C2's
  decode. `reassign` itself works a matrix at a time and adds a few tensors of one expert's size.
- **Not covered:** an affine grid; more than two ranks; a GPU. On other hardware the ranks' gradients may differ
  in the last place from one process's, and a vector on a tie could then switch differently between a one-rank and
  a two-rank run. The ranks of one run always agree with each other, and the checksum checks it.

**K9, as built** (the answer to C2's question: recompute plus a bf16 decode):
- **`vq.decode_in(model, dtype, names=None)`**: torch.float32 (the default, as before, to the bit) or torch.bfloat16,
  for every held codebook parameter or those named. An affine parameter, a name not held and another dtype are
  refused. It is a training choice about memory, not a format: the record does not carry it, a load decodes in fp32
  until it is called again, and `to_plain` decodes in fp32 whatever the training used.
- **The decode** (`_NarrowDecode`, an autograd function): each matrix (an expert) is decoded in fp32 as before and
  rounded once, so the weight is the fp32 decode rounded to bf16, to the bit. It saves only the codes (held anyway),
  the entries and the row scales. The backward decodes each matrix again in fp32 and sums the gradients of the
  entries (`index_add_`) and of the row scales in fp32, a matrix at a time: the numerical point C2 raised.
- **A rotation** is applied in bf16 to the bf16 stored weight: the weight and the angles' gradients are the fp32
  decode's to bf16's precision, not to the bit.
- **The collected gradient** (`FrozenCodes.collect`, K8) is summed in fp32 whatever the decode's dtype.
- **Memory**, `python -m kilearn.cli.vq_memory --dtype bfloat16 --decode bfloat16` (a bf16 layer, as a training
  base is; C2's table was an fp32 layer):

  | Experts | Layer dense in bf16 | Standing | Forward: peak | Forward: kept | Step's peak above standing | Peak in all | Peak / dense bf16 |
  |---|---|---|---|---|---|---|---|
  | 32, measured | 0.193 GiB | 0.053 GiB | 0.274 GiB | 0.254 GiB | 0.378 GiB | 0.432 GiB | 2.23 |
  | 64, measured | 0.381 GiB | 0.101 GiB | 0.524 GiB | 0.504 GiB | 0.753 GiB | 0.854 GiB | 2.24 |
  | 128, measured | 0.756 GiB | 0.195 GiB | 1.024 GiB | 1.004 GiB | 1.503 GiB | 1.699 GiB | 2.25 |
  | **256, the release's count, computed** | **1.507 GiB** | 0.385 GiB | 2.024 GiB | 2.004 GiB | 3.003 GiB | **3.388 GiB** | **2.25** |

  - The 256 row is the line through the measured rows: the step's peak grows by 12,583,044 bytes an expert, the
    same to the byte from 32 to 64 and from 64 to 128.
  - The decode alone keeps 0.5x a parameter's dense fp32 size (`gate_up_proj`: the bf16 weight) and 1.0x for the
    rotated `down_proj` (the bf16 stored weight, which the rotation's einsum keeps, and the bf16 dense weight).
  - At 8 experts, for the same layer: an fp32 layer with an fp32 decode 8.76x, a bf16 layer with an fp32 decode
    8.35x, a bf16 layer with a bf16 decode 2.28x.
  - The backward is now the step's peak (it decodes one matrix at a time in fp32 beside the bf16 weight's gradient).
  - With `model.recompute_layers` a model holds one layer's peak at a time. K8's collected gradient is extra: fp32,
    3.0 GiB a layer of the group in turn at 256 experts.
- **Tests** (CPU): the bf16 weight is the fp32 decode rounded, to the bit, and the gradients of the entries and row
  scales are the fp32 decode's up to the order of an fp32 sum, on six sites (2-D, stacked, a table per block of
  rows, axis 1, with K7's storage, 16-bit codes); a rotated decode is the fp32 one to bf16's precision (trained,
  per-expert and fixed rotations); the decode keeps only its bf16 weight for the backward (an fp32 decode keeps
  at least 2.5x more); the shrunk Qwen 4 fixture trains on bf16-decoded experts, with recompute giving the kept
  forward's gradients up to float32 rounding, a fp32 collected gradient, a load that decodes in fp32, and an export
  equal to an fp32-decoding model's. A deliberate break (the entries' gradient summed in bf16) fails six of them.
- The w2, mesh, checkpoint, Qwen 4 and onboard suites pass with K9: 920 passed, 6 skipped, on an Apple CPU (8 min).

## C2: what one mixture-of-experts layer costs in memory

One `Qwen4ExpTextSparseMoeBlock` at the release config's sizes (hidden 2048, expert width 512, 8 experts a token),
its two stacked expert parameters held: `gate_up_proj` on `vec2-u6-ax0`, `down_proj` on `vec2-u6-ax0+rot128t`
(about 3 bits a weight). One row of 32 tokens, fp32, CPU, the experts' forward the model runs (`grouped_mm`). Only the
frozen-code parts train; the row asks for its own gradient. Bytes are the CPU allocator's, from the profiler's
memory events, so they do not depend on the machine.

```
python -m kilearn.cli.vq_memory --experts 128
```

| Experts | Layer dense in bf16 | Standing (codes, tables, scales) | Forward: peak | Forward: kept for the backward | Step's peak above standing | Peak in all | Peak / dense bf16 |
|---|---|---|---|---|---|---|---|
| 32, measured | 0.193 GiB | 0.059 GiB | 1.501 GiB | 1.257 GiB | 1.751 GiB | 1.811 GiB | 9.36 |
| 64, measured | 0.381 GiB | 0.107 GiB | 3.001 GiB | 2.507 GiB | 3.501 GiB | 3.608 GiB | 9.47 |
| 128, measured | 0.756 GiB | 0.202 GiB | 6.001 GiB | 5.007 GiB | 7.002 GiB | 7.203 GiB | 9.52 |
| **256, the release's count, computed** | **1.507 GiB** | 0.392 GiB | 12.001 GiB | 10.007 GiB | 14.002 GiB | **14.394 GiB** | **9.55** |

- **The 256 row is not a measurement.** The machine this ran on has 15 GB, and the layer needs 14.4 GiB plus the
  process. Every column grows by a fixed number of bytes for each expert, and the three measured rows agree on that
  number to the byte (the step's peak: 58,724,480 bytes an expert, plus 1,254,544). The 256 row is that line. A
  machine with about 17 GB free can run `python -m kilearn.cli.vq_memory` with no `--experts` to measure it.
- The process's peak RSS was 2.51, 4.30 and 7.91 GiB for the three measured rows: the allocator's peak plus about
  0.75 GiB of interpreter and libraries.
- The decode alone, as a multiple of the parameter's dense fp32 size: `gate_up_proj` peaks at 4.0× and keeps 3.0× for
  the backward; `down_proj`, which is rotated, peaks at 5.0× and keeps 4.0×.
- Where the kept bytes go, for each held weight (a dense fp32 weight is 4 bytes, a bf16 one 2):
  - 4 bytes: the int64 index the gather keeps (`codes.long()`: 8 bytes for each vector of two weights);
  - 4 bytes: the gathered vectors put back in row order (`_matrix` copies);
  - 4 bytes, rotated parameters only: the stored weight before the rotation;
  - 4 bytes: the dense weight the layer reads.
  So the forward keeps 13.3 bytes a held weight and the step peaks at 18.7, against 2 for the dense bf16 weight.
- **In a whole model** every layer's kept bytes are alive at once between the forward and the backward: 40 layers
  × 10.0 GiB = 400 GiB, against 60 GiB for the 40 layers' experts dense in bf16.
- The layer's own activations are not what costs: at 32 tokens they are a few megabytes. The cost is the decode of
  every expert, whichever the router chose.

## Open choices

### C2: how to bring the decode's memory down (decided: 1 and 3, built as K9)

The stop line was a peak above about 3× the layer's dense bf16 size. The peak is 9.5×. Nothing was changed in the
decode. The options from this file, with what the measurement says about each:

1. **A bf16 decode.** The float tensors of the decode become 2 bytes a weight; the index does not change. Estimated
   from the breakdown above, not measured: the forward keeps about 8.7 bytes a held weight in place of 13.3 (about
   6.5 GiB a layer in place of 10.0), and the peak is about 6× the dense bf16 size. **Alone it does not reach 3×.**
   It also raises a numerical question: a codebook entry's gradient is a sum over every weight that uses it, and
   that sum should stay in fp32.
2. **A decode expert by expert, inside the experts' forward.** Only the experts a step routes to are decoded, one at
   a time, so the transient peak falls to about one expert's decode (about 60 MB). The bytes kept for the backward
   fall only when few experts are hit: a batch of a few thousand tokens hits all 256, and then they are what they
   are now. It also changes K5's property that the transformers class runs unchanged: `grouped_mm` reads the whole
   stacked parameter. transformers has a registry of experts' forwards (`ExpertsInterface`,
   `config._experts_implementation`), which is one way to do it without editing the class.
3. **Recompute.** `model.recompute_layers` works with held experts as the code is now: a test on the shrunk fixture
   shows the same gradients up to float32 rounding (to the bit on one CPU, 1-2 ulps apart on another), a forward that keeps under a quarter of what it kept (there, 0.25 MB in place
   of 5.4 MB), and a backward that decodes one layer at a time. It does not lower one layer's peak (14.4 GiB at 256
   experts). It removes the 40-layer sum: the model then needs one layer's peak at a time, not 400 GiB. The cost
   is a second forward of every layer in each step, so a second decode.

Two facts hold under every option:
- 8 of the 12 bytes a held weight keeps (unrotated) are not the weight: the int64 index and the row-order copy. A
  decode that keeps only the codes it already holds and the dense weight would keep 4 bytes a weight in fp32, 2 in
  bf16. That is a rewrite of `FrozenCodes.stored()` with its own gradient, and K4's finite-difference tests would
  hold it.
- The codes are a buffer, so with `mesh.shard` every rank holds all of them (0.39 GiB a layer at 256 experts,
  15.7 GiB for 40 layers), whatever the trained parts are sharded to.

**Decided by the branch owner: options 1 and 3 together, a bf16 decode with recompute.** Built as K9, with the fp32
gradient sums and the first fact's point (keep nothing but the weight) folded in for codebook parameters. Option 2
is not built.

### K8: the unit of the gradient (decided: `"rms"`, per parameter)

The request's formula is t = d − η·g with η = alpha × gap × row scale, and a default alpha of 0.5. Taken as written,
g is the raw gradient, and then alpha is not a share of a gap: it is in the loss's units. On the shrunk fixture the
dense gradients of the experts have a root mean square near 3e-5 against weights near 2e-2, and alpha = 0.5 makes
no vector a candidate; the first candidates appear near alpha = 5,000. The number also moves with how the loss is
normalised and how a step is cut into backward passes, since the round takes the mean over the passes.

`Reassignment` therefore takes `gradient=`:

1. **`"rms"`**: the mean gradient divided by its root mean square over the parameter (all experts of a stacked
   one together). A weight with the typical gradient then has its target moved by alpha gaps, whatever the loss's
   scale; alpha = 0.5 means what it reads as. A test shows the round is the same, to the code, when the loss is
   scaled by 64 or by 1/4096. An expert that saw few tokens has small gradients against the others' and so
   switches little. This is what the tests of the round and of the ranks use.
2. **`"raw"`**: the gradient as it is, the request's formula to the letter. alpha then has to be found in the
   rehearsal over orders of magnitude, and found again when the batch or the loss changes.

Not built, and possible: the root mean square per expert in place of per parameter (every expert then switches
about as much, the rarely routed ones on noisier gradients).

**Decided by the branch owner: `"rms"`, per parameter, for the pilot.** It is now what `Reassignment` does unless
told otherwise (`gradient="rms"` is the default). `"raw"` stays, since it is the request's formula to the letter;
per expert is not built. `vq.reassign` itself takes the gradient it is given and is the same under all three.

### For the downstream format (not decided here)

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

**Already written (K1-K8, C1, C2, C3):** the table above. The interfaces are in `kilearn/w2/vq.py`:

| Interface | What it is |
|---|---|
| `Affine`, `Codebook`, `Rotation`, `Storage`, `Site`, `SiteMap` (`.to_record()`, `.from_record()`) | the formats, the precision a format keeps the trained parts in, the site map, and its JSON record |
| `FrozenCodes` (`.fit`, `.from_codes`, `.stored()`, `.kept()`, `forward()`) | one held parameter; `.kept()` is the trained parts as the file holds them |
| `install` (`fit=False`: the structure alone), `frozen`, `check`, `to_plain` | holding a model's parameters, and undoing it |
| `checkpoint.save(frozen_codes=...)`, `checkpoint.load`, `checkpoint.read_frozen_codes` | an artifact of a held model, and its record |
| `trained_names`, `param_groups`, `KINDS` | the trainable parts, by optimizer group |
| `reassign`, `Reassignment` (`.open()`, `.round()`, `.close()`, `.turn`), `FrozenCodes.collect()` / `.collected()` | moving held codes along the gradient, in gated rounds |
| `decode_in` (`FrozenCodes.decode_dtype`, `forward(dtype)`, `stored(dtype)`) | the dtype a codebook parameter decodes in, for memory in training |
| `rotation_moved` (on a mesh: `rotation_moved(model, mesh)`), `grid_bits` | numbers a run logs |
| `python -m kilearn.cli.vq_memory` (`measure`, `traced`) | one mixture-of-experts layer's memory with its experts held |
| `onboard.FROZEN_CODES`, `onboard.frozen_code_sites` | which parameters an architecture lets a grid hold |
| `distill.stage_optimizer(lr_vq=...)` | the optimizer groups in a stage |

## Not done yet: the next steps, in order

1. **C1: save and load.** Done (cbfc9a6); see the table and "C1, as built" above.
2. **C2: memory measurement.** Measured (6eddb1b); the numbers are in "C2: what one mixture-of-experts layer costs
   in memory" above. The peak was 9.5× the layer's dense bf16 size; the answer (a bf16 decode with recompute) is
   built as K9, and the peak is 2.25×.
3. **C3: sharding.** Done (61c0b8c); see the table and "C3, as built" above.
4. **Re-assignment.** Periodic re-assignment is built as K8 (df295ca), on the branch owner's word; see "K8, as
   built" and the choice of the gradient's unit, now decided. The other half of the old item, a latent straight-through
   stage, is not built and was not asked for.
5. **Downstream (not in this repo):** the downstream format's codec and test vectors, a start builder that
   supplies codes through `vq.install(codes=...)` (`FrozenCodes.from_codes`), the exporter to the downstream
   format, data, and the Job. For K8: the groups of layers, the schedule of rounds (when the first is due, how
   often), the held-out batch and its measure, saving `Reassignment.turn` with the run's state, and the pilot's
   numbers (alpha, cap, the gate's noise).

**What is next:**
- C2's question is answered and built (K9). K8's unit is decided.
- **Built after the hand-over:** `"block_inject_weight.weight"` in `onboard.FROZEN_CODES["Qwen4ExpForCausalLM"]`
  ("a hyper-connection block's inject projection [4, hidden]: one row a stream"). The downstream site map holds every
  `(attn|mlp)_hyper_connection.block_inject_weight` as a trained 8-bit affine site (group 32), like the mixers.
  `test_the_qwen4_sites_are_eligible_and_a_map_that_holds_the_router_is_refused` checks that a map holding exactly
  these parameters passes `onboard.frozen_code_sites`.
- Nothing else on the list above is waiting to be built in this repository.

## Before a merge

- `docs/public-api.txt` was last written before this branch, so `tools/tests/test_public_api.py` fails its
  snapshot comparison (its other 20 tests pass). It failed the same way before C1. The branch's additions to the
  public API, as `tools/public_api.py` prints them: the module `kilearn.w2.vq` (with K7's `Storage`, K8's
  `reassign` and `Reassignment`, and K9's `decode_in`), `mesh.total_`, `onboard.FROZEN_CODES` and `onboard.frozen_code_sites`,
  `distill.stage_optimizer(lr_vq=...)`, `checkpoint.save(frozen_codes=...)`, and the module
  `kilearn.cli.vq_memory`. The snapshot was not regenerated here: docs/PUBLIC-API.md makes that a reviewed
  change, which belongs to the merge (`make api`).
- Not in any `__all__`, so private by that rule, though this file names them as interfaces: `vq.rotation_moved`,
  `vq.grid_bits`, `vq.KINDS`, `vq.nearest`, `checkpoint.read_frozen_codes`. Whether a downstream project should
  import them is for the same review.
- `tools/tests/test_mutation_registry.py` fails on this branch since c593980, the first frozen-code commit: three
  registered mutations name lines of `kilearn/w2/distill.py` that the commit reworded ("... are counted among the
  protected tensors", found 0 times). It passes on `main` at 7720ef5. Not fixed here: the registry's entries need
  the new wording, and each mutation checked to still fail its test. The other 160 tests under `tools/tests` pass.
- `tools/content_boundary.py` finds nothing in the tracked files, under its generic rules.
- `kilearn/tests/test_mesh.py` and `test_mesh_stages.py` pass at 61c0b8c and at df295ca (38 passed, CPU, gloo):
  `mesh.py` changed in its comments, and gained `total_` with K8.

Nothing on this branch has run on a GPU.
