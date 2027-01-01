"""What a two-bit student's distillation is made of, apart from any one study's arms and driver: token rows and the
teacher's stored targets for them, held-out KL and CE, the gathered checkpoints of a sharded run and the checkpoint
assembled from one, what a run reads of its codes, offsets, signs and rotations as it trains, the learning-rate
schedule, a stage's parameter choice and optimizer, and the running mean of the trained weights.

Token rows are a safetensors file with one tensor, `input_ids` [N, L]: position t of a row reads its first t + 1
tokens and predicts the next, and every position counts. The teacher's targets for a rows file are taken once
(`take_targets`: its top-K IDs, their log-probabilities and the tail, kilearn/teacher.py), and a run is then trained
and scored against the stored targets with no teacher on the card.

The two-bit pilot's command line (kilearn.cli.w2_pilot) and the SFT and policy stages (kilearn.w2.sft, kilearn.w2.policy) are
built on this module.
"""

from __future__ import annotations

import contextlib
import json
import math
import shutil
from pathlib import Path
from typing import Mapping, Sequence

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn

from kilearn import checkpoint as ck
from kilearn import data as kd
from kilearn import loop
from kilearn import manifest as mf
from kilearn import mesh as kmesh
from kilearn import model as km
from kilearn import onboard
from kilearn import params as kp
from kilearn import signals as ks
from kilearn import teacher as kt
from kilearn import w2
from kilearn.w2 import vq
from kilearn.w2.codec import _float64

__all__ = ["CODES_FILE", "CodeLog", "GATHERED_FILE", "GATHERED_WEIGHTS", "WeightAverage", "angle_count", "assemble",
           "codes_changed", "confidence", "evaluate", "gather_student", "load_stage_optimizer", "memory", "mesh_memory", "offset_line",
           "offset_numbers", "offset_ramp", "offset_steps", "offsets_changed", "offsets_in_use", "packed_codes",
           "part_folder", "probe_offsets", "protected_names", "quantized_start", "read_gathered", "read_rows", "refuse_existing", "run_precision",
           "rotation_moved", "rotation_trains", "schedule", "shards_file", "sign_count", "signs_flipped",
           "stage_optimizer", "take_targets", "teacher_slice", "vq_rates", "what_trains", "write_gathered"]


def read_rows(path: str | Path) -> torch.Tensor:
    with safe_open(str(path), framework="pt") as f:
        if set(f.keys()) != {"input_ids"}:
            raise ValueError(f"{path} must hold exactly one tensor, input_ids [N, L]; it holds {sorted(f.keys())}")
        rows = f.get_tensor("input_ids")
    if rows.ndim != 2 or rows.shape[1] < 2 or rows.is_floating_point():
        raise ValueError(f"{path}: input_ids must be integers [N, L] with L >= 2, got {list(rows.shape)}")
    return rows.long()


GATHERED_WEIGHTS, GATHERED_FILE = "gathered.safetensors", "gathered.json"
CODES_FILE = "codes.safetensors"  # in a sharded checkpoint: the packed codes of the log line before its step's


def shards_file(rank: int) -> str:
    return f"optimizer-{rank:04d}.pt"


def part_folder(folder: Path) -> Path:
    """Where a gathered folder is written before it is complete; renamed to `folder` after its record."""
    return folder.with_name(folder.name + ".part")


def write_gathered(folder: str | Path, state: dict[str, torch.Tensor], recorded: dict) -> None:
    """What rank 0 of a sharded run writes into a folder that is not yet the run's result (`part_folder`): the model's
    stored tensors as gathered, at once, then the record, with each tensor's entry as held in memory, so other
    bytes are refused when the folder is read. The caller renames the folder into place after it."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    save_file(state, str(folder / GATHERED_WEIGHTS))
    payload = json.dumps({**recorded, "tensors": mf.tensor_entries(state)}, sort_keys=True)
    (folder / GATHERED_FILE).write_text(payload, encoding="utf-8")


def gather_student(model: nn.Module, stored: tuple[str, ...], mesh, folder: str | Path, recorded: dict) -> None:
    """The model of a sharded run at its end, for a stage that keeps no checkpoints of its own: every rank gives its
    shards, rank 0 holds the model whole and writes it as gathered with `recorded` (what `assemble` needs: precision,
    step, trainable, parent, sites, config, and whether signs or a rotation were training). A collective; nothing is
    written over, and the folder is in place when any rank returns."""
    folder = Path(folder)
    if any(kmesh.gather(folder.exists(), mesh)):
        raise FileExistsError(f"{folder} exists: a sharded run does not write over a gathered model")
    state = kmesh.full_state(model, stored, mesh)
    part, lead = part_folder(folder), kmesh.rank(mesh) == 0
    if lead and part.exists():
        shutil.rmtree(part)
    kmesh.gather(None, mesh)
    if lead:
        write_gathered(part, state, recorded)
        part.rename(folder)
    kmesh.gather(None, mesh)  # every rank waits here until the folder is in place


def read_gathered(gathered: str | Path, *, unrecorded: bool = False) -> tuple[nn.Module, dict]:
    """The model a sharded run gathered, whole in its master dtype (or in the dtypes it was gathered in, for a run
    whose student was loaded in its stored dtypes), and the run's record of it: the two-bit graph
    and the frozen-code grids (`frozen_codes`, a site map) rebuilt from the record, the tensors checked against their recorded entries, a strict load. A record without the
    entries (the first sharded runs', written before records carried them) is refused unless `unrecorded` is asked
    for by name (`assemble --unrecorded`): its tensors cannot be checked, and an unchecked load is never a default."""
    gathered = Path(gathered)
    meta = json.loads((gathered / GATHERED_FILE).read_text(encoding="utf-8"))
    tensors = load_file(str(gathered / GATHERED_WEIGHTS))
    if "tensors" not in meta and not unrecorded:
        raise ValueError(f"{gathered}: its record carries no tensor entries, so its tensors cannot be checked; "
                         "a folder of the first sharded runs is read only with assemble --unrecorded")
    if "tensors" in meta:
        mismatches = mf.diff_tensors(meta["tensors"], mf.tensor_entries(tensors))
        if mismatches:
            raise km.StrictLoadError(mismatches)
    contract = kp.contract(meta["precision"])
    # A run whose student was loaded in its stored dtypes (a base kept in bf16, `checkpoint.load_as_saved`) gathers
    # those dtypes: the model is built in its config's and each tensor takes its own, as that load does.
    stored = "tensors" in meta and not ck.stored_as_masters(meta["precision"], meta["tensors"])
    build = ck._build_dtype(meta["config"]) if stored else contract.master
    model = km.build(meta["config"], dtype=build, init=False)
    if contract.tables is not None:  # as checkpoint.load: the vocabulary tables first
        w2.rebuild_tables(model, *onboard.tables(model, meta["precision"]), contract.tables)
    if meta["sites"]:
        w2.rebuild(model, meta["sites"], contract.w2)
    if meta.get("frozen_codes"):  # parameters held on frozen-code grids: the structure from the record, as a load does
        vq.install(model, vq.SiteMap.from_record(meta["frozen_codes"]), fit=False)
    if meta.get("sign_latents"):  # the run was training its signs: their latents are among the tensors
        w2.train_signs(model)
    # Its rotations: the angles an earlier stage stored on its linears, and those this run was training, in the
    # reading their names say. Both are among the tensors, as in a checkpoint (`checkpoint.load`).
    w2.rebuild_rotation(model, tensors)
    if stored:
        ck.as_stored(model, tensors, meta.get("held_dtypes"))
    km.load_state_strict(model, tensors)
    if stored and build != contract.master:
        kp.hold_base(model, build)
        model.requires_grad_(False)
    return model, meta


def vq_rates(pairs: Sequence[str] | Mapping[str, float] | None) -> dict[str, float] | None:
    """`--lr-vq KIND=RATE ...` as `stage_optimizer`'s `lr_vq`: the frozen-code kinds that train, each at its rate
    (`vq.KINDS`); None when none is given. A mapping (a run built in a program) is taken as it is. A kind named
    twice, or not one of `vq.KINDS`, is refused."""
    if not pairs:
        return None
    if isinstance(pairs, Mapping):
        rates = dict(pairs)
    else:
        rates = {}
        for pair in pairs:
            kind, sep, rate = pair.partition("=")
            if not sep or kind in rates:
                raise ValueError(f"--lr-vq takes KIND=RATE once a kind, got {pair!r}")
            rates[kind] = float(rate)
    unknown = sorted(set(rates) - set(vq.KINDS))
    if unknown:
        raise ValueError(f"unknown frozen-code kinds {unknown}; known: {list(vq.KINDS)}")
    return {kind: float(rate) for kind, rate in rates.items()}


def what_trains(model: nn.Module, *, lr_rotation: float | None = None, lr_vq: Mapping[str, float] | None = None) -> dict:
    """What a stage's start line says of the rates it was given, as `stage_optimizer` will take them: `lr_vq`, the rates
    of the frozen-code kinds `model` has parts of (None when none of them trains); `lr_vq_absent`, the kinds given a
    rate that it has no part of; `angles_trained`, over the two-bit rotations (`lr_rotation`) and the frozen-code ones
    (the kind "rotation"). A model in which nothing would train is refused: a stage asks before it writes its log or
    claims a folder."""
    parts = vq.trained_names(model)
    trains = {kind: rate for kind, rate in (lr_vq or {}).items() if parts[kind]}
    if not trains and not w2.scale_names(model) + w2.table_scale_names(model):
        raise _nothing_to_train(model)
    angles = angle_count(model) if lr_rotation is not None else 0
    if "rotation" in trains:
        angles += sum(model.get_parameter(name).numel() for name in parts["rotation"])
    return {"lr_vq": trains or None, "lr_vq_absent": sorted(set(lr_vq or {}) - set(trains)), "angles_trained": angles}


def _nothing_to_train(model: nn.Module) -> ValueError:
    return ValueError("nothing to train: the model has no two-bit linears, and no rate is given (lr_vq, --lr-vq KIND=RATE) "
                      f"to a frozen-code kind it has parts of: {[k for k, names in vq.trained_names(model).items() if names]}")


def quantized_start(artifact: str | Path, manifest: Mapping) -> tuple[str, dict | None]:
    """What a stage starts from: a quantized student whose parent is its teacher's digest. Its weights are held on
    two-bit linears (a `w2` contract), on frozen-code grids (`kilearn.w2.vq`, the site map its artifact carries), or
    both. Returns the parent and the frozen-code record (None without one), which the run's saves carry on, so that
    each loads held as the start was. Anything else is refused."""
    parent, sites = manifest["lineage"]["parent"], ck.read_frozen_codes(artifact, manifest)
    if (kp.contract(manifest["precision"]).w2 is None and sites is None) or not parent:
        raise ValueError(f"{artifact} is not a quantized student: an artifact whose weights are held on two-bit linears "
                         "(a w2 contract) or on frozen-code grids (its site map), and whose parent is its teacher's digest")
    return parent, None if sites is None else sites.to_record()


def run_precision(saved: str, compute: str, base: torch.dtype | None = None) -> str:
    """The contract a stage runs a student under, from the one it was saved under and the run's compute dtype ("fp32"
    or "bf16"). A two-bit student: its sibling (`params.sibling`), the same grids computing in that dtype. A student
    held on frozen-code grids alone, saved under a plain contract: `fp32`, or for bf16 the saved contract where it
    computes in bf16 already (`bf16`, `bf16-narrow`), else `bf16`; its grids decode the same under each. `base`: the
    dtype the student's base is kept in (`params.base_dtype`). One below fp32 is refused under an fp32 compute, where
    its first forward would multiply it by fp32 activations: here a run has claimed nothing yet."""
    if compute == "fp32" and base not in (None, torch.float32):
        raise ValueError(f"the student's base is kept in {str(base).removeprefix('torch.')}, which a run computing in fp32 "
                         "cannot multiply by: give --compute bf16")
    spec = kp.contract(saved)
    if spec.w2 is not None:
        return kp.sibling(saved, compute)
    if compute not in ("fp32", "bf16"):
        raise ValueError(f"unknown compute dtype {compute!r}; known: bf16, fp32")
    if spec.tables is not None or spec.master != torch.float32:
        raise ValueError(f"{saved!r} is not a plain contract with fp32 masters: a stage has no contract to run it under")
    if compute == "fp32":
        return "fp32"
    return saved if spec.compute == torch.bfloat16 else "bf16"


def refuse_existing(path: str | Path | None) -> None:
    """Before the work whose result would go there: an artifact is never written over, and a run of hours must not
    learn at its last step that its --save path was taken."""
    if path is not None and Path(path).exists():
        raise FileExistsError(f"{path} exists: nothing is written over; give a path that is not there yet")


def assemble(gathered: str | Path, out: str | Path, *, unrecorded: bool = False) -> dict:
    """The kilearn checkpoint of a sharded run, from the state its rank 0 gathered and wrote (`train --mesh --save`, or a
    checkpoint of the run in progress): a save with the teacher's digest as parent, so the result loads with
    --student like any saved start."""
    refuse_existing(out)
    model, meta = read_gathered(gathered, unrecorded=unrecorded)
    # Trained signs are saved as signs, as a one-process run saves them: the forward is the same to the bit.
    latents = set(w2.sign_latent_names(model))
    flipped = w2.fix_signs(model) if latents else None
    # A trained rotation is saved as stored angles, as a one-process run saves it: a fixed-rotation student.
    angles = set(w2.angle_names(model))
    stored = w2.fix_rotation(model) if angles else None
    manifest = ck.save(model, out, precision=meta["precision"], parent=meta["parent"], step=meta["step"],
                       trainable=[name for name in meta["trainable"] if name not in latents | angles],
                       frozen_codes=meta.get("frozen_codes"))
    return {"artifact": str(out), "digest": manifest["digest"], "precision": meta["precision"], "step": meta["step"],
            "signs_flipped": flipped, "rotations_stored": stored}


def confidence(teacher_dir: str | Path, rows_path: str | Path, targets_path: str | Path, *, batch_rows: int = 64) -> dict:
    """BitDistiller's γ on a run's rows, from the stored targets alone: the teacher's probability of the token that
    comes next in the text, averaged over every position (`ks.teacher_confidence`). A label outside the teacher's K
    IDs counts 0, so γ is a lower bound; `listed` says how many positions had their label among the K."""
    rows = read_rows(rows_path)
    digest = ck.verify(teacher_dir, mode="header")["digest"]
    total, count, listed = 0.0, 0, 0
    with kt.Stored(targets_path, rows=rows, teacher_digest=digest) as targets:
        for start in range(0, len(rows), batch_rows):
            index = torch.arange(start, min(start + batch_rows, len(rows)))
            batch = kt.rows_batch(rows[index], teacher_slice(targets, index, "cpu"))
            s, n = ks.teacher_confidence(batch.teacher, batch.labels, batch.loss_mask)
            total, count = total + s, count + n
            listed += int((batch.teacher.ids == batch.labels.unsqueeze(-1)).any(-1)[batch.loss_mask].sum())
        k, temperature = targets.k, targets.temperature
    return {"gamma": total / count, "positions": count, "listed": listed / count, "k": k, "temperature": temperature,
            "rows": str(rows_path), "targets": str(targets_path), "teacher_digest": digest}


def teacher_slice(teacher: ks.Teacher | kt.Stored, index: torch.Tensor, device) -> ks.Teacher:
    """The targets of the rows of a batch, from targets held in memory or from a sidecar left on disk."""
    if isinstance(teacher, kt.Stored):
        return teacher.select(index, device)
    return ks.Teacher(teacher.ids[index].to(device), teacher.logprobs[index].to(device), teacher.tail[index].to(device),
                      teacher.temperature)


def take_targets(teacher_dir: str | Path, rows_path: str | Path, out: str | Path, *, k: int = 128,
                 temperature: float = 1.0, batch_rows: int = 8, device: str = "cpu") -> dict:
    """The teacher's targets for every row, under the teacher artifact's own precision contract."""
    model, manifest = ck.load_as_saved(teacher_dir)  # a teacher kept in bf16 too
    model.to(device)
    rows = read_rows(rows_path)
    parts = []
    for i in range(0, len(rows), batch_rows):
        batch = kt.rows_batch(rows[i:i + batch_rows].to(device))
        targets = kt.targets(model, batch, k=k, temperature=temperature, precision=manifest["precision"])
        ks.check_teacher(ks.Batch(batch.input_ids, batch.labels, batch.loss_mask, {}, targets), float(temperature))
        # Checked, then off the device in the stored types: held there as produced, 24,000 rows of 1,024
        # positions and 128 IDs were 37 GB on the card by the last batch.
        parts.append(kt.compact(targets))
    ids, logprobs, tail = (torch.cat(column) for column in zip(*parts))
    return kt.write(out, ids, logprobs, tail, temperature=temperature, rows=rows, teacher_digest=manifest["digest"],
                    vocab_size=model.config.vocab_size)


@torch.no_grad()
def evaluate(model: nn.Module, precision: str, rows: torch.Tensor, teacher: ks.Teacher | kt.Stored, *,
             batch_rows: int, device: str, mesh=None) -> dict:
    """Held-out teacher KL at the targets' temperature and CE at temperature 1, each a mean over every position, in
    evaluation mode. The KL is the bucketed forward KL the run trains on, without its T² or its mixing weight.
    On a mesh each rank scores its share of the rows and the sums are taken over the ranks."""
    kl_signal, kl, ce, count = ks.ForwardKL(teacher.temperature), 0.0, 0.0, 0
    with km.in_mode(model, training=False):
        mine = torch.arange(len(rows)) if mesh is None else kmesh.share(torch.arange(len(rows)), mesh)
        for i in range(0, len(mine), batch_rows):
            index = mine[i:i + batch_rows]
            batch = kt.rows_batch(rows[index].to(device), teacher_slice(teacher, index, device))
            logprobs, sparse = loop.scores(model, batch, teacher_at=[teacher.temperature], precision=precision)
            kl += float(kl_signal.loss(sparse[teacher.temperature], batch).cpu().double().sum())
            ce += float(-logprobs.cpu().double().sum())
            count += logprobs.numel()
    if mesh is not None:
        kl, ce, count = (float(v) for v in kmesh.total([kl, ce, count], mesh))
    return {"held_out_kl": kl / count, "held_out_ce": ce / count}


def mesh_memory(device: str, mesh=None) -> dict:
    """`memory`, and on a mesh also the largest of every rank's: `peak_memory_bytes_largest_rank` and
    `held_memory_bytes_largest_rank`. A rank's passes differ in length, and the one with a step's longest rows is
    the one a card's memory is decided by, which is seldom rank 0. A collective on a mesh: every rank calls it at
    the same line."""
    mine = memory(device)
    if mesh is None or mine["peak_memory_bytes"] is None:
        return mine
    largest = kmesh.total([mine["peak_memory_bytes"], mine["held_memory_bytes"]], mesh, op=kmesh.dist.ReduceOp.MAX)
    return {**mine, "peak_memory_bytes_largest_rank": int(largest[0]), "held_memory_bytes_largest_rank": int(largest[1])}


def memory(device: str) -> dict:
    """Memory on the device, in bytes. `peak_memory_bytes`: the most the process has held — CUDA's high-water mark
    of allocated tensors; MPS keeps none, so its current driver allocation. `held_memory_bytes`: what is held
    now, between steps — the model and the optimizer's moments, without gradients or activations. Their difference
    is what a step adds. Nothing on the CPU."""
    kind = torch.device(device).type
    if kind == "cuda":
        return {"peak_memory_bytes": int(torch.cuda.max_memory_allocated(device)),
                "held_memory_bytes": int(torch.cuda.memory_allocated(device))}
    if kind == "mps":
        return {"peak_memory_bytes": int(torch.mps.driver_allocated_memory()),
                "held_memory_bytes": int(torch.mps.current_allocated_memory())}
    return {"peak_memory_bytes": None, "held_memory_bytes": None}


_LANES = torch.tensor([0, 2, 4, 6], dtype=torch.uint8)


@torch.no_grad()
def packed_codes(model: nn.Module) -> dict[str, torch.Tensor]:
    """The code of every weight of every two-bit linear as its forward decides it now, four to a byte, on the
    CPU: a quarter of a byte a weight to remember between two log lines. The vocabulary tables are left out on
    purpose: their codes are four bits, and a table of a large vocabulary would double what is held between two
    lines; a run whose tables train reads their progress in its held-out numbers alone."""
    return {name: _packed(module.codes()) for name, module in w2.linears(model).items()}


def _packed(codes: torch.Tensor) -> torch.Tensor:
    return (codes.unflatten(1, (-1, 4)) << _LANES.to(codes.device)).sum(-1, dtype=torch.uint8).cpu()


@contextlib.contextmanager
def codes_seen(model: nn.Module):
    """`packed_codes` of a sharded model, taken where they can be: between steps a rank holds a part of every
    master and of every trained angle, and inside a forward it holds them whole. Each two-bit linear's codes are
    taken as its first forward inside the block begins, into the dictionary this yields: whole once every linear
    has run. Computed outside any autocast, as `packed_codes` computes them."""
    found, hooks = {}, []

    def take(name):
        def before_forward(module, inputs):
            if name not in found:
                with torch.no_grad(), torch.autocast(module.weight.device.type, enabled=False):
                    found[name] = _packed(module.codes())
        return before_forward

    for name, module in w2.linears(model).items():
        hooks.append(module.register_forward_pre_hook(take(name)))
    try:
        yield found
    finally:
        for hook in hooks:
            hook.remove()


def _differing(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    differ = a ^ b
    return (differ | (differ >> 1)) & 0x55  # one bit per code that differs


def _codes_set(lanes: torch.Tensor) -> int:
    return int(sum(((lanes >> shift) & 1).sum(dtype=torch.int64) for shift in (0, 2, 4, 6)))


@torch.no_grad()
def codes_changed(model: nn.Module, before: dict[str, torch.Tensor],
                  now: dict[str, torch.Tensor] | None = None) -> tuple[float, dict[str, torch.Tensor]]:
    """The share of two-bit codes, over every two-bit linear, that differ from `before`; and the codes now (`now`,
    where they were taken already: `codes_seen`). What a weight learning rate is steered by: latents that move
    without a code changing have changed nothing."""
    now = packed_codes(model) if now is None else now
    changed = total = 0
    for name, module in w2.linears(model).items():
        device = module.weight.device
        changed += _codes_set(_differing(now[name].to(device), before[name].to(device)))
        total += now[name].numel() * 4
    return (changed / total if total else None), now  # None: no two-bit codes (a model on frozen-code grids alone)


@torch.no_grad()
def codes_back(model: nn.Module, now: dict[str, torch.Tensor], last: dict[str, torch.Tensor],
               earlier: dict[str, torch.Tensor]) -> float:
    """The share of codes that differ from `last` and are what they were at `earlier`, the reading before it: a
    weight that crossed a threshold and came back. A plateau in which codes still change but mostly change back is
    a run moving nothing."""
    back = total = 0
    for name, module in w2.linears(model).items():
        device = module.weight.device
        here, was, first = now[name].to(device), last[name].to(device), earlier[name].to(device)
        back += _codes_set(_differing(here, was) & ~_differing(here, first) & 0x55)
        total += now[name].numel() * 4
    return back / total if total else None


class CodeLog:
    """What a run remembers of its codes between two log lines: the codes at the last line and at the one before.
    `read` gives the share changed since the last line and the share changed back to the line before's (None
    until there are lines to compare with). On a mesh rank 0 keeps them and reads them inside the reading's own
    forwards (`forward`, around them); the other ranks keep nothing and read None."""

    def __init__(self, model: nn.Module, mesh=None, last: dict[str, torch.Tensor] | None = None):
        self.model, self.mesh, self.last, self.earlier, self._seen = model, mesh, last, None, None
        self.keeps = mesh is None or kmesh.rank(mesh) == 0

    @contextlib.contextmanager
    def forward(self):
        if self.mesh is None or not self.keeps:
            yield
            return
        with codes_seen(self.model) as found:
            yield
        self._seen = found

    def read(self) -> tuple[float | None, float | None]:
        now = None
        if self.mesh is not None:
            now, self._seen = self._seen, None
            if not self.keeps or now is None or len(now) != len(w2.linears(self.model)):
                return None, None  # no forward of the whole model ran inside `forward`
        if self.last is None:
            self.last = packed_codes(self.model) if now is None else now
            return None, None
        changed, now = codes_changed(self.model, self.last) if now is None else codes_changed(self.model, self.last, now)
        back = None if self.earlier is None else codes_back(self.model, now, self.last, self.earlier)
        self.earlier, self.last = self.last, now
        return changed, back


def _offsets(model: nn.Module, mesh=None):
    """Of every two-bit linear on a grid with offsets: (name, the offsets as its forward rounds them now, the active
    groups, whether this is a rank's part). On a mesh a rank has its own rows of a sharded latent, and the scales
    that say which groups are active are a buffer, whole on every rank: its same rows are taken."""
    for name, module in w2.linears(model).items():
        if module.offset_spec is None:
            continue
        latent = module.w2_offset.detach()
        part = mesh is not None and kmesh.sharded(latent)
        rows = kmesh.rows(latent, mesh) if part else slice(0, latent.shape[0])
        value = w2._offset_value(kmesh.local(latent) if part else latent, module.offset_spec)
        yield name, value, module.w2_init_scale[rows] > 0, part, module.offset_spec


@torch.no_grad()
def offset_steps(model: nn.Module, mesh=None) -> dict[str, torch.Tensor]:
    """The step count k of every group's offset as its forward rounds it now, int16 on the CPU, by linear; empty
    on a grid without offsets. On a mesh: of the rows this rank holds."""
    return {name: (value * 2 ** spec[0]).round().to(torch.int16).cpu() for name, value, _, _, spec in _offsets(model, mesh)}


@torch.no_grad()
def offsets_changed(model: nn.Module, before: dict[str, torch.Tensor], mesh=None) -> tuple[float, dict[str, torch.Tensor]]:
    """The share of active groups whose offset is another step than in `before`; and the steps now. What an offset
    rate is steered by, as a weight rate is by `codes_changed`: a latent that moves without its step changing has
    changed nothing. On a mesh each rank counts its own rows against its own `before` and the counts are added; a
    latent that is whole on every rank is counted once."""
    now, changed, total = offset_steps(model, mesh), 0, 0
    for name, _, active, part, _ in _offsets(model, mesh):
        if part or mesh is None or kmesh.rank(mesh) == 0:
            active = active.cpu()
            changed += int(((now[name] != before[name]) & active).sum())
            total += int(active.sum())
    if mesh is not None:
        every = kmesh.gather((changed, total), mesh)
        changed, total = sum(e[0] for e in every), sum(e[1] for e in every)
    return (changed / total if total else 0.0), now


@torch.no_grad()
def offsets_in_use(model: nn.Module, mesh=None) -> tuple[float, float]:
    """Of the active groups on a grid with offsets: the share whose offset is not zero, and the share whose grid
    holds a zero level (`w2.offsets_in_use`). On a mesh each rank counts its own rows and the counts are added."""
    if mesh is None:
        return w2.offsets_in_use(model)
    moved = zero = total = 0
    for _, value, active, part, _ in _offsets(model, mesh):
        if part or kmesh.rank(mesh) == 0:
            moved += int(((value != 0) & active).sum())
            zero += int(((value.abs() % 2 == 1) & active).sum())
            total += int(active.sum())
    every = kmesh.gather((moved, zero, total), mesh)
    moved, zero, total = (sum(e[i] for e in every) for i in range(3))
    return (moved / total, zero / total) if total else (0.0, 0.0)


def _own_rows(tensor: torch.Tensor, mesh):
    """(what this process counts of a parameter, the rows that is): all of it in one process. On a mesh a rank's own
    rows of a sharded tensor; one that is whole on every rank at this moment is counted once, by rank 0, and is
    (None, None) on the others."""
    if mesh is not None and kmesh.sharded(tensor):
        return kmesh.local(tensor), kmesh.rows(tensor, mesh)
    if mesh is not None and kmesh.rank(mesh) != 0:
        return None, None
    return tensor, slice(0, tensor.shape[0])


@torch.no_grad()
def offset_drift_parts(model: nn.Module, mesh=None) -> tuple[float, float, int]:
    """For the active groups of a grid with offsets: the sum of squares and the largest of |latent − its rounded
    step|, in scales, and how many groups. Every start puts a latent on its step, so until a step changes this is
    how far the latent has travelled; a step changes at half a step (0.125 scale at 4 bits). A latent beyond an end
    of its range — it can overshoot an end before the held gradient turns it — can be further than half a step from
    the end's step. Parts, so that ranks holding rows of a matrix can add them: on a mesh, of the rows this rank
    holds (`_own_rows`), against the same rows of the scales, a buffer that is whole on every rank."""
    squares, largest, count = 0.0, 0.0, 0
    for module in w2.linears(model).values():
        if module.offset_spec is None:
            continue
        latent, rows = _own_rows(module.w2_offset.detach(), mesh)
        if latent is None:
            continue
        active = module.w2_init_scale[rows] > 0
        drift = _float64((latent - w2._offset_value(latent, module.offset_spec))[active])
        squares += float(drift.square().sum())
        largest = max(largest, float(drift.abs().max()) if drift.numel() else 0.0)
        count += drift.numel()
    return squares, largest, count


@torch.no_grad()
def offset_adam_parts(model: nn.Module, optimizer: torch.optim.Optimizer, mesh=None) -> tuple[float, int, int]:
    """For the active groups of a grid with offsets whose latents the optimizer holds state for: the sum of squares
    of |m̂| / (√v̂ + eps), AdamW's step in units of its rate, the bias corrections applied; how many groups have
    √v̂ under eps, so that the step is cut by the eps; and how many groups. A ratio near 1 is a consistent push, one
    near 0.1 to 0.3 a gradient whose sign changes from step to step. Parts, as `offset_drift_parts`.
    On a mesh the optimizer was built over the sharded parameters and its moments are this rank's rows of them at
    every moment, while a module's own attribute is another, whole tensor between its forward and the end of its
    backward: the state is looked up by the parameter the optimizer holds (`stage_optimizer` records them by name), and
    every rank counts its rows of it."""
    squares, below, count = 0.0, 0, 0
    eps = {id(p): group["eps"] for group in optimizer.param_groups for p in group["params"]}
    betas = {id(p): group["betas"] for group in optimizer.param_groups for p in group["params"]}
    held = getattr(optimizer, "w2_offsets", {})
    for name, module in w2.linears(model).items():
        if module.offset_spec is None:
            continue
        param = held.get(f"{name}.w2_offset", module.w2_offset)
        state = optimizer.state.get(param)
        if not state or "exp_avg" not in state:
            continue
        if mesh is not None and not kmesh.sharded(param) and kmesh.rank(mesh) != 0:
            continue  # whole on every rank: counted once
        rows = kmesh.rows(param, mesh) if mesh is not None else slice(0, param.shape[0])
        step = float(state["step"])
        (beta1, beta2), epsilon = betas[id(param)], eps[id(param)]
        mean = kmesh.local(state["exp_avg"]) / (1 - beta1 ** step)
        root = (kmesh.local(state["exp_avg_sq"]) / (1 - beta2 ** step)).sqrt()
        active = module.w2_init_scale[rows] > 0
        ratio = _float64((mean.abs() / (root + epsilon))[active])
        squares += float(ratio.square().sum())
        below += int((root[active] < epsilon).sum())
        count += ratio.numel()
    return squares, below, count


def schedule(step: int, steps: int, warmup: int, floor: float = 0.0) -> float:
    """Linear warm-up, then a cosine from the peak down to `floor` of it at the end of the budget: 0 is a cosine to
    zero, 1 a constant rate after the warm-up. A cosine to zero spends its last steps at rates that move nothing
    (the 27B's 10M-token runs were flat over their last fifth)."""
    if step < warmup:
        return (step + 1) / warmup
    return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))


def protected_names(model: nn.Module) -> tuple[str, ...]:
    """The parameters that are on no grid and are not a vocabulary table: norms, the linear-attention block's
    small projections, its convolution and its decay. They stay in fp32 under every contract."""
    grid = set(w2.scale_names(model) + w2.latent_names(model) + w2.table_scale_names(model) + w2.table_latent_names(model)
               + w2.sign_latent_names(model) + w2.angle_names(model) + w2.offset_names(model)
               + tuple(n for names in vq.trained_names(model).values() for n in names))
    entry = onboard.TABLES.get(km.architecture(model), {})
    plain = {id(model.get_submodule(name).weight) for name in entry.values()}
    return tuple(sorted(n for n, p in model.named_parameters() if n not in grid and id(p) not in plain))


def stage_optimizer(model: nn.Module, frozen: bool, lr_scale: float, lr_latent: float, fused: bool = False, *,
           lr_table: float | None = None, lr_protected: float | None = None, lr_signs: float | None = None,
           lr_rotation: float | None = None, rotation: str = "basis", lr_offset: float | None = None,
           lr_vq: Mapping[str, float] | None = None):
    """A stage's parameter choice and its optimizer: scales alone while the codes are held, latents with them
    after — the two-bit linears' and, where the tables are on a grid, the tables' (at `lr_table`, or the latent
    rate). With `lr_protected` the protected tensors train in both stages, at that rate. With `lr_signs` the
    rotation's signs train in the latent stage, at that rate: their latents are made here, when that stage begins.
    With `lr_rotation` the rotation's butterfly angles do, in the reading `rotation` names (`w2.train_rotation`);
    the run turns their gradient on and off by its token window. With `lr_offset` the groups' offsets of a
    `w2m` grid train at that rate in both stages, with the scales; without, they stay where the start put them.
    No weight decay: a scale has no reason to shrink, and a latent pulled toward zero changes its code.
    On a card torch's default AdamW works on all tensors at once and takes the square root of every second moment
    into new tensors: one more copy of the trained weights at each step, which on a 9B was the run's peak (145 GB
    where the weights, gradients and moments are 119). So the optimizer goes tensor by tensor (`foreach=False`),
    the implementation every CPU run uses, the same arithmetic with one tensor's temporaries at a time. `fused` is
    torch's single-kernel AdamW instead.
    With `lr_vq` the parts of the frozen-code grids (`kilearn.w2.vq`) train, each kind it names (`vq.KINDS`) at
    its own rate, in both stages: their codes are held from the start, so there is no latent stage for them. A
    kind it leaves out stays where the start put it; a group's `kind` is `vq_<kind>`."""
    if lr_vq is not None and sorted(set(lr_vq) - set(vq.KINDS)):
        raise ValueError(f"unknown frozen-code kinds {sorted(set(lr_vq) - set(vq.KINDS))}; known: {list(vq.KINDS)}")
    if lr_signs is not None and not frozen and not w2.sign_latent_names(model):  # a resumed run's are loaded
        w2.train_signs(model)
    if lr_rotation is not None and not frozen and not w2.angle_names(model):
        w2.train_rotation(model, rotation)
    chosen = [("scales", w2.scale_names(model) + w2.table_scale_names(model), lr_scale),
              ("latents", () if frozen else w2.latent_names(model), lr_latent),
              ("tables", () if frozen else w2.table_latent_names(model), lr_latent if lr_table is None else lr_table),
              ("protected", () if lr_protected is None else protected_names(model), lr_protected),
              ("signs", () if frozen or lr_signs is None else w2.sign_latent_names(model), lr_signs),
              ("rotation", () if frozen or lr_rotation is None else w2.angle_names(model), lr_rotation),
              ("offset", () if lr_offset is None else w2.offset_names(model), lr_offset)]
    held = vq.trained_names(model) if lr_vq else {}
    chosen += [(f"vq_{kind}", held[kind], lr) for kind, lr in (lr_vq or {}).items()]
    params = kp.Subset(tuple(name for _, names, _ in chosen for name in names))
    params.apply(model)
    # Each group says what it holds (`kind`, saved with the optimizer's state): the offsets' rate has a schedule of
    # its own on top of the run's (`offset_ramp`).
    groups = [{"params": [model.get_parameter(n) for n in names], "lr": lr, "base": lr, "kind": kind}
              for kind, names, lr in chosen if names]
    if not groups:
        raise _nothing_to_train(model)
    optimizer = torch.optim.AdamW(groups, weight_decay=0.0, **({"fused": True} if fused else {"foreach": False}))
    # The offset latents as the optimizer holds them, by name, for `offset_adam_parts`: on a mesh the module's own
    # attribute is not always the parameter the optimizer's state is keyed by.
    optimizer.w2_offsets = {} if lr_offset is None else {n: model.get_parameter(n) for n in w2.offset_names(model)}
    return params, optimizer


def load_stage_optimizer(optimizer: torch.optim.Optimizer, state: dict, mesh) -> None:
    """This rank's part of a checkpoint's optimizer (`mesh.optimizer_shards`) into a resumed stage's
    (`stage_optimizer`), each group into the group of its `kind`. The mesh reads the state back by position, and the
    frozen-code groups stand in the order `lr_vq` names them, which is the order the --lr-vq flags were typed in. Given
    the other way round, two groups took each other's rates and moments, and where the shapes agree (an affine grid's
    scales and minimums) nothing refused it. So this optimizer's groups are put in the checkpoint's order first. A
    checkpoint of other kinds than the run trains is refused."""
    saved = [group.get("kind") for group in state["param_groups"]]
    mine = {group["kind"]: group for group in optimizer.param_groups}
    if len(saved) != len(mine) or set(saved) != set(mine):
        raise ValueError(f"the checkpoint's optimizer holds the groups {saved}, and this run trains {list(mine)}")
    optimizer.param_groups[:] = [mine[kind] for kind in saved]
    kmesh.load_optimizer_shards(optimizer, state, mesh)


class WeightAverage:
    """The uniform running mean of every tensor the optimizer trains, from the step a run's `--average-from` names
    to its last (averaged weights): codes that hop between two levels late in training settle
    where they spend most of their time once the mean is rounded again. Kept beside the run in fp32, one copy of
    this rank's part of each trained tensor (on a mesh its rows, as the optimizer's moments are), and updated after
    each optimizer step from that step's weights: mean += (weights - mean) / n. It changes nothing in the run: the
    weights, the optimizer and every logged number are the run's own, with or without it. At the end the mean is
    put into the model's own tensors (`put`) or a copy's, to be read and saved; everything that is not trained
    (buffers, held tensors) stays as the run left it.

    `host`: the mean is kept in the host's memory instead of the device's (pinned when the device is a CUDA card, so
    each step's weights are copied at the link's speed), and the card holds none of it: on the 27B the fp32 mean is
    about 13 GB a rank, which a card at a run's peak does not have. Each step copies this rank's trained parts into an
    fp32 host buffer kept for the purpose and updates the mean there. The update is the same three operations on
    either side, each one rounded once by IEEE fp32 arithmetic (a difference, a division by the count, a sum: no
    fused multiply-add, no reciprocal), so the mean on the host is the mean on the device to the bit. The count divides
    as a tensor on the step's device, not as a Python number: CUDA divides by a host scalar by multiplying with its
    fp32 reciprocal, which rounds otherwise than the host's division; dividing by a device tensor keeps it correctly
    rounded."""

    def __init__(self, optimizer: torch.optim.Optimizer, *, host: bool = False):
        self.tensors = [p for group in optimizer.param_groups for p in group["params"]]
        self.means: list[torch.Tensor] | None = None
        self.staged: list[torch.Tensor] | None = None  # host only: each step's parts, in fp32, before the update
        self.count = 0
        self.host = host

    def _home(self, part: torch.Tensor) -> torch.Tensor:
        """An empty fp32 tensor of `part`'s shape where the mean lives: beside `part`, or in (pinned) host memory."""
        if not self.host:
            return torch.empty(part.shape, dtype=torch.float32, device=part.device)
        return torch.empty(part.shape, dtype=torch.float32, device="cpu", pin_memory=part.device.type == "cuda")

    @torch.no_grad()
    def add(self) -> None:
        self.count += 1
        parts = [kmesh.local(p).detach() for p in self.tensors]
        if self.means is None:
            self.means = [self._home(part).copy_(part) for part in parts]
            self.staged = [self._home(part) for part in parts] if self.host else None
            return
        counts: dict[torch.device, torch.Tensor] = {}  # the count, once per device the steps are on
        for i, (mean, part) in enumerate(zip(self.means, parts)):
            if part.shape != mean.shape:  # a part, not a whole copy left by a forward: the mean is of this rank's rows
                raise RuntimeError(f"a trained tensor is {tuple(part.shape)} here and was {tuple(mean.shape)}")
            # mean += (weights − mean) / n, as three singly rounded operations, so either home gives the same bits
            step = self.staged[i].copy_(part) if self.host else part.to(torch.float32, copy=True)
            if step.device not in counts:  # a tensor beside the step: a true division there, never a reciprocal
                counts[step.device] = torch.tensor(float(self.count), dtype=torch.float32, device=step.device)
            step.sub_(mean).div_(counts[step.device])
            mean.add_(step)

    @torch.no_grad()
    def put(self, tensors: list[torch.Tensor]) -> None:
        """The mean into `tensors`, the trained tensors in the optimizer's order (the model's own, or a copy's),
        each in its own dtype."""
        if self.means is None:
            raise ValueError("no step was averaged")
        for mean, p in zip(self.means, tensors, strict=True):
            kmesh.local(p).copy_(mean.to(kmesh.local(p).dtype))


def sign_count(model: nn.Module) -> int:
    """How many signs `--lr-signs` trains: one per padded input coordinate of each rotated two-bit linear, or of
    each input width where the basis shares its signs."""
    rotated = [m for m in w2.linears(model).values() if m.block is not None]
    if any(m.scheme.shared_signs for m in rotated):
        return sum({m.width for m in rotated})
    return sum(m.width for m in rotated)


def signs_flipped(model: nn.Module, mesh=None) -> int | None:
    """How many trained signs have flipped; None while the signs are fixed. On a mesh a rank holds a part of a
    sharded latent, so each rank counts its part and the counts are summed; a latent that is whole on every rank
    at this moment (the root's parameters stay gathered after a forward without a backward, such as the held-out
    reading before this count) is counted once."""
    names = w2.sign_latent_names(model)
    if not names:
        return None
    if mesh is None:
        return w2.signs_flipped(model)[0]
    latents = [model.get_parameter(name) for name in names]
    parts = sum(int((kmesh.local(t) < 0).sum()) for t in latents if kmesh.sharded(t))
    whole = sum(int((t < 0).sum()) for t in latents if not kmesh.sharded(t))
    return int(kmesh.total([parts], mesh)[0]) + whole


def offset_numbers(model: nn.Module, optimizer: torch.optim.Optimizer, bits: int, mesh=None) -> dict:
    """The eval line's offset_drift_rms, offset_drift_largest, offset_adam_ratio and offset_below_eps; None for a
    grid without offsets, and the last two None before the optimizer holds state for the offsets. On a mesh each
    rank's parts are gathered: sums and counts added, the largest drift the largest of any rank's."""
    names = ("offset_drift_rms", "offset_drift_largest", "offset_adam_ratio", "offset_below_eps")
    if not bits:
        return dict.fromkeys(names)
    squares, largest, count = offset_drift_parts(model, mesh)
    adam_squares, below, held = offset_adam_parts(model, optimizer, mesh)
    if mesh is not None:
        every = kmesh.gather((squares, largest, count, adam_squares, below, held), mesh)
        squares, count, adam_squares, below, held = (sum(e[i] for e in every) for i in (0, 2, 3, 4, 5))
        largest = max(e[1] for e in every)
    return {"offset_drift_rms": math.sqrt(squares / count) if count else 0.0, "offset_drift_largest": largest,
            "offset_adam_ratio": math.sqrt(adam_squares / held) if held else None,
            "offset_below_eps": below / held if held else None}


OFFSET_LINE = ("offsets_moved", "offsets_with_zero", "offsets_changed", "offset_rate", "offset_drift_rms",
               "offset_drift_largest", "offset_adam_ratio", "offset_below_eps")


def offset_line(model: nn.Module, optimizer: torch.optim.Optimizer, last: dict | None, rate: float | None,
                mesh=None) -> tuple[dict, dict | None]:
    """The offsets' fields of a reading line, as this pilot's own line carries them, for any stage that trains a
    student on a grid with offsets: the share of active groups off zero and the share whose grid holds a zero
    (`offsets_in_use`), the share whose offset is another step than at the line before (`last`, the steps this
    returned then: None at a run's first line and at the first after a resume), the rate of the step that starts
    here (`rate`, the caller's), and how far the latents are from their steps and whether AdamW pushes them
    consistently (`offset_numbers`). Returned with the steps to hand in at the next line. Every field None, and
    no steps, for a student whose grid has no offsets. On a mesh every rank calls it at the same line."""
    if not w2.offset_names(model):
        return dict.fromkeys(OFFSET_LINE), None
    changed, steps = (None, offset_steps(model, mesh)) if last is None else offsets_changed(model, last, mesh)
    moved, with_zero = offsets_in_use(model, mesh)
    return {"offsets_moved": moved, "offsets_with_zero": with_zero, "offsets_changed": changed, "offset_rate": rate,
            **offset_numbers(model, optimizer, 1, mesh)}, steps


def _correlation(a: torch.Tensor, b: torch.Tensor) -> tuple[float | None, float | None]:
    """Pearson's correlation of two equal-length float64 vectors, and the one implied by the share of their pairs
    on the same side of their means — sin(π·(share − ½)), which is the correlation for jointly normal pairs and
    counts every pair alike, whatever its size. Both readings remove each vector's mean: a part that every pair
    shares (all gradients positive, say) shows in neither. None where there are fewer than two pairs or no spread."""
    if a.numel() < 2:
        return None, None
    a, b = a - a.mean(), b - b.mean()
    spread = float((a.square().sum() * b.square().sum()).sqrt())
    pearson = float((a * b).sum()) / spread if spread > 0 else None
    same = float(((a > 0) == (b > 0)).double().mean())
    return pearson, math.sin(math.pi * (same - 0.5))


def _moments(a: torch.Tensor, b: torch.Tensor) -> list[float]:
    """What Pearson's correlation needs of two vectors, as sums that ranks holding parts of them can add: the count,
    Σa, Σb, Σa², Σb² and Σab."""
    return [float(a.numel()), float(a.sum()), float(b.sum()), float(a.square().sum()), float(b.square().sum()),
            float((a * b).sum())]


def _same_side(a: torch.Tensor, b: torch.Tensor, mean_a: float, mean_b: float) -> float:
    """How many pairs lie on the same side of the two means: `_correlation`'s sign reading is taken about the means
    of the whole vectors, which a rank knows only once every rank's sums are added."""
    return float(((a > mean_a) == (b > mean_b)).sum())


def _correlation_of_moments(n: float, sa: float, sb: float, saa: float, sbb: float, sab: float,
                            same: float) -> tuple[float | None, float | None]:
    """`_correlation` from `_moments` and `_same_side` summed over the ranks: the same two numbers."""
    if n < 2:
        return None, None
    spread = math.sqrt(max(0.0, saa - sa * sa / n) * max(0.0, sbb - sb * sb / n))
    pearson = (sab - sa * sb / n) / spread if spread > 0 else None
    return pearson, math.sin(math.pi * (same / n - 0.5))


def probe_offsets(model: nn.Module, precision: str, rows: torch.Tensor, targets: kt.Stored, *, k: int, batch_rows: int,
                  seed: int, lam: float, temperature: float, device: str, mesh=None) -> dict:
    """How strongly the loss pulls each group's minimum, measured without training: the minimum's gradient summed
    over two disjoint sets of `k` batches of `batch_rows` rows each, A and B, drawn in the run's order for `seed`.

    Each group's gradient over a set is its pull plus the set's noise, the noise of one batch over √k. Over groups,
    corr(A, B) = pull² / (pull² + noise²/k), so pull/noise for one batch is √(corr / ((1 − corr)·k)); over a run of
    N batches it is √N times that, and a part of a run where it is about 1 shows a correlation near ½ in the halves
    test. Reported overall and by kind of projection (the last part of a linear's name): Pearson's correlation of the
    gradients, which large groups dominate, and the one implied by the share of groups whose two gradients lie on
    the same side of their means, which counts each group alike as AdamW's normalised step does. Each reading is of
    the part that differs between groups: a pull that every group of a kind shares is removed with the mean
    (`_correlation`). Only active groups count. No optimizer; the model's tensors are not changed. Off a mesh it is
    moved to `device`; its training mode, its trainable flags and its gradients are as they were, whatever happens.

    On a mesh (the model sharded by the caller, the same call on every rank): a batch is `batch_rows` rows on each
    rank, so `batch_rows` times the ranks in all, as a step of a sharded run is; each rank passes its share of
    every batch and the shards' gradients are the ranks' average, the gradient of the whole batch (the rows are of
    one length, so every rank normalises by the same weight). A rank then holds its own rows of each set's gradient:
    it sums what the correlations need over them (`_moments`), by kind, and the sums are added over the ranks."""
    names = w2.offset_names(model)
    if not names:
        raise ValueError(f"{precision!r} has no group offsets to probe")
    ranks = kmesh.world(mesh) if mesh is not None else 1
    batch_rows *= ranks  # a batch on a mesh: every rank's rows
    if k < 1 or 2 * k * batch_rows > len(rows):
        raise ValueError(f"two disjoint sets of {k} batches of {batch_rows} rows need {2 * k * batch_rows} rows; "
                         f"there are {len(rows)}")
    if mesh is None:
        model.to(device)
    modes = [(module, module.training) for module in model.modules()]
    trained = {n: p.requires_grad for n, p in model.named_parameters()}  # put back at the end
    grads = {n: p.grad for n, p in model.named_parameters()}
    sites = {n: m for n, m in w2.linears(model).items() if m.offset_spec is not None}
    sums = {}
    try:
        model.train()
        params = kp.Subset(tuple(names))
        params.apply(model)
        signals = list(ks.distillation(lam, temperature))
        order = kd.permutation(len(rows), seed, 0)
        for part in (0, 1):
            batches = []
            for b in range(k):
                index = order[(part * k + b) * batch_rows:(part * k + b + 1) * batch_rows]
                if mesh is not None:
                    index = kmesh.share(index, mesh)
                batches.append(kt.rows_batch(rows[index].to(device), teacher_slice(targets, index, device)))
            model.zero_grad(set_to_none=True)
            loop.step_loss(model, batches, signals, params, precision)  # the mean gradient over the set
            if mesh is None:
                sums[part] = {n: m.w2_offset.grad.detach().cpu().double().clone() for n, m in sites.items()}
            else:  # this rank's rows of each gradient, and which rows they are (None where another rank counts it)
                sums[part] = {n: _own_rows(m.w2_offset.grad.detach(), mesh) for n, m in sites.items()}
                sums[part] = {n: (None if g is None else g.cpu().double().clone(), at) for n, (g, at) in sums[part].items()}
    finally:
        for n, p in model.named_parameters():
            p.grad = grads[n]
            p.requires_grad_(trained[n])
        for module, training in modes:
            module.training = training
    ratio = lambda c: None if c is None or not 0 <= c < 1 else math.sqrt(c / ((1 - c) * k))
    report = lambda groups, pearson, signed: {"groups": int(groups), "correlation": pearson, "sign_correlation": signed,
                                              "pull_over_batch_noise": ratio(pearson),
                                              "sign_pull_over_batch_noise": ratio(signed)}
    head = {"precision": precision, "k": k, "batch_rows": batch_rows, "seed": seed,
            "tokens_per_batch": batch_rows * (rows.shape[1] - 1)}
    if mesh is not None:
        own, mine = {}, {}  # this rank's active groups of each set's gradient, by kind; and their sums
        for name, module in sorted(sites.items()):
            (a, at), (b, _) = sums[0][name], sums[1][name]
            kind = name.rsplit(".", 1)[-1]
            mine.setdefault(kind, [0.0] * 6)
            if a is None:
                continue
            active = (module.w2_init_scale[at] > 0).cpu()
            own.setdefault(kind, []).append((a[active], b[active]))
            mine[kind] = [x + y for x, y in zip(mine[kind], _moments(a[active], b[active]))]
        every = kmesh.gather(mine, mesh)
        by_kind = {kind: [sum(e[kind][i] for e in every) for i in range(6)] for kind in sorted(mine)}
        whole = [sum(m[i] for m in by_kind.values()) for i in range(6)]
        # The sign reading is about the means of the whole vectors: of each kind for its own figure, of all groups
        # for the model's. Known now, so a second count over this rank's groups, added like the first.
        mean = lambda m: (m[1] / m[0], m[2] / m[0]) if m[0] else (0.0, 0.0)
        sides = {kind: [sum(_same_side(a, b, *mean(by_kind[kind])) for a, b in own.get(kind, [])),
                        sum(_same_side(a, b, *mean(whole)) for a, b in own.get(kind, []))] for kind in sorted(mine)}
        every = kmesh.gather(sides, mesh)
        same = {kind: sum(e[kind][0] for e in every) for kind in sides}
        same_whole = sum(e[kind][1] for e in every for kind in sides)
        return {**head, "ranks": ranks, **report(whole[0], *_correlation_of_moments(*whole, same_whole)),
                "by_kind": {kind: report(m[0], *_correlation_of_moments(*m, same[kind])) for kind, m in by_kind.items()}}
    kinds: dict[str, tuple[list, list]] = {}
    for name, module in sites.items():
        active = (module.w2_init_scale > 0).cpu()
        pair = kinds.setdefault(name.rsplit(".", 1)[-1], ([], []))
        pair[0].append(sums[0][name][active])
        pair[1].append(sums[1][name][active])

    numbers = lambda a, b: report(a.numel(), *_correlation(a, b))
    every = [torch.cat([torch.cat(pair[i]) for pair in kinds.values()]) for i in (0, 1)]
    return {**head, **numbers(*every),
            "by_kind": {kind: numbers(torch.cat(a), torch.cat(b)) for kind, (a, b) in sorted(kinds.items())}}


def angle_count(model: nn.Module) -> int:
    """How many angles `--lr-rotation` trains: an angle for every pair of every stage of a Hadamard block, one
    set for each rotated two-bit linear, or for each input width where the basis shares its signs."""
    rotated = {(m.width if m.scheme.shared_signs else name): m for name, m in w2.linears(model).items() if m.block is not None}
    return sum(math.prod(w2.angle_shape(m.block)) for m in rotated.values())


def offset_ramp(args, tokens: int) -> float:
    """The factor on the offsets' rate, on top of the run's schedule, for the step that starts after `tokens`
    training tokens: 0 before `--offset-from`, then rising linearly to 1 over `--offset-warmup` tokens. The offsets
    take their gradient all along, so AdamW collects their moments at rate 0 and the latents do not move: when the
    rate opens, the moments have a history behind them."""
    if tokens < args.offset_from:
        return 0.0
    if not args.offset_warmup:
        return 1.0
    return min(1.0, (tokens - args.offset_from) / args.offset_warmup)


def rotation_trains(args, tokens: int) -> bool:
    """Whether the step that starts after `tokens` training tokens is inside the rotation's window."""
    return args.rotation_from <= tokens and (args.rotation_until is None or tokens < args.rotation_until)


def rotation_moved(model: nn.Module, mesh=None) -> tuple[float | None, float | None]:
    """How far the trained rotations are from the Hadamard matrix, in radians: the largest angle in magnitude and
    the root mean square over every angle, the two-bit linears' and those of the frozen-code grids whose rotation the
    run trains; (None, None) while every rotation is fixed. On a mesh each rank reduces its part of every sharded
    set of angles (largest magnitude, sum of squares, count) and the parts are combined; a set that is whole on
    every rank at this moment is counted once, as for the signs."""
    held = [name for name in vq.trained_names(model)["rotation"] if model.get_parameter(name).requires_grad]
    names = [*w2.angle_names(model), *held]
    if not names:
        return None, None
    if mesh is None and not held:
        return w2.rotation_moved(model)
    angles = [model.get_parameter(name).detach() for name in names]
    if mesh is None:
        every = torch.cat([a.flatten().cpu().double() for a in angles])  # MPS holds no float64
        return float(every.abs().max()), float(every.square().mean().sqrt())
    parts = [kmesh.local(t).double() for t in angles if kmesh.sharded(t)]
    whole = [t.double() for t in angles if not kmesh.sharded(t)]
    mine = (sum(float(p.square().sum()) for p in parts), sum(p.numel() for p in parts),
            max([float(p.abs().max()) for p in parts if p.numel()], default=0.0))
    every = kmesh.gather(mine, mesh)
    squares = sum(e[0] for e in every) + sum(float(w.square().sum()) for w in whole)
    count = sum(e[1] for e in every) + sum(w.numel() for w in whole)
    largest = max([e[2] for e in every] + [float(w.abs().max()) for w in whole if w.numel()], default=0.0)
    return largest, math.sqrt(squares / max(1, count))

