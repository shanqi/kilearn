"""Supervised fine-tuning of a two-bit student on chat rows: the loss is on the assistant's tokens alone — their
next-token loss mixed with the KL to the 16-bit teacher on the same tokens — and held-out numbers are logged by part
(thinking on, thinking off) at fixed step intervals.

    python -m kilearn.cli.w2_pilot teacher --teacher <artifact> --rows chat.safetensors --out chat.teacher.safetensors
    python -m kilearn.cli.w2_sft train --student <two-bit artifact> --rows chat.safetensors --mask chat.mask.safetensors \\
        --targets chat.teacher.safetensors --held-out chat held.safetensors held.mask.safetensors held.teacher.safetensors \\
        --steps 200 --log sft.jsonl

Chat rows are two files. The rows file is the pilot's: one tensor `input_ids` [N, L], so the pilot's `teacher` command
takes its targets unchanged. A row is one conversation as serving would send it up to the answer, then the answer,
then padding. The mask file says which tokens are the assistant's (`trained` [N, L]: token j carries a loss as the
label of position j − 1), where each row ends (`length` [N]) and which part it belongs to (`part` [N], an index
into the header's `parts`); its header holds the hash of the rows it was made for, and it is read only with them.
Padding follows the row and the model is causal, so nothing before it sees it; a batch is cut to its longest row.

The student is a saved quantized artifact whose parent is its teacher's digest (a start a study's program saved, or a
run's --save): its weights on two-bit linears (a `w2` contract), on frozen-code grids (`kilearn.w2.vq`, the site map
the artifact carries; `--lr-vq KIND=RATE` names the parts that train), or both. Every save carries the site map on.

Several sets of chat rows. A run reads one set (`--rows`, `--mask`, `--targets`) in epochs of seeded order, or, with
`--set` and `--schedule`, several: the first set (named `main`) and each `--set NAME ROWS MASK TARGETS BATCH_ROWS
MICRO_BATCHES`, every set with its own width, stored targets and passes, and a schedule file (`write_schedule`) that
names, for every step, the set it reads and its rows. Rows of very different lengths then live in files of their own
width (a long row's targets are stored for its own positions only, not for the widest row's), and a step of long rows
takes fewer rows a pass. A step reads one set, so every rank of a mesh runs that set's passes. A set whose mask trains
every token but the first is the pilot's plain rows: plain-row replay inside the stage.

The chunked head (`--head-chunk N`): the output layer applied to the trained positions only, N rows at a time
(`loop.step_loss`), so a long row's step does not hold its [rows, width, vocabulary] log-softmax. The same loss and
gradients within rounding; allowed only where the student's support record certifies its output-layer split (G9).
Held-out readings still score the whole vocabulary, so held-out sets stay short.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

from kilearn import checkpoint as ck
from kilearn import data as kd
from kilearn import loop
from kilearn import manifest as mf
from kilearn import mesh as kmesh
from kilearn import model as km
from kilearn import params as kp
from kilearn import signals as ks
from kilearn import teacher as kt
from kilearn import w2
from kilearn.w2 import distill, vq

__all__ = ["ChatRows", "MAIN", "SCHEDULE_SCHEMA", "SCHEMA", "Schedule", "chat_batch", "check_chat", "epoch_order",
           "evaluate", "main", "read_chat", "read_schedule", "train", "write_mask", "write_schedule"]


SCHEMA = "kiln.chat_rows/1"
SCHEDULE_SCHEMA = "kilearn.chat_schedule/1"
MAIN = "main"  # the name a schedule gives the set of --rows, --mask and --targets
# What decides a run's numbers: the ranks of a sharded run must have been started with the same ones.
SETTINGS = ("steps", "eval_every", "batch_rows", "micro_batches", "compute", "fused", "lam", "temperature", "lr_latent",
            "lr_scale", "warmup", "lr_floor", "max_grad_norm", "seed", "lr_rotation", "rotation", "plain_rows")


@dataclass(frozen=True)
class ChatRows:
    rows: torch.Tensor  # [N, L] long, each row padded after its end
    trained: torch.Tensor  # [N, L] bool: the tokens that carry a loss as labels — the assistant's
    length: torch.Tensor  # [N] long: the tokens of each row before its padding
    part: torch.Tensor  # [N] long: which of `parts` each row belongs to
    parts: tuple[str, ...]


def check_chat(rows: torch.Tensor, trained: torch.Tensor, length: torch.Tensor, part: torch.Tensor,
               parts: tuple[str, ...]) -> None:
    """A mask is a mask of these rows: one flag a token, no loss on a row's first token (no position predicts
    it) or on its padding, at least one trained token in every row, and every row in a named part."""
    n, width = rows.shape
    if trained.shape != rows.shape or trained.dtype != torch.bool:
        raise ValueError(f"the trained mask is a bool [N, L] like the rows {list(rows.shape)}, got "
                         f"{trained.dtype} {list(trained.shape)}")
    if length.shape != (n,) or part.shape != (n,) or length.is_floating_point() or part.is_floating_point():
        raise ValueError("length and part are one integer a row")
    if bool(((length < 2) | (length > width)).any()):
        raise ValueError(f"every row holds between 2 and {width} tokens before its padding")
    if not parts or len(set(parts)) != len(parts) or bool(((part < 0) | (part >= len(parts))).any()):
        raise ValueError(f"every row belongs to one of the distinct named parts {list(parts)}")
    beyond = torch.arange(width)[None, :] >= length[:, None]
    if bool(trained[:, 0].any()) or bool((trained & beyond).any()):
        raise ValueError("a loss on a row's first token or on its padding: the first has no position that predicts "
                         "it, and padding is not the assistant's")
    if not bool(trained.any(1).all()):
        raise ValueError("every row needs at least one trained token: a row without one trains nothing and still "
                         "costs its forward")


def write_mask(path: str | Path, rows: torch.Tensor, trained: torch.Tensor, length: torch.Tensor,
               part: torch.Tensor, parts: tuple[str, ...]) -> dict:
    """Write the mask file of token `rows` [N, L] and return its header."""
    rows, parts = rows.long(), tuple(parts)
    check_chat(rows, trained, length.long(), part.long(), parts)
    header = {"schema": SCHEMA, "tokens_sha256": kt.tokens_sha256(rows), "rows": list(rows.shape), "parts": list(parts)}
    save_file({"trained": trained.to(torch.uint8).contiguous(), "length": length.to(torch.int32).contiguous(),
               "part": part.to(torch.int32).contiguous()}, str(path), metadata={"kiln_chat_rows": json.dumps(header, sort_keys=True)})
    return header


def read_chat(rows_path: str | Path, mask_path: str | Path) -> ChatRows:
    """Token rows and their mask file, which must be the mask of exactly these rows."""
    rows = distill.read_rows(rows_path)
    with safe_open(str(mask_path), framework="pt") as f:
        raw = (f.metadata() or {}).get("kiln_chat_rows")
        if raw is None:
            raise ValueError(f"{mask_path} is not a chat-rows mask: no kiln_chat_rows header")
        header = json.loads(raw)
        if header.get("schema") != SCHEMA:
            raise ValueError(f"unsupported chat-rows schema {header.get('schema')!r}; expected {SCHEMA}")
        if set(f.keys()) != {"trained", "length", "part"}:
            raise ValueError(f"{mask_path} must hold trained, length and part; it holds {sorted(f.keys())}")
        trained, length, part = f.get_tensor("trained"), f.get_tensor("length"), f.get_tensor("part")
    if header["tokens_sha256"] != kt.tokens_sha256(rows) or header["rows"] != list(rows.shape):
        raise ValueError(f"{mask_path} is the mask of other token rows than {rows_path}")
    if trained.dtype != torch.uint8 or bool((trained > 1).any()):
        raise ValueError("the stored trained mask is one byte a token, 0 or 1")
    chat = ChatRows(rows, trained.bool(), length.long(), part.long(), tuple(header["parts"]))
    check_chat(chat.rows, chat.trained, chat.length, chat.part, chat.parts)
    return chat


def epoch_order(length: torch.Tensor, step_rows: int, seed: int, epoch: int, window: int = 1) -> torch.Tensor:
    """The order of one epoch's rows: a fresh permutation seeded by (seed, epoch), and with `window` > 1 its steps
    made of rows of nearly one length. The permutation is cut into windows of `window` steps' rows; each window is
    sorted by length and cut into its steps, and the steps go back in a seeded order. The rows of an epoch, and the
    ones its last partial step leaves out, are the permutation's own either way.

    Why: a step's rows are sorted by length and shared out to the ranks in that order, so on a mesh the last rank
    holds the step's longest rows every step, and the step waits for it: with a fair mix of lengths in each step
    the time is that of rows all as long as the longest. With steps of one length every rank's passes are about as
    wide as each other's and the time follows the tokens. The price is that a single step is no longer a fair mix
    of lengths (and so of the kinds of row that differ in length); over a window the mix is the fair one."""
    order = kd.permutation(len(length), seed, epoch)
    if window <= 1:
        return order
    whole = len(length) - len(length) % step_rows
    steps = []
    for number, at in enumerate(range(0, whole, window * step_rows)):
        rows = order[at:min(at + window * step_rows, whole)]
        mine = list(rows[length[rows].argsort(stable=True)].split(step_rows))
        shuffle = torch.Generator().manual_seed((seed * 1_000_003 + epoch) * 1_000_003 + number + 1)
        steps += [mine[i] for i in torch.randperm(len(mine), generator=shuffle).tolist()]
    return torch.cat(steps + [order[whole:]])


@dataclass(frozen=True)
class Schedule:
    """Which set of chat rows each step reads, and its rows: step i reads rows `rows[i]` of set `names[sets[i]]`."""
    names: tuple[str, ...]
    sets: torch.Tensor  # [S] long: an index into names a step
    rows: tuple[torch.Tensor, ...]  # S tensors of row indices into that step's set
    sha256: str  # of the stored tensors: what a run and its checkpoints record


def _schedule_tensors(names, steps) -> dict[str, torch.Tensor]:
    sets, rows = [], []
    for at, (which, index) in enumerate(steps):
        index = torch.as_tensor(index)
        if type(which) is not int or not 0 <= which < len(names):
            raise ValueError(f"step {at} names set {which!r}; the schedule's sets are {list(names)}")
        if index.ndim != 1 or len(index) < 1 or index.is_floating_point() or bool((index < 0).any()):
            raise ValueError(f"step {at}'s rows are one or more row numbers, got {index.dtype} {list(index.shape)}")
        if len(set(index.tolist())) != len(index):
            raise ValueError(f"step {at} reads a row twice: a step's rows are distinct")
        sets.append(which)
        rows.append(index.long())
    if not rows:
        raise ValueError("a schedule has at least one step")
    return {"set": torch.tensor(sets, dtype=torch.int32), "count": torch.tensor([len(r) for r in rows], dtype=torch.int32),
            "rows": torch.cat(rows).to(torch.int64).contiguous()}


def write_schedule(path: str | Path, names, steps) -> dict:
    """Write a schedule: `names` the sets it reads (the first is `MAIN`, the run's --rows), `steps` one (set index,
    row indices) a step, in order. A step's rows are distinct; whether they suit the set's passes on a given number
    of ranks is checked when a run reads it. Returns the header."""
    names = tuple(names)
    if not names or names[0] != MAIN or len(set(names)) != len(names) or not all(isinstance(n, str) and n for n in names):
        raise ValueError(f"a schedule names distinct sets, the first {MAIN!r} (the run's --rows): got {list(names)}")
    tensors = _schedule_tensors(names, list(steps))
    header = {"schema": SCHEDULE_SCHEMA, "sets": list(names), "steps": len(tensors["set"]),
              "sha256": _tensors_sha(tensors)}
    save_file(tensors, str(path), metadata={"kilearn_chat_schedule": json.dumps(header, sort_keys=True)})
    return header


def _tensors_sha(tensors: dict[str, torch.Tensor]) -> str:
    return mf.sha256_bytes(json.dumps({name: mf.tensor_sha256(tensors[name]) for name in sorted(tensors)},
                                      sort_keys=True).encode())


def read_schedule(path: str | Path) -> Schedule:
    """A schedule file `write_schedule` wrote, its tensors checked against its header."""
    with safe_open(str(path), framework="pt") as f:
        raw = (f.metadata() or {}).get("kilearn_chat_schedule")
        if raw is None:
            raise ValueError(f"{path} is not a chat-rows schedule: no kilearn_chat_schedule header")
        header = json.loads(raw)
        if header.get("schema") != SCHEDULE_SCHEMA:
            raise ValueError(f"unsupported schedule schema {header.get('schema')!r}; expected {SCHEDULE_SCHEMA}")
        if set(f.keys()) != {"set", "count", "rows"}:
            raise ValueError(f"{path} must hold set, count and rows; it holds {sorted(f.keys())}")
        tensors = {name: f.get_tensor(name) for name in ("set", "count", "rows")}
    if _tensors_sha(tensors) != header.get("sha256"):
        raise ValueError(f"{path}: its tensors are not the ones its header records")
    count = tensors["count"].long()
    if len(count) != header["steps"] or int(count.sum()) != len(tensors["rows"]):
        raise ValueError(f"{path}: its counts do not cut its rows into its {header['steps']} steps")
    names = tuple(header["sets"])
    if not names or names[0] != MAIN:
        raise ValueError(f"{path}: a schedule's first set is {MAIN!r}")
    steps = list(zip(tensors["set"].long().tolist(), tensors["rows"].split(count.tolist())))
    _schedule_tensors(names, steps)  # every step's set and rows, as write_schedule checked them
    return Schedule(names, tensors["set"].long(), tuple(r.long() for _, r in steps), header["sha256"])


def chat_batch(chat: ChatRows, index: torch.Tensor, teacher: kt.Stored | ks.Teacher | None, device) -> ks.Batch:
    """The rows `index` as a batch cut to its longest row: position t reads a row's first t + 1 tokens and
    predicts the next, and carries a loss only where that next token is the assistant's."""
    width = int(chat.length[index].max())
    rows = chat.rows[index, :width].to(device)
    mask = chat.trained[index, 1:width].to(device)
    targets = None
    if teacher is not None:
        whole = distill.teacher_slice(teacher, index, device)
        targets = ks.Teacher(whole.ids[:, :width - 1], whole.logprobs[:, :width - 1], whole.tail[:, :width - 1],
                             whole.temperature)
    return ks.Batch(rows[:, :-1], rows[:, 1:], mask, {}, targets)


def _ratio(total: torch.Tensor, count: torch.Tensor) -> tuple[float, float | None]:
    """The mean over tokens of a per-row total, and its standard error over rows: rows differ in length, so the
    mean is a ratio of sums, and its error is that of a ratio (rows are the unit that was drawn)."""
    mean = float(total.sum() / count.sum())
    if len(total) < 2:
        return mean, None
    spread = ((total - mean * count) ** 2).sum() * len(total) / (len(total) - 1)
    return mean, float(spread.sqrt() / count.sum())


@torch.no_grad()
def evaluate(model: nn.Module, precision: str, chat: ChatRows, teacher: kt.Stored | ks.Teacher, *, batch_rows: int,
             device: str, mesh=None) -> dict:
    """Teacher KL at the targets' temperature and next-token loss at temperature 1 over the assistant's tokens of
    `chat`, in evaluation mode: each a mean over those tokens with its standard error over rows, for all rows and
    for each part, and each row's own sums (`per_row`). The KL is the bucketed forward KL the run trains on, without its T² or its mixing weight.
    On a mesh each rank scores every `world`-th row of the rows in order of length, and a row's sums are taken over
    the ranks: every rank returns the same record."""
    signal, order = ks.ForwardKL(teacher.temperature), chat.length.argsort(stable=True)  # rows of a length together
    kl, ce, count = (torch.zeros(len(order), dtype=torch.float64) for _ in range(3))
    with km.in_mode(model, training=False):
        mine, real = order, len(order)
        if mesh is not None:
            # A forward of a sharded model is a collective: every rank must run the same number of passes. A rank
            # whose share of the rows is one short scores a row of the set once more and leaves that reading out.
            mine = order[kmesh.rank(mesh)::kmesh.world(mesh)]
            real = len(mine)
            mine = torch.cat([mine, order[:1].expand(-(-len(order) // kmesh.world(mesh)) - real)])
        for i in range(0, len(mine), batch_rows):
            index = mine[i:i + batch_rows]
            batch = chat_batch(chat, index, teacher, device)
            logprobs, sparse = loop.scores(model, batch, teacher_at=[teacher.temperature], precision=precision)
            mask = batch.loss_mask
            own = index[:max(0, real - i)]  # the rows of this pass that are this rank's to report
            # Summed in float64 on the CPU, as the loop's own totals are: MPS has no float64.
            kl[own] = (signal.loss(sparse[teacher.temperature], batch) * mask).cpu().double().sum(1)[:len(own)]
            ce[own] = (-logprobs * mask).cpu().double().sum(1)[:len(own)]
            count[own] = mask.cpu().double().sum(1)[:len(own)]
    if mesh is not None:
        kl, ce, count = (kmesh.total(sums, mesh) for sums in (kl, ce, count))

    def summary(rows: torch.Tensor) -> dict:
        (k, k_se), (c, c_se) = _ratio(kl[rows], count[rows]), _ratio(ce[rows], count[rows])
        return {"kl": k, "kl_se": k_se, "ce": c, "ce_se": c_se, "rows": int(rows.sum()), "tokens": int(count[rows].sum())}

    out = summary(torch.ones(len(order), dtype=torch.bool))
    out["parts"] = {name: summary(chat.part == i) for i, name in enumerate(chat.parts) if bool((chat.part == i).any())}
    # Each row's own sums, in the rows' order: two readings of the same rows are compared row by row, which is far
    # tighter than their two standard errors.
    out["per_row"] = {"kl": [round(v, 6) for v in kl.tolist()], "ce": [round(v, 6) for v in ce.tolist()],
                      "tokens": [int(v) for v in count.tolist()]}
    return out


def _kept(save: str | Path, step: int) -> Path:
    """Where the student as it is after `step` steps is kept, beside the run's result."""
    return Path(f"{save}-step-{step}")


def train(args) -> list[dict]:
    """Run the stage and return the records it logged (also appended, one JSON object a line, to `args.log`).
    With `args.mesh` this process is one rank of a sharded run: the same program on every rank, each on its share of
    every step's rows; rank 0 writes the log and, with --save, the gathered model (`w2_pilot assemble`)."""
    torch.manual_seed(args.seed)
    for name in ("eval_every", "batch_rows", "micro_batches"):
        if getattr(args, name) < 1:
            raise ValueError(f"--{name.replace('_', '-')} is 1 or more, got {getattr(args, name)}")
    if (getattr(args, "offset_from", 0) or getattr(args, "offset_warmup", 0)) and getattr(args, "lr_offset", None) is None:
        raise ValueError("--offset-from and --offset-warmup are the window of --lr-offset: give that rate")
    if getattr(args, "offset_from", 0) < 0 or getattr(args, "offset_warmup", 0) < 0:
        raise ValueError("--offset-from and --offset-warmup count steps: neither is negative")
    distill.refuse_existing(args.save)
    distill.vq_rates(getattr(args, "lr_vq", None))  # refused here, before a model is loaded, if not KIND=RATE
    save_at = sorted(set(getattr(args, "save_at", None) or []))
    if save_at and (not args.save or save_at[0] < 1 or save_at[-1] >= args.steps):
        raise ValueError("--save-at names steps inside the run (1 to --steps − 1), saved beside --save: give --save")
    saved_every, going_on = getattr(args, "checkpoint_every", 0), getattr(args, "resume", None)
    if (saved_every or going_on) and not getattr(args, "mesh", False):
        raise ValueError("--checkpoint-every and --resume are a sharded run's: its gathered model with each rank's part "
                         "of the optimizer (--mesh)")
    if saved_every and (not getattr(args, "checkpoint", None) or saved_every % args.eval_every):
        raise ValueError("--checkpoint-every needs --checkpoint DIR and is a multiple of --eval-every: a checkpoint is "
                         "written right after a log line, so that a resumed run's next line is the same line")
    if getattr(args, "checkpoints_kept", 1) < 1:
        raise ValueError("--checkpoints-kept is at least 1")
    loop.check_head_chunk(getattr(args, "head_chunk", None))
    asked_sets = _asked_sets(args)  # refused here, before a model is loaded
    resume = None
    if going_on:
        # The run a checkpoint of it was written by, from that checkpoint's step: the gathered model as the run held
        # it (a training rotation still training), and below each rank's part of the optimizer.
        if args.student is not None:
            raise ValueError("--resume goes on from a checkpoint of the run and takes no --student")
        model, resume = distill.read_gathered(going_on)
        if resume.get("stage") != "sft" or "optimizers" not in resume:
            raise ValueError(f"{going_on} is not a checkpoint of an SFT run in progress")
        precision, start = resume["precision"], dict(resume["start"])
        parent, held_on = start["teacher_digest"], resume.get("frozen_codes")
        if getattr(args, "recompute", 0):
            km.recompute_layers(model, args.recompute)
    for at in save_at:  # a resumed run kept the earlier ones before it was stopped
        if resume is None or at > resume["step"]:
            distill.refuse_existing(_kept(args.save, at))
    if resume is None:
        if args.student is None:
            raise ValueError("a run starts from --student, or goes on from --resume")
        model, manifest = ck.load_as_saved(args.student)
        saved, (parent, held_on) = manifest["precision"], distill.quantized_start(args.student, manifest)
        # The same weights on the same grids; the run's compute dtype.
        precision = distill.run_precision(saved, args.compute, kp.base_dtype(model))
        start = {"teacher_digest": parent, "student": manifest["digest"]}
        if getattr(args, "recompute", 0):
            # As the pilot's: each decoder layer keeps only its input and makes its activations again in the backward
            # pass, so a pass holds many more rows. The same gradients; one more forward of those layers a step.
            start = {**start, "recompute_every": args.recompute, "layers_recomputed": km.recompute_layers(model, args.recompute)}
    chat = read_chat(args.rows, args.mask)
    names = [name for name, *_ in args.held_out]
    if len(set(names)) != len(names) or "plain" in names:
        raise ValueError(f"held-out sets need distinct names, and 'plain' is the plain rows': got {names}")
    with contextlib.ExitStack() as opened:
        targets = opened.enter_context(kt.Stored(args.targets, rows=chat.rows, teacher_digest=parent))
        sets, schedule = None, None
        if asked_sets is not None:
            sets = [(MAIN, chat, targets, args.batch_rows, args.micro_batches)]
            for name, rows_path, mask_path, targets_path, batch_rows, micro_batches in asked_sets:
                rows = read_chat(rows_path, mask_path)
                sets.append((name, rows, opened.enter_context(kt.Stored(targets_path, rows=rows.rows, teacher_digest=parent)),
                             batch_rows, micro_batches))
            schedule = read_schedule(args.schedule)
            if schedule.names != tuple(s[0] for s in sets):
                raise ValueError(f"{args.schedule} names the sets {list(schedule.names)}; this run has "
                                 f"{[s[0] for s in sets]} (the first the run's --rows, then each --set in order)")
            if len(schedule.sets) != args.steps:
                raise ValueError(f"{args.schedule} has {len(schedule.sets)} steps; the run has --steps {args.steps}")
            for at, (which, index) in enumerate(zip(schedule.sets.tolist(), schedule.rows)):
                if int(index.max()) >= len(sets[which][1].rows):
                    raise ValueError(f"step {at} reads row {int(index.max())} of set {sets[which][0]!r}, which holds "
                                     f"{len(sets[which][1].rows)} rows")
        held = {}
        for name, rows_path, mask_path, targets_path in args.held_out:
            rows = read_chat(rows_path, mask_path)
            held[name] = (rows, opened.enter_context(kt.Stored(targets_path, rows=rows.rows, teacher_digest=parent)))
        plain = None
        if args.plain_held_out:
            rows = distill.read_rows(args.plain_held_out[0])
            stored = opened.enter_context(kt.Stored(args.plain_held_out[1], rows=rows, teacher_digest=parent))
            plain = (rows[:args.plain_rows] if args.plain_rows else rows, stored)
        return _run(args, model, precision, start, chat, targets, held, plain, resume=resume, held_on=held_on,
                    sets=sets, schedule=schedule)


def _asked_sets(args) -> list | None:
    """The run's further sets of chat rows (`--set NAME ROWS MASK TARGETS BATCH_ROWS MICRO_BATCHES`), checked, or None
    for a run of one set. Further sets come with a schedule (`--schedule`), and a schedule fixes the order of every
    step's rows, so it takes no --length-window."""
    given, schedule = getattr(args, "set", None) or [], getattr(args, "schedule", None)
    if not given and schedule is None:
        return None
    if schedule is None:
        raise ValueError("--set needs --schedule: the file that names, for every step, the set it reads and its rows")
    if getattr(args, "length_window", 1) != 1:
        raise ValueError("--length-window orders the rows of a run of one set; a schedule fixes every step's rows")
    out = []
    for entry in given:
        if len(entry) != 6:
            raise ValueError(f"--set is NAME ROWS MASK TARGETS BATCH_ROWS MICRO_BATCHES, got {list(entry)}")
        name, rows, mask, targets, batch_rows, micro_batches = entry
        try:
            batch_rows, micro_batches = int(batch_rows), int(micro_batches)
        except ValueError:
            raise ValueError(f"--set {name}: BATCH_ROWS and MICRO_BATCHES are whole numbers, got {entry[4:]}") from None
        if batch_rows < 1 or micro_batches < 1:
            raise ValueError(f"--set {name}: BATCH_ROWS and MICRO_BATCHES are 1 or more")
        out.append((name, rows, mask, targets, batch_rows, micro_batches))
    names = [MAIN] + [entry[0] for entry in out]
    if len(set(names)) != len(names) or not all(names):
        raise ValueError(f"the sets need distinct names, and {MAIN!r} is the run's --rows: got {names}")
    return out


def _run(args, model: nn.Module, precision: str, start: dict, chat: ChatRows, targets: kt.Stored, held: dict,
         plain: tuple | None, *, resume: dict | None = None, held_on: dict | None = None, sets: list | None = None,
         schedule: Schedule | None = None) -> list[dict]:
    """The run itself, with its stored targets open. `resume` is the record of the checkpoint `model` was read from;
    `held_on` the site map of the student's frozen-code grids (None without), which every save carries on. `sets`
    (MAIN's first) and `schedule`: a run of several sets, each step the set and rows the schedule names."""
    rates = distill.vq_rates(getattr(args, "lr_vq", None))  # the frozen-code kinds that train, if the student has any
    trains = distill.what_trains(model, lr_rotation=args.lr_rotation, lr_vq=rates)  # a run of nothing stops before its log
    save_at = sorted(set(getattr(args, "save_at", None) or []))  # checked by `train`, before anything was loaded
    sets = sets or [(MAIN, chat, targets, args.batch_rows, args.micro_batches)]
    for stored in [*(s[2] for s in sets), *(t for _, t in held.values()), *([plain[1]] if plain else [])]:
        if stored.temperature != args.temperature:
            raise ValueError(f"stored targets are at temperature {stored.temperature}; the run distils at {args.temperature}")
    sites = w2.linears(model)
    mesh = None
    if getattr(args, "mesh", False):
        if args.lr_rotation is not None and not w2.angle_names(model):
            w2.train_rotation(model, args.rotation)  # before the model is sharded: a parameter made afterwards is in no group
        stored = tuple(km.stored_state(model))
        mesh = kmesh.join(args.device)
        # One run, so one set of numbers, as in the pilot: the ranks compare what they were started with and the
        # model they loaded, whole on the host, and refuse together.
        chat_sha = lambda rows: [kt.tokens_sha256(rows.rows), mf.tensor_sha256(rows.trained.to(torch.uint8)),
                                 mf.tensor_sha256(rows.length), mf.tensor_sha256(rows.part), list(rows.parts)]
        settings = {**{name: getattr(args, name) for name in SETTINGS},
                    "save_at": save_at,  # a kept student is gathered by every rank at once
                    "recompute": getattr(args, "recompute", 0), "lr_offset": getattr(args, "lr_offset", None),
                    "lr_vq": rates, "offset_from": getattr(args, "offset_from", 0), "offset_warmup": getattr(args, "offset_warmup", 0),
                    "length_window": getattr(args, "length_window", 1), "k": targets.k, "rows": chat_sha(chat),
                    # A run of several sets: each further set's rows and passes, and the schedule; None for one set
                    # (and so in the record of a checkpoint written before there were sets).
                    "sets": [[name, chat_sha(rows), batch_rows, micro_batches, stored_.k]
                             for name, rows, stored_, batch_rows, micro_batches in sets[1:]] if schedule else None,
                    "schedule": schedule.sha256 if schedule else None,
                    "head_chunk": getattr(args, "head_chunk", None)}
        if resume is not None:
            differ = {name: (resume["settings"].get(name), value) for name, value in json.loads(json.dumps(settings)).items()
                      if resume["settings"].get(name) != value}
            if differ:
                raise ValueError(f"{args.resume} was written by a run with other settings (saved, asked): {differ}")
        asked = json.dumps({**settings, "precision": precision, "start": start,
                            "resume": resume["step"] if resume else None,
                            "checkpoint_every": getattr(args, "checkpoint_every", 0),
                            "held_out": {name: chat_sha(rows) for name, (rows, _) in held.items()},
                            "plain": kt.tokens_sha256(plain[0]) if plain else None,
                            "model": mf.sha256_bytes(json.dumps(mf.tensor_entries(km.stored_state(model)), sort_keys=True).encode())},
                           sort_keys=True)
        told = kmesh.gather(asked, mesh)
        if len(set(told)) != 1:
            differ = sorted(k for k in json.loads(asked) if len({json.dumps(json.loads(t)[k], sort_keys=True) for t in told}) != 1)
            raise ValueError(f"the ranks were started as different runs: they differ in {differ}")
    model.to(args.device)
    if mesh is not None:
        kmesh.shard(model, model.model.layers, mesh)
    ranks, lead = (kmesh.world(mesh), kmesh.rank(mesh) == 0) if mesh is not None else (1, True)
    if resume is not None and resume["ranks"] != ranks:
        raise ValueError(f"the checkpoint was written by {resume['ranks']} ranks, each with its part of the optimizer; "
                         f"this run has {ranks}")
    step_rows = args.batch_rows * args.micro_batches * ranks
    if schedule is None:
        if len(chat.rows) < step_rows:
            raise ValueError(f"{len(chat.rows)} training rows cannot fill a step of {step_rows}")
        per_epoch = len(chat.rows) - len(chat.rows) % step_rows  # an epoch's last partial step is left out, and counted
    else:
        per_epoch = None
        for at, (which, index) in enumerate(zip(schedule.sets.tolist(), schedule.rows)):
            name, _, _, batch_rows, micro_batches = sets[which]
            if len(index) != batch_rows * micro_batches * ranks:
                raise ValueError(f"step {at} of the schedule reads {len(index)} rows of set {name!r}, whose step on "
                                 f"{ranks} ranks is {batch_rows} rows x {micro_batches} passes x {ranks} ranks")
    signals = list(ks.distillation(args.lam, args.temperature))
    coefficient = {s.name: s.coefficient for s in signals}
    records: list[dict] = []
    log = Path(args.log)
    log.parent.mkdir(parents=True, exist_ok=True)

    def emit(record: dict) -> None:
        if not lead:  # one log for the run, written by rank 0
            return
        records.append(record)
        with log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, sort_keys=True) + "\n")

    # The widest block whose trained rotation is one matrix product (`w2.DENSE_BLOCK`); wider ones go stage by stage.
    # A wheel fixes it, and a run's notes say which arithmetic each stage ran.
    emit({"event": "start", "stage": "sft", "precision": precision, **start, "two_bit_linears": len(sites), "ranks": ranks,
          "frozen_code_parameters": len(vq.frozen(model)), **trains,
          "rotation_products_to": w2.DENSE_BLOCK,
          "rows": list(chat.rows.shape), "parts": {name: int((chat.part == i).sum()) for i, name in enumerate(chat.parts)},
          "trained_tokens_in_rows": int(chat.trained.sum()), "tokens_in_rows": int(chat.length.sum()),
          "held_out": {name: list(rows.rows.shape) for name, (rows, _) in held.items()},
          "rows_left_out_per_epoch": len(chat.rows) - per_epoch if per_epoch is not None else None,
          "rows_per_step": step_rows, "steps": args.steps,
          "length_window": getattr(args, "length_window", 1),
          # A run of several sets: what each holds and how many of the schedule's steps read it.
          "sets": {name: {"rows": list(rows.rows.shape), "parts": list(rows.parts), "batch_rows": batch_rows,
                          "micro_batches": micro_batches, "k": stored_.k, "tokens_in_rows": int(rows.length.sum()),
                          "trained_tokens_in_rows": int(rows.trained.sum()),
                          "steps": int((schedule.sets == i).sum())}
                   for i, (name, rows, stored_, batch_rows, micro_batches) in enumerate(sets)} if schedule else None,
          "schedule": schedule.sha256 if schedule else None, "head_chunk": getattr(args, "head_chunk", None),
          "lam": args.lam, "temperature": args.temperature, "lr_latent": args.lr_latent, "lr_scale": args.lr_scale,
          "lr_floor": args.lr_floor, "lr_rotation": args.lr_rotation,
          "rotation": args.rotation if args.lr_rotation is not None else None,
          "seed": args.seed, "k": targets.k, "batch_rows": args.batch_rows, "micro_batches": args.micro_batches})
    params, optimizer = distill.stage_optimizer(model, False, args.lr_scale, args.lr_latent, args.fused,
                                     lr_rotation=args.lr_rotation, rotation=args.rotation,
                                     lr_offset=getattr(args, "lr_offset", None), lr_vq=rates)
    first = resume["step"] if resume else 0
    if resume is not None:
        # This rank's part of the optimizer, its bytes checked against the checkpoint's record before they are read
        # as tensors; the ranks tell each other what they found and refuse together, as the pilot's do.
        path = Path(args.resume) / distill.shards_file(kmesh.rank(mesh))
        payload = path.read_bytes() if path.is_file() else b""
        found = kmesh.gather({"sha256": mf.sha256_bytes(payload), "bytes": len(payload)} == resume["optimizers"][kmesh.rank(mesh)], mesh)
        if not all(found):
            raise ValueError(f"{args.resume}: the optimizer state of rank {[r for r, ok in enumerate(found) if not ok]} "
                             "is not the bytes the checkpoint records")
        distill.load_stage_optimizer(optimizer, torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True), mesh)
        del payload
        emit({"event": "resume", "precision": precision, "step": first, "from": str(args.resume)})
    # The chunked head is allowed only where the student's support record certifies it (G9): loop.start refuses it
    # otherwise, before anything changes.
    run = loop.start(model, params, precision, optimizer, head_chunk=getattr(args, "head_chunk", None))
    began, order, codes = time.monotonic(), None, distill.CodeLog(model, mesh)
    sums, weight, since, training = {"ce": 0.0, "kl": 0.0}, 0.0, 0, 0.0
    part_names = list(dict.fromkeys(name for s in sets for name in s[1].parts))  # every set's parts, in order
    seen = {"positions": 0, "trained_tokens": 0, **{f"trained_tokens_{name}": 0 for name in part_names},
            **({f"steps_{s[0]}": 0 for s in sets} if schedule else {})}
    interval_positions, padded = 0, 0
    if resume is not None:  # the run's counts so far, as its last line before the checkpoint gave them
        seen, padded = dict(resume["seen"]), resume["padded"]

    def checkpoint(step: int) -> None:
        """The run as it stands at `step`, to go on from (`--resume`): the gathered model, each rank's part of the
        optimizer beside it, and what a resumed run must match. Written beside its place and renamed into it, so
        the folder is there only whole; older ones are removed after it, `--checkpoints-kept` of them staying."""
        target = Path(args.checkpoint) / f"step-{step}"
        if any(kmesh.gather(target.exists(), mesh)):
            raise FileExistsError(f"{target} exists: a sharded run does not write over a checkpoint")
        state, part = kmesh.full_state(model, stored, mesh), distill.part_folder(target)
        if lead and part.exists():
            shutil.rmtree(part)
        kmesh.gather(None, mesh)
        part.mkdir(parents=True, exist_ok=True)
        path = part / distill.shards_file(kmesh.rank(mesh))
        torch.save(kmesh.optimizer_shards(optimizer), path)
        record = {**recorded(step), "stage": "sft", "settings": json.loads(json.dumps(settings)), "start": start, "ranks": ranks,
                  "seen": dict(seen), "padded": padded, "optimizers": kmesh.gather(mf.file_entry(path), mesh)}
        if lead:
            distill.write_gathered(part, state, record)
            part.rename(target)
        kmesh.gather(None, mesh)  # every rank waits here until the folder is in place
        emit({"event": "checkpoint", "step": step, **seen, "artifact": str(target), "ranks": ranks})
        if lead:
            written = sorted((p for p in Path(args.checkpoint).glob("step-*") if p.name[5:].isdigit()), key=lambda p: int(p.name[5:]))
            for old in written[:-getattr(args, "checkpoints_kept", 1)]:
                shutil.rmtree(old)

    # The offsets' window, in steps: their rate is 0 until --offset-from, then rises over --offset-warmup to
    # --lr-offset, on top of the stage's schedule (`distill.offset_ramp`): AdamW collects their moments meanwhile.
    window = argparse.Namespace(offset_from=getattr(args, "offset_from", 0), offset_warmup=getattr(args, "offset_warmup", 0))

    def offset_rate(step: int) -> float | None:
        """The offsets' rate for the step that starts at a reading line: the stage's schedule times their own ramp."""
        base = next((group["base"] for group in optimizer.param_groups if group.get("kind") == "offset"), None)
        if base is None:
            return None
        at = min(step, args.steps - 1)
        return (base * distill.schedule(at, args.steps, max(1, round(args.warmup * args.steps)), args.lr_floor)
                * distill.offset_ramp(window, at))

    last_offsets = None

    def held_out(step: int) -> None:
        nonlocal sums, weight, since, training, interval_positions, last_offsets
        mean = {f"train_{name}": (sums[name] / weight if weight and coefficient[name] else None) for name in sums}
        offsets, last_offsets = distill.offset_line(model, optimizer, last_offsets, offset_rate(step), mesh)
        started = time.monotonic()
        with codes.forward():  # on a mesh the codes are read where a rank holds the masters whole: in these forwards
            scores = {name: evaluate(model, precision, rows, targets_, batch_rows=args.batch_rows, device=args.device, mesh=mesh)
                      for name, (rows, targets_) in held.items()}
            if plain is not None:  # the pilot's rows, where every position counts: what distillation was measured by
                scores["plain"] = distill.evaluate(model, precision, plain[0], plain[1], batch_rows=args.batch_rows,
                                                 device=args.device, mesh=mesh)
        changed, back = codes.read()
        emit({"event": "eval", "step": step, **seen, **mean, "held_out": scores, "codes_changed": changed,
              "codes_flipped_back": back,  # changed since the last line, back to the line before's
              # How far the trained rotations are from the Hadamard matrix, in radians; None while they are fixed.
              **dict(zip(("rotation_largest_angle", "rotation_rms_angle"), distill.rotation_moved(model, mesh))),
              # The offsets of a grid that has them, as the pilot's line reads them (`distill.offset_line`).
              **offsets,
              # Training speed since the last line: positions forwarded (padding left out) over the time in steps.
              "positions_per_second": round(interval_positions / training, 1) if since else None,
              # The positions the steps so far were as slow as: every pass at its longest row's width, every rank at
              # the widest rank's. Against `positions` it is what padding and waiting for the longest rows cost.
              "positions_with_padding": padded,
              "eval_seconds": round(time.monotonic() - started, 3), **distill.mesh_memory(args.device, mesh),
              "seconds": round(time.monotonic() - began, 3)})
        sums, weight, since, training, interval_positions = {"ce": 0.0, "kl": 0.0}, 0.0, 0, 0.0, 0

    recorded = lambda step: {"precision": precision, "step": step, "trainable": list(params.names),
                             "parent": start["teacher_digest"], "sites": sorted(sites), "config": model.config.to_dict(),
                             "sign_latents": False, "rotation": args.rotation if w2.angle_names(model) else None,
                             "frozen_codes": held_on, "held_dtypes": vq.held_dtypes(model) if held_on else None}
    saved_every = getattr(args, "checkpoint_every", 0)
    for step in range(first, args.steps):
        if step % args.eval_every == 0 and not (resume is not None and step == first):  # logged before the checkpoint
            held_out(step)
        if saved_every and step > first and step % saved_every == 0:
            checkpoint(step)
        factor = distill.schedule(step, args.steps, max(1, round(args.warmup * args.steps)), args.lr_floor)
        for group in optimizer.param_groups:
            group["lr"] = group["base"] * factor * (distill.offset_ramp(window, step) if group.get("kind") == "offset" else 1.0)
        if schedule is None:
            name_, rows_, stored_, batch_rows, micro_batches = sets[0]
            epoch, position = divmod(step * step_rows, per_epoch)
            if order is None or position == 0:
                order = epoch_order(chat.length, step_rows, args.seed, epoch, getattr(args, "length_window", 1))
            mine = order[position:position + step_rows]
        else:  # the set and rows the schedule names for this step
            name_, rows_, stored_, batch_rows, micro_batches = sets[int(schedule.sets[step])]
            mine = schedule.rows[step]
            seen[f"steps_{name_}"] += 1
        mine = mine[rows_.length[mine].argsort(stable=True)]  # a pass holds rows of nearby lengths: less padding forwarded
        # On a mesh a rank takes its consecutive part of the step's rows in that order. The rows' losses are on
        # different numbers of tokens, so the ranks' totals differ, and the mesh's step gives each the step's.
        own = mine if mesh is None else kmesh.share(mine, mesh)
        batches = [chat_batch(rows_, own[m * batch_rows:(m + 1) * batch_rows], stored_, args.device)
                   for m in range(micro_batches)]
        step_began = time.monotonic()
        if mesh is None:
            metrics = loop.step(model, run, batches, signals, optimizer, max_grad_norm=args.max_grad_norm)
        else:
            metrics = kmesh.step(model, run, batches, signals, optimizer, mesh, max_grad_norm=args.max_grad_norm)
        training += time.monotonic() - step_began
        for name in sums:  # the step reports each objective times its mixing weight; logged without it, by token
            sums[name] += metrics.loss[name] * metrics.weight[name] / coefficient[name] if coefficient[name] else 0.0
        weight += metrics.weight["ce"]
        since += 1
        positions = int(sum((rows_.length[mine] - 1).tolist()))
        seen["positions"] += positions
        interval_positions += positions
        # What the step's time follows: each pass is as wide as its longest row, and on a mesh every rank waits for
        # the one whose passes are widest (the last: the step's rows are shared out in order of length).
        widest = (rows_.length[mine] - 1).view(ranks, micro_batches, batch_rows).max(-1).values.sum(-1).max()
        padded += int(widest) * batch_rows * ranks
        seen["trained_tokens"] += int(rows_.trained[mine].sum())
        for i, name in enumerate(rows_.parts):
            seen[f"trained_tokens_{name}"] += int(rows_.trained[mine[rows_.part[mine] == i]].sum())
        if step + 1 in save_at:
            # The student on the way, for a reading at this length: the gathered model whatever the run (a
            # checkpoint would fix a trained rotation into the weights, and the run trains on). The run goes on
            # as if nothing was written; `w2_pilot assemble` makes the checkpoint.
            folder = _kept(args.save, step + 1)
            if mesh is not None:
                distill.gather_student(model, stored, mesh, folder, recorded(step + 1))
            else:
                state, part = model.state_dict(), distill.part_folder(folder)
                distill.write_gathered(part, {name: state[name].detach().cpu().clone() for name in km.stored_state(model)},
                                     recorded(step + 1))
                part.rename(folder)
            emit({"event": "kept", "step": step + 1, **seen, "state": str(folder)})
    held_out(args.steps)
    if args.save and mesh is not None:
        # Gathered as the pilot's sharded runs are; `w2_pilot assemble` makes the checkpoint, and stores a trained
        # rotation as the one-process save below does.
        distill.gather_student(model, stored, mesh, args.save, recorded(args.steps))
        emit({"event": "gathered", "state": str(args.save), "tensors": len(stored)})
    elif args.save:
        # A trained rotation is saved as stored angles, as the pilot saves it: a fixed-rotation student, its forward
        # the same, which the next stage loads and may train on from there.
        angles = set(w2.angle_names(model))
        stored = w2.fix_rotation(model) if angles else None
        manifest = ck.save(model, args.save, precision=precision, parent=start["teacher_digest"], step=args.steps,
                           trainable=[name for name in params.names if name not in angles], frozen_codes=held_on)
        emit({"event": "saved", "artifact": str(args.save), "digest": manifest["digest"], "rotations_stored": stored})
    emit({"event": "end", "steps": args.steps, **seen, "seconds": round(time.monotonic() - began, 3)})
    if mesh is not None:
        kmesh.leave()
    return records


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    commands = parser.add_subparsers(dest="command", required=True)
    r = commands.add_parser("train", help="fine-tune a two-bit student on chat rows")
    r.add_argument("--student", default=None, help="the quantized student the stage starts from, on two-bit linears or frozen-code grids (not with --resume)")
    for name in ("rows", "mask", "targets", "log"):
        r.add_argument(f"--{name}", required=True)
    r.add_argument("--held-out", nargs=4, action="append", default=[], metavar=("NAME", "ROWS", "MASK", "TARGETS"),
                   help="a held-out set of chat rows, scored on the assistant's tokens; may be given several times")
    r.add_argument("--plain-held-out", nargs=2, default=None, metavar=("ROWS", "TARGETS"),
                   help="the pilot's held-out rows and targets, scored at every position")
    r.add_argument("--plain-rows", type=int, default=0, help="use only the first N plain held-out rows (0: all)")
    r.add_argument("--set", nargs=6, action="append", default=[],
                   metavar=("NAME", "ROWS", "MASK", "TARGETS", "BATCH_ROWS", "MICRO_BATCHES"),
                   help="a further set of chat rows, with its own width, stored targets and passes (rows a pass, passes "
                        "a step); may be given several times, and needs --schedule. --rows is the set named main")
    r.add_argument("--schedule", default=None,
                   help="a schedule file (sft.write_schedule): for every step the set it reads and its rows, in place "
                        "of the epochs of --rows")
    r.add_argument("--head-chunk", type=int, default=None, metavar="N",
                   help="score only the trained positions, the output layer N rows at a time (the chunked head): the "
                        "same loss and gradients, without a step's whole-vocabulary log-softmax; allowed where the "
                        "student's support record certifies its output-layer split (G9)")
    r.add_argument("--steps", type=int, required=True, help="optimizer steps")
    r.add_argument("--eval-every", type=int, default=50, help="steps between held-out evaluations")
    r.add_argument("--batch-rows", type=int, default=8, help="rows in one forward and backward pass")
    r.add_argument("--micro-batches", type=int, default=1, help="passes accumulated into one optimizer step")
    r.add_argument("--length-window", type=int, default=1, metavar="W",
                   help="steps of rows of nearly one length: each W steps' rows are sorted by length before they are cut "
                        "into steps, and the steps shuffled (1: every step a fair mix of lengths). On a mesh a step waits "
                        "for the rank with the longest rows, which a fair mix gives the longest rows of all every step")
    r.add_argument("--recompute", type=int, nargs="?", const=1, default=0, metavar="N",
                   help="keep only the input of every N-th decoder layer (every layer when N is left out) and make "
                        "its activations again in the backward pass: far less memory a pass, one more forward")
    r.add_argument("--compute", choices=("fp32", "bf16"), default="fp32",
                   help="the student's matmuls: its saved contract's fp32 or 16-bit sibling")
    r.add_argument("--fused", action="store_true", help="torch's fused AdamW: no per-step copy of the second moments")
    r.add_argument("--lam", type=float, default=0.8, help="weight of the teacher KL; 1 − lam is the next-token loss's")
    r.add_argument("--temperature", type=float, default=1.0)
    r.add_argument("--lr-latent", type=float, default=2e-6)
    r.add_argument("--lr-scale", type=float, default=1e-4)
    r.add_argument("--lr-vq", action="append", default=None, metavar="KIND=RATE",
                   help="a frozen-code kind that trains, at its rate (one of %s); once a kind. Without, a student held "
                        "on frozen-code grids trains nothing of them" % ", ".join(vq.KINDS))
    r.add_argument("--lr-offset", type=float, default=None,
                   help="train the groups' offsets at this rate, on a student whose grid has them (default: they "
                        "stay where the student has them)")
    r.add_argument("--offset-from", type=int, default=0, metavar="STEPS",
                   help="the offsets' rate is 0 for this many steps, while the optimizer collects their statistics")
    r.add_argument("--offset-warmup", type=int, default=0, metavar="STEPS",
                   help="then it rises to --lr-offset over this many steps, on top of the stage's schedule")
    r.add_argument("--warmup", type=float, default=0.03, help="fraction of the steps spent warming up")
    r.add_argument("--lr-floor", type=float, default=0.0,
                   help="where the cosine ends, as a fraction of the peak rate: 0 decays to zero, 1 holds the peak")
    r.add_argument("--max-grad-norm", type=float, default=None)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--device", default="cpu")
    r.add_argument("--lr-rotation", type=float, default=None,
                   help="train each rotated linear's rotation at this rate, as the pilot's option does: butterfly "
                        "angles that start where the student's rotation is (default: the rotation stays fixed)")
    r.add_argument("--rotation", choices=sorted(w2.ANGLES), default="basis",
                   help="what training the rotation means (the pilot's --rotation): basis or layer")
    r.add_argument("--save", default=None, help="write the trained student here, a kilearn checkpoint")
    r.add_argument("--checkpoint", default=None, help="a folder for checkpoints of a sharded run in progress")
    r.add_argument("--checkpoint-every", type=int, default=0, metavar="STEPS",
                   help="steps between checkpoints: a multiple of --eval-every")
    r.add_argument("--checkpoints-kept", type=int, default=1, help="how many of the newest checkpoints stay")
    r.add_argument("--resume", default=None, help="a checkpoint of this run: go on from its step, same settings")
    r.add_argument("--save-at", type=int, nargs="*", default=[], metavar="STEP",
                   help="also keep the student as it is after these optimizer steps, each as a gathered model at "
                        "<--save>-step-<STEP> (`w2_pilot assemble` makes its checkpoint); the run goes on")
    r.add_argument("--mesh", action="store_true",
                   help="this process is one rank of a sharded run (RANK, WORLD_SIZE, MASTER_ADDR and MASTER_PORT in "
                        "the environment); --save then writes the gathered model for `w2_pilot assemble`")
    args = parser.parse_args(argv)
    for record in train(args):
        if record["event"] != "start":
            print(json.dumps(record, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
