"""Teacher targets for distillation: taken from a frozen model, and kept beside the tokens they were taken on.

A sidecar is one safetensors file: for token rows [N, L] it holds, for each of the L − 1 scored positions, the teacher's
K most probable IDs (int32), their log-probabilities (FP16) and the mass of the rest (fp32), all at one temperature
from the teacher's full vocabulary. Its header names the temperature, the teacher artifact and the hash of the token
rows, and a sidecar is read only against the rows and the teacher it names.
"""

from __future__ import annotations

import bisect
import json
import math
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

from kilearn import loop
from kilearn import manifest as mf
from kilearn import onboard
from kilearn import params as kp
from kilearn import signals as ks

__all__ = ["Stored", "compact", "header", "load", "rows_batch", "targets", "tokens_sha256", "write"]


SCHEMA = "kiln.teacher/1"


@torch.no_grad()
def targets(model: nn.Module, batch: ks.Batch, *, k: int, temperature: float, precision: str = "fp32") -> ks.Teacher:
    """The frozen `model`'s distribution at every position of `batch`: its top `k` IDs and their log-probabilities at
    `temperature`, over its whole vocabulary, and the mass of the rest. In evaluation mode, detached, under the
    model's own precision contract; the model's modes are put back."""
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer")
    if (isinstance(temperature, bool) or not isinstance(temperature, (int, float))
            or not math.isfinite(temperature) or temperature <= 0):
        raise ValueError("a teacher temperature must be a finite positive number")
    kp.assert_realized(model, precision)
    modes = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        with kp.compute(precision, model, onboard.fp32_modules(model, precision), onboard.lowered(model, precision)):
            logits = loop._logits(model, batch)
    finally:
        for module, training in modes:
            module.training = training
    logp = torch.log_softmax(logits.float() / temperature, dim=-1)
    if k > logp.shape[-1]:
        raise ValueError(f"k={k} exceeds the vocabulary of {logp.shape[-1]}")
    top = logp.topk(k, dim=-1)
    tail = (torch.logsumexp(logp.scatter(-1, top.indices, -math.inf), dim=-1).exp() if k < logp.shape[-1]
            else logp.new_zeros(logp.shape[:2]))
    return ks.Teacher(top.indices, top.values, tail, float(temperature))


def rows_batch(rows: torch.Tensor, teacher: ks.Teacher | None = None) -> ks.Batch:
    """Token rows [N, L] as a batch of L − 1 positions: position t reads rows[:, :t + 1] and predicts rows[:, t + 1].
    Every position carries a loss."""
    if rows.ndim != 2 or rows.shape[1] < 2 or rows.is_floating_point():
        raise ValueError("token rows are integers [N, L] with L >= 2")
    rows = rows.long()
    mask = torch.ones(rows[:, 1:].shape, dtype=torch.bool, device=rows.device)  # on the rows' device, as they are
    return ks.Batch(rows[:, :-1], rows[:, 1:], mask, {}, teacher)


def tokens_sha256(rows: torch.Tensor) -> str:
    return mf.tensor_sha256(rows.to("cpu", torch.int64))


def compact(teacher: ks.Teacher) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Targets as a sidecar stores them, on the CPU: int32 IDs, FP16 log-probabilities, an fp32 tail. A third of
    their size as a batch holds them, and off the device."""
    return (teacher.ids.to("cpu", torch.int32), teacher.logprobs.to("cpu", torch.float16),
            teacher.tail.to("cpu", torch.float32))


def write(path: str | Path, ids: torch.Tensor, logprobs: torch.Tensor, tail: torch.Tensor, *, temperature: float,
          rows: torch.Tensor, teacher_digest: str, vocab_size: int) -> dict:
    """Write compact targets for token `rows` [N, L] and return the header. The caller has checked the targets
    (`save`, or batch by batch as they were taken); what is checked here is that they are these rows'."""
    n, positions = rows.shape[0], rows.shape[1] - 1
    if (ids.dtype != torch.int32 or logprobs.dtype != torch.float16 or tail.dtype != torch.float32 or ids.ndim != 3
            or tuple(ids.shape[:2]) != (n, positions) or logprobs.shape != ids.shape or tuple(tail.shape) != (n, positions)):
        raise ValueError(f"compact teacher targets for rows {list(rows.shape)} are int32 ids and FP16 logprobs "
                         f"[{n}, {positions}, K] and an fp32 tail [{n}, {positions}]")
    if int(ids.min()) < 0 or int(ids.max()) >= vocab_size:
        raise ValueError(f"teacher ids must be in the vocabulary of {vocab_size}")
    header = {"schema": SCHEMA, "temperature": float(temperature), "k": ids.shape[-1], "vocab_size": vocab_size,
              "teacher_digest": teacher_digest, "tokens_sha256": tokens_sha256(rows), "rows": list(rows.shape)}
    save_file({"ids": ids.contiguous(), "logprobs": logprobs.contiguous(), "tail": tail.contiguous()},
              str(path), metadata={"kiln_teacher": json.dumps(header, sort_keys=True)})
    return header


def save(path: str | Path, teacher: ks.Teacher, *, rows: torch.Tensor, teacher_digest: str, vocab_size: int) -> dict:
    """Check the targets for token `rows` [N, L] (targets [N, L − 1, K]), write them and return the header."""
    ks.check_teacher(rows_batch(rows, teacher), teacher.temperature)
    return write(path, *compact(teacher), temperature=teacher.temperature, rows=rows, teacher_digest=teacher_digest,
                 vocab_size=vocab_size)


def header(path: str | Path) -> dict:
    with safe_open(str(path), framework="pt") as f:
        raw = (f.metadata() or {}).get("kiln_teacher")
    if raw is None:
        raise ValueError(f"{path} is not a teacher sidecar: no kiln_teacher header")
    value = json.loads(raw)
    if value.get("schema") != SCHEMA:
        raise ValueError(f"unsupported teacher sidecar schema {value.get('schema')!r}; expected {SCHEMA}")
    return value


def _for(path: str | Path, rows: torch.Tensor, teacher_digest: str) -> dict:
    """A sidecar's header, if it is the sidecar of these token rows and this teacher."""
    value = header(path)
    if value["tokens_sha256"] != tokens_sha256(rows) or value["rows"] != list(rows.shape):
        raise ValueError("this teacher sidecar was taken on other token rows")
    if value["teacher_digest"] != teacher_digest:
        raise ValueError(f"this teacher sidecar is from teacher {value['teacher_digest'][:12]}, not "
                         f"{teacher_digest[:12]}")
    return value


class Stored:
    """A sidecar left on disk, checked like `load` against its rows and its teacher: the targets of the rows a batch
    asks for are read when it asks. A run over 24,000 rows of 1,024 positions otherwise held 19 GB of stored targets
    as 38 GB of decoded ones for its whole length.

    `path` is one sidecar for all the rows, or a folder of sidecars, each for the next rows of the rows file in the
    order of the files' names: targets made in pieces by several workers are used as they were written, since the
    pieces of a large set cannot be joined in memory. Every piece is checked as a sidecar is: its header's token
    hash must be the hash of exactly its rows, its teacher this teacher, and all pieces one K and one temperature;
    together they must cover every row once. A piece is opened when a batch first asks for one of its rows, and
    only `OPEN` of them are held open at a time."""

    OPEN = 64

    def __init__(self, path: str | Path, *, rows: torch.Tensor, teacher_digest: str):
        path = Path(path)
        self._positions = rows.shape[1] - 1
        self._open: dict[int, tuple] = {}  # piece -> (the opened file, its slices), oldest first
        self._closed = False
        if path.is_dir():
            files = sorted(p for p in path.iterdir() if p.suffix == ".safetensors")
            if not files:
                raise ValueError(f"{path} holds no teacher sidecar")
            self._files, self._starts, at, common = files, [], 0, None
            for file in files:
                count = header(file)["rows"][0]
                value = _for(file, rows[at:at + count], teacher_digest)
                kind = (float(value["temperature"]), int(value["k"]))
                if common not in (None, kind):
                    raise ValueError(f"{file} was taken at temperature and K {kind}, the pieces before it at {common}")
                common = kind
                self._starts.append(at)
                at += count
            if at != rows.shape[0]:
                raise ValueError(f"the sidecars in {path} are for {at} rows; the rows file holds {rows.shape[0]}")
            self._starts.append(at)
            self.temperature, self.k = common
        else:
            value = _for(path, rows, teacher_digest)
            self.temperature, self.k = float(value["temperature"]), int(value["k"])
            self._files, self._starts = [path], [0, rows.shape[0]]
            self._piece(0)  # one sidecar: its tensors are checked against its header now, as they always were

    def _piece(self, number: int) -> dict:
        """The slices of one sidecar, opened if it is not open; the piece opened longest ago is let go for it."""
        if self._closed:
            raise KeyError(f"the teacher sidecars are closed: {self._files[number]}")  # not opened again behind a run's back
        if number in self._open:
            self._open[number] = self._open.pop(number)  # the most recently used is last
            return self._open[number][1]
        opened = safe_open(str(self._files[number]), framework="pt")
        file = opened.__enter__()
        slices = {name: file.get_slice(name) for name in ("ids", "logprobs", "tail")}
        n = self._starts[number + 1] - self._starts[number]
        shapes = {name: list(s.get_shape()) for name, s in slices.items()}
        if shapes != {"ids": [n, self._positions, self.k], "logprobs": [n, self._positions, self.k], "tail": [n, self._positions]}:
            opened.__exit__(None, None, None)
            raise ValueError(f"teacher sidecar tensors do not match its header: {self._files[number]}")
        while len(self._open) >= self.OPEN:
            self._open.pop(next(iter(self._open)))[0].__exit__(None, None, None)
        self._open[number] = (opened, slices)
        return slices

    def close(self) -> None:
        """Let go of the files, for good. A run closes its sidecars when it ends, however it ends."""
        self._closed = True
        while self._open:
            self._open.popitem()[1][0].__exit__(None, None, None)

    def __enter__(self) -> "Stored":
        return self

    def __exit__(self, *error) -> None:
        self.close()

    def select(self, index: torch.Tensor, device="cpu") -> ks.Teacher:
        """The targets of rows `index`, in that order, decoded to long IDs and fp32 log-probabilities."""
        parts = {name: [] for name in ("ids", "logprobs", "tail")}
        for i in (int(i) for i in index):
            if not 0 <= i < self._starts[-1]:
                raise IndexError(f"row {i} of {self._starts[-1]}")
            number = bisect.bisect_right(self._starts, i) - 1
            slices, at = self._piece(number), i - self._starts[number]
            for name in parts:
                parts[name].append(slices[name][at:at + 1])
        ids, logprobs, tail = (torch.cat(parts[name]).to(device) for name in ("ids", "logprobs", "tail"))
        return ks.Teacher(ids.long(), logprobs.float(), tail, self.temperature)


def load(path: str | Path, *, rows: torch.Tensor, teacher_digest: str, select: torch.Tensor | None = None) -> ks.Teacher:
    """Read a sidecar for exactly these token rows and this teacher: the header's token hash and teacher digest must
    be theirs. `select` takes a subset of the rows, in that order (a batch). Decoded to long IDs and fp32
    log-probabilities here, at the boundary; the masses are checked when a step or a scorer uses them."""
    value = _for(path, rows, teacher_digest)
    with safe_open(str(path), framework="pt") as f:
        ids, logprobs, tail = f.get_tensor("ids"), f.get_tensor("logprobs"), f.get_tensor("tail")
    n, positions = rows.shape[0], rows.shape[1] - 1
    if (ids.dtype != torch.int32 or logprobs.dtype != torch.float16 or tail.dtype != torch.float32
            or tuple(ids.shape) != (n, positions, value["k"]) or logprobs.shape != ids.shape
            or tuple(tail.shape) != (n, positions)):
        raise ValueError("teacher sidecar tensors do not match its header")
    if select is not None:
        ids, logprobs, tail = ids[select], logprobs[select], tail[select]
    return ks.Teacher(ids.long(), logprobs.float(), tail, float(value["temperature"]))
