"""Streams of kilearn batches over a compiled set.

Order is a pure function of (seed, index) — kilearn's `permutation(n, seed, epoch)` — so a run resumes by position and
two runs with one seed see the same examples in the same order. The stored mask marks target tokens; the batch's
`loss_mask` marks the positions that predict them, one earlier. Rows pad to the batch's longest; padding carries no
loss and its labels are 0 (a valid token id, as kilearn requires; only the mask decides what counts). The end of a
bounded stream is loud (kilearn's `DataExhausted`).

Length grouping keeps all of that: a block of consecutive positions is sorted by length and cut into batches, and
the batches are handed out in a seeded order of their own, so a batch pads little and the loss curve carries no
length cycle. The block and the order are pure functions of (seed, block start), so a grouped stream resumes by
position like a plain one.

A step is some batches of the stream. `Stream.step` draws them, and with a positions budget packs the step's rows
again into forward passes that fit it (`pack`): the fewest for a backend that runs one pass at a time, and for one
that runs several at once, even passes in a multiple of that number. Which rows a step holds does not change, only
which forward passes carry them.

A pair set (`PairStream`) holds two rows for each example: a chosen reply and a rejected one to the same
prompt. The stream's unit is the pair: both rows always share a forward pass, chosen then rejected, and the batch
field `pair_role` marks them, which is what a signal that compares the two needs (`kilearn_run.signals`).

A soft set (`SoftStream`, `data/soft.py`) holds, for each target token, the teacher's candidates and
their probabilities. A training row becomes one batch row for each rank of candidate it has: the same input tokens,
that rank's candidate as the label and its probability in the batch field `soft_weight`. Evaluation reads the set as
a plain one: the teacher's written answer, hard labels.
"""

from __future__ import annotations

import itertools
import json
from datetime import datetime
from pathlib import Path
from typing import Iterator, Mapping, Sequence

import torch
from kilearn.data import DataExhausted, permutation
from kilearn.signals import Batch
from kilearn_run.device.passes import spread

from kilearn_run.data import checks, compiled

__all__ = ["PAIR_ROLE", "PairStream", "SOFT_WEIGHT", "SoftStream", "Stream", "collate", "shuffled_labels"]


PAIR_ROLE = "pair_role"  # batch field: +1 at one position of a chosen row, -1 at one of a rejected row, else 0


SOFT_WEIGHT = "soft_weight"  # batch field: the teacher's probability of the row's label at each loss position, else 0


class SoftIds(list):
    """A row's token ids that carry the teacher's candidates in `soft`: for each target token in order,
    [[token id, probability], ...], the row's own token first. A list, so length grouping and packing treat the
    example as one row; `collate` writes a row for each rank of candidate."""

    soft: list


class PairIds(list):
    """A chosen row's token ids that carry the rejected row of their pair in `alt` (ids, target mask). A list, so
    length grouping and packing treat a pair as its chosen row; `collate` writes both rows."""

    alt: tuple[list[int], list[bool]]


class Stream:
    """Batches from one split of a compiled set, in a seeded order, resumable by position.

    A project's read checks (`kilearn_run.data.checks`) run on a set they apply to when the stream is made and again
    before every batch: a set compiled from people's records, say, read only while their consent holds. `records`
    (the current records, when the caller has them) and `now` (the clock when None) are passed to them. A set no
    check applies to is read as it is."""

    rows_per_unit = 1  # batch rows for each row the stream hands out; two in a pair stream

    @staticmethod
    def _width(row) -> int:
        """How wide a batch this row makes."""
        return len(row[0])

    def __init__(self, set_dir: str | Path, *, split: str, batch_size: int, seed: int, start: int = 0,
                 epochs: int | None = None, seq_len: int | None = None, model_manifest: Mapping | None = None,
                 manifest: Mapping | None = None, length_grouping: bool = False, grouping_batches: int = 16,
                 records: Sequence[dict] | None = None, now: datetime | None = None):
        self.set_dir = Path(set_dir)
        self.manifest = manifest or compiled.read(self.set_dir)
        compiled.codec_matches(self.manifest, model_manifest)
        if split not in self.manifest["splits"]:
            raise compiled.DatasetError("dataset.split", f"no split {split!r}; have {sorted(self.manifest['splits'])}")
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        self.split, self.batch_size, self.seed, self.epochs, self.seq_len = split, batch_size, seed, epochs, seq_len
        self._shards = self.manifest["splits"][split]["shards"]
        self._first_row, total = [], 0
        for shard in self._shards:
            self._first_row.append(total)
            total += shard["examples"]
        self.n = total
        if self.n == 0:
            raise compiled.DatasetError("dataset.empty", f"split {split!r} has no examples")
        self._now = now
        self._checks = checks.start(self.set_dir, self.manifest, split, records=records, now=now)
        self.length_grouping, self.grouping_batches = length_grouping, grouping_batches
        if type(grouping_batches) is not int or grouping_batches < 1:
            raise ValueError("grouping_batches must be a positive integer")
        self._grouped: list[list] = []  # the batches still to hand out from the current block
        self.position = start
        self._epoch: int | None = None
        self._permutation: torch.Tensor | None = None
        self._loaded: tuple[int | None, dict, list] = (None, {}, [])

    @property
    def epoch(self) -> int:
        return self.position // self.n

    def _at(self, index: int) -> int:
        epoch, pos = divmod(index, self.n)
        if self.epochs is not None and epoch >= self.epochs:
            raise DataExhausted(f"the stream ends after {self.epochs} epoch(s) of {self.n} examples, at index {index}")
        if epoch != self._epoch:
            self._epoch, self._permutation = epoch, permutation(self.n, self.seed, epoch)
        return int(self._permutation[pos])

    def row(self, row: int) -> tuple[list[int], list[bool], dict]:
        shard = max(i for i, first in enumerate(self._first_row) if first <= row)
        if self._loaded[0] != shard:
            tensors, meta = compiled.load_shard(self.set_dir, self._shards[shard])
            self._loaded = (shard, tensors, meta)
        _, tensors, meta = self._loaded
        r = row - self._first_row[shard]
        n = int(tensors["lengths"][r])
        return tensors["input_ids"][r, :n].tolist(), tensors["target_mask"][r, :n].tolist(), meta[r]

    def __iter__(self) -> Iterator[Batch]:
        return self

    def __next__(self) -> Batch:
        return collate(self._next_rows(), seq_len=self.seq_len)

    def step(self, micro_batches: int, *, positions: int | None = None, passes: int = 1) -> list[Batch]:
        """The batches of one optimizer step: the next `micro_batches` batches of the stream, or, under a
        `positions` budget, the same rows packed into batches of at most that many padded positions, for a backend
        that runs `passes` of them at once (`pack`)."""
        drawn = [self._next_rows() for _ in range(micro_batches)]
        if positions is None:
            return [collate(rows, seq_len=self.seq_len) for rows in drawn]
        return pack([row for rows in drawn for row in rows], positions=max(positions // self.rows_per_unit, 1),
                    seq_len=self.seq_len, passes=passes, width=self._width)

    def _next_rows(self) -> list[tuple[list[int], list[bool]]]:
        if self._checks:  # a run that outlives what a check allows stops at its next batch
            checks.before_batch(self._checks, self._now)
        if self.length_grouping:
            return self._next_grouped()
        rows = []
        while len(rows) < self.batch_size:
            try:
                rows.append(self.row(self._at(self.position)))
            except DataExhausted:
                if rows:
                    break
                raise
            self.position += 1
        return [(ids, mask) for ids, mask, _ in rows]

    def _next_grouped(self) -> list[tuple[list[int], list[bool]]]:
        """Length grouping: the block of `batch_size * grouping_batches` positions that holds `position` is read in
        the seeded order, sorted by length and cut into batches, so rows in a batch pad little. The batches are then
        handed out in a seeded order of their own: sorted order would make the loss a function of the step within
        a block (long examples first), which a trend test reads as a slope. The run's very first batch is its
        block's longest, so a recipe that does not fit the device is likely to fail at step 0 rather than late.
        `position` counts the examples handed out, and a stream started mid-block rebuilds the block and skips
        what was already delivered, so a resume loses and repeats nothing."""
        if not self._grouped:
            size = self.batch_size * self.grouping_batches
            start = (self.position // size) * size
            block = []
            for index in range(start, start + size):
                try:
                    block.append(self.row(self._at(index)))
                except DataExhausted:
                    break
            delivered = self.position - start
            if delivered >= len(block):
                raise DataExhausted(f"the stream ends after {self.epochs} epoch(s) of {self.n} examples, at index "
                                    f"{self.position}")
            block.sort(key=lambda r: len(r[0]), reverse=True)
            batches = [block[k:k + self.batch_size] for k in range(0, len(block), self.batch_size)]
            g = torch.Generator().manual_seed(self.seed * 1_000_003 + start + 1)
            order = torch.randperm(len(batches), generator=g).tolist()
            if start == 0:
                order.remove(0)
                order.insert(0, 0)
            batches = [batches[i] for i in order]
            while delivered > 0 and batches:
                delivered -= len(batches.pop(0))
            if delivered != 0:
                raise ValueError(f"position {self.position} is not at a batch boundary of its length-grouped block; "
                                 "resume with the batch size the stream was read with")
            self._grouped = batches
        rows = self._grouped.pop(0)
        self.position += len(rows)
        return [(ids, mask) for ids, mask, _ in rows]

    def fixed(self, n: int, *, positions: int | None = None, draw: Mapping | None = None) -> list[Batch]:
        """`n` examples of the split, as batches: the same items at every evaluation. They are the first `n`, or with
        `draw` ({"by": a meta key, "seed"}) a draw stratified by that key (`compiled.draw`), so a held-out split
        sorted by id is not read from its first stratum only. Without a `positions` budget they are in canonical
        order, `batch_size` rows a batch. With one they are packed as a step's rows are (`pack`), so an evaluation
        holds no more padded positions at a time than a training pass: 32 rows padded to a 940-token row is 19 times
        a 1600-position budget, enough to run a 27B recipe out of memory in an evaluation. `fixed_order` says which
        item each row is."""
        order = self.fixed_order(n, positions=positions, draw=draw)
        rows = [self.row(r)[:2] for r in order]
        if positions is not None:
            return pack(rows, positions=max(positions // self.rows_per_unit, 1), seq_len=self.seq_len,
                        width=self._width)
        return [collate(rows[i:i + self.batch_size], seq_len=self.seq_len)
                for i in range(0, len(rows), self.batch_size)]

    def fixed_order(self, n: int, *, positions: int | None = None, draw: Mapping | None = None) -> list[int]:
        """The item each row of `fixed(n, positions=positions, draw=draw)` is, batch after batch: canonical order,
        or under a budget longest first, as `pack` takes them."""
        if n < 1:
            raise ValueError("n must be positive")
        order = list(range(min(n, self.n))) if draw is None else \
            self.drawn(self.set_dir, self.manifest, self.split, n, draw)[0]
        if positions is not None:
            order.sort(key=lambda r: self._width(self.row(r)), reverse=True)  # stable, as the sort in `pack`
        return order

    @classmethod
    def drawn(cls, set_dir: str | Path, manifest: Mapping, split: str, n: int, draw: Mapping) -> tuple[list[int], dict]:
        """Which `n` units of a split a draw ({"by", "seed"}) takes, in canonical order, and its record: `compiled.draw`
        over the units' meta records, read from the sidecars. A class method, so a runner refuses a draw by a key the
        set lacks (`draw.by`) before its model loads."""
        return compiled.draw(cls._unit_metas(set_dir, manifest, split), n, by=draw["by"], seed=draw["seed"])

    @staticmethod
    def _unit_metas(set_dir: str | Path, manifest: Mapping, split: str) -> list[dict]:
        return compiled.metas_of(set_dir, manifest, split)


class PairStream(Stream):
    """A stream over a pair set: the split's rows 2u and 2u+1 are pair u's chosen and rejected reply (their sidecar
    records say `role` and `pair`, checked here for the whole split). A batch size, a position and an epoch count
    pairs. Each pair becomes two adjacent batch rows, so a positions budget holds half as many pairs as rows."""

    rows_per_unit = 2

    def __init__(self, set_dir: str | Path, **kwargs):
        super().__init__(set_dir, **kwargs)
        for shard in self._shards:
            meta = json.loads((self.set_dir / shard["sidecar"]["file"]).read_text(encoding="utf-8"))
            ok = len(meta) % 2 == 0 and all(
                c.get("role") == "chosen" and r.get("role") == "rejected" and c.get("pair") is not None
                and c.get("pair") == r.get("pair") for c, r in zip(meta[0::2], meta[1::2]))
            if not ok:
                raise compiled.DatasetError("dataset.pairs", f"{shard['file']} is not chosen and rejected rows two "
                                                             "by two; compile it with kilearn_run.data.pairs")
        self.n //= 2

    @staticmethod
    def _width(row) -> int:
        return max(len(row[0]), len(row[0].alt[0]))

    @staticmethod
    def _unit_metas(set_dir: str | Path, manifest: Mapping, split: str) -> list[dict]:
        return compiled.metas_of(set_dir, manifest, split)[0::2]  # a pair is drawn by its chosen row's record

    def row(self, row: int) -> tuple[list[int], list[bool], dict]:
        ids, mask, meta = super().row(2 * row)
        other_ids, other_mask, _ = super().row(2 * row + 1)
        ids = PairIds(ids)
        ids.alt = (other_ids, other_mask)
        return ids, mask, meta


class SoftStream(Stream):
    """A stream over a soft set (`data/soft.py`). A batch size, a position and an epoch count examples. A step's
    batch holds up to `rows_per_unit` rows for each example, one for each rank of the teacher's candidates, so a
    positions budget holds that many times fewer examples. `fixed` (evaluation) hands the examples out plain."""

    def __init__(self, set_dir: str | Path, **kwargs):
        super().__init__(set_dir, **kwargs)
        record = self.manifest["source"].get("soft")
        if not isinstance(record, Mapping) or type(record.get("rows")) is not int or record["rows"] < 1:
            raise compiled.DatasetError("dataset.soft", "not a soft set; compile it with kilearn_run.data.soft")
        self.rows_per_unit = record["rows"]

    def row(self, row: int) -> tuple[list[int], list[bool], dict]:
        ids, mask, meta = super().row(row)
        soft = meta.get("soft")
        if not isinstance(soft, list) or len(soft) != sum(mask) or any(len(s) > self.rows_per_unit for s in soft):
            raise compiled.DatasetError("dataset.soft", f"{meta.get('id')}: its candidates do not fit its target "
                                                        "tokens or the set's rows")
        ids = SoftIds(ids)
        ids.soft = soft
        return ids, mask, meta

    def fixed(self, n: int, *, positions: int | None = None, draw: Mapping | None = None) -> list[Batch]:
        order = self.fixed_order(n, positions=positions, draw=draw)
        rows = [Stream.row(self, r)[:2] for r in order]
        if positions is not None:
            return pack(rows, positions=positions, seq_len=self.seq_len)
        return [collate(rows[i:i + self.batch_size], seq_len=self.seq_len)
                for i in range(0, len(rows), self.batch_size)]


def collate(rows: list[tuple[list[int], list[bool]]], *, seq_len: int | None = None) -> Batch:
    """Rows → one kilearn Batch: pad to the longest, shift targets to the predicting position."""
    if not rows:
        raise ValueError("a batch needs at least one row")
    if isinstance(rows[0][0], PairIds):
        return _collate_pairs(rows, seq_len=seq_len)
    if isinstance(rows[0][0], SoftIds):
        return _collate_soft(rows, seq_len=seq_len)
    width = max(len(ids) for ids, _ in rows)
    if seq_len is not None and width > seq_len:
        raise ValueError(f"an example of {width} tokens exceeds the recipe's seq_len {seq_len}; the compiled set "
                         "admits longer examples than this run does — compile at this seq_len or raise it")
    ids = torch.zeros(len(rows), width, dtype=torch.long)
    target = torch.zeros(len(rows), width, dtype=torch.bool)
    for i, (e_ids, e_mask) in enumerate(rows):
        ids[i, : len(e_ids)] = torch.tensor(e_ids, dtype=torch.long)
        target[i, : len(e_ids)] = torch.tensor(e_mask, dtype=torch.bool)
    return Batch(input_ids=ids[:, :-1], labels=ids[:, 1:], loss_mask=target[:, 1:])


def _collate_pairs(rows: list[tuple[PairIds, list[bool]]], *, seq_len: int | None = None) -> Batch:
    """Pairs → one Batch of twice as many rows, chosen then rejected, with `pair_role` at each row's first loss
    position: +1 on a chosen row, -1 on a rejected one."""
    flat = []
    for ids, mask in rows:
        flat += [(list(ids), mask), ids.alt]
    batch = collate(flat, seq_len=seq_len)
    if not bool(batch.loss_mask.any(dim=1).all()):
        raise ValueError("a row of a pair has no position that predicts its reply")
    role = torch.zeros(batch.labels.shape, dtype=torch.float32)
    first = batch.loss_mask.int().argmax(dim=1)
    role[torch.arange(len(flat)), first] = torch.tensor([1.0, -1.0]).repeat(len(rows))
    return Batch(batch.input_ids, batch.labels, batch.loss_mask, {PAIR_ROLE: role})


def _collate_soft(rows: list[tuple[SoftIds, list[bool]]], *, seq_len: int | None = None) -> Batch:
    """Soft examples → one Batch with a row for each rank of candidate an example has. Rank 0 is the example as
    written; a later rank repeats its input tokens and, where a target token has a candidate of that rank, takes that
    candidate as the label. `soft_weight` is the candidate's probability there and 0 elsewhere, so over an example's
    rows the weights of a position sum to one."""
    flat, plan = [], []
    for ids, mask in rows:
        targets = [t for t, m in enumerate(mask) if m]
        if len(ids.soft) != len(targets) or any(not s or s[0][0] != ids[t] for s, t in zip(ids.soft, targets)):
            raise ValueError("a soft row's candidates must be one list a target token, the row's own token first")
        for rank in range(max(len(s) for s in ids.soft)):
            flat.append((list(ids), mask))
            plan.append((targets, ids.soft, rank))
    batch = collate(flat, seq_len=seq_len)
    labels = batch.labels.clone()
    weight = torch.zeros(batch.labels.shape, dtype=torch.float32)
    for r, (targets, soft, rank) in enumerate(plan):
        for t, candidates in zip(targets, soft):
            if rank < len(candidates):
                labels[r, t - 1] = int(candidates[rank][0])  # the position that predicts token t is t - 1
                weight[r, t - 1] = float(candidates[rank][1])
    return Batch(batch.input_ids, labels, batch.loss_mask, {SOFT_WEIGHT: weight})


def _cuts(lengths: list[int], cap: int) -> list[int]:
    """How many rows each batch takes when rows of these lengths, longest first, fill batches of at most `cap`
    padded positions in order. A row wider than the cap is a batch of its own."""
    sizes, i = [], 0
    while i < len(lengths):
        fit = min(max(1, cap // max(lengths[i], 1)), len(lengths) - i)
        sizes.append(fit)
        i += fit
    return sizes


def _heaviest(lengths: list[int], cuts: list[int], shares: int) -> int:
    """The most padded positions any one of `shares` devices runs when these batches are spread over them."""
    starts = [sum(cuts[:k]) for k in range(len(cuts))]
    sizes = [n * max(lengths[at] - 1, 0) for at, n in zip(starts, cuts)]  # a batch holds one token fewer per row
    return max(sum(sizes[i] for i in share) for share in spread(sizes, shares))


def pack(rows: list[tuple[list[int], list[bool]]], *, positions: int, seq_len: int | None = None,
         passes: int = 1, width=None) -> list[Batch]:
    """Rows → batches of at most `positions` padded positions (rows x the batch's longest row) each.
    Longest first: a batch opens with the longest row left, which sets its width, and takes the next longest while
    they fit, so the shortest rows are left for the batches that can hold the most of them. A row wider than the
    budget is a batch of its own. kilearn normalises a step's loss over the whole step, so the gradient does not
    depend on the packing.

    `passes` is how many forward passes the backend runs at once. One: the fewest batches, each filled to the
    budget, since a device that runs them in turn pays for every launch. Several: the step lasts as long as its
    heaviest share (`spread`), so the budget is a ceiling and even batches are tried: their number is the fewest
    the budget allows, rounded up to a multiple of `passes` (every replica runs as many as every other), and their
    size is the smallest that holds the rows in that many. They are taken when their heaviest share is lighter
    than the fewest batches' is, which a step of few rows does not promise. On eight replicas a ninth pass at the
    budget made one replica run two and cost a quarter of the step; a larger budget alone left replicas idle
    behind fewer, larger passes (MATH, 2026-11-10: mean step 0.64 s and 0.76 s against a median of 0.50 s)."""
    if type(positions) is not int or positions < 1:
        raise ValueError("positions must be a positive integer")
    if type(passes) is not int or passes < 1:
        raise ValueError("passes must be a positive integer")
    width = width or (lambda r: len(r[0]))  # a pair stream's rows are as wide as the wider of their two
    left = sorted(rows, key=width, reverse=True)  # stable: equal lengths keep the order they came in
    lengths = [width(r) for r in left]
    cuts = _cuts(lengths, positions)
    if passes > 1 and lengths:
        most = -(-len(cuts) // passes) * passes
        low, cap = 1, positions
        while low < cap:  # the smallest size that needs no more batches: their count never grows with the size
            middle = (low + cap) // 2
            if len(_cuts(lengths, middle)) <= most:
                cap = middle
            else:
                low = middle + 1
        even = _cuts(lengths, cap)
        if _heaviest(lengths, even, passes) < _heaviest(lengths, cuts, passes):
            cuts = even
    batches, at = [], 0
    for size in cuts:
        batches.append(collate(left[at:at + size], seq_len=seq_len))
        at += size
    return batches


def shuffled_labels(batch: Batch, *, seed: int, step: int) -> Batch:
    """The negative control: the labels at every loss position of the batch are permuted among themselves, across
    rows, so the targets keep their marginal distribution and lose their relation to the inputs. Within a row would
    not do: a task whose answer is a rearrangement of its prompt would keep its bag of words. Deterministic per
    (seed, step)."""
    g = torch.Generator().manual_seed(seed * 1_000_003 + step)
    labels = batch.labels.clone()
    mask = batch.loss_mask
    pool = labels[mask]
    if pool.numel() > 1:
        labels[mask] = pool[torch.randperm(pool.numel(), generator=g)]
    return Batch(batch.input_ids, labels, batch.loss_mask, dict(batch.fields))


def take(stream: Iterator[Batch], n: int) -> list[Batch]:
    return list(itertools.islice(stream, n))
