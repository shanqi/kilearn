"""Data: sample order as a pure function of (seed, global index); every drop counted (design §4.7)."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Iterator, Mapping, Sequence

if TYPE_CHECKING:
    import torch

    from kilearn.records import Policy
    from kilearn.signals import Batch

# torch and the batch are imported where an order is drawn or a batch is made, not here: a command line that imports
# the consent refusal or the streams' names to parse its arguments does not start torch.

__all__ = ["ConsentRefused", "DataExhausted", "DropLimitExceeded", "ShardStream", "TokenStream", "permutation"]


class DropLimitExceeded(RuntimeError):
    pass


class DataExhausted(RuntimeError):
    """The stream reached the end of its last epoch. Loud, so a run never cycles its data by accident."""


class ConsentRefused(ValueError):
    """A compiled set read outside the consent it was compiled under, with the code that names why."""

    def __init__(self, code: str, detail: str):
        self.code = code
        super().__init__(f"{code}: {detail}")


def permutation(n: int, seed: int, epoch: int) -> torch.Tensor:
    """The order of one epoch: a fresh permutation seeded by (seed, epoch)."""
    import torch

    g = torch.Generator().manual_seed(seed * 1_000_003 + epoch)  # explicit, not Python's hash()
    return torch.randperm(n, generator=g)


def order(n: int, seed: int, index: int) -> int:
    """Which example sits at `index` in the stream — the definition; TokenStream draws each epoch's permutation once."""
    epoch, pos = divmod(index, n)
    return int(permutation(n, seed, epoch)[pos])


@dataclass
class TokenStream:
    """Fixed-length next-token examples from token sequences.

    Resume state is `(position, drops)`: `start` resumes at a global index, and `drops` — every sequence refused, by
    reason — continues the run's drop budget when passed back. `epochs` bounds the stream: at the end of its last
    epoch it raises DataExhausted rather than cycling; None cycles forever, and a batch may straddle two epochs.
    Every batch is full: the sequences a bounded stream takes at its end that do not fill one are not trained, and
    are counted, in `unbatched` and in DataExhausted's message.
    """

    sequences: Sequence[Sequence[int]]
    seq_len: int
    batch_size: int
    seed: int
    start: int = 0
    max_drops: int = 0
    drops: Counter = field(default_factory=Counter)
    epochs: int | None = None

    def __post_init__(self) -> None:
        self.position = self.start
        self.unbatched = 0  # sequences taken at the end of a bounded stream that filled no batch, so never trained
        self._epoch: int | None = None
        self._permutation: torch.Tensor | None = None

    def _at(self, index: int) -> int:
        """order(index), with the epoch's permutation drawn once instead of once per example."""
        n = len(self.sequences)
        epoch, pos = divmod(index, n)
        if self.epochs is not None and epoch >= self.epochs:
            raise DataExhausted(f"the stream ends after {self.epochs} epoch(s) of {n} sequences, at index {index}")
        if epoch != self._epoch:
            self._epoch, self._permutation = epoch, permutation(n, self.seed, epoch)
        return int(self._permutation[pos])

    def _example(self, index: int) -> list[int] | None:
        seq = list(self.sequences[self._at(index)])
        if len(seq) < 2:
            reason = "too_short"
        elif len(seq) > self.seq_len + 1:
            reason = "too_long"
        else:
            return seq
        self.drops[reason] += 1
        if sum(self.drops.values()) > self.max_drops:
            raise DropLimitExceeded(f"dropped {dict(self.drops)} sequences, limit {self.max_drops}")
        return None

    def __iter__(self) -> Iterator[Batch]:
        return self

    def __next__(self) -> Batch:
        import torch

        from kilearn.signals import Batch

        rows: list[list[int]] = []
        while len(rows) < self.batch_size:
            try:
                ex = self._example(self.position)
            except DataExhausted as end:
                if not rows:
                    raise
                self.unbatched = len(rows)  # taken, and too few for a batch: counted, never trained
                raise DataExhausted(f"{end}; its last {len(rows)} sequence(s) do not fill a batch of "
                                    f"{self.batch_size} and are not trained") from None
            self.position += 1
            if ex is not None:
                rows.append(ex)
        width = self.seq_len + 1
        ids = torch.zeros(len(rows), width, dtype=torch.long)
        mask = torch.zeros(len(rows), width - 1, dtype=torch.bool)
        for i, seq in enumerate(rows):
            ids[i, : len(seq)] = torch.tensor(seq)
            mask[i, : len(seq) - 1] = True
        return Batch(input_ids=ids[:, :-1], labels=ids[:, 1:], loss_mask=mask)


@dataclass
class ShardStream:
    """Batches from a compiled set (spec F5).

    Order is a pure function of (seed, index) over the set's examples; resume state is `position` (the stream drops
    nothing: the compiler counted every drop); `epochs` bounds the stream, the end is loud, and its last batch may be
    short. The stored mask marks target tokens; the batch's `loss_mask` marks the
    positions that predict them, one earlier. `pack=True` is the caller's word that the architecture's record
    certifies segment isolation (G7): rows are then filled with whole examples and carry `segment_ids`. `slots` maps
    a person to a bank slot and emits `adapter_id`; a person without a slot is refused, never routed to the base.

    Consent is checked when the set is read, not only when it was compiled. `purpose` is the purpose
    the caller reads the set for, declared, never inferred: the split must have been selected under that purpose.
    `records`, the current records, must still make every record the split was compiled from usable for it at `now`
    (the clock when None) — a revocation, an expiry or a deletion since the compilation refuses the stream — and every
    batch is refused from the earliest end of a consent behind the split, recorded at compile time, so a run that
    outlives its consent stops there. Which records a purpose may use is decided by records.usable_for, not here,
    under `policy` (kilearn's default for None), which must be the policy the set was selected under: the recheck is the
    same decision taken again, never another one.
    """

    compiled_dir: Path
    batch_size: int
    seed: int
    start: int = 0
    epochs: int | None = None
    pack: bool = False
    slots: Mapping[str, int] | None = None
    evaluation: bool = False  # read the evaluation shards instead of the training ones
    model_manifest: Mapping | None = None  # the artifact to be trained: its codec must be the compiled set's
    records: Sequence[dict] | None = None  # the current records, against which consent is checked again
    now: datetime | None = None  # when the set is read; None reads the clock, at construction and at every batch
    purpose: str | None = None  # the purpose the caller reads the set for; required
    policy: Policy | None = None  # a records.Policy: the one the set was selected under; None is kilearn's default policy

    def __post_init__(self) -> None:
        from kilearn import compile as kc
        from kilearn import records as kr

        self.compiled_dir = Path(self.compiled_dir)
        self.manifest = kc.read(self.compiled_dir)
        split = "evaluation" if self.evaluation else "training"
        selected_for = self.manifest["selection"]["purposes"][split]
        if self.purpose != selected_for:  # declared, never inferred: unchecked, a set selected for retrieval trained a model
            raise ConsentRefused("consent.purpose", f"the {split} split was selected for {selected_for!r} and is read "
                                                    f"for {self.purpose!r}: declare the purpose it is read for "
                                                    "(purpose=...), and compile a set for that purpose")
        policy = kr.as_policy(self.policy)
        recorded = self.manifest["selection"].get("policy")  # absent: selected under kilearn's default policy
        if recorded != (None if policy == kr.DEFAULT_POLICY else policy.describe()):
            raise ConsentRefused("consent.policy", f"the set was selected under the policy "
                                                   f"{(recorded or kr.DEFAULT_POLICY.identity)['name']!r} and is read under "
                                                   f"{policy.name!r}: read it under the policy it was selected under")
        purpose = self.purpose
        ends = self.manifest["selection"]["valid_until"][split]
        self._valid_until = datetime.fromisoformat(ends) if ends is not None else None
        when = self._clock()
        if self.records is None:
            raise ConsentRefused("consent.unchecked", "pass the current records (records=...): a compiled set is read "
                                                      "only while the consent it was compiled under still holds")
        self._check_consent(when)
        usable = {r["id"] for r in kr.usable_for(list(self.records), purpose, when, policy=policy)[0]}
        lost = sorted(set(kc.selection_ids(self.compiled_dir, self.manifest, split)) - usable)
        if lost:
            raise ConsentRefused("consent.lost", f"{len(lost)} records this {split} split was compiled from are no "
                                                 f"longer usable for {purpose!r} at {when.isoformat()} (revoked, "
                                                 f"expired or deleted), e.g. {lost[:3]}: recompile from the current records")
        if self.model_manifest is not None:
            for key in ("tokenizer_sha256", "chat_codec_sha256"):
                recorded = self.model_manifest.get(key)
                if recorded is not None and recorded != self.manifest["codec"][key]:
                    raise ValueError(f"codec.mismatch: the artifact was trained with {key} {recorded[:12]}, the compiled set "
                                     f"with {self.manifest['codec'][key][:12]}; a model is trained with its own tokenizer")
        self._shards = self.manifest["evaluation"]["shards"] if self.evaluation else self.manifest["shards"]
        self._first_row = []
        total = 0
        for shard in self._shards:
            self._first_row.append(total)
            total += shard["examples"]
        self.n = total
        if self.n == 0:
            raise ValueError("the compiled set has no examples in this split")
        if type(self.batch_size) is not int or self.batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        self.seq_len = self.manifest["compiler"]["seq_len"]
        self.position = self.start
        self._epoch: int | None = None
        self._permutation: torch.Tensor | None = None
        self._loaded: tuple[int | None, dict, list] = (None, {}, [])

    def _clock(self) -> datetime:
        return self.now if self.now is not None else datetime.now(timezone.utc)

    def _check_consent(self, when: datetime) -> None:
        if self._valid_until is not None and when >= self._valid_until:
            raise ConsentRefused("consent.expired", f"a consent behind this set ends at {self._valid_until.isoformat()}, "
                                                    f"and it is read at {when.isoformat()}: recompile from the current records")

    def _at(self, index: int) -> int:
        epoch, pos = divmod(index, self.n)
        if self.epochs is not None and epoch >= self.epochs:
            raise DataExhausted(f"the stream ends after {self.epochs} epoch(s) of {self.n} examples, at index {index}")
        if epoch != self._epoch:
            self._epoch, self._permutation = epoch, permutation(self.n, self.seed, epoch)
        return int(self._permutation[pos])

    def _row(self, row: int) -> tuple[list[int], list[bool], str]:
        from safetensors.torch import load_file

        import json

        shard = max(i for i, first in enumerate(self._first_row) if first <= row)
        if self._loaded[0] != shard:
            tensors = load_file(str(self.compiled_dir / self._shards[shard]["file"]))
            sidecar = json.loads((self.compiled_dir / self._shards[shard]["file"].replace(".safetensors", ".json"))
                                 .read_text(encoding="utf-8"))
            self._loaded = (shard, tensors, sidecar)
        _, tensors, sidecar = self._loaded
        r = row - self._first_row[shard]
        n = int(tensors["lengths"][r])
        return tensors["input_ids"][r, :n].tolist(), tensors["loss_mask"][r, :n].tolist(), sidecar[r]["person"]

    def _slot(self, person: str) -> int:
        if self.slots is None:
            return 0
        if person not in self.slots:
            raise KeyError(f"person {person!r} has no bank slot; refusing to route them to the bare base")
        return int(self.slots[person])

    def __iter__(self) -> Iterator[Batch]:
        return self

    def __next__(self) -> Batch:
        import torch

        from kilearn.signals import Batch

        self._check_consent(self._clock())  # a run that outlives its consent stops at the next batch
        rows: list[list[tuple[list[int], list[bool], int]]] = []  # per row: the examples packed into it
        while True:
            if not self.pack and len(rows) == self.batch_size:
                break
            try:
                ids, mask, person = self._row(self._at(self.position))  # peeked: consumed only once placed
            except DataExhausted:
                if rows:
                    break  # the last batch of a bounded stream may be short; the next call is the loud end
                raise
            slot = self._slot(person)
            if self.pack and rows and sum(len(e[0]) for e in rows[-1]) + len(ids) <= self.seq_len:
                rows[-1].append((ids, mask, slot))
            elif len(rows) < self.batch_size:
                rows.append([(ids, mask, slot)])
            else:
                break  # this example opens the next batch
            self.position += 1
        width = max(sum(len(e[0]) for e in row) for row in rows)
        ids = torch.zeros(len(rows), width, dtype=torch.long)
        target = torch.zeros(len(rows), width, dtype=torch.bool)
        segments = torch.full((len(rows), width), 0, dtype=torch.long)
        routing = torch.zeros(len(rows), width, dtype=torch.long)
        for i, row in enumerate(rows):
            at = 0
            for k, (e_ids, e_mask, slot) in enumerate(row):
                ids[i, at: at + len(e_ids)] = torch.tensor(e_ids, dtype=torch.long)
                target[i, at: at + len(e_ids)] = torch.tensor(e_mask, dtype=torch.bool)
                segments[i, at: at + len(e_ids)] = k
                routing[i, at: at + len(e_ids)] = slot
                at += len(e_ids)
            segments[i, at:] = len(row)  # padding is its own segment; it carries no loss and routes to the base
        fields = {}
        if self.pack:
            fields["segment_ids"] = segments[:, :-1]
        if self.slots is not None:
            fields["adapter_id"] = routing[:, :-1] if self.pack else routing[:, 0]
        return Batch(input_ids=ids[:, :-1], labels=ids[:, 1:], loss_mask=target[:, 1:], fields=fields)
