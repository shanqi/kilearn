"""Recipes: a training run as data (run/README.md, "Recipes").

A recipe is YAML, validated into frozen dataclasses. There is no default for a required field and no unknown key:
a misspelt field is refused by name rather than ignored, and a recipe that leaves a decision out is refused rather
than completed with a guess. The resolved recipe's canonical JSON digest identifies the experiment. Fields added later may
be left out: `run_options` (how the run uses its device), `params.ranks` and `params.init`, `beta` and `ce`, which only
the pair signal takes, `smoothing`, `avoid` and `avoid_floor`, which only the closed_set signal takes, a signal's
`coefficient`, and `eval.draw`; the absence of each is what a recipe did before it existed.

The signal kinds a recipe may name are a registry: `ce`, `pair`, `soft` and `closed_set` are built in, and a project that trains
another kind through its own loop registers it (`register_signal_kind`). A registered kind is a name like the rest:
it is checked and recorded, and the recipe's digest is what it would be had the kind been built in.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Mapping

import yaml

from kilearn_run.hashing import sha256_json

__all__ = ["BatchSpec", "CheckpointSpec", "EvalSpec", "OptimizerSpec", "ParamsSpec", "RankSpec", "Recipe",
           "RecipeError", "SIGNAL_KINDS", "ScheduleSpec", "SignalSpec", "from_dict", "from_record", "load",
           "register_signal_kind", "resolved", "signal_kinds", "trains_on", "with_overrides"]


PRECISIONS = ("fp32", "bf16", "bf16-narrow")  # bf16-narrow: kilearn's bf16 with the fp32 islands narrowed (kilearn params.CONTRACTS)
BASE_DTYPES = ("fp32", "bf16")
ADMISSIONS = ("strict", "experimental")
PARAMS_KINDS = ("full", "subset", "lora")
# pair: chosen over rejected replies, on a pair set; soft: a teacher's probabilities, on a soft set; closed_set: a
# cross-entropy over each position's candidate tokens (kilearn.signals.ClosedSet), on rows that list them
_SIGNAL_KINDS: dict[str, str] = {"ce": "kilearn-run", "pair": "kilearn-run", "soft": "kilearn-run",
                                 "closed_set": "kilearn-run"}  # kind → who added it
SIGNAL_KINDS = tuple(_SIGNAL_KINDS)  # the kinds a recipe may name now, built in and registered
OPTIMIZER_KINDS = ("adamw",)
SCHEDULE_KINDS = ("constant", "linear", "cosine")
CONTROLS = ("shuffled_labels",)
BACKENDS = ("torch:cpu", "torch:mps", "torch:cuda", "mlx")  # torch:cuda may carry an index: torch:cuda:3


class RecipeError(ValueError):
    """A refusal, naming the field and the rule it broke."""


_TRAINS_ON: dict[str, str] = {  # kind → what it trains on, said when the runner is given it
    "closed_set": "rows whose teacher lists each loss position's candidate tokens, built by a project's own loop"}


def register_signal_kind(name: str, *, by: str, trains_on: str | None = None) -> None:
    """Let recipes name the signal kind `name`, trained by the project `by` through its own loop (the runner trains
    the kinds it knows). `trains_on` says what the kind trains on, in the runner's refusal of a recipe that gives it
    a compiled set. Registering a kind again for the same project changes nothing; a kind that is built in or
    registered by another project is refused, so one name has one meaning in a process."""
    global SIGNAL_KINDS
    if not isinstance(name, str) or not name or not name.isascii() or not name.replace("_", "").isalnum():
        raise ValueError(f"a signal kind is a nonempty name of letters, digits and underscores, got {name!r}")
    if not isinstance(by, str) or not by:
        raise ValueError("register_signal_kind needs `by`, the project that trains the kind")
    held = _SIGNAL_KINDS.get(name)
    if held is not None and held != by:
        raise ValueError(f"signal kind {name!r} is already {'built in' if held == 'kilearn-run' else 'registered by ' + held}")
    _SIGNAL_KINDS[name] = by
    if trains_on:
        _TRAINS_ON[name] = trains_on
    SIGNAL_KINDS = tuple(_SIGNAL_KINDS)


def trains_on(kind: str) -> str | None:
    """What a registered signal kind trains on, as its registrant said it, or None."""
    return _TRAINS_ON.get(kind)


def signal_kinds() -> dict[str, str]:
    """Every signal kind a recipe may name now, with who added it (`kilearn-run` for the built-in ones)."""
    return dict(_SIGNAL_KINDS)


def _positive_finite(value: Any, field: str, *, integer: bool = False, allow_none: bool = False) -> None:
    if value is None and allow_none:
        return
    if integer:
        if type(value) is not int or value < 1:
            raise RecipeError(f"{field} must be a positive integer, got {value!r}")
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise RecipeError(f"{field} must be a positive finite number, got {value!r}")


def _nonnegative_int(value: Any, field: str) -> None:
    if type(value) is not int or value < 0:
        raise RecipeError(f"{field} must be a nonnegative integer, got {value!r}")


def _one_of(value: Any, choices: tuple[str, ...], field: str) -> None:
    if value not in choices:
        raise RecipeError(f"{field} must be one of {list(choices)}, got {value!r}")


def _build(cls, data: Any, field: str):
    """A dataclass from a mapping: every field present, no field unknown. The one field that may be left out is
    one the dataclass gives a default: something added since recipes were first written (`params.ranks`), whose
    absence means what it meant before, so the recipes and digests of earlier runs stay what they were."""
    if not isinstance(data, Mapping):
        raise RecipeError(f"{field} must be a mapping, got {type(data).__name__}")
    names = {f.name for f in fields(cls)}
    unknown = sorted(set(data) - names)
    if unknown:
        raise RecipeError(f"{field} has unknown keys {unknown}; known: {sorted(names)}")
    optional = {f.name for f in fields(cls) if f.default is not dataclasses.MISSING}
    missing = sorted(names - optional - set(data))
    if missing:
        raise RecipeError(f"{field} is missing {missing}; a recipe declares every field, there are no defaults")
    return cls(**{k: data[k] for k in names if k in data})


def _layers(value: Any, field: str) -> tuple[int, ...]:
    """Block numbers from a recipe's list: a number, or a run of them written "0-7" (both ends included)."""
    if not isinstance(value, (list, tuple)) or not value:
        raise RecipeError(f"{field} must be a nonempty list of block numbers, got {value!r}")
    numbers: list[int] = []
    for item in value:
        if type(item) is int and item >= 0:
            numbers.append(item)
            continue
        first, dash, last = item.partition("-") if isinstance(item, str) else ("", "", "")
        if not (dash and first.isascii() and first.isdigit() and last.isascii() and last.isdigit()
                and int(first) <= int(last)):
            raise RecipeError(f'{field} takes block numbers and runs like "0-7", got {item!r}')
        numbers.extend(range(int(first), int(last) + 1))
    if len(set(numbers)) != len(numbers):
        raise RecipeError(f"{field} names a block twice")
    return tuple(sorted(numbers))


@dataclass(frozen=True)
class RankSpec:
    """Another rank and alpha at some of an adapter's binding points (`params.ranks`). The points are the targeted
    modules of the names in `targets`, the ones in the blocks `layers` numbers, both together (those names in those
    blocks), or the ones a glob `match` selects. A module takes at most one of a recipe's entries, an entry that
    selects no targeted module is refused when the model is known, and the rest keep `params.rank`."""

    rank: int
    alpha: float
    targets: tuple[str, ...] | None = None  # module leaf names, each one of params.targets
    layers: tuple[int, ...] | None = None  # block numbers; a recipe may write a run as "0-7"
    match: str | None = None  # a glob over a module's whole name or its end from a dot on: "layers.3.self_attn.*"

    def __post_init__(self):
        _positive_finite(self.rank, "params.ranks[].rank", integer=True)
        _positive_finite(self.alpha, "params.ranks[].alpha")
        if self.match is not None:
            if not isinstance(self.match, str) or not self.match:
                raise RecipeError("params.ranks[].match must be a nonempty pattern")
            if self.targets is not None or self.layers is not None:
                raise RecipeError("params.ranks[] selects by match, or by targets and layers, not both")
        elif self.targets is None and self.layers is None:
            raise RecipeError("params.ranks[] must say where it applies: targets, layers or match")
        if self.targets is not None:
            if (not isinstance(self.targets, (list, tuple)) or not self.targets
                    or any(not isinstance(t, str) or not t for t in self.targets)
                    or len(set(self.targets)) != len(self.targets)):
                raise RecipeError("params.ranks[].targets must be a nonempty list of unique target names")
            object.__setattr__(self, "targets", tuple(self.targets))
        if self.layers is not None:
            object.__setattr__(self, "layers", _layers(self.layers, "params.ranks[].layers"))


@dataclass(frozen=True)
class ParamsSpec:
    kind: str  # full | subset | lora
    targets: tuple[str, ...] | None  # lora: module leaf names; subset: parameter names; full: null
    rank: int | None
    alpha: float | None
    ranks: tuple[RankSpec, ...] = ()  # lora: another rank and alpha at some binding points; none: one rank throughout
    init: str | None = None  # lora: a trained adapter's directory to start from (same base, targets and ranks)

    def __post_init__(self):
        _one_of(self.kind, PARAMS_KINDS, "params.kind")
        if not isinstance(self.ranks, (list, tuple)):
            raise RecipeError("params.ranks must be a list")
        if self.ranks and self.kind != "lora":
            raise RecipeError(f"params.kind {self.kind} takes no params.ranks")
        if self.init is not None and (self.kind != "lora" or not isinstance(self.init, str) or not self.init):
            raise RecipeError("params.init is the directory of a trained adapter, for params.kind lora")
        ranks = tuple(r if isinstance(r, RankSpec) else _build(RankSpec, r, f"params.ranks[{i}]")
                      for i, r in enumerate(self.ranks))
        object.__setattr__(self, "ranks", ranks)
        if self.kind == "full":
            if self.targets is not None or self.rank is not None or self.alpha is not None:
                raise RecipeError("params.kind full takes targets, rank and alpha as null")
        else:
            if not self.targets or any(not isinstance(t, str) or not t for t in self.targets):
                raise RecipeError(f"params.kind {self.kind} needs a nonempty list of target names")
            if len(set(self.targets)) != len(self.targets):
                raise RecipeError("params.targets must be unique")
        if self.kind == "lora":
            _positive_finite(self.rank, "params.rank", integer=True)
            _positive_finite(self.alpha, "params.alpha")
            for r in self.ranks:
                unknown = sorted(set(r.targets or ()) - set(self.targets))
                if unknown:
                    raise RecipeError(f"params.ranks[].targets {unknown} are not in params.targets: an entry changes "
                                      "the rank of a module the adapter already binds, it adds none")
        elif self.rank is not None or self.alpha is not None:
            raise RecipeError(f"params.kind {self.kind} takes rank and alpha as null")
        object.__setattr__(self, "targets", tuple(self.targets) if self.targets is not None else None)


@dataclass(frozen=True)
class SignalSpec:
    kind: str  # ce | pair | soft | closed_set, or a registered kind
    beta: float | None = None  # pair: the scale of the log-probability margin inside the ranking loss
    ce: float | None = None  # pair: the weight of the cross-entropy on the chosen reply beside it
    smoothing: float | None = None  # closed_set: label smoothing over the candidates, in [0, 1)
    avoid: float | None = None  # closed_set: the weight of -log(1 - p) of the candidate a row names to avoid
    avoid_floor: float | None = None  # closed_set: 1 - p clamped from below at this, in [0, 1); none is 0 (exact)
    coefficient: float | None = None  # any kind: its per-token loss times this (kilearn Weighted); none is 1

    def __post_init__(self):
        _one_of(self.kind, tuple(_SIGNAL_KINDS), "signals[].kind")
        if self.kind == "pair":
            _positive_finite(self.beta, "signals[].beta")
            _finite_weight(self.ce, "signals[].ce")
        elif self.beta is not None or self.ce is not None:
            raise RecipeError(f"signals[].beta and .ce belong to the pair signal, not {self.kind!r}")
        if self.kind == "closed_set":
            if (isinstance(self.smoothing, bool) or not isinstance(self.smoothing, (int, float))
                    or not 0 <= self.smoothing < 1):
                raise RecipeError("signals[].smoothing must be a number in [0, 1)")
            _finite_weight(self.avoid, "signals[].avoid")
            if self.avoid_floor is not None and (isinstance(self.avoid_floor, bool)
                                                 or not isinstance(self.avoid_floor, (int, float))
                                                 or not 0 <= self.avoid_floor < 1):
                raise RecipeError("signals[].avoid_floor must be a number in [0, 1)")
        elif self.smoothing is not None or self.avoid is not None or self.avoid_floor is not None:
            raise RecipeError(f"signals[].smoothing, .avoid and .avoid_floor belong to the closed_set signal, not "
                              f"{self.kind!r}")
        _positive_finite(self.coefficient, "signals[].coefficient", allow_none=True)


def _finite_weight(value: Any, field: str) -> None:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not 0 <= value < float("inf"):
        raise RecipeError(f"{field} must be a finite weight of at least 0")


@dataclass(frozen=True)
class OptimizerSpec:
    kind: str  # adamw
    lr: float
    betas: tuple[float, float]
    weight_decay: float
    eps: float

    def __post_init__(self):
        _one_of(self.kind, OPTIMIZER_KINDS, "optimizer.kind")
        _positive_finite(self.lr, "optimizer.lr")
        if (not isinstance(self.betas, (list, tuple)) or len(self.betas) != 2
                or any(isinstance(b, bool) or not isinstance(b, (int, float)) or not 0 <= b < 1 for b in self.betas)):
            raise RecipeError("optimizer.betas must be two numbers in [0, 1)")
        if isinstance(self.weight_decay, bool) or not isinstance(self.weight_decay, (int, float)) \
                or not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise RecipeError("optimizer.weight_decay must be a finite nonnegative number")
        _positive_finite(self.eps, "optimizer.eps")
        object.__setattr__(self, "betas", (float(self.betas[0]), float(self.betas[1])))


@dataclass(frozen=True)
class ScheduleSpec:
    kind: str  # constant | linear | cosine
    warmup_steps: int
    min_lr_ratio: float  # the floor at the end of a decay, as a fraction of lr; 1.0 for constant

    def __post_init__(self):
        _one_of(self.kind, SCHEDULE_KINDS, "schedule.kind")
        _nonnegative_int(self.warmup_steps, "schedule.warmup_steps")
        if (isinstance(self.min_lr_ratio, bool) or not isinstance(self.min_lr_ratio, (int, float))
                or not 0 <= self.min_lr_ratio <= 1):
            raise RecipeError("schedule.min_lr_ratio must be in [0, 1]")
        if self.kind == "constant" and self.min_lr_ratio != 1:
            raise RecipeError("a constant schedule has min_lr_ratio 1.0")


@dataclass(frozen=True)
class BatchSpec:
    rows: int  # rows per optimizer step, over every micro-batch
    micro_batches: int
    seq_len: int  # the longest example admitted; longer ones were dropped at compile and are refused here
    positions: int | None  # null: a step is its micro_batches as drawn. A number: the step's rows are packed again
    # into forward passes of at most this many padded positions (rows x longest row) each: the fewest on one
    # device, even ones in a multiple of the device count on replicas (`stream.pack`). The rows of a step, and so
    # its gradient, are the same either way; a forward pass costs a fixed launch time, and its memory follows its
    # positions, so this is the budget of one device and the lever on throughput

    def __post_init__(self):
        _positive_finite(self.rows, "batch.rows", integer=True)
        _positive_finite(self.micro_batches, "batch.micro_batches", integer=True)
        _positive_finite(self.seq_len, "batch.seq_len", integer=True)
        if self.rows % self.micro_batches:
            raise RecipeError(f"batch.rows {self.rows} must divide into batch.micro_batches {self.micro_batches}")
        _positive_finite(self.positions, "batch.positions", integer=True, allow_none=True)
        if self.positions is not None and self.positions < self.seq_len:
            raise RecipeError(f"batch.positions {self.positions} must hold one row of batch.seq_len {self.seq_len}")


@dataclass(frozen=True)
class EvalSpec:
    every: int  # steps between held-out evaluations; 0 for none
    split: str  # the held-out split of the compiled set
    rows: int  # examples scored per evaluation, the same ones every time
    # how the rows are drawn: None, the split's first rows (in id order: a MATH split's first rows are all algebra);
    # {"by": a meta key, "seed": a whole number}, a draw stratified by that key (`compiled.draw`, `Stream.fixed`)
    draw: Mapping | None = None

    def __post_init__(self):
        _nonnegative_int(self.every, "eval.every")
        if not isinstance(self.split, str) or not self.split:
            raise RecipeError("eval.split must name a split")
        _positive_finite(self.rows, "eval.rows", integer=True)
        if self.draw is not None:
            if not isinstance(self.draw, Mapping) or set(self.draw) != {"by", "seed"}:
                raise RecipeError(f"eval.draw is a mapping of by and seed, or absent for the first rows: {self.draw!r}")
            if not isinstance(self.draw["by"], str) or not self.draw["by"]:
                raise RecipeError(f"eval.draw.by names the meta key to draw by: {self.draw['by']!r}")
            if type(self.draw["seed"]) is not int:
                raise RecipeError(f"eval.draw.seed is a whole number: {self.draw['seed']!r}")
            object.__setattr__(self, "draw", {"by": self.draw["by"], "seed": self.draw["seed"]})


@dataclass(frozen=True)
class CheckpointSpec:
    every: int  # steps between checkpoints; 0 for only the final one
    keep: int  # how many intermediate checkpoints to keep (the final one is always kept)

    def __post_init__(self):
        _nonnegative_int(self.every, "checkpoint.every")
        _nonnegative_int(self.keep, "checkpoint.keep")


@dataclass(frozen=True)
class Recipe:
    name: str
    base: str  # a kilearn artifact directory
    data: str  # a compiled dataset directory
    backend: str
    precision: str
    base_dtype: str
    admission: str
    params: ParamsSpec
    signals: tuple[SignalSpec, ...]
    optimizer: OptimizerSpec
    schedule: ScheduleSpec
    steps: int
    batch: BatchSpec
    max_grad_norm: float | None
    seed: int
    eval: EvalSpec
    checkpoint: CheckpointSpec
    controls: tuple[str, ...]
    activation_checkpointing: bool
    deterministic: bool
    tf32: bool  # TensorFloat-32 for the fp32 matmuls (the islands); a numerics change, measured by `parity`
    length_grouping: bool  # batches drawn from length-sorted blocks of the seeded order, to cut padding
    # How the run uses its device: fields of kilearn-run's RunOptions, as its record (kilearn_run.device). Every key
    # given is in the digest; left out, or {}, the run does what it did before the field existed and the digest is
    # the one the recipe had. tf32 and deterministic are fields of their own, above.
    run_options: Mapping = dataclasses.field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name or "/" in self.name:
            raise RecipeError("name must be a nonempty string without '/'")
        for field in ("base", "data"):
            if not isinstance(getattr(self, field), str) or not getattr(self, field):
                raise RecipeError(f"{field} must be a path")
        head = self.backend.split(":")
        known = ":".join(head[:2]) if head[0] == "torch" else head[0]
        indices = head[2].split(",") if len(head) == 3 else []
        bad_index = head[0] == "torch" and len(head) == 3 and (
            head[1] != "cuda" or not all(i.isdigit() for i in indices) or len(set(indices)) != len(indices))
        if known not in BACKENDS or bad_index or len(head) > 3 or (head[0] != "torch" and len(head) > 1):
            raise RecipeError(f"backend {self.backend!r} is not one of {list(BACKENDS)} (torch:cuda may carry an "
                              "index, or several distinct ones separated by commas: a replica on each)")
        _one_of(self.precision, PRECISIONS, "precision")
        _one_of(self.base_dtype, BASE_DTYPES, "base_dtype")
        _one_of(self.admission, ADMISSIONS, "admission")
        if self.base_dtype == "bf16" and self.params.kind != "lora":
            raise RecipeError("base_dtype bf16 is allowed only for adapters: trainable weights keep fp32 masters "
                              "(run/README.md, \"Recipes\")")
        if self.precision == "fp32" and self.base_dtype == "bf16":
            raise RecipeError("base_dtype bf16 under the fp32 contract would compute the base in bf16 and the rest "
                              "in fp32; use precision bf16")
        if not self.signals:
            raise RecipeError("signals must name at least one signal")
        names = [s.kind for s in self.signals]
        if len(set(names)) != len(names):
            raise RecipeError("signals must not repeat a kind: kilearn merges same-named signals (review A4)")
        _positive_finite(self.steps, "steps", integer=True)
        # kilearn does not validate max_grad_norm (review A1): 0 trains nothing, a negative value climbs, NaN poisons.
        _positive_finite(self.max_grad_norm, "max_grad_norm", allow_none=True)
        if type(self.seed) is not int:
            raise RecipeError("seed must be an integer")
        for c in self.controls:
            _one_of(c, CONTROLS, "controls[]")
        if len(set(self.controls)) != len(self.controls):
            raise RecipeError("controls must be unique")
        for field in ("activation_checkpointing", "deterministic", "tf32", "length_grouping"):
            if not isinstance(getattr(self, field), bool):
                raise RecipeError(f"{field} must be true or false")
        if self.schedule.warmup_steps > self.steps:
            raise RecipeError("schedule.warmup_steps exceeds steps")
        object.__setattr__(self, "run_options", _run_options(self.run_options, self.activation_checkpointing))
        object.__setattr__(self, "signals", tuple(self.signals))
        object.__setattr__(self, "controls", tuple(self.controls))

    def to_dict(self) -> dict:
        data = _plain(dataclasses.asdict(self))
        ranks = [{k: v for k, v in r.items() if v is not None} for r in data["params"].pop("ranks")]
        if ranks:  # without them a recipe is the dictionary, and so the digest, it was before they existed
            data["params"]["ranks"] = ranks
        if data["params"]["init"] is None:  # likewise the warm start and the pair signal's settings
            del data["params"]["init"]
        data["signals"] = [{k: v for k, v in s.items() if v is not None} for s in data["signals"]]
        if not data["run_options"]:  # likewise the run options
            del data["run_options"]
        if data["eval"]["draw"] is None:  # likewise a held-out split's first rows
            del data["eval"]["draw"]
        return data

    @property
    def digest(self) -> str:
        return sha256_json(self.to_dict())


OWN_FIELDS = ("tf32", "deterministic")  # RunOptions fields a recipe sets as fields of its own


def _run_options(record: Any, activation_checkpointing: bool) -> dict:
    """The recipe's run options, checked by kilearn-run and written canonically. Every key given is kept, even one equal
    to kilearn-run's default, since it may override a project's default on a device (`mps_pool_trim: false`)."""
    if not isinstance(record, Mapping):
        raise RecipeError("run_options must be a mapping of kilearn-run RunOptions fields")
    if not record:  # nothing to check: a recipe that gives none is read without the device layer, so without torch
        return {}
    from kilearn_run.device import RunOptions  # here, not at the top: only a recipe that gives run options needs torch
    own = sorted(set(record) & set(OWN_FIELDS))
    if own:
        raise RecipeError(f"run_options {own}: tf32 and deterministic are recipe fields of their own; set them there")
    try:
        options = RunOptions.from_record(record)
    except (TypeError, ValueError) as error:
        raise RecipeError(f"run_options: {error}") from None
    if options.recompute is not None and not activation_checkpointing:
        raise RecipeError("run_options.recompute says which layers recompute their activations; it needs "
                          "activation_checkpointing: true")

    def plain(value: Any) -> Any:
        return value.record() if hasattr(value, "record") else list(value) if isinstance(value, tuple) else value

    return {name: plain(getattr(options, name)) for name in sorted(record)}


def _plain(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    return obj


def from_dict(data: Mapping) -> Recipe:
    if not isinstance(data, Mapping):
        raise RecipeError("a recipe is a mapping")
    names = {f.name for f in fields(Recipe)}
    unknown = sorted(set(data) - names)
    if unknown:
        raise RecipeError(f"recipe has unknown keys {unknown}; known: {sorted(names)}")
    missing = sorted(names - set(data) - {"run_options"})
    if missing:
        raise RecipeError(f"recipe is missing {missing}; a recipe declares every field, there are no defaults")
    signals = data["signals"]
    if not isinstance(signals, (list, tuple)):
        raise RecipeError("signals must be a list")
    controls = data["controls"]
    if not isinstance(controls, (list, tuple)):
        raise RecipeError("controls must be a list")
    return Recipe(
        name=data["name"], base=data["base"], data=data["data"], backend=data["backend"],
        precision=data["precision"], base_dtype=data["base_dtype"], admission=data["admission"],
        params=_build(ParamsSpec, data["params"], "params"),
        signals=tuple(_build(SignalSpec, s, "signals[]") for s in signals),
        optimizer=_build(OptimizerSpec, data["optimizer"], "optimizer"),
        schedule=_build(ScheduleSpec, data["schedule"], "schedule"),
        steps=data["steps"], batch=_build(BatchSpec, data["batch"], "batch"),
        max_grad_norm=data["max_grad_norm"], seed=data["seed"],
        eval=_build(EvalSpec, data["eval"], "eval"),
        checkpoint=_build(CheckpointSpec, data["checkpoint"], "checkpoint"),
        controls=tuple(controls), activation_checkpointing=data["activation_checkpointing"],
        deterministic=data["deterministic"], tf32=data["tf32"], length_grouping=data["length_grouping"],
        run_options=data.get("run_options", {}),
    )


# Fields the schema gained after runs were recorded, each with the value that says what those runs did.
ADDED_SINCE_RECORDED = {("batch", "positions"): None}


def from_record(data: Mapping) -> Recipe:
    """The recipe a run folder recorded. A recipe file declares every field; a record made before a field existed
    cannot, and is read with the value that reproduces what the run did."""
    data = {k: dict(v) if isinstance(v, Mapping) else v for k, v in data.items()}
    for (section, key), value in ADDED_SINCE_RECORDED.items():
        if isinstance(data.get(section), dict):
            data[section].setdefault(key, value)
    return from_dict(data)


def resolved(recipe: Recipe, root: str | Path) -> Recipe:
    """`recipe` with its relative `base`, `data` and `params.init` paths resolved against `root`: the folder of the
    file they were written in (a recipe's, a sweep's). Absolute paths are kept as they are."""
    root = Path(root)
    changed = {}
    for field in ("base", "data"):
        p = Path(getattr(recipe, field))
        changed[field] = str(p if p.is_absolute() else (root / p).resolve())
    if recipe.params.init is not None and not Path(recipe.params.init).is_absolute():
        changed["params"] = dataclasses.replace(recipe.params, init=str((root / recipe.params.init).resolve()))
    return dataclasses.replace(recipe, **changed)


def load(path: str | Path) -> Recipe:
    """A recipe from a YAML file. Relative `base`, `data` and `params.init` paths are resolved against the recipe's
    directory (`resolved`)."""
    path = Path(path)
    return resolved(from_dict(yaml.safe_load(path.read_text(encoding="utf-8"))), path.parent)


def with_overrides(recipe: Recipe, overrides: Mapping[str, Any]) -> Recipe:
    """A recipe with dotted fields replaced (`optimizer.lr`, `params.rank`), for sweeps. Validation runs again."""
    data = recipe.to_dict()
    data["params"].setdefault("ranks", [])
    data.setdefault("run_options", {})
    data["eval"].setdefault("draw", None)
    for dotted, value in overrides.items():
        parts = dotted.split(".")
        cursor = data
        for part in parts[:-1]:
            if part not in cursor or not isinstance(cursor[part], dict):
                raise RecipeError(f"override {dotted!r} does not name a recipe field")
            cursor = cursor[part]
        if parts[-1] not in cursor:
            raise RecipeError(f"override {dotted!r} does not name a recipe field")
        cursor[parts[-1]] = value
    return from_dict(data)
