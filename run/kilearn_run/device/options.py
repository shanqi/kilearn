"""Run options: how a run uses its device, typed, applied in one place, and recorded (run/README.md, "Run options").

A downstream project set these through environment variables read deep inside its training backend, and through
edits to the installed wheels, so none of them was in the digest that names its experiments. Each is a field of
`RunOptions` here. `apply_process` and `apply` act on them, and `record()` is the canonical form a recipe's digest
holds.

The rules:
- **The default is the behaviour without kilearn-run.** `RunOptions()` changes nothing: no torch flag, no environment
  variable, no module.
- **A field's meaning never changes.** A new meaning is a new field, so a record read later means what it meant.
- **`record()` holds only the fields that differ from their defaults**, so a recipe that leaves them out keeps the
  digest it had. `from_record(record())` is the same options.
- **An option that belongs to one kind of device acts only on that kind** (`allocator` on CUDA; the `mps_*` options on
  MPS). Elsewhere it is listed in the facts as skipped, so a recipe runs on another machine unchanged and its facts
  say what acted.
- **Process-wide settings belong to the process, not to a model.** These are the SDP backends, TF32, deterministic
  algorithms and the allocators. `apply_process` sets them, and should run before the device is first used,
  because the allocators read their settings once. An allocator setting that the environment already gives
  differently is refused: there is one source.
- **Model settings are applied once per model** (`apply`), the rotary wrapper before compilation, as a backend
  loads and then prepares a model.
"""

from __future__ import annotations

import contextlib
import functools
import math
import os
import types
from dataclasses import dataclass, fields
from typing import Iterable, Iterator, Mapping, Sequence

import torch
from torch import nn

from kilearn import loop
from kilearn import model as km

__all__ = ["RunOptions", "SDP_BACKENDS", "compile_modules", "rotary_angles_in_fp32"]


# The kernels torch's scaled-dot-product attention may choose from, by the name of the flag that allows each.
SDP_BACKENDS = {"cudnn": torch.backends.cuda.enable_cudnn_sdp, "efficient": torch.backends.cuda.enable_mem_efficient_sdp,
                "flash": torch.backends.cuda.enable_flash_sdp, "math": torch.backends.cuda.enable_math_sdp}
# The allocator settings' environment variables: torch's current name first, then the CUDA one it still reads.
ALLOC_ENV = ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF")
MPS_HIGH_ENV, MPS_LOW_ENV = "PYTORCH_MPS_HIGH_WATERMARK_RATIO", "PYTORCH_MPS_LOW_WATERMARK_RATIO"


def _names(value: Iterable[str], what: str, known: Iterable[str] | None = None) -> tuple[str, ...]:
    if isinstance(value, str) or not all(isinstance(v, str) and v.strip() == v and v for v in value):
        raise ValueError(f"{what} is a collection of names, got {value!r}")
    names = tuple(value)
    if len(set(names)) != len(names):
        raise ValueError(f"{what} names one twice: {names!r}")
    unknown = sorted(set(names) - set(known)) if known is not None else []
    if unknown:
        raise ValueError(f"{what}: unknown {unknown}; known: {sorted(known)}")
    return tuple(sorted(names))


def _ratio(value, what: str) -> float | None:
    if value is None:
        return None
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{what} is a fraction of the recommended memory, 0 or more; got {value!r}")
    return float(value)


@dataclass(frozen=True)
class RunOptions:
    """Every option of how a run uses its device. Each default is what happens without it."""

    # Which decoder layers make their activations again in the backward pass (kilearn.model.Recompute); None: none.
    recompute: km.Recompute | None = None
    # The kernels scaled-dot-product attention may use, of SDP_BACKENDS; None: torch's own flags, untouched.
    sdp_backends: tuple[str, ...] | None = None
    # TensorFloat-32 for fp32 matrix products and cuDNN convolutions, both flags; None: untouched.
    tf32: bool | None = None
    # torch.use_deterministic_algorithms; None: untouched.
    deterministic: bool | None = None
    # The CUDA caching allocator's settings, in PYTORCH_ALLOC_CONF's syntax ("expandable_segments:True"); CUDA only.
    allocator: str | None = None
    # The module classes whose forward torch.compile fuses, one compiled function a class (`compile_modules`).
    compile: tuple[str, ...] = ()
    # Rotary embeddings computed with MPS autocast off (`rotary_angles_in_fp32`); MPS only.
    mps_fp32_rotary: bool = False
    # The MPS allocator's high and low watermarks, as fractions of torch.mps.recommended_max_memory(); MPS only.
    mps_high_watermark: float | None = None
    mps_low_watermark: float | None = None
    # Hand the MPS pool's unused buffers back around a step (`around_step`); MPS only.
    mps_pool_trim: bool = False
    # The chunked head (kilearn.loop.step_loss): each step scores only the positions its signals weigh, the output
    # layer applied this many rows at a time; None: the model's own forward at every position. kilearn's loop.start
    # takes it only where the run's support record certifies the architecture's output-layer split (G9).
    head_chunk: int | None = None

    def __post_init__(self):
        if self.recompute is not None and not isinstance(self.recompute, km.Recompute):
            raise ValueError(f"recompute is a kilearn.model.Recompute or None, got {self.recompute!r}")
        if self.sdp_backends is not None:
            backends = _names(self.sdp_backends, "sdp_backends", SDP_BACKENDS)
            if not backends:
                raise ValueError("sdp_backends allows at least one kernel; None leaves torch's flags as they are")
            object.__setattr__(self, "sdp_backends", backends)
        for name in ("tf32", "deterministic"):
            if getattr(self, name) is not None and type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} is True, False or None (untouched), got {getattr(self, name)!r}")
        for name in ("mps_fp32_rotary", "mps_pool_trim"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} is True or False, got {getattr(self, name)!r}")
        if self.allocator is not None and (not isinstance(self.allocator, str) or not self.allocator.strip()):
            raise ValueError(f"allocator is the allocator's settings as a string, got {self.allocator!r}")
        object.__setattr__(self, "compile", _names(self.compile, "compile"))
        loop.check_head_chunk(self.head_chunk)
        high = _ratio(self.mps_high_watermark, "mps_high_watermark")
        low = _ratio(self.mps_low_watermark, "mps_low_watermark")
        if high is not None and low is not None and high and low > high:
            raise ValueError(f"mps_low_watermark ({low}) is at most mps_high_watermark ({high}); a high of 0 is no limit")
        object.__setattr__(self, "mps_high_watermark", high)
        object.__setattr__(self, "mps_low_watermark", low)

    # --- the record -------------------------------------------------------------------------------------------------

    def record(self) -> dict:
        """The options as a recipe's digest holds them: only the fields that differ from their defaults, in plain
        JSON values (a pattern as `Recompute.record()`, names as sorted lists). Empty for `RunOptions()`."""
        out = {}
        for f in fields(self):
            value = getattr(self, f.name)
            if value == f.default:
                continue
            out[f.name] = value.record() if isinstance(value, km.Recompute) else list(value) if isinstance(value, tuple) else value
        return out

    @classmethod
    def from_record(cls, record: Mapping) -> RunOptions:
        """The options a record holds; a field it leaves out is its default. A name that is not a field is refused."""
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(record) - known)
        if unknown:
            raise ValueError(f"run options have no field {unknown}; known: {sorted(known)}")
        values = dict(record)
        if values.get("recompute") is not None:
            values["recompute"] = km.Recompute(**values["recompute"])
        for name in ("sdp_backends", "compile"):
            if isinstance(values.get(name), list):
                values[name] = tuple(values[name])
        return cls(**values)

    # --- acting on them ---------------------------------------------------------------------------------------------

    def apply_process(self, device: str | torch.device) -> dict:
        """Set the process-wide options for a run on `device`: the SDP backends, TF32, deterministic algorithms, and
        the allocator of the device's kind. Call it before the device is first used. Returns the facts: the device
        kind, the options that acted, and those skipped because they belong to another kind of device."""
        kind = torch.device(device).type
        facts = {"device_type": kind, "applied": [], "skipped": []}
        if self.sdp_backends is not None:
            for name, enable in SDP_BACKENDS.items():
                enable(name in self.sdp_backends)
            facts["applied"].append("sdp_backends")
        if self.tf32 is not None:
            torch.backends.cuda.matmul.allow_tf32 = self.tf32
            torch.backends.cudnn.allow_tf32 = self.tf32
            facts["applied"].append("tf32")
        if self.deterministic is not None:
            torch.use_deterministic_algorithms(self.deterministic)
            facts["applied"].append("deterministic")
        if self.allocator is not None:
            if kind == "cuda":
                _cuda_allocator(self.allocator)
            facts["applied" if kind == "cuda" else "skipped"].append("allocator")
        for name in ("mps_high_watermark", "mps_low_watermark"):
            if getattr(self, name) is not None:
                facts["applied" if kind == "mps" else "skipped"].append(name)
        if kind == "mps" and (self.mps_high_watermark is not None or self.mps_low_watermark is not None):
            _mps_watermarks(self.mps_high_watermark, self.mps_low_watermark)
        return facts

    def apply(self, model: nn.Module, device: str | torch.device) -> dict:
        """`apply_process`, then the options that act on `model`, once: the recompute pattern, the MPS rotary
        wrapper, then compilation. Returns the facts, with what each model option did."""
        facts = self.apply_process(device)
        kind = facts["device_type"]
        if self.recompute is not None:
            km.recompute_layers(model, **self.recompute.record())
            facts["recomputed_layers"] = list(km.recomputed(model))
            facts["applied"].append("recompute")
        if self.mps_fp32_rotary:
            if kind == "mps":
                facts["mps_fp32_rotary"] = rotary_angles_in_fp32(model)
            facts["applied" if kind == "mps" else "skipped"].append("mps_fp32_rotary")
        if self.compile:
            facts["compiled_modules"] = compile_modules(model, self.compile)
            facts["applied"].append("compile")
        if self.mps_pool_trim:
            facts["applied" if kind == "mps" else "skipped"].append("mps_pool_trim")  # it acts in `around_step`
        return facts

    @contextlib.contextmanager
    def around_step(self, model: nn.Module, device: str | torch.device) -> Iterator[dict]:
        """Around one training step: with `mps_pool_trim` on MPS, hand the allocator's unused buffers back to the
        system after the step always, and before a forward inside it when the pool holds more than the low
        watermark. Elsewhere, or without the option, it does nothing.

        The pool keeps a buffer for every shape it has served. Real rows give every pass another shape, so it only
        grows. Only unused buffers are released, so a step computes what it computed before. Yields a dict that
        counts the early trims and holds the pool's peak through the step."""
        stats = {"early_trims": 0, "peak_driver_allocated_bytes": 0}
        if not self.mps_pool_trim or torch.device(device).type != "mps":
            yield stats
            return
        low = self.mps_low_watermark
        over = low * torch.mps.recommended_max_memory() if low else math.inf

        def trim(threshold: float) -> None:
            held = torch.mps.driver_allocated_memory()
            stats["peak_driver_allocated_bytes"] = max(stats["peak_driver_allocated_bytes"], held)
            if held > threshold:
                torch.mps.synchronize()
                torch.mps.empty_cache()
                stats["early_trims"] += threshold > 0

        hook = model.register_forward_pre_hook(lambda *_: trim(over))
        try:
            yield stats
        finally:
            hook.remove()
            trim(0.0)


def _cuda_allocator(settings: str) -> None:
    """The CUDA caching allocator reads its settings from the environment when CUDA starts. Set them there, or
    find them there already. Refused if the environment says otherwise, or if CUDA started without them."""
    held = {name: os.environ[name] for name in ALLOC_ENV if name in os.environ}
    other = {name: value for name, value in held.items() if value != settings}
    if other:
        raise ValueError(f"the environment sets the allocator otherwise ({other}) than the run options "
                         f"({settings!r}): one source, so unset it or make the two agree")
    if not held and torch.cuda.is_initialized():
        raise ValueError("CUDA has started, and its allocator read its settings then: apply the run options "
                         "(apply_process) before the device is first used")
    os.environ[ALLOC_ENV[0]] = settings


def _mps_watermarks(high: float | None, low: float | None) -> None:
    """The MPS allocator reads both ratios from the environment at its first use; the high one can also be set later,
    through torch's own call, which is made too. Refused where the environment already says otherwise."""
    for name, value in ((MPS_HIGH_ENV, high), (MPS_LOW_ENV, low)):
        if value is None:
            continue
        held = os.environ.get(name)
        if held is not None and float(held) != value:
            raise ValueError(f"${name} is {held!r} and the run options say {value!r}: one source")
        os.environ[name] = repr(value)
    if high is not None:
        torch.mps.set_per_process_memory_fraction(high)


def compile_modules(model: nn.Module, classes: Sequence[str]) -> dict[str, int]:
    """Replace the forward of every module of the named classes with one compiled function per class, shared by all
    its instances: with dynamo's inlined nn modules a module's parameters are graph inputs, so the many layers of
    one class reuse a graph instead of compiling one each and falling back to eager at the recompile limit. Shapes
    are dynamic (packed passes vary in length). Parameters, their names and the state dict are unchanged; only how
    the forward runs. Refuses a class the model does not have, so a misspelt name is not a silent no-op, and an
    instance that already has a forward of its own. Returns how many modules of each class were compiled."""
    import torch._dynamo

    torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
    counts = {name: 0 for name in classes}
    shared: dict[type, object] = {}
    for module in model.modules():
        name = type(module).__name__
        if name not in counts:
            continue
        cls = type(module)
        if "forward" in vars(module):
            raise ValueError(f"{name} already has an instance forward; compile it before anything wraps it")
        if cls not in shared:
            shared[cls] = torch.compile(cls.forward, dynamic=True)
        module.forward = types.MethodType(shared[cls], module)
        counts[name] += 1
    missing = sorted(n for n, c in counts.items() if not c)
    if missing:
        raise ValueError(f"the run options compile classes this model does not have: {missing}")
    return counts


def rotary_angles_in_fp32(model: nn.Module) -> list[str]:
    """Run every rotary-embedding module of `model` with MPS autocast off, and name the classes changed.

    transformers computes the rotary angles inside `maybe_autocast(device_type, enabled=False)` to force fp32,
    but names the device "cpu" when the model is on MPS, so under an MPS autocast (a bf16 contract on a Mac) the
    angle product comes out in bf16: eight bits for angles of hundreds of radians. On CUDA the same lines run in
    fp32. A class is wrapped once, for every instance; the wrapper changes nothing for tensors off MPS."""
    changed = []
    for cls in {type(m) for m in model.modules() if type(m).__name__.endswith("RotaryEmbedding")}:
        if getattr(cls.forward, "_mps_fp32", False):
            continue
        cls.forward = _mps_autocast_off(cls.forward)
        changed.append(cls.__name__)
    return sorted(changed)


def _mps_autocast_off(forward):
    @functools.wraps(forward)
    def run(self, *args, **kwargs):
        on_mps = any(isinstance(a, torch.Tensor) and a.device.type == "mps" for a in (*args, *kwargs.values()))
        if not on_mps:
            return forward(self, *args, **kwargs)
        with torch.autocast("mps", enabled=False):
            return forward(self, *args, **kwargs)

    run._mps_fp32 = True
    return run
