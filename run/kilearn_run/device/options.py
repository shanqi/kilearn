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
- **Model settings are applied once per model** (`apply`), the rotary wrapper and the gated-delta rule before
  compilation, as a backend loads and then prepares a model.
"""

from __future__ import annotations

import contextlib
import functools
import math
import os
import sys
import types
from dataclasses import dataclass, fields
from typing import Iterable, Iterator, Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from kilearn import loop
from kilearn import model as km

__all__ = ["RunOptions", "SDP_BACKENDS", "compile_modules", "gated_delta_by_blocks", "rotary_angles_in_fp32"]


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
    # The gated delta rule of linear-attention layers (Qwen 3.5, Qwen 4) solving each chunk by a block inverse instead
    # of torch.linalg.solve_triangular, which is slow on MPS (`gated_delta_by_blocks`); MPS only.
    mps_gated_delta_blocks: bool = False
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
        for name in ("mps_fp32_rotary", "mps_gated_delta_blocks", "mps_pool_trim"):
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
        wrapper, the MPS gated-delta rule, then compilation. Returns the facts, with what each model option did."""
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
        if self.mps_gated_delta_blocks:
            if kind == "mps":
                facts["mps_gated_delta_blocks"] = gated_delta_by_blocks(model)
            facts["applied" if kind == "mps" else "skipped"].append("mps_gated_delta_blocks")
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


# The function a gated-delta-rule layer runs over a whole sequence when flash-linear-attention is not there (as on a
# Mac), as transformers names it in the module that defines the layer: Qwen 3.5, Qwen 3.5 MoE, Qwen3-Next, Qwen 4 and
# OLMo Hybrid each have their own identical copy (transformers 5.17).
GATED_DELTA = "torch_chunk_gated_delta_rule"


def gated_delta_by_blocks(model: nn.Module) -> list[str]:
    """Compute the chunked gated delta rule of every linear-attention layer of `model` by blocks on MPS, and name the
    transformers modules whose rule now does.

    transformers' rule solves each 64-token chunk's unit lower-triangular system with torch.linalg.solve_triangular.
    On MPS that call is most of the layer: for one Qwen 3.8 27B layer at 2,560 tokens on an M5 Max, 233 ms of a 234 ms
    forward, and 568 ms forward and backward against 177 by blocks (2026-12-10; a 64-layer training step about 1.9
    times as fast). `_chunk_gated_delta_by_blocks` forms each chunk's inverse by recursive 2 x 2 blocks and applies it
    with matrix products; the rest is transformers' algorithm, and the results agree to fp32 rounding.

    The function is replaced in the module that defines the layer's class, once, for every model of that module in the
    process. The replacement calls transformers' own function for tensors off MPS, and for packed sequences, so nothing
    changes there. A layer whose module has no such function is refused, since the option would do nothing."""
    names = set()
    for cls in {type(m) for m in model.modules() if type(m).__name__.endswith("GatedDeltaNet")}:
        module = sys.modules[cls.__module__]
        rule = getattr(module, GATED_DELTA, None)
        if rule is None:
            raise ValueError(f"{cls.__name__}'s module {cls.__module__} has no {GATED_DELTA}: transformers has changed "
                             "how the layer computes, and mps_gated_delta_blocks would do nothing")
        if not getattr(rule, "_kilearn_blocks", False):
            setattr(module, GATED_DELTA, _blocks_on_mps(rule))
        names.add(cls.__module__)
    return sorted(names)


def _blocks_on_mps(rule):
    @functools.wraps(rule)
    def run(query, key, value, g, beta, chunk_size=64, initial_state=None, output_final_state=False,
            use_qk_l2norm_in_kernel=False, **kwargs):
        if query.device.type != "mps" or kwargs.get("cu_seqlens") is not None or chunk_size & (chunk_size - 1):
            return rule(query, key, value, g, beta, chunk_size=chunk_size, initial_state=initial_state,
                        output_final_state=output_final_state, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                        **kwargs)
        return _chunk_gated_delta_by_blocks(query, key, value, g, beta, chunk_size, initial_state, output_final_state,
                                            use_qk_l2norm_in_kernel)

    run._kilearn_blocks = True
    return run


def _unit_lower_inverse(lower: torch.Tensor) -> torch.Tensor:
    """(I + lower)^-1 for strictly lower-triangular matrices [..., C, C], C a power of two, by recursive 2 x 2 blocks:
    [[A, 0], [X, D]]^-1 = [[A^-1, 0], [-D^-1 X A^-1, D^-1]], from 1 x 1 blocks (each 1) up. A diagonal block of a
    triangular inverse is the inverse of that block, so every value formed is an entry of the final inverse and nothing
    grows past it. (The product of (I + (-lower)^(2^j)) is as exact in exact arithmetic and needs fewer products, but
    its powers overflow fp32 when keys are strongly correlated and beta is near 1.)"""
    size, lead = lower.shape[-1], lower.shape[:-2]
    inverse = torch.ones(*lead, size, 1, 1, dtype=lower.dtype, device=lower.device)
    half = 1
    while half < size:
        pairs = size // (2 * half)
        blocks = torch.diagonal(lower.reshape(*lead, pairs, 2 * half, pairs, 2 * half), dim1=-4, dim2=-2)
        below = blocks.movedim(-1, -3)[..., half:, :half]
        both = inverse.reshape(*lead, pairs, 2, half, half)
        a, d = both[..., 0, :, :], both[..., 1, :, :]
        inverse = torch.cat([torch.cat([a, torch.zeros_like(a)], -1), torch.cat([-(d @ (below @ a)), d], -1)], -2)
        half *= 2
    return inverse.reshape(*lead, size, size)


def _chunk_gated_delta_by_blocks(query, key, value, g, beta, chunk_size, initial_state, output_final_state,
                                 use_qk_l2norm_in_kernel):
    """transformers' torch_chunk_gated_delta_rule (5.17), each chunk's system solved by `_unit_lower_inverse`. The
    same arguments: query, key [B, T, H, Dk], value [B, T, H, Dv], g (log decay) and beta [B, T, H]; the output
    [B, T, H, Dv] in the query's dtype, and the final state [B, H, Dk, Dv] in fp32 when asked for."""
    dtype = query.dtype
    batch, length, _, k_dim = key.shape
    heads, v_dim = value.shape[-2:]
    q, k, v, beta, decay = (x.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
                            for x in (query, key, value, beta, g))
    if use_qk_l2norm_in_kernel:
        q, k = (x * torch.rsqrt((x * x).sum(-1, keepdim=True) + 1e-6) for x in (q, k))
    q = q * q.shape[-1] ** -0.5
    pad = (chunk_size - length % chunk_size) % chunk_size
    q, k, v = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v))
    beta, decay = (F.pad(x, (0, pad)) for x in (beta, decay))
    chunks = (length + pad) // chunk_size
    v_beta, k_beta = v * beta.unsqueeze(-1), k * beta.unsqueeze(-1)
    q, k, k_beta, v_beta = (x.reshape(batch, heads, chunks, chunk_size, x.shape[-1]) for x in (q, k, k_beta, v_beta))
    cum = decay.reshape(batch, heads, chunks, chunk_size).cumsum(-1)
    upper = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device).triu(1)
    pairwise = (cum.unsqueeze(-1) - cum.unsqueeze(-2)).masked_fill(upper, float("-inf")).exp()
    grown = cum.exp().unsqueeze(-1)
    inverse = _unit_lower_inverse(((k_beta @ k.transpose(-1, -2)) * pairwise).tril(-1))
    solved = inverse @ torch.cat([v_beta, k_beta * grown], -1)
    new_values, k_cumdecay = solved[..., :v_dim], solved[..., v_dim:]
    intra = (q @ k.transpose(-1, -2)) * pairwise
    state = (torch.zeros(batch, heads, k_dim, v_dim, dtype=torch.float32, device=q.device) if initial_state is None
             else initial_state.to(new_values))
    q = q * grown
    k = k * (cum[..., -1:] - cum).exp().unsqueeze(-1)
    chunk_decay = cum[..., -1].exp()[..., None, None]
    out = []
    for i in range(chunks):
        v_new = new_values[:, :, i] - k_cumdecay[:, :, i] @ state
        out.append(q[:, :, i] @ state + intra[:, :, i] @ v_new)
        state = state * chunk_decay[:, :, i] + k[:, :, i].transpose(-1, -2) @ v_new
    out = torch.stack(out, 2).reshape(batch, heads, -1, v_dim)[:, :, :length]
    return (out.transpose(1, 2).to(dtype, memory_format=torch.contiguous_format),
            state if output_final_state else None)
