"""Which parameters train, and which precision contract the run holds to."""

from __future__ import annotations

import contextlib
import contextvars
import re
from dataclasses import asdict, dataclass
from itertools import chain
from types import MethodType
from typing import Mapping

import torch
from torch import nn

from kilearn import w2

__all__ = ["CONTRACTS", "Contract", "Full", "Subset", "assert_realized", "base_dtype", "compute", "contract",
           "hold_base", "register_contract", "registered_contracts", "sibling"]


class Whole:
    """The model trains as one: every token is in normalisation group 0, and all trainable parameters form one
    partition for clipping and quarantine. `Bank` (kilearn/adapters.py) is the choice that answers differently."""

    def groups(self, batch) -> torch.Tensor:
        """The normalisation group of every token, [B, T]."""
        return torch.zeros_like(batch.input_ids)

    def bind(self, model: nn.Module, batch) -> contextlib.AbstractContextManager:
        return contextlib.nullcontext()

    def partitions(self, model: nn.Module) -> dict[str, list[nn.Parameter]]:
        return {"model": [p for p in model.parameters() if p.requires_grad]}

    def partition_groups(self, model: nn.Module) -> dict[str, int]:
        """The normalization group whose loss determines whether each partition participates in a step."""
        return {"model": 0}


@dataclass(frozen=True)
class Full(Whole):
    """Every parameter trains."""

    def apply(self, model: nn.Module) -> list[str]:
        for p in model.parameters():
            p.requires_grad_(True)
        return [n for n, _ in model.named_parameters()]


@dataclass(frozen=True)
class Subset(Whole):
    """Only the named parameters train. An unknown name raises."""

    names: tuple[str, ...]

    def apply(self, model: nn.Module) -> list[str]:
        known = dict(model.named_parameters())
        unknown = sorted(set(self.names) - known.keys())
        if unknown:
            raise KeyError(f"Subset names not in the model: {unknown}")
        for name, p in known.items():
            p.requires_grad_(name in self.names)
        return sorted(self.names)


# Precision contracts (design §4.5; the precision spec). A contract names the dtype of the weights and
# optimizer state (the master copy) and of the matmuls. `bf16` keeps fp32 masters: stored in bf16, an AdamW update
# smaller than a weight's precision rounds away. What the reference computes in fp32 — log-softmax, norms, the
# linear-attention recurrence — stays fp32 under autocast. `fp32` is the reference contract.
@dataclass(frozen=True)
class Contract:
    master: torch.dtype  # weights and optimizer state
    compute: torch.dtype | None  # matmul dtype under autocast; None = the master dtype
    narrow: bool = False  # inside an fp32 island, the declared projections run at `compute` (onboard.lowered)
    w2: w2.Scheme | None = None  # the grid and input basis of the two-bit linears; None = the model has none
    tables: w2.Scheme | None = None  # the grid of the two vocabulary tables; None = they stay in the master dtype


# `bf16-narrow` is `bf16` with each fp32 island narrowed to what needs fp32: the island's declared large projections
# (onboard.LOWERED_IN_ISLANDS) run in bf16, as the architecture's own bf16 inference runs them, while the rest of the
# island — the recurrence, its state, the convolution, the gating and the norm — stays in fp32, unchanged. Opt-in: it
# is its own contract, with its own support record, so nothing measured under `bf16` changes meaning.
#
# The `w2` contracts are `fp32` with the weights of the architecture's declared linears (onboard.W2_LINEARS) held on
# the two-bit grid in every forward (kilearn/w2/__init__.py): fp32 masters and scales, FP16 scales in the forward, fp32 matmuls.
# The input basis is part of the contract — `w2-fp32` leaves the input as it is, `w2-h32-fp32` rotates it by a
# signed Hadamard block of 32 with each linear's own signs — because a model trained in one basis is another model
# in the other. `v4` holds the two vocabulary tables — the input embedding and the output head — on the
# sixteen-level grid as well, four bits a weight, one scale per 32 along a row, unrotated: without it they are
# protected and stay fp32. A `-bf16` two-bit contract is its `-fp32` sibling's graph with products and activations
# in bf16 and the fp32 islands narrowed as `bf16-narrow` narrows them (`sibling`).
#
# These are the two-bit contracts kilearn defines: the plain basis and the one onboard.install starts a model in, each
# with plain and grid tables. Every other scheme w2.Scheme describes — a basis whose signs are shared across the
# linears of one input width (a published ternary model's), the ternary grid (`t128`), a group offset (`w2mN`), other
# block widths — is a contract its caller registers (register_contract), or a package contributes through the
# `kilearn.contracts` entry point (kilearn/contributions.py), with its own support records.
CONTRACTS = {"fp32": Contract(torch.float32, None), "bf16": Contract(torch.float32, torch.bfloat16),
             "bf16-narrow": Contract(torch.float32, torch.bfloat16, narrow=True),
             "w2-fp32": Contract(torch.float32, None, w2=w2.IDENTITY),
             "w2-h32-fp32": Contract(torch.float32, None, w2=w2.H32),
             # The same two-bit weights, made in fp32 as exactly as under `w2-h32-fp32`, with matmuls and
             # activations in bf16 and the fp32 islands narrowed as `bf16-narrow` narrows them. A bf16 product
             # takes its operands in bf16: the two-bit weight enters it rounded to bf16, 2^-8 of a value at most.
             "w2-h32-bf16": Contract(torch.float32, torch.bfloat16, narrow=True, w2=w2.H32),
             "w2-h32-v4-fp32": Contract(torch.float32, None, w2=w2.H32, tables=w2.V4),
             "w2-h32-v4-bf16": Contract(torch.float32, torch.bfloat16, narrow=True, w2=w2.H32, tables=w2.V4)}


# Contracts a caller defines beyond kilearn's own, and who defined each. Callers never write to CONTRACTS themselves:
# register_contract() adds a name kilearn does not define and refuses one it does, so kilearn's own contracts always mean
# what kilearn says. A support record written under a registered contract holds that contract's definition, and
# require() refuses the record when the name is later registered with another definition (onboard.contract_entry).
REGISTERED_CONTRACTS: dict[str, str] = {}
_CONTRACT_NAME = re.compile(r"[a-z0-9][a-z0-9-]*")


def register_contract(name: str, contract: Contract, *, by: str) -> None:
    """Define a precision contract kilearn does not define, under `name`, for the session's process.

    `by` names the defining party and its review; `registered_contracts()` reports it. Registering the same contract
    again under the same `by` does nothing. Any other contract under a name already defined, by kilearn or by anyone, is
    refused. A name is lowercase letters, digits and hyphens: it names support-record files."""
    if not isinstance(by, str) or not by.strip():
        raise ValueError("name who defines this contract, and after which review, in `by`")
    if not isinstance(name, str) or not _CONTRACT_NAME.fullmatch(name):
        raise ValueError(f"a contract name is lowercase letters, digits and hyphens, got {name!r}")
    if not isinstance(contract, Contract):
        raise TypeError(f"register_contract() takes a Contract, got {type(contract).__name__}")
    if name in CONTRACTS:
        if REGISTERED_CONTRACTS.get(name) == by and _same_definition(CONTRACTS[name], contract):
            return
        raise ValueError(f"contract {name!r} is already defined by {REGISTERED_CONTRACTS.get(name, 'kilearn')}: a name is "
                         "defined once, and kilearn's own contracts are never redefined")
    CONTRACTS[name] = contract
    REGISTERED_CONTRACTS[name] = by


def _same_definition(a: Contract, b: Contract) -> bool:
    """Whether two contracts are one definition as a support record holds it (onboard.contract_entry): every field,
    those a scheme's equality leaves out included (`w2.Scheme.dense_block`). Two contracts equal but for such a
    field are two definitions here, so registering one over the other is refused, not taken as the same."""
    return a == b and asdict(a) == asdict(b)


def registered_contracts() -> dict[str, str]:
    """The contracts callers defined through register_contract(), with who defined each."""
    return dict(REGISTERED_CONTRACTS)


def contract(name: str) -> Contract:
    """The contract named `name`: kilearn's own, one registered in this process, or one an installed package contributes
    (the `kilearn.contracts` entry point, loaded the first time a name kilearn does not define is asked for)."""
    if name not in CONTRACTS:
        from kilearn import contributions  # imports this module: loaded only when it is needed

        contributions.load()
    if name not in CONTRACTS:
        raise ValueError(f"unknown precision contract {name!r}; known: {sorted(CONTRACTS)}")
    return CONTRACTS[name]


def sibling(name: str, compute: str) -> str:
    """The contract that holds the same weights on the same grids in the same bases as `name` and computes in
    `compute` ("fp32" or "bf16"): one graph, so a model made under either trains and scores under the other. The
    fp32 sibling is the one that computes with the exact weight; a reading compared across runs is taken under it."""
    if compute not in ("fp32", "bf16"):
        raise ValueError(f"unknown compute dtype {compute!r}; known: bf16, fp32")
    this, want = contract(name), None if compute == "fp32" else torch.bfloat16
    if this.w2 is None:
        raise ValueError(f"{name!r} is not a two-bit contract: it has no sibling by compute dtype")
    found = [n for n, c in CONTRACTS.items() if (c.w2, c.tables, c.master, c.compute) == (this.w2, this.tables, this.master, want)]
    if len(found) != 1:
        raise ValueError(f"{name!r} has no registered sibling computing in {compute}" if not found else
                         f"{name!r} has more than one sibling computing in {compute}: {found}")
    return found[0]


def assert_two_bit(model: nn.Module, name: str) -> None:
    """The model's two-bit linears are the contract's: none under a contract without them, and at least one, each
    in the contract's input basis, under a `w2` contract. A two-bit linear rounds its weight in every forward
    whatever the contract is called, so under any other name the run would record a precision it did not compute
    in — and a `w2` contract on a model without one would train plain fp32 under a two-bit name."""
    want = contract(name).w2
    found = {n: m.scheme for n, m in w2.linears(model).items()}
    if want is None and found:
        raise ValueError(f"contract {name!r} has no two-bit weights, and the model carries {len(found)} two-bit "
                         f"linears, e.g. {sorted(found)[:3]} — name the w2 contract they were installed for")
    if want is not None and (not found or set(found.values()) != {want}):
        others = sorted({(s.grid, s.transform, s.shared_signs) for s in found.values()})
        raise ValueError(f"contract {name!r} holds two-bit linears on the {want.grid!r} grid in the "
                         f"{want.transform!r} basis{' with shared signs' if want.shared_signs else ''}; the model "
                         f"carries {others or 'none'} — install them (kilearn.w2.install) before the optimizer is built")
    want, held = contract(name).tables, {n: m.scheme for n, m in w2.tables(model).items()}
    if want is None and held:
        raise ValueError(f"contract {name!r} keeps the vocabulary tables in fp32, and the model holds "
                         f"{sorted(held)} on a grid — name the contract they were installed for (…-v4-…)")
    if want is not None and (not held or set(held.values()) != {want}):
        raise ValueError(f"contract {name!r} holds the vocabulary tables on the {want.grid!r} grid; the model's are "
                         f"{sorted({s.grid for s in held.values()}) or 'plain'} — install them "
                         "(kilearn.w2.install_tables) before the optimizer is built")


def hold_base(model: nn.Module, dtype: torch.dtype) -> None:
    """Declare that `model`'s frozen weights are held in `dtype`, the dtype they are stored in (a base imported or
    stored in bf16), while the weights that train keep the contract's masters (the precision spec, "A base held
    in its stored dtype"). The declaration belongs to this model, for its whole life, so every check kilearn makes of
    it — at a run's start, and inside `checkpoint.save`, `adapters.save` and the fingerprint they write — holds it to
    the same rule, and no other model is affected. A base is held in one dtype: a second, different one is refused.
    `checkpoint.load(stored_dtypes=True)` declares it for the model it returns."""
    if not isinstance(dtype, torch.dtype) or not dtype.is_floating_point:
        raise ValueError(f"a base is held in a floating dtype, got {dtype!r}")
    held = base_dtype(model)
    if held is not None and held != dtype:
        raise ValueError(f"the model's base is held in {held}; a base is held in one dtype, not also in {dtype}")
    model._kilearn_base_dtype = dtype


def base_dtype(model: nn.Module) -> torch.dtype | None:
    """The dtype `model`'s frozen weights are held in (hold_base), or None: every weight follows the contract."""
    return getattr(model, "_kilearn_base_dtype", None)


def _island_parameters(model: nn.Module, name: str) -> set[int]:
    """The ids of every parameter inside a module of the architecture's fp32 island classes."""
    from kilearn import onboard  # onboard imports this module

    classes = set(onboard.fp32_modules(model, name))
    return {id(p) for m in model.modules() if type(m).__name__ in classes for p in m.parameters()}


def _assert_trainable_masters(model: nn.Module, name: str, want: torch.dtype, held: torch.dtype | None) -> None:
    """The weights that train are masters. Under a held base, the frozen ones are in the held dtype or the master
    dtype (a quarantined or a served adapter keeps its masters), and the fp32 islands' in the master dtype: the
    island wrapper computes in fp32, so with lower weights it would not compute what the reference computes."""
    trains = sorted(n for n, p in model.named_parameters()
                    if p.is_floating_point() and p.requires_grad and p.dtype != want)
    if trains:
        raise ValueError(f"contract {name!r} keeps {want} masters for the weights that train; {len(trains)} trainable "
                         f"parameters differ, e.g. {trains[:3]} — weights stored in lower precision lose updates "
                         "smaller than their precision")
    if held is None:
        return
    islands = _island_parameters(model, name)
    frozen = sorted(n for n, p in model.named_parameters() if p.is_floating_point() and not p.requires_grad
                    and p.dtype not in ((want,) if id(p) in islands else (want, held)))
    if frozen:
        raise ValueError(f"the model's base is held in {held}: a frozen weight is {held} or {want}, and {want} inside "
                         f"the fp32 islands; {len(frozen)} parameters differ, e.g. {frozen[:3]}")


def assert_realized(model: nn.Module, name: str, *, trainable_only: bool = False) -> None:
    """Refuse to start if the model's weights are not in the contract's master dtype, or its two-bit linears are
    not the contract's.

    The masters are what keeps an update: a weight that does not train loses none. `trainable_only=True` checks the
    master dtype of only the parameters that train (requires_grad), for a caller that has frozen a base and checks
    what it trains. A model whose base is held in its stored dtype (hold_base) is checked by that rule wherever kilearn
    checks it, its frozen weights held to the held dtype or the master one, and its fp32 islands to the master one.
    Neither changes what is checked of a model without a held base under the default."""
    assert_two_bit(model, name)
    w2.check_shared_signs(model)
    want = contract(name).master
    held = base_dtype(model)
    if trainable_only or held is not None:
        _assert_trainable_masters(model, name, want, None if trainable_only else held)
        return
    wrong = sorted(n for n, p in model.named_parameters() if p.is_floating_point() and p.dtype != want)
    if wrong:
        raise ValueError(f"contract {name!r} keeps {want} master weights; {len(wrong)} parameters differ, e.g. "
                         f"{wrong[:3]} — weights stored in lower precision lose updates smaller than their precision")


def compute(name: str, model: nn.Module, fp32_modules: tuple[str, ...] = (),
            lowered: Mapping[str, tuple[str, ...]] | None = None) -> contextlib.AbstractContextManager:
    """The contract's matmul precision, for one forward pass. Modules of the `fp32_modules` classes run with autocast
    off: a dtype check cannot see autocast lowering the matmuls inside a function whose tensors are all float32.
    Under a narrow contract, `lowered` names, per island class, the child modules that run at the compute dtype
    inside the island (their output is returned to the island in fp32); a narrow contract without it is refused,
    so a caller that forgot it cannot silently run the whole island in fp32 or lower more than declared."""
    spec = contract(name)
    assert_two_bit(model, name)  # every forward under a contract, the scorers' included, not only a run's start
    dtype = spec.compute
    device = next(model.parameters()).device.type
    if spec.narrow and lowered is None:
        raise ValueError(f"contract {name!r} narrows the fp32 islands: pass onboard.lowered(model, {name!r})")
    if dtype is None:
        return torch.autocast(device, enabled=False)
    lowered = dict(lowered or {}) if spec.narrow else {}
    unknown = sorted(set(lowered) - set(fp32_modules))
    if unknown:
        raise ValueError(f"lowered children are declared for classes that are not fp32 islands: {unknown}")
    for module in model.modules():
        if type(module).__name__ in fp32_modules and not hasattr(module, "_kilearn_fp32"):
            module._kilearn_fp32 = module.forward
            # Bound methods are rebound to the copied module by deepcopy. A closure around module.forward keeps
            # calling the original module instead, coupling teacher snapshots and routing gradients to its weights.
            module.forward = MethodType(_fp32, module)
        for child_name in lowered.get(type(module).__name__, ()):
            child = getattr(module, child_name, None)
            if not isinstance(child, nn.Module):
                raise ValueError(f"{type(module).__name__} has no child module {child_name!r} to lower")
            if not hasattr(child, "_kilearn_lowered"):
                child._kilearn_lowered = child.forward
                child.forward = MethodType(_lowered_child, child)
    # Every wrapped child learns this contract's lowering: the compute dtype under a narrow contract, None under any
    # other, so a child wrapped once runs exactly as before it was wrapped until a narrow contract is entered again.
    # It is an attribute and not a context variable because activation recompute runs in the backward pass, after
    # the forward's context has closed (and on autograd's threads): the recompute must lower what the forward did.
    for module in model.modules():
        if hasattr(module, "_kilearn_lowered"):
            module._kilearn_lowering = dtype if spec.narrow else None
    # No weight-cast cache: autocast clears it only when the outermost autocast context exits, so under any
    # enclosing context — even a disabled one — every step after the first would run on the first step's weights.
    # Measured: bf16 under an outer autocast(enabled=False) stuck at loss 4.96 where fp32 reached 2.31.
    return torch.autocast(device, dtype=dtype, cache_enabled=False)


# The autocast an fp32 island was entered under, for its lowered children: the island turns autocast off, and a
# lowered child runs at its contract's dtype only when the island was entered under autocast at that dtype. That is
# what both the forward and its activation recompute see, since torch's checkpoint re-enters the forward's autocast.
_ISLAND_AUTOCAST: contextvars.ContextVar[torch.dtype | None] = contextvars.ContextVar("kilearn_island_autocast",
                                                                                      default=None)


def _lowered_child(module: nn.Module, *args, **kwargs):
    dtype = getattr(module, "_kilearn_lowering", None)
    if dtype is None or _ISLAND_AUTOCAST.get() != dtype:
        return module._kilearn_lowered(*args, **kwargs)
    reference = next(chain((x for x in (*args, *kwargs.values()) if isinstance(x, torch.Tensor)),
                           module.parameters()), None)
    if reference is None:
        raise ValueError("a lowered child needs a tensor input or parameter to determine its device")
    with torch.autocast(reference.device.type, dtype=dtype, cache_enabled=False):
        out = module._kilearn_lowered(*args, **kwargs)
    return out.float() if isinstance(out, torch.Tensor) and out.is_floating_point() else out


def _fp32(module: nn.Module, *args, **kwargs):
    inputs = (x for x in (*args, *kwargs.values()) if isinstance(x, torch.Tensor))
    reference = next(chain(inputs, module.parameters(), module.buffers()), None)
    if reference is None:
        raise ValueError("an fp32 island needs a tensor input, parameter or buffer to determine its device")
    device = reference.device.type
    cast = lambda x: x.float() if isinstance(x, torch.Tensor) and x.is_floating_point() else x
    outer = torch.get_autocast_dtype(device) if torch.is_autocast_enabled(device) else None
    token = _ISLAND_AUTOCAST.set(outer)
    try:
        with torch.autocast(device, enabled=False):
            return module._kilearn_fp32(*map(cast, args), **{k: cast(v) for k, v in kwargs.items()})
    finally:
        _ISLAND_AUTOCAST.reset(token)
