"""kilearn-run's own check of a base stored in bf16 (run/README.md, "Backends").

kilearn holds the general rule: a base loaded in its stored dtype (`checkpoint.load(stored_dtypes=True)`, or marked with
`params.hold_base`) is checked by `params.assert_realized` with its trainable weights in fp32 masters, its frozen ones
in the held dtype or the master dtype, and the architecture's fp32 islands in fp32. That is what lets an adapter train
on a 27B base without 111 GB of fp32 masters, and kilearn applies it wherever it checks the model: at a run's start, and
inside `checkpoint.save`, `adapters.save` and the fingerprint they write.

What stays here is stricter and is the recipe's: under `base_dtype`, every frozen weight is exactly the declared
dtype, except the declared fp32 islands (kilearn's `onboard.fp32_modules`), whose weights are fp32 so that kilearn's island
wrapper, which casts their inputs to fp32 and turns autocast off, computes exactly what the reference computes.
"""

from __future__ import annotations

from typing import Iterable

import torch
from torch import nn

__all__ = ["assert_base_dtype", "realize_islands"]


DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}


def island_parameters(model: nn.Module, fp32_modules: Iterable[str]) -> set[str]:
    """The names of every parameter inside a module whose class is a declared fp32 island."""
    classes = set(fp32_modules)
    names: set[str] = set()
    for module_name, module in model.named_modules():
        if type(module).__name__ in classes:
            names |= {f"{module_name}.{n}" if module_name else n for n, _ in module.named_parameters()}
    return names


def realize_islands(model: nn.Module, fp32_modules: Iterable[str]) -> list[str]:
    """Hold the declared fp32 islands' weights in fp32: an exact upcast when the base is stored in bf16."""
    classes = set(fp32_modules)
    done = []
    for name, module in model.named_modules():
        if type(module).__name__ in classes:
            module.float()
            done.append(name)
    return done


def assert_base_dtype(model: nn.Module, base_dtype: str, fp32_modules: Iterable[str] = ()) -> None:
    """Frozen weights are stored in exactly the declared dtype, except the fp32 islands, which are fp32. A base in
    another dtype is refused, never cast."""
    want = DTYPES[base_dtype]
    islands = island_parameters(model, fp32_modules)
    wrong = sorted(n for n, p in model.named_parameters()
                   if p.is_floating_point() and not p.requires_grad
                   and p.dtype != (torch.float32 if n in islands else want))
    if wrong:
        raise ValueError(f"base_dtype {base_dtype!r} expects {want} frozen weights (fp32 in the islands); "
                         f"{len(wrong)} differ, e.g. {wrong[:3]}")
