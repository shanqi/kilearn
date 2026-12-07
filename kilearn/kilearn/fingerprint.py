"""The fingerprint: teacher-forced logprobs on fixed probes, captured on the training side (testing design §5).

Every runtime that loads an artifact — trainer, an independent loader, vLLM, SGLang — must reproduce it.
"""

from __future__ import annotations

from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn

from kilearn import manifest as mf, onboard, params as kp

__all__ = ["compute", "max_abs_diff", "probe_ids", "probes", "read", "verify"]


FILE = "kiln_fingerprint.safetensors"
PROBE_SEED, N_PROBES, PROBE_LEN = 0, 64, 33  # 33 tokens → 32 scored positions


def probes(vocab_size: int, *, seed: int = PROBE_SEED, n: int = N_PROBES, length: int = PROBE_LEN) -> torch.Tensor:
    """Fixed probe token ids, a pure function of (vocab_size, seed, n, length)."""
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, vocab_size, (n, length), generator=g)


@torch.no_grad()
def compute(model: nn.Module, probe_ids: torch.Tensor, *, precision: str = "fp32") -> torch.Tensor:
    """Logprob of each next probe token, [n, length-1], under an explicit precision contract."""
    kp.assert_realized(model, precision)
    modes = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        with kp.compute(precision, model, onboard.fp32_modules(model, precision),
                        onboard.lowered(model, precision)):
            logits = model(input_ids=probe_ids.to(next(model.parameters()).device)).logits.float()
    finally:
        for module, training in modes:
            module.training = training
    logprobs = torch.log_softmax(logits[:, :-1], dim=-1)
    return logprobs.gather(-1, probe_ids[:, 1:, None].to(logits.device)).squeeze(-1).cpu()


def write(model: nn.Module, artifact_dir: str | Path, *, precision: str = "fp32") -> dict:
    """Record the actual probe inputs and execution contract alongside their reference logprobs."""
    ids = probes(model.config.vocab_size)
    values = compute(model, ids, precision=precision)
    if not torch.isfinite(values).all():
        raise ValueError("cannot fingerprint non-finite model logprobs")
    save_file({"logprobs": values, "probe_ids": ids}, str(Path(artifact_dir) / FILE))
    return {"schema": "kiln.fingerprint/2", "file": FILE, "sha256": mf.tensor_sha256(values),
            "dtype": "float32", "shape": list(values.shape), "precision": precision,
            "runtime": onboard.pins(), "fp32_modules": list(onboard.fp32_modules(model, precision)),
            **({"lowered": {c: list(v) for c, v in onboard.lowered(model, precision).items()}}
               if kp.contract(precision).narrow else {}),
            "probes": {"generator": "torch.randint/cpu/v1", "seed": PROBE_SEED, "count": N_PROBES,
                       "length": PROBE_LEN, "vocab_size": model.config.vocab_size, "sha256": mf.tensor_sha256(ids)}}


def _verified_tensors(artifact_dir: str | Path, descriptor: dict) -> dict[str, torch.Tensor]:
    """Verify the declared reference and its probe recipe before trusting or comparing it."""
    if not isinstance(descriptor, dict) or descriptor.get("schema") != "kiln.fingerprint/2":
        raise ValueError("a declared kiln.fingerprint/2 identity is required")
    if descriptor.get("file") != FILE:
        raise ValueError("fingerprint file must use the canonical artifact path")
    kp.contract(descriptor.get("precision"))
    runtime, islands = descriptor.get("runtime"), descriptor.get("fp32_modules")
    if (not isinstance(runtime, dict) or set(runtime) != set(onboard.PINNED)
            or any(not isinstance(version, str) or not version for version in runtime.values())
            or not isinstance(islands, list) or any(not isinstance(name, str) or not name for name in islands)
            or len(islands) != len(set(islands))):
        raise ValueError("fingerprint must declare its runtime versions and fp32 module classes")
    tensors = load_file(str(Path(artifact_dir) / FILE))
    if set(tensors) != {"logprobs", "probe_ids"}:
        raise ValueError("fingerprint must contain exactly logprobs and probe_ids")
    values, ids = tensors["logprobs"], tensors["probe_ids"]
    spec = descriptor.get("probes", {})
    if (spec.get("generator") != "torch.randint/cpu/v1"
            or any(type(spec.get(k)) is not int for k in ("seed", "count", "length", "vocab_size"))
            or spec["count"] < 1 or spec["length"] < 2 or spec["vocab_size"] < 1):
        raise ValueError("invalid fingerprint probe recipe")
    if (values.dtype != torch.float32 or descriptor.get("dtype") != "float32" or not torch.isfinite(values).all()
            or list(values.shape) != descriptor.get("shape") or list(values.shape) != [spec["count"], spec["length"] - 1]
            or mf.tensor_sha256(values) != descriptor.get("sha256")):
        raise ValueError("fingerprint logprobs identity mismatch")
    if (ids.dtype != torch.int64 or list(ids.shape) != [spec["count"], spec["length"]]
            or mf.tensor_sha256(ids) != spec.get("sha256")):
        raise ValueError("fingerprint probe identity mismatch")
    expected = probes(spec["vocab_size"], seed=spec["seed"], n=spec["count"], length=spec["length"])
    if not torch.equal(ids, expected):
        raise ValueError("fingerprint probe recipe does not reproduce its inputs")
    return tensors


def verify(artifact_dir: str | Path, descriptor: dict) -> torch.Tensor:
    """Return the exact reference values whose identity was checked."""
    return _verified_tensors(artifact_dir, descriptor)["logprobs"]


def probe_ids(artifact_dir: str | Path, descriptor: dict) -> torch.Tensor:
    """The verified inputs that an independent runtime must score, without assuming package defaults."""
    return _verified_tensors(artifact_dir, descriptor)["probe_ids"]


def read(artifact_dir: str | Path) -> torch.Tensor:
    return load_file(str(Path(artifact_dir) / FILE))["logprobs"]


def max_abs_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max())
