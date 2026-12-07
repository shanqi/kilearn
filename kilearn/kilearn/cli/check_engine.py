"""Measured vLLM token-ID logprob parity, with a required known-bad artifact (Linux + CUDA).

    python -m kilearn.cli.check_engine GOOD --negative-artifact BAD --mean-tolerance M --max-tolerance X \\
        --rationale 'predeclared architecture-specific bounds and negative effect' --report result.json

Both engines score the GOOD training-side probes against the GOOD reference. Qualification requires the good
artifact to pass both bounds and the different-weight bad artifact to fail at least one. This does not test
tokenization, chat templates, generation quality or throughput. No default tolerance is a calibration.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import inspect
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile

import torch
from safetensors.torch import load_file, save_file

from kilearn import checkpoint as ck, fingerprint as fp, manifest as mf

__all__ = ["main"]


SCHEMA = "kiln.engine-parity/1"
SAMPLING = {"max_tokens": 1, "prompt_logprobs": 0, "detokenize": False, "temperature": 0.0, "seed": 0}
WORKER = '''import pathlib,runpy,sys
root=pathlib.Path(sys.argv[1]).resolve()
arguments=sys.argv[2:]
sys.path.insert(0,str(root))
import kilearn
def verify():
    for name,module in tuple(sys.modules.items()):
        if name=='kilearn' or name.startswith('kilearn.'):
            location=getattr(module,'__file__',None)
            if location and not pathlib.Path(location).resolve().is_relative_to(root): raise SystemExit(6)
verify()
sys.argv=['kilearn.cli.check_engine',*arguments]
try:
    runpy.run_module('kilearn.cli.check_engine',run_name='__main__')
    code=0
except SystemExit as error:
    code=error.code
verify()
raise SystemExit(code)
'''


class EngineUnavailable(RuntimeError):
    """The required real engine/device is unavailable; no measured result exists."""


def engine_settings(precision: str, probe_length: int) -> dict:
    return {"dtype": {"fp32": "float32", "bf16": "bfloat16"}[precision],
            "skip_tokenizer_init": True, "trust_remote_code": False, "enforce_eager": True,
            "tensor_parallel_size": 1, "pipeline_parallel_size": 1, "data_parallel_size": 1,
            "enable_prefix_caching": False, "enable_chunked_prefill": False,
            "load_format": "safetensors", "generation_config": "vllm", "logprobs_mode": "raw_logprobs", "seed": 0,
            "max_model_len": probe_length + 1}


def engine_fingerprint(artifact_dir: Path, descriptor: dict, *, reference_dir: Path | None = None):
    """Reject partial/reordered outputs. check() supplies a weights/config-only serving directory.

    This low-level scorer is tested with RequestOutput-shaped doubles; it alone is not the qualifying gate.
    """
    from vllm import LLM, SamplingParams

    ids = fp.probe_ids(reference_dir if reference_dir is not None else artifact_dir, descriptor)
    llm = LLM(model=str(artifact_dir), **engine_settings(descriptor["precision"], ids.shape[1]))
    outputs = llm.generate([{"prompt_token_ids": row.tolist()} for row in ids], SamplingParams(**SAMPLING))
    if not isinstance(outputs, list) or len(outputs) != len(ids):
        raise ValueError("engine returned the wrong number of probe rows")
    rows = []
    for row, output in zip(ids, outputs, strict=True):
        expected_ids = row.tolist()
        returned_ids = getattr(output, "prompt_token_ids", None)
        if (not isinstance(returned_ids, list) or any(type(token) is not int for token in returned_ids)
                or returned_ids != expected_ids or getattr(output, "finished", None) is not True):
            raise ValueError("engine returned different probe IDs or an unfinished request")
        values = getattr(output, "prompt_logprobs", None)
        if not isinstance(values, list) or len(values) != len(row) or values[0] is not None:
            raise ValueError("engine prompt logprobs do not cover the exact causal positions")
        scored = []
        for position, token in enumerate(expected_ids[1:], 1):
            probabilities = values[position]
            value = getattr(probabilities.get(token), "logprob", None) if isinstance(probabilities, dict) else None
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value > 0:
                raise ValueError("engine returned a missing, invalid or non-finite prompt logprob")
            scored.append(value)
        rows.append(scored)
    result = torch.tensor(rows, dtype=torch.float32)
    if not torch.isfinite(result).all():
        raise ValueError("engine logprobs overflow float32")
    return result


def _sha(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def runtime_identity() -> dict:
    """Actual process/device identity; never substitute CPU or MPS for this CUDA serving gate."""
    if platform.system() != "Linux" or not torch.cuda.is_available() or torch.version.cuda is None:
        raise EngineUnavailable("vLLM parity requires Linux and an available CUDA device; no engine measurement ran")
    try:
        from vllm import LLM, SamplingParams
        version = importlib.metadata.version("vllm")
    except (ImportError, importlib.metadata.PackageNotFoundError) as exc:
        raise EngineUnavailable("vLLM is not installed; no engine measurement ran") from exc
    properties = torch.cuda.get_device_properties(0)
    if not getattr(properties, "uuid", None):
        raise EngineUnavailable("CUDA device UUID is unavailable; device identity cannot be established")
    try:
        driver = subprocess.run(["nvidia-smi", "--query-gpu=uuid,driver_version", "--format=csv,noheader"],
                                check=True, capture_output=True, text=True, encoding="utf-8", timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        raise EngineUnavailable("nvidia-smi could not establish the CUDA driver identity") from exc
    if not driver:
        raise EngineUnavailable("CUDA driver identity is empty")
    return {"engine": "vllm", "version": version, "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
            "python": platform.python_version(), "platform": platform.platform(), "driver_inventory": driver,
            "device": {"visible_ordinal": 0, "uuid": str(properties.uuid), "name": properties.name,
                       "capability": list(torch.cuda.get_device_capability(0)), "memory_bytes": properties.total_memory,
                       "visible_count": torch.cuda.device_count()},
            "environment": {name: os.environ.get(name) for name in (
                "CUDA_VISIBLE_DEVICES", "VLLM_ATTENTION_BACKEND", "VLLM_USE_V1", "VLLM_USE_V2_MODEL_RUNNER",
                "VLLM_WORKER_MULTIPROC_METHOD", "VLLM_USE_FLASHINFER_SAMPLER", "CUBLAS_WORKSPACE_CONFIG",
                "NVIDIA_TF32_OVERRIDE")},
            "entrypoint_sha256": {name: _sha(Path(inspect.getfile(value)))
                                  for name, value in (("LLM", LLM), ("SamplingParams", SamplingParams))}}


def _engine_run(artifact: Path, reference: Path, descriptor: dict, workspace: Path, name: str,
                runtime: dict) -> torch.Tensor:
    # Each process releases GPU allocation/distributed state before the next engine starts. vLLM's local
    # *.safetensors discovery can otherwise mistake the fingerprint sidecar for another weight shard.
    serving = workspace / name
    serving.mkdir()
    for filename in (ck.WEIGHTS_FILE, "config.json"):
        expected = _sha(artifact / filename)
        shutil.copyfile(artifact / filename, serving / filename)
        if _sha(serving / filename) != expected or _sha(artifact / filename) != expected:
            raise ValueError("artifact changed while constructing its byte-identical serving view")
    output, job, log = (workspace / f"{name}.{suffix}" for suffix in ("safetensors", "json", "log"))
    payload = {"artifact": str(serving), "reference": str(reference), "descriptor": descriptor,
               "output": str(output), "runtime": runtime}
    job.write_text(json.dumps(payload), encoding="utf-8")
    with log.open("wb") as stream:
        package_root = str(Path(__file__).resolve().parents[2])
        result = subprocess.run([sys.executable, "-I", "-B", "-c", WORKER, package_root, "--worker", str(job)],
                                stdout=stream, stderr=subprocess.STDOUT, timeout=1800)
    if result.returncode != 0:
        raise RuntimeError(f"{name} engine failed (exit {result.returncode}): " + log.read_text(encoding="utf-8")[-4000:])
    values = load_file(str(output))
    if set(values) != {"logprobs"}:
        raise ValueError("engine worker returned an invalid result tensor set")
    return values["logprobs"]


def _difference(actual: torch.Tensor, reference: torch.Tensor, mean_tolerance: float, max_tolerance: float) -> dict:
    if (not isinstance(actual, torch.Tensor) or actual.shape != reference.shape or actual.dtype != torch.float32
            or not torch.isfinite(actual).all()):
        raise ValueError("engine fingerprint must be finite float32 with the exact reference shape")
    differences = (actual.double() - reference.double()).abs()
    mean, maximum = float(differences.mean()), float(differences.max())
    return {"mean_abs_logprob": mean, "max_abs_logprob": maximum,
            "within_bounds": mean <= mean_tolerance and maximum <= max_tolerance,
            "logprobs_sha256": mf.tensor_sha256(actual)}


def check(artifact_dir, negative_artifact_dir, *, mean_tolerance: float, max_tolerance: float, rationale: str) -> dict:
    """A good match and a rejected independently identified bad artifact are both required."""
    if (any(isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t) or t <= 0
            for t in (mean_tolerance, max_tolerance)) or max_tolerance < mean_tolerance
            or not isinstance(rationale, str) or not rationale.strip()):
        raise ValueError("declare finite positive mean/max bounds (max >= mean) and their calibration rationale")
    artifact, negative = Path(artifact_dir).resolve(), Path(negative_artifact_dir).resolve()
    good_manifest, bad_manifest = ck.verify(artifact, mode="full"), ck.verify(negative, mode="full")
    for field in ("model", "precision", "tokenizer_sha256", "chat_codec_sha256"):
        if good_manifest[field] != bad_manifest[field]:
            raise ValueError(f"negative control must use the same {field} contract")
    if mf.diff_tensors(good_manifest["tensors"], bad_manifest["tensors"], content=False):
        raise ValueError("negative control must have the same tensor names, shapes and dtypes")
    changed = sorted(name for name in good_manifest["tensors"]
                     if good_manifest["tensors"][name] != bad_manifest["tensors"][name])
    if not changed:
        raise ValueError("negative control must contain different model weights")
    descriptor = good_manifest["fingerprint"]
    reference = fp.verify(artifact, descriptor)
    runtime = runtime_identity()
    with tempfile.TemporaryDirectory(prefix="kilearn-engine-parity-") as temporary:
        workspace = Path(temporary)
        positive = _difference(_engine_run(artifact, artifact, descriptor, workspace, "positive", runtime),
                               reference, mean_tolerance, max_tolerance)
        control = _difference(_engine_run(negative, artifact, descriptor, workspace, "negative", runtime),
                              reference, mean_tolerance, max_tolerance)
    if ck.verify(artifact, mode="full") != good_manifest or ck.verify(negative, mode="full") != bad_manifest:
        raise ValueError("artifact identity changed during engine evaluation")
    passed = positive["within_bounds"] and not control["within_bounds"]
    result = {"schema": SCHEMA, "status": "passed" if passed else "failed", "scope": "token-ID logprob parity only",
              "artifact_digest": good_manifest["digest"], "negative_artifact_digest": bad_manifest["digest"],
              "model": good_manifest["model"], "precision": good_manifest["precision"], "reference": descriptor,
              "tokenization": {"tested": False, "tokenizer_sha256": good_manifest["tokenizer_sha256"],
                               "chat_codec_sha256": good_manifest["chat_codec_sha256"]},
              "runtime": runtime, "engine_settings": engine_settings(descriptor["precision"], descriptor["probes"]["length"]),
              "sampling": SAMPLING.copy(), "tolerance": {"mean": mean_tolerance, "max": max_tolerance,
                                                          "rationale": rationale.strip()},
              "positive": positive, "negative": {**control, "changed_tensors": changed},
              "checker_code_sha256": _sha(Path(__file__)), "fingerprint_code_sha256": _sha(Path(fp.__file__))}
    return {**result, "digest": mf.sha256_bytes(mf.canonical_json(result))}


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--worker"]:
        job = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
        if runtime_identity() != job["runtime"]:
            raise ValueError("engine worker runtime/device differs from the declared identity")
        values = engine_fingerprint(Path(job["artifact"]), job["descriptor"], reference_dir=Path(job["reference"]))
        save_file({"logprobs": values}, job["output"])
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact_dir", type=Path)
    parser.add_argument("--negative-artifact", type=Path, required=True)
    parser.add_argument("--mean-tolerance", type=float, required=True)
    parser.add_argument("--max-tolerance", type=float, required=True)
    parser.add_argument("--rationale", required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args(argv)
    if any(args.report.resolve().is_relative_to(path.resolve()) for path in (args.artifact_dir, args.negative_artifact)):
        parser.error("the report must be outside both immutable artifacts")
    try:
        result = check(args.artifact_dir, args.negative_artifact, mean_tolerance=args.mean_tolerance,
                       max_tolerance=args.max_tolerance, rationale=args.rationale)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        result = {"schema": SCHEMA, "status": "blocked" if isinstance(exc, EngineUnavailable) else "failed",
                  "scope": "token-ID logprob parity only", "error": str(exc)}
    args.report.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] == "passed" else 2 if result["status"] == "blocked" else 1


if __name__ == "__main__":
    raise SystemExit(main())
