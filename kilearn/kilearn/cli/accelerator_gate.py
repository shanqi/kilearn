"""Measure one exact accelerator configuration; CPU protocol checks never qualify a device.

    python -m kilearn.cli.accelerator_gate PROFILE.json NEW_OUTPUT_DIRECTORY

See the accelerator gate guide, kilearn/docs/accelerator-gate.md. No models are downloaded, and accelerator requests never fall back to CPU.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
import gc
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys
import time

import torch
from transformers import AutoModelForCausalLM

from kilearn import checkpoint as ck, fingerprint as fp, loop, manifest as mf, model as km, onboard, params as kp, signals
from kilearn.signals import Batch, CrossEntropy
from kilearn.testing import tiny_config

__all__ = ["main"]


SCHEMA = "kiln.accelerator-gate/1"
STAGES = ("correctness", "performance", "resume", "serving")


def _read(path):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate JSON field")
            result[key] = value
        return result
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=pairs)


def _hash(value):
    return mf.sha256_bytes(mf.canonical_json(value))


def validate_profile(value):
    keys = {"schema", "device", "precision", "model", "seed", "data_seed", "batch_size", "sequence_length",
            "warmup_steps", "measured_steps", "resume_steps", "threads", "optimizer", "bounds", "rationale",
            "deterministic_algorithms"}
    if not isinstance(value, dict) or set(value) != keys or value["schema"] != "kiln.accelerator-profile/1":
        raise ValueError("an exact kiln.accelerator-profile/1 profile is required")
    if value["precision"] != "fp32":
        raise ValueError("this gate currently measures fp32 Full parameters only")
    if type(value["deterministic_algorithms"]) is not bool:
        raise ValueError("deterministic_algorithms must be a boolean; false permits diagnostics only")
    device = torch.device(value["device"])
    if device.type not in {"cpu", "cuda", "mps"} or (device.type != "cuda" and device.index is not None):
        raise ValueError("choose one cpu, mps, or cuda:N device")
    for key in ("seed", "data_seed", "batch_size", "sequence_length", "warmup_steps", "measured_steps", "resume_steps", "threads"):
        if type(value[key]) is not int or value[key] < (0 if key in {"seed", "data_seed"} else 1):
            raise ValueError(f"invalid {key}")
    if value["measured_steps"] < 3 or value["resume_steps"] < 2:
        raise ValueError("at least three measured steps and two resume steps are required")
    model = value["model"]
    if not isinstance(model, dict) or not (
        model.get("kind") == "tiny_qwen3_5" and set(model) == {"kind", "seed"} and type(model["seed"]) is int
        or model.get("kind") == "checkpoint" and set(model) == {"kind", "path"} and isinstance(model["path"], str)
    ):
        raise ValueError("model must name the seeded tiny fixture or a local verified checkpoint")
    optimizer = value["optimizer"]
    if not isinstance(optimizer, dict) or set(optimizer) != {"name", "lr", "weight_decay"} or optimizer["name"] != "AdamW":
        raise ValueError("declare the complete AdamW configuration")
    bounds = value["bounds"]
    required = {"logprob_mean", "logprob_max", "gradient_atol", "gradient_rtol", "resume_atol", "resume_rtol",
                "max_observed_memory_bytes", "min_supervised_tokens_per_second"}
    if not isinstance(bounds, dict) or set(bounds) != required:
        raise ValueError("declare every gate bound")
    for name, number in {**bounds, **{k: optimizer[k] for k in ("lr", "weight_decay")}}.items():
        if type(number) not in (int, float) or not math.isfinite(number) or number <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if bounds["logprob_mean"] > bounds["logprob_max"] or not isinstance(value["rationale"], str) or not value["rationale"].strip():
        raise ValueError("bounds need an ordered mean/max and a rationale")
    return copy.deepcopy(value)


def _configure(profile):
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("the gate requires world_size=1")
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0":
        raise ValueError("MPS CPU fallback must be disabled before launching the gate")
    torch.set_num_threads(profile["threads"])
    torch.use_deterministic_algorithms(profile["deterministic_algorithms"])
    if torch.backends.cuda.is_built():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
    # cuBLAS reads its workspace setting once, as CUDA starts: a CUDA gate needs it set before launch. A CPU or MPS gate
    # runs no cuBLAS, on a torch built with CUDA too
    if torch.device(profile["device"]).type == "cuda" and os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in {":4096:8", ":16:8"}:
        raise ValueError("set CUBLAS_WORKSPACE_CONFIG=:4096:8 before a CUDA gate")
    random.seed(profile["seed"])
    torch.manual_seed(profile["seed"])
    try:
        import numpy as np
        np.random.seed(profile["seed"] % (2**32))
    except ImportError:
        pass
    device = torch.device(profile["device"])
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("requested MPS accelerator is unavailable")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("requested CUDA accelerator is unavailable")
        device = torch.device("cuda", device.index if device.index is not None else 0)
        torch.cuda.set_device(device)
    return device


def _synchronize(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def _memory(device):
    if device.type == "cuda":
        return {"allocated_bytes": torch.cuda.memory_allocated(device), "reserved_bytes": torch.cuda.memory_reserved(device),
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(device)}
    if device.type == "mps":
        return {"allocated_bytes": torch.mps.current_allocated_memory(),
                "driver_allocated_bytes": torch.mps.driver_allocated_memory(),
                "recommended_max_bytes": torch.mps.recommended_max_memory(), "peak_allocated_bytes": None}
    return {"allocated_bytes": None, "peak_allocated_bytes": None}


def _environment(device):
    info = {"device": str(device), "platform": platform.platform(), "machine": platform.machine(),
            "python": platform.python_version(), "pins": onboard.pins(), "torch_runtime": str(torch.__version__),
            "torch_git_version": torch.version.git_version, "torch_build_sha256": _hash(torch.__config__.show()),
            "cuda_runtime": torch.version.cuda, "world_size": 1,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "mps_cpu_fallback": False, "threads": torch.get_num_threads(),
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"), "tf32": False}
    for package in ("flash-attn", "flash-linear-attention", "causal-conv1d", "vllm"):
        try:
            version = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            version = None
        info[package] = version
    if device.type == "mps":
        proc = subprocess.run(["/usr/sbin/system_profiler", "SPDisplaysDataType", "-json"],
                              capture_output=True, text=True, encoding="utf-8", check=True, timeout=30)
        info["hardware"] = [{k: row.get(k) for k in ("sppci_model", "sppci_cores", "spdisplays_mtlgpufamilysupport")}
                            for row in json.loads(proc.stdout)["SPDisplaysDataType"]]
    elif device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        physical_id = getattr(props, "uuid", None)
        if not physical_id:
            raise ValueError("exact CUDA qualification requires a selected physical device UUID")
        info["hardware"] = {"name": props.name, "total_memory": props.total_memory,
                            "compute_capability": list(torch.cuda.get_device_capability(device)), "uuid": str(physical_id),
                            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
        proc = subprocess.run(["nvidia-smi", "--query-gpu=uuid,name,driver_version", "--format=csv,noheader"],
                              capture_output=True, text=True, encoding="utf-8", check=True, timeout=15)
        info["nvidia_driver_inventory"] = proc.stdout.strip().splitlines()
    return info


def _implementation():
    modules = {"gate": __file__, "loop": loop.__file__, "checkpoint": ck.__file__, "model": km.__file__,
               "fingerprint": fp.__file__, "params": kp.__file__, "onboard": onboard.__file__,
               "signals": signals.__file__, "manifest": mf.__file__}
    return {name: mf.sha256_bytes(Path(path).read_bytes()) for name, path in modules.items()}


def _build(profile):
    source = profile["model"]
    if source["kind"] == "checkpoint":
        model, manifest = ck.load(source["path"])
        if manifest["precision"] != profile["precision"]:
            raise ValueError("checkpoint precision does not match the profile")
        model.set_attn_implementation("eager")
    else:
        config = tiny_config()
        config._attn_implementation = "eager"
        model = km.build(config, seed=source["seed"])
    if model.config._attn_implementation != "eager":
        raise ValueError("this gate requires the exact eager-attention configuration")
    onboard.require(model, profile["precision"])
    return model


def _batch(profile, index, device, vocab, *, stochastic=True):
    generator = torch.Generator().manual_seed(profile["data_seed"] + index)
    ids = torch.randint(vocab, (profile["batch_size"], profile["sequence_length"] + 1), generator=generator).to(device)
    mask = torch.ones_like(ids[:, :-1], dtype=torch.bool)
    mask[:, -1] = False
    fields = {}
    if stochastic:
        # The draw itself travels with the batch: the resume control compares it, not only the thresholded mask,
        # which at a small profile is identical across RNG streams more often than not (two bits per step).
        fields["gate_noise"] = torch.rand(mask.shape, device=device)
        mask &= fields["gate_noise"] >= 0.15
    mask[:, 0] = True
    return Batch(ids[:, :-1], ids[:, 1:], mask, fields)


def compare_values(reference, actual, *, mean_bound, max_bound):
    if (not isinstance(actual, torch.Tensor) or actual.shape != reference.shape or reference.numel() == 0
            or not torch.isfinite(reference).all() or not torch.isfinite(actual).all()):
        return {"passed": False, "reason": "shape, empty or non-finite values"}
    delta = (reference.detach().cpu().double() - actual.detach().cpu().double()).abs()
    mean, worst = float(delta.mean()), float(delta.max())
    return {"passed": mean <= mean_bound and worst <= max_bound, "mean_abs": mean, "max_abs": worst,
            "mean_bound": mean_bound, "max_bound": max_bound, "positions": reference.numel()}


def _cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: _cpu(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(_cpu(v) for v in value)
    return value


def _same_tree(a, b, *, atol, rtol):
    if isinstance(a, torch.Tensor):
        return (isinstance(b, torch.Tensor) and a.shape == b.shape and a.dtype == b.dtype
                and bool(torch.isfinite(a).all() and torch.isfinite(b).all())
                and (torch.allclose(a, b, atol=atol, rtol=rtol) if a.is_floating_point() else torch.equal(a, b)))
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same_tree(a[k], b[k], atol=atol, rtol=rtol) for k in a)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(_same_tree(x, y, atol=atol, rtol=rtol) for x, y in zip(a, b))
    if isinstance(a, float):
        return math.isfinite(a) and math.isfinite(b) and math.isclose(a, b, abs_tol=atol, rel_tol=rtol)
    return a == b


def _optimizer(model, profile):
    spec = profile["optimizer"]
    return torch.optim.AdamW(model.parameters(), lr=spec["lr"], weight_decay=spec["weight_decay"], foreach=False, fused=False)


def _advance(model, optimizer, run, profile, device, count):
    losses, masks, noise = [], [], []
    for _ in range(count):
        batch = _batch(profile, run.next_step, device, model.config.vocab_size)
        masks.append(mf.tensor_sha256(batch.loss_mask.cpu()))
        noise.append(mf.tensor_sha256(batch.fields["gate_noise"].cpu()))
        metric = loop.step(model, run, [batch], [CrossEntropy()], optimizer)
        if not math.isfinite(metric.loss["ce"]) or metric.grad_norm <= 0 or metric.quarantined:
            raise ValueError("training produced invalid loss/gradient or quarantined parameters")
        losses.append(metric.loss["ce"])
    return {"losses": losses, "mask_sha256": masks, "noise_sha256": noise}


def _snapshot(model, optimizer, run, trajectory):
    return {"model": _cpu(model.state_dict()), "optimizer": _cpu(optimizer.state_dict()), "next_step": run.next_step,
            "rng": _cpu(ck.capture_rng_state()), "trajectory": trajectory}


def _worker_command(request_path):
    # A wheel and a copied mutation checkout must both run their own implementation in the fresh process.
    bootstrap = ("import pathlib,sys; root=pathlib.Path(sys.argv[1]).resolve(); sys.path.insert(0,str(root)); "
                 "import kilearn; assert pathlib.Path(kilearn.__file__).resolve().is_relative_to(root); "
                 "from kilearn.cli.accelerator_gate import main; raise SystemExit(main(sys.argv[2:]))")
    return [sys.executable, "-I", "-B", "-c", bootstrap, str(Path(__file__).resolve().parents[2]), "_resume", str(request_path.resolve())]


def _resume_worker(request_path):
    request = _read(request_path)
    profile = validate_profile(request["profile"])
    if request["profile_sha256"] != _hash(profile) or request["implementation"] != _implementation():
        raise ValueError("resume profile or implementation identity changed")
    device = _configure(profile)
    if request["environment"] != _environment(device):
        raise ValueError("resume device/runtime environment changed")
    model, manifest = ck.load(request["checkpoint"])
    if manifest["digest"] != request["checkpoint_digest"]:
        raise ValueError("resume checkpoint identity changed")
    model.set_attn_implementation("eager")
    model.to(device)
    optimizer = _optimizer(model, profile)
    state = ck.load_train_state(request["checkpoint"])
    if state["profile_sha256"] != request["profile_sha256"] or state["position"] != state["step"]:
        raise ValueError("resume data position/profile disagrees with checkpoint")
    if request["negative"] != "optimizer":
        optimizer.load_state_dict(state["optimizer"])
    run = loop.start(model, kp.Full(), profile["precision"], optimizer, start_step=state["step"])
    if request["negative"] != "rng":
        ck.restore_rng_state(state["rng"])
    trajectory = _advance(model, optimizer, run, profile, device, profile["resume_steps"])
    _synchronize(device)
    torch.save(_snapshot(model, optimizer, run, trajectory), request["output"])


def _correctness(cpu_model, device_model, profile, device):
    bounds = profile["bounds"]
    ids = fp.probes(cpu_model.config.vocab_size, seed=profile["seed"], n=4, length=profile["sequence_length"] + 1)
    reference = fp.compute(cpu_model, ids, precision=profile["precision"])
    actual = fp.compute(device_model, ids, precision=profile["precision"])
    forward = compare_values(reference, actual, mean_bound=bounds["logprob_mean"], max_bound=bounds["logprob_max"])
    models = ((cpu_model, torch.device("cpu")), (device_model, device))
    gradients = []
    for model, where in models:
        model.eval()
        model.zero_grad(set_to_none=True)
        loop.step_loss(model, [_batch(profile, 0, where, model.config.vocab_size, stochastic=False)], [CrossEntropy()])
        gradients.append({n: p.grad.detach().cpu() for n, p in model.named_parameters() if p.grad is not None})
    names = {n for n, p in cpu_model.named_parameters() if p.requires_grad}
    complete = set(gradients[0]) == set(gradients[1]) == names and bool(names)
    valid = complete and _same_tree(*gradients, atol=bounds["gradient_atol"], rtol=bounds["gradient_rtol"])
    worst = max(float((gradients[0][n] - gradients[1][n]).abs().max()) for n in names) if complete else None
    worst = worst if worst is None or math.isfinite(worst) else None
    device_model.zero_grad(set_to_none=True)
    return {"passed": forward["passed"] and valid, "forward": forward, "gradient_passed": valid,
            "gradient_max_abs": worst, "gradient_parameter_count": len(names), "probe_ids_sha256": mf.tensor_sha256(ids)}


def _performance(model, optimizer, run, profile, device):
    _advance(model, optimizer, run, profile, device, profile["warmup_steps"])
    _synchronize(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    samples = [_memory(device)]
    durations, tokens, metrics = [], [], []
    for _ in range(profile["measured_steps"]):
        _synchronize(device)
        begin = time.perf_counter()
        batch = _batch(profile, run.next_step, device, model.config.vocab_size)
        metric = loop.step(model, run, [batch], [CrossEntropy()], optimizer)
        _synchronize(device)
        durations.append(time.perf_counter() - begin)
        tokens.append(int(batch.loss_mask.sum().cpu()))
        metrics.append(asdict(metric))
        samples.append(_memory(device))
    elapsed = sum(durations)
    throughput = sum(tokens) / elapsed
    memory_key = "peak_reserved_bytes" if device.type == "cuda" else "driver_allocated_bytes"
    observed = max((s[memory_key] for s in samples), default=None) if device.type != "cpu" else None
    valid = (all(math.isfinite(t) and t > 0 for t in durations) and math.isfinite(throughput)
             and throughput >= profile["bounds"]["min_supervised_tokens_per_second"]
             and all(math.isfinite(m["loss"]["ce"]) and m["grad_norm"] > 0 and not m["quarantined"] for m in metrics)
             and (observed is None and device.type == "cpu" or observed is not None
                  and observed <= profile["bounds"]["max_observed_memory_bytes"]))
    return {"passed": valid, "warmup_steps": profile["warmup_steps"], "step_seconds": durations,
            "median_step_seconds": statistics.median(durations), "supervised_tokens": tokens,
            "supervised_tokens_per_second": throughput, "memory_samples": samples, "memory_metric": memory_key,
            "max_observed_memory_bytes": observed, "exact_allocator_peak_available": device.type == "cuda",
            "metrics": metrics, "scope": "synchronized full step including CPU data/metric work; excludes checkpoints/serving"}


def _resume(model, optimizer, run, profile, device, output, initial_digest, implementation, environment):
    path = output / "resume-checkpoint"
    manifest = ck.save(model, path, precision=profile["precision"], parent=initial_digest, step=run.next_step,
                       data_sha256=_hash({"profile": profile, "recipe": "seed-plus-step/random-device-mask/1"}),
                       train_state={"optimizer": optimizer.state_dict(), "position": run.next_step,
                                    "profile_sha256": _hash(profile)})
    continuation = _advance(model, optimizer, run, profile, device, profile["resume_steps"])
    _synchronize(device)
    expected = _snapshot(model, optimizer, run, continuation)
    outcomes = {}
    for negative in ("none", "optimizer", "rng"):
        request = {"profile": profile, "profile_sha256": _hash(profile), "implementation": implementation,
                   "environment": environment,
                   "checkpoint": str(path.resolve()), "checkpoint_digest": manifest["digest"], "negative": negative,
                   "output": str((output / f"resume-{negative}.pt").resolve())}
        request_path = output / f"resume-{negative}.json"
        request_path.write_text(json.dumps(request, indent=2), encoding="utf-8")
        begin = time.perf_counter()
        with (output / f"resume-{negative}.log").open("wb") as log:
            subprocess.run(_worker_command(request_path),
                           stdout=log, stderr=subprocess.STDOUT, check=True, timeout=300)
        actual = torch.load(request["output"], map_location="cpu", weights_only=True)
        equal = {k: _same_tree(expected[k], actual[k], atol=profile["bounds"]["resume_atol"],
                              rtol=profile["bounds"]["resume_rtol"]) for k in expected}
        outcomes[negative] = {"matches": equal, "all_match": all(equal.values()),
                              "seconds": time.perf_counter() - begin,
                              "snapshot_sha256": mf.sha256_bytes(Path(request["output"]).read_bytes())}
    return {"passed": outcomes["none"]["all_match"] and not outcomes["optimizer"]["matches"]["model"]
            and not outcomes["rng"]["matches"]["trajectory"], "checkpoint_digest": manifest["digest"],
            "next_step": run.next_step, "branches": outcomes}


@torch.no_grad()
def _greedy(model, prompt, count):
    ids = prompt.clone()
    for _ in range(count):
        ids = torch.cat((ids, model(input_ids=ids, use_cache=False).logits[:, -1].argmax(-1, keepdim=True)), dim=1)
    return ids.cpu()


def _serving(model, profile, device, output, initial_digest, step):
    model.eval()
    good = output / "trained-artifact"
    manifest = ck.save(model, good, precision=profile["precision"], parent=initial_digest, step=step)
    ids = fp.probe_ids(good, manifest["fingerprint"])
    reference = fp.verify(good, manifest["fingerprint"])
    prompt = ids[:2, :4].to(device)
    expected_tokens = _greedy(model, prompt, 4)
    independent = AutoModelForCausalLM.from_pretrained(good, local_files_only=True, trust_remote_code=False,
                                                      dtype=torch.float32, attn_implementation="eager").to(device).eval()
    km.verify_base(independent, manifest)
    values = fp.compute(independent, ids, precision=profile["precision"])
    bounds = profile["bounds"]
    parity = compare_values(reference, values, mean_bound=bounds["logprob_mean"], max_bound=bounds["logprob_max"])
    generated = independent.generate(prompt, do_sample=False, max_new_tokens=4, min_new_tokens=4,
                                     use_cache=False, eos_token_id=None, pad_token_id=0).cpu()
    greedy_ok = torch.equal(expected_tokens, generated)
    with torch.no_grad():
        independent.get_output_embeddings().weight.zero_()
    negative = output / "negative-artifact"
    negative_manifest = ck.save(independent, negative, precision=profile["precision"])
    del independent
    gc.collect()
    independent = AutoModelForCausalLM.from_pretrained(negative, local_files_only=True, trust_remote_code=False,
                                                      dtype=torch.float32, attn_implementation="eager").to(device).eval()
    bad = fp.compute(independent, ids, precision=profile["precision"])
    negative_parity = compare_values(reference, bad, mean_bound=bounds["logprob_mean"], max_bound=bounds["logprob_max"])
    ck.verify(good)
    ck.verify(negative)
    return {"passed": parity["passed"] and greedy_ok and not negative_parity["passed"],
            "engine": "transformers-eager/from_pretrained+generate", "tokenizer_and_chat_template_tested": False,
            "kv_cache_tested": False, "artifact_digest": manifest["digest"], "negative_artifact_digest": negative_manifest["digest"],
            "teacher_forced": parity, "greedy_token_ids_match": greedy_ok, "expected_token_ids": expected_tokens.tolist(),
            "actual_token_ids": generated.tolist(), "negative_control": negative_parity,
            "engine_config": {"dtype": "float32", "attn_implementation": "eager", "use_cache": False,
                              "do_sample": False, "max_new_tokens": 4, "trust_remote_code": False, "local_files_only": True}}


def run(profile, output):
    profile = validate_profile(profile)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    report = {"schema": SCHEMA, "profile": profile, "profile_sha256": _hash(profile), "implementation": _implementation(),
              "passed": False, "status": "unverified", "stages": {}, "distributed_verified": False,
              "scope": "exact single-device Full fp32 configuration; token-ID Transformers eager serving only"}
    active = "preflight"
    deterministic_before = torch.are_deterministic_algorithms_enabled()  # a gate setting, not a process one
    try:
        device = _configure(profile)
        report["environment"] = _environment(device)
        cpu_model = _build(profile)
        initial = ck.save(cpu_model, output / "initial-artifact", precision=profile["precision"])
        report["initial_artifact_digest"] = initial["digest"]
        report["runtime_config_sha256"] = km.config_sha256(cpu_model.config)
        baseline = onboard.require(cpu_model, profile["precision"])
        report["architecture_baseline_scope"] = baseline["scope"]
        report["architecture_baseline_sha256"] = _hash(baseline)
        model = copy.deepcopy(cpu_model).to(device)
        active = "correctness"
        report["stages"][active] = _correctness(cpu_model, model, profile, device)
        del cpu_model
        gc.collect()
        torch.manual_seed(profile["seed"])
        optimizer = _optimizer(model, profile)
        report["optimizer_settings"] = optimizer.defaults
        report["model_execution"] = {"params": "Full", "precision": profile["precision"],
            "parameter_count": sum(p.numel() for p in model.parameters()),
            "parameter_devices": sorted({str(p.device) for p in model.parameters()}),
            "parameter_dtypes": sorted({str(p.dtype) for p in model.parameters()}),
            "attention_implementation": model.config._attn_implementation,
            "fp32_module_classes": list(onboard.fp32_modules(model)), "packed": False}
        training = loop.start(model, kp.Full(), profile["precision"], optimizer)
        active = "performance"
        report["stages"][active] = _performance(model, optimizer, training, profile, device)
        active = "resume"
        report["stages"][active] = _resume(model, optimizer, training, profile, device, output, initial["digest"],
                                         report["implementation"], report["environment"])
        active = "serving"
        report["stages"][active] = _serving(model, profile, device, output, initial["digest"], training.next_step)
        active = "identity"
        if _implementation() != report["implementation"] or _hash(onboard.require(model, profile["precision"])) != report["architecture_baseline_sha256"]:
            raise ValueError("implementation or architecture baseline changed during measurement")
        report["passed"] = (device.type in {"cuda", "mps"} and profile["deterministic_algorithms"]
                            and all(report["stages"][s]["passed"] is True for s in STAGES))
        report["status"] = ("passed" if report["passed"] else "cpu_validation_only" if device.type == "cpu"
                            else "diagnostic_only" if not profile["deterministic_algorithms"] else "failed")
    except Exception as error:
        report["status"] = "unavailable" if active == "preflight" else "failed"
        report["stages"][active] = {"passed": False, "error_type": type(error).__name__, "error": str(error)}
    finally:
        torch.use_deterministic_algorithms(deterministic_before)
    report["report_id"] = _hash(report)
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "_resume":
        _resume_worker(Path(argv[1]))
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    result = run(_read(args.profile), args.output)
    print(json.dumps({"status": result["status"], "passed": result["passed"],
                      "report": str(args.output / "report.json"), "report_id": result["report_id"]}))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
