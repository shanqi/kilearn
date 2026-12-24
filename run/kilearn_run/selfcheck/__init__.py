"""The device tier, `t1`: what the CPU tests cannot see, run on the device a kit trains on, from the installed wheel.

    python -m kilearn_run.selfcheck --backend torch:cuda:0,1    # a kit's two cards; the record in ./selfcheck.json
    python -m kilearn_run.selfcheck --backend torch:mps --out record.json -- -x -k vq
    make t1 DEVICE=mps                                          # the same, from a checkout

The tier's cases are files of this package (`CASES`, the folder `t1/`), run by pytest with the device as `--device`
(`cpu`, `mps`, `cuda:N`, or `cuda:N,M` for a second card). They hold no CPU-only case, so the tier runs where
flash-linear-attention is installed, where kilearn refuses a CPU forward of the tiny model's linear attention: a case
compares the device with the CPU only on parts the CPU can run there (a model without linear attention, a two-bit or
frozen-code layer alone), and otherwise compares two ways of computing one thing on the device. Each states its
tolerance, the one the CPU cases state for the same claim. The cases cover:

- a training step: `loop.step` on the device against the CPU's step, a step made part by part (`begin`, `accumulate`,
  `finish`) against `step`, the chunked head against the model's own forward, the reference sampler on the device,
  and the largest tensor of an RL step at a stated rows x positions x vocabulary;
- artifacts: a checkpoint, an adapter and a trainer's train state saved from the device and taken back onto it;
- RL rounds (`kilearn_run.testing.rl.WordsRun`): rounds with the overlap on one card, on an fp32 base and on a bf16
  base with fp32 masters, the overlap against waiting for each round, and two replicas against one card (two cards,
  over NCCL; two CPU replicas over gloo with `--device cpu`), each on its own card, and a replica that drifts;
- two-bit and frozen-code layers: forward, backward and export on the device against the CPU.

`run` writes a record (JSON) of what ran where: the device's facts, the software (`kilearn_run.run.environment`),
each case's outcome, time, reason and what it measured, and `passed`, true when no case failed and at least one
passed. A case that cannot run here (a second card, CUDA's peak memory) is skipped with its reason; one known to fail
on a device until a fix lands is an expected failure that names the fix. The exit code is 0 when it passed.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import sys
import time
from pathlib import Path
from typing import Sequence

__all__ = ["CASES", "SCHEMA", "devices", "main", "run"]

CASES = Path(__file__).resolve().parent / "t1"  # the tier's case files, shipped as package data
SCHEMA = "kilearn-run.selfcheck/1"


def devices(spec: str) -> tuple[str, ...]:
    """The devices a `--device` value or a backend names, first the one the cases run on: `cpu`, `mps`, `cuda`,
    `cuda:N`, `cuda:N,M` (a second card, for the replicas); `torch:` in front is a backend's name and is read the same.
    Anything else is refused by name."""
    text = spec.removeprefix("torch:")
    head, colon, indices = text.partition(":")
    if head in ("cpu", "mps") and not colon:
        return (head,)
    if head == "cuda" and not colon:
        return ("cuda:0",)
    if head == "cuda" and all(part.isdigit() for part in indices.split(",")):
        named = tuple(f"cuda:{int(part)}" for part in indices.split(","))
        if len(set(named)) == len(named) and len(named) <= 2:
            return named
    raise ValueError(f"a device for the tier is cpu, mps, cuda:N or cuda:N,M (two cards), as a backend names it "
                     f"(torch:cuda:0,1); got {spec!r}")


class _Recorder:
    """A pytest plugin that keeps each case's outcome, time, reason and the properties it recorded."""

    def __init__(self):
        self.cases: dict[str, dict] = {}

    def pytest_runtest_logreport(self, report):
        case = self.cases.setdefault(report.nodeid, {"id": report.nodeid.split("::", 1)[-1],
                                                     "file": report.nodeid.split("::", 1)[0].rsplit("/", 1)[-1],
                                                     "outcome": "passed", "seconds": 0.0})
        case["seconds"] = round(case["seconds"] + report.duration, 3)
        measured = {name: value for name, value in report.user_properties}
        if measured:
            case.setdefault("measured", {}).update(measured)
        if hasattr(report, "wasxfail"):
            case["outcome"] = "xpassed" if report.passed else "xfailed"
            case["reason"] = report.wasxfail
        elif report.skipped:
            case["outcome"] = "skipped"
            case["reason"] = report.longrepr[2] if isinstance(report.longrepr, tuple) else str(report.longrepr)
        elif report.failed:
            case["outcome"] = "failed" if report.when == "call" else "error"
            case["reason"] = report.longreprtext.strip().splitlines()[-1][:500] if report.longreprtext else report.when


def _software() -> dict:
    """kilearn's and kilearn-run's code and the packages they pin, as a run records them; and whether
    flash-linear-attention is installed."""
    from importlib import metadata

    from kilearn_run.run.environment import environment

    record = environment(project=None)
    try:
        record["flash_linear_attention"] = metadata.version("flash-linear-attention")
    except metadata.PackageNotFoundError:
        record["flash_linear_attention"] = None
    return record


def _device_facts(names: Sequence[str]) -> list[dict]:
    import torch

    out = []
    for name in names:
        device = torch.device(name)
        facts = {"device": name, "torch": torch.__version__}
        if device.type == "cuda" and torch.cuda.is_available():
            props = torch.cuda.get_device_properties(device)
            facts |= {"name": props.name, "total_memory_bytes": props.total_memory,
                      "compute_capability": f"{props.major}.{props.minor}", "cuda": torch.version.cuda}
        elif device.type == "mps":
            facts |= {"name": "Apple GPU (MPS)", "machine": platform.machine()}
        else:
            facts |= {"name": platform.processor() or platform.machine()}
        out.append(facts)
    return out


def run(backend: str, out: str | Path, *, pytest_args: Sequence[str] = ()) -> dict:
    """The tier on the devices `backend` names (`devices`), its record written to `out` and returned. `pytest_args`
    go to pytest after the tier's own (`-x`, `-k vq`); a record of a run narrowed so goes on saying how many ran."""
    import pytest

    named = devices(backend)
    recorder = _Recorder()
    started = time.time()
    args = [str(CASES), "-c", str(CASES / "pytest.ini"), "--device", ",".join(named), "-m", "t1",
            f"--rootdir={CASES}", f"--confcutdir={CASES}", "-q", "-rs", *pytest_args]
    code = int(pytest.main(args, plugins=[recorder]))
    cases = sorted(recorder.cases.values(), key=lambda c: (c["file"], c["id"]))
    counts = {kind: sum(c["outcome"] == kind for c in cases)
              for kind in ("passed", "failed", "error", "skipped", "xfailed", "xpassed")}
    record = {"schema": SCHEMA, "tier": "t1", "backend": f"torch:{','.join(named)}", "devices": _device_facts(named),
              "passed": code == 0 and counts["passed"] > 0 and not counts["failed"] and not counts["error"],
              "pytest_exit": code, "pytest_args": list(pytest_args), "counts": counts,
              "started": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(started)),
              "seconds": round(time.time() - started, 1), "software": _software(), "cases": cases}
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    return record


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m kilearn_run.selfcheck", description=__doc__.split("\n", 1)[0])
    parser.add_argument("--backend", required=True,
                        help="the devices, as a recipe's backend names them: torch:cpu, torch:mps, torch:cuda:0, or "
                             "torch:cuda:0,1 for the two-card cases")
    parser.add_argument("--out", type=Path, default=Path("selfcheck.json"), help="where the record goes")
    args, rest = parser.parse_known_args(argv)
    if rest[:1] == ["--"]:
        rest = rest[1:]
    try:
        devices(args.backend)
    except ValueError as error:
        parser.error(str(error))
    if importlib.util.find_spec("pytest") is None:
        parser.error("the tier's cases run under pytest, which is not installed: install kilearn-run[selfcheck]")
    record = run(args.backend, args.out, pytest_args=rest)
    counts = ", ".join(f"{n} {kind}" for kind, n in record["counts"].items() if n) or "no case ran"
    print(f"selfcheck {record['backend']}: {'passed' if record['passed'] else 'FAILED'} ({counts}); "
          f"record in {args.out}", file=sys.stderr)
    return 0 if record["passed"] else 1
