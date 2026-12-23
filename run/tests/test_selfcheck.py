"""The device tier's runner (kilearn_run.selfcheck): the devices it reads, the record it writes, and the whole tier on
the CPU, from the installed package, so that its cases run on every commit and cannot fall behind the code they check.
The tier on a device (MPS, CUDA, two cards) runs where the device is: `make t1 DEVICE=...`."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys

import pytest

from kilearn_run import selfcheck

pytestmark = pytest.mark.t0


@pytest.mark.parametrize("spec, named", [
    ("cpu", ("cpu",)), ("torch:cpu", ("cpu",)), ("mps", ("mps",)), ("torch:mps", ("mps",)), ("cuda", ("cuda:0",)),
    ("cuda:1", ("cuda:1",)), ("torch:cuda:0,1", ("cuda:0", "cuda:1")), ("cuda:3,2", ("cuda:3", "cuda:2"))])
def test_the_tier_reads_a_device_as_a_backend_names_it(spec, named):
    assert selfcheck.devices(spec) == named


@pytest.mark.parametrize("spec", ["", "gpu", "cpu:0", "mps:0", "cpu,mps", "cuda:", "cuda:x", "cuda:0,0", "cuda:0,1,2",
                                  "cuda:0,mps", "torch:", "mlx", "torch:cuda:-1"])
def test_the_tier_refuses_a_device_it_cannot_run_on_by_name(spec):
    with pytest.raises(ValueError, match="cpu, mps, cuda:N or cuda:N,M"):
        selfcheck.devices(spec)
    with pytest.raises(SystemExit) as stopped:
        selfcheck.main(["--backend", spec, "--out", os.devnull])
    assert stopped.value.code == 2


def test_the_tiers_cases_ship_in_the_package_with_their_own_settings():
    """The cases, their conftest and their pytest.ini are files of the installed package (package data), and every
    case file marks its cases t1."""
    names = {p.name for p in selfcheck.CASES.iterdir()}
    assert {"conftest.py", "pytest.ini", "test_t1_step.py", "test_t1_artifacts.py", "test_t1_rl.py",
            "test_t1_w2.py"} <= names
    for case in selfcheck.CASES.glob("test_*.py"):
        assert "pytestmark = pytest.mark.t1" in case.read_text(encoding="utf-8"), case.name


def _selfcheck(tmp_path, *args, cases=None):
    """`python -m kilearn_run.selfcheck` in a fresh process, from a directory outside the checkout, on as many threads
    as the tier's conftest sets (one); with `cases`, on that folder of cases in place of the package's."""
    out = tmp_path / "record.json"
    if cases is None:
        command = [sys.executable, "-m", "kilearn_run.selfcheck"]
    else:
        command = [sys.executable, "-c", "import sys; from pathlib import Path; import kilearn_run.selfcheck as s; "
                   "s.CASES = Path(sys.argv.pop(1)); raise SystemExit(s.main(sys.argv[1:]))", str(cases)]
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    done = subprocess.run([*command, "--out", str(out), *args], cwd=tmp_path, capture_output=True, text=True, env=env,
                          timeout=900)
    record = json.loads(out.read_text(encoding="utf-8")) if out.exists() else None
    return done, record


def test_the_tier_runs_on_the_cpu_from_the_installed_package_and_records_each_case(tmp_path):
    """The whole tier on the CPU: every case passes (none is skipped there: the replicas run as two CPU processes),
    and the record names the device, the software and each case with its outcome, time and what it measured."""
    done, record = _selfcheck(tmp_path, "--backend", "torch:cpu")
    assert done.returncode == 0, done.stdout[-4000:] + done.stderr[-2000:]
    assert record["schema"] == selfcheck.SCHEMA and record["tier"] == "t1" and record["passed"] is True
    assert record["backend"] == "torch:cpu" and [d["device"] for d in record["devices"]] == ["cpu"]
    counts = record["counts"]
    assert counts["failed"] == counts["error"] == counts["skipped"] == counts["xpassed"] == 0
    assert counts["passed"] == len(record["cases"]) >= 40
    assert {c["file"] for c in record["cases"]} == {"test_t1_step.py", "test_t1_artifacts.py", "test_t1_rl.py",
                                                    "test_t1_w2.py"}
    assert all(c["outcome"] == "passed" and c["seconds"] >= 0 for c in record["cases"])
    measured = {c["id"]: c["measured"] for c in record["cases"] if c.get("measured")}
    largest = measured["test_an_rl_steps_largest_tensor_is_a_chunk_of_the_head_not_every_positions_logits"]
    assert largest["largest_tensor_bytes_chunked"] * 4 < largest["positions_x_vocab_fp32_bytes"]
    assert record["software"]["packages"]["kilearn-run"] and "flash_linear_attention" in record["software"]
    assert "selfcheck torch:cpu: passed" in done.stderr


def test_a_tier_with_a_failing_case_fails_and_its_record_says_which_and_why(tmp_path):
    """The runner on cases of its own: one passes, one fails, one skips and one is an expected failure. The command
    exits 1, `passed` is false, and each case is recorded with its outcome and, for a skip, its reason."""
    cases = tmp_path / "cases"
    cases.mkdir()
    for name in ("conftest.py", "pytest.ini"):
        shutil.copy(selfcheck.CASES / name, cases / name)
    (cases / "test_t1_made.py").write_text(
        "import pytest\n\npytestmark = pytest.mark.t1\n\n\n"
        "def test_passes(device, record_property):\n"
        "    record_property('gap', 0.5)\n    assert device.type == 'cpu'\n\n\n"
        "def test_fails():\n    assert 1 == 2\n\n\n"
        "def test_skips():\n    pytest.skip('no second card here')\n\n\n"
        "@pytest.mark.xfail(reason='a known defect', strict=True)\n"
        "def test_known():\n    raise RuntimeError('known')\n", encoding="utf-8")
    run = tmp_path / "run"
    run.mkdir()
    done, record = _selfcheck(run, "--backend", "cpu", cases=cases)
    assert done.returncode == 1 and record["passed"] is False and record["pytest_exit"] == 1
    assert "FAILED" in done.stderr
    by = {c["id"]: c for c in record["cases"]}
    assert {k: c["outcome"] for k, c in by.items()} == {"test_passes": "passed", "test_fails": "failed",
                                                        "test_skips": "skipped", "test_known": "xfailed"}
    assert by["test_passes"]["measured"] == {"gap": 0.5}
    assert "no second card here" in by["test_skips"]["reason"]
    assert record["counts"] == {"passed": 1, "failed": 1, "error": 0, "skipped": 1, "xfailed": 1, "xpassed": 0}


def test_a_tier_that_runs_no_case_has_not_passed(tmp_path):
    """Arguments after `--` go to pytest: a selection that leaves no case is not a pass."""
    done, record = _selfcheck(tmp_path, "--backend", "cpu", "--", "-k", "no_case_has_this_name")
    assert done.returncode == 1 and record["passed"] is False and record["counts"]["passed"] == 0
    assert record["pytest_args"] == ["-k", "no_case_has_this_name"] and "no case ran" in done.stderr
