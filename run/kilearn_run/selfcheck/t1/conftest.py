"""The device tier's option and fixtures (kilearn_run.selfcheck): `--device` names where the cases run.

    pytest <this folder> --device mps          # or cpu, cuda:0, cuda:0,1 (a second card, for the replicas)

`device` is the first device named, `second_device` the second (cases that need it skip without one), and
`replicas` the two devices the replicated backend runs on: two cards, or two CPU processes with `--device cpu`. Where
flash-linear-attention is installed kilearn refuses a CPU forward of the tiny model's linear attention, so the bases
are saved from the device (an artifact's fingerprint is a forward) and a run's server serves on the device
(`server_device`); without it the server serves on the CPU, as the RL tests' runs do."""

from __future__ import annotations

import importlib.util
import os

import pytest
import torch

from kilearn_run.selfcheck import devices as _devices

# One thread, as the test suites run: a sum over another number of threads is another sum in its last bits. The
# processes a case starts (the replicas) run on as many.
torch.set_num_threads(1)
os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"

CPU_RUNS_LINEAR_ATTENTION = importlib.util.find_spec("fla") is None  # flash-linear-attention not installed


def pytest_addoption(parser):
    parser.addoption("--device", default="cpu", metavar="DEVICE",
                     help="where the tier runs: cpu, mps, cuda:N, or cuda:N,M with a second card for the replicas")


def pytest_configure(config):
    try:
        names = _devices(config.getoption("--device"))
    except ValueError as error:
        raise pytest.UsageError(str(error)) from None
    kind = names[0].split(":")[0]
    if kind == "mps" and not torch.backends.mps.is_available():
        raise pytest.UsageError("--device mps: this machine has no MPS device")
    if kind == "cuda":
        if not torch.cuda.is_available():
            raise pytest.UsageError(f"--device {','.join(names)}: CUDA is not available on this machine")
        missing = [n for n in names if int(n.split(":")[1]) >= torch.cuda.device_count()]
        if missing:
            raise pytest.UsageError(f"--device names {missing}; this machine has {torch.cuda.device_count()} card(s)")
    config.t1_devices = names


def pytest_report_header(config):
    names = config.t1_devices
    return [f"t1 devices: {', '.join(names)}; flash-linear-attention installed: {not CPU_RUNS_LINEAR_ATTENTION}"]


@pytest.fixture(scope="session")
def device(pytestconfig) -> torch.device:
    """The device the cases run on."""
    return torch.device(pytestconfig.t1_devices[0])


@pytest.fixture(scope="session")
def second_device(pytestconfig) -> torch.device:
    """A second card, named in `--device cuda:N,M`; a case that needs one skips without it."""
    names = pytestconfig.t1_devices
    if len(names) < 2:
        pytest.skip(f"needs a second card: --device {names[0]} names one (cuda:N,M names two)")
    return torch.device(names[1])


@pytest.fixture(scope="session")
def replicas(pytestconfig) -> tuple[str, str]:
    """The two devices a replicated backend runs on here: two cards over NCCL, or two CPU processes over gloo."""
    names = pytestconfig.t1_devices
    if names[0] == "cpu":
        return ("cpu", "cpu")
    if len(names) == 2:
        return names
    reason = "replicas run on CUDA cards or on the CPU, not on MPS" if names[0] == "mps" else \
        f"needs a second card: --device {names[0]} names one (cuda:N,M names two)"
    pytest.skip(reason)


@pytest.fixture(scope="session")
def server_device(device) -> str:
    """Where a run's server (kilearn_run.testing.rl.LocalServer) serves: the CPU, unless flash-linear-attention is
    installed, which leaves the CPU no forward of the tiny model; then the device the trainer is on."""
    return "cpu" if CPU_RUNS_LINEAR_ATTENTION else str(device)


@pytest.fixture(scope="session")
def cpu_forward():
    """A case that runs the tiny model (with its linear attention) on the CPU skips where it cannot."""
    if not CPU_RUNS_LINEAR_ATTENTION:
        pytest.skip("flash-linear-attention is installed: kilearn refuses a CPU forward of linear attention")


@pytest.fixture(scope="session")
def word_tokenizer(tmp_path_factory):
    from kilearn.testing import word_level_tokenizer

    return word_level_tokenizer(tmp_path_factory.mktemp("t1-tokenizer") / "tok")


def _saved_base(root, word_tokenizer, device, dtype: str):
    """kilearn's tiny model as an artifact, built on the CPU (seed 0) and saved from `device`: fp32, or bf16 with its
    fp32 islands as a release import writes it (kilearn_run.testing.bf16_base, there on the CPU)."""
    from kilearn import checkpoint as ck
    from kilearn import model as km
    from kilearn import onboard
    from kilearn import params as kp
    from kilearn.codec import Codec
    from kilearn.testing import tiny_config

    from kilearn_run.device.precision import realize_islands

    codec = Codec.load(word_tokenizer)
    model = km.build(tiny_config(), dtype=torch.float32 if dtype == "fp32" else torch.bfloat16, seed=0)
    if dtype == "bf16":
        realize_islands(model, onboard.fp32_modules(model, "bf16"))
        model.requires_grad_(False)
        kp.hold_base(model, torch.bfloat16)
    ck.save(model.to(device), root / "artifact", precision=dtype, codec=codec.identity)
    return root / "artifact"


@pytest.fixture(scope="session")
def tiny_base(tmp_path_factory, word_tokenizer, device):
    """kilearn's tiny model in fp32, an artifact saved from the device."""
    return _saved_base(tmp_path_factory.mktemp("t1-fp32-base"), word_tokenizer, device, "fp32")


@pytest.fixture(scope="session")
def bf16_base(tmp_path_factory, word_tokenizer, device):
    """kilearn's tiny model stored in bf16 with its fp32 islands in fp32, an artifact saved from the device."""
    return _saved_base(tmp_path_factory.mktemp("t1-bf16-base"), word_tokenizer, device, "bf16")


@pytest.fixture
def pg_kind():
    """The `pg` signal kind, registered as a project that trains RL rounds registers it; the registry as it was
    afterwards (run/tests' fixture of the same name)."""
    from kilearn_run import recipe as rc

    held, held_on = rc.signal_kinds(), dict(rc._TRAINS_ON)
    rc.register_signal_kind("pg", by="kilearn-run-selfcheck")
    yield
    rc._SIGNAL_KINDS.clear()
    rc._SIGNAL_KINDS.update(held)
    rc.SIGNAL_KINDS = tuple(held)
    rc._TRAINS_ON.clear()
    rc._TRAINS_ON.update(held_on)
