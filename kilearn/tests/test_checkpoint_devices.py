"""Serialized device tags are portable; RNG checks use real hardware only when it is available."""

from pathlib import Path
import subprocess
import sys

import pytest
import torch

from kilearn import checkpoint as ck


@pytest.mark.parametrize("tag", ["cuda:7", "mps"])
def test_resume_maps_saved_device_tensors_to_cpu_before_device_selection(model, tmp_path, monkeypatch, tag):
    """Write a real torch archive with an accelerator storage tag; no torch.load mock or GPU claim."""
    tensor = torch.arange(5, dtype=torch.float32)
    identity = tensor.untyped_storage()._cdata
    original = torch.serialization.location_tag
    with monkeypatch.context() as patch:
        def tag_saved_storage(storage):
            return tag if storage._cdata == identity else original(storage)
        patch.setattr(torch.serialization, "location_tag", tag_saved_storage)
        ck.save(model, tmp_path / "checkpoint", precision="fp32", train_state={"optimizer_buffer": tensor})
    assert tag.encode() in (tmp_path / "checkpoint" / ck.TRAIN_STATE_FILE).read_bytes()
    # A regressed MPS deserialize can crash a CPU-only build. Keep that actual load in a subprocess, explicitly
    # importing the same source tree as this test (including a mutation runner's copied package).
    result = subprocess.run([sys.executable, "-I", "-c", "\n".join([
        "import sys",
        "sys.path.insert(0, sys.argv[1])",
        "import torch",
        "from kilearn import checkpoint as ck",
        "state = ck.load_train_state(sys.argv[2])",
        "assert state['optimizer_buffer'].device.type == 'cpu'",
        "assert torch.equal(state['optimizer_buffer'], torch.arange(5, dtype=torch.float32))",
    ]), str(Path(ck.__file__).resolve().parents[1]), str(tmp_path / "checkpoint")],
        capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("device", ["cpu", "cuda", "mps"])
def test_rng_capture_restore_replays_the_actual_device_generator(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA hardware unavailable")
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS hardware unavailable")
    initial = ck.capture_rng_state()
    try:
        state = ck.capture_rng_state()
        expected = torch.rand(16, device=device)
        assert not torch.equal(torch.rand(16, device=device), expected), "omitting restore must change the stream"
        ck.restore_rng_state(state)
        assert torch.equal(torch.rand(16, device=device), expected)
    finally:
        ck.restore_rng_state(initial)
