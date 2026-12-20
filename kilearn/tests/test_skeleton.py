"""The walking skeleton: the thinnest end-to-end path through every boundary, each with its negative control.

    tiny Qwen3.5 (real architecture, random weights)
      → save as an artifact with a manifest            boundary 1: train → checkpoint
      → strict load
      → SFT through the one loop
      → save, with lineage back to the base
      → load through an INDEPENDENT loader              boundary 3 stand-in: artifact → runtime
      → its fingerprint equals the training-side one

The independent loader is HF's own `from_pretrained`, a different code path from kilearn's strict loader. On a Linux dev
node, `python -m kilearn.cli.check_engine` runs the same check against vLLM.
"""

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM

from kilearn import checkpoint as ck
from kilearn import data as kd
from kilearn import fingerprint as fp
from kilearn import loop
from kilearn import manifest as mf
from kilearn import model as km
from kilearn import params as kp
from kilearn import signals as ks

from kilearn.testing import sequences

pytestmark = pytest.mark.t0


def _independent_fingerprint(artifact_dir):
    other = AutoModelForCausalLM.from_pretrained(str(artifact_dir), dtype=torch.float32)
    return fp.compute(other, fp.probes(other.config.vocab_size))


@pytest.fixture
def trained(config, tmp_path):
    base_model = km.build(config, seed=0)
    base = ck.save(base_model, tmp_path / "base", precision="fp32")

    model, _ = ck.load(tmp_path / "base")
    data = kd.TokenStream(sequences(16), seq_len=16, batch_size=4, seed=0)
    history = loop.train(model, kp.Full(), data, [ks.CrossEntropy()], "fp32",
                         optimizer=torch.optim.AdamW(model.parameters(), lr=3e-3), steps=12)
    trainable = [n for n, _ in model.named_parameters()]
    run = ck.save(model, tmp_path / "run", precision="fp32", parent=base["digest"], base=base["digest"],
                  step=12, trainable=trainable)
    return {"base": base, "run": run, "history": history, "dir": tmp_path}


def test_the_model_learns(trained):
    """G8-lite: a loop that doesn't reduce loss on data it keeps seeing is broken, whatever its tests say."""
    losses = [h.loss["ce"] for h in trained["history"]]
    assert losses[-1] < losses[0] * 0.9


def test_lineage_points_back_to_the_base(trained):
    lineage = trained["run"]["lineage"]
    assert lineage["parent"] == trained["base"]["digest"]
    assert lineage["step"] == 12 and lineage["code_sha256"] == mf.code_sha256()


def test_an_independent_loader_reproduces_the_training_side_fingerprint(trained):
    run_dir = trained["dir"] / "run"
    stored = fp.read(run_dir)
    independent = _independent_fingerprint(run_dir)
    assert fp.max_abs_diff(stored, independent) == 0.0  # same CPU, same kernels: exact


def test_training_moved_the_fingerprint(trained):
    """The fingerprint must distinguish the trained model from its base, or it can't prove the right weights ran."""
    distance = fp.max_abs_diff(fp.read(trained["dir"] / "run"), fp.read(trained["dir"] / "base"))
    assert distance > 1e-2


def test_negative_control_a_stale_layer_is_caught_twice(trained, config):
    """Stitch one layer from the base into the trained artifact (a stale layer from another checkpoint). The manifest
    refuses it, and a loader that skipped the manifest would still produce a different fingerprint."""
    run_dir = trained["dir"] / "run"
    weights = run_dir / ck.WEIGHTS_FILE
    tensors = dict(load_file(str(weights)))
    stale = "model.layers.3.self_attn.o_proj.weight"
    tensors[stale] = load_file(str(trained["dir"] / "base" / ck.WEIGHTS_FILE))[stale]
    save_file(tensors, str(weights))

    with pytest.raises(km.StrictLoadError, match=f"content: {stale}"):
        ck.load(run_dir)
    assert fp.max_abs_diff(fp.read(run_dir), _independent_fingerprint(run_dir)) > 1e-4
