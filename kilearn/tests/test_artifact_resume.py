"""Resume state belongs to artifact identity, including the RNG needed by stochastic layers."""

import json
import random

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file

from kilearn import checkpoint as ck, data as kd, loop, manifest as mf, model as km, params as kp, signals as ks
from kilearn.testing import sequences


@pytest.mark.parametrize("damage", ["changed", "missing"])
def test_resume_state_is_verified_before_deserialization(model, tmp_path, monkeypatch, damage):
    artifact = tmp_path / "checkpoint"
    manifest = ck.save(model, artifact, precision="fp32", step=3, train_state={"step": 3})
    assert ck.TRAIN_STATE_FILE in manifest["files"]
    path = artifact / ck.TRAIN_STATE_FILE
    if damage == "changed":
        torch.save({"step": 999}, path)
    else:
        path.unlink()
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("must verify before deserializing"))
    with pytest.raises((ValueError, FileNotFoundError), match="kiln_train_state"):
        ck.verify(artifact)
    with pytest.raises((ValueError, FileNotFoundError), match="kiln_train_state"):
        ck.load_train_state(artifact)


def test_resume_requires_a_declared_state_file(model, tmp_path):
    artifact = tmp_path / "checkpoint"
    ck.save(model, artifact, precision="fp32")
    torch.save({"step": 0}, artifact / ck.TRAIN_STATE_FILE)
    with pytest.raises(ValueError, match="declared"):
        ck.load_train_state(artifact)


def test_resume_deserializes_the_same_bytes_it_verified(model, tmp_path, monkeypatch):
    artifact = tmp_path / "checkpoint"
    ck.save(model, artifact, precision="fp32", step=1, train_state={"step": 1})
    original = ck.verify
    def replace_after_verification(*args, **kwargs):
        manifest = original(*args, **kwargs)
        torch.save({"step": 999}, artifact / ck.TRAIN_STATE_FILE)
        return manifest
    monkeypatch.setattr(ck, "verify", replace_after_verification)
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("changed bytes must not be deserialized"))
    with pytest.raises(ValueError, match="kiln_train_state"):
        ck.load_train_state(artifact)


@pytest.mark.parametrize(("replacement", "reason"), [("weights", "content"), ("config", "config")])
def test_load_rejects_objects_replaced_after_verification_before_build(model, tmp_path, monkeypatch, replacement, reason):
    artifact = tmp_path / "checkpoint"
    ck.save(model, artifact, precision="fp32")
    original = ck.verify
    def replace_after_verification(*args, **kwargs):
        manifest = original(*args, **kwargs)
        if replacement == "weights":
            tensors = load_file(str(artifact / ck.WEIGHTS_FILE))
            tensors["model.norm.weight"] = tensors["model.norm.weight"] + 0.25
            save_file(tensors, str(artifact / ck.WEIGHTS_FILE))
        else:
            path = artifact / "config.json"
            config = json.loads(path.read_text(encoding="utf-8"))
            config["attention_dropout"] = 0.25  # changes behavior while keeping every weight shape identical
            path.write_text(json.dumps(config), encoding="utf-8")
        return manifest
    monkeypatch.setattr(ck, "verify", replace_after_verification)
    monkeypatch.setattr(km, "build", lambda *a, **k: pytest.fail("changed objects must fail before model construction"))
    with pytest.raises(km.StrictLoadError, match=reason):
        ck.load(artifact)


def test_save_refuses_a_resume_step_that_disagrees_with_lineage(model, tmp_path):
    with pytest.raises(ValueError, match="step"):
        ck.save(model, tmp_path / "checkpoint", precision="fp32", step=2, train_state={"step": 3})
    assert not (tmp_path / "checkpoint").exists()


def test_resume_rejects_an_internally_inconsistent_step_even_with_valid_file_hashes(model, tmp_path):
    artifact = tmp_path / "checkpoint"
    manifest = ck.save(model, artifact, precision="fp32", step=2, train_state={"step": 2})
    state = ck.load_train_state(artifact)
    state["step"] = 999
    torch.save(state, artifact / ck.TRAIN_STATE_FILE)
    manifest["files"][ck.TRAIN_STATE_FILE] = mf.file_entry(artifact / ck.TRAIN_STATE_FILE)
    manifest["digest"] = mf.digest(manifest)
    (artifact / mf.MANIFEST_FILE).write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="step"):
        ck.load_train_state(artifact)


def test_rng_helpers_round_trip_python_numpy_and_torch_with_weights_only_loading(tmp_path):
    state = ck.capture_rng_state()
    path = tmp_path / "rng.pt"
    torch.save(state, path)
    expected = random.random(), np.random.random(5), torch.rand(5)
    ck.restore_rng_state(torch.load(path, weights_only=True))
    assert random.random() == expected[0]
    assert np.array_equal(np.random.random(5), expected[1])
    assert torch.equal(torch.rand(5), expected[2])


def test_stochastic_public_training_resumes_bitwise_and_needs_rng_restore(config, tmp_path):
    config.attention_dropout = 0.2
    seqs = sequences()
    def stream(start=0):
        return kd.TokenStream(seqs, seq_len=16, batch_size=4, seed=3, start=start)
    def train(model, opt, data, steps, start=0):
        loop.train(model, kp.Full(), data, [ks.CrossEntropy()], "fp32", optimizer=opt,
                   steps=steps, start_step=start)
    whole = km.build(config, seed=0)
    train(whole, torch.optim.AdamW(whole.parameters(), lr=1e-3), stream(), 3)
    split = km.build(config, seed=0)
    opt, data = torch.optim.AdamW(split.parameters(), lr=1e-3), stream()
    train(split, opt, data, 1)
    artifact = tmp_path / "checkpoint"
    # save captures RNG automatically before fingerprinting, and preserves the caller's current stream.
    ck.save(split, artifact, precision="fp32", step=1,
            train_state={"optimizer": opt.state_dict(), "data_position": data.position, "step": 1})
    train(split, opt, data, 2, start=1)
    assert all(torch.equal(p, q) for p, q in zip(whole.parameters(), split.parameters()))
    results = []
    for restore in (True, False):
        resumed, _ = ck.load(artifact)
        state = ck.load_train_state(artifact, restore_rng=restore)
        opt = torch.optim.AdamW(resumed.parameters(), lr=1e-3)
        opt.load_state_dict(state["optimizer"])
        train(resumed, opt, stream(state["data_position"]), 2, start=state["step"])
        results.append(all(torch.equal(p, q) for p, q in zip(whole.parameters(), resumed.parameters())))
    assert results == [True, False]
