"""Architecture evidence must constrain the actual configuration and canonical checkpoint files."""

import json

import pytest
import torch
from safetensors.torch import save_file

from kilearn import loop, onboard, params as kp


@pytest.mark.parametrize(("key", "value"), [("mamba_ssm_dtype", "bfloat16"), ("attn_output_gate", False),
                                             ("rope_parameters.mrope_interleaved", False),
                                             ("partial_rotary_factor", 0.5)])
def test_public_start_refuses_actual_config_conflicts_before_forward_or_parameter_changes(model, key, value):
    if "." in key:
        parent, child = key.split(".")
        getattr(model.config, parent)[child] = value
    else:
        setattr(model.config, key, value)
    before = [p.requires_grad for p in model.parameters()]
    calls = []
    hook = model.register_forward_pre_hook(lambda *args: calls.append(True))
    try:
        with pytest.raises(onboard.NotOnboarded, match=key):
            loop.start(model, kp.Subset(("model.norm.weight",)), "fp32", torch.optim.SGD(model.parameters(), lr=.01))
    finally:
        hook.remove()
    assert calls == [] and [p.requires_grad for p in model.parameters()] == before


def test_canonical_single_file_ignores_weight_and_fingerprint_sidecars(tmp_path):
    save_file({"a": torch.ones(2)}, str(tmp_path / "model.safetensors"))
    save_file({"a": torch.zeros(2)}, str(tmp_path / "zzz-old.safetensors"))
    save_file({"logprobs": torch.zeros(2)}, str(tmp_path / "kiln_fingerprint.safetensors"))
    actual = onboard.read_hf(tmp_path)
    assert set(actual) == {"a"} and torch.equal(actual["a"], torch.ones(2))


def _indexed(path):
    save_file({"a": torch.ones(2)}, str(path / "part-1.safetensors"))
    save_file({"b": torch.zeros(2)}, str(path / "part-2.safetensors"))
    index = {"weight_map": {"a": "part-1.safetensors", "b": "part-2.safetensors"}}
    (path / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    return index


def test_index_loads_only_declared_shards(tmp_path):
    _indexed(tmp_path)
    save_file({"a": torch.full((2,), 9.)}, str(tmp_path / "zzz-old.safetensors"))
    actual = onboard.read_hf(tmp_path)
    assert set(actual) == {"a", "b"} and torch.equal(actual["a"], torch.ones(2))


@pytest.mark.parametrize("damage", ["duplicate_tensor", "missing_tensor", "extra_tensor", "missing_shard", "traversal"])
def test_indexed_shards_have_exact_unique_keys_and_safe_paths(tmp_path, damage):
    index = _indexed(tmp_path)
    if damage == "duplicate_tensor":
        save_file({"a": torch.ones(2), "b": torch.zeros(2)}, str(tmp_path / "part-2.safetensors"))
    elif damage == "missing_tensor":
        save_file({}, str(tmp_path / "part-1.safetensors"))
    elif damage == "extra_tensor":
        save_file({"a": torch.ones(2), "extra": torch.ones(2)}, str(tmp_path / "part-1.safetensors"))
    elif damage == "missing_shard":
        (tmp_path / "part-1.safetensors").unlink()
    else:
        index["weight_map"]["a"] = "../outside.safetensors"
        save_file({"a": torch.ones(2)}, str(tmp_path.parent / "outside.safetensors"))
        (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    with pytest.raises((ValueError, FileNotFoundError)):
        onboard.read_hf(tmp_path)


def test_duplicate_index_keys_are_not_silently_overwritten(tmp_path):
    _indexed(tmp_path)
    text = '{"weight_map":{"a":"part-1.safetensors","a":"part-2.safetensors"}}'
    (tmp_path / "model.safetensors.index.json").write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        onboard.read_hf(tmp_path)


def test_sidecars_alone_are_not_a_checkpoint(tmp_path):
    save_file({"a": torch.ones(2)}, str(tmp_path / "old.safetensors"))
    with pytest.raises(FileNotFoundError, match="canonical"):
        onboard.read_hf(tmp_path)
