"""T0: artifacts and strict load (specs F2 and F4), each with its negative control."""

import json

import pytest
import torch
from safetensors.torch import load_file, save_file

from kilearn import checkpoint as ck
from kilearn import manifest as mf
from kilearn import model as km

pytestmark = pytest.mark.t0


def _save(model, tmp_path, name="a"):
    return ck.save(model, tmp_path / name, precision="fp32")


def _tensors_equal(a, b):
    sa, sb = km.stored_state(a), km.stored_state(b)
    return sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa)


def test_round_trip_is_exact(model, tmp_path):
    manifest = _save(model, tmp_path)
    loaded, read_back = ck.load(tmp_path / "a")
    assert _tensors_equal(model, loaded)
    assert read_back["digest"] == manifest["digest"]


def test_artifact_without_manifest_is_refused(model, tmp_path):
    _save(model, tmp_path)
    (tmp_path / "a" / mf.MANIFEST_FILE).unlink()
    with pytest.raises(FileNotFoundError, match="without a manifest"):
        ck.load(tmp_path / "a")


def test_edited_manifest_is_refused(model, tmp_path):
    _save(model, tmp_path)
    path = tmp_path / "a" / mf.MANIFEST_FILE
    m = json.loads(path.read_text(encoding="utf-8"))
    m["precision"] = "bf16"
    path.write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(ValueError, match="digest mismatch"):
        ck.load(tmp_path / "a")


def _rewrite_weights(tmp_path, edit):
    path = tmp_path / "a" / ck.WEIGHTS_FILE
    tensors = dict(load_file(str(path)))
    edit(tensors)
    save_file(tensors, str(path))


def test_tampered_weights_are_refused_in_full_mode(model, tmp_path):
    _save(model, tmp_path)
    _rewrite_weights(tmp_path, lambda t: t.__setitem__("model.norm.weight", t["model.norm.weight"] + 1e-6))
    with pytest.raises(km.StrictLoadError, match="content"):
        ck.load(tmp_path / "a")


def test_header_mode_checks_structure_not_content(model, tmp_path):
    _save(model, tmp_path)
    _rewrite_weights(tmp_path, lambda t: t.__setitem__("model.norm.weight", t["model.norm.weight"] + 1e-6))
    ck.verify(tmp_path / "a", mode="header")  # same names, shapes, dtypes: passes
    _rewrite_weights(tmp_path, lambda t: t.pop("model.norm.weight"))
    with pytest.raises(km.StrictLoadError, match="missing"):
        ck.verify(tmp_path / "a", mode="header")


def test_strict_load_rejects_a_renamed_key(model, config):
    state = dict(km.stored_state(model))
    state["model.layers.0.mlp.gate_proj.weight_renamed"] = state.pop("model.layers.0.mlp.gate_proj.weight")
    with pytest.raises(km.StrictLoadError) as e:
        km.load_state_strict(km.build(config), state)
    assert {m.kind for m in e.value.mismatches} == {"missing", "unexpected"}


def test_strict_load_rejects_a_dropped_tensor(model, config):
    state = dict(km.stored_state(model))
    state.pop("model.layers.2.linear_attn.A_log")
    with pytest.raises(km.StrictLoadError, match="missing: model.layers.2.linear_attn.A_log"):
        km.load_state_strict(km.build(config), state)


def test_strict_load_rejects_a_transposed_tensor(model, config):
    state = dict(km.stored_state(model))
    name = "model.layers.0.mlp.gate_proj.weight"
    state[name] = state[name].T.contiguous()
    with pytest.raises(km.StrictLoadError, match="shape"):
        km.load_state_strict(km.build(config), state)


def test_strict_load_rejects_a_silent_dtype_cast(model, config):
    state = {k: v.to(torch.bfloat16) for k, v in km.stored_state(model).items()}
    with pytest.raises(km.StrictLoadError, match="dtype"):
        km.load_state_strict(km.build(config, dtype=torch.float32), state)


def test_a_strict_load_compares_names_shapes_and_dtypes_without_hashing_a_byte(model, config, monkeypatch):
    """The strict load leaves content to its caller (checkpoint.load hashes the loaded tensors once, as they are
    verified): hashing the built model and the tensors only to compare their shapes read every byte twice more. It
    loads exactly, and still refuses a dtype by name, with hashing made to fail."""
    def no_hashing(*args, **kwargs):
        raise AssertionError("a strict load hashed a tensor")

    monkeypatch.setattr(mf, "tensor_sha256", no_hashing)
    built = km.build(config)
    km.load_state_strict(built, km.stored_state(model))
    assert all(torch.equal(a, b) for a, b in zip(km.stored_state(built).values(), km.stored_state(model).values()))
    with pytest.raises(km.StrictLoadError, match="dtype"):
        km.load_state_strict(km.build(config, dtype=torch.float32),
                             {k: v.to(torch.bfloat16) for k, v in km.stored_state(model).items()})


def test_a_strict_load_into_or_out_of_meta_tensors_is_refused(model, config):
    """A copy into a meta tensor does nothing and one out of it cannot be made: a strict load refuses both by name
    instead of returning as if it had loaded (it hashes nothing, so nothing else would notice)."""
    with torch.device("meta"):
        on_meta = km.build(config)
    with pytest.raises(ValueError, match="needs materialized tensors"):
        km.load_state_strict(on_meta, km.stored_state(model))
    with pytest.raises(ValueError, match="needs materialized tensors"):
        km.load_state_strict(km.build(config), km.stored_state(on_meta))


def test_artifacts_are_immutable(model, tmp_path):
    _save(model, tmp_path)
    with pytest.raises(FileExistsError):
        _save(model, tmp_path)


def test_tied_weights_are_stored_once(config):
    config.tie_word_embeddings = True
    tied = km.build(config)
    names = km.stored_state(tied).keys()
    assert "model.embed_tokens.weight" in names and "lm_head.weight" not in names


def test_loading_an_artifact_leaves_the_global_rng_where_it_was(model, tmp_path):
    """build() seeds every generator — a seeded model is its point — so load() must put the caller's stream back:
    loading a teacher or a base mid-run must not restart the training stream."""
    _save(model, tmp_path)
    torch.manual_seed(123)
    expected = torch.rand(3)
    torch.manual_seed(123)
    ck.load(tmp_path / "a")
    assert torch.equal(torch.rand(3), expected)


def test_negative_control_building_a_model_does_move_the_global_rng(config):
    torch.manual_seed(123)
    expected = torch.rand(3)
    torch.manual_seed(123)
    km.build(config, seed=0)
    assert not torch.equal(torch.rand(3), expected)


def test_an_artifact_directory_is_as_readable_as_any_directory_the_caller_makes(model, tmp_path):
    """mkdtemp makes private directories; an artifact is read by other processes and users."""
    import stat

    _save(model, tmp_path)
    (tmp_path / "plain").mkdir()
    assert stat.S_IMODE((tmp_path / "a").stat().st_mode) == stat.S_IMODE((tmp_path / "plain").stat().st_mode)


def test_every_file_and_directory_of_an_artifact_is_fsynced_before_it_is_published(model, tmp_path, monkeypatch):
    """F1 rule 5 holds against power loss only if the bytes reach the disk before the rename does."""
    import os

    synced, real = set(), os.fsync

    def recording(fd):
        synced.add(os.fstat(fd).st_ino)
        real(fd)

    monkeypatch.setattr(os, "fsync", recording)
    _save(model, tmp_path)
    artifact = tmp_path / "a"
    expected = {p.stat().st_ino for p in artifact.rglob("*")} | {artifact.stat().st_ino, tmp_path.stat().st_ino}
    assert expected <= synced


def test_header_mode_knows_every_safetensors_integer_dtype(model, tmp_path):
    """A 16-bit or unsigned buffer must not read as a dtype mismatch when only the header is checked."""
    model.register_buffer("kilearn_int16_buffer", torch.arange(4, dtype=torch.int16))
    model.register_buffer("kilearn_uint32_buffer", torch.arange(4, dtype=torch.int64).to(torch.uint32))
    _save(model, tmp_path)
    manifest = ck.verify(tmp_path / "a", mode="header")
    assert manifest["tensors"]["kilearn_int16_buffer"]["dtype"] == "int16"
