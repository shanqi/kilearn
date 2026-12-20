"""T0: the manifest differ, with the known-bad inputs it must reject (testing design §4)."""

import pytest
import torch

from kilearn import manifest as mf
from kilearn import model as km

pytestmark = pytest.mark.t0


def _manifest(tensors, **kw):
    args = dict(kind="checkpoint", architecture="Tiny", config={"a": 1}, precision="fp32", lineage={"step": 0})
    args.update(kw)
    return mf.build(tensors, **args)


def test_identical_manifests_have_no_diff_and_equal_digests(model):
    a = _manifest(km.stored_state(model))
    b = _manifest(km.stored_state(model))
    assert mf.diff(a, b) == []
    assert a["digest"] == b["digest"]


def test_digest_is_independent_of_insertion_order(model):
    state = km.stored_state(model)
    reversed_state = dict(reversed(list(state.items())))
    assert _manifest(state)["digest"] == _manifest(reversed_state)["digest"]


def test_N4_stale_layer_stitch_is_caught(model, config):
    """One layer from a different checkpoint, same shapes — an export that carries one layer of an older version."""
    other = km.build(config, seed=99)
    state = dict(km.stored_state(model))
    stale = "model.layers.3.mlp.down_proj.weight"
    state[stale] = km.stored_state(other)[stale]
    kinds = {(m.kind, m.name) for m in mf.diff(_manifest(km.stored_state(model)), _manifest(state))}
    assert kinds == {("content", stale)}


def test_N2_wrong_adapter_with_identical_shapes_is_caught(model, config):
    other = km.build(config, seed=7)
    diffs = mf.diff(_manifest(km.stored_state(model)), _manifest(km.stored_state(other)))
    assert diffs and all(m.kind == "content" for m in diffs)


def test_N7_tokenizer_or_chat_codec_change_is_caught(model):
    state = km.stored_state(model)
    base = _manifest(state, kind="export", tokenizer_sha256="t1", chat_codec_sha256="c1")
    assert {m.name for m in mf.diff(base, _manifest(state, kind="export", tokenizer_sha256="t2", chat_codec_sha256="c1"))} == {"tokenizer_sha256"}
    assert {m.name for m in mf.diff(base, _manifest(state, kind="export", tokenizer_sha256="t1", chat_codec_sha256="c2"))} == {"chat_codec_sha256"}


def test_N8_one_ulp_perturbation_is_caught(model):
    state = dict(km.stored_state(model))
    name = "model.norm.weight"
    t = state[name].clone()
    t.view(torch.int32)[0] += 1  # the next representable float: one unit in the last place
    assert t[0] != state[name][0]
    state[name] = t
    assert [(m.kind, m.name) for m in mf.diff(_manifest(km.stored_state(model)), _manifest(state))] == [("content", name)]


def test_precision_contract_change_is_caught(model):
    state = km.stored_state(model)
    assert [m.name for m in mf.diff(_manifest(state), _manifest(state, precision="bf16"))] == ["precision"]


def test_adapter_manifest_must_record_alpha():
    """Alpha stored in no artifact caused a real export at the wrong scale."""
    with pytest.raises(ValueError, match="alpha"):
        _manifest({}, kind="adapter", adapter={"rank": 16, "targets": [], "moe_layout": "2d", "base_compat_key": "x"})


def test_export_must_record_tokenizer_and_codec(model):
    with pytest.raises(ValueError, match="tokenizer"):
        _manifest(km.stored_state(model), kind="export")


def test_a_scalar_tensor_hashes_like_any_other():
    """A 0-dim tensor has bytes too: a model with a scalar state entry must save, verify and fingerprint. Identity is
    by bytes; the shape is compared separately by the differ."""
    assert mf.tensor_sha256(torch.tensor(1.0)) == mf.tensor_sha256(torch.tensor([1.0]))
    assert mf.tensor_sha256(torch.tensor(1.0)) != mf.tensor_sha256(torch.tensor(2.0))
    assert mf.tensor_sha256(torch.tensor([1.0], dtype=torch.bfloat16)) != mf.tensor_sha256(torch.tensor([1.0]))
    assert mf.tensor_sha256(torch.zeros(0)) == mf.sha256_bytes(b"")
    assert mf.tensor_entry(torch.tensor(1.0))["shape"] == []


def test_empty_tensors_are_stored_under_their_own_names():
    """Every empty tensor reports storage 0; aliasing by storage kept only the first and silently dropped the rest.
    The tied-weights control is test_checkpoint.test_tied_weights_are_stored_once."""

    class Empties(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.a = torch.nn.Parameter(torch.zeros(0, 4))
            self.b = torch.nn.Parameter(torch.zeros(0, 8))
            self.c = torch.nn.Parameter(torch.ones(2))

    assert list(km.stored_state(Empties())) == ["a", "b", "c"]


def _sha256_through_bytes(t):
    """The hash as kilearn computed it before the no-copy path: the same bytes, through a bytes() copy."""
    t = t.detach().to("cpu").contiguous().reshape(-1)
    return mf.sha256_bytes(t.view(torch.uint8).numpy().tobytes()) if t.numel() else mf.sha256_bytes(b"")


def _assorted():
    g = torch.Generator().manual_seed(7)
    full = torch.randn(33, 17, generator=g)
    return {
        "fp32": full.clone(),
        "bf16": full.to(torch.bfloat16),
        "fp16": full.to(torch.float16),
        "int64": torch.randint(-5, 5, (9, 4), generator=g),
        "bool": torch.rand(31, generator=g) > 0.5,
        "transposed": full.t(),               # not contiguous: hashed in its logical order, as before
        "sliced": full[::3, 2:9],
        "scalar": torch.tensor(1.5),          # 0-dim
        "empty": torch.empty(0, 4),
        "grad": torch.randn(5, 5, generator=g, requires_grad=True),
    }


def test_tensor_sha256_hashes_the_same_bytes_without_copying_them():
    for name, t in _assorted().items():
        assert mf.tensor_sha256(t) == _sha256_through_bytes(t), name


def test_tensor_entries_on_threads_equal_tensor_entry_one_by_one(model):
    for tensors in (_assorted(), dict(km.stored_state(model))):
        one_by_one = {n: mf.tensor_entry(t) for n, t in tensors.items()}
        for workers in (None, 1, 2, 8):
            assert mf.tensor_entries(tensors, workers=workers) == one_by_one
    assert mf.tensor_entries({}) == {}


def test_manifest_built_on_threads_matches_one_by_one(model):
    state = km.stored_state(model)
    built = _manifest(state)
    assert list(built["tensors"]) == sorted(state)
    assert built["tensors"] == {n: mf.tensor_entry(t) for n, t in sorted(state.items())}
