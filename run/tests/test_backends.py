"""T0: the backends (`kilearn_run.device`): kilearn's loop on one PyTorch device, a strict load in the stored dtypes, a base
held in bf16 under adapters, mixed ranks, and what `backend_for` builds. Moved from the downstream project that wrote
them (their names are kept); admission is the caller's, so these tests admit through records gated here."""

from __future__ import annotations

import contextlib
import os
from pathlib import Path

import pytest
import torch
from kilearn import adapters as ka
from kilearn import checkpoint as ck
from kilearn import fingerprint as fp
from kilearn import loop, onboard
from kilearn import model as km
from kilearn import params as kp
from kilearn import signals as ks
from kilearn.signals import Batch
from kilearn.testing import tiny_config

from kilearn_run import recipe as rc
from kilearn_run.device import backend_for, first_device
from kilearn_run.device import torch_backend as tb
from kilearn_run.device.precision import realize_islands
from kilearn_run.device.torch_backend import read_through
from kilearn_run.testing import bf16_base, recorded_ranks

pytestmark = pytest.mark.t0

OPT = rc.OptimizerSpec(kind="adamw", lr=1e-3, betas=(0.9, 0.95), weight_decay=0.0, eps=1e-8)
FULL = rc.ParamsSpec(kind="full", targets=None, rank=None, alpha=None)
LORA = rc.ParamsSpec(kind="lora", targets=("q_proj", "v_proj", "in_proj_qkv"), rank=4, alpha=8.0)
MIXED = rc.ParamsSpec(kind="lora", targets=("q_proj", "v_proj", "in_proj_qkv"), rank=4, alpha=8.0, ranks=(
    {"targets": ["in_proj_qkv"], "layers": ["0-1"], "rank": 2, "alpha": 4.0},
    {"match": "layers.3.self_attn.q_proj", "rank": 8, "alpha": 8.0}))
mixed_ranks = pytest.mark.skipif(not hasattr(ka, "Override"), reason="this kilearn's adapters hold one rank")


def collate(rows):
    """Rows of (ids, target mask) as one kilearn Batch: padded to the longest, targets shifted to the predicting
    position (the plain-rows case of the stream's collate)."""
    width = max(len(ids) for ids, _ in rows)
    ids = torch.zeros(len(rows), width, dtype=torch.long)
    target = torch.zeros(len(rows), width, dtype=torch.bool)
    for i, (e_ids, e_mask) in enumerate(rows):
        ids[i, : len(e_ids)] = torch.tensor(e_ids, dtype=torch.long)
        target[i, : len(e_ids)] = torch.tensor(e_mask, dtype=torch.bool)
    return Batch(input_ids=ids[:, :-1], labels=ids[:, 1:], loss_mask=target[:, 1:])


@contextlib.contextmanager
def served(model):
    """For the duration: every LoRA layer's A and B in the dtype of the layer it adapts, as kilearn writes an adapter on a
    held base and as attach makes it; the fp32 masters are put back afterwards."""
    kept = []
    for module in ka.adapted_modules(model).values():
        for p in (module.lora_A.weight, module.lora_B.weight):
            if p.dtype != module.weight.dtype:
                kept.append((p, p.data))
                p.data = p.data.to(module.weight.dtype)
    try:
        yield
    finally:
        for p, data in kept:
            p.data = data


def test_facts_name_the_device_and_torch():
    facts = backend_for("torch:cpu").facts()
    assert facts["device_type"] == "cpu" and facts["torch"] == torch.__version__


def test_what_reads_a_replicated_run_uses_its_first_device():
    assert first_device("torch:cuda:0,1,2,3") == "torch:cuda:0" and first_device("torch:cuda:2,3") == "torch:cuda:2"
    assert [first_device(n) for n in ("torch:cuda:0", "torch:mps", "torch:cpu")] == ["torch:cuda:0", "torch:mps",
                                                                                     "torch:cpu"]


def test_load_refuses_a_base_stored_in_another_dtype_than_declared(tiny_base):
    backend = backend_for("torch:cpu")
    with pytest.raises(ValueError, match="base_dtype"):
        backend.load(tiny_base, base_dtype="bf16")
    loaded = backend.load(tiny_base, base_dtype="fp32")
    assert loaded.manifest["kind"] == "checkpoint"


def test_a_mixed_dtype_artifact_loads_in_its_stored_dtypes_held_and_kilearn_s_default_load_refuses_it(tmp_path,
                                                                                                    word_tokenizer):
    artifact = bf16_base(tmp_path, word_tokenizer)
    loaded = backend_for("torch:cpu").load(artifact, base_dtype="bf16")
    dtypes = {e["dtype"] for e in loaded.manifest["tensors"].values()}
    assert dtypes == {"bfloat16", "float32"}
    assert {p.dtype for p in loaded.model.parameters()} == {torch.bfloat16, torch.float32}
    assert kp.base_dtype(loaded.model) == torch.bfloat16 and not any(p.requires_grad for p in loaded.model.parameters())
    with pytest.raises(km.StrictLoadError):
        ck.load(artifact)  # kilearn's default load builds in the master dtype and refuses the stored bf16 tensors


def test_the_load_is_strict_and_a_read_through_load_is_the_same_load(tmp_path, word_tokenizer):
    from safetensors.torch import load_file, save_file

    artifact = bf16_base(tmp_path, word_tokenizer)
    loaded = backend_for("torch:cpu").load(artifact, base_dtype="bf16")
    assert list(loaded.seconds) == ["read", "load", "to_device"] and all(v >= 0 for v in loaded.seconds.values())
    # a caller that has read the file through says so, and the load is the same load without that read
    again = backend_for("torch:cpu").load(artifact, base_dtype="bf16", cached=True)
    assert list(again.seconds) == list(loaded.seconds)
    assert all(torch.equal(a, b) for a, b in zip(again.model.state_dict().values(), loaded.model.state_dict().values()))

    tensors = load_file(str(artifact / ck.WEIGHTS_FILE))
    name = next(n for n, t in tensors.items() if t.dim() == 2)
    edited = dict(tensors)  # the same names, shapes and dtypes with one value changed: only its hash can tell
    edited[name] = tensors[name].clone()
    edited[name][0, 0] += 1
    save_file(edited, str(artifact / ck.WEIGHTS_FILE), metadata=None)
    with pytest.raises(km.StrictLoadError) as error:
        backend_for("torch:cpu").load(artifact, base_dtype="bf16")
    assert [(m.kind, m.name) for m in error.value.mismatches] == [("content", name)]


def test_a_loaded_base_is_the_model_it_was_saved_from(tmp_path, word_tokenizer):
    """Built without its random fill, nothing of the build survives the load: every parameter and buffer, stored or
    not, equals a seeded model given the same tensors, and so do its log-probabilities."""
    from safetensors.torch import load_file

    artifact = bf16_base(tmp_path, word_tokenizer)
    tensors = load_file(str(artifact / ck.WEIGHTS_FILE))
    filled = km.build(tiny_config(), dtype=torch.bfloat16, seed=1)
    realize_islands(filled, onboard.fp32_modules(filled, "bf16"))
    km.load_state_strict(filled, tensors)
    loaded = backend_for("torch:cpu").load(artifact, base_dtype="bf16").model
    assert list(km.stored_state(loaded)) == list(km.stored_state(filled))  # a tied weight is still one tensor
    for ours, theirs in ((loaded.named_parameters(), filled.named_parameters()),
                         (loaded.named_buffers(), filled.named_buffers())):
        ours, theirs = dict(ours), dict(theirs)
        assert list(ours) == list(theirs)
        assert all(ours[n].dtype == theirs[n].dtype and torch.equal(ours[n], theirs[n]) for n in ours)
    batch = collate([([3, 4, 5, 6, 7, 8], [False, False, True, True, True, True])] * 2)
    with torch.no_grad():
        a, b = (loop.token_logprobs(m.eval(), batch, precision="bf16") for m in (filled, loaded))
    assert torch.equal(a, b)


def test_a_bf16_base_trains_an_adapter_saves_it_and_attaches_it_exactly(tmp_path, word_tokenizer, admit):
    artifact = bf16_base(tmp_path, word_tokenizer)
    backend = backend_for("torch:cpu")
    loaded = backend.load(artifact, base_dtype="bf16")
    with pytest.raises(ValueError, match="adapters only"):
        backend.prepare(loaded, params=FULL, precision="bf16", optimizer=OPT, admit=admit)
    loaded = backend.load(artifact, base_dtype="bf16")
    session = backend.prepare(loaded, params=LORA, precision="bf16", optimizer=OPT, admit=admit)
    assert all(p.dtype == torch.float32 for p in loaded.model.parameters() if p.requires_grad)  # fp32 masters
    # an adapter starts from its seed and its modules' names, not from whatever the process drew before it
    def start(seed):
        again = backend.prepare(backend.load(artifact, base_dtype="bf16"), params=LORA, precision="bf16",
                                optimizer=OPT, admit=admit, seed=seed)
        return torch.cat([p.detach().flatten() for p in again.loaded.model.parameters() if p.requires_grad])

    mine = torch.cat([p.detach().flatten() for p in loaded.model.parameters() if p.requires_grad])
    torch.rand(7)
    assert torch.equal(start(0), mine) and not torch.equal(start(1), mine) and mine.abs().sum() > 0
    batch = collate([([3, 4, 5, 6, 7, 8], [False, False, True, True, True, True])] * 2)
    before = backend.evaluate(session, [batch])
    for _ in range(3):
        backend.step(session, [batch], [ks.CrossEntropy()], max_grad_norm=1.0, lr=1e-2)
    after = backend.evaluate(session, [batch])
    assert after[0] < before[0]
    with pytest.raises(ValueError, match="without its train state"):  # refused, not dropped: it is written beside
        backend.save(session, tmp_path / "refused", step=3, data_sha256=None, train_state={"step": 3}, codec=None)
    assert not (tmp_path / "refused").exists()
    manifest = backend.save(session, tmp_path / "adapter", step=3, data_sha256=None, train_state=None, codec=None)
    assert manifest["kind"] == "adapter" and manifest["adapter"]["rank"] == 4
    fresh = backend.load(artifact, base_dtype="bf16")
    ka.attach(fresh.model, tmp_path / "adapter", base_manifest=fresh.manifest)
    fresh.model.eval(), loaded.model.eval()
    # the saved adapter is the served one: A and B in the adapted layer's dtype; attach reproduces it exactly
    with torch.no_grad(), served(loaded.model):
        a = loop.token_logprobs(fresh.model, batch, precision="bf16")
        b = loop.token_logprobs(loaded.model, batch, precision="bf16")
    assert torch.equal(a, b)
    assert all(p.dtype == torch.float32 for p in loaded.model.parameters() if p.requires_grad)  # masters restored
    assert sum(p.requires_grad for p in loaded.model.parameters()) == len(session.trainable)  # and still train


def test_adapter_masters_must_be_fp32_even_on_a_bf16_base(tmp_path, word_tokenizer):
    model = backend_for("torch:cpu").load(bf16_base(tmp_path, word_tokenizer), base_dtype="bf16").model
    ka.LoRA(targets=("q_proj", "v_proj"), rank=4, alpha=8.0).apply(model)
    with pytest.raises(ValueError, match="masters"):
        kp.assert_realized(model, "bf16")  # kilearn's LoRALinear takes the base's bf16 dtype for A and B


def test_the_held_base_rule_belongs_to_the_model_not_the_process():
    model = km.build(tiny_config(), dtype=torch.bfloat16, seed=0)
    realize_islands(model, onboard.fp32_modules(model, "bf16"))
    model.requires_grad_(False)
    other = km.build(tiny_config(), dtype=torch.bfloat16, seed=0)
    other.requires_grad_(False)
    with pytest.raises(ValueError):
        fp.compute(model, fp.probes(256, n=2), precision="bf16")
    kp.hold_base(model, torch.bfloat16)
    values = fp.compute(model, fp.probes(256, n=2), precision="bf16")
    assert values.shape == (2, 32)
    with pytest.raises(ValueError):
        fp.compute(other, fp.probes(256, n=2), precision="bf16")  # another model is not held because this one is
    with pytest.raises(ValueError, match="unknown precision"):
        fp.compute(model, fp.probes(256, n=2), precision="fp8")  # the contract must still exist


def test_activation_checkpointing_leaves_the_config_identity_alone_so_the_adapter_saves(tmp_path, word_tokenizer,
                                                                                         admit):
    from kilearn import model as km

    artifact = bf16_base(tmp_path, word_tokenizer)
    backend = backend_for("torch:cpu")
    loaded = backend.load(artifact, base_dtype="bf16")
    before = km.config_sha256(loaded.model.config)
    session = backend.prepare(loaded, params=LORA, precision="bf16", optimizer=OPT, admit=admit, activation_checkpointing=True)
    batch = collate([([3, 4, 5, 6, 7, 8], [False, False, True, True, True, True])] * 2)
    backend.step(session, [batch], [ks.CrossEntropy()], max_grad_norm=1.0, lr=1e-2)
    assert km.config_sha256(loaded.model.config) == before
    manifest = backend.save(session, tmp_path / "adapter-ckpt", step=1, data_sha256=None, train_state=None, codec=None)
    assert manifest["kind"] == "adapter"


def test_a_base_with_more_fp32_island_tensors_than_bf16_tensors_loads_with_its_manifest_identity(tmp_path):
    """The 27B's shape: three linear-attention layers to one full-attention layer, 16 blocks deep, has more fp32
    island tensors (432) than bf16 tensors (419) although 80% of its elements are bf16. Loading it in the dtype with
    the most tensors built it in fp32, transformers recorded that in the config, and kilearn refused the base at the
    first adapter checkpoint. Four blocks of the tiny model reproduce the count."""
    data = tiny_config().to_dict()
    data.update(num_hidden_layers=16, layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 4)
    model = km.build(data, dtype=torch.bfloat16, seed=0)
    realize_islands(model, onboard.fp32_modules(model, "bf16"))
    dtypes = [t.dtype for t in km.stored_state(model).values() if t.is_floating_point()]
    assert dtypes.count(torch.float32) > dtypes.count(torch.bfloat16), "the case this test exists for"
    model.requires_grad_(False)
    kp.hold_base(model, torch.bfloat16)
    (tmp_path / "deep").mkdir()
    saved = ck.save(model, tmp_path / "deep" / "artifact", precision="bf16")
    loaded = backend_for("torch:cpu").load(tmp_path / "deep" / "artifact", base_dtype="bf16")
    assert loaded.model.config.dtype == torch.bfloat16
    assert km.config_sha256(loaded.model.config) == saved["model"]["runtime_config_sha256"]
    km.verify_base(loaded.model, loaded.manifest)  # what every adapter save runs first


def test_prepare_refuses_a_model_whose_config_no_longer_matches_its_base_manifest(tmp_path, word_tokenizer,
                                                                                 admit):
    artifact = bf16_base(tmp_path, word_tokenizer)
    backend = backend_for("torch:cpu")
    loaded = backend.load(artifact, base_dtype="bf16")
    loaded.model.config.use_cache = not loaded.model.config.use_cache  # the config edited after loading
    with pytest.raises(km.StrictLoadError, match="runtime_config_sha256"):
        backend.prepare(loaded, params=LORA, precision="bf16", optimizer=OPT, admit=admit)


def test_reading_a_file_through_reads_every_byte_once(tmp_path):
    path = tmp_path / "weights.bin"
    path.write_bytes(bytes(range(256)) * 41 + b"tail")  # not a multiple of the chunk, more chunks than workers
    assert read_through(path, chunk=1000, workers=3) == path.stat().st_size == 10500
    (tmp_path / "empty.bin").write_bytes(b"")
    assert read_through(tmp_path / "empty.bin") == 0


def test_dropping_a_file_from_the_page_cache_advises_the_kernel_and_says_where_it_cannot(tmp_path, monkeypatch):
    path = tmp_path / "weights.bin"
    path.write_bytes(b"x" * 4096)
    advised = []
    monkeypatch.setattr(tb.os, "posix_fadvise", lambda fd, offset, length, advice: advised.append(
        (os.fstat(fd).st_ino, offset, length, advice)), raising=False)
    monkeypatch.setattr(tb.os, "POSIX_FADV_DONTNEED", 4, raising=False)
    assert tb.drop_from_cache(path) and advised == [(path.stat().st_ino, 0, 0, 4)]  # the whole file, once
    assert path.read_bytes() == b"x" * 4096  # advice only: the file is what it was
    monkeypatch.delattr(tb.os, "posix_fadvise")
    assert not tb.drop_from_cache(path)  # macOS has no posix_fadvise: nothing is dropped and nothing fails


def test_a_load_on_a_device_that_shares_host_memory_drops_the_weights_file_from_the_cache(tmp_path, word_tokenizer,
                                                                                         monkeypatch):
    """A DGX Spark's GB10 (2026-12-10): the read-through leaves the whole weights file cached, and there the cache
    competes with the run for the same memory. The load drops it once the model is on the device; elsewhere it stays."""
    artifact = bf16_base(tmp_path, word_tokenizer)
    cooled = []
    monkeypatch.setattr(tb, "cool", lambda path: cooled.append(Path(path)) or True)
    plain = backend_for("torch:cpu").load(artifact, base_dtype="bf16")
    assert cooled == [] and "drop_cache" not in plain.seconds
    monkeypatch.setattr(tb, "shares_host_memory", lambda device: True)
    shared = backend_for("torch:cpu").load(artifact, base_dtype="bf16")
    assert cooled == [Path(artifact)] and list(shared.seconds) == ["read", "load", "to_device", "drop_cache"]
    assert all(torch.equal(a, b) for a, b in zip(shared.model.state_dict().values(), plain.model.state_dict().values()))


def test_only_an_integrated_cuda_device_shares_host_memory():
    assert not tb.shares_host_memory(torch.device("cpu")) and not tb.shares_host_memory(torch.device("mps"))
    if torch.cuda.is_available():
        assert tb.shares_host_memory(torch.device("cuda:0")) == bool(torch.cuda.get_device_properties(0).is_integrated)


def test_releasing_a_cuda_device_that_was_never_used_is_not_an_error():
    """A replica's process releases before its first load (2026-11-10, the first replicated run on CUDA: "Invalid
    device argument : did you call init?" from the peak-memory reset)."""
    if torch.cuda.is_initialized():  # an earlier test in this process used CUDA (a GPU machine): the case can't arise
        pytest.skip("CUDA was already initialised in this process by an earlier test")
    backend = backend_for("torch:cpu")
    backend.device = torch.device("cuda:1")
    backend.release()


def test_a_backend_on_a_cuda_card_makes_it_current_before_its_weights_go_there(monkeypatch):
    """A replica on card 1 left card 0 its process's current device; at its first update Adam's capture check asked
    card 0's stream, started a CUDA context there, and ran out of memory on the card replica 0 had filled."""
    from types import SimpleNamespace

    from kilearn_run.device import torch_backend as tb

    made, at_load = [], []
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: made.append(torch.device(device)))

    def load(*args, **kwargs):
        at_load.append(list(made))
        raise RuntimeError("no weights are read in this test")

    monkeypatch.setattr(tb, "ck", SimpleNamespace(load=load))
    backend = backend_for("torch:cpu")
    backend.device = torch.device("cuda:1")
    with pytest.raises(RuntimeError, match="no weights are read"):
        backend.load("unused", base_dtype="bf16", cached=True)
    assert at_load == [[torch.device("cuda:1")]]  # current before the load starts
    made.clear()
    for device in ("cpu", "mps", "cuda"):  # nothing to choose: the process is left as it is
        tb._make_current(torch.device(device))
    assert made == []


def test_a_recipes_ranks_become_the_patterns_kilearn_selects_modules_by(monkeypatch):
    from types import SimpleNamespace

    from kilearn_run.device import torch_backend as tb

    assert tb.rank_overrides(LORA) == ()
    monkeypatch.setattr(tb, "ka", SimpleNamespace(Override=lambda pattern, rank, alpha: (pattern, rank, alpha)))
    spec = rc.ParamsSpec(kind="lora", targets=("q_proj", "up_proj"), rank=8, alpha=16.0, ranks=(
        {"targets": ["up_proj", "q_proj"], "rank": 16, "alpha": 32},
        {"layers": ["2-3"], "rank": 2, "alpha": 2.0},
        {"layers": [0, 1], "targets": ["q_proj"], "rank": 4, "alpha": 8.0},
        {"match": "layers.9.*.q_proj", "rank": 1, "alpha": 1.0}))
    assert tb.rank_overrides(spec) == (
        ("up_proj", 16, 32.0), ("q_proj", 16, 32.0), ("layers.2.*", 2, 2.0), ("layers.3.*", 2, 2.0),
        ("layers.0.*.q_proj", 4, 8.0), ("layers.1.*.q_proj", 4, 8.0), ("layers.9.*.q_proj", 1, 1.0))
    # a kilearn whose adapters hold one rank says so, where it would otherwise train the one rank without a word
    monkeypatch.setattr(tb, "ka", SimpleNamespace())
    with pytest.raises(ValueError, match="needs a kilearn whose adapters hold mixed ranks"):
        tb.rank_overrides(spec)
    assert tb.rank_overrides(LORA) == ()


@mixed_ranks
def test_a_mixed_rank_adapter_trains_saves_and_attaches_exactly(tmp_path, word_tokenizer, admit):
    artifact = bf16_base(tmp_path, word_tokenizer)
    backend = backend_for("torch:cpu")
    loaded = backend.load(artifact, base_dtype="bf16")
    session = backend.prepare(loaded, params=MIXED, precision="bf16", optimizer=OPT, admit=admit)
    held = {n.removeprefix("model."): (m.rank, m.alpha) for n, m in ka.adapted_modules(loaded.model).items()}
    assert held == {"layers.0.linear_attn.in_proj_qkv": (2, 4.0), "layers.1.linear_attn.in_proj_qkv": (2, 4.0),
                    "layers.2.linear_attn.in_proj_qkv": (4, 8.0), "layers.3.self_attn.q_proj": (8, 8.0),
                    "layers.3.self_attn.v_proj": (4, 8.0)}
    assert all(p.dtype == torch.float32 for p in loaded.model.parameters() if p.requires_grad)
    batch = collate([([3, 4, 5, 6, 7, 8], [False, False, True, True, True, True])] * 2)
    before = backend.evaluate(session, [batch])
    for _ in range(3):
        backend.step(session, [batch], [ks.CrossEntropy()], max_grad_norm=1.0, lr=1e-2)
    assert backend.evaluate(session, [batch])[0] < before[0]
    manifest = backend.save(session, tmp_path / "adapter", step=3, data_sha256=None, train_state=None, codec=None)
    assert recorded_ranks(manifest["adapter"], held) == held
    fresh = backend.load(artifact, base_dtype="bf16")
    ka.attach(fresh.model, tmp_path / "adapter", base_manifest=fresh.manifest)
    assert {n.removeprefix("model."): (m.rank, m.alpha) for n, m in ka.adapted_modules(fresh.model).items()} == held
    fresh.model.eval(), loaded.model.eval()
    with torch.no_grad(), served(loaded.model):
        a = loop.token_logprobs(fresh.model, batch, precision="bf16")
        b = loop.token_logprobs(loaded.model, batch, precision="bf16")
    assert torch.equal(a, b)


@mixed_ranks
def test_ranks_that_select_no_module_of_the_model_stop_the_run_before_it_changes_anything(tmp_path, word_tokenizer,
                                                                                         admit):
    backend = backend_for("torch:cpu")
    loaded = backend.load(bf16_base(tmp_path, word_tokenizer), base_dtype="bf16")
    nowhere = rc.ParamsSpec(kind="lora", targets=LORA.targets, rank=4, alpha=8.0,
                            ranks=({"layers": [9], "rank": 2, "alpha": 4.0},))
    with pytest.raises(KeyError, match="selects no targeted module"):
        backend.prepare(loaded, params=nowhere, precision="bf16", optimizer=OPT, admit=admit)
    assert not ka.adapted_modules(loaded.model)
    twice = rc.ParamsSpec(kind="lora", targets=LORA.targets, rank=4, alpha=8.0,
                          ranks=({"layers": [3], "rank": 2, "alpha": 4.0}, {"targets": ["q_proj"], "rank": 8,
                                                                            "alpha": 8.0}))
    with pytest.raises(ValueError, match="both select"):
        backend.prepare(loaded, params=twice, precision="bf16", optimizer=OPT, admit=admit)
    assert not ka.adapted_modules(loaded.model)


def test_the_pool_release_does_nothing_off_mps(monkeypatch):
    from kilearn_run.device import torch_backend as tb

    monkeypatch.setattr(torch.mps, "empty_cache", lambda: pytest.fail("released a pool that is not in use"))
    backend, model = tb.TorchBackend("cpu"), torch.nn.Linear(2, 2)
    with backend._around_step(model):
        assert not model._forward_pre_hooks
        model(torch.zeros(1, 2))


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU")
def test_rotary_angles_stay_fp32_under_mps_autocast():
    """A module written as transformers writes its rotary embedding: autocast off for "cpu" when the model is on MPS,
    which leaves MPS autocast on and the angle product in bf16. Wrapped, the angles are fp32 and exact. The wrapper
    is kilearn-run's (kilearn_run.device), and the backend applies it at load on MPS."""
    from kilearn_run.device import rotary_angles_in_fp32

    class ToyRotaryEmbedding(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("inv_freq", 1.0 / (10000 ** (torch.arange(0, 64, 2).float() / 64)))

        def forward(self, x, position_ids):
            device_type = x.device.type if x.device.type != "mps" else "cpu"
            with torch.autocast(device_type=device_type, enabled=False):
                return self.inv_freq[None, :, None].float() @ position_ids[:, None, :].float()

    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.rotary, self.other = ToyRotaryEmbedding(), torch.nn.Linear(2, 2)

    model = Toy().to("mps")
    x, positions = torch.zeros(1, 4, device="mps"), torch.arange(1024, device="mps")[None]
    exact = model.rotary.inv_freq[None, :, None] @ positions[:, None, :].float()
    with torch.autocast("mps", dtype=torch.bfloat16, cache_enabled=False):
        before = model.rotary(x, positions)
    assert before.dtype == torch.bfloat16 and float((before.float() - exact).abs().max()) > 1
    assert rotary_angles_in_fp32(model) == ["ToyRotaryEmbedding"]
    assert rotary_angles_in_fp32(model) == []                       # a class is wrapped once
    with torch.autocast("mps", dtype=torch.bfloat16, cache_enabled=False):
        after = model.rotary(x, positions)
        assert torch.is_autocast_enabled("mps")                        # and the caller's autocast is left as it was
    assert after.dtype == torch.float32 and torch.equal(after, exact)
    on_cpu = Toy().rotary(x.cpu(), positions.cpu())                    # off MPS, the forward as it was
    assert on_cpu.dtype == torch.float32 and torch.allclose(on_cpu, exact.cpu(), rtol=1e-5)



def test_prepare_admits_through_the_callers_admit_and_its_refusal_stops_the_run(tiny_base, admit):
    """Admission is the caller's: the session keeps the record `admit` returned, the one kilearn's loop started with, and
    an `admit` that raises stops `prepare` before an optimizer exists. A partial pickles, for replicas."""
    import pickle

    backend = backend_for("torch:cpu")
    seen = []

    def recording(model, precision):
        seen.append((type(model).__name__, precision))
        return {**admit(model, precision), "by": "the caller"}

    session = backend.prepare(backend.load(tiny_base, base_dtype="fp32"), params=FULL, precision="fp32",
                              optimizer=OPT, admit=recording)
    assert seen == [("Qwen3_5ForCausalLM", "fp32")] and session.admission["by"] == "the caller"
    assert session.run.admission is session.admission and session.run.packing is False
    assert pickle.loads(pickle.dumps(admit)).func is admit.func

    def refuse(model, precision):
        raise onboard.NotOnboarded(f"{type(model).__name__} under {precision}: refused by the caller")

    with pytest.raises(onboard.NotOnboarded, match="refused by the caller"):
        backend.prepare(backend.load(tiny_base, base_dtype="fp32"), params=FULL, precision="fp32", optimizer=OPT,
                        admit=refuse)


def test_the_head_chunk_run_option_reaches_the_run_and_trains_as_the_models_own_forward(tiny_base, admit):
    """`run_options.head_chunk` is taken by kilearn's start() through the run's record (gated with G9 in the session):
    the output layer then sees chunks of at most that many rows, and three steps train as the model's own forward
    trains them."""
    backend = backend_for("torch:cpu")
    batch = collate([([3, 4, 5, 6, 7, 8], [False, False, True, True, True, True])] * 2)

    def trained(run_options):
        session = backend.prepare(backend.load(tiny_base, base_dtype="fp32"), params=LORA, precision="fp32",
                                  optimizer=OPT, admit=admit, run_options=run_options)
        rows = []
        hook = session.loaded.model.lm_head.register_forward_hook(
            lambda m, args, out: rows.append(args[0].shape[0] if args[0].dim() == 2 else None))
        try:
            losses = [backend.step(session, [batch], [ks.CrossEntropy()], max_grad_norm=1.0, lr=1e-2).loss["ce"]
                      for _ in range(3)]
        finally:
            hook.remove()
        return session, losses, rows

    chunked, chunked_losses, rows = trained({"head_chunk": 3})
    whole, whole_losses, whole_rows = trained(None)
    assert chunked.run.head_chunk == 3 and whole.run.head_chunk is None
    assert rows and None not in rows and max(rows) == 3 and set(whole_rows) == {None}
    assert chunked_losses == pytest.approx(whole_losses, rel=1e-5) and chunked_losses[-1] < chunked_losses[0]


def test_the_replicated_backend_refuses_a_mismatch_gate_before_anything_runs():
    """A gated step would need every replica to refuse together on the summed measurement; until that is built the
    gate is refused, not ignored."""
    from kilearn import signals as ks
    from kilearn_run.device.replicated import ReplicatedBackend

    with pytest.raises(ValueError, match="no mismatch gate"):
        ReplicatedBackend.step(object(), None, [], [], max_grad_norm=None, lr=0.1, gate=ks.MismatchGate())


def test_a_step_takes_the_batchs_teacher_to_the_device_so_a_closed_set_signal_trains(tiny_base, admit):
    """The backend moves a batch's teacher targets with the rest of it: a closed-set step (kilearn's ClosedSet, its
    candidates in Batch.teacher) trains through backend.step, and its loss is the loop's own on the same batch.
    Dropping the teacher on the way was a refusal: kilearn will not train a teacher signal without one."""
    backend = backend_for("torch:cpu")
    plain = collate([([3, 4, 5, 6], [False, False, False, True]), ([3, 7, 8, 9], [False, False, False, True])])
    rows, width, k = plain.labels.shape[0], plain.labels.shape[1], 3
    ids = torch.tensor([[10, 6, 11], [9, 12, 13]])[:, None, :].expand(rows, width, k).contiguous()
    teacher = ks.Teacher(ids, torch.full((rows, width, k), -float(torch.tensor(3.0).log())), torch.zeros(rows, width),
                         1.0)
    batch = Batch(plain.input_ids, plain.labels, plain.loss_mask,
                  {ks.AVOID: torch.tensor([[-1] * width, [-1] * (width - 1) + [2]])}, teacher)
    signals = [ks.ClosedSet(smoothing=0.04, avoid=2.5), ks.Weighted(ks.CrossEntropy(), 0.05)]
    session = backend.prepare(backend.load(tiny_base, base_dtype="fp32"), params=LORA, precision="fp32",
                              optimizer=OPT, admit=admit)
    want = loop.step_loss(session.loaded.model, [batch], signals)["loss"]
    session.optimizer.zero_grad(set_to_none=True)
    losses = [backend.step(session, [batch], signals, max_grad_norm=1.0, lr=1e-2).loss for _ in range(3)]
    assert losses[0]["closed_set"] == pytest.approx(want["closed_set"], rel=1e-5)
    assert losses[0]["ce"] == pytest.approx(want["ce"], rel=1e-5)
    assert losses[-1]["closed_set"] < losses[0]["closed_set"]
    with pytest.raises(KeyError, match="needs batch.teacher"):  # the negative control: the same batch without one
        backend.step(session, [Batch(batch.input_ids, batch.labels, batch.loss_mask, batch.fields)], signals,
                     max_grad_norm=1.0, lr=1e-2)
