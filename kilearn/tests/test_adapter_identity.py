"""Adapter identity and setup failures must never partially mutate the destination model."""

import copy
import json

import pytest
import torch
from safetensors.torch import load_file, save_file

from kilearn import adapters as ka, checkpoint as ck, data as kd, fingerprint as fp, loop, manifest as mf, model as km
from kilearn import signals as ks
from kilearn.testing import sequences

pytestmark = pytest.mark.t0
TARGETS = ("q_proj", "v_proj")
SLOTS = (ka.Slot(2, 4, 1), ka.Slot(3, 6, 2))


def snapshot(model):
    return {"modules": [(n, id(m), m.training) for n, m in model.named_modules()],
            "parameters": [(n, id(p), p.requires_grad) for n, p in model.named_parameters()],
            "state": {n: t.clone() for n, t in model.state_dict().items()}, "rng": torch.get_rng_state().clone()}


def assert_unchanged(model, before):
    after = snapshot(model)
    assert after["modules"] == before["modules"]
    assert after["parameters"] == before["parameters"]
    assert after["state"].keys() == before["state"].keys()
    assert all(torch.equal(before["state"][n], t) for n, t in after["state"].items())
    assert torch.equal(before["rng"], after["rng"])


def choice(kind, targets=TARGETS):
    return ka.LoRA(targets, 2, 4) if kind == "lora" else ka.Bank(targets, SLOTS)


@pytest.mark.parametrize("kind", ("lora", "bank"))
def test_unknown_targets_leave_no_partial_adapter_and_corrected_retry_is_complete(model, kind):
    before = snapshot(model)
    with pytest.raises(KeyError, match="typo"):
        choice(kind, ("q_proj", "typo")).apply(model)
    assert_unchanged(model, before)
    choice(kind).apply(model)
    modules = ka.adapted_modules(model) if kind == "lora" else ka.bank_modules(model)
    assert {n.rsplit(".", 1)[-1] for n in modules} == set(TARGETS)


@pytest.mark.parametrize("kind", ("lora", "bank"))
@pytest.mark.parametrize("changed", ("targets", "rank", "alpha"))
def test_existing_adapters_require_the_entire_requested_specification(model, kind, changed):
    choice(kind).apply(model)
    wanted = ("q_proj",) if changed == "targets" else TARGETS
    if kind == "lora":
        retry = ka.LoRA(wanted, 3 if changed == "rank" else 2, 8 if changed == "alpha" else 4)
    else:
        slots = (ka.Slot(3 if changed == "rank" else 2, 8 if changed == "alpha" else 4, 1), SLOTS[1])
        retry = ka.Bank(wanted, slots)
    before = snapshot(model)
    with pytest.raises(ValueError):
        retry.apply(model)
    assert_unchanged(model, before)
    choice(kind).apply(model)
    assert_unchanged(model, before)


@pytest.mark.parametrize("kind", ("lora", "bank"))
def test_retry_checks_every_existing_module_not_only_the_first(model, kind):
    choice(kind).apply(model)
    modules = ka.adapted_modules(model) if kind == "lora" else ka.bank_modules(model)
    last = list(modules.values())[-1]
    if kind == "lora":
        last.alpha = 8
    else:
        last.slots = (ka.Slot(2, 4, 99), SLOTS[1])
    before = snapshot(model)
    with pytest.raises(ValueError):
        choice(kind).apply(model)
    assert_unchanged(model, before)


@pytest.mark.parametrize("kind", ("lora", "bank"))
def test_preparation_failure_restores_rng_and_does_not_install_any_modules(model, monkeypatch, kind):
    cls = ka.LoRALinear if kind == "lora" else ka.BankLinear
    original, count = cls.__init__, 0

    def failing(self, *args, **kwargs):
        nonlocal count
        original(self, *args, **kwargs)
        count += 1
        if count == 2:
            raise RuntimeError("injected preparation failure")

    monkeypatch.setattr(cls, "__init__", failing)
    before = snapshot(model)
    with pytest.raises(RuntimeError, match="injected preparation"):
        choice(kind).apply(model)
    assert_unchanged(model, before)


@pytest.fixture
def artifact(config, tmp_path):
    manifest = ck.save(km.build(config, seed=0), tmp_path / "base", precision="fp32")
    trained, _ = ck.load(tmp_path / "base")
    choice("lora").apply(trained)
    with torch.no_grad():
        for m in ka.adapted_modules(trained).values():
            m.lora_B.weight.fill_(0.02)
    path = tmp_path / "adapter"
    ka.save(trained, path, base_manifest=manifest, precision="fp32")
    return manifest, path


@pytest.mark.parametrize("operation", ("save", "export", "attach"))
@pytest.mark.parametrize("wrong", ("weights", "config", "manifest"))
def test_actual_base_and_supplied_manifest_must_agree(config, tmp_path, artifact, operation, wrong):
    manifest, path = artifact
    model = km.build(config, seed=99 if wrong == "weights" else 0)
    supplied = copy.deepcopy(manifest)
    if wrong == "config":
        model.config.attention_dropout = 0.25
    elif wrong == "manifest":
        supplied["lineage"]["step"] += 1  # invalidate its digest without changing its claimed base identity
    if operation != "attach":
        choice("lora" if operation == "save" else "bank").apply(model)
    before = snapshot(model)
    destination = tmp_path / "invalid-artifact"
    with pytest.raises((ValueError, km.StrictLoadError)):
        if operation == "save":
            ka.save(model, destination, base_manifest=supplied, precision="fp32")
        elif operation == "export":
            ka.export(model, 1, destination, base_manifest=supplied, precision="fp32")
        else:
            ka.attach(model, path, base_manifest=supplied)
    assert_unchanged(model, before)
    assert not destination.exists()


@pytest.mark.parametrize("field,value", [("use_rslora", True), ("target_modules", ["q_proj"]),
                                         ("lora_dropout", 0.2), ("bias", "all")])
def test_full_adapter_config_is_verified_before_attachment(config, artifact, field, value):
    manifest, path = artifact
    config_path = path / ka.CONFIG_FILE
    data = json.loads(config_path.read_text(encoding="utf-8"))
    data[field] = value
    config_path.write_text(json.dumps(data), encoding="utf-8")
    model = km.build(config, seed=0)
    before = snapshot(model)
    with pytest.raises((ValueError, km.StrictLoadError)):
        ka.attach(model, path, base_manifest=manifest)
    assert_unchanged(model, before)


def rewrite_manifest(path, edit):
    file = path / mf.MANIFEST_FILE
    data = json.loads(file.read_text(encoding="utf-8"))
    edit(data)
    data["digest"] = mf.digest(data)
    file.write_text(json.dumps(data), encoding="utf-8")


@pytest.mark.parametrize("field,value", [("use_rslora", True), ("target_modules", ["q_proj"]), ("bias", "all")])
def test_a_config_signed_into_its_manifest_again_must_still_be_the_adapters_specification(config, artifact, field,
                                                                                        value):
    """The config's hash in the manifest proves the file is the one saved, not that the saved config is the adapter
    the manifest specifies. A config edited and signed into its manifest again verifies, and attach's own comparison
    with the specification refuses it."""
    manifest, path = artifact
    config_path = path / ka.CONFIG_FILE
    data = json.loads(config_path.read_text(encoding="utf-8"))
    data[field] = value
    config_path.write_text(json.dumps(data), encoding="utf-8")

    def sign(m):
        m["model"]["config_sha256"] = mf.sha256_bytes(mf.canonical_json(data))
        m["files"][ka.CONFIG_FILE] = mf.file_entry(config_path)

    rewrite_manifest(path, sign)
    ka.verify(path)  # negative control: every hash agrees, so only the comparison can refuse it
    model = km.build(config, seed=0)
    before = snapshot(model)
    with pytest.raises(ValueError, match="disagrees with the adapter specification"):
        ka.attach(model, path, base_manifest=manifest)
    assert_unchanged(model, before)


@pytest.mark.parametrize("defect", ("missing_file", "changed_values", "missing_descriptor"))
def test_declared_fingerprint_is_required_and_verified_before_attachment(config, artifact, defect):
    manifest, path = artifact
    if defect == "missing_file":
        (path / fp.FILE).unlink()
    elif defect == "changed_values":
        values = load_file(str(path / fp.FILE))
        values["logprobs"] += 0.1
        save_file(values, str(path / fp.FILE))
    else:
        rewrite_manifest(path, lambda m: m.__setitem__("fingerprint", None))
    model = km.build(config, seed=0)
    before = snapshot(model)
    with pytest.raises((ValueError, km.StrictLoadError, FileNotFoundError)):
        ka.attach(model, path, base_manifest=manifest)
    assert_unchanged(model, before)


@pytest.mark.parametrize("defect", ("precision", "vocabulary"))
def test_valid_fingerprint_identity_must_use_the_artifacts_contract(config, artifact, defect):
    manifest, path = artifact
    declared = json.loads((path / mf.MANIFEST_FILE).read_text(encoding="utf-8"))
    descriptor = declared["fingerprint"]
    if defect == "precision":
        descriptor["precision"] = "bf16"
    else:
        spec = descriptor["probes"]
        spec["vocab_size"] *= 2
        ids = fp.probes(spec["vocab_size"], seed=spec["seed"], n=spec["count"], length=spec["length"])
        values = load_file(str(path / fp.FILE))
        values["probe_ids"] = ids
        save_file(values, str(path / fp.FILE))
        spec["sha256"] = mf.tensor_sha256(ids)
    rewrite_manifest(path, lambda m: m.__setitem__("fingerprint", descriptor))
    fp.verify(path, descriptor)  # its files/recipe are self-consistent; the artifact/model contract differs
    model = km.build(config, seed=0)
    before = snapshot(model)
    with pytest.raises(ValueError, match="precision or model vocabulary"):
        ka.attach(model, path, base_manifest=manifest)
    assert_unchanged(model, before)


def test_structurally_invalid_adapter_does_not_install_partial_modules(config, artifact):
    manifest, path = artifact
    tensors = load_file(str(path / ka.WEIGHTS_FILE))
    name = next(n for n in tensors if ".lora_A." in n)
    tensors[name] = tensors[name][:1].contiguous()
    save_file(tensors, str(path / ka.WEIGHTS_FILE))
    rewrite_manifest(path, lambda m: m["tensors"].__setitem__(name, mf.tensor_entry(tensors[name])))
    model = km.build(config, seed=0)
    before = snapshot(model)
    with pytest.raises(km.StrictLoadError):
        ka.attach(model, path, base_manifest=manifest)
    assert_unchanged(model, before)


@pytest.mark.parametrize("existing", (False, True))
def test_attachment_copy_failure_preserves_existing_model_and_adapter(config, artifact, monkeypatch, existing):
    manifest, path = artifact
    model = km.build(config, seed=0)
    if existing:
        choice("lora").apply(model)
        with torch.no_grad():
            for m in ka.adapted_modules(model).values():
                m.lora_B.weight.fill_(0.07)
    for i, p in enumerate(model.parameters()):
        p.requires_grad_(i % 2 == 0)
    before = snapshot(model)
    original, count = torch.Tensor.copy_, 0

    def failing(self, *args, **kwargs):
        nonlocal count
        count += 1
        if count == 2:
            raise RuntimeError("injected copy failure")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "copy_", failing)
    with pytest.raises(RuntimeError, match="injected copy failure"):
        ka.attach(model, path, base_manifest=manifest)
    assert_unchanged(model, before)


def test_attachment_preserves_a_live_optimizer_and_the_next_step_updates_the_attached_adapter(config, artifact):
    manifest, path = artifact
    model = km.build(config, seed=0)
    params = choice("lora")
    params.apply(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0)
    run = loop.start(model, params, "fp32", optimizer)
    data = kd.TokenStream(sequences(16), seq_len=16, batch_size=4, seed=0)
    loop.step(model, run, [next(data)], [ks.CrossEntropy()], optimizer)
    modules = [(n, id(m)) for n, m in model.named_modules()]
    parameters = {n: p for n, p in model.named_parameters()}
    optimizer_state = {id(p): {n: t.clone() for n, t in state.items()} for p, state in optimizer.state.items()}

    ka.attach(model, path, base_manifest=manifest)

    assert [(n, id(m)) for n, m in model.named_modules()] == modules
    assert all(p is parameters[n] for n, p in model.named_parameters())
    held = {id(p) for group in optimizer.param_groups for p in group["params"]}
    assert all(id(p) in held for p in model.parameters() if p.requires_grad)
    assert optimizer_state.keys() == {id(p) for p in optimizer.state}
    assert all(torch.equal(t, optimizer_state[id(p)][n]) for p, state in optimizer.state.items()
               for n, t in state.items())
    saved = load_file(str(path / ka.WEIGHTS_FILE))
    assert all(torch.equal(t, saved[ka.PEFT_PREFIX + n]) for n, t in ka.adapter_state(model).items())
    attached = {n: t.clone() for n, t in ka.adapter_state(model).items()}
    loop.step(model, run, [next(data)], [ks.CrossEntropy()], optimizer)
    assert any(p.grad is not None and bool(p.grad.abs().max() > 0) for p in model.parameters() if p.requires_grad)
    assert any(not torch.equal(t, attached[n]) for n, t in ka.adapter_state(model).items())


@pytest.mark.parametrize("failure", ("copy", "trainability"))
def test_existing_adapter_commit_failure_restores_values_objects_flags_and_rng(config, artifact, monkeypatch, failure):
    manifest, path = artifact
    model = km.build(config, seed=0)
    choice("lora").apply(model)
    with torch.no_grad():
        for m in ka.adapted_modules(model).values():
            m.lora_B.weight.fill_(0.07)
    for i, p in enumerate(model.parameters()):
        p.requires_grad_(i % 2 == 0)
    before = snapshot(model)
    existing = {id(p) for n, p in model.named_parameters() if ".lora_" in n}
    original_copy, original_train = torch.Tensor.copy_, ka._train_only_adapters
    committed = 0

    def copying(self, *args, **kwargs):
        nonlocal committed
        if id(self) in existing:
            committed += 1
            if failure == "copy" and committed == 3:
                assert any(not torch.equal(t, before["state"][n]) for n, t in ka.adapter_state(model).items())
                raise RuntimeError("injected commit failure")
        return original_copy(self, *args, **kwargs)

    def training(model):
        result = original_train(model)
        if failure == "trainability":
            raise RuntimeError("injected commit failure")
        return result

    monkeypatch.setattr(torch.Tensor, "copy_", copying)
    monkeypatch.setattr(ka, "_train_only_adapters", training)
    with pytest.raises(RuntimeError, match="injected commit failure"):
        ka.attach(model, path, base_manifest=manifest)
    assert committed >= 3
    assert_unchanged(model, before)


@pytest.mark.parametrize("kind", ("lora", "bank"))
def test_adapter_artifacts_record_the_supplied_data_identity(config, tmp_path, kind):
    model = km.build(config, seed=0)
    base = ck.save(model, tmp_path / "base", precision="fp32")
    choice(kind).apply(model)
    data_digest = "d" * 64
    if kind == "lora":
        manifest = ka.save(model, tmp_path / "out", base_manifest=base, precision="fp32", data_sha256=data_digest)
    else:
        manifest = ka.export(model, 1, tmp_path / "out", base_manifest=base, precision="fp32", data_sha256=data_digest)
    assert manifest["lineage"]["data_sha256"] == data_digest
