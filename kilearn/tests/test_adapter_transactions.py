"""Late adapter failures restore live objects and permit a corrected retry."""

import pytest
import torch
from torch.nn.modules.module import register_module_module_registration_hook

from kilearn import adapters as ka, checkpoint as ck, fingerprint as fp, model as km

pytestmark = pytest.mark.t0
TARGETS = ("q_proj", "v_proj")
SLOTS = (ka.Slot(2, 4, 1), ka.Slot(3, 6, 2))


def _choice(kind):
    return ka.LoRA(TARGETS, 2, 4) if kind == "lora" else ka.Bank(TARGETS, SLOTS)


def _snapshot(model):
    return {"modules": [(n, id(m), m.training) for n, m in model.named_modules()],
            "parameters": [(n, id(p), p.requires_grad) for n, p in model.named_parameters()],
            "state": {n: t.clone() for n, t in model.state_dict().items()},
            "rng": torch.get_rng_state().clone()}


def _unchanged(model, before):
    after = _snapshot(model)
    assert after["modules"] == before["modules"]
    assert after["parameters"] == before["parameters"]
    assert after["state"].keys() == before["state"].keys()
    assert all(torch.equal(before["state"][n], t) for n, t in after["state"].items())
    assert torch.equal(before["rng"], after["rng"])


def _mixed_flags(model):
    for i, module in enumerate(model.modules()):
        module.training = bool(i % 2)
    for i, parameter in enumerate(model.parameters()):
        parameter.requires_grad_(bool(i % 2))


def _failing_registration(model):
    """The first live replacement succeeds; every subsequent registration raises, including rollback attempts."""
    targets = {n for n, m in model.named_modules()
               if isinstance(m, (torch.nn.Linear, ka.BankLinear)) and n.split(".")[-1] in TARGETS}
    parents = {(id(model.get_submodule(n.rsplit(".", 1)[0])), n.rsplit(".", 1)[1]) for n in targets}
    calls = []

    def hook(parent, name, module):
        if (id(parent), name) in parents:
            calls.append((parent, name, module))
            if len(calls) >= 2:
                raise RuntimeError("persistent live registration failure")

    return register_module_module_registration_hook(hook), calls


@pytest.mark.parametrize("kind", ("lora", "bank"))
def test_apply_rolls_back_late_registration_failure_and_retry_is_complete(model, kind):
    _mixed_flags(model)
    before = _snapshot(model)
    handle, calls = _failing_registration(model)
    try:
        with pytest.raises(RuntimeError, match="persistent live registration failure"):
            _choice(kind).apply(model)
    finally:
        handle.remove()
    assert len(calls) >= 2
    _unchanged(model, before)
    _choice(kind).apply(model)
    modules = ka.adapted_modules(model) if kind == "lora" else ka.bank_modules(model)
    assert {n.split(".")[-1] for n in modules} == set(TARGETS)
    assert all(p.requires_grad == (".lora_" in n) for n, p in model.named_parameters())


@pytest.mark.parametrize("kind", ("lora", "bank"))
def test_apply_refuses_a_registration_hook_substituting_an_unvalidated_module(model, kind):
    _mixed_flags(model)
    before = _snapshot(model)
    substitutions = []
    parents = {id(m) for m in model.modules()}

    def substitute(parent, name, module):
        if id(parent) in parents and name in TARGETS:
            substitutions.append(name)
            return parent._modules[name]  # a hook kept the original Linear instead of the prepared adapter

    handle = register_module_module_registration_hook(substitute)
    try:
        with pytest.raises(RuntimeError, match="registration changed the prepared adapter"):
            _choice(kind).apply(model)
    finally:
        handle.remove()
    assert substitutions
    _unchanged(model, before)
    assert _choice(kind).apply(model)


def test_fresh_attachment_rolls_back_late_registration_failure_and_retries(config, tmp_path):
    trained = km.build(config, seed=0)
    manifest = ck.save(trained, tmp_path / "base", precision="fp32")
    _choice("lora").apply(trained)
    with torch.no_grad():
        for module in ka.adapted_modules(trained).values():
            module.lora_B.weight.fill_(0.02)
    destination = tmp_path / "adapter"
    ka.save(trained, destination, base_manifest=manifest, precision="fp32")
    model = km.build(config, seed=0)
    _mixed_flags(model)
    before = _snapshot(model)
    handle, calls = _failing_registration(model)
    try:
        with pytest.raises(RuntimeError, match="persistent live registration failure"):
            ka.attach(model, destination, base_manifest=manifest)
    finally:
        handle.remove()
    assert len(calls) >= 2
    _unchanged(model, before)
    ka.attach(model, destination, base_manifest=manifest)
    assert all(torch.equal(t, ka.adapter_state(trained)[n]) for n, t in ka.adapter_state(model).items())


def test_bank_export_rolls_back_late_registration_failure_without_publishing(config, tmp_path):
    model = km.build(config, seed=0)
    manifest = ck.save(model, tmp_path / "base", precision="fp32")
    _choice("bank").apply(model)
    _mixed_flags(model)
    before = _snapshot(model)
    destination = tmp_path / "adapter"
    handle, calls = _failing_registration(model)
    try:
        with pytest.raises(RuntimeError, match="persistent live registration failure"):
            ka.export(model, 1, destination, base_manifest=manifest, precision="fp32")
    finally:
        handle.remove()
    assert len(calls) >= 2
    _unchanged(model, before)
    assert not destination.exists() and not list(tmp_path.glob(".kilearn-*"))
    ka.export(model, 1, destination, base_manifest=manifest, precision="fp32")
    _unchanged(model, before)
    assert destination.is_dir()


def test_bank_export_late_artifact_failure_preserves_modes_rng_objects_and_allows_retry(config, tmp_path, monkeypatch):
    model = km.build(config, seed=0)
    manifest = ck.save(model, tmp_path / "base", precision="fp32")
    _choice("bank").apply(model)
    _mixed_flags(model)
    before = _snapshot(model)
    destination = tmp_path / "adapter"
    original_write = fp.write
    reached_fingerprint = []

    def fail_after_fingerprint(model, directory, **kwargs):
        result = original_write(model, directory, **kwargs)
        assert (directory / ka.WEIGHTS_FILE).is_file()
        assert (directory / fp.FILE).is_file()
        reached_fingerprint.append(result)
        torch.rand(1)
        raise RuntimeError("late artifact failure")

    with monkeypatch.context() as patch:
        patch.setattr(fp, "write", fail_after_fingerprint)
        with pytest.raises(RuntimeError, match="late artifact failure"):
            ka.export(model, 2, destination, base_manifest=manifest, precision="fp32")
    assert reached_fingerprint
    _unchanged(model, before)
    assert not destination.exists() and not list(tmp_path.glob(".kilearn-*"))
    ka.export(model, 2, destination, base_manifest=manifest, precision="fp32")
    _unchanged(model, before)
    attached = km.build(config, seed=0)
    ka.attach(attached, destination, base_manifest=manifest)
    for name, bank in ka.bank_modules(model).items():
        lora = attached.get_submodule(name)
        assert torch.equal(lora.lora_A.weight, bank.lora_A[1])
        assert torch.equal(lora.lora_B.weight, bank.lora_B[1])
