"""With flash-linear-attention loaded, transformers sends every gated-delta-rule layer (Qwen3.5's linear attention) to
its Triton kernels on every device, and a CPU forward fails deep in Triton. A model kilearn builds refuses that forward
first, with the reason, by any call path. Only the models kilearn loads are changed: transformers' functions and
classes, and every model built outside kilearn in the same process, are left as they were. And with
flash-linear-attention not loaded nothing is changed at all."""

import copy
import functools
import importlib.util
import sys
import types

import pytest
import torch
from transformers import AutoModelForCausalLM

from kilearn import model as km
from kilearn import onboard
from kilearn import params as kp
from kilearn.testing import tiny_config

pytestmark = pytest.mark.t0

# flash-linear-attention really installed (a GPU node's kit): transformers bound its kernels when the model's module
# was imported, so a CPU forward of a model kilearn did not load goes to Triton, and a process without it cannot be
# made here; the cases that run one skip
try:
    INSTALLED = importlib.util.find_spec("fla") is not None
except ValueError:  # imported already, without a spec
    INSTALLED = True
without_fla = pytest.mark.skipif(INSTALLED, reason="flash-linear-attention is installed: transformers has bound its "
                                                   "kernels, there is no process without it here")
REFUSED = "flash-linear-attention is loaded.*cannot run CPU tensors"


def linear_attention(model):
    return [m for m in model.modules() if type(m).__name__.endswith("GatedDeltaNet")]


@pytest.fixture
def fla(monkeypatch):
    monkeypatch.setitem(sys.modules, "fla", types.ModuleType("fla"))  # what a GPU kit's environment holds


@pytest.fixture(scope="module")
def transformers_class():
    """The tiny Qwen3.5's linear-attention class, as transformers defines it."""
    return type(linear_attention(AutoModelForCausalLM.from_config(tiny_config()))[0])


def transformers_state(cls):
    """Every attribute of every transformers module, and of the layer class and its bases, by identity: what a
    process-wide change to transformers would change."""
    modules = {name: dict(vars(module)) for name, module in list(sys.modules.items())
               if name.split(".")[0] == "transformers" and module is not None}
    classes = {c: dict(vars(c)) for c in cls.__mro__}
    return modules, classes


def same_objects(before, after):
    return before.keys() <= after.keys() and all(after[k] is v for k, v in before.items())


@without_fla
def test_without_flash_linear_attention_the_model_and_transformers_are_as_they_were(monkeypatch, transformers_class):
    monkeypatch.delitem(sys.modules, "fla", raising=False)
    model = km.build(tiny_config(), seed=0)
    assert linear_attention(model) and all(type(m) is transformers_class for m in linear_attention(model))
    assert not any(m._forward_pre_hooks or "forward" in vars(m) for m in linear_attention(model))
    assert torch.isfinite(model(input_ids=torch.tensor([[1, 2, 3]])).logits).all()


def test_with_flash_linear_attention_loaded_a_cpu_forward_is_refused_by_any_path(fla, transformers_class):
    ids = torch.tensor([[1, 2, 3]])
    for model in (km.build(tiny_config(), seed=0), km.build(tiny_config(), seed=0, init=False)):
        layers = linear_attention(model)
        assert all(type(m).__bases__ == (transformers_class,) for m in layers)  # its own class, the same name
        assert all(type(m).__name__ == transformers_class.__name__ for m in layers)
        with pytest.raises(RuntimeError, match=REFUSED):
            model(input_ids=ids)
    layer = layers[0]
    hidden = torch.zeros(1, 3, model.config.hidden_size)
    with pytest.raises(RuntimeError, match="Qwen3_5GatedDeltaNet's linear attention"):  # forward called directly:
        layer.forward(hidden)  # torch runs no hook on this path
    with pytest.raises(RuntimeError, match=REFUSED):  # the layer's input given by name
        layer(hidden_states=hidden)
    kept = layer.forward  # a wrapper that kept layer.forward, as accelerate's hooks do
    layer.forward = functools.update_wrapper(functools.partial(lambda module, *a, **k: kept(*a, **k), layer), kept)
    with pytest.raises(RuntimeError, match=REFUSED):
        layer(hidden)
    del layer.forward
    with pytest.raises(RuntimeError, match=REFUSED):  # under a contract: kilearn's fp32 island wraps the forward
        with kp.compute("bf16", model, onboard.fp32_modules(model, "bf16")):
            model(input_ids=ids)
    km.recompute_layers(model)  # a training forward whose decoder layers recompute
    with pytest.raises(RuntimeError, match=REFUSED):
        model.train()(input_ids=ids).logits.sum().backward()
    copied = copy.deepcopy(model)  # a deep copy refuses too, as its own model
    assert [type(m) for m in linear_attention(copied)] == [type(m) for m in linear_attention(model)]
    with pytest.raises(RuntimeError, match=REFUSED):
        copied(input_ids=ids)


def test_one_refusing_class_a_transformers_class_and_a_layer_guarded_once(fla, transformers_class):
    """Every build's layers share one refusing class (a compiled forward is reused, nothing accumulates), and a model
    guarded again is guarded once."""
    first, second = km.build(tiny_config(), seed=0), km.build(tiny_config(), seed=1)
    classes = {type(m) for m in linear_attention(first) + linear_attention(second)}
    assert len(classes) == 1 and next(iter(classes)).__bases__ == (transformers_class,)
    km._guard_linear_attention(first)
    assert {type(m) for m in linear_attention(first)} == classes


def test_the_refusal_lets_a_device_input_through_to_the_forward_it_had():
    class Layer(torch.nn.Module):
        def forward(self, hidden_states, scale=1):
            return ("ran", scale)

    refusing = km._refusing_cpu(Layer)()
    meta = torch.empty(1, 3, 8, device="meta")
    assert refusing.forward(meta, scale=2) == ("ran", 2) and refusing(hidden_states=meta) == ("ran", 1)
    assert refusing(None) == ("ran", 1)  # no tensor input: nothing to refuse
    with pytest.raises(RuntimeError, match="Layer's linear attention"):
        refusing(hidden_states=torch.zeros(1, 3, 8))


def test_a_model_kilearn_did_not_load_is_left_as_transformers_built_it(fla, transformers_class):
    """Since 2026-12-06: with flash-linear-attention loaded, kilearn changes only the models it loads.
    transformers' functions and classes are the same objects before and after kilearn loads models (both build paths
    and the onboarding gate's own), and a model built outside kilearn in the same process has transformers' own
    layers, which run, on CPU here, exactly as one built before kilearn loaded anything."""
    ids = torch.tensor([[1, 2, 3]])
    torch.manual_seed(0)
    before_model = AutoModelForCausalLM.from_config(tiny_config())
    modules, classes = transformers_state(transformers_class)

    guarded = km.build(tiny_config(), seed=0)
    km.build(tiny_config(), seed=0, init=False)
    with pytest.raises(RuntimeError, match=REFUSED):
        onboard._consumed(tiny_config())

    after_modules, after_classes = transformers_state(transformers_class)
    assert all(same_objects(attributes, after_modules[name]) for name, attributes in modules.items())
    assert all(same_objects(attributes, after_classes[c]) for c, attributes in classes.items())
    torch.manual_seed(0)
    other = AutoModelForCausalLM.from_config(tiny_config())
    assert all(type(m) is transformers_class for m in linear_attention(other))
    assert not any(m._forward_pre_hooks or "forward" in vars(m) for m in other.modules())
    with pytest.raises(RuntimeError, match=REFUSED):  # kilearn's own model, in the same process, still refuses
        guarded(input_ids=ids)
    if not INSTALLED:  # with the real library, transformers' own model goes to Triton on CPU, as transformers made it
        assert torch.equal(other(input_ids=ids).logits, before_model(input_ids=ids).logits)


def test_the_onboarding_gate_refuses_its_cpu_forward_too(fla):
    """G0 reads which config keys a forward uses by building the model itself on CPU: the same refusal, not Triton's."""
    with pytest.raises(RuntimeError, match="flash-linear-attention is loaded"):
        onboard._consumed(tiny_config())


@without_fla
def test_without_flash_linear_attention_the_onboarding_gate_reads_its_keys_as_before(monkeypatch, transformers_class):
    monkeypatch.delitem(sys.modules, "fla", raising=False)
    built, guard = [], km._guard_linear_attention
    monkeypatch.setattr(km, "_guard_linear_attention", lambda model: built.append(guard(model)) or built[-1])
    assert onboard._consumed(tiny_config())  # the keys a forward read
    assert built and all(type(m) is transformers_class for m in linear_attention(built[0]))
