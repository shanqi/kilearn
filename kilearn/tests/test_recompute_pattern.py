"""T0: one recompute pattern with one meaning (`model.Recompute`, the precision spec, "Recomputed layers").

A downstream project said "keep every K-th layer" (every layer recomputes but layers 0, K, 2K, ...) where kilearn says
"recompute every N-th" (layers 0, N, 2N, ... recompute, the others keep): two settings named alike that mean
opposite sets. Here both forms are one pattern, stated as the set of layers that recompute, counted as transformers
counts them. These tests hold the pattern to that set, the model to the pattern, and the reader to the model; each
check has a negative control."""

from __future__ import annotations

import copy

import pytest
import torch
from transformers.modeling_layers import GradientCheckpointingLayer

from kilearn import data as kd
from kilearn import loop
from kilearn import model as km
from kilearn import params as kp
from kilearn import signals as ks
from kilearn.testing import sequences, tiny_config

pytestmark = pytest.mark.t0

LAYERS = 4  # tiny_config's decoder layers


def _decoder_layers(model):
    return [m for m in model.modules() if isinstance(m, GradientCheckpointingLayer)]


def test_the_two_forms_are_complementary_sets_of_layers():
    """`every=N` recomputes 0, N, 2N, ...; `keep_every=K` recomputes every layer but those. For the same number
    the two sets are disjoint and together every layer: complements, not synonyms."""
    assert km.Recompute(every=1).layers(5) == (0, 1, 2, 3, 4)
    assert km.Recompute(every=2).layers(5) == (0, 2, 4)
    assert km.Recompute(keep_every=2).layers(5) == (1, 3)
    assert km.Recompute(keep_every=3).layers(7) == (1, 2, 4, 5)
    for n in (2, 3, 4):
        every, keep = set(km.Recompute(every=n).layers(9)), set(km.Recompute(keep_every=n).layers(9))
        assert every.isdisjoint(keep) and every | keep == set(range(9))
    # The negative control: the old reading, keep-every-K taken as recompute-every-K, is another set.
    assert km.Recompute(keep_every=2).layers(5) != km.Recompute(every=2).layers(5)
    assert km.Recompute(every=3).record() == {"every": 3} and km.Recompute(keep_every=3).record() == {"keep_every": 3}


@pytest.mark.parametrize("kwargs,message", [
    ({}, "one of every"), ({"every": 2, "keep_every": 3}, "one of every"),
    ({"every": 0}, "positive integer"), ({"every": -1}, "positive integer"), ({"every": 1.5}, "positive integer"),
    ({"every": True}, "positive integer"), ({"keep_every": 1}, "2 or more"), ({"keep_every": 0}, "2 or more"),
    ({"keep_every": 2.0}, "2 or more"), ({"keep_every": True}, "2 or more")])
def test_a_pattern_is_one_form_with_a_number_that_names_layers(kwargs, message):
    with pytest.raises(ValueError, match=message):
        km.Recompute(**kwargs)


def test_good_patterns_are_taken():  # the negative control of the refusals above
    assert km.Recompute(every=1).every == 1 and km.Recompute(keep_every=2).keep_every == 2


@pytest.mark.parametrize("call,expected", [
    ({}, (0, 1, 2, 3)), ({"every": 1}, (0, 1, 2, 3)), ({"every": 2}, (0, 2)), ({"every": 3}, (0, 3)),
    ({"keep_every": 2}, (1, 3)), ({"keep_every": 3}, (1, 2)), ({"keep_every": 4}, (1, 2, 3))])
def test_the_model_recomputes_the_layers_the_pattern_names_and_the_reader_says_so(call, expected):
    """`recompute_layers` sets the layers the pattern names, transformers' own count for `every` included, and
    `recomputed` reads them back from the model. Its return value is how many."""
    model = km.build(tiny_config(), seed=0)
    assert km.recomputed(model) == ()  # the negative control: a model that was not asked recomputes nothing
    assert km.recompute_layers(model, **call) == len(expected)
    assert km.recomputed(model) == expected
    pattern = km.Recompute(**(call or {"every": 1}))
    assert km.recomputed(model) == pattern.layers(LAYERS)
    # The reader reads the model, not the pattern: a layer set back is no longer reported.
    _decoder_layers(model)[expected[0]].gradient_checkpointing = False
    assert km.recomputed(model) == expected[1:]


def test_the_positional_every_and_the_default_are_what_they_were():
    """Callers that pass `every` by position, or nothing, get what they got before the pattern existed."""
    model = km.build(tiny_config(), seed=0)
    assert km.recompute_layers(model, 2) == 2 and km.recomputed(model) == (0, 2)
    again = km.build(tiny_config(), seed=0)
    assert km.recompute_layers(again) == LAYERS and km.recomputed(again) == (0, 1, 2, 3)


def test_a_pattern_that_leaves_no_layer_recomputing_is_refused():
    """One decoder layer and keep_every=2: layer 0 keeps, nothing recomputes. Refused, rather than a run that
    records a recompute pattern and recomputes nothing."""
    config = tiny_config()
    config.num_hidden_layers = 1
    config.layer_types = config.layer_types[:1]
    with pytest.raises(ValueError, match="has no layers that recompute"):
        km.recompute_layers(km.build(config, seed=0), keep_every=2)
    assert km.recompute_layers(km.build(config, seed=0), every=1) == 1  # the negative control: every=1 recomputes it


def _step(base, **call):
    """One fp32 training step: the loss, every gradient, and how many times each decoder layer ran."""
    model = copy.deepcopy(base)
    if call:
        km.recompute_layers(model, **call)
    runs = [0] * LAYERS
    for i, layer in enumerate(_decoder_layers(model)):
        layer.register_forward_pre_hook(lambda *_, i=i: runs.__setitem__(i, runs[i] + 1))
    params = kp.Full()
    batch = next(kd.TokenStream(sequences(64), seq_len=16, batch_size=8, seed=0))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    (metrics,) = loop.train(model, params, iter([batch]), [ks.CrossEntropy()], "fp32", optimizer=optimizer, steps=1)
    return metrics.loss["ce"], {n: p.grad.clone() for n, p in model.named_parameters()}, runs


def test_keep_every_runs_the_layers_it_names_twice_and_gives_the_gradients_of_the_pass_that_kept_everything():
    """In a step, a layer that recomputes runs twice and one that keeps runs once: with keep_every=2, layers 1 and
    3. The loss is the same to the bit and every gradient the same to fp32 rounding."""
    base = km.build(tiny_config(), seed=0)
    loss, grads, runs = _step(base)
    loss_kept, kept, runs_kept = _step(base, keep_every=2)
    loss_every, _, runs_every = _step(base, every=2)
    assert runs == [1, 1, 1, 1] and runs_kept == [1, 2, 1, 2]
    assert runs_every == [2, 1, 2, 1]  # the negative control: every=2 is the other half
    assert loss_kept == loss and grads.keys() == kept.keys()
    assert max(float((grads[n] - kept[n]).norm() / grads[n].norm().clamp_min(1e-30)) for n in grads) < 1e-6
