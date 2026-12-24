"""T0: decoder layers that keep their input and make their activations again in the backward pass (`model.
recompute_layers`), under the two-bit contracts. A two-bit linear's backward makes its hard weight again from the
module, and the fp32 islands are entered a second time after the forward's context has closed: the gradients have
to be those of the pass that kept everything."""

import copy

import pytest
import torch
from torch import nn

from kilearn import data as kd
from kilearn import loop, onboard, w2
from kilearn import model as km
from kilearn import params as kp
from kilearn import signals as ks
from kilearn.testing import sequences, tiny_config

# The study shapes (conftest.py), and those whose support records its admissions read.
pytestmark = [pytest.mark.t0, pytest.mark.usefixtures("two_bit_shapes"),
              pytest.mark.shape_records("t128-h1024s-fp32", "t128-h1024s-v4-bf16", "w2-h4096s-fp32")]

CE = [ks.CrossEntropy()]


def _batch():
    return next(kd.TokenStream(sequences(64), seq_len=16, batch_size=8, seed=0))


def _step(base, precision, every, frozen):
    model = copy.deepcopy(base)
    names = onboard.install(model, precision)
    if frozen:
        for module in [*w2.linears(model).values(), *w2.tables(model).values()]:
            module.freeze()
    chosen = names + (() if frozen else w2.latent_names(model) + w2.table_latent_names(model))
    params = kp.Subset(chosen)
    params.apply(model)
    layers = km.recompute_layers(model, every) if every else 0
    calls, original = [], w2.W2Linear.forward  # every forward of a two-bit linear in a decoder layer, counted
    w2.W2Linear.forward = lambda self, x: (calls.append(self.table), original(self, x))[1]
    try:
        optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.0)
        (metrics,) = loop.train(model, params, iter([_batch()]), CE, precision, optimizer=optimizer, steps=1)
    finally:
        w2.W2Linear.forward = original
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.requires_grad}
    return metrics.loss["ce"], grads, calls.count(False), layers


@pytest.mark.parametrize("precision", ["w2-h32-fp32", "w2-h32-bf16", "w2-h4096s-fp32", "t128-h1024s-fp32",
                                       "w2-h32-v4-fp32", "w2-h32-v4-bf16", "t128-h1024s-v4-bf16"])
@pytest.mark.parametrize("frozen", [False, True])
def test_recomputed_layers_give_the_gradients_of_the_pass_that_kept_everything(precision, frozen):
    """Every trainable tensor, latent and frozen. Under bf16 compute the gradients are the same to the bit. Under
    fp32 compute they differ by rounding alone — at most 1.5e-7 of a tensor's norm, measured — because the sums of
    a layer's input gradient are taken in another order. The forward is the same to the bit under both. That the
    layers did recompute: each of the 25 two-bit linears ran twice in the step, once in the backward pass."""
    base = km.build(tiny_config(), seed=0)
    loss, grads, ran, _ = _step(base, precision, 0, frozen)
    loss_again, again, ran_again, layers = _step(base, precision, 1, frozen)
    assert layers == 4 and loss_again == loss and (ran, ran_again) == (25, 50)
    assert grads.keys() == again.keys() and all(float(g.abs().sum()) > 0 for g in again.values())
    apart = max(float((grads[n] - again[n]).norm() / grads[n].norm()) for n in grads)
    if kp.contract(precision).compute is None:
        assert apart < 1e-6
    else:
        assert apart == 0 and all(torch.equal(grads[n], again[n]) for n in grads)


def test_recomputing_every_second_layer_keeps_the_others_and_a_model_without_such_layers_is_refused():
    base = km.build(tiny_config(), seed=0)
    _, grads, ran, _ = _step(base, "w2-h32-fp32", 0, False)
    _, half, ran_half, layers = _step(base, "w2-h32-fp32", 2, False)
    assert layers == 2 and ran == 25 and 25 < ran_half < 50  # layers 0 and 2 of four ran twice
    assert max(float((grads[n] - half[n]).norm() / grads[n].norm()) for n in grads) < 1e-6
    with pytest.raises(ValueError, match="has no layers that recompute"):
        km.recompute_layers(nn.Linear(4, 4))
    for wrong in (0, -1, 1.5):
        with pytest.raises(ValueError, match="positive integer"):
            km.recompute_layers(base, wrong)


def test_the_re_entrant_form_would_leave_the_first_layer_without_gradients():
    """Why `recompute_layers` passes use_reentrant=False: torch's re-entrant checkpoint returns an output that
    needs no gradient when none of its inputs does, and the first decoder layer's input is the output of a frozen
    embedding. (Hugging Face's own enabling call works around it by making the embedding's output require one.)"""
    from torch.utils.checkpoint import checkpoint

    layer, x = nn.Linear(4, 4), torch.randn(2, 4)
    with pytest.warns(UserWarning, match="None of the inputs have requires_grad=True"):
        out = checkpoint(layer, x, use_reentrant=True)
    assert not out.requires_grad
    assert checkpoint(layer, x, use_reentrant=False).requires_grad
