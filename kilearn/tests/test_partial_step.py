"""T0: a step made a few micro-batches at a time (loop.begin, accumulate, finish). The same micro-batches in the same
order give the same bytes however they are split into calls, the step's gradient to rounding, and every step that
one division at the end could not make exactly is refused before anything moves."""

import pytest
import torch

from kilearn import adapters as ka
from kilearn import loop
from kilearn import model as km
from kilearn import signals as ks

from kilearn.testing import VOCAB

pytestmark = pytest.mark.t0

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "out_proj", "gate_proj", "up_proj", "down_proj")
PG_KL = [ks.Weighted(ks.PolicyGradient(form="tis", cap=2.0), 1.0),
         ks.Weighted(ks.ReferenceKL(form="exact", against="start"), 0.04)]


def _batch(model, seed, rows=3, length=12, prompt=4):
    """Rows with a prompt (not weighed), uneven completion lengths, advantages, and sampler log-probabilities near the
    model's own: what an RL round's group gives the trainer."""
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, VOCAB, (rows, length + 1), generator=g)
    mask = torch.zeros(rows, length, dtype=torch.bool)
    for r in range(rows):
        mask[r, prompt:prompt + 2 + int(torch.randint(0, length - prompt - 1, (1,), generator=g))] = True
    batch = ks.Batch(ids[:, :-1], ids[:, 1:], mask)
    with torch.no_grad():
        own = loop.token_logprobs(model, batch)
    sampler = (own + 0.05 * torch.randn(own.shape, generator=g)).clamp(max=0.0)
    sampler = torch.where(mask, sampler, torch.full_like(sampler, -60.0))
    advantages = torch.randn(rows, 1, generator=g).expand(rows, length) * mask
    return ks.Batch(batch.input_ids, batch.labels, mask, {"advantages": advantages, "sampler_logprobs": sampler})


def _run(config, optimizer="adamw", signals=PG_KL):
    """A LoRA run whose adapter has moved from its start, so the reference KL against the start trains too."""
    model = km.build(config, seed=0)
    params = ka.LoRA(TARGETS, rank=4, alpha=8.0)
    params.apply(model)
    g = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for m in ka.adapted_modules(model).values():
            m.lora_B.weight.add_(torch.randn(m.lora_B.weight.shape, generator=g) * 0.05)
    start = ka.snapshot(model)
    with torch.no_grad():
        for m in ka.adapted_modules(model).values():
            m.lora_B.weight.add_(torch.randn(m.lora_B.weight.shape, generator=g) * 0.05)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = (torch.optim.SGD(trainable, lr=1.0) if optimizer == "sgd" else torch.optim.AdamW(trainable, lr=1e-2))
    run = loop.start(model, params, "fp32", opt)
    run.reference_start = start
    batches = [_batch(model, seed) for seed in range(5)]
    return model, run, opt, batches


def _state(model, opt):
    """The trainable weights and the optimizer's state, by parameter name."""
    named = {n: p for n, p in model.named_parameters() if p.requires_grad}
    return ({n: p.detach().clone() for n, p in named.items()},
            {n: {k: v.clone() for k, v in opt.state[p].items() if torch.is_tensor(v)}
             for n, p in named.items() if p in opt.state})


def _by_parts(model, run, opt, batches, splits, signals=PG_KL, **kw):
    partial = loop.begin(opt, signals, **kw)
    at = 0
    for n in splits:
        loop.accumulate(model, run, partial, batches[at:at + n])
        at += n
    assert at == len(batches)
    return loop.finish(model, run, partial, opt)


@pytest.mark.parametrize("splits", [(5,), (2, 1, 2), (1, 1, 1, 1, 1)])
def test_the_same_micro_batches_give_the_same_bytes_however_they_come(config, splits):
    """Two steps each, so the second runs on what the first moved: weights, optimizer state and every metric."""
    def two(splits):
        model, run, opt, batches = _run(config)
        made = [_by_parts(model, run, opt, batches, splits, max_grad_norm=1.0) for _ in range(2)]
        return made, _state(model, opt)

    (whole, (w, s)), (split, (w2, s2)) = two((5,)), two(splits)
    assert split == whole
    assert w.keys() == w2.keys() and all(torch.equal(w[n], w2[n]) for n in w)
    assert s and s.keys() == s2.keys() and all(torch.equal(s[n][k], s2[n][k]) for n in s for k in s[n])


def _recorded(model, opt):
    """The gradients each update is given, recorded in place of the update (nothing moves)."""
    grads = {}

    def record(closure=None):
        grads.update({n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None})

    opt.step = record
    return grads


def test_a_step_made_part_by_part_is_the_steps_gradient_to_rounding(config):
    """Against loop.step on the same micro-batches: the gradient each update is given, and every metric (the loss and
    the mismatch to rounding)."""
    model, run, opt, batches = _run(config)
    by_step = _recorded(model, opt)
    stepped = loop.step(model, run, batches, PG_KL, opt)
    model, run, opt, batches = _run(config)
    by_parts = _recorded(model, opt)
    made = _by_parts(model, run, opt, batches, (2, 1, 2))

    assert by_step and by_parts.keys() == by_step.keys()
    assert any(not torch.equal(by_parts[n], g) for n, g in by_step.items())  # rounded differently: not the same bytes
    for n, g in by_step.items():
        torch.testing.assert_close(by_parts[n], g, rtol=1e-4, atol=1e-6 * float(g.abs().max()) + 1e-12, msg=n)
    assert made.step == stepped.step and made.weight == stepped.weight and made.masked == stepped.masked
    assert made.loss == pytest.approx(stepped.loss, rel=1e-5)
    assert made.loss["kl_ref"] > 1e-6  # the adapter is not at its start: the KL trains too
    assert made.grad_norm == pytest.approx(stepped.grad_norm, rel=1e-5)
    assert made.mismatch.keys() == stepped.mismatch.keys() == {"pg"}
    for key, value in stepped.mismatch["pg"].items():
        assert made.mismatch["pg"][key] == pytest.approx(value, rel=1e-5, abs=1e-9), key


def test_negative_control_each_part_divided_by_its_own_weight_differs(config):
    """A mean of each part's own means (what a trainer that normalised each group as it came would make) is visibly
    not the step's gradient, so the comparison above could see one."""
    model, run, opt, batches = _run(config)
    by_step = _recorded(model, opt)
    loop.step(model, run, batches, PG_KL, opt)
    model, run, opt, batches = _run(config)
    opt.zero_grad(set_to_none=True)
    for part in (batches[:2], batches[2:3], batches[3:]):
        loop.step_loss(model, part, PG_KL, run.params, "fp32", start=run.reference_start)  # grads add up, 3 means
    means = {n: p.grad / 3 for n, p in model.named_parameters() if p.grad is not None}
    rel = max(float((means[n] - g).norm() / g.norm()) for n, g in by_step.items() if g.norm() > 0)
    assert rel > 1e-2


def test_a_part_without_weight_adds_nothing_and_a_signal_is_reported_as_the_step_reports_it(config):
    model, run, opt, batches = _run(config, "sgd")
    empty = batches[0]
    empty = ks.Batch(empty.input_ids, empty.labels, torch.zeros_like(empty.loss_mask), empty.fields)
    with_empty = _by_parts(model, run, opt, [empty] + batches[1:], (1, 4))
    model, run, opt, batches = _run(config, "sgd")
    stepped = loop.step(model, run, [empty] + batches[1:], PG_KL, opt)
    assert with_empty.weight == stepped.weight and with_empty.mismatch.keys() == stepped.mismatch.keys()


def test_constant_aggregation_is_refused_at_begin(config):
    model, run, opt, _ = _run(config)
    with pytest.raises(ValueError, match="aggregation by token or by sequence"):
        loop.begin(opt, [ks.PolicyGradient(aggregation="constant")])


def test_signals_whose_weights_differ_are_refused_before_the_forward(config):
    """By token and by sequence weigh the same rows differently: one division at the end could not normalise both."""
    model, run, opt, batches = _run(config)
    signals = [ks.Weighted(ks.PolicyGradient(form="tis", cap=2.0), 1.0),
               ks.Weighted(ks.ReferenceKL(against="start", aggregation="sequence"), 0.04)]
    partial = loop.begin(opt, signals)
    with pytest.raises(ValueError, match="weights differ"):
        loop.accumulate(model, run, partial, batches[:1])
    assert all(p.grad is None for p in model.parameters())


def test_totals_that_differ_across_parts_are_refused_at_finish_before_anything_moves(config):
    """A policy gradient weighed in one part and a KL in another: equal in each call, unequal over the step."""
    model, run, opt, batches = _run(config)
    before, _ = _state(model, opt)
    partial = loop.begin(opt, PG_KL)
    loop.accumulate(model, run, partial, batches[:1])
    partial.totals["kl_ref"] += 1.0  # as a part weighed by the KL alone would leave them
    with pytest.raises(ValueError, match="total weights differ"):
        loop.finish(model, run, partial, opt)
    after, _ = _state(model, opt)
    assert all(torch.equal(before[n], after[n]) for n in before) and run.next_step == 0
    assert all(p.grad is None for p in model.parameters())


def test_an_adapter_bank_is_refused_before_the_forward(config):
    model = km.build(config, seed=0)
    params = ka.Bank(TARGETS, (ka.Slot(rank=4, alpha=8.0, seed=11), ka.Slot(rank=2, alpha=4.0, seed=12)))
    params.apply(model)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    run = loop.start(model, params, "fp32", opt)
    partial = loop.begin(opt, [ks.CrossEntropy()])
    ids = torch.randint(0, VOCAB, (3, 13), generator=torch.Generator().manual_seed(0))
    batch = ks.Batch(ids[:, :-1], ids[:, 1:], torch.ones(3, 12, dtype=torch.bool),
                     {"adapter_id": torch.tensor([0, 1, 0])})
    with pytest.raises(ValueError, match="normalisation groups"):
        loop.accumulate(model, run, partial, [batch])
    assert all(p.grad is None for p in model.parameters())


def test_given_totals_are_refused(config):
    model, run, opt, batches = _run(config)
    partial = loop.begin(opt, PG_KL)
    with pytest.raises(ValueError, match="give no totals"):
        loop.step_loss(model, batches[:1], PG_KL, run.params, "fp32", start=run.reference_start, partial=partial,
                       totals={"pg": [1.0], "kl_ref": [1.0]})


def test_a_step_is_finished_once_and_needs_a_micro_batch(config):
    model, run, opt, batches = _run(config)
    partial = loop.begin(opt, PG_KL)
    with pytest.raises(ValueError, match="at least one micro-batch"):
        loop.finish(model, run, partial, opt)
    loop.accumulate(model, run, partial, batches[:1])
    loop.finish(model, run, partial, opt)
    with pytest.raises(ValueError, match="finished"):
        loop.finish(model, run, partial, opt)
    with pytest.raises(ValueError, match="finished"):
        loop.accumulate(model, run, partial, batches[1:2])


def test_a_pass_that_raises_ends_the_step(config):
    model, run, opt, batches = _run(config)
    partial = loop.begin(opt, PG_KL)
    loop.accumulate(model, run, partial, batches[:1])
    bad = batches[1]
    bad = ks.Batch(bad.input_ids, bad.labels, bad.loss_mask, {"advantages": bad.fields["advantages"]})
    with pytest.raises(KeyError):
        loop.accumulate(model, run, partial, [bad])
    with pytest.raises(ValueError, match="finished"):
        loop.finish(model, run, partial, opt)


def test_a_gate_refusal_at_finish_moves_nothing(config):
    model, run, opt, batches = _run(config)
    before, _ = _state(model, opt)
    tight = ks.MismatchGate(ratio=1e-9, kl=1e-9, std=1e-9, truncated=1e-9, multiple=None)
    with pytest.raises(loop.MismatchRefused):
        _by_parts(model, run, opt, batches, (2, 3), gate=tight)
    after, _ = _state(model, opt)
    assert all(torch.equal(before[n], after[n]) for n in before) and run.next_step == 0 and not opt.state


def test_fp16_trainable_parameters_are_refused(config):
    model, run, opt, batches = _run(config)
    trainable = next(p for p in model.parameters() if p.requires_grad)
    trainable.data = trainable.data.half()
    partial = loop.begin(opt, PG_KL)
    with pytest.raises(ValueError, match="fp16"):
        loop.accumulate(model, run, partial, batches[:1])
