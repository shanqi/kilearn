"""T0: the loop — aggregation equivalence, null signals, refusal on missing inputs, bitwise resume."""

import pytest
import torch

from kilearn import checkpoint as ck
from kilearn import data as kd
from kilearn import loop
from kilearn import params as kp
from kilearn import signals as ks

from kilearn.testing import sequences

pytestmark = pytest.mark.t0


def _grads(model):
    return {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


def _rows(batch, idx):
    return ks.Batch(batch.input_ids[idx], batch.labels[idx], batch.loss_mask[idx])


def _one_batch_of_uneven_lengths():
    # Lengths deliberately unequal, so per-micro-batch normalisation would give a different gradient.
    seqs = [list(range(3, 3 + n)) for n in (4, 16, 6, 12)]
    return next(kd.TokenStream(seqs, seq_len=16, batch_size=4, seed=0))


def test_one_batch_equals_two_micro_batches(model, config):
    """The loss-aggregation bug class: K micro-batches of B/K must give the gradient of one batch of B."""
    batch = _one_batch_of_uneven_lengths()
    signals = [ks.CrossEntropy()]
    loop.step_loss(model, [batch], signals)
    whole = _grads(model)
    model.zero_grad(set_to_none=True)
    loop.step_loss(model, [_rows(batch, slice(0, 2)), _rows(batch, slice(2, 4))], signals)
    split = _grads(model)
    for name in whole:
        torch.testing.assert_close(split[name], whole[name], rtol=1e-5, atol=1e-7)


def test_negative_control_per_micro_batch_mean_does_differ(model):
    """The wrong normalisation (each micro-batch averaged on its own) must be visibly different, or the test above
    proves nothing."""
    batch = _one_batch_of_uneven_lengths()
    loop.step_loss(model, [batch], [ks.CrossEntropy()])
    whole = _grads(model)
    model.zero_grad(set_to_none=True)
    for part in (_rows(batch, slice(0, 2)), _rows(batch, slice(2, 4))):
        tlp = loop.token_logprobs(model, part)
        m = part.loss_mask.float()
        ((-tlp * m).sum() / m.sum() / 2).backward()
    wrong = _grads(model)
    rel = max(float((wrong[n] - whole[n]).norm() / whole[n].norm()) for n in whole if whole[n].norm() > 0)
    assert rel > 1e-3


def test_null_signal_gives_exactly_zero_gradient(model):
    batch = _one_batch_of_uneven_lengths()
    null = ks.Batch(batch.input_ids, batch.labels, torch.zeros_like(batch.loss_mask))
    out = loop.step_loss(model, [null], [ks.CrossEntropy()])
    assert out["weight"]["ce"] == 0.0
    assert all(p.grad is None for p in model.parameters())


class _NeedsTeacher:
    """Written the way the real incident was: the signal itself defaults a missing input to zeros. Kilearn must refuse
    before this code ever runs — the protection can't depend on each signal being written carefully."""

    name = "opd"
    required_fields = ("teacher_logprobs",)

    def weight(self, batch):
        return batch.loss_mask.float()

    def loss(self, tlp, batch):
        return tlp - batch.fields.get("teacher_logprobs", torch.zeros_like(tlp))


def test_a_missing_signal_input_raises_instead_of_defaulting(model):
    """The phantom-teacher incident: a missing input must never become zeros."""
    with pytest.raises(KeyError, match="teacher_logprobs"):
        loop.step_loss(model, [_one_batch_of_uneven_lengths()], [_NeedsTeacher()])


def test_weights_stored_below_the_contract_master_dtype_refuse_to_start(model):
    model.to(torch.bfloat16)
    with pytest.raises(ValueError, match="lose updates"):
        loop.train(model, kp.Full(), iter([]), [ks.CrossEntropy()], "bf16",
                   optimizer=torch.optim.SGD(model.parameters(), lr=0.1), steps=1)


def test_an_unknown_precision_contract_refuses_to_start(model):
    with pytest.raises(ValueError, match="unknown precision contract"):
        loop.train(model, kp.Full(), iter([]), [ks.CrossEntropy()], "fp8",
                   optimizer=torch.optim.SGD(model.parameters(), lr=0.1), steps=1)


def test_subset_with_an_unknown_name_raises(model):
    with pytest.raises(KeyError, match="not in the model"):
        kp.Subset(("model.layers.0.no_such_weight",)).apply(model)


def _stream(start=0):
    return kd.TokenStream(sequences(), seq_len=16, batch_size=4, seed=3, start=start)


def _opt(model):
    return torch.optim.AdamW(model.parameters(), lr=1e-3)


def test_save_restore_continue_is_bitwise(config, tmp_path):
    """Three uninterrupted steps equal one step, save, kill, restore, two more — weights, optimizer and data."""
    from kilearn import model as km

    config.attention_dropout = 0.2
    a = km.build(config, seed=0)
    opt_a, data_a = _opt(a), _stream()
    loop.train(a, kp.Full(), data_a, [ks.CrossEntropy()], "fp32", optimizer=opt_a, steps=3)

    b = km.build(config, seed=0)
    opt_b, data_b = _opt(b), _stream()
    loop.train(b, kp.Full(), data_b, [ks.CrossEntropy()], "fp32", optimizer=opt_b, steps=1)
    ck.save(b, tmp_path / "step1", precision="fp32", step=1,
            train_state={"optimizer": opt_b.state_dict(), "data_position": data_b.position, "step": 1})
    del b, opt_b, data_b

    c, _ = ck.load(tmp_path / "step1")
    state = ck.load_train_state(tmp_path / "step1", restore_rng=True)
    opt_c = _opt(c)
    opt_c.load_state_dict(state["optimizer"])
    data_c = _stream(start=state["data_position"])
    loop.train(c, kp.Full(), data_c, [ks.CrossEntropy()], "fp32", optimizer=opt_c, steps=2, start_step=state["step"])

    sa, sc = km.stored_state(a), km.stored_state(c)
    assert all(torch.equal(sa[k], sc[k]) for k in sa)
    assert data_a.position == data_c.position
    na, nc = next(data_a), next(data_c)
    assert torch.equal(na.input_ids, nc.input_ids)


def test_restore_without_optimizer_state_diverges(config, tmp_path):
    """Negative control for the resume test: restoring weights but not the optimizer must not be bitwise."""
    from kilearn import model as km

    a = km.build(config, seed=0)
    loop.train(a, kp.Full(), _stream(), [ks.CrossEntropy()], "fp32", optimizer=_opt(a), steps=3)
    b = km.build(config, seed=0)
    data_b = _stream()
    loop.train(b, kp.Full(), data_b, [ks.CrossEntropy()], "fp32", optimizer=_opt(b), steps=1)
    loop.train(b, kp.Full(), data_b, [ks.CrossEntropy()], "fp32", optimizer=_opt(b), steps=2)  # fresh optimizer
    sa, sb = km.stored_state(a), km.stored_state(b)
    assert not all(torch.equal(sa[k], sb[k]) for k in sa)


class _NaNLoss:
    """A signal whose loss goes non-finite — a diverging run, or a bad kernel."""

    name = "nan"
    required_fields: tuple = ()
    aggregation = "token"

    def weight(self, batch):
        return batch.loss_mask.float()

    def loss(self, tlp, batch):
        return tlp * float("nan")

    def excluded(self, tlp, batch):
        return torch.zeros_like(batch.loss_mask)


def test_a_non_finite_gradient_stops_the_run(model):
    """Never step the optimizer on a NaN gradient: it silently destroys the weights."""
    data = iter([_one_batch_of_uneven_lengths()])
    with pytest.raises(FloatingPointError, match="non-finite"):
        loop.train(model, kp.Full(), data, [_NaNLoss()], "fp32",
                   optimizer=torch.optim.SGD(model.parameters(), lr=0.1), steps=1)


def test_an_empty_step_is_refused_by_name(model):
    with pytest.raises(ValueError, match="at least one micro-batch"):
        loop.step_loss(model, [], [ks.CrossEntropy()])
    none = torch.zeros(0, 5, dtype=torch.long)
    with pytest.raises(ValueError, match="at least one row"):
        loop.step_loss(model, [ks.Batch(none, none, none.bool())], [ks.CrossEntropy()])


class _WrongShape:
    name, required_fields, aggregation = "wrong", (), "token"

    def weight(self, batch):
        return batch.loss_mask.float()[:, :1]

    def loss(self, token_logprobs, batch):
        return -token_logprobs

    def excluded(self, token_logprobs, batch):
        return torch.zeros_like(batch.loss_mask)


def test_weights_of_the_wrong_shape_are_refused_before_the_forward(model):
    with pytest.raises(ValueError, match=r"must be \[B, T\]"):
        loop.step_loss(model, [_one_batch_of_uneven_lengths()], [_WrongShape()])


class _NoAggregation:
    name, required_fields = "noagg", ()

    def weight(self, batch):
        return batch.loss_mask.float()

    def loss(self, token_logprobs, batch):
        return -token_logprobs


def test_a_signal_without_a_declared_aggregation_is_refused(model):
    """A misspelt attribute must not fall back to the token mean."""
    with pytest.raises(ValueError, match="aggregation"):
        loop.step_loss(model, [_one_batch_of_uneven_lengths()], [_NoAggregation()])


# --- arguments an API would send -----------------------------------------------------------------------------------


def _fixed_batch():
    return next(kd.TokenStream(sequences(64), seq_len=16, batch_size=4, seed=0))


@pytest.mark.parametrize("bound", [0, 0.0, -1.0, float("nan"), float("inf"), True])
def test_a_clipping_bound_that_is_not_a_finite_positive_number_is_refused_before_the_forward(model, bound):
    """Before the fix, clipping ran after the finite-norm check with the bound unchecked: 0 trained nothing (loss 5.5386
    at every step), -1 ascended (5.5386 -> 7.4734 in 5 steps) and NaN wrote NaN weights."""
    opt = torch.optim.SGD(model.parameters(), lr=0.5)
    run = loop.start(model, kp.Full(), "fp32", opt)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    calls = []
    with model.register_forward_pre_hook(lambda *_: calls.append(True)):
        with pytest.raises(ValueError, match="max_grad_norm must be None"):
            loop.step(model, run, [_fixed_batch()], [ks.CrossEntropy()], opt, max_grad_norm=bound)
        with pytest.raises(ValueError, match="max_grad_norm must be None"):
            loop.train(model, kp.Full(), iter([_fixed_batch()]), [ks.CrossEntropy()], "fp32", optimizer=opt, steps=1,
                       max_grad_norm=bound)
    assert not calls and run.next_step == 0
    assert all(torch.equal(p, before[n]) for n, p in model.named_parameters())


def test_negative_control_a_finite_positive_bound_clips_and_the_loss_falls(config):
    """The same five steps with a valid bound learn, and a tight bound moves the weights less than no bound."""
    from kilearn import model as km

    def run(bound):
        model = km.build(config, seed=0)
        before = {n: p.detach().clone() for n, p in model.named_parameters()}
        opt = torch.optim.SGD(model.parameters(), lr=0.5)
        r = loop.start(model, kp.Full(), "fp32", opt)
        batch = _fixed_batch()
        losses = [loop.step(model, r, [batch], [ks.CrossEntropy()], opt, max_grad_norm=bound).loss["ce"] for _ in range(5)]
        moved = sum(float((p.detach() - before[n]).norm() ** 2) for n, p in model.named_parameters()) ** 0.5
        return losses, moved

    losses, moved = run(1.0)
    assert all(b < a for a, b in zip(losses, losses[1:]))
    tight, unclipped = run(1e-3)[1], run(None)[1]
    assert 0 < tight < moved < unclipped


class _FirstHalf(ks.CrossEntropy):
    def weight(self, batch):
        w = batch.loss_mask.float().clone()
        w[:, w.shape[1] // 2:] = 0
        return w


class _SecondHalf(ks.CrossEntropy):
    def weight(self, batch):
        w = batch.loss_mask.float().clone()
        w[:, : w.shape[1] // 2] = 0
        return w


def _halves_batch():
    ids = torch.randint(0, 256, (2, 12), generator=torch.Generator().manual_seed(1))
    return ks.Batch(ids, ids.roll(-1, 1), torch.ones_like(ids, dtype=torch.bool))


def test_two_signals_under_one_name_are_refused_before_the_forward(model):
    """Both inherit "ce"; before the fix, the second's weight and normaliser silently replaced the first's (0.309 away
    from the two-signal gradient)."""
    calls = []
    with model.register_forward_pre_hook(lambda *_: calls.append(True)):
        with pytest.raises(ValueError, match="signal names must be unique"):
            loop.step_loss(model, [_halves_batch()], [_FirstHalf(), _SecondHalf()])
    assert not calls and all(p.grad is None for p in model.parameters())


def test_negative_control_two_named_signals_are_each_normalised_by_their_own_weight(config):
    from kilearn import model as km

    first = type("First", (_FirstHalf,), {"name": "first"})()
    second = type("Second", (_SecondHalf,), {"name": "second"})()
    model, reference = km.build(config, seed=0), km.build(config, seed=0)
    batch = _halves_batch()
    out = loop.step_loss(model, [batch], [first, second])
    assert out["weight"] == {"first": 12.0, "second": 12.0}
    tlp = loop.token_logprobs(reference, batch)
    sum((s.loss(tlp, batch) * s.weight(batch)).sum() / s.weight(batch).sum() for s in (first, second)).backward()
    for (n, p), (_, q) in zip(model.named_parameters(), reference.named_parameters()):
        torch.testing.assert_close(p.grad, q.grad, rtol=1e-5, atol=1e-7)


class _SequenceLoss(ks.CrossEntropy):
    """A per-sequence objective returned as [B, 1] — the natural shape for a preference signal."""

    name = "seq"

    def loss(self, token_logprobs, batch):
        m = batch.loss_mask.float()
        return (-(token_logprobs * m).sum(1) / m.sum(1))[:, None]


def test_a_signal_loss_that_is_not_per_token_is_refused(model):
    """Before the fix, a [B, 1] loss broadcast over every weighted token and was counted once per token. The loss shape
    is known only after the forward; the refusal comes before any optimizer step."""
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    run = loop.start(model, kp.Full(), "fp32", opt)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    with pytest.raises(ValueError, match="loss must be per token"):
        loop.step(model, run, [_fixed_batch()], [_SequenceLoss()], opt)
    assert run.next_step == 0 and all(torch.equal(p, before[n]) for n, p in model.named_parameters())


@pytest.mark.parametrize("dtype", [torch.float32, torch.int64])
def test_a_loss_mask_that_is_not_bool_is_refused_before_the_forward(model, dtype):
    """Before the fix, a float mask of 0.5 and an integer mask of 2 trained at fractional and doubled weight (18 and 36
    for 24)."""
    batch = _halves_batch()
    mask = torch.full(batch.input_ids.shape, 0.5) if dtype == torch.float32 else torch.full(batch.input_ids.shape, 2)
    calls = []
    with model.register_forward_pre_hook(lambda *_: calls.append(True)):
        with pytest.raises(TypeError, match="loss_mask must be a bool tensor"):
            loop.step_loss(model, [ks.Batch(batch.input_ids, batch.labels, mask.to(dtype))], [ks.CrossEntropy()])
    assert not calls
    out = loop.step_loss(model, [batch], [ks.CrossEntropy()])  # the bool mask: every token once
    assert out["weight"]["ce"] == 24.0


class _SilentMask(ks.CrossEntropy):
    """Declares everything a signal must but what it leaves out of its loss."""

    name = "silent"
    excluded = None


def test_a_signal_that_does_not_say_what_it_excludes_is_refused(model):
    """Masking is counted, so a signal declares excluded(); without it a masked step would report weight it never
    trained, as the ratio band once did."""
    with pytest.raises(TypeError, match="must declare excluded"):
        loop.step_loss(model, [_halves_batch()], [_SilentMask()])


def test_a_run_turns_off_cudnn_attention_for_the_process(model):
    """start() leaves SDPA's cuDNN backend off, whatever the process had (loop._no_cudnn_attention), and a step still
    runs: the other backends take the attention calls."""
    before = torch.backends.cuda.cudnn_sdp_enabled()
    try:
        torch.backends.cuda.enable_cudnn_sdp(True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        run = loop.start(model, kp.Full(), "fp32", optimizer)
        assert not torch.backends.cuda.cudnn_sdp_enabled()
        metrics = loop.step(model, run, [_one_batch_of_uneven_lengths()], [ks.CrossEntropy()], optimizer)
        assert metrics.step == 0 and metrics.grad_norm > 0
    finally:
        torch.backends.cuda.enable_cudnn_sdp(before)
