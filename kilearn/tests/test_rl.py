"""T0: OPD and RL as one signal on the one loop (spec F3)."""

import math

import pytest
import torch

from kilearn import advantages as ka
from kilearn import loop
from kilearn import model as km
from kilearn import params as kp
from kilearn import rollout as kr
from kilearn import signals as ks

from kilearn.testing import VOCAB

pytestmark = pytest.mark.t0


def _prompts(n=8, length=4, seed=0):
    return torch.randint(0, VOCAB, (n, length), generator=torch.Generator().manual_seed(seed))


def _opd_batch(student, teacher, seed=0):
    batch = kr.sample(student, _prompts(), max_new_tokens=6, seed=seed)
    teacher_lp = kr.logprobs_of(teacher, batch)
    adv = ka.opd(kr.student_logprobs(batch), teacher_lp, batch.loss_mask)
    return kr.with_fields(batch, advantages=adv)


def _all_grads_zero(model):
    return all(p.grad is None or torch.count_nonzero(p.grad) == 0 for p in model.parameters())


def test_opd_with_teacher_equal_to_student_gives_exactly_zero_update(model):
    """The OPD null form: distilling a model into itself must not move it at all."""
    batch = _opd_batch(model, model)
    assert torch.count_nonzero(batch.fields["advantages"]) == 0
    loop.step_loss(model, [batch], [ks.PolicyGradient()])
    assert _all_grads_zero(model)


def test_negative_control_a_different_teacher_does_move_the_student(model, config):
    loop.step_loss(model, [_opd_batch(model, km.build(config, seed=1))], [ks.PolicyGradient()])
    assert not _all_grads_zero(model)


def test_grpo_with_equal_rewards_gives_exactly_zero_update(model):
    batch = kr.sample(model, _prompts(), max_new_tokens=6, seed=0)
    adv = ka.grpo(torch.ones(8), torch.arange(8) // 4, batch.loss_mask)
    loop.step_loss(model, [kr.with_fields(batch, advantages=adv)], [ks.PolicyGradient()])
    assert _all_grads_zero(model)


def test_the_on_cpu_sampler_matches_the_trainer_exactly(model):
    """Ratio = 1 on CPU: sampler and trainer share a code path. On an engine it won't, which is what the mask is for."""
    batch = kr.sample(model, _prompts(), max_new_tokens=6, seed=0)
    tlp = loop.token_logprobs(model, batch)
    assert torch.equal(tlp[batch.loss_mask], batch.fields["sampler_logprobs"][batch.loss_mask])


@pytest.mark.parametrize("aggregation", ["token", "constant"])
def test_policy_gradient_one_batch_equals_two_micro_batches(model, config, aggregation):
    batch = _opd_batch(model, km.build(config, seed=1))
    signal = [ks.PolicyGradient(aggregation=aggregation)]
    loop.step_loss(model, [batch], signal)
    whole = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    halves = [ks.Batch(batch.input_ids[s], batch.labels[s], batch.loss_mask[s], {k: v[s] for k, v in batch.fields.items()})
              for s in (slice(0, 4), slice(4, 8))]
    loop.step_loss(model, halves, signal)
    for n, p in model.named_parameters():
        if p.grad is not None:
            torch.testing.assert_close(p.grad, whole[n], rtol=1e-5, atol=1e-8)


def test_the_ratio_mask_drops_tokens_whose_sampler_disagrees(model):
    """A sampler whose logprobs are far from the trainer's (the N10 mismatch) must not drive the update."""
    batch = kr.sample(model, _prompts(), max_new_tokens=6, seed=0)
    skewed = kr.with_fields(batch, sampler_logprobs=batch.fields["sampler_logprobs"] - 5.0,  # ratio e^5, out of band
                            advantages=torch.ones_like(batch.fields["sampler_logprobs"]) * batch.loss_mask)
    loop.step_loss(model, [skewed], [ks.PolicyGradient()])
    assert _all_grads_zero(model)


def test_a_rejected_token_whose_ratio_overflows_contributes_exactly_zero(model):
    """Trainer −0.1 against sampler −100.1 is ratio e^100, beyond float32. The mask must be decided
    before exp() runs on the gradient path; exp first gave inf × 0 = NaN, and the run quarantined the very token it
    meant to skip."""
    batch = kr.sample(model, _prompts(), max_new_tokens=6, seed=0)
    slp = batch.fields["sampler_logprobs"]
    overflow = kr.with_fields(batch, sampler_logprobs=slp - 100.0, advantages=torch.ones_like(slp) * batch.loss_mask)
    tlp = loop.token_logprobs(model, overflow)
    assert torch.isinf(torch.exp(tlp - overflow.fields["sampler_logprobs"])).all()  # the premise: every ratio overflows
    loss = ks.PolicyGradient().loss(tlp, overflow)
    assert torch.isfinite(loss).all() and torch.count_nonzero(loss) == 0
    out = loop.step_loss(model, [overflow], [ks.PolicyGradient()])
    assert math.isfinite(out["loss"]["pg"]) and _all_grads_zero(model)


def test_excluding_a_token_by_overflow_equals_excluding_it_by_a_moderate_mismatch(model):
    """How the other tokens were excluded must not change the kept tokens' gradient, bit for bit."""
    batch = kr.sample(model, _prompts(), max_new_tokens=6, seed=0)
    slp = batch.fields["sampler_logprobs"]
    skew = torch.zeros_like(slp)
    skew[::2] = 1.0  # every other row's sampler disagrees; the rest stay in band and train
    grads = []
    for amount in (5.0, 100.0):  # e^5 is out of band; e^100 overflows float32
        model.zero_grad(set_to_none=True)
        mixed = kr.with_fields(batch, sampler_logprobs=slp - amount * skew,
                               advantages=torch.ones_like(slp) * batch.loss_mask)
        loop.step_loss(model, [mixed], [ks.PolicyGradient()])
        grads.append({n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None})
    assert grads[0] and any(torch.count_nonzero(g) for g in grads[0].values())
    assert all(torch.equal(grads[0][n], grads[1][n]) for n in grads[0])


def test_a_non_finite_sampler_logprob_is_refused_before_the_forward(model):
    """Masking excludes finite mismatches only. A NaN input is bad data, and it is refused before any forward pass:
    inside the step a zero weight would not contain it (NaN comes back through the derivative of exp), so even a
    prompt position, which carries no loss, is refused."""
    batch = kr.sample(model, _prompts(), max_new_tokens=6, seed=0)
    for position in (-1, 0):
        slp = batch.fields["sampler_logprobs"].clone()
        slp[0, position] = float("nan")
        poisoned = kr.with_fields(batch, sampler_logprobs=slp, advantages=torch.ones_like(slp) * batch.loss_mask)
        with pytest.raises(ValueError, match="finite everywhere"):
            loop.step_loss(model, [poisoned], [ks.PolicyGradient()])
    assert _all_grads_zero(model)


@pytest.mark.parametrize("temperature", [0.5, 2.0])
def test_the_sampler_records_the_logprobs_of_the_distribution_it_sampled_from(model, temperature):
    """At temperature T the sampler draws from softmax(logits / T). Its record must be of that distribution,
    not of the policy at temperature 1, or every importance ratio is against the wrong denominator."""
    batch = kr.sample(model, _prompts(), max_new_tokens=6, seed=0, temperature=temperature)
    model.eval()
    with torch.no_grad():
        logits = model(input_ids=batch.input_ids).logits.float()
    tempered = torch.log_softmax(logits / temperature, -1).gather(-1, batch.labels[..., None]).squeeze(-1)
    unit = torch.log_softmax(logits, -1).gather(-1, batch.labels[..., None]).squeeze(-1)
    recorded = batch.fields["sampler_logprobs"]
    assert torch.equal(recorded[batch.loss_mask], tempered[batch.loss_mask])
    assert not torch.equal(recorded[batch.loss_mask], unit[batch.loss_mask])  # the control: temperature 1 differs
    assert torch.equal(loop.token_logprobs(model, batch), unit)  # the trainer still scores the policy itself


@pytest.mark.parametrize("temperature", [0.0, -1.0, float("inf"), float("nan"), True])
def test_a_temperature_that_is_not_a_finite_positive_number_is_refused(model, temperature):
    batch = kr.sample(model, _prompts(), max_new_tokens=2, seed=0)
    with pytest.raises(ValueError, match="temperature"):
        kr.sample(model, _prompts(), max_new_tokens=2, seed=0, temperature=temperature)
    with pytest.raises(ValueError, match="temperature"):
        kr.logprobs_of(model, batch, temperature=temperature)


class _BiasedTeacher(torch.nn.Module):
    """The student's own starting weights plus a fixed preference for part of the vocabulary: a gap that is real and
    learnable, so the test measures OPD's mechanics.

    Two tempting alternatives both fail, and not because of a bug. A *different random network* as teacher asks a tiny
    student to copy an arbitrary function over the whole vocabulary — too little data in 25 steps. A *sharpened* teacher
    puts its mass on tokens the near-uniform student almost never samples, and sampled-token OPD only learns about
    tokens the student samples: measured, reverse KL 5.16 → 5.17, no progress. That is the documented limit of
    sampled-token OPD, and why a top-k soft target is an option on the signal.
    """

    def __init__(self, student, strength=2.0):
        super().__init__()
        import copy, types
        self._types = types
        self.base = copy.deepcopy(student)
        bias = torch.zeros(VOCAB)
        bias[: VOCAB // 4] = strength
        self.register_buffer("bias", bias)
        self.config = self.base.config

    def forward(self, input_ids):
        return self._types.SimpleNamespace(logits=self.base(input_ids=input_ids).logits + self.bias)


@torch.no_grad()
def _exact_reverse_kl(student, teacher):
    """KL(student || teacher) summed over the full vocabulary, averaged over fixed probe positions. Exact, not sampled."""
    from kilearn import fingerprint as fp
    ids = fp.probes(VOCAB, n=16, length=12)
    ls = torch.log_softmax(student(input_ids=ids).logits.float(), -1)
    lt = torch.log_softmax(teacher(input_ids=ids).logits.float(), -1)
    return float((ls.exp() * (ls - lt)).sum(-1).mean())


def test_opd_pulls_the_student_toward_the_teacher(config):
    student = km.build(config, seed=0)
    teacher = _BiasedTeacher(student).eval()
    before = _exact_reverse_kl(student, teacher)
    assert before > 0.3  # the gap is real
    opt = torch.optim.Adam(student.parameters(), lr=3e-3)
    batches = (_opd_batch(student, teacher, seed=s) for s in range(10_000))
    loop.train(student, kp.Full(), batches, [ks.PolicyGradient()], "fp32", optimizer=opt, steps=25)
    after = _exact_reverse_kl(student, teacher)
    assert after < before * 0.7, (before, after)


def test_negative_control_opd_with_zeroed_advantages_does_not_close_the_gap(config):
    student = km.build(config, seed=0)
    teacher = _BiasedTeacher(student).eval()
    before = _exact_reverse_kl(student, teacher)
    opt = torch.optim.Adam(student.parameters(), lr=3e-3)
    zeroed = (kr.with_fields(b, advantages=torch.zeros_like(b.fields["advantages"]))
              for b in (_opd_batch(student, teacher, seed=s) for s in range(10_000)))
    loop.train(student, kp.Full(), zeroed, [ks.PolicyGradient()], "fp32", optimizer=opt, steps=25)
    assert _exact_reverse_kl(student, teacher) > before * 0.95


# A toy task with a verifiable reward: generate tokens from the lower half of the vocabulary.
def _reward(batch):
    response = batch.labels.masked_fill(~batch.loss_mask, -1)
    hits = ((response >= 0) & (response < VOCAB // 2)).sum(1).float()
    return hits / batch.loss_mask.sum(1)


def _rl_batches(model, shuffle, n_prompts=8, per_prompt=4):
    g = torch.Generator().manual_seed(123)
    for step in range(10_000):
        prompts = _prompts(n_prompts, seed=step).repeat_interleave(per_prompt, 0)
        batch = kr.sample(model, prompts, max_new_tokens=4, seed=step)
        rewards = _reward(batch)
        if shuffle:  # the negative control: rewards no longer belong to the samples they score
            rewards = rewards[torch.randperm(len(rewards), generator=g)]
        groups = torch.arange(n_prompts).repeat_interleave(per_prompt)
        yield kr.with_fields(batch, advantages=ka.grpo(rewards, groups, batch.loss_mask))


def _mean_reward(model):
    return float(_reward(kr.sample(model, _prompts(32, seed=999), max_new_tokens=4, seed=999)).mean())


def _train_rl(config, shuffle):
    model = km.build(config, seed=0)
    before = _mean_reward(model)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    loop.train(model, kp.Full(), _rl_batches(model, shuffle), [ks.PolicyGradient(aggregation="constant")], "fp32",
               optimizer=opt, steps=25)
    return before, _mean_reward(model)


def test_rl_learns_a_verifiable_task(config):
    before, after = _train_rl(config, shuffle=False)
    assert after > before + 0.2, (before, after)


def test_negative_control_shuffled_rewards_teach_nothing(config):
    before, after = _train_rl(config, shuffle=True)
    true_before, true_after = _train_rl(config, shuffle=False)
    assert (after - before) < 0.5 * (true_after - true_before), (before, after, true_before, true_after)


def test_a_non_finite_log_ratio_from_the_model_is_nan_not_zero(model):
    """Fields are finite, so a non-finite log-ratio comes from the model. exp(−inf) is 0, which once passed silently;
    the signal turns every non-finite log-ratio into NaN, so it fails loudly through the quarantine like +inf does."""
    batch = kr.sample(model, _prompts(), max_new_tokens=6, seed=0)
    batch = kr.with_fields(batch, advantages=torch.ones_like(batch.fields["sampler_logprobs"]) * batch.loss_mask)
    tlp = loop.token_logprobs(model, batch).detach().clone()
    tlp[0, -1] = float("-inf")
    loss = ks.PolicyGradient().loss(tlp, batch)
    assert torch.isnan(loss[0, -1]) and torch.isfinite(loss[1:]).all()


def test_negative_control_a_finite_out_of_band_token_contributes_exactly_zero(model):
    batch = kr.sample(model, _prompts(), max_new_tokens=6, seed=0)
    batch = kr.with_fields(batch, advantages=torch.ones_like(batch.fields["sampler_logprobs"]) * batch.loss_mask)
    tlp = loop.token_logprobs(model, batch).detach().clone()
    tlp[0, -1] -= 50.0  # far below the band, and finite
    loss = ks.PolicyGradient().loss(tlp, batch)
    assert loss[0, -1] == 0 and torch.isfinite(loss).all()


@pytest.mark.parametrize("low,high", [(2.0, 0.5), (0.0, 2.0), (0.5, float("inf")), (float("nan"), 2.0), (True, 2.0)])
def test_an_inverted_or_degenerate_ratio_band_is_refused(low, high):
    """PolicyGradient(low=2, high=0.5) once constructed, kept no token, and trained nothing."""
    with pytest.raises(ValueError, match="ratio band"):
        ks.PolicyGradient(low=low, high=high)


def test_the_sampler_records_its_temperature_and_opd_reads_the_student_only_at_one(model):
    at_one = kr.sample(model, _prompts(), max_new_tokens=4, seed=0)
    assert torch.equal(kr.student_logprobs(at_one), at_one.fields["sampler_logprobs"])
    tempered = kr.sample(model, _prompts(), max_new_tokens=4, seed=0, temperature=0.7)
    with pytest.raises(ValueError, match="temperature 1"):
        kr.student_logprobs(tempered)
    with pytest.raises(KeyError, match="sampler_temperature"):
        kr.student_logprobs(ks.Batch(at_one.input_ids, at_one.labels, at_one.loss_mask))


def test_negative_control_a_tempered_record_read_as_the_student_breaks_the_null_form(model):
    """What the guard prevents: teacher = student, yet the advantage is not zero — off by exactly the tempering."""
    tempered = kr.sample(model, _prompts(), max_new_tokens=4, seed=0, temperature=0.7)
    teacher_lp = kr.logprobs_of(model, tempered)
    wrong = ka.opd(tempered.fields["sampler_logprobs"], teacher_lp, tempered.loss_mask)
    right = ka.opd(kr.logprobs_of(model, tempered), teacher_lp, tempered.loss_mask)
    assert torch.count_nonzero(wrong) > 0 and torch.count_nonzero(right) == 0


def test_grpo_refuses_rewards_that_do_not_match_the_rows():
    """A [1] reward against four rows once broadcast silently."""
    with pytest.raises(ValueError, match="same B rows"):
        ka.grpo(torch.tensor([3.0]), torch.tensor([0]), torch.ones(4, 2))


def test_positions_after_the_first_eos_carry_no_loss(model):
    prompts = _prompts(n=4, length=3)
    plain = kr.sample(model, prompts, max_new_tokens=8, seed=0)
    generated = plain.labels[:, prompts.shape[1] - 1:]
    eos = int(generated[0, 2])  # whatever row 0 drew third plays EOS; the unmasked sample is the control
    with_eos = kr.sample(model, prompts, max_new_tokens=8, seed=0, eos_token_id=eos)
    assert torch.equal(with_eos.input_ids, plain.input_ids)  # the same draw: the mask changes, the tokens do not
    masked = with_eos.loss_mask[:, prompts.shape[1] - 1:]
    for row in range(4):
        hits = (generated[row] == eos).nonzero().flatten()
        if len(hits):
            first = int(hits[0])
            assert masked[row, : first + 1].all() and not masked[row, first + 1:].any()
        else:
            assert masked[row].all()
    assert plain.loss_mask[:, prompts.shape[1] - 1:].all()  # without eos_token_id every generated position counts


def test_the_reference_sampler_refuses_an_adapter_bank(model):
    from kilearn import adapters as kad

    kad.Bank(("q_proj",), (kad.Slot(rank=2, alpha=4.0, seed=1),)).apply(model)
    with pytest.raises(ValueError, match="adapter bank"):
        kr.sample(model, _prompts(), max_new_tokens=1, seed=0)


# --- the GRPO null form, the sampler record's convention, the masked weight -----------------------------------------


@pytest.mark.parametrize("reward", [0.4900934100151062, 0.1, 1 / 3, 0.7])
@pytest.mark.parametrize("n", [2, 3, 5, 7, 12])
def test_grpo_gives_exactly_zero_to_a_group_of_equal_fractional_rewards(reward, n):
    """Before the fix, r - mean(r) in float32 left 2495 of 18045 equal groups with an advantage of order 3e-8."""
    adv = ka.grpo(torch.full((n,), reward), torch.zeros(n, dtype=torch.long), torch.ones(n, 3, dtype=torch.bool))
    assert torch.count_nonzero(adv) == 0


def test_grpo_equal_fractional_rewards_leave_adamw_without_an_update(model):
    """The consequence the null form exists for: AdamW normalises a 3e-8 gradient into a full-size update (3.6e-4 at
    lr 1e-3). With all rewards of each group equal, one step moves nothing."""
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    run = loop.start(model, kp.Full(), "fp32", opt)
    prompts = _prompts(2).repeat_interleave(3, 0)
    batch = kr.sample(model, prompts, max_new_tokens=4, seed=0)
    adv = ka.grpo(torch.full((6,), 0.4900934100151062), torch.arange(2).repeat_interleave(3), batch.loss_mask)
    loop.step(model, run, [kr.with_fields(batch, advantages=adv)], [ks.PolicyGradient()], opt)
    assert all(torch.equal(p, before[n]) for n, p in model.named_parameters())


def test_negative_control_unequal_rewards_keep_their_baselined_advantage():
    adv = ka.grpo(torch.tensor([0.25, 0.5, 0.75, 1.0]), torch.tensor([0, 0, 1, 1]), torch.ones(4, 2, dtype=torch.bool))
    assert adv[:, 0].tolist() == [-0.125, 0.125, -0.125, 0.125]


@pytest.mark.parametrize("convention", ["nll", "probabilities"])
def test_a_sampler_record_in_another_convention_is_refused_before_the_forward(model, convention):
    """A negative log-likelihood or a probability is finite, passes check_finite, and puts every token outside the band:
    before the fix, the step reported weight 24 and trained nothing."""
    batch = kr.sample(model, _prompts(4, 3, seed=2), max_new_tokens=6, seed=0)
    record = batch.fields["sampler_logprobs"]
    wrong = -record if convention == "nll" else record.exp()
    adv = torch.tensor([[1.0], [-1.0], [0.5], [-0.5]]) * batch.loss_mask.float()
    calls = []
    with model.register_forward_pre_hook(lambda *_: calls.append(True)):
        with pytest.raises(ValueError, match="must be log-probabilities"):
            loop.step_loss(model, [kr.with_fields(batch, sampler_logprobs=wrong, advantages=adv)], [ks.PolicyGradient()])
    assert not calls


def test_the_step_reports_the_weight_the_ratio_band_excluded(model):
    """The mask is counted. Half the rows' records are 5 nats off (ratio e^5, out of band): exactly their
    weighted tokens are reported as masked; a faithful record masks nothing, and cross-entropy never masks."""
    batch = kr.sample(model, _prompts(4, 3, seed=2), max_new_tokens=6, seed=0)
    adv = torch.tensor([[1.0], [-1.0], [0.5], [-0.5]]) * batch.loss_mask.float()
    faithful = loop.step_loss(model, [kr.with_fields(batch, advantages=adv)], [ks.PolicyGradient(), ks.CrossEntropy()])
    assert faithful["masked"] == {"pg": 0.0, "ce": 0.0} and faithful["weight"]["pg"] == 24.0
    model.zero_grad(set_to_none=True)
    skew = torch.zeros_like(batch.fields["sampler_logprobs"])
    skew[:2] = -5.0
    skewed = kr.with_fields(batch, sampler_logprobs=batch.fields["sampler_logprobs"] + skew, advantages=adv)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    metrics = loop.step(model, loop.start(model, kp.Full(), "fp32", opt), [skewed], [ks.PolicyGradient()], opt)
    assert metrics.masked == {"pg": float(batch.loss_mask[:2].sum())} == {"pg": 12.0} and metrics.weight == {"pg": 24.0}


def test_every_evaluation_mode_scorer_puts_back_each_modules_own_mode(model):
    """Sampling, scoring, a teacher's targets and a fingerprint run the model in evaluation mode and then put every
    module's own mode back: a part the caller keeps in evaluation mode while the rest trains stays there. The rollout
    used to restore with model.train(was_training), which sets every module to the top's mode."""
    from kilearn import fingerprint as fp
    from kilearn import model as km
    from kilearn import teacher as kt

    model.train()
    model.model.layers[0].eval()  # a caller keeps one part in evaluation mode
    modes = lambda: {name: m.training for name, m in model.named_modules()}
    before = modes()
    ids = torch.randint(0, VOCAB, (1, 6), generator=torch.Generator().manual_seed(0))
    batch = ks.Batch(ids[:, :-1], ids[:, 1:], torch.ones(1, 5, dtype=torch.bool))
    kr.logprobs_of(model, batch)
    assert modes() == before
    kr.sample(model, ids[:, :3], max_new_tokens=2, seed=0)
    assert modes() == before
    kt.targets(model, batch, k=2, temperature=1.0)
    fp.compute(model, ids)
    assert modes() == before and model.training and not model.model.layers[0].training
    with pytest.raises(RuntimeError, match="inside"), km.in_mode(model, training=False):
        assert not any(modes().values())
        raise RuntimeError("inside")
    assert modes() == before  # put back when the body raises too


@pytest.mark.parametrize("aggregation", ["token", "sequence", "constant"])
def test_masked_over_weight_is_the_share_the_band_took_out_under_every_aggregation(model, aggregation):
    """masked / weight is the share of the signal's weight the ratio band took out: 1.0 when it took every response
    token, 0.5 when it took one of two rows of equal length, 0.0 when it took none. Under "constant", `weight` stays
    the step's denominator, every position of the rows (16 here, the prompts included), and `masked` is reported in
    that unit; it was in tokens, and the share read 0.625 when the band took every token."""
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(0, 64, (2, 9), generator=g)
    mask = torch.zeros(2, 8, dtype=torch.bool)
    mask[:, 3:] = True  # a 3-token prompt and 5 response tokens a row
    with torch.no_grad():
        own = loop.token_logprobs(model, ks.Batch(ids[:, :-1], ids[:, 1:], mask))
    opt = torch.optim.SGD(model.parameters(), lr=0.0)
    run = loop.start(model, kp.Full(), "fp32", opt)
    shares = []
    for off in ([0, 1], [0], []):  # rows whose record is 5 nats off: out of the band
        record = own.clone()
        record[off] -= 5.0
        batch = ks.Batch(ids[:, :-1], ids[:, 1:], mask, {"advantages": torch.ones(2, 8),
                                                         "sampler_logprobs": record.clamp(max=0.0)})
        m = loop.step(model, run, [batch], [ks.PolicyGradient(aggregation=aggregation)], opt)
        shares.append(m.masked["pg"] / m.weight["pg"])
    assert shares == pytest.approx([1.0, 0.5, 0.0], abs=1e-12)
    if aggregation == "constant":
        assert m.weight["pg"] == 16.0  # the denominator is unchanged: positions, not tokens


def test_a_signal_field_of_another_shape_is_refused_before_the_forward(model):
    """Before the fix, PolicyGradient with advantages of shape [1, T] gave every row row 0's values; a field is per
    token, [B, T] like the labels, and the [B, T] field of the same values trains."""
    batch = kr.sample(model, _prompts(4, 3, seed=2), max_new_tokens=5, seed=0)
    per_row = torch.tensor([[1.0], [-1.0], [0.5], [-0.5]]) * batch.loss_mask.float()
    calls = []
    with model.register_forward_pre_hook(lambda *_: calls.append(True)):
        for wrong in (per_row[:1], per_row[:, 0]):  # one row for four, and one value per row
            with pytest.raises(ValueError, match="field 'advantages' must be a \\[B, T\\] tensor"):
                loop.step_loss(model, [kr.with_fields(batch, advantages=wrong)], [ks.PolicyGradient()])
    assert not calls
    out = loop.step_loss(model, [kr.with_fields(batch, advantages=per_row)], [ks.PolicyGradient()])
    assert out["weight"]["pg"] == 20.0 and not _all_grads_zero(model)
