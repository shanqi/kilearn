"""T0: the adapter bank — K adapters in one loop (the adapters spec, "The adapter bank").

The test that decides the design: an adapter trained in a bank is bit-for-bit the adapter trained alone.
"""

import dataclasses

import pytest
import torch

from kilearn import adapters as ka
from kilearn import checkpoint as ck
from kilearn import data as kd
from kilearn import loop
from kilearn import model as km
from kilearn import rollout
from kilearn import scoring
from kilearn import signals as ks

from kilearn.testing import sequences

pytestmark = pytest.mark.t0

TARGETS = ("q_proj", "v_proj", "in_proj_qkv", "out_proj", "down_proj")
A = ka.Slot(rank=4, alpha=8.0, seed=11)  # the adapter under test
OTHERS = [ka.Slot(rank=r, alpha=2.0 * r, seed=20 + i) for i, r in enumerate((2, 8, 4, 2, 8, 4, 2))]


def _rows(k: int, rows: int, seed: int):
    """Slot k's data: its own sequences and its own batch size."""
    return kd.TokenStream(sequences(32, seed=seed), seq_len=16, batch_size=rows, seed=seed)


def _stream(streams: list, ids: list[int], base_rows: int = 0, seed: int = 0, only: int | None = None):
    """Merge one batch per slot into one batch, each row tagged with its slot (0 = bare base). Slots are interleaved
    at random, but each slot's rows keep their order: exactness is for the same rows in the same order, since a
    gradient is a sum over rows. With `only`, every other slot's rows stay in the batch (same shape, same kernels) but
    are routed to the bare base and carry no loss: slot `only` trains alone."""
    base = _rows(0, base_rows, seed=99) if base_rows else None
    step = 0
    while True:
        parts = [next(s) for s in streams] + ([next(base)] if base else [])
        tags = [torch.full((p.input_ids.shape[0],), i) for p, i in zip(parts, ids + [0] * bool(base))]
        cat = lambda f: torch.cat([f(p) for p in parts])
        tag = torch.cat(tags)
        perm = torch.randperm(tag.numel(), generator=torch.Generator().manual_seed(seed + step))
        for i in tag.unique():
            at = tag[perm] == i
            perm[at] = perm[at].sort().values
        step += 1
        tag, mask = tag[perm], cat(lambda p: p.loss_mask)[perm]
        if only is not None:
            mask = mask & (tag == only)[:, None]
            tag = torch.where(tag == only, 1, 0)
        yield ks.Batch(cat(lambda p: p.input_ids)[perm], cat(lambda p: p.labels)[perm], mask, {"adapter_id": tag})


def _train(config, slots, data, params_type=ka.Bank, steps=4, signals=None):
    model = km.build(config, seed=0)
    params = params_type(TARGETS, tuple(slots))
    params.apply(model)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2, weight_decay=0.1)
    history = loop.train(model, params, data, signals or [ks.CrossEntropy()], "fp32", optimizer=opt, steps=steps,
                         max_grad_norm=0.05)  # small enough that clipping acts on every step
    return model, history


def _slot(model, k):
    return {f"{n}.{ab}": getattr(m, ab)[k - 1].detach().clone() for n, m in ka.bank_modules(model).items()
            for ab in ("lora_A", "lora_B")}


def _bank_run(config, k, alone=False, params_type=ka.Bank):
    """A trains at position k of a bank of k, next to k-1 other adapters on other data, with bare-base rows too.
    With `alone`, the batches are identical but only A trains (a bank of one)."""
    others = OTHERS * 5
    streams = [_rows(i, 1 + i % 3, seed=40 + i) for i in range(k - 1)] + [_rows(k, 2, seed=5)]
    data = _stream(streams, list(range(1, k + 1)), base_rows=2, only=k if alone else None)
    model, history = _train(config, [A] if alone else others[: k - 1] + [A], data, params_type)
    return _slot(model, 1 if alone else k), history


def _truly_alone(config):
    """A on its own rows only: a different batch shape, so different CPU kernels."""
    return _slot(_train(config, [A], _stream([_rows(1, 2, seed=5)], [1]))[0], 1)


def _equal(x, y):
    return all(torch.equal(x[n], y[n]) for n in x)


TOLERANCE = 1e-5  # batch-shape noise from CPU kernels, measured at 1e-6; a real leak moves A by >= 3e-3


def _diff(x, y):
    return max(float((x[n] - y[n]).abs().max()) for n in x)


@pytest.mark.parametrize("k", [1, 8, 32])
def test_an_adapter_trained_in_a_bank_is_bit_exact_with_it_trained_alone(config, k):
    """Same batches, so the same kernels: the only difference is whether other adapters train on the other rows."""
    alone, _ = _bank_run(config, k, alone=True)
    assert any(torch.count_nonzero(t) for n, t in alone.items() if "lora_B" in n)  # it trained
    in_bank, _ = _bank_run(config, k)
    assert _equal(alone, in_bank)


def test_on_its_own_rows_only_it_agrees_to_kernel_noise(config):
    """A different batch shape picks different CPU matmul kernels (a 32->8 linear differs at 150 rows vs 30), so
    exactness across batch shapes is a kernel property, not a bank one. It must agree far inside any leak."""
    assert _diff(_truly_alone(config), _bank_run(config, 8)[0]) < TOLERANCE


class _BatchNormalisedBank(ka.Bank):
    """The bug: one loss denominator for the whole batch."""

    def groups(self, batch):
        return torch.zeros_like(super().groups(batch))

    def partition_groups(self, model):
        return {name: 0 for name in self.partitions(model)}


class _GloballyClippedBank(ka.Bank):
    """The bug: one clipping norm across every adapter."""

    def partitions(self, model):
        return {"all": [p for ps in super().partitions(model).values() for p in ps]}

    def partition_groups(self, model):
        return {"all": 1}


@pytest.mark.parametrize("leak", [_BatchNormalisedBank, _GloballyClippedBank])
def test_negative_control_each_leak_breaks_exactness_by_far_more_than_the_tolerance(config, leak):
    assert _diff(_bank_run(config, 8, alone=True)[0], _bank_run(config, 8, params_type=leak)[0]) > 100 * TOLERANCE


def test_a_fresh_bank_and_the_bare_base_rows_are_exactly_the_base(config):
    model = km.build(config, seed=0)
    ids = torch.randint(0, config.vocab_size, (4, 12), generator=torch.Generator().manual_seed(5))
    with torch.no_grad():
        base = model.eval()(input_ids=ids).logits
    params = ka.Bank(TARGETS, (A, OTHERS[0]))
    params.apply(model)
    batch = ks.Batch(ids, ids, ids > 0, {"adapter_id": torch.tensor([0, 1, 2, 0])})
    with torch.no_grad(), params.bind(model, batch):
        assert torch.equal(model(input_ids=ids).logits, base)


def test_a_slot_absent_from_a_step_is_untouched(config):
    """No gradient, so no weight decay and no momentum: an adapter with no data this step does not move."""
    model = km.build(config, seed=0)
    params = ka.Bank(TARGETS, (A, OTHERS[0]))
    params.apply(model)
    before = _slot(model, 2)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2, weight_decay=0.1)
    loop.train(model, params, _stream([_rows(1, 2, seed=5)], [1]), [ks.CrossEntropy()], "fp32", optimizer=opt, steps=3)
    assert _equal(before, _slot(model, 2))


class _Poison:
    """Cross-entropy scaled by 1e30 on the rows of one slot: a diverging adapter, whose gradient norm overflows to
    inf. (A NaN field would not do — the loop refuses a non-finite input before the forward pass.)"""

    name, required_fields, aggregation = "ce", ("poison",), "token"

    def weight(self, batch):
        return batch.loss_mask.float()

    def loss(self, token_logprobs, batch):
        return -token_logprobs * batch.fields["poison"]

    def excluded(self, token_logprobs, batch):
        return torch.zeros_like(batch.loss_mask)


def _poisoned(stream, slot):
    for b in stream:
        poison = torch.where(b.fields["adapter_id"] == slot, 1e30, 1.0)[:, None].expand_as(b.labels).clone()
        yield dataclasses.replace(b, fields={**b.fields, "poison": poison})


def test_a_diverging_slot_is_quarantined_and_the_others_are_unaffected(config):
    streams = lambda: [_rows(1, 2, seed=5), _rows(2, 3, seed=41)]
    alone = _slot(_train(config, [A], _stream(streams(), [1, 2], only=1))[0], 1)
    fresh = _slot(_train(config, [A, OTHERS[0]], iter([]), steps=0)[0], 2)
    data = _poisoned(_stream(streams(), [1, 2]), slot=2)
    model, history = _train(config, [A, OTHERS[0]], data, signals=[_Poison()])
    assert history[0].quarantined == ("slot2",) and all(not h.quarantined for h in history[1:])
    assert _equal(alone, _slot(model, 1))  # the healthy adapter is exactly as if trained alone
    assert _equal(fresh, _slot(model, 2))  # the diverging one keeps its last good weights


def test_when_every_slot_diverges_the_run_stops(config):
    data = _poisoned(_stream([_rows(1, 2, seed=5)], [1]), slot=1)
    with pytest.raises(FloatingPointError, match="nothing left to train"):
        _train(config, [A], data, signals=[_Poison()])


def test_an_exported_slot_attaches_as_an_ordinary_adapter(config, tmp_path):
    ck.save(km.build(config, seed=0), tmp_path / "base", precision="fp32")
    _, base_manifest = ck.load(tmp_path / "base")
    model, _ = _train(config, OTHERS[:2] + [A], _stream([_rows(i, 2, seed=40 + i) for i in range(3)], [1, 2, 3]))
    manifest = ka.export(model, 3, tmp_path / "a", base_manifest=base_manifest, precision="fp32")
    assert manifest["adapter"]["rank"] == A.rank and manifest["adapter"]["alpha"] == A.alpha
    assert ka.bank_modules(model)  # the bank is restored after export

    ids = torch.randint(0, config.vocab_size, (3, 12), generator=torch.Generator().manual_seed(6))
    params = ka.Bank(TARGETS, tuple(OTHERS[:2] + [A]))
    with torch.no_grad(), params.bind(model, ks.Batch(ids, ids, ids > 0, {"adapter_id": torch.tensor([3, 3, 3])})):
        banked = model.eval()(input_ids=ids).logits
    attached, _ = ck.load(tmp_path / "base")
    ka.attach(attached, tmp_path / "a", base_manifest=base_manifest)
    with torch.no_grad():
        single = attached.eval()(input_ids=ids).logits
    assert torch.allclose(banked, single, atol=1e-6)
    assert not torch.allclose(banked, _base_logits(tmp_path, ids), atol=1e-3)  # and the slot did train


def _base_logits(tmp_path, ids):
    base, _ = ck.load(tmp_path / "base")
    with torch.no_grad():
        return base.eval()(input_ids=ids).logits


def test_routing_is_required_and_checked(config):
    model = km.build(config, seed=0)
    params = ka.Bank(TARGETS, (A,))
    params.apply(model)
    ids = torch.zeros(2, 4, dtype=torch.long)
    with pytest.raises(RuntimeError, match="without routing"):
        model(input_ids=ids)
    with pytest.raises(KeyError, match="adapter_id"):
        params.groups(ks.Batch(ids, ids, ids > 0))
    with pytest.raises(ValueError, match="adapter_id must be"):
        params.groups(ks.Batch(ids, ids, ids > 0, {"adapter_id": torch.tensor([0, 2])}))


def _mixed_batches(config):
    g = torch.Generator().manual_seed(3)
    ids = torch.randint(0, config.vocab_size, (4, 9), generator=g)
    mask = torch.ones(4, 8, dtype=torch.bool)
    mask[0, 3:] = False  # uneven lengths, so a per-micro-batch mean would be a different gradient
    mask[2, 5:] = False
    full = ks.Batch(ids[:, :-1], ids[:, 1:], mask, {"adapter_id": torch.tensor([1, 1, 2, 2])})
    rows = lambda idx: ks.Batch(full.input_ids[idx], full.labels[idx], full.loss_mask[idx],
                                {"adapter_id": full.fields["adapter_id"][idx]})
    return full, [rows([0, 2]), rows([1, 3])]  # each micro-batch holds both slots


def _bank_grads(config, parts):
    model = km.build(config, seed=0)
    bank = ka.Bank(TARGETS, (A, OTHERS[0]))
    bank.apply(model)
    loop.step_loss(model, parts, [ks.CrossEntropy()], bank)
    return {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


def test_per_slot_normalisation_is_invariant_to_how_the_step_is_split_into_micro_batches(config):
    """F3's bank claim, on a split where each micro-batch holds both slots and the rows are uneven. (A by-slot split
    cannot tell per-micro-batch means from per-group means: they coincide.)"""
    full, parts = _mixed_batches(config)
    whole, split = _bank_grads(config, [full]), _bank_grads(config, parts)
    assert whole.keys() == split.keys() and whole
    for name in whole:
        torch.testing.assert_close(split[name], whole[name], rtol=1e-5, atol=1e-7)


def test_negative_control_per_micro_batch_means_on_the_mixed_split_differ(config):
    full, parts = _mixed_batches(config)
    whole = _bank_grads(config, [full])
    model = km.build(config, seed=0)
    bank = ka.Bank(TARGETS, (A, OTHERS[0]))
    bank.apply(model)
    for part in parts:
        with bank.bind(model, part):
            tlp = scoring._token_logprobs(model, part)
        m = part.loss_mask.float()
        ((-tlp * m).sum() / m.sum() / 2).backward()
    wrong = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    assert max(float((whole[n] - wrong[n]).abs().max()) for n in whole) > 1e-3


def test_a_quarantined_slot_stays_frozen_when_the_run_is_resumed(config):
    """F3: quarantine lasts for the rest of the run — a resume, or any second start() on the same parameters,
    continues the run. The names come from the step metrics; an orchestrator persists them with the step."""
    streams = lambda: [_rows(1, 2, seed=5), _rows(2, 3, seed=41)]
    model = km.build(config, seed=0)
    params = ka.Bank(TARGETS, (A, OTHERS[0]))
    params.apply(model)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    poisoned = _poisoned(_stream(streams(), [1, 2]), slot=2)
    run = loop.start(model, params, "fp32", opt)
    quarantined = loop.step(model, run, [next(poisoned)], [_Poison()], opt).quarantined
    assert quarantined == ("slot2",)
    frozen, clean = _slot(model, 2), _stream(streams(), [1, 2])
    resumed = loop.start(model, params, "fp32", opt, start_step=1, quarantined=quarantined)
    loop.step(model, resumed, [next(clean)], [ks.CrossEntropy()], opt)
    assert _equal(frozen, _slot(model, 2))  # still frozen
    forgotten = loop.start(model, params, "fp32", opt, start_step=1)  # the negative control: nothing passed on
    loop.step(model, forgotten, [next(clean)], [ks.CrossEntropy()], opt)
    assert not _equal(frozen, _slot(model, 2))  # the diverged adapter trains again
    with pytest.raises(ValueError, match="not partitions"):
        loop.start(model, params, "fp32", opt, quarantined=("slot9",))
    with pytest.raises(ValueError, match="nothing left"):
        loop.start(model, params, "fp32", opt, quarantined=("slot1", "slot2"))


# --- constant aggregation in a bank ---------------------------------------------------------------------------------


def _padded(rows):
    width = max(len(r) for r, _ in rows)
    ids = torch.zeros(len(rows), width, dtype=torch.long)
    mask = torch.zeros(len(rows), width - 1, dtype=torch.bool)
    for i, (r, _) in enumerate(rows):
        ids[i, :len(r)] = r
        mask[i, :len(r) - 1] = True
    return ks.Batch(ids[:, :-1], ids[:, 1:], mask, {"adapter_id": torch.tensor([s for _, s in rows])})


def _uneven_rows(slot2_len, split=False):
    """Slot 1's two rows are the same in every call; only slot 2's row length changes. One micro-batch pads every row
    to the longest, so slot 2's length sets slot 1's width; split, each slot's micro-batch is padded to its own rows."""
    tok = lambda seed, n: torch.randint(1, 256, (n,), generator=torch.Generator().manual_seed(seed))
    rows = [(tok(1, 6), 1), (tok(2, 5), 1), (tok(3, slot2_len), 2)]
    return [_padded(rows[:2]), _padded(rows[2:])] if split else [_padded(rows)]


def _with_record(model, bank, batch):
    return rollout.with_fields(batch, sampler_logprobs=rollout.logprobs_of(model, batch, params=bank),
                               advantages=batch.loss_mask.float())


def _slot_one_gradient(config, slot2_len, aggregation, split):
    model = km.build(config, seed=0)
    bank = ka.Bank(TARGETS, (A, OTHERS[0]))
    bank.apply(model)
    parts = [_with_record(model, bank, b) for b in _uneven_rows(slot2_len, split)]
    loop.step_loss(model, parts, [ks.PolicyGradient(aggregation=aggregation)], bank)
    return {f"{n}.{ab}": getattr(m, ab)[0].grad.clone() for n, m in ka.bank_modules(model).items() for ab in ("lora_A", "lora_B")}


def test_constant_aggregation_refuses_a_micro_batch_whose_rows_train_different_slots(config):
    """Constant aggregation counts every position of a row as batched. Before the fix, the width came from the longest
    row, another person's: slot 1's gradient changed by a factor of 0.3846 when only slot 2's row length changed."""
    model = km.build(config, seed=0)
    bank = ka.Bank(TARGETS, (A, OTHERS[0]))
    bank.apply(model)
    batch = _with_record(model, bank, _uneven_rows(14)[0])
    calls = []
    with model.register_forward_pre_hook(lambda *_: calls.append(True)):
        with pytest.raises(ValueError, match="constant aggregation counts every position"):
            loop.step_loss(model, [batch], [ks.PolicyGradient(aggregation="constant")], bank)
    assert not calls


def test_constant_aggregation_leaves_a_slot_without_loss_positions_untouched(config):
    """A slot whose rows weigh no position this step gets a zero denominator under constant aggregation, as under
    token aggregation, so the step drops its gradient (None) and AdamW neither decays it nor moves it on its stored
    momentum. Counted by its rows' positions alone, the slot would be stepped with a zero gradient."""
    model = km.build(config, seed=0)
    bank = ka.Bank(TARGETS, (A, OTHERS[0]))
    bank.apply(model)
    with torch.no_grad():
        for m in ka.bank_modules(model).values():
            for b in m.lora_B:
                b.normal_(0, 0.1)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2, weight_decay=0.1)
    run = loop.start(model, bank, "fp32", opt)
    one, two = (_with_record(model, bank, b) for b in _uneven_rows(5, split=True))
    two = dataclasses.replace(two, loss_mask=torch.zeros_like(two.loss_mask))  # slot 2 weighs nothing this step
    slot = lambda i: {n: t.detach().clone() for n, t in model.named_parameters()
                      if n.endswith((f".lora_A.{i}", f".lora_B.{i}"))}
    first, second = slot(0), slot(1)
    assert first and second
    loop.step(model, run, [one, two], [ks.PolicyGradient(aggregation="constant")], opt)
    assert all(torch.equal(t, second[n]) for n, t in slot(1).items())
    assert not all(torch.equal(t, first[n]) for n, t in slot(0).items())  # negative control: slot 1 trained


def test_negative_control_one_micro_batch_per_slot_keeps_slot_one_independent_of_slot_two(config):
    """The way the refusal names: each slot in its own micro-batch, and slot 1's gradient is the same bit for bit
    whatever slot 2's row length; under token aggregation a shared micro-batch is still accepted."""
    short, long = (_slot_one_gradient(config, n, "constant", split=True) for n in (4, 14))
    assert any(torch.count_nonzero(g) for g in short.values())
    assert all(torch.equal(short[n], long[n]) for n in short)
    token = _slot_one_gradient(config, 14, "token", split=False)
    assert any(torch.count_nonzero(g) for g in token.values())
