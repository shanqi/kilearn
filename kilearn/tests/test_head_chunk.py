"""T0: the chunked head (loop.step_loss, head_chunk; onboard.HEADS and G9). A step scores only the positions its
signals weigh, the output layer applied a few rows at a time and made again in the backward pass, and gives the loss
and the gradients the model's own forward gives."""

import json
import math
from dataclasses import dataclass
from typing import ClassVar

import pytest
import torch

from kilearn import adapters as ka
from kilearn import loop
from kilearn import model as km
from kilearn import onboard
from kilearn import params as kp
from kilearn import signals as ks

from kilearn.testing import VOCAB, patched

pytestmark = pytest.mark.t0

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "out_proj", "gate_proj", "up_proj", "down_proj")


def _batch(rows=3, length=12, prompt=4, seed=0, **fields):
    """Rows whose first `prompt` positions are a prompt (not weighed) and the last row has no loss position."""
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, VOCAB, (rows, length + 1), generator=g)
    mask = torch.ones(rows, length, dtype=torch.bool)
    mask[:, :prompt] = False
    mask[-1] = False
    return ks.Batch(ids[:, :-1], ids[:, 1:], mask, fields)


def _with_pg_fields(model, batch, seed=1):
    """Advantages, and sampler log-probabilities near the model's own: in the ratio band, not equal to it. At the
    prompt they are far off (−60), where nothing is weighed."""
    with torch.no_grad():
        own = loop.token_logprobs(model, batch)
    g = torch.Generator().manual_seed(seed)
    sampler = (own + 0.05 * torch.randn(own.shape, generator=g)).clamp(max=0.0)
    sampler = torch.where(batch.loss_mask, sampler, torch.full_like(sampler, -60.0))
    advantages = torch.randn(own.shape, generator=g)
    return ks.Batch(batch.input_ids, batch.labels, batch.loss_mask,
                    {**batch.fields, "advantages": advantages, "sampler_logprobs": sampler}, batch.teacher)


def _teacher(shape, k=4, temperature=2.0, seed=2):
    g = torch.Generator().manual_seed(seed)
    p = torch.softmax(torch.randn(*shape, VOCAB, generator=g, dtype=torch.float64) / temperature, -1)
    top = p.topk(k, -1)
    return ks.Teacher(top.indices, top.values.log().float(), (1 - top.values.sum(-1)).clamp_min(0).float(), temperature)


def _trained_lora(model, targets=TARGETS, seed=3):
    ka.LoRA(targets, rank=4, alpha=8.0).apply(model)
    _move(model, seed)
    return model


def _move(model, seed):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for m in ka.adapted_modules(model).values():
            m.lora_B.weight.add_(torch.randn(m.lora_B.weight.shape, generator=g) * 0.05)


def _step(model, batches, signals, head_chunk, params=kp.Full(), **kwargs):
    model.zero_grad(set_to_none=True)
    out = loop.step_loss(model, batches, signals, params, "fp32", kwargs.pop("packing", False), head_chunk=head_chunk,
                         **kwargs)
    return out, {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}


def _same(model, batches, signals, head_chunk, params=kp.Full(), **kwargs):
    """The chunked step against the model's own forward: every loss, weight and masked weight, and every gradient."""
    whole, at_whole = _step(model, batches, signals, None, params, **kwargs)
    chunked, at_chunks = _step(model, batches, signals, head_chunk, params, **kwargs)
    assert at_whole.keys() == at_chunks.keys() and at_whole
    for name in whole["loss"]:
        assert math.isfinite(chunked["loss"][name])
        assert chunked["loss"][name] == pytest.approx(whole["loss"][name], rel=1e-6, abs=1e-7), name
    assert chunked["weight"] == whole["weight"] and chunked["masked"] == whole["masked"]
    for n, g in at_whole.items():
        torch.testing.assert_close(at_chunks[n], g, rtol=0, atol=1e-4 * float(g.abs().max()) + 1e-12, msg=n)
    return whole, chunked


@pytest.mark.parametrize("head_chunk", [1, 3, 5, 1000])
def test_cross_entropy_with_a_prompt_is_the_models_own_step_at_any_chunk_size(model, head_chunk):
    _same(model, [_batch(), _batch(seed=5, rows=2)], [ks.CrossEntropy()], head_chunk)


@pytest.mark.parametrize("aggregation", ["sequence", "constant"])
def test_other_aggregations_are_the_models_own_step(model, aggregation):
    signal = ks.PolicyGradient(aggregation=aggregation) if aggregation == "constant" else ks.CrossEntropy(aggregation)
    batch = _with_pg_fields(model, _batch()) if aggregation == "constant" else _batch()
    _same(model, [batch], [signal], 4)


@pytest.mark.parametrize("form", ["masked", "ppo"])
@pytest.mark.parametrize("kl", ["exact", "k3"])
def test_a_policy_gradient_with_a_reference_kl_to_the_base_is_the_models_own_step(model, form, kl):
    _trained_lora(model)
    params = ka.LoRA(TARGETS, rank=4, alpha=8.0)
    batch = _with_pg_fields(model, _batch())
    pg = ks.PolicyGradient(form=form, low=0.8, high=1.28) if form == "ppo" else ks.PolicyGradient()
    _same(model, [batch], [ks.Weighted(pg, 1.0), ks.Weighted(ks.ReferenceKL(form=kl), 0.1)], 3, params)


def test_a_reference_kl_to_the_start_is_the_models_own_step(model):
    _trained_lora(model)
    params = ka.LoRA(TARGETS, rank=4, alpha=8.0)
    start = ka.snapshot(model)
    _move(model, seed=9)
    batch = _with_pg_fields(model, _batch())
    signals = [ks.Weighted(ks.PolicyGradient(), 1.0), ks.Weighted(ks.ReferenceKL(against="start"), 0.1)]
    whole, _ = _same(model, [batch], signals, 3, params, start=start)
    assert whole["loss"]["kl_ref"] > 1e-6  # the policy is not at its start: a KL there is no null test


@pytest.mark.parametrize("reverse", [0.0, 0.3])
def test_distillation_against_a_sparse_teacher_is_the_models_own_step(model, reverse):
    batch = _batch()
    batch = ks.Batch(batch.input_ids, batch.labels, batch.loss_mask, {}, _teacher(batch.labels.shape))
    _same(model, [batch], list(ks.distillation(0.5, 2.0, reverse=reverse)), 4)


def test_packed_rows_are_the_models_own_step(model):
    # Qwen3.5's segments leak through its linear attention (its records fail G7) and packing is refused for it; both
    # heads are given the same packed inputs all the same, and must compute the same function of them. step_loss takes
    # packing as a run's admission allows it, and asks no record (onboard.certifies_packing is asked at admission).
    batch = _batch(rows=2, length=12, prompt=0)
    segments = torch.tensor([[0] * 5 + [1] * 7, [0] * 8 + [1] * 4])
    mask = torch.ones(2, 12, dtype=torch.bool)
    mask[0, 4], mask[1, 7] = False, False  # a segment's last position predicts the next segment's first token
    mask[:, 0] = False
    batch = ks.Batch(batch.input_ids, batch.labels, mask, {"segment_ids": segments})
    _same(model, [batch], [ks.CrossEntropy()], 3, packing=True)


def test_a_lora_on_the_output_layer_trains_as_in_the_models_own_step_and_its_k3_reference_turns_it_off(model):
    _trained_lora(model, targets=TARGETS + ("lm_head",))
    params = ka.LoRA(TARGETS + ("lm_head",), rank=4, alpha=8.0)
    batch = _with_pg_fields(model, _batch())
    _same(model, [batch], [ks.Weighted(ks.PolicyGradient(), 1.0), ks.Weighted(ks.ReferenceKL(form="k3"), 0.1)], 3,
          params)


def test_the_exact_reference_kl_is_refused_when_the_output_layer_carries_an_adapter(model):
    _trained_lora(model, targets=TARGETS + ("lm_head",))
    params = ka.LoRA(TARGETS + ("lm_head",), rank=4, alpha=8.0)
    batch = _with_pg_fields(model, _batch())
    with pytest.raises(ValueError, match="carries an adapter"):
        _step(model, [batch], [ks.Weighted(ks.PolicyGradient(), 1.0), ks.ReferenceKL()], 3, params)


def test_an_adapter_bank_on_the_output_layer_is_refused(model):
    bank = ka.Bank(("lm_head",), (ka.Slot(2, 4.0, 1),))
    bank.apply(model)
    batch = _batch(adapter_id=torch.ones(3, 12, dtype=torch.long))
    with pytest.raises(ValueError, match="adapter bank"):
        _step(model, [batch], [ks.CrossEntropy()], 3, bank)


def test_the_output_layer_sees_chunks_only_and_makes_them_again_in_the_backward_pass(model):
    """What makes it the chunked head: the model's own forward never runs, the output layer never sees more than
    `head_chunk` rows, and each chunk is made a second time in the backward pass (its [rows, V] was not held)."""
    rows, whole = [], []
    hooks = [model.lm_head.register_forward_hook(lambda m, args, out: rows.append(tuple(args[0].shape))),
             model.register_forward_hook(lambda *a: whole.append(1))]
    try:
        batch = _batch()
        _step(model, [batch], [ks.CrossEntropy()], 3)
    finally:
        for h in hooks:
            h.remove()
    scored = int(batch.loss_mask.sum())  # 16: two rows of eight
    chunks = [r for r in rows if r[0] > 0]
    assert not whole and all(len(r) == 2 for r in rows)
    assert max(r[0] for r in rows) == 3 and sum(r[0] for r in chunks) == 2 * scored
    assert len(chunks) == 2 * math.ceil(scored / 3)


def test_a_position_no_signal_weighs_has_no_loss_whatever_a_signal_makes_of_it(model):
    """An unscored position holds 0. A signal whose loss there is infinite (1 / log p) must still add nothing, as its
    zero weight adds nothing on the model's own forward, where log p is never 0."""

    @dataclass(frozen=True)
    class Reciprocal:
        name: ClassVar[str] = "reciprocal"
        required_fields: ClassVar[tuple] = ()
        aggregation: ClassVar[str] = "token"

        def weight(self, batch):
            return batch.loss_mask.float()

        def loss(self, token_logprobs, batch):
            return 1.0 / token_logprobs

        def excluded(self, token_logprobs, batch):
            return torch.zeros_like(batch.loss_mask)

    _same(model, [_batch()], [Reciprocal()], 3)


def test_every_position_some_signal_weighs_is_scored_not_only_the_first_signals(model):
    @dataclass(frozen=True)
    class Prompt:  # the cross-entropy of the prompt positions: where the other signal has no weight
        name: ClassVar[str] = "prompt"
        required_fields: ClassVar[tuple] = ()
        aggregation: ClassVar[str] = "token"

        def weight(self, batch):
            return (~batch.loss_mask).float()

        def loss(self, token_logprobs, batch):
            return -token_logprobs

        def excluded(self, token_logprobs, batch):
            return torch.zeros_like(batch.loss_mask)

    whole, _ = _same(model, [_batch()], [ks.CrossEntropy(), Prompt()], 3)
    assert whole["loss"]["prompt"] > 0


def test_a_micro_batch_no_signal_weighs_still_gives_the_gradients_the_models_own_step_gives(model):
    """A rank of a mesh may hold a micro-batch with no loss position while the step's totals are positive: the model's
    own forward gives every parameter a zero gradient there, and so must the chunked head, not None."""
    batch = _batch()
    empty = ks.Batch(batch.input_ids, batch.labels, torch.zeros_like(batch.loss_mask))
    whole, at_whole = _step(model, [empty], [ks.CrossEntropy()], None, totals={"ce": torch.tensor([7.0])})
    chunked, at_chunks = _step(model, [empty], [ks.CrossEntropy()], 3, totals={"ce": torch.tensor([7.0])})
    assert at_whole.keys() == at_chunks.keys() and at_whole
    assert all(not g.any() for g in at_chunks.values()) and chunked["loss"] == whole["loss"]


def test_labels_and_teacher_ids_outside_the_vocabulary_are_refused_at_every_position(model):
    batch = _batch()
    labels = batch.labels.clone()
    labels[0, 0] = VOCAB  # a prompt position: never scored, still refused
    with pytest.raises(ValueError, match="vocabulary"):
        _step(model, [ks.Batch(batch.input_ids, labels, batch.loss_mask)], [ks.CrossEntropy()], 3)
    teacher = _teacher(batch.labels.shape)
    ids = teacher.ids.clone()
    ids[0, 0, 0] = VOCAB + 1
    bad = ks.Batch(batch.input_ids, batch.labels, batch.loss_mask, {},
                   ks.Teacher(ids, teacher.logprobs, teacher.tail, teacher.temperature))
    with pytest.raises(ValueError, match="vocabulary"):
        _step(model, [bad], list(ks.distillation(0.5, 2.0)), 3)


@pytest.mark.parametrize("bad", [0, -2, True, 2.5, "128"])
def test_a_head_chunk_that_is_not_a_positive_integer_is_refused(model, bad):
    with pytest.raises(ValueError, match="head_chunk"):
        _step(model, [_batch()], [ks.CrossEntropy()], bad)
    with pytest.raises(ValueError, match="head_chunk"):
        loop.start(model, kp.Full(), "fp32", torch.optim.AdamW(model.parameters()), head_chunk=bad)


def test_an_architecture_without_a_declared_split_is_refused(model, monkeypatch):
    monkeypatch.delitem(onboard.HEADS, km.architecture(model))
    with pytest.raises(onboard.NotOnboarded, match="output-layer split"):
        _step(model, [_batch()], [ks.CrossEntropy()], 3)


def _record(model):
    return json.loads(onboard.record_path(km.architecture(model), "fp32").read_text(encoding="utf-8"))


def test_a_run_takes_the_chunked_head_from_its_record_and_every_step_uses_it(model):
    params = ka.LoRA(TARGETS, rank=4, alpha=8.0)
    params.apply(model)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    run = loop.start(model, params, "fp32", opt, head_chunk=4)
    assert run.head_chunk == 4 and onboard.certifies_head(run.admission)
    rows = []
    hook = model.lm_head.register_forward_hook(lambda m, args, out: rows.append(args[0].shape[0]))
    try:
        loop.step(model, run, [_batch()], [ks.CrossEntropy()], opt)
    finally:
        hook.remove()
    assert rows and max(rows) == 4
    assert loop.start(model, params, "fp32", opt).head_chunk is None


def test_a_run_is_refused_the_chunked_head_unless_its_record_certifies_the_split_declared_now(model, monkeypatch):
    record = _record(model)
    opt = lambda: torch.optim.AdamW(model.parameters(), lr=1e-3)
    without = json.loads(json.dumps(record))
    for e in without["evidence"].values():
        e["gates"].pop("G9")
    failed = json.loads(json.dumps(record))
    for e in failed["evidence"].values():
        e["gates"]["G9"]["passed"] = False
    for admitted in (without, failed, "not a record"):
        assert not onboard.certifies_head(admitted)
        with pytest.raises(ValueError, match="G9"):
            loop.start(model, kp.Full(), "fp32", opt(), admit=lambda m, p, r=admitted: r, head_chunk=4)
    assert onboard.certifies_head(record)
    loop.start(model, kp.Full(), "fp32", opt(), admit=lambda m, p: record, head_chunk=4)  # packing and G9 alike
    monkeypatch.setitem(onboard.HEADS, km.architecture(model), {"backbone": "model", "head": "lm_head", "softcap": "x"})
    assert not onboard.certifies_head(record)  # the record measured another split than the one declared now
    with pytest.raises(ValueError, match="G9"):
        loop.start(model, kp.Full(), "fp32", opt(), admit=lambda m, p: record, head_chunk=4)


def _gemma(tmp_path):
    from kilearn.cli import onboard as script

    _, _, config, _, _ = onboard.resolve(script.write_shrunk("gemma-4-12b", tmp_path))
    assert config.final_logit_softcapping  # the release caps its logits: the declaration must apply the cap
    return km.build(config, dtype=torch.float32, seed=0)


def test_g9_passes_the_declared_split_and_fails_one_that_misses_the_logit_cap(tmp_path, monkeypatch):
    model = _gemma(tmp_path)
    passed = onboard.g9(model)
    assert passed["passed"] and passed["loss"] <= onboard.G9_LOSS and passed["split"]["softcap"]
    monkeypatch.setitem(onboard.HEADS, km.architecture(model),
                        {"backbone": "model", "head": "lm_head", "softcap": None})
    missed = onboard.g9(model)
    assert not missed["passed"] and missed["loss"] > 1e-2


def test_g9_under_bf16_allows_the_contracts_own_rounding_and_no_more(model):
    """Under bf16 the output layer's weight gradient is summed chunk by chunk, each partial rounded: G9 allows twice
    what the contract itself moves each gradient against fp32. Allowed nothing, the same step fails."""
    bf16 = km.build(model.config, dtype=torch.float32, seed=0)
    measured = onboard.g9(bf16, precision="bf16")
    assert measured["passed"] and measured["twin"] == "fp32" and 0 < measured["gradient"] and measured["margin"] <= 1
    with patched(onboard, G9_ROUNDING=0.0):
        assert not onboard.g9(bf16, precision="bf16")["passed"]



def test_a_contract_with_no_fp32_twin_is_not_certified_and_its_gate_goes_on(tmp_path, monkeypatch):
    """A package's bf16 contract may have no fp32 sibling: G9 cannot bound the chunked head's rounding by the
    contract's own, so it is not passed, and the rest of the gate is measured as before (G9 is not required)."""
    from kilearn.cli import onboard as script

    (tmp_path / "ckpt").mkdir()
    checkpoint = script.write_tiny(tmp_path / "ckpt")
    monkeypatch.delitem(kp.CONTRACTS, "w2-h32-fp32")  # w2-h32-bf16's only fp32 sibling
    record = onboard.gate(checkpoint, "w2-h32-bf16", source="tiny, no twin", records=tmp_path / "support")
    g9 = record["evidence"]["tiny, no twin"]["gates"]["G9"]
    assert g9["passed"] is False and "no fp32 twin" in g9["skipped"] and record["passed"] is True
    assert not onboard.certifies_head(record)

@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs a second device: MPS")
def test_an_output_layer_on_another_device_than_its_network_scores_there_and_the_loss_is_assembled_here(model):
    batch = _batch()
    alone, at_alone = _step(model, [batch], [ks.CrossEntropy()], 3)
    model.lm_head.to("mps")
    split, at_split = _step(model, [batch], [ks.CrossEntropy()], 3)
    assert split["loss"]["ce"] == pytest.approx(alone["loss"]["ce"], rel=1e-5)
    for n, g in at_alone.items():
        # Each device rounds its own products; a recurrent layer's small gradients carry that, as G9's bound allows.
        torch.testing.assert_close(at_split[n].cpu(), g, rtol=0, atol=onboard.G9_GRADIENT * float(g.abs().max()),
                                   msg=n)
