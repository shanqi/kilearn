"""T0: one policy step on rollouts (`kilearn_run.rl.trainer`): rows collated and packed into kilearn batches, and the
trainer's update, warm step and starting adapter on kilearn's tiny model (CPU). Moved from a downstream project (their
names are kept); turning a rollout system's records into rows stays there."""

from __future__ import annotations

import dataclasses
import random
from pathlib import Path

import pytest
import torch

from kilearn_run import recipe as rc
from kilearn_run.device import backend_for
from kilearn_run.rl import trainer as rl
from kilearn_run.testing import adapter_recipe

pytestmark = pytest.mark.t0


@pytest.fixture(autouse=True)
def pg_kind():
    """The `pg` signal kind, registered for each test as a project that trains it through its own loop registers it
    (the trainer steps kilearn's PolicyGradient whatever the recipe names); the registry as it was afterwards."""
    held, held_on = rc.signal_kinds(), dict(rc._TRAINS_ON)
    rc.register_signal_kind("pg", by="kilearn-run-tests")
    yield
    rc._SIGNAL_KINDS.clear()
    rc._SIGNAL_KINDS.update(held)
    rc.SIGNAL_KINDS = tuple(held)
    rc._TRAINS_ON.clear()
    rc._TRAINS_ON.update(held_on)


def test_collate_puts_each_sampled_token_at_the_position_that_predicts_it():
    row = rl.Row(ids=[1, 2, 3, 4, 5], sampled=[False, False, True, False, True], sampler_logprobs=[-0.1, -0.2],
                 group="t", reward=1.0, episode=0, advantage=0.25)
    b = rl.collate([row])
    assert b.loss_mask[0].tolist() == [False, True, False, True]
    assert b.labels[0][b.loss_mask[0]].tolist() == [3, 5]
    assert b.fields[rl.SLP][0][b.loss_mask[0]].tolist() == pytest.approx([-0.1, -0.2])
    assert b.fields[rl.ADV][0].tolist() == [0.0, 0.25, 0.0, 0.25]


def test_pack_respects_the_positions_budget_and_drops_rows_without_signal():
    rows = [rl.Row(list(range(1, n + 1)), [False] + [True] * (n - 1), [-0.1] * (n - 1), "t", 0.0, i, adv)
            for i, (n, adv) in enumerate([(10, 0.5), (8, -0.5), (6, 0.0), (4, 0.5)])]
    batches = rl.pack(rows, positions=20)
    assert sum(b.input_ids.shape[0] for b in batches) == 3
    assert all(b.input_ids.numel() <= 20 for b in batches)
    assert sum(b.input_ids.shape[0] for b in rl.pack(rows, positions=20, drop_zero=False)) == 4
    for bad in (None, True, 20.0):  # a recipe's null batch.positions among them: named, not a TypeError mid-pack
        with pytest.raises(ValueError, match=r"a whole number \(a recipe's batch.positions\)"):
            rl.pack(rows, positions=bad)


def own_logprobs(trainer, ids, sampled):
    """The trainer's own log-probabilities of the sampled tokens (an on-policy sampler)."""
    model = trainer.loaded.model
    with torch.no_grad():
        logits = model(input_ids=torch.tensor([ids[:-1]])).logits.float()
    lp = torch.log_softmax(logits[0], -1)
    return [float(lp[t - 1, ids[t]]) for t in range(len(ids)) if sampled[t]]


def rows_for(trainer, n=6, seed=0, adv=None):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        ids = [rng.randrange(4, 200) for _ in range(12)]
        sampled = [False] * 6 + [True] * 6
        a = adv if adv is not None else (0.5 if i % 2 == 0 else -0.5)
        out.append(rl.Row(ids, sampled, own_logprobs(trainer, ids, sampled), "t", 0.0, i, a))
    return out


def pg_recipe(tmp_path, word_tokenizer, base, *, batch=None):
    """An fp32 tiny base, so the test's own forward pass gives the trainer's log-probabilities exactly."""
    return adapter_recipe(tmp_path, word_tokenizer, signals=[{"kind": "pg"}], base=str(base), precision="fp32",
                          base_dtype="fp32", activation_checkpointing=False,
                          batch=batch or {"rows": 4, "micro_batches": 1, "seq_len": 64, "positions": 256})


@pytest.fixture
def trainer(pg_kind, tmp_path, word_tokenizer, tiny_base, tiny_records):
    recipe = pg_recipe(tmp_path, word_tokenizer, tiny_base)
    return rl.RLTrainer(recipe, backend_for("torch:cpu"), records_dir=tiny_records)


def lora_state(trainer):
    return {n: p.detach().clone() for n, p in trainer.loaded.model.named_parameters() if p.requires_grad}


def test_the_null_step_leaves_the_adapter_where_it_was_and_measures_the_mask(trainer):
    rows = rows_for(trainer, adv=0.0)
    before = lora_state(trainer)
    out = trainer.step(rl.RoundRows(rows, {}), lr=1e-2, drop_zero=False)
    after = lora_state(trainer)
    assert out["forward_passes"] >= 1 and out["masked_share"] == 0.0  # on-policy: every ratio is 1
    assert all(torch.equal(before[n], after[n]) for n in before)
    gap = trainer.gap(rl.RoundRows(rows, {}))
    assert gap["mean_abs_row_gap"] < 1e-3


def test_a_step_raises_the_better_tries_and_lowers_the_worse(trainer):
    rows = rows_for(trainer)
    before = [sum(r.sampler_logprobs) for r in rows]
    for _ in range(3):
        for r in rows:  # on-policy each step, as the loop would sample afresh
            r.sampler_logprobs = own_logprobs(trainer, r.ids, r.sampled)
        out = trainer.step(rl.RoundRows(rows, {}), lr=5e-3)
        assert out["loss"] is not None and out["grad_norm"] > 0
    after = [sum(own_logprobs(trainer, r.ids, r.sampled)) for r in rows]
    up = [a - b for a, b, r in zip(after, before, rows) if r.advantage > 0]
    down = [a - b for a, b, r in zip(after, before, rows) if r.advantage < 0]
    assert sum(up) / len(up) > 0 > sum(down) / len(down)


def test_a_ratio_far_from_one_is_masked_and_trains_nothing(trainer):
    rows = rows_for(trainer, n=2, adv=0.5)
    for r in rows:
        r.sampler_logprobs = [lp - 5.0 for lp in r.sampler_logprobs]  # the server thought them far less likely
    before = lora_state(trainer)
    out = trainer.step(rl.RoundRows(rows, {}), lr=1e-2)
    assert out["masked_share"] == 1.0
    assert all(torch.equal(before[n], p) for n, p in lora_state(trainer).items())


@pytest.mark.slow
def test_replicas_report_the_masked_weight_one_process_reports(tmp_path, word_tokenizer, tiny_base, tiny_records):
    """The masked weight is a sum over a step's forward passes, so two replicas sharing the passes must report what
    one process does. Until 2026-12-04 the replicated step left `masked` out of its metrics and RL's masked share
    read 0 on every multi-GPU run. Half the rows here are masked, so a step that drops the field reads 0, not 0.5."""
    from kilearn_run.device.replicated import ReplicatedBackend

    # two rows a pass: six rows are three passes, shared 2 and 1 between the replicas
    recipe = adapter_recipe(tmp_path, word_tokenizer, signals=[{"kind": "pg"}], base=str(tiny_base), precision="fp32",
                            base_dtype="fp32", activation_checkpointing=False,
                            batch={"rows": 4, "micro_batches": 1, "seq_len": 16, "positions": 24})
    one = rl.RLTrainer(recipe, backend_for("torch:cpu"), records_dir=tiny_records)
    rows = rows_for(one, n=6, adv=0.5)
    for r in rows[:3]:
        r.sampler_logprobs = [lp - 5.0 for lp in r.sampler_logprobs]  # outside the ratio band: masked
    expected = one.step(rl.RoundRows(rows, {}), lr=0.0, drop_zero=False)
    assert expected["forward_passes"] == 3 and expected["masked_share"] == pytest.approx(0.5)
    backend = ReplicatedBackend(["cpu", "cpu"])
    try:
        two = rl.RLTrainer(recipe, backend, records_dir=tiny_records)
        got = two.step(rl.RoundRows(rows, {}), lr=0.0, drop_zero=False)
    finally:
        backend.close()
    assert got["forward_passes"] == expected["forward_passes"]
    assert got["weight"] == expected["weight"]
    assert got["masked"] == pytest.approx(expected["masked"], rel=1e-12)
    assert got["masked_share"] == pytest.approx(expected["masked_share"], rel=1e-12)


def test_a_run_can_start_from_a_saved_adapter_exactly(tmp_path, word_tokenizer, tiny_base, tiny_records):
    """A run can start from an adapter saved earlier: round 0 must be that adapter tensor for tensor, and the
    optimizer must still train it (the copy is in place)."""
    recipe = pg_recipe(tmp_path, word_tokenizer, tiny_base)
    first = rl.RLTrainer(recipe, backend_for("torch:cpu"), records_dir=tiny_records)
    first.step(rl.RoundRows(rows_for(first), {}), lr=5e-3)  # move it away from the fresh start
    first.save(tmp_path / "start")
    want = lora_state(first)

    second = rl.RLTrainer(recipe, backend_for("torch:cpu"), records_dir=tiny_records, init_adapter=tmp_path / "start")
    got = lora_state(second)
    assert second.init["tensors"] == len(want) and set(got) == set(want)
    assert all(torch.equal(want[n], got[n]) for n in want)
    out = second.step(rl.RoundRows(rows_for(second), {}), lr=5e-3)
    assert out["grad_norm"] > 0 and any(not torch.equal(got[n], p) for n, p in lora_state(second).items())


def test_a_start_adapter_of_another_shape_is_refused(tmp_path, word_tokenizer, tiny_base, tiny_records):
    import dataclasses

    recipe = pg_recipe(tmp_path, word_tokenizer, tiny_base)
    rl.RLTrainer(recipe, backend_for("torch:cpu"), records_dir=tiny_records).save(tmp_path / "start")
    other = dataclasses.replace(recipe, params=dataclasses.replace(recipe.params, rank=recipe.params.rank * 2))
    with pytest.raises(ValueError, match="rank/alpha/targets"):
        rl.RLTrainer(other, backend_for("torch:cpu"), records_dir=tiny_records, init_adapter=tmp_path / "start")


def test_the_trainer_soups_its_rounds_and_trains_on_as_it_was(trainer, tmp_path):
    """The weighted mean of three rounds' updates, written from the model the trainer holds; then the trainer's own
    adapter, its parameters and its optimizer go on as they were."""
    from kilearn import adapters as ka
    from kilearn import checkpoint as ck

    rounds = []
    for r in range(3):
        trainer.step(rl.RoundRows(rows_for(trainer, seed=r), {}), lr=5e-3)
        trainer.save(tmp_path / f"r{r}")
        rounds.append(tmp_path / f"r{r}")
    model = trainer.loaded.model
    before, params = lora_state(trainer), dict(model.named_parameters())
    weights = (0.15, 0.35, 0.50)
    written = trainer.soup(rounds, weights, tmp_path / "soup")
    assert written["adapter"]["rank"] == 3 * trainer.recipe.params.rank
    assert [(s["step"], s["weight"]) for s in written["lineage"]["soup"]] == [(1, 0.15), (2, 0.35), (3, 0.50)]
    assert dict(model.named_parameters()).keys() == params.keys()
    assert all(p is params[n] for n, p in model.named_parameters())
    assert all(torch.equal(before[n], p) for n, p in lora_state(trainer).items())

    # Attached to the base, the soup is the base plus the weighted sum of the rounds' updates.
    souped, base = ck.load(trainer.recipe.base)
    ka.attach(souped, tmp_path / "soup", base_manifest=base)
    merged, _ = ck.load(trainer.recipe.base)
    scale = trainer.recipe.params.alpha / trainer.recipe.params.rank
    for path, w in zip(rounds, weights):
        _, stored = ka.verify(path)
        with torch.no_grad():
            for name, module in merged.named_modules():
                a = stored.get(f"{ka.PEFT_PREFIX}{name}.lora_A.weight")
                if a is not None:
                    module.weight += w * scale * (stored[f"{ka.PEFT_PREFIX}{name}.lora_B.weight"] @ a)
    ids = torch.tensor([rows_for(trainer, n=1, seed=9)[0].ids])
    with torch.no_grad():
        torch.testing.assert_close(souped.eval()(input_ids=ids).logits, merged.eval()(input_ids=ids).logits,
                                   rtol=0, atol=2e-5)
    out = trainer.step(rl.RoundRows(rows_for(trainer, seed=3), {}), lr=5e-3)
    assert out["grad_norm"] > 0 and any(not torch.equal(before[n], p) for n, p in lora_state(trainer).items())


def test_the_warm_step_lowers_the_loss_on_its_rows(trainer):
    rows = rows_for(trainer, n=8, adv=0.0)
    before = [sum(own_logprobs(trainer, r.ids, r.sampled)) for r in rows]
    out = trainer.sft(rl.RoundRows(rows, {}), lr=5e-3, epochs=3, rows_per_step=4)
    after = [sum(own_logprobs(trainer, r.ids, r.sampled)) for r in rows]
    assert len(out["steps"]) == 6 and out["steps"][-1]["loss"] < out["steps"][0]["loss"]
    assert sum(after) > sum(before)


def test_a_reference_kl_starts_at_zero_and_grows_as_the_adapter_moves(tmp_path, word_tokenizer, tiny_base, tiny_records):
    recipe = pg_recipe(tmp_path, word_tokenizer, tiny_base)
    trainer = rl.RLTrainer(recipe, backend_for("torch:cpu"), records_dir=tiny_records, kl_beta=0.04)
    rows = rows_for(trainer)
    first = trainer.step(rl.RoundRows(rows, {}), lr=5e-3)
    assert first["kl"] == pytest.approx(0.0, abs=1e-7)  # a fresh adapter is the base
    for _ in range(2):
        for r in rows:
            r.sampler_logprobs = own_logprobs(trainer, r.ids, r.sampled)
        last = trainer.step(rl.RoundRows(rows, {}), lr=5e-3)
    assert last["kl"] > 0


def test_a_kl_against_the_start_adapter_holds_the_run_there_not_at_the_base(tmp_path, word_tokenizer, tiny_base,
                                                                           tiny_records):
    """A run that continues a trained adapter: against "start" the KL is zero in round 0 and grows only as this run
    moves; against the base (the negative control) the same start is already far from its reference."""
    recipe = pg_recipe(tmp_path, word_tokenizer, tiny_base)
    first = rl.RLTrainer(recipe, backend_for("torch:cpu"), records_dir=tiny_records)
    for _ in range(3):
        first.step(rl.RoundRows(rows_for(first), {}), lr=5e-3)
    first.save(tmp_path / "start")

    base = rl.RLTrainer(recipe, backend_for("torch:cpu"), records_dir=tiny_records, init_adapter=tmp_path / "start",
                        kl_beta=0.04)
    assert base.session.run.reference_start is None
    assert base.step(rl.RoundRows(rows_for(base), {}), lr=5e-3)["kl"] > 1e-6

    trainer = rl.RLTrainer(recipe, backend_for("torch:cpu"), records_dir=tiny_records,
                           init_adapter=tmp_path / "start", kl_beta=0.04, kl_against="start")
    want = lora_state(trainer)
    assert all(torch.equal(trainer.session.run.reference_start[n], w) for n, w in want.items())
    rows = rows_for(trainer)
    assert trainer.step(rl.RoundRows(rows, {}), lr=5e-3)["kl"] == 0.0
    for r in rows:
        r.sampler_logprobs = own_logprobs(trainer, r.ids, r.sampled)
    assert trainer.step(rl.RoundRows(rows, {}), lr=5e-3)["kl"] > 0
    assert all(torch.equal(trainer.session.run.reference_start[n], w) for n, w in want.items())  # frozen there


def test_after_a_warm_start_the_reference_is_held_at_round_zero(tmp_path, word_tokenizer, tiny_base, tiny_records):
    recipe = pg_recipe(tmp_path, word_tokenizer, tiny_base)
    trainer = rl.RLTrainer(recipe, backend_for("torch:cpu"), records_dir=tiny_records, kl_beta=0.04,
                           kl_against="start")
    rows = rows_for(trainer, n=8, adv=0.0)
    trainer.sft(rl.RoundRows(rows, {}), lr=5e-3, epochs=2, rows_per_step=4)
    for r in rows:
        r.sampler_logprobs = own_logprobs(trainer, r.ids, r.sampled)
    assert trainer.step(rl.RoundRows(rows_for(trainer), {}), lr=0.0)["kl"] > 0  # still the pre-warm adapter
    trainer.hold_reference_here()
    want = lora_state(trainer)
    assert all(torch.equal(trainer.session.run.reference_start[n], w) for n, w in want.items())
    assert trainer.step(rl.RoundRows(rows_for(trainer), {}), lr=5e-3)["kl"] == 0.0
    base = rl.RLTrainer(recipe, backend_for("torch:cpu"), records_dir=tiny_records, kl_beta=0.04)
    none = rl.RLTrainer(recipe, backend_for("torch:cpu"), records_dir=tiny_records)
    for other in (base, none):
        with pytest.raises(ValueError, match="not against the start"):
            other.hold_reference_here()


def test_without_a_kl_beta_the_step_reports_no_kl_and_a_bad_beta_is_refused(tmp_path, word_tokenizer, tiny_base,
                                                                           tiny_records):
    recipe = pg_recipe(tmp_path, word_tokenizer, tiny_base)
    trainer = rl.RLTrainer(recipe, backend_for("torch:cpu"), records_dir=tiny_records)
    assert "kl" not in trainer.step(rl.RoundRows(rows_for(trainer), {}), lr=5e-3)
    for bad in (-0.1, float("nan"), True):
        with pytest.raises(ValueError):
            rl.RLTrainer(recipe, backend_for("torch:cpu"), records_dir=tiny_records, kl_beta=bad)


def test_the_ppo_form_stops_a_favoured_clipped_token_and_trains_the_other_side(tmp_path, word_tokenizer, tiny_base,
                                                                               tiny_records):
    """Records 1 nat low make every ratio e (above 1.28). With A > 0 the clipped term is the smaller: no gradient,
    all weight counted as masked, the adapter unchanged. With A < 0 the unclipped term is the smaller: it trains."""
    recipe = pg_recipe(tmp_path, word_tokenizer, tiny_base)
    for adv, trains in ((0.5, False), (-0.5, True)):
        trainer = rl.RLTrainer(recipe, backend_for("torch:cpu"), records_dir=tiny_records, pg_form="ppo",
                               pg_band=(0.8, 1.28))
        rows = rows_for(trainer, n=2, adv=adv)
        for r in rows:
            r.sampler_logprobs = [lp - 1.0 for lp in r.sampler_logprobs]
        before = lora_state(trainer)
        out = trainer.step(rl.RoundRows(rows, {}), lr=1e-2)
        moved = any(not torch.equal(before[n], p) for n, p in lora_state(trainer).items())
        assert moved is trains and out["masked_share"] == (0.0 if trains else 1.0)


def test_the_ppo_form_needs_its_band_and_an_unknown_form_is_refused(tmp_path, word_tokenizer, tiny_base, tiny_records):
    recipe = pg_recipe(tmp_path, word_tokenizer, tiny_base)
    with pytest.raises(ValueError, match="needs pg_band"):
        rl.RLTrainer(recipe, backend_for("torch:cpu"), records_dir=tiny_records, pg_form="ppo")
    with pytest.raises(ValueError, match="form must be one of"):
        rl.RLTrainer(recipe, backend_for("torch:cpu"), records_dir=tiny_records, pg_form="clip", pg_band=(0.8, 1.2))


def test_the_tis_form_trains_a_skewed_round_at_the_cap_where_the_masked_form_drops_it(tmp_path, word_tokenizer,
                                                                                     tiny_base, tiny_records):
    """Records 1 nat low make every weight e, past the cap 2: the tis form trains every token at the cap, and the
    whole step's tokens are reported as truncated. The masked form drops them all (above)."""
    recipe = pg_recipe(tmp_path, word_tokenizer, tiny_base)
    trainer = rl.RLTrainer(recipe, backend_for("torch:cpu"), records_dir=tiny_records, pg_form="tis", pg_cap=2.0)
    rows = rows_for(trainer, n=2, adv=0.5)
    for r in rows:
        r.sampler_logprobs = [lp - 1.0 for lp in r.sampler_logprobs]
    before = lora_state(trainer)
    out = trainer.step(rl.RoundRows(rows, {}), lr=1e-2)
    assert any(not torch.equal(before[n], p) for n, p in lora_state(trainer).items())
    assert out["masked_share"] == 0.0 and out["mismatch"]["truncated_share"] == 1.0
    assert out["mismatch"]["delta_mean"] == pytest.approx(1.0, abs=1e-4) and "gate" not in out


def test_a_gated_round_on_policy_passes_and_tightens_the_gate_to_its_own_measure(trainer):
    """On-policy rows (the trainer's own log-probabilities) measure d = 0: the round passes, and the gate's bounds
    drop to 3 x their floors, once; the next round is held to them."""
    trainer.gate = rl.ks.MismatchGate()
    out = trainer.step(rl.RoundRows(rows_for(trainer), {}), lr=1e-3)
    assert out["mismatch"]["tokens"] == 36 and out["gate"]["ratio"] == 0.025  # 6 rows of 6 sampled tokens
    assert out["gate_calibrated"] == {"ratio": pytest.approx(0.015), "kl": pytest.approx(0.015),
                                      "std": pytest.approx(0.24), "truncated": 0.05, "multiple": None,
                                      "floors": (0.005, 0.005, 0.08)}
    assert trainer.gate.multiple is None
    out = trainer.step(rl.RoundRows(rows_for(trainer, seed=1), {}), lr=1e-3)
    assert "gate_calibrated" not in out and out["gate"]["ratio"] == pytest.approx(0.015)


def test_a_gated_round_off_policy_is_refused_and_nothing_moves(trainer):
    """Records 0.1 nat low (a sampler serving other weights): mean ratio e^0.1, past 0.025. The round raises before
    its update: the adapter, the optimizer state and the step count are as they were, and the gate is not tightened."""
    from kilearn import loop

    trainer.gate = rl.ks.MismatchGate()
    rows = rows_for(trainer)
    for r in rows:
        r.sampler_logprobs = [lp - 0.1 for lp in r.sampler_logprobs]
    before = lora_state(trainer)
    with pytest.raises(loop.MismatchRefused, match="refused before its update") as refused:
        trainer.step(rl.RoundRows(rows, {}), lr=1e-2)
    assert refused.value.mismatch["pg"]["delta_mean"] == pytest.approx(0.1, abs=1e-4)
    assert all(torch.equal(before[n], p) for n, p in lora_state(trainer).items())
    assert trainer.steps == 0 and trainer.session.run.next_step == 0 and not trainer.session.optimizer.state
    assert trainer.gate == rl.ks.MismatchGate()


def test_a_round_made_part_by_part_is_the_step_on_its_rows_to_rounding(pg_kind, tmp_path, word_tokenizer, tiny_base,
                                                                        tiny_records):
    """RLTrainer.begin: a round's rows added a part at a time and the update made at the end, against RLTrainer.step
    on the same rows from the same start: the same record but for its timings and passes (rows are packed within each
    part), its loss, gradient norm and mismatch to rounding, and the adapter moved alike."""
    made = {}
    for streamed in (True, False):
        (tmp_path / str(streamed)).mkdir()
        trainer = rl.RLTrainer(pg_recipe(tmp_path / str(streamed), word_tokenizer, tiny_base),
                               backend_for("torch:cpu"), records_dir=tiny_records)
        trainer.gate = rl.ks.MismatchGate()
        rows = rows_for(trainer)
        if streamed:
            update = trainer.begin()
            assert isinstance(update, rl.RoundUpdate)
            for part in (rows[:2], rows[2:3], rows[3:]):
                update.add(part)
            out = update.finish(lr=1e-2, counts={"calls": 6})
        else:
            out = trainer.step(rl.RoundRows(rows, {"calls": 6}), lr=1e-2)
        made[streamed] = out, lora_state(trainer)
    (parts, moved), (whole, moved_whole) = made[True], made[False]
    assert parts["parts"] == 3 and parts["streamed"] is True and parts["forward_passes"] >= whole["forward_passes"]
    rounding = {"loss", "grad_norm", "mismatch", "gate_calibrated", "seconds", "memory", "forward_passes", "parts",
                "streamed"}
    same = {k: v for k, v in whole.items() if k not in rounding}
    assert {k: v for k, v in parts.items() if k not in rounding} == same
    assert parts["loss"] == pytest.approx(whole["loss"], rel=1e-5, abs=1e-7)  # here 0 by symmetry, to rounding
    assert parts["grad_norm"] == pytest.approx(whole["grad_norm"], rel=1e-5)
    assert parts["mismatch"].keys() == whole["mismatch"].keys()
    for key, value in whole["mismatch"].items():  # on-policy, all rounding (None where the form makes none)
        assert parts["mismatch"][key] == (value if value is None else pytest.approx(value, rel=1e-5, abs=1e-6)), key
    for n, p in moved_whole.items():
        torch.testing.assert_close(moved[n], p, rtol=0, atol=1e-5, msg=n)


def test_a_gated_round_made_part_by_part_and_refused_moves_nothing(trainer):
    from kilearn import loop

    trainer.gate = rl.ks.MismatchGate()
    rows = rows_for(trainer)
    for r in rows:
        r.sampler_logprobs = [lp - 0.1 for lp in r.sampler_logprobs]
    before = lora_state(trainer)
    update = trainer.begin()
    for part in (rows[:3], rows[3:]):
        update.add(part)
    with pytest.raises(loop.MismatchRefused, match="refused before its update"):
        update.finish(lr=1e-2)
    assert all(torch.equal(before[n], p) for n, p in lora_state(trainer).items())
    assert trainer.steps == 0 and trainer.session.run.next_step == 0 and not trainer.session.optimizer.state
    with pytest.raises(ValueError, match="finished or discarded"):
        update.add(rows[:1])


def test_a_round_made_part_by_part_counts_the_rows_over_seq_len_it_leaves_out(trainer):
    rows = rows_for(trainer, n=4)
    long = rl.Row(list(range(4, 74)), [False] * 60 + [True] * 10, [-1.0] * 10, "t", 0.0, 9, 0.5)  # 70 > seq_len 64
    update = trainer.begin()
    update.add([*rows[:2], long])
    update.add(rows[2:])
    out = update.finish(lr=1e-2)
    assert out["rows_too_long"] == 1 and out["longest_row"] == 70 and out["parts"] == 2


def test_a_trainer_that_cannot_make_a_round_part_by_part_steps_on_its_whole_rows(pg_kind, tmp_path, word_tokenizer,
                                                                                  tiny_base, tiny_records):
    """Constant aggregation divides by every position, weighed or not: its round is held and stepped at the end
    (WholeRound), the same bytes as RLTrainer.step."""
    moved = []
    for held in (True, False):
        (tmp_path / str(held)).mkdir()
        trainer = rl.RLTrainer(pg_recipe(tmp_path / str(held), word_tokenizer, tiny_base), backend_for("torch:cpu"),
                               records_dir=tiny_records, aggregation="constant")
        rows = rows_for(trainer)
        if held:
            update = trainer.begin()
            assert isinstance(update, rl.WholeRound)
            for part in (rows[:2], rows[2:]):
                update.add(part)
            out = update.finish(lr=1e-2)
            assert out["parts"] == 2 and out["streamed"] is False
        else:
            trainer.step(rl.RoundRows(rows, {}), lr=1e-2)
        moved.append(lora_state(trainer))
    assert all(torch.equal(moved[0][n], moved[1][n]) for n in moved[0])


def test_the_tis_form_needs_its_cap_and_a_gate_is_a_mismatch_gate(tmp_path, word_tokenizer, tiny_base, tiny_records):
    recipe = pg_recipe(tmp_path, word_tokenizer, tiny_base)
    with pytest.raises(ValueError, match="needs pg_cap"):
        rl.RLTrainer(recipe, backend_for("torch:cpu"), records_dir=tiny_records, pg_form="tis")
    with pytest.raises(ValueError, match="the masked form has none"):
        rl.RLTrainer(recipe, backend_for("torch:cpu"), records_dir=tiny_records, pg_cap=2.0)
    with pytest.raises(ValueError, match="MismatchGate or None"):
        rl.RLTrainer(recipe, backend_for("torch:cpu"), records_dir=tiny_records, gate={"ratio": 0.025})


def _routed_row(n, layers=2, k=2, seed=0, adv=0.5):
    """A row of n tokens whose sampler recorded its experts at the n - 1 positions it ran forward."""
    g = torch.Generator().manual_seed(seed)
    routing = torch.stack([torch.randperm(8, generator=g)[:k] for _ in range((n - 1) * layers)]).view(n - 1, layers, k)
    return rl.Row(list(range(1, n + 1)), [False] + [True] * (n - 1), [-0.1] * (n - 1), "t", 0.0, seed, adv,
                  routing=routing)


def test_collate_carries_each_rows_routing_at_the_positions_it_ran_forward():
    from kilearn.routing import ROUTED

    long, short = _routed_row(5, seed=1), _routed_row(3, seed=2)
    b = rl.collate([long, short])
    routed = b.fields[ROUTED]
    assert routed.shape == (2, 4, 2, 2) and routed.dtype == torch.int32 and b.input_ids.shape == (2, 4)
    assert torch.equal(routed[0], long.routing.to(torch.int32))
    assert torch.equal(routed[1, :2], short.routing.to(torch.int32)) and bool((routed[1, 2:] == -1).all())
    assert ROUTED not in rl.collate([rl.Row([1, 2, 3], [False, True, True], [-0.1, -0.1], "t", 0.0, 0, 0.5)]).fields


def test_routing_is_replayed_on_every_row_of_a_step_or_on_none():
    plain = rl.Row([1, 2, 3, 4], [False, True, True, True], [-0.1] * 3, "t", 0.0, 9, 0.5)
    with pytest.raises(ValueError, match="all carry the sampler's routing or none"):
        rl.collate([_routed_row(4), plain])
    with pytest.raises(ValueError, match="all carry the sampler's routing or none"):  # even in separate passes
        rl.pack([_routed_row(10), plain], positions=10)
    unrouted_without_signal = rl.Row([1, 2, 3, 4], [False, True, True, True], [-0.1] * 3, "t", 0.0, 9, 0.0)
    assert len(rl.pack([_routed_row(10), unrouted_without_signal], positions=10)) == 1  # dropped before the check


@pytest.mark.parametrize("routing, match", [
    (torch.zeros(4, 2, 2, dtype=torch.long), "over its 3 forwarded positions"),  # one per token, not per forward
    (torch.zeros(3, 2, 2), "an integer"),
    (torch.zeros(3, 4, dtype=torch.long), "an integer"),
])
def test_a_rows_routing_covers_exactly_its_forwarded_positions(routing, match):
    row = rl.Row([1, 2, 3, 4], [False, True, True, True], [-0.1] * 3, "t", 0.0, 0, 0.5, routing=routing)
    with pytest.raises(ValueError, match=match):
        rl.collate([row])
    with pytest.raises(ValueError, match="share one"):
        rl.collate([_routed_row(4, layers=2), _routed_row(4, layers=3)])


def test_the_trainer_reports_the_routing_its_step_replayed(trainer, monkeypatch):
    from kilearn import loop

    replayed = {"positions": 40, "differ": 0.125}
    monkeypatch.setattr(trainer.backend, "step", lambda *a, **k: loop.StepMetrics(
        step=0, loss={"pg": 0.0}, weight={"pg": 1.0}, grad_norm=0.0, routing=replayed))
    assert trainer.step(rl.RoundRows(rows_for(trainer)), lr=1e-3)["routing"] == replayed
    monkeypatch.setattr(trainer.backend, "step", lambda *a, **k: loop.StepMetrics(
        step=0, loss={"pg": 0.0}, weight={"pg": 1.0}, grad_norm=0.0))
    assert "routing" not in trainer.step(rl.RoundRows(rows_for(trainer)), lr=1e-3)


@pytest.fixture
def qwen4_trainer(tmp_path, word_tokenizer):
    """The tiny Qwen 4 (kilearn's shrunk release: 4 layers of 8 experts, 2 chosen a position) as an fp32 base, trained
    with activation checkpointing as a real run is."""
    from kilearn import checkpoint as ck
    from kilearn import model as km
    from kilearn import onboard
    from kilearn.cli import onboard as script
    from kilearn.codec import Codec

    (tmp_path / "release").mkdir()
    checkpoint = script.write_shrunk("qwen4-35b-a3b", tmp_path / "release")
    _, _, config, _, _ = onboard.resolve(checkpoint)
    model = km.build(config)
    tensors, _ = onboard.transform(onboard.read_hf(checkpoint), onboard.DECLARATIONS["Qwen4ExpForCausalLM"],
                                   config.model_type)
    state = km.stored_state(model)
    km.load_state_strict(model, {n: t.to(state[n].dtype) for n, t in tensors.items()})
    (tmp_path / "base").mkdir()
    ck.save(model.float(), tmp_path / "base" / "artifact", precision="fp32", codec=Codec.load(word_tokenizer).identity)
    recipe = adapter_recipe(tmp_path, word_tokenizer, signals=[{"kind": "pg"}], base=str(tmp_path / "base" / "artifact"),
                            precision="fp32", base_dtype="fp32", activation_checkpointing=True,
                            batch={"rows": 4, "micro_batches": 1, "seq_len": 64, "positions": 256})
    # admitted by kilearn's own Qwen 4 support records (the tests' tiny records cover only their tiny model)
    return rl.RLTrainer(recipe, backend_for("torch:cpu"), records_dir=Path(onboard.__file__).parent / "support")


def sampled_with(trainer, shift=0, n=6, seed=0):
    """Rows a sampler wrote that ran the trainer's own model, on its own experts (shift 0) or every recorded choice
    moved by `shift` (mod 8): its routing and its log-probabilities under that routing."""
    from kilearn import routing as kr

    model = trainer.loaded.model
    rng = random.Random(seed)
    out = []
    for i in range(n):
        ids = [rng.randrange(4, 200) for _ in range(12)]
        sampled = [False] * 6 + [True] * 6
        x = torch.tensor([ids[:-1]])
        calls = []
        with torch.no_grad():
            with kr.capture(model, calls, rows=1):
                model(input_ids=x)
            routing = (calls[0][0] + shift) % 8
            with kr.replay(model, routing[None]):
                lp = torch.log_softmax(model(input_ids=x).logits.float()[0], -1)
        out.append(rl.Row(ids, sampled, [float(lp[t - 1, ids[t]]) for t in range(12) if sampled[t]], "t", 0.0, i,
                          0.5 if i % 2 == 0 else -0.5, routing=routing))
    return out


def test_a_qwen4_round_on_its_own_routing_replays_every_position_and_differs_nowhere(qwen4_trainer):
    rows = sampled_with(qwen4_trainer)
    gap = qwen4_trainer.gap(rl.RoundRows(rows))
    out = qwen4_trainer.step(rl.RoundRows(rows), lr=1e-3)
    assert gap["mean_abs_row_gap"] < 1e-5
    assert out["routing"] == {"positions": 6 * 11 * 4, "differ": 0.0}  # the policy's forward, counted once
    assert abs(out["mismatch"]["delta_mean"]) < 1e-5


def test_replay_closes_the_gap_to_a_sampler_that_ran_other_experts(qwen4_trainer):
    """The sampler chose other experts everywhere. Replayed, the trainer scores its tokens as it did (to rounding);
    left to choose its own, it is another computation and the gap opens."""
    rows = sampled_with(qwen4_trainer, shift=3)
    unrouted = [dataclasses.replace(r, routing=None) for r in rows]
    replayed, own = qwen4_trainer.gap(rl.RoundRows(rows)), qwen4_trainer.gap(rl.RoundRows(unrouted))
    # 3e-7 replayed against 3e-4 left to choose (this tiny model's small weights keep both small)
    assert replayed["mean_abs_row_gap"] < 1e-5 and own["mean_abs_row_gap"] > 100 * max(replayed["mean_abs_row_gap"],
                                                                                         1e-6)
    out = qwen4_trainer.step(rl.RoundRows(rows), lr=1e-3)
    assert out["routing"]["positions"] == 6 * 11 * 4 and out["routing"]["differ"] >= 0.25  # layer 0 at least
    assert abs(out["mismatch"]["delta_mean"]) < 1e-5


def test_scoring_a_round_refuses_a_recording_the_model_cannot_replay(qwen4_trainer):
    rows = sampled_with(qwen4_trainer, n=2)
    rows[1].routing[3, 2, 1] = rows[1].routing[3, 2, 0]  # one position names an expert twice
    with pytest.raises(ValueError, match="an expert twice"):
        qwen4_trainer.gap(rl.RoundRows(rows))


# --- two replicas (kilearn_run.device.replicated): a round made part by part, each part's passes shared out over the
# replicas and their shares summed at the update. Two CPU replicas over gloo stand in for two GPUs over NCCL.

TWO_A_PASS = {"rows": 4, "micro_batches": 1, "seq_len": 16, "positions": 24}  # 12-token rows: two a pass


def grads_of(trainer):
    """The gradient the last update was given (replica 0's: every replica is given the same)."""
    return {n: p.grad.detach().clone() for n, p in trainer.loaded.model.named_parameters() if p.grad is not None}


def close_to(got, want, rel=1e-5):
    """Two updates' records the same but for rounding: counts and weights equal, losses, the gradient norm and the
    mismatch to `rel` (or 1e-6 absolute, where an on-policy value is rounding around 0)."""
    rounding = {"loss", "grad_norm", "mismatch", "gate_calibrated", "seconds", "memory", "forward_passes", "parts",
                "streamed", "kl"}
    assert {k: v for k, v in got.items() if k not in rounding} == {k: v for k, v in want.items() if k not in rounding}
    assert got["loss"] == pytest.approx(want["loss"], rel=rel, abs=1e-7)
    # The mean KL is ~2e-5 here, a difference of near-equal float32 log-probabilities: a round that starts from
    # parameters equal to rounding measures it to ~1e-3 relative (from equal parameters, to the bit).
    assert got.get("kl") == (None if want.get("kl") is None else pytest.approx(want["kl"], rel=rel, abs=1e-7))
    assert got["grad_norm"] == pytest.approx(want["grad_norm"], rel=rel)
    if want.get("mismatch") is None:  # the replicated step measures none
        return
    assert got["mismatch"].keys() == want["mismatch"].keys()
    for key, value in want["mismatch"].items():
        assert got["mismatch"][key] == (value if value is None else pytest.approx(value, rel=rel, abs=1e-6)), key


def same_gradient(got, want):
    assert got and got.keys() == want.keys()
    for n, g in want.items():
        torch.testing.assert_close(got[n], g, rtol=1e-4, atol=1e-6 * float(g.abs().max()) + 1e-12, msg=n)


@pytest.mark.slow
def test_two_replicas_make_a_round_part_by_part_as_their_whole_round_step(pg_kind, tmp_path, word_tokenizer,
                                                                          tiny_base, tiny_records):
    """A round's rows added a part at a time on two replicas (each part's passes shared out, the shares summed at
    the end) against the replicated step on all of them: the gradient each update is given within 1e-4, the record
    to rounding, every replica holding the same adapter."""
    from kilearn_run.device.replicated import ReplicatedBackend

    made = {}
    for streamed in (True, False):
        (tmp_path / str(streamed)).mkdir()
        backend = ReplicatedBackend(["cpu", "cpu"])
        try:
            trainer = rl.RLTrainer(pg_recipe(tmp_path / str(streamed), word_tokenizer, tiny_base, batch=TWO_A_PASS),
                                   backend, records_dir=tiny_records)
            rows = rows_for(trainer, n=8)
            if streamed:
                update = trainer.begin()
                assert isinstance(update, rl.RoundUpdate)
                for part in (rows[:3], rows[3:4], rows[4:]):
                    update.add(part)
                out = update.finish(lr=1e-2)
            else:
                out = trainer.step(rl.RoundRows(rows, {}), lr=1e-2)
            made[streamed] = out, grads_of(trainer), lora_state(trainer)
            backend.fingerprints(trainer.session)  # every replica holds replica 0's adapter
        finally:
            backend.close()
    (parts, g_parts, moved), (whole, g_whole, moved_whole) = made[True], made[False]
    assert parts["streamed"] is True and parts["parts"] == 3 and parts["forward_passes"] == 5  # 2 + 1 + 2 passes
    assert whole["forward_passes"] == 4
    assert whole["mismatch"] is None and parts["mismatch"]["tokens"] > 0  # the replicated step measures none
    close_to(parts, whole)
    same_gradient(g_parts, g_whole)
    for n, p in moved_whole.items():
        torch.testing.assert_close(moved[n], p, rtol=0, atol=1e-5, msg=n)


@pytest.mark.slow
def test_two_replicas_make_the_rounds_one_process_makes_with_a_kl_a_gate_and_a_start_adapter(
        pg_kind, tmp_path, word_tokenizer, tiny_base, tiny_records):
    """What a run on two cards trains: a policy gradient (tis) and a KL against the start, the mismatch gate, from a
    saved adapter. The replicated step refuses the first two (one signal, no gate); a round made part by part takes
    them. Two rounds on two replicas against the same rounds on one process: the same rows, the gradient within 1e-4,
    the records to rounding, the KL training in the second round (each replica holds the start as its reference)."""
    from kilearn_run.device.replicated import ReplicatedBackend

    recipe = pg_recipe(tmp_path, word_tokenizer, tiny_base, batch=TWO_A_PASS)
    first = rl.RLTrainer(recipe, backend_for("torch:cpu"), records_dir=tiny_records)
    first.step(rl.RoundRows(rows_for(first), {}), lr=5e-3)  # a start away from the fresh adapter
    first.save(tmp_path / "start")
    options = dict(records_dir=tiny_records, init_adapter=tmp_path / "start", kl_beta=0.04, kl_against="start",
                   pg_form="tis", pg_cap=2.0, gate=rl.ks.MismatchGate())
    backend = ReplicatedBackend(["cpu", "cpu"])
    try:
        one = rl.RLTrainer(recipe, backend_for("torch:cpu"), **options)
        two = rl.RLTrainer(recipe, backend, **options)
        backend.fingerprints(two.session)
        assert all(torch.equal(p, lora_state(one)[n]) for n, p in lora_state(two).items())
        for r in range(2):
            rows = rows_for(one, n=8, seed=r)
            for i, row in enumerate(rows):  # a sampler a little off the trainer, so the mismatch measures something
                row.sampler_logprobs = [lp - 0.01 * ((i + j) % 3) for j, lp in enumerate(row.sampler_logprobs)]
            outs, grads = [], []
            for trainer in (one, two):
                update = trainer.begin()
                assert isinstance(update, rl.RoundUpdate)
                for part in (rows[:3], rows[3:5], rows[5:]):
                    update.add([dataclasses.replace(row) for row in part])
                outs.append(update.finish(lr=1e-2))
                grads.append(grads_of(trainer))
            close_to(outs[1], outs[0])
            same_gradient(grads[1], grads[0])
            assert outs[1]["mismatch"]["tokens"] == outs[0]["mismatch"]["tokens"] > 0
            if r == 1:
                assert outs[1]["kl"] > 1e-6  # the adapter left its start: the KL trains on both replicas
            backend.fingerprints(two.session)
        for n, p in lora_state(one).items():
            torch.testing.assert_close(lora_state(two)[n], p, rtol=0, atol=1e-5, msg=n)
    finally:
        backend.close()


@pytest.mark.slow
def test_on_two_replicas_a_refused_round_and_a_replica_that_fails_midway_move_nothing(
        pg_kind, tmp_path, word_tokenizer, tiny_base, tiny_records):
    """The gate refuses on every replica together (the mismatch is the sum of their shares), nothing moved on any;
    a replica that fails in its passes ends the step before the collective (no replica is left waiting for a peer),
    and the next round trains."""
    from kilearn import loop
    from kilearn_run.device.replicated import ReplicaError, ReplicatedBackend

    backend = ReplicatedBackend(["cpu", "cpu"])
    try:
        trainer = rl.RLTrainer(pg_recipe(tmp_path, word_tokenizer, tiny_base, batch=TWO_A_PASS), backend,
                               records_dir=tiny_records, gate=rl.ks.MismatchGate())
        before, start = lora_state(trainer), backend.fingerprints(trainer.session)
        rows = rows_for(trainer, n=8)
        off = [dataclasses.replace(r, sampler_logprobs=[lp - 0.1 for lp in r.sampler_logprobs]) for r in rows]
        update = trainer.begin()
        for part in (off[:3], off[3:]):
            update.add(part)
        with pytest.raises(loop.MismatchRefused, match="refused before its update"):
            update.finish(lr=1e-2)
        assert backend.fingerprints(trainer.session) == start and trainer.steps == 0
        assert all(torch.equal(before[n], p) for n, p in lora_state(trainer).items())

        update = trainer.begin()
        good, bad = rl.collate(rows[:2]), rl.collate(rows[2:3])
        bad = rl.ks.Batch(bad.input_ids, bad.labels, bad.loss_mask, {rl.SLP: bad.fields[rl.SLP]})  # no advantages
        with pytest.raises(ReplicaError, match="replica 1"):  # the smaller pass goes to replica 1
            backend.accumulate(trainer.session, update.partial, [good, bad])
        with pytest.raises(ValueError, match="not the one the replicas hold"):
            backend.finish(trainer.session, update.partial, lr=1e-2)
        update.discard()
        assert backend.fingerprints(trainer.session) == start

        update = trainer.begin()
        update.add(rows)
        out = update.finish(lr=1e-2)
        assert out["streamed"] and backend.fingerprints(trainer.session) != start
    finally:
        backend.close()


def _imported(path: Path) -> set[str]:
    """Every module a file imports, at its top or inside a function, and each `from` import's module.name."""
    import ast

    named: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom):
            named |= {node.module or ""} | {f"{node.module}.{a.name}" for a in node.names}
        elif isinstance(node, ast.Import):
            named |= {a.name for a in node.names}
    return named


def test_the_rl_trainer_builds_on_the_train_state_not_on_the_sft_runner():
    """The RL trainer (kilearn_run.rl.trainer) writes the train state the runner writes (kilearn_run.run.state) and
    imports nothing of the SFT runner that drives a recipe (kilearn_run.run.runner), at its top or inside a function;
    nor does any other RL module, or the re-exports left at kilearn_run.stages. The other way round, nothing in
    kilearn_run.run imports RL: the adapter a run resumes from is loaded by kilearn_run.run.state."""
    import kilearn_run.rl
    import kilearn_run.run
    import kilearn_run.stages

    rl_files = [p for package in (kilearn_run.rl, kilearn_run.stages)
                for p in sorted(Path(package.__file__).parent.glob("*.py"))]
    found = {f"{p.parent.name}/{p.name}" for p in rl_files}
    assert {"rl/trainer.py", "rl/rows.py", "stages/rollout.py", "stages/rows.py"} <= found  # the globs found them
    for path in rl_files:
        assert "kilearn_run.run.runner" not in _imported(path), f"{path.name} imports the runner"
    run_files = sorted(Path(kilearn_run.run.__file__).parent.glob("*.py"))
    assert "runner.py" in [p.name for p in run_files]
    for path in run_files:
        rl = sorted(n for n in _imported(path) if n.startswith(("kilearn_run.rl", "kilearn_run.stages")))
        assert not rl, f"run/{path.name} imports {rl}"


def test_the_old_stages_paths_import_the_same_objects_as_rl():
    """The trainer and the rows moved from kilearn_run.stages to kilearn_run.rl. The old modules stay, as re-exports
    (not aliases of the new modules), of every name their __all__ listed, as the same objects: code and type checks
    written against the old paths still work."""
    from kilearn_run.rl import rows, trainer
    from kilearn_run.run import state
    from kilearn_run.stages import rollout as old_rollout
    from kilearn_run.stages import rows as old_rows

    for name in ("RLTrainer", "RoundUpdate", "WholeRound", "load_init_adapter", "Row", "RoundRows"):
        assert getattr(old_rollout, name) is getattr(trainer, name), name
    assert trainer.Row is rows.Row and trainer.RoundRows is rows.RoundRows
    assert trainer.load_init_adapter is state.load_init_adapter
    assert old_rollout.__all__ == ["ADV", "RLTrainer", "RoundRows", "RoundUpdate", "Row", "SLP", "WholeRound",
                                   "collate", "load_init_adapter", "pack"]
    assert old_rows.__all__ == ["COUNTS", "RoundRows", "Row", "episode_rows"]
    for old, new in ((old_rollout, trainer), (old_rows, rows)):
        assert old is not new and old.__name__.startswith("kilearn_run.stages.")
        assert [n for n in old.__all__ if getattr(old, n) is not getattr(new, n)] == []
