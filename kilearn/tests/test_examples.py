"""T0: the adapter examples run, and each still shows what its docstring says it shows."""

from pathlib import Path

import pytest


from kilearn.examples.adapters import bank
from kilearn.examples.adapters import eval_controls
from kilearn.examples.adapters import field_dropout
from kilearn.examples.adapters import lora_rl
from kilearn.examples.adapters import lora_sft
from kilearn.examples.adapters import warm_start

pytestmark = pytest.mark.t0


def test_lora_sft_learns_the_task_and_replay_protects_locality(tmp_path):
    with_replay = lora_sft.main(tmp_path / "replay", replay=0.25)
    without = lora_sft.main(tmp_path / "none", replay=0.0)
    for r in (with_replay, without):
        assert r["adapter_task"] < r["base_task"] - 0.1
        assert r["fingerprint_moved_by"] > 1e-3  # the tracer: an applied adapter moves the fingerprint
    assert with_replay["adapter_locality"] < with_replay["base_locality"] + 0.1
    assert without["adapter_locality"] > without["base_locality"] + 1.0  # the damage replay prevents


def test_bank_trains_each_person_and_exports_one_as_an_ordinary_adapter(tmp_path):
    r = bank.main(tmp_path)
    assert r["person3_after_served"] < r["person3_before"] - 0.2
    assert r["person1_task_under_person3"] < r["person1_task_base"] + 0.5


def test_lora_rl_and_opd_lift_the_reward_and_shuffled_rewards_do_not(tmp_path):
    r = lora_rl.main(tmp_path)
    assert r["rl_after"] > r["rl_before"] + 0.3
    assert r["rl_shuffled_after"] < r["rl_before"] + 0.1
    assert r["opd_after"] > r["opd_before"] + 0.3


def test_warm_start_runs_and_records_the_shared_adapter(tmp_path):
    r = warm_start.main(tmp_path)
    assert len(r["shared_digest"]) == 12
    assert {"cold_task_after_20_steps", "warm_task_after_20_steps"} <= r.keys()


def test_the_eval_gate_allows_the_good_adapter_and_denies_the_damaging_one(tmp_path):
    r = eval_controls.main(tmp_path)
    assert r["task"]["verdict"] == "allow"
    # 256 locality items resolve the predeclared .1 effect with room on every processor (64 did on x86-64 and not on
    # Apple silicon). The protocol is what it was; the experiment grew, which is the answer to "underpowered".
    locality = r["locality"]
    assert locality["verdict"] == "allow" and locality["reason"] == "within_margin"
    assert locality["n_pairs"] == 256 >= locality["min_pairs"] and locality["ci"][1] < locality["margin"]
    assert locality["mde"] <= locality["effect"] and locality["adequate_resolution"]
    # The same experiment asked to resolve a .001 effect cannot, and says so rather than "no regression".
    fine = r["locality_effect_0.001"]
    assert fine["verdict"] == "inconclusive" and fine["reason"] == "underpowered"
    assert fine["mde"] > fine["effect"] and not fine["adequate_resolution"] and fine["ci"] == locality["ci"]
    assert r["locality_no_replay"]["verdict"] == "deny"  # the negative control: the gate must catch it
    assert r["locality_no_replay"]["ci"][0] > r["locality_no_replay"]["margin"]


def test_field_dropout_is_deterministic_and_never_drops_the_format():
    r = field_dropout.main()
    assert r["deterministic"]
    assert r["presence"]["instruction"] == r["presence"]["output_format"] == 1.0
    for field in ("locale", "device", "date"):
        assert abs(r["presence"][field] - 0.5) < 0.03
    assert abs(r["all_absent"] - 0.125) < 0.02  # fields drop independently: the model also sees none of them
