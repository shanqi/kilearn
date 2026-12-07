"""T0: the adapter tutorial's scripts run, and each still shows what its docstring says."""

from pathlib import Path

import pytest


from kilearn.examples.adapter_tutorial import step1_sft
from kilearn.examples.adapter_tutorial import step2_evaluate
from kilearn.examples.adapter_tutorial import step3_grpo
from kilearn.examples.adapter_tutorial import step4_field_dropout

pytestmark = pytest.mark.t0


def test_step1_sft_learns_the_task_and_replay_protects_locality(tmp_path):
    with_replay = step1_sft.main(tmp_path / "replay", replay=0.25)
    without = step1_sft.main(tmp_path / "none", replay=0.0)
    for r in (with_replay, without):
        assert r["adapter_task"] < r["base_task"] - 0.2
        assert r["adapter_moved_logits_by"] > 1e-3
    assert with_replay["adapter_locality"] < with_replay["base_locality"] + 0.1
    assert without["adapter_locality"] > without["base_locality"] + 0.5


def test_step2_gate_allows_the_good_adapter_and_denies_the_damaging_one():
    r = step2_evaluate.main()
    assert r["task"]["verdict"] == r["locality"]["verdict"] == "allow"
    assert r["locality_no_replay"]["verdict"] == "deny"
    assert r["task_8_items"]["mde"] > 1.5 * r["task"]["mde"]  # fewer items, wider interval


def test_step3_grpo_learns_and_shuffled_rewards_do_not():
    r = step3_grpo.main()
    assert r["after"] > r["before"] + 0.3
    assert r["after_shuffled_rewards"] < r["before"] + 0.1


def test_step4_field_dropout_is_deterministic_and_independent():
    r = step4_field_dropout.main()
    assert r["deterministic"] and r["presence"]["output_format"] == 1.0
    assert abs(r["all_absent"] - 0.125) < 0.02
