"""Paired example gates require independent support and resolution before allowing a change."""

import math
import random
from statistics import NormalDist

import pytest
import torch

from kilearn.examples.adapters.eval_controls import gate as adapter_gate


pytestmark = pytest.mark.t0
GATES = (adapter_gate,)  # the tutorial re-exports this same function


def _noise(n=128):
    return torch.randn(n, dtype=torch.float64, generator=torch.Generator().manual_seed(712))


@pytest.mark.parametrize("gate", GATES)
def test_gate_requires_a_predeclared_effect(gate):
    with pytest.raises(TypeError, match="effect"):
        gate(_noise().float(), torch.zeros(128))


@pytest.mark.parametrize("gate", GATES)
def test_public_gates_allow_resolved_benefit_and_deny_clear_harm(gate):
    reference, noise = torch.zeros(128), _noise() * 0.1
    good = gate(noise - 0.4, reference, effect=0.1)
    bad = gate(noise + 0.4, reference, effect=0.001)
    assert good["verdict"] == "allow" and good["adequate_resolution"]
    assert bad["verdict"] == "deny" and not bad["adequate_resolution"]
    assert good["ci95"][1] < 0 < bad["ci95"][0]


@pytest.mark.parametrize("gate", GATES)
def test_significance_without_declared_resolution_cannot_allow(gate):
    candidate = _noise() * 0.1 - 0.4
    result = gate(candidate, torch.zeros_like(candidate), effect=0.001)
    assert result["ci95"][1] < 0  # this would have passed the old significance-only gate
    assert result["mde"] > result["effect"]
    assert result["verdict"] == "inconclusive" and result["reason"] == "underpowered"


@pytest.mark.parametrize("gate", GATES)
@pytest.mark.parametrize("n", [1, 2, 8, 29])
def test_tiny_even_extreme_samples_cannot_allow_or_deny(gate, n):
    for shift in (-100.0, 100.0):
        candidate = _noise(n) + shift
        result = gate(candidate, torch.zeros_like(candidate), effect=10.0)
        assert result["verdict"] == "inconclusive" and result["reason"] == "insufficient_pairs"
        assert result["ci"] is None


@pytest.mark.parametrize("gate", GATES)
@pytest.mark.parametrize("shift", [-1.0, 0.0, 1.0])
def test_constant_paired_differences_do_not_create_zero_uncertainty_evidence(gate, shift):
    reference = torch.arange(64, dtype=torch.float64)
    result = gate(reference + shift, reference, effect=0.1)
    assert result["verdict"] == "inconclusive" and result["reason"] == "degenerate_differences"
    assert result["mde"] is None and result["ci"] is None


@pytest.mark.parametrize("candidate,reference", [
    (torch.empty(0), torch.empty(0)), (torch.ones(4), torch.ones(3)),
    (torch.ones(32, 1), torch.ones(32)), (torch.tensor(1.0), torch.tensor(1.0)),
    (torch.full((32,), float("nan")), torch.ones(32)),
    (torch.ones(32), torch.full((32,), float("inf"))),
    (torch.ones(32, dtype=torch.bool), torch.ones(32)),
    (torch.ones(32, dtype=torch.complex64), torch.ones(32)),
    ([1.0] * 32, torch.ones(32)), (torch.ones(32, device="meta"), torch.ones(32)),
    (torch.full((32,), 1e308, dtype=torch.float64), torch.full((32,), -1e308, dtype=torch.float64)),
])
def test_invalid_pairs_are_rejected(candidate, reference):
    with pytest.raises(ValueError):
        adapter_gate(candidate, reference, effect=0.1)


@pytest.mark.parametrize("options", [
    {"effect": 0}, {"effect": -1}, {"effect": float("nan")}, {"effect": True}, {"effect": 10**1000},
    {"margin": float("inf")}, {"alpha": 0}, {"alpha": 0.5}, {"alpha": float("nan")},
    {"power": 0.5}, {"power": 1.0}, {"power": float("inf")},
    {"min_pairs": 2}, {"min_pairs": 30.5}, {"min_pairs": True},
    {"samples": 1}, {"samples": 0}, {"samples": 1000.5}, {"samples": True},
    {"alpha": 0.001, "samples": 2000}, {"seed": -1}, {"seed": 1.5}, {"seed": True}, {"seed": 2**63},
])
def test_invalid_protocol_options_are_rejected(options):
    with pytest.raises(ValueError):
        adapter_gate(_noise(), torch.zeros(128), **({"effect": 0.1} | options))


def test_mde_contains_power_and_does_not_shrink_with_bootstrap_draws():
    candidate = _noise() * 0.1 - 0.4
    reference = torch.zeros_like(candidate)
    short = adapter_gate(candidate, reference, effect=0.1, samples=1000)
    long = adapter_gate(candidate, reference, effect=0.1, samples=4000)
    stronger = adapter_gate(candidate, reference, effect=0.1, power=0.99)
    expected = (NormalDist().inv_cdf(0.975) + NormalDist().inv_cdf(0.8)) * float(candidate.std()) / math.sqrt(128)
    assert short["mde"] == pytest.approx(expected)
    assert long["mde"] == short["mde"] and stronger["mde"] > short["mde"]
    assert short["ci_half_width"] < short["mde"]


def test_more_independent_items_can_resolve_a_predeclared_effect():
    candidate = _noise(512)
    small = adapter_gate(candidate[:32] - 2, torch.zeros(32), effect=0.2)
    large = adapter_gate(candidate - 2, torch.zeros(512), effect=0.2)
    assert small["verdict"] == "inconclusive" and small["reason"] == "underpowered"
    assert large["verdict"] == "allow" and large["mde"] < 0.2 < small["mde"]


def test_margin_and_confidence_are_explicit_and_reported():
    candidate = _noise() * 0.01 + 0.02
    strict = adapter_gate(candidate, torch.zeros(128), effect=0.02)
    locality = adapter_gate(candidate, torch.zeros(128), effect=0.02, margin=0.05, alpha=0.1)
    assert strict["verdict"] == "deny" and locality["verdict"] == "allow"
    assert locality["confidence"] == 0.9 and locality["ci95"] is None
    assert locality["margin"] == 0.05 and locality["target_power"] == 0.8


def test_local_rng_repeatability_input_ownership_and_pairing():
    reference = _noise() * 100
    candidate = reference + _noise() * 0.1 - 0.4
    before = candidate.clone(), reference.clone(), torch.get_rng_state().clone(), random.getstate()
    first = adapter_gate(candidate, reference, effect=0.1)
    assert torch.equal(before[2], torch.get_rng_state()) and before[3] == random.getstate()
    assert torch.equal(candidate, before[0]) and torch.equal(reference, before[1])
    torch.rand(13)
    second = adapter_gate(candidate, reference, effect=0.1)
    torch.set_rng_state(before[2])
    assert first == second
    shuffled = adapter_gate(candidate, reference.flip(0), effect=0.1)
    assert shuffled["verdict"] == "inconclusive" and shuffled["mde"] > first["mde"] * 100


def test_cpu_inputs_do_not_depend_on_default_device_or_autocast():
    candidate, reference = _noise() * 0.1 - 0.4, torch.zeros(128)
    expected = adapter_gate(candidate, reference, effect=0.1)
    with torch.device("meta"), torch.autocast("cpu", dtype=torch.bfloat16):
        assert adapter_gate(candidate, reference, effect=0.1) == expected


def test_synthetic_aa_false_decisions_and_known_bad_detection():
    """Fixed normal paired trials test the declared approximation, not model quality or clustered data."""
    generator = torch.Generator().manual_seed(9341)
    aa_decisions = bad_denials = 0
    trials, n = 200, 128
    for _ in range(trials):
        differences = torch.randn(n, generator=generator, dtype=torch.float64) * 0.2
        reference = torch.zeros_like(differences)
        aa = adapter_gate(differences, reference, effect=0.1, samples=1000)
        bad = adapter_gate(differences + 0.2, reference, effect=0.1, samples=1000)
        aa_decisions += aa["verdict"] != "inconclusive"
        bad_denials += bad["verdict"] == "deny"
    assert aa_decisions / trials <= 0.05
    assert bad_denials / trials >= 0.99
