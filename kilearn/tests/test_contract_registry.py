"""Defining a precision contract kilearn does not define: `params.register_contract()` (the onboarding spec).

A study that needs its own contract used to add it to `params.CONTRACTS` in kilearn itself, or write into the table.
Nothing then kept a caller from redefining one of kilearn's contracts, and a support record written under a caller's
contract said nothing about what the name meant: the same name defined differently in a later process was admitted
under the old record. These tests hold the registry to the rules that replace that."""

from __future__ import annotations

import json

import pytest
import torch
from transformers import AutoModelForCausalLM

from kilearn import model as km
from kilearn import onboard
from kilearn import params as kp
from kilearn.testing import tiny_config

pytestmark = pytest.mark.t0

REVIEW = "example.contracts/2026-12-05"
NAME = "example-fp32-bf16"  # fp32 masters, bf16 products, no islands narrowed: a contract kilearn does not define
EXAMPLE = kp.Contract(torch.float32, torch.bfloat16)


@pytest.fixture(autouse=True)
def tables(monkeypatch):
    """Each test defines into copies of kilearn's tables, so nothing it registers outlives it."""
    monkeypatch.setattr(kp, "CONTRACTS", dict(kp.CONTRACTS))
    monkeypatch.setattr(kp, "REGISTERED_CONTRACTS", {})


def _checkpoint(path):
    torch.manual_seed(0)
    AutoModelForCausalLM.from_config(tiny_config()).save_pretrained(path)
    return path


def test_a_registered_contract_is_gated_and_its_record_holds_what_the_name_meant(tmp_path):
    with pytest.raises(ValueError, match="unknown precision contract"):
        kp.contract(NAME)
    kp.register_contract(NAME, EXAMPLE, by=REVIEW)
    assert kp.contract(NAME) == EXAMPLE and kp.registered_contracts() == {NAME: REVIEW}
    record = onboard.gate(_checkpoint(tmp_path / "checkpoint"), NAME, source="test", records=tmp_path / "support")
    assert record["passed"] and record["contract"] == {"master": "torch.float32", "compute": "torch.bfloat16",
                                                       "narrow": False, "w2": None, "tables": None}
    model = km.build(tiny_config(), seed=0)
    assert onboard.require(model, NAME, records=tmp_path / "support")["passed"]
    # The same name defined otherwise in a later process: the record does not describe it, so it is refused.
    kp.CONTRACTS[NAME] = kp.Contract(torch.float32, torch.bfloat16, narrow=True)
    with pytest.raises(onboard.NotOnboarded, match=f"contract '{NAME}' is not defined as it was"):
        onboard.require(model, NAME, records=tmp_path / "support")


def test_kilearns_own_contracts_keep_records_without_a_definition(tmp_path):
    record = onboard.gate(_checkpoint(tmp_path / "checkpoint"), "fp32", source="test", write=False)
    assert "contract" not in record and onboard.contract_entry("fp32") is None
    committed = json.loads(onboard.record_path("Qwen3_5ForCausalLM", "fp32").read_text(encoding="utf-8"))
    assert "contract" not in committed  # every committed record stays valid: nothing in it changes


@pytest.mark.parametrize("name", ["fp32", "bf16-narrow"])
def test_a_name_kilearn_defines_is_refused_and_kilearns_contract_stays(name):
    kilearns = kp.CONTRACTS[name]
    for contract in (kilearns, EXAMPLE):  # even restating kilearn's own definition
        with pytest.raises(ValueError, match="already defined by kilearn"):
            kp.register_contract(name, contract, by=REVIEW)
    assert kp.CONTRACTS[name] is kilearns and kp.registered_contracts() == {}


def test_registering_again_does_nothing_only_for_the_same_contract_from_the_same_party():
    kp.register_contract(NAME, EXAMPLE, by=REVIEW)
    kp.register_contract(NAME, kp.Contract(torch.float32, torch.bfloat16), by=REVIEW)  # an equal one, imported again
    for contract, by in ((EXAMPLE, "another.review/1"), (kp.Contract(torch.float32, None), REVIEW)):
        with pytest.raises(ValueError, match=f"already defined by {REVIEW}"):
            kp.register_contract(NAME, contract, by=by)
    assert kp.contract(NAME) == EXAMPLE


def test_registering_again_with_a_field_the_record_holds_changed_is_a_redefinition():
    """A record holds every field of its contract, `dense_block` among them, which a scheme's equality leaves out. The
    same name from the same party with another dense block is refused as a redefinition, not taken silently as the
    contract already registered; the same definition again still does nothing."""
    from kilearn import w2

    shared = kp.Contract(torch.float32, None, w2=w2.Scheme("w2", "signed-fwht64", True))
    other = kp.Contract(torch.float32, None, w2=w2.Scheme("w2", "signed-fwht64", True, dense_block=16))
    assert shared == other  # what equality alone sees: one contract
    kp.register_contract(NAME, shared, by=REVIEW)
    kp.register_contract(NAME, kp.Contract(torch.float32, None, w2=w2.Scheme("w2", "signed-fwht64", True)), by=REVIEW)
    with pytest.raises(ValueError, match=f"already defined by {REVIEW}"):
        kp.register_contract(NAME, other, by=REVIEW)
    assert kp.contract(NAME).w2.dense_block is None and onboard.contract_entry(NAME)["w2"]["dense_block"] is None


@pytest.mark.parametrize("name", ["", "Example", "a/b", "../x", "a.b", "-a", "a b"])
def test_a_contract_name_is_one_that_can_name_a_record_file(name):
    with pytest.raises(ValueError, match="lowercase letters, digits and hyphens"):
        kp.register_contract(name, EXAMPLE, by=REVIEW)
    assert kp.registered_contracts() == {}


def test_register_contract_needs_a_party_and_a_contract():
    with pytest.raises(ValueError, match="`by`"):
        kp.register_contract(NAME, EXAMPLE, by="")
    with pytest.raises(TypeError, match="takes a Contract"):
        kp.register_contract(NAME, {"master": torch.float32}, by=REVIEW)
    assert NAME not in kp.CONTRACTS
