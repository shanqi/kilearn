"""Declaring what kilearn does not declare: `onboard.register()` and `onboard.extend()` (the onboarding spec).

A caller that onboards an architecture kilearn does not declare, or a release that carries a key kilearn's declaration does
not name, used to write into `DECLARATIONS` and `RELEASES` directly. Nothing then stopped it from replacing kilearn's own
review, or from quietly loosening one. These tests hold the registry to the rules that replace that: additions only,
kilearn's review wins, every entry names who declared it, and what is registered is what the gate records and require()
compares."""

from __future__ import annotations

import dataclasses
import json
import shutil
from pathlib import Path

import pytest
import torch
from transformers import AutoModelForCausalLM

from kilearn import model as km
from kilearn import onboard
from kilearn.testing import tiny_config

pytestmark = pytest.mark.t0

QWEN = "Qwen3_5ForCausalLM"
GEMMA = "Gemma4UnifiedForCausalLM"
GEMMA_WRAPPER = "Gemma4UnifiedForConditionalGeneration"
GEMMA_RELEASE = Path(onboard.__file__).parent / "fixtures" / "gemma-4-12b"  # the release config the gate reads
REVIEW = "example.declarations/2026-12-05"


@pytest.fixture(autouse=True)
def tables(monkeypatch):
    """Each test declares into copies of kilearn's tables, so nothing it registers outlives it."""
    monkeypatch.setattr(onboard, "DECLARATIONS", dict(onboard.DECLARATIONS))
    monkeypatch.setattr(onboard, "RELEASES", dict(onboard.RELEASES))
    monkeypatch.setattr(onboard, "REGISTERED", {"declarations": {}, "releases": {}, "extensions": {}})


def _checkpoint(path: Path, edit=None) -> Path:
    torch.manual_seed(0)
    AutoModelForCausalLM.from_config(tiny_config()).save_pretrained(path)
    if edit:
        raw = json.loads((path / "config.json").read_text(encoding="utf-8"))
        edit(raw)
        (path / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    return path


def _gemma_release(tmp_path: Path, edit=None) -> Path:
    from kilearn.cli import onboard as script

    raw = json.loads((GEMMA_RELEASE / "release_config.json").read_text(encoding="utf-8"))
    raw["text_config"] = script.SHRINK["gemma-4-12b"](raw["text_config"])  # sizes only: the keys stay the release's
    if edit:
        edit(raw)
    (tmp_path / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    return tmp_path


def _as_recorded(entry) -> dict:
    return json.loads(json.dumps(dataclasses.asdict(entry)))


def test_a_registered_architecture_is_gated_and_admitted_under_its_declaration(tmp_path):
    declaration = onboard.DECLARATIONS.pop(QWEN)  # as if kilearn had never declared it
    path = _checkpoint(tmp_path / "checkpoint")
    with pytest.raises(onboard.NotOnboarded, match="no declaration"):
        onboard.gate(path, "fp32", source="test", write=False)
    onboard.register(QWEN, declaration, by=REVIEW)
    record = onboard.gate(path, "fp32", source="test", records=tmp_path / "support")
    assert record["passed"] and record["declaration"] == _as_recorded(declaration)
    assert onboard.require(km.build(tiny_config(), seed=0), "fp32", records=tmp_path / "support")["passed"]
    assert onboard.registered() == {"declarations": {QWEN: REVIEW}, "releases": {}, "extensions": {}}


def test_a_name_kilearn_declares_is_refused_and_kilearns_entry_stays():
    kilearns = onboard.DECLARATIONS[QWEN]
    with pytest.raises(ValueError, match="already declared by kilearn"):
        onboard.register(QWEN, dataclasses.replace(kilearns, fixed={}), by=REVIEW)  # a looser review of the same class
    with pytest.raises(ValueError, match="already declared by kilearn"):
        onboard.register(GEMMA_WRAPPER, onboard.RELEASES[GEMMA_WRAPPER], by=REVIEW)  # even an identical one
    assert onboard.DECLARATIONS[QWEN] is kilearns and onboard.registered()["declarations"] == {}


def test_registering_again_does_nothing_only_for_the_same_entry_from_the_same_party():
    declaration = onboard.DECLARATIONS.pop(QWEN)
    onboard.register(QWEN, declaration, by=REVIEW)
    onboard.register(QWEN, declaration, by=REVIEW)  # a module imported twice
    for entry, by in ((declaration, "another.review/1"), (dataclasses.replace(declaration, drop={}), REVIEW)):
        with pytest.raises(ValueError, match=f"already declared by {REVIEW}"):
            onboard.register(QWEN, entry, by=by)
    assert onboard.DECLARATIONS[QWEN] == declaration


def test_register_needs_a_party_a_declaration_and_for_a_release_a_declared_architecture():
    with pytest.raises(ValueError, match="`by`"):
        onboard.register("ExampleForCausalLM", onboard.Declaration(), by=" ")
    with pytest.raises(TypeError, match="Declaration or a Release"):
        onboard.register("ExampleForCausalLM", {"ignored": {}}, by=REVIEW)
    wrapper = onboard.Release(trains="ExampleForCausalLM", text_config="text_config")
    with pytest.raises(ValueError, match="nobody declares"):
        onboard.register("ExampleForConditionalGeneration", wrapper, by=REVIEW)
    onboard.register("ExampleForCausalLM", onboard.Declaration(), by=REVIEW)
    onboard.register("ExampleForConditionalGeneration", wrapper, by=REVIEW)  # once its architecture is declared
    assert onboard.registered()["releases"] == {"ExampleForConditionalGeneration": REVIEW}


def test_an_extension_admits_a_new_wrapper_key_that_was_refused_before(tmp_path):
    release = _gemma_release(tmp_path, lambda r: r.update(depth_config={}))
    before = onboard.g0(release, onboard.DECLARATIONS[GEMMA])
    assert not before["passed"] and before["undeclared"] == ["release.depth_config"]  # negative control
    onboard.extend(GEMMA_WRAPPER, ignored={"depth_config": "a modality this text training does not load"}, by=REVIEW)
    assert onboard.g0(release, onboard.DECLARATIONS[GEMMA])["passed"]
    assert onboard.registered()["extensions"] == {GEMMA_WRAPPER: {"ignored": {"depth_config": REVIEW}}}


def test_an_extension_fixes_an_unread_key_and_a_release_contradicting_it_still_fails(tmp_path):
    with_key = _checkpoint(tmp_path / "a", lambda raw: raw.update(example_gate_type="swish"))
    assert onboard.g0(with_key, onboard.DECLARATIONS[QWEN])["undeclared"] == ["example_gate_type"]
    onboard.extend(QWEN, fixed={"example_gate_type": "swish"}, by=REVIEW)
    assert onboard.g0(with_key, onboard.DECLARATIONS[QWEN])["passed"]
    other = _checkpoint(tmp_path / "b", lambda raw: raw.update(example_gate_type="gelu"))
    g0 = onboard.g0(other, onboard.DECLARATIONS[QWEN])
    assert not g0["passed"] and any("example_gate_type" in c for c in g0["mirror_conflicts"])


@pytest.mark.parametrize("part,key,value", [
    ("fixed", "attn_output_gate", False),  # kilearn fixes it at True: an extension must not override the review
    ("fixed", "attn_output_gate", True),  # nor restate it: when kilearn declares a key, the extension comes out
    ("ignored", "model_type", "a reason"),  # already ignored by kilearn
    ("fixed", "partial_rotary_factor", 0.25),  # mirrored by kilearn
    ("ignored", "attn_output_gate", "a reason"),  # fixed by kilearn: ignoring it would drop the check on its value
])
def test_an_extension_only_adds_keys(part, key, value):
    kilearns = onboard.DECLARATIONS[QWEN]
    with pytest.raises(ValueError, match=f"already accounts for '{key}' \\(declared by kilearn\\)"):
        onboard.extend(QWEN, **{part: {key: value}}, by=REVIEW)
    assert onboard.DECLARATIONS[QWEN] is kilearns and onboard.registered()["extensions"] == {}


def test_extending_again_does_nothing_only_for_the_same_keys_from_the_same_party():
    onboard.extend(QWEN, fixed={"example_gate_type": "swish"}, by=REVIEW)
    onboard.extend(QWEN, fixed={"example_gate_type": "swish"}, by=REVIEW)
    for fixed, by in (({"example_gate_type": "swish"}, "another.review/1"), ({"example_gate_type": "gelu"}, REVIEW)):
        with pytest.raises(ValueError, match=f"declared by {REVIEW}"):
            onboard.extend(QWEN, fixed=fixed, by=by)
    assert onboard.DECLARATIONS[QWEN].fixed["example_gate_type"] == "swish"


def test_extend_refuses_what_it_cannot_mean():
    with pytest.raises(ValueError, match="register\\(\\) it before"):
        onboard.extend("ExampleForCausalLM", ignored={"k": "why"}, by=REVIEW)
    with pytest.raises(ValueError, match="no fixed keys"):
        onboard.extend(GEMMA_WRAPPER, fixed={"k": 1}, by=REVIEW)
    with pytest.raises(ValueError, match="needs the reason"):
        onboard.extend(QWEN, ignored={"k": ""}, by=REVIEW)
    with pytest.raises(ValueError, match="`by`"):
        onboard.extend(QWEN, ignored={"k": "why"}, by="")
    assert onboard.registered()["extensions"] == {}


def test_an_extension_is_part_of_the_records_identity(tmp_path):
    path = _checkpoint(tmp_path / "checkpoint", lambda raw: raw.update(example_gate_type="swish"))
    onboard.extend(QWEN, fixed={"example_gate_type": "swish"}, by=REVIEW)
    assert onboard.gate(path, "fp32", source="test", records=tmp_path / "support")["passed"]
    model = km.build(tiny_config(), seed=0)
    assert onboard.require(model, "fp32", records=tmp_path / "support")["passed"]
    onboard.DECLARATIONS[QWEN] = dataclasses.replace(  # the extension gone, as in a process that never made it
        onboard.DECLARATIONS[QWEN],
        fixed={k: v for k, v in onboard.DECLARATIONS[QWEN].fixed.items() if k != "example_gate_type"})
    with pytest.raises(onboard.NotOnboarded, match="declaration changed"):
        onboard.require(model, "fp32", records=tmp_path / "support")


# --- one name space: config.json's architectures[0] names an architecture or a release wrapper (review 2026-12-05) ---

QWEN_WRAPPER = "Qwen3_5ForConditionalGeneration"
# Test data beside this file, never in the wheel: found from the test, so it is there when kilearn is installed.
QWEN_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "qwen3.5-0.8b-base"


def test_kilearns_own_tables_share_no_name():
    assert onboard.DECLARATIONS and onboard.RELEASES and not set(onboard.DECLARATIONS) & set(onboard.RELEASES)


def test_a_name_is_refused_when_the_other_table_holds_it(tmp_path):
    """resolve() looks a checkpoint's architectures[0] up in RELEASES first: a Release under an architecture's name
    would decide what kilearn's own architecture trains as. Until 2026-12-05 register() looked in its own table only."""
    shutil.copytree(QWEN_FIXTURE, tmp_path / "checkpoint")
    onboard.register("ExampleForCausalLM", onboard.Declaration(), by=REVIEW)
    wrapper = onboard.Release(trains="ExampleForCausalLM", text_config="rope_parameters")
    with pytest.raises(ValueError, match="already declared by kilearn"):
        onboard.register(QWEN, wrapper, by=REVIEW)  # a caller's Release under kilearn's architecture
    with pytest.raises(ValueError, match="already declared by kilearn"):
        onboard.register(QWEN_WRAPPER, onboard.Declaration(), by=REVIEW)  # a caller's Declaration under kilearn's wrapper
    with pytest.raises(ValueError, match=f"already declared by {REVIEW}"):
        onboard.register("ExampleForCausalLM", wrapper, by=REVIEW)  # across a caller's own entries too
    assert onboard.resolve(tmp_path / "checkpoint")[0] == QWEN and QWEN not in onboard.RELEASES
    assert onboard.registered()["releases"] == {}
    onboard.register("ExampleForConditionalGeneration", wrapper, by=REVIEW)  # negative control: a new name is taken


def test_a_callers_name_is_refused_once_kilearn_declares_it_in_the_other_table():
    """kilearn's review wins across tables too: a name a caller declared as an architecture, which kilearn later declares
    as a release wrapper, is refused when the caller registers it again."""
    onboard.RELEASES["ExampleForCausalLM"] = onboard.Release(trains=QWEN, text_config="text_config")  # kilearn, later
    with pytest.raises(ValueError, match="already declared by kilearn"):
        onboard.register("ExampleForCausalLM", onboard.Declaration(), by=REVIEW)


# --- a release wrapper a caller declared is part of the record's identity (review 2026-12-05) ---------------------

def _wrapped(path: Path, wrapper: str, **keys) -> Path:
    """The tiny checkpoint behind a release wrapper: its config.json is the wrapper's, the text model's inside it."""
    _checkpoint(path)
    text = json.loads((path / "config.json").read_text(encoding="utf-8"))
    raw = {"architectures": [wrapper], "model_type": "qwen3_5", "text_config": text,
           "tie_word_embeddings": text["tie_word_embeddings"], **keys}
    (path / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    return path


def _without_extension(name: str, key: str) -> None:
    """As in a process that never made the extension."""
    entry = onboard.RELEASES[name]
    onboard.RELEASES[name] = dataclasses.replace(entry, ignored={k: v for k, v in entry.ignored.items() if k != key})
    onboard.REGISTERED["extensions"].pop(name)


def test_a_release_extension_is_part_of_the_records_identity(tmp_path):
    """An extension of a release wrapper lets G0 pass a wrapper key. Until 2026-12-05 the record held nothing of the
    wrapper, so require() admitted it after the extension was gone, though the gate would now refuse the release."""
    path = _wrapped(tmp_path / "checkpoint", QWEN_WRAPPER, depth_config={})
    assert onboard.g0(path, onboard.DECLARATIONS[QWEN])["undeclared"] == ["release.depth_config"]  # negative control
    onboard.extend(QWEN_WRAPPER, ignored={"depth_config": "a modality this text training does not load"}, by=REVIEW)
    record = onboard.gate(path, "fp32", source="wrapped", records=tmp_path / "support")
    held = record["evidence"]["wrapped"]["release"]
    assert held["name"] == QWEN_WRAPPER and held["ignored"]["depth_config"] and held["trains"] == QWEN
    model = km.build(tiny_config(), seed=0)
    assert onboard.require(model, "fp32", records=tmp_path / "support")["passed"]
    _without_extension(QWEN_WRAPPER, "depth_config")
    with pytest.raises(onboard.NotOnboarded, match=r"evidence \['wrapped'\] was gated through a release wrapper"):
        onboard.require(model, "fp32", records=tmp_path / "support")
    again = onboard.gate(path, "fp32", source="wrapped", records=tmp_path / "support")  # and the gate refuses it now
    assert not again["passed"] and again["evidence"]["wrapped"]["gates"]["G0"]["undeclared"] == ["release.depth_config"]


def test_a_registered_release_is_part_of_the_records_identity(tmp_path):
    wrapper = onboard.Release(trains=QWEN, text_config="text_config", ignored=dict(onboard.METADATA),
                              mirrors={"tie_word_embeddings": "tie_word_embeddings"})
    onboard.register("ExampleForConditionalGeneration", wrapper, by=REVIEW)
    path = _wrapped(tmp_path / "checkpoint", "ExampleForConditionalGeneration")
    record = onboard.gate(path, "fp32", source="wrapped", records=tmp_path / "support")
    assert record["passed"] and record["evidence"]["wrapped"]["release"]["name"] == "ExampleForConditionalGeneration"
    model = km.build(tiny_config(), seed=0)
    assert onboard.require(model, "fp32", records=tmp_path / "support")["passed"]
    onboard.RELEASES["ExampleForConditionalGeneration"] = dataclasses.replace(wrapper, mirrors={})  # declared otherwise
    with pytest.raises(onboard.NotOnboarded, match="declared otherwise now, or not at all"):
        onboard.require(model, "fp32", records=tmp_path / "support")
    del onboard.RELEASES["ExampleForConditionalGeneration"]  # or gone
    with pytest.raises(onboard.NotOnboarded, match="declared otherwise now, or not at all"):
        onboard.require(model, "fp32", records=tmp_path / "support")


def test_kilearns_own_release_records_nothing_and_stale_wrapper_evidence_is_dropped(tmp_path):
    """Negative controls: a plain checkpoint and kilearn's own wrapper record nothing of a release, so kilearn's records
    hold what they always held; and evidence gated through a caller's wrapper that no longer holds is dropped when
    the gate runs again for another source, while the rest of the record stands."""
    plain = onboard.gate(_checkpoint(tmp_path / "plain"), "fp32", source="plain", records=tmp_path / "support")
    assert "release" not in plain["evidence"]["plain"]
    kilearns = onboard.gate(_wrapped(tmp_path / "kilearns", QWEN_WRAPPER), "fp32", source="kilearns",
                         records=tmp_path / "support")
    assert kilearns["passed"] and "release" not in kilearns["evidence"]["kilearns"]
    onboard.extend(QWEN_WRAPPER, ignored={"depth_config": "a modality this text training does not load"}, by=REVIEW)
    extended = onboard.gate(_wrapped(tmp_path / "extended", QWEN_WRAPPER, depth_config={}), "fp32", source="extended",
                            records=tmp_path / "support")
    assert extended["passed"] and "release" in extended["evidence"]["extended"]
    model = km.build(tiny_config(), seed=0)
    assert onboard.require(model, "fp32", records=tmp_path / "support")["passed"]
    _without_extension(QWEN_WRAPPER, "depth_config")
    with pytest.raises(onboard.NotOnboarded, match=r"evidence \['extended'\]"):
        onboard.require(model, "fp32", records=tmp_path / "support")
    record = onboard.gate(tmp_path / "plain", "fp32", source="plain", records=tmp_path / "support")
    assert sorted(record["evidence"]) == ["kilearns", "plain"]
    assert onboard.require(model, "fp32", records=tmp_path / "support")["passed"]
    committed = [json.loads(p.read_text(encoding="utf-8")) for p in onboard.RECORDS.glob("*.json")]
    assert committed and not [r for r in committed for e in r["evidence"].values() if "release" in e]
