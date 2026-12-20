"""Registering a signal kilearn does not have, and the stream its batches come from (`spec.register_signal`,
`spec.register_stream`, `spec.check_stream`; spec F3, "Registering a signal").

A caller with signals of its own (a preference between two replies, say) had no registry for them: it added their
kinds to its own tables at runtime, and which data each could train on was decided by hand. Nothing stopped a module
from replacing a kind, or a signal from training on rows that mean something else to it (a reply-ranking signal reads
two rows at a time; cross-entropy on those rows would train on the rejected reply). These tests hold the registry to
the rules that replace that: additions only, kilearn's own entries win, every entry names who made it, a registered
signal crosses the interface, and a step's signals all train on the stream its batches come from."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import ClassVar

import pytest
import torch

from kilearn import signals as ks
from kilearn import spec

pytestmark = pytest.mark.t0

REVIEW = "example.signals/2026-12-05"
PAIRS = "chosen and rejected replies to one prompt, read two rows at a time"


@dataclass(frozen=True)
class ChosenOverRejected:
    """A downstream signal: the chosen reply's log-probability over the rejected one's."""

    beta: float = 0.1
    name: ClassVar[str] = "chosen"
    required_fields: ClassVar[tuple[str, ...]] = ("pair_role",)
    aggregation: ClassVar[str] = "token"

    def weight(self, batch):
        return batch.loss_mask.float()

    def loss(self, token_logprobs, batch):
        return -self.beta * token_logprobs

    def excluded(self, token_logprobs, batch):
        return torch.zeros_like(batch.loss_mask)


@pytest.fixture(autouse=True)
def tables(monkeypatch):
    """Each test registers into copies of kilearn's own tables, so nothing it registers outlives it. What another package
    imported in this process registered (kilearn-run's pair and soft signals, when one pytest runs both) is left out of
    the copies, as it would be in a process with kilearn alone."""
    others = spec.REGISTERED
    monkeypatch.setattr(spec, "TYPES", {k: v for k, v in spec.TYPES.items() if k not in others["signals"]})
    monkeypatch.setattr(spec, "SIGNALS", {k: v for k, v in spec.SIGNALS.items() if k not in others["signals"]})
    monkeypatch.setattr(spec, "STREAMS", {k: v for k, v in spec.STREAMS.items() if k not in others["streams"]})
    monkeypatch.setattr(spec, "REGISTERED", {"signals": {}, "streams": {}})


def _registered():
    spec.register_stream("pairs", made_by=PAIRS, by=REVIEW)
    spec.register_signal(ChosenOverRejected, streams=("pairs",), by=REVIEW)


def test_every_signal_kilearn_has_declares_its_streams_and_its_own_mixtures_pass():
    signals = {name for name, t in spec.TYPES.items() if all(callable(getattr(t, m, None))
                                                             for m in ("weight", "loss", "excluded"))}
    assert signals - {"Weighted"} == spec.SIGNALS.keys()  # a new kilearn signal must say where its batches come from
    spec.check_stream(ks.distillation(0.5, 2.0), "rows")  # cross-entropy beside the teacher's KL, on dataset rows
    spec.check_stream(ks.distillation(0.5, 2.0, reverse=0.3), "rows")
    spec.check_stream([ks.PolicyGradient(), ks.Weighted(ks.ForwardKL(1.0), 0.1)], "rollouts")  # the policy stage
    with pytest.raises(ValueError, match=r"\{'PolicyGradient': \['rollouts'\]\}"):  # negative control
        spec.check_stream([ks.CrossEntropy(), ks.PolicyGradient()], "rows")
    with pytest.raises(ValueError, match=r"\{'CrossEntropy': \['rows'\]\}"):
        spec.check_stream([ks.CrossEntropy(), ks.PolicyGradient()], "rollouts")
    with pytest.raises(ValueError, match="not a declared stream"):
        spec.check_stream([ks.CrossEntropy()], "pairs")


def test_a_registered_signal_crosses_the_interface_and_trains_only_on_its_stream():
    signal = ChosenOverRejected(beta=0.25)
    with pytest.raises(TypeError, match="not a registered interface type"):  # negative control: before registering
        spec.to_spec(signal)
    with pytest.raises(KeyError, match="not a registered signal"):
        spec.streams_of(signal)
    _registered()
    assert spec.from_spec(json.loads(json.dumps(spec.to_spec(signal)))) == signal
    assert spec.streams_of(ks.Weighted(signal, 0.5)) == ("pairs",)
    spec.check_stream([signal], "pairs")
    with pytest.raises(ValueError, match=r"\{'CrossEntropy': \['rows'\]\}"):  # it would train on the rejected reply
        spec.check_stream([signal, ks.CrossEntropy()], "pairs")
    with pytest.raises(ValueError, match=r"\{'ChosenOverRejected': \['pairs'\]\}"):
        spec.check_stream([signal], "rows")
    assert spec.registered() == {"signals": {"ChosenOverRejected": REVIEW}, "streams": {"pairs": REVIEW}}


def test_a_name_kilearn_registers_is_refused_and_kilearns_entry_stays():
    @dataclass(frozen=True)
    class CrossEntropy(ChosenOverRejected):  # another signal under kilearn's name
        pass

    for entry, streams in ((CrossEntropy, ("rows",)), (ks.CrossEntropy, ("rows",)), (ks.CrossEntropy, ("rollouts",))):
        with pytest.raises(ValueError, match="already registered by kilearn"):
            spec.register_signal(entry, streams=streams, by=REVIEW)
    with pytest.raises(ValueError, match="already declared by kilearn"):
        spec.register_stream("rows", made_by=PAIRS, by=REVIEW)
    assert spec.TYPES["CrossEntropy"] is ks.CrossEntropy and spec.SIGNALS["CrossEntropy"] == ("rows",)
    assert spec.STREAMS["rows"] != PAIRS and spec.registered() == {"signals": {}, "streams": {}}


def test_registering_again_does_nothing_only_for_the_same_entry_from_the_same_party():
    _registered()
    _registered()  # a module imported twice
    spec.register_signal(ChosenOverRejected, streams=("pairs", "pairs"), by=REVIEW)  # the same streams, once each
    spec.register_stream("rows-again", made_by=PAIRS, by=REVIEW)

    @dataclass(frozen=True)
    class Other(ChosenOverRejected):
        pass

    Other.__name__ = "ChosenOverRejected"  # another class under the registered name
    for entry, streams, by in ((ChosenOverRejected, ("pairs",), "another.review/1"),
                               (ChosenOverRejected, ("pairs", "rows-again"), REVIEW), (Other, ("pairs",), REVIEW)):
        with pytest.raises(ValueError, match=f"already registered by {REVIEW}"):
            spec.register_signal(entry, streams=streams, by=by)
    for made_by, by in ((PAIRS, "another.review/1"), ("something else", REVIEW)):
        with pytest.raises(ValueError, match=f"already declared by {REVIEW}"):
            spec.register_stream("pairs", made_by=made_by, by=by)
    assert spec.TYPES["ChosenOverRejected"] is ChosenOverRejected and spec.SIGNALS["ChosenOverRejected"] == ("pairs",)
    with pytest.raises(KeyError, match="not a registered signal"):  # the impostor is not the registered signal
        spec.streams_of(Other())


def test_register_refuses_what_it_cannot_mean():
    class NotData:
        name, required_fields, aggregation = "x", (), "token"

        def weight(self, batch): ...

        def loss(self, token_logprobs, batch): ...

        def excluded(self, token_logprobs, batch): ...

    @dataclass(frozen=True)
    class NoLoss:
        name: ClassVar[str] = "x"

        def weight(self, batch): ...

        def excluded(self, token_logprobs, batch): ...

    spec.register_stream("pairs", made_by=PAIRS, by=REVIEW)
    cases = [(dict(signal=ChosenOverRejected, streams=("pairs",), by=" "), ValueError, "`by`"),
             (dict(signal=ChosenOverRejected(), streams=("pairs",), by=REVIEW), TypeError, "dataclass type"),
             (dict(signal=NotData, streams=("pairs",), by=REVIEW), TypeError, "dataclass type"),
             (dict(signal=NoLoss, streams=("pairs",), by=REVIEW), TypeError, r"no \['loss'\]"),
             (dict(signal=ChosenOverRejected, streams=(), by=REVIEW), ValueError, "declare the streams"),
             (dict(signal=ChosenOverRejected, streams=("pairs", "triples"), by=REVIEW), ValueError,
              r"\['triples'\] are not declared")]
    for kwargs, error, message in cases:
        with pytest.raises(error, match=message):
            spec.register_signal(**kwargs)
    for kwargs, message in ((dict(name="", made_by=PAIRS, by=REVIEW), "nonempty string"),
                            (dict(name="triples", made_by=" ", by=REVIEW), "made_by"),
                            (dict(name="triples", made_by=PAIRS, by=""), "`by`")):
        with pytest.raises(ValueError, match=message):
            spec.register_stream(**kwargs)
    assert "ChosenOverRejected" not in spec.TYPES and "triples" not in spec.STREAMS
    assert spec.registered() == {"signals": {}, "streams": {"pairs": REVIEW}}
