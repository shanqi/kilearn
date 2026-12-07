"""`Codec.merges(role)`: whether a template merges one speaker's turns in a row (spec F5, the codec).

A caller whose conversations hold one speaker's turns in a row has to join them for a template that merges them, or
`render` refuses the conversation. A downstream project measured this itself and stored the answer on the codec
object under a private attribute. The codec now measures it, once, for any role of the table its caller supplied."""

from __future__ import annotations

from pathlib import Path

import pytest

from kilearn.codec import ROLES, Codec, CodecError, Turn

pytestmark = pytest.mark.t0

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "tokenizers"  # test data, not in the wheel
OWNER = {**ROLES, "owner": "assistant"}  # a caller's own role table: the person's own words as the assistant role


@pytest.fixture(scope="module")
def qwen():
    return Codec.load(FIXTURES / "qwen3.8", template_kwargs={"enable_thinking": False}, roles=OWNER)


@pytest.fixture(scope="module")
def gemma():
    return Codec.load(FIXTURES / "gemma-4", template_kwargs={"enable_thinking": True}, roles=OWNER)


def test_a_template_that_merges_assistant_turns_is_measured_as_merging_them(gemma, qwen):
    assert gemma.merges("assistant") and gemma.merges("owner")  # the caller's role, mapped to the assistant role
    assert not qwen.merges("assistant") and not qwen.merges("owner")  # negative control: Qwen renders them apart
    for role in ("subject", "other_person", "context"):  # neither template merges user turns
        assert not gemma.merges(role) and not qwen.merges(role)


def test_the_answer_is_what_render_does(gemma, qwen):
    two = [Turn("subject", "How was the game?"), Turn("assistant", "We won."), Turn("assistant", "Five wins now.")]
    with pytest.raises(CodecError, match="boundary.unstable"):
        gemma.render(two)
    joined = two[:1] + [Turn("assistant", "We won.\n\nFive wins now.")]
    gemma.render(joined)  # joined, as a caller does when merges() is true
    qwen.render(two)  # negative control: a template that renders them apart takes them as they are


def test_the_measurement_is_made_once_a_codec(qwen, monkeypatch):
    fresh = Codec.load(FIXTURES / "qwen3.8", template_kwargs={"enable_thinking": False})
    calls = []
    original = fresh.render
    monkeypatch.setattr(fresh, "render", lambda turns, **kw: calls.append(len(turns)) or original(turns, **kw))
    assert fresh.merges("assistant") is False and fresh.merges("assistant") is False
    assert calls == [3]  # one probe: a user turn, then two assistant turns


def test_another_refusal_of_the_probe_is_raised_never_read_as_an_answer(monkeypatch):
    fresh = Codec.load(FIXTURES / "qwen3.8", template_kwargs={"enable_thinking": False})

    def refuse(turns, **kw):
        raise CodecError("render.failed", "the template raised")

    monkeypatch.setattr(fresh, "render", refuse)
    with pytest.raises(CodecError, match="render.failed"):
        fresh.merges("assistant")
    with pytest.raises(CodecError, match="role.unknown"):
        Codec.load(FIXTURES / "qwen3.8", template_kwargs={"enable_thinking": False}).merges("owner")  # not in its table
