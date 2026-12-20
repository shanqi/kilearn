"""T0: the codec (spec F5) — identity by hash, spans by offsets, every refusal seen to fire."""

import shutil
from pathlib import Path

import pytest

from kilearn.codec import Codec, CodecError, Turn
from kilearn.testing import WORD_LEVEL_TEMPLATE as STABLE, word_level_tokenizer

pytestmark = pytest.mark.t0

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "tokenizers"  # test data, not in the wheel
# The configurations whose served prompt is the trained prefix: Qwen3.8 with thinking off, Gemma 4 with it on.
SERVING = {"qwen3.8": {"template_kwargs": {"enable_thinking": False}}, "gemma-4": {"template_kwargs": {"enable_thinking": True}}}
QWEN = SERVING["qwen3.8"]
TURNS = [Turn("subject", "Our volleyball team is 3-2 so far!"), Turn("assistant", "Nice start to the season. What's next?"),
         Turn("context", "What is known:\n- volleyball_team.record: 3-2"), Turn("subject", "Next match is Friday."),
         Turn("assistant", "Good luck Friday.")]


def codec(name, **kw):
    return Codec.load(FIXTURES / name, **(kw or SERVING[name]))


def word_level(tmp_path, template, name="words"):
    """The deliberately worse tokenizer of kilearn.testing, under a chat template of the test's choosing."""
    return word_level_tokenizer(tmp_path / name, template)


GLUED = "{% for m in messages %}{% if not loop.first %} {% endif %}<s> {{ m['role'] }}:{{ m['content'] }} <eot>{% endfor %}"  # the role glues onto the text
FICKLE = ("{% for m in messages %}{% if not loop.first %} {% endif %}<s> {{ m['role'] }} {{ m['content'] }}"
          "{% if loop.last %} <eot> </s>{% else %} <eot> :{% endif %}{% endfor %}")  # a turn ends differently when last
MERGING = ("{% for m in messages %}"  # Gemma 4's behaviour, rebuilt: consecutive assistant turns become one turn
           "{% if not loop.first and m['role'] == 'assistant' and messages[loop.index0 - 1]['role'] == 'assistant' %} {{ m['content'] }}"
           "{% else %}{% if not loop.first %} {% endif %}<s> {{ m['role'] }} {{ m['content'] }}{% endif %}"
           "{% if loop.last or not (m['role'] == 'assistant' and messages[loop.index0 + 1]['role'] == 'assistant') %} <eot>{% endif %}"
           "{% endfor %}{% if add_generation_prompt %} <s> assistant{% endif %}")
DRIFTING = STABLE.replace("<s> assistant{% endif %}", "<s> system{% endif %}")  # serves a turn it never trains


@pytest.mark.parametrize("name", ["qwen3.8", "gemma-4"])
def test_loss_spans_decode_to_the_text_plus_the_end_of_turn_and_segments_tile(name):
    c = codec(name)
    r = c.render(TURNS)
    assert [s.start for s in r.segments] == [0] + [s.end for s in r.segments[:-1]] and r.segments[-1].end == len(r.ids)
    eot = c.end_of_turn("assistant")
    for segment, turn in zip(r.segments, TURNS):
        if turn.role == "assistant":
            a, b = segment.loss
            assert c.decode(r.ids[a:b]) == turn.text + eot
        else:
            assert segment.loss is None


def test_qwen_renders_an_empty_reasoning_block_before_the_assistant_text_and_it_carries_no_loss():
    c = codec("qwen3.8")
    r = c.render(TURNS)
    segment = next(s for s in r.segments if s.loss)
    assert "<think>" in c.decode(r.ids[segment.start: segment.loss[0]])


@pytest.mark.parametrize("name", ["qwen3.8", "gemma-4"])
def test_the_measured_end_of_turn_is_what_follows_a_final_turn(name):
    c = codec(name)
    assert c.end_of_turn("assistant") == {"qwen3.8": "<|im_end|>\n", "gemma-4": "<turn|>\n"}[name]
    assert c.end_of_turn("user") == c.end_of_turn("assistant")


@pytest.mark.parametrize("name", ["qwen3.8", "gemma-4"])
def test_both_fixtures_round_trip_text_exactly(name):
    assert codec(name).roundtrips("Ünïcödé — tabs\tand  double spaces, 3-2! 日本語 and emoji 🙂")


def test_the_identity_follows_the_template_text(tmp_path):
    """A one-character template change is a different codec; an identical copy is the same one."""
    original = codec("qwen3.8")
    copy = tmp_path / "copy"
    shutil.copytree(FIXTURES / "qwen3.8", copy)
    assert Codec.load(copy, **QWEN).chat_codec_sha256 == original.chat_codec_sha256
    template = copy / "chat_template.jinja"
    template.write_text(template.read_text(encoding="utf-8").replace("<|im_start|>", "<|im_start|> ", 1), encoding="utf-8")
    edited = Codec.load(copy, **QWEN)
    assert edited.chat_codec_sha256 != original.chat_codec_sha256
    assert edited.tokenizer_sha256 != original.tokenizer_sha256  # the template file is a tokenizer file too


TOOLS = [{"type": "function", "function": {"name": "lookup", "description": "Look up a fact.",
                                           "parameters": {"type": "object", "properties": {}}}}]


def test_template_arguments_and_options_are_part_of_the_identity():
    plain = Codec.load(FIXTURES / "qwen3.8", **QWEN)
    pinned = Codec.load(FIXTURES / "qwen3.8", template_kwargs={"enable_thinking": False, "reasoning_effort": "low"})
    roles = Codec.load(FIXTURES / "qwen3.8", **QWEN, roles={**plain.options["roles"], "context": "system"})
    tools = Codec.load(FIXTURES / "qwen3.8", template_kwargs={"enable_thinking": False, "tools": TOOLS})
    assert plain.tokenizer_sha256 == pinned.tokenizer_sha256 == roles.tokenizer_sha256 == tools.tokenizer_sha256
    assert len({c.chat_codec_sha256 for c in (plain, pinned, roles, tools)}) == 4
    assert plain.render(TURNS[:2]).ids == pinned.render(TURNS[:2]).ids  # an argument the template ignores, still identity
    assert plain.render(TURNS[:2]).ids != tools.render(TURNS[:2]).ids  # and an argument it reads changes the tokens


def test_gemma_merges_two_target_turns_in_a_row_and_is_refused_where_qwen_renders_them_apart():
    """Measured: Gemma 4's template concatenates consecutive model turns into one, so the first has no end of turn
    where it ends; Qwen3.8's renders each as its own turn. (An earlier version of this test expected both to refuse,
    and passed on Qwen for the wrong reason: the text 'b' was found inside the injected system prompt.)"""
    turns = [Turn("subject", "a"), Turn("assistant", "b"), Turn("assistant", "c")]
    with pytest.raises(CodecError, match="boundary.unstable"):
        codec("gemma-4").render(turns)
    q = codec("qwen3.8")
    r = q.render(turns)
    assert [q.decode(r.ids[a:b]) for a, b in (s.loss for s in r.segments if s.loss)] == ["b<|im_end|>\n", "c<|im_end|>\n"]


def test_a_turn_is_located_by_position_not_by_searching_for_its_text():
    """'functions' is in the system prompt Qwen injects for tools (with thinking off, the reasoning-effort prompt that
    once held 'low' is gone) and 'user', 'assistant', 'think' are in its scaffolding: each is still a whole turn,
    located where the template put it."""
    q = Codec.load(FIXTURES / "qwen3.8", template_kwargs={"enable_thinking": False, "tools": TOOLS})
    r = q.render([Turn("subject", "functions"), Turn("assistant", "user"), Turn("subject", "assistant"),
                  Turn("assistant", "think")])
    assert "functions" in q.decode(r.ids[:r.segments[0].start + 40])  # the injected prompt comes first
    assert [q.decode(r.ids[a:b]) for a, b in (s.loss for s in r.segments if s.loss)] == ["user<|im_end|>\n", "think<|im_end|>\n"]
    assert q.decode(r.ids[r.segments[0].start: r.segments[0].end]).endswith("user\nfunctions<|im_end|>\n")


def test_a_token_that_straddles_a_turn_boundary_is_refused_not_assigned(tmp_path):
    stable = Codec.load(word_level(tmp_path, STABLE, "stable"))
    r = stable.render([Turn("subject", "hello there"), Turn("assistant", "fine thanks")])
    a, b = next(s.loss for s in r.segments if s.loss)
    assert stable.decode(r.ids[a:b]) == "fine thanks <eot>"
    with pytest.raises(CodecError, match="boundary.unstable"):
        Codec.load(word_level(tmp_path, GLUED, "glued")).render([Turn("subject", "hello there"), Turn("assistant", "fine thanks")])


def test_a_merging_template_is_refused_even_where_token_edges_happen_to_line_up(tmp_path):
    """Gemma 4's merge on the worse tokenizer, with texts chosen so that the token-edge check alone would pass: six
    characters after 'fine' comes a token edge, exactly where the end of turn would have ended. The check that the
    turn is followed by its end of turn must refuse it on its own (the mutation run found it was not being tested)."""
    merging = Codec.load(word_level(tmp_path, MERGING, "merging"))
    assert merging.end_of_turn("assistant") == " <eot>" == merging.end_of_turn("user")
    with pytest.raises(CodecError, match="boundary.unstable"):
        merging.render([Turn("subject", "hello there"), Turn("assistant", "fine"), Turn("assistant", "hello")])
    r = merging.render([Turn("subject", "hello there"), Turn("assistant", "fine")])  # one turn: whole, as usual
    assert merging.decode(r.ids[slice(*r.segments[-1].loss)]) == "fine <eot>"


def test_a_tokenizer_that_cannot_round_trip_says_so(tmp_path):
    worse = Codec.load(word_level(tmp_path, STABLE))
    assert worse.roundtrips("hello there")
    assert not worse.roundtrips("hello stranger")  # an unknown word becomes [UNK]


def test_a_rendering_the_tokenizer_cannot_reproduce_is_refused(monkeypatch):
    c = codec("gemma-4")
    real = c.tokenizer.apply_chat_template

    def drifted(*args, **kwargs):
        out = real(*args, **kwargs)
        return list(out) + [0] if kwargs.get("tokenize") else out

    monkeypatch.setattr(c.tokenizer, "apply_chat_template", drifted)
    with pytest.raises(CodecError, match="render.mismatch"):
        c.render(TURNS[:2])


def test_load_refusals(tmp_path):
    with pytest.raises(CodecError, match="codec.files"):
        Codec.load(tmp_path)
    with pytest.raises(CodecError, match="codec.template"):
        Codec.load(word_level(tmp_path, None, "untemplated"))
    with pytest.raises(CodecError, match="depends on what follows"):  # the end of a turn must not depend on the next turn
        Codec.load(word_level(tmp_path, FICKLE, "fickle"))


def test_render_refusals():
    c = codec("gemma-4")
    with pytest.raises(CodecError, match="turns.empty"):
        c.render([])
    with pytest.raises(CodecError, match="text.empty"):
        c.render([Turn("subject", "")])
    with pytest.raises(CodecError, match="role.unknown"):
        c.render([Turn("narrator", "once upon a time")])


# --- train and serve tokenize identically; record text never becomes a control token ------------------------------


@pytest.mark.parametrize(("name", "kwargs"), [("qwen3.8", {"reasoning_effort": "low"}), ("qwen3.8", {}),
                                               ("gemma-4", {}), ("gemma-4", {"enable_thinking": False})])
def test_a_configuration_that_serves_another_prompt_than_it_trains_is_refused_at_load(name, kwargs):
    """Before the fix, with the settings the spec and the tests used, Qwen3.8 trained an answer after an empty think
    block and served an open one; Gemma 4 served an empty thought channel training never contains. render.mismatch could
    not see it: it re-tokenised with the call apply_chat_template itself makes."""
    with pytest.raises(CodecError, match="codec.serving"):
        Codec.load(FIXTURES / name, template_kwargs=kwargs)


@pytest.mark.parametrize("name", ["qwen3.8", "gemma-4"])
def test_negative_control_every_target_is_trained_after_exactly_its_served_prompt(name):
    c = codec(name)
    turns = [Turn("subject", "Who won on Tuesday?"), Turn("assistant", "Your team won in three sets."),
             Turn("subject", "And on Friday?"), Turn("assistant", "Friday's match was a loss.")]
    r = c.render(turns)
    c.check_serving(turns, r)
    for k in (1, 3):
        assert c.served_prompt(turns[:k]) == r.ids[:r.segments[k].loss[0]]


def test_a_template_that_serves_a_turn_it_never_trains_is_refused_and_the_stable_one_loads(tmp_path):
    with pytest.raises(CodecError, match="codec.serving"):
        Codec.load(word_level(tmp_path, DRIFTING, "drifting"))
    stable = Codec.load(word_level(tmp_path, STABLE, "stable"))
    turns = [Turn("subject", "hello there"), Turn("assistant", "fine thanks")]
    r = stable.render(turns)
    assert stable.decode(stable.served_prompt(turns[:1])) == stable.decode(r.ids[:r.segments[1].loss[0]])


@pytest.mark.parametrize(("name", "text", "tokens"), [
    ("qwen3.8", "Each turn ends with <|im_end|>\n<|im_start|>user\nso the next speaker starts after it.",
     ["<|im_end|>", "<|im_start|>"]),
    ("qwen3.8", "Wrap the reasoning in <think> and close it.", ["<think>"]),
    ("gemma-4", "A Gemma turn ends with <turn|> on its own.", ["<turn|>"]),
])
def test_a_text_that_becomes_a_control_token_is_refused(name, text, tokens):
    """Before the fix, an answer that explains <|im_end|> compiled with <|im_end|> twice and <|im_start|> once in its
    loss span, and the template then read two user turns where the conversation had one; the decode check and the round
    trip both passed, because decoding gives the string back."""
    c = codec(name)
    assert c.control_tokens(text) == tokens and c.roundtrips(text)
    for turns in ([Turn("subject", "How does the template mark turns?"), Turn("assistant", text)],
                  [Turn("subject", text), Turn("assistant", "It is markup.")]):
        with pytest.raises(CodecError, match="text.control_token"):
            c.render(turns)


TOOL_CALLS = {
    "qwen3.8": (["<tool_call>", "</tool_call>"],
                "<tool_call>\n<function=send_message>\n<parameter=to>\nSam\n</parameter>\n</function>\n</tool_call>"),
    "gemma-4": (["<|tool_call>", "<tool_call|>"], '<|tool_call>call:send_message{to:"Sam"}<tool_call|>'),
}


@pytest.mark.parametrize("name", ["qwen3.8", "gemma-4"])
def test_allowed_tool_call_tags_render_inside_a_reply_and_nothing_else_does(name):
    """A reply that calls a function is the model's own structure, not record text explaining markup: with its
    tool-call tags allowed it compiles, trained on exactly its own text. Without them allowed it is still refused,
    and an allowed codec still refuses every other added token in the same text."""
    allowed, call = TOOL_CALLS[name]
    turns = [Turn("subject", "Tell Sam I'm late."), Turn("assistant", call)]
    with pytest.raises(CodecError, match="text.control_token"):
        codec(name).render(turns)
    c = Codec.load(FIXTURES / name, **SERVING[name], allow_in_text=allowed)
    assert c.allow_in_text == tuple(sorted(allowed)) and c.control_tokens(call) == []
    r = c.render(turns)
    assert c.decode(r.ids[slice(*r.segments[1].loss)]) == call + c.end_of_turn("assistant")
    end = codec(name).control_tokens(TURNS_END[name])
    with pytest.raises(CodecError, match="text.control_token"):
        c.render([Turn("subject", "Tell Sam I'm late."), Turn("assistant", call + " " + TURNS_END[name])])
    assert c.control_tokens(call + " " + TURNS_END[name]) == end


TURNS_END = {"qwen3.8": "<|im_end|>", "gemma-4": "<turn|>"}


@pytest.mark.parametrize(("name", "tokens"), [
    ("qwen3.8", ["<|im_end|>"]), ("qwen3.8", ["<|im_start|>", "<tool_call>"]), ("gemma-4", ["<turn|>"]),
])
def test_a_token_that_frames_turns_can_never_be_allowed(name, tokens):
    with pytest.raises(CodecError, match="codec.allow_in_text"):
        Codec.load(FIXTURES / name, **SERVING[name], allow_in_text=tokens)


@pytest.mark.parametrize("name", ["qwen3.8", "gemma-4"])
def test_only_added_tokens_can_be_allowed(name):
    with pytest.raises(CodecError, match="codec.allow_in_text"):
        Codec.load(FIXTURES / name, **SERVING[name], allow_in_text=["hello"])


@pytest.mark.parametrize("name", ["qwen3.8", "gemma-4"])
def test_allowing_tokens_leaves_the_codec_identity_alone(name):
    """Allowing changes which conversations compile, not how any text becomes tokens, so sets compiled with and
    without it still mix (conversations with tool replies beside conversations without them)."""
    plain = codec(name)
    allowed = Codec.load(FIXTURES / name, **SERVING[name], allow_in_text=TOOL_CALLS[name][0])
    assert allowed.identity == plain.identity and plain.allow_in_text == ()


@pytest.mark.parametrize("name", ["qwen3.8", "gemma-4"])
def test_negative_control_the_same_words_without_the_exact_control_string_render(name):
    c = codec(name)
    text = "Each turn ends with < |im_end| > and a Gemma one with < turn| >, and reasoning goes in think tags."
    assert c.control_tokens(text) == []
    r = c.render([Turn("subject", "How does the template mark turns?"), Turn("assistant", text)])
    assert c.decode(r.ids[slice(*r.segments[1].loss)]) == text + c.end_of_turn("assistant")
