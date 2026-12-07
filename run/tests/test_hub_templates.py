"""Chat-template variants (kilearn_run.hub.templates): an edit pinned to the template it edits, and the thinking-off
variants of Gemma 4 and Qwen3.5, which make training render exactly what serving sends.

The Gemma 4 and Qwen3.5 cases read kilearn's tokenizer fixtures from the checkout (kilearn/tests/fixtures), whose chat
templates are the ones the releases ship (Qwen3.5's inside its tokenizer_config.json); where the checkout is not there
(a staged copy of these tests) they are skipped. The other cases need no fixture."""

import dataclasses
import hashlib
from pathlib import Path

import pytest

from kilearn_run.hub import templates

pytestmark = pytest.mark.t0

GEMMA4 = Path(__file__).resolve().parents[2] / "kilearn" / "tests" / "fixtures" / "tokenizers" / "gemma-4"
needs_gemma4 = pytest.mark.skipif(not GEMMA4.is_dir(), reason="kilearn's Gemma 4 tokenizer fixture is not here")
QWEN35 = GEMMA4.parent / "qwen3.5"
needs_qwen35 = pytest.mark.skipif(not QWEN35.is_dir(), reason="kilearn's Qwen3.5 tokenizer fixture is not here")


def gemma_tokenizer(tmp_path, variant=None) -> Path:
    """kilearn's Gemma 4 tokenizer fixture, whose chat template is the file the release ships (same SHA-256)."""
    import shutil

    folder = tmp_path / f"tokenizer-{variant or 'release'}"
    folder.mkdir()
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        shutil.copy2(GEMMA4 / name, folder / name)
    if variant:
        edited, _ = templates.apply(variant, (folder / "chat_template.jinja").read_text(encoding="utf-8"))
        (folder / "chat_template.jinja").write_text(edited, encoding="utf-8")
    return folder


def exchange():
    from kilearn.codec import Turn

    return [Turn("system", "You draft replies."), Turn("other_person", "Can we move Thursday?"),
            Turn("assistant", "Friday at 10 works."), Turn("other_person", "See you then."), Turn("assistant", "Yes.")]


@needs_gemma4
def test_the_release_template_with_thinking_off_is_refused_and_the_variant_is_admitted(tmp_path):
    from kilearn.codec import Codec, CodecError

    with pytest.raises(CodecError, match="codec.serving"):
        Codec.load(gemma_tokenizer(tmp_path), template_kwargs={"enable_thinking": False})
    codec = Codec.load(gemma_tokenizer(tmp_path, "gemma4-thinking-off"), template_kwargs={"enable_thinking": False})
    turns = exchange()
    rendered = codec.render(turns)
    codec.check_serving(turns, rendered)  # every answer is trained after exactly its served prompt
    assert rendered.text.count("<|turn>model\n<|channel>thought\n<channel|>") == 2
    spans = [codec.decode(rendered.ids[s.loss[0]:s.loss[1]]) for s in rendered.segments if s.loss]
    assert spans == ["Friday at 10 works.<turn|>\n", "Yes.<turn|>\n"]  # the empty channel carries no loss


@needs_gemma4
def test_the_variant_serves_the_release_prompt_before_a_first_answer_and_is_the_release_template_with_thinking_on(tmp_path):
    from kilearn.codec import Codec

    release = Codec.load(gemma_tokenizer(tmp_path), template_kwargs={"enable_thinking": True})
    variant = Codec.load(gemma_tokenizer(tmp_path, "gemma4-thinking-off"), template_kwargs={"enable_thinking": False})
    first = [{"role": "system", "content": "You draft replies."}, {"role": "user", "content": "Can we move Thursday?"}]
    later = first + [{"role": "assistant", "content": "Friday at 10 works."}, {"role": "user", "content": "See you then."}]
    served = lambda codec, messages, **kw: codec.tokenizer.apply_chat_template(messages, tokenize=False,  # noqa: E731
                                                                              add_generation_prompt=True, **kw)
    assert served(variant, first, enable_thinking=False) == served(release, first, enable_thinking=False)
    assert served(variant, first, enable_thinking=False).endswith("<|turn>model\n<|channel>thought\n<channel|>")
    # with an earlier model turn the release's template leaves the channel out of the history: the one difference
    assert served(variant, later, enable_thinking=False) != served(release, later, enable_thinking=False)
    assert served(variant, later, enable_thinking=False).replace("<|turn>model\n<|channel>thought\n<channel|>Friday",
                                                                 "<|turn>model\nFriday") \
        == served(release, later, enable_thinking=False)
    for messages in (first, later):
        assert served(variant, messages, enable_thinking=True) == served(release, messages, enable_thinking=True)


def qwen35_tokenizer(tmp_path, variant=None) -> Path:
    """kilearn's Qwen3.5 tokenizer fixture, the release's own files; its chat template is in tokenizer_config.json. A
    variant is written as chat_template.jinja, which the tokenizer reads first, as an import writes it."""
    import shutil

    folder = tmp_path / f"qwen35-{variant or 'release'}"
    folder.mkdir()
    for name in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copy2(QWEN35 / name, folder / name)
    if variant:
        edited, _ = templates.apply(variant, qwen35_template())
        (folder / "chat_template.jinja").write_text(edited, encoding="utf-8")
    return folder


def qwen35_template() -> str:
    import json

    return json.loads((QWEN35 / "tokenizer_config.json").read_text(encoding="utf-8"))["chat_template"]


EMPTY_THINK = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


@needs_qwen35
@pytest.mark.parametrize("arguments", [{}, {"enable_thinking": False}, {"enable_thinking": True}])
def test_the_qwen35_release_template_is_refused_under_every_argument(tmp_path, arguments):
    from kilearn.codec import Codec, CodecError

    with pytest.raises(CodecError, match="codec.serving"):
        Codec.load(qwen35_tokenizer(tmp_path), template_kwargs=arguments)


@needs_qwen35
def test_the_qwen35_variant_is_admitted_with_thinking_off_and_trains_after_the_served_prompt(tmp_path):
    from kilearn.codec import Codec, CodecError

    folder = qwen35_tokenizer(tmp_path, "qwen3.5-thinking-off")
    codec = Codec.load(folder, template_kwargs={"enable_thinking": False})
    assert Codec.load(folder).identity != codec.identity  # thinking off by default too, under another identity
    with pytest.raises(CodecError, match="codec.serving"):  # thinking on serves an open <think>: still refused
        Codec.load(folder, template_kwargs={"enable_thinking": True})
    turns = exchange()
    rendered = codec.render(turns)
    codec.check_serving(turns, rendered)  # every answer is trained after exactly its served prompt
    assert rendered.text.count(EMPTY_THINK) == 2
    spans = [codec.decode(rendered.ids[s.loss[0]:s.loss[1]]) for s in rendered.segments if s.loss]
    assert spans == ["Friday at 10 works.<|im_end|>\n", "Yes.<|im_end|>\n"]  # the empty block carries no loss


@needs_qwen35
def test_the_qwen35_variant_differs_from_the_release_only_in_the_history_and_only_with_thinking_off(tmp_path):
    from transformers import AutoTokenizer  # the release's template is refused by the codec, so it renders here

    release, variant = (AutoTokenizer.from_pretrained(str(qwen35_tokenizer(tmp_path, name)), local_files_only=True)
                        for name in (None, "qwen3.5-thinking-off"))
    assert release.chat_template == qwen35_template() != variant.chat_template  # chat_template.jinja is read first
    first = [{"role": "system", "content": "You draft replies."}, {"role": "user", "content": "Can we move Thursday?"}]
    later = first + [{"role": "assistant", "content": "Friday at 10 works."},
                     {"role": "user", "content": "See you then."}]
    served = lambda tokenizer, messages, **kw: tokenizer.apply_chat_template(messages, tokenize=False,  # noqa: E731
                                                                            add_generation_prompt=True, **kw)
    for thinking_off in ({"enable_thinking": False}, {}):
        assert served(variant, first, **thinking_off) == served(release, first, **thinking_off)
        assert served(variant, first, **thinking_off).endswith(EMPTY_THINK)
        # with an earlier answer the release's template leaves the block out of the history: the one difference
        assert served(variant, later, **thinking_off) != served(release, later, **thinking_off)
        assert served(variant, later, **thinking_off).replace(EMPTY_THINK + "Friday", "<|im_start|>assistant\nFriday") \
            == served(release, later, **thinking_off)
    for messages in (first, later):
        assert served(variant, messages, enable_thinking=True) == served(release, messages, enable_thinking=True)


@needs_qwen35
def test_the_qwen35_variant_is_pinned_to_the_template_the_release_ships():
    shipped = qwen35_template()
    variant = templates.VARIANTS["qwen3.5-thinking-off"]
    assert templates.sha256(shipped) == variant.of_sha256 and shipped.count(variant.find) == 1
    # Qwen3.8's template keeps the empty block in the history already; a relative is refused, never patched
    relative = (QWEN35.parent / "qwen3.8" / "chat_template.jinja").read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="edits the template"):
        templates.apply("qwen3.5-thinking-off", relative)


@pytest.mark.parametrize("name", ["gemma4-thinking-off", "qwen3.5-thinking-off"])
def test_a_variant_is_pinned_to_the_template_it_edits(monkeypatch, name):
    with pytest.raises(ValueError, match="edits the template"):
        templates.apply(name, "{{ another template }}")
    # pinned to that template's hash instead, the text it replaces is not in it
    monkeypatch.setitem(templates.VARIANTS, name, dataclasses.replace(templates.VARIANTS[name],
                                                                      of_sha256=sha256("{{ another template }}")))
    with pytest.raises(ValueError, match="the text it replaces occurs 0 times"):
        templates.apply(name, "{{ another template }}")


def test_an_unknown_variant_is_refused():
    with pytest.raises(ValueError, match="unknown template variant"):
        templates.apply("nothing", "")


# --- the rule, on a template of the test's own --------------------------------------------------------------------

def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def register(monkeypatch, template: str, find: str, replace: str) -> str:
    monkeypatch.setitem(templates.VARIANTS, "example", templates.Variant(
        of_sha256=sha256(template), find=find, replace=replace, why="a test's own edit"))
    return "example"


def test_a_variant_replaces_its_text_and_records_both_hashes(monkeypatch):
    template = "{{ bos }}{% for m in messages %}<{{ m.role }}>{{ m.content }}{% endfor %}"
    name = register(monkeypatch, template, "<{{ m.role }}>", "<{{ m.role }}|>")
    edited, record = templates.apply(name, template)
    assert edited == "{{ bos }}{% for m in messages %}<{{ m.role }}|>{{ m.content }}{% endfor %}"
    assert record == {"variant": "example", "release_sha256": sha256(template), "sha256": sha256(edited),
                      "why": "a test's own edit"}
    assert record["sha256"] == templates.sha256(edited) != record["release_sha256"]


@pytest.mark.parametrize("times", [0, 2])
def test_a_variant_whose_text_is_not_found_exactly_once_is_refused(monkeypatch, times):
    template = "head " + "{{ x }} " * times + "tail"
    name = register(monkeypatch, template, "{{ x }}", "{{ y }}")
    with pytest.raises(ValueError, match=f"the text it replaces occurs {times} times"):
        templates.apply(name, template)


@needs_gemma4
def test_the_gemma4_variant_is_pinned_to_the_template_the_release_ships():
    shipped = (GEMMA4 / "chat_template.jinja").read_text(encoding="utf-8")
    variant = templates.VARIANTS["gemma4-thinking-off"]
    assert templates.sha256(shipped) == variant.of_sha256 and shipped.count(variant.find) == 1
