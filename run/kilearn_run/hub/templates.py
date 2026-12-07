"""Chat-template variants: a release's template changed so that training renders exactly what serving sends.

kilearn's codec refuses a template configuration whose served prompt is not the prefix its answers are trained after
(F5 rule 4). Gemma 4's own template has no configuration that is both thinking-off and admissible:

- thinking off (the default, and what `enable_thinking=false` serves): the generation prompt is
  `<|turn>model\\n<|channel>thought\\n<channel|>` — an empty thought channel — while a model turn in the history is
  rendered without one. An answer would be trained after `<|turn>model\\n` and served after the empty channel.
- thinking on (kilearn's fixture configuration): train and serve agree, but the prompt opens with a `<|think|>` system
  turn and the base model thinks. A candidate served with `enable_thinking=false` would meet a prompt it never
  trained after, at every answer.

`gemma4-thinking-off` is the template with one branch added: with thinking off, every model turn that opens starts
with the empty thought channel, in the history as at the generation prompt. That is what Qwen3.8's template does
with its empty `<think>` block. The served prompt of a conversation with no earlier model turn is byte-identical to
the release's own with `enable_thinking=false`; with earlier model turns, the release's template leaves the channel
out of them, so an engine must be given this template (`--chat-template-file`) to serve exactly what was trained.
With thinking on, the variant renders what the release's template renders.

Qwen3.5's template (Qwen/Qwen3.5-0.8B-Base, in its `tokenizer_config.json`) has the same gap. With thinking off (its
default, and `enable_thinking=false`), the generation prompt is `<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n`,
and the last answer of a conversation, after its last user turn, is rendered after the same; an answer before that
is rendered after `<|im_start|>assistant\\n` alone. With thinking on, the served prompt ends in an open `<think>\\n`,
which training never renders. So no template argument admits it. `qwen3.5-thinking-off` adds one branch: with
thinking off, every assistant turn in the history starts with the empty `<think>\\n\\n</think>\\n\\n` block too, as
Qwen3.8's template renders it. As for Gemma 4, the served prompt before a first answer is the release's own, an
engine serving a conversation with earlier answers must be given this template to serve exactly what was trained,
and with thinking on the variant renders what the release's template renders, which the codec still refuses.

A variant is pinned to the SHA-256 of the template it edits and to the text it replaces, found exactly once; another
template is refused, never patched by resemblance. The import records both hashes (`release.json`, `chat_template`).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

__all__ = ["apply", "sha256"]


@dataclass(frozen=True)
class Variant:
    of_sha256: str  # the release template this edits (google/gemma-4-31B-it and -12b-it ship the same file)
    find: str
    replace: str
    why: str


_GEMMA4_FIND = """    {%- if thinking_text and thinking_gate -%}
        {{- '<|channel>thought\\n' + thinking_text + '\\n<channel|>' -}}
    {%- endif -%}
"""
_GEMMA4_REPLACE = """    {%- if thinking_text and thinking_gate -%}
        {{- '<|channel>thought\\n' + thinking_text + '\\n<channel|>' -}}
    {%- elif role == 'model' and not continue_same_model_turn and not enable_thinking -%}
        {{- '<|channel>thought\\n<channel|>' -}}
    {%- endif -%}
"""
_QWEN35_FIND = """        {%- if loop.index0 > ns.last_query_index %}
            {{- '<|im_start|>' + message.role + '\\n<think>\\n' + reasoning_content + '\\n</think>\\n\\n' + content }}
        {%- else %}
            {{- '<|im_start|>' + message.role + '\\n' + content }}
        {%- endif %}
"""
_QWEN35_REPLACE = """        {%- if loop.index0 > ns.last_query_index %}
            {{- '<|im_start|>' + message.role + '\\n<think>\\n' + reasoning_content + '\\n</think>\\n\\n' + content }}
        {%- elif not (enable_thinking is defined and enable_thinking is true) %}
            {{- '<|im_start|>' + message.role + '\\n<think>\\n\\n</think>\\n\\n' + content }}
        {%- else %}
            {{- '<|im_start|>' + message.role + '\\n' + content }}
        {%- endif %}
"""
VARIANTS: dict[str, Variant] = {
    "gemma4-thinking-off": Variant(
        of_sha256="ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4",
        find=_GEMMA4_FIND, replace=_GEMMA4_REPLACE,
        why="with thinking off, a model turn in the history starts with the empty thought channel the generation "
            "prompt ends with, so every answer is trained after exactly its served prompt (kilearn F5 rule 4)"),
    "qwen3.5-thinking-off": Variant(
        of_sha256="273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80",  # Qwen/Qwen3.5-0.8B-Base
        find=_QWEN35_FIND, replace=_QWEN35_REPLACE,
        why="with thinking off, an assistant turn in the history starts with the empty think block the generation "
            "prompt ends with, so every answer is trained after exactly its served prompt (kilearn F5 rule 4)"),
}


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def apply(name: str, template: str) -> tuple[str, dict]:
    """The variant of `template`, and the record of what was done to it."""
    if name not in VARIANTS:
        raise ValueError(f"unknown template variant {name!r}; have {sorted(VARIANTS)}")
    variant = VARIANTS[name]
    if sha256(template) != variant.of_sha256:
        raise ValueError(f"template variant {name!r} edits the template {variant.of_sha256[:12]}…, not "
                         f"{sha256(template)[:12]}…: review the new template and pin the variant to it")
    if template.count(variant.find) != 1:
        raise ValueError(f"template variant {name!r}: the text it replaces occurs {template.count(variant.find)} times")
    edited = template.replace(variant.find, variant.replace)
    return edited, {"variant": name, "release_sha256": variant.of_sha256, "sha256": sha256(edited), "why": variant.why}
