"""The codec: one tokenizer and one chat template, pinned by hash (spec F5).

The only place in the core that calls a tokenizer. A codec renders turns to tokens and says, for every turn, which
tokens are its own and which of them carry loss — the turn's text plus the template's end of turn. It locates each turn
by position (a second rendering with probes in place of the texts gives the template's scaffolding), derives the spans
from character offsets of the rendered text, checks that re-tokenising the rendering reproduces the template's own
tokens, and refuses a turn whose edges do not fall on token edges rather than assign a straddling token by guess.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

from kilearn import manifest as mf

__all__ = ["Codec", "CodecError", "ROLES", "Segment", "TOKENIZER_FILES", "Turn"]


VERSION = "kiln.codec/1"
# Tokenizer files, as the HF layout names them. Provenance files (NOTICE.json, LICENSE) are not part of the identity.
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json",
                   "vocab.json", "merges.txt", "tokenizer.model", "chat_template.jinja")
# Record author kinds and the two compiler roles, mapped to the template's roles. `context` is a user turn: both
# fixture templates accept consecutive user turns, and one of them refuses a system turn anywhere but first.
ROLES = {"subject": "user", "other_person": "user", "assistant": "assistant", "system": "system", "context": "user"}
PROBES = ("kiln codec probe seven three alpha", "kiln codec probe nine one delta", "kiln codec probe four six gamma")


class CodecError(ValueError):
    """A refusal, with the F5 code that names it."""

    def __init__(self, code: str, detail: str):
        self.code = code
        super().__init__(f"{code}: {detail}")


@dataclass(frozen=True)
class Turn:
    role: str  # a record author kind (subject, assistant, other_person) or a compiler role (system, context)
    text: str


@dataclass(frozen=True)
class Segment:
    """One turn's tokens in a rendering. Segments tile the rendering: [start, end). For a target role, [loss_start,
    loss_end) is the turn's text plus the template's end of turn — the tokens that carry loss."""

    role: str
    start: int
    end: int
    loss: tuple[int, int] | None


@dataclass(frozen=True)
class Rendered:
    ids: list[int]
    segments: list[Segment]
    text: str


class Codec:
    def __init__(self, directory: Path, tokenizer, template: str, options: dict, tokenizer_sha256: str,
                 chat_codec_sha256: str):
        self.directory, self.tokenizer, self.template, self.options = directory, tokenizer, template, options
        self.tokenizer_sha256, self.chat_codec_sha256 = tokenizer_sha256, chat_codec_sha256
        self._suffix: dict[str, str] = {}
        self._merges: dict[str, bool] = {}  # merges(role), measured once a codec
        # Every added token is a control token of the template (turn markers, think and tool tags, image pads): the
        # tokenizer matches them in raw text before anything else. The unknown-word token is a round-trip failure.
        self._control = {i for i in tokenizer.added_tokens_decoder if i != tokenizer.unk_token_id}
        self.allow_in_text: tuple[str, ...] = ()  # added tokens a turn's text may contain (load's allow_in_text)

    @classmethod
    def load(cls, directory: str | Path, *, template_kwargs: Mapping | None = None, roles: Mapping[str, str] | None = None,
             add_generation_prompt: bool = False, allow_in_text: Sequence[str] = ()) -> "Codec":
        """A codec from a directory of tokenizer files. Every option that changes rendering is part of its identity:
        templates have defaults (one fixture's injects a reasoning-effort instruction), so they are pinned explicitly.

        `allow_in_text` names added tokens a turn's text may contain, as a model's own structured output does: tool-call
        tags in a reply that calls a function. Every other added token is still refused in text, and a token the
        template uses to frame turns can never be allowed. It changes which conversations compile, not how any text
        becomes tokens, so it is not part of the codec's identity; it is kept as `codec.allow_in_text`."""
        from transformers import AutoTokenizer

        directory = Path(directory)
        files = {name: mf.file_entry(directory / name)["sha256"] for name in TOKENIZER_FILES if (directory / name).is_file()}
        if "tokenizer.json" not in files:
            raise CodecError("codec.files", f"no tokenizer.json in {directory}")
        tokenizer = AutoTokenizer.from_pretrained(str(directory), local_files_only=True)
        if not getattr(tokenizer, "is_fast", False):
            raise CodecError("codec.files", "a fast tokenizer (tokenizer.json) is required: spans come from offsets")
        template = tokenizer.chat_template
        if not isinstance(template, str) or not template.strip():
            raise CodecError("codec.template", f"{directory} has no chat template; a codec is a tokenizer and a template")
        options = {"roles": dict(roles or ROLES), "template_kwargs": dict(template_kwargs or {}),
                   "add_generation_prompt": bool(add_generation_prompt), "padding_side": tokenizer.padding_side,
                   "bos_token": tokenizer.bos_token, "eos_token": tokenizer.eos_token}
        tokenizer_sha256 = mf.sha256_bytes(mf.canonical_json(files))
        identity = {"version": VERSION, "tokenizer_sha256": tokenizer_sha256,
                    "template_sha256": hashlib.sha256(template.encode("utf-8")).hexdigest(), "options": options}
        codec = cls(directory, tokenizer, template, options, tokenizer_sha256, mf.sha256_bytes(mf.canonical_json(identity)))
        for role in ("user", "assistant"):  # the roles every template must render; a failure refuses the codec at load
            codec.end_of_turn(role)
        # Train and serve tokenize identically (F5 rule 4): on a two-exchange probe, every answer must be trained after
        # exactly the prompt serving renders for the turns before it. Qwen3.8 with a reasoning effort trains after an
        # empty think block and serves an open one; Gemma 4 with thinking off serves an empty thought channel that
        # training never contains. Such a configuration is refused here, before anything is compiled.
        probe = [Turn("subject", PROBES[0]), Turn("assistant", PROBES[1]), Turn("subject", PROBES[2]),
                 Turn("assistant", PROBES[0])]
        rendered = codec.render(probe)
        try:
            codec.check_serving(probe, rendered)
        except CodecError as error:
            if error.code != "render.serving":
                raise
            raise CodecError("codec.serving", f"with template arguments {options['template_kwargs']}, {error}") from None
        codec._allow_in_text(allow_in_text, rendered, probe)
        return codec

    def _allow_in_text(self, tokens: Sequence[str], rendered: "Rendered", probe: list) -> None:
        """Let these added tokens through the control-token check. Each must be an added token of this tokenizer, and
        none may be one the template frames turns with: a token in the rendered probe conversation (whose texts are
        plain words, so every added token there is scaffolding), in its served prompt, or the tokenizer's bos, eos or
        pad."""
        self.allow_in_text = tuple(sorted(set(tokens)))
        if not self.allow_in_text:
            return
        ids = {}
        for t in self.allow_in_text:
            i = self.tokenizer.convert_tokens_to_ids(t)
            if not isinstance(i, int) or i not in self._control or self.tokenizer.convert_ids_to_tokens(i) != t:
                raise CodecError("codec.allow_in_text", f"{t!r} is not an added token of this tokenizer")
            ids[t] = i
        framing = {i for i in rendered.ids if i in self._control}
        framing |= {i for i in self.served_prompt(probe[:1]) if i in self._control}
        framing |= {i for i in (self.tokenizer.bos_token_id, self.tokenizer.eos_token_id, self.tokenizer.pad_token_id)
                    if i is not None}
        framed = sorted(t for t, i in ids.items() if i in framing)
        if framed:
            raise CodecError("codec.allow_in_text", f"{framed} frame turns in this template and can never be allowed in text")
        self._control -= set(ids.values())

    @property
    def identity(self) -> dict:
        return {"tokenizer_sha256": self.tokenizer_sha256, "chat_codec_sha256": self.chat_codec_sha256}

    # --- rendering ------------------------------------------------------------------------------------------------

    def _template_role(self, role: str) -> str:
        try:
            return self.options["roles"][role]
        except KeyError:
            raise CodecError("role.unknown", f"{role!r} is not in the codec's role table {sorted(self.options['roles'])}") from None

    def _text(self, messages: list[dict]) -> str:
        return self.tokenizer.apply_chat_template(messages, tokenize=False,
                                                  add_generation_prompt=self.options["add_generation_prompt"],
                                                  **self.options["template_kwargs"])

    def end_of_turn(self, template_role: str) -> str:
        """What the template emits after a turn's text, measured: the common prefix of the text that follows a probe
        turn when it is last and when a turn of the other role follows (two user turns in a row are also a case: the
        compiler's context turn precedes the user's). It must be non-empty and exactly what follows a final turn, or
        turn endings would depend on what comes next. A system turn, which some templates allow only first and never
        last, takes the user turn's ending and must be seen to be followed by it."""
        if template_role in self._suffix:
            return self._suffix[template_role]
        lead = [{"role": "user", "content": PROBES[0]}] if template_role == "assistant" else []
        probe = {"role": template_role, "content": PROBES[1]}
        followers = {"user": (None, "assistant", "user"), "assistant": (None, "user"), "system": ("user",)}.get(
            template_role, (None, "user"))
        tails = []
        for follower in followers:
            after = [{"role": follower, "content": PROBES[2]}] if follower else []
            try:
                text = self._text(lead + [probe] + after)
            except Exception as error:
                raise CodecError("codec.template", f"the template cannot render a {template_role!r} turn: {error}") from None
            if text.count(PROBES[1]) != 1:
                raise CodecError("codec.template", f"the template does not render a {template_role!r} turn's text verbatim")
            tails.append(text[text.index(PROBES[1]) + len(PROBES[1]):])
        if template_role == "system":
            suffix = self.end_of_turn("user")
            if not all(tail.startswith(suffix) for tail in tails):
                raise CodecError("codec.template", "a system turn does not end the way a user turn does")
        else:
            suffix = tails[0]
            for tail in tails[1:]:
                n = 0
                while n < min(len(suffix), len(tail)) and suffix[n] == tail[n]:
                    n += 1
                suffix = suffix[:n]
            if not suffix or suffix != tails[0]:
                raise CodecError("codec.template", f"the end of a {template_role!r} turn depends on what follows it: {tails!r}")
        self._suffix[template_role] = suffix
        return suffix

    def merges(self, role: str) -> bool:
        """Whether the template merges two turns of `role` in a row into one (measured once a codec, and kept).

        `render` refuses such a conversation (`boundary.unstable`: the first turn is not followed by its end of turn),
        so a caller whose conversations hold one speaker's turns in a row joins them before rendering when this is
        true. `role` is a role of the codec's table, which the caller supplies at load. The probe is a user turn, when
        `role` is not one itself, then two `role` turns; any other refusal of it is raised, never read as an answer."""
        if role not in self._merges:
            lead = []
            if self._template_role(role) != "user":
                user = next((r for r, t in self.options["roles"].items() if t == "user"), None)
                if user is None:
                    raise CodecError("role.unknown", "no role of the codec's table is a user turn to open the probe")
                lead = [Turn(user, PROBES[0])]
            try:
                self.render(lead + [Turn(role, PROBES[1]), Turn(role, PROBES[2])])
                self._merges[role] = False
            except CodecError as error:
                if error.code != "boundary.unstable":
                    raise
                self._merges[role] = True
        return self._merges[role]

    def render(self, turns: Sequence[Turn], *, target: str = "assistant") -> Rendered:
        """Tokens for `turns`, with each turn's segment and, for `target` turns, the loss span."""
        if not turns:
            raise CodecError("turns.empty", "nothing to render")
        for turn in turns:
            if not isinstance(turn.text, str) or not turn.text:
                raise CodecError("text.empty", f"a {turn.role!r} turn has no text")
        messages = [{"role": self._template_role(t.role), "content": t.text} for t in turns]
        probes = [f"kilncodecprobe{k}z" for k in range(len(turns))]
        try:
            text = self._text(messages)
            expected = self.tokenizer.apply_chat_template(
                messages, tokenize=True, return_dict=False, add_generation_prompt=self.options["add_generation_prompt"],
                **self.options["template_kwargs"])
            # The same conversation with a distinct probe in place of every text. What lies between the probes is the
            # template's own scaffolding, so each turn's text is located by position, never by searching for it: a
            # short text also occurs inside an injected system prompt or a role name.
            layout = self._text([{**m, "content": p} for m, p in zip(messages, probes)])
        except CodecError:
            raise
        except Exception as error:
            raise CodecError("render.failed", str(error)[:200]) from None
        encoded = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        ids, offsets = list(encoded["input_ids"]), list(encoded["offset_mapping"])
        if ids != list(expected):
            raise CodecError("render.mismatch", "re-tokenising the rendered text does not reproduce the template's tokens")
        starts, ends = {}, {}
        for k, (a, b) in enumerate(offsets):
            starts.setdefault(a, k)
            ends[b] = k + 1
        control = [(k, a, b) for k, (a, b) in enumerate(offsets) if ids[k] in self._control]
        segments, cursor, laid, previous_end = [], 0, 0, 0
        for turn, message, probe in zip(turns, messages, probes):
            found = layout.find(probe, laid)
            scaffold = layout[laid:found] if found >= 0 else None
            at = cursor + len(scaffold) if scaffold is not None else -1
            if at < 0 or text[cursor:at] != scaffold or text[at:at + len(turn.text)] != turn.text:
                raise CodecError("turn.unlocated", f"the template did not render a {turn.role!r} turn's text verbatim")
            laid = found + len(probe)
            suffix = self.end_of_turn(message["role"])
            after = at + len(turn.text)
            inside = [self.tokenizer.convert_ids_to_tokens(ids[k]) for k, a, b in control if a < after and b > at]
            if inside:  # a text about <|im_end|> would end its own turn and open another
                raise CodecError("text.control_token", f"a {turn.role!r} turn's text becomes the control tokens {inside}; "
                                                       "record text never becomes template structure")
            if text[after:after + len(suffix)] != suffix:
                raise CodecError("boundary.unstable", f"a {turn.role!r} turn is not followed by its end of turn {suffix!r}")
            end_char = after + len(suffix)
            if at not in starts or end_char not in ends:
                raise CodecError("boundary.unstable", f"a token straddles the edge of a {turn.role!r} turn")
            loss = (starts[at], ends[end_char]) if turn.role == target else None
            segments.append(Segment(turn.role, previous_end, ends[end_char], loss))
            previous_end, cursor = ends[end_char], after
        if previous_end != len(ids):  # a generation prompt, or trailing template text: it belongs to the last turn
            last = segments[-1]
            segments[-1] = Segment(last.role, last.start, len(ids), last.loss)
        return Rendered(ids, segments, text)

    def served_prompt(self, turns: Sequence[Turn]) -> list[int]:
        """The tokens a serving engine sends before it generates the next turn: the conversation so far, rendered with
        the template's generation prompt under the codec's own template arguments, tokenized as the template does."""
        messages = [{"role": self._template_role(t.role), "content": t.text} for t in turns]
        try:
            return list(self.tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False,
                                                           add_generation_prompt=True, **self.options["template_kwargs"]))
        except Exception as error:
            raise CodecError("render.failed", str(error)[:200]) from None

    def check_serving(self, turns: Sequence[Turn], rendered: Rendered) -> None:
        """Every target of a rendering is trained after exactly what serving sends before it: the served prompt for
        the turns before the target equals the rendering's tokens up to the target's loss span (F5 rule 4).
        `render.serving` names the first target that is not."""
        for k, (turn, segment) in enumerate(zip(turns, rendered.segments)):
            if segment.loss is None:
                continue
            if k == 0:
                raise CodecError("render.serving", f"a {turn.role!r} target with no turn before it has no served prompt")
            served, trained = self.served_prompt(turns[:k]), rendered.ids[:segment.loss[0]]
            if served != trained:
                raise CodecError("render.serving", f"the {turn.role!r} turn at {k} is trained after "
                                                   f"{self.decode(trained[-6:])!r} and served after {self.decode(served[-6:])!r}")

    # --- text ------------------------------------------------------------------------------------------------------

    def decode(self, ids: Sequence[int]) -> str:
        return self.tokenizer.decode(list(ids), skip_special_tokens=False, clean_up_tokenization_spaces=False)

    def roundtrips(self, text: str) -> bool:
        """detokenize(tokenize(text)) == text — a tokenizer with an unknown token fails this."""
        return self.decode(self.tokenizer(text, add_special_tokens=False)["input_ids"]) == text

    def control_tokens(self, text: str) -> list[str]:
        """The control tokens `text` would become: an answer that explains `<|im_end|>` would otherwise compile with a
        real end of turn inside its loss span, and the decode check would pass, because decoding gives the string
        back. A text that becomes none returns an empty list."""
        ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        return [self.tokenizer.convert_ids_to_tokens(i) for i in ids if i in self._control]
