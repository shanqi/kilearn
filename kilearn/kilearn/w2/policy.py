"""The on-policy stages of a two-bit run: the student writes continuations of prompts with its hard two-bit weights,
and one policy-gradient step follows from what it wrote. Two commands, one signal (signals.PolicyGradient), two
advantages:

    opd   the 16-bit teacher scores the student's own tokens, and the advantage is −(log π_student − log π_teacher) at
          each of them: the step lowers the reverse KL to the teacher on text the student itself writes
    rl    a checker gives each continuation a reward, and the advantage is the reward minus the mean reward of the
          continuations of the same prompt (advantages.grpo); with --anchor, the forward KL to the teacher's top-K
          on the same tokens is added, so the student earns reward without leaving the teacher

    python -m kilearn.cli.w2_policy opd --student <two-bit artifact> --teacher <16-bit artifact> --prompts p.safetensors \\
        --held-out held.safetensors --steps 40 --eos <id> --log opd.jsonl
    python -m kilearn.cli.w2_policy rl ... --anchor 0.1     # prompts with an `answers` tensor: the answer-key checker

The sampler draws at temperature 1 from the student's own forward under the student's precision contract — the
same two-bit weights the step then trains, a token at a time with the model's cache — and records the
log-probability each token was drawn with; the step's importance ratio is against that record. One prompt gives
`--samples` continuations, a group; a step is `--prompts-per-step` groups, written together (prompts padded on
the left under an attention mask) and then trained on `--pass-rows` rows at a time: groups that fit one pass
are put together, padded on the right with nothing to train on (`passes_of`).

Prompts are a safetensors file: `input_ids` [N, P], each row padded after its `length` [N]; a prompt ends where
the model is to start writing. For the built-in checker of `rl`, `answers` [N, A, L] holds up to A accepted
answers a prompt as token IDs, padded with −1: the reward is 1 for a continuation that is exactly one of them and
then ends, else 0. Any other checker is a Python function handed to `train(args, reward=...)` by the task's own
program: `reward(prompts, index, responses)` returns one number for each `(tokens, ended)` of `responses`; prompt `index`
of `prompts` is prompt `prompts.index[index]` of its file.

The student may hold its weights on two-bit linears (a `w2` contract) or on frozen-code grids (`kilearn.w2.vq`, the
site map its artifact carries), or both. For frozen-code grids `--lr-vq KIND=RATE` names the parts that train (codebooks,
row scales, affine scales and minimums, the rotation's angles); the codes stay. While it writes, each held parameter is
decoded once (`vq.hold_decoded`; a writer's copy for good), every save and published version carries the site map, and the
saved student loads held as the start did.

Held-out numbers at fixed step intervals, on held-out prompts with fixed seeds: the reverse KL to the teacher on
the student's own continuations, exact over the vocabulary at every written token; the mean reward; the share of
continuations that end before the limit and their mean length; and, with --plain-held-out, the pilot's KL.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import os
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import MethodType
from typing import Callable, Collection, Sequence

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn
from transformers import StaticCache
from transformers.cache_utils import StaticLayer

from kilearn import advantages as ka
from kilearn import checkpoint as ck
from kilearn import data as kd
from kilearn import loop
from kilearn import manifest as mf
from kilearn import mesh as kmesh
from kilearn import model as km
from kilearn import onboard
from kilearn import params as kp
from kilearn import rollout as kr
from kilearn import scoring
from kilearn import signals as ks
from kilearn import teacher as kt
from kilearn import w2
from kilearn.w2 import distill, vq
from kilearn.w2.codec import _float64
from kilearn.w2.sft import _ratio

__all__ = ["Prompts", "ROLLOUTS", "RUN", "decode_in_graphs", "evaluate", "hold_for_good", "main", "parser", "part_seed",
           "read_parts", "read_prompts", "read_step", "responses", "reverse_kl", "rewards_of", "rollouts",
           "sample_groups", "sample_staged", "staging_of", "step_file", "step_files", "step_parts", "train", "write",
           "write_step"]


EVAL_SEED = 7_000_003  # held-out prompts are always continued with the same seeds
EVAL_TOGETHER = 16  # held-out prompts written in one batch
Response = tuple[list[int], bool]  # a continuation's tokens before its end-of-turn token, and whether it ended
Reward = Callable[["Prompts", int, Sequence[Response]], Sequence[float]]


@dataclass(frozen=True)
class Prompts:
    path: str
    ids: torch.Tensor  # [N, P] long, each row padded after its length
    length: torch.Tensor  # [N] long
    answers: torch.Tensor | None  # [N, A, L] long, −1 padded: the accepted answers of the answer-key checker
    index: torch.Tensor  # [N] long: each prompt's place in its file (a checker's own data is in the file's order)
    part: torch.Tensor | None = None  # [N] long, where the file holds one: each prompt's kind (a task family, a mode)


def read_prompts(path: str | Path, longest: int = 0) -> Prompts:
    """The prompts of a file; with `longest`, only those of at most that many tokens, in the file's order."""
    with safe_open(str(path), framework="pt") as f:
        keys = set(f.keys())
        if not {"input_ids", "length"} <= keys or keys - {"input_ids", "length", "part", "answers"}:
            raise ValueError(f"{path} must hold input_ids [N, P] and length [N] (and may hold part and answers); it "
                             f"holds {sorted(keys)}")
        ids, length = f.get_tensor("input_ids"), f.get_tensor("length")
        answers = f.get_tensor("answers") if "answers" in keys else None
        part = f.get_tensor("part") if "part" in keys else None
    if ids.ndim != 2 or ids.is_floating_point() or length.shape != (ids.shape[0],) or length.is_floating_point():
        raise ValueError(f"{path}: input_ids are integers [N, P] and length is one integer a prompt")
    if not len(ids) or bool(((length < 1) | (length > ids.shape[1])).any()) or bool((ids < 0).any()):
        raise ValueError(f"{path}: every prompt holds between 1 and {ids.shape[1]} tokens, all token IDs")
    if answers is not None and (answers.ndim != 3 or answers.shape[0] != ids.shape[0] or answers.is_floating_point()):
        raise ValueError(f"{path}: answers are integers [N, A, L], −1 padded")
    keep = length <= longest if longest else torch.ones(len(ids), dtype=torch.bool)
    if not bool(keep.any()):
        raise ValueError(f"{path}: no prompt is {longest} tokens or shorter")
    if part is not None and (part.shape != (ids.shape[0],) or part.is_floating_point() or bool((part < 0).any())):
        raise ValueError(f"{path}: part is one nonnegative integer a prompt")
    return Prompts(str(path), ids.long()[keep], length.long()[keep], None if answers is None else answers.long()[keep],
                   torch.nonzero(keep).flatten(), None if part is None else part.long()[keep])


def answer_key(prompts: Prompts, index: int, responses: Sequence[Response]) -> list[float]:
    """The built-in checker: 1 for a continuation that is exactly one of the prompt's accepted answers and then ends."""
    if prompts.answers is None:
        raise ValueError(f"{prompts.path} holds no answers: the answer-key checker needs them")
    accepted = {tuple(t for t in row if t >= 0) for row in prompts.answers[index].tolist()} - {()}
    return [1.0 if ended and tuple(tokens) in accepted else 0.0 for tokens, ended in responses]


def bind(reward, teacher: nn.Module, teacher_precision: str) -> None:
    """A checker that scores with the teacher (a judge reads its answer to "is this reply right?") is handed the one
    the stage has loaded, once, before the first step: a checker with a `bind(teacher, precision)` method. A second
    copy of a teacher of tens of gigabytes is what this saves."""
    if reward is not None and callable(getattr(reward, "bind", None)):
        reward.bind(teacher, teacher_precision)


def rewards_of(reward, prompts: Prompts, groups: Sequence[tuple[int, Sequence[Response]]]) -> list[list[float]]:
    """Each group's rewards, one a continuation. A checker with a `step(prompts, groups)` method is asked once for
    all the groups (a judge or a code checker scores many replies in one go for the cost of a few); any other is
    called a prompt at a time, `reward(prompts, index, responses)`. Either way a group gets as many rewards as it
    has continuations, in their order."""
    whole = getattr(reward, "step", None)
    given = whole(prompts, list(groups)) if callable(whole) else [reward(prompts, index, wrote) for index, wrote in groups]
    given = [[float(r) for r in one] for one in given]
    if len(given) != len(groups):
        raise ValueError(f"the checker returned rewards for {len(given)} groups of {len(groups)}")
    for one, (_, wrote) in zip(given, groups):
        if len(one) != len(wrote):
            raise ValueError(f"the checker returned {len(one)} rewards for {len(wrote)} continuations")
    return given


LOOP_PERIOD, LOOP_REPEATS, LOOP_TOKENS = 64, 4, 256
LOOP_TAIL = max(LOOP_REPEATS * LOOP_PERIOD, LOOP_TOKENS) + LOOP_PERIOD  # the most tokens `looping` reads


def looping(tokens: Sequence[int]) -> bool:
    """Whether a continuation ends in a loop: its last 256 tokens or more each equal the token one period before,
    for a period of at most 64 tokens, over four periods or more (a period of one is a token repeated). That is how
    text that will not end looks: the same line, list item or sentence again and again. The span is long so that
    correct repetitive output is let through: an array literal of a hundred zeros, a table's separator row, a few
    identical test lines. A correct answer that repeats one short pattern for 256 tokens or more is still stopped:
    `halted` in the log counts the rows stopped, to see how often."""
    for period in range(1, LOOP_PERIOD + 1):
        span = max(LOOP_REPEATS * period, LOOP_TOKENS)
        if len(tokens) >= span + period and all(tokens[-i] == tokens[-i - period] for i in range(1, span + 1)):
            return True
    return False


@dataclass(frozen=True)
class Only:
    """A signal on the rows of one kind, in a step that holds two kinds (rows the student wrote, and plain rows to
    distil on): its weight is the signal's own where the batch's `kind` field is 1 and zero where it is 0. So the
    signal is normalised over its own rows alone, and the other rows neither train under it nor thin it out. The
    loop asks every signal of every batch for its fields, so every batch carries them all; on the rows a signal
    does not count they are placeholders that nothing reads. `label` names it where two of one class share a step."""

    signal: ks.Signal
    kind: str
    label: str | None = None

    name = property(lambda self: self.label or self.signal.name)
    required_fields = property(lambda self: tuple(self.signal.required_fields) + (self.kind,))
    aggregation = property(lambda self: self.signal.aggregation)
    temperature = property(lambda self: getattr(self.signal, "temperature", None))

    def weight(self, batch: ks.Batch) -> torch.Tensor:
        return self.signal.weight(batch) * batch.fields[self.kind].to(torch.float32)

    def loss(self, scores, batch: ks.Batch) -> torch.Tensor:
        return self.signal.loss(scores, batch)

    def excluded(self, token_logprobs: torch.Tensor, batch: ks.Batch) -> torch.Tensor:
        return self.signal.excluded(token_logprobs, batch)


def of_kind(batch: ks.Batch, written: bool) -> ks.Batch:
    """A batch marked as rows the student wrote or as plain rows, with every field the step's signals ask for: a
    plain row's advantage and sampling record are zeros no signal weighs."""
    like = batch.loss_mask.to(torch.float32)
    fields = {"advantages": torch.zeros_like(like), "sampler_logprobs": torch.zeros_like(like), **batch.fields,
              "written": torch.ones_like(like) if written else torch.zeros_like(like),
              "plain": torch.zeros_like(like) if written else torch.ones_like(like)}
    return ks.Batch(batch.input_ids, batch.labels, batch.loss_mask, fields, batch.teacher)


@contextlib.contextmanager
def held_weights(model: nn.Module, dtype: torch.dtype | None = None, *, islands: Collection[str] = ()):
    """While a continuation is written the weights do not change: each two-bit linear's hard weight is made once
    and held, where its forward would make it again from the master at every token — on a model of billions of
    weights, the whole model's rounding once a token. The output head on a grid is held too (a grid embedding is
    not: it makes only the rows it looks up). The values are the forward's own (`fast_weight`), in `dtype` where
    the contract computes below the master's (the forward's own cast, made once), so the tokens and their
    log-probabilities are the ones the plain forward gives. Let go when the block ends. A linear whose weight
    is held already, for longer than this block (`hold_for_good`, a writer's), is left as it is. A parameter on a
    frozen-code grid is decoded once and held alike (`vq.hold_decoded`), those `islands` names (`vq.in_islands`) in
    their layer's own dtype."""
    mine = []
    try:
        for module in _sites(model):
            if "fast_weight" in module.__dict__:
                continue
            held = module.fast_weight() if dtype is None else module.fast_weight().to(dtype)
            # On the instance, over the method, for this block only. The forward names the flips of its trained
            # signs and the turn of its trained rotation; neither changes while a continuation is written, and the
            # held weight was made with them.
            module.fast_weight = lambda *_, held=held, **__: held
            mine.append(module)
        # Parameters on frozen-code grids (`vq`): each decoded once, where every forward would decode it again.
        with vq.hold_decoded(model, dtype, islands=islands):
            yield
    finally:
        for module in mine:
            module.__dict__.pop("fast_weight", None)


def _sites(model: nn.Module) -> list:
    return [m for m in model.modules() if isinstance(m, w2.W2Linear) and not isinstance(m, w2.GridEmbedding)]


@torch.no_grad()
def hold_for_good(model: nn.Module, dtype: torch.dtype | None = None, *, rotation: bool = False,
                  product: str = "fp32", islands: Collection[str] = ()) -> int:
    """For a model that will never train again in this process (a writer's copy of the student): every two-bit
    linear's weight is made once, as `held_weights` makes it, and held for the model's life, and its master is
    let go. The forward multiplies by the same values as before; what is gone is what they were made from: on a
    27B about 97 GB of masters, where a writer's card held them beside the made weights and stood at 185 of 188
    GB. Returns the bytes let go. The model's parameters are no longer a student that can be saved or trained.

    With `rotation` each linear's rotation of its input is held too, as one matrix (`w2.hold_rotation`): the
    activation is then the staged rotation's to fp32 rounding, not to the bit, and a forward that reads one
    position is hundreds of operations in place of tens of thousands. `product`: how that one product is taken
    (`w2.hold_rotation`; anything but "fp32" is a reader's choice that rounds what it turns).

    A parameter on a frozen-code grid (`vq`) is decoded once and held for good too (`vq.keep_decoded`, those
    `islands` names in their layer's own dtype); nothing of it is let go, as its codes and trained parts are small
    beside the decoded weight."""
    if product != "fp32" and not rotation:
        raise ValueError("a rotation product is a held rotation's: hold the rotation (rotation=True)")
    if rotation:
        w2.hold_rotation(model, product)  # before the masters go: it reads no master, and the weights below are made as before
    freed = 0
    for module in _sites(model):
        if "fast_weight" in module.__dict__:
            continue
        held = module.fast_weight() if dtype is None else module.fast_weight().to(dtype)
        module.fast_weight = lambda *_, held=held, **__: held
        freed += module.weight.numel() * module.weight.element_size()
        module.weight.data = torch.empty(0, dtype=module.weight.dtype, device=module.weight.device)
    vq.keep_decoded(model, dtype, islands=islands)  # frozen-code grids: decoded once and held; their small codes and parts stay
    return freed


# A writer's model may decode in fixed shapes (`decode_in_graphs`): the cache is the model's static one, made at the
# prompt's width plus the tokens to write, and each token's forward reads the same tensors at the same addresses, so on
# a GPU it is captured once a batch as a CUDA graph and replayed (`_StaticStep`). On a CPU the same fixed-shape
# forward runs as it is (the path the tests compare with the growing cache's).
DECODE_GRAPHS = "kilearn_decode_graphs"


def decode_in_graphs(model: nn.Module, on: bool = True) -> None:
    """Ask `sample_groups` to decode this model's tokens in fixed shapes, replayed as CUDA graphs on a GPU: a
    reader's choice (a writer's copy of a student), off unless asked. A token's forward on a large model is tens of
    thousands of small operations, each launched from the host; with few rows the card waits on the launches (a
    27B writer at 8 rows: busy 12% of a token's time, 2026-12-02), and a graph launches them all at once. The same
    weights and the same tokens' cache; what differs is the attention's: it reads every slot of the fixed cache
    under a mask, and sums its terms in another order than over the slots written so far, so the logits agree with
    the growing cache's to rounding, not to the bit."""
    if on:
        model.__dict__[DECODE_GRAPHS] = True
    else:
        model.__dict__.pop(DECODE_GRAPHS, None)


def _capture(device: torch.device) -> bool:
    """Whether a fixed-shape decode is captured and replayed (a GPU), or run as it is (anything else)."""
    return device.type == "cuda"


def _static_cache(model: nn.Module, length: int) -> StaticCache:
    """The model's static cache for `length` positions, whose attention layers keep keys and values each in the dtype
    it comes in, as the growing cache does. transformers makes both slots in the keys' dtype (`StaticLayer.
    lazy_initialization`). Under a bf16 contract the keys leave their norm and rotation in fp32 while the values leave
    their projection in bf16 (autocast), and a bf16 value cannot be copied into an fp32 slot. That was the first card
    run of a 27B writer's fixed-shape decode (12-04), which no fp32 test on a CPU could meet. Storing the values in
    fp32 instead would make the attention read other values than the growing cache's."""
    cache = StaticCache(config=model.config, max_cache_len=length)
    for layer in cache.layers:
        if isinstance(layer, StaticLayer):
            layer.lazy_initialization = MethodType(_own_dtypes, layer)
    return cache


def _own_dtypes(layer, key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs) -> None:
    StaticLayer.lazy_initialization(layer, key_states, value_states, *args, **kwargs)
    if layer.values.dtype != value_states.dtype:
        layer.values = torch.zeros_like(layer.values, dtype=value_states.dtype)
        torch._dynamo.mark_static_address(layer.values)  # as transformers marks its own slots (a fixed address)


class _StaticStep:
    """One token's forward of every row, in fixed shapes: the token, its position and the attention mask are tensors
    written in place, and the cache is the model's static one (`StaticCache`: keys and values at fixed slots, the
    linear-attention states copied in place). With `capture`, the first token runs as it is on a side stream (the
    kernels' first use: their tuning and workspaces), the second is captured as a CUDA graph, and that token and
    every later one are replays of it. The output's logits are the graph's own tensor, overwritten by each replay."""

    def __init__(self, model: nn.Module, cache, seen: torch.Tensor, new: int, capture: bool):
        rows, width = seen.shape
        self.model, self.cache, self.capture = model, cache, capture
        self.token = torch.zeros((rows, 1), dtype=torch.long, device=seen.device)
        self.position = torch.zeros((rows, 1), dtype=torch.long, device=seen.device)
        self.mask = torch.zeros((rows, 1, 1, width + new), dtype=torch.bool, device=seen.device)
        self.mask[:, 0, 0, :width] = seen.bool()
        self.at, self.taken, self.graph, self.out = width, 0, None, None

    def _forward(self):
        # A single token is never padding: the linear-attention layers take no mask (as the model's own mask
        # function gives them in a decode step), the full-attention ones every slot written so far.
        return self.model(input_ids=self.token, past_key_values=self.cache, use_cache=True, position_ids=self.position,
                          attention_mask={"full_attention": self.mask, "linear_attention": None})

    def __call__(self, token: torch.Tensor):
        self.token.copy_(token)
        self.mask[:, 0, 0, self.at] = True  # the slot this token's keys and values are written to
        self.position.fill_(self.at)
        self.at, self.taken = self.at + 1, self.taken + 1
        if not self.capture:
            return self._forward()
        if self.graph is None and self.taken == 1:
            side = torch.cuda.Stream(self.token.device)
            side.wait_stream(torch.cuda.current_stream(self.token.device))
            with torch.cuda.stream(side):
                out = self._forward()
            torch.cuda.current_stream(self.token.device).wait_stream(side)
            return out
        if self.graph is None:
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.out = self._forward()
        self.graph.replay()
        return self.out


def end_ids(eos_token_id: int | Sequence[int] | None) -> list[int]:
    """The end-of-turn IDs, from one ID or several (a model may end a turn with more than one token); [] for none."""
    if eos_token_id is None:
        return []
    ids = [eos_token_id] if isinstance(eos_token_id, int) else list(eos_token_id)
    if not ids or any(type(i) is not int or i < 0 for i in ids):
        raise ValueError("an end-of-turn token is a token ID, or several")
    return ids


@torch.no_grad()
def sample_groups(model: nn.Module, prompts: Sequence[torch.Tensor], rows: int, max_new_tokens: int, *, seed: int,
                  precision: str, eos_token_id: int | Sequence[int] | None = None, stop_loops: bool = False) -> list[ks.Batch]:
    """`rows` continuations of each prompt [P], all written together: drawn at temperature 1 from the model's forward
    under `precision` — for a two-bit student, its hard two-bit weights — one token at a time with the model's cache.
    Prompts of different lengths are padded on the left under an attention mask, so that every row writes its next
    token in the same forward: a token costs one forward of the model however many prompts share it. One batch a
    prompt comes back, over that prompt's own unpadded sequences, as rollout.sample gives: the loss mask on the
    written tokens up to and with a row's first end (`eos_token_id`, one ID or several), and `sampler_logprobs`, the
    log-probability each token was drawn with, from the forward that drew it. Sampling stops when every row has ended.

    With `stop_loops` a row whose last tokens loop (`looping`, read every eight tokens) writes no more: it keeps
    the loop it wrote, carries no loss after it, and has not ended, so a checker gives it nothing. A row that will
    not end otherwise writes to the limit, and with a limit of thousands of tokens that is most of a step's cost.

    A model asked to (`decode_in_graphs`) decodes in fixed shapes: the same tokens' forward with the model's static
    cache, replayed as a CUDA graph on a GPU; its logits agree with the growing cache's to rounding."""
    if not len(prompts) or any(p.ndim != 1 or not len(p) or p.is_floating_point() for p in prompts):
        raise ValueError("a prompt is one row of token IDs [P]")
    if type(rows) is not int or rows < 1 or type(max_new_tokens) is not int or max_new_tokens < 1:
        raise ValueError("rows and max_new_tokens are positive integers")
    device, width = prompts[0].device, max(len(p) for p in prompts)
    ends = torch.tensor(end_ids(eos_token_id), dtype=torch.long, device=device)
    start = torch.zeros((len(prompts) * rows, width), dtype=torch.long, device=device)
    seen = torch.zeros_like(start)
    for g, prompt in enumerate(prompts):
        start[g * rows:(g + 1) * rows, width - len(prompt):] = prompt
        seen[g * rows:(g + 1) * rows, width - len(prompt):] = 1
    padded = not bool(seen.all())  # prompts of one length need no mask, and get none
    with km.in_mode(model, training=False):
        generator = torch.Generator(device=device).manual_seed(seed)
        drawn, record = [], []
        ended = torch.zeros(len(start), dtype=torch.bool, device=device)
        halted = torch.full((len(start),), max_new_tokens, dtype=torch.long, device=device)  # tokens a row keeps
        with held_weights(model, kp.contract(precision).compute, islands=vq.in_islands(model, precision)), kp.compute(
                precision, model, onboard.fp32_modules(model, precision), onboard.lowered(model, precision)):
            # The prompt's forward needs the next token's logits only: the output layer is handed the last position.
            # Over every position they are rows x positions x vocabulary, which for a prompt of thousands of
            # tokens (a long reply being continued, `sample_staged`) is more than a card holds.
            head = model.get_output_embeddings()
            last = head.register_forward_pre_hook(lambda module, inputs: (inputs[0][:, -1:],))
            fixed = bool(model.__dict__.get(DECODE_GRAPHS))
            try:
                if fixed:
                    cache = _static_cache(model, width + max_new_tokens)
                    positions = torch.arange(width, device=device)[None].expand(len(start), -1)
                    out = model(input_ids=start, past_key_values=cache, use_cache=True, position_ids=positions,
                                **({"attention_mask": seen} if padded else {}))
                else:
                    out = model(input_ids=start, use_cache=True, **({"attention_mask": seen} if padded else {}))
            finally:
                last.remove()
            step = _StaticStep(model, cache, seen, max_new_tokens, _capture(device)) if fixed else None
            said = time.monotonic()
            while True:
                if time.monotonic() - said >= PROGRESS_SECONDS:
                    said = time.monotonic()
                    _progress(rows=len(start), written=len(drawn), of=max_new_tokens,
                              still=int((~ended & (halted == max_new_tokens)).sum()), prompt_width=width)
                logits = out.logits[:, -1].float()
                token = torch.multinomial(torch.softmax(logits, dim=-1), 1, generator=generator)
                drawn.append(token)
                record.append(torch.log_softmax(logits, dim=-1).gather(-1, token))
                if len(ends):
                    ended |= torch.isin(token[:, 0], ends)
                if stop_loops and len(drawn) % 8 == 0:
                    so_far = torch.cat(drawn[-LOOP_TAIL:], dim=1).tolist()  # only these can decide a loop
                    for row in (~ended & (halted == max_new_tokens)).nonzero().flatten().tolist():
                        if looping(so_far[row]):
                            halted[row] = len(drawn)
                if len(drawn) == max_new_tokens or bool((ended | (halted < max_new_tokens)).all()):
                    break
                if step is not None:
                    out = step(token)
                    continue
                seen = torch.cat([seen, torch.ones_like(token)], dim=1)
                out = model(input_ids=token, past_key_values=out.past_key_values, use_cache=True,
                            **({"attention_mask": seen} if padded else {}))
    drawn, record, batches = torch.cat(drawn, dim=1), torch.cat(record, dim=1), []
    for g, prompt in enumerate(prompts):
        mine, n = slice(g * rows, (g + 1) * rows), len(prompt)
        full = torch.cat([prompt[None].repeat(rows, 1), drawn[mine]], dim=1)
        input_ids, labels = full[:, :-1], full[:, 1:]
        mask = torch.zeros_like(labels, dtype=torch.bool)
        mask[:, n - 1:] = True
        if len(ends):
            at_end = torch.isin(full[:, n:], ends)
            mask[:, n - 1:] &= ~((at_end.cumsum(1) - at_end.long()) > 0)  # nothing after a row's first end
        mask[:, n - 1:] &= torch.arange(drawn.shape[1], device=device)[None, :] < halted[mine, None]  # nor after a loop
        logprobs = torch.zeros(labels.shape, dtype=torch.float32, device=device)
        logprobs[:, n - 1:] = record[mine]
        batches.append(ks.Batch(input_ids, labels, mask, {"sampler_logprobs": logprobs,
                                                          "sampler_temperature": torch.ones(rows, device=device)}))
    return batches


# The prompt pass of a staged batch reads every row's text so far at once: a row continued at a later stage brings
# thousands of positions, and that pass holds far more memory a position than a token's step does (a 27B writer ran
# out of memory there at reply limits of 8,192, with 175 GiB of tensors). A staged forward holds at most this many
# positions of text read at once (rows times the longest text so far), beside its bound on the positions it writes to.
PREFILL_POSITIONS = 80_000
# A writer writing replies of thousands of tokens can go an hour without a record; it says how far it is at least this
# often (seconds), on its standard error, so that a launcher's watch for silence (a stalled run) is not set off.
PROGRESS_SECONDS = 300


def _progress(**fields) -> None:
    print(json.dumps({"event": "writing", "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **fields}),
          file=sys.stderr, flush=True)


def _stage_seed(seed: int, stage: int, batch: int) -> int:
    """The seed of one forward batch of a staged step: the step's own for the first, so that a step written in one
    batch is the step `sample_groups` writes."""
    return (seed + 1_000_003 * stage + 7_919 * batch) % (2 ** 63 - 1)


def _stage_batches(writing: Sequence[int], length: Sequence[int], new: int, positions: int, together: int) -> list[list[int]]:
    """The rows still writing at a stage, `writing`, as the batches the stage writes them in. A batch holds at most
    `positions` positions (rows times its longest text so far plus the `new` tokens it writes; 0: no bound), at most
    `together` rows (0: no bound), and reads at most PREFILL_POSITIONS positions of text in its prompt pass (rows
    times its longest text so far). When every row fits one batch they stay in their order; otherwise they are put
    in order of their text's length and filled shortest first, so that rows of a length share a batch: a batch's
    bounds are set by its own longest row, not by the stage's."""
    def fits(rows: Sequence[int]) -> bool:
        longest = max(length[r] for r in rows)
        return ((not positions or len(rows) * (longest + new) <= positions) and (not together or len(rows) <= together)
                and len(rows) * longest <= PREFILL_POSITIONS)

    if fits(writing):
        return [list(writing)]
    batches, current = [], []
    for r in sorted(writing, key=lambda r: (length[r], r)):
        if current and not fits(current + [r]):
            batches.append(current)
            current = []
        current.append(r)
    return batches + [current]


def sample_staged(model: nn.Module, prompts: Sequence[torch.Tensor], rows: int, limits: Sequence[int], *, seed: int,
                  precision: str, eos_token_id: int | Sequence[int] | None = None, stop_loops: bool = False, first: int = 1024,
                  positions: int = 0, together: int = 0) -> list[ks.Batch]:
    """`rows` continuations of each prompt, as `sample_groups` gives them, written in stages: every row is written
    to `first` new tokens; the rows still writing are then continued together to twice that, and so on, each row
    to its own prompt's limit (`limits`, one a prompt). A batch runs until its longest row ends, so with replies
    of thousands of tokens whose lengths differ tenfold, one batch for all rows spends most of its row-time on
    rows that have ended, and holds few rows: every row's cache is as long as the longest. In stages the short
    rows leave after the first, and each later stage holds only rows of its own length, in batches as large as
    that length allows: at most `positions` positions a forward (rows times the stage's longest sequence) and at
    most `together` rows (0: no bound; with neither, one batch a stage). Both bounds are a card's memory: a row
    holds its cache, which grows with its positions, and each layer's state, which does not.

    A row is continued by `sample_groups` itself, on its prompt and the text it has written, one row a "prompt":
    each token is drawn from the model's own forward of what came before and recorded with the probability it
    was drawn with, as in one batch. What differs is which rows share a forward and the draw's seed, so the text
    is another sample of the same policy. A stage of one batch that every row ends in gives `sample_groups`'s tokens and
    records. Loop stopping reads a row's tokens of the stage it is in."""
    if len(limits) != len(prompts) or any(type(limit) is not int or limit < 1 for limit in limits):
        raise ValueError("limits are one positive integer a prompt")
    if type(first) is not int or first < 1 or any(type(bound) is not int or bound < 0 for bound in (positions, together)):
        raise ValueError("first is a positive integer; positions and together are nonnegative ones")
    if not len(prompts) or type(rows) is not int or rows < 1:
        raise ValueError("a staged step holds prompts, each with a positive number of rows")
    device, ends = prompts[0].device, set(end_ids(eos_token_id))
    count = len(prompts) * rows
    limit = [limits[r // rows] for r in range(count)]
    text = [prompts[r // rows] for r in range(count)]              # a row's prompt and what it has written
    record = [[] for _ in range(count)]                             # the log-probability each written token was drawn with
    written, writing = [0] * count, list(range(count))
    stage, done = 0, 0                                              # new tokens every row still writing has
    while writing:
        reach = first * 2 ** stage                                  # this stage writes rows on to `reach` new tokens
        still = []
        for b, mine in enumerate(_stage_batches(writing, [len(t) for t in text], reach - done, positions, together)):
            # Clip after packing: changing which rows draw together would change their seeded samples.
            budget = min(reach - done, max(limit[r] - written[r] for r in mine))
            _progress(stage=stage, batch=b, rows=len(mine), writing=len(writing), to=done + budget,
                      longest=max(len(text[r]) for r in mine))
            out = sample_groups(model, [text[r] for r in mine], 1, budget, seed=_stage_seed(seed, stage, b),
                                precision=precision, eos_token_id=eos_token_id, stop_loops=stop_loops)
            for r, batch in zip(mine, out):
                before = len(text[r])
                drawn = torch.cat([batch.input_ids[0, before:], batch.labels[0, -1:]])  # to where the batch stopped
                kept = int(batch.loss_mask[0, before - 1:].sum())   # up to and with its end, or to where a loop was stopped
                take = min(kept, limit[r] - written[r])
                text[r] = torch.cat([text[r], drawn[:take]])
                record[r].append(batch.fields["sampler_logprobs"][0, before - 1:before - 1 + take])
                written[r] += take
                ended = take > 0 and int(drawn[take - 1]) in ends  # any of the end IDs, as `sample_groups` ends a row
                stopped = kept < len(drawn) or len(drawn) < budget  # a loop was stopped, or every row was done
                # A loop stopped at the stage's last token keeps every token drawn: the sampler's own check, on the
                # same last tokens, says it was stopped, so the row is not continued in the next stage.
                stopped = stopped or (stop_loops and take == kept and looping(drawn[:take].tolist()[-LOOP_TAIL:]))
                if not (ended or stopped or written[r] >= limit[r]):
                    still.append(r)
        writing, done, stage = still, reach, stage + 1
    batches = []
    for g, prompt in enumerate(prompts):
        mine, n = range(g * rows, (g + 1) * rows), len(prompt)
        width = n + max(written[r] for r in mine)
        full = torch.zeros((rows, width), dtype=torch.long, device=device)
        mask = torch.zeros((rows, width - 1), dtype=torch.bool, device=device)
        logprobs = torch.zeros((rows, width - 1), dtype=torch.float32, device=device)
        for i, r in enumerate(mine):
            full[i, :len(text[r])] = text[r]
            mask[i, n - 1:n - 1 + written[r]] = True
            logprobs[i, n - 1:n - 1 + written[r]] = torch.cat(record[r])
        batches.append(ks.Batch(full[:, :-1], full[:, 1:], mask, {"sampler_logprobs": logprobs,
                                                                   "sampler_temperature": torch.ones(rows, device=device)}))
    return batches


def staging_of(args, prompts: Prompts) -> dict | None:
    """How a run writes its rows when it writes them in stages (`--write-first`), for prompts of this file: the
    first stage's length, the positions a forward may hold, and each prompt's own limit (`--part-limits`, by the
    prompt's part; without it every prompt's is --max-new-tokens). None for a run that writes each step in one
    batch."""
    first, limits = getattr(args, "write_first", 0), getattr(args, "part_limits", None)
    if limits and not first:
        raise ValueError("--part-limits are the limits of rows written in stages: give --write-first")
    if not first:
        return None
    if limits and (prompts.part is None or int(prompts.part.max()) >= len(limits)):
        raise ValueError(f"--part-limits gives {len(limits)} limits; {prompts.path} "
                         + ("holds no part" if prompts.part is None else f"holds parts up to {int(prompts.part.max())}"))
    each = [limits[int(part)] for part in prompts.part.tolist()] if limits else [args.max_new_tokens] * len(prompts.ids)
    return {"first": first, "positions": getattr(args, "write_positions", 0), "together": getattr(args, "write_rows", 0),
            "limits": each}


def _write(student: nn.Module, prompts: Prompts, picks: Sequence[int], samples: int, max_new_tokens: int,
           staging: dict | None, **how) -> list[ks.Batch]:
    """The continuations of the picked prompts: in one batch (`sample_groups`), or in stages (`sample_staged`)."""
    device = next(student.parameters()).device
    starts = [prompts.ids[index, :int(prompts.length[index])].to(device) for index in picks]
    if staging is None:
        return sample_groups(student, starts, samples, max_new_tokens, **how)
    return sample_staged(student, starts, samples, [staging["limits"][index] for index in picks],
                         first=staging["first"], positions=staging["positions"], together=staging.get("together", 0), **how)


def sample(model: nn.Module, prompt: torch.Tensor, rows: int, max_new_tokens: int, *, seed: int, precision: str,
           eos_token_id: int | Sequence[int] | None = None, stop_loops: bool = False) -> ks.Batch:
    """`rows` continuations of one prompt [P]: `sample_groups` of that prompt alone."""
    if not isinstance(prompt, torch.Tensor) or prompt.ndim != 1:
        raise ValueError("a prompt is one row of token IDs [P]")
    return sample_groups(model, [prompt], rows, max_new_tokens, seed=seed, precision=precision, eos_token_id=eos_token_id,
                         stop_loops=stop_loops)[0]


def responses(batch: ks.Batch, eos_token_id: int | Sequence[int] | None) -> list[Response]:
    """What each row wrote: its tokens before its end, and whether it ended."""
    ends, out = set(end_ids(eos_token_id)), []
    for row in range(len(batch.labels)):
        tokens = batch.labels[row][batch.loss_mask[row]].tolist()
        ended = bool(tokens) and tokens[-1] in ends
        out.append((tokens[:-1] if ended else tokens, ended))
    return out


def _limit_of(index: int, max_new_tokens: int, staging: dict | None) -> int:
    """The reply limit of prompt `index`: its own when the run writes in stages with a limit a prompt's part
    (`staging_of`), else --max-new-tokens. A row that stops below its own limit without ending was halted; one at a
    part limit below --max-new-tokens was not."""
    return max_new_tokens if staging is None else staging["limits"][index]


def halted_rows(wrote: Sequence[Response], max_new_tokens: int) -> int:
    """How many of a batch's rows the loop stop halted: a row that did not end and wrote fewer than the limit (a row
    that has not ended only stops early when it is halted)."""
    return sum(1 for tokens, done in wrote if not done and len(tokens) < max_new_tokens)


def _moved(batch: ks.Batch, device) -> ks.Batch:
    if str(batch.input_ids.device) == str(torch.device(device)):
        return batch
    return ks.Batch(batch.input_ids.to(device), batch.labels.to(device), batch.loss_mask.to(device),
                    {name: value.to(device) for name, value in batch.fields.items()})


@torch.no_grad()
def _logits(model: nn.Module, precision: str, batch: ks.Batch) -> torch.Tensor:
    """The model's logits for a batch, in evaluation mode under its own precision contract."""
    with km.in_mode(model, training=False), kp.compute(precision, model, onboard.fp32_modules(model, precision),
                                                       onboard.lowered(model, precision)):
        return scoring._logits(model, batch)


# A row longer than READ_WHOLE positions is read with the vocabulary's logits held READ_SLICE positions at a time: four
# rows of 8,000 positions over a vocabulary of 250,000 are 30 GB of logits in one piece, beside the model.
READ_WHOLE, READ_SLICE = 1024, 256


def _sliced_logits(model: nn.Module, precision: str, batch: ks.Batch, positions: int | None = None):
    """The model's logits for a batch, a slice of positions at a time: (start, stop, logits [B, stop − start, V]),
    in evaluation mode under its own precision contract. The model is run once with its output layer handed one
    position only, the layer's input kept; the layer is then applied to that input slice by slice, inside the same
    contract. The logits are the whole forward's, a slice at a time."""
    head = model.get_output_embeddings()
    kept, positions = {}, positions or READ_SLICE

    def later(module, inputs):
        kept["hidden"] = inputs[0]
        return (inputs[0][:, :1],)

    with km.in_mode(model, training=False), torch.no_grad(), kp.compute(
            precision, model, onboard.fp32_modules(model, precision), onboard.lowered(model, precision)):
        handle = head.register_forward_pre_hook(later)
        try:
            model(input_ids=batch.input_ids)
        finally:
            handle.remove()
        hidden = kept.pop("hidden")
        for start in range(0, hidden.shape[1], positions):
            yield start, min(start + positions, hidden.shape[1]), head(hidden[:, start:start + positions])


def read_logprobs(model: nn.Module, precision: str, batch: ks.Batch) -> torch.Tensor:
    """log p(label) [B, T] as `rollout.logprobs_of` gives it, for rows of any length (`_sliced_logits`)."""
    if batch.labels.shape[1] <= READ_WHOLE:
        return kr.logprobs_of(model, batch, precision=precision)
    out = torch.zeros(batch.labels.shape, dtype=torch.float32, device=batch.labels.device)
    for start, stop, logits in _sliced_logits(model, precision, batch):
        out[:, start:stop] = torch.log_softmax(logits.float(), dim=-1).gather(-1, batch.labels[:, start:stop, None])[..., 0]
    return out


def read_targets(model: nn.Module, precision: str, batch: ks.Batch, *, k: int, temperature: float) -> ks.Teacher:
    """The teacher's sparse targets at every position as `teacher.targets` gives them, for rows of any length."""
    if batch.labels.shape[1] <= READ_WHOLE:
        return kt.targets(model, batch, k=k, temperature=temperature, precision=precision)
    ids, values, tails = [], [], []
    for _, _, logits in _sliced_logits(model, precision, batch):
        logp = torch.log_softmax(logits.float() / temperature, dim=-1)
        top = logp.topk(k, dim=-1)
        ids.append(top.indices)
        values.append(top.values)
        tails.append(torch.logsumexp(logp.scatter(-1, top.indices, -math.inf), dim=-1).exp() if k < logp.shape[-1]
                     else logp.new_zeros(logp.shape[:2]))
    return ks.Teacher(torch.cat(ids, dim=1), torch.cat(values, dim=1), torch.cat(tails, dim=1), float(temperature))


@torch.no_grad()
def reverse_kl(student: nn.Module, precision: str, teacher: nn.Module, teacher_precision: str,
               batch: ks.Batch) -> tuple[torch.Tensor, torch.Tensor]:
    """For each row of a sampled batch, the sum over its written tokens of KL(student ‖ teacher) at that position —
    exact over the vocabulary, both models reading the student's own text — and the number of those tokens. [B]
    each, float64 on the CPU."""
    device = batch.input_ids.device
    if batch.labels.shape[1] > READ_WHOLE:  # long rows: both models a slice of positions at a time
        total = torch.zeros(len(batch.labels), dtype=torch.float64)
        for (start, stop, ours), (_, _, theirs) in zip(
                _sliced_logits(student, precision, batch),
                _sliced_logits(teacher, teacher_precision, _moved(batch, next(teacher.parameters()).device))):
            q, p = torch.log_softmax(ours.float(), dim=-1), torch.log_softmax(theirs.float(), dim=-1).to(device)
            total += ((q.exp() * (q - p)).sum(-1) * batch.loss_mask[:, start:stop]).sum(1).cpu().double()
        return total, batch.loss_mask.sum(1).cpu().double()
    ours = _logits(student, precision, batch)
    theirs = _logits(teacher, teacher_precision, _moved(batch, next(teacher.parameters()).device)).to(device)
    total = torch.zeros(len(ours), dtype=torch.float64)
    for row in range(len(ours)):  # a row at a time: a vocabulary of 250,000 at 256 tokens is a quarter gigabyte
        mask = batch.loss_mask[row]
        q = torch.log_softmax(ours[row][mask].float(), dim=-1)
        p = torch.log_softmax(theirs[row][mask].float(), dim=-1)
        total[row] = (q.exp() * (q - p)).sum(-1).cpu().double().sum()
    return total, batch.loss_mask.sum(1).cpu().double()


@torch.no_grad()
def drift(model: nn.Module, precision: str, passes: Sequence[ks.Batch], band: ks.PolicyGradient) -> list[float]:
    """How far the student is, before a step's update, from the copy that wrote the step's text. Over the written
    tokens the ratio band keeps: [their number, the sum of |log ratio|, the sum of |advantage|, the largest
    |log ratio|], the ratio being a token's probability now over the probability it was drawn with. Text written by
    the weights that train on it has ratio 1; text a round old does not, and for opd, whose stored advantage holds
    the writer's log-probability and not the student's now, |log ratio| times the coefficient is exactly how far
    a token's advantage is from the one the reverse KL asks for. The share the band leaves out does not say this:
    a token inside the band may be off by 0.69 nats."""
    count = total = size = largest = 0.0
    for part in passes:
        logits = _logits(model, precision, part)
        for row in range(len(logits)):
            mask = part.loss_mask[row]
            now = torch.log_softmax(logits[row][mask].float(), dim=-1).gather(-1, part.labels[row][mask][:, None])[:, 0]
            log_ratio = _float64(now - part.fields["sampler_logprobs"][row][mask])
            keep = (log_ratio.exp() >= band.low) & (log_ratio.exp() <= band.high)
            if bool(keep.any()):
                count += float(keep.sum())
                total += float(log_ratio[keep].abs().sum())
                size += float(_float64(part.fields["advantages"][row][mask])[keep].abs().sum())
                largest = max(largest, float(log_ratio[keep].abs().max()))
    return [count, total, size, largest]


def _split(batch: ks.Batch, rows: int) -> list[ks.Batch]:
    """A group as passes of at most `rows` rows."""
    parts = []
    for i in range(0, len(batch.labels), rows):
        s = slice(i, i + rows)
        teacher = batch.teacher
        if teacher is not None:
            teacher = ks.Teacher(teacher.ids[s], teacher.logprobs[s], teacher.tail[s], teacher.temperature)
        parts.append(ks.Batch(batch.input_ids[s], batch.labels[s], batch.loss_mask[s],
                              {name: value[s] for name, value in batch.fields.items()}, teacher))
    return parts


def _padded(batch: ks.Batch, length: int) -> ks.Batch:
    """A batch right-padded to `length` positions. The padding trains nothing: no loss there and every per-token
    field zero; and the model reads left to right, so nothing before it changes. Tokens and the teacher's targets
    repeat each row's last position, so a padded position still holds a token of the vocabulary and a distribution."""
    more = length - batch.labels.shape[1]
    if more < 0:
        raise ValueError(f"a batch of {batch.labels.shape[1]} positions cannot be padded to {length}")
    if not more:
        return batch
    zeros = lambda t: torch.cat([t, t.new_zeros(t.shape[0], more, *t.shape[2:])], dim=1)
    last = lambda t: torch.cat([t, t[:, -1:].expand(-1, more, *t.shape[2:])], dim=1)
    fields = {}
    for name, value in batch.fields.items():  # one value a token is padded; one a row (the sampler's temperature) is kept
        if value.shape[:2] == batch.labels.shape:
            fields[name] = zeros(value)
        elif value.shape == batch.labels.shape[:1]:
            fields[name] = value
        else:
            raise ValueError(f"the field {name!r} is neither one value a token nor one a row: it cannot be padded")
    teacher = batch.teacher
    if teacher is not None:
        teacher = ks.Teacher(last(teacher.ids), last(teacher.logprobs), last(teacher.tail), teacher.temperature)
    return ks.Batch(last(batch.input_ids), zeros(batch.labels), zeros(batch.loss_mask), fields, teacher)


def _together(batches: Sequence[ks.Batch]) -> ks.Batch:
    """Batches of one width as one."""
    first, teacher = batches[0], None
    if first.teacher is not None:
        teacher = ks.Teacher(torch.cat([b.teacher.ids for b in batches]), torch.cat([b.teacher.logprobs for b in batches]),
                             torch.cat([b.teacher.tail for b in batches]), first.teacher.temperature)
    return ks.Batch(torch.cat([b.input_ids for b in batches]), torch.cat([b.labels for b in batches]),
                    torch.cat([b.loss_mask for b in batches]),
                    {name: torch.cat([b.fields[name] for b in batches]) for name in first.fields}, teacher)


def passes_a_step(prompts: int, samples: int, rows: int) -> int | None:
    """How many passes `passes_of` makes of a step of `prompts` groups of `samples` rows each, where that does not
    hang on the rows' lengths; None where a group splits into unequal parts."""
    if samples > rows:
        return None if samples % rows else prompts * (samples // rows)
    return -(-prompts // (rows // samples))


def _trimmed(batch: ks.Batch) -> ks.Batch:
    """A batch cut after its last position that carries a loss: what follows trains nothing."""
    carried = batch.loss_mask.any(dim=0).nonzero()
    width = int(carried.max()) + 1 if len(carried) else 1
    if width == batch.labels.shape[1]:
        return batch
    cut = lambda t: t[:, :width]
    teacher = batch.teacher
    if teacher is not None:
        teacher = ks.Teacher(cut(teacher.ids), cut(teacher.logprobs), cut(teacher.tail), teacher.temperature)
    return ks.Batch(cut(batch.input_ids), cut(batch.labels), cut(batch.loss_mask),
                    {name: cut(value) if value.shape[:2] == batch.labels.shape else value for name, value in batch.fields.items()},
                    teacher)


def passes_by_positions(groups: Sequence[ks.Batch], rows: int, positions: int, ranks: int = 1) -> list[ks.Batch]:
    """A step's rows as passes of at most `rows` rows and at most `positions` positions (rows times the pass's
    longest row), for steps whose rows differ much in length: replies of a few hundred tokens beside replies of
    thousands. Each row is cut after its own last trained position, the step's rows are put in order of length
    whatever prompt they continue, and passes are filled shortest first, so short rows share a pass and a long
    row is padded with nothing: a row longer than `positions` is a pass by itself. The number of passes is made
    a multiple of `ranks` by halving the passes of most rows, since every rank of a sharded run runs the same
    number. The step's loss is a sum over its tokens, so it is the unpacked step's to rounding."""
    if rows < 1 or positions < 1 or ranks < 1:
        raise ValueError("rows, positions and ranks are positive")
    singles = [_trimmed(row) for group in groups for row in _split(group, 1)]
    singles.sort(key=lambda row: row.labels.shape[1])  # stable: equal lengths keep the step's order
    filled, current = [], []
    for row in singles:
        if current and (len(current) == rows or (len(current) + 1) * row.labels.shape[1] > positions):
            filled.append(current)
            current = []
        current.append(row)
    if current:
        filled.append(current)
    while len(filled) % ranks:
        most = max(range(len(filled)), key=lambda i: len(filled[i]))
        if len(filled[most]) < 2:
            raise ValueError(f"a step of {len(singles)} rows cannot be shared equally by {ranks} ranks")
        half = len(filled[most]) // 2
        filled[most:most + 1] = [filled[most][:half], filled[most][half:]]
    return [_together([_padded(row, mine[-1].labels.shape[1]) for row in mine]) for mine in filled]


def passes_of(groups: Sequence[ks.Batch], rows: int) -> list[ks.Batch]:
    """A step's groups as passes of at most `rows` rows. A group of more rows is split. Groups that fit together are
    put into one pass, shortest first so that little is padded, each padded to its pass's longest (`_padded`): on
    a sharded model a pass costs a forward and a backward of every layer on every card whatever it holds, so a pass
    of one prompt's few continuations wastes most of it. A step's loss is a sum over its tokens, so how they are
    put into passes changes it only by the order of the additions. Where no two parts fit one pass, the parts are
    left as they are and in their order."""
    parts = [part for group in groups for part in _split(group, rows)]
    if all(2 * len(part.labels) > rows for part in parts):
        return parts
    order = sorted(range(len(parts)), key=lambda i: parts[i].labels.shape[1])  # stable: equal lengths keep their order
    passes, at = [], 0
    while at < len(order):
        mine, held = [], 0
        while at < len(order) and (not mine or held + len(parts[order[at]].labels) <= rows):
            mine.append(parts[order[at]])
            held += len(mine[-1].labels)
            at += 1
        longest = max(part.labels.shape[1] for part in mine)
        passes.append(_together([_padded(part, longest) for part in mine]))
    return passes


def rollouts(student: nn.Module, precision: str, teacher: nn.Module, teacher_precision: str, prompts: Prompts,
             picks: Sequence[int], *, stage: str, samples: int, max_new_tokens: int, eos_token_id: int | Sequence[int] | None,
             seed: int, coef: float = 1.0, anchor: float = 0.0, k: int = 128, temperature: float = 1.0,
             reward: Reward | None = None, shuffle_rewards: bool = False,
             stop_loops: bool = False, staging: dict | None = None, sampler=None) -> tuple[list[ks.Batch], dict]:
    """One step's data: for each picked prompt, a group of `samples` continuations by the student with their
    advantages (and, with `anchor`, the teacher's targets on them), and what was seen while making them.

    `sampler` writes the continuations in place of the student's own sampler (`_write`), with its arguments: a
    scorer's, which reads the rows a serving engine wrote (`served.ServedSampler`). Rows it hands over with a
    `student_logprobs` field were read by the student already; opd takes that read rather than make it again.

    opd: the advantage of a token is −coef·(log π_student − log π_teacher), both read from a teacher-forced forward of
    the finished text, so a teacher that is the student gives exactly zero. rl: the advantage of a row is its reward
    minus its group's mean. `shuffle_rewards` hands the step's rewards to its rows at random first: the control in
    which a reward says nothing of the row that gets it."""
    if stage not in ("opd", "rl") or (stage == "rl") != (reward is not None):
        raise ValueError("the stage is opd, which takes no reward, or rl, which takes one")
    device, teacher_device = next(student.parameters()).device, next(teacher.parameters()).device
    groups, rewards, gap, tokens, ended, halted = [], [], 0.0, 0, 0, 0
    written = (sampler or _write)(student, prompts, picks, samples, max_new_tokens, staging, seed=seed, precision=precision,
                                  eos_token_id=eos_token_id, stop_loops=stop_loops)
    wrote_by = [responses(batch, eos_token_id) for batch in written]
    if stage == "rl":  # the whole step's continuations to the checker at once, where it can take them so
        rewards = [torch.tensor(given, dtype=torch.float32)
                   for given in rewards_of(reward, prompts, [(int(index), wrote) for index, wrote in zip(picks, wrote_by)])]
    for index, batch, wrote in zip(picks, written, wrote_by):
        tokens += int(batch.loss_mask.sum())
        ended += sum(1 for _, done in wrote if done)
        halted += halted_rows(wrote, _limit_of(index, max_new_tokens, staging))
        fields = dict(batch.fields)
        if stage == "opd":
            ours = fields["student_logprobs"] if "student_logprobs" in fields else read_logprobs(student, precision, batch)
            theirs = read_logprobs(teacher, teacher_precision, _moved(batch, teacher_device)).to(device)
            fields["advantages"] = ka.opd(ours, theirs, batch.loss_mask, coef)
            # Kept beside the advantage they make: a step's file carries them, so that a trainer whose student has
            # moved since the rows were written can tell how far (the advantage is exact only for the student that wrote).
            fields["student_logprobs"], fields["teacher_logprobs"] = ours * batch.loss_mask, theirs * batch.loss_mask
            gap += float(((ours - theirs) * batch.loss_mask).cpu().double().sum())
        targets = None
        if anchor:
            targets = read_targets(teacher, teacher_precision, _moved(batch, teacher_device), k=k, temperature=temperature)
            targets = ks.Teacher(targets.ids.to(device), targets.logprobs.to(device), targets.tail.to(device),
                                 targets.temperature)
        groups.append(ks.Batch(batch.input_ids, batch.labels, batch.loss_mask, fields, targets))
    seen = {"tokens": tokens, "rows": samples * len(picks), "ended": ended, "halted": halted}
    if stage == "opd":
        seen["gap"] = gap  # Σ (log π_student − log π_teacher) over the written tokens: the reverse KL, sampled
        return groups, seen
    seen["reward"] = float(torch.cat(rewards).double().sum())
    handed = torch.cat(rewards)
    if shuffle_rewards:
        handed = handed[torch.randperm(len(handed), generator=torch.Generator().manual_seed(seed))]
    for g, (batch, mine) in enumerate(zip(groups, handed.split(samples))):
        advantages = ka.grpo(mine.to(device), torch.zeros(samples, dtype=torch.long, device=device), batch.loss_mask)
        groups[g] = ks.Batch(batch.input_ids, batch.labels, batch.loss_mask, {**batch.fields, "advantages": advantages},
                             batch.teacher)
    return groups, seen


@torch.no_grad()
def evaluate(student: nn.Module, precision: str, teacher: nn.Module, teacher_precision: str, prompts: Prompts, *,
             count: int, samples: int, max_new_tokens: int, eos_token_id: int | Sequence[int] | None, reward: Reward | None,
             stop_loops: bool = False, staging: dict | None = None, sampler=None) -> dict:
    """The first `count` held-out prompts, each continued `samples` times with its own fixed seed: the reverse KL to
    the teacher over the written tokens with its standard error over prompts, the mean reward with its error, the
    share of continuations that end before the limit and the mean number of tokens written. `sampler`: as in
    `rollouts`."""
    device = next(student.parameters()).device
    count = min(count, len(prompts.ids))
    kl, tokens, rewards, ended, halted = torch.zeros(count, dtype=torch.float64), torch.zeros(count, dtype=torch.float64), [], 0, 0
    written = []
    for at in range(0, count, EVAL_TOGETHER):  # the same prompts together with the same seed at every evaluation
        written += (sampler or _write)(student, prompts, range(at, min(at + EVAL_TOGETHER, count)), samples, max_new_tokens,
                                       staging, seed=EVAL_SEED + at, precision=precision, eos_token_id=eos_token_id,
                                       stop_loops=stop_loops)
    wrote_by = [responses(batch, eos_token_id) for batch in written]
    for i, (batch, wrote) in enumerate(zip(written, wrote_by)):
        total, n = reverse_kl(student, precision, teacher, teacher_precision, batch)
        kl[i], tokens[i] = total.sum(), n.sum()
        ended += sum(1 for _, done in wrote if done)
        halted += halted_rows(wrote, _limit_of(i, max_new_tokens, staging))
    if reward is not None:
        rewards = [sum(given) / samples for given in rewards_of(reward, prompts, list(enumerate(wrote_by)))]
    mean, error = _ratio(kl, tokens)
    out = {"reverse_kl": mean, "reverse_kl_se": error, "prompts": count, "tokens": int(tokens.sum()),
           "ended": ended / (count * samples), "mean_tokens": float(tokens.sum()) / (count * samples),
           "halted": halted / (count * samples) if stop_loops else None}
    # Each prompt's own numbers, in the prompts' order, for comparing two readings prompt by prompt.
    out["per_prompt"] = {"reverse_kl": [round(v, 6) for v in kl.tolist()], "tokens": [int(v) for v in tokens.tolist()]}
    if reward is not None:
        each = torch.tensor(rewards, dtype=torch.float64)
        out["reward"], out["reward_se"] = _ratio(each, torch.ones(count, dtype=torch.float64))
        out["per_prompt"]["reward"] = [round(v, 6) for v in rewards]
    return out


# --- a step's written rows as a file: the writers of a sharded run, and the trainers that read them -------------------

ROLLOUTS = "kiln.rollout_step/1"
RUN = "kiln.rollout_run/1"
RUN_FILE = "run.json"
# What decides the rows of a step's file: a trainer reads only files written under its own.
WRITTEN = ("stage", "prompts_per_step", "samples", "max_new_tokens", "max_prompt_tokens", "eos", "coef", "anchor", "k",
           "temperature", "shuffle_rewards", "seed", "refresh", "stop_loops", "lag")
# What decides a sharded trainer's numbers besides: its ranks must have been started with the same ones.
SETTINGS = WRITTEN + ("steps", "eval_every", "pass_rows", "compute", "fused", "lr_latent", "lr_scale", "warmup",
                      "lr_floor", "max_grad_norm", "lr_rotation", "rotation", "plain_rows", "distil_rows", "distil_weight",
                      "recompute")


def written_by(step: int, refresh: int, lag: int = 0) -> int:
    """The student version that writes step `step`: the one published at the start of the step's round, or with
    `lag` the one published that many rounds earlier (version 0, the stage's start, while there is none). Fixed by
    the step's number alone, so two runs with the same seeds do not differ by timing. With a lag of one the
    writers write a round while the trainers train the round before it: neither waits for the other, and the text
    is up to two rounds old where it was up to one."""
    return max(0, step - step % refresh - lag * refresh)


def versions(steps: int, refresh: int) -> list[int]:
    """Every version of a run of `steps` steps: its start, each one published on the way, and its end."""
    return [0, *range(refresh, steps, refresh), steps]


def step_file(folder: str | Path, step: int, part: int | None = None) -> Path:
    """A step's file, or with `part` the file of one part of a step written by several writers (`--step-writers`)."""
    return Path(folder) / (f"step-{step:06d}.safetensors" if part is None else f"step-{step:06d}.part-{part:02d}.safetensors")


def step_parts(args) -> int:
    """How many writers share one step (`--step-writers`): 1, a step is one writer's and one file."""
    parts = getattr(args, "step_writers", 1) or 1
    if type(parts) is not int or parts < 1 or args.prompts_per_step % parts:
        raise ValueError(f"--step-writers shares a step's {args.prompts_per_step} prompts equally: a positive number that divides them")
    return parts


def step_files(folder: str | Path, step: int, parts: int) -> list[Path]:
    """The files that are step `step`: one, or one a part."""
    return [step_file(folder, step)] if parts == 1 else [step_file(folder, step, part) for part in range(parts)]


def part_seed(args, step: int, part: int) -> int:
    """The seed of one part of a step: the step's own for part 0, so one part is the whole step's file."""
    return _step_seed(args, step) + 104_729 * part


def read_parts(folder: str | Path, step: int, parts: int, device, minutes: float, under: dict, version: int,
               student: str) -> tuple[list[ks.Batch], dict]:
    """Step `step` whole, from its file or from its parts: the groups in the order of the step's prompts (part k
    holds every `parts`-th prompt from the k-th on) and what was seen while writing them, added up. Waits for each
    file up to `minutes`; refuses a file that is another step's, another version's, another part's, another run's
    settings' or a run's of another starting `student` (`_check_step`)."""
    whole, seen = [], {}
    for part, path in enumerate(step_files(folder, step, parts)):
        _wait_for(path, minutes, "written step")
        groups, record = read_step(path, device)
        mine = (record["step"], record["version"], record.get("part", 0), record.get("parts", 1))
        if mine != (step, version, part, parts) or record["settings"] != under:
            raise ValueError(f"{path} is not step {step} of this run written by student version {version}"
                             + (f", part {part} of {parts}" if parts > 1 else "") + f": it is step {mine[0]} by version "
                             f"{mine[1]}" + (f", part {mine[2]} of {mine[3]}" if mine[3] > 1 else "")
                             + ("" if record["settings"] == under else ", under other settings"))
        _check_step(path, record, step, version, under, student)
        whole.append(groups)
        for name, value in record["seen"].items():
            seen[name] = seen.get(name, 0) + value
    if len({len(groups) for groups in whole}) != 1:
        raise ValueError(f"the parts of step {step} hold {[len(groups) for groups in whole]} prompts: not one step shared equally")
    return [group for together in zip(*whole) for group in together], seen


def version_folder(folder: str | Path, step: int) -> Path:
    """Where the trainers publish the student as it is before step `step`: a gathered model (`w2_pilot read_gathered`)."""
    return Path(folder) / f"student-{step:06d}"


def run_file(folder: str | Path) -> Path:
    """The record of the run a --rollouts folder belongs to: the student it starts from and its steps' settings."""
    return Path(folder) / RUN_FILE


def _claim(folder: Path, student: str, under: dict, mesh, *, going_on: bool = False) -> None:
    """A run's start in its --rollouts folder. A writer skips a step whose file exists, so a run started in a folder
    that holds another run's steps would train on that run's text: such a folder is refused. A folder of no run is
    claimed: the run's record is written, naming the student the run starts from and the settings its steps are
    written under. Writers wait for that record and refuse another student's run, so no step file is written before it.

    A folder whose record names this student and these settings is this run's, started again: a launcher keeping a
    long run alive starts its trainers again after a failure, in the folder where its writers go on. It goes on from
    a checkpoint (`going_on`, --resume) whatever the folder holds; or it starts over from the student, which is
    refused once the run has published a student version, since steps written by a version are that version's text,
    not the start's (a start over is the same run only while every step there was written by the start). A folder
    with a run's files and no record is refused: it cannot be told whose they are. On a mesh every rank looks and
    they refuse together; rank 0 writes the record."""
    found, record = [], None
    if folder.is_dir():
        found = sorted(p.name for p in folder.iterdir() if p.name.startswith((RUN_FILE, "step-", "student-")))
        if run_file(folder).exists():
            record = json.loads(run_file(folder).read_text(encoding="utf-8"))
    ours = (record is not None and record.get("schema") == RUN and record.get("student") == student
            and record.get("settings") == json.loads(json.dumps(under)))
    published = [name for name in found if name.startswith("student-")]
    refusal = None
    if found and not ours:
        shown = ", ".join(found[:3]) + (", ..." if len(found) > 3 else "")
        refusal = f"{folder} holds another run's files ({shown}): a run starts in a --rollouts folder of its own"
    elif found and published and not going_on:
        refusal = (f"{folder} is this run's, and it has published {published[-1]}: the steps there were written by "
                   "its versions, so the run goes on from its checkpoint (--resume), not from the student")
    told = kmesh.gather(refusal, mesh) if mesh is not None else [refusal]
    if any(told):
        raise FileExistsError(next(r for r in told if r))
    if found:  # this run's record is in place: the run goes on there
        if mesh is not None:
            kmesh.gather(None, mesh)
        return
    if mesh is None or kmesh.rank(mesh) == 0:
        folder.mkdir(parents=True, exist_ok=True)
        part = folder / f"{RUN_FILE}.part{os.getpid()}"
        part.write_text(json.dumps({"schema": RUN, "student": student, "settings": under}, sort_keys=True), encoding="utf-8")
        os.link(part, run_file(folder))  # refused if a run's record has appeared meanwhile
        part.unlink()
    if mesh is not None:
        kmesh.gather(None, mesh)  # every rank waits here until the record is in place


def _check_step(path: Path, record: dict, step: int, version: int, under: dict, student: str) -> None:
    """A step's file is this run's: its step, the student version that wrote it, its settings and the student the
    run started from are the trainer's."""
    if (record["step"], record["version"], record["settings"], record.get("student")) != (step, version, under, student):
        raise ValueError(f"{path} is not step {step} of this run written by student version {version}: it is "
                         f"step {record['step']} by version {record['version']}"
                         + ("" if record["settings"] == under else ", under other settings")
                         + ("" if record.get("student") == student else
                            f", by a run of the student {str(record.get('student'))[:12]}, not {student[:12]}"))


def write_step(path: str | Path, groups: Sequence[ks.Batch], seen: dict, header: dict) -> None:
    """One step's groups as `rollouts` returns them, in one file: each group's rows, labels, mask, fields (the
    record the tokens were drawn with, the advantages) and, with an anchor, the teacher's targets, all as they are
    held (fp32: a trainer reading them gets the numbers the writer had). The file appears whole, under its name."""
    tensors = {}
    for g, batch in enumerate(groups):
        tensors[f"{g}.input_ids"], tensors[f"{g}.labels"] = batch.input_ids.cpu().int(), batch.labels.cpu().int()
        tensors[f"{g}.loss_mask"] = batch.loss_mask.cpu().to(torch.uint8)
        for name, value in batch.fields.items():
            tensors[f"{g}.field.{name}"] = value.cpu().float()
        if batch.teacher is not None:
            tensors[f"{g}.teacher.ids"] = batch.teacher.ids.cpu().int()
            tensors[f"{g}.teacher.logprobs"], tensors[f"{g}.teacher.tail"] = batch.teacher.logprobs.cpu().float(), batch.teacher.tail.cpu().float()
    record = {"schema": ROLLOUTS, "groups": len(groups), "seen": seen, **header,
              "teacher_temperature": next((b.teacher.temperature for b in groups if b.teacher is not None), None)}
    path = Path(path)
    part = path.with_name(path.name + f".part{os.getpid()}")
    save_file({name: value.contiguous() for name, value in tensors.items()}, str(part),
              metadata={"kiln_rollout_step": json.dumps(record, sort_keys=True)})
    os.replace(part, path)


def read_step(path: str | Path, device) -> tuple[list[ks.Batch], dict]:
    """A step's groups on `device`, and the file's record (`seen`, `step`, `version`, `settings`)."""
    with safe_open(str(path), framework="pt") as f:
        raw = (f.metadata() or {}).get("kiln_rollout_step")
        if raw is None or json.loads(raw).get("schema") != ROLLOUTS:
            raise ValueError(f"{path} is not a step of written rows ({ROLLOUTS})")
        record, tensors = json.loads(raw), {name: f.get_tensor(name) for name in f.keys()}
    groups = []
    for g in range(record["groups"]):
        fields = {name.split(".", 2)[2]: value.to(device) for name, value in tensors.items() if name.startswith(f"{g}.field.")}
        teacher = None
        if f"{g}.teacher.ids" in tensors:
            teacher = ks.Teacher(tensors[f"{g}.teacher.ids"].long().to(device), tensors[f"{g}.teacher.logprobs"].to(device),
                                 tensors[f"{g}.teacher.tail"].to(device), float(record["teacher_temperature"]))
        groups.append(ks.Batch(tensors[f"{g}.input_ids"].long().to(device), tensors[f"{g}.labels"].long().to(device),
                               tensors[f"{g}.loss_mask"].bool().to(device), fields, teacher))
    return groups, record


def _wait_for(path: Path, minutes: float, what: str) -> None:
    """Until `path` exists; a writer or a trainer that waits longer than `minutes` for the other has lost it."""
    deadline = time.monotonic() + 60 * minutes
    while not path.exists():
        if time.monotonic() > deadline:
            raise TimeoutError(f"no {what} at {path} after {minutes} minutes")
        time.sleep(min(1.0, max(0.02, 60 * minutes / 100)))


def _setting(args, name: str):
    """A setting as a step file or a checkpoint records it. One end-of-turn ID is recorded as that ID and several as
    a list, so a process started from the command line (where --eos is a list) and one built in a program agree, and
    step files written before --eos took several IDs still match."""
    value = getattr(args, name)
    if name == "eos" and value is not None and not isinstance(value, int):
        ids = end_ids(value)
        return ids[0] if len(ids) == 1 else ids
    return value


def _written_under(args, prompts: Prompts) -> dict:
    staged = ({"staged": [args.write_first, getattr(args, "write_positions", 0), getattr(args, "part_limits", None),
                          getattr(args, "write_rows", 0)]}
              if getattr(args, "write_first", 0) else {})  # named only where it is used: a file written in one batch stays its run's
    shared = {"step_writers": step_parts(args)} if step_parts(args) > 1 else {}  # named only where a step is shared
    return {**{name: _setting(args, name) for name in WRITTEN}, "prompts": kt.tokens_sha256(prompts.ids),
            "prompt_lengths": mf.tensor_sha256(prompts.length), **staged, **shared}


def _picks(prompts: Prompts, args, step: int) -> list[int]:
    """The prompts of step `step`: a fresh permutation each epoch, an epoch's last partial step left out."""
    per_epoch = len(prompts.ids) - len(prompts.ids) % args.prompts_per_step
    epoch, position = divmod(step * args.prompts_per_step, per_epoch)
    return kd.permutation(len(prompts.ids), args.seed, epoch)[position:position + args.prompts_per_step].tolist()


def _step_seed(args, step: int) -> int:
    return args.seed * 1_000_003 + step * 1_009


def read_here(args, version: int) -> bool:
    """Whether the first writer takes the held-out readings on student version `version`: on every `--read-every`-th
    round's and on the run's end. A reading writes each held-out reply to its limit, so with replies of thousands of
    tokens it takes as long as writing a round's part, whatever number of prompts it holds."""
    every = getattr(args, "read_every", 1) or 1
    if type(every) is not int or every < 1:
        raise ValueError("--read-every is a positive number of rounds")
    return version == args.steps or (version // args.refresh) % every == 0


def write(args, reward: Reward | None = None) -> list[dict]:
    """One writer of a run whose trainers do not write (`--rollouts`): it holds the student whole, and the teacher.
    Every `--refresh` steps the trainers publish the student (`version_folder`); the writer loads each version, takes
    the held-out readings on it, and writes the files of its steps of the next `--refresh` (step s is writer
    s mod `--writers`'s), each by `rollouts` with the step's own seed, so a step's file does not depend on which
    writer wrote it. The last version is read too. Returns the records it logged (`args.log`).

    With `--step-writers K` a step is K writers' work: part k of step s, every K-th of the step's prompts from the
    k-th on, is writer (s·K + k) mod `--writers`'s, in a file of its own with a seed of its own. With K times
    `--refresh` writers, every writer writes one part a round, so a round is `--refresh` steps where it would be
    as many steps as there are writers: the student a reply is written by is that much fresher, and a round is
    no shorter than its longest reply takes.

    With `--served` the writer is a scorer: a serving engine wrote the rows (`served.serve`, the engine side), and
    each part's replies are read from `served/` in place of being written here (`served.ServedSampler`); everything
    after the writing is as above, and the step's file is the file a writer writes. The engine's log-probabilities
    against the student's, over the part's tokens, go into the part's record (`engine_*` in `seen`)."""
    if args.stage == "rl" and reward is None:
        reward = answer_key
    if args.stage == "opd" and (reward is not None or args.shuffle_rewards):
        raise ValueError("opd takes its advantage from the teacher: it has no reward to check or to shuffle")
    if not args.teacher or not args.rollouts:
        raise ValueError("a writer needs the teacher and the folder the steps are written into (--teacher, --rollouts)")
    if not 0 <= args.writer < args.writers:
        raise ValueError(f"writer {args.writer} of {args.writers}")
    teacher, teacher_manifest = ck.load_as_saved(args.teacher)
    teacher_precision = teacher_manifest["precision"]
    teacher.to(args.teacher_device or args.device)
    for p in teacher.parameters():
        p.requires_grad_(False)
    bind(reward, teacher, teacher_precision)
    prompts, held = (read_prompts(path, args.max_prompt_tokens) for path in (args.prompts, args.held_out))
    if len(prompts.ids) < args.prompts_per_step:
        raise ValueError(f"{len(prompts.ids)} prompts cannot fill a step of {args.prompts_per_step}")
    under, folder, parts = _written_under(args, prompts), Path(args.rollouts), step_parts(args)
    folder.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    log = Path(args.log)
    log.parent.mkdir(parents=True, exist_ok=True)

    def emit(record: dict) -> None:
        records.append(record)
        with log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, sort_keys=True) + "\n")

    began = time.monotonic()
    emit({"event": "start", "stage": args.stage, "writer": args.writer, "writers": args.writers, "refresh": args.refresh,
          "steps": args.steps, "teacher_digest": teacher_manifest["digest"], "settings": under,
          "rotation_products_to": w2.DENSE_BLOCK, "rotation_held": bool(getattr(args, "hold_rotation", False)),
          "rotation_product": getattr(args, "rotation_product", "fp32"), "decode_graphs": bool(getattr(args, "decode_graphs", False))})
    # The run this folder is: the trainers write its record at their start (`_claim`). A writer waits for it and
    # refuses another student's run or other settings before it writes a step, also when it is started again past
    # version 0 and never loads its --student (the manifest names its digest).
    student = mf.read(args.student)["digest"]
    _wait_for(run_file(folder), args.wait_minutes, "run record")
    run = json.loads(run_file(folder).read_text(encoding="utf-8"))
    if run.get("schema") != RUN or run["student"] != student:
        raise ValueError(f"{folder} is a run of the student {str(run.get('student'))[:12]}; this writer's "
                         f"--student is {student[:12]}")
    if run["settings"] != json.loads(json.dumps(under)):
        raise ValueError(f"{folder} is a run under other settings than this writer's")
    model = precision = None
    loaded, read = None, set()
    serving = bool(getattr(args, "served", False))
    if serving:
        from kilearn.w2 import served  # the engine side's files: imported where they are read

    def served_held(version: int):
        if not serving:
            return None
        return served.ServedSampler(served.held_file(folder, version), wait_minutes=args.wait_minutes,
                                    expect={"version": version, "held": True, "settings": json.loads(json.dumps(under)),
                                            "student": student})

    def served_part(step: int, part: int, version: int):
        if not serving:
            return None
        return served.ServedSampler(served.replies_file(folder, step, part), wait_minutes=args.wait_minutes,
                                    expect={"version": version, "step": step, "part": part, "parts": parts,
                                            "settings": json.loads(json.dumps(under)), "student": student})

    def load(version: int) -> None:
        """Hold student version `version` in place of the one held (never two: a 27B fills its card), and, as
        writer 0, take the held-out readings on it once."""
        nonlocal model, precision, loaded
        model = None
        if version == 0:
            model, manifest = ck.load_as_saved(args.student)
            saved, (parent, _) = manifest["precision"], distill.quantized_start(args.student, manifest)
        else:
            _wait_for(version_folder(folder, version) / distill.GATHERED_FILE, args.wait_minutes, "student version")
            model, meta = distill.read_gathered(version_folder(folder, version))
            saved, parent = meta["precision"], meta["parent"]
            if kp.contract(saved).w2 is None and not meta.get("frozen_codes"):
                raise ValueError(f"version {version} is not a quantized student: no two-bit linears, no frozen codes")
        if parent != teacher_manifest["digest"]:
            raise ValueError(f"version {version} is not a student of the teacher {teacher_manifest['digest'][:12]}")
        precision, loaded = distill.run_precision(saved, args.compute), version
        model.to(args.device)
        # A writer never trains: see there.
        freed = hold_for_good(model, kp.contract(precision).compute, rotation=getattr(args, "hold_rotation", False),
                              product=getattr(args, "rotation_product", "fp32"), islands=vq.in_islands(model, precision))
        decode_in_graphs(model, bool(getattr(args, "decode_graphs", False)))
        if torch.device(args.device).type == "cuda":
            torch.cuda.empty_cache()
        emit({"event": "loaded", "version": version, "masters_let_go_bytes": freed,
              "rotation_held": bool(getattr(args, "hold_rotation", False)), **distill.memory(args.device),
              "seconds": round(time.monotonic() - began, 3)})
        if args.writer == 0 and version not in read and read_here(args, version):  # one writer reads; the others only write
            read.add(version)
            clock = time.monotonic()
            sampler = served_held(version)
            scores = evaluate(model, precision, teacher, teacher_precision, held, count=args.eval_prompts,
                              samples=args.eval_samples, max_new_tokens=args.max_new_tokens, eos_token_id=args.eos,
                              reward=reward, stop_loops=args.stop_loops, staging=staging_of(args, held), sampler=sampler)
            emit({"event": "eval", "step": version, "held_out": scores, "eval_seconds": round(time.monotonic() - clock, 3),
                  **(_engine_line(sampler.stats) if sampler is not None else {}),
                  **distill.memory(args.device), "seconds": round(time.monotonic() - began, 3)})

    for start in range(0, args.steps, args.refresh):
        version = written_by(start, args.refresh, args.lag)
        round_steps = range(start, min(args.steps, start + args.refresh))
        if all(path.exists() for step in round_steps for path in step_files(folder, step, parts)):
            continue  # a writer started again: the round was written, and its version may be gone by now
        if version != loaded:
            load(version)
        for step, part in ((step, part) for step in round_steps for part in range(parts)):
            path = step_file(folder, step, part if parts > 1 else None)
            if (step * parts + part) % args.writers != args.writer or path.exists():
                continue
            clock = time.monotonic()
            sampler = served_part(step, part, version)
            groups, seen = rollouts(model, precision, teacher, teacher_precision, prompts, _picks(prompts, args, step)[part::parts],
                                    stage=args.stage, samples=args.samples, max_new_tokens=args.max_new_tokens,
                                    eos_token_id=args.eos, seed=part_seed(args, step, part), coef=args.coef, anchor=args.anchor,
                                    k=args.k, temperature=args.temperature, reward=reward, shuffle_rewards=args.shuffle_rewards,
                                    stop_loops=args.stop_loops, staging=staging_of(args, prompts), sampler=sampler)
            if sampler is not None:  # what the engine drew with, against the student's read: summed over a step's parts
                seen = {**seen, **{name: value for name, value in sampler.stats.items()
                                   if name not in ("engine_largest", "engine_seconds")}}
            shared = {"part": part, "parts": parts} if parts > 1 else {}
            write_step(path, groups, seen, {"step": step, "version": version, "settings": under, "student": student, **shared})
            emit({"event": "written", "step": step, **shared, "version": version, **seen,
                  **(_engine_line(sampler.stats) if sampler is not None else {}), "seconds": round(time.monotonic() - clock, 3)})
    if args.writer == 0:  # the versions no round was written from are read too, the run's end among them
        for version in versions(args.steps, args.refresh):
            gone = version and not version_folder(folder, version).exists() and any(
                version_folder(folder, later).exists() for later in versions(args.steps, args.refresh) if later > version)
            if version not in read and not gone and read_here(args, version):  # removed since (--prune, a restart): not read
                load(version)
    model = None
    emit({"event": "end", "steps": args.steps, "seconds": round(time.monotonic() - began, 3)})
    return records


def _engine_line(stats: dict) -> dict:
    """A scorer's line on how far the engine's text is from the student's: over the tokens whose engine probability
    is known, the mean of log p_engine − log p_student (an estimate of KL(engine ‖ student) at the drawn tokens), its
    mean absolute value and its largest."""
    n = stats["engine_tokens"]
    return {"engine_kl": stats["engine_gap"] / n if n else None, "engine_abs_gap": stats["engine_abs"] / n if n else None,
            "engine_largest_gap": stats["engine_largest"], "engine_other_end": stats["engine_other_end"]}


def train(args, reward: Reward | None = None) -> list[dict]:
    """Run a stage and return the records it logged (`_train`); the stored targets it reads stay open for the run."""
    with contextlib.ExitStack() as opened:
        return _train(args, reward, opened)


def _train(args, reward: Reward | None, opened: contextlib.ExitStack) -> list[dict]:
    """Run a stage and return the records it logged (also appended, one JSON object a line, to `args.log`).
    `args.stage` is opd or rl; rl takes `reward`, a checker, and uses the answer key of the prompts without one.

    With `args.rollouts` the run does not write: it reads each step's rows from that folder, where writers put them
    (`write`), and publishes the student there every `args.refresh` steps and at its end. Then it needs no teacher
    and takes no held-out reading that needs writing (a writer takes them), and with `args.mesh` it is one rank of
    a sharded run: the same program on every rank, each on its share of every step's passes.

    With `args.distil_rows` each step also holds that many plain rows to distil on (`args.distil`: token rows and
    the teacher's stored targets, as the pilot trains on), under their own forward KL at `args.distil_weight`: the
    pull that keeps a student on plain text while a reward moves it. The policy term and the anchor then count the
    written rows alone and the new term the plain rows alone (`Only`)."""
    torch.manual_seed(args.seed)
    if args.stage == "rl" and args.samples < 2:
        raise ValueError("rl needs --samples 2 or more: a group of one is its own baseline, so its advantage is zero "
                         "and it trains nothing")
    for name in ("eval_every", "eval_prompts", "eval_samples", "samples", "prompts_per_step", "pass_rows",
                 "max_new_tokens", "refresh", "writers"):
        if getattr(args, name, 1) < 1:
            raise ValueError(f"--{name.replace('_', '-')} is 1 or more, got {getattr(args, name)}")
    if getattr(args, "wait_minutes", 1.0) <= 0:
        raise ValueError(f"--wait-minutes is more than 0, got {args.wait_minutes}")
    end_ids(args.eos)
    rollouts_dir = Path(args.rollouts) if getattr(args, "rollouts", None) else None
    meshed = bool(getattr(args, "mesh", False))
    if getattr(args, "serve", False):
        from kilearn.w2 import served
        return served.serve(args)
    if getattr(args, "served", False) and not getattr(args, "write", False):
        raise ValueError("--served is a writer's (--write): it scores the rows a serving engine wrote")
    if getattr(args, "write", False):
        return write(args, reward)
    if meshed and rollouts_dir is None:
        raise ValueError("a sharded model does not write text: give --rollouts, the folder its writers write into")
    if (getattr(args, "offset_from", 0) or getattr(args, "offset_warmup", 0)) and getattr(args, "lr_offset", None) is None:
        raise ValueError("--offset-from and --offset-warmup are the window of --lr-offset: give that rate")
    if getattr(args, "offset_from", 0) < 0 or getattr(args, "offset_warmup", 0) < 0:
        raise ValueError("--offset-from and --offset-warmup count steps: neither is negative")
    if rollouts_dir is not None and args.check_update:
        raise ValueError("--check-update reads the teacher beside the student after each step; with --rollouts a "
                         "writer holds the teacher, and its reading of each version replaces it")
    if rollouts_dir is None and not args.teacher:
        raise ValueError("a stage that writes its own rows needs the teacher (--teacher)")
    if rollouts_dir is None and (getattr(args, "recompute", 0) or getattr(args, "lag", 0) or getattr(args, "prune", False)):
        raise ValueError("--recompute, --lag and --prune are a trainer's that reads --rollouts: a stage that writes its "
                         "own rows writes with the model's cache, from the weights it has, and publishes nothing")
    if args.stage == "rl" and reward is None:
        reward = answer_key
    if args.stage == "opd" and (reward is not None or args.shuffle_rewards):
        raise ValueError("opd takes its advantage from the teacher: it has no reward to check or to shuffle")
    distill.refuse_existing(args.save)
    rates = distill.vq_rates(getattr(args, "lr_vq", None))  # the frozen-code kinds that train, if the student has any
    saved_every, going_on = getattr(args, "checkpoint_every", 0), getattr(args, "resume", None)
    if (saved_every or going_on) and not (meshed and rollouts_dir is not None):
        raise ValueError("--checkpoint-every and --resume are a sharded trainer's that reads --rollouts: its gathered "
                         "model with each rank's part of the optimizer")
    if saved_every and (not getattr(args, "checkpoint", None) or saved_every % args.eval_every or saved_every % args.refresh):
        raise ValueError("--checkpoint-every needs --checkpoint DIR and is a multiple of --eval-every and of --refresh: a "
                         "checkpoint is written right after a log line, at a round's start")
    if getattr(args, "checkpoints_kept", 1) < 1:
        raise ValueError("--checkpoints-kept is at least 1")
    resume = None
    if going_on:
        # The run a checkpoint of it was written by, from that checkpoint's step: the gathered model as the run held
        # it, and below each rank's part of the optimizer. The steps' files and the published students are in the
        # run's --rollouts folder, where the run left them.
        if args.student is not None:
            raise ValueError("--resume goes on from a checkpoint of the run and takes no --student")
        model, resume = distill.read_gathered(going_on)
        if resume.get("stage") != args.stage or "optimizers" not in resume:
            raise ValueError(f"{going_on} is not a checkpoint of an {args.stage} run in progress")
        precision, parent, manifest = resume["precision"], resume["parent"], {"digest": resume["start"]["student"]}
        held_on = resume.get("frozen_codes")
    else:
        if args.student is None:
            raise ValueError("a run starts from --student, or goes on from --resume")
        model, manifest = ck.load_as_saved(args.student)
        saved, (parent, held_on) = manifest["precision"], distill.quantized_start(args.student, manifest)
        precision = distill.run_precision(saved, args.compute)  # the same weights on the same grids; the run's compute dtype
    # As the pilot's: each decoder layer keeps only its input and makes its activations again in the backward pass,
    # so a trainer's pass holds many more written rows. The same gradients; one more forward of those layers a step.
    recomputed = km.recompute_layers(model, args.recompute) if getattr(args, "recompute", 0) else 0
    teacher = teacher_precision = None
    if rollouts_dir is None:
        teacher, teacher_manifest = ck.load_as_saved(args.teacher)
        teacher_precision = teacher_manifest["precision"]
        if teacher_manifest["digest"] != parent:
            raise ValueError(f"the student's teacher is {parent[:12]}; {args.teacher} is {teacher_manifest['digest'][:12]}")
    prompts, held = (read_prompts(path, args.max_prompt_tokens) for path in (args.prompts, args.held_out))
    if len(prompts.ids) < args.prompts_per_step:
        raise ValueError(f"{len(prompts.ids)} prompts cannot fill a step of {args.prompts_per_step}")
    distil = None
    if args.distil_rows < 0 or (args.distil and not args.distil_rows):
        raise ValueError("plain rows to distil on are --distil ROWS TARGETS with --distil-rows above 0")
    if args.distil_rows:
        if not args.distil or args.distil_rows % args.pass_rows:
            raise ValueError("plain rows to distil on are --distil ROWS TARGETS, and --distil-rows a multiple of --pass-rows")
        if not args.anchor:
            raise ValueError("plain distillation batches share their step with the written rows, and every batch of a "
                             "step carries what every signal asks for: the written rows need the teacher's targets "
                             "too, which the anchor takes (--anchor above 0)")
        rows = distill.read_rows(args.distil[0])
        if len(rows) < args.distil_rows:
            raise ValueError(f"{len(rows)} plain rows cannot fill a step's {args.distil_rows}")
        distil = (rows, opened.enter_context(kt.Stored(args.distil[1], rows=rows, teacher_digest=parent)))
        if distil[1].temperature != args.temperature:
            raise ValueError(f"the plain rows' targets are at temperature {distil[1].temperature}; the run distils at {args.temperature}")
    plain = None
    if args.plain_held_out:
        rows = distill.read_rows(args.plain_held_out[0])
        plain = (rows[:args.plain_rows] if args.plain_rows else rows,
                 kt.load(args.plain_held_out[1], rows=rows, teacher_digest=parent,
                         select=torch.arange(args.plain_rows) if args.plain_rows else None))
    under = _written_under(args, prompts) if rollouts_dir is not None else None
    mesh = None
    if meshed:
        if args.lr_rotation is not None and not w2.angle_names(model):
            w2.train_rotation(model, args.rotation)  # before the model is sharded: a parameter made afterwards is in no group
        mesh = kmesh.join(args.device)
        # One run, so one set of numbers, as in the pilot: the ranks compare what they were started with and the
        # model they loaded, whole on the host, and refuse together.
        settings = {**{name: _setting(args, name) for name in SETTINGS}, "written": under,
                    "lr_offset": getattr(args, "lr_offset", None), "lr_vq": rates,
                    "offset_from": getattr(args, "offset_from", 0), "offset_warmup": getattr(args, "offset_warmup", 0),
                    "pass_positions": getattr(args, "pass_positions", 0),
                    "student": manifest["digest"], "plain": kt.tokens_sha256(plain[0]) if plain else None,
                    "distil": kt.tokens_sha256(distil[0]) if distil else None}
        if resume is not None:
            resume["settings"].setdefault("pass_positions", 0)  # a checkpoint from before the option: passes by rows alone
            differ = {name: (resume["settings"].get(name), value) for name, value in json.loads(json.dumps(settings)).items()
                      if resume["settings"].get(name) != value}
            if differ:
                raise ValueError(f"{args.resume} was written by a run with other settings (saved, asked): {differ}")
        asked = json.dumps({**settings, "precision": precision, "resume": resume["step"] if resume else None,
                            "checkpoint_every": getattr(args, "checkpoint_every", 0),
                            "model": mf.sha256_bytes(json.dumps(mf.tensor_entries(km.stored_state(model)), sort_keys=True).encode())},
                           sort_keys=True)
        told = kmesh.gather(asked, mesh)
        if len(set(told)) != 1:
            differ = sorted(k for k in json.loads(asked) if len({json.dumps(json.loads(t)[k], sort_keys=True) for t in told}) != 1)
            raise ValueError(f"the ranks were started as different runs: they differ in {differ}")
        if distil is not None and (args.distil_rows // args.pass_rows) % kmesh.world(mesh):
            raise ValueError(f"a step's {args.distil_rows // args.pass_rows} passes of plain rows cannot be shared "
                             f"equally by {kmesh.world(mesh)} ranks")
    model.to(args.device)
    if teacher is not None:
        teacher.to(args.teacher_device or args.device)
        for p in teacher.parameters():
            p.requires_grad_(False)
        bind(reward, teacher, teacher_precision)
    band = ks.PolicyGradient()  # the policy term itself: its ratio band is what the drift reading keeps tokens by
    signals = [band] + ([ks.Weighted(ks.ForwardKL(args.temperature), args.anchor)] if args.anchor else [])
    if distil is not None:  # two kinds of rows in a step: each signal on its own
        signals = [Only(signal, "written") for signal in signals] + [
            Only(ks.Weighted(ks.ForwardKL(args.temperature), args.distil_weight), "plain", "plain")]
    records: list[dict] = []
    log = Path(args.log)
    log.parent.mkdir(parents=True, exist_ok=True)
    ranks, lead = (kmesh.world(mesh), kmesh.rank(mesh) == 0) if mesh is not None else (1, True)
    if resume is not None and resume["ranks"] != ranks:
        raise ValueError(f"the checkpoint was written by {resume['ranks']} ranks, each with its part of the optimizer; "
                         f"this run has {ranks}")
    # Every rank runs the same number of passes. Said here, before a writer has spent a step on rows that the first
    # training step would then refuse (`passes_a_step`: known from the settings when the groups are equal).
    count = None if getattr(args, "pass_positions", 0) else passes_a_step(args.prompts_per_step, args.samples, args.pass_rows)
    if count is not None and count % ranks:
        raise ValueError(f"a step's {args.prompts_per_step} prompts of {args.samples} rows make {count} passes of at most "
                         f"{args.pass_rows} rows, which {ranks} ranks cannot share equally")
    if distil is not None and (args.distil_rows // args.pass_rows) % ranks:
        raise ValueError(f"a step's {args.distil_rows} plain rows make {args.distil_rows // args.pass_rows} passes, which "
                         f"{ranks} ranks cannot share equally")
    if rollouts_dir is not None:
        _claim(rollouts_dir, manifest["digest"], under, mesh, going_on=bool(going_on))

    def emit(record: dict) -> None:
        if not lead:  # one log for the run, written by rank 0
            return
        records.append(record)
        with log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, sort_keys=True) + "\n")

    emit({"event": "start", "stage": args.stage, "precision": precision, "teacher_precision": teacher_precision,
          "teacher_digest": parent, "student": manifest["digest"], "two_bit_linears": len(w2.linears(model)),
          "frozen_code_parameters": len(vq.frozen(model)), "lr_vq": rates,
          "rotation_products_to": w2.DENSE_BLOCK,  # the widest block whose trained rotation is one matrix product
          "prompts": list(prompts.ids.shape), "held_out_prompts": list(held.ids.shape), "steps": args.steps,
          "prompts_per_step": args.prompts_per_step, "samples": args.samples, "pass_rows": args.pass_rows,
          "max_new_tokens": args.max_new_tokens, "max_prompt_tokens": args.max_prompt_tokens, "eos": args.eos, "coef": args.coef, "anchor": args.anchor,
          "k": args.k, "temperature": args.temperature, "shuffle_rewards": args.shuffle_rewards,
          "check_update": args.check_update, "ranks": ranks,
          "rollouts": str(rollouts_dir) if rollouts_dir is not None else None,
          "refresh": args.refresh if rollouts_dir is not None else None,
          "lag": getattr(args, "lag", 0) if rollouts_dir is not None else None, "layers_recomputed": recomputed,
          "lr_latent": args.lr_latent, "lr_scale": args.lr_scale, "lr_floor": args.lr_floor, "seed": args.seed,
          "lr_rotation": args.lr_rotation, "rotation": args.rotation if args.lr_rotation is not None else None,
          "angles_trained": distill.angle_count(model) if args.lr_rotation is not None else 0,
          "stop_loops": args.stop_loops, "distil_rows": args.distil_rows, "distil_weight": args.distil_weight if distil else None,
          "distil": list(distil[0].shape) if distil else None})
    sites = w2.linears(model)
    if mesh is not None:
        stored = tuple(km.stored_state(model))
        kmesh.shard(model, model.model.layers, mesh)
    params, optimizer = distill.stage_optimizer(model, False, args.lr_scale, args.lr_latent, args.fused,
                                     lr_rotation=args.lr_rotation, rotation=args.rotation,
                                     lr_offset=getattr(args, "lr_offset", None), lr_vq=rates)
    if mesh is None:
        stored = tuple(km.stored_state(model))  # with the angles a trained rotation has just been given
    run = loop.start(model, params, precision, optimizer)
    began, codes = time.monotonic(), distill.CodeLog(model, mesh)
    zero = lambda: {"steps": 0, "tokens": 0, "rows": 0, "ended": 0, "halted": 0, "gap": 0.0, "reward": 0.0, "kl": 0.0, "masked": 0.0,
                    "plain": 0.0, "plain_weight": 0.0, "weight": 0.0, "sampling": 0.0, "training": 0.0, "before": 0.0, "after": 0.0, "lowered": 0,
                    "fresh": [0.0] * 4, "stale": [0.0] * 4}
    # With --rollouts, the drift of the first and of the last step of each round (the freshest text and the stalest).
    gauged = lambda values: None if not values[0] else {
        "tokens": int(values[0]), "mean_abs_log_ratio": values[1] / values[0], "largest_abs_log_ratio": values[3],
        "mean_abs_advantage": values[2] / values[0]}
    since, written = zero(), 0
    first = resume["step"] if resume else 0
    if resume is not None:
        # This rank's part of the optimizer, its bytes checked against the checkpoint's record before they are read
        # as tensors; the ranks tell each other what they found and refuse together, as the pilot's do.
        path = Path(args.resume) / distill.shards_file(kmesh.rank(mesh))
        payload = path.read_bytes() if path.is_file() else b""
        found = kmesh.gather({"sha256": mf.sha256_bytes(payload), "bytes": len(payload)} == resume["optimizers"][kmesh.rank(mesh)], mesh)
        if not all(found):
            raise ValueError(f"{args.resume}: the optimizer state of rank {[r for r, ok in enumerate(found) if not ok]} "
                             "is not the bytes the checkpoint records")
        kmesh.load_optimizer_shards(optimizer, torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True), mesh)
        del payload
        written = resume["written"]
        emit({"event": "resume", "precision": precision, "step": first, "from": str(args.resume)})

    def checkpoint(step: int) -> None:
        """The run as it stands before step `step`, a round's first, to go on from (`--resume`): the gathered model,
        each rank's part of the optimizer beside it, and what a resumed run must match. Written beside its place
        and renamed into it; older ones are removed after it, `--checkpoints-kept` of them staying."""
        target = Path(args.checkpoint) / f"step-{step}"
        if any(kmesh.gather(target.exists(), mesh)):
            raise FileExistsError(f"{target} exists: a sharded run does not write over a checkpoint")
        let_cache_go()
        state, part = kmesh.full_state(model, stored, mesh), distill.part_folder(target)
        if lead and part.exists():
            shutil.rmtree(part)
        kmesh.gather(None, mesh)
        part.mkdir(parents=True, exist_ok=True)
        path = part / distill.shards_file(kmesh.rank(mesh))
        torch.save(kmesh.optimizer_shards(optimizer), path)
        record = {"precision": precision, "step": step, "trainable": list(params.names), "parent": parent,
                  "sites": sorted(sites), "config": model.config.to_dict(), "sign_latents": False,
                  "rotation": args.rotation if w2.angle_names(model) else None, "frozen_codes": held_on,
                  "held_dtypes": vq.held_dtypes(model) if held_on else None,
                  "stage": args.stage, "settings": json.loads(json.dumps(settings)), "start": {"student": manifest["digest"]},
                  "ranks": ranks, "written": written, "optimizers": kmesh.gather(mf.file_entry(path), mesh)}
        if lead:
            distill.write_gathered(part, state, record)
            part.rename(target)
        kmesh.gather(None, mesh)  # every rank waits here until the folder is in place
        emit({"event": "checkpoint", "step": step, "written_tokens": written, "artifact": str(target), "ranks": ranks})
        if lead:
            kept = sorted((p for p in Path(args.checkpoint).glob("step-*") if p.name[5:].isdigit()), key=lambda p: int(p.name[5:]))
            for old in kept[:-getattr(args, "checkpoints_kept", 1)]:
                shutil.rmtree(old)

    def let_cache_go() -> None:
        """The allocator's cached blocks given back before the whole model is gathered. Every pass of a step leaves
        blocks of its own widths cached, and with replies of thousands of positions those fill a card; the gather
        then finds no free memory to map until the allocator frees them (measured on a 27B at reply limits of
        12,288: every rank's card at its ceiling once, while gathering, with its tensors at 139 GB at most). The
        numbers do not change."""
        if torch.device(args.device).type == "cuda":
            torch.cuda.empty_cache()

    def publish(step: int, folder: Path) -> None:
        """The student as it is before step `step`, gathered, for the writers (and, at the end, as the run's result
        for `w2_pilot assemble`). Nothing is written over."""
        recorded = {"precision": precision, "step": step, "trainable": list(params.names), "parent": parent,
                    "sites": sorted(sites), "config": model.config.to_dict(), "sign_latents": False,
                    "rotation": args.rotation if w2.angle_names(model) else None, "frozen_codes": held_on,
                    "held_dtypes": vq.held_dtypes(model) if held_on else None}
        if mesh is not None:
            let_cache_go()
            distill.gather_student(model, stored, mesh, folder, recorded)
            return
        if folder.exists():
            raise FileExistsError(f"{folder} exists: a run does not write over a gathered model")
        state, part = model.state_dict(), distill.part_folder(folder)
        distill.write_gathered(part, {name: state[name].detach().cpu().clone() for name in stored}, recorded)
        part.rename(folder)

    # The offsets' window, in steps: their rate is 0 until --offset-from, then rises over --offset-warmup to
    # --lr-offset, on top of the stage's schedule (`distill.offset_ramp`): AdamW collects their moments meanwhile.
    window = argparse.Namespace(offset_from=getattr(args, "offset_from", 0), offset_warmup=getattr(args, "offset_warmup", 0))

    def offset_rate(step: int) -> float | None:
        """The offsets' rate for the step that starts at a reading line: the stage's schedule times their own ramp."""
        base = next((group["base"] for group in optimizer.param_groups if group.get("kind") == "offset"), None)
        if base is None:
            return None
        at = min(step, args.steps - 1)
        return (base * distill.schedule(at, args.steps, max(1, round(args.warmup * args.steps)), args.lr_floor)
                * distill.offset_ramp(window, at))

    last_offsets = None

    def held_out(step: int) -> None:
        nonlocal since, last_offsets
        started, scores = time.monotonic(), {}
        offsets, last_offsets = distill.offset_line(model, optimizer, last_offsets, offset_rate(step), mesh)
        if rollouts_dir is None:  # with --rollouts a writer reads each version it loads
            scores = evaluate(model, precision, teacher, teacher_precision, held, count=args.eval_prompts,
                              samples=args.eval_samples, max_new_tokens=args.max_new_tokens, eos_token_id=args.eos,
                              reward=reward, stop_loops=args.stop_loops, staging=staging_of(args, held))
        if plain is not None:  # the pilot's rows, where every position counts: what distillation was measured by
            with codes.forward():  # on a mesh the codes are read in these forwards (without plain rows: not read)
                scores["plain"] = distill.evaluate(model, precision, plain[0], plain[1], batch_rows=args.pass_rows,
                                                 device=args.device, mesh=mesh)
        changed, back = codes.read()
        n, tokens = since["steps"], since["tokens"]
        emit({"event": "eval", "step": step, "written_tokens": written, "held_out": scores, "codes_changed": changed,
              "codes_flipped_back": back,  # changed since the last line, back to the line before's
              # How far the trained rotations are from the Hadamard matrix, in radians; None while they are fixed.
              **dict(zip(("rotation_largest_angle", "rotation_rms_angle"), distill.rotation_moved(model, mesh))),
              # The offsets of a grid that has them, as the pilot's line reads them (`distill.offset_line`).
              **offsets,
              # Since the last line, over the tokens the student wrote in training.
              "train_reverse_kl": since["gap"] / tokens if n and args.stage == "opd" else None,
              "train_reward": since["reward"] / since["rows"] if n and args.stage == "rl" else None,
              "train_anchor_kl": since["kl"] / since["weight"] if n and args.anchor else None,
              # The plain rows' KL to the teacher, over their positions (with --distil-rows).
              "train_plain_kl": since["plain"] / since["plain_weight"] if n and distil is not None else None,
              "train_ended": since["ended"] / since["rows"] if n else None,
              # --stop-loops: the share of written rows the loop stop halted (scored as not ended).
              "train_halted": since["halted"] / since["rows"] if n and args.stop_loops else None,
              "masked_share": since["masked"] / since["weight"] if n else None,  # left out by the ratio band
              # --rollouts: how far the student was from the copy that wrote a step's text, over the tokens the band
              # keeps, at the first steps of the rounds since the last line and at their last steps.
              "drift_first": gauged(since["fresh"]), "drift_last": gauged(since["stale"]),
              # --check-update: the reverse KL at the tokens of each step's own continuations, before that step's
              # update and after it, and the share of steps whose update lowered it.
              "step_reverse_kl_before": since["before"] / tokens if n and args.check_update else None,
              "step_reverse_kl_after": since["after"] / tokens if n and args.check_update else None,
              "steps_lowered": since["lowered"] / n if n and args.check_update else None,
              "sampling_seconds": round(since["sampling"], 3), "training_seconds": round(since["training"], 3),
              "eval_seconds": round(time.monotonic() - started, 3), **distill.mesh_memory(args.device, mesh),
              "seconds": round(time.monotonic() - began, 3)})
        since = zero()

    for step in range(first, args.steps):
        if step % args.eval_every == 0 and not (resume is not None and step == first):  # logged before the checkpoint
            held_out(step)
        if saved_every and step > first and step % saved_every == 0:
            checkpoint(step)
        factor = distill.schedule(step, args.steps, max(1, round(args.warmup * args.steps)), args.lr_floor)
        for group in optimizer.param_groups:
            group["lr"] = group["base"] * factor * (distill.offset_ramp(window, step) if group.get("kind") == "offset" else 1.0)
        clock = time.monotonic()
        if rollouts_dir is None:
            groups, seen = rollouts(
                model, precision, teacher, teacher_precision, prompts, _picks(prompts, args, step),
                stage=args.stage, samples=args.samples, max_new_tokens=args.max_new_tokens, eos_token_id=args.eos,
                seed=_step_seed(args, step), coef=args.coef, anchor=args.anchor, k=args.k,
                temperature=args.temperature, reward=reward, shuffle_rewards=args.shuffle_rewards,
                stop_loops=args.stop_loops, staging=staging_of(args, prompts))
        else:
            version = written_by(step, args.refresh, args.lag)
            groups, seen = read_parts(rollouts_dir, step, step_parts(args), args.device, args.wait_minutes, under, version,
                                      manifest["digest"])
            if getattr(args, "prune", False) and lead and step % args.refresh == 0:
                # This round's first file is here, so every writer has left the round before: no version older
                # than this round's will be loaded again. The run's start is not in the folder and is kept.
                for old in versions(args.steps, args.refresh)[1:]:
                    if old < version and version_folder(rollouts_dir, old).exists():
                        shutil.rmtree(version_folder(rollouts_dir, old))
        since["sampling"] += time.monotonic() - clock
        passes = (passes_by_positions(groups, args.pass_rows, args.pass_positions, ranks)
                  if getattr(args, "pass_positions", 0) else passes_of(groups, args.pass_rows))
        also = []
        if distil is not None:
            # The step's plain rows: a fresh order each pass over them, by the run's seed; the last partial step of a
            # pass is left out, as a step's prompts are.
            whole = len(distil[0]) - len(distil[0]) % args.distil_rows
            epoch, position = divmod(step * args.distil_rows, whole)
            mine = kd.permutation(len(distil[0]), args.seed + 1, epoch)[position:position + args.distil_rows]
            also = [of_kind(kt.rows_batch(distil[0][index].to(args.device), distill.teacher_slice(distil[1], index, args.device)), False)
                    for index in mine.split(args.pass_rows)]
            passes = [of_kind(part, True) for part in passes]
        if mesh is not None:
            # A forward of a sharded model is a collective, so every rank runs the same number of passes: rank r
            # takes every `ranks`-th. The passes weigh differently, and the mesh's step gives each rank the step's totals.
            if len(passes) % ranks or len(also) % ranks:
                raise ValueError(f"a step's {len(passes)} passes of written rows and {len(also)} of plain rows cannot be "
                                 f"shared equally by {ranks} ranks")
            passes, also = passes[kmesh.rank(mesh)::ranks], also[kmesh.rank(mesh)::ranks]
        if rollouts_dir is not None and not getattr(args, "no_drift", False):
            ends = [name for name, at in (("fresh", 0), ("stale", args.refresh - 1)) if step % args.refresh == at]
            if step + 1 == args.steps and "stale" not in ends:
                ends.append("stale")  # a last round cut short by the run's end
            if ends:
                found = drift(model, precision, passes, band)  # a forward on every rank: a collective on a mesh
                if mesh is not None:
                    found = kmesh.total(found[:3], mesh).tolist() + kmesh.total(found[3:], mesh, op=kmesh.dist.ReduceOp.MAX).tolist()
                for name in ends:
                    since[name] = [a + b for a, b in zip(since[name][:3], found[:3])] + [max(since[name][3], found[3])]
        here = lambda: sum(float(reverse_kl(model, precision, teacher, teacher_precision, part)[0].sum()) for part in passes)
        before = here() if args.check_update else 0.0
        clock = time.monotonic()
        if mesh is None:
            metrics = loop.step(model, run, passes + also, signals, optimizer, max_grad_norm=args.max_grad_norm)
        else:
            metrics = kmesh.step(model, run, passes + also, signals, optimizer, mesh, max_grad_norm=args.max_grad_norm)
        since["training"] += time.monotonic() - clock
        # The step's gradients are let go at once: the next thing held on the device is the sampler's weights.
        optimizer.zero_grad(set_to_none=True)
        if args.check_update:  # the same tokens, read again by the student the step has just changed
            after = here()
            since["before"], since["after"], since["lowered"] = since["before"] + before, since["after"] + after, since["lowered"] + (after < before)
        for name in ("tokens", "rows", "ended", "halted", "gap", "reward"):
            since[name] += seen.get(name, 0)
        since["steps"] += 1
        since["weight"] += metrics.weight["pg"]
        since["masked"] += metrics.masked["pg"]
        if args.anchor:  # the step reports the anchor times its coefficient; logged without it, by token
            since["kl"] += metrics.loss["kl"] * metrics.weight["kl"] / args.anchor
        if distil is not None and args.distil_weight:
            since["plain"] += metrics.loss["plain"] * metrics.weight["plain"] / args.distil_weight
            since["plain_weight"] += metrics.weight["plain"]
        written += seen["tokens"]
        if rollouts_dir is not None and ((step + 1) % args.refresh == 0 or step + 1 == args.steps):
            target = version_folder(rollouts_dir, step + 1)
            if resume is not None and mesh is not None and all(kmesh.gather((target / distill.GATHERED_FILE).exists(), mesh)):
                # Published before the run was stopped, from these same steps: the writers have it, and it stays.
                emit({"event": "published", "step": step + 1, "version": str(target), "kept": True})
            else:
                publish(step + 1, target)  # what the writers load for the next steps
                emit({"event": "published", "step": step + 1, "version": str(target)})
    held_out(args.steps)
    if args.save and mesh is not None:
        publish(args.steps, Path(args.save))
        emit({"event": "gathered", "state": str(args.save), "tensors": len(stored)})
    elif args.save:
        # A trained rotation is saved as stored angles, as the pilot saves it: a fixed-rotation student, its forward
        # the same, which the next stage loads and may train on from there.
        angles = set(w2.angle_names(model))
        kept = w2.fix_rotation(model) if angles else None
        manifest = ck.save(model, args.save, precision=precision, parent=parent, step=args.steps,
                           trainable=[name for name in params.names if name not in angles], frozen_codes=held_on)
        emit({"event": "saved", "artifact": str(args.save), "digest": manifest["digest"], "rotations_stored": kept})
    emit({"event": "end", "steps": args.steps, "written_tokens": written, "seconds": round(time.monotonic() - began, 3)})
    if mesh is not None:
        kmesh.leave()
    return records


def parser() -> argparse.ArgumentParser:
    """The command line of both stages; a task's own program adds to it and calls train(args, reward=...)."""
    top = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    commands = top.add_subparsers(dest="stage", required=True)
    for stage, text in (("opd", "on-policy distillation: the teacher scores the student's own tokens"),
                        ("rl", "a checker rewards the student's continuations")):
        r = commands.add_parser(stage, help=text)
        r.add_argument("--student", default=None, help="the quantized student the stage starts from, on two-bit linears or frozen-code grids (not with --resume)")
        for name in ("prompts", "held-out", "log"):
            r.add_argument(f"--{name}", required=True)
        r.add_argument("--checkpoint", default=None, help="a folder for checkpoints of a sharded trainer in progress")
        r.add_argument("--checkpoint-every", type=int, default=0, metavar="STEPS",
                       help="steps between checkpoints: a multiple of --eval-every and of --refresh")
        r.add_argument("--checkpoints-kept", type=int, default=1, help="how many of the newest checkpoints stay")
        r.add_argument("--resume", default=None, help="a checkpoint of this run: go on from its step, same settings")
        r.add_argument("--teacher", default=None, help="the 16-bit teacher's artifact; not needed by a trainer that reads --rollouts")
        r.add_argument("--rollouts", default=None,
                       help="a folder shared by writers and trainers: each step's written rows as a file, and the "
                            "student the trainers publish every --refresh steps. Without it the run writes its own rows")
        r.add_argument("--refresh", type=int, default=1, help="steps between two published versions of the student")
        r.add_argument("--lag", type=int, default=0, choices=(0, 1, 2),
                       help="with --rollouts: a round is written by the student published this many rounds before "
                            "the round's own (0: its own). With 1 the writers write while the trainers train the "
                            "round before; the text is up to two rounds old. The same for writers and trainers")
        r.add_argument("--prune", action="store_true",
                       help="a trainer with --rollouts: delete each published student once no round will be written "
                            "from it any more (the last ones stay)")
        r.add_argument("--recompute", type=int, nargs="?", const=1, default=0, metavar="N",
                       help="a trainer with --rollouts: keep only the input of every N-th decoder layer and make its "
                            "activations again in the backward pass: far less memory a pass, one more forward")
        r.add_argument("--no-drift", action="store_true",
                       help="with --rollouts: do not read, at the first and last step of each round, how far the "
                            "student is from the copy that wrote the step's text (one more forward of those steps)")
        r.add_argument("--write", action="store_true",
                       help="this process is a writer: it holds the student whole and the teacher, and writes the steps' files")
        r.add_argument("--writer", type=int, default=0, help="which writer this is")
        r.add_argument("--served", action="store_true",
                       help="with --write: a serving engine writes the rows (--serve), this writer scores them: it "
                            "reads its parts' replies, reads them with the student and the teacher, and writes the "
                            "step files as a writer does")
        r.add_argument("--serve", action="store_true",
                       help="this process is the engine side: for each round it puts the round's student version on "
                            "the servers (--reload) and sends them every row of the round's parts, writing each part's "
                            "replies for the --served writers. It holds no model")
        r.add_argument("--servers", nargs="+", default=None, metavar="URL", help="--serve: the engine servers' base URLs")
        r.add_argument("--engine", choices=("llama", "openai"), default="openai",
                       help="--serve: what the servers speak: llama-server's /completion or an OpenAI-compatible "
                            "/v1/completions (vLLM)")
        r.add_argument("--engine-slots", type=int, default=32, metavar="N", help="--serve: requests at once a server")
        r.add_argument("--engine-timeout", type=float, default=7200.0, metavar="SECONDS",
                       help="--serve: how long one request may take")
        r.add_argument("--serve-order", choices=("limit", "step"), default="limit",
                       help="--serve: send a round's rows longest limits first (limit), or its first step first (step)")
        r.add_argument("--reload", default=None, metavar="COMMAND",
                       help="--serve: a shell command that puts a student version on the servers: run with "
                            "KILN_VERSION, KILN_VERSION_DIR (the start student, or a published version) and "
                            "KILN_SERVED_NAME in its environment; the servers then serve it under that name")
        r.add_argument("--writers", type=int, default=1, help="how many writers share the steps")
        r.add_argument("--wait-minutes", type=float, default=60.0,
                       help="how long a trainer waits for a step's file, or a writer for a version, before it gives up")
        r.add_argument("--mesh", action="store_true",
                       help="this process is one rank of a sharded trainer (RANK, WORLD_SIZE, MASTER_ADDR and MASTER_PORT "
                            "in the environment); needs --rollouts")
        r.add_argument("--plain-held-out", nargs=2, default=None, metavar=("ROWS", "TARGETS"),
                       help="the pilot's held-out rows and targets, scored at every position")
        r.add_argument("--plain-rows", type=int, default=0, help="use only the first N plain held-out rows (0: all)")
        r.add_argument("--steps", type=int, required=True, help="optimizer steps")
        r.add_argument("--eval-every", type=int, default=10, help="steps between held-out evaluations")
        r.add_argument("--eval-prompts", type=int, default=32, help="held-out prompts continued at each evaluation")
        r.add_argument("--eval-samples", type=int, default=2, help="continuations of each held-out prompt")
        r.add_argument("--prompts-per-step", type=int, default=4, help="groups in one optimizer step")
        r.add_argument("--samples", type=int, default=4, help="continuations of each prompt: the group")
        r.add_argument("--pass-rows", type=int, default=4,
                       help="rows in one forward and backward pass, at most: groups that fit are put together")
        r.add_argument("--max-new-tokens", type=int, default=64)
        r.add_argument("--max-prompt-tokens", type=int, default=0, help="leave out longer prompts (0: keep all)")
        r.add_argument("--eos", type=int, nargs="+", default=None,
                       help="the end-of-turn token, or several: nothing after a row's first end carries a loss")
        r.add_argument("--coef", type=float, default=1.0, help="opd: the factor on log π_student − log π_teacher")
        r.add_argument("--anchor", type=float, default=0.0,
                       help="weight of the forward KL to the teacher's top-K on the written tokens (0: none)")
        r.add_argument("--k", type=int, default=128, help="the teacher IDs the anchor keeps")
        r.add_argument("--temperature", type=float, default=1.0, help="the anchor's temperature")
        r.add_argument("--pass-positions", type=int, default=0, metavar="N",
                       help="a trainer's passes are filled by positions as well as rows: at most this many (rows times "
                            "the pass's longest row), rows in order of length whatever prompt they continue. For steps "
                            "whose rows differ much in length (0: passes by rows alone)")
        r.add_argument("--read-every", type=int, default=1, metavar="N",
                       help="the first writer takes the held-out readings on every N-th round's student version and on "
                            "the run's end (1: on every version). A reading writes its replies to their limits")
        r.add_argument("--step-writers", type=int, default=1, metavar="K",
                       help="K writers share each step, each writing every K-th of its prompts into a file of its own: "
                            "with K times --refresh writers a round is --refresh steps, so a reply's student is "
                            "--refresh to twice that many steps old (1: a step is one writer's)")
        r.add_argument("--hold-rotation", action="store_true",
                       help="a writer turns each two-bit linear's input by one product with its block's matrix, made "
                            "once a student version, in place of the transform's stages at every token: the same "
                            "rotation to fp32 rounding, and most of the time of a written token on a large model")
        r.add_argument("--rotation-product", choices=w2.ROTATION_PRODUCTS, default="fp32",
                       help="with --hold-rotation, how a writer takes that product: fp32 (default), or on the tensor "
                            "cores in tf32 or bf16, which round every turned activation: another sample of the policy")
        r.add_argument("--decode-graphs", action="store_true",
                       help="a writer decodes in fixed shapes with the model's static cache, each token's forward "
                            "replayed as a CUDA graph on a GPU: the launches of a token at once, where few rows leave "
                            "the card waiting on them. The logits agree with the growing cache's to rounding")
        r.add_argument("--write-first", type=int, default=0, metavar="TOKENS",
                       help="write a step's rows in stages: all to this many new tokens, those still writing on to "
                            "twice that, and so on (0: one batch a step). For replies of thousands of tokens")
        r.add_argument("--write-positions", type=int, default=0, metavar="N",
                       help="with --write-first: the positions one forward may hold, rows times its longest sequence")
        r.add_argument("--write-rows", type=int, default=0, metavar="N",
                       help="with --write-first: the rows one forward may hold")
        r.add_argument("--part-limits", type=int, nargs="*", default=None, metavar="TOKENS",
                       help="with --write-first: a reply limit for each part of the prompts file, in the parts' order")
        r.add_argument("--stop-loops", action="store_true",
                       help="a continuation whose last tokens loop (the same 64 tokens or fewer, three times over 48 "
                            "tokens or more) writes no more; it has not ended, and nothing after the loop carries a loss")
        r.add_argument("--distil", nargs=2, default=None, metavar=("ROWS", "TARGETS"),
                       help="plain token rows and the teacher's stored targets for them, to distil on beside the written rows")
        r.add_argument("--distil-rows", type=int, default=0, help="plain rows in each step (0: none); needs --anchor")
        r.add_argument("--distil-weight", type=float, default=1.0, help="weight of the plain rows' forward KL to the teacher")
        r.add_argument("--shuffle-rewards", action="store_true",
                       help="rl: hand each step's rewards to its rows at random, the control")
        r.add_argument("--check-update", action="store_true",
                       help="read the reverse KL at each step's own tokens before and after its update")
        r.add_argument("--compute", choices=("fp32", "bf16"), default="fp32",
                       help="the student's matmuls: its saved contract's fp32 or 16-bit sibling, for sampling and training alike")
        r.add_argument("--fused", action="store_true", help="torch's fused AdamW")
        r.add_argument("--lr-latent", type=float, default=2e-6)
        r.add_argument("--lr-scale", type=float, default=1e-4)
        r.add_argument("--lr-vq", action="append", default=None, metavar="KIND=RATE",
                       help="a frozen-code kind that trains, at its rate (one of %s); once a kind. Without, a student "
                            "held on frozen-code grids trains nothing of them" % ", ".join(vq.KINDS))
        r.add_argument("--lr-offset", type=float, default=None,
                       help="train the groups' offsets at this rate, on a student whose grid has them (default: "
                            "they stay where the student has them)")
        r.add_argument("--offset-from", type=int, default=0, metavar="STEPS",
                       help="the offsets' rate is 0 for this many steps, while the optimizer collects their statistics")
        r.add_argument("--offset-warmup", type=int, default=0, metavar="STEPS",
                       help="then it rises to --lr-offset over this many steps, on top of the stage's schedule")
        r.add_argument("--warmup", type=float, default=0.03, help="fraction of the steps spent warming up")
        r.add_argument("--lr-floor", type=float, default=0.0,
                       help="where the cosine ends, as a fraction of the peak rate: 0 decays to zero, 1 holds the peak")
        r.add_argument("--max-grad-norm", type=float, default=None)
        r.add_argument("--seed", type=int, default=0)
        r.add_argument("--device", default="cpu")
        r.add_argument("--teacher-device", default=None, help="where the teacher runs (default: the student's device)")
        r.add_argument("--lr-rotation", type=float, default=None,
                       help="train each rotated linear's rotation at this rate, as the pilot's option does: butterfly "
                            "angles that start where the student's rotation is (default: the rotation stays fixed)")
        r.add_argument("--rotation", choices=sorted(w2.ANGLES), default="basis",
                       help="what training the rotation means (the pilot's --rotation): basis or layer")
        r.add_argument("--save", default=None, help="write the trained student here, a kilearn checkpoint")
    return top


def main(argv=None) -> int:
    for record in train(parser().parse_args(argv)):
        if record["event"] != "start":
            print(json.dumps(record, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
