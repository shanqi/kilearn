"""Model definitions under HF names, and the strict loader (spec F4).

The HF checkpoint is the model: the training definition is the HF `transformers` class for the architecture.
"""

from __future__ import annotations

import collections
import functools
import math
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import torch
from torch import nn
from torch.distributed.fsdp import FSDPModule
from transformers import AutoConfig, AutoModelForCausalLM, PretrainedConfig
from transformers.initialization import no_init_weights

from kilearn import manifest as mf

__all__ = ["Recompute", "SHORTCUTS", "StrictLoadError", "architecture", "build", "config_sha256", "load_state_strict",
           "place", "recompute_layers", "recomputed", "stored_state"]


class StrictLoadError(RuntimeError):
    def __init__(self, mismatches: list[mf.Mismatch]):
        self.mismatches = mismatches
        super().__init__("strict load refused:\n  " + "\n  ".join(map(str, mismatches)))


def build(config: PretrainedConfig | Mapping, *, dtype: torch.dtype = torch.float32, seed: int = 0,
          init: bool = True) -> nn.Module:
    """The HF class for `config`, with seeded random weights. `init=False` leaves every tensor as allocated, for a
    caller about to strict-load all of them: drawing nine billion random numbers to overwrite them took minutes
    of every start on a 9B model."""
    if not isinstance(config, PretrainedConfig):
        config = AutoConfig.for_model(**dict(config))
    torch.manual_seed(seed)
    if init:
        return _shortcuts(_guard_linear_attention(AutoModelForCausalLM.from_config(config, dtype=dtype)))
    with no_init_weights():
        model = AutoModelForCausalLM.from_config(config, dtype=dtype)
    model.tie_weights()  # skipped with the initialisation: without it a tied configuration comes back with two tables
    return _shortcuts(_guard_linear_attention(model))


_FLA_ON_CPU = ("flash-linear-attention is loaded, so transformers sends {layer}'s linear attention to its Triton "
               "kernels on every device, and Triton cannot run CPU tensors. Run CPU work (the tests, the onboarding "
               "gates, a release's fingerprint) in an environment without flash-linear-attention.")


_REFUSING: dict[type, type] = {}  # a transformers layer class -> its subclass that refuses CPU inputs, one a process


def _refusing_cpu(cls: type) -> type:
    """A subclass of `cls` (a gated-delta-rule layer's transformers class) whose forward refuses a CPU input and
    otherwise runs `cls.forward`, as it was. It keeps the name, module and qualified name of `cls`, so whatever reads a
    layer's class by name (the fp32 islands, the support records, kilearn-run's compiled classes) reads the same, and
    it is made once per class, so every guarded layer of a class shares one (a compiled forward is reused)."""
    if cls not in _REFUSING:
        forward = cls.forward

        @functools.wraps(forward)
        def refusing(self, *args, **kwargs):
            hidden = args[0] if args else kwargs.get("hidden_states")
            if isinstance(hidden, torch.Tensor) and hidden.device.type == "cpu":
                raise RuntimeError(_FLA_ON_CPU.format(layer=cls.__name__))
            return forward(self, *args, **kwargs)

        _REFUSING[cls] = type(cls.__name__, (cls,), {"forward": refusing, "__module__": cls.__module__,
                                                     "__qualname__": cls.__qualname__, "__doc__": cls.__doc__,
                                                     "_kilearn_refuses_cpu": True})
    return _REFUSING[cls]


def _guard_linear_attention(model: nn.Module) -> nn.Module:
    """With flash-linear-attention loaded (transformers imports it as `fla` when the model's module is imported and
    then uses it for every gated-delta-rule layer, on every device), a CPU forward of such a layer fails deep in Triton
    ("Pointer argument cannot be accessed from Triton (cpu tensor?)"). Each such layer of `model` refuses it instead,
    with the reason: the layer, and no other, is given its class's refusing subclass (_refusing_cpu), as torch's
    fully_shard gives a module its FSDP subclass. Every forward of the layer reaches the refusal, whatever path called
    it: through the model, `layer.forward(...)` directly (no hook runs there), a wrapper that kept `layer.forward`
    (accelerate's hooks, kilearn's fp32 islands), a compiled forward, or a deep copy of the model. transformers is
    left as it was, its functions and classes, and so is every model in the process that kilearn did not load: they
    run as transformers built them (on CPU, into Triton). Not a replaced `forward` on the instance: kilearn-run's
    compile option refuses a module that has one. Without `fla` loaded nothing changes: the model is as built."""
    if "fla" not in sys.modules:
        return model
    for layer in model.modules():
        cls = type(layer)
        if cls.__name__.endswith("GatedDeltaNet") and not getattr(cls, "_kilearn_refuses_cpu", False):
            layer.__class__ = _refusing_cpu(cls)
    return model


# The selector past its budget: elements a step holds at once (queries x keys, or queries x heads x blocks), and how
# many queries it chose for all at once, of them with an exact tie at the edge chosen at once ("ties at once") or by
# the loop's own steps ("loop steps"), and in forwards the loop ran whole.
_SELECTOR_CHUNK = 2 ** 26
_SELECTOR_COUNTS: collections.Counter = collections.Counter()
# Whether a device type's topk keeps the lowest-indexed of equal scores at the edge, by (device type, blocks kept).
_TIES: dict[tuple[str, int], bool] = {}


def _lowest_first(scores: torch.Tensor, edge: torch.Tensor, keep: int) -> torch.Tensor:
    """The `keep` blocks of each row of scores (rows, blocks) that a topk keeps when, of the blocks scoring the row's
    `keep`-th best (`edge`, (rows, 1)), it keeps the lowest-indexed: every block above it, then as many of those
    scoring it, from the first, as fill the rest."""
    above, tied = scores > edge, scores == edge
    return above | (tied & (tied.cumsum(-1) <= keep - above.sum(-1, keepdim=True)))


def _ties_lowest_first(device: torch.device, keep: int) -> bool:
    """Whether topk on this device, called as transformers' loop calls it (one query's block scores, `keep` kept),
    keeps the lowest-indexed of the blocks that tie at the edge. CUDA's and the Mac GPU's do (they take the scores
    above the edge, then the tied ones in the order they lie); CPU's does not (its partial sort leaves equals in an
    order that depends on the values). Probed once for each device type and budget, on the ties the selector meets:
    scores of 0 with a few above them, and scores of two values that tie in many places, on as many blocks as just
    past the budget to 24 times it."""
    key = (device.type, keep)
    if key not in _TIES:
        g, same = torch.Generator().manual_seed(0), True
        for n in sorted({keep + 1, keep + 7, 2 * keep + 3, 4 * keep, 12 * keep + 5, 24 * keep}):
            for above in sorted({0, keep // 3, keep - 1}):
                for scores in (torch.zeros(n), torch.full((n,), 0.5)):
                    if scores[0] == 0:
                        scores[torch.randperm(n, generator=g)[:above]] = torch.rand(above, generator=g) + 0.5
                    else:
                        scores[torch.randperm(n, generator=g)[:above]] = 1.0
                    kept = torch.zeros(n, dtype=torch.bool)
                    kept[scores.to(device).topk(keep, dim=0).indices.cpu()] = True
                    edge = scores.sort(descending=True).values[keep - 1:keep]
                    same = same and torch.equal(kept, _lowest_first(scores[None], edge[None], keep)[0])
        _TIES[key] = same
    return _TIES[key]


def _contiguous_rows(visible: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    """For a (batch, queries, keys) visible mask: each row's first visible key and each query's count of visible keys,
    where every query sees one contiguous range of keys and every query of a row that sees any starts at the row's
    first (a causal mask; right padding without a mask; left padding with one). None where some query does not. The
    check reads the mask a chunk of queries at a time."""
    batch, length, width = visible.shape
    positions = torch.arange(width, device=visible.device)
    first = torch.empty(batch, length, dtype=torch.long, device=visible.device)
    count = torch.empty_like(first)
    for queries in torch.arange(length, device=visible.device).split(max(1, _SELECTOR_CHUNK // max(1, batch * width))):
        seen = visible[:, queries]
        n = seen.sum(-1)
        start = seen.to(torch.uint8).argmax(-1)
        expected = (positions >= start[..., None]) & (positions < (start + n)[..., None])
        if not torch.equal(expected, seen):
            return None
        first[:, queries], count[:, queries] = start, n
    starts = torch.where(count > 0, first, width).amin(-1)
    if bool(((count > 0) & (first != starts[:, None])).any()):
        return None
    return torch.where(starts < width, starts, 0), count


def _selector(forward):
    """Qwen4ExpTextQSAIndexer's forward without its Python loop. The selector keeps, for each query, the top
    `token_budget` of the tokens it sees: the keys pooled in blocks of `compress_ratio`, the best
    `token_budget // compress_ratio` blocks, then the last incomplete block. transformers computes it with a Python loop
    over every query of every row (a torch.nonzero that waits on the device each time), which dominated a training
    step: ~49 of 56 s a step on 1,024-token rows, and it grows with every token of a row. The selector's weights receive
    no gradient either way (onboard.NO_GRADIENT).

    Keys within the budget (attention_mask's last dimension): a query has no more blocks than the budget keeps and
    keeps every one, so the selector's mask is the visible mask itself (head 0 of it, as the loop reads it), boolean
    or additive as the loop returns it, the loop's result to the bit; the selector's projection runs only to fill a
    cache.

    Keys past it, where every query sees one contiguous range of keys starting at its row's first (the causal mask of
    training and scoring, right padding without a mask, left padding with one): a row's blocks are then the same for
    every query, so each row's block keys are pooled once (as the loop pools them, block by block), every query's
    scores come from one product, and a query that sees more blocks than the budget keeps takes its best by topk. A
    query whose last block kept and first left out score exactly alike keeps of them what the loop's topk would keep:
    its order among equals decides (blocks scoring 0 just past the budget, where fewer blocks score above 0 than the
    budget keeps: 8-46% of the queries past the budget of 3k- to 24k-token rows of the release's weights). Where the
    device's topk keeps the lowest-indexed of equals (CUDA's, the Mac GPU's; probed by _ties_lowest_first) every such
    query is chosen at once, keeping them as the loop would; elsewhere (CPU) it takes the loop's own steps, one query
    at a time. The result is the loop's where the product of all queries at once rounds as the
    loop's product of one does: on CPU, to the bit. Where a device rounds them apart (the Mac's GPU, by a unit in the
    last place), a query whose two blocks at the edge sit within that rounding may keep the other one: a choice float32
    rounding decides either way (1 query of 45,144 on 4,096- to 24,576-token rows on the Mac). Masks of any other
    shape: the loop.

    With a cache (transformers makes one on every forward unless use_cache is off) both paths append the selector's
    token keys as the loop does, so a later step reads the keys the loop would have written."""
    rope = sys.modules[forward.__module__].apply_rotary_pos_emb

    def pooled(self, keys, tokens, cos, sin):
        """The loop's block keys: one row's keys at tokens (blocks, compress_ratio) averaged, normed, and rotated at
        each block's first token."""
        groups = keys.index_select(0, tokens.flatten()).view(*tokens.shape, self.index_head_dim)
        mean = self.k_layernorm(groups.float().mean(dim=1).to(keys.dtype))
        firsts = tokens[:, 0]
        return rope(mean.unsqueeze(1), cos=cos.index_select(0, firsts), sin=sin.index_select(0, firsts)).squeeze(1)

    def scores(self, q, blocks):
        """The loop's score of each block for queries q (..., heads, dim): each head's product, ReLU, summed."""
        products = torch.matmul(q.float(), blocks.float().transpose(-1, -2)).transpose(-1, -2)
        return torch.relu(products).sum(dim=-1) / math.sqrt(self.index_head_dim)

    def loop_steps(self, q, keys, cos, sin, visible):
        """The loop's own steps for one query: the tokens it keeps."""
        local = torch.nonzero(visible, as_tuple=False).flatten()
        n = local.shape[-1] // self.compress_ratio
        tokens = local[: n * self.compress_ratio].view(n, self.compress_ratio)
        best = scores(self, q, pooled(self, keys, tokens, cos, sin)).topk(min(self.block_topk, n), dim=0).indices
        return torch.cat([tokens.index_select(0, best).flatten(), local[n * self.compress_ratio:]])

    def choose(self, q, keys, cos, sin, visible, starts, count):
        """The selected tokens, (batch, queries, keys), for a mask _contiguous_rows accepts."""
        ratio, keep, width = self.compress_ratio, self.block_topk, visible.shape[-1]
        selected = visible.clone()
        blocks = torch.div(count, ratio, rounding_mode="floor")
        positions = torch.arange(width, device=visible.device)
        lowest_first = _ties_lowest_first(visible.device, keep)
        for b in range(visible.shape[0]):
            past = torch.nonzero(blocks[b] > keep).flatten()
            if not past.numel():
                continue
            start, n = int(starts[b]), int(blocks[b].max())
            tokens = torch.arange(start, start + n * ratio, device=visible.device).view(n, ratio)
            block_keys = pooled(self, keys[b], tokens, cos[b], sin[b])
            for queries in past.split(max(1, _SELECTOR_CHUNK // max(q.shape[2] * n, width))):
                seen = blocks[b, queries]
                got = scores(self, q[b, queries], block_keys)
                got = got.masked_fill(torch.arange(n, device=got.device) >= seen[:, None], float("-inf"))
                values, best = got.topk(keep + 1, dim=-1)
                # an exact tie at the edge: which of the tied blocks the loop keeps is its own topk's
                certain = values[:, keep - 1] > values[:, keep]
                if lowest_first:  # the loop's topk keeps the lowest-indexed of equals: so are they kept here
                    kept, unsure = _lowest_first(got, values[:, keep - 1:keep], keep), []
                    _SELECTOR_COUNTS["ties at once"] += int((~certain).sum())
                else:
                    kept = torch.zeros_like(got, dtype=torch.bool).scatter_(1, best[:, :keep], True)
                    unsure = torch.nonzero(~certain).flatten().tolist()
                rows = torch.zeros(len(queries), width, dtype=torch.bool, device=visible.device)
                rows[:, start:start + n * ratio] = kept.repeat_interleave(ratio, dim=1)
                rows = visible[b, queries] & (rows | (positions >= (start + seen * ratio)[:, None]))
                for j in unsure:
                    i = int(queries[j])
                    rows[j] = False
                    rows[j, loop_steps(self, q[b, i], keys[b], cos[b], sin[b], visible[b, i])] = True
                selected[b, queries] = rows
                _SELECTOR_COUNTS["chosen"] += len(queries)
                _SELECTOR_COUNTS["loop steps"] += len(unsure)
        return selected

    @functools.wraps(forward)
    def shortcut(self, hidden_states, position_embeddings, attention_mask, past_key_values=None, *args, **kwargs):
        if args or kwargs or attention_mask is None:
            return forward(self, hidden_states, position_embeddings, attention_mask, past_key_values, *args, **kwargs)
        visible = (attention_mask if attention_mask.dtype == torch.bool else attention_mask == 0)[:, :1]
        if attention_mask.shape[-1] <= self.token_budget:
            if past_key_values is not None:  # the cache the loop keeps: its token keys, as it computes them
                batch_size, seq_length, _ = hidden_states.shape
                token_k = self.index_qk_proj(hidden_states)[..., self.index_n_heads * self.index_head_dim:]
                past_key_values.update_indexer(
                    token_k.reshape(batch_size, seq_length, -1, self.index_head_dim).squeeze(2), self.layer_idx)
        else:
            with torch.no_grad():
                rows = _contiguous_rows(visible[:, 0])
            if rows is None:
                _SELECTOR_COUNTS["loop forwards"] += 1
                return forward(self, hidden_states, position_embeddings, attention_mask, past_key_values)
            # the loop's queries and keys, as it computes them
            batch_size, seq_length, _ = hidden_states.shape
            hidden_shape = (batch_size, seq_length, -1, self.index_head_dim)
            full_cos, full_sin = position_embeddings
            current_cos, current_sin = full_cos[:, -seq_length:, :], full_sin[:, -seq_length:, :]
            q, token_k = torch.split(self.index_qk_proj(hidden_states), [
                self.index_n_heads * self.index_head_dim, self.index_kv_heads * self.index_head_dim], dim=-1)
            q, raw_keys = q.reshape(*hidden_shape), token_k.reshape(*hidden_shape).squeeze(2)
            q = rope(self.q_layernorm(q), cos=current_cos, sin=current_sin, unsqueeze_dim=2)
            if past_key_values is not None:
                raw_keys = past_key_values.update_indexer(raw_keys, self.layer_idx)
            with torch.no_grad():
                visible = choose(self, q, raw_keys, full_cos, full_sin, visible[:, 0], *rows).unsqueeze(1)
        if attention_mask.is_floating_point():
            return torch.where(visible, attention_mask.new_zeros(()), torch.finfo(attention_mask.dtype).min)
        return visible
    return shortcut


# Modules whose forward kilearn replaces by one that returns the same result where it is known without the module's
# own computation, and runs that computation otherwise: by transformers class name, the replacement's maker. Each is
# installed as a subclass that keeps the class's name, module and qualified name (as _refusing_cpu), so whatever
# reads a module's class by name reads the same, and is proven equal to the class's own forward by kilearn's tests.
SHORTCUTS: dict[str, Callable] = {"Qwen4ExpTextQSAIndexer": _selector}
_SHORTCUT_CLASSES: dict[type, type] = {}


def _shortcuts(model: nn.Module) -> nn.Module:
    """Each module of `model` whose class SHORTCUTS names is given its class's shortcut subclass."""
    for module in model.modules():
        cls = type(module)
        if cls.__name__ in SHORTCUTS and not getattr(cls, "_kilearn_shortcut", False):
            if cls not in _SHORTCUT_CLASSES:
                _SHORTCUT_CLASSES[cls] = type(cls.__name__, (cls,), {
                    "forward": SHORTCUTS[cls.__name__](cls.forward), "__module__": cls.__module__,
                    "__qualname__": cls.__qualname__, "__doc__": cls.__doc__, "_kilearn_shortcut": True})
            module.__class__ = _SHORTCUT_CLASSES[cls]
    return model


@dataclass(frozen=True)
class Recompute:
    """Which decoder layers make their activations again in the backward pass: one pattern, two ways to say it,
    one meaning. Layers are counted as transformers counts them for its `every_n_layers`: the model's
    `GradientCheckpointingLayer`s in the order of `model.modules()`, from 0.

    - `every=N`: layers 0, N, 2N, ... recompute, and the others keep their activations. `every=1` is every layer.
    - `keep_every=K`: layers 0, K, 2K, ... keep their activations, and every other layer recomputes. K is 2 or
      more: K = 1 would keep every layer, and recompute none.

    The two are complements, not synonyms: `every=2` recomputes layers 0 and 2 of four, `keep_every=2` layers 1
    and 3. Exactly one is given."""

    every: int | None = None
    keep_every: int | None = None

    def __post_init__(self):
        if (self.every is None) == (self.keep_every is None):
            raise ValueError("a recompute pattern is one of every=N or keep_every=K")
        if self.every is not None and (type(self.every) is not int or self.every < 1):
            raise ValueError("recompute every n-th layer: n is a positive integer")
        if self.keep_every is not None and (type(self.keep_every) is not int or self.keep_every < 2):
            raise ValueError("keep every k-th layer and recompute the others: k is an integer, 2 or more")

    def recomputes(self, index: int) -> bool:
        """Whether layer `index` (counted as above) recomputes its activations."""
        return index % self.every == 0 if self.every is not None else index % self.keep_every != 0

    def layers(self, count: int) -> tuple[int, ...]:
        """The layers that recompute, of a model with `count`: what `recomputed` reads back once it is applied."""
        return tuple(i for i in range(count) if self.recomputes(i))

    def record(self) -> dict:
        """The pattern as it was given, for a run's record: {"every": N} or {"keep_every": K}."""
        return {"every": self.every} if self.every is not None else {"keep_every": self.keep_every}


def recompute_layers(model: nn.Module, every: int | None = None, *, keep_every: int | None = None) -> int:
    """Make the decoder layers `Recompute(every=every)` or `Recompute(keep_every=keep_every)` names keep only their
    input through a training forward and make their activations again in the backward pass (Hugging Face's
    gradient checkpointing, torch's `checkpoint`), and return how many layers do so. With neither, every layer
    does (`every=1`). One more forward of those layers a step buys back nearly all they kept: what is left is a
    hidden state a layer, the head, and one layer's activations at a time.

    Without re-entrant autograd: the re-entrant form gives a layer whose input needs no gradient — the first, under
    a frozen embedding — no gradients at all. It acts in training mode only, and a model with no such layer, or a
    pattern that leaves none of its layers recomputing, is refused rather than run as before under the option's
    name. `recomputed(model)` reads back which layers do."""
    from transformers.modeling_layers import GradientCheckpointingLayer

    pattern = Recompute(every=1 if every is None and keep_every is None else every, keep_every=keep_every)
    if not getattr(model, "supports_gradient_checkpointing", False):
        raise ValueError(f"{type(model).__name__} has no layers that recompute their activations")
    every = pattern.every or 1  # keep_every: every layer first, then the kept ones are set back below
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}, every_n_layers=every)
    layers = [m for m in model.modules() if isinstance(m, GradientCheckpointingLayer)]
    if pattern.keep_every is not None:
        for i, layer in enumerate(layers):
            layer.gradient_checkpointing = pattern.recomputes(i)
    count = sum(bool(m.gradient_checkpointing) for m in layers)
    if not count:
        raise ValueError(f"{type(model).__name__} has no layers that recompute their activations")
    return count


def recomputed(model: nn.Module) -> tuple[int, ...]:
    """The decoder layers that recompute their activations in a training pass, counted as `Recompute` counts them:
    read from the model, so what a run records is what it ran. Empty where none does."""
    from transformers.modeling_layers import GradientCheckpointingLayer

    layers = [m for m in model.modules() if isinstance(m, GradientCheckpointingLayer)]
    return tuple(i for i, m in enumerate(layers) if m.gradient_checkpointing)


def architecture(model: nn.Module) -> str:
    """The name of the HF class the model is built from: what a manifest, a support record and a declaration are
    keyed by. torch's fully_shard regroups a module under a subclass it names FSDP<Class> (kilearn/mesh.py); the
    architecture is the class underneath, and a sharded model is the model it was."""
    return next(c for c in type(model).__mro__ if not issubclass(c, FSDPModule)).__name__


@contextmanager
def in_mode(model: nn.Module, *, training: bool):
    """`model.train(training)` for the duration, then every module's own mode put back: a part the caller keeps in
    evaluation mode stays there, which `model.train(was_training)` would undo (it sets every module to the top's)."""
    modes = [(module, module.training) for module in model.modules()]
    model.train(training)
    try:
        yield model
    finally:
        for module, was in modes:
            module.training = was


def place(model: nn.Module, device: str | torch.device, *, host: Sequence[str] = ()) -> None:
    """`model.to(device)`, except that the modules named in `host` (full module names) keep their tensors in host
    memory. Such a module computes on its own tensors' device, as a lookup table does whose caller moves the ids to it
    and the rows back (onboard.HOST_RESIDENT declares them, onboard.host_resident finds them in a model)."""
    device = torch.device(device)
    if not host:
        model.to(device)
        return
    held = tuple(host)
    for name, module in model.named_modules():
        if not any(name == h or name.startswith(h + ".") for h in held):
            module._apply(lambda t: t.to(device), recurse=False)


def stored_state(model: nn.Module) -> dict[str, torch.Tensor]:
    """The tensors a checkpoint stores: the model's state_dict with aliases (tied weights) kept once (F1 rule 2)."""
    out: dict[str, torch.Tensor] = {}
    seen: set[tuple[int, int]] = set()
    for name, t in model.state_dict().items():
        key = (t.untyped_storage().data_ptr(), t.storage_offset())
        if t.numel():  # every empty tensor reports storage 0: it aliases nothing, so each is stored under its name
            if key in seen:
                continue
            seen.add(key)
        out[name] = t
    return out


def config_sha256(config: PretrainedConfig | Mapping) -> str:
    """Identity of the realized configuration, independent of its serialization defaults and source location."""
    if not isinstance(config, PretrainedConfig):
        config = AutoConfig.for_model(**dict(config))
    data = config.to_dict()
    # These describe serialization/provenance; the actual architecture is checked separately. Behavioral options,
    # including dtype, dropout and positional settings, remain part of the identity.
    for name in ("_name_or_path", "_commit_hash", "transformers_version", "architectures"):
        data.pop(name, None)
    return mf.sha256_bytes(mf.canonical_json(data))


def verify_base(model: nn.Module, base_manifest: Mapping) -> None:
    """Match the actual base tensors and realized config to a valid checkpoint identity before using an adapter."""
    mf.validate(base_manifest)
    if base_manifest["kind"] not in ("checkpoint", "export"):
        raise ValueError("an adapter base identity must describe a checkpoint or export")
    expected_model = base_manifest["model"]
    if not expected_model.get("runtime_config_sha256"):
        raise ValueError("base manifest has no realized model configuration identity; re-export it")
    state = mf.tensor_entries({n: t for n, t in stored_state(model).items()
                               if ".lora_A." not in n and ".lora_B." not in n})
    mismatches = mf.diff_tensors(base_manifest["tensors"], state)
    for name, actual in (("architecture", architecture(model)), ("runtime_config_sha256", config_sha256(model.config))):
        if expected_model[name] != actual:
            mismatches.append(mf.Mismatch("field", f"base.model.{name}", expected_model[name], actual))
    if mismatches:
        raise StrictLoadError(mismatches)


def _described(state: Mapping[str, torch.Tensor]) -> dict[str, dict]:
    """Each tensor's dtype and shape, as a manifest entry has them: what a strict load compares (no content hash)."""
    return {n: {"dtype": str(t.dtype).removeprefix("torch."), "shape": list(t.shape)} for n, t in state.items()}


def load_state_strict(model: nn.Module, tensors: Mapping[str, torch.Tensor]) -> None:
    """Copy `tensors` into `model` only if names, shapes and dtypes match exactly. Never partial, never cast. Content
    is not compared here (the caller verified it, as checkpoint.load does), so nothing is hashed: hashing the built
    model and the tensors, as this did, read every byte twice more for a comparison that ignored the hashes."""
    state = stored_state(model)
    meta = sorted(n for n, t in (*state.items(), *tensors.items()) if t.is_meta)
    if meta:  # a copy into or out of a meta tensor moves nothing: refused, not taken for a load
        raise ValueError(f"a strict load needs materialized tensors; on the meta device: {meta[:3]}"
                         f"{' ...' if len(meta) > 3 else ''}")
    mismatches = mf.diff_tensors(_described(state), _described(tensors), content=False)
    if mismatches:
        raise StrictLoadError(mismatches)
    state = stored_state(model)
    with torch.no_grad():
        for name, t in tensors.items():
            state[name].copy_(t)
