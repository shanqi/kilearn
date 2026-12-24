"""The onboarding gate and the architecture support record (the onboarding spec; testing design §7).

"This architecture is supported" is a test result, not a statement. `gate()` runs the tests on an HF checkpoint and
writes a CPU architecture/configuration baseline record; `train()` calls `require()` before running. These records
do not certify accelerator behavior. The CPU gates are G0, G1 and G8 (required), G7 (segment isolation: required
only to pack several sequences in one row) and G9 (the output-layer split: required only for the chunked head);
accelerator qualification is a separate measured receipt.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import platform
import re
import subprocess
from dataclasses import asdict, dataclass, field
from importlib.metadata import version
from pathlib import Path
from typing import Any, Mapping

import torch
from safetensors.torch import load_file
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM, PretrainedConfig

from kilearn import manifest as mf
from kilearn import model as km
from kilearn import params as kp
from kilearn import signals as ks
from kilearn import w2

__all__ = ["DECLARATIONS", "Declaration", "FROZEN_CODES", "HEADS", "HOST_RESIDENT", "LOWERED_IN_ISLANDS", "METADATA",
           "NO_GRADIENT", "NotOnboarded", "RECORDS", "RELEASES", "Release", "TABLES", "W2_LINEARS", "certifies_head",
           "certifies_packing", "contract_entry", "extend", "fp32_modules", "frozen_code_sites", "gate", "head_split",
           "host_resident", "install", "lowered", "measured_on", "no_gradient", "read_hf", "record_dirs", "register",
           "registered", "reproduces", "require", "resolve", "transform", "w2_linears"]


RECORDS = Path(__file__).parent / "support"  # records are checked in and reviewed like code
REQUIRED = ("G0", "G1", "G8")
PINNED = ("torch", "transformers", "safetensors")  # vLLM and SGLang join with G4
CANARY = "kilearn_canary_never_read"
SUPPORT_SCHEMA = "kiln.support/2"
CPU_SCOPE = {"kind": "architecture_config_baseline", "device_type": "cpu", "world_size": 1}
G8_BAND = 0.1  # G8 accepts a final loss within this fraction of its reference: the gate's resolution for learning

# What a re-run on another machine may move, and by how much: the resolution of the gate that measured it.
RESOLUTION = {
    ("G7", "leak"): ("absolute", 1e-4),  # G7 passes a drift below 1e-4 and nothing above
    ("G7", "vs_alone"): ("absolute", 1e-4),
    ("G8", "first_loss"): ("relative", 0.01),  # another CPU moves a forward loss in its fourth decimal; another
    #                                             model or configuration moves it by tenths
    ("G8", "final_loss"): ("relative", G8_BAND),  # what G8 itself accepts as the same learning against its reference
    # G9 compares the chunked head with the model's own forward; under a contract that computes in bf16 it allows
    # twice the contract's own rounding of each gradient, measured against its fp32 twin. Each number moves by bf16's
    # rounding on another machine, about 2^-8 of a value and a few of them where a sum cancels; the margin (the worst
    # gradient's share of what it is allowed) with them. The verdict is what must reproduce.
    ("G9", "loss"): ("absolute", 1e-4),  # relative to the loss, as G9 measures it
    ("G9", "gradient"): ("absolute", 1e-2),
    ("G9", "margin"): ("absolute", 1.0),
}
G9_LOSS = 1e-5  # the chunked head's loss against the model's own forward, relative, where the contract computes in fp32
# The probe's output layer gives logits this many times its own, in both computations (a forward hook): on random
# weights they are near 0, where a final cap (tanh(x / cap) · cap, Gemma's at 30) is x and a split that misses it would
# pass. A power of two, so the scaling is exact in every float format.
G9_SCALE = 64.0
# Each gradient's largest difference, as a fraction of that gradient's largest value. Not fp32's own 1e-7: the output
# layer's backward rounds each chunk's rows in its own product, and a recurrent layer's small gradients (a 4-value
# dt_bias) carry that to a few 1e-5 on the tiny model. A split that misses the logit cap or takes another module
# moves the loss itself by more than 1e-3.
G9_GRADIENT = 1e-3
G9_ROUNDING = 2.0  # under a bf16 contract, each gradient may move this many times what the contract itself moves it


def _cpu_scope(value) -> bool:
    return (isinstance(value, dict) and value.keys() == CPU_SCOPE.keys()
            and all(type(value[k]) is type(v) and value[k] == v for k, v in CPU_SCOPE.items()))

# Keys every HF config carries that describe the file, the tokenizer or inference — not the network.
METADATA = {
    "architectures": "names the class; the gate resolves it from model_type",
    "model_type": "selects the config class",
    "transformers_version": "the writer's version; the pins are what count",
    "dtype": "the stored dtype; the precision contract decides the training dtype",
    "bos_token_id": "tokenizer and generation, not the network",
    "eos_token_id": "tokenizer and generation, not the network",
    "pad_token_id": "tokenizer and generation, not the network",
    "use_cache": "inference only",
}


_VISION = "vision: text training only"
_AUDIO = "audio: text training only"


@dataclass(frozen=True)
class Declaration:
    """What onboarding an architecture declares. Everything the gate would otherwise refuse must be listed here."""

    ignored: Mapping[str, str] = field(default_factory=lambda: dict(METADATA))  # unread config key -> why
    mirrors: Mapping[str, str] = field(default_factory=dict)  # unread config key -> dotted path the model reads
    fixed: Mapping[str, Any] = field(default_factory=dict)  # unread config key -> the value the class hardcodes
    drop: Mapping[str, str] = field(default_factory=dict)  # checkpoint key prefix -> why it is not trained
    rename: Mapping[str, str] = field(default_factory=dict)  # checkpoint key prefix -> module prefix
    fp32_modules: Mapping[str, str] = field(default_factory=dict)  # module class the reference runs in fp32 -> why


DECLARATIONS: dict[str, Declaration] = {
    # Measured against the real Qwen/Qwen3.5-0.8B-Base release (tests/fixtures/qwen3.5-0.8b-base), transformers 5.17.
    "Qwen3_5ForCausalLM": Declaration(
        ignored={**METADATA,
                 "mtp_num_hidden_layers": "the multi-token-prediction head is not trained (its tensors are dropped)",
                 "mtp_use_dedicated_embeddings": "the multi-token-prediction head is not trained"},
        # transformers 5 reads partial rotary from rope_parameters; the top-level copy is dead. HF migrates a
        # top-level-only value on load, but on a conflict it silently keeps rope_parameters — so the two must agree.
        mirrors={"partial_rotary_factor": "rope_parameters.partial_rotary_factor"},
        # Unread because the HF class hardcodes them. Another value in a release means the class is wrong for it.
        fixed={"attn_output_gate": True,  # q_proj is heads*head_dim*2; the output is gated by sigmoid(gate)
               "mamba_ssm_dtype": "float32",  # the linear-attention recurrence runs in fp32 — kernels must too
               "full_attention_interval": 4,  # only generates layer_types when absent; layer_types wins silently
               "mlp_only_layers": [],  # not read at all
               # Qwen3.8-27B's configuration carries it; the 0.8B's and the 9B's leave it out. Nothing reads it:
               # Qwen3_5RMSNormGated gates by ACT2FN["silu"] whatever it says, and swish is that function.
               "output_gate_type": "swish",
               "rope_parameters.mrope_interleaved": True},  # the interleaved M-RoPE layout is hardcoded
        # Releases are multimodal: the text model is nested, and ships with an MTP head and a vision tower.
        rename={"model.language_model.": "model."},
        drop={"mtp.": "multi-token-prediction head: not trained, so speculative-decoding acceptance must be "
                      "re-measured after training",
              "model.visual.": "vision tower: text training only"},
        # Under bf16 autocast the recurrence's tensors still report float32, but its matmuls run in bf16: the state
        # was off by 4e-3 after 128 tokens. The release declares mamba_ssm_dtype float32, so the block runs in fp32.
        fp32_modules={"Qwen3_5GatedDeltaNet": "linear-attention recurrence: fp32 state (mamba_ssm_dtype)"},
    ),
    # Measured against the real google/gemma-4-12B release (tests/fixtures/gemma-4-12b), transformers 5.17.
    "Gemma4UnifiedForCausalLM": Declaration(
        ignored={**METADATA,
                 "global_head_dim": "translated at config construction into per_layer_config for full-attention "
                                    "layers; a wrong value changes their q/k/o shapes, which G1 checks",
                 "num_global_key_value_heads": "translated at config construction into per_layer_config; checked "
                                               "by G1 through the full-attention k_proj shape",
                 "vocab_size_per_layer_input": "per-layer input embeddings are not implemented by this class; "
                                               "hidden_size_per_layer_input is fixed at 0",
                 "per_layer_config": "derived from the two keys above and written back by save_pretrained; applied "
                                     "at config construction (a setter); G1 checks the resulting shapes"},
        # The config carries the wider Gemma 4 family's keys; this class implements neither MoE nor per-layer inputs.
        fixed={"enable_moe_block": False, "num_experts": None, "top_k_experts": None, "moe_intermediate_size": None,
               "hidden_size_per_layer_input": 0},
        rename={"model.language_model.": "model."},
        drop={"model.embed_vision.": _VISION, "model.vision_embedder.": _VISION, "model.embed_audio.": _AUDIO},
    ),
    # Measured against the release configuration of Qwen/Qwen4-35B-A3B (fixtures/qwen4-35b-a3b), transformers 5.17.
    # The release names its type qwen4_moe (written by a transformers 5.8 pre-release); transformers 5.17 implements
    # the architecture as qwen4_exp, so the fixture and an imported checkpoint carry 5.17's names for the type and
    # the class, and every other key as released.
    "Qwen4ExpForCausalLM": Declaration(
        ignored={**METADATA,
                 "mtp_num_hidden_layers": "the multi-token-prediction head is not trained (its tensors are dropped)",
                 "mtp_use_dedicated_embeddings": "the multi-token-prediction head is not trained",
                 "mtp": "the multi-token-prediction head's own settings: it is not trained",
                 "split_ngram_parts": "how the release splits the n-gram embedding table into files; this class "
                                      "holds the table as one tensor"},
        # As for Qwen3.5: transformers 5 reads partial rotary from rope_parameters, and the top-level copy is dead.
        # `type` is the older name of rope_type: transformers copies it into rope_type, which the class reads.
        mirrors={"partial_rotary_factor": "rope_parameters.partial_rotary_factor",
                 "rope_parameters.type": "rope_parameters.rope_type"},
        fixed={"mamba_ssm_dtype": "float32",  # the linear-attention recurrence runs in fp32, as Qwen3.5's
               "full_attention_interval": 4,  # only generates layer_types when absent; layer_types wins silently
               "rope_parameters.mrope_interleaved": True},  # the interleaved M-RoPE layout is hardcoded
        rename={"model.language_model.": "model."},
        drop={"mtp.": "multi-token-prediction head: not trained, so speculative-decoding acceptance must be "
                      "re-measured after training",
              "model.visual.": "vision tower: text training only"},
        fp32_modules={"Qwen4ExpTextGatedDeltaNet": "linear-attention recurrence: fp32 state (mamba_ssm_dtype)"},
    ),
}


@dataclass(frozen=True)
class Release:
    """A published wrapper (e.g. multimodal) around the text model Kilearn trains. Its own config keys are declared too."""

    trains: str  # the architecture trained and recorded
    text_config: str  # the key holding the text model's config
    ignored: Mapping[str, str] = field(default_factory=dict)  # wrapper key -> why text training may ignore it
    mirrors: Mapping[str, str] = field(default_factory=dict)  # wrapper key -> text_config key it must agree with


RELEASES: dict[str, Release] = {
    "Qwen3_5ForConditionalGeneration": Release(
        trains="Qwen3_5ForCausalLM", text_config="text_config",
        ignored={**METADATA, "vision_config": _VISION, "image_token_id": _VISION, "video_token_id": _VISION,
                 "vision_start_token_id": _VISION, "vision_end_token_id": _VISION},
        mirrors={"tie_word_embeddings": "tie_word_embeddings"}),
    "Qwen4ExpForConditionalGeneration": Release(
        trains="Qwen4ExpForCausalLM", text_config="text_config",
        ignored={**METADATA, "vision_config": _VISION, "image_token_id": _VISION, "video_token_id": _VISION,
                 "vision_start_token_id": _VISION, "vision_end_token_id": _VISION,
                 "language_model_only": "whether the release holds the text model alone: text training reads "
                                        "only the text model either way"},
        mirrors={"tie_word_embeddings": "tie_word_embeddings"}),
    "Gemma4UnifiedForConditionalGeneration": Release(
        trains="Gemma4UnifiedForCausalLM", text_config="text_config",
        ignored={**METADATA, "initializer_range": "initialisation only; weights come from the checkpoint",
                 "vision_config": _VISION, "image_token_id": _VISION, "video_token_id": _VISION,
                 "boi_token_id": _VISION, "eoi_token_id": _VISION, "audio_config": _AUDIO,
                 "audio_token_id": _AUDIO, "boa_token_id": _AUDIO, "eoa_token_index": _AUDIO},
        mirrors={"tie_word_embeddings": "tie_word_embeddings"}),
}


class NotOnboarded(RuntimeError):
    pass


# What callers declare beyond kilearn's own tables, and who declared it. Callers never write to DECLARATIONS or RELEASES
# themselves: register() adds an architecture or a release wrapper kilearn does not declare, and extend() adds config
# keys to one it does. Either refuses a name or key that is already declared, so kilearn's own review always wins: when
# kilearn later declares something itself, the caller's entry is refused and comes out. The two tables share one name
# space (config.json's architectures[0], which resolve() looks up in RELEASES first), so a name is refused if either
# table holds it. What the gate records and require() compares is the effective declaration, and the release wrapper
# a caller registered or extended (`_release_entry`), so a registered entry or an extension is part of a support
# record's identity like any other (changing it means re-running the gate).
REGISTERED: dict[str, dict] = {"declarations": {}, "releases": {}, "extensions": {}}


def _by(by: str) -> str:
    if not isinstance(by, str) or not by.strip():
        raise ValueError("name who declares this, and after which review, in `by` "
                         "(e.g. 'example.declarations/2026-12-05')")
    return by


def register(name: str, entry: Declaration | Release, *, by: str) -> None:
    """Declare an architecture (a `Declaration`) or a release wrapper (a `Release`) that kilearn does not declare.

    `by` names the declaring party and its review; `registered()` reports it. Registering the same entry again under
    the same `by` does nothing. Any other entry under a name already declared, by kilearn or by anyone, as an
    architecture or as a release wrapper, is refused: a checkpoint names one or the other in the same place. A
    release's `trains` must already be declared, so register the architecture first."""
    _by(by)
    if isinstance(entry, Declaration):
        table, kind = DECLARATIONS, "declarations"
    elif isinstance(entry, Release):
        table, kind = RELEASES, "releases"
        if entry.trains not in DECLARATIONS:
            raise ValueError(f"release {name} trains {entry.trains}, which nobody declares: register it first")
    else:
        raise TypeError(f"register() takes a Declaration or a Release, got {type(entry).__name__}")
    if name in DECLARATIONS or name in RELEASES:
        if name in table and REGISTERED[kind].get(name) == by and table[name] == entry:
            return
        who = REGISTERED["declarations"].get(name) or REGISTERED["releases"].get(name) or "kilearn"
        raise ValueError(f"{name} is already declared by {who}: a name is declared once, as an architecture or as a "
                         "release wrapper, and kilearn's own declaration wins over a caller's")
    table[name] = entry
    REGISTERED[kind][name] = by


def extend(name: str, *, by: str, ignored: Mapping[str, str] | None = None,
           fixed: Mapping[str, Any] | None = None) -> None:
    """Add config keys to a declared architecture or release wrapper: `ignored` keys, each with why nothing needs to
    read it, and, for an architecture, `fixed` keys with the value its class hardcodes.

    Additions only. A key the entry already accounts for (ignored, mirrored or fixed) is refused, whoever declared
    it, so an extension can never loosen or override a review; when kilearn declares the key itself, the extension is
    refused and comes out. Repeating the same extension under the same `by` does nothing."""
    _by(by)
    if name in DECLARATIONS:
        table = DECLARATIONS
    elif name in RELEASES:
        table = RELEASES
        if fixed:
            raise ValueError(f"{name} is a release wrapper: it has no fixed keys, only ignored ones")
    else:
        raise ValueError(f"{name} is not declared: register() it before extending it")
    current = table[name]
    done = REGISTERED["extensions"].get(name, {})
    adds = {"ignored": dict(ignored or {}), "fixed": dict(fixed or {})}
    accounted = {**current.ignored, **current.mirrors, **getattr(current, "fixed", {})}
    for part, keys in adds.items():
        for key, value in keys.items():
            if part == "ignored" and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{name}: an ignored key needs the reason nothing needs to read it ({key!r})")
            if key in accounted and not (done.get(part, {}).get(key) == by
                                         and getattr(current, part).get(key) == value):
                who = next((d[key] for d in done.values() if key in d), "kilearn")
                raise ValueError(f"{name} already accounts for {key!r} (declared by {who}): an extension only adds "
                                 "keys; remove it if kilearn now declares the key itself")
    if isinstance(current, Declaration):
        table[name] = dataclasses.replace(current, ignored={**current.ignored, **adds["ignored"]},
                                          fixed={**current.fixed, **adds["fixed"]})
    else:
        table[name] = dataclasses.replace(current, ignored={**current.ignored, **adds["ignored"]})
    for part, keys in adds.items():
        for key in keys:
            REGISTERED["extensions"].setdefault(name, {}).setdefault(part, {})[key] = by


def registered() -> dict:
    """What callers declared through register() and extend(), with who declared each: for a run's or a release's
    manifest. kilearn's own declarations are not listed; the effective declaration is in every support record."""
    return json.loads(json.dumps(REGISTERED))


def _release_entry(name: str) -> dict | None:
    """What a support record's evidence holds of the release wrapper `name` it was gated through: the wrapper's name
    and its entry as in force, when a caller registered or extended it, since that entry decided which wrapper keys
    G0 let pass. None for a plain checkpoint and for kilearn's own wrapper as kilearn declares it, so kilearn's own records
    hold what they always held."""
    if name not in RELEASES or (name not in REGISTERED["releases"] and name not in REGISTERED["extensions"]):
        return None
    return {"name": name, **json.loads(json.dumps(asdict(RELEASES[name])))}


def _release_holds(evidence: Mapping) -> bool:
    """Whether the release wrapper an evidence entry was gated through, if a caller had declared it, is still
    declared as it was then: an extension or a registered wrapper gone, or changed, means the gate must re-run."""
    if "release" not in evidence:
        return True
    held = evidence["release"]
    return isinstance(held, dict) and isinstance(held.get("name"), str) and _release_entry(held["name"]) == held


# Under a narrow contract (params.CONTRACTS, `narrow`), the children of an fp32 island that run at the compute dtype.
# Kept apart from Declaration on purpose: a record's declaration is compared field by field, and a new field there
# would invalidate every existing record. A narrow contract's record carries this entry instead (gate, require).
LOWERED_IN_ISLANDS: dict[str, dict[str, dict[str, str]]] = {
    "Qwen3_5ForCausalLM": {"Qwen3_5GatedDeltaNet": {
        "in_proj_qkv": "the q/k/v projection: a plain matmul ahead of the recurrence; bf16 in the release's own "
                       "bf16 inference, and 9.4% of the 27B's weights, held and multiplied in fp32 under `bf16`",
        "in_proj_z": "the output-gate projection: a plain matmul, as above (5.6% of the 27B)",
        "out_proj": "the output projection after the gated norm: a plain matmul, as above (5.6% of the 27B)",
    }},
    "Qwen4ExpForCausalLM": {"Qwen4ExpTextGatedDeltaNet": {
        "in_proj_qkv": "the q/k/v projection: a plain matmul ahead of the recurrence, as Qwen3.5's",
        "in_proj_z": "the output-gate projection: a plain matmul, as above",
        "out_proj": "the output projection after the gated norm: a plain matmul, as above",
    }},
}


# Parameters that receive no gradient by design: per architecture, a module path inside a decoder layer and why. G8's
# "every parameter receives a gradient" leaves them out and names them; a record of an architecture with an entry
# carries it (gate, require). Kept apart from Declaration for the same reason as LOWERED_IN_ISLANDS.
NO_GRADIENT: dict[str, dict[str, str]] = {
    "Qwen4ExpForCausalLM": {
        "self_attn.indexer": "the sparse-attention selector: it scores the earlier tokens and keeps the top "
                             "indexer_budget of them by a top-k, which passes no gradient to its own weights; the "
                             "attention trains on the tokens it keeps",
    },
}


def no_gradient(model: nn.Module) -> tuple[str, ...]:
    """The parameters of `model` that NO_GRADIENT declares receive no gradient by design."""
    paths = NO_GRADIENT.get(km.architecture(model), {})
    return tuple(n for n, _ in model.named_parameters() if any(f".{path}." in f".{n}" for path in paths))


def _no_gradient_entry(architecture: str) -> dict | None:
    return json.loads(json.dumps(NO_GRADIENT[architecture])) if architecture in NO_GRADIENT else None


# Lookup tables kept in host memory when a model is placed on an accelerator (model.place): per architecture, a module
# path inside a decoder layer and why. Only a table qualifies: an nn.Embedding whose caller looks rows up on the
# table's own device and moves them to the hidden states', so the rest of the model runs on the accelerator and a
# step reads a few rows of the table, never the whole of it. Placement only: what is computed is unchanged. A record
# of an architecture with an entry carries it (gate), and require refuses a change, as for NO_GRADIENT.
HOST_RESIDENT: dict[str, dict[str, str]] = {
    "Qwen4ExpForCausalLM": {
        "ple.ple_embedding.ngram_embedding": "the hashed n-gram table: 20.5B weights (41 GB in bf16), frozen, read a "
                                             "few rows a token; Qwen4ExpTextNGramEmbedding looks the rows up on the "
                                             "table's device and moves them to the input's",
    },
}


def _host_resident_entry(architecture: str) -> dict | None:
    return json.loads(json.dumps(HOST_RESIDENT[architecture])) if architecture in HOST_RESIDENT else None


def host_resident(model: nn.Module) -> tuple[str, ...]:
    """The modules of `model` that HOST_RESIDENT keeps in host memory, by full name. Each must be an nn.Embedding."""
    paths = HOST_RESIDENT.get(km.architecture(model), {})
    found = tuple(n for n, _ in model.named_modules() if any(n == p or n.endswith("." + p) for p in paths))
    for name in found:
        if not isinstance(model.get_submodule(name), nn.Embedding):
            raise NotOnboarded(f"{name} is declared host-resident and is a {type(model.get_submodule(name)).__name__}, "
                               "not a lookup table: only an nn.Embedding computes on its own device")
    return found


def lowered(model: nn.Module, precision: str = "fp32") -> dict[str, tuple[str, ...]]:
    """Per fp32 island class, the child modules a narrow contract runs at its compute dtype; empty otherwise. An
    architecture with islands and no entry here is refused under a narrow contract rather than run as `bf16`."""
    if not kp.contract(precision).narrow:
        return {}
    architecture = km.architecture(model)
    islands = set(fp32_modules(model, precision))
    entry = LOWERED_IN_ISLANDS.get(architecture)
    if entry is None:
        if islands:
            raise NotOnboarded(f"{architecture} declares no lowered island children for {precision!r}")
        return {}
    return {cls: tuple(children) for cls, children in entry.items() if cls in islands}


def _lowered_entry(architecture: str) -> dict:
    return json.loads(json.dumps(LOWERED_IN_ISLANDS.get(architecture, {})))


# Under a `w2` contract (params.CONTRACTS, `w2`), the linears whose weights are held on the two-bit grid: every
# nn.Linear whose module name ends with one of these, each with the reason it is eligible. Kept apart from
# Declaration for the same reason as LOWERED_IN_ISLANDS; a w2 contract's record carries this entry (gate, require),
# and admits exactly the linears it selects. What it leaves out stays in fp32 and is protected: the small
# recurrent-control projections of the linear-attention block (in_proj_a, in_proj_b), its convolution, every norm,
# and the two vocabulary tables — which a `-v4-` contract holds on a grid of their own (TABLES below).
_PLAIN = "a large plain matmul with no bias"
W2_LINEARS: dict[str, dict[str, str]] = {
    "Qwen3_5ForCausalLM": {
        "self_attn.q_proj": f"{_PLAIN}; its input is the normed hidden state, shared with k_proj and v_proj",
        "self_attn.k_proj": _PLAIN, "self_attn.v_proj": _PLAIN,
        "self_attn.o_proj": f"{_PLAIN}; its input is the gated attention output, which nothing else consumes",
        "linear_attn.in_proj_qkv": f"{_PLAIN} ahead of the recurrence, as in LOWERED_IN_ISLANDS",
        "linear_attn.in_proj_z": f"{_PLAIN}: the output-gate projection",
        "linear_attn.out_proj": f"{_PLAIN} after the gated norm",
        "mlp.gate_proj": _PLAIN, "mlp.up_proj": _PLAIN,
        "mlp.down_proj": f"{_PLAIN}; its input is the gated product inside the MLP, which nothing else consumes",
    },
}


# The parameters a frozen-code grid (`kilearn.w2.vq`) may hold, by architecture: every parameter whose name ends
# with one of these, each with the reason it is eligible. A site map (`vq.SiteMap`) that selects anything else is
# refused by `frozen_code_sites`, the router above all: which experts a token reaches is decided by its BF16 logits,
# and a grid under it changes the routing, not only the arithmetic. A stacked parameter [E, out, in] holds its
# experts' weights; the grid has one table per expert.
_STACKED = "the experts' weights, stacked [E, out, in]; one codebook and one set of row scales per expert"
FROZEN_CODES: dict[str, dict[str, str]] = {
    "Qwen4ExpForCausalLM": {
        "mlp.experts.gate_up_proj": _STACKED,
        "mlp.experts.down_proj": f"{_STACKED}; its input is the experts' gated product, which nothing else reads",
        "self_attn.q_proj.weight": _PLAIN, "self_attn.k_proj.weight": _PLAIN, "self_attn.v_proj.weight": _PLAIN,
        "self_attn.o_proj.weight": _PLAIN,
        "self_attn.indexer.index_qk_proj.weight": f"{_PLAIN}: the selector's query-key projection",
        "linear_attn.in_proj_qkv.weight": _PLAIN, "linear_attn.in_proj_z.weight": _PLAIN,
        "linear_attn.out_proj.weight": _PLAIN,
        "linear_attn.in_proj_a.weight": "the recurrence's small decay-control projection (fp32 under a two-bit contract)",
        "linear_attn.in_proj_b.weight": "the recurrence's small write-strength projection (fp32 under a two-bit contract)",
        "mlp.shared_expert.gate_proj.weight": _PLAIN, "mlp.shared_expert.up_proj.weight": _PLAIN,
        "mlp.shared_expert.down_proj.weight": _PLAIN,
        "ple.key_proj.weight": f"{_PLAIN}: the per-layer embedding's key", "ple.value_proj.weight": _PLAIN,
        "input_mix_weight_down.weight": "a hyper-connection mixer's low-rank down projection",
        "input_mix_weight_up.weight": "a hyper-connection mixer's low-rank up projection",
        "block_inject_weight.weight": "a hyper-connection block's inject projection [4, hidden]: one row a stream",
    },
}


def frozen_code_sites(model: nn.Module, sites) -> dict:
    """`sites.select(model)` (a `vq.SiteMap`), refused where it selects a parameter this architecture does not
    declare eligible in FROZEN_CODES, or where the architecture declares none."""
    entry = FROZEN_CODES.get(km.architecture(model))
    if not entry:
        raise NotOnboarded(f"{km.architecture(model)} declares no parameters a frozen-code grid may hold")
    chosen = sites.select(model)
    outside = sorted(n for n in chosen if not any(n == e or n.endswith("." + e) for e in entry))
    if outside:
        raise NotOnboarded(f"{km.architecture(model)} does not declare {outside} eligible for a frozen-code grid")
    return chosen


# Under a contract with `tables` (the `…-v4-…` names): the input embedding and the output head, by module name.
# A record of such a contract carries this entry, as a w2 record carries W2_LINEARS.
TABLES: dict[str, dict[str, str]] = {
    "Qwen3_5ForCausalLM": {"embedding": "model.embed_tokens", "head": "lm_head"},
}


def tables(model: nn.Module, precision: str) -> tuple[str, str] | None:
    """(embedding, head): the two vocabulary tables a contract holds on a grid in this model, or None under a
    contract that leaves them plain. An architecture with no entry is refused under such a contract."""
    if kp.contract(precision).tables is None:
        return None
    entry = TABLES.get(km.architecture(model))
    if not entry:
        raise NotOnboarded(f"{km.architecture(model)} declares no vocabulary tables for {precision!r}")
    return entry["embedding"], entry["head"]


def install(model: nn.Module, precision: str, *, seed: int = 0, offsets: str = "zero") -> tuple[str, ...]:
    """Everything `precision` holds on a grid, installed with fitted scales: the declared two-bit linears and,
    under a contract with tables, the two vocabulary tables. Returns the names of all the scale parameters.
    `offsets` is where a grid with group offsets starts them: at "zero", or "fit" to the weight (`w2.install`)."""
    contract = kp.contract(precision)
    names = (w2.install(model, w2_linears(model, precision), contract.w2, seed=seed, offsets=offsets)
             if contract.w2 else ())
    if contract.tables is not None:
        names += w2.install_tables(model, *tables(model, precision), contract.tables)
    return names


def w2_linears(model: nn.Module, precision: str) -> tuple[str, ...]:
    """The linears a `w2` contract holds on the two-bit grid in this model, by full module name; empty under any
    other contract. An architecture with no entry is refused under a `w2` contract rather than trained without
    two-bit weights, and so is a declared kind of projection this model does not have."""
    if kp.contract(precision).w2 is None:
        return ()
    entry = W2_LINEARS.get(km.architecture(model))
    if not entry:
        raise NotOnboarded(f"{km.architecture(model)} declares no two-bit linears for {precision!r}")
    linears = [n for n, m in model.named_modules() if isinstance(m, (nn.Linear, w2.W2Linear))]
    selected = {pattern: [n for n in linears if n.endswith("." + pattern)] for pattern in entry}
    unmatched = sorted(pattern for pattern, names in selected.items() if not names)
    if unmatched:
        raise NotOnboarded(f"{km.architecture(model)} declares two-bit linears {unmatched} that this model does not "
                           "have — refusing to ignore them")
    return tuple(sorted(n for names in selected.values() for n in names))


def contract_entry(precision: str) -> dict | None:
    """A registered contract's definition, as its support records hold it; None for kilearn's own contracts, whose
    meaning is kilearn's code. A record written under a registered contract is admitted only under the same definition.
    A name kilearn does not define loads what installed packages contribute first (kilearn.contributions), so a
    contributed contract is never mistaken for one of kilearn's."""
    if precision not in kp.CONTRACTS:
        from kilearn import contributions

        contributions.load()
    if precision not in kp.REGISTERED_CONTRACTS:
        return None
    c = kp.contract(precision)
    return json.loads(json.dumps({"master": str(c.master), "compute": None if c.compute is None else str(c.compute),
                                  "narrow": c.narrow, "w2": None if c.w2 is None else asdict(c.w2),
                                  "tables": None if c.tables is None else asdict(c.tables)}))


def _w2_entry(architecture: str) -> dict:
    return json.loads(json.dumps(W2_LINEARS.get(architecture, {})))


def _tables_entry(architecture: str, precision: str) -> dict | None:
    return json.loads(json.dumps(TABLES.get(architecture, {}))) if kp.contract(precision).tables else None


def fp32_modules(model: nn.Module, precision: str = "fp32") -> tuple[str, ...]:
    """The module classes this architecture's reference computes in fp32, whatever the contract's compute dtype.

    fp32 is the reference contract: nothing is lowered, so an undeclared architecture has nothing to protect. Under
    any other contract its islands are unknown, and an empty answer would be a guess — it is refused.
    """
    decl = DECLARATIONS.get(km.architecture(model))
    if decl is None and precision != "fp32":
        raise NotOnboarded(f"{km.architecture(model)} is not onboarded: its fp32 islands under {precision!r} are "
                           "undeclared, so the contract cannot be honoured")
    return tuple(decl.fp32_modules) if decl else ()


def pins() -> dict[str, str]:
    return {p: version(p) for p in PINNED}


def _release(version_string: str) -> str:
    """The public part of a PEP 440 version. A local tag (torch 2.14.0+default, 2.14.0+cpu) says how a wheel was
    built, not which release it is: the record keeps the exact build it was measured on, and admission compares the
    release — otherwise a record written on one machine admits nothing on any other."""
    return version_string.split("+", 1)[0]


def same_release(a: Mapping[str, str], b: Mapping[str, str]) -> bool:
    return {p: _release(v) for p, v in a.items()} == {p: _release(v) for p, v in b.items()}


def _cpu_name() -> str | None:
    """The processor as the operating system names it."""
    try:
        if platform.system() == "Darwin":
            out = subprocess.run(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                 text=True, check=False, timeout=10).stdout.strip()
            return out or None
        if platform.system() == "Linux":
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return platform.processor() or None


def measured_on() -> dict:
    """Where a measurement was taken, as far as floating point cares: system, architecture, processor and thread
    count. The same gate on another processor — or on the same one with another thread count — sums in another
    order, so its numbers agree with the record to the gate's resolution, not to the digit (`reproduces`)."""
    return {"system": platform.system(), "machine": platform.machine(), "cpu": _cpu_name(),
            "threads": torch.get_num_threads()}


def _differences(a, b, path: str = "") -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        return [d for k in sorted(set(a) | set(b))
                for d in _differences(a.get(k, "<missing>"), b.get(k, "<missing>"), f"{path}.{k}" if path else k)]
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in _differences(x, y, f"{path}[{i}]")]
    return [] if a == b and type(a) is type(b) else [f"{path}: {a!r} != {b!r}"]


def reproduces(fresh: Mapping, committed: Mapping) -> list[str]:
    """What keeps a re-run of the gate from reproducing a committed evidence entry; empty when it reproduces.

    Pins compare as releases. On the machine that measured the entry — the same system, processor and thread count,
    the same builds of the pins — everything agrees to the digit. Anywhere else floating point sums in another
    order, so each number a gate measured is held to that gate's resolution (RESOLUTION) and everything else — the
    verdicts, what G0 saw read, what G1 loaded, the probe, the reference — to the digit. First seen on x86-64 Linux
    against records written on Apple silicon: G7's leak moved by 5e-7, a G8 final loss by 3.4%, nothing else."""
    f, c = json.loads(json.dumps(fresh)), json.loads(json.dumps(committed))
    same_machine = (f.get("measured_on") is not None and f.get("measured_on") == c.get("measured_on")
                    and f.get("pins") == c.get("pins"))
    for e in (f, c):
        e.pop("measured_on", None)
        e["pins"] = {p: _release(v) for p, v in e.get("pins", {}).items()}
    if same_machine:
        return _differences(f, c)
    problems = []
    for (gate_name, key), (kind, limit) in RESOLUTION.items():
        a, b = (e.get("gates", {}).get(gate_name, {}).get(key) for e in (f, c))
        if type(a) in (int, float) and type(b) in (int, float):
            within = abs(a - b) <= (limit if kind == "absolute" else limit * abs(b))
            if not within:
                problems.append(f"gates.{gate_name}.{key}: {a!r} is not within the gate's resolution ({kind} {limit}) "
                                f"of the committed {b!r}, measured on another machine")
            f["gates"][gate_name][key] = b
    return problems + _differences(f, c)


# --- G0: config coverage ---------------------------------------------------------------------------------------


class _ReadDict(dict):
    """A dict-valued config entry (e.g. rope_parameters) that records which of its keys are read. Iteration is
    deliberately not counted: something iterates rope_parameters during the forward, and counting it would mark every
    nested key read — the unread-YaRN-factor negative control caught exactly that."""

    def __init__(self, data: dict, reads: set, prefix: str):
        super().__init__(data)
        self._reads, self._prefix = reads, prefix

    def __getitem__(self, k):
        self._reads.add(f"{self._prefix}.{k}")
        return super().__getitem__(k)

    def get(self, k, default=None):
        self._reads.add(f"{self._prefix}.{k}")
        return super().get(k, default)


def _consumed(config: PretrainedConfig) -> set[str]:
    """Every config key read while the model is built and run forward and backward."""
    reads: set[str] = set()
    for k, v in list(vars(config).items()):
        if isinstance(v, dict) and not k.startswith("_"):
            setattr(config, k, _ReadDict(v, reads, k))
    original = PretrainedConfig.__getattribute__

    def tracking(self, name):
        reads.add(name)
        return original(self, name)

    PretrainedConfig.__getattribute__ = tracking
    try:
        torch.manual_seed(0)
        model = km._guard_linear_attention(AutoModelForCausalLM.from_config(config, dtype=torch.float32))
        ids = torch.zeros(1, 8, dtype=torch.long)
        model(input_ids=ids).logits.sum().backward()
    finally:
        PretrainedConfig.__getattribute__ = original
    return reads


def _lookup(config: PretrainedConfig, path: str) -> Any:
    head, *rest = path.split(".")
    value = getattr(config, head)
    for k in rest:
        value = value[k]
    return value


def _raw(raw: Mapping, path: str, default: Any = None) -> Any:
    head, _, rest = path.partition(".")
    value = raw.get(head, default) if not rest else raw.get(head, {}).get(rest, default)
    return value


def _configuration_conflicts(raw: Mapping, config: PretrainedConfig, decl: Declaration) -> list[str]:
    conflicts = []
    for key, path in decl.mirrors.items():
        if key not in raw:
            continue
        try:
            actual = _lookup(config, path)
        except (AttributeError, KeyError, TypeError):
            conflicts.append(f"{key} has no corresponding runtime value at {path}")
        else:
            if raw[key] != actual:
                conflicts.append(f"{key}={raw[key]!r} but the model reads {path}={actual!r}")
    conflicts += [f"{k}={_raw(raw, k)!r} but the class hardcodes {v!r}"
                  for k, v in decl.fixed.items() if _raw(raw, k, v) != v]
    return conflicts


def _contributed() -> None:
    """Load what installed packages contribute (kilearn.contributions) before a checkpoint's declaration or release wrapper
    is read. A package's import may register or extend both (onboard.register, onboard.extend), so a gate that read them
    first would run G0 under an extension whose wrapper entry its evidence does not keep, and `_release_holds` could
    not refuse that record once the extension is gone."""
    from kilearn import contributions

    contributions.load()


def resolve(checkpoint: Path) -> tuple[str, dict, PretrainedConfig, list[str], list[str]]:
    """The architecture Kilearn trains from this checkpoint, its raw config and config object — the text model's, for a
    release — and the release wrapper's undeclared keys and mirror conflicts (empty for a plain checkpoint). What
    installed packages contribute is loaded first (`_contributed`)."""
    _contributed()
    raw = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    config = AutoConfig.from_pretrained(checkpoint)
    release = RELEASES.get(raw["architectures"][0])
    if release is None:
        return raw["architectures"][0], raw, config, [], []
    text = raw[release.text_config]
    undeclared = [f"release.{k}" for k in sorted(raw) if k != release.text_config
                  and k not in release.ignored and k not in release.mirrors]
    conflicts = [f"release.{k}={raw[k]!r} but {release.text_config}.{t}={text.get(t)!r}"
                 for k, t in release.mirrors.items() if k in raw and raw[k] != text.get(t)]
    return release.trains, text, getattr(config, release.text_config), undeclared, conflicts


def g0(checkpoint: Path, decl: Declaration) -> dict:
    """Every config.json key — and every key of a dict-valued entry — is read by the model, or declared."""
    _, raw, config, wrapper_undeclared, wrapper_conflicts = resolve(checkpoint)
    setattr(config, CANARY, 1)  # a key nothing reads: if it counts as consumed, tracking is vacuous
    reads = _consumed(config)
    keys = set(raw) | {f"{k}.{kk}" for k, v in raw.items() if isinstance(v, dict) for kk in v}
    unread = sorted(k for k in keys - reads if k.split(".")[0] in reads or "." not in k)
    declared = lambda k: any(key in decl.ignored or key in decl.mirrors or key in decl.fixed
                             for key in (k, k.split(".")[0]))  # declaring a dict entry covers its keys
    undeclared = wrapper_undeclared + [k for k in unread if not declared(k)]
    conflicts = wrapper_conflicts + _configuration_conflicts(raw, config, decl)
    vacuous = CANARY in reads
    return {"passed": not (undeclared or conflicts or vacuous), "unread": unread, "undeclared": undeclared,
            "mirror_conflicts": conflicts, "tracking_vacuous": vacuous,
            "read": sorted(k for k in keys if k in reads)}  # what require() admits a configuration against


# --- G1: name identity -----------------------------------------------------------------------------------------


def read_hf(checkpoint: Path) -> dict[str, torch.Tensor]:
    """Read HF's canonical single file, or the exact shards and keys declared by its canonical index."""
    checkpoint = Path(checkpoint)
    single, index_path = checkpoint / "model.safetensors", checkpoint / "model.safetensors.index.json"
    if single.is_file():  # HF gives the canonical unsharded file precedence when both forms are present.
        return load_file(str(single))
    if not index_path.is_file():
        raise FileNotFoundError(f"no canonical model.safetensors or model.safetensors.index.json in {checkpoint}")

    def unique_object(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError(f"duplicate index key {key!r}")
            obj[key] = value
        return obj

    index = json.loads(index_path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)
    weight_map = index.get("weight_map") if isinstance(index, dict) else None
    if not isinstance(weight_map, dict) or not weight_map or any(
            not isinstance(k, str) or not k or not isinstance(v, str) or not v for k, v in weight_map.items()):
        raise ValueError("checkpoint index must contain a nonempty string-to-string weight_map")
    tensors, seen_paths = {}, set()
    for shard in sorted(set(weight_map.values())):
        relative = Path(shard)
        if relative.is_absolute() or ".." in relative.parts or relative.suffix != ".safetensors":
            raise ValueError(f"unsafe checkpoint shard path {shard!r}")
        path = checkpoint / relative
        if path.resolve() in seen_paths:
            raise ValueError(f"duplicate checkpoint shard {shard!r}")
        seen_paths.add(path.resolve())
        values = load_file(str(path))
        expected = {name for name, filename in weight_map.items() if filename == shard}
        if values.keys() != expected:
            raise ValueError(f"index/shard keys differ for {shard}: missing={sorted(expected - values.keys())}, "
                             f"unexpected={sorted(values.keys() - expected)}")
        tensors.update(values)
    return tensors


def transform(tensors: Mapping[str, torch.Tensor], decl: Declaration,
              model_type: str | None = None) -> tuple[dict[str, torch.Tensor], list[str]]:
    """Apply the declared renames, then the declared drops, then, given the text model's `model_type`, the merges
    transformers' loader makes for it (`_merged`). Returns the tensors and the dropped names."""
    out, dropped = {}, []
    for name, t in tensors.items():
        for old, new in decl.rename.items():
            if name.startswith(old):
                name = new + name.removeprefix(old)
                break
        if any(name.startswith(p) for p in decl.drop):
            dropped.append(name)
        else:
            out[name] = t
    return (_merged(out, model_type) if model_type else out), sorted(dropped)


def _merges(model_type: str) -> list[tuple[tuple[str, ...], str, tuple[tuple[str, int], ...]]]:
    """transformers' merges for checkpoints of `model_type`: (source patterns, target, operations). transformers holds
    some tensors in another form than it saves them: a model with experts stacks each layer's experts into one tensor
    and saves one tensor per expert. Its loader converts by rules registered per model type
    (conversion_mapping.get_checkpoint_conversion_mapping); kilearn's strict loads read a checkpoint as saved and merge
    it by the same rules, so it loads into the tensors transformers would give it. Its renaming rules are not taken
    here: a release's names are the declaration's (`rename`), stated and checked there."""
    from transformers.conversion_mapping import WeightConverter, get_checkpoint_conversion_mapping

    rules = []
    for rule in get_checkpoint_conversion_mapping(model_type) or []:
        if not isinstance(rule, WeightConverter):
            continue
        operations = tuple((type(op).__name__, op.dim) for op in rule.operations)
        if any(name not in ("MergeModulelist", "Concatenate") for name, _ in operations) or len(rule.target_patterns) != 1:
            raise NotOnboarded(f"{model_type}: transformers merges checkpoint tensors with {operations} into "
                               f"{rule.target_patterns}, which kilearn does not apply")
        rules.append((tuple(rule.source_patterns), rule.target_patterns[0], operations))
    return rules


def _merged(tensors: Mapping[str, torch.Tensor], model_type: str) -> dict[str, torch.Tensor]:
    """`tensors` with transformers' merges for `model_type` applied (`_merges`): each source pattern's `*` is an index;
    the tensors one prefix and pattern share are taken in index order, which must run 0, 1, ... with none missing.
    MergeModulelist stacks each pattern's list; Concatenate joins, in the order of the patterns, what is there by then
    (a list's tensors in index order), as transformers' operations of those names do."""
    out = dict(tensors)
    for sources, target, operations in _merges(model_type):
        found: dict[str, dict[str, dict[int, str]]] = {}  # prefix -> source pattern -> index -> name
        for pattern in sources:
            regex = re.compile(r"^((?:.*\.)?)" + re.escape(pattern).replace(r"\*", r"(\d+)") + "$")
            for name in out:
                m = regex.match(name)
                if m:
                    found.setdefault(m.group(1), {}).setdefault(pattern, {})[int(m.group(2))] = name
        for prefix, by_pattern in sorted(found.items()):
            missing = [p for p in sources if p not in by_pattern]
            if missing:
                raise ValueError(f"{prefix}{target}: no tensors for {missing}")
            lists = {}
            for pattern in sources:
                indices = sorted(by_pattern[pattern])
                if indices != list(range(len(indices))):
                    raise ValueError(f"{prefix}{pattern}: indices {indices} do not run 0, 1, ... with none missing")
                lists[pattern] = [out.pop(by_pattern[pattern][i]) for i in indices]
            values: dict[str, torch.Tensor | list[torch.Tensor]] = dict(lists)
            for name, dim in operations:
                if name == "MergeModulelist":
                    values = {p: torch.stack(v, dim=dim) for p, v in values.items()}
                else:  # Concatenate
                    parts = [t for p in sources for t in (values[p] if isinstance(values[p], list) else [values[p]])]
                    values = {sources[0]: torch.cat(parts, dim=dim)}
            (result,) = values.values()
            out[prefix + target] = result
    return out


def g1(checkpoint: Path, decl: Declaration, model: nn.Module) -> dict:
    """Checkpoint names after declared transforms == the module's parameters, with equal shapes. No skip, no drop."""
    tensors, dropped = transform(read_hf(checkpoint), decl, model.config.model_type)
    names_and_shapes = lambda d: {n: {"shape": list(t.shape), "dtype": "-"} for n, t in d.items()}
    mismatches = mf.diff_tensors(names_and_shapes(km.stored_state(model)), names_and_shapes(tensors), content=False)
    if not mismatches:
        km.load_state_strict(model, {n: t.to(km.stored_state(model)[n].dtype) for n, t in tensors.items()})
    parameters = {n for n, _ in model.named_parameters()}
    buffers = sorted(n for n in tensors if n not in parameters)  # loaded, but never trained — say so
    return {"passed": not mismatches, "mismatches": [str(m) for m in mismatches], "dropped": len(dropped),
            "loaded": len(tensors), "buffers": buffers}


# --- G8: learning sanity ---------------------------------------------------------------------------------------


def g8(model: nn.Module, reference: float | None = None, steps: int = 100, band: float = G8_BAND,
       precision: str = "fp32") -> dict:
    """Every parameter receives a gradient, and SFT learns a small fixed task — within `band` of the reference loss
    when a previous record gives one. Imported here to keep the loop free of onboarding."""
    from kilearn import loop

    vocab = model.config.vocab_size
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(0, vocab, (8, 17), generator=g)
    batch = ks.Batch(ids[:, :-1], ids[:, 1:], torch.ones(8, 16, dtype=torch.bool))
    model.train()
    for p in model.parameters():
        p.requires_grad_(True)
    model.zero_grad(set_to_none=True)
    loop.step_loss(model, [batch], [ks.CrossEntropy()], precision=precision)
    declared = set(no_gradient(model))
    no_grad = sorted(n for n, p in model.named_parameters()
                     if n not in declared and (p.grad is None or not torch.count_nonzero(p.grad)))
    model.zero_grad(set_to_none=True)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    losses = []
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        losses.append(loop.step_loss(model, [batch], [ks.CrossEntropy()], precision=precision)["loss"]["ce"])
        opt.step()
    first, last = losses[0], losses[-1]
    learned = last < 0.5 * first
    in_band = reference is None or abs(last - reference) <= band * reference
    return {"passed": not no_grad and learned and in_band, "no_gradient": no_grad, "first_loss": round(first, 4),
            "final_loss": round(last, 4), "reference": reference,
            **({"no_gradient_declared": len(declared)} if declared else {})}


# --- G7: segment isolation (packing) --------------------------------------------------------------------------


def g7(model: nn.Module) -> dict:
    """Two sequences packed in one row: the second's logprobs are bit-identical when the first changes (no leak), and
    within 1e-4 of the second run alone (positions restart). Measured through the loop's own packing inputs. On an
    architecture with sliding-attention layers the second segment is longer than the window: a mask that let a
    segment attend across all of itself on those layers would pass any shorter probe."""
    from kilearn import scoring

    layer_types = tuple(getattr(model.config, "layer_types", None) or ())
    window = model.config.sliding_window if "sliding_attention" in layer_types else None
    tail = 12 if window is None else window + 8  # the second segment's length
    g = torch.Generator().manual_seed(0)
    vocab = model.config.vocab_size
    a1, a2, b = (torch.randint(0, vocab, (1, n), generator=g) for n in (10, 10, tail))
    segments = torch.cat([torch.zeros(1, 10, dtype=torch.long), torch.ones(1, tail, dtype=torch.long)], 1)
    packed = lambda a: ks.Batch(torch.cat([a, b], 1), torch.cat([a, b], 1),
                                torch.ones(1, 10 + tail, dtype=torch.bool), {"segment_ids": segments})
    model.eval()
    with torch.no_grad():
        # The gate measures support before a record exists. Public scorers require its result.
        first = scoring._token_logprobs(model, packed(a1))[0, 10:]
        second = scoring._token_logprobs(model, packed(a2))[0, 10:]
        alone = scoring._token_logprobs(model, ks.Batch(b, b, torch.ones_like(b, dtype=torch.bool)))[0]
    leak, drift = float((first - second).abs().max()), float((first - alone).abs().max())
    return {"passed": leak == 0.0 and drift < 1e-4, "leak": leak, "vs_alone": drift,
            "probe": {"first": 10, "second": tail, "sliding_window": window}}


def certifies_packing(record: dict) -> bool:
    """Packed rows are allowed only if every piece of evidence shows segments isolated."""
    evidence = record.get("evidence") if isinstance(record, dict) else None
    return (isinstance(evidence, dict) and bool(evidence)
            and all(isinstance(e, dict) and isinstance(e.get("gates"), dict)
                    and isinstance(e["gates"].get("G7"), dict) and e["gates"]["G7"].get("passed") is True
                    for e in evidence.values()))


# --- G9: the output layer split from its network (the chunked head) --------------------------------------------


# For a step that scores only the positions it trains (loop.step_loss, head_chunk): `backbone` names the module that
# gives the last hidden states (its output's `last_hidden_state`), `head` the output layer that makes them logits, and
# `softcap` the configuration value of a final logit cap the model's own forward applies after it, tanh(x / cap) · cap,
# or None for none. What each architecture's forward does, read from transformers' modeling code on these pins; G9
# measures it on every record.
HEADS: dict[str, dict[str, str | None]] = {
    "Qwen3_5ForCausalLM": {"backbone": "model", "head": "lm_head", "softcap": None},
    "Qwen4ExpForCausalLM": {"backbone": "model", "head": "lm_head", "softcap": None},
    "Gemma4UnifiedForCausalLM": {"backbone": "model", "head": "lm_head", "softcap": "final_logit_softcapping"},
}


def head_split(model: nn.Module) -> tuple[nn.Module, nn.Module, float | None]:
    """(backbone, output layer, final logit cap or None) of this model, as its architecture declares them (HEADS). An
    architecture without a declaration is refused: the chunked head has nothing it may split."""
    architecture = km.architecture(model)
    entry = HEADS.get(architecture)
    if entry is None:
        raise NotOnboarded(f"{architecture} declares no output-layer split (onboard.HEADS): the chunked head cannot "
                           "score it; train with head_chunk=None")
    cap = None if entry["softcap"] is None else getattr(model.config, entry["softcap"], None)
    if cap is not None and (isinstance(cap, bool) or not isinstance(cap, (int, float)) or not math.isfinite(cap)
                            or cap <= 0):
        raise ValueError(f"{architecture}'s {entry['softcap']} must be a finite positive number or None, got {cap!r}")
    return model.get_submodule(entry["backbone"]), model.get_submodule(entry["head"]), cap


def _fp32_twin(precision: str) -> str | None:
    """The contract that computes the same graph as `precision` in fp32 — `fp32` itself, or a two-bit contract's fp32
    sibling — or None when `precision` already computes in fp32."""
    spec = kp.contract(precision)
    if spec.compute is None:
        return None
    if spec.w2 is not None:
        return kp.sibling(precision, "fp32")
    if spec.tables is not None or spec.master != kp.contract("fp32").master:
        raise ValueError(f"contract {precision!r} has no fp32 twin to measure its own rounding against")
    return "fp32"


def g9(model: nn.Module, precision: str = "fp32") -> dict:
    """The chunked head computes what the model's own forward does: one step's loss and every gradient, the output
    layer applied to the loss positions in chunks of five (four and a remainder of two), against the whole vocabulary
    at every position. The probe has positions the step does not weigh, as a prompt has, and logits scaled into the
    range a final cap bends (G9_SCALE).

    Under a contract that computes in fp32 the two agree within G9_LOSS and G9_GRADIENT. Under one that computes in
    bf16 the output layer's weight gradient is summed chunk by chunk, each partial rounded to bf16, and may differ by
    that rounding: each gradient, and the loss, may then move G9_ROUNDING times as far as the contract itself moves it
    — the same step against its fp32 twin's on the same weights — or the fp32 bounds where those are larger. `margin`
    is the worst gradient's share of what it is allowed. Imported here to keep the loop free of onboarding."""
    from kilearn import loop

    entry = HEADS.get(km.architecture(model))
    if entry is None:
        return {"passed": False, "skipped": "no output-layer split declared (HEADS)"}
    try:
        twin = _fp32_twin(precision)
    except ValueError as error:
        # A contract a package defines may have no fp32 sibling (params.sibling). Its own rounding cannot be measured,
        # so no bound for the chunked head's can be set: G9 is not passed, and the gate goes on (G9 is not required).
        return {"passed": False, "skipped": f"no fp32 twin to measure the contract's own rounding against: {error}",
                "split": dict(entry)}
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(0, model.config.vocab_size, (2, 17), generator=g)
    mask = torch.ones(2, 16, dtype=torch.bool)
    mask[:, :5] = False  # a prompt: 22 loss positions of 32
    batch = ks.Batch(ids[:, :-1], ids[:, 1:], mask)
    model.train()
    for p in model.parameters():
        p.requires_grad_(True)
    scaled = model.get_submodule(entry["head"]).register_forward_hook(lambda module, args, out: out * G9_SCALE)

    def measured(contract, head_chunk):
        model.zero_grad(set_to_none=True)
        loss = loop.step_loss(model, [batch], [ks.CrossEntropy()], precision=contract, head_chunk=head_chunk)
        return loss["loss"]["ce"], {n: p.grad.detach().float().clone() for n, p in model.named_parameters()
                                    if p.grad is not None}

    def apart(a, b) -> tuple[float, dict[str, float]]:  # the losses' and each gradient's relative distance
        (la, ga), (lb, gb) = a, b
        return abs(la - lb) / max(abs(la), 1.0), {n: float((ga[n] - gb[n]).abs().max()
                                                         / ga[n].abs().max().clamp_min(1e-30)) for n in ga if n in gb}

    try:
        whole, chunked = measured(precision, None), measured(precision, 5)
        own = apart(whole, measured(twin, None)) if twin is not None else (0.0, {})
    finally:
        scaled.remove()
        model.zero_grad(set_to_none=True)
    same = whole[1].keys() == chunked[1].keys()
    loss, gradients = apart(whole, chunked)
    allowed = {n: max(G9_GRADIENT, G9_ROUNDING * own[1].get(n, 0.0)) for n in gradients}
    margin = max((gradients[n] / allowed[n] for n in gradients), default=0.0)
    return {"passed": same and loss <= max(G9_LOSS, G9_ROUNDING * own[0]) and margin <= 1.0, "loss": loss,
            "gradient": max(gradients.values(), default=0.0), "margin": margin, "same_parameters": same,
            **({"twin": twin} if twin is not None else {}),
            "probe": {"rows": 2, "positions": 16, "scored": 22, "chunk": 5, "scale": G9_SCALE}, "split": dict(entry)}


def certifies_head(record: dict) -> bool:
    """The chunked head is allowed only if every piece of evidence shows the architecture's output-layer split, as it
    is declared now (HEADS), computing what the model's own forward does (G9)."""
    entry = HEADS.get(record.get("architecture")) if isinstance(record, dict) else None
    evidence = record.get("evidence") if isinstance(record, dict) else None
    return (entry is not None and isinstance(evidence, dict) and bool(evidence)
            and all(isinstance(e, dict) and isinstance(e.get("gates"), dict)
                    and isinstance(e["gates"].get("G9"), dict) and e["gates"]["G9"].get("passed") is True
                    and e["gates"]["G9"].get("split") == entry
                    for e in evidence.values()))


# --- the gate and the record -----------------------------------------------------------------------------------


def record_path(architecture: str, precision: str, records: Path | None = None) -> Path:
    return (records or RECORDS) / f"{architecture}.{precision}.json"


def record_dirs(records: Path | None = None) -> list[Path]:
    """Where `require()` looks for a support record, in this order: the directory it is given, or kilearn's own when it
    is given none; then each records directory an installed package contributes (kilearn.contributions, in their
    loading order). The first record found is the one checked: a contribution adds records, it never shadows the
    directory asked for or kilearn's own."""
    from kilearn import contributions

    return [Path(records) if records else RECORDS, *contributions.records()]


def gate(checkpoint: str | Path, precision: str, *, source: str, records: Path | None = None,
         write: bool = True) -> dict:
    """Run the gate on an HF checkpoint directory (or a release wrapping one) and add its evidence to the support
    record, under `source` — what the checkpoint is. The record says what failed. Evidence measured under a different
    declaration is discarded: it no longer describes what `train()` would load. So is evidence gated through a
    release wrapper a caller declared, once that wrapper is declared otherwise (`_release_holds`)."""
    checkpoint = Path(checkpoint)
    architecture, _, config, _, _ = resolve(checkpoint)  # loads the contributions before any table is read
    release = _release_entry(json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))["architectures"][0])
    if architecture not in DECLARATIONS:
        raise NotOnboarded(f"{architecture} has no declaration: kilearn declares none, and none was registered "
                           "(onboard.register)")
    decl = DECLARATIONS[architecture]
    declaration = json.loads(json.dumps(asdict(decl)))
    path = record_path(architecture, precision, records)
    previous = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    retain = (isinstance(previous, dict) and previous.get("schema") == SUPPORT_SCHEMA
              and previous.get("architecture") == architecture and previous.get("precision") == precision
              and _cpu_scope(previous.get("scope")) and previous.get("declaration") == declaration
              and previous.get("lowered") == (_lowered_entry(architecture) if kp.contract(precision).narrow else None)
              and previous.get("w2") == (_w2_entry(architecture) if kp.contract(precision).w2 else None)
              and previous.get("contract") == contract_entry(precision)
              and previous.get("tables") == _tables_entry(architecture, precision)
              and previous.get("no_gradient") == _no_gradient_entry(architecture)
              and previous.get("host_resident") == _host_resident_entry(architecture)
              and isinstance(previous.get("evidence"), dict)
              and all(isinstance(e, dict) and _cpu_scope(e.get("scope")) for e in previous["evidence"].values()))
    evidence = {src: e for src, e in previous["evidence"].items() if _release_holds(e)} if retain else {}
    before = evidence.get(source, {}).get("gates", {}).get("G8", {})
    reference = before.get("final_loss") if before.get("passed") else None

    with torch.device("cpu"), torch.autocast("cpu", enabled=False):
        model = km.build(config, dtype=kp.contract(precision).master)
        gates = {"G0": g0(checkpoint, decl), "G1": g1(checkpoint, decl, model)}
        if kp.contract(precision).w2 and gates["G1"]["passed"]:
            # G0 and G1 are about the release as published. G7 and G8 measure the graph a w2 run trains: the declared
            # linears on the grid, scales fitted to the weights G1 loaded — G8's "every parameter" includes them.
            w2.install(model, w2_linears(model, precision), kp.contract(precision).w2)
            if kp.contract(precision).tables is not None:
                w2.install_tables(model, *tables(model, precision), kp.contract(precision).tables)
        gates["G7"] = g7(model) if gates["G1"]["passed"] else {"passed": False, "skipped": "G1 failed"}
        # G9 before G8: it changes no weight, and it compares the two heads on the weights as loaded. After G8 has fit
        # the probe, the output layer's gradient is a sum that nearly cancels, and fp32's rounding of it is no longer
        # small against what is left.
        gates["G9"] = (g9(model, precision=precision) if gates["G1"]["passed"]
                       else {"passed": False, "skipped": "G1 failed"})
        gates["G8"] = g8(model, reference, precision=precision) if gates["G1"]["passed"] else {"passed": False, "skipped": "G1 failed"}
    evidence[source] = {
        "config_sha256": hashlib.sha256((checkpoint / "config.json").read_bytes()).hexdigest(), "pins": pins(),
        "measured_on": measured_on(), "scope": dict(CPU_SCOPE), "gates": gates,
        "passed": all(gates[g]["passed"] is True for g in REQUIRED),
        **({"release": release} if release is not None else {}),
    }
    record = {"schema": SUPPORT_SCHEMA, "scope": dict(CPU_SCOPE),
              "architecture": architecture, "precision": precision, "declaration": declaration,
              **({"lowered": _lowered_entry(architecture)} if kp.contract(precision).narrow else {}),
              **({"w2": _w2_entry(architecture)} if kp.contract(precision).w2 else {}),
              **({"tables": _tables_entry(architecture, precision)} if kp.contract(precision).tables else {}),
              **({"no_gradient": _no_gradient_entry(architecture)} if architecture in NO_GRADIENT else {}),
              **({"host_resident": _host_resident_entry(architecture)} if architecture in HOST_RESIDENT else {}),
              **({"contract": contract_entry(precision)} if contract_entry(precision) is not None else {}),
              "required": list(REQUIRED), "evidence": evidence,
              "passed": all(e["passed"] is True and isinstance(e.get("gates"), dict)
                            and all(isinstance(e["gates"].get(g), dict) and e["gates"][g].get("passed") is True
                                    for g in REQUIRED) for e in evidence.values())}
    if write:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return record


def require(model: nn.Module, precision: str, records: Path | None = None) -> dict:
    """Require the CPU architecture/configuration/pins baseline, not proof of accelerator correctness.

    Materialized single-device accelerator models may use this baseline for experimental execution. Their exact
    device/backend qualification must come from a separate measured accelerator gate. A table the architecture keeps
    in host memory (HOST_RESIDENT) is the one exception to a single device: it may be on the host or with the rest.
    """
    held = host_resident(model)
    named = [*model.named_parameters(), *model.named_buffers()]
    devices = {t.device for n, t in named if not any(n.startswith(h + ".") for h in held)}
    held_on = {t.device for n, t in named if any(n.startswith(h + ".") for h in held)}
    if not devices or any(device.type == "meta" for device in devices | held_on):
        raise NotOnboarded("a baseline requires materialized model tensors on a single device")
    if len(devices) != 1:
        raise NotOnboarded(f"a baseline requires model tensors on a single device, got {sorted(map(str, devices))}")
    if held_on - devices - {torch.device("cpu")}:
        raise NotOnboarded(f"a host-resident table is on {sorted(map(str, held_on))}: in host memory or with the "
                           f"rest of the model ({sorted(map(str, devices))}) only")
    architecture = km.architecture(model)
    places = [record_path(architecture, precision, directory) for directory in record_dirs(records)]
    path = next((place for place in places if place.exists()), None)
    if path is None:
        also = f" (nor in {', '.join(str(place.parent) for place in places[1:])})" if places[1:] else ""
        raise NotOnboarded(f"{architecture} is not onboarded for {precision!r}: no support record at {places[0]}{also}")
    record = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(record, dict) or record.get("schema") != SUPPORT_SCHEMA
            or record.get("architecture") != architecture or record.get("precision") != precision
            or record.get("required") != list(REQUIRED) or not _cpu_scope(record.get("scope"))):
        raise NotOnboarded(f"{architecture} ({precision}) support record identity or CPU measurement scope is invalid")
    evidence = record.get("evidence")
    if (not isinstance(evidence, dict) or not evidence
            or any(not isinstance(e, dict) or not isinstance(e.get("gates"), dict)
                   or not _cpu_scope(e.get("scope")) for e in evidence.values())):
        raise NotOnboarded(f"{architecture} ({precision}) has no valid CPU-scoped evidence")
    failed = {src: [g for g in REQUIRED if not isinstance(e["gates"].get(g), dict)
                   or e["gates"][g].get("passed") is not True] for src, e in evidence.items()}
    for src, e in evidence.items():
        if e.get("passed") is not True:
            failed[src].append("evidence.passed")
    if record.get("passed") is not True:
        failed["record"] = ["passed"]
    failed = {src: gs for src, gs in failed.items() if gs}
    if failed or not record["evidence"]:
        raise NotOnboarded(f"{architecture} ({precision}) failed onboarding gates {failed or 'with no evidence'}")
    stale = sorted(src for src, e in record["evidence"].items() if not same_release(e["pins"], pins()))
    if stale:
        raise NotOnboarded(f"{architecture} evidence {stale} was measured on other pins than {pins()} — re-run the gate "
                           "(a build's local tag, such as +cpu, is recorded but not compared)")
    decl = DECLARATIONS.get(architecture)
    if decl is None or record["declaration"] != json.loads(json.dumps(asdict(decl))):
        raise NotOnboarded(f"{architecture}'s declaration changed since its record was written — re-run the gate")
    moved = sorted(src for src, e in evidence.items() if not _release_holds(e))
    if moved:
        raise NotOnboarded(f"{architecture} evidence {moved} was gated through a release wrapper a caller declared "
                           "(onboard.register or onboard.extend), and it is declared otherwise now, or not at all — "
                           "re-run the gate")
    if record.get("host_resident") != _host_resident_entry(architecture):
        raise NotOnboarded(f"{architecture}'s tables kept in host memory changed since its {precision!r} record was "
                           "written — re-run the gate")
    if record.get("no_gradient") != _no_gradient_entry(architecture):
        raise NotOnboarded(f"{architecture}'s parameters that receive no gradient by design changed since its "
                           f"{precision!r} record was written — re-run the gate")
    if record.get("contract") != contract_entry(precision):
        raise NotOnboarded(f"contract {precision!r} is not defined as it was when {architecture}'s record was written "
                           "— re-run the gate under the definition in use")
    if kp.contract(precision).narrow and record.get("lowered") != _lowered_entry(architecture):
        raise NotOnboarded(f"{architecture}'s lowered island children changed since its {precision!r} record was "
                           "written — re-run the gate")
    if kp.contract(precision).w2:
        if record.get("w2") != _w2_entry(architecture):
            raise NotOnboarded(f"{architecture}'s two-bit linears changed since its {precision!r} record was "
                               "written — re-run the gate")
        declared, carried = sorted(w2_linears(model, precision)), sorted(w2.linears(model))
        if carried != declared:  # the record measured exactly the declared graph, and admits no other
            raise NotOnboarded(f"{architecture} ({precision}) was gated with two-bit linears {declared}; this model "
                               f"carries {carried} — install onboard.w2_linears(model, {precision!r})")
    if kp.contract(precision).tables is not None:
        if record.get("tables") != _tables_entry(architecture, precision):
            raise NotOnboarded(f"{architecture}'s vocabulary tables changed since its {precision!r} record was "
                               "written — re-run the gate")
        embedding, head = tables(model, precision)
        tied = isinstance(model.get_submodule(embedding), w2.TiedEmbedding)
        declared, carried = sorted({head} | (set() if tied else {embedding})), sorted(w2.tables(model))
        if carried != declared:
            raise NotOnboarded(f"{architecture} ({precision}) was gated with its vocabulary tables {declared} on a "
                               f"grid; this model holds {carried} — install onboard.tables(model, {precision!r})")
    conflicts = _configuration_conflicts(model.config.to_dict(), model.config, decl)
    if conflicts:
        raise NotOnboarded(f"{architecture}'s actual configuration violates onboarding: {'; '.join(conflicts)}")
    uncertified = _uncertified_keys(model.config, record, decl)
    if uncertified:
        raise NotOnboarded(f"{architecture}'s configuration carries keys no gated configuration was seen to read: "
                           f"{uncertified} — a key the model ignores is an option silently unapplied; run the gate "
                           "on this configuration (G0)")
    return record


def _uncertified_keys(config: PretrainedConfig, record: Mapping, decl: Declaration) -> list[str]:
    """Configuration keys, one nested level deep as the file would carry them, that no evidence entry saw the model
    read and the declaration does not cover. G0 certified the gated configurations; this one may add keys."""
    raw = config.to_diff_dict()
    keys = set(raw) | {f"{k}.{kk}" for k, v in raw.items() if isinstance(v, dict) for kk in v}
    read = set().union(*(set(e["gates"].get("G0", {}).get("read", ())) for e in record["evidence"].values()))
    declared = lambda k: any(key in decl.ignored or key in decl.mirrors or key in decl.fixed
                             for key in (k, k.split(".")[0]))  # declaring a dict entry covers its keys
    return sorted(k for k in keys if k not in read and not declared(k) and ("." not in k or k.split(".")[0] in read))
