"""A tiny pretrained base with Qwen3.5's real architecture, for examples that run on a laptop CPU in seconds.

The recipes in these examples are the real ones; only the model and the data are tiny. On a real base, replace
`pretrained_base()` with `checkpoint.load(<onboarded base dir>)` and `domain_text()` with tokenized data.

Why pretrain at all: a randomly initialised model's output layer is too small (std 0.02) for any hidden state to move
a logit by more than ~0.1 nats, so a LoRA on its linear layers cannot learn anything — measured: full fine-tuning
reaches 4.0 nats on a task where LoRA stays at 5.47 whatever the learning rate. A real base has already learned to
express its domains; an adapter's job is to shift what it expresses. So the tiny base is pretrained, briefly, on four
"domains" (each a quarter of the vocabulary), and each example's task is a skew inside one domain.
"""

from __future__ import annotations

from pathlib import Path

import torch
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

from kilearn import checkpoint as ck
from kilearn import data as kd
from kilearn import loop
from kilearn import model as km
from kilearn import params as kp
from kilearn import signals as ks

torch.set_num_threads(1)  # tiny models: threads only contend, and one thread is deterministic

VOCAB, DOMAINS = 256, 4
WIDTH = VOCAB // DOMAINS

# Qwen3.5 has two attention kinds. Full attention: q/k/v/o_proj. Gated DeltaNet linear attention: in_proj_qkv (and
# its gates in_proj_z/_a/_b), out_proj. MLP: gate/up/down_proj.
INPUT_SIDE = ("q_proj", "k_proj", "v_proj", "in_proj_qkv", "gate_proj", "up_proj")  # read the residual stream
OUTPUT_SIDE = ("o_proj", "out_proj", "down_proj")  # write back to it
ALL_LINEAR = INPUT_SIDE + OUTPUT_SIDE


def config() -> Qwen3_5TextConfig:
    return Qwen3_5TextConfig(
        vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=4,
    )


def domain_text(n: int, seed: int, domain: int | None = None, hot: int = 0, heat: float = 1.0) -> list[list[int]]:
    """n sequences of 8-16 tokens, each inside one domain (random unless given). Within the domain, the first `hot`
    tokens are `heat` times likelier than the rest — the skew an adapter is asked to learn."""
    g = torch.Generator().manual_seed(seed)
    weights = torch.ones(WIDTH)
    weights[:hot] = heat
    out = []
    for _ in range(n):
        d = domain if domain is not None else int(torch.randint(0, DOMAINS, (1,), generator=g))
        length = int(torch.randint(8, 17, (1,), generator=g))
        out.append((d * WIDTH + torch.multinomial(weights, length, replacement=True, generator=g)).tolist())
    return out


def task(n: int, seed: int, domain: int = 0) -> list[list[int]]:
    """The adapter's task: domain `domain`, with 8 of its 64 tokens 16 times likelier."""
    return domain_text(n, seed, domain=domain, hot=8, heat=16.0)


def pretrained_base(workdir: Path):
    """Pretrain the tiny base on all four domains, save it with its manifest, and load it back strictly — the way
    every real base is loaded. Returns (model, manifest)."""
    workdir.mkdir(parents=True, exist_ok=True)
    model = km.build(config(), seed=0)
    data = kd.TokenStream(domain_text(512, seed=0), seq_len=16, batch_size=16, seed=0)
    loop.train(model, kp.Full(), data, [ks.CrossEntropy()], "fp32",
               optimizer=torch.optim.AdamW(model.parameters(), lr=1e-2), steps=100)
    ck.save(model, workdir / "base", precision="fp32")
    return ck.load(workdir / "base")


@torch.no_grad()
def loss_on(model, sequences: list[list[int]]) -> float:
    """Mean next-token loss over `sequences`, in nats."""
    batch = next(kd.TokenStream(sequences, seq_len=16, batch_size=len(sequences), seed=0))
    tlp = loop.token_logprobs(model.eval(), batch)
    return float(-(tlp * batch.loss_mask).sum() / batch.loss_mask.sum())
