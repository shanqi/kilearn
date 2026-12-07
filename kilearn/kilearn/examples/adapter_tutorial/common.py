"""Shared pieces for the adapter tutorial: a tiny pretrained model, toy data, a training loop, and evaluation.

Plain PyTorch + Hugging Face transformers + PEFT. Everything runs on a laptop CPU in seconds, and every script is
deterministic. The recipes are real; only the model and the data are tiny.

The data: a 256-token vocabulary split into four "domains" of 64 tokens. The base model is pretrained on all four.
An adapter's task is a skew inside one domain — 8 of its 64 tokens are 16 times likelier — which the base can express
but has not learned. That mirrors what adapters do on real models: shift what a base already expresses.
"""

from __future__ import annotations

import torch
from transformers import LlamaConfig, LlamaForCausalLM

torch.set_num_threads(1)

VOCAB, DOMAINS = 256, 4
WIDTH = VOCAB // DOMAINS
SEQ_LEN = 16


def domain_text(n: int, seed: int, domain: int | None = None, hot: int = 0, heat: float = 1.0) -> list[list[int]]:
    """n sequences of 8-16 tokens, each inside one domain (random unless given). The first `hot` tokens of the domain
    are `heat` times likelier than the rest."""
    g = torch.Generator().manual_seed(seed)
    weights = torch.ones(WIDTH)
    weights[:hot] = heat
    out = []
    for _ in range(n):
        d = domain if domain is not None else int(torch.randint(0, DOMAINS, (1,), generator=g))
        length = int(torch.randint(8, SEQ_LEN + 1, (1,), generator=g))
        out.append((d * WIDTH + torch.multinomial(weights, length, replacement=True, generator=g)).tolist())
    return out


def task(n: int, seed: int, domain: int = 0) -> list[list[int]]:
    """The adapter's task: in `domain`, 8 of the 64 tokens are 16 times likelier."""
    return domain_text(n, seed, domain=domain, hot=8, heat=16.0)


def batch(sequences: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-padded input ids and labels, with -100 on padding (ignored by the loss)."""
    ids = torch.zeros(len(sequences), SEQ_LEN, dtype=torch.long)
    labels = torch.full_like(ids, -100)
    for i, s in enumerate(sequences):
        ids[i, : len(s)] = torch.tensor(s)
        labels[i, : len(s)] = torch.tensor(s)
    return ids, labels


def train(model, sequences: list[list[int]], *, steps: int, lr: float, batch_size: int = 8, seed: int = 0,
          max_grad_norm: float = 1.0) -> list[float]:
    """Next-token cross-entropy on `sequences`. Optimizes only parameters with requires_grad — for a PEFT model, the
    adapter. Returns the loss per step."""
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    g = torch.Generator().manual_seed(seed)
    model.train()
    losses = []
    for _ in range(steps):
        rows = torch.randint(0, len(sequences), (batch_size,), generator=g)
        ids, labels = batch([sequences[int(i)] for i in rows])
        loss = model(input_ids=ids, labels=labels).loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, max_grad_norm)
        optimizer.step()
        losses.append(loss.item())
    return losses


def pretrained_base() -> LlamaForCausalLM:
    """A tiny Llama-style model, pretrained on all four domains.

    Why pretrain: a randomly initialised model's output layer is so small that no hidden state can move a logit by
    more than ~0.1 nats, and a LoRA on the linear layers learns nothing — full fine-tuning can still learn, because it
    trains the output layer. A real base has already learned to express its domains.
    """
    torch.manual_seed(0)
    config = LlamaConfig(vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64)
    model = LlamaForCausalLM(config)
    train(model, domain_text(512, seed=0), steps=150, lr=1e-2, batch_size=16)
    return model.eval()


@torch.no_grad()
def per_item_loss(model, sequences: list[list[int]]) -> torch.Tensor:
    """Mean next-token loss of each sequence, [N] — so two models can be compared item by item."""
    model.eval()
    ids, labels = batch(sequences)
    logits = model(input_ids=ids).logits[:, :-1].float()
    target = labels[:, 1:]
    mask = target != -100
    nll = torch.nn.functional.cross_entropy(logits.transpose(1, 2), target.clamp(min=0), reduction="none")
    return (nll * mask).sum(1) / mask.sum(1)


def loss_on(model, sequences: list[list[int]]) -> float:
    return float(per_item_loss(model, sequences).mean())
