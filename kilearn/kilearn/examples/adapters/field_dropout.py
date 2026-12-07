"""Field dropout: train with every always-present prompt field sometimes absent.

    .venv/bin/python -m kilearn.examples.adapters.field_dropout

An adapter can become dependent on fields that training prompts always contain. This example drops optional fields
independently so the model can also see prompts with a missing locale, device or date.

The drop decision is a pure function of (seed, example index, field) — like kilearn's data order — so a resumed run and
an audit see exactly the prompts the model saw. Fields the model must never lose (the task instruction, the output
format) are never dropped: the format belongs in the training system prompt.
"""

from __future__ import annotations

import hashlib

KEEP = ("instruction", "output_format")  # never dropped


def kept(field: str, index: int, seed: int, p: float) -> bool:
    """Whether `field` appears in example `index`. Deterministic; independent across fields and examples."""
    if field in KEEP:
        return True
    # Uniform in [0, 1). Not Python's hash() (salted per process), and not a CRC: CRC32 is linear, so keys that differ
    # only in the field name give correlated draws — measured, all three optional fields vanished together 25% of the
    # time instead of 12.5%.
    u = int.from_bytes(hashlib.sha256(f"{seed}:{index}:{field}".encode()).digest()[:8], "big") / 2**64
    return u >= p


def render(record: dict[str, str], index: int, seed: int = 0, p: float = 0.5) -> str:
    """The system prompt for one training example, with each droppable field present with probability 1 − p."""
    lines = [f"{k}: {v}" for k, v in record.items() if kept(k, index, seed, p)]
    return "\n".join(lines)


def main(n: int = 10_000) -> dict:
    record = {"instruction": "Reply to the message.", "output_format": "JSON with keys 'reply' and 'tone'.",
              "locale": "de_DE", "device": "phone", "date": "2026-09-26"}
    prompts = [render(record, i) for i in range(n)]
    rate = {k: sum(f"{k}:" in s for s in prompts) / n for k in record}
    return {"presence": rate, "deterministic": prompts[:100] == [render(record, i) for i in range(100)],
            "all_absent": sum(not any(f"{k}:" in s for k in ("locale", "device", "date")) for s in prompts) / n}


if __name__ == "__main__":
    r = main()
    print("presence:", {k: round(v, 3) for k, v in r["presence"].items()})
    print("deterministic:", r["deterministic"], " all three optional fields absent:", round(r["all_absent"], 3))
