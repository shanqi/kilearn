"""Part 4 — field dropout: train with every always-present prompt field sometimes absent.

    python step4_field_dropout.py

Any field your training prompts always contain becomes a field the adapter cannot work without. If every training
prompt carries the user's locale, the device, today's date, the adapter learns to lean on them — and at serving time,
when one is missing, it fails in ways no training metric showed. The fix costs nothing: drop each optional field from
about half the training prompts, independently, so the model also sees prompts with none of them.

The drop decision is a pure function of (seed, example index, field), so a resumed run and an audit see exactly the
prompts the model saw. Fields the model must never lose — the instruction and the output format — are never dropped:
state the output format in the training prompt, every time.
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
