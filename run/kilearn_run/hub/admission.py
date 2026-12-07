"""Admission: kilearn's support records, kept in a project's own folder and in kilearn's package, under an explicit policy.

`strict` requires kilearn's `onboard.require()` to pass against a record in the project's folder (`records`), in
kilearn's own package, or in a records directory an installed package contributes (kilearn.contributions), in that order;
`experimental` lets the run proceed and records the refusal text verbatim in the run manifest.
Nothing runs un-gated without that line.

What the project chooses is passed in, and recorded as given: where its records are, the name its folder is recorded
under (`label`), and `declarations`, the name of the declarations it hands to kilearn's onboarding registry
(`onboard.register`, `onboard.extend`, under that `by`). The project applies those before it gates or admits: a
declaration is part of a support record's identity.

`write_shrunk` writes a release's text model at small sizes for a CPU gate. kilearn's own `kilearn.cli.onboard --shrunk`
does the same for the release configs kilearn ships, with other sizes, other weights and a fixed list of releases; this
one takes any release folder, so both stay.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import nn

# kilearn's onboarding (torch and transformers) is imported where a model is admitted, gated or shrunk, not here: a
# command line that imports SHRINK or the policies' names to parse its arguments does not start torch.

__all__ = ["POLICIES", "SHRINK", "SHRINK_GEMMA4", "admit", "gate", "write_shrunk"]


POLICIES = ("strict", "experimental")


def admit(model: nn.Module, precision: str, *, policy: str, records: str | Path | None, label: str = "project",
          declarations: str | None = None) -> dict:
    """Admit `model` under `precision` from a support record of its architecture: the one in `records` (recorded as
    `label`), else the first found in kilearn's package (`kilearn`) or a directory an installed package contributes
    (`contributed`), in that order, as kilearn's `onboard.require()` reads them: a contributed record never comes before
    kilearn's own, and never admits what kilearn's own refuses. A record is checked by `require()` against the folder it is
    in, and the one that admits is recorded with that folder. `records=None` starts at kilearn's package.
    `declarations` is recorded as given."""
    from kilearn import contributions, onboard
    from kilearn import model as km

    if policy not in POLICIES:
        raise ValueError(f"admission policy must be strict or experimental, got {policy!r}")
    places = ([(label, Path(records))] if records is not None else []) + [("kilearn", onboard.RECORDS)]
    places += [("contributed", directory) for directory in contributions.records()]
    first = 1 if records is not None else 0  # from kilearn's package on, the first record found decides
    said: dict[int, str] = {}
    for i, (where, directory) in enumerate(places):
        if not onboard.record_path(km.architecture(model), precision, directory).exists():
            continue
        try:  # this folder's record is the one require() reads: the folder it is given comes first
            record = onboard.require(model, precision, records=directory)
        except onboard.NotOnboarded as error:
            said[i] = f"{where}: {error}"
            if i >= first:  # kilearn's own record, or the first contributed one, decides: none after it overrides it
                break
            continue
        return {"policy": policy, "admitted": True, "records": where, "directory": str(directory),
                "architecture": record["architecture"], "precision": precision, "evidence": sorted(record["evidence"]),
                "declaration_extensions": declarations}
    # the project's folder and kilearn's package each say why, as require() says it there, unless a contributed record
    # was read and refused, which says it for both
    if not any(i > first for i in said):
        for i, (where, directory) in enumerate(places[:first + 1]):
            if i in said:
                continue
            try:
                onboard.require(model, precision, records=None if where == "kilearn" else directory)
            except onboard.NotOnboarded as error:
                said[i] = f"{where}: {error}"
    refusals = [said[i] for i in sorted(said)]
    if policy == "strict":
        raise onboard.NotOnboarded("; ".join(refusals))
    return {"policy": policy, "admitted": False, "architecture": type(model).__name__, "precision": precision,
            "refused": refusals}


def gate(release_dir: str | Path, precision: str, *, source: str, records: str | Path) -> dict:
    """Run kilearn's CPU gate (G0, G1, G7, G8) on a release and write the record into the project's `records`."""
    from kilearn import onboard

    return onboard.gate(release_dir, precision, source=source, records=Path(records))


SHRINK = {  # small sizes with every key of a Qwen3.5-family text config kept; the pattern of layer types kept
    "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 4, "num_attention_heads": 2,
    "num_key_value_heads": 1, "head_dim": 64, "linear_num_key_heads": 2, "linear_num_value_heads": 2,
    "linear_key_head_dim": 16, "linear_value_head_dim": 16, "vocab_size": 512,
}


SHRINK_GEMMA4 = {  # a Gemma 4 text config: six layers keep the pattern (five sliding, one full), the heads keep the
    # 31B's proportions (32 : 16 key-value : 4 global key-value), and the full-attention head stays twice the sliding
    "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 6, "num_attention_heads": 8,
    "num_key_value_heads": 4, "num_global_key_value_heads": 1, "head_dim": 16, "global_head_dim": 32,
    "vocab_size": 256, "vocab_size_per_layer_input": 256,
}


def write_shrunk(release_dir: str | Path, out_dir: str | Path) -> Path:
    """An HF checkpoint of a release's text model shrunk to small sizes with random weights, keeping every config
    key of the release (so G0 certifies the same keys) under the release's wrapper config. For a model too large to
    gate on a CPU, this is kilearn's own practice (its `--shrunk` gate); the import's strict load of the real release
    is the name-identity evidence (G1) for the real weights."""
    import json

    import torch
    from kilearn import model as km
    from kilearn import onboard
    from safetensors.torch import save_file

    release_dir, out_dir = Path(release_dir), Path(out_dir)
    raw = json.loads((release_dir / "config.json").read_text(encoding="utf-8"))
    release = onboard.RELEASES.get(raw["architectures"][0])
    text = dict(raw[release.text_config]) if release else dict(raw)
    sizes = SHRINK_GEMMA4 if str(text.get("model_type", "")).startswith("gemma4") else SHRINK
    for key, value in sizes.items():
        if key in text:
            text[key] = value
    if "layer_types" in text:
        text["layer_types"] = text["layer_types"][: text["num_hidden_layers"]]
    rope = dict(text.get("rope_parameters") or {})
    if "mrope_section" in rope:  # must sum to the rotary dimension over two: head_dim × partial factor / 2
        factor = float(rope.get("partial_rotary_factor", text.get("partial_rotary_factor", 1.0)))
        rotary = int(text["head_dim"] * factor)
        half = rotary // 2
        rope["mrope_section"] = [half - 2 * (half // 3), half // 3, half // 3]
        text["rope_parameters"] = rope
    shrunk = {**raw, release.text_config: text} if release else text
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(shrunk, indent=1, sort_keys=True), encoding="utf-8")
    _, _, config, _, _ = onboard.resolve(out_dir)
    with torch.device("cpu"):
        model = km.build(config, dtype=torch.float32, seed=0)
    save_file({n: t.contiguous() for n, t in km.stored_state(model).items()}, str(out_dir / "model.safetensors"))
    return out_dir
