"""Run the onboarding gate on an HF checkpoint and write its support record to kilearn/support/ (or `--records`).

    .venv/bin/python -m kilearn.cli.onboard <hf_checkpoint_dir> <precision> --source "what this checkpoint is"
    .venv/bin/python -m kilearn.cli.onboard --tiny                # the test architecture: tiny random Qwen3.5, fp32
    .venv/bin/python -m kilearn.cli.onboard --shrunk gemma-4-12b  # a real release's config, shrunk, random weights
    .venv/bin/python -m kilearn.cli.onboard --tiny --precision bf16  # each precision contract has its own record

Re-run on every bump of a pinned package; commit the record it writes. Exit code is non-zero if the gate fails.
kilearn's folder holds records of kilearn's own contracts: a contract a package defines (params.register_contract, the
`kilearn.contracts` entry point) is gated into that package's folder, `--records DIR`, and refused without it, since a
record in kilearn's folder is read before the package's own.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from kilearn import onboard

__all__ = ["main"]


TINY_SOURCE = "tiny random config from tests/conftest.py (every Qwen3.5 layer type), written by HF save_pretrained"


def write_tiny(out: Path) -> Path:
    import torch
    from transformers import AutoModelForCausalLM

    from kilearn.testing import tiny_config

    torch.manual_seed(0)
    AutoModelForCausalLM.from_config(tiny_config()).save_pretrained(out)
    return out


FIXTURES = Path(onboard.__file__).parent / "fixtures"
# Smaller sizes for a real release's text config: every key stays the release's own, so G0 checks exactly its keys.
SHRINK = {
    "gemma-4-12b": lambda t: {**t, "num_hidden_layers": 6, "layer_types": t["layer_types"][:6], "vocab_size": 256,
                              "vocab_size_per_layer_input": 256, "hidden_size": 64, "intermediate_size": 128,
                              "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 16,
                              "global_head_dim": 32},
    # head_dim stays the release's: rope_parameters.mrope_section, which a real Qwen3.5 configuration carries and
    # the tiny one does not, splits the rotary half of a head and is kept as released.
    "qwen3.5-0.8b-base": lambda t: {**t, "num_hidden_layers": 4, "layer_types": t["layer_types"][:4],
                                    "vocab_size": 256, "hidden_size": 32, "intermediate_size": 64,
                                    "num_attention_heads": 2, "num_key_value_heads": 1, "linear_key_head_dim": 8,
                                    "linear_value_head_dim": 8, "linear_num_key_heads": 2,
                                    "linear_num_value_heads": 4},
    "qwen4-35b-a3b": lambda t: {**t, "num_hidden_layers": 4, "layer_types": t["layer_types"][:4], "vocab_size": 256,
                                "hidden_size": 64, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
                                "linear_num_key_heads": 2, "linear_num_value_heads": 4, "linear_key_head_dim": 16,
                                "linear_value_head_dim": 16, "num_experts": 8, "num_experts_per_tok": 2,
                                "moe_intermediate_size": 32, "shared_expert_intermediate_size": 32, "hc_lowrank": 16,
                                "indexer_n_heads": 2, "indexer_head_dim": 16, "indexer_budget": 8,
                                "ngram_vocab_size_base": 1000, "make_ngram_vocab_size_divisible_by": 8,
                                "split_ngram_parts": 4, "ple_embed_dim": 64, "ple_layer_ids": [1],
                                "rope_parameters": {**t["rope_parameters"], "mrope_section": [1, 1, 0]}},
}


# Tensors a release holds trained that transformers initialises to zero, which a shrunk checkpoint fills with small
# seeded values instead: left at zero, they would hide the gradient of what feeds them from G8's "every parameter
# receives a gradient", which a real release's values give.
FILL = {
    "qwen4-35b-a3b": {"ple.conv1d.weight": "the per-layer embedding's short convolution, initialised to zero, which "
                                           "leaves the norm ahead of it (ple.norm_conv) without a gradient"},
}


def shrunk_source(name: str) -> str:
    return f"{name} release config (tests/fixtures), shrunk to small sizes, random weights, written by HF save_pretrained"


def write_shrunk(name: str, out: Path) -> Path:
    """An HF checkpoint of the release's text model, shrunk: its config keys are the release's, its sizes small."""
    import torch
    from transformers import AutoModelForCausalLM

    raw = json.loads((FIXTURES / name / "release_config.json").read_text(encoding="utf-8"))
    release = onboard.RELEASES[raw["architectures"][0]]
    text = SHRINK[name](raw[release.text_config])
    raw[release.text_config] = text
    (out / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    _, _, config, _, _ = onboard.resolve(out)
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(config)
    filled = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for parameter_name, parameter in model.named_parameters():
            if any(parameter_name.endswith("." + suffix) for suffix in FILL.get(name, {})):
                parameter.copy_(0.02 * torch.randn(parameter.shape, generator=filled, dtype=parameter.dtype))
    model.save_pretrained(out)  # a text-only checkpoint, as HF writes one
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", nargs="?")
    ap.add_argument("precision", nargs="?", default=None)
    ap.add_argument("--precision", dest="precision_flag", default=None)
    ap.add_argument("--source")
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--shrunk", choices=sorted(SHRINK))
    ap.add_argument("--records", type=Path, default=None,
                    help="the support records folder written into; default kilearn's own, for kilearn's own contracts only")
    args = ap.parse_args()
    args.precision = args.precision_flag or args.precision or "fp32"
    from kilearn import params as kp

    try:
        kp.contract(args.precision)  # loads what installed packages contribute
    except ValueError as error:
        ap.error(str(error))
    if args.records is None and args.precision in kp.registered_contracts():
        ap.error(f"contract {args.precision!r} is not kilearn's own (defined by {kp.registered_contracts()[args.precision]}): "
                 "its support records are that package's, and one written into kilearn's folder would be read before "
                 "them; give --records <its records folder>")
    with tempfile.TemporaryDirectory() as tmp:
        if args.tiny:
            checkpoint, source = write_tiny(Path(tmp)), TINY_SOURCE
        elif args.shrunk:
            checkpoint, source = write_shrunk(args.shrunk, Path(tmp)), shrunk_source(args.shrunk)
        elif args.checkpoint and args.source:
            checkpoint, source = Path(args.checkpoint), args.source
        else:
            ap.error("give a checkpoint and --source, or --tiny")
        record = onboard.gate(checkpoint, args.precision, source=source, records=args.records)
    evidence = record["evidence"][source]
    print(json.dumps({g: r["passed"] for g, r in evidence["gates"].items()}), "->",
          "PASS" if evidence["passed"] else "FAIL", onboard.record_path(record["architecture"], args.precision,
                                                                        args.records))
    if not evidence["passed"]:
        print(json.dumps(evidence["gates"], indent=1))
    return 0 if record["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
