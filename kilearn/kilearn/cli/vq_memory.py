"""What one mixture-of-experts layer costs in memory when its stacked experts are held on frozen-code grids.

    python -m kilearn.cli.vq_memory                               # the release's sizes, one row of 32 tokens
    python -m kilearn.cli.vq_memory --experts 64                  # fewer experts, each of the release's size
    python -m kilearn.cli.vq_memory --record sites.json --json    # another site map; the report as JSON
    python -m kilearn.cli.vq_memory --dtype bfloat16 --decode bfloat16   # a bf16 layer, its experts decoded in bf16

A held parameter is decoded to a dense fp32 weight in every forward (kilearn/w2/vq.py): for a layer's stacked
experts that is every expert, whichever the router chose, and the backward keeps what the decode's gradient needs.
This command builds one mixture-of-experts layer of a release at its real sizes (the release's config in
kilearn/fixtures: num_experts, moe_intermediate_size, hidden_size), holds its stacked experts on a site map, and
runs one forward and one backward of the layer on a short row, on the CPU. It reports the bytes the allocator held
at most, beside the layer's dense size in bf16.

The layer is the model's own class with the experts' implementation the model runs, built alone: no other layer,
no vocabulary. Nothing is fitted (`vq.install(fit=False)`); codes and tables are random, since the bytes do not
depend on the values. Only the frozen-code parts train, as in a pilot: the router and the shared expert are frozen,
and the row asks for its own gradient, as a layer inside a model must pass one back.

What is counted: every allocation and release of torch's CPU allocator while the step runs, from the profiler's
memory events, so a number is the same on every machine. `standing` is what the layer holds between steps (codes,
tables, scales, signs, angles, and its plain parameters); `step.peak_bytes` is the most the step added to it at one
moment, and `total_peak_bytes` their sum. `decode` gives each held parameter's decode alone: the most it held
while decoding, and what stays alive for the backward once the dense weight exists.

The bytes of the held experts scale with the number of experts, so `--experts N` measures a layer of N experts of
the release's size where the release's own count does not fit in memory; the report says which was measured.
`process_peak_rss_bytes` is the operating system's high-water mark for the whole process, interpreter and
libraries included: a check on the allocator's count from outside it, not a number to compare across machines.
"""

from __future__ import annotations

import argparse
import json
import re
import resource
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Mapping

import torch
from torch import nn

from kilearn import model as km
from kilearn import onboard
from kilearn.cli import onboard as onboard_cli
from kilearn.w2 import vq

__all__ = ["DEFAULT_SITES", "main", "measure", "moe_layer", "traced"]


# The expert sites a run holds when none are given: a two-entry codebook vector along the output, six bits an index,
# and the down projection's input rotated in blocks of 128 with trainable angles. A downstream format passes its own.
DEFAULT_SITES = vq.SiteMap({
    r".*\.experts\.gate_up_proj": vq.Site(vq.Codebook(dim=2, bits=6, axis=0)),
    r".*\.experts\.down_proj": vq.Site(vq.Codebook(dim=2, bits=6, axis=0), vq.Rotation(128)),
})


def traced(run: Callable[[], Any], spans: tuple[str, ...] = ()) -> dict[str, dict[str, int]]:
    """`run()` under the profiler's memory events: for the whole call (`"all"`) and for each named span the call
    marks with `torch.profiler.record_function`, the most bytes the CPU allocator held above what it held when the
    call began (`peak_bytes`) and what it still held when the span ended (`kept_bytes`)."""
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
        run()
    events = prof.profiler.kineto_results.events()
    moves = sorted((e.start_ns(), e.nbytes()) for e in events if e.name() == "[memory]")
    ends = {e.name(): e.start_ns() + e.duration_ns() for e in events if e.name() in spans}
    missing = sorted(set(spans) - set(ends))
    if missing:
        raise ValueError(f"the call marked no span named {missing}")
    out = {name: {"peak_bytes": 0, "kept_bytes": 0} for name in ("all", *spans)}
    marks = sorted((end, name) for name, end in ends.items())
    held = peak = since = 0  # since: the peak since the last span ended
    for at, nbytes in moves:
        while marks and marks[0][0] <= at:
            out[marks.pop(0)[1]] = {"peak_bytes": since, "kept_bytes": held}
            since = held
        held += nbytes
        peak, since = max(peak, held), max(since, held)
    for _, name in marks:
        out[name] = {"peak_bytes": since, "kept_bytes": held}
        since = held
    out["all"] = {"peak_bytes": peak, "kept_bytes": held}
    return out


def moe_layer(release: str, *, experts: int | None = None, shrunk: bool = False) -> tuple[nn.Module, str, Any]:
    """(layer, its name in the model, config): one mixture-of-experts layer of `release` (a folder of
    kilearn/fixtures) at the release's sizes, built alone, with `experts` experts where given. The layer is the
    module that routes to the stacked experts the architecture declares (onboard.FROZEN_CODES); its class and the
    experts' implementation are read from the shrunk release's model, so they are the model's own. `shrunk`
    builds the layer at the shrunk release's sizes instead (the test fixture's): for a test of this command."""
    raw = json.loads((onboard_cli.FIXTURES / release / "release_config.json").read_text(encoding="utf-8"))
    wrapper = onboard.RELEASES[raw["architectures"][0]]
    with tempfile.TemporaryDirectory() as folder:
        small = {**raw, wrapper.text_config: onboard_cli.SHRINK[release](raw[wrapper.text_config])}
        (Path(folder) / "config.json").write_text(json.dumps(small), encoding="utf-8")
        architecture, _, small_config, _, _ = onboard.resolve(Path(folder))
        text = dict(small[wrapper.text_config] if shrunk else raw[wrapper.text_config])
        if experts is not None:
            text["num_experts"] = experts
        (Path(folder) / "config.json").write_text(json.dumps({**raw, wrapper.text_config: text}), encoding="utf-8")
        _, _, config, _, _ = onboard.resolve(Path(folder))
    model = km.build(small_config)
    declared = onboard.FROZEN_CODES.get(architecture, {})
    stacked = sorted(n for n, p in model.named_parameters()
                     if p.dim() == 3 and any(n.endswith("." + e) for e in declared))
    if not stacked:
        raise onboard.NotOnboarded(f"{architecture} declares no stacked experts a frozen-code grid may hold")
    name = stacked[0].rsplit(".", 2)[0]  # <layer>.<experts>.<parameter>
    block = model.get_submodule(name)
    config._experts_implementation = model.config._experts_implementation
    with torch.no_grad():
        layer = type(block)(config)  # the stacked experts are left as allocated: nothing here reads them
    return layer, name, config


def _named(layer: nn.Module, name: str) -> nn.Module:
    """`layer` under the name it has in its model, so a site map written for the model selects in it."""
    root = at = nn.Module()
    parts = name.split(".")
    for part in parts[:-1]:
        at.add_module(part, nn.Module())
        at = getattr(at, part)
    at.add_module(parts[-1], layer)
    return root


def _fill(holder: nn.Module, layer: nn.Module, seed: int) -> None:
    """Random codes, tables, scales, signs and angles, and a router that spreads a row over the experts (the
    class starts it at zero, which sends every token to the same few)."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for q in vq.frozen(holder).values():
            grid = q.site.grid
            q.codes.random_(0, 1 << grid.bits, generator=g)
            for local, p in q.named_parameters():
                if local == "angles":
                    p.uniform_(-0.1, 0.1, generator=g)
                elif local in ("row_scales", "affine_scales"):
                    p.uniform_(0.01, 0.03, generator=g)
                else:
                    p.normal_(0.0, 1.0, generator=g)
            if hasattr(q, "signs"):
                q.signs.copy_(torch.randint(0, 2, q.signs.shape, generator=g, dtype=torch.int8) * 2 - 1)
        for n, p in layer.named_parameters():
            if p.dim() == 2 and "_q." not in n and not bool(p.any()):
                p.normal_(0.0, 0.02, generator=g)


def _bytes(tensors) -> int:
    return sum(t.numel() * t.element_size() for t in tensors)


_DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}


def measure(release: str, *, sites: vq.SiteMap | None = None, experts: int | None = None, tokens: int = 32,
            seed: int = 0, shrunk: bool = False, dtype: str = "float32", decode: str = "float32") -> dict[str, Any]:
    """One forward and one backward of one mixture-of-experts layer of `release` with its experts held on `sites`
    (DEFAULT_SITES when None; of a site map written for a whole model, the patterns that select in the layer):
    the report this command prints, as a dict. `experts` and `shrunk` are `moe_layer`'s. `dtype` is the layer's
    own (its plain parameters, the row, and what a held weight is handed to it in); `decode` is the dtype its
    codebook parameters decode in (`vq.decode_in`)."""
    from torch.profiler import record_function

    layer, name, config = moe_layer(release, experts=experts, shrunk=shrunk)
    layer.to(_DTYPES[dtype])
    dense = {n: p.numel() for n, p in layer.named_parameters()}
    holder = _named(layer, name)
    names = [n for n, p in holder.named_parameters() if p.dim() in (2, 3)]
    wanted = DEFAULT_SITES if sites is None else sites
    here = vq.SiteMap({p: s for p, s in wanted.sites.items() if any(re.fullmatch(p, n) for n in names)})
    if not here.sites:
        raise ValueError(f"no pattern of the site map selects a parameter of {name}: {sorted(wanted.sites)}")
    held = vq.install(holder, here, fit=False)
    vq.decode_in(holder, _DTYPES[decode])
    _fill(holder, layer, seed)
    holder.requires_grad_(False)
    trained = [n for kind in vq.trained_names(holder).values() for n in kind]
    for n in trained:
        holder.get_parameter(n).requires_grad_(True)

    frozen = vq.frozen(holder)
    decode = {}
    for n in held:
        kept: list[torch.Tensor] = []

        def one(q=frozen[n]):
            with record_function("decode"):
                kept.append(q())

        run = traced(one, ("decode",))["decode"]
        decode[n] = {"site": frozen[n].site.name, "shape": list(frozen[n].shape),
                     "dense_fp32_bytes": 4 * dense[n.removeprefix(name + ".")], **run}
        kept.clear()

    g = torch.Generator().manual_seed(seed + 1)
    row = torch.randn(1, tokens, config.hidden_size, generator=g).to(_DTYPES[dtype]).requires_grad_(True)

    def step():
        with record_function("forward"):
            loss = layer(row).float().pow(2).mean()
        with record_function("backward"):
            loss.backward()

    spans = traced(step, ("forward", "backward"))
    without_grad = [n for n in trained if holder.get_parameter(n).grad is None]
    if without_grad or row.grad is None:
        raise RuntimeError(f"the step left no gradient on {without_grad or 'the row'}: it did not measure a backward")
    stacked = sum(v for n, v in dense.items() if n in {h.removeprefix(name + ".") for h in held})
    weights = sum(dense.values())
    codes = _bytes(q.codes for q in frozen.values())
    signs = _bytes(q.signs for q in frozen.values() if hasattr(q, "signs"))
    standing = _bytes(holder.parameters()) + _bytes(holder.buffers())
    step_peak = spans["all"]["peak_bytes"]
    return {
        "release": release, "layer": name, "class": type(layer).__name__,
        "experts_implementation": config._experts_implementation, "layer_dtype": dtype, "decode_dtype": decode,
        "sizes": {"num_experts": config.num_experts, "release_num_experts": json.loads(
                      (onboard_cli.FIXTURES / release / "release_config.json").read_text(encoding="utf-8"))[
                      onboard.RELEASES[_wrapper(release)].text_config]["num_experts"],
                  "hidden_size": config.hidden_size, "moe_intermediate_size": config.moe_intermediate_size,
                  "experts_per_token": config.num_experts_per_tok, "tokens": tokens},
        "sites": here.describe(),
        "dense": {"weights": weights, "bf16_bytes": 2 * weights, "fp32_bytes": 4 * weights,
                  "held_weights": stacked, "held_bf16_bytes": 2 * stacked},
        "standing": {"bytes": standing, "codes_bytes": codes, "signs_bytes": signs,
                     "trained_bytes": _bytes(holder.get_parameter(n) for n in trained)},
        "decode": decode,
        "step": {"forward_peak_bytes": spans["forward"]["peak_bytes"],
                 "forward_kept_bytes": spans["forward"]["kept_bytes"],
                 "backward_peak_bytes": spans["backward"]["peak_bytes"],
                 "peak_bytes": step_peak, "kept_bytes": spans["all"]["kept_bytes"]},
        "total_peak_bytes": standing + step_peak,
        "peak_over_dense_bf16": (standing + step_peak) / (2 * weights),
        "bits_per_weight": vq.grid_bits(holder),
        "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin"
                                                                                         else 1024),
    }


def _wrapper(release: str) -> str:
    raw = json.loads((onboard_cli.FIXTURES / release / "release_config.json").read_text(encoding="utf-8"))
    return raw["architectures"][0]


def _gb(n: int) -> str:
    return f"{n / 2 ** 30:8.3f} GiB"


def _report(r: Mapping[str, Any]) -> str:
    s = r["sizes"]
    lines = [
        f"{r['release']}: one {r['class']} ({r['layer']}), experts by {r['experts_implementation']}, the layer in "
        f"{r['layer_dtype']}, its experts decoded in {r['decode_dtype']}",
        f"  {s['num_experts']} experts (the release has {s['release_num_experts']}), hidden {s['hidden_size']}, "
        f"expert width {s['moe_intermediate_size']}, {s['experts_per_token']} experts a token, {s['tokens']} tokens",
        f"  held at {r['bits_per_weight']:.3f} bits a weight: " + ", ".join(f"{p} -> {n}" for p, n in r["sites"].items()),
        f"  the layer dense in bf16          {_gb(r['dense']['bf16_bytes'])}   (its held experts {_gb(r['dense']['held_bf16_bytes'])})",
        f"  standing, between steps          {_gb(r['standing']['bytes'])}   (codes {_gb(r['standing']['codes_bytes'])}, "
        f"trained parts {_gb(r['standing']['trained_bytes'])})",
    ]
    for n, d in r["decode"].items():
        lines.append(f"  decode of {n.removeprefix(r['layer'] + '.')} {d['shape']}: dense fp32 {_gb(d['dense_fp32_bytes'])}, "
                     f"peak {_gb(d['peak_bytes'])}, kept for the backward {_gb(d['kept_bytes'])}")
    t = r["step"]
    lines += [
        f"  forward:  peak {_gb(t['forward_peak_bytes'])}, kept for the backward {_gb(t['forward_kept_bytes'])}",
        f"  backward: peak {_gb(t['backward_peak_bytes'])}",
        f"  the step's peak above standing   {_gb(t['peak_bytes'])}",
        f"  peak in all                      {_gb(r['total_peak_bytes'])}   = {r['peak_over_dense_bf16']:.2f} x the layer dense in bf16",
        f"  the process's peak RSS           {_gb(r['process_peak_rss_bytes'])}   (interpreter and libraries included)",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--release", default="qwen4-35b-a3b", choices=sorted(onboard_cli.SHRINK),
                    help="the release whose config gives the layer's sizes (a folder of kilearn/fixtures)")
    ap.add_argument("--experts", type=int, default=None,
                    help="measure a layer of this many experts in place of the release's count")
    ap.add_argument("--tokens", type=int, default=32, help="the length of the one row the step runs on")
    ap.add_argument("--record", type=Path, default=None,
                    help="a site map as vq.SiteMap.to_record() wrote it (JSON), in place of the default expert sites")
    ap.add_argument("--dtype", default="float32", choices=sorted(_DTYPES),
                    help="the layer's own dtype: its plain parameters, the row, and what a held weight is handed in")
    ap.add_argument("--decode", default="float32", choices=sorted(_DTYPES),
                    help="the dtype the held codebook parameters decode in (vq.decode_in)")
    ap.add_argument("--threads", type=int, default=None, help="torch's thread count; the bytes do not depend on it")
    ap.add_argument("--json", action="store_true", help="print the report as JSON")
    args = ap.parse_args(argv)
    if args.threads is not None:
        torch.set_num_threads(args.threads)
    sites = None
    if args.record is not None:
        sites = vq.SiteMap.from_record(json.loads(args.record.read_text(encoding="utf-8")))
    report = measure(args.release, sites=sites, experts=args.experts, tokens=args.tokens, dtype=args.dtype,
                     decode=args.decode)
    print(json.dumps(report, indent=1) if args.json else _report(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
