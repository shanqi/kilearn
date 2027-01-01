"""A trained two-bit student, written out for what reads it next.

    python -m kilearn.cli.w2_export plain --student <two-bit checkpoint> --out <directory>
    python -m kilearn.cli.w2_export packed --student <two-bit checkpoint> --out <directory>

`plain` writes the plain model that computes what the student computes: every two-bit linear replaced by one
nn.Linear whose weight is the hard weight taken back to the original input basis (kilearn/w2/convert.py, `to_plain`), and
every parameter the student holds on a frozen-code grid beside them by its decoded weight (`w2.vq.to_plain`). The
result is an ordinary kilearn checkpoint under `fp32` — config.json and model.safetensors with Hugging Face's
parameter names, like the 16-bit teacher's — so whatever converts or scores the teacher converts or scores it.

`--student` is a kilearn checkpoint, or a sharded run's gathered folder (a student version an on-policy stage's trainers
published, `w2_policy --rollouts`). `--serve bf16` writes, in place of a kilearn checkpoint, the folder a serving engine
loads (vLLM, or llama.cpp's converter): config.json and the weights in Hugging Face's layout in that dtype, with the
tokenizer's files from `--tokenizer`; it needs `--round bf16`, so that the folder holds exactly the model checked here.
`--on cuda` takes the rotation's float64 sums on the card (`w2.dense_weight`): seconds for a 27B, where the host takes
minutes.

The weights are written as they are, in fp32. `--round bf16` or `--round fp16` first rounds every weight to a
value of that format, so that a 16-bit file made from the checkpoint holds exactly the model that was checked
here; the report says what the rounding cost. It is not free: on a 9B student bf16 moved a token's
log-probability by 0.006 on average. FP16 keeps three more bits; a weight beyond its range is refused.
The report carries two gaps, each the largest difference in a token's log-probability on fixed probe rows (and
its mean beside it): `plain_gap`, the plain model in fp32 against the student under its fp32 contract — float
rounding in the inverse rotation, refused above `--tolerance` — and `rounded_gap`, the same after rounding.

`packed` writes the two-bit weights themselves (kilearn/w2/packed.py): codes, FP16 scales, signs, every other tensor,
and a manifest. Nothing is decided at export and nothing is lost: the file is read back before it is published
and every linear must decode to the student's hard weight to the bit. The format has no place for a frozen-code grid: a
student with one is refused. Unless `--no-reload` is given, the export
is then loaded as a model and must score the probe rows exactly as the student did.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch

from kilearn import checkpoint as ck
from kilearn import loop
from kilearn import manifest as mf
from kilearn import params as kp
from kilearn import signals as ks
from kilearn import w2
from kilearn.w2 import distill
from kilearn.w2 import packed as kpk
from kilearn.w2 import vq

__all__ = ["main"]


PROBE_ROWS, PROBE_POSITIONS = 4, 64
TOLERANCE = 1e-3  # nats, on one token's log-probability: fp32 rounding through a whole model, with room
ROUNDINGS = {"bf16": torch.bfloat16, "fp16": torch.float16}


def fp32_contract(precision: str) -> str:
    """The contract that computes with the exact two-bit weight in the same basis: the one a student is read under."""
    if kp.contract(precision).w2 is None:
        raise ValueError(f"{precision!r} is not a two-bit contract: there is nothing to export")
    return kp.sibling(precision, "fp32")


def probes(vocab_size: int, device) -> ks.Batch:
    ids = torch.randint(0, vocab_size, (PROBE_ROWS, PROBE_POSITIONS + 1), generator=torch.Generator().manual_seed(0))
    ids = ids.to(device)
    return ks.Batch(ids[:, :-1], ids[:, 1:], torch.ones(PROBE_ROWS, PROBE_POSITIONS, dtype=torch.bool, device=device))


TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja",
                   "generation_config.json", "vocab.json", "merges.txt", "tokenizer.model")


def _student(student: str | Path):
    """A kilearn checkpoint, or a gathered folder (a published student version), as the model and a manifest-like
    record: its precision, digest and lineage."""
    if (Path(student) / distill.GATHERED_FILE).exists():
        model, meta = distill.read_gathered(student)
        digest = mf.sha256_bytes((Path(student) / distill.GATHERED_FILE).read_bytes())
        return model, {"precision": meta["precision"], "digest": digest,
                       "lineage": {"parent": meta["parent"], "step": meta.get("step") or 0}}
    return ck.load(student)


def write_served(model, out: str | Path, dtype: str, tokenizer: str | Path | None) -> dict:
    """The folder a serving engine loads: config.json and the weights in Hugging Face's layout in `dtype`, and the
    tokenizer's files. Written beside its place and renamed into it; nothing is written over."""
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"{out} exists: an export does not write over a folder")
    part = out.with_name(out.name + ".part")
    if part.exists():
        shutil.rmtree(part)
    model.to(ROUNDINGS[dtype])
    model.config.torch_dtype = ROUNDINGS[dtype]
    model.save_pretrained(part, safe_serialization=True, max_shard_size="5GB")
    copied = []
    for name in TOKENIZER_FILES if tokenizer else ():
        if (Path(tokenizer) / name).exists():
            shutil.copy(Path(tokenizer) / name, part / name)
            copied.append(name)
    if tokenizer and "tokenizer.json" not in copied and "tokenizer.model" not in copied:
        raise ValueError(f"{tokenizer} holds no tokenizer.json or tokenizer.model")
    part.rename(out)
    return {"served_dtype": dtype, "tokenizer_files": copied,
            "weights_bytes": sum(f.stat().st_size for f in out.glob("*.safetensors"))}


@torch.no_grad()
def plain(student: str | Path, out: str | Path, *, round_to: str | None = None, tolerance: float = TOLERANCE,
          device: str = "cpu", on: str | None = None, serve: str | None = None, tokenizer: str | Path | None = None) -> dict:
    """Write the plain model equal to the student at `student` as a kilearn checkpoint at `out` (with `serve`, as the
    folder a serving engine loads: `write_served`); return the report. `round_to` is None, "bf16" or "fp16": the
    16-bit format every weight is rounded to a value of first."""
    if round_to is not None and round_to not in ROUNDINGS:
        raise ValueError(f"unknown rounding {round_to!r}; known: {sorted(ROUNDINGS)}")
    if serve is not None and serve != round_to:
        raise ValueError(f"a served folder in {serve} holds the model checked here only when the weights were rounded "
                         f"to {serve} first: give --round {serve}")
    model, manifest = _student(student)
    reading = fp32_contract(manifest["precision"])
    model.to(device).eval()
    batch = probes(model.config.vocab_size, device)
    before = loop.token_logprobs(model, batch, precision=reading)
    sites, held = w2.to_plain(model, on), vq.to_plain(model)
    apart = (loop.token_logprobs(model, batch, precision="fp32") - before).abs()
    plain_gap = float(apart.max())
    if not plain_gap <= tolerance:
        raise ValueError(f"the plain model is {plain_gap:.3g} nats from the student on a probe token (tolerance "
                         f"{tolerance:g}): the inverse rotation did not give back the student's function")
    report = {"student": str(student), "student_digest": manifest["digest"], "student_precision": manifest["precision"],
              "read_under": reading, "linears": len(sites), "frozen_code_parameters": len(held), "plain_gap": plain_gap,
              "plain_mean_gap": float(apart.mean()), "rounded_to": None, "rounded_gap": None,
              "rounded_mean_gap": None, "tensors_changed_by_rounding": None}
    if round_to is not None:
        changed = 0
        for name, parameter in model.named_parameters():
            rounded = parameter.to(ROUNDINGS[round_to]).to(parameter.dtype)
            if not bool(torch.isfinite(rounded).all()):
                raise ValueError(f"{name} holds a weight beyond the range of {round_to}: it cannot be stored in it")
            changed += int(not torch.equal(rounded, parameter))
            parameter.copy_(rounded)
        apart = (loop.token_logprobs(model, batch, precision="fp32") - before).abs()
        report.update(rounded_to=round_to, rounded_gap=float(apart.max()), rounded_mean_gap=float(apart.mean()),
                      tensors_changed_by_rounding=changed)
    if serve is not None:
        return {**report, "artifact": str(out), **write_served(model, out, serve, tokenizer)}
    lineage = manifest["lineage"]
    saved = ck.save(model, out, precision="fp32", parent=manifest["digest"], base=lineage.get("base"),
                    step=lineage.get("step") or 0, data_sha256=lineage.get("data_sha256"))
    return {**report, "artifact": str(out), "digest": saved["digest"]}


@torch.no_grad()
def packed(student: str | Path, out: str | Path, *, reload: bool = True, device: str = "cpu") -> dict:
    """Write the student at `student` as a packed export at `out`; return the report."""
    model, manifest = ck.load(student)
    reading = fp32_contract(manifest["precision"])
    model.eval()
    w2.fix_signs(model)  # a checkpoint saved while its signs trained goes out with the signs it had
    written = kpk.save(model, out, precision=reading, student=manifest)
    payload = written["files"][kpk.WEIGHTS_FILE]["bytes"]
    count = lambda table: sum(e["out_features"] * e["in_features"] for e in written["linears"].values() if e["table"] is table)
    report = {"student": str(student), "student_digest": manifest["digest"], "read_under": reading,
              "artifact": str(out), "digest": written["digest"], "linears": sum(not e["table"] for e in written["linears"].values()),
              "two_bit_weights": count(False), "table_weights": count(True), "bytes": payload, "reloaded": False}
    if reload:
        batch = probes(model.config.vocab_size, device)
        before = loop.token_logprobs(model.to(device), batch, precision=reading)
        del model  # one model in memory at a time
        again, _ = kpk.load(out)
        if not torch.equal(loop.token_logprobs(again.to(device).eval(), batch, precision=reading), before):
            raise ValueError(f"the packed export at {out} does not score the probe rows as the student does")
        report["reloaded"] = True
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = ap.add_subparsers(dest="command", required=True)
    p = commands.add_parser("plain", help="the equal plain model, as a kilearn checkpoint in Hugging Face's layout")
    p.add_argument("--student", required=True,
                   help="a kilearn checkpoint saved under a two-bit contract, or a gathered folder (a published version)")
    p.add_argument("--out", required=True)
    p.add_argument("--serve", choices=sorted(ROUNDINGS), default=None,
                   help="write the folder a serving engine loads, in this dtype (needs --round of the same)")
    p.add_argument("--tokenizer", default=None, help="with --serve: a folder whose tokenizer files go with the weights")
    p.add_argument("--on", default=None, help="where the rotation's float64 sums are taken (default the host): cuda")
    p.add_argument("--round", choices=sorted(ROUNDINGS), default=None, dest="round_to",
                   help="round every weight to a value of this 16-bit format first, and report what it cost")
    p.add_argument("--keep-fp32", action="store_true", help="write the weights unrounded: the default, kept as a flag")
    p.add_argument("--tolerance", type=float, default=TOLERANCE)
    p.add_argument("--device", default="cpu")
    k = commands.add_parser("packed", help="codes, FP16 scales, signs and a manifest: the two-bit weights themselves")
    k.add_argument("--student", required=True, help="a kilearn checkpoint saved under a two-bit contract")
    k.add_argument("--out", required=True)
    k.add_argument("--no-reload", action="store_true", help="skip loading the export as a model and scoring it")
    k.add_argument("--device", default="cpu")
    args = ap.parse_args()
    if args.command == "packed":
        print(json.dumps(packed(args.student, args.out, reload=not args.no_reload, device=args.device), sort_keys=True))
    if args.command == "plain":
        if args.keep_fp32 and args.round_to:
            ap.error("--keep-fp32 writes the weights unrounded; it does not go with --round")
        print(json.dumps(plain(args.student, args.out, round_to=args.round_to, tolerance=args.tolerance,
                               device=args.device, on=args.on, serve=args.serve, tokenizer=args.tokenizer), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
