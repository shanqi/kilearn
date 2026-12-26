"""The two-bit distillation commands: the teacher's targets for a rows file, the teacher's confidence on them, the
offsets probe on a checkpoint, and the checkpoint of a sharded run assembled from its gathered state.

    python -m kilearn.cli.w2_pilot teacher --teacher <artifact> --rows train.safetensors --out train.teacher.safetensors
    python -m kilearn.cli.w2_pilot teacher-confidence --teacher <artifact> --rows train.safetensors \\
        --targets train.teacher.safetensors
    python -m kilearn.cli.w2_pilot probe-offsets --student <checkpoint> --teacher <artifact> --rows held.safetensors \\
        --targets held.teacher.safetensors
    python -m kilearn.cli.w2_pilot assemble --gathered <folder a sharded run wrote> --out <artifact>

The teacher is a kilearn checkpoint of the 16-bit model. Token rows are a safetensors file with one tensor,
`input_ids` [N, L]: position t of a row reads its first t + 1 tokens and predicts the next, and every position
counts. `teacher` takes the teacher's targets for a rows file once (its top-K IDs, their log-probabilities and the
tail, kilearn/teacher.py); a run is then trained and scored against the stored targets, with no teacher on the card.

What the commands are made of is kilearn.w2.distill; a study's own arms and run driver are a program built on it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from kilearn import checkpoint as ck
from kilearn import mesh as kmesh
from kilearn import params as kp
from kilearn import teacher as kt

from kilearn.w2 import distill

__all__ = ["main"]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    commands = parser.add_subparsers(dest="command", required=True)
    t = commands.add_parser("teacher", help="take the teacher's targets for a rows file")
    t.add_argument("--teacher", required=True)
    t.add_argument("--rows", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--k", type=int, default=128)
    t.add_argument("--temperature", type=float, default=1.0)
    t.add_argument("--batch-rows", type=int, default=8)
    t.add_argument("--device", default="cpu")
    c = commands.add_parser("teacher-confidence", help="the teacher's mean probability of the next token on a rows file "
                            "(BitDistiller's γ), from its stored targets: the reverse share of a confidence-weighted KL")
    c.add_argument("--teacher", required=True, help="the 16-bit teacher artifact the targets were taken from")
    c.add_argument("--rows", required=True)
    c.add_argument("--targets", required=True)
    c.add_argument("--batch-rows", type=int, default=64)
    c.add_argument("--out", default=None, help="also write the result here, as JSON")
    o = commands.add_parser("probe-offsets", help="measure the group minimums' pull against noise on a checkpoint, without training")
    o.add_argument("--student", required=True, help="a checkpoint on a grid with group offsets")
    o.add_argument("--teacher", required=True, help="the 16-bit teacher artifact the targets were taken from")
    o.add_argument("--rows", required=True)
    o.add_argument("--targets", required=True)
    o.add_argument("--k", type=int, default=64, help="batches in each of the two disjoint sets")
    o.add_argument("--batch-rows", type=int, default=8)
    o.add_argument("--seed", type=int, default=0, help="the order rows are drawn in, as a run with this seed draws them")
    o.add_argument("--lam", type=float, default=0.8)
    o.add_argument("--temperature", type=float, default=1.0)
    o.add_argument("--device", default="cpu")
    o.add_argument("--out", default=None, help="also write the result here, as JSON")
    o.add_argument("--compute", choices=("fp32", "bf16"), default=None,
                   help="pass under the checkpoint's contract of this compute dtype (as a run's --compute); default: as saved")
    o.add_argument("--mesh", action="store_true",
                   help="one rank of a sharded probe (RANK, WORLD_SIZE, MASTER_ADDR, MASTER_PORT in the environment): "
                        "--batch-rows is each rank's rows of a batch")
    a = commands.add_parser("assemble", help="make the checkpoint of a sharded run from its gathered state")
    a.add_argument("--gathered", required=True, help="the folder a sharded run's --save wrote")
    a.add_argument("--out", required=True)
    a.add_argument("--unrecorded", action="store_true",
                   help="read a gathered folder whose record has no tensor entries (the first sharded runs'), unchecked")
    args = parser.parse_args(argv)
    if args.command == "assemble":
        print(json.dumps(distill.assemble(args.gathered, args.out, unrecorded=args.unrecorded), sort_keys=True))
    elif args.command == "probe-offsets":
        model, manifest = ck.load_as_saved(args.student)
        precision = manifest["precision"] if args.compute is None else kp.sibling(manifest["precision"], args.compute)
        rows = distill.read_rows(args.rows)
        digest = ck.verify(args.teacher, mode="header")["digest"]
        mesh = None
        if args.mesh:  # the same command on every rank; ranks probing different things would average their gradients
            mesh = kmesh.join(args.device)
            asked = json.dumps({"k": args.k, "batch_rows": args.batch_rows, "seed": args.seed, "lam": args.lam,
                                "temperature": args.temperature, "precision": precision, "student": manifest["digest"],
                                "rows": kt.tokens_sha256(rows)}, sort_keys=True)
            if len(set(kmesh.gather(asked, mesh))) != 1:
                raise ValueError("the ranks were started as different probes: settings, checkpoint or rows differ")
            model.to(args.device)
            kmesh.shard(model, model.model.layers, mesh)
        with kt.Stored(args.targets, rows=rows, teacher_digest=digest) as targets:
            if targets.temperature != args.temperature:
                raise ValueError(f"the stored targets are at temperature {targets.temperature}; the probe asks {args.temperature}")
            result = distill.probe_offsets(model, precision, rows, targets, k=args.k, batch_rows=args.batch_rows,
                                           seed=args.seed, lam=args.lam, temperature=args.temperature,
                                           device=args.device, mesh=mesh)
        result["student"] = str(args.student)
        if mesh is None or kmesh.rank(mesh) == 0:  # every rank holds the same reduced numbers; one writes them
            if args.out:
                Path(args.out).write_text(json.dumps(result, indent=1, sort_keys=True) + "\n", encoding="utf-8")
            print(json.dumps(result, sort_keys=True))
        if mesh is not None:
            kmesh.leave()
    elif args.command == "teacher-confidence":
        result = distill.confidence(args.teacher, args.rows, args.targets, batch_rows=args.batch_rows)
        if args.out:
            distill.refuse_existing(args.out)
            Path(args.out).write_text(json.dumps(result, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(result, sort_keys=True))
    elif args.command == "teacher":
        print(json.dumps(distill.take_targets(args.teacher, args.rows, args.out, k=args.k, temperature=args.temperature,
                                              batch_rows=args.batch_rows, device=args.device), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
