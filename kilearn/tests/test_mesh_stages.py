"""T0: the stages after distillation on a mesh of two ranks on this machine, each against the one-process run on the
same rows. The stages' own behaviour is tested in test_w2_sft.py and test_w2_policy.py; here only that sharding a
stage does not change it."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from kilearn import checkpoint as ck
from kilearn import loop
from kilearn import model as km
from kilearn import params as kp
from kilearn import signals as ks
from kilearn import teacher as kt
from kilearn import testing
from kilearn import w2
from kilearn.w2 import distill
from kilearn.w2 import policy
from kilearn.w2 import sft
from kilearn.testing import tiny_config, two_bit_start

pytestmark = pytest.mark.t0

RANKS = 2
PARTS = ("thinking_off", "thinking_on")
PAD = 255


def _chat(root, name, n, seed, teacher, width=17):
    """Random chat rows with their mask and targets: a prompt of 2 to 6 tokens, an answer to the row's end (9 to 17
    tokens), padding after it. Rows carry their loss on different numbers of tokens."""
    g = torch.Generator().manual_seed(seed)
    rows = torch.randint(0, PAD, (n, width), generator=g)
    length, prompt = torch.randint(9, width + 1, (n,), generator=g), torch.randint(2, 7, (n,), generator=g)
    at = torch.arange(width)[None, :]
    rows[at >= length[:, None]] = PAD
    paths = {"rows": root / f"{name}.safetensors", "mask": root / f"{name}.mask.safetensors",
             "targets": root / f"{name}.teacher.safetensors"}
    save_file({"input_ids": rows.int()}, str(paths["rows"]))
    sft.write_mask(paths["mask"], rows, (at >= prompt[:, None]) & (at < length[:, None]), length, torch.arange(n) % 2, PARTS)
    distill.take_targets(teacher, paths["rows"], paths["targets"], k=32)
    return paths


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    root = tmp_path_factory.mktemp("stages")
    model = km.build(tiny_config(), seed=0)  # a 16-bit teacher trained a little, so its distributions are not flat
    rows = torch.randint(0, 256, (16, 17), generator=torch.Generator().manual_seed(7))
    loop.train(model, kp.Full(), iter(lambda: kt.rows_batch(rows), None), [ks.CrossEntropy()], "fp32", steps=30,
               optimizer=torch.optim.AdamW(model.parameters(), lr=3e-3))
    ck.save(model, root / "teacher", precision="fp32")
    two_bit_start(root / "teacher", root / "student")
    plain = root / "plain.safetensors"
    save_file({"input_ids": torch.randint(0, 256, (8, 17), generator=torch.Generator().manual_seed(3)).int()}, str(plain))
    distill.take_targets(root / "teacher", plain, root / "plain.teacher.safetensors", k=32)
    return {"teacher": root / "teacher", "student": root / "student", "train": _chat(root, "train", 32, 1, root / "teacher"),
            "held": _chat(root, "held", 9, 2, root / "teacher"), "plain": (plain, root / "plain.teacher.safetensors")}


def _evals(path):
    return [r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines()) if r["event"] == "eval"]


@pytest.mark.parametrize("extra", [{}, {"lr_rotation": 0.05}, {"lr_rotation": 0.05, "student": "turned"}],
                         ids=["fixed-rotation", "trained-rotation", "trained-on-from-a-stored-rotation"])
def test_sft_sharded_across_two_ranks_is_the_one_process_run(files, tmp_path, extra):
    """Chat rows whose loss is on the assistant's tokens alone, so the two ranks' parts of a step weigh differently
    and each is given the step's total: two ranks, each one pass of 4 rows a step, against one process with two
    passes of 4. Same 8 rows a step, same gradient, same optimizer. The held-out chat set has 9 rows, which the
    ranks do not share equally: a row's sums are taken over the ranks, and every part's reading must agree. The
    plain rows are read as the pilot reads them. Tolerance: 5e-4 on a stored tensor after four and eight steps at
    these rates, 1e-4 relative on a reading. With a rotation trained, the first reading is held to that, and the
    rest to what holds whatever the CPU rounds (below)."""
    train, held = files["train"], files["held"]
    extra = dict(extra)
    if extra.pop("student", None):
        # The student of an earlier stage that trained its rotation: its linears carry stored angles, which this
        # stage trains on from. The gathered model then holds both kinds, and `assemble` must read both.
        earlier = sft.train(argparse.Namespace(
            student=str(files["student"]), rows=str(train["rows"]), mask=str(train["mask"]), targets=str(train["targets"]),
            held_out=[], plain_held_out=None, plain_rows=0, steps=4, eval_every=4, batch_rows=8, micro_batches=1, fused=False,
            compute="fp32", lr_floor=0.0, lr_rotation=0.05, rotation="basis", lam=0.5, temperature=1.0, lr_latent=1e-3,
            lr_scale=1e-2, warmup=0.1, max_grad_norm=None, seed=1, device="cpu", mesh=False,
            log=str(tmp_path / "earlier.jsonl"), save=str(tmp_path / "turned")))
        assert next(r for r in earlier if r["event"] == "saved")["rotations_stored"] > 0
        files = {**files, "student": tmp_path / "turned"}
    common = dict(student=str(files["student"]), rows=str(train["rows"]), mask=str(train["mask"]), targets=str(train["targets"]),
                  steps=8, eval_every=4, batch_rows=4, lam=0.5, temperature=1.0, lr_latent=1e-3, lr_scale=1e-2, warmup=0.1,
                  seed=0, device="cpu", **extra)
    alone = sft.train(argparse.Namespace(
        **{**dict(plain_rows=0, fused=False, compute="fp32", lr_floor=0.0, lr_rotation=None, rotation="basis", max_grad_norm=None,
                  mesh=False), **common,
           "held_out": [["chat", str(held["rows"]), str(held["mask"]), str(held["targets"])]],
           "plain_held_out": [str(files["plain"][0]), str(files["plain"][1])], "micro_batches": RANKS,
           "log": str(tmp_path / "alone.jsonl"), "save": str(tmp_path / "alone"), "save_at": [4]}))
    # With the rotation fixed the sharded run also recomputes its layers in the backward pass (--recompute): the
    # same gradients, so it is held to the same one-process run, which does not. (With a trained rotation the two
    # together came to 1.02e-5 in one case; the option is tested there in one process.)
    command = [sys.executable, "-m", "kilearn.cli.w2_sft", "train", "--mesh", "--micro-batches", "1", "--save-at", "4", *([] if extra else ["--recompute"]),
               "--held-out", "chat", held["rows"], held["mask"], held["targets"], "--plain-held-out", *files["plain"],
               "--log", tmp_path / "mesh.jsonl", "--save", tmp_path / "mesh"]
    for name, value in common.items():
        command += [f"--{name.replace('_', '-')}", value]
    results = testing.ranks(command, RANKS)
    assert [code for code, _, _ in results] == [0] * RANKS, results
    began = json.loads((tmp_path / "mesh.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert began["ranks"] == RANKS and began["rows_per_step"] == alone[0]["rows_per_step"] == 8
    assert (began.get("layers_recomputed", 0) > 0) == (not extra) and "layers_recomputed" not in alone[0]
    sharded, reference = _evals(tmp_path / "mesh.jsonl"), [r for r in alone if r["event"] == "eval"]
    assert len(sharded) == len(reference) == 3
    # A trained rotation turns at every step and rounds every weight again, so a code at a threshold can fall the
    # other way in one run and not in the other: on some CI CPU models a reading after it is 0.2% apart. The step's
    # totals are shared out alike in both cases, and the fixed rotation holds that to the one process's numbers
    # (ranks dividing by their own totals leave a reading 1.5% to 3.5% apart there). With a rotation trained the
    # run is held to its first reading, before anything turned, and then to what holds whatever is rounded: the
    # same rows and tokens at every reading, the rotation trained, the last reading within 5%, the student assembled.
    turning = "lr_rotation" in extra
    for a, b in zip(sharded, reference):
        assert a["trained_tokens"] == b["trained_tokens"] and a["positions"] == b["positions"]
        chat_a, chat_b = a["held_out"]["chat"], b["held_out"]["chat"]
        assert chat_a["tokens"] == chat_b["tokens"] and chat_a["per_row"]["tokens"] == chat_b["per_row"]["tokens"]
        for part in [chat_a, *chat_a["parts"].values()], [chat_b, *chat_b["parts"].values()]:
            assert len(part) == 3
        if turning and b["step"]:
            continue
        for name in ("train_kl", "train_ce"):
            if b[name] is not None:
                assert a[name] == pytest.approx(b[name], rel=1e-5)
        for x, y in zip([chat_a, *chat_a["parts"].values()], [chat_b, *chat_b["parts"].values()]):
            assert x["kl"] == pytest.approx(y["kl"], rel=1e-4) and x["ce"] == pytest.approx(y["ce"], rel=1e-4)
            assert x["kl_se"] == pytest.approx(y["kl_se"], rel=1e-3)
        assert a["held_out"]["plain"]["held_out_kl"] == pytest.approx(b["held_out"]["plain"]["held_out_kl"], rel=1e-4)
        for name in ("codes_changed", "codes_flipped_back"):  # read by rank 0 in the reading's forwards
            assert (a[name] is None) == (b[name] is None), name
            if b[name] is not None:
                assert a[name] == pytest.approx(b[name], abs=2e-4), name
        if extra:
            assert a["rotation_largest_angle"] == pytest.approx(b["rotation_largest_angle"], rel=1e-3, abs=1e-9)
    if turning:
        a, b = sharded[-1], reference[-1]
        assert a["held_out"]["chat"]["kl"] == pytest.approx(b["held_out"]["chat"]["kl"], rel=0.05)
        assert a["held_out"]["plain"]["held_out_kl"] == pytest.approx(b["held_out"]["plain"]["held_out_kl"], rel=0.05)
        assert a["rotation_largest_angle"] > 0 and b["rotation_largest_angle"] > 0
    assert reference[-1]["held_out"]["chat"]["kl"] != reference[0]["held_out"]["chat"]["kl"]  # it trained
    # --save-at 4: the student after four steps, kept beside the result as a gathered model by both runs, the
    # same student in both, and not the run's last (a trained rotation is still angles in it: the run went on).
    kept = [r for r in alone if r["event"] == "kept"]
    assert [r["step"] for r in kept] == [4] and kept[0]["trained_tokens"] == reference[1]["trained_tokens"]
    halfway = {name: load_file(str(tmp_path / f"{name}-step-4" / distill.GATHERED_WEIGHTS)) for name in ("alone", "mesh")}
    assert halfway["alone"].keys() == halfway["mesh"].keys()
    # A stored tensor matches the one process to the rounding of the processes' own CPU kernels: 3e-8 on a Mac, and up
    # to 4.3e-5 on one CI CPU model (AMD EPYC 7763). Ranks that each divide by their own total instead of the step's
    # leave the weights 0.06 apart after four steps (0.33 with a trained rotation), and the readings above fail first.
    assert turning or max(float((halfway["alone"][n].double() - halfway["mesh"][n].double()).abs().max())
                          for n in halfway["alone"]) <= 5e-4  # the line the run is held to at its end
    trained = set(json.loads((tmp_path / "mesh-step-4" / distill.GATHERED_FILE).read_text(encoding="utf-8"))["trainable"])
    assert any(name.endswith(tuple(w2.ANGLES.values())) for name in trained) == ("lr_rotation" in extra)
    distill.assemble(tmp_path / "mesh-step-4", tmp_path / "mesh-step-4-checkpoint")
    made = distill.assemble(tmp_path / "mesh", tmp_path / "mesh-checkpoint")
    at_four, last = (load_file(str(tmp_path / name / ck.WEIGHTS_FILE)) for name in ("mesh-step-4-checkpoint", "mesh-checkpoint"))
    assert any(not torch.equal(at_four[n], last[n]) for n in last)
    got, want = load_file(str(tmp_path / "mesh-checkpoint" / ck.WEIGHTS_FILE)), load_file(str(tmp_path / "alone" / ck.WEIGHTS_FILE))
    assert got.keys() == want.keys() and (not extra or made["rotations_stored"] > 0)
    distance = max(float((got[n].double() - want[n].double()).abs().max()) for n in want)
    print("largest difference of a stored tensor, sharded against one process:", distance)
    assert turning or distance <= 5e-4


@pytest.mark.parametrize("extra", [[], ["--lr-rotation", "0.05"]], ids=["plain", "rotation"])
def test_a_sharded_sft_run_goes_on_from_its_checkpoint(files, tmp_path, extra):
    """--checkpoint-every on a sharded SFT run: the gathered model with each rank's part of the optimizer, right
    after a log line. A run started again from one (--resume, no --student) logs the lines the unbroken run logged
    after it and ends with its model, with the rotation still training where it was; it keeps the students on the
    way that come after the checkpoint and does not trip over the ones before. Refused: other settings, a
    --student beside --resume, and checkpoints of a run that is not sharded."""
    import shutil
    train, held = files["train"], files["held"]

    def command(log, save, ck_dir, *more):
        return [sys.executable, "-m", "kilearn.cli.w2_sft", "train", "--mesh", "--rows", train["rows"], "--mask", train["mask"],
                "--targets", train["targets"], "--held-out", "chat", held["rows"], held["mask"], held["targets"],
                "--steps", "12", "--eval-every", "4", "--batch-rows", "4", "--micro-batches", "1", "--lam", "0.5",
                "--lr-latent", "1e-3", "--lr-scale", "1e-2", "--warmup", "0.1", "--seed", "0", "--device", "cpu",
                "--checkpoint", ck_dir, "--checkpoint-every", "4", "--checkpoints-kept", "3", "--save-at", "8",
                "--log", log, "--save", save, *extra, *more]

    results = testing.ranks(command(tmp_path / "whole.jsonl", tmp_path / "whole", tmp_path / "ck", "--student", files["student"]), RANKS)
    assert [code for code, _, _ in results] == [0] * RANKS, results
    lines = [json.loads(line) for line in (tmp_path / "whole.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["step"] for r in lines if r["event"] == "checkpoint"] == [4, 8]
    assert sorted(p.name for p in (tmp_path / "ck").iterdir()) == ["step-4", "step-8"]
    record = json.loads((tmp_path / "ck" / "step-4" / distill.GATHERED_FILE).read_text(encoding="utf-8"))
    assert record["stage"] == "sft" and record["ranks"] == RANKS and len(record["optimizers"]) == RANKS
    shutil.copytree(tmp_path / "ck" / "step-4", tmp_path / "on-ck" / "step-4")
    results = testing.ranks(command(tmp_path / "on.jsonl", tmp_path / "on", tmp_path / "on-ck", "--resume", tmp_path / "on-ck" / "step-4"), RANKS)
    assert [code for code, _, _ in results] == [0] * RANKS, results
    went_on = [json.loads(line) for line in (tmp_path / "on.jsonl").read_text(encoding="utf-8").splitlines()]
    assert went_on[0]["event"] == "resume" or went_on[1]["event"] == "resume"
    whole, on = [r for r in lines if r["event"] == "eval"], [r for r in went_on if r["event"] == "eval"]
    assert [r["step"] for r in on] == [8, 12] and [r["step"] for r in whole] == [0, 4, 8, 12]
    for a, b in zip(on, whole[2:]):
        assert a["trained_tokens"] == b["trained_tokens"] and a["positions"] == b["positions"]
        assert a["positions_with_padding"] == b["positions_with_padding"]
        assert a["held_out"]["chat"]["kl"] == pytest.approx(b["held_out"]["chat"]["kl"], rel=1e-6)
        assert a["train_kl"] == pytest.approx(b["train_kl"], rel=1e-6)
    ended, unbroken = (load_file(str(tmp_path / name / distill.GATHERED_WEIGHTS)) for name in ("on", "whole"))
    assert ended.keys() == unbroken.keys()
    assert max(float((ended[name].double() - unbroken[name].double()).abs().max()) for name in ended) < 1e-6
    assert record["rotation"] == ("basis" if extra else None)  # a training rotation is checkpointed as training
    assert (tmp_path / "on-step-8").exists() and [r["step"] for r in went_on if r["event"] == "kept"] == [8]
    for more, said in ((["--resume", tmp_path / "on-ck" / "step-4", "--seed", "1"], "written by a run with other settings"),
                       (["--resume", tmp_path / "on-ck" / "step-4", "--student", files["student"]], "takes no --student")):
        results = testing.ranks(command(tmp_path / "x.jsonl", tmp_path / "x", tmp_path / "x-ck", *more), RANKS)
        assert all(code != 0 and said in err for code, _, err in results), results
    with pytest.raises(ValueError, match="are a sharded run's"):
        sft.train(argparse.Namespace(
            student=str(files["student"]), rows=str(train["rows"]), mask=str(train["mask"]), targets=str(train["targets"]),
            held_out=[], plain_held_out=None, plain_rows=0, steps=4, eval_every=4, batch_rows=8, micro_batches=1, fused=False,
            compute="fp32", lr_floor=0.0, lr_rotation=None, rotation="basis", lam=0.5, temperature=1.0, lr_latent=1e-3,
            lr_scale=1e-2, warmup=0.1, max_grad_norm=None, seed=1, device="cpu", mesh=False, log=str(tmp_path / "y.jsonl"),
            save=None, checkpoint=str(tmp_path / "y-ck"), checkpoint_every=4))


def test_sft_ranks_started_differently_refuse_together(files, tmp_path):
    """The ranks compare what they were started with, as the pilot's do: here one rank is given another seed."""
    train = files["train"]
    command = [sys.executable, "-m", "kilearn.cli.w2_sft", "train", "--mesh", "--student", files["student"], "--rows", train["rows"],
               "--mask", train["mask"], "--targets", train["targets"], "--steps", "4", "--batch-rows", "4", "--device", "cpu",
               "--log", tmp_path / "log.jsonl"]
    import os
    results = []
    # the launcher gives every rank one command: the differing seed comes from the environment of one of them
    script = ("import os, sys; from kilearn.cli import w2_sft; "
              "sys.exit(w2_sft.main(sys.argv[1:] + ['--seed', os.environ['RANK']]))")
    results = testing.ranks([sys.executable, "-c", script, *command[3:]], RANKS)
    assert all(code != 0 for code, _, _ in results)
    assert all("they differ in ['seed']" in err for _, _, err in results), results
    assert not (tmp_path / "log.jsonl").exists()



def test_a_sharded_run_of_two_sets_is_the_one_process_run_and_goes_on_from_its_checkpoint(files, tmp_path):
    """A schedule of two sets on two ranks: the training rows, and the same rows in a file 8 tokens wider with its
    own targets, every other step, each set in its own passes (rows 4 x 1 pass and 2 x 2 passes a rank). Against one
    process reading the same steps in 4 x 2 and 2 x 4: the same counts, the readings within 1e-4. A checkpoint of it
    goes on to the unbroken run's lines and model, and is refused to a run with another schedule."""
    train, held = files["train"], files["held"]
    chat = sft.read_chat(train["rows"], train["mask"])
    n, width = chat.rows.shape
    rows = torch.cat([chat.rows, torch.full((n, 8), PAD, dtype=chat.rows.dtype)], 1)
    wide = {"rows": tmp_path / "wide.safetensors", "mask": tmp_path / "wide.mask.safetensors",
            "targets": tmp_path / "wide.teacher.safetensors"}
    save_file({"input_ids": rows.int()}, str(wide["rows"]))
    sft.write_mask(wide["mask"], rows, torch.cat([chat.trained, torch.zeros(n, 8, dtype=torch.bool)], 1), chat.length,
                   chat.part, chat.parts)
    distill.take_targets(files["teacher"], wide["rows"], wide["targets"], k=32)
    steps = [sft.epoch_order(chat.length, 8, 0, epoch)[at:at + 8] for epoch in range(3) for at in range(0, 32, 8)]
    plan = tmp_path / "plan.safetensors"
    sft.write_schedule(plan, [sft.MAIN, "wide"], [(i % 2, s) for i, s in enumerate(steps)])
    common = dict(student=str(files["student"]), rows=str(train["rows"]), mask=str(train["mask"]), targets=str(train["targets"]),
                  steps=12, eval_every=4, batch_rows=4, lam=0.5, temperature=1.0, lr_latent=1e-3, lr_scale=1e-2, warmup=0.1,
                  seed=0, device="cpu", schedule=str(plan))
    alone = sft.train(argparse.Namespace(
        **common, plain_rows=0, fused=False, compute="fp32", lr_floor=0.0, lr_rotation=None, rotation="basis", max_grad_norm=None,
        mesh=False, held_out=[["chat", str(held["rows"]), str(held["mask"]), str(held["targets"])]], plain_held_out=None,
        micro_batches=2, set=[["wide", str(wide["rows"]), str(wide["mask"]), str(wide["targets"]), "2", "4"]],
        log=str(tmp_path / "alone.jsonl"), save=str(tmp_path / "alone")))

    def command(log, save, ck_dir, *more):
        out = [sys.executable, "-m", "kilearn.cli.w2_sft", "train", "--mesh", "--micro-batches", "1",
               "--set", "wide", wide["rows"], wide["mask"], wide["targets"], "2", "2",
               "--held-out", "chat", held["rows"], held["mask"], held["targets"], "--checkpoint", ck_dir,
               "--checkpoint-every", "4", "--checkpoints-kept", "3", "--log", log, "--save", save, *more]
        for name, value in common.items():
            if name != "student" and not (name == "schedule" and "--schedule" in map(str, more)):
                out += [f"--{name.replace('_', '-')}", value]
        return out

    results = testing.ranks(command(tmp_path / "mesh.jsonl", tmp_path / "mesh", tmp_path / "ck", "--student", files["student"]), RANKS)
    assert [code for code, _, _ in results] == [0] * RANKS, results
    lines = [json.loads(line) for line in (tmp_path / "mesh.jsonl").read_text(encoding="utf-8").splitlines()]
    assert lines[0]["sets"]["wide"]["micro_batches"] == 2 and lines[0]["schedule"] == alone[0]["schedule"]
    sharded, reference = _evals(tmp_path / "mesh.jsonl"), [r for r in alone if r["event"] == "eval"]
    assert [r["step"] for r in sharded] == [r["step"] for r in reference] == [0, 4, 8, 12]
    for a, b in zip(sharded, reference):
        assert a["trained_tokens"] == b["trained_tokens"] and a["positions"] == b["positions"]
        assert a["steps_main"] == b["steps_main"] and a["steps_wide"] == b["steps_wide"]
        assert a["held_out"]["chat"]["kl"] == pytest.approx(b["held_out"]["chat"]["kl"], rel=1e-4)
        assert b["train_kl"] is None or a["train_kl"] == pytest.approx(b["train_kl"], rel=1e-5)
    assert reference[-1]["held_out"]["chat"]["kl"] != reference[0]["held_out"]["chat"]["kl"]  # it trained
    import shutil
    shutil.copytree(tmp_path / "ck" / "step-4", tmp_path / "on-ck" / "step-4")
    results = testing.ranks(command(tmp_path / "on.jsonl", tmp_path / "on", tmp_path / "on-ck", "--resume", tmp_path / "on-ck" / "step-4"), RANKS)
    assert [code for code, _, _ in results] == [0] * RANKS, results
    went_on = _evals(tmp_path / "on.jsonl")
    assert [r["step"] for r in went_on] == [8, 12]
    for a, b in zip(went_on, sharded[2:]):
        assert a["trained_tokens"] == b["trained_tokens"] and a["steps_wide"] == b["steps_wide"]
        assert a["held_out"]["chat"]["kl"] == pytest.approx(b["held_out"]["chat"]["kl"], rel=1e-6)
    ended, unbroken = (load_file(str(tmp_path / name / distill.GATHERED_WEIGHTS)) for name in ("on", "mesh"))
    assert max(float((ended[name].double() - unbroken[name].double()).abs().max()) for name in ended) < 1e-6
    other = tmp_path / "other.safetensors"
    sft.write_schedule(other, [sft.MAIN, "wide"], [(i % 2, s) for i, s in enumerate(steps[::-1])])
    results = testing.ranks(command(tmp_path / "x.jsonl", tmp_path / "x", tmp_path / "x-ck", "--resume",
                                    tmp_path / "on-ck" / "step-4", "--schedule", other), RANKS)
    assert all(code != 0 and "written by a run with other settings" in err and "schedule" in err for code, _, err in results), results

# --- the stages that train on the student's own text: writers and trainers -------------------------------------------

EOS = 7


def _prompts(path, n, seed, answers=False):
    g = torch.Generator().manual_seed(seed)
    tensors = {"input_ids": torch.randint(8, 255, (n, 6), generator=g).int(), "length": torch.randint(3, 7, (n,), generator=g).int()}
    if answers:  # one accepted answer a prompt: a token the student writes about once in thirty, then the end
        tensors["answers"] = torch.randint(8, 16, (n, 1, 1), generator=g).int()
    save_file(tensors, str(path))
    return path


@pytest.fixture(scope="module")
def written(files, tmp_path_factory):
    root = tmp_path_factory.mktemp("written")
    distil = root / "distil.safetensors"  # plain rows to distil on beside the written ones, with the teacher's targets
    save_file({"input_ids": torch.randint(0, 256, (24, 17), generator=torch.Generator().manual_seed(5)).int()}, str(distil))
    distill.take_targets(files["teacher"], distil, root / "distil.teacher.safetensors", k=32)
    return {**files, "distil": [str(distil), str(root / "distil.teacher.safetensors")],
            "prompts": _prompts(root / "prompts.safetensors", 32, 1), "held_prompts": _prompts(root / "held.safetensors", 8, 2),
            "keyed": _prompts(root / "keyed.safetensors", 32, 3, answers=True),
            "held_keyed": _prompts(root / "held-keyed.safetensors", 8, 4, answers=True)}


def _policy(files, stage, log, **changes):
    keyed = stage == "rl"
    values = dict(stage=stage, student=str(files["student"]), teacher=str(files["teacher"]),
                  prompts=str(files["keyed" if keyed else "prompts"]), held_out=str(files["held_keyed" if keyed else "held_prompts"]),
                  log=str(log), plain_held_out=[str(files["plain"][0]), str(files["plain"][1])], plain_rows=0, steps=6,
                  eval_every=2, eval_prompts=4, eval_samples=2, prompts_per_step=4, samples=4, pass_rows=4, max_new_tokens=6,
                  max_prompt_tokens=0, eos=EOS, compute="fp32", lr_floor=0.0, lr_rotation=None, rotation="basis", coef=1.0,
                  anchor=0.0, k=32, temperature=1.0, shuffle_rewards=False, check_update=False, fused=False, lr_latent=1e-3,
                  stop_loops=False, distil=None, distil_rows=0, distil_weight=1.0, lag=0, prune=False, recompute=0,
                  lr_scale=1e-2, warmup=0.1, max_grad_norm=None, seed=0, device="cpu", teacher_device=None, save=None,
                  rollouts=None, refresh=1, write=False, writer=0, writers=1, wait_minutes=3.0, mesh=False)
    return {**values, **changes}


def _command(values, *switches):
    out = [sys.executable, "-m", "kilearn.cli.w2_policy", values["stage"], *switches]
    for name, value in values.items():
        if name == "stage" or value is None or value is False:
            continue
        out += [f"--{name.replace('_', '-')}"] + ([] if value is True else [str(v) for v in value] if isinstance(value, list) else [str(value)])
    return out


def test_a_steps_written_rows_come_back_from_their_file_as_they_were(written, tmp_path):
    """What a writer stores is what a trainer reads: every group's rows, mask, record and advantages, and the
    teacher's targets with an anchor, to the bit; and the file's record of the step and of what was seen."""
    model, manifest = ck.load(written["student"])
    teacher, _ = ck.load(written["teacher"])
    prompts = policy.read_prompts(written["keyed"])
    groups, seen = policy.rollouts(model, manifest["precision"], teacher, "fp32", prompts, [3, 0, 9], stage="rl", samples=4,
                                   max_new_tokens=6, eos_token_id=EOS, seed=11, anchor=0.1, k=32, reward=policy.answer_key)
    policy.write_step(tmp_path / "step.safetensors", groups, seen, {"step": 5, "version": 4, "settings": {"seed": 0}})
    back, record = policy.read_step(tmp_path / "step.safetensors", "cpu")
    assert (record["step"], record["version"], record["settings"], record["seen"]) == (5, 4, {"seed": 0}, seen)
    assert len(back) == len(groups) == 3
    for a, b in zip(groups, back):
        assert torch.equal(a.input_ids, b.input_ids) and torch.equal(a.labels, b.labels) and torch.equal(a.loss_mask, b.loss_mask)
        assert a.fields.keys() == b.fields.keys() and all(torch.equal(a.fields[n].float(), b.fields[n]) for n in a.fields)
        assert torch.equal(a.teacher.ids, b.teacher.ids) and torch.equal(a.teacher.logprobs, b.teacher.logprobs)
        assert torch.equal(a.teacher.tail, b.teacher.tail) and a.teacher.temperature == b.teacher.temperature
    with pytest.raises(ValueError, match="not a step of written rows"):
        policy.read_step(written["plain"][0], "cpu")


@pytest.mark.parametrize("stage,extra", [("opd", {}), ("rl", {"anchor": 0.1}), ("opd", {"lr_rotation": 0.05}),
                                         ("rl", {"anchor": 0.1, "distil_rows": 8, "distil_weight": 2.0})],
                         ids=["opd", "rl-with-anchor", "opd-trained-rotation", "rl-with-plain-rows"])
def test_writers_and_sharded_trainers_are_the_one_process_stage(written, tmp_path, stage, extra):
    """A stage whose sharded model cannot write: a writer holds the student whole and the teacher, and writes each
    step's rows to a file with the step's own seed; the trainers read the files and publish the student after every
    step (--refresh 1), which the writer loads before it writes the next. That is the one-process stage, step for
    step: the same text, the same advantages, the same update. Shown twice against the one-process run that writes
    its own rows: with one trainer process, where only the files are between them, and with two trainer ranks,
    where a step's passes are shared and weigh differently. The writer's readings of each version are the one
    process's held-out readings at the same steps. Tolerance as for the sharded pilot, 1e-6 on a stored tensor
    after six steps; a drawn token would differ only if a probability moved across the draw, which at 1e-7 a step
    does not happen in a few hundred draws. With a trained rotation it does not hold on every CPU model, with the
    files alone between the two or sharded, and the test says below what it holds then.

    With plain rows distilled beside the written ones the trainers read them themselves (a writer does not), and on
    two ranks the plain passes are shared out as the written ones are: the same numbers again, the plain rows' KL
    among them."""
    if "distil_rows" in extra:
        extra = {**extra, "distil": written["distil"]}
    alone = policy.train(argparse.Namespace(**_policy(written, stage, tmp_path / "alone.jsonl", save=str(tmp_path / "alone"), **extra)))
    reference = [r for r in alone if r["event"] == "eval"]

    def with_writer(name, trainers):
        folder = tmp_path / name
        shared = dict(rollouts=str(folder), **extra)
        writer = subprocess.Popen(_command(_policy(written, stage, tmp_path / f"{name}-writer.jsonl", write=True, **shared)),
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            values = _policy(written, stage, tmp_path / f"{name}.jsonl", save=str(tmp_path / f"{name}-student"), **shared)
            del values["teacher"]  # a trainer that reads the steps holds no teacher
            if trainers == 1:
                policy.train(argparse.Namespace(**{**values, "teacher": None}))
            else:
                # The sharded trainers of the plain case also recompute their layers in the backward pass: the
                # same gradients, so they are held to the same one-process stage, which does not.
                more = {"recompute": 1} if stage == "opd" and not extra else {}
                results = testing.ranks(_command({**values, "mesh": True, **more}), trainers)
                assert [code for code, _, _ in results] == [0] * trainers, results
                began = json.loads((tmp_path / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()[0])
                assert (began["layers_recomputed"] > 0) == bool(more)  # the option did what its name says
            assert writer.wait(timeout=180) == 0, writer.stderr.read()
        finally:
            writer.kill()
        return _evals(tmp_path / f"{name}.jsonl"), _evals(tmp_path / f"{name}-writer.jsonl"), folder

    for name, trainers in (("files", 1), ("mesh", RANKS)):
        ours, read, folder = with_writer(name, trainers)
        assert [e["step"] for e in ours] == [e["step"] for e in reference] == [0, 2, 4, 6]
        assert [e["step"] for e in read] == [0, 1, 2, 3, 4, 5, 6]  # the writer reads every version it loads
        if "lr_rotation" in extra:
            # With a trained rotation the run is not held to the one process's numbers, sharded or with the files
            # alone between them. A turning rotation rounds every weight again, so the runs' weights stay within
            # 1e-5 only until a weight at a threshold falls the other way; the next token drawn near a boundary is
            # then another token, and the text after it another text (sharded on Linux, about one run in three within
            # these six steps; with the files alone, on some CI CPU models, a training reading 4% apart). What holds
            # whatever is drawn: the first reading, before anything turned; with two ranks, the first step's text,
            # written by the start itself, is the text the one trainer read; every step's text was written by the
            # trainers' own weights (the ratio to the drawn probability is 1); the rotation trains; the last
            # reading is within 5%; the student is kept (two ranks: the gathered student assembles).
            assert ours[0]["held_out"]["plain"]["held_out_kl"] == pytest.approx(reference[0]["held_out"]["plain"]["held_out_kl"], rel=1e-6)
            assert all(e["drift_first"]["largest_abs_log_ratio"] < 1e-4 for e in ours if e["step"])
            assert ours[-1]["held_out"]["plain"]["held_out_kl"] == pytest.approx(reference[-1]["held_out"]["plain"]["held_out_kl"], rel=0.05)
            assert ours[-1]["rotation_largest_angle"] > 0
            if trainers > 1:
                first, theirs = (policy.read_step(policy.step_file(tmp_path / run, 0), "cpu")[0] for run in ("mesh", "files"))
                assert all(torch.equal(x.input_ids, y.input_ids) for x, y in zip(first, theirs, strict=True))
                assert distill.assemble(tmp_path / f"{name}-student", tmp_path / f"{name}-checkpoint")["rotations_stored"] > 0
            else:
                kept = load_file(str(tmp_path / f"{name}-student" / ck.WEIGHTS_FILE))
                assert kept.keys() == load_file(str(tmp_path / "alone" / ck.WEIGHTS_FILE)).keys()
            continue
        for a, b in zip(ours, reference):
            assert a["written_tokens"] == b["written_tokens"]
            assert a["held_out"]["plain"]["held_out_kl"] == pytest.approx(b["held_out"]["plain"]["held_out_kl"], rel=1e-4)
            for key in ("train_reverse_kl", "train_reward", "train_anchor_kl", "train_plain_kl", "train_ended", "masked_share",
                        "codes_changed", "codes_flipped_back"):
                assert (a[key] is None) == (b[key] is None), key
                if b[key] is not None:
                    assert a[key] == pytest.approx(b[key], rel=1e-4, abs=2e-4 if key.startswith("codes") else 1e-9), key
            # Every step's text was written by the weights that train on it: the ratio to the drawn probability is
            # 1 at every kept token, at a round's first step and at its last (they are one step here).
            assert b["drift_first"] is None and (a["drift_first"] is None) == (a["step"] == 0)
            if a["step"]:
                assert a["drift_first"] == a["drift_last"] and a["drift_first"]["tokens"] > 0
                assert a["drift_first"]["largest_abs_log_ratio"] < 1e-4
                assert a["drift_first"]["mean_abs_advantage"] > 0 or stage == "rl"  # no reward is earned on this model
        for b in reference:  # the one process's own held-out readings, taken by the writer on the same versions
            a = next(e for e in read if e["step"] == b["step"])["held_out"]
            assert a["per_prompt"]["tokens"] == b["held_out"]["per_prompt"]["tokens"]
            assert a["reverse_kl"] == pytest.approx(b["held_out"]["reverse_kl"], rel=1e-4)
            assert a.get("reward") == pytest.approx(b["held_out"].get("reward"), abs=1e-9)
        if trainers == 1:  # a one-process run saves a checkpoint; a sharded one the gathered model, assembled after
            got = load_file(str(tmp_path / f"{name}-student" / ck.WEIGHTS_FILE))
        else:
            distill.assemble(tmp_path / f"{name}-student", tmp_path / f"{name}-checkpoint")
            got = load_file(str(tmp_path / f"{name}-checkpoint" / ck.WEIGHTS_FILE))
        want = load_file(str(tmp_path / "alone" / ck.WEIGHTS_FILE))
        assert got.keys() == want.keys()
        distance = max(float((got[n].double() - want[n].double()).abs().max()) for n in want)
        print(f"largest difference of a stored tensor, {name} against one process:", distance)
        # The stored tensors match the one process to the rounding of the processes' own CPU kernels: on one machine
        # 1.2e-7 to 1.7e-7 (1.2e-6 for two ranks with plain rows, whose third term at twice the weight makes larger
        # updates), and up to 7.8e-6 on a CPU model whose kernels round differently from the writer's. The bound
        # holds across CPU models and stays far below a real fault: plain passes shared out wrongly leave the plain
        # rows' KL 4% off (0.0186 against 0.0179), and the comparisons above fail first.
        assert distance <= 5e-5
        assert sorted(p.name for p in folder.glob("student-*")) == [f"student-{i:06d}" for i in range(1, 7)]
    assert reference[-1]["held_out"]["plain"]["held_out_kl"] != reference[0]["held_out"]["plain"]["held_out_kl"]  # it trained
    assert (reference[-1]["train_plain_kl"] is not None) == ("distil_rows" in extra)
    if "distil_rows" in extra:
        assert reference[-1]["train_plain_kl"] > 0 and alone[0]["distil"] == [24, 17] and alone[0]["distil_rows"] == 8


def test_a_slower_refresh_trains_on_rows_an_older_version_wrote_and_says_which(written, tmp_path):
    """With --refresh 2 the student is published after every second step: steps 0 and 1 are written by version 0,
    steps 2 and 3 by version 2, and so on, each file naming its version; the trainer checks it. Step 1's rows were
    written by a student one step old, which is what the signal's ratio to the drawn probability is for; the run is
    no longer the one-process run, and is not held to it. Two writers share the steps (even, odd)."""
    folder = tmp_path / "shared"
    shared = dict(rollouts=str(folder), refresh=2, writers=2)
    writers = [subprocess.Popen(_command(_policy(written, "opd", tmp_path / f"writer-{w}.jsonl", write=True, writer=w, **shared)),
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for w in range(2)]
    try:
        records = policy.train(argparse.Namespace(**{**_policy(written, "opd", tmp_path / "t.jsonl", **shared), "teacher": None}))
        assert all(w.wait(timeout=180) == 0 for w in writers), [w.stderr.read() for w in writers]
    finally:
        for w in writers:
            w.kill()
    assert [r["step"] for r in records if r["event"] == "published"] == [2, 4, 6]
    # A round's first step trains on text its own weights wrote; its second on text one step old, and the log says
    # how far the student has moved from the writer by then, beside the size of the advantages it trains on.
    rounds = [r for r in records if r["event"] == "eval" and r["step"]]
    assert len(rounds) == 3
    for r in rounds:
        fresh, stale = r["drift_first"], r["drift_last"]
        assert fresh["largest_abs_log_ratio"] < 1e-4 < stale["mean_abs_log_ratio"] <= stale["largest_abs_log_ratio"]
        assert stale["tokens"] > 0 and stale["mean_abs_advantage"] > 0
    versions = [policy.read_step(policy.step_file(folder, step), "cpu")[1]["version"] for step in range(6)]
    assert versions == [0, 0, 2, 2, 4, 4]
    wrote = [[r["step"] for r in map(json.loads, (tmp_path / f"writer-{w}.jsonl").read_text(encoding="utf-8").splitlines()) if r["event"] == "written"]
             for w in range(2)]
    assert wrote == [[0, 2, 4], [1, 3, 5]]
    read = _evals(tmp_path / "writer-0.jsonl")
    assert [e["step"] for e in read] == [0, 2, 4, 6] and not _evals(tmp_path / "writer-1.jsonl")  # one writer reads
    first, _ = policy.read_step(policy.step_file(folder, 1), "cpu")
    assert {"advantages", "student_logprobs", "teacher_logprobs", "sampler_logprobs"} <= first[0].fields.keys()
    # The same run with two sharded trainer ranks: which version writes a step is fixed by the step's number, so the
    # files are the same files and the students agree as sharded and one-process runs do.
    other = dict(shared, rollouts=str(tmp_path / "shared-mesh"))
    writers = [subprocess.Popen(_command(_policy(written, "opd", tmp_path / f"mesh-writer-{w}.jsonl", write=True, writer=w, **other)),
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for w in range(2)]
    try:
        values = _policy(written, "opd", tmp_path / "mesh.jsonl", mesh=True, **other)
        del values["teacher"]
        results = testing.ranks(_command(values), RANKS)
        assert [code for code, _, _ in results] == [0] * RANKS, results
        assert all(w.wait(timeout=180) == 0 for w in writers), [w.stderr.read() for w in writers]
    finally:
        for w in writers:
            w.kill()
    for one, two in zip(rounds, [e for e in _evals(tmp_path / "mesh.jsonl") if e["step"]], strict=True):
        for name in ("drift_first", "drift_last"):  # over both ranks' tokens, not one rank's
            assert two[name]["tokens"] == one[name]["tokens"]
            assert two[name]["mean_abs_advantage"] == pytest.approx(one[name]["mean_abs_advantage"], rel=1e-4)
        assert two["drift_last"]["mean_abs_log_ratio"] == pytest.approx(one["drift_last"]["mean_abs_log_ratio"], rel=1e-2)
        assert two["drift_last"]["largest_abs_log_ratio"] == pytest.approx(one["drift_last"]["largest_abs_log_ratio"], rel=1e-2)
    for version in (2, 4, 6):
        a = load_file(str(policy.version_folder(folder, version) / distill.GATHERED_WEIGHTS))
        b = load_file(str(policy.version_folder(tmp_path / "shared-mesh", version) / distill.GATHERED_WEIGHTS))
        assert a.keys() == b.keys() and max(float((a[n].double() - b[n].double()).abs().max()) for n in a) <= 1e-6


def test_writers_a_round_ahead_do_not_wait_for_the_trainers(written, tmp_path):
    """With --lag 1 a round is written by the student published one round before the round's own: rounds 0 and 1 by
    the stage's start, round 2 by version 2. So the writers write two rounds with no trainer running at all, where
    with no lag they would wait for version 2 after the first; from then on they write a round while the trainers
    train the one before. Which version writes a step is still fixed by the step's number, each file names it, and
    the trainer holds the files to the same rule: a trainer started without the lag refuses them. The price is in
    the log: a round's first step is no longer text of the weights that train on it. Two sharded ranks end where
    one trainer does."""
    folder = tmp_path / "ahead"
    shared = dict(rollouts=str(folder), refresh=2, writers=2, lag=1)
    start = lambda name, **where: [subprocess.Popen(_command(_policy(written, "opd", tmp_path / f"{name}-{w}.jsonl", write=True, writer=w,
                                                                     **{**shared, **where})),
                                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for w in range(2)]
    # The run's record, as the trainers write it at their start (`_claim`): writers write nothing before it.
    trainer = argparse.Namespace(**{**_policy(written, "opd", tmp_path / "t.jsonl", **shared), "teacher": None})
    under = policy._written_under(trainer, policy.read_prompts(written["prompts"]))
    student = ck.load(written["student"])[1]["digest"]
    policy._claim(folder, student, under, None)
    writers = start("writer")
    try:
        deadline = time.monotonic() + 120
        while not all(policy.step_file(folder, step).exists() for step in range(4)) and time.monotonic() < deadline:
            time.sleep(0.2)
        assert all(policy.step_file(folder, step).exists() for step in range(4))  # two rounds, and no trainer yet
        assert not policy.step_file(folder, 4).exists() and not list(folder.glob("student-*"))
        with pytest.raises(FileExistsError, match="holds another run's files"):  # the same folder, without the lag
            policy.train(argparse.Namespace(**{**_policy(written, "opd", tmp_path / "x.jsonl", **{**shared, "lag": 0}), "teacher": None}))
        with pytest.raises(ValueError, match="under other settings"):  # the same files, read without the lag
            policy.read_parts(folder, 0, 1, "cpu", 0.02, {**under, "lag": 0}, 0, student)
        with pytest.raises(ValueError, match="not eeeeeeeeeeee"):  # the same files, for another start
            policy.read_parts(folder, 0, 1, "cpu", 0.02, under, 0, "e" * 64)
        records = policy.train(argparse.Namespace(**{**_policy(written, "opd", tmp_path / "t.jsonl", **shared), "teacher": None}))
        assert all(w.wait(timeout=180) == 0 for w in writers), [w.stderr.read() for w in writers]
    finally:
        for w in writers:
            w.kill()
    assert [policy.read_step(policy.step_file(folder, step), "cpu")[1]["version"] for step in range(6)] == [0, 0, 0, 0, 2, 2]
    assert [policy.written_by(step, 2, 1) for step in range(8)] == [0, 0, 0, 0, 2, 2, 4, 4]
    assert policy.written_by(5, 2) == 4 and policy.written_by(7, 3, 2) == 0 and policy.versions(7, 3) == [0, 3, 6, 7]
    assert [e["step"] for e in _evals(tmp_path / "writer-0.jsonl")] == [0, 2, 4, 6] and not _evals(tmp_path / "writer-1.jsonl")
    rounds = [r for r in records if r["event"] == "eval" and r["step"]]
    assert rounds[0]["drift_first"]["largest_abs_log_ratio"] < 1e-4   # round 0: the start's own text
    assert rounds[1]["drift_first"]["mean_abs_log_ratio"] > 1e-4      # round 1's first step: text two steps old
    assert rounds[1]["drift_last"]["mean_abs_log_ratio"] > rounds[1]["drift_first"]["mean_abs_log_ratio"] * 0.5
    other = dict(shared, rollouts=str(tmp_path / "ahead-mesh"))
    writers = start("mesh-writer", rollouts=other["rollouts"])
    try:
        values = _policy(written, "opd", tmp_path / "mesh.jsonl", mesh=True, **other)
        del values["teacher"]
        results = testing.ranks(_command(values), RANKS)
        assert [code for code, _, _ in results] == [0] * RANKS, results
        assert all(w.wait(timeout=180) == 0 for w in writers), [w.stderr.read() for w in writers]
    finally:
        for w in writers:
            w.kill()
    for version in (2, 4, 6):
        a = load_file(str(policy.version_folder(folder, version) / distill.GATHERED_WEIGHTS))
        b = load_file(str(policy.version_folder(tmp_path / "ahead-mesh", version) / distill.GATHERED_WEIGHTS))
        assert a.keys() == b.keys() and max(float((a[n].double() - b[n].double()).abs().max()) for n in a) <= 1e-6


@pytest.mark.parametrize("compute", ["fp32", "bf16"])
def test_a_writer_holds_its_weights_and_lets_the_masters_go(written, compute):
    """A writer's copy of the student never trains. Once every two-bit linear's weight is made and held, the
    masters it was made from are let go, and the model reads and writes exactly what it did: the same logits to
    the bit, the same tokens and the same record from the sampler, whose own short hold now finds the weights held
    and leaves them held when it ends."""
    model, manifest = ck.load(written["student"])
    precision = kp.sibling(manifest["precision"], compute)
    prompt = torch.arange(8, 14)
    batch = policy.sample(model, prompt, 3, 5, seed=3, precision=precision, eos_token_id=EOS)
    before = policy._logits(model, precision, batch)
    sites = policy._sites(model)
    held_before = sum(m.weight.numel() for m in sites)
    freed = policy.hold_for_good(model, kp.contract(precision).compute)
    assert held_before > 0 and freed == held_before * 4 and all(m.weight.numel() == 0 for m in sites)
    assert policy.hold_for_good(model, kp.contract(precision).compute) == 0  # held already: nothing more to let go
    assert torch.equal(policy._logits(model, precision, batch), before)
    again = policy.sample(model, prompt, 3, 5, seed=3, precision=precision, eos_token_id=EOS)
    assert torch.equal(again.input_ids, batch.input_ids)
    assert torch.equal(again.fields["sampler_logprobs"], batch.fields["sampler_logprobs"])
    assert all("fast_weight" in m.__dict__ for m in sites)  # the sampler's own hold did not undo the longer one
    assert torch.equal(policy._logits(model, precision, batch), before)


def test_published_students_no_round_needs_are_pruned(written, tmp_path):
    """--prune: a 27B's published student is 107 GB and a long stage publishes dozens. When a round's first file
    is there every writer has left the round before, so the versions older than this round's are deleted; the
    writer has read each of them by then, and the last two stay."""
    folder = tmp_path / "pruned"
    shared = dict(rollouts=str(folder), refresh=2)
    writer = subprocess.Popen(_command(_policy(written, "opd", tmp_path / "writer.jsonl", write=True, **shared)),
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        policy.train(argparse.Namespace(**{**_policy(written, "opd", tmp_path / "t.jsonl", prune=True, **shared), "teacher": None}))
        assert writer.wait(timeout=180) == 0, writer.stderr.read()
    finally:
        writer.kill()
    assert sorted(p.name for p in folder.glob("student-*")) == ["student-000004", "student-000006"]
    assert [e["step"] for e in _evals(tmp_path / "writer.jsonl")] == [0, 2, 4, 6]  # each was read before it went
    assert len(list(folder.glob("step-*.safetensors"))) == 6


def test_a_stage_that_writes_its_own_rows_takes_no_trainers_option(written, tmp_path):
    for option in ({"recompute": 1}, {"lag": 1}, {"prune": True}):
        with pytest.raises(ValueError, match="a trainer's that reads --rollouts"):
            policy.train(argparse.Namespace(**_policy(written, "opd", tmp_path / "x.jsonl", **option)))
    assert not (tmp_path / "x.jsonl").exists()


@pytest.mark.parametrize("stage,extra", [("opd", {}), ("rl", {"anchor": 0.1})], ids=["opd", "rl"])
def test_a_sharded_on_policy_trainer_goes_on_from_its_checkpoint(written, tmp_path, stage, extra):
    """--checkpoint-every on sharded trainers that read --rollouts: at a round's start, right after a log line, the
    gathered model with each rank's part of the optimizer. Trainers started again from one (--resume, no
    --student) find the steps' files where the run left them, train on from the checkpoint's step, publish again
    the versions that are gone, and end with the unbroken run's lines and model. A writer started again on a
    folder whose steps are all written writes none of them again. Refused: other settings."""
    import shutil
    folder = tmp_path / "whole"
    shared = dict(rollouts=str(folder), refresh=2, writers=1, lag=1, steps=8, eval_every=2, **extra)
    again_writer = lambda name, where, **more: subprocess.Popen(
        _command(_policy(written, stage, tmp_path / f"{name}.jsonl", write=True, writer=0, **{**shared, "rollouts": str(where), **more})),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    values = _policy(written, stage, tmp_path / "whole.jsonl", mesh=True, checkpoint=str(tmp_path / "ck"), checkpoint_every=4,
                     checkpoints_kept=3, save=str(tmp_path / "whole-save"), **shared)
    del values["teacher"]
    writer = again_writer("writer", folder)
    try:
        results = testing.ranks(_command(values), RANKS)
        assert [code for code, _, _ in results] == [0] * RANKS, results
        assert writer.wait(timeout=240) == 0, writer.stderr.read()
    finally:
        writer.kill()
    lines = [json.loads(line) for line in (tmp_path / "whole.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["step"] for r in lines if r["event"] == "checkpoint"] == [4]
    record = json.loads((tmp_path / "ck" / "step-4" / distill.GATHERED_FILE).read_text(encoding="utf-8"))
    assert record["stage"] == stage and record["ranks"] == RANKS and record["written"] > 0
    # As if the trainers had died in the third round: the steps' files are there, the later versions are not.
    again = tmp_path / "again"
    shutil.copytree(folder, again)
    for version in (6, 8):
        shutil.rmtree(policy.version_folder(again, version))
    shutil.copytree(tmp_path / "ck" / "step-4", tmp_path / "again-ck" / "step-4")
    resumed = {**values, "rollouts": str(again), "log": str(tmp_path / "again.jsonl"), "checkpoint": str(tmp_path / "again-ck"),
               "resume": str(tmp_path / "again-ck" / "step-4"), "save": str(tmp_path / "again-save")}
    del resumed["student"]
    results = testing.ranks(_command(resumed), RANKS)
    assert [code for code, _, _ in results] == [0] * RANKS, results
    went_on = [json.loads(line) for line in (tmp_path / "again.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["step"] for r in went_on if r["event"] == "resume"] == [4]
    assert [(r["step"], r.get("kept", False)) for r in went_on if r["event"] == "published"] == [(6, False), (8, False)]
    whole, on = [r for r in lines if r["event"] == "eval"], [r for r in went_on if r["event"] == "eval"]
    assert [r["step"] for r in whole] == [0, 2, 4, 6, 8] and [r["step"] for r in on] == [6, 8]
    for a, b in zip(on, whole[3:]):
        assert a["written_tokens"] == b["written_tokens"]
        assert a["held_out"]["plain"]["held_out_kl"] == pytest.approx(b["held_out"]["plain"]["held_out_kl"], rel=1e-6)
        assert a["masked_share"] == pytest.approx(b["masked_share"], abs=1e-9)
    ended, unbroken = (load_file(str(tmp_path / name / distill.GATHERED_WEIGHTS)) for name in ("again-save", "whole-save"))
    assert ended.keys() == unbroken.keys()
    assert max(float((ended[name].double() - unbroken[name].double()).abs().max()) for name in ended) < 1e-6
    # A version that outlived the stop is kept, not written over.
    kept = tmp_path / "kept"
    shutil.copytree(folder, kept)
    shutil.rmtree(policy.version_folder(kept, 8))
    shutil.copytree(tmp_path / "ck" / "step-4", tmp_path / "kept-ck" / "step-4")
    results = testing.ranks(_command({**resumed, "rollouts": str(kept), "log": str(tmp_path / "kept.jsonl"), "checkpoint": str(tmp_path / "kept-ck"),
                                      "resume": str(tmp_path / "kept-ck" / "step-4"), "save": str(tmp_path / "kept-save")}), RANKS)
    assert [code for code, _, _ in results] == [0] * RANKS, results
    said = [json.loads(line) for line in (tmp_path / "kept.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [(r["step"], r.get("kept", False)) for r in said if r["event"] == "published"] == [(6, True), (8, False)]
    # A writer started again where every step is written: nothing is written again, no round's version is loaded
    # for it (the one that wrote the third round is gone here, as after --prune), and it ends.
    before = {step: policy.step_file(again, step).stat().st_mtime_ns for step in range(8)}
    shutil.rmtree(policy.version_folder(again, 2))
    writer = again_writer("writer-again", again, wait_minutes=0.05)
    try:
        assert writer.wait(timeout=240) == 0, writer.stderr.read()
    finally:
        writer.kill()
    assert before == {step: policy.step_file(again, step).stat().st_mtime_ns for step in range(8)}
    assert not [r for r in map(json.loads, (tmp_path / "writer-again.jsonl").read_text(encoding="utf-8").splitlines()) if r["event"] == "written"]
    results = testing.ranks(_command({**resumed, "seed": 1, "log": str(tmp_path / "x.jsonl"), "save": str(tmp_path / "x-save")}), RANKS)
    assert all(code != 0 and "written by a run with other settings" in err for code, _, err in results), results


def test_passes_the_ranks_cannot_share_are_refused_before_a_step_is_written(written, tmp_path):
    """Every rank runs the same number of passes. A step of 3 prompts of 4 rows in passes of 4 is 3 passes, which
    two ranks cannot share: both refuse at the start, from the settings alone, with no step file in the folder (a
    writer would have spent a step first). In passes of 8 it is 2 passes and the same start is taken: those
    trainers get as far as waiting for a step that never comes."""
    shared = tmp_path / "shared"
    odd = _policy(written, "opd", tmp_path / "odd.jsonl", rollouts=str(shared), prompts_per_step=3, pass_rows=4, mesh=True,
                  teacher=None, wait_minutes=0.02)
    results = testing.ranks(_command(odd), RANKS)
    assert all(code != 0 for code, _, _ in results)
    assert all("3 passes of at most 4 rows, which 2 ranks cannot share equally" in err for _, _, err in results), results
    assert not list(shared.glob("step-*"))
    even = {**odd, "pass_rows": 8, "log": str(tmp_path / "even.jsonl")}
    results = testing.ranks(_command(even), RANKS)
    assert all(code != 0 and "no written step" in err for code, _, err in results), results


def test_a_trainer_reads_only_steps_written_for_its_run(written, tmp_path):
    """A step's file names the step, the student version that wrote it, the settings it was written under and the
    student the run started from; a trainer given another's is refused before it trains on it. A run starts in a
    --rollouts folder of its own: one that holds another run's record, step or published student is refused, since
    a writer skips a step whose file exists and the trainer would train on another run's text. A writer of another
    student than the run's is refused. And what cannot be done with files, or without them, is refused at the
    start: --check-update with --rollouts, a mesh without --rollouts, a writer without a teacher, a trainer whose
    step never comes, counts and waits of 0."""
    model, manifest = ck.load(written["student"])
    teacher, _ = ck.load(written["teacher"])
    prompts = policy.read_prompts(written["prompts"])
    base = _policy(written, "opd", tmp_path / "t.jsonl", rollouts=str(tmp_path / "shared"), wait_minutes=0.02, teacher=None)
    args = argparse.Namespace(**base)
    under, mine = policy._written_under(args, prompts), manifest["digest"]
    record = {"step": 0, "version": 0, "settings": under, "student": mine}
    policy._check_step(Path("s"), record, 0, 0, under, mine)
    for change, said in (({"step": 1}, "it is step 1 by version 0"), ({"version": 4}, "it is step 0 by version 4"),
                         ({"settings": {**under, "seed": 5}}, "under other settings"),
                         ({"student": "f" * 64}, "by a run of the student ffffffffffff"),
                         ({"student": None}, "by a run of the student None")):  # a file from before steps named it
        with pytest.raises(ValueError, match=said):
            policy._check_step(Path("s"), {**record, **change}, 0, 0, under, mine)
    # A writer's file carries the student, and a trainer checks it.
    groups, seen = policy.rollouts(model, manifest["precision"], teacher, "fp32", prompts, policy._picks(prompts, args, 0),
                                   stage="opd", samples=4, max_new_tokens=6, eos_token_id=EOS, seed=policy._step_seed(args, 0))
    for name, leftover in (("a-step", lambda f: policy.write_step(policy.step_file(f, 0), groups, seen, record)),
                           ("a-version", lambda f: (f / "student-000002").mkdir()),
                           ("a-record", lambda f: policy.run_file(f).write_text("{}", encoding="utf-8"))):
        folder = tmp_path / name
        folder.mkdir()
        leftover(folder)
        with pytest.raises(FileExistsError, match="holds another run's files"):
            policy.train(argparse.Namespace(**{**base, "rollouts": str(folder), "log": str(tmp_path / f"{name}.jsonl")}))
    assert not (tmp_path / "a-version" / policy.RUN_FILE).exists()  # refused before the record is written
    # The trainer writes the run's record, and with no writer its first step never comes.
    with pytest.raises(TimeoutError, match="no written step"):
        policy.train(argparse.Namespace(**{**base, "log": str(tmp_path / "late.jsonl")}))
    told = json.loads(policy.run_file(tmp_path / "shared").read_text(encoding="utf-8"))
    assert (told["schema"], told["student"], told["settings"]) == (policy.RUN, mine, json.loads(json.dumps(under)))
    # The same run started again, as a launcher keeping a long run alive starts its trainers after a failure, goes
    # on in its folder: from its checkpoint whatever the folder holds, or over from the student while every step
    # there was written by the start; not over from the student once a version has been published. Another
    # student's or other settings' start is refused whatever it asks, and the record is never written over.
    again = tmp_path / "again"
    again.mkdir()
    policy._claim(again, mine, under, None)
    policy.write_step(policy.step_file(again, 0), groups, seen, record)
    policy._claim(again, mine, under, None)
    policy._claim(again, mine, under, None, going_on=True)
    (again / "student-000002").mkdir()
    policy._claim(again, mine, under, None, going_on=True)
    with pytest.raises(FileExistsError, match="goes on from its checkpoint"):
        policy._claim(again, mine, under, None)
    for student, settings in (("e" * 64, under), (mine, {**under, "seed": 5})):
        with pytest.raises(FileExistsError, match="holds another run's files"):
            policy._claim(again, student, settings, None, going_on=True)
    assert json.loads(policy.run_file(again).read_text(encoding="utf-8"))["student"] == mine
    # A writer started with another student than the run's is refused before it writes.
    other = tmp_path / "other-run"
    other.mkdir()
    policy._claim(other, "e" * 64, under, None)
    with pytest.raises(ValueError, match="is a run of the student eeeeeeeeeeee"):
        policy.train(argparse.Namespace(**{**base, "rollouts": str(other), "write": True, "teacher": str(written["teacher"])}))
    assert not list(other.glob("step-*"))
    with pytest.raises(ValueError, match="--check-update reads the teacher"):
        policy.train(argparse.Namespace(**{**base, "check_update": True}))
    with pytest.raises(ValueError, match="a sharded model does not write text"):
        policy.train(argparse.Namespace(**{**base, "rollouts": None, "mesh": True}))
    with pytest.raises(ValueError, match="a writer needs the teacher"):
        policy.train(argparse.Namespace(**{**base, "write": True}))
    with pytest.raises(ValueError, match="needs the teacher"):
        policy.train(argparse.Namespace(**{**base, "rollouts": None}))
    for name in ("refresh", "writers"):
        with pytest.raises(ValueError, match="is 1 or more"):
            policy.train(argparse.Namespace(**{**base, name: 0}))
    with pytest.raises(ValueError, match="--wait-minutes is more than 0"):
        policy.train(argparse.Namespace(**{**base, "wait_minutes": 0}))


def test_the_writer_reads_the_last_version_when_the_steps_are_not_whole_rounds(written, tmp_path):
    """--steps 5 with --refresh 2: the trainer publishes versions 2, 4 and 5, and the writer reads every one, the
    last too, so the trained student's own held-out reading is taken."""
    folder = tmp_path / "shared"
    shared = dict(rollouts=str(folder), refresh=2, steps=5)
    writer = subprocess.Popen(_command(_policy(written, "opd", tmp_path / "writer.jsonl", write=True, **shared)),
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        records = policy.train(argparse.Namespace(**{**_policy(written, "opd", tmp_path / "t.jsonl", **shared), "teacher": None}))
        assert writer.wait(timeout=180) == 0, writer.stderr.read()
    finally:
        writer.kill()
    assert [r["step"] for r in records if r["event"] == "published"] == [2, 4, 5]
    read = _evals(tmp_path / "writer.jsonl")
    assert [e["step"] for e in read] == [0, 2, 4, 5] and all(e["held_out"]["reverse_kl"] > 0 for e in read)
    assert [policy.read_step(policy.step_file(folder, s), "cpu")[1]["student"] for s in range(5)] == [ck.load(written["student"])[1]["digest"]] * 5
