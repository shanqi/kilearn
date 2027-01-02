"""T0: supervised fine-tuning of a two-bit student on chat rows (kilearn/w2/sft.py) on tiny models: the loss is on
the assistant's tokens alone, by a gradient computed by hand; and held-out numbers are logged by part. Each claim has
a negative control."""

import argparse
import json
import math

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
from kilearn.w2 import distill
from kilearn.w2 import sft, vq

from kilearn.testing import frozen_code_sites, frozen_code_start, tiny_config, two_bit_start

# The study shapes (conftest.py), and those whose support records its admissions read.
pytestmark = [pytest.mark.t0, pytest.mark.usefixtures("two_bit_shapes"),
              pytest.mark.shape_records("w2m4-h32-v4-fp32")]

PARTS = ("thinking_off", "thinking_on")
PAD = 255


def _chat(n, seed, width=17, vocab=256, everything=False):
    """Random chat rows: a prompt of 2 to 6 tokens, an answer to the row's end, padding after it. With
    `everything`, full rows whose every token but the first is trained: the pilot's rows, as chat rows."""
    g = torch.Generator().manual_seed(seed)
    rows = torch.randint(0, vocab - 1, (n, width), generator=g)
    length = torch.full((n,), width) if everything else torch.randint(9, width + 1, (n,), generator=g)
    prompt = torch.ones(n, dtype=torch.long) if everything else torch.randint(2, 7, (n,), generator=g)
    at = torch.arange(width)[None, :]
    rows[at >= length[:, None]] = PAD
    trained = (at >= prompt[:, None]) & (at < length[:, None])
    return rows, trained, length, torch.arange(n) % 2


def _write(root, name, n, seed, teacher, **how):
    rows, trained, length, part = _chat(n, seed, **how)
    paths = {"rows": root / f"{name}.safetensors", "mask": root / f"{name}.mask.safetensors",
             "targets": root / f"{name}.teacher.safetensors"}
    save_file({"input_ids": rows.int()}, str(paths["rows"]))
    sft.write_mask(paths["mask"], rows, trained, length, part, PARTS)
    distill.take_targets(teacher, paths["rows"], paths["targets"], k=32)
    return paths


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    root = tmp_path_factory.mktemp("sft")
    model = km.build(tiny_config(), seed=0)  # a 16-bit teacher trained a little, so its distributions are not flat
    rows = torch.randint(0, 256, (16, 17), generator=torch.Generator().manual_seed(7))
    loop.train(model, kp.Full(), iter(lambda: kt.rows_batch(rows), None), [ks.CrossEntropy()], "fp32", steps=30,
               optimizer=torch.optim.AdamW(model.parameters(), lr=3e-3))
    ck.save(model, root / "teacher", precision="fp32")
    two_bit_start(root / "teacher", root / "student")
    return {"root": root, "teacher": root / "teacher", "student": root / "student",
            "train": _write(root, "train", 32, 1, root / "teacher"), "held": _write(root, "held", 8, 2, root / "teacher"),
            "all": _write(root, "all", 32, 1, root / "teacher", everything=True)}


def _args(files, log, rows="train", **changes):
    held = files["held"]
    values = dict(student=str(files["student"]), rows=str(files[rows]["rows"]), mask=str(files[rows]["mask"]),
                  targets=str(files[rows]["targets"]), log=str(log),
                  held_out=[["chat", str(held["rows"]), str(held["mask"]), str(held["targets"])]],
                  plain_held_out=None, plain_rows=0, steps=12, eval_every=4, batch_rows=8, micro_batches=1, fused=False,
                  compute="fp32", lr_floor=0.0, lr_rotation=None, rotation="basis",
                  lam=0.5, temperature=1.0, lr_latent=1e-3, lr_scale=1e-2, warmup=0.1, max_grad_norm=None, seed=0,
                  device="cpu", save=None)
    return argparse.Namespace(**{**values, **changes})


def _student(files):
    """The saved start, set up as the stage trains it, and its teacher's digest."""
    model, manifest = ck.load(files["student"])
    params, optimizer = distill.stage_optimizer(model, False, 1e-2, 1e-3)
    return model, loop.start(model, params, manifest["precision"], optimizer), manifest["lineage"]["parent"]


def _gradient(model, run, batch, lam=0.5):
    model.zero_grad(set_to_none=True)
    loop.step_loss(model, [batch], list(ks.distillation(lam, 1.0)), run.params, run.precision)
    return {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


def _by_hand(model, run, batch, weight, lam=0.5):
    """(1 − λ)·CE + λ·KL, each a mean over the positions `weight` marks, from the model's own logits: the KL over
    the teacher's listed IDs and one bucket for the rest, in float64."""
    model.zero_grad(set_to_none=True)
    with kp.compute(run.precision, model):
        logq = torch.log_softmax(model(input_ids=batch.input_ids).logits.double(), -1)
    ce = -logq.gather(-1, batch.labels[..., None])[..., 0]
    listed, logp = logq.gather(-1, batch.teacher.ids), batch.teacher.logprobs.double()
    rest_p, rest_q = batch.teacher.tail.double(), 1.0 - listed.exp().sum(-1)
    kl = (logp.exp() * (logp - listed)).sum(-1) + rest_p * (rest_p.log() - rest_q.log())
    weight = weight.double()
    (((1 - lam) * ce + lam * kl) * weight).sum().div(weight.sum()).backward()
    return {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


def _far(a, b):
    """How far two gradients are, relative to the first: the largest difference over the largest entry."""
    return max(float((a[n] - b[n]).abs().max()) for n in a) / max(float(a[n].abs().max()) for n in a)


def test_the_loss_is_on_the_assistants_tokens_alone_by_a_gradient_computed_by_hand(files):
    """The step's gradient on a chat batch is that of (1 − λ)·CE + λ·KL averaged over the assistant's tokens,
    computed here from the logits. Averaged over every position instead — the pilot's rows — it is another
    gradient: the negative control. What a prompt or padding position's target says changes nothing, to the bit."""
    model, run, digest = _student(files)
    chat = sft.read_chat(files["train"]["rows"], files["train"]["mask"])
    targets = kt.load(files["train"]["targets"], rows=chat.rows, teacher_digest=digest)
    index = torch.tensor([0, 3, 5, 6])
    batch = sft.chat_batch(chat, index, targets, "cpu")
    width = int(chat.length[index].max())
    assert batch.input_ids.shape == (4, width - 1) and torch.equal(batch.loss_mask, chat.trained[index, 1:width])
    assert 0 < int(batch.loss_mask.sum()) < batch.loss_mask.numel() and not bool(batch.loss_mask[:, 0].any())
    got = _gradient(model, run, batch)
    # fp32 against a float64 loss on the same fp32 logits: 2e-6 measured; the control differs by 0.4.
    assert _far(got, _by_hand(model, run, batch, batch.loss_mask)) < 1e-4
    assert _far(got, _by_hand(model, run, batch, torch.ones_like(batch.loss_mask))) > 0.05
    # The teacher's distribution at one position, its probabilities handed to other IDs: still a distribution.
    row, position = 1, int(batch.loss_mask[1].float().argmax())  # the first trained position of a row
    for at, moves in ((position - 1, False), (position, True)):  # the last prompt position, then the first answer one
        swapped = batch.teacher.logprobs.clone()
        swapped[row, at] = swapped[row, at].flip(0)
        other = ks.Batch(batch.input_ids, batch.labels, batch.loss_mask, {},
                         ks.Teacher(batch.teacher.ids, swapped, batch.teacher.tail, 1.0))
        assert batch.loss_mask[row, at].item() is moves
        assert (_far(got, _gradient(model, run, other)) > 0) is moves


def test_each_row_of_a_chat_batch_is_trained_toward_its_own_teacher_targets(files):
    """A chat batch carries the stored teacher targets of exactly the rows it holds, in their order, cut as the rows
    are. The gradient test above computes its loss from the batch's own targets, so it agrees with a batch that holds
    another row's targets; this compares them with the stored targets of those rows, read on their own. Negative
    control: the next rows' targets are other targets."""
    _, _, digest = _student(files)
    chat = sft.read_chat(files["train"]["rows"], files["train"]["mask"])
    targets = kt.load(files["train"]["targets"], rows=chat.rows, teacher_digest=digest)
    index = torch.tensor([0, 3, 5, 6])
    batch = sft.chat_batch(chat, index, targets, "cpu")
    width = int(chat.length[index].max())
    own = _rows_of(targets, index)
    for name in ("ids", "logprobs", "tail"):
        assert torch.equal(getattr(batch.teacher, name), getattr(own, name)[:, :width - 1]), name
    others = _rows_of(targets, (index + 1) % len(chat.rows))
    assert not torch.equal(batch.teacher.logprobs, others.logprobs[:, :width - 1])


def _rows_of(targets, index):
    """The stored targets of rows `index`, read without the stage's code: by the store's own `select`, or by indexing
    the targets held in memory."""
    if isinstance(targets, kt.Stored):
        return targets.select(index, "cpu")
    return ks.Teacher(targets.ids[index], targets.logprobs[index], targets.tail[index], targets.temperature)


def test_padding_and_batching_change_nothing(files):
    """A batch is cut to its longest row and a shorter row is padded: the scores are the ones each row gets alone,
    whatever the padding token is."""
    model, run, digest = _student(files)
    chat = sft.read_chat(files["held"]["rows"], files["held"]["mask"])
    targets = kt.load(files["held"]["targets"], rows=chat.rows, teacher_digest=digest)
    assert len(set(chat.length.tolist())) > 2  # rows of several lengths
    together = sft.evaluate(model, run.precision, chat, targets, batch_rows=8, device="cpu")
    alone = sft.evaluate(model, run.precision, chat, targets, batch_rows=1, device="cpu")
    repadded = chat.rows.clone()
    repadded[torch.arange(17)[None, :] >= chat.length[:, None]] = 3
    other = sft.evaluate(model, run.precision, sft.ChatRows(repadded, chat.trained, chat.length, chat.part, chat.parts),
                         targets, batch_rows=8, device="cpu")
    for scores in (alone, other):
        assert scores["kl"] == pytest.approx(together["kl"], rel=1e-5) and scores["ce"] == pytest.approx(together["ce"], rel=1e-5)
    assert together["tokens"] == int(chat.trained.sum()) and together["rows"] == 8
    assert {name: part["rows"] for name, part in together["parts"].items()} == {"thinking_off": 4, "thinking_on": 4}
    assert sum(part["tokens"] for part in together["parts"].values()) == together["tokens"]
    rows = together["per_row"]  # each row's own sums, in the rows' order: they add up to the means
    assert rows["tokens"] == chat.trained.sum(1).tolist() and len(rows["kl"]) == len(rows["ce"]) == 8
    assert sum(rows["kl"]) / sum(rows["tokens"]) == pytest.approx(together["kl"], rel=1e-5)
    assert sum(rows["ce"]) / sum(rows["tokens"]) == pytest.approx(together["ce"], rel=1e-5)
    assert rows["kl"] == pytest.approx(alone["per_row"]["kl"], rel=1e-3, abs=1e-5)
    # Negative control: scored at every position, the pilot's way, the number is another one.
    plain = distill.evaluate(model, run.precision, chat.rows, targets, batch_rows=8, device="cpu")
    assert abs(plain["held_out_kl"] - together["kl"]) > 1e-4


def test_the_error_of_a_mean_over_tokens_is_that_of_a_ratio_over_rows():
    """Rows of one token each: the standard error of a mean. Rows whose totals are in proportion to their
    lengths: every row says the same, and the error is zero."""
    mean, error = sft._ratio(torch.tensor([2.0, 0.0, 1.0, 5.0]).double(), torch.ones(4).double())
    values = torch.tensor([2.0, 0.0, 1.0, 5.0])
    assert mean == 2.0 and error == pytest.approx(float(values.std() / 2.0))
    assert sft._ratio(torch.tensor([1.0, 2.0, 3.0]).double(), torch.tensor([2.0, 4.0, 6.0]).double()) == (0.5, 0.0)
    assert sft._ratio(torch.tensor([1.0]).double(), torch.tensor([4.0]).double()) == (0.25, None)


def test_a_run_logs_by_part_and_the_assistants_loss_falls(files, tmp_path):
    """12 steps of 8 rows on the tiny student. On the rows it trains on, the KL over the assistant's tokens falls
    from one interval to the last (the rows are random tokens: held-out numbers barely move, as in the pilot's
    test). Negative control: the same run with both learning rates at zero moves nothing at all."""
    records = sft.train(_args(files, tmp_path / "a.jsonl", save=str(tmp_path / "out"),
                              plain_held_out=[str(files["all"]["rows"]), str(files["all"]["targets"])], plain_rows=8))
    assert [r["event"] for r in records] == ["start", "eval", "eval", "eval", "eval", "saved", "end"]
    assert [json.loads(line) for line in (tmp_path / "a.jsonl").read_text(encoding="utf-8").splitlines()] == records
    start, evals, end = records[0], records[1:5], records[-1]
    chat = sft.read_chat(files["train"]["rows"], files["train"]["mask"])
    assert start["stage"] == "sft" and start["precision"] == "w2-h32-fp32" and start["parts"] == {"thinking_off": 16, "thinking_on": 16}
    assert start["trained_tokens_in_rows"] == int(chat.trained.sum()) and start["rows_per_step"] == 8
    assert [e["step"] for e in evals] == [0, 4, 8, 12] and evals[0]["train_kl"] is None and evals[0]["trained_tokens"] == 0
    # 12 steps of 8 rows are three passes over the 32 rows: every count is three times the rows' own.
    assert end["trained_tokens"] == 3 * int(chat.trained.sum()) and end["positions"] == 3 * int((chat.length - 1).sum())
    assert end["trained_tokens_thinking_off"] + end["trained_tokens_thinking_on"] == end["trained_tokens"]
    assert end["trained_tokens_thinking_on"] == 3 * int(chat.trained[chat.part == 1].sum())
    for e in evals:
        scores = e["held_out"]["chat"]
        assert set(scores["parts"]) == set(PARTS) and scores["rows"] == 8 and scores["kl_se"] > 0
        assert all(math.isfinite(scores[k]) and scores[k] > 0 for k in ("kl", "ce"))
        assert math.isfinite(e["held_out"]["plain"]["held_out_kl"])
    # The answers are random tokens the teacher gives 5.7 nats: their next-token loss falls (5.79 to 5.38) and pulls
    # the student from the teacher (the KL rises, 0.020 to 0.032). With the KL alone, the KL falls (0.018 to 0.009).
    assert evals[-1]["train_ce"] < evals[1]["train_ce"] - 0.2 and evals[-1]["train_kl"] > evals[1]["train_kl"]
    distilled = [r for r in sft.train(_args(files, tmp_path / "kl.jsonl", lam=1.0)) if r["event"] == "eval"]
    assert distilled[-1]["train_kl"] < 0.8 * distilled[1]["train_kl"] and all(e["train_ce"] is None for e in distilled)
    assert all(e["codes_changed"] > 0 and e["positions_per_second"] > 0 for e in evals[1:])
    # What was saved is what was scored, and it loads as the next stage's student.
    model, manifest = ck.load(tmp_path / "out")
    held = sft.read_chat(files["held"]["rows"], files["held"]["mask"])
    targets = kt.load(files["held"]["targets"], rows=held.rows, teacher_digest=start["teacher_digest"])
    final = sft.evaluate(model, manifest["precision"], held, targets, batch_rows=8, device="cpu")
    assert final["kl"] == pytest.approx(evals[-1]["held_out"]["chat"]["kl"], abs=1e-6)
    assert manifest["lineage"]["parent"] == start["teacher_digest"] and manifest["digest"] == records[-2]["digest"]
    # A floor of 1 holds the peak rate after the warm-up: the last interval still changes codes at the first's pace.
    held = [r for r in sft.train(_args(files, tmp_path / "floor.jsonl", lr_floor=1.0)) if r["event"] == "eval"]
    assert held[-1]["codes_changed"] > 2 * evals[-1]["codes_changed"] and records[0]["lr_floor"] == 0.0
    assert records[0]["rotation_products_to"] == sft.w2.DENSE_BLOCK  # which arithmetic a trained rotation ran
    still = [r for r in sft.train(_args(files, tmp_path / "still.jsonl", lr_latent=0.0, lr_scale=0.0)) if r["event"] == "eval"]
    assert all(e["held_out"]["chat"]["kl"] == still[0]["held_out"]["chat"]["kl"] for e in still)
    assert all(e["codes_changed"] == 0.0 for e in still[1:]) and still[-1]["train_kl"] == pytest.approx(still[1]["train_kl"], rel=0.2)


def test_the_rotation_trains_in_the_stage_and_is_saved_as_a_fixed_one(files, tmp_path):
    """With a rate for it, each rotated linear's rotation trains beside the weights: its angles leave the Hadamard
    matrix, the saved student is a fixed-rotation model that scores what the run last scored, and the next stage
    goes on from its stored angles. Negative control: without the rate there are no angles, the log says so, and
    the run ends at another student."""
    turned = sft.train(_args(files, tmp_path / "r.jsonl", lr_rotation=1e-2, save=str(tmp_path / "out")))
    start, evals, saved = turned[0], [r for r in turned if r["event"] == "eval"], turned[-2]
    assert start["lr_rotation"] == 1e-2 and start["rotation"] == "basis" and start["angles_trained"] > 0
    assert evals[0]["rotation_rms_angle"] == 0.0 and evals[-1]["rotation_rms_angle"] > 1e-3
    assert evals[-1]["rotation_largest_angle"] >= evals[-1]["rotation_rms_angle"]
    assert saved["event"] == "saved" and saved["rotations_stored"] == start["two_bit_linears"]
    model, manifest = ck.load(tmp_path / "out")
    assert not sft.w2.angle_names(model) and all("w2_angles" in m._buffers for m in sft.w2.linears(model).values())
    held = sft.read_chat(files["held"]["rows"], files["held"]["mask"])
    targets = kt.load(files["held"]["targets"], rows=held.rows, teacher_digest=start["teacher_digest"])
    final = sft.evaluate(model, manifest["precision"], held, targets, batch_rows=8, device="cpu")
    assert final["kl"] == pytest.approx(evals[-1]["held_out"]["chat"]["kl"], abs=1e-6)
    again = [r for r in sft.train(_args(files, tmp_path / "again.jsonl", student=str(tmp_path / "out"), lr_rotation=1e-2,
                                        steps=4)) if r["event"] == "eval"]
    assert again[0]["rotation_rms_angle"] == pytest.approx(evals[-1]["rotation_rms_angle"], rel=1e-6)
    assert again[0]["held_out"]["chat"]["kl"] == pytest.approx(final["kl"], abs=1e-6)
    assert again[-1]["rotation_rms_angle"] != again[0]["rotation_rms_angle"]
    fixed = sft.train(_args(files, tmp_path / "f.jsonl", save=str(tmp_path / "fixed")))
    assert fixed[0]["lr_rotation"] is None and fixed[0]["rotation"] is None and fixed[0]["angles_trained"] == 0
    assert all(r["rotation_rms_angle"] is None for r in fixed if r["event"] == "eval") and fixed[-2]["rotations_stored"] is None
    assert fixed[-3]["held_out"]["chat"]["kl"] != evals[-1]["held_out"]["chat"]["kl"]
    as_layer = sft.train(_args(files, tmp_path / "l.jsonl", lr_rotation=1e-2, rotation="layer", steps=4))
    assert as_layer[0]["rotation"] == "layer" and as_layer[-2]["rotation_rms_angle"] > 1e-3


def test_recomputed_layers_give_the_same_run(files, tmp_path):
    """--recompute keeps each decoder layer's input alone through the forward and makes its activations again in
    the backward pass: memory for more rows a pass, and the same gradients, so the same readings and the same
    student to the last bits of an fp32 sum taken in another order."""
    plain = sft.train(_args(files, tmp_path / "plain.jsonl", save=str(tmp_path / "plain")))
    again = sft.train(_args(files, tmp_path / "again.jsonl", save=str(tmp_path / "again"), recompute=1))
    assert again[0]["layers_recomputed"] > 0 and "layers_recomputed" not in plain[0]
    last = lambda records: [r for r in records if r["event"] == "eval"][-1]
    assert last(again)["train_kl"] == pytest.approx(last(plain)["train_kl"], rel=1e-5)
    a, b = (load_file(str(tmp_path / name / ck.WEIGHTS_FILE)) for name in ("again", "plain"))
    assert a.keys() == b.keys() and max(float((a[n].double() - b[n].double()).abs().max()) for n in a) <= 1e-6
    assert any(not torch.equal(a[n], load_file(str(Path(files["student"]) / ck.WEIGHTS_FILE))[n]) for n in a)  # it trained


def test_a_student_with_group_offsets_trains_them_only_at_a_rate(files, tmp_path):
    """A student on a grid with a minimum for each group (w2m4): without --lr-offset the stage holds the offsets
    where the student has them, to the bit, and trains the rest; with a rate they train with the weights, and the
    saved student is still on the grid with offsets."""
    start = two_bit_start(files["teacher"], tmp_path / "start", tables=True, offset_bits=4)  # the offset grids come with grid tables
    assert kp.contract(start["precision"]).w2.offset_bits == 4
    before = load_file(str(tmp_path / "start" / ck.WEIGHTS_FILE))
    offsets = [name for name in before if name.endswith("w2_offset")]
    assert offsets
    runs = {}
    lines = {}
    for name, rate in (("held", None), ("trained", 0.5)):
        records = sft.train(_args(files, tmp_path / f"{name}.jsonl", student=str(tmp_path / "start"), save=str(tmp_path / name), lr_offset=rate))
        lines[name] = [r for r in records if r["event"] == "eval"]
        runs[name] = load_file(str(tmp_path / name / ck.WEIGHTS_FILE))
        assert kp.contract(json.loads((tmp_path / name / "kiln_manifest.json").read_text(encoding="utf-8"))["precision"]).w2.offset_bits == 4
    assert all(torch.equal(runs["held"][name], before[name]) for name in offsets)
    assert any(not torch.equal(runs["trained"][name], before[name]) for name in offsets)
    others = [name for name in before if name.endswith(".weight") and not torch.equal(runs["held"][name], before[name])]
    assert others  # the stage trained: only the offsets were held
    # The reading lines carry the offsets' fields as the pilot's do. Held: nothing changes from line to line and
    # there is no rate. Trained: the rate is the stage's schedule on the rate given, groups change step, the
    # latents leave their steps. A student without offsets: every field None.
    assert all(set(distill.OFFSET_LINE) <= set(r) for r in lines["held"] + lines["trained"])
    assert [r["offsets_changed"] for r in lines["held"]] == [None] + [0.0] * (len(lines["held"]) - 1)
    assert all(r["offset_rate"] is None and r["offset_drift_largest"] == 0.0 for r in lines["held"])
    trained = lines["trained"]
    assert trained[0]["offsets_changed"] is None and any(r["offsets_changed"] > 0 for r in trained[1:])
    assert trained[0]["offset_rate"] == 0.5 * distill.schedule(0, 12, max(1, round(0.1 * 12)), 0.0)
    assert all(0 < r["offset_rate"] <= 0.5 for r in trained) and trained[-1]["offset_rate"] < trained[0]["offset_rate"]
    assert trained[-1]["offset_drift_largest"] > 0
    assert all(0.0 <= r["offsets_with_zero"] <= 1.0 and 0.0 <= r["offsets_moved"] <= 1.0 for r in trained)
    assert trained[-1]["offset_adam_ratio"] is not None and lines["held"][-1]["offset_adam_ratio"] is None
    plain = [r for r in sft.train(_args(files, tmp_path / "plain.jsonl", steps=4)) if r["event"] == "eval"]
    assert all(r[name] is None for r in plain for name in distill.OFFSET_LINE)


def test_the_offsets_window_holds_their_rate_at_zero_then_opens_it(files, tmp_path):
    """--offset-from and --offset-warmup, in steps: with a window as long as the stage the offsets end where the
    student has them, to the bit, while the rest trains; with a window that opens inside it they move. And the
    window is refused without the rate it is the window of."""
    two_bit_start(files["teacher"], tmp_path / "start", tables=True, offset_bits=4)
    before = load_file(str(tmp_path / "start" / ck.WEIGHTS_FILE))
    offsets = [name for name in before if name.endswith("w2_offset")]
    runs, rates = {}, {}
    for name, window in (("closed", dict(offset_from=12)), ("opened", dict(offset_from=4, offset_warmup=4))):
        records = sft.train(_args(files, tmp_path / f"{name}.jsonl", student=str(tmp_path / "start"), save=str(tmp_path / name),
                                  lr_offset=0.5, **window))
        runs[name], rates[name] = load_file(str(tmp_path / name / ck.WEIGHTS_FILE)), [r["offset_rate"] for r in records if r["event"] == "eval"]
    # The logged rate is the one the step takes: 0 while the window is closed, the schedule's once it has opened.
    assert rates["closed"] == [0.0] * 4 and rates["opened"][0] == 0.0 and rates["opened"][-1] > 0
    assert all(torch.equal(runs["closed"][name], before[name]) for name in offsets)
    assert any(not torch.equal(runs["opened"][name], before[name]) for name in offsets)
    assert any(name.endswith(".weight") and not torch.equal(runs["closed"][name], before[name]) for name in before)
    with pytest.raises(ValueError, match="the window of --lr-offset"):
        sft.train(_args(files, tmp_path / "refused.jsonl", student=str(tmp_path / "start"), offset_from=4))


def test_a_length_window_gives_steps_of_one_length_from_the_same_rows(files, tmp_path):
    """--length-window W: each W steps' rows of the epoch's permutation are sorted by length and cut into steps, and
    the steps shuffled. Asserted on the order itself: the rows of every window are the permutation's own, inside a
    window no step's rows are shorter than a shorter step's longest, the steps are not left in order of length, the
    rows a last partial step leaves out are the permutation's, and the order is a function of seed and epoch. And
    on a run: it trains each row once an epoch as before, and says so in its start record."""
    from kilearn import data as kd
    length = torch.Generator().manual_seed(3)
    length = torch.randint(5, 200, (203,), generator=length)
    step, window = 8, 4
    plain = kd.permutation(len(length), 7, 2)
    assert torch.equal(sft.epoch_order(length, step, 7, 2), plain) and torch.equal(sft.epoch_order(length, step, 7, 2, 1), plain)
    order = sft.epoch_order(length, step, 7, 2, window)
    whole = len(length) - len(length) % step
    assert torch.equal(order[whole:], plain[whole:]) and sorted(order.tolist()) == list(range(len(length)))
    assert torch.equal(order, sft.epoch_order(length, step, 7, 2, window))
    assert not torch.equal(order, sft.epoch_order(length, step, 7, 3, window))
    out_of_order = 0
    for at in range(0, whole, window * step):
        mine, theirs = order[at:at + window * step][:whole - at], plain[at:at + window * step][:whole - at]
        assert sorted(mine.tolist()) == sorted(theirs.tolist())  # a window holds the permutation's rows for it
        bands = sorted((int(length[s].min()), int(length[s].max())) for s in mine.split(step))
        assert all(a[1] <= b[0] for a, b in zip(bands, bands[1:]))  # the steps' lengths do not cross
        shortest = [int(length[s].min()) for s in mine.split(step)]
        out_of_order += shortest != sorted(shortest)
    assert out_of_order >= whole // (window * step) // 2  # the steps are shuffled, not left from short to long
    spread = lambda o: sum(int(length[s].max() - length[s].min()) for s in o[:whole].split(step)) / (whole // step)
    assert spread(order) < spread(plain) / 2
    # A run of one epoch: 32 rows, 4 a step, 8 steps.
    records = {w: sft.train(_args(files, tmp_path / f"w{w}.jsonl", steps=8, batch_rows=4, length_window=w)) for w in (1, 4)}
    assert records[4][0]["length_window"] == 4 and records[1][0]["length_window"] == 1
    last = lambda rs: [r for r in rs if r["event"] == "eval"][-1]
    assert last(records[4])["trained_tokens"] == last(records[1])["trained_tokens"]  # the same rows, each once
    assert last(records[4])["positions"] == last(records[1])["positions"]
    padded = {w: last(records[w])["positions_with_padding"] for w in (1, 4)}
    assert last(records[1])["positions"] < padded[4] < padded[1]  # and less padding forwarded with them


def test_micro_batches_give_the_step_of_one_batch(files, tmp_path):
    """Four passes of two rows are one optimizer step over the same eight rows, though each pass is cut to its own
    longest row: the loop counts the assistant's tokens over the whole step before the first forward."""
    evals = lambda **how: [r for r in sft.train(_args(files, tmp_path / f"{len(how)}.jsonl", **how)) if r["event"] == "eval"]
    for a, b in zip(evals(), evals(batch_rows=2, micro_batches=4)):
        assert a["trained_tokens"] == b["trained_tokens"] and a["positions"] == b["positions"]
        assert b["held_out"]["chat"]["kl"] == pytest.approx(a["held_out"]["chat"]["kl"], rel=2e-3)
        assert a["train_kl"] is None or b["train_kl"] == pytest.approx(a["train_kl"], rel=2e-3)


def test_a_student_with_its_tables_on_a_grid_trains_under_its_16_bit_sibling(files, tmp_path):
    """The real student holds its vocabulary tables on the sixteen-level grid and may compute in 16 bits: the stage
    takes the saved start's contract from its manifest, runs under the sibling it is asked for, trains the tables'
    scales and latents with the linears', and saves under the contract it ran in."""
    two_bit_start(files["teacher"], tmp_path / "student", tables=True)
    records = sft.train(_args(files, tmp_path / "v4.jsonl", student=str(tmp_path / "student"), compute="bf16", steps=4,
                              eval_every=2, save=str(tmp_path / "out")))
    start, evals = records[0], [r for r in records if r["event"] == "eval"]
    assert start["precision"] == "w2-h32-v4-bf16" and len(evals) == 3
    assert all(math.isfinite(e["held_out"]["chat"]["kl"]) for e in evals) and evals[-1]["codes_changed"] > 0
    model, manifest = ck.load(tmp_path / "out")
    assert manifest["precision"] == "w2-h32-v4-bf16" and "lm_head.w2_rho" in manifest["lineage"]["trainable"]
    with pytest.raises(ValueError, match="unknown compute dtype"):
        sft.train(_args(files, tmp_path / "x.jsonl", compute="fp16"))


def test_a_mask_is_refused_unless_it_is_the_mask_of_these_rows(files, tmp_path):
    rows, trained, length, part = _chat(8, 5)
    good = lambda **changes: sft.check_chat(**{**dict(rows=rows, trained=trained, length=length, part=part, parts=PARTS), **changes})
    good()
    first, padded, none = trained.clone(), trained.clone(), trained.clone()
    first[2, 0], none[4] = True, False
    short = int(length.argmin())
    assert int(length[short]) < 17
    padded[short, int(length[short])] = True
    for bad, why in ((first, "first token or on its padding"), (padded, "first token or on its padding"),
                     (none, "at least one trained token")):
        with pytest.raises(ValueError, match=why):
            good(trained=bad)
    with pytest.raises(ValueError, match="bool"):
        good(trained=trained.float())
    with pytest.raises(ValueError, match="between 2 and 17"):
        good(length=length + 17)
    with pytest.raises(ValueError, match="named parts"):
        good(part=part + 1)
    with pytest.raises(ValueError, match="mask of other token rows"):
        sft.read_chat(files["held"]["rows"], files["train"]["mask"])
    with pytest.raises(ValueError, match="not a chat-rows mask"):
        sft.read_chat(files["held"]["rows"], files["held"]["targets"])


def test_a_run_is_refused_unless_its_inputs_belong_together(files, tmp_path):
    held = files["held"]
    with pytest.raises(ValueError, match="not a quantized student"):  # the 16-bit teacher is not a student
        sft.train(_args(files, tmp_path / "x.jsonl", student=str(files["teacher"])))
    with pytest.raises(ValueError, match="other token rows"):  # targets taken on other rows
        sft.train(_args(files, tmp_path / "x.jsonl", targets=str(held["targets"])))
    with pytest.raises(ValueError, match="distinct names"):
        sft.train(_args(files, tmp_path / "x.jsonl", held_out=2 * [["chat", str(held["rows"]), str(held["mask"]), str(held["targets"])]]))
    with pytest.raises(ValueError, match="distils at"):
        sft.train(_args(files, tmp_path / "x.jsonl", temperature=2.0))
    with pytest.raises(ValueError, match="cannot fill a step"):
        sft.train(_args(files, tmp_path / "x.jsonl", batch_rows=64))
    for steps in ([0], [4], [2, 9]):  # a student kept on the way is kept inside the run, beside a result
        with pytest.raises(ValueError, match="--save-at names steps inside the run"):
            sft.train(_args(files, tmp_path / "x.jsonl", steps=4, save_at=steps, save=str(tmp_path / "kept")))
    with pytest.raises(ValueError, match="--save-at names steps inside the run"):
        sft.train(_args(files, tmp_path / "x.jsonl", steps=4, save_at=[2]))
    (tmp_path / "taken-step-2").mkdir()
    with pytest.raises(FileExistsError, match="nothing is written over"):
        sft.train(_args(files, tmp_path / "x.jsonl", steps=4, save_at=[2], save=str(tmp_path / "taken")))
    for name in ("eval_every", "batch_rows", "micro_batches"):
        with pytest.raises(ValueError, match="is 1 or more"):
            sft.train(_args(files, tmp_path / "x.jsonl", **{name: 0}))
    other = tmp_path / "other-teacher"
    ck.save(km.build(tiny_config(), seed=3), other, precision="fp32")
    two_bit_start(other, tmp_path / "other-student")
    with pytest.raises(ValueError, match="is from teacher"):  # a student of another teacher than the targets'
        sft.train(_args(files, tmp_path / "x.jsonl", student=str(tmp_path / "other-student")))
    assert not (tmp_path / "x.jsonl").exists()


def test_the_command_line_runs_the_stage(files, tmp_path, capsys):
    train, held = files["train"], files["held"]
    assert sft.main(["train", "--student", str(files["student"]), "--rows", str(train["rows"]), "--mask", str(train["mask"]),
                     "--targets", str(train["targets"]), "--held-out", "chat", str(held["rows"]), str(held["mask"]),
                     str(held["targets"]), "--plain-held-out", str(files["all"]["rows"]), str(files["all"]["targets"]),
                     "--plain-rows", "4", "--steps", "2", "--eval-every", "1", "--log", str(tmp_path / "cli.jsonl"),
                     "--lr-latent", "1e-3", "--lr-scale", "1e-2"]) == 0
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [r["event"] for r in lines] == ["eval", "eval", "eval", "end"]
    assert set(lines[0]["held_out"]) == {"chat", "plain"}


@pytest.mark.parametrize("device", ["mps", "cuda"])
def test_the_stage_runs_on_an_accelerator_and_scores_what_the_cpu_scores(files, tmp_path, device):
    if not (torch.backends.mps.is_available() if device == "mps" else torch.cuda.is_available()):
        pytest.skip(f"{device.upper()} hardware unavailable")
    evals = lambda where: [r for r in sft.train(_args(files, tmp_path / f"{where}.jsonl", device=where, batch_rows=4,
                                                      micro_batches=2)) if r["event"] == "eval"]
    on_device, on_cpu = evals(device), evals("cpu")
    assert on_device[0]["held_out"]["chat"]["kl"] == pytest.approx(on_cpu[0]["held_out"]["chat"]["kl"], abs=1e-4)
    assert all(math.isfinite(e["held_out"]["chat"]["kl"]) and e["peak_memory_bytes"] > 0 for e in on_device)
    assert all(e["train_kl"] > 0 and e["positions_per_second"] > 0 for e in on_device[1:])


def test_a_student_on_frozen_code_grids_trains_its_grids_parts_and_saves_held(files, tmp_path):
    """SFT on a student held on frozen-code grids (`frozen_code_start`): with a rate for each kind the grids' parts
    move and nothing else does, and the saved student carries the site map, loads held, and scores what the run last
    scored. The log counts the rotation's angles among those that train and says how far they have moved. Without
    --lr-vq there is nothing to train: refused before the run has a log."""
    frozen_code_start(files["teacher"], tmp_path / "start")
    rates = {"codebook": 1e-2, "row_scales": 1e-2, "affine_scales": 1e-2, "affine_mins": 1e-2, "rotation": 1e-3}
    records = sft.train(_args(files, tmp_path / "held.jsonl", student=str(tmp_path / "start"), save=str(tmp_path / "out"),
                              lr_vq=[f"{k}={v}" for k, v in rates.items()]))
    start, evals = records[0], [r for r in records if r["event"] == "eval"]
    assert start["frozen_code_parameters"] == 16 and start["two_bit_linears"] == 0 and start["lr_vq"] == rates
    assert evals[-1]["held_out"]["chat"]["kl"] != evals[0]["held_out"]["chat"]["kl"]
    before, _ = ck.load(tmp_path / "start")
    after, manifest = ck.load(tmp_path / "out")
    assert ck.read_frozen_codes(tmp_path / "out", manifest) == frozen_code_sites()
    a, b = km.stored_state(before), km.stored_state(after)
    trained = {n for names in vq.trained_names(after).values() for n in names}
    assert {n for n in a if not torch.equal(a[n], b[n])} == trained
    held = sft.read_chat(files["held"]["rows"], files["held"]["mask"])
    targets = kt.load(files["held"]["targets"], rows=held.rows, teacher_digest=start["teacher_digest"])
    final = sft.evaluate(after, manifest["precision"], held, targets, batch_rows=8, device="cpu")
    assert final["kl"] == pytest.approx(evals[-1]["held_out"]["chat"]["kl"], abs=1e-6)
    angles = [after.get_parameter(n).detach() for n in vq.trained_names(after)["rotation"]]
    assert start["angles_trained"] == sum(a.numel() for a in angles) > 0 and start["lr_vq_absent"] == []
    assert evals[0]["rotation_largest_angle"] == 0.0
    assert all(e["codes_changed"] is None for e in evals)  # no two-bit codes to change: not "none of them changed"
    assert evals[-1]["rotation_largest_angle"] == pytest.approx(max(float(a.abs().max()) for a in angles))
    assert evals[-1]["rotation_largest_angle"] >= evals[-1]["rotation_rms_angle"] > 0
    with pytest.raises(ValueError, match="nothing to train"):
        sft.train(_args(files, tmp_path / "none.jsonl", student=str(tmp_path / "start"), steps=1))
    assert not (tmp_path / "none.jsonl").exists()


def test_a_rate_for_a_part_the_student_does_not_have_is_logged_as_absent_not_as_training(files, tmp_path):
    """`--lr-vq` with a kind the student has no part of: the run goes on with the kinds it has, and its start line gives
    their rates alone and names the others. A rotation without a rate is held, and is logged so."""
    only = vq.SiteMap({r".*\.self_attn\.[qkvo]_proj\.weight": vq.Site(vq.Affine(bits=3, group=16))})
    frozen_code_start(files["teacher"], tmp_path / "affine", sites=only)
    frozen_code_start(files["teacher"], tmp_path / "start")
    asked = ["codebook=1e-2", "affine_scales=1e-2"]
    run = lambda name, student, rates: sft.train(_args(files, tmp_path / f"{name}.jsonl", student=str(student), steps=1,
                                                      eval_every=1, lr_vq=rates))
    affine = run("affine", tmp_path / "affine", asked)
    assert affine[0]["lr_vq"] == {"affine_scales": 1e-2} and affine[0]["lr_vq_absent"] == ["codebook"]
    two_bit = run("two-bit", files["student"], asked)
    assert two_bit[0]["lr_vq"] is None and two_bit[0]["lr_vq_absent"] == ["affine_scales", "codebook"]
    both = run("both", tmp_path / "start", asked)
    assert both[0]["lr_vq"] == {"codebook": 1e-2, "affine_scales": 1e-2} and both[0]["lr_vq_absent"] == []
    for records in (affine, two_bit, both):
        assert records[0]["angles_trained"] == 0
        assert all(e["rotation_largest_angle"] is None for e in records if e["event"] == "eval")


def _schedule(path, names, steps):
    sft.write_schedule(path, names, steps)
    return str(path)


def _epochs(length, steps, step_rows, seed=0, window=1):
    """The rows a run of one set reads, step by step: its epochs' orders (`sft.epoch_order`), cut into steps."""
    out, per_epoch, order = [], len(length) - len(length) % step_rows, None
    for step in range(steps):
        epoch, position = divmod(step * step_rows, per_epoch)
        if position == 0:
            order = sft.epoch_order(length, step_rows, seed, epoch, window)
        out.append(order[position:position + step_rows])
    return out


def _wider(files, root, extra=8):
    """The training rows again, each padded to a width `extra` tokens wider, with their mask and their own targets:
    the same rows in a file of another width."""
    chat = sft.read_chat(files["train"]["rows"], files["train"]["mask"])
    n, width = chat.rows.shape
    rows = torch.cat([chat.rows, torch.full((n, extra), PAD, dtype=chat.rows.dtype)], 1)
    trained = torch.cat([chat.trained, torch.zeros(n, extra, dtype=torch.bool)], 1)
    paths = {"rows": root / "wide.safetensors", "mask": root / "wide.mask.safetensors", "targets": root / "wide.teacher.safetensors"}
    save_file({"input_ids": rows.int()}, str(paths["rows"]))
    sft.write_mask(paths["mask"], rows, trained, chat.length, chat.part, chat.parts)
    distill.take_targets(files["teacher"], paths["rows"], paths["targets"], k=32)
    return paths


def _set(name, paths, batch_rows, micro_batches):
    return [name, str(paths["rows"]), str(paths["mask"]), str(paths["targets"]), str(batch_rows), str(micro_batches)]


def _evals(records):
    return [r for r in records if r["event"] == "eval"]


def test_a_schedule_of_the_epochs_rows_is_the_run_of_one_set(files, tmp_path):
    """A schedule that names, for every step, the rows the run of one set reads (its epochs with --length-window 4)
    is that run: the same readings to the bit, the same counts, the same student. Its records say which set each step
    read. Negative control: the same steps in another order end at another student."""
    chat = sft.read_chat(files["train"]["rows"], files["train"]["mask"])
    steps = _epochs(chat.length, 12, 8, window=4)
    plan = _schedule(tmp_path / "plan.safetensors", [sft.MAIN], [(0, s) for s in steps])
    alone = sft.train(_args(files, tmp_path / "alone.jsonl", length_window=4, save=str(tmp_path / "alone")))
    planned = sft.train(_args(files, tmp_path / "planned.jsonl", schedule=plan, save=str(tmp_path / "planned")))
    start = planned[0]
    assert start["schedule"] == sft.read_schedule(plan).sha256 and alone[0]["schedule"] is None and alone[0]["sets"] is None
    assert start["sets"]["main"]["steps"] == 12 and start["sets"]["main"]["batch_rows"] == 8
    assert start["rows_left_out_per_epoch"] is None and alone[0]["rows_left_out_per_epoch"] == 0
    for a, b in zip(_evals(planned), _evals(alone), strict=True):
        for name in ("step", "trained_tokens", "positions", "positions_with_padding", "train_kl", "train_ce"):
            assert a[name] == b[name], name
        assert a["held_out"]["chat"]["kl"] == b["held_out"]["chat"]["kl"]
        assert a["steps_main"] == a["step"] and "steps_main" not in b
    a, b = (load_file(str(tmp_path / name / ck.WEIGHTS_FILE)) for name in ("planned", "alone"))
    assert a.keys() == b.keys() and all(torch.equal(a[n], b[n]) for n in a)
    turned = _schedule(tmp_path / "turned.safetensors", [sft.MAIN], [(0, s) for s in steps[::-1]])
    other = sft.train(_args(files, tmp_path / "turned.jsonl", schedule=turned))
    assert _evals(other)[-1]["trained_tokens"] == _evals(alone)[-1]["trained_tokens"]  # the same rows, each as often
    assert _evals(other)[-1]["held_out"]["chat"]["kl"] != _evals(alone)[-1]["held_out"]["chat"]["kl"]


def test_a_further_set_of_another_width_trains_with_its_own_passes_as_the_set_it_copies(files, tmp_path):
    """The training rows again in a file 8 tokens wider, with targets taken on that file, as a further set read in
    four passes of two rows: every other step reads it, with the rows the run of one set reads at that step. The run
    is that run (each pass is cut to its own longest row, the loop counts the step's tokens before its first
    forward): the same counts, readings within rounding. Each step's set is counted in the log."""
    wide = _wider(files, tmp_path)
    chat = sft.read_chat(files["train"]["rows"], files["train"]["mask"])
    steps = _epochs(chat.length, 12, 8)
    plan = _schedule(tmp_path / "plan.safetensors", [sft.MAIN, "wide"], [(i % 2, s) for i, s in enumerate(steps)])
    alone = _evals(sft.train(_args(files, tmp_path / "alone.jsonl")))
    records = sft.train(_args(files, tmp_path / "two.jsonl", schedule=plan, set=[_set("wide", wide, 2, 4)]))
    start, two = records[0], _evals(records)
    assert start["sets"]["wide"]["rows"] == [32, 25] and start["sets"]["wide"]["micro_batches"] == 4
    assert start["sets"]["wide"]["steps"] == start["sets"]["main"]["steps"] == 6
    assert two[-1]["steps_main"] == two[-1]["steps_wide"] == 6
    for a, b in zip(two, alone, strict=True):
        assert a["trained_tokens"] == b["trained_tokens"] and a["positions"] == b["positions"]
        assert a["held_out"]["chat"]["kl"] == pytest.approx(b["held_out"]["chat"]["kl"], rel=2e-3)
        assert b["train_kl"] is None or a["train_kl"] == pytest.approx(b["train_kl"], rel=2e-3)
    assert two[-1]["held_out"]["chat"]["kl"] != two[0]["held_out"]["chat"]["kl"]  # it trained


def test_plain_rows_are_replayed_as_a_set_whose_every_token_is_trained(files, tmp_path):
    """The pilot's rows as chat rows (every token but the first trained) are a set like any other: steps of them
    among the chat steps train on every position of their rows, and the counts say so. Negative control: without
    the replayed steps the run ends at another student."""
    plain = sft.read_chat(files["all"]["rows"], files["all"]["mask"])
    assert torch.equal(plain.trained[:, 1:], torch.ones(32, 16, dtype=torch.bool))
    chat = sft.read_chat(files["train"]["rows"], files["train"]["mask"])
    chats, replays = _epochs(chat.length, 8, 8), _epochs(plain.length, 4, 4, seed=5)
    steps = [(0, chats.pop(0)) if i % 3 != 2 else (1, replays.pop(0)) for i in range(12)]
    plan = _schedule(tmp_path / "plan.safetensors", [sft.MAIN, "replay"], steps)
    records = sft.train(_args(files, tmp_path / "replay.jsonl", schedule=plan, set=[_set("replay", files["all"], 4, 1)]))
    end = records[-1]
    assert end["steps_main"] == 8 and end["steps_replay"] == 4
    trained = sum(int(sft.read_chat(*(files[n][k] for k in ("rows", "mask"))).trained[s].sum())
                  for (which, s), n in ((step, ("train", "all")[step[0]]) for step in steps))
    assert end["trained_tokens"] == trained
    # A replayed row counts every position: its 16 positions are its 16 trained tokens.
    replayed = torch.cat([s for w, s in steps if w == 1])
    assert int(plain.trained[replayed].sum()) == int((plain.length[replayed] - 1).sum()) == 4 * 4 * 16
    assert end["positions"] == int((chat.length[torch.cat([s for w, s in steps if w == 0])] - 1).sum()) + 4 * 4 * 16
    without = sft.train(_args(files, tmp_path / "chat.jsonl", steps=8,
                              schedule=_schedule(tmp_path / "chat.safetensors", [sft.MAIN], [s for s in steps if s[0] == 0])))
    assert _evals(without)[-1]["held_out"]["chat"]["kl"] != _evals(records)[-1]["held_out"]["chat"]["kl"]


def test_the_chunked_head_gives_the_same_run_and_needs_its_certificate(files, tmp_path, monkeypatch):
    """--head-chunk N scores only the trained positions, the output layer N rows at a time: the same readings and
    student within the rounding of a sum taken in another order, and the records say it ran. Refused where the
    student's support record does not certify the output-layer split (G9), and refused when it is not a positive
    whole number."""
    whole = sft.train(_args(files, tmp_path / "whole.jsonl", save=str(tmp_path / "whole")))
    asked, step_loss = [], loop.step_loss
    monkeypatch.setattr(loop, "step_loss", lambda *a, **k: asked.append(k.get("head_chunk")) or step_loss(*a, **k))
    chunked = sft.train(_args(files, tmp_path / "chunked.jsonl", head_chunk=5, save=str(tmp_path / "chunked")))
    monkeypatch.undo()
    assert asked == [5] * 12  # every step took the chunked head
    assert chunked[0]["head_chunk"] == 5 and whole[0]["head_chunk"] is None
    for a, b in zip(_evals(chunked), _evals(whole), strict=True):
        assert a["trained_tokens"] == b["trained_tokens"]
        assert a["held_out"]["chat"]["kl"] == pytest.approx(b["held_out"]["chat"]["kl"], rel=1e-5)
        assert b["train_kl"] is None or a["train_kl"] == pytest.approx(b["train_kl"], rel=1e-5)
    a, b = (load_file(str(tmp_path / name / ck.WEIGHTS_FILE)) for name in ("chunked", "whole"))
    assert max(float((a[n].double() - b[n].double()).abs().max()) for n in a) <= 1e-5
    from kilearn import onboard
    monkeypatch.setattr(onboard, "certifies_head", lambda record: False)
    with pytest.raises(ValueError, match="G9"):
        sft.train(_args(files, tmp_path / "refused.jsonl", head_chunk=5))
    sft.train(_args(files, tmp_path / "allowed.jsonl", steps=1))  # without the chunked head the record is not asked
    for bad in (0, -3):
        with pytest.raises(ValueError, match="head_chunk"):
            sft.train(_args(files, tmp_path / "bad.jsonl", head_chunk=bad))
    assert not (tmp_path / "bad.jsonl").exists()


def test_a_schedule_is_refused_unless_it_fits_its_sets_and_the_run(files, tmp_path):
    """A schedule names distinct sets, the first the run's --rows, and a step's rows are distinct row numbers of its
    set; its tensors are the ones its header records. A run of several sets needs its schedule, takes no
    --length-window, and its schedule's sets, steps, rows and rows a step must be the run's. Each refused before
    the log is written."""
    rows = torch.arange(8)
    for names, steps, why in (([], [(0, rows)], "distinct sets"), (["wide"], [(0, rows)], "distinct sets"),
                              ([sft.MAIN, sft.MAIN], [(0, rows)], "distinct sets"), ([sft.MAIN], [], "at least one step"),
                              ([sft.MAIN], [(1, rows)], "names set 1"), ([sft.MAIN], [(0, torch.tensor([1, 1]))], "a row twice"),
                              ([sft.MAIN], [(0, rows.float())], "row numbers"), ([sft.MAIN], [(0, rows - 1)], "row numbers"),
                              ([sft.MAIN], [(0, torch.tensor([], dtype=torch.long))], "row numbers")):
        with pytest.raises(ValueError, match=why):
            sft.write_schedule(tmp_path / "x.safetensors", names, steps)
    good = _schedule(tmp_path / "good.safetensors", [sft.MAIN, "wide"], [(i % 2, rows + i) for i in range(4)])
    tampered = load_file(good)
    tampered["rows"][0] = 30
    from safetensors import safe_open
    with safe_open(good, framework="pt") as f:
        save_file(tampered, str(tmp_path / "tampered.safetensors"), metadata=f.metadata())
    with pytest.raises(ValueError, match="not the ones its header records"):
        sft.read_schedule(tmp_path / "tampered.safetensors")
    with pytest.raises(ValueError, match="not a chat-rows schedule"):
        sft.read_schedule(files["train"]["mask"])
    wide = _set("wide", files["train"], 8, 1)
    log = tmp_path / "x.jsonl"
    for changes, why in ((dict(set=[wide]), "--set needs --schedule"),
                         (dict(schedule=good, set=[wide], length_window=4), "--length-window orders"),
                         (dict(schedule=good, set=[wide, wide]), "distinct names"),
                         (dict(schedule=good, set=[_set(sft.MAIN, files["train"], 8, 1)]), "distinct names"),
                         (dict(schedule=good, set=[_set("wide", files["train"], "x", 1)]), "whole numbers"),
                         (dict(schedule=good, set=[_set("wide", files["train"], 8, 0)]), "1 or more"),
                         (dict(schedule=good, set=[_set("other", files["train"], 8, 1)]), "names the sets"),
                         (dict(schedule=good, set=[wide]), "has 4 steps; the run has --steps 12"),
                         (dict(schedule=good, set=[wide], steps=4, batch_rows=4), "whose step on 1 ranks is 4 rows"),
                         (dict(schedule=good, set=[_set("wide", files["held"], 8, 1)], steps=4), "which holds 8 rows"),
                         (dict(schedule=good, set=[_set("wide", files["train"], 8, 1)], steps=4,
                               targets=str(files["held"]["targets"])), "other token rows")):
        with pytest.raises(ValueError, match=why):
            sft.train(_args(files, log, **changes))
    assert not log.exists()
    records = sft.train(_args(files, log, schedule=good, set=[wide], steps=4))  # the schedule that fits runs
    assert records[-1]["steps_main"] == records[-1]["steps_wide"] == 2


def test_the_command_line_takes_sets_a_schedule_and_the_chunked_head(files, tmp_path, capsys):
    train, held = files["train"], files["held"]
    plan = _schedule(tmp_path / "plan.safetensors", [sft.MAIN, "replay"], [(0, torch.arange(8)), (1, torch.arange(4) + 9)])
    assert sft.main(["train", "--student", str(files["student"]), "--rows", str(train["rows"]), "--mask", str(train["mask"]),
                     "--targets", str(train["targets"]), "--held-out", "chat", str(held["rows"]), str(held["mask"]),
                     str(held["targets"]), "--set", *_set("replay", files["all"], 2, 2), "--schedule", plan,
                     "--head-chunk", "7", "--steps", "2", "--eval-every", "1", "--log", str(tmp_path / "cli.jsonl"),
                     "--lr-latent", "1e-3", "--lr-scale", "1e-2"]) == 0
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [r["event"] for r in lines] == ["eval", "eval", "eval", "end"]
    assert lines[-1]["steps_main"] == lines[-1]["steps_replay"] == 1
    start = json.loads((tmp_path / "cli.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert start["head_chunk"] == 7 and set(start["sets"]) == {"main", "replay"}
