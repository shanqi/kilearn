"""T0: the on-policy stages of a two-bit run (kilearn/w2/policy.py) on tiny models. The sampler draws from the
two-bit forward and records what it drew from; on-policy distillation with the student as its own teacher changes
nothing, and otherwise lowers the reverse KL at the student's own tokens; a verifiable reward rises with the
group-relative advantage and does not when the rewards are shuffled. Each claim has a negative control."""

import argparse
import contextlib
import json
import math
import shutil
import subprocess
import sys

import pytest
import torch
from safetensors.torch import load_file, save_file

from kilearn import checkpoint as ck
from kilearn import loop
from kilearn import manifest as mf
from kilearn import mesh as kmesh
from kilearn import model as km
from kilearn import params as kp
from kilearn import rollout as kr
from kilearn import signals as ks
from kilearn import teacher as kt
from kilearn import testing
from kilearn import w2
from kilearn.w2 import distill
from kilearn.w2 import policy, sft, vq

from kilearn.testing import frozen_code_sites, frozen_code_start, patched, tiny_config, two_bit_start

# The study shapes (conftest.py), and those whose support records its admissions read.
pytestmark = [pytest.mark.t0, pytest.mark.usefixtures("two_bit_shapes"),
              pytest.mark.shape_records("w2m4-h32-v4-fp32")]

W2 = "w2-h32-fp32"


def _prompts(path, n, seed, answers=None):
    g = torch.Generator().manual_seed(seed)
    tensors = {"input_ids": torch.randint(0, 255, (n, 6), generator=g).int(), "length": torch.randint(3, 7, (n,), generator=g).int()}
    if answers is not None:
        tensors["answers"] = answers
    save_file(tensors, str(path))
    return path


def _args(files, log, stage, **changes):
    values = dict(stage=stage, student=str(files["student"]), teacher=str(files["teacher"]), prompts=str(files["prompts"]),
                  held_out=str(files["held"]), log=str(log), plain_held_out=None, plain_rows=0, steps=20, eval_every=20,
                  eval_prompts=8, eval_samples=8, prompts_per_step=4, samples=16, pass_rows=64, max_new_tokens=8,
                  max_prompt_tokens=0, eos=None, compute="fp32", lr_floor=0.0, lr_rotation=None, rotation="basis",
                  coef=1.0, anchor=0.0, k=32, temperature=1.0, shuffle_rewards=False, check_update=False, fused=False,
                  lr_latent=1e-3, lr_scale=1e-2, warmup=0.1, max_grad_norm=None, seed=0, device="cpu", teacher_device=None,
                  save=None, stop_loops=False, distil=None, distil_rows=0, distil_weight=1.0)
    return argparse.Namespace(**{**values, **changes})


def _evals(records):
    return [r for r in records if r["event"] == "eval"]


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    """A 16-bit teacher trained a little, its two-bit student as the pilot saves it, prompts, and a student pushed
    away from the teacher: 20 steps of on-policy distillation with its sign turned (reverse KL 0.04 to 0.26). The
    quantized student sits at its floor; a student with room to come back is what the stage is shown on."""
    root = tmp_path_factory.mktemp("policy")
    model = km.build(tiny_config(), seed=0)
    rows = torch.randint(0, 256, (16, 17), generator=torch.Generator().manual_seed(7))
    loop.train(model, kp.Full(), iter(lambda: kt.rows_batch(rows), None), [ks.CrossEntropy()], "fp32", steps=30,
               optimizer=torch.optim.AdamW(model.parameters(), lr=3e-3))
    ck.save(model, root / "teacher", precision="fp32")
    two_bit_start(root / "teacher", root / "student")
    paths = {"root": root, "teacher": root / "teacher", "student": root / "student",
             "prompts": _prompts(root / "prompts.safetensors", 32, 1), "held": _prompts(root / "held.safetensors", 8, 2)}
    paths["away"] = _evals(policy.train(_args(paths, root / "away.jsonl", "opd", coef=-1.0, save=str(root / "drifted"))))
    paths["drifted"] = root / "drifted"
    return paths


def _models(files, student="student"):
    model, manifest = ck.load(files[student])
    teacher, _ = ck.load(files["teacher"])
    params, optimizer = distill.stage_optimizer(model, False, 1e-2, 1e-3)
    return model, teacher, loop.start(model, params, manifest["precision"], optimizer), optimizer


def _state(model):
    return {n: p.detach().clone() for n, p in model.named_parameters()}


def _moved(model, before):
    return max(float((p.detach() - before[n]).abs().max()) for n, p in model.named_parameters())


# --- the sampler ----------------------------------------------------------------------------------------------------


def test_the_sampler_draws_from_the_two_bit_forward_and_records_what_it_drew_from(files):
    """Token by token with the model's cache, under the student's contract: the tokens are the ones the reference
    sampler draws with the same seed (which reads the whole prefix again at every token), and the record is the
    two-bit forward's log-probability of each. Negative control: the 16-bit teacher gives the same tokens other
    log-probabilities, a hundred times further than the cache's rounding."""
    model, teacher, run, _ = _models(files)
    prompt = torch.tensor([5, 9, 200, 17])
    batch = policy.sample(model, prompt, 16, 8, seed=3, precision=W2)
    reference = kr.sample(model, prompt[None].repeat(16, 1), 8, seed=3, precision=W2)
    assert batch.input_ids.shape == (16, 11) and torch.equal(batch.input_ids, reference.input_ids)
    assert torch.equal(batch.loss_mask, reference.loss_mask) and int(batch.loss_mask.sum()) == 16 * 8
    assert not bool(batch.loss_mask[:, :3].any()) and torch.equal(batch.fields["sampler_temperature"], torch.ones(16))
    ours, record = kr.logprobs_of(model, batch, precision=W2), batch.fields["sampler_logprobs"]
    assert bool((record[:, :3] == 0).all()) and bool((record[:, 3:] < 0).all())
    # The incremental forward against the whole one: 2e-7 measured on log-probabilities of about −5.5.
    assert float((record - ours)[batch.loss_mask].abs().max()) < 1e-5
    theirs = kr.logprobs_of(teacher, batch, precision="fp32")
    assert float((record - theirs)[batch.loss_mask].abs().max()) > 1e-3
    # The record is what the step's importance ratio is against: the same format on both sides, nothing left out.
    fields = {**batch.fields, "advantages": torch.ones_like(record) * batch.loss_mask}
    out = loop.step_loss(model, [ks.Batch(batch.input_ids, batch.labels, batch.loss_mask, fields)],
                         [ks.PolicyGradient()], run.params, run.precision)
    assert out["weight"]["pg"] == 128 and out["masked"]["pg"] == 0.0
    again = policy.sample(model, prompt, 16, 8, seed=3, precision=W2)
    other = policy.sample(model, prompt, 16, 8, seed=4, precision=W2)
    assert torch.equal(again.input_ids, batch.input_ids) and not torch.equal(other.input_ids, batch.input_ids)
    assert model.training  # the modes are put back
    # While it writes, the sampler holds each two-bit linear's hard weight instead of making it at every token; it
    # lets go when it is done, so a weight changed afterwards is the weight the next forward uses.
    site = next(iter(policy.w2.linears(model).values()))
    assert "fast_weight" not in site.__dict__
    with policy.held_weights(model):
        held = site.fast_weight()
        assert site.fast_weight() is held and torch.equal(held, type(site).fast_weight(site))
    with torch.no_grad():
        site.weight.neg_()
    assert "fast_weight" not in site.__dict__ and torch.equal(site.fast_weight(), -held)
    changed = policy.sample(model, prompt, 16, 8, seed=3, precision=W2)
    assert not torch.equal(changed.fields["sampler_logprobs"], record)


def test_the_sampler_hands_the_output_layer_one_position_at_a_time(files):
    """The prompt's forward needs only the next token's logits. The output layer never sees more than one
    position, however long the prompt (a long reply being continued is a prompt of thousands of tokens, and its
    logits at every position would not fit a card), and the tokens and their record are the reference sampler's."""
    model, _, _, _ = _models(files)
    prompt = torch.tensor([1, 250, 3, 77, 12, 40, 9, 9, 31])
    widths = []
    handle = model.get_output_embeddings().register_forward_hook(lambda module, inputs, output: widths.append(inputs[0].shape[1]))
    try:
        batch = policy.sample(model, prompt, 4, 6, seed=3, precision=W2)
    finally:
        handle.remove()
    assert widths == [1] * 6
    reference = kr.sample(model, prompt[None].repeat(4, 1), 6, seed=3, precision=W2)
    assert torch.equal(batch.input_ids, reference.input_ids) and torch.equal(batch.labels, reference.labels)
    own = kr.logprobs_of(model, batch, precision=W2)
    assert float((batch.fields["sampler_logprobs"] - own)[batch.loss_mask].abs().max()) < 1e-5


def test_a_student_with_trained_signs_writes_what_its_forward_gives(files):
    """A two-bit linear whose rotation signs train hands its forward the flips it read; the held weight is the one
    made with them. With signs flipped the sampler still draws the reference sampler's tokens, and they are other
    tokens than the unflipped student's: the flips are in the weight that was held."""
    model, _, _, _ = _models(files)
    prompt = torch.tensor([5, 9, 200, 17])
    before = policy.sample(model, prompt, 16, 8, seed=3, precision=W2)
    names = policy.w2.train_signs(model)
    with torch.no_grad():
        for name in names:
            model.get_parameter(name)[::3].neg_()
    assert policy.w2.signs_flipped(model)[0] > 0
    batch = policy.sample(model, prompt, 16, 8, seed=3, precision=W2)
    reference = kr.sample(model, prompt[None].repeat(16, 1), 8, seed=3, precision=W2)
    assert torch.equal(batch.input_ids, reference.input_ids) and not torch.equal(batch.input_ids, before.input_ids)
    ours = kr.logprobs_of(model, batch, precision=W2)
    assert float((batch.fields["sampler_logprobs"] - ours)[batch.loss_mask].abs().max()) < 1e-5


@pytest.mark.parametrize("reading", ["basis", "layer"])
def test_a_student_with_a_turned_rotation_writes_what_its_forward_gives(files, reading):
    """A two-bit linear whose rotation trains hands its forward the turn it read; the held weight is the one made
    with it. With every angle moved the sampler still draws the reference sampler's tokens, in either reading of
    a trained rotation, and they are other tokens than the Hadamard student's: the turn is in what was held."""
    model, _, _, _ = _models(files)
    prompt = torch.tensor([5, 9, 200, 17])
    before = policy.sample(model, prompt, 16, 8, seed=3, precision=W2)
    g = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for name in policy.w2.train_rotation(model, reading):
            angles = model.get_parameter(name)
            angles.copy_(0.3 * torch.randn(angles.shape, generator=g))
    assert policy.w2.rotation_moved(model)[1] > 0.2
    batch = policy.sample(model, prompt, 16, 8, seed=3, precision=W2)
    reference = kr.sample(model, prompt[None].repeat(16, 1), 8, seed=3, precision=W2)
    assert torch.equal(batch.input_ids, reference.input_ids) and not torch.equal(batch.input_ids, before.input_ids)
    ours = kr.logprobs_of(model, batch, precision=W2)
    assert float((batch.fields["sampler_logprobs"] - ours)[batch.loss_mask].abs().max()) < 1e-5


def test_prompts_of_different_lengths_are_written_together_and_each_row_reads_only_its_own_prompt(files):
    """Three prompts of 3, 4 and 6 tokens in one batch, padded on the left under an attention mask. Each group comes
    back over its own unpadded sequences, and its record is the two-bit forward's log-probability of each token
    given that prompt alone. Negative control: the same padded batch without the mask gives the shortest prompt
    other logits than the prompt alone."""
    model, _, _, _ = _models(files)
    prompts = [torch.tensor([5, 9, 200]), torch.tensor([7, 7, 31, 2]), torch.tensor([1, 250, 3, 77, 12, 40])]
    groups = policy.sample_groups(model, prompts, 4, 8, seed=3, precision=W2)
    assert [g.input_ids.shape for g in groups] == [(4, 10), (4, 11), (4, 13)]
    for prompt, group in zip(prompts, groups):
        assert bool((group.input_ids[:, :len(prompt)] == prompt).all()) and int(group.loss_mask.sum()) == 32
        alone = kr.logprobs_of(model, group, precision=W2)
        assert float((group.fields["sampler_logprobs"] - alone)[group.loss_mask].abs().max()) < 1e-5
    assert not torch.equal(groups[0].labels[:, 2:], groups[1].labels[:, 3:])  # the groups are not copies of one another
    model.eval()
    with torch.no_grad(), kp.compute(W2, model):
        alone = model(input_ids=prompts[0][None]).logits[0, -1]
        padded = torch.cat([torch.zeros(1, 3, dtype=torch.long), prompts[0][None]], dim=1)
        seen = torch.tensor([[0, 0, 0, 1, 1, 1]])
        assert float((model(input_ids=padded, attention_mask=seen).logits[0, -1] - alone).abs().max()) < 1e-5
        assert float((model(input_ids=padded).logits[0, -1] - alone).abs().max()) > 1e-3
    with pytest.raises(ValueError, match="one row of token IDs"):
        policy.sample_groups(model, [], 2, 4, seed=0, precision=W2)


def test_a_student_with_its_tables_on_a_grid_writes_under_its_16_bit_sibling(files, tmp_path):
    """The real student holds its vocabulary tables on the sixteen-level grid and may compute in 16 bits. Its
    sampler holds the output head's hard weight too, in the compute dtype, and its record is the log-probability of
    each token under that same contract (bf16 matmuls: 2e-3 on the incremental forward against the whole one).
    Negative control: under the fp32 sibling the same tokens score further off than that. The stage then runs."""
    two_bit_start(files["teacher"], tmp_path / "student", tables=True)
    model, manifest = ck.load(tmp_path / "student")
    assert manifest["precision"] == "w2-h32-v4-fp32" and sorted(policy.w2.tables(model)) == ["lm_head", "model.embed_tokens"]
    bf16 = kp.sibling(manifest["precision"], "bf16")
    head = model.lm_head
    with policy.held_weights(model, torch.bfloat16):
        assert head.fast_weight().dtype == torch.bfloat16 and "fast_weight" in head.__dict__
        assert "fast_weight" not in model.model.embed_tokens.__dict__  # a lookup makes its own rows
    assert "fast_weight" not in head.__dict__
    prompts = [torch.tensor([5, 9, 200]), torch.tensor([1, 250, 3, 77, 12, 40])]
    for group in policy.sample_groups(model, prompts, 8, 8, seed=3, precision=bf16):
        record = group.fields["sampler_logprobs"]
        same = kr.logprobs_of(model, group, precision=bf16)
        other = kr.logprobs_of(model, group, precision=manifest["precision"])
        assert float((record - same)[group.loss_mask].abs().max()) < 2e-2
        assert float((record - other)[group.loss_mask].abs().mean()) > float((record - same)[group.loss_mask].abs().mean())
    changes = dict(student=str(tmp_path / "student"), compute="bf16", steps=2, eval_every=2, eval_prompts=4, check_update=True)
    evals = _evals(policy.train(_args(files, tmp_path / "opd.jsonl", "opd", **changes)))
    assert evals[-1]["masked_share"] < 0.01 and math.isfinite(evals[-1]["held_out"]["reverse_kl"]) and evals[-1]["codes_changed"] > 0
    with pytest.raises(ValueError, match="unknown compute dtype"):
        policy.train(_args(files, tmp_path / "x.jsonl", "opd", compute="fp16"))


def test_nothing_after_a_rows_end_carries_a_loss_and_sampling_stops_when_every_row_has_ended(files):
    model, _, _, _ = _models(files)
    prompt = torch.tensor([5, 9, 200, 17])
    free = policy.sample(model, prompt, 16, 8, seed=3, precision=W2)
    eos = int(free.labels[0, 5])  # the token row 0 wrote third: with it as the end, row 0 ends there
    batch = policy.sample(model, prompt, 16, 8, seed=3, precision=W2, eos_token_id=eos)
    assert torch.equal(batch.input_ids, free.input_ids)  # the same draws
    wrote = policy.responses(batch, eos)
    assert wrote[0] == (free.labels[0, 3:5].tolist(), True) and int(batch.loss_mask[0].sum()) == 3
    for row, (tokens, ended) in enumerate(wrote):
        written = free.labels[row, 3:].tolist()
        assert tokens == (written[:written.index(eos)] if ended else written) and ended == (eos in written)
        assert int(batch.loss_mask[row].sum()) == len(tokens) + ended
    # Every row ends at its first token when that token is the end: one token is drawn and sampling stops.
    first = policy.sample(model, prompt, 1, 8, seed=3, precision=W2, eos_token_id=int(free.labels[0, 3]))
    assert first.input_ids.shape == (1, 4) and policy.responses(first, int(free.labels[0, 3])) == [([], True)]
    # Two end tokens: a row ends at whichever comes first. Negative control: a row whose first token is the second
    # id writes on past it when the first id alone is the end.
    row, other = next((r, t) for r, t in enumerate(free.labels[:, 3].tolist()) if t != eos)
    both = policy.sample(model, prompt, 16, 8, seed=3, precision=W2, eos_token_id=[eos, other])
    for r, (tokens, ended) in enumerate(policy.responses(both, [eos, other])):
        written = free.labels[r, 3:].tolist()
        stop = min([written.index(t) for t in (other, eos) if t in written], default=None)
        assert tokens == written[:stop] and ended == (stop is not None)
        assert int(both.loss_mask[r].sum()) == len(tokens) + ended
    assert int(both.loss_mask[row].sum()) == 1 and int(batch.loss_mask[row].sum()) > 1
    with pytest.raises(ValueError, match="token ID, or several"):
        policy.sample(model, prompt, 2, 4, seed=0, precision=W2, eos_token_id=[])
    with pytest.raises(ValueError, match="one row of token IDs"):
        policy.sample(model, prompt[None], 2, 4, seed=0, precision=W2)
    with pytest.raises(ValueError, match="positive integers"):
        policy.sample(model, prompt, 0, 4, seed=0, precision=W2)


def test_rows_written_in_stages_are_the_models_own_text_each_to_its_own_end(files):
    """`sample_staged`: rows written to a first length together, those still writing continued together to twice
    that, and so on, each prompt to its own limit. One stage in one batch gives `sample_groups`'s tokens and
    records. In several stages and batches: no forward holds more positions or more rows than asked; a row's tokens stop at its
    end or at its prompt's limit and nothing after carries a loss; every written token's record is the model's own
    log-probability of it given the prompt and the text before it, whatever stage wrote it; the same seed writes
    the same rows. Negative control: a record shifted by one position is not that log-probability."""
    model, _, _, _ = _models(files)
    prompts = [torch.tensor([5, 9, 200]), torch.tensor([7, 7, 31, 2]), torch.tensor([1, 250, 3, 77, 12, 40])]
    free = policy.sample_groups(model, prompts, 4, 16, seed=3, precision=W2)
    eos = int(free[0].labels[0, 6])  # a token the first row writes: with it as the end, rows end at different lengths
    whole = policy.sample_groups(model, prompts, 4, 16, seed=3, precision=W2, eos_token_id=eos)
    one = policy.sample_staged(model, prompts, 4, [16] * 3, seed=3, precision=W2, eos_token_id=eos, first=16)
    for a, b in zip(one, whole):
        assert policy.responses(a, eos) == policy.responses(b, eos)
        assert torch.allclose(a.fields["sampler_logprobs"][a.loss_mask], b.fields["sampler_logprobs"][b.loss_mask], atol=1e-6)
    assert len({int(b.loss_mask[row].sum()) for b in whole for row in range(4)}) > 2  # the rows do end at different lengths
    calls, real = [], policy.sample_groups

    def counted(m, starts, rows, new, **how):
        calls.append((len(starts) * rows, max(len(p) for p in starts) + new, new))
        return real(m, starts, rows, new, **how)

    limits = [16, 6, 9]
    with patched(w2, sample_groups=counted):
        staged = policy.sample_staged(model, prompts, 4, limits, seed=3, precision=W2, eos_token_id=eos, first=4, positions=60)
    assert len(calls) > 3 and calls[0][2] == 4
    assert {4, 8} <= {new for _, _, new in calls} <= {1, 2, 4, 8}  # limits 9 and 6 can clip the last draw
    assert all(rows * width <= 60 for rows, width, _ in calls) and calls[0][0] < 12  # the first stage alone is several batches
    for group, prompt, limit in zip(staged, prompts, limits):
        n = len(prompt)
        assert bool((group.input_ids[:, :n] == prompt).all())
        for row in range(4):
            tokens = group.labels[row][group.loss_mask[row]].tolist()
            assert tokens and eos not in tokens[:-1] and (tokens[-1] == eos or len(tokens) == limit) and len(tokens) <= limit
            assert bool(group.loss_mask[row, n - 1:n - 1 + len(tokens)].all())  # one run, from the prompt's last position
        own = kr.logprobs_of(model, group, precision=W2)
        assert float((group.fields["sampler_logprobs"] - own)[group.loss_mask].abs().max()) < 1e-5
        shifted = torch.roll(group.fields["sampler_logprobs"], 1, dims=1)
        assert float((shifted - own)[group.loss_mask].abs().max()) > 1e-2
    assert max(int(g.loss_mask.sum(1).max()) for g in staged) > 8  # some row was written through three stages
    again = policy.sample_staged(model, prompts, 4, limits, seed=3, precision=W2, eos_token_id=eos, first=4, positions=60)
    assert all(torch.equal(a.labels, b.labels) and torch.equal(a.loss_mask, b.loss_mask) for a, b in zip(again, staged))
    other = policy.sample_staged(model, prompts, 4, limits, seed=4, precision=W2, eos_token_id=eos, first=4, positions=60)
    assert any(a.labels.shape != b.labels.shape or not torch.equal(a.labels, b.labels) for a, b in zip(other, staged))
    # The end as a list of one is the same end; with two ends a row stops at whichever it writes first, in whatever
    # stage it writes it, and is not continued in the next stage.
    listed = policy.sample_staged(model, prompts, 4, limits, seed=3, precision=W2, eos_token_id=[eos], first=4, positions=60)
    assert all(torch.equal(a.labels, b.labels) and torch.equal(a.loss_mask, b.loss_mask) for a, b in zip(listed, staged))
    second = next(t for g in staged for row in range(4) for t in g.labels[row][g.loss_mask[row]].tolist()[1:] if t != eos)
    both = policy.sample_staged(model, prompts, 4, limits, seed=3, precision=W2, eos_token_id=[eos, second], first=4, positions=60)
    stopped_on_second = 0
    for group, limit in zip(both, limits):
        for row in range(4):
            tokens = group.labels[row][group.loss_mask[row]].tolist()
            assert not {eos, second} & set(tokens[:-1]) and (tokens[-1] in (eos, second) or len(tokens) == limit)
            assert policy.responses(group, [eos, second])[row][1] == (tokens[-1] in (eos, second))
            stopped_on_second += tokens[-1] == second
    assert stopped_on_second  # the second end did end some row
    # A row whose end, given in a list, is the last token of a stage ends there: it is not continued in the next.
    # (A stage of one batch draws as `sample_groups` does, so the row's first four tokens are `free`'s.)
    row, written = next((r, free[0].labels[r, 2:6].tolist()) for r in range(4)
                        if free[0].labels[r, 5] not in free[0].labels[r, 2:5].tolist())
    edge = policy.sample_staged(model, prompts, 4, [16] * 3, seed=3, precision=W2, eos_token_id=[written[-1]], first=4)
    assert edge[0].labels[row][edge[0].loss_mask[row]].tolist() == written
    # A bound on the rows a forward holds, beside the one on positions: no forward holds more, and the rows are whole.
    del calls[:]
    with patched(w2, sample_groups=counted):
        few = policy.sample_staged(model, prompts, 4, limits, seed=3, precision=W2, eos_token_id=eos, first=4, positions=60,
                                   together=3)
    assert calls and all(rows <= 3 and rows * width <= 60 for rows, width, _ in calls) and any(rows == 3 for rows, _, _ in calls)
    for group in few:
        own = kr.logprobs_of(model, group, precision=W2)
        assert float((group.fields["sampler_logprobs"] - own)[group.loss_mask].abs().max()) < 1e-5
    # The prompt pass's bound (PREFILL_POSITIONS): no forward reads more than that many positions of text at once
    # (rows times the longest text so far), and the rows are still the model's own text.
    read = []

    def reading(m, starts, rows, new, **how):
        read.append(len(starts) * rows * max(len(p) for p in starts))
        return real(m, starts, rows, new, **how)

    with patched(w2, PREFILL_POSITIONS=24, sample_groups=reading):
        bounded = policy.sample_staged(model, prompts, 4, limits, seed=3, precision=W2, eos_token_id=eos, first=4, positions=60)
    assert read and all(n <= 24 or n // 4 <= 24 for n in read) and max(read) <= 24
    for group in bounded:
        own = kr.logprobs_of(model, group, precision=W2)
        assert float((group.fields["sampler_logprobs"] - own)[group.loss_mask].abs().max()) < 1e-5
    with pytest.raises(ValueError, match="one positive integer a prompt"):
        policy.sample_staged(model, prompts, 4, [16, 16], seed=3, precision=W2)


def test_staged_decode_skips_only_tokens_past_every_limit_in_the_batch(files):
    model, _, _, _ = _models(files)
    prompts = [torch.tensor([i, 9, 200]) for i in range(4)]
    limits = [1, 2, 6, 12]
    run = dict(seed=3, precision=W2, first=4, positions=30, together=3, stop_loops=True)
    # Rounding each limit up to its stage boundary reproduces the old full-stage draws.
    # Each row leaves in the same stage; use the retained prefix of those draws as the reference.
    full = policy.sample_staged(model, prompts, 2, [4, 4, 8, 16], **run)
    calls, sample = [], policy.sample_groups

    def counted(m, starts, rows, new, **how):
        calls.append(new)
        return sample(m, starts, rows, new, **how)

    with patched(w2, sample_groups=counted):
        capped = policy.sample_staged(model, prompts, 2, limits, **run)
    # The first batch mixes limits 1 and 2. The last two rows would fit together at the
    # shorter budget, but must keep their original batches and independent draw seeds.
    assert calls == [2, 4, 4, 2, 4, 4, 4]
    for prompt, limit, got, original in zip(prompts, limits, capped, full, strict=True):
        width = len(prompt) - 1 + limit
        assert torch.equal(got.input_ids, original.input_ids[:, :width])
        assert torch.equal(got.labels, original.labels[:, :width])
        assert torch.equal(got.loss_mask, original.loss_mask[:, :width])
        assert torch.equal(got.fields["sampler_logprobs"], original.fields["sampler_logprobs"][:, :width])


@pytest.mark.parametrize("block,width,moved", [(32, 64, 0.3), (128, 256, 0.3), (1024, 2048, 0.3), (32, 64, 0.0), (1024, 2048, 0.0)],
                         ids=["matrix", "staged", "wide", "hadamard", "wide-hadamard"])
def test_a_readers_held_rotation_is_the_forwards_own_in_one_product(block, width, moved):
    """`w2.hold_rotation`: a two-bit linear that only reads turns its input by one product with its block's matrix.
    Where a trained rotation is a matrix product already (a narrow block) the output is the forward's to the bit;
    for a wide block and for the fixed Hadamard rotation it is the staged rotation's to fp32 rounding, with the
    weight in the same basis (a moved rotation's master is still taken there). With the weight held as a writer
    holds it, no stage of the transform runs; a
    forward that would train is refused; another matrix is another forward; released, the forward is its own
    again. Under 16-bit compute the two agree to the product's rounding."""
    w2 = policy.w2
    torch.manual_seed(0)
    base = torch.nn.Linear(width, 6, bias=False)
    with torch.no_grad():
        base.weight.mul_(torch.rand(6, 1) * 3 + 0.2)
    module = w2.W2Linear(base, w2.Scheme("w2", f"signed-fwht{block}"), w2.seeded_signs(width, 3))
    if moved:
        angles = torch.randn(w2.angle_shape(block), generator=torch.Generator().manual_seed(1)) * moved
        module.register_parameter(w2.ANGLES["basis"], torch.nn.Parameter(angles))
    model = torch.nn.Sequential(module)
    x = torch.randn(5, 3, width, generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        plain = model(x)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            narrow = model(x).float()
        assert w2.hold_rotation(model) == 1
        held = model(x)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            narrow_held = model(x).float()
    scale = float(plain.abs().max())
    if moved and block <= w2.DENSE_BLOCK:
        assert torch.equal(held, plain)
    assert float((held - plain).abs().max()) < 2e-5 * scale
    assert float((narrow_held - narrow).abs().max()) < 0.05 * scale and float((narrow - plain).abs().max()) < 0.05 * scale

    def never(*args, **kwargs):
        raise AssertionError("a stage of the transform ran in a held rotation's forward")

    stages = dict.fromkeys(("_staged", "_fwht", "_butterfly", "_mix_stage"), never)
    # As a writer reads: the weight made once, in its basis. Every module of w2 that binds a stage has it patched.
    with torch.no_grad(), policy.held_weights(model), patched(w2, **stages):
        assert torch.equal(model(x), held)
        holding = module.__dict__.pop(w2.HELD_ROTATION)  # the positive control: not held, a stage runs and is caught
        with pytest.raises(AssertionError, match="a stage of the transform ran"):
            model(x)
        module.__dict__[w2.HELD_ROTATION] = holding
    with pytest.raises(ValueError, match="a reader's"):
        model(x)
    matrix, turn, was, mark = module.__dict__[w2.HELD_ROTATION]
    module.__dict__[w2.HELD_ROTATION] = (torch.roll(matrix, 1, 0), turn, was, mark)
    with torch.no_grad():
        assert float((model(x) - plain).abs().max()) > 1e-2 * scale
    w2.release_rotation(model)
    with torch.no_grad():
        assert torch.equal(model(x), plain)
    assert model(x).requires_grad
    if moved:
        # Angles written again after the hold (an optimizer's step, a load into the same tensor): the held matrix
        # is no longer theirs, and the forward says so; held again, it is the new angles' forward.
        w2.hold_rotation(model)
        with torch.no_grad():
            module._parameters[w2.ANGLES["basis"]].mul_(0.5)
            with pytest.raises(ValueError, match="angles changed under a held rotation"):
                model(x)
            w2.release_rotation(model)
            other = model(x)
            w2.hold_rotation(model)
            assert float((model(x) - other).abs().max()) < 2e-5 * scale and float((other - plain).abs().max()) > 1e-3 * scale
        w2.release_rotation(model)
    # Two linears whose angles hold the same numbers share one matrix; other numbers get their own.
    twin = w2.W2Linear(base, w2.Scheme("w2", f"signed-fwht{block}"), w2.seeded_signs(width, 3))
    far = w2.W2Linear(base, w2.Scheme("w2", f"signed-fwht{block}"), w2.seeded_signs(width, 3))
    if moved:
        twin.register_buffer("w2_angles", module.angles().detach().clone())
    far.register_buffer("w2_angles", torch.full(w2.angle_shape(block), 0.1))
    three = torch.nn.ModuleList([module, twin, far])
    assert w2.hold_rotation(three) == 2
    assert module.__dict__[w2.HELD_ROTATION][0] is twin.__dict__[w2.HELD_ROTATION][0]
    w2.release_rotation(three)
    # Where fp32 products may run at reduced precision (TF32), nothing is held.
    was = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        with pytest.raises(ValueError, match="TF32"):
            w2.hold_rotation(model)
    finally:
        torch.set_float32_matmul_precision(was)
    assert w2.HELD_ROTATION not in module.__dict__


def test_a_writer_asked_to_holds_its_rotation_with_its_weights_and_writes_the_same_step(files, tmp_path):
    """--hold-rotation: a writer's student holds every rotated linear's rotation from the moment it is loaded, and
    says so in its log; the logits are the plain forward's to fp32 rounding, and the step it writes is the step
    written without the option (the same tokens, the same record to rounding). Without the option nothing is held."""
    w2 = policy.w2
    model, manifest = ck.load(files["student"])
    precision = manifest["precision"]
    batch = policy.sample(model, torch.arange(8, 14), 3, 5, seed=3, precision=precision)
    before = policy._logits(model, precision, batch)
    policy.hold_for_good(model, kp.contract(precision).compute, rotation=True)
    sites = [m for m in policy._sites(model) if m.block is not None]
    assert sites and all(w2.HELD_ROTATION in m.__dict__ for m in sites)
    after = policy._logits(model, precision, batch)
    assert float((after - before).abs().max()) < 1e-4 * float(before.abs().max())
    seen, real = [], policy.hold_for_good

    def spied(model, dtype=None, *, rotation=False, product="fp32", islands=()):
        freed = real(model, dtype, rotation=rotation, product=product, islands=islands)
        seen.append((rotation, sum(w2.HELD_ROTATION in m.__dict__ for m in policy._sites(model))))
        return freed

    steps = {}
    for name, hold in (("plain", False), ("held", True)):
        folder = tmp_path / name
        args = _args(files, tmp_path / f"{name}.jsonl", "opd", rollouts=str(folder), steps=2, refresh=2, writer=0,
                     writers=1, wait_minutes=0.02, lag=0, prompts_per_step=4, samples=4, eval_prompts=2,
                     eval_samples=2, hold_rotation=hold)
        # The run's record, as the trainers write it at their start: a writer writes nothing before it.
        policy._claim(folder, manifest["digest"], policy._written_under(args, policy.read_prompts(files["prompts"])), None)
        with patched(w2, hold_for_good=spied), pytest.raises(TimeoutError, match="no student version"):
            policy.write(args)  # no trainer here publishes the run's end
        records = [json.loads(line) for line in (tmp_path / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]
        assert [r["rotation_held"] for r in records if r["event"] == "loaded"] == [hold]
        assert records[0]["event"] == "start" and records[0]["rotation_held"] is hold and records[0]["rotation_products_to"] == w2.DENSE_BLOCK
        assert [r["step"] for r in records if r["event"] == "written"] == [0, 1]
        steps[name] = [policy.read_step(policy.step_file(folder, step), "cpu")[0] for step in range(2)]
    assert seen == [(False, 0), (True, len(sites))]
    for a, b in zip(steps["plain"], steps["held"]):
        for g, h in zip(a, b):
            assert torch.equal(g.labels, h.labels) and torch.equal(g.loss_mask, h.loss_mask)
            assert float((g.fields["sampler_logprobs"] - h.fields["sampler_logprobs"]).abs().max()) < 1e-4


def test_a_model_decoding_in_fixed_shapes_writes_what_the_growing_cache_writes(files, monkeypatch):
    """`decode_in_graphs`: the prompt's forward fills the model's static cache, and every token's forward reads it in
    fixed shapes (`_StaticStep`; replayed as a CUDA graph on a GPU, run as it is here). Padded prompts under a mask,
    one prompt with none, and rows written in stages all draw the growing cache's tokens with the same seeds, and
    each record is the two-bit forward's log-probability to fp32 rounding. Negative control: a step that leaves the
    slot it writes out of the mask reads other logits. Asked off, the model decodes with the growing cache again."""
    model, manifest = ck.load(files["student"])
    precision = manifest["precision"]
    prompts = [torch.tensor([5, 9, 200]), torch.tensor([7, 7, 31, 2]), torch.tensor([1, 250, 3, 77, 12, 40])]
    steps, real = [], policy._StaticStep

    def counted(*args, **kwargs):
        steps.append(args[-1])  # whether it would capture
        return real(*args, **kwargs)

    assert not policy._capture(torch.device("cpu"))
    reference = None
    with patched(w2, _StaticStep=counted):
        for case in (prompts, prompts[2:]):
            growing = policy.sample_groups(model, case, 4, 8, seed=3, precision=precision)
            reference = reference or growing
            policy.decode_in_graphs(model)
            fixed = policy.sample_groups(model, case, 4, 8, seed=3, precision=precision)
            policy.decode_in_graphs(model, False)
            for g, h in zip(growing, fixed):
                assert torch.equal(g.input_ids, h.input_ids) and torch.equal(g.labels, h.labels) and torch.equal(g.loss_mask, h.loss_mask)
                assert float((g.fields["sampler_logprobs"] - h.fields["sampler_logprobs"]).abs().max()) < 1e-5
                own = kr.logprobs_of(model, h, precision=precision)
                assert float((h.fields["sampler_logprobs"] - own)[h.loss_mask].abs().max()) < 1e-5
        assert steps == [False, False]
        limits = [10, 6, 12]
        growing = policy.sample_staged(model, prompts, 2, limits, seed=5, precision=precision, first=4)
        policy.decode_in_graphs(model)
        fixed = policy.sample_staged(model, prompts, 2, limits, seed=5, precision=precision, first=4)
    for g, h in zip(growing, fixed):
        assert torch.equal(g.labels, h.labels) and torch.equal(g.loss_mask, h.loss_mask)
        assert float((g.fields["sampler_logprobs"] - h.fields["sampler_logprobs"]).abs().max()) < 1e-5
    assert len(steps) > 2 and policy.DECODE_GRAPHS in model.__dict__

    def blind(self, token):  # the token's own slot left out of the mask: it reads what it writes without its keys
        self.token.copy_(token)
        self.position.fill_(self.at)
        self.at += 1
        return self._forward()

    monkeypatch.setattr(real, "__call__", blind)
    off = policy.sample_groups(model, prompts, 4, 8, seed=3, precision=precision)
    first = [float((g.fields["sampler_logprobs"][:, len(p) - 1] - h.fields["sampler_logprobs"][:, len(p) - 1]).abs().max())
             for p, g, h in zip(prompts, reference, off)]
    later = [float((g.fields["sampler_logprobs"] - h.fields["sampler_logprobs"])[g.loss_mask & h.loss_mask].abs().max())
             for g, h in zip(reference, off)]
    assert max(first) < 1e-5 and max(later) > 1e-3  # the first token is the prompt's forward's; every later one is a step's
    policy.decode_in_graphs(model, False)
    assert policy.DECODE_GRAPHS not in model.__dict__


def test_fixed_shape_decode_under_a_bf16_contract_keeps_keys_and_values_in_their_own_dtypes(files):
    """Under a bf16 contract the keys leave their norm and rotation in fp32 and the values their projection in bf16.
    The static cache keeps each in its own dtype, as the growing cache does (`_static_cache`; transformers alone
    makes both fp32 slots, and a 27B writer's first card run failed on copying bf16 values into them). The fixed
    shapes then draw the growing cache's tokens, each record within bf16 attention's rounding of the growing one's.
    The negative control is transformers' own cache, which refuses the bf16 values."""
    model, manifest = ck.load(files["student"])
    assert manifest["precision"] == "w2-h32-fp32"
    precision = "w2-h32-bf16"  # the same two-bit weights, products and activations in bf16
    prompts = [torch.tensor([5, 9, 200]), torch.tensor([7, 7, 31, 2]), torch.tensor([1, 250, 3, 77, 12, 40])]
    made, real = [], policy._static_cache

    def kept(*args, **kwargs):
        made.append(real(*args, **kwargs))
        return made[-1]

    growing = policy.sample_groups(model, prompts, 4, 8, seed=3, precision=precision)
    policy.decode_in_graphs(model)
    try:
        policy._static_cache = kept
        fixed = policy.sample_groups(model, prompts, 4, 8, seed=3, precision=precision)
        attention = [layer for layer in made[0].layers if hasattr(layer, "keys") and layer.is_initialized]
        assert attention and all(layer.keys.dtype == torch.float32 and layer.values.dtype == torch.bfloat16
                                 for layer in attention)
        for g, h in zip(growing, fixed):
            assert torch.equal(g.labels, h.labels) and torch.equal(g.loss_mask, h.loss_mask)
            # The logits are bf16 values: between 4 and 8 their spacing is 2^-5, so the attention's other order of
            # summing moves a record by a fraction of it (measured 0.003), never by a step's worth.
            assert float((g.fields["sampler_logprobs"] - h.fields["sampler_logprobs"]).abs().max()) < 2 ** -6
        policy._static_cache = lambda model, length: policy.StaticCache(config=model.config, max_cache_len=length)
        with pytest.raises(RuntimeError, match="same dtype"):
            policy.sample_groups(model, prompts, 4, 8, seed=3, precision=precision)
    finally:
        policy._static_cache = real
        policy.decode_in_graphs(model, False)


def test_a_held_rotations_product_may_be_taken_in_less_than_fp32_by_a_readers_choice():
    """`w2.hold_rotation(model, product)`: "fp32" is the held rotation as before; "bf16" holds the matrix in bf16 and
    rounds every turned activation (further from the forward than fp32's rounding, nearer than 5% of its scale);
    "tf32" is the fp32 product on a CPU (the backend takes no TF32 there) and leaves the process's own setting as it
    was. Released, nothing of it is left. An unknown product is refused, and so is a product without a held rotation."""
    w2 = policy.w2
    torch.manual_seed(0)
    base = torch.nn.Linear(64, 6, bias=False)
    module = w2.W2Linear(base, w2.Scheme("w2", "signed-fwht32"), w2.seeded_signs(64, 3))
    module.register_parameter(w2.ANGLES["basis"], torch.nn.Parameter(torch.randn(w2.angle_shape(32)) * 0.3))
    model = torch.nn.Sequential(module)
    x = torch.randn(5, 3, 64, generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        plain = model(x)
        scale = float(plain.abs().max())
        w2.hold_rotation(model)
        fp32 = model(x)
        w2.hold_rotation(model, "bf16")
        assert module.__dict__[w2.HELD_ROTATION][0].dtype == torch.bfloat16 and module.__dict__[w2.HELD_PRODUCT] == "bf16"
        bf16 = model(x)
        was = torch.backends.cuda.matmul.allow_tf32
        w2.hold_rotation(model, "tf32")
        tf32 = model(x)
        assert torch.backends.cuda.matmul.allow_tf32 == was
        w2.hold_rotation(model, "fp32")
        assert w2.HELD_PRODUCT not in module.__dict__ and torch.equal(model(x), fp32)
    assert torch.equal(fp32, plain) and torch.equal(tf32, fp32)
    assert 1e-4 * scale < float((bf16 - plain).abs().max()) < 0.05 * scale
    w2.hold_rotation(model, "bf16")
    w2.release_rotation(model)
    assert w2.HELD_ROTATION not in module.__dict__ and w2.HELD_PRODUCT not in module.__dict__
    with pytest.raises(ValueError, match="one of"):
        w2.hold_rotation(model, "fp16")
    with pytest.raises(ValueError, match="hold the rotation"):
        policy.hold_for_good(model, product="bf16")


def test_a_writer_asked_for_graphs_and_a_rotation_product_says_so_and_writes_its_steps(files, tmp_path):
    """--decode-graphs and --rotation-product are a writer's own choices: its log says which it made, its model is
    asked to decode in fixed shapes and holds its rotation's product as asked, and it writes the run's steps. With
    graphs alone the steps are the plain writer's (the same tokens, the same record to rounding). A trainer's run
    record is the same either way: neither is a setting a step file is checked against."""
    _, manifest = ck.load(files["student"])
    steps, models, real = {}, [], policy.decode_in_graphs

    def spied(model, on=True):
        models.append((on, any(policy.w2.HELD_PRODUCT in m.__dict__ for m in policy._sites(model))))
        return real(model, on)

    for name, graphs, product in (("plain", False, "fp32"), ("graphs", True, "fp32"), ("bf16", True, "bf16")):
        folder = tmp_path / name
        args = _args(files, tmp_path / f"{name}.jsonl", "opd", rollouts=str(folder), steps=2, refresh=2, writer=0,
                     writers=1, wait_minutes=0.02, lag=0, prompts_per_step=4, samples=4, eval_prompts=2,
                     eval_samples=2, hold_rotation=True, decode_graphs=graphs, rotation_product=product)
        under = policy._written_under(args, policy.read_prompts(files["prompts"]))
        assert under == policy._written_under(_args(files, tmp_path / "x.jsonl", "opd", rollouts=str(folder), steps=2,
                                                    refresh=2, writer=0, writers=1, wait_minutes=0.02, lag=0,
                                                    prompts_per_step=4, samples=4, eval_prompts=2, eval_samples=2),
                                              policy.read_prompts(files["prompts"]))
        policy._claim(folder, manifest["digest"], under, None)
        policy.decode_in_graphs = spied
        try:
            with pytest.raises(TimeoutError, match="no student version"):
                policy.write(args)
        finally:
            policy.decode_in_graphs = real
        records = [json.loads(line) for line in (tmp_path / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]
        assert records[0]["decode_graphs"] is graphs and records[0]["rotation_product"] == product
        assert [r["step"] for r in records if r["event"] == "written"] == [0, 1]
        steps[name] = [policy.read_step(policy.step_file(folder, step), "cpu")[0] for step in range(2)]
    assert models == [(False, False), (True, False), (True, True)]
    for a, b in zip(steps["plain"], steps["graphs"]):
        for g, h in zip(a, b):
            assert torch.equal(g.labels, h.labels) and torch.equal(g.loss_mask, h.loss_mask)
            assert float((g.fields["sampler_logprobs"] - h.fields["sampler_logprobs"]).abs().max()) < 1e-5


def test_writers_that_share_a_step_write_its_parts_and_a_trainer_reads_it_whole(files, tmp_path):
    """--step-writers 2 with four writers and rounds of two steps: every writer writes one part of one step a round
    (part k of step s is writer (2s + k) mod 4's), each part every second prompt of the step in a file of its
    own. Read whole, the step holds its prompts in the step's own order with each prompt's rows, and what was seen
    is the parts' added up; a trainer trains on it. A part is refused in another part's place, a trainer that
    does not know the step is shared is refused the run's folder, and a writer started again writes nothing twice."""
    folder = tmp_path / "shared"
    run = dict(rollouts=str(folder), steps=2, refresh=2, eval_every=2, writers=4, lag=0, prompts_per_step=4, samples=4,
               eval_prompts=2, eval_samples=2, step_writers=2)
    logs = {}
    student = ck.load(files["student"])[1]["digest"]
    # The run's record, as the trainers write it at their start: writers write nothing before it.
    policy._claim(folder, student, policy._written_under(_args(files, tmp_path / "c.jsonl", "opd", **run),
                                                         policy.read_prompts(files["prompts"])), None)
    for writer in (3, 2, 1, 0):  # in any order: a part is one writer's whatever the others have done
        args = _args(files, tmp_path / f"writer-{writer}.jsonl", "opd", writer=writer, wait_minutes=0.02, **run)
        if writer == 0:  # the writer that reads the versions waits for the run's end, which no trainer here publishes
            with pytest.raises(TimeoutError, match="no student version"):
                policy.write(args)
        else:
            policy.write(args)
        logs[writer] = [json.loads(line) for line in (tmp_path / f"writer-{writer}.jsonl").read_text(encoding="utf-8").splitlines()]
    wrote = {w: [(r["step"], r["part"]) for r in records if r["event"] == "written"] for w, records in logs.items()}
    assert wrote == {0: [(0, 0)], 1: [(0, 1)], 2: [(1, 0)], 3: [(1, 1)]}
    assert sorted(p.name for p in folder.glob("step-*")) == [f"step-{s:06d}.part-{k:02d}.safetensors" for s in (0, 1) for k in (0, 1)]
    args = _args(files, tmp_path / "t.jsonl", "opd", **run)
    prompts = policy.read_prompts(files["prompts"])
    under = policy._written_under(args, prompts)
    assert under["step_writers"] == 2 and "step_writers" not in policy._written_under(_args(files, tmp_path / "x.jsonl", "opd", **{**run, "step_writers": 1}), prompts)
    # Every part of every step draws with a seed of its own; part 0's is the step's, so one part is the whole step's file.
    seeds = {(step, part): policy.part_seed(args, step, part) for step in range(8) for part in range(4)}
    assert len(set(seeds.values())) == 32 and all(seeds[step, 0] == policy._step_seed(args, step) for step in range(8))
    tokens = 0
    for step in (0, 1):
        groups, seen = policy.read_parts(folder, step, 2, "cpu", 0.02, under, 0, student)
        picks = policy._picks(prompts, args, step)
        assert len(groups) == 4 and seen["rows"] == 16
        for group, index in zip(groups, picks):  # the step's prompts, in the step's order, each with its own rows
            n = int(prompts.length[index])
            assert group.input_ids.shape[0] == 4 and bool((group.input_ids[:, :n] == prompts.ids[index, :n]).all())
        assert seen["tokens"] == sum(int(g.loss_mask.sum()) for g in groups)
        tokens += seen["tokens"]
    a, b = policy.read_step(policy.step_file(folder, 0, 0), "cpu")[0], policy.read_step(policy.step_file(folder, 0, 1), "cpu")[0]
    assert not any(torch.equal(x.input_ids[:, :3], y.input_ids[:, :3]) for x, y in zip(a, b))  # other prompts, not the same twice
    records = policy.train(_args(files, tmp_path / "trainer.jsonl", "opd", wait_minutes=0.02, **run))
    assert _evals(records)[-1]["step"] == 2 and _evals(records)[-1]["written_tokens"] == tokens
    # A part in another part's place, a step that is not shared, a writer started again.
    import shutil
    swapped = tmp_path / "swapped"
    shutil.copytree(folder, swapped, ignore=shutil.ignore_patterns("student-*"))
    shutil.copy(policy.step_file(swapped, 0, 1), policy.step_file(swapped, 0, 0))
    with pytest.raises(ValueError, match="part 0 of 2: it is step 0 by version 0, part 1 of 2"):
        policy.read_parts(swapped, 0, 2, "cpu", 0.02, under, 0, student)
    with pytest.raises(FileExistsError, match="holds another run's files"):  # its steps are written under other settings
        policy.train(_args(files, tmp_path / "alone.jsonl", "opd", wait_minutes=0.02, **{**run, "step_writers": 1, "rollouts": str(swapped)}))
    policy.write(_args(files, tmp_path / "again.jsonl", "opd", writer=1, wait_minutes=0.02, **run))
    assert not [line for line in (tmp_path / "again.jsonl").read_text(encoding="utf-8").splitlines() if '"written"' in line]
    with pytest.raises(ValueError, match="shares a step's 4 prompts equally"):
        policy.step_parts(_args(files, tmp_path / "y.jsonl", "opd", prompts_per_step=4, step_writers=3))


def test_a_sharded_trainer_logs_the_largest_ranks_memory_beside_its_own():
    """`distill.mesh_memory`: on a mesh the reading line carries the largest of every rank's peak and held memory
    beside rank 0's own, reduced by maximum; alone, or where the device keeps no high-water mark, only its own."""
    mesh = object()
    asked, devices = [], []

    def reporting(peak, held):
        return lambda device: devices.append(device) or {"peak_memory_bytes": peak, "held_memory_bytes": held}

    def total(values, where, op=None):
        asked.append((list(values), where, op))
        return torch.tensor([9.0, 4.0], dtype=torch.float64)

    with patched(kmesh, total=total):
        with patched(w2, memory=reporting(5, 3)):
            assert distill.mesh_memory("cuda:0", mesh) == {"peak_memory_bytes": 5, "held_memory_bytes": 3,
                                                         "peak_memory_bytes_largest_rank": 9, "held_memory_bytes_largest_rank": 4}
            assert asked == [([5, 3], mesh, kmesh.dist.ReduceOp.MAX)]
            assert distill.mesh_memory("cuda:0") == {"peak_memory_bytes": 5, "held_memory_bytes": 3} and len(asked) == 1
        with patched(w2, memory=reporting(None, None)):  # what the CPU reports anyway: `devices` shows the patch answered
            assert distill.mesh_memory("cpu", mesh) == {"peak_memory_bytes": None, "held_memory_bytes": None} and len(asked) == 1
    assert devices == ["cuda:0", "cuda:0", "cpu"]


def test_the_first_writer_reads_every_nth_version_and_the_runs_end():
    """--read-every: with rounds of 4 steps in a run of 18, the versions are 0, 4, 8, 12, 16 and the end, 18. Every
    version is read by default; with 2, every second round's and the end; with a number larger than the rounds,
    the start and the end."""
    run = lambda every: argparse.Namespace(steps=18, refresh=4, read_every=every)
    versions = policy.versions(18, 4)
    assert versions == [0, 4, 8, 12, 16, 18]
    assert [v for v in versions if policy.read_here(run(1), v)] == versions
    assert [v for v in versions if policy.read_here(run(2), v)] == [0, 8, 16, 18]
    assert [v for v in versions if policy.read_here(run(100), v)] == [0, 18]
    assert [v for v in versions if policy.read_here(argparse.Namespace(steps=18, refresh=4), v)] == versions
    with pytest.raises(ValueError, match="positive number of rounds"):
        policy.read_here(run(0.5), 0)


def test_a_writer_says_how_far_it_is_while_it_writes(files, capsys):
    """A writer of long replies can go an hour without a record: the staged writer says on its standard error which
    batch of which stage it starts, and the sampler how far it is at least every PROGRESS_SECONDS. The text written
    is the same with or without the lines."""
    model, _, _, _ = _models(files)
    prompts = [torch.tensor([5, 9, 200]), torch.tensor([7, 7, 31, 2])]
    quiet = policy.sample_staged(model, prompts, 2, [8, 8], seed=3, precision=W2, first=4)
    capsys.readouterr()
    with patched(w2, PROGRESS_SECONDS=0):
        loud = policy.sample_staged(model, prompts, 2, [8, 8], seed=3, precision=W2, first=4)
    lines = [json.loads(l) for l in capsys.readouterr().err.splitlines() if l.startswith("{")]
    assert all(torch.equal(a.labels, b.labels) for a, b in zip(quiet, loud))
    starts = [l for l in lines if "stage" in l]
    steps = [l for l in lines if "written" in l]
    assert [l["stage"] for l in starts] == [0, 1] and all(l["event"] == "writing" and l["to"] in (4, 8) for l in starts)
    assert steps and all(0 <= l["written"] < l["of"] and l["rows"] == 4 for l in steps)


def test_a_stages_batches_hold_rows_of_a_length_under_every_bound():
    """`_stage_batches`: rows that fit one batch stay in their order; otherwise they are filled shortest first, each
    batch under its bounds on positions, rows and the prompt pass's positions, set by its own longest row; every row
    is in exactly one batch."""
    length = [10, 300, 12, 280, 11, 290, 9, 15]
    assert policy._stage_batches(range(8), length, 5, 0, 0) == [list(range(8))]  # no bound: one batch, in order
    assert policy._stage_batches([3, 1, 0], length, 5, 10_000, 8) == [[3, 1, 0]]
    with patched(w2, PREFILL_POSITIONS=600):
        batches = policy._stage_batches(range(8), length, 20, 2_000, 4)
    assert sorted(r for b in batches for r in b) == list(range(8))
    for b in batches:
        longest = max(length[r] for r in b)
        assert len(b) <= 4 and len(b) * (longest + 20) <= 2_000 and len(b) * longest <= 600
    assert batches == [[6, 0, 4, 2], [7, 3], [5, 1]]  # shortest first: four short rows, then pairs as the bounds allow
    assert policy._stage_batches([5], length, 20, 10, 1) == [[5]]  # a row over every bound is a batch alone


def test_long_rows_are_read_a_slice_of_positions_at_a_time_to_the_same_numbers(files):
    """Rows longer than READ_WHOLE positions are read with the vocabulary's logits held READ_SLICE positions at a
    time (the output layer applied to its kept input slice by slice): the student's and the teacher's
    log-probability of each written token, the teacher's sparse targets and the exact reverse KL are the whole
    forward's. Here the line is put at 4 positions and the slice at 3, so rows of 10 to 13 positions are read in
    four or five slices. Negative control: slices put together out of order are not the whole forward."""
    model, teacher, _, _ = _models(files)
    prompts = [torch.tensor([5, 9, 200]), torch.tensor([1, 250, 3, 77, 12, 40])]
    groups = policy.sample_groups(model, prompts, 4, 8, seed=3, precision=W2)
    whole = [(kr.logprobs_of(model, g, precision=W2), kr.logprobs_of(teacher, g, precision="fp32"),
              kt.targets(teacher, g, k=32, temperature=1.0, precision="fp32"),
              policy.reverse_kl(model, W2, teacher, "fp32", g)) for g in groups]
    seen = []
    real = policy._sliced_logits
    with patched(w2, READ_WHOLE=4, READ_SLICE=3, _sliced_logits=lambda *a, **k: (seen.append(1), real(*a, **k))[1]):
        for g, (ours, theirs, targets, kl) in zip(groups, whole):
            assert float((policy.read_logprobs(model, W2, g) - ours).abs().max()) < 1e-5
            assert float((policy.read_logprobs(teacher, "fp32", g) - theirs).abs().max()) < 1e-5
            sliced = policy.read_targets(teacher, "fp32", g, k=32, temperature=1.0)
            assert torch.equal(sliced.ids, targets.ids) and float((sliced.logprobs - targets.logprobs).abs().max()) < 1e-5
            assert float((sliced.tail - targets.tail).abs().max()) < 1e-5 and sliced.temperature == 1.0
            total, count = policy.reverse_kl(model, W2, teacher, "fp32", g)
            assert torch.allclose(total, kl[0], rtol=1e-5, atol=1e-7) and torch.equal(count, kl[1])
        slices = [logits for _, _, logits in real(model, W2, groups[0])]
    assert len(seen) == 2 * (2 + 1 + 2)  # every reading went through the slices: two models, logprobs, targets, the KL
    assert len(slices) == 4 and [s.shape[1] for s in slices] == [3, 3, 3, 1]
    assert torch.allclose(torch.cat(slices, dim=1), policy._logits(model, W2, groups[0]), atol=1e-5)
    assert not torch.allclose(torch.cat(slices[::-1], dim=1), policy._logits(model, W2, groups[0]), atol=1e-2)
    # And a step written and scored with long rows is the step read whole. The slices it is read in are recorded: a
    # line or a slice that reached no reader would read it whole, and the two steps would agree without checking.
    reference = ck.load(files["teacher"])[0]
    prompts_file = policy.read_prompts(files["prompts"])
    plain, _ = policy.rollouts(model, W2, reference, "fp32", prompts_file, [0, 1], stage="opd", samples=4, max_new_tokens=8,
                               eos_token_id=None, seed=11, anchor=0.5, k=32)
    widths = []

    def recorded(*args, **kwargs):
        for start, stop, logits in real(*args, **kwargs):
            widths.append(stop - start)
            yield start, stop, logits

    with patched(w2, READ_WHOLE=4, READ_SLICE=3, _sliced_logits=recorded):
        sliced, _ = policy.rollouts(model, W2, reference, "fp32", prompts_file, [0, 1], stage="opd", samples=4,
                                    max_new_tokens=8, eos_token_id=None, seed=11, anchor=0.5, k=32)
    assert widths and max(widths) == 3
    for a, b in zip(sliced, plain):
        assert torch.equal(a.labels, b.labels) and float((a.fields["advantages"] - b.fields["advantages"]).abs().max()) < 1e-5
        assert torch.equal(a.teacher.ids, b.teacher.ids) and float((a.teacher.logprobs - b.teacher.logprobs).abs().max()) < 1e-5


def test_the_reverse_kl_is_exact_over_the_vocabulary_at_the_written_tokens(files):
    """KL(student ‖ teacher) summed over a row's written tokens, against the same sum taken here from the two models'
    logits in float64. Negative control: the forward KL, teacher ‖ student, is another number on these rows."""
    model, teacher, _, _ = _models(files, "drifted")
    free = policy.sample(model, torch.tensor([5, 9, 200, 17]), 6, 8, seed=1, precision=W2)
    batch = policy.sample(model, torch.tensor([5, 9, 200, 17]), 6, 8, seed=1, precision=W2, eos_token_id=int(free.labels[0, 6]))
    total, count = policy.reverse_kl(model, W2, teacher, "fp32", batch)
    with torch.no_grad():
        with kp.compute(W2, model):
            q = torch.log_softmax(model(input_ids=batch.input_ids).logits.double(), -1)
        p = torch.log_softmax(teacher(input_ids=batch.input_ids).logits.double(), -1)
    by_hand = ((q.exp() * (q - p)).sum(-1) * batch.loss_mask).sum(1)
    assert torch.allclose(total, by_hand, rtol=1e-4) and float(total.min()) > 0
    assert torch.equal(count, batch.loss_mask.sum(1).double()) and int(count[0]) == 4 and int(count.max()) == 8
    forward = ((p.exp() * (p - q)).sum(-1) * batch.loss_mask).sum(1)
    assert float(((total - forward) / total).abs().max()) > 0.02


# --- on-policy distillation -----------------------------------------------------------------------------------------


def _one_step(files, student, teacher_is_student=False, **how):
    model, teacher, run, optimizer = _models(files, student)
    teacher, teacher_precision = (model, W2) if teacher_is_student else (teacher, "fp32")
    prompts = policy.read_prompts(files["prompts"])
    groups, seen = policy.rollouts(model, W2, teacher, teacher_precision, prompts, list(range(16)), stage="opd", samples=16,
                                   max_new_tokens=8, eos_token_id=None, seed=11, **how)
    reference = ck.load(files["teacher"])[0]
    here = lambda: sum(float(policy.reverse_kl(model, W2, reference, "fp32", g)[0].sum()) for g in groups) / seen["tokens"]
    before, weights = here(), _state(model)
    loop.step(model, run, groups, [ks.PolicyGradient()], optimizer)
    return groups, seen, before, here(), _moved(model, weights)


def test_opd_with_the_student_as_its_own_teacher_updates_nothing(files):
    """The null form on a two-bit student: every advantage is exactly zero, and after the optimizer's step every
    weight and scale is the one it was, to the bit. Negative control: with the 16-bit teacher they move."""
    groups, seen, _, _, moved = _one_step(files, "drifted", teacher_is_student=True)
    assert all(torch.count_nonzero(g.fields["advantages"]) == 0 for g in groups) and seen["gap"] == 0.0 and moved == 0.0
    groups, seen, _, _, moved = _one_step(files, "drifted")
    assert all(torch.count_nonzero(g.fields["advantages"]) > 0 for g in groups) and moved > 0


def test_one_opd_update_lowers_the_reverse_kl_at_the_students_own_tokens(files):
    """256 continuations of 8 tokens by the drifted student, one update, and the same tokens read again: the
    reverse KL to the teacher at those tokens, exact over the vocabulary, is lower (0.294 to 0.202). Negative
    control: with the advantage's sign turned, the same update raises it (to 0.430)."""
    _, seen, before, after, _ = _one_step(files, "drifted")
    assert seen["tokens"] == 16 * 16 * 8 and before > 0.2 and after < 0.85 * before
    # What the advantage sums to over the written tokens is the same reverse KL, sampled: within its noise of the exact one.
    assert seen["gap"] / seen["tokens"] == pytest.approx(before, rel=0.25)
    _, _, before, after, _ = _one_step(files, "drifted", coef=-1.0)
    assert after > 1.2 * before


def test_opd_brings_a_drifted_student_back_to_its_teacher(files, tmp_path):
    """The stage end to end. The fixture's sign-turned run took the student from 0.037 to 0.255 on held-out
    prompts; 10 steps of the stage bring it back to 0.073, each update lowering the reverse KL at its own tokens.
    Negative control: the same run with the learning rates at zero leaves the student where it was."""
    assert files["away"][-1]["held_out"]["reverse_kl"] > 4 * files["away"][0]["held_out"]["reverse_kl"]
    records = policy.train(_args(files, tmp_path / "back.jsonl", "opd", student=str(files["drifted"]), check_update=True,
                                 steps=10, eval_every=10, save=str(tmp_path / "out")))
    assert [r["event"] for r in records] == ["start", "eval", "eval", "saved", "end"]
    assert [json.loads(line) for line in (tmp_path / "back.jsonl").read_text(encoding="utf-8").splitlines()] == records
    start, evals = records[0], _evals(records)
    assert start["stage"] == "opd" and start["precision"] == W2 and start["teacher_precision"] == "fp32"
    assert evals[0]["held_out"]["reverse_kl"] == pytest.approx(files["away"][-1]["held_out"]["reverse_kl"], rel=1e-5)
    assert evals[-1]["held_out"]["reverse_kl"] < evals[0]["held_out"]["reverse_kl"] / 3
    assert [e["written_tokens"] for e in evals] == [0, 10 * 4 * 16 * 8]
    e = evals[1]
    assert e["steps_lowered"] == 1.0 and e["masked_share"] == 0.0 and e["train_reward"] is None
    assert e["step_reverse_kl_after"] < e["step_reverse_kl_before"] and e["codes_changed"] > 0
    assert e["train_reverse_kl"] == pytest.approx(e["step_reverse_kl_before"], rel=0.3)  # sampled against exact
    held = evals[0]["held_out"]
    assert held["prompts"] == 8 and held["tokens"] == 8 * 8 * 8 and held["ended"] == 0.0 and held["mean_tokens"] == 8.0
    assert held["reverse_kl_se"] > 0 and "reward" not in held and "reward" not in held["per_prompt"]
    each = held["per_prompt"]  # each prompt's own sums, in the prompts' order
    assert each["tokens"] == [64] * 8 and sum(each["reverse_kl"]) / 512 == pytest.approx(held["reverse_kl"], rel=1e-5)
    saved, manifest = ck.load(tmp_path / "out")  # what was saved is the next stage's student
    assert manifest["lineage"]["parent"] == start["teacher_digest"] and manifest["precision"] == W2
    still = _evals(policy.train(_args(files, tmp_path / "still.jsonl", "opd", student=str(files["drifted"]), steps=4,
                                      eval_every=4, lr_latent=0.0, lr_scale=0.0, check_update=True)))
    assert still[-1]["held_out"]["reverse_kl"] == still[0]["held_out"]["reverse_kl"]
    assert still[-1]["steps_lowered"] == 0.0 and still[-1]["codes_changed"] == 0.0


def test_a_student_with_group_offsets_trains_them_only_at_a_rate(files, tmp_path):
    """A student on a grid with a minimum for each group (w2m4): without --lr-offset the on-policy stage holds the
    offsets where the student has them, to the bit; with a rate they train with the weights. The sampler writes
    with the offsets in its weights either way (its record against a whole forward is the stage's own check: no
    token leaves the ratio band)."""
    two_bit_start(files["teacher"], tmp_path / "start", tables=True, offset_bits=4)
    before = load_file(str(tmp_path / "start" / ck.WEIGHTS_FILE))
    offsets = [name for name in before if name.endswith("w2_offset")]
    assert offsets
    runs, lines = {}, {}
    for name, rate in (("held", None), ("trained", 0.5)):
        records = policy.train(_args(files, tmp_path / f"{name}.jsonl", "opd", student=str(tmp_path / "start"), steps=4, eval_every=2,
                                     save=str(tmp_path / name), lr_offset=rate))
        runs[name], lines[name] = load_file(str(tmp_path / name / ck.WEIGHTS_FILE)), _evals(records)
        assert _evals(records)[-1]["masked_share"] < 0.01
    assert all(torch.equal(runs["held"][name], before[name]) for name in offsets)
    assert any(not torch.equal(runs["trained"][name], before[name]) for name in offsets)
    # The reading lines carry the offsets' fields as the pilot's do (`distill.offset_line`).
    assert [r["offsets_changed"] for r in lines["held"]] == [None, 0.0, 0.0]
    assert all(r["offset_rate"] is None and r["offset_drift_largest"] == 0.0 for r in lines["held"])
    trained = lines["trained"]
    assert trained[0]["offsets_changed"] is None and any(r["offsets_changed"] > 0 for r in trained[1:])
    assert trained[0]["offset_rate"] == 0.5 * distill.schedule(0, 4, max(1, round(0.1 * 4)), 0.0)
    assert all(0 < r["offset_rate"] <= 0.5 for r in trained) and trained[-1]["offset_rate"] < trained[0]["offset_rate"]
    assert trained[-1]["offset_drift_largest"] > 0
    assert all(0.0 <= r["offsets_with_zero"] <= 1.0 for r in trained) and trained[-1]["offset_adam_ratio"] is not None
    plain = _evals(policy.train(_args(files, tmp_path / "plain.jsonl", "opd", steps=2, eval_every=2)))
    assert all(r[name] is None for r in plain for name in distill.OFFSET_LINE)
    assert records[0]["event"] == "start" and records[0]["rotation_products_to"] == policy.w2.DENSE_BLOCK


def test_the_offsets_window_holds_their_rate_at_zero_then_opens_it(files, tmp_path):
    """--offset-from and --offset-warmup, in steps, in the on-policy stage: with a window as long as the stage the
    offsets end where the student has them, to the bit; with one that opens inside it they move. Refused without
    the rate it is the window of."""
    two_bit_start(files["teacher"], tmp_path / "start", tables=True, offset_bits=4)
    before = load_file(str(tmp_path / "start" / ck.WEIGHTS_FILE))
    offsets = [name for name in before if name.endswith("w2_offset")]
    runs = {}
    for name, window in (("closed", dict(offset_from=6)), ("opened", dict(offset_from=2, offset_warmup=2))):
        policy.train(_args(files, tmp_path / f"{name}.jsonl", "opd", student=str(tmp_path / "start"), steps=6, eval_every=6,
                           save=str(tmp_path / name), lr_offset=0.5, **window))
        runs[name] = load_file(str(tmp_path / name / ck.WEIGHTS_FILE))
    assert all(torch.equal(runs["closed"][name], before[name]) for name in offsets)
    assert any(not torch.equal(runs["opened"][name], before[name]) for name in offsets)
    with pytest.raises(ValueError, match="the window of --lr-offset"):
        policy.train(_args(files, tmp_path / "refused.jsonl", "opd", student=str(tmp_path / "start"), steps=2, eval_every=2, offset_from=1))


def test_the_rotation_trains_in_the_on_policy_stage_and_is_saved_as_a_fixed_one(files, tmp_path):
    """With a rate for it the rotation's angles train on the student's own text, and the saved student is a
    fixed-rotation model with its teacher named. Negative control: without the rate there are no angles and the
    log says so."""
    run = dict(student=str(files["drifted"]), steps=4, eval_every=4)
    records = policy.train(_args(files, tmp_path / "r.jsonl", "opd", lr_rotation=1e-2, save=str(tmp_path / "out"), **run))
    start, evals, saved = records[0], _evals(records), records[-2]
    assert start["lr_rotation"] == 1e-2 and start["rotation"] == "basis" and start["angles_trained"] > 0
    assert evals[0]["rotation_rms_angle"] == 0.0 and evals[-1]["rotation_rms_angle"] > 1e-3
    assert saved["event"] == "saved" and saved["rotations_stored"] == start["two_bit_linears"]
    assert isinstance(records[-1]["written_tokens"], int)
    model, manifest = ck.load(tmp_path / "out")
    assert not policy.w2.angle_names(model) and manifest["lineage"]["parent"] == start["teacher_digest"]
    assert all("w2_angles" in m._buffers for m in policy.w2.linears(model).values())
    fixed = policy.train(_args(files, tmp_path / "f.jsonl", "opd", save=str(tmp_path / "fixed"), **run))
    assert fixed[0]["lr_rotation"] is None and fixed[0]["angles_trained"] == 0 and fixed[-2]["rotations_stored"] is None
    assert all(e["rotation_rms_angle"] is None for e in _evals(fixed))
    assert _evals(fixed)[-1]["held_out"]["reverse_kl"] != evals[-1]["held_out"]["reverse_kl"]


# --- rewards --------------------------------------------------------------------------------------------------------


def low(prompts, index, responses):
    """A checker on tiny models: the share of a continuation's tokens that are in the lower half of the vocabulary."""
    return [sum(1 for t in tokens if t < 128) / max(1, len(tokens)) for tokens, _ in responses]


def test_equal_rewards_update_nothing_and_shuffled_rewards_are_the_rows_own_rewards_handed_around(files):
    """The null form of the group-relative advantage on a two-bit student, and what the control does."""
    model, teacher, run, optimizer = _models(files)
    prompts = policy.read_prompts(files["prompts"])
    make = lambda reward, **how: policy.rollouts(model, W2, teacher, "fp32", prompts, [0, 1, 2, 3], stage="rl", samples=8,
                                                 max_new_tokens=8, eos_token_id=None, seed=5, reward=reward, **how)
    groups, seen = make(lambda p, i, responses: [0.7] * len(responses))
    assert all(torch.count_nonzero(g.fields["advantages"]) == 0 for g in groups) and seen["reward"] == pytest.approx(0.7 * 32)
    weights = _state(model)
    loop.step(model, run, groups, [ks.PolicyGradient()], optimizer)
    assert _moved(model, weights) == 0.0
    real, seen = make(low)
    shuffled, seen_shuffled = make(low, shuffle_rewards=True)
    rewards = [r for i, g in enumerate(real) for r in low(prompts, i, policy.responses(g, None))]
    assert seen["reward"] == seen_shuffled["reward"] == pytest.approx(sum(rewards))  # the log carries the true rewards
    for g, group in enumerate(real):  # a row's advantage is its reward less its group's mean, on its written tokens
        mine = torch.tensor(rewards[8 * g:8 * g + 8])
        assert torch.allclose(group.fields["advantages"][:, -1], mine - mine.mean(), atol=1e-6)
        assert torch.equal(group.input_ids, shuffled[g].input_ids)  # the same continuations
    assert not all(torch.equal(a.fields["advantages"], b.fields["advantages"]) for a, b in zip(real, shuffled))
    with pytest.raises(ValueError, match="takes no reward"):
        policy.rollouts(model, W2, teacher, "fp32", prompts, [0], stage="opd", samples=2, max_new_tokens=2, eos_token_id=None,
                        seed=0, reward=low)
    with pytest.raises(ValueError, match="returned 1 rewards for 8"):
        make(lambda p, i, responses: [1.0])


REWARD_RUN = dict(steps=30, eval_every=30, lr_latent=1e-2, lr_scale=1e-1, prompts_per_step=8, samples=8, eval_samples=32)


@pytest.fixture(scope="module")
def rewarded(files):
    """30 steps of 64 continuations with the group-relative advantage, and the same run with each step's rewards
    handed to its rows at random: (real, control), each its evaluations at both ends."""
    run = lambda name, **how: _evals(policy.train(_args(files, files["root"] / f"{name}.jsonl", "rl", **REWARD_RUN, **how), reward=low))
    return run("real"), run("control", shuffle_rewards=True)


def test_a_verifiable_reward_rises_and_with_shuffled_rewards_it_does_not(rewarded):
    """The held-out reward goes from 0.48 to 0.57 with real rewards; with shuffled ones it wanders by less than
    that and ends lower by more than the reading's error. The bounds are set from eleven pairs, since the draws
    differ from one machine to the next: ten seeds on one machine and the CI job that failed an earlier bound
    (the control's move within 0.04). The gain was 0.060 to 0.127. The control moved by −0.050 to +0.038: under
    shuffled rewards the updates are as large as real ones and point nowhere, so its reward walks, by at most 0.57
    of its pair's gain. The gap between the two ends was 3.0 to 10.8 standard errors of the held-out reading (8
    prompts of 32 continuations), and on the continuations trained on the reward led the control's by 0.039 to
    0.084."""
    real, control = rewarded
    start, end, other = real[0]["held_out"], real[-1]["held_out"], control[-1]["held_out"]
    assert control[0]["held_out"]["reward"] == start["reward"] and 0.45 < start["reward"] < 0.55
    assert end["reward"] > start["reward"] + 0.04
    assert abs(other["reward"] - start["reward"]) < end["reward"] - start["reward"]  # the control's walk, under the gain
    assert end["reward"] - other["reward"] > 2 * max(end["reward_se"], other["reward_se"])
    assert real[-1]["train_reward"] > control[-1]["train_reward"] + 0.02  # and on the continuations it trained on
    assert sum(end["per_prompt"]["reward"]) / 8 == pytest.approx(end["reward"], rel=1e-6)
    assert real[-1]["train_reverse_kl"] is None and real[-1]["masked_share"] == 0.0 and real[-1]["train_anchor_kl"] is None


def test_the_anchor_keeps_the_student_by_its_teacher_while_it_earns_reward(files, rewarded, tmp_path):
    """The same reward run with the forward KL to the teacher's top-K on the written tokens added, at weight 1: the
    student ends nearer its teacher than without the anchor (reverse KL on held-out prompts 0.11 against 0.39; over
    six seeds 0.11 to 0.12 against 0.30 to 0.97), and the anchor's own KL is in the log. At this weight it also earns
    less (0.49 against 0.57; never more than 0.50 against at least 0.54): the weight is a setting of the run, not of
    the stage."""
    free = rewarded[0]
    held = _evals(policy.train(_args(files, tmp_path / "held.jsonl", "rl", anchor=1.0, **REWARD_RUN), reward=low))
    assert held[-1]["held_out"]["reverse_kl"] < 0.6 * free[-1]["held_out"]["reverse_kl"]
    assert free[-1]["held_out"]["reward"] > held[-1]["held_out"]["reward"]
    assert held[-1]["train_anchor_kl"] > 0 and free[-1]["train_anchor_kl"] is None


class Stepwise:
    """A checker as a task's program gives one that scores with the teacher, a whole step at a time: it notes what
    it is handed and scores as `low` does."""

    def __init__(self, short=0, fewer=0):
        self.bound, self.steps, self.calls, self.short, self.fewer = [], [], 0, short, fewer

    def bind(self, teacher, precision):
        self.bound.append((teacher, precision))

    def step(self, prompts, groups):
        self.steps.append(len(groups))
        given = [low(prompts, index, wrote) for index, wrote in groups]
        return [one[self.short:] for one in given][self.fewer:]

    def __call__(self, prompts, index, responses):
        self.calls += 1
        return low(prompts, index, responses)


def test_a_checker_is_handed_the_teacher_and_a_whole_step_at_once(files, tmp_path):
    """A checker with `bind` gets the stage's loaded teacher once, before anything is scored; one with `step` is
    asked once for all of a step's groups (and once for a held-out reading's) and never a prompt at a time. The
    rewards are the ones the same checker gives a prompt at a time: the two runs log the same numbers. A checker
    that answers for fewer groups or fewer continuations than it was asked is refused."""
    run = dict(steps=2, eval_every=2, eval_prompts=4, eval_samples=4)
    plain = _evals(policy.train(_args(files, tmp_path / "plain.jsonl", "rl", **run), reward=low))
    checker = Stepwise()
    whole = _evals(policy.train(_args(files, tmp_path / "whole.jsonl", "rl", **run), reward=checker))
    assert len(checker.bound) == 1 and isinstance(checker.bound[0][0], torch.nn.Module) and checker.bound[0][1] == "fp32"
    assert checker.bound[0][0].config.vocab_size == 256 and not policy.w2.linears(checker.bound[0][0])  # the 16-bit teacher
    assert checker.calls == 0 and checker.steps == [4, 4, 4, 4]  # the reading at 0, two steps of 4 prompts, the reading at 2
    for a, b in zip(plain, whole):
        assert a["held_out"]["reward"] == b["held_out"]["reward"] and a["held_out"]["per_prompt"] == b["held_out"]["per_prompt"]
        assert a["train_reward"] == b["train_reward"] and a["codes_changed"] == b["codes_changed"]
    with pytest.raises(ValueError, match="3 rewards for 4 continuations"):
        policy.train(_args(files, tmp_path / "short.jsonl", "rl", **run), reward=Stepwise(short=1))
    with pytest.raises(ValueError, match="rewards for 3 groups of 4"):
        policy.train(_args(files, tmp_path / "fewer.jsonl", "rl", **run), reward=Stepwise(fewer=1))
    policy.bind(low, None, "fp32")  # a plain function has nothing to be handed, and nothing happens


def test_a_row_that_loops_writes_no_more_and_the_other_rows_are_as_they_were(files):
    """`looping` says when a continuation's last tokens repeat. With --stop-loops the sampler reads it every eight
    tokens: a row it names keeps what it wrote, carries no loss after, and has not ended; the other rows draw the
    tokens they would have drawn. When every row has looped or ended, sampling stops. Negative control: without
    the option the same rows write to the limit."""
    line, long = list(range(100, 120)), list(range(400, 464))
    assert policy.looping(list(range(300)) + line * 14) and policy.looping([5] * 257) and policy.looping([1, 2] * 130)
    assert policy.looping(list(range(300)) + long * 5)  # the longest period, over four periods and the one before
    assert not policy.looping(list(range(300)) + long * 4) and not policy.looping([5] * 256) and not policy.looping([1, 2, 3])
    assert not policy.looping(list(range(300)) + line * 14 + [7])  # the loop must be where the text ends
    # Correct answers that repeat are let through: a hundred zeros in an array literal ("0" and ", " a period of two),
    # a markdown table's separator row of twenty columns, six identical test lines of twenty tokens.
    zeros, separator, tests = [11, 15] + [15, 16] * 100 + [17], [91] + [92, 93, 91] * 20, list(range(300)) + line * 6
    assert not any(policy.looping(text[:end]) for text in (zeros, separator, tests) for end in range(8, len(text) + 1, 8))
    # The sampler reads only the last tokens that can decide a loop.
    assert policy.LOOP_TAIL == 320 and policy.looping(list(range(1000)) + [5] * 257) == policy.looping([5] * 257)
    model, _, _, _ = _models(files)
    prompt = torch.tensor([5, 9, 200, 17])
    free = policy.sample(model, prompt, 8, 32, seed=3, precision=W2)
    assert int(free.loss_mask.sum()) == 8 * 32
    marked = free.labels[0, 3:11].tolist()  # row 0's first eight tokens: the sampler is told that this row loops
    with patched(w2, looping=lambda tokens: len(tokens) >= 16 and tokens[:8] == marked):
        one = policy.sample(model, prompt, 8, 32, seed=3, precision=W2, stop_loops=True)
    assert torch.equal(one.input_ids, free.input_ids)  # the draws are the same: a stopped row changes no other row
    assert one.loss_mask.sum(1).tolist() == [16] + [32] * 7 and not bool(one.loss_mask[0, 3 + 16:].any())
    assert policy.responses(one, eos_token_id=None)[0] == (free.labels[0, 3:19].tolist(), False)
    with patched(w2, looping=lambda tokens: len(tokens) >= 16):
        every = policy.sample(model, prompt, 8, 32, seed=3, precision=W2, stop_loops=True)
        still = policy.sample(model, prompt, 8, 32, seed=3, precision=W2)  # the option off: the detector is not asked
    assert every.input_ids.shape[1] == 3 + 16 and int(every.loss_mask.sum()) == 8 * 16  # all looped: sampling stopped
    assert torch.equal(every.input_ids, free.input_ids[:, :19])
    assert torch.equal(still.loss_mask, free.loss_mask)
    # A step counts the rows halted: here the one row the detector names, of eight.
    _, teacher, _, _ = _models(files)
    prompts = policy.Prompts("p", prompt[None], torch.tensor([4]), None, torch.tensor([0]))
    with patched(w2, looping=lambda tokens: len(tokens) >= 16 and tokens[:8] == marked):
        _, seen = policy.rollouts(model, W2, teacher, "fp32", prompts, [0], stage="opd", samples=8, max_new_tokens=32,
                                  eos_token_id=None, seed=3, stop_loops=True)
    assert seen["halted"] == 1 and seen["ended"] == 0
    assert policy.halted_rows([([1] * 16, False), ([1] * 32, False), ([1] * 3, True)], 32) == 1
    # Written in stages with a limit a prompt's part below --max-new-tokens, a row at its own limit was not halted;
    # one stopped below it was. The detector that names no row records what it was asked, since `looping` itself
    # names none of these short rows either: a patch that reached no reader would pass unseen.
    staging = {"first": 8, "positions": 0, "together": 0, "limits": [16]}
    asked = []

    def never(tokens):
        asked.append(len(tokens))
        return False

    with patched(w2, looping=never):
        _, seen = policy.rollouts(model, W2, teacher, "fp32", prompts, [0], stage="opd", samples=8, max_new_tokens=32,
                                  eos_token_id=None, seed=3, stop_loops=True, staging=staging)
    assert seen["tokens"] == 8 * 16 and seen["halted"] == 0 and seen["ended"] == 0
    assert asked
    with patched(w2, looping=lambda tokens: len(tokens) >= 8):
        _, seen = policy.rollouts(model, W2, teacher, "fp32", prompts, [0], stage="opd", samples=8, max_new_tokens=32,
                                  eos_token_id=None, seed=3, stop_loops=True, staging=staging)
    assert seen["halted"] == 8 and seen["tokens"] == 8 * 8


def _both_kinds(files):
    """A pass of rows the student wrote, with an advantage and the teacher's targets, and a pass of plain rows with
    theirs: the two kinds a step holds when plain rows are distilled beside the written ones."""
    model, teacher, run, _ = _models(files, "drifted")
    written = policy.sample(model, torch.tensor([5, 9, 200, 17]), 8, 8, seed=3, precision=W2)
    targets = kt.targets(teacher, written, k=32, temperature=1.0, precision="fp32")
    advantages = torch.randn(written.labels.shape, generator=torch.Generator().manual_seed(1)) * written.loss_mask
    written = ks.Batch(written.input_ids, written.labels, written.loss_mask, {**written.fields, "advantages": advantages}, targets)
    rows = kt.rows_batch(torch.randint(0, 256, (4, 17), generator=torch.Generator().manual_seed(9)))
    plain = ks.Batch(rows.input_ids, rows.labels, rows.loss_mask, {}, kt.targets(teacher, rows, k=32, temperature=1.0, precision="fp32"))
    return model, run, written, plain


def _grads(model, run, batches, signals):
    model.zero_grad(set_to_none=True)
    loop.step_loss(model, batches, signals, run.params, run.precision)
    return {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


def test_each_signal_counts_its_own_kind_of_row_when_a_step_holds_two(files):
    """A step of written rows and plain rows, each signal on its own kind (`Only`, `of_kind`): its gradient is the
    gradient of the policy term and the anchor on the written rows alone, plus the plain rows' KL on the plain rows
    alone. Negative control: the same signals unwrapped count every row: the policy term is thinned by the plain
    rows' positions and the anchor trains on them, and the gradient is another."""
    model, run, written, plain = _both_kinds(files)
    pg, anchor, pull = ks.PolicyGradient(), ks.Weighted(ks.ForwardKL(1.0), 0.5), ks.Weighted(ks.ForwardKL(1.0), 2.0)
    marked = [policy.of_kind(written, True), policy.of_kind(plain, False)]
    assert bool((marked[1].fields["advantages"] == 0).all()) and bool((marked[1].fields["plain"] == 1).all())
    assert torch.equal(marked[0].fields["advantages"], written.fields["advantages"]) and bool((marked[0].fields["plain"] == 0).all())
    mixed = [policy.Only(pg, "written"), policy.Only(anchor, "written"), policy.Only(pull, "plain", "plain")]
    assert [s.name for s in mixed] == ["pg", "kl", "plain"] and mixed[2].temperature == 1.0
    together = _grads(model, run, marked, mixed)
    on_written, on_plain = _grads(model, run, [written], [pg, anchor]), _grads(model, run, [plain], [pull])
    apart = {n: on_written[n] + on_plain[n] for n in on_written}
    size = max(float(g.abs().max()) for g in apart.values())
    assert max(float((together[n] - apart[n]).abs().max()) for n in apart) < 1e-6 * size
    out = loop.step_loss(model, marked, mixed, run.params, run.precision)
    assert out["weight"] == {"pg": 64.0, "kl": 64.0, "plain": 64.0}  # 8 rows of 8 written tokens; 4 plain rows of 16 positions
    unwrapped = _grads(model, run, marked, [pg, anchor])
    without_pull = {n: together[n] - on_plain[n] for n in apart}
    assert max(float((unwrapped[n] - without_pull[n]).abs().max()) for n in apart) > 1e-2 * size
    with pytest.raises(KeyError, match="requires batch fields"):  # a batch that is not marked is refused, not guessed
        loop.step_loss(model, [written], mixed, run.params, run.precision)


def test_passes_hold_several_prompts_rows_padded_and_give_the_same_step(files):
    """A step's groups put into passes (`passes_of`): three prompts of 3, 4 and 6 tokens, 4 continuations each, so
    groups 10, 11 and 13 positions wide. A pass size of one group leaves the groups as they are; a larger one puts
    groups together, shortest first, each padded on the right to its pass's longest with no loss, zero fields and
    a distribution for the teacher's targets; a smaller one splits a group. The step's gradient and each signal's
    weight are those of the groups one a pass. Negative control: padding that carries a loss gives another."""
    model, teacher, run, _ = _models(files, "drifted")
    prompts = [torch.tensor([1, 250, 3, 77, 12, 40]), torch.tensor([5, 9, 200]), torch.tensor([7, 7, 31, 2])]
    groups = []
    for g, group in enumerate(policy.sample_groups(model, prompts, 4, 8, seed=3, precision=W2)):
        advantages = torch.randn(group.labels.shape, generator=torch.Generator().manual_seed(g)) * group.loss_mask
        groups.append(ks.Batch(group.input_ids, group.labels, group.loss_mask, {**group.fields, "advantages": advantages},
                               kt.targets(teacher, group, k=32, temperature=1.0, precision="fp32")))
    assert [g.labels.shape[1] for g in groups] == [13, 10, 11]
    alone = policy.passes_of(groups, 4)  # nothing fits together: left as they are, in their order
    assert len(alone) == 3 and all(torch.equal(a.input_ids, b.input_ids) and torch.equal(a.loss_mask, b.loss_mask) for a, b in zip(alone, groups))
    assert [tuple(part.labels.shape) for part in policy.passes_of(groups, 2)] == [(2, 13), (2, 13), (2, 10), (2, 10), (2, 11), (2, 11)]
    two, one = policy.passes_of(groups, 8), policy.passes_of(groups, 12)
    assert [tuple(part.labels.shape) for part in two] == [(8, 11), (4, 13)] and [tuple(part.labels.shape) for part in one] == [(12, 13)]
    merged = one[0]
    assert torch.equal(merged.input_ids[:4, :10], groups[1].input_ids) and torch.equal(merged.input_ids[8:], groups[0].input_ids)
    assert not bool(merged.loss_mask[:4, 10:].any()) and not bool(merged.loss_mask[4:8, 11:].any())
    assert all(not bool(value[:4, 10:].any()) for value in merged.fields.values() if value.ndim > 1)
    assert merged.fields["sampler_temperature"].shape == (12,)  # one value a row is kept as it is
    assert int(merged.loss_mask.sum()) == sum(int(g.loss_mask.sum()) for g in groups) == 96
    ks.check_teacher(merged, 1.0)  # the padded positions hold a distribution too
    signals = [ks.PolicyGradient(), ks.Weighted(ks.ForwardKL(1.0), 0.5)]
    apart = _grads(model, run, groups, signals)
    size = max(float(g.abs().max()) for g in apart.values())
    for passes in (two, one):
        together = _grads(model, run, passes, signals)
        assert max(float((together[n] - apart[n]).abs().max()) for n in apart) < 1e-5 * size
        assert loop.step_loss(model, passes, signals, run.params, run.precision)["weight"] == \
            loop.step_loss(model, groups, signals, run.params, run.precision)["weight"]
    loud = ks.Batch(merged.input_ids, merged.labels, torch.ones_like(merged.loss_mask),
                    {**merged.fields, "advantages": torch.ones_like(merged.fields["advantages"])}, merged.teacher)
    quiet = ks.Batch(merged.input_ids, merged.labels, merged.loss_mask,
                     {**merged.fields, "advantages": torch.ones_like(merged.fields["advantages"]) * merged.loss_mask}, merged.teacher)
    a, b = _grads(model, run, [loud], signals), _grads(model, run, [quiet], signals)
    assert max(float((a[n] - b[n]).abs().max()) for n in a) > 1e-3 * size
    with pytest.raises(ValueError, match="cannot be padded"):
        policy._padded(groups[0], 12)
    # The number of passes a step makes, from the settings alone, is what the groups give.
    assert [policy.passes_a_step(3, 4, rows) for rows in (2, 4, 8, 12, 16)] == [6, 3, 2, 1, 1]
    assert all(policy.passes_a_step(3, 4, rows) == len(policy.passes_of(groups, rows)) for rows in (2, 4, 8, 12, 16))
    assert policy.passes_a_step(3, 4, 3) is None  # a group of 4 in parts of 3 and 1: the lengths decide


def test_passes_filled_by_positions_keep_short_rows_together_and_give_the_same_step(files):
    """`passes_by_positions`: a step whose rows end at very different lengths (written in stages, each to its own
    end). Rows are cut after their last trained position and packed shortest first under a bound on rows and on
    positions, whatever prompt they continue: no pass holds more positions than the bound unless it is one row; a
    pass's rows are near one length; the count is a multiple of the ranks; every trained token is in exactly one
    pass; and the step's gradient and each signal's weight are those of the groups one a pass. Negative control:
    the same packing with a row left out gives another gradient."""
    model, teacher, run, _ = _models(files, "drifted")
    prompts = [torch.tensor([1, 250, 3, 77, 12, 40]), torch.tensor([5, 9, 200]), torch.tensor([7, 7, 31, 2])]
    free = policy.sample_groups(model, prompts, 4, 16, seed=3, precision=W2)
    eos = int(free[0].labels[0, 8])
    groups = []
    for g, group in enumerate(policy.sample_staged(model, prompts, 4, [16, 6, 12], seed=3, precision=W2, eos_token_id=eos, first=4)):
        advantages = torch.randn(group.labels.shape, generator=torch.Generator().manual_seed(g)) * group.loss_mask
        groups.append(ks.Batch(group.input_ids, group.labels, group.loss_mask, {**group.fields, "advantages": advantages},
                               kt.targets(teacher, group, k=32, temperature=1.0, precision="fp32")))
    lengths = sorted(int(m.nonzero().max()) + 1 for g in groups for m in g.loss_mask)
    assert lengths[-1] > 2 * lengths[0]  # the rows do differ much in length
    signals = [ks.PolicyGradient(), ks.Weighted(ks.ForwardKL(1.0), 0.5)]
    apart = _grads(model, run, groups, signals)
    size = max(float(g.abs().max()) for g in apart.values())
    for ranks in (1, 2, 4):
        passes = policy.passes_by_positions(groups, 4, 40, ranks)
        assert len(passes) % ranks == 0 and sum(len(p.labels) for p in passes) == 12
        assert all(len(p.labels) <= 4 and (len(p.labels) == 1 or p.labels.numel() <= 40) for p in passes)
        assert sum(int(p.loss_mask.sum()) for p in passes) == sum(int(g.loss_mask.sum()) for g in groups)
        widths = [p.labels.shape[1] for p in passes]
        assert all(bool(p.loss_mask[-1, -1]) for p in passes)  # a pass is as wide as its longest row, no wider
        if ranks == 1:
            assert widths == sorted(widths) and len(passes) > 3
        together = _grads(model, run, passes, signals)
        assert max(float((together[n] - apart[n]).abs().max()) for n in apart) < 1e-5 * size
        assert loop.step_loss(model, passes, signals, run.params, run.precision)["weight"] == \
            loop.step_loss(model, groups, signals, run.params, run.precision)["weight"]
    short = _grads(model, run, policy.passes_by_positions(groups, 4, 40)[1:], signals)
    assert max(float((short[n] - apart[n]).abs().max()) for n in apart) > 1e-3 * size
    with pytest.raises(ValueError, match="cannot be shared equally by 16 ranks"):
        policy.passes_by_positions(groups, 4, 40, 16)


def test_a_trainer_asked_for_passes_by_positions_fills_them_so_and_trains_the_same_step(files, tmp_path):
    """`--pass-positions`: every step's passes come from `passes_by_positions` under the run's rows a pass and the
    positions asked, and the run is the run with passes by rows alone to rounding (a step's loss is a sum over its
    tokens whatever passes hold them). Without the option the packing is never called."""
    run = dict(steps=3, eval_every=3, prompts_per_step=4, samples=8, pass_rows=8, eval_prompts=4, eval_samples=8)
    calls, real = [], policy.passes_by_positions

    def spy(groups, rows, positions, ranks=1):
        passes = real(groups, rows, positions, ranks)
        calls.append((rows, positions, ranks, len(groups), max(p.labels.numel() for p in passes)))
        return passes

    with patched(w2, passes_by_positions=spy):
        plain = policy.train(_args(files, tmp_path / "plain.jsonl", "opd", **run))
        assert not calls
        packed = policy.train(_args(files, tmp_path / "packed.jsonl", "opd", pass_positions=48, **run))
    assert [c[:4] for c in calls] == [(8, 48, 1, 4)] * 3 and all(c[4] <= 48 for c in calls)
    a, b = _evals(plain)[-1], _evals(packed)[-1]
    assert a["step"] == b["step"] == 3 and math.isclose(a["held_out"]["reverse_kl"], b["held_out"]["reverse_kl"], rel_tol=1e-3)


def test_plain_rows_distilled_beside_the_written_ones_hold_the_student_on_plain_text(files, tmp_path):
    """The RL stage with plain distillation batches in each step: the log carries the plain rows' KL, and after the
    same 12 steps the student is nearer its teacher on held-out plain rows than without them: 0.037 to 0.042 against
    0.079 to 0.095 over five seeds, from 0.020 (the reward on the written rows 0.49 to 0.51 against 0.51 to 0.52).
    Refused: plain rows without the anchor, whose targets the written rows need, and a number of them that does
    not fill whole passes."""
    rows = torch.randint(0, 256, (32, 17), generator=torch.Generator().manual_seed(21))
    paths = {name: tmp_path / f"{name}.safetensors" for name in ("train", "targets", "held", "held_targets")}
    save_file({"input_ids": rows[:24].int()}, str(paths["train"]))
    save_file({"input_ids": rows[24:].int()}, str(paths["held"]))
    distill.take_targets(files["teacher"], paths["train"], paths["targets"], k=32)
    distill.take_targets(files["teacher"], paths["held"], paths["held_targets"], k=32)
    run = dict(steps=12, eval_every=12, lr_latent=1e-2, lr_scale=1e-1, prompts_per_step=4, samples=8, pass_rows=8, anchor=0.1,
               eval_prompts=4, eval_samples=8, plain_held_out=[str(paths["held"]), str(paths["held_targets"])])
    pulled = policy.train(_args(files, tmp_path / "pulled.jsonl", "rl", distil=[str(paths["train"]), str(paths["targets"])],
                                distil_rows=8, distil_weight=4.0, **run), reward=low)
    free = policy.train(_args(files, tmp_path / "free.jsonl", "rl", **run), reward=low)
    assert pulled[0]["distil_rows"] == 8 and pulled[0]["distil_weight"] == 4.0 and pulled[0]["distil"] == [24, 17]
    assert free[0]["distil_rows"] == 0 and free[0]["distil"] is None and _evals(free)[-1]["train_plain_kl"] is None
    a, b = _evals(pulled), _evals(free)
    assert a[0]["held_out"]["plain"] == b[0]["held_out"]["plain"] and math.isfinite(a[-1]["train_plain_kl"]) and a[-1]["train_plain_kl"] > 0
    assert a[-1]["held_out"]["plain"]["held_out_kl"] < 0.8 * b[-1]["held_out"]["plain"]["held_out_kl"]
    assert a[-1]["train_anchor_kl"] > 0 and a[-1]["masked_share"] == 0.0 and a[-1]["train_reward"] > 0.4
    with pytest.raises(ValueError, match="--anchor above 0"):
        policy.train(_args(files, tmp_path / "x.jsonl", "rl", distil=[str(paths["train"]), str(paths["targets"])], distil_rows=8,
                           **{**run, "anchor": 0.0}), reward=low)
    with pytest.raises(ValueError, match="multiple of --pass-rows"):
        policy.train(_args(files, tmp_path / "y.jsonl", "rl", distil=[str(paths["train"]), str(paths["targets"])], distil_rows=12, **run), reward=low)
    for how in ({"distil_rows": -8}, {"distil_rows": 0}):  # a negative count, and --distil with no rows to take
        with pytest.raises(ValueError, match="with --distil-rows above 0"):
            policy.train(_args(files, tmp_path / "z.jsonl", "rl", distil=[str(paths["train"]), str(paths["targets"])], **how, **run), reward=low)


def test_the_answer_key_rewards_exactly_an_accepted_answer_that_then_ends(files, tmp_path):
    answers = torch.full((8, 2, 3), -1, dtype=torch.int32)
    answers[0, 0, :2], answers[0, 1, :1] = torch.tensor([7, 9]), torch.tensor([4])
    prompts = policy.read_prompts(_prompts(tmp_path / "keyed.safetensors", 8, 2, answers))
    short = policy.read_prompts(tmp_path / "keyed.safetensors", 4)  # only the prompts of at most 4 tokens
    assert 0 < len(short.ids) < 8 and bool((short.length <= 4).all()) and torch.equal(short.ids, prompts.ids[short.index])
    assert torch.equal(prompts.index, torch.arange(8)) and torch.equal(short.answers, prompts.answers[short.index])
    with pytest.raises(ValueError, match="no prompt is 2 tokens or shorter"):
        policy.read_prompts(tmp_path / "keyed.safetensors", 2)
    wrote = [([7, 9], True), ([4], True), ([7, 9], False), ([7], True), ([7, 9, 1], True), ([], True)]
    assert policy.answer_key(prompts, 0, wrote) == [1.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    assert policy.answer_key(prompts, 1, wrote) == [0.0] * 6  # a prompt with no accepted answer accepts nothing
    with pytest.raises(ValueError, match="holds no answers"):
        policy.answer_key(policy.read_prompts(files["held"]), 0, wrote)


def test_the_command_line_runs_both_stages(files, tmp_path, capsys):
    rows = torch.randint(0, 256, (8, 17), generator=torch.Generator().manual_seed(2))
    save_file({"input_ids": rows.int()}, str(tmp_path / "plain.safetensors"))
    distill.take_targets(files["teacher"], tmp_path / "plain.safetensors", tmp_path / "plain.teacher.safetensors", k=32)
    answers = torch.randint(0, 255, (8, 1, 1), generator=torch.Generator().manual_seed(3)).int()
    keyed = _prompts(tmp_path / "keyed.safetensors", 8, 5, answers)
    common = ["--student", str(files["student"]), "--teacher", str(files["teacher"]), "--held-out", str(keyed), "--steps", "2",
              "--eval-every", "1", "--eval-prompts", "4", "--samples", "4", "--max-new-tokens", "4", "--eos", "0", "--k", "32",
              "--lr-latent", "1e-3", "--lr-scale", "1e-2", "--plain-held-out", str(tmp_path / "plain.safetensors"),
              str(tmp_path / "plain.teacher.safetensors"), "--plain-rows", "4"]
    assert policy.main(["opd", *common, "--prompts", str(files["prompts"]), "--log", str(tmp_path / "opd.jsonl"), "--check-update"]) == 0
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [r["event"] for r in lines] == ["eval", "eval", "eval", "end"] and "reward" not in lines[0]["held_out"]
    assert math.isfinite(lines[0]["held_out"]["plain"]["held_out_kl"]) and lines[1]["steps_lowered"] in (0.0, 1.0)
    assert policy.main(["rl", *common, "--prompts", str(keyed), "--log", str(tmp_path / "rl.jsonl"), "--anchor", "0.5"]) == 0
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [r["event"] for r in lines] == ["eval", "eval", "eval", "end"]
    assert 0.0 <= lines[0]["held_out"]["reward"] <= 1.0 and lines[1]["train_anchor_kl"] > 0 and lines[1]["train_reward"] >= 0


def test_a_run_is_refused_unless_its_inputs_belong_together(files, tmp_path):
    with pytest.raises(ValueError, match="not a quantized student"):
        policy.train(_args(files, tmp_path / "x.jsonl", "opd", student=str(files["teacher"])))
    other = tmp_path / "other-teacher"
    ck.save(km.build(tiny_config(), seed=3), other, precision="fp32")
    with pytest.raises(ValueError, match="the student's teacher is"):
        policy.train(_args(files, tmp_path / "x.jsonl", "opd", teacher=str(other)))
    with pytest.raises(ValueError, match="no reward to check or to shuffle"):
        policy.train(_args(files, tmp_path / "x.jsonl", "opd", shuffle_rewards=True))
    with pytest.raises(ValueError, match="holds no answers"):  # rl from the command line checks with the answer key
        policy.train(_args(files, tmp_path / "x.jsonl", "rl", steps=1))
    with pytest.raises(ValueError, match="cannot fill a step"):
        policy.train(_args(files, tmp_path / "y.jsonl", "opd", prompts_per_step=64))
    with pytest.raises(ValueError, match="a group of one"):  # its advantage is zero: it would train nothing
        policy.train(_args(files, tmp_path / "y.jsonl", "rl", samples=1))
    for name in ("eval_every", "eval_prompts", "eval_samples", "samples", "prompts_per_step", "pass_rows", "max_new_tokens"):
        with pytest.raises(ValueError, match="is 1 or more"):  # refused before the models load, not at a division
            policy.train(_args(files, tmp_path / "y.jsonl", "opd", **{name: 0}))
    with pytest.raises(ValueError, match="token ID, or several"):
        policy.train(_args(files, tmp_path / "y.jsonl", "opd", eos=[]))
    save_file({"input_ids": torch.zeros(2, 4, dtype=torch.int32)}, str(tmp_path / "bad.safetensors"))
    with pytest.raises(ValueError, match="must hold input_ids"):
        policy.read_prompts(tmp_path / "bad.safetensors")
    save_file({"input_ids": torch.zeros(2, 4, dtype=torch.int32), "length": torch.tensor([0, 9], dtype=torch.int32)},
              str(tmp_path / "bad.safetensors"))
    with pytest.raises(ValueError, match="between 1 and 4 tokens"):
        policy.read_prompts(tmp_path / "bad.safetensors")
    assert not (tmp_path / "y.jsonl").exists()


@pytest.mark.parametrize("device", ["mps", "cuda"])
def test_the_drift_of_a_round_on_a_device_is_the_cpus(device):
    """`drift` sums |log ratio| and |advantage| in float64, which MPS does not hold: there it takes them to the host
    first (`codec._float64`), and on any device it counts the CPU's tokens, sums the same advantages, and gives the
    log ratios to the forward's precision. The training run calls it only where it keeps its rollouts."""
    if not (torch.backends.mps.is_available() if device == "mps" else torch.cuda.is_available()):
        pytest.skip(f"no {device} here")
    config = tiny_config()
    config.layer_types = ["full_attention"] * config.num_hidden_layers  # the CPU side runs no linear attention
    torch.manual_seed(0)
    model = km.build(config, dtype=torch.float32)
    g = torch.Generator().manual_seed(1)
    ids, labels = (torch.randint(0, config.vocab_size, (3, 8), generator=g) for _ in range(2))
    fields = {"sampler_logprobs": -6.0 * torch.rand(3, 8, generator=g), "advantages": torch.randn(3, 8, generator=g)}
    batch = ks.Batch(ids, labels, torch.rand(3, 8, generator=g) < 0.8, fields)
    band = ks.PolicyGradient(low=0.05, high=20.0)  # keeps some tokens and leaves out others
    found = policy.drift(model, "fp32", [batch], band)
    moved = ks.Batch(ids.to(device), labels.to(device), batch.loss_mask.to(device),
                     {name: t.to(device) for name, t in fields.items()})
    on = policy.drift(model.to(device), "fp32", [moved], band)
    assert 0 < found[0] < int(batch.loss_mask.sum()) and on[0] == found[0]
    assert on[2] == pytest.approx(found[2], rel=1e-12)
    assert on[1] == pytest.approx(found[1], rel=1e-5) and on[3] == pytest.approx(found[3], rel=1e-5)


@pytest.mark.parametrize("device", ["mps", "cuda"])
def test_the_stages_run_on_an_accelerator(files, tmp_path, device):
    """Sampling, the teacher's scoring, the anchor and the step with both models on a device; and with the teacher
    left on the CPU, the batch is moved to it and back."""
    if not (torch.backends.mps.is_available() if device == "mps" else torch.cuda.is_available()):
        pytest.skip(f"{device.upper()} hardware unavailable")
    how = dict(steps=2, eval_every=2, eval_prompts=4, device=device, check_update=True)
    opd = _evals(policy.train(_args(files, tmp_path / "opd.jsonl", "opd", student=str(files["drifted"]), **how)))
    assert opd[-1]["step_reverse_kl_after"] < opd[-1]["step_reverse_kl_before"] and opd[-1]["masked_share"] < 0.01
    assert opd[0]["held_out"]["reverse_kl"] == pytest.approx(files["away"][-1]["held_out"]["reverse_kl"], rel=0.5)
    rl = _evals(policy.train(_args(files, tmp_path / "rl.jsonl", "rl", anchor=1.0, teacher_device="cpu", **how), reward=low))
    assert math.isfinite(rl[-1]["held_out"]["reward"]) and rl[-1]["train_anchor_kl"] > 0 and rl[-1]["peak_memory_bytes"] > 0


# --- a student on frozen-code grids ---------------------------------------------------------------------------------

RATES = {"codebook": 1e-2, "row_scales": 1e-2, "affine_scales": 1e-2, "affine_mins": 1e-2, "rotation": 1e-3}
BACKWARDS = ["%s=%g" % kv for kv in reversed(RATES.items())]  # the same rates as another command line may give them


@pytest.fixture(scope="module")
def held_start(files):
    """The same teacher's weights fitted onto frozen-code grids (`frozen_code_start`): codebooks on the MLP, one of
    them rotated, affine groups on the full attention."""
    frozen_code_start(files["teacher"], files["root"] / "held-start")
    return files["root"] / "held-start"


def test_the_sampler_decodes_each_held_parameter_once_and_draws_what_the_plain_forward_draws(files, held_start,
                                                                                            monkeypatch):
    """While it writes, a student on frozen-code grids decodes each held parameter once (`vq.hold_decoded`), where its
    forward would decode every one at every token, and draws the tokens the reference sampler draws, which reads the
    whole prefix again at every token without holding anything. The weights are let go when it is done: a change to
    a codebook afterwards is what the next forward reads. Negative control: the same sampling without the hold
    decodes at every token."""
    model, manifest = ck.load(held_start)
    precision, held = manifest["precision"], vq.frozen(model)
    calls, real = [], vq.FrozenCodes.forward

    def counted(self, dtype=None):
        calls.append(id(self))
        return real(self, dtype)

    prompt = torch.tensor([5, 9, 200, 17])
    monkeypatch.setattr(vq.FrozenCodes, "forward", counted)
    batch = policy.sample(model, prompt, 4, 6, seed=3, precision=precision)
    decoded = len(calls)
    calls.clear()
    with patched(vq, hold_decoded=lambda model, dtype=None, islands=(): contextlib.nullcontext()):
        policy.sample(model, prompt, 4, 6, seed=3, precision=precision)
    assert decoded == len(held) and len(calls) == 6 * len(held)
    monkeypatch.undo()
    reference = kr.sample(model, prompt[None].repeat(4, 1), 6, seed=3, precision=precision)
    assert torch.equal(batch.input_ids, reference.input_ids)
    ours = kr.logprobs_of(model, batch, precision=precision)
    assert float((batch.fields["sampler_logprobs"] - ours)[batch.loss_mask].abs().max()) < 1e-5
    owner = model.get_submodule("model.layers.0.mlp.up_proj")
    assert owner.weight.device.type == "meta"  # let go: the placeholder between forwards
    with torch.no_grad():
        before = kr.logprobs_of(model, batch, precision=precision)
        held["model.layers.0.mlp.up_proj.weight"].codebook.mul_(2.0)
        after = kr.logprobs_of(model, batch, precision=precision)
    assert float((after - before).abs().max()) > 1e-4


def test_a_student_on_frozen_code_grids_trains_its_grids_parts_and_saves_held(files, held_start, tmp_path):
    """opd on a student held on frozen-code grids: with a rate for each kind the grids' parts move (codebooks, row
    scales, affine scales and minimums, the rotation's angles) and nothing else does: the codes, and every weight
    that is on no grid. The saved student carries the site map, loads held as the start was, with the teacher as
    its parent, and scores what the run last scored. The log counts the rotation's angles among those that train and
    says how far they have moved. Negative controls: without --lr-vq there is nothing to train, and a plain 16-bit
    artifact is not a student."""
    records = policy.train(_args(files, tmp_path / "held.jsonl", "opd", student=str(held_start), steps=3, eval_every=3,
                                 lr_vq=["%s=%g" % kv for kv in RATES.items()], save=str(tmp_path / "out")))
    start, evals = records[0], _evals(records)
    assert start["frozen_code_parameters"] == 16 and start["two_bit_linears"] == 0 and start["lr_vq"] == RATES
    assert records[-2]["event"] == "saved"
    before, _ = ck.load(held_start)
    after, manifest = ck.load(tmp_path / "out")
    assert manifest["lineage"]["parent"] == ck.load(files["teacher"])[1]["digest"]
    assert ck.read_frozen_codes(tmp_path / "out", manifest) == frozen_code_sites()
    trained = {n for names in vq.trained_names(after).values() for n in names}
    assert {n.rsplit(".", 1)[1] for n in trained} == {"codebook", "row_scales", "affine_scales", "affine_mins", "angles"}
    a, b = km.stored_state(before), km.stored_state(after)
    assert a.keys() == b.keys()
    moved = {n for n in a if not torch.equal(a[n], b[n])}
    assert moved == trained
    assert all(torch.equal(a[n], b[n]) for n in a if n.endswith(".codes"))
    prompts = policy.read_prompts(files["held"])
    teacher, _ = ck.load(files["teacher"])
    again = policy.evaluate(after, manifest["precision"], teacher, "fp32", prompts, count=8, samples=8,
                            max_new_tokens=8, eos_token_id=None, reward=None)
    assert again["reverse_kl"] == pytest.approx(evals[-1]["held_out"]["reverse_kl"], abs=1e-6)
    angles = [after.get_parameter(n).detach() for n in vq.trained_names(after)["rotation"]]
    assert start["angles_trained"] == sum(a.numel() for a in angles) > 0 and start["lr_vq_absent"] == []
    assert evals[0]["rotation_largest_angle"] == 0.0
    assert all(e["codes_changed"] is None for e in evals)  # no two-bit codes to change: not "none of them changed"
    assert evals[-1]["rotation_largest_angle"] == pytest.approx(max(float(a.abs().max()) for a in angles))
    assert evals[-1]["rotation_largest_angle"] >= evals[-1]["rotation_rms_angle"] > 0
    with pytest.raises(ValueError, match="nothing to train"):
        policy.train(_args(files, tmp_path / "none.jsonl", "opd", student=str(held_start), steps=1, eval_every=1))
    with pytest.raises(ValueError, match="not a quantized student"):
        policy.train(_args(files, tmp_path / "plain.jsonl", "opd", student=str(files["teacher"]), steps=1, eval_every=1))


def test_a_trainer_with_nothing_to_train_is_refused_before_it_claims_its_folder(files, held_start, tmp_path):
    """A student on frozen-code grids alone and no rate for any part it has: the trainer stops before it reads a prompt,
    writes a log or claims its --rollouts folder, so no writer spends a round on a run that will not train. Before,
    it wrote the run's record and its start line first. Positive control: with a rate the folder is claimed."""
    folder, log = tmp_path / "rollouts", tmp_path / "none.jsonl"
    trainer = dict(student=str(held_start), rollouts=str(folder), steps=1, eval_every=1, refresh=1, lag=0, wait_minutes=0.001)
    absent = dict(trainer, prompts=str(tmp_path / "no-such-prompts"))
    for rates in (None, []):
        with pytest.raises(ValueError, match="nothing to train"):
            policy.train(_args(files, log, "opd", lr_vq=rates, **absent))
    assert not folder.exists() and not log.exists()
    with pytest.raises(TimeoutError):  # no writer here
        policy.train(_args(files, log, "opd", lr_vq=["codebook=1e-2"], **trainer))
    start = json.loads(log.read_text(encoding="utf-8").splitlines()[0])
    assert policy.run_file(folder).exists() and start["lr_vq"] == {"codebook": 1e-2}


def test_a_two_bit_student_given_a_frozen_code_rate_logs_that_it_has_no_such_part(files, tmp_path):
    start = policy.train(_args(files, tmp_path / "absent.jsonl", "opd", steps=1, eval_every=1, eval_samples=2, samples=4,
                               lr_vq=["codebook=1e-2"]))[0]
    assert start["lr_vq"] is None and start["lr_vq_absent"] == ["codebook"] and start["angles_trained"] == 0


def test_a_gathered_student_on_frozen_code_grids_reads_back_and_assembles_held(files, held_start, tmp_path):
    """What a sharded run or a trainer publishing for its writers writes (`write_gathered`) carries the site map: the
    gathered student reads back held on the same grids with the same logits to the bit, and `assemble` makes the
    checkpoint a next stage loads held. Negative control: the record without its site map does not load."""
    model, manifest = ck.load(held_start)
    state = {n: t.detach().clone() for n, t in km.stored_state(model).items()}
    recorded = {"precision": manifest["precision"], "step": 0, "trainable": [], "parent": manifest["lineage"]["parent"],
                "sites": [], "config": model.config.to_dict(), "sign_latents": False, "rotation": None,
                "frozen_codes": frozen_code_sites().to_record()}
    distill.write_gathered(tmp_path / "gathered", state, recorded)
    back, meta = distill.read_gathered(tmp_path / "gathered")
    ids = torch.randint(0, 255, (2, 9), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        assert torch.equal(back(ids).logits, model(ids).logits)
    assert sorted(vq.frozen(back)) == sorted(vq.frozen(model)) and meta["frozen_codes"] == recorded["frozen_codes"]
    out = distill.assemble(tmp_path / "gathered", tmp_path / "assembled")
    loaded, assembled = ck.load(tmp_path / "assembled")
    assert out["digest"] == assembled["digest"] and ck.read_frozen_codes(tmp_path / "assembled", assembled) == frozen_code_sites()
    with torch.no_grad():
        assert torch.equal(loaded(ids).logits, model(ids).logits)
    distill.write_gathered(tmp_path / "bare", state, {**recorded, "frozen_codes": None})
    with pytest.raises(km.StrictLoadError):
        distill.read_gathered(tmp_path / "bare")


def test_the_rates_of_the_frozen_code_kinds_are_read_from_the_command_line():
    assert distill.vq_rates(None) is None and distill.vq_rates([]) is None
    assert distill.vq_rates(["codebook=1e-3", "rotation=2e-4"]) == {"codebook": 1e-3, "rotation": 2e-4}
    assert distill.vq_rates({"row_scales": 1}) == {"row_scales": 1.0}
    for bad in (["codebook"], ["codebook=1", "codebook=2"], ["latents=1e-3"]):
        with pytest.raises(ValueError):
            distill.vq_rates(bad)
    args = policy.parser().parse_args(["opd", "--student", "s", "--teacher", "t", "--prompts", "p", "--held-out", "h",
                                       "--steps", "1", "--log", "l", "--lr-vq", "codebook=1e-3", "--lr-vq", "rotation=1e-4"])
    assert distill.vq_rates(args.lr_vq) == {"codebook": 1e-3, "rotation": 1e-4}


def test_a_writer_holds_a_frozen_code_student_for_good_and_writes_its_steps(files, held_start, tmp_path, monkeypatch):
    """A writer (--rollouts) starts from a student on frozen-code grids: it decodes each held parameter once for the
    model's life (`hold_for_good`), however many continuations and readings it writes from it, and the steps it writes
    carry, as the record each token was drawn with, the log-probabilities the plain forward of the start gives those
    tokens."""
    folder = tmp_path / "rollouts"
    args = _args(files, tmp_path / "w.jsonl", "opd", student=str(held_start), rollouts=str(folder), steps=2, refresh=2,
                 writer=0, writers=1, wait_minutes=0.02, lag=0, prompts_per_step=4, samples=4, eval_prompts=2,
                 eval_samples=2)
    model, manifest = ck.load(held_start)
    policy._claim(folder, manifest["digest"], policy._written_under(args, policy.read_prompts(files["prompts"])), None)
    decoded, real = [], vq.FrozenCodes.forward
    with monkeypatch.context() as patch, pytest.raises(TimeoutError, match="no student version"):
        patch.setattr(vq.FrozenCodes, "forward", lambda self, dtype=None: decoded.append(1) or real(self, dtype))
        policy.write(args)  # no trainer here publishes the run's end
    assert len(decoded) == len(vq.frozen(model)) == 16
    records = [json.loads(line) for line in (tmp_path / "w.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["version"] for r in records if r["event"] == "loaded"] == [0]
    assert [r["step"] for r in records if r["event"] == "written"] == [0, 1]
    for step in range(2):
        for batch in policy.read_step(policy.step_file(folder, step), "cpu")[0]:
            plain = kr.logprobs_of(model, batch, precision=manifest["precision"])
            gap = (batch.fields["sampler_logprobs"] - plain)[batch.loss_mask].abs()
            assert gap.numel() and float(gap.max()) < 1e-5


@pytest.mark.parametrize("what,refusal", [
    ("as it was published", None),
    ("nothing held", "version 1 is not a quantized student"),
    ("another teacher's", "version 1 is not a student of the teacher"),
    ("a start of another teacher's", "version 0 is not a student of the teacher")])
def test_a_writer_writes_from_no_version_that_is_not_a_student_of_its_teacher(files, held_start, tmp_path, what, refusal):
    """What a writer finds in the run's folder is checked before a row is written from it: a published version with no
    two-bit linears and no frozen codes, a version of another teacher than the writer's, and a start of another teacher
    are refused. Positive control: the version as a trainer publishes it is loaded and its step written."""
    folder, teacher_dir = tmp_path / "rollouts", files["teacher"]
    model, manifest = ck.load(held_start)
    recorded = {"precision": manifest["precision"], "step": 1, "trainable": [], "parent": manifest["lineage"]["parent"],
                "sites": [], "config": model.config.to_dict(), "sign_latents": False, "rotation": None,
                "frozen_codes": frozen_code_sites().to_record(), "held_dtypes": vq.held_dtypes(model)}
    if what == "nothing held":
        model, recorded = ck.load(files["teacher"])[0], {**recorded, "frozen_codes": None, "held_dtypes": None}
    elif what == "another teacher's":
        recorded["parent"] = "0" * 64
    elif what == "a start of another teacher's":
        teacher_dir = tmp_path / "other"
        ck.save(km.build(tiny_config(), seed=3), teacher_dir, precision="fp32")
    args = _args(files, tmp_path / "w.jsonl", "opd", student=str(held_start), teacher=str(teacher_dir), rollouts=str(folder),
                 steps=2, refresh=1, writer=0, writers=1, wait_minutes=0.001, lag=0, prompts_per_step=4, samples=2,
                 eval_prompts=2, eval_samples=2, max_new_tokens=2)
    policy._claim(folder, manifest["digest"], policy._written_under(args, policy.read_prompts(files["prompts"])), None)
    state = {n: t.detach().clone() for n, t in km.stored_state(model).items()}
    distill.write_gathered(policy.version_folder(folder, 1), state, recorded)
    with pytest.raises(ValueError if refusal else TimeoutError, match=refusal or "no student version"):
        policy.write(args)  # without a refusal it stops at version 2, which no trainer here publishes
    records = [json.loads(line) for line in (tmp_path / "w.jsonl").read_text(encoding="utf-8").splitlines()]
    good = {None: [0, 1]}.get(refusal, [0] if "version 1" in str(refusal) else [])
    assert [r["version"] for r in records if r["event"] == "loaded"] == good
    assert [r["step"] for r in records if r["event"] == "written"] == good


@pytest.mark.parametrize("held", ["frozen codes", "two-bit linears"])
def test_a_start_that_names_no_teacher_is_refused_before_the_run_claims_its_folder(files, held_start, tmp_path, held):
    """A quantized artifact without a parent: nothing says which teacher its run distils from, or which its saves would
    name. Each stage refuses it as it refuses a plain one, a trainer before it claims its folder. Positive control:
    the same artifact with its parent is a start (`quantized_start`)."""
    source = held_start if held == "frozen codes" else files["student"]
    sites = frozen_code_sites().to_record() if held == "frozen codes" else None
    model, manifest = ck.load(source)
    assert distill.quantized_start(source, manifest) == (manifest["lineage"]["parent"], sites)
    orphan, folder = tmp_path / "orphan", tmp_path / "rollouts"
    ck.save(model, orphan, precision=manifest["precision"], step=0, **({"frozen_codes": sites} if sites else {}))
    shared = dict(student=str(orphan), lr_vq=["codebook=1e-2"])
    with pytest.raises(ValueError, match="whose parent is its teacher's digest"):
        policy.train(_args(files, tmp_path / "opd.jsonl", "opd", teacher=None, rollouts=str(folder), refresh=1, lag=0,
                           wait_minutes=0.001, **shared))
    with pytest.raises(ValueError, match="whose parent is its teacher's digest"):
        sft.train(argparse.Namespace(**_sft_args(tmp_path / "sft.jsonl", rows="none", mask="none", targets="none",
                                                 **{**shared, "compute": "fp32"})))
    assert not folder.exists() and not (tmp_path / "opd.jsonl").exists() and not (tmp_path / "sft.jsonl").exists()


def test_a_stage_runs_a_student_under_the_contract_it_was_saved_under_in_the_runs_dtype():
    """`run_precision`: a student on frozen-code grids keeps the plain contract it was saved under where that computes in
    bf16 already, its fp32 islands as narrow as they were, and a two-bit one takes its sibling. A plain contract no
    stage can run is refused: one a caller registered with its vocabulary tables on a grid, or with bf16 masters."""
    expected = {("fp32", "fp32"): "fp32", ("fp32", "bf16"): "bf16", ("bf16", "bf16"): "bf16", ("bf16", "fp32"): "fp32",
                ("bf16-narrow", "bf16"): "bf16-narrow", ("bf16-narrow", "fp32"): "fp32",
                ("w2-h32-fp32", "bf16"): "w2-h32-bf16", ("w2-h32-bf16", "fp32"): "w2-h32-fp32"}
    assert {asked: distill.run_precision(*asked) for asked in expected} == expected
    with testing.isolated_contracts():
        kp.register_contract("example-tables", kp.Contract(torch.float32, None, tables=kp.contract("w2-h32-v4-fp32").tables), by="tests")
        kp.register_contract("example-bf16-masters", kp.Contract(torch.bfloat16, None), by="tests")
        for name in ("example-tables", "example-bf16-masters"):
            for compute in ("fp32", "bf16"):
                with pytest.raises(ValueError, match=f"'{name}' is not a plain contract with fp32 masters"):
                    distill.run_precision(name, compute)


# --- a base kept in bf16, and a student saved from it ----------------------------------------------------------------

def _island_sites():
    """`frozen_code_sites` and the linear attention's input projection, which sits inside the tiny model's fp32
    island (its gated delta rule), on 3-bit affine groups."""
    return vq.SiteMap({**frozen_code_sites().sites,
                       r".*\.linear_attn\.in_proj_qkv\.weight": vq.Site(vq.Affine(bits=3, group=16))})


def _process(stage, values):
    """The command of a stage (`policy` or `sft`) in a process of its own, a writer or a rank, from its settings. Not a
    thread: a model being built sets its process's default dtype, so two built at once may take each other's."""
    return [sys.executable, "-c", f"import argparse; from kilearn.w2 import {stage}\n"
                                  f"{stage}.train(argparse.Namespace(**{values!r}))"]


def _under(model, precision="bf16"):
    from kilearn import onboard

    return kp.compute(precision, model, onboard.fp32_modules(model, precision), onboard.lowered(model, precision))


@pytest.fixture(scope="module")
def kept_bf16(files):
    """The teacher kept as a large base is: stored in bf16 with its fp32 islands in fp32 (the frozen base held in bf16),
    and a student fitted from it in those dtypes onto `_island_sites`, saved the same way with the teacher's digest as
    parent. Returns (teacher folder, student folder, the student as it was held in memory)."""
    from kilearn import onboard

    fp32, _ = ck.load(files["teacher"])
    model = km.build(fp32.config, dtype=torch.bfloat16, init=False)  # its config declares bf16, as an import's does
    model.load_state_dict({n: t.to(torch.bfloat16) for n, t in fp32.state_dict().items()})
    islands = set(onboard.fp32_modules(model, "bf16"))
    for m in model.modules():
        if type(m).__name__ in islands:
            m.float()
    kp.hold_base(model, torch.bfloat16)
    model.requires_grad_(False)
    root = files["root"]
    teacher = ck.save(model, root / "teacher-bf16", precision="bf16")
    student, _ = ck.load(root / "teacher-bf16", stored_dtypes=True)
    vq.install(student, _island_sites(), seed=0)
    ck.save(student, root / "held-bf16", precision="bf16", parent=teacher["digest"],
            frozen_codes=_island_sites().to_record())
    return root / "teacher-bf16", root / "held-bf16", student


def test_a_student_kept_in_bf16_loads_as_saved_each_held_parameter_in_its_own_dtype(files, kept_bf16):
    """`load_as_saved` loads a student stored in bf16 in its stored dtypes, each held parameter cast as it was held:
    the island's projection to fp32, the rest to bf16, and the logits are the saved model's to the bit. An artifact
    stored in its masters loads as the default load does. Negative controls: the default load refuses the bf16
    student, and one with a parameter held in the island loaded without a record of its held dtypes is refused."""
    _, student_dir, held = kept_bf16
    loaded, manifest = ck.load_as_saved(student_dir)
    dtypes = vq.held_dtypes(loaded)
    island = [n for n in dtypes if ".linear_attn." in n]
    assert island and all(dtypes[n] == "float32" for n in island)
    assert {dtypes[n] for n in dtypes if n not in island} == {"bfloat16"} and dtypes == vq.held_dtypes(held)
    ids = torch.randint(0, 255, (2, 9), generator=torch.Generator().manual_seed(1))
    with torch.no_grad(), _under(loaded):
        got = loaded(ids).logits
    with torch.no_grad(), _under(held):
        assert torch.equal(got, held(ids).logits)
    assert distill.quantized_start(student_dir, manifest)[1] == _island_sites().to_record()
    plain, _ = ck.load_as_saved(files["teacher"])
    default, _ = ck.load(files["teacher"])
    assert ck.stored_as_masters("fp32", ck.verify(files["teacher"], mode="header")["tensors"])
    assert all(torch.equal(a, b) for a, b in zip(km.stored_state(plain).values(), km.stored_state(default).values()))
    with pytest.raises(km.StrictLoadError):
        ck.load(student_dir)
    bare, _ = ck.load(files["root"] / "teacher-bf16", stored_dtypes=True)  # held in the build dtype, as a load installs it
    vq.install(bare, _island_sites(), seed=0)
    vq.hold_in(bare, dict.fromkeys(dtypes, "bfloat16"))
    with pytest.raises(ValueError, match="linear_attn.* inside an fp32 island .* record of each held parameter's dtype"):
        ck.as_stored(bare, km.stored_state(loaded), None)
    with pytest.raises(ValueError, match="not alone, the model's held parameters"):
        vq.hold_in(loaded, {**dtypes, "model.layers.0.mlp.gate.weight": "float32"})
    with pytest.raises(ValueError, match="not alone, the model's held parameters"):
        vq.hold_in(loaded, {n: d for n, d in dtypes.items() if n not in island})
    with pytest.raises(ValueError, match="a held parameter's dtype is one of"):
        vq.hold_in(loaded, {**dtypes, island[0]: "int8"})


def _unrecorded(folder, out):
    """The artifact in `folder` as it was saved before each held parameter's dtype was recorded."""
    shutil.copytree(folder, out)
    (out / ck.HELD_DTYPES_FILE).unlink()
    manifest = json.loads((out / mf.MANIFEST_FILE).read_text(encoding="utf-8"))
    del manifest["files"][ck.HELD_DTYPES_FILE]
    manifest["digest"] = mf.digest(manifest)
    (out / mf.MANIFEST_FILE).write_text(json.dumps(manifest), encoding="utf-8")
    return out


@pytest.mark.parametrize("kept", ["masters", "bf16", "bf16, one in the island"])
def test_a_held_student_saved_before_its_dtypes_were_recorded_loads_unless_an_island_holds_one(files, kept_bf16, tmp_path,
                                                                                              kept):
    """`load(stored_dtypes=True)`, which kilearn-run loads every artifact with, on a held student from before the record:
    in fp32 masters (the island's projection held too), or kept in bf16 with nothing held in an fp32 island, every held
    parameter was held in the dtype the model is built in, so it loads and gives the recorded artifact's logits to the
    bit. Negative control: kept in bf16 with the island's projection held, which the build dtype gets wrong, it is
    refused."""
    teacher_dir, island_dir, _ = kept_bf16
    if kept == "masters":
        folder, precision = tmp_path / "recorded", "fp32"
        frozen_code_start(files["teacher"], folder, sites=_island_sites())
    elif kept == "bf16":
        folder, precision = tmp_path / "recorded", "bf16"
        student, manifest = ck.load(teacher_dir, stored_dtypes=True)
        vq.install(student, frozen_code_sites(), seed=0)
        ck.save(student, folder, precision="bf16", parent=manifest["digest"], frozen_codes=frozen_code_sites().to_record())
    else:
        with pytest.raises(ValueError, match="linear_attn.* inside an fp32 island"):
            ck.load(_unrecorded(island_dir, tmp_path / "old"), stored_dtypes=True)
        return
    recorded, _ = ck.load(folder, stored_dtypes=True)
    old, manifest = ck.load(_unrecorded(folder, tmp_path / "old"), stored_dtypes=True)
    assert ck.HELD_DTYPES_FILE not in manifest["files"]
    assert vq.held_dtypes(old) == vq.held_dtypes(recorded) and len(vq.frozen(old)) > 0
    ids = torch.randint(0, 255, (2, 9), generator=torch.Generator().manual_seed(5))
    with torch.no_grad(), _under(old, precision):
        got = old(ids).logits
    with torch.no_grad(), _under(recorded, precision):
        assert torch.equal(got, recorded(ids).logits)


def test_a_held_dtype_record_is_read_only_with_the_bytes_its_manifest_declares(kept_bf16, tmp_path):
    """The record of each held parameter's dtype is a declared file: read against a manifest verified only in its
    header (what a stage's start reads, `quantized_start`), other bytes are refused before they are parsed."""
    _, student_dir, held = kept_bf16
    shutil.copytree(student_dir, tmp_path / "student")
    manifest = ck.verify(tmp_path / "student", mode="header")
    assert ck.read_declared(tmp_path / "student", manifest, ck.HELD_DTYPES_FILE) == vq.held_dtypes(held)
    record = tmp_path / "student" / ck.HELD_DTYPES_FILE
    record.write_text(record.read_text(encoding="utf-8").replace("float32", "bfloat16"), encoding="utf-8")
    with pytest.raises(ValueError, match="content mismatch before parsing"):
        ck.read_declared(tmp_path / "student", manifest, ck.HELD_DTYPES_FILE)


def test_a_gathered_student_kept_in_bf16_reads_back_in_its_dtypes(kept_bf16, tmp_path):
    """A student kept in bf16 gathers in those dtypes, with its held dtypes in the record (as the trainers record
    them): it reads back with the same logits to the bit. Negative control: the record without them is refused."""
    _, student_dir, _ = kept_bf16
    model, manifest = ck.load_as_saved(student_dir)
    state = {n: t.detach().clone() for n, t in km.stored_state(model).items()}
    recorded = {"precision": manifest["precision"], "step": 0, "trainable": [], "parent": manifest["lineage"]["parent"],
                "sites": [], "config": model.config.to_dict(), "sign_latents": False, "rotation": None,
                "frozen_codes": _island_sites().to_record(), "held_dtypes": vq.held_dtypes(model)}
    distill.write_gathered(tmp_path / "gathered", state, recorded)
    back, _ = distill.read_gathered(tmp_path / "gathered")
    assert vq.held_dtypes(back) == vq.held_dtypes(model)
    assert kp.base_dtype(back) == kp.base_dtype(model) == torch.bfloat16 and km.config_sha256(back.config) == km.config_sha256(model.config)
    ids = torch.randint(0, 255, (2, 9), generator=torch.Generator().manual_seed(2))
    with torch.no_grad(), _under(back):
        got = back(ids).logits
    with torch.no_grad(), _under(model):
        assert torch.equal(got, model(ids).logits)
    distill.write_gathered(tmp_path / "bare", state, {**recorded, "held_dtypes": None})
    with pytest.raises(ValueError, match="record of each held parameter's dtype"):
        distill.read_gathered(tmp_path / "bare")


def test_opd_runs_a_student_and_a_teacher_kept_in_bf16_and_saves_what_loads_back(files, kept_bf16, tmp_path):
    """opd with the student and the teacher both kept in bf16 (before, the stage's default load refused both): the
    grids' parts move and nothing else does, and the saved student loads as saved, held as the start was, the island's
    projection still decoding to fp32."""
    teacher_dir, student_dir, _ = kept_bf16
    records = policy.train(_args(files, tmp_path / "bf16.jsonl", "opd", student=str(student_dir),
                                 teacher=str(teacher_dir), compute="bf16", steps=2, eval_every=2,
                                 lr_vq=["%s=%g" % kv for kv in RATES.items()], save=str(tmp_path / "out")))
    before, _ = ck.load_as_saved(student_dir)
    assert records[0]["frozen_code_parameters"] == len(vq.frozen(before)) == 19 and records[-2]["event"] == "saved"
    after, manifest = ck.load_as_saved(tmp_path / "out")
    assert vq.held_dtypes(after) == vq.held_dtypes(before)
    trained = {n for names in vq.trained_names(after).values() for n in names}
    a, b = km.stored_state(before), km.stored_state(after)
    assert {n for n in a if not torch.equal(a[n], b[n])} == trained and trained
    assert {t.dtype for n, t in b.items() if n not in trained and t.is_floating_point()} == {torch.bfloat16, torch.float32}


def test_a_writers_held_weights_keep_an_islands_layer_in_its_own_dtype(kept_bf16):
    """The sampler decodes each held parameter once in the compute dtype, except those whose layer an fp32 island runs
    with autocast off (`vq.in_islands`): those stay in their layer's dtype, and weights held under the contract give
    the plain forward's logits to the bit. Negative control: cast with the rest, the island's matmul meets an fp32 input and fails."""
    _, _, held = kept_bf16
    names = vq.in_islands(held, "bf16")
    assert names and names == {n for n in vq.frozen(held) if ".linear_attn." in n}
    # Under a narrow contract the island's q/k/v projection is one of its lowered children: autocast runs it at the
    # compute dtype, so its weight is cast with the rest.
    assert all(n.endswith(".linear_attn.in_proj_qkv.weight") for n in names) and vq.in_islands(held, "bf16-narrow") == frozenset()
    ids = torch.randint(0, 255, (2, 9), generator=torch.Generator().manual_seed(3))
    with torch.no_grad(), _under(held):
        plain = held(ids).logits
    # The contract first, so the hold decodes under its autocast as the plain forward's decode does (a rotated site's
    # turn is a matmul).
    with torch.no_grad(), _under(held), policy.held_weights(held, torch.bfloat16, islands=names):
        assert torch.equal(held(ids).logits, plain)
    with torch.no_grad(), _under(held), policy.held_weights(held, torch.bfloat16):
        with pytest.raises(RuntimeError, match="same dtype"):
            held(ids)


def test_the_teachers_targets_are_taken_from_a_teacher_kept_in_bf16(kept_bf16, tmp_path):
    """The SFT stage's targets (`distill.take_targets`) come from a teacher kept in bf16, loaded as saved, with that
    teacher's digest; before, its default load refused the teacher. They are the targets of the teacher as loaded."""
    teacher_dir, _, _ = kept_bf16
    rows = torch.randint(0, 255, (4, 9), generator=torch.Generator().manual_seed(4))
    save_file({"input_ids": rows.int()}, str(tmp_path / "rows.safetensors"))
    distill.take_targets(teacher_dir, tmp_path / "rows.safetensors", tmp_path / "targets.safetensors", k=8)
    model, manifest = ck.load_as_saved(teacher_dir)
    with kt.Stored(tmp_path / "targets.safetensors", rows=rows, teacher_digest=manifest["digest"]) as stored:
        got = stored.select(torch.arange(4), "cpu")
    want = kt.targets(model, kt.rows_batch(rows), k=8, temperature=1.0, precision=manifest["precision"])
    assert torch.equal(got.ids, want.ids)


def test_a_trainer_kept_in_bf16_publishes_versions_its_writer_loads_as_trained(files, kept_bf16, tmp_path):
    """opd with a writer (--rollouts) on a student and a teacher kept in bf16: each version the trainer publishes
    records each held parameter's dtype, the writer loads every one (a version without the record would be refused
    in its stored dtypes) and writes every step, and the last version reads back held as the start was. The writer
    runs in a process of its own, as a stage runs it."""
    teacher_dir, student_dir, _ = kept_bf16
    folder = tmp_path / "rollouts"
    shared = dict(student=str(student_dir), teacher=str(teacher_dir), compute="bf16", rollouts=str(folder), steps=2,
                  refresh=1, writer=0, writers=1, wait_minutes=1.0, lag=0, prune=False, recompute=0, eval_every=2,
                  prompts_per_step=4, samples=4, eval_prompts=2, eval_samples=2,
                  lr_vq=["%s=%g" % kv for kv in RATES.items()])
    written_args = vars(_args(files, tmp_path / "writer.jsonl", "opd", write=True, **shared))
    writer = subprocess.Popen(_process("policy", written_args), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        policy.train(_args(files, tmp_path / "trainer.jsonl", "opd", **shared))
        code = writer.wait(timeout=180)
    finally:
        writer.kill()
        _, err = writer.communicate()
    assert code == 0, err[-4000:]
    assert torch.get_default_dtype() == torch.float32
    written = [json.loads(line) for line in (tmp_path / "writer.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["step"] for r in written if r["event"] == "written"] == [0, 1]
    start, _ = ck.load_as_saved(student_dir)
    last, meta = distill.read_gathered(policy.version_folder(folder, 2))
    assert meta["held_dtypes"] == vq.held_dtypes(start) == vq.held_dtypes(last)


def _chat_rows(root, teacher_dir):
    """Rows for the SFT stage, with the teacher's targets."""
    rows = torch.randint(0, 255, (16, 17), generator=torch.Generator().manual_seed(6))
    trained = torch.ones(16, 17, dtype=torch.bool)
    trained[:, 0] = False
    save_file({"input_ids": rows.int()}, str(root / "rows"))
    sft.write_mask(root / "mask", rows, trained, torch.full((16,), 17), torch.zeros(16, dtype=torch.long), ("chat",))
    distill.take_targets(teacher_dir, root / "rows", root / "targets", k=8)
    return {name: str(root / name) for name in ("rows", "mask", "targets")}


def _sft_args(log, **changes):
    values = dict(held_out=[], plain_held_out=None, plain_rows=0, steps=4, eval_every=2, batch_rows=4, micro_batches=1,
                  fused=False, compute="bf16", lr_floor=0.0, lr_rotation=None, rotation="basis", lam=0.5, temperature=1.0,
                  lr_latent=1e-3, lr_scale=1e-2, lr_vq=["%s=%g" % kv for kv in RATES.items()], warmup=0.1,
                  max_grad_norm=None, seed=0, device="cpu", mesh=False, save=None, log=str(log))
    return {**values, **changes}


def _went_on_as_the_whole_run(student_dir, whole, resumed, step):
    """A resumed run ended with the unbroken run's tensors, trained, and both read back with the start's held dtypes. The
    checkpoint is of a step in between: its trained tensors are neither the start's nor the end's."""
    start, _ = ck.load_as_saved(student_dir)
    a, b, before = (km.stored_state(m) for m in (distill.read_gathered(whole)[0], distill.read_gathered(resumed)[0], start))
    middle = km.stored_state(distill.read_gathered(step)[0])
    assert a.keys() == b.keys() == before.keys() and {n: t.dtype for n, t in a.items()} == {n: t.dtype for n, t in b.items()}
    assert max(float((a[n].double() - b[n].double()).abs().max()) for n in a) < 1e-6
    trained = {n for names in vq.trained_names(start).values() for n in names}
    assert {n for n in a if not torch.equal(a[n], before[n])} == trained and trained
    assert any(float((a[n].double() - middle[n].double()).abs().max()) > 1e-4 for n in trained)
    for folder in (whole, resumed, step):
        assert distill.read_gathered(folder)[1]["held_dtypes"] == vq.held_dtypes(start)


def _refused_under_other_rates(stage, values, tmp_path):
    """A resume with one `--lr-vq` rate changed is refused by every rank, before the run writes a line."""
    log = tmp_path / "other-rates.jsonl"
    other = {**values, "log": str(log), "save": str(tmp_path / "other"), "checkpoint": str(tmp_path / "other-ck"),
             "lr_vq": ["%s=%g" % kv for kv in {**RATES, "rotation": 2 * RATES["rotation"]}.items()]}
    results = testing.ranks(_process(stage, other), 2)
    for code, _, err in results:
        assert code != 0 and "was written by a run with other settings" in err and "lr_vq" in err, err[-2000:]
    assert not log.exists()


def test_sharded_sft_on_a_student_kept_in_bf16_goes_on_from_its_checkpoint(kept_bf16, tmp_path):
    """The SFT stage on a student kept in bf16, on two ranks: the checkpoint and the gathered student carry each held
    parameter's dtype (without them the resume, and `w2_pilot assemble`, would be refused after the training), and
    the run started again from the checkpoint, its rates named in another order, ends with the unbroken run's student.
    With another rate it is another run, and is refused."""
    teacher_dir, student_dir, _ = kept_bf16
    chat = _chat_rows(tmp_path, teacher_dir)
    shared = dict(chat, mesh=True, checkpoint_every=2, batch_rows=4)
    whole = _sft_args(tmp_path / "whole.jsonl", student=str(student_dir), checkpoint=str(tmp_path / "ck"),
                      save=str(tmp_path / "whole"), **shared)
    again = _sft_args(tmp_path / "again.jsonl", student=None, resume=str(tmp_path / "ck" / "step-2"),
                      checkpoint=str(tmp_path / "again-ck"), save=str(tmp_path / "again"), lr_vq=BACKWARDS, **shared)
    for values in (whole, again):
        results = testing.ranks(_process("sft", values), 2)
        assert [code for code, _, _ in results] == [0, 0], results
    _went_on_as_the_whole_run(student_dir, tmp_path / "whole", tmp_path / "again", tmp_path / "ck" / "step-2")
    _refused_under_other_rates("sft", again, tmp_path)
    # How far the log says the frozen-code rotations have moved, each rank holding its part, is how far they are.
    last = _evals([json.loads(line) for line in (tmp_path / "whole.jsonl").read_text(encoding="utf-8").splitlines()])[-1]
    student, _ = distill.read_gathered(tmp_path / "whole")
    angles = torch.cat([student.get_parameter(n).detach().double().flatten() for n in vq.trained_names(student)["rotation"]])
    assert last["rotation_largest_angle"] == pytest.approx(float(angles.abs().max()), rel=1e-6) and float(angles.abs().max()) > 0
    assert last["rotation_rms_angle"] == pytest.approx(float(angles.square().mean().sqrt()), rel=1e-6)


def test_sharded_trainers_kept_in_bf16_go_on_from_their_checkpoint(files, kept_bf16, tmp_path):
    """opd on a student and a teacher kept in bf16, two trainer ranks and a writer: started again from their checkpoint
    on the steps already written, their rates named in another order, the trainers end with the unbroken run's student.
    With another rate it is another run, and is refused."""
    teacher_dir, student_dir, _ = kept_bf16
    shared = dict(compute="bf16", steps=4, refresh=2, eval_every=2, writer=0, writers=1, wait_minutes=1.0, lag=0, prune=False,
                  recompute=0, prompts_per_step=4, samples=4, pass_rows=4, eval_prompts=2, eval_samples=2,
                  lr_vq=["%s=%g" % kv for kv in RATES.items()])
    trainer = dict(shared, teacher=None, mesh=True, checkpoint_every=2)
    whole = vars(_args(files, tmp_path / "whole.jsonl", "opd", student=str(student_dir), rollouts=str(tmp_path / "steps"),
                       checkpoint=str(tmp_path / "ck"), save=str(tmp_path / "whole"), **trainer))
    writer = subprocess.Popen(_process("policy", vars(_args(files, tmp_path / "writer.jsonl", "opd", write=True, student=str(student_dir),
                                                            teacher=str(teacher_dir), rollouts=str(tmp_path / "steps"), **shared))),
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        results = testing.ranks(_process("policy", whole), 2)
        assert [code for code, _, _ in results] == [0, 0], results
        code = writer.wait(timeout=180)
    finally:
        writer.kill()
        _, err = writer.communicate()
    assert code == 0, err[-4000:]
    shutil.copytree(tmp_path / "steps", tmp_path / "again-steps")
    shutil.rmtree(policy.version_folder(tmp_path / "again-steps", 4))  # published after the checkpoint
    again = vars(_args(files, tmp_path / "again.jsonl", "opd", student=None, rollouts=str(tmp_path / "again-steps"),
                       resume=str(tmp_path / "ck" / "step-2"), checkpoint=str(tmp_path / "again-ck"),
                       save=str(tmp_path / "again"), **{**trainer, "lr_vq": BACKWARDS}))
    _refused_under_other_rates("policy", again, tmp_path)
    results = testing.ranks(_process("policy", again), 2)
    assert [code for code, _, _ in results] == [0, 0], results
    _went_on_as_the_whole_run(student_dir, tmp_path / "whole", tmp_path / "again", tmp_path / "ck" / "step-2")


def test_a_student_kept_in_bf16_is_refused_under_an_fp32_compute_before_the_run_claims_its_folder(files, kept_bf16, tmp_path):
    """--compute defaults to fp32, where a bf16 weight meets fp32 activations and the first forward fails: with
    --rollouts that was the writer's, after the trainer had claimed the folder and begun to wait for it. Both stages
    refuse at load and name the option. A student in masters runs under either compute (the tests above)."""
    teacher_dir, student_dir, _ = kept_bf16
    chat, folder = _chat_rows(tmp_path, teacher_dir), tmp_path / "steps"
    shared = dict(student=str(student_dir), rollouts=str(folder), refresh=1, writer=0, writers=1, wait_minutes=0.01, lag=0,
                  prune=False, recompute=0)
    with pytest.raises(ValueError, match="kept in bfloat16.*--compute bf16"):
        policy.train(_args(files, tmp_path / "opd.jsonl", "opd", teacher=None, **shared))
    assert not folder.exists()
    with pytest.raises(ValueError, match="kept in bfloat16.*--compute bf16"):
        sft.train(argparse.Namespace(**_sft_args(tmp_path / "sft.jsonl", student=str(student_dir), **{**chat, "compute": "fp32"})))
    assert distill.run_precision("bf16", "fp32") == "fp32" and distill.run_precision("bf16", "bf16", torch.bfloat16) == "bf16"


def test_the_offsets_probe_reads_a_two_bit_student_whose_base_is_kept_in_bf16(files, tmp_path, capsys):
    """`w2_pilot probe-offsets` loads its student as saved: a two-bit student in masters, everything else outside the
    fp32 islands kept in bf16, is measured under its own contract. Before, the default load refused it."""
    from kilearn.cli import w2_pilot

    rows = torch.randint(0, 255, (32, 17), generator=torch.Generator().manual_seed(7))
    save_file({"input_ids": rows.int()}, str(tmp_path / "rows"))
    distill.take_targets(files["teacher"], tmp_path / "rows", tmp_path / "targets", k=8)
    two_bit_start(files["teacher"], tmp_path / "start", tables=True, offset_bits=4, offset_start="fit")
    model, manifest = ck.load(tmp_path / "start")
    islands = kp._island_parameters(model, "bf16")
    masters = {*w2.latent_names(model), *(n for n, _ in model.named_parameters() if ".w2_" in n)}
    for name, p in model.named_parameters():
        if name not in masters and id(p) not in islands:
            p.data = p.data.to(torch.bfloat16)
    model.requires_grad_(False)
    kp.hold_base(model, torch.bfloat16)
    ck.save(model, tmp_path / "student", precision="w2m4-h32-v4-bf16", parent=manifest["lineage"]["parent"])
    with pytest.raises(km.StrictLoadError):
        ck.load(tmp_path / "student")
    w2_pilot.main(["probe-offsets", "--student", str(tmp_path / "student"), "--teacher", str(files["teacher"]),
                   "--rows", str(tmp_path / "rows"), "--targets", str(tmp_path / "targets"), "--k", "2", "--batch-rows", "4"])
    assert json.loads(capsys.readouterr().out)["by_kind"]["down_proj"]["groups"] > 0
