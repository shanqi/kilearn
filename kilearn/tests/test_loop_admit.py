"""Starting a run under the caller's admission policy, and the halves of a step a caller drives itself
(spec F3, "Starting a run, and driving a step in halves").

A caller with its own admission policy (its own records directory, a refusal recorded instead of raised) had no public
way to start a run under that policy or to turn packing off; a step implementation of its own, which sums gradients
across processes, needed the private `_clip_and_quarantine`; and reading a saved adapter's tensors needed the private
`adapters._verified`. These tests hold the public replacements to the rules of the code they replace: the policy
decides and its answer is kept, packing can be narrowed and never widened, the gradient half of a step is the step's
own, and a saved adapter is verified before its tensors are returned."""

from __future__ import annotations

import math
import shutil
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from kilearn import adapters as ka
from kilearn import checkpoint as ck
from kilearn import data as kd
from kilearn import loop
from kilearn import model as km
from kilearn import onboard
from kilearn import params as kp
from kilearn import signals as ks
from kilearn.testing import sequences

pytestmark = pytest.mark.t0

REFUSED = "refused by the example policy"
TARGETS = ("q_proj", "v_proj", "down_proj")
SLOTS = (ka.Slot(rank=4, alpha=8.0, seed=1), ka.Slot(rank=2, alpha=4.0, seed=2))


def _sgd(model):
    return torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.1)


def _started(model, params, **options):
    params.apply(model)
    return loop.start(model, params, "fp32", _sgd(model), **options)


def _gemma():
    """An architecture whose support record certifies segment isolation (G7), so its rows may be packed."""
    import tempfile

    from kilearn.cli import onboard as script

    with tempfile.TemporaryDirectory() as d:
        script.write_shrunk("gemma-4-12b", Path(d))
        _, _, config, _, _ = onboard.resolve(Path(d))
    return km.build(config, seed=0)


def _packed(seed: int) -> ks.Batch:
    """Two people in one row, each on their own slot; the loss never crosses the boundary."""
    first, second = (torch.randint(0, 256, (8,), generator=torch.Generator().manual_seed(seed + i)) for i in (0, 50))
    ids = torch.cat([first, second])[None]
    labels = torch.cat([first[1:], first[-1:], second[1:], second[-1:]])[None]
    mask = torch.ones_like(ids, dtype=torch.bool)
    mask[0, len(first) - 1] = mask[0, -1] = False
    segments = torch.cat([torch.zeros(8, dtype=torch.long), torch.ones(8, dtype=torch.long)])[None]
    adapter = torch.cat([torch.full((8,), 1), torch.full((8,), 2)])[None]
    return ks.Batch(ids, labels, mask, {"segment_ids": segments, "adapter_id": adapter})


# --- admission ------------------------------------------------------------------------------------------------------


def test_an_injected_policy_decides_alone_and_its_answer_is_kept(model, monkeypatch):
    calls = []

    def policy(m, precision):
        calls.append((m, precision))
        return {"policy": "example", "admitted": True}

    def kilearns(*args, **kwargs):
        raise onboard.NotOnboarded("kilearn's own records were consulted")

    monkeypatch.setattr(onboard, "require", kilearns)
    with pytest.raises(onboard.NotOnboarded, match="consulted"):  # negative control: the default is kilearn's record
        _started(model, kp.Full())
    run = _started(model, kp.Full(), admit=policy)
    assert calls == [(model, "fp32")]
    assert run.admission == {"policy": "example", "admitted": True}
    assert run.packing is False  # what it returned is not a support record, so it certifies no packing


def test_a_policy_that_refuses_stops_the_run_before_any_parameter_changes(model):
    def policy(m, precision):
        raise onboard.NotOnboarded(REFUSED)

    params = ka.LoRA(("q_proj",), rank=2, alpha=4.0)
    with pytest.raises(onboard.NotOnboarded, match=REFUSED):
        loop.start(model, params, "fp32", _sgd(model), admit=policy)
    assert not ka.adapted_modules(model) and all(p.requires_grad for p in model.parameters())
    run = _started(model, params)  # negative control: kilearn's own record admits this model
    assert ka.adapted_modules(model) and run.admission["architecture"] == type(model).__name__


def test_by_default_the_support_record_admits_the_run_and_is_kept(model):
    run = _started(model, kp.Full())
    assert run.admission == onboard.require(model, "fp32")
    assert run.packing is onboard.certifies_packing(run.admission) is False  # this architecture's segments leak


# --- packing --------------------------------------------------------------------------------------------------------


def test_packing_false_refuses_packed_rows_where_the_record_certifies_them():
    model = _gemma()
    params = ka.Bank(TARGETS, SLOTS)
    certified = _started(model, params)
    assert certified.packing is True  # negative control: by default this architecture's rows are packed
    loop.step(model, certified, [_packed(1)], [ks.CrossEntropy()], _sgd(model))
    run = _started(model, params, packing=False)
    assert run.packing is False
    with pytest.raises(ValueError, match="packing=False"):
        loop.step(model, run, [_packed(2)], [ks.CrossEntropy()], _sgd(model))
    assert _started(model, params, packing=True).packing is True  # asked for, and certified


def test_packing_true_without_the_certification_refuses_to_start_before_any_parameter_changes(model):
    params = ka.LoRA(("q_proj",), rank=2, alpha=4.0)
    with pytest.raises(ValueError, match="does not certify segment isolation"):
        loop.start(model, params, "fp32", _sgd(model), packing=True)  # this architecture's segments leak
    assert not ka.adapted_modules(model)
    assert _started(model, params).packing is False  # negative control: the same run starts unpacked


def test_an_injected_policy_cannot_widen_packing_without_a_certifying_record():
    model = _gemma()
    params = ka.Bank(TARGETS, SLOTS)

    def policy(m, precision):
        return {"policy": "example", "admitted": True}

    assert _started(model, params, admit=policy).packing is False
    with pytest.raises(ValueError, match="does not certify segment isolation"):
        _started(model, params, admit=policy, packing=True)
    record = onboard.require(model, "fp32")  # negative control: a policy that returns kilearn's record packs
    assert _started(model, params, admit=lambda m, p: record, packing=True).packing is True


@pytest.mark.parametrize("head_chunk", [None, 4])
@pytest.mark.parametrize("reference", [False, True])
def test_a_run_admitted_from_another_records_directory_packs_by_its_admission_alone(tmp_path, monkeypatch, head_chunk,
                                                                                     reference):
    """A caller's own records directory admits the run and certifies its packing; kilearn's own directory has no
    record for the architecture. Every step's scorer (plain, with a reference, chunked) takes the run's admission;
    a public scorer called outside the run still asks kilearn's own records."""
    model = _gemma()
    own = onboard.record_path(km.architecture(model), "fp32")
    mine, empty = tmp_path / "records", tmp_path / "kilearn-records"
    mine.mkdir()
    empty.mkdir()
    shutil.copy(own, mine / own.name)
    monkeypatch.setattr(onboard, "RECORDS", empty)
    params = ka.Bank(TARGETS, SLOTS)
    run = _started(model, params, packing=True, head_chunk=head_chunk,
                   admit=lambda m, p: onboard.require(m, p, records=mine))
    assert run.packing is True
    signals = [ks.CrossEntropy()] + ([ks.ReferenceKL("k3")] if reference else [])
    metrics = loop.step(model, run, [_packed(1)], signals, _sgd(model))
    assert metrics.weight["ce"] > 0 and math.isfinite(metrics.loss["ce"])
    with pytest.raises(onboard.NotOnboarded, match="no support record"):  # negative control: outside the run
        loop.token_logprobs(model, _packed(2), params=params)


@pytest.mark.parametrize("packing", ["yes", 1, 0])
def test_packing_that_is_not_none_true_or_false_is_refused(model, packing):
    with pytest.raises(ValueError, match="None, True or False"):
        _started(model, kp.Full(), packing=packing)


# --- the gradient half of a step --------------------------------------------------------------------------------------


def _batch():
    return next(kd.TokenStream(sequences(8), seq_len=16, batch_size=2, seed=0))


def _weights(model):
    return {n: p.detach().clone() for n, p in model.named_parameters()}


def _in_halves(config, max_grad_norm, *, clip=True):
    """A step driven as a caller that makes its own gradients does: the loss, then clip_and_quarantine, then the
    optimizer."""
    model = km.build(config, seed=0)
    optimizer = _sgd(model)
    run = loop.start(model, kp.Full(), "fp32", optimizer)
    optimizer.zero_grad(set_to_none=True)
    loop.step_loss(model, [_batch()], [ks.CrossEntropy()], run.params, run.precision, run.packing)
    norm, new = loop.clip_and_quarantine(model, run, max_grad_norm=max_grad_norm) if clip else (None, ())
    optimizer.step()
    run.next_step += 1
    return norm, new, _weights(model)


def test_clip_and_quarantine_is_the_gradient_half_of_step(config):
    model = km.build(config, seed=0)
    optimizer = _sgd(model)
    run = loop.start(model, kp.Full(), "fp32", optimizer)
    metrics = loop.step(model, run, [_batch()], [ks.CrossEntropy()], optimizer, max_grad_norm=1e-2)
    norm, new, halves = _in_halves(config, 1e-2)
    assert norm == metrics.grad_norm and new == metrics.quarantined == ()
    assert all(torch.equal(halves[n], w) for n, w in _weights(model).items())
    _, _, unclipped = _in_halves(config, 1e-2, clip=False)  # negative control: the bound took part in the update
    assert not all(torch.equal(unclipped[n], w) for n, w in halves.items())


def _bank_run(config):
    model = km.build(config, seed=0)
    params = ka.Bank(("q_proj", "v_proj"), SLOTS)
    run = _started(model, params)
    partitions = params.partitions(model)
    for i, (name, ps) in enumerate(partitions.items()):
        for p in ps:
            p.grad = torch.full_like(p, float("nan") if i == 0 else 0.5)
    return model, run, partitions


def test_clip_and_quarantine_quarantines_into_the_run_as_the_step_does(config):
    model, run, partitions = _bank_run(config)
    diverged, kept = list(partitions)
    norm, new = loop.clip_and_quarantine(model, run, max_grad_norm=1.0)
    assert new == (diverged,) and run.quarantined == {diverged}
    assert all(p.grad is None and not p.requires_grad for p in partitions[diverged])
    assert all(p.requires_grad and p.grad is not None for p in partitions[kept]) and 0 < norm < float("inf")
    # the name a second step implementation called before this was public still does the same
    model, old, partitions = _bank_run(config)
    assert loop._clip_and_quarantine(old.params, model, 1.0, old.quarantined, old.next_step) == (norm, new)
    assert old.quarantined == {diverged}


def test_clip_and_quarantine_refuses_a_bound_that_is_not_a_finite_positive_number_before_touching_a_gradient(config):
    model, run, partitions = _bank_run(config)
    before = {n: [p.grad.clone() for p in ps] for n, ps in partitions.items()}
    with pytest.raises(ValueError, match="max_grad_norm"):
        loop.clip_and_quarantine(model, run, max_grad_norm=float("nan"))
    assert not run.quarantined
    assert all(p.requires_grad and torch.equal(g.nan_to_num(), p.grad.nan_to_num())
               for n, ps in partitions.items() for g, p in zip(before[n], ps))


# --- a saved adapter, verified without a model ------------------------------------------------------------------------


def test_verify_returns_a_saved_adapters_tensors_only_after_checking_them(config, tmp_path):
    ck.save(km.build(config, seed=0), tmp_path / "base", precision="fp32")
    model, base = ck.load(tmp_path / "base")
    ka.LoRA(("q_proj", "v_proj"), rank=2, alpha=4.0).apply(model)
    ka.save(model, tmp_path / "adapter", base_manifest=base, precision="fp32")
    manifest, tensors = ka.verify(str(tmp_path / "adapter"))  # a path as text too
    assert manifest["kind"] == "adapter" and manifest["adapter"]["base_compat_key"] == base["digest"]
    live = ka.adapter_state(model)
    assert {n.removeprefix(ka.PEFT_PREFIX): t for n, t in tensors.items()}.keys() == live.keys()
    assert all(torch.equal(t, live[n.removeprefix(ka.PEFT_PREFIX)]) for n, t in tensors.items())
    assert ka._verified is ka.verify  # the name used before verify() was public
    weights = tmp_path / "adapter" / ka.WEIGHTS_FILE
    stored = load_file(str(weights))
    name = sorted(stored)[0]
    stored[name] = stored[name] + 1
    save_file(stored, str(weights))
    with pytest.raises(km.StrictLoadError, match=f"content: {name}"):
        ka.verify(tmp_path / "adapter")
