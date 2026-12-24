"""Routing replay (kilearn.routing) on the tiny Qwen 4: transformers' qwen4_exp, the release's configuration shrunk to 4
layers of 8 experts, 2 chosen a position. Replaying the model's own routing changes nothing, bit for bit; replaying
other experts is the forward with those experts, the router still trained; unrecorded positions keep the model's
choice; a recording the model or the batch cannot take is refused before any forward pass; a step reports what it
replayed."""

import pytest
import torch
from torch.nn import functional as F

from kilearn import loop, onboard
from kilearn import model as km
from kilearn import params as kp
from kilearn import routing as kr
from kilearn import signals as ks
from kilearn.cli import onboard as script
from kilearn.testing import finish_shared

pytestmark = pytest.mark.t0

QWEN4 = "Qwen4ExpForCausalLM"
RELEASE = "qwen4-35b-a3b"
LAYERS, EXPERTS, K = 4, 8, 2


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    return script.write_shrunk(RELEASE, tmp_path_factory.mktemp("release"))


@pytest.fixture
def model(checkpoint):
    """The shrunk release's text model, loaded by kilearn's strict load (as tests/test_qwen4.py loads it)."""
    _, _, config, _, _ = onboard.resolve(checkpoint)
    built = km.build(config)
    tensors, _ = onboard.transform(onboard.read_hf(checkpoint), onboard.DECLARATIONS[QWEN4], config.model_type)
    state = km.stored_state(built)
    km.load_state_strict(built, {n: t.to(state[n].dtype) for n, t in tensors.items()})
    return built


def _ids(rows=2, positions=6, seed=3):
    return torch.randint(0, 256, (rows, positions), generator=torch.Generator().manual_seed(seed))


def _own(model, ids):
    calls = []
    with torch.no_grad(), kr.capture(model, calls, rows=ids.shape[0]):
        model(input_ids=ids)
    return calls[0]


def _shifted(routed):
    """Every recorded position on other experts: each id moved by 3 (mod 8) keeps a position's two ids distinct."""
    return torch.where(routed >= 0, (routed + 3) % EXPERTS, routed)


def _logits(model, ids, routed=None, report=None):
    with kr.replay(model, routed, report):
        return model(input_ids=ids).logits


def _differ(model, ids, routed):
    """The share of positions and layers where the model's own choice, watched by a hook that runs before the
    replay's, is another set of experts than the recording's."""
    own = []
    watch = [r.register_forward_hook(lambda m, args, out: own.append(out[2].detach().clone()))
             for r in kr.routers(model)]
    try:
        with torch.no_grad():
            _logits(model, ids, routed)
    finally:
        for w in watch:
            w.remove()
    recorded = [routed[:, :, layer, :].reshape(-1, K) for layer in range(LAYERS)]
    differ = sum(int((o.sort(-1).values != r.sort(-1).values).any(-1).sum()) for o, r in zip(own, recorded))
    return differ / (routed.shape[0] * routed.shape[1] * LAYERS)


def _grads(model, ids, routed=None, report=None):
    model.zero_grad(set_to_none=True)
    with kr.replay(model, routed, report):
        model(input_ids=ids).logits.float().pow(2).mean().backward()
    return {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


def _batch(ids, routed=None):
    fields = {} if routed is None else {kr.ROUTED: routed}
    return ks.Batch(input_ids=ids[:, :-1], labels=ids[:, 1:], loss_mask=torch.ones_like(ids[:, 1:], dtype=torch.bool),
                    fields=fields)


def test_the_tiny_model_has_one_router_a_layer_and_a_recording_of_its_own_routing(model):
    found = kr.routers(model)
    assert [type(r).__name__ for r in found] == ["Qwen4ExpTextTopKRouter"] * LAYERS
    routed = _own(model, _ids())
    assert routed.shape == (2, 6, LAYERS, K) and routed.dtype == torch.long
    assert bool((routed >= 0).all()) and bool((routed < EXPERTS).all())


def test_replaying_the_models_own_routing_changes_nothing_bit_for_bit(model):
    ids = _ids()
    own = _own(model, ids)
    with torch.no_grad():
        assert torch.equal(_logits(model, ids, own), _logits(model, ids))
    plain, replayed = _grads(model, ids), _grads(model, ids, own)
    assert plain.keys() == replayed.keys() and all(torch.equal(plain[n], replayed[n]) for n in plain)


def test_replaying_other_experts_runs_exactly_those_and_is_the_forward_that_chooses_them(model):
    """The experts' modules receive the recorded ids, and the logits are those of the router written out by hand: a
    softmax over the 8 experts in fp32, taken at the recorded two and divided by their sum."""
    ids = _ids()
    other = _shifted(_own(model, ids))
    ran = []
    experts = [m for m in model.modules() if type(m).__name__ == "Qwen4ExpTextExperts"]
    seen = [e.register_forward_hook(lambda m, args, out: ran.append(args[1].detach().clone())) for e in experts]

    def by_hand(layer):
        def hook(module, args, out):
            logits = F.linear(args[0].reshape(-1, module.hidden_dim), module.weight)
            chosen = other[:, :, layer, :].reshape(-1, K)
            weights = F.softmax(logits.float(), dim=-1).gather(-1, chosen)
            return logits, (weights / weights.sum(-1, keepdim=True)).to(logits.dtype), chosen
        return hook

    with torch.no_grad():
        got = _logits(model, ids, other)
        for e in seen:
            e.remove()
        hand = [r.register_forward_hook(by_hand(i)) for i, r in enumerate(kr.routers(model))]
        want = model(input_ids=ids).logits
        for h in hand:
            h.remove()
        plain = _logits(model, ids)
    assert [r.tolist() for r in ran] == [other[:, :, layer, :].reshape(-1, K).tolist() for layer in range(LAYERS)]
    assert torch.equal(got, want) and not torch.equal(got, plain)


def test_the_router_keeps_its_gradient_under_replay(model):
    ids = _ids()
    grads = _grads(model, ids, _shifted(_own(model, ids)))
    for i in range(LAYERS):
        name = f"model.layers.{i}.mlp.gate.weight"
        assert name in grads and bool(grads[name].abs().sum() > 0), name


def test_an_unrecorded_position_keeps_the_models_choice(model):
    """-1 everywhere is no replay at all. Recorded from position 3 on, positions 0-2 keep their logits and the later
    ones move. (Kept up to rounding, not bit for bit: an expert runs over the tokens that chose it, so a later token
    on another expert changes the size of the product an earlier one shares: 4e-8 here, against 6e-3 moved.)"""
    ids = _ids()
    other = _shifted(_own(model, ids))
    with torch.no_grad():
        plain = _logits(model, ids)
        assert torch.equal(_logits(model, ids, torch.full_like(other, -1)), plain)
    report = {}
    _logits(model, ids, torch.full_like(other, -1), report)
    assert kr.summary(report) == {"positions": 0, "differ": None}
    with torch.no_grad():
        late = other.clone()
        late[:, :3] = -1
        got = _logits(model, ids, late)
    assert (got[:, :3] - plain[:, :3]).abs().max() < 1e-6 and (got[:, 3:] - plain[:, 3:]).abs().max() > 1e-3


def test_the_report_counts_recorded_positions_and_where_the_model_would_have_chosen_otherwise(model):
    """Layer 0 sees only the tokens, so a shifted recording differs there everywhere; deeper layers see replayed
    states and may choose the shifted experts themselves. Row 1 recorded as the model chose differs nowhere (rows do
    not see each other)."""
    ids = _ids()
    own = _own(model, ids)
    half = _shifted(own)
    half[1] = own[1]
    late = _shifted(own)
    late[:, :2] = -1
    reports = []
    for routed in (own, _shifted(own), half, late):
        report = {}
        _logits(model, ids, routed, report)  # with gradient: the policy's forward
        reports.append(kr.summary(report))
    assert reports[0] == {"positions": 48, "differ": 0.0}
    moved = _differ(model, ids, _shifted(own))
    assert reports[1] == {"positions": 48, "differ": moved} and 0.25 <= moved <= 1.0
    assert reports[2] == {"positions": 48, "differ": _differ(model, ids, half)}
    assert reports[2]["differ"] <= 0.5
    # only the 4 recorded positions of each row count, at every layer
    assert reports[3]["positions"] == 2 * 4 * LAYERS


def test_the_replay_holds_through_a_recomputed_backward(model):
    """A checkpointed layer runs its forward again in the backward pass: the replay is still in force there, so the
    gradients are those of the replayed forward."""
    ids = _ids()
    other = _shifted(_own(model, ids))
    plain = _grads(model, ids, other)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    report = {}
    try:
        again = _grads(model, ids, other, report)
    finally:
        model.gradient_checkpointing_disable()
    assert kr.summary(report)["positions"] == 2 * 6 * LAYERS  # the second run in the backward pass is not counted
    unscored = {}
    with torch.no_grad():
        _logits(model, ids, other, unscored)
    assert kr.summary(unscored)["positions"] == 0  # a forward without gradient (a reference's) is not counted
    assert plain.keys() == again.keys()
    assert all(torch.allclose(plain[n], again[n], rtol=1e-5, atol=1e-7) for n in plain)


def test_the_hooks_are_gone_after_the_replay_even_when_its_forward_fails(model):
    ids = _ids()
    other = _shifted(_own(model, ids))
    with pytest.raises(ValueError, match="ran over 6 positions"), torch.no_grad():
        _logits(model, ids[:1], other)  # one row where the recording has two
    with torch.no_grad():
        assert torch.equal(_logits(model, ids), model(input_ids=ids).logits)
    assert all(not r._forward_hooks for r in kr.routers(model))


@pytest.mark.parametrize("edit, match", [
    (lambda r: r.float(), "integer tensor"),
    (lambda r: r[..., 0], "integer tensor"),
    (lambda r: r[:1], "must match input_ids"),
    (lambda r: r[:, :, :3], "3 layers; this model has 4 routers"),
    (lambda r: r[..., :1], "1 experts a position"),
    (lambda r: torch.where(r == r.max(), -2, r), "below -1"),
    (lambda r: r.index_put((torch.tensor([0]), torch.tensor([0]), torch.tensor([0]), torch.tensor([0])),
                           torch.tensor(-1)), "some of its k experts recorded"),
    (lambda r: r.index_put((torch.tensor([0]), torch.tensor([0]), torch.tensor([2]), torch.tensor([1])),
                           torch.tensor(EXPERTS)), "layer 2 names an expert >= its 8"),
    (lambda r: r.index_put((torch.tensor([1]), torch.tensor([4]), torch.tensor([3]), torch.tensor([1])),
                           r[1, 4, 3, 0]), "an expert twice"),
])
def test_a_recording_the_model_or_batch_cannot_take_is_refused(model, edit, match):
    ids = _ids(positions=7)
    routed = edit(_own(model, ids[:, :-1]))
    with pytest.raises(ValueError, match=match):
        kr.check(model, _batch(ids, routed))


def test_a_model_without_a_replayable_router_refuses_a_recording(model):
    ids = _ids(positions=7)
    batch = _batch(ids, _own(model, ids[:, :-1]))
    with pytest.raises(ValueError, match="no router kilearn can replay"):
        kr.check(torch.nn.Linear(2, 2), batch)
    kr.check(torch.nn.Linear(2, 2), _batch(ids))  # nothing recorded: nothing to refuse


def test_a_step_replays_its_batch_routing_and_reports_it(model):
    ids = _ids(positions=7)
    own = _own(model, ids[:, :-1])
    signals = [ks.CrossEntropy()]
    plain = loop.step_loss(model, [_batch(ids)], signals)
    plain_grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    same = loop.step_loss(model, [_batch(ids, own)], signals)
    same_grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    moved = loop.step_loss(model, [_batch(ids, _shifted(own))], signals)
    assert "routing" not in plain  # a step without a recording returns what it always did
    assert same["loss"] == plain["loss"] and all(torch.equal(plain_grads[n], same_grads[n]) for n in plain_grads)
    assert same["routing"] == {"positions": 2 * 6 * LAYERS, "differ": 0.0}
    # The routing moved the loss by more than rounding alone could: by about 2e-5 of it, where 1e-6 is a dozen float32
    # steps, so no CPU's order of summing decides it.
    assert moved["loss"] != pytest.approx(plain["loss"], rel=1e-6)
    assert moved["routing"] == {"positions": 2 * 6 * LAYERS, "differ": _differ(model, ids[:, :-1], _shifted(own))}


def test_a_step_with_a_recording_it_cannot_replay_is_refused_before_any_forward_pass(model):
    ids = _ids(positions=7)
    model.zero_grad(set_to_none=True)
    with pytest.raises(ValueError, match="an expert twice"):
        bad = _own(model, ids[:, :-1])
        bad[0, 0, 0, 1] = bad[0, 0, 0, 0]
        loop.step_loss(model, [_batch(ids), _batch(ids, bad)], [ks.CrossEntropy()])
    assert all(p.grad is None for p in model.parameters())  # not even the first micro-batch ran


def test_a_trained_step_reports_its_routing_in_its_metrics(model):
    ids = _ids(positions=7)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    run = loop.start(model, kp.Full(), "fp32", opt)
    moved = _shifted(_own(model, ids[:, :-1]))
    differ = _differ(model, ids[:, :-1], moved)
    metrics = loop.step(model, run, [_batch(ids, moved)], [ks.CrossEntropy()], opt)
    assert metrics.routing == {"positions": 2 * 6 * LAYERS, "differ": differ} and differ >= 0.25
    assert loop.step(model, run, [_batch(ids)], [ks.CrossEntropy()], opt).routing == {}


def test_processes_sharing_a_step_report_the_routing_they_replayed_together(model):
    """Two processes, a micro-batch each, each replaying other experts than the model's own: the shared step's
    routing report sums theirs, as one process stepping on both micro-batches reports it, and both processes make
    the same update (`loop.finish(reduce=)`)."""
    import copy

    signals = [ks.CrossEntropy()]
    batches = []
    for seed in (3, 4):
        ids = _ids(positions=7, seed=seed)
        batches.append(_batch(ids, _shifted(_own(model, ids[:, :-1]))))

    def started():
        copied = copy.deepcopy(model)
        opt = torch.optim.SGD(copied.parameters(), lr=0.01)
        return copied, loop.start(copied, kp.Full(), "fp32", opt), opt

    one, run, opt = started()
    want = loop.step(one, run, batches, signals, opt)
    steps = []
    for b in batches:
        copied, run, opt = started()
        partial = loop.begin(opt, signals)
        loop.accumulate(copied, run, partial, [b])
        steps.append((copied, run, partial, opt))
    got = finish_shared(steps)
    assert all(isinstance(m, loop.StepMetrics) for m in got), got
    assert got[0] == got[1]
    assert want.routing["positions"] == 2 * 2 * 6 * LAYERS and want.routing["differ"] > 0
    assert got[0].routing == want.routing
    assert got[0].weight == want.weight and got[0].loss == pytest.approx(want.loss, rel=1e-5)
