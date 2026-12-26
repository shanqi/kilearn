"""The Qwen 4 family (transformers' qwen4_exp, Qwen/Qwen4-35B-A3B): its declaration against the release configuration,
the experts and n-gram table merged as transformers' loader merges them, the sparse-attention selector that receives
no gradient by design, packed rows refused until G7 passes, and LoRA on each group of its non-expert linears."""

import collections
import copy
import json
import sys

import pytest
import torch
from transformers import AutoModelForCausalLM

from kilearn import adapters as ka
from kilearn import data as kd
from kilearn import loop
from kilearn import model as km
from kilearn import onboard
from kilearn import scoring
from kilearn import signals as ks
from kilearn.cli import onboard as script
from kilearn.testing import sequences

pytestmark = pytest.mark.t0

QWEN4 = "Qwen4ExpForCausalLM"
RELEASE = "qwen4-35b-a3b"

# The groups a study compares, by the last part of a module's name (how adapter targets select).
GROUPS = {
    "attention": ("q_proj", "k_proj", "v_proj", "o_proj"),
    "deltanet": ("in_proj_qkv", "in_proj_z", "out_proj"),
    "shared": ("gate_proj", "up_proj", "down_proj", "shared_expert_gate"),
}
GROUPS["all-non-expert"] = tuple(t for targets in GROUPS.values() for t in targets)


def _release(tmp_path, edit=None):
    raw = json.loads((script.FIXTURES / RELEASE / "release_config.json").read_text(encoding="utf-8"))
    release = onboard.RELEASES[raw["architectures"][0]]
    raw[release.text_config] = script.SHRINK[RELEASE](raw[release.text_config])
    if edit:
        edit(raw)
    (tmp_path / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    return tmp_path


def _model(tmp_path):
    """The shrunk release's text model, written by HF and loaded by kilearn's strict load."""
    (tmp_path / "release").mkdir()
    checkpoint = script.write_shrunk(RELEASE, tmp_path / "release")
    _, _, config, _, _ = onboard.resolve(checkpoint)
    model = km.build(config)
    tensors, _ = onboard.transform(onboard.read_hf(checkpoint), onboard.DECLARATIONS[QWEN4], config.model_type)
    state = km.stored_state(model)
    km.load_state_strict(model, {n: t.to(state[n].dtype) for n, t in tensors.items()})  # stored in bf16, as released
    return model, checkpoint


def test_g0_the_release_is_fully_accounted_for(tmp_path):
    result = onboard.g0(_release(tmp_path), onboard.DECLARATIONS[QWEN4])
    assert result["passed"], result


@pytest.mark.parametrize("key,value", [("mamba_ssm_dtype", "bfloat16"), ("full_attention_interval", 2)])
def test_g0_a_release_that_contradicts_a_hardcoded_value_fails(tmp_path, key, value):
    def edit(raw):
        raw["text_config"][key] = value

    assert not onboard.g0(_release(tmp_path, edit), onboard.DECLARATIONS[QWEN4])["passed"]


def test_g0_a_key_this_class_never_reads_fails(tmp_path):
    def edit(raw):
        raw["text_config"]["indexer_temperature"] = 0.5  # nothing in the class reads it

    result = onboard.g0(_release(tmp_path, edit), onboard.DECLARATIONS[QWEN4])
    assert not result["passed"] and "indexer_temperature" in result["undeclared"]


def test_the_experts_and_the_ngram_table_load_as_transformers_loads_them(tmp_path):
    """HF saves one tensor per expert; the class holds each layer's experts stacked. kilearn's strict load merges
    them by transformers' own rules: the same tensors, bit for bit, as transformers' from_pretrained gives."""
    ours, checkpoint = _model(tmp_path)
    saved = onboard.read_hf(checkpoint)
    assert any(".mlp.experts.0.gate_proj.weight" in n for n in saved)  # as saved: one tensor per expert
    assert any(".ngram_embedding.shard_1.weight" in n for n in saved)  # and the n-gram table in shards
    theirs = AutoModelForCausalLM.from_pretrained(checkpoint, dtype=torch.float32)
    a, b = km.stored_state(ours), km.stored_state(theirs)
    assert a.keys() == b.keys()
    assert all(torch.equal(a[n], b[n]) for n in a)
    assert a[next(n for n in a if n.endswith("mlp.experts.gate_up_proj"))].dim() == 3


def test_a_missing_expert_is_refused(tmp_path):
    checkpoint = script.write_shrunk(RELEASE, tmp_path)
    tensors = onboard.read_hf(checkpoint)
    del tensors[next(n for n in tensors if n.endswith("mlp.experts.1.down_proj.weight"))]
    with pytest.raises(ValueError, match="none missing"):
        onboard.transform(tensors, onboard.DECLARATIONS[QWEN4], "qwen4_exp_text")


def test_the_selector_is_declared_to_receive_no_gradient_and_g8_names_it_otherwise(tmp_path, monkeypatch):
    """G8 passes the model with its selector declared, and fails the same weights without the declaration, naming
    the selector's parameters. 30 steps are enough for this model's loss to halve, as G8 asks (5 are not, and G8
    would fail either way); G8 trains the model it is given, so the negative control starts from a copy."""
    model, _ = _model(tmp_path)
    declared = onboard.no_gradient(model)
    assert declared and all(".self_attn.indexer." in n for n in declared)
    untrained = copy.deepcopy(model)
    passed = onboard.g8(model, steps=30)
    assert passed["passed"], passed
    monkeypatch.delitem(onboard.NO_GRADIENT, QWEN4)  # negative control: without the declaration G8 fails on it
    result = onboard.g8(untrained, steps=30)
    assert not result["passed"] and result["no_gradient"] == sorted(declared)


def test_the_record_carries_the_selector_and_require_refuses_a_change(tmp_path, monkeypatch):
    model, _ = _model(tmp_path)
    record = onboard.require(model, "fp32")
    assert record["no_gradient"] == onboard.NO_GRADIENT[QWEN4]
    monkeypatch.setitem(onboard.NO_GRADIENT, QWEN4, {"self_attn.indexer": "reworded"})
    with pytest.raises(onboard.NotOnboarded, match="no gradient by design changed"):
        onboard.require(model, "fp32")


def test_packed_rows_are_refused_until_g7_passes(tmp_path):
    model, _ = _model(tmp_path)
    assert not onboard.certifies_packing(onboard.require(model, "fp32"))
    ids = torch.randint(0, model.config.vocab_size, (1, 12))
    batch = ks.Batch(ids, ids, torch.ones_like(ids, dtype=torch.bool), {"segment_ids": torch.tensor([[0] * 6 + [1] * 6])})
    with pytest.raises(ValueError, match=r"does not certify segment isolation \(G7\)"):
        loop.step_loss(model, [batch], [ks.CrossEntropy()], precision="fp32")


def test_the_deltanet_layers_run_as_fp32_islands(tmp_path):
    model, _ = _model(tmp_path)
    assert onboard.fp32_modules(model, "bf16") == ("Qwen4ExpTextGatedDeltaNet",)
    layers = [m for m in model.modules() if type(m).__name__ == "Qwen4ExpTextGatedDeltaNet"]
    assert len(layers) == sum(t == "linear_attention" for t in model.config.layer_types) > 0


@pytest.mark.parametrize("group", sorted(GROUPS))
def test_lora_on_a_group_adapts_exactly_its_linears(tmp_path, group):
    model, _ = _model(tmp_path)
    targets = GROUPS[group]
    expected = sorted(n for n, m in model.named_modules()
                      if isinstance(m, torch.nn.Linear) and n.rsplit(".", 1)[-1] in targets)
    assert all(".experts." not in n and ".indexer." not in n for n in expected)
    ka.LoRA(targets, rank=4, alpha=8.0).apply(model)
    assert sorted(ka.adapted_modules(model)) == expected
    if group == "attention":
        assert all(".self_attn." in n for n in expected)
    if group == "deltanet":
        assert all(".linear_attn." in n for n in expected)
    if group == "shared":
        assert all(".mlp.shared_expert" in n for n in expected)


def test_the_router_is_not_a_linear_and_naming_it_is_refused(tmp_path):
    model, _ = _model(tmp_path)
    assert type(model.model.layers[0].mlp.gate).__name__ == "Qwen4ExpTextTopKRouter"
    with pytest.raises(KeyError, match="match no nn.Linear"):
        ka.LoRA(("gate",), rank=4, alpha=8.0).apply(model)


def test_training_all_non_expert_moves_only_the_adapter(tmp_path):
    model, _ = _model(tmp_path)
    before = {n: t.clone() for n, t in km.stored_state(model).items()}
    params = ka.LoRA(GROUPS["all-non-expert"], rank=4, alpha=8.0)
    params.apply(model)  # the adapter weights exist before the optimizer is built
    data = kd.TokenStream(sequences(16), seq_len=16, batch_size=4, seed=0)
    history = loop.train(model, params, data, [ks.CrossEntropy()], "fp32",
                         optimizer=torch.optim.AdamW(model.parameters(), lr=1e-2), steps=5)
    assert history[-1].loss["ce"] < history[0].loss["ce"]
    after = km.stored_state(model)
    assert all(torch.equal(before[n], after[n]) for n in before)  # the base, experts and table untouched
    moved = [n for n, p in ka.adapter_state(model).items() if n.endswith("lora_B.weight") and torch.count_nonzero(p)]
    assert moved


# --- the n-gram table in host memory ------------------------------------------------------------------------------

TABLE = "ple.ple_embedding.ngram_embedding"


def _fresh(tmp_path, name):
    folder = tmp_path / name
    folder.mkdir()
    return _model(folder)[0]


def test_the_ngram_table_is_declared_to_stay_in_host_memory(tmp_path):
    model = _fresh(tmp_path, "m")
    held = onboard.host_resident(model)
    assert held and all(n.endswith("." + TABLE) for n in held)
    assert len(held) == len(model.config.ple_layer_ids)  # one table a per-layer-embedding layer


def test_placing_the_model_moves_everything_but_the_table(tmp_path):
    """`meta` stands in for an accelerator: every parameter and buffer moves there but the declared table's."""
    model = _fresh(tmp_path, "m")
    held = onboard.host_resident(model)
    km.place(model, "meta", host=held)
    on_host = {n for n, t in [*model.named_parameters(), *model.named_buffers()] if t.device.type == "cpu"}
    assert on_host == {f"{h}.weight" for h in held}
    negative = _fresh(tmp_path, "n")  # negative control: placed without the declaration, the table moves too
    km.place(negative, "meta")
    assert all(t.device.type == "meta" for t in (*negative.parameters(), *negative.buffers()))


def test_a_declared_table_that_is_not_a_lookup_is_refused(tmp_path, monkeypatch):
    model = _fresh(tmp_path, "m")
    monkeypatch.setitem(onboard.HOST_RESIDENT, QWEN4, {"ple.key_proj": "a linear, not a table"})
    with pytest.raises(onboard.NotOnboarded, match="not a lookup table"):
        onboard.host_resident(model)


@pytest.mark.parametrize("device", ["cuda", "mps"])
def test_a_load_onto_a_device_keeps_the_table_on_the_host(tmp_path, device):
    from kilearn import checkpoint as ck

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA hardware unavailable")
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS hardware unavailable")
    model = _fresh(tmp_path, "m")
    ck.save(model, tmp_path / "artifact", precision="fp32")
    loaded, _ = ck.load(tmp_path / "artifact", device=device)
    assert {t.device.type for t in loaded.parameters()} == {"cpu", device}
    on_host = {n for n, t in [*loaded.named_parameters(), *loaded.named_buffers()] if t.device.type == "cpu"}
    assert on_host == {f"{h}.weight" for h in onboard.host_resident(loaded)}
    table = next(n for n in on_host)
    assert torch.equal(dict(loaded.named_parameters())[table], dict(model.named_parameters())[table])


@pytest.mark.parametrize("device", ["cuda", "mps"])
def test_with_the_table_on_the_host_logits_and_gradients_are_those_on_one_device(tmp_path, monkeypatch, device):
    """The same checkpoint twice, every parameter trainable (the table's too): one on the CPU, one placed on the device
    with its table left on the host. Logits and every gradient agree, the table's gradient computed on the host; the
    baseline admits the placed model (onboard.require) and, without the declaration, refuses it."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA hardware unavailable")
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS hardware unavailable")
    one, split = _fresh(tmp_path, "one"), _fresh(tmp_path, "split")
    held = onboard.host_resident(split)
    km.place(split, device, host=held)
    ids = torch.randint(0, one.config.vocab_size, (2, 16), generator=torch.Generator().manual_seed(0))

    def run(model, ids):
        model.requires_grad_(True)
        model.zero_grad(set_to_none=True)
        logits = model(input_ids=ids).logits
        loss = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]).float(),
                                                 ids[:, 1:].reshape(-1))
        loss.backward()
        return logits.detach().cpu(), {n: p.grad.detach().cpu() for n, p in model.named_parameters()
                                       if p.grad is not None}

    logits_one, grads_one = run(one, ids)
    logits_split, grads_split = run(split, ids.to(device))
    assert torch.allclose(logits_split, logits_one, rtol=1e-4, atol=1e-5), float((logits_split - logits_one).abs().max())
    assert grads_split.keys() == grads_one.keys() and {f"{h}.weight" for h in held} <= grads_split.keys()
    assert all(dict(split.named_parameters())[f"{h}.weight"].grad.device.type == "cpu" for h in held)
    far = {n: float((grads_split[n] - grads_one[n]).abs().max()) for n in grads_one
           if not torch.allclose(grads_split[n], grads_one[n], rtol=1e-3, atol=1e-6)}
    assert not far, far
    split.requires_grad_(False)
    assert onboard.require(split, "fp32")["architecture"] == QWEN4
    monkeypatch.setitem(onboard.HOST_RESIDENT, QWEN4, {})  # negative control: undeclared, two devices are refused
    with pytest.raises(onboard.NotOnboarded, match="single device"):
        onboard.require(split, "fp32")


def test_the_record_carries_the_host_table_and_require_refuses_a_change(tmp_path, monkeypatch):
    model = _fresh(tmp_path, "m")
    record = onboard.require(model, "fp32")
    assert record["host_resident"] == onboard.HOST_RESIDENT[QWEN4]
    monkeypatch.setitem(onboard.HOST_RESIDENT, QWEN4, {TABLE: "reworded"})
    with pytest.raises(onboard.NotOnboarded, match="kept in host memory changed"):
        onboard.require(model, "fp32")


# --- the selector's shortcut (model.SHORTCUTS) ------------------------------------------------------------------------

SELECTOR = "Qwen4ExpTextQSAIndexer"


def _loop_only(model):
    """The same model with each selector back on transformers' own class: its per-query loop."""
    for module in model.modules():
        if getattr(type(module), "_kilearn_shortcut", False):
            module.__class__ = type(module).__mro__[1]
    return model


def _projections_run(model) -> list[int]:
    """A counter of the selectors' projection calls: the loop computes it, the shortcut only to fill a cache."""
    calls = [0]
    for module in model.modules():
        if type(module).__name__ == SELECTOR:
            module.index_qk_proj.register_forward_hook(lambda *_: calls.__setitem__(0, calls[0] + 1))
    return calls


def _logits_and_gradients(model, ids, **kwargs):
    model.requires_grad_(True)
    model.zero_grad(set_to_none=True)
    logits = model(input_ids=ids, **kwargs).logits
    torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1)).backward()
    return logits.detach(), {n: p.grad.detach() for n, p in model.named_parameters() if p.grad is not None}


def test_each_selector_carries_its_shortcut_under_its_own_name(tmp_path):
    model = _fresh(tmp_path, "m")
    selectors = [m for m in model.modules() if type(m).__name__ == SELECTOR]
    assert selectors and all(getattr(type(m), "_kilearn_shortcut", False) for m in selectors)
    assert all(type(m).__mro__[1].__name__ == SELECTOR and type(m).__module__ == type(m).__mro__[1].__module__
               for m in selectors)


@pytest.mark.parametrize("cache", [False, True])
@pytest.mark.parametrize("length,shortcut", [(8, True), (24, False)])  # the shrunk selector's budget is 8 tokens
def test_the_selector_shortcut_gives_the_loops_logits_and_gradients(tmp_path, length, shortcut, cache):
    """Within the budget the visible mask is the selector's (without a cache its projection never runs); past it
    every query is chosen at once (the projection runs). Either way logits and every gradient are the loop's to the
    bit. With the cache transformers makes by default, both fill it as the loop does."""
    fast, loop_ = _fresh(tmp_path, "fast"), _loop_only(_fresh(tmp_path, "loop"))
    assert fast.config.indexer_budget == 8
    calls = _projections_run(fast)
    ids = torch.randint(0, fast.config.vocab_size, (2, length), generator=torch.Generator().manual_seed(0))
    logits_fast, grads_fast = _logits_and_gradients(fast, ids, use_cache=cache)
    logits_loop, grads_loop = _logits_and_gradients(loop_, ids, use_cache=cache)
    if not cache:
        assert (calls[0] == 0) == shortcut
    assert torch.equal(logits_fast, logits_loop)
    assert grads_fast.keys() == grads_loop.keys() and all(torch.equal(grads_fast[n], grads_loop[n]) for n in grads_fast)


def test_generating_across_the_budget_reads_the_keys_the_shortcut_cached(tmp_path):
    """A 6-token prompt and 6 new tokens: the first steps are within the shrunk budget of 8 (the shortcut, filling
    the selector's key cache), the last ones past it (chosen at once, reading those keys). The same tokens and the same
    cached keys as the loop throughout."""
    from transformers import DynamicCache

    fast, loop_ = _fresh(tmp_path, "fast"), _loop_only(_fresh(tmp_path, "loop"))
    ids = torch.randint(0, fast.config.vocab_size, (1, 6), generator=torch.Generator().manual_seed(0))
    caches = [DynamicCache(config=fast.config), DynamicCache(config=loop_.config)]
    with torch.no_grad():
        a = fast.generate(ids, max_new_tokens=6, do_sample=False, past_key_values=caches[0])
        b = loop_.generate(ids, max_new_tokens=6, do_sample=False, past_key_values=caches[1])
    assert torch.equal(a, b) and a.shape[1] == 12
    keys = [[layer.indexer_keys for layer in c.layers if getattr(layer, "is_indexer_initialized", False)] for c in caches]
    assert keys[0] and len(keys[0]) == len(keys[1]) and all(torch.equal(x, y) for x, y in zip(*keys))


def _collated(lengths, vocab, seed=0):
    """Rows of these lengths as kilearn-run's training collate builds a batch (kilearn_run.data.stream.collate): padded
    on the right with 0 to the longest, targets shifted one on, padding out of the loss, and no attention mask."""
    g = torch.Generator().manual_seed(seed)
    ids = torch.zeros(len(lengths), max(lengths), dtype=torch.long)
    target = torch.zeros(len(lengths), max(lengths), dtype=torch.bool)
    for i, n in enumerate(lengths):
        ids[i, :n] = torch.randint(1, vocab, (n,), generator=g)
        target[i, :n] = True
    return ks.Batch(ids[:, :-1], ids[:, 1:], target[:, 1:], {})


def _loop_calls(monkeypatch) -> list[int]:
    """A counter of the selector's loop iterations: transformers' loop calls torch.nonzero once a query."""
    calls, nonzero = [0], torch.nonzero

    def counted(*args, **kwargs):
        if sys._getframe(1).f_code.co_qualname == f"{SELECTOR}.forward":
            calls[0] += 1
        return nonzero(*args, **kwargs)

    monkeypatch.setattr(torch, "nonzero", counted)
    return calls


# The shrunk selector's budget is 8 tokens; a row of n tokens is an input of n - 1 positions.
@pytest.mark.parametrize("lengths,past", [((6, 9), False), ((9, 4, 7), False), ((6, 25), True), ((40, 25, 6), True)])
def test_a_padded_training_batch_through_kilearns_loop_is_the_selector_loops(tmp_path, monkeypatch, lengths, past):
    """kilearn's own training path (scoring._logits, loop.step_loss) on rows of different lengths padded as training pads
    them: the selector sees the model's causal mask (the right padding comes after every real token), returns it while
    the batch fits its budget and chooses for every query at once past it, never running transformers' loop, and the
    logits at every real position and every gradient are the loop's to the bit."""
    fast, loop_ = _fresh(tmp_path, "fast"), _loop_only(_fresh(tmp_path, "loop"))
    batch = _collated(lengths, fast.config.vocab_size)
    real = batch.loss_mask
    calls = _loop_calls(monkeypatch)
    out, chosen = {}, km._SELECTOR_COUNTS["chosen"]
    for name, model in (("fast", fast), ("loop", loop_)):
        before = calls[0]
        with torch.no_grad():
            logits = scoring._logits(model, batch)
        model.requires_grad_(True)
        model.zero_grad(set_to_none=True)
        loop.step_loss(model, [batch], [ks.CrossEntropy()], precision="fp32")
        out[name] = (logits[real], {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None},
                     calls[0] - before)
    assert out["fast"][2] == 0 and out["loop"][2] > 0 and (km._SELECTOR_COUNTS["chosen"] > chosen) == past
    assert torch.equal(out["fast"][0], out["loop"][0])
    grads_fast, grads_loop = out["fast"][1], out["loop"][1]
    assert grads_fast.keys() == grads_loop.keys() and all(torch.equal(grads_fast[n], grads_loop[n]) for n in grads_fast)


@pytest.mark.parametrize("lengths,width", [((8, 6, 3), 8), ((30, 21, 9), 30)])  # within the budget of 8, past it
def test_a_left_padded_batch_with_its_attention_mask_is_the_selector_loops(tmp_path, monkeypatch, lengths, width):
    """Scoring and generating pad on the left and pass the padding mask: rows then see different keys, and the
    selector keeps each row's own, as the loop keeps them: within the budget its visible keys, past it blocks pooled
    from its own first real token. The last row is the most padded, so a selector that gave every row one row's mask,
    or pooled every row's blocks from key 0, would show other keys than the loop."""
    fast, loop_ = _fresh(tmp_path, "fast"), _loop_only(_fresh(tmp_path, "loop"))
    g = torch.Generator().manual_seed(0)
    ids = torch.zeros(len(lengths), width, dtype=torch.long)
    mask = torch.zeros(len(lengths), width, dtype=torch.long)
    for i, n in enumerate(lengths):
        ids[i, width - n:] = torch.randint(1, fast.config.vocab_size, (n,), generator=g)
        mask[i, width - n:] = 1
    calls = _loop_calls(monkeypatch)
    with torch.no_grad():
        a = fast(input_ids=ids, attention_mask=mask, use_cache=False).logits
        assert calls[0] == 0
        b = loop_(input_ids=ids, attention_mask=mask, use_cache=False).logits
    real = mask.bool()
    assert calls[0] > 0 and torch.equal(a[real], b[real])


# --- the selector past its budget, one selector of the shrunk model against transformers' loop -----------------------

def _selector_and_loop(tmp_path):
    """One selector of the shrunk model, on kilearn's class, and its transformers class's own forward: the loop."""
    selector = next(m for m in _fresh(tmp_path, "m").modules() if type(m).__name__ == SELECTOR)
    return selector, type(selector).__mro__[1].forward


def _rotations(batch, width, dim, dtype):
    """Rotary tables for keys 0..width-1 over half the selector's head (the release rotates part of it)."""
    rotated = dim // 2
    angles = torch.outer(torch.arange(width).float(), 1.0 / 10000 ** (torch.arange(0, rotated, 2).float() / rotated))
    angles = torch.cat([angles, angles], -1)[None].expand(batch, -1, -1)
    return angles.cos().to(dtype), angles.sin().to(dtype)


def _visible(kind, lengths, width):
    """(rows, 1, width, width) visible masks: causal; left padded (padding neither seen nor seeing); a sliding window
    of 12 keys (queries of a row start at different keys); causal with key 5 hidden (a query's keys not one range)."""
    keys = torch.arange(width)
    causal = keys[None, :] <= keys[:, None]
    masks = {"causal": lambda n: causal, "window": lambda n: causal & (keys[None, :] > keys[:, None] - 12),
             "hole": lambda n: causal & (keys != 5)[None, :],
             "left": lambda n: causal & (keys >= width - n)[None, :] & (keys >= width - n)[:, None]}
    return torch.stack([masks[kind](n) for n in lengths])[:, None]


def _both(selector, loop_forward, hidden, mask, monkeypatch):
    """The selector's mask and the loop's, the loop's iterations within the selector, and the selector's counts."""
    rotations = _rotations(hidden.shape[0], hidden.shape[1], selector.index_head_dim, hidden.dtype)
    calls, before = _loop_calls(monkeypatch), dict(km._SELECTOR_COUNTS)
    with torch.no_grad():
        fast = selector(hidden, rotations, mask, None)
        inside = calls[0]
        loop_ = loop_forward(selector, hidden, rotations, mask, None)
    assert calls[0] > inside
    return fast, loop_, inside, {k: v - before.get(k, 0) for k, v in km._SELECTOR_COUNTS.items()}


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("additive", [False, True])
@pytest.mark.parametrize("kind,lengths", [("causal", (97,)), ("causal", (64, 64)), ("left", (97, 60, 23))])
def test_past_its_budget_the_selector_chooses_for_every_query_at_once_as_the_loop_does(tmp_path, monkeypatch, kind,
                                                                                         lengths, additive, dtype):
    """Rows of up to 97 keys against a budget of 8 (2 blocks of 4 kept of up to 24): every query that sees more blocks
    than that is chosen at once, transformers' loop never runs, and the mask, boolean or additive, is the loop's."""
    selector, loop_forward = _selector_and_loop(tmp_path)
    selector.to(dtype)
    width = max(lengths)
    hidden = torch.randn(len(lengths), width, selector.index_qk_proj.in_features,
                         generator=torch.Generator().manual_seed(width)).to(dtype)
    mask = _visible(kind, lengths, width)
    if additive:
        mask = torch.where(mask, torch.zeros((), dtype=dtype), torch.finfo(dtype).min)
    fast, loop_, inside, counts = _both(selector, loop_forward, hidden, mask, monkeypatch)
    assert inside == 0 and counts.get("chosen", 0) > 0 and not counts.get("loop forwards")
    assert torch.equal(fast, loop_)


def _tied(selector):
    """Hidden states of zero but at every 97th position of a 720-token row, and its causal mask."""
    width = 720
    hidden = torch.zeros(1, width, selector.index_qk_proj.in_features)
    hidden[0, ::97] = torch.randn(len(range(0, width, 97)), hidden.shape[-1],
                                  generator=torch.Generator().manual_seed(0))
    return hidden, _visible("causal", (width,), width)


def test_blocks_that_tie_at_the_edge_take_the_loops_own_steps(tmp_path, monkeypatch):
    """Hidden states of zero but at every 97th position: most queries and block keys are zero, so most queries score
    all of up to 180 blocks 0 and keep 2 of them. Which 2 is topk's order among equals, and topk over all of a row's
    blocks orders them otherwise than over a query's own (on CPU from about 160 blocks), and CPU's topk does not keep
    the lowest-indexed of equals: those queries take the loop's own steps, and the mask is the loop's."""
    selector, loop_forward = _selector_and_loop(tmp_path)
    assert not km._ties_lowest_first(torch.device("cpu"), selector.block_topk)
    fast, loop_, inside, counts = _both(selector, loop_forward, *_tied(selector), monkeypatch)
    assert inside == 0 and counts.get("loop steps", 0) > 0 and not counts.get("ties at once")
    assert torch.equal(fast, loop_)


_TopK = collections.namedtuple("topk", "values indices")


def _topk_keeping(order):
    """Tensor.topk that keeps, of values equal at the edge, the lowest-indexed (as CUDA's and the Mac GPU's do) or the
    highest-indexed, and lists what it keeps by value with equals from the highest index: which it keeps is the rule,
    their order among equals is not (CUDA's sorts its result unstably)."""
    def topk(self, k, dim=-1, largest=True, sorted=True):
        indices = torch.sort(self if order == "lowest" else self.flip(dim), dim=dim, descending=largest,
                             stable=True).indices.narrow(dim, 0, k)
        if order == "highest":
            indices = self.shape[dim] - 1 - indices
        indices = indices.sort(dim=dim, descending=True).values
        indices = indices.gather(dim, self.gather(dim, indices).sort(dim=dim, descending=largest, stable=True).indices)
        return _TopK(self.gather(dim, indices), indices)
    return topk


@pytest.mark.parametrize("order", ["lowest", "highest"])
def test_where_the_devices_topk_keeps_the_lowest_indexed_equals_ties_are_chosen_at_once(tmp_path, monkeypatch, order):
    """The same ties, on a device whose topk keeps the lowest-indexed of equals at the edge (CPU's topk replaced, for
    the loop and the selector alike, by one that does, as CUDA's and the Mac GPU's do): the probe says so, every tied
    query is chosen at once and none by the loop's steps, and the mask is the loop's. On a device whose topk keeps the
    highest-indexed the probe says it does not, the tied queries take the loop's own steps, and the mask is the
    loop's."""
    monkeypatch.setattr(torch.Tensor, "topk", _topk_keeping(order))
    monkeypatch.setattr(km, "_TIES", {})
    selector, loop_forward = _selector_and_loop(tmp_path)
    assert km._ties_lowest_first(torch.device("cpu"), selector.block_topk) == (order == "lowest")
    fast, loop_, inside, counts = _both(selector, loop_forward, *_tied(selector), monkeypatch)
    assert inside == 0 and counts.get("chosen", 0) > 0
    at_once, steps = counts.get("ties at once", 0), counts.get("loop steps", 0)
    assert (at_once > 0 and steps == 0) if order == "lowest" else (steps > 0 and at_once == 0)
    assert torch.equal(fast, loop_)


@pytest.mark.parametrize("kind", ["window", "hole"])
def test_a_mask_whose_queries_do_not_see_one_range_from_their_rows_first_key_runs_the_loop(tmp_path, monkeypatch,
                                                                                          kind):
    """A sliding window (each query starts at its own key) or a hidden key (a query's keys in two ranges): a row's
    blocks are not the same for its queries, so the loop runs, as transformers wrote it."""
    selector, loop_forward = _selector_and_loop(tmp_path)
    hidden = torch.randn(2, 48, selector.index_qk_proj.in_features, generator=torch.Generator().manual_seed(1))
    fast, loop_, inside, counts = _both(selector, loop_forward, hidden, _visible(kind, (48, 48), 48), monkeypatch)
    assert inside > 0 and counts.get("loop forwards") == 1 and not counts.get("chosen")
    assert torch.equal(fast, loop_)
