"""T0: the two vocabulary tables on the sixteen-level grid (the precision spec, "The vocabulary tables"): the
grid itself, the embedding's lookup against the table's hard weight, tied and untied models, training through the
loop, a checkpoint, both exports, the import and the pilot's options. Each claim has a negative control."""

import copy
import struct

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from kilearn import checkpoint as ck
from kilearn import data as kd
from kilearn import loop, onboard, w2
from kilearn import model as km
from kilearn.w2 import packed as kpk
from kilearn import params as kp
from kilearn import signals as ks
from kilearn.cli import w2_export as export
from kilearn.testing import sequences, tiny_config

# The study shapes (conftest.py), and those whose support records its admissions read.
pytestmark = [pytest.mark.t0, pytest.mark.usefixtures("two_bit_shapes"),
              pytest.mark.shape_records("t128-h1024s-v4-bf16", "w2-h4096s-v4-fp32")]

CE = [ks.CrossEntropy()]
PRECISION = "w2-h32-v4-fp32"
EMBEDDING, HEAD = "model.embed_tokens", "lm_head"


def _batch():
    return next(kd.TokenStream(sequences(64), seq_len=16, batch_size=8, seed=0))


def _config(tied):
    config = tiny_config()
    config.tie_word_embeddings = tied
    return config


@pytest.fixture(scope="module", params=[True, False], ids=["tied", "untied"])
def pretrained(request):
    model = km.build(_config(request.param), seed=0)
    loop.train(model, kp.Full(), iter(_batch, None), CE, "fp32", steps=60,
               optimizer=torch.optim.AdamW(model.parameters(), lr=3e-3))
    model.zero_grad(set_to_none=True)
    return model


def _tied(model):
    return model.config.tie_word_embeddings


# --- the grid ---------------------------------------------------------------------------------------------------


def test_the_sixteen_level_grid_by_hand():
    """Codes 0..15 are s × (−15, −13, …, +15); the thresholds are the even multiples of s and a tie goes up; a
    weight beyond the outer level is held to it; scale 0 is all zero whatever the code."""
    grid = w2.W4
    assert (grid.codes, grid.bits, grid.group) == (16, 4, 32) and (w2.W2.codes, w2.W2.bits, w2.T128.codes, w2.T128.bits) == (4, 2, 3, 2)
    s = 0.5
    weights = [-100.0, -7.5, -7.0, -6.999, -0.001, 0.0, 0.999, 1.0, 6.999, 7.0, 100.0]
    expected = [0, 0, 1, 1, 7, 8, 8, 9, 14, 15, 15]  # −7.0 = −14s and 1.0 = 2s and 7.0 = 14s are thresholds
    groups = torch.tensor([weights + [0.0] * 21])
    codes = w2.quantize(groups, torch.tensor([s]), grid)
    assert codes[0, :11].tolist() == expected
    values = w2.dequantize(codes, torch.tensor([s]), grid)
    assert values[0, :11].tolist() == [s * (2 * u - 15) for u in expected]
    assert w2.dequantize(codes, torch.zeros(1), grid).count_nonzero() == 0
    assert w2.quantize(groups, torch.zeros(1), grid).unique().tolist() == [8]
    # The level decided without a graph is the same one, at every threshold and on random weights.
    g = torch.Generator().manual_seed(0)
    many, scale = torch.randn(64, 32, generator=g), (torch.rand(64, 1, generator=g) + 0.01).to(torch.float16).float()
    many[:, :15] = scale * torch.arange(-14, 16, 2)  # every threshold, exactly: an FP16 scale times a small integer
    assert torch.equal(w2._fast_levels(many.clone(), scale, grid), w2._value(w2._ids(many, scale, grid), grid))
    by_comparison = sum((many >= scale * t).long() for t in range(-14, 16, 2))
    assert torch.equal(w2._ids(many, scale, grid), by_comparison)


def test_the_fitted_scale_of_sixteen_levels_beats_the_largest_magnitude_and_is_an_fp16_number():
    """Gaussian rows: the fitted scale leaves 0.72% of the weight energy, the largest magnitude over 15 leaves
    0.82% (measured; the four-level grid leaves 10.8%). Every scale is what struct stores as an FP16."""
    x = torch.randn(2000, 32, generator=torch.Generator().manual_seed(0))
    scales = w2.fit_scales(x, grid=w2.W4)
    lost = lambda s: float(((x - w2.dequantize(w2.quantize(x, s.float(), w2.W4), s, w2.W4)) ** 2).sum() / (x ** 2).sum())
    fitted, naive = lost(scales), lost((x.abs().amax(1) / 15).to(torch.float16))
    assert 0.0065 < fitted < 0.0080 < naive < 0.0090
    assert scales.dtype == torch.float16
    for value in scales[:50].tolist():
        assert struct.unpack("<e", struct.pack("<e", value))[0] == value
    assert w2.fit_scales(torch.zeros(3, 32), grid=w2.W4).tolist() == [0.0, 0.0, 0.0]
    # A group of one repeated magnitude whose fifteenth is an FP16 number is exact: every weight on the outer level.
    flat = torch.full((1, 32), 7.5) * torch.tensor([1.0, -1.0] * 16)
    s = w2.fit_scales(flat, grid=w2.W4)
    assert torch.equal(w2.dequantize(w2.quantize(flat, s.float(), w2.W4), s, w2.W4), flat)


# --- the two modules --------------------------------------------------------------------------------------------


def test_the_tables_are_installed_tied_or_not_and_kept_apart_from_the_two_bit_linears(pretrained):
    model = copy.deepcopy(pretrained)
    names = onboard.install(model, PRECISION)
    tables, sites = w2.tables(model), w2.linears(model)
    assert len(sites) == 25 and not any(m.table for m in sites.values()) and all(m.scheme == w2.H32 for m in sites.values())
    head, embedding = model.get_submodule(HEAD), model.get_submodule(EMBEDDING)
    assert type(head) is w2.W2Linear and head.table and head.scheme == w2.V4 and head.block is None
    if _tied(model):
        assert type(embedding) is w2.TiedEmbedding and list(tables) == [HEAD] and embedding.weight is head.weight
        assert w2.table_scale_names(model) == ("lm_head.w2_rho",)
        assert w2.table_latent_names(model) == ("model.embed_tokens.weight",)  # one parameter, under its first name
        assert not any(n.startswith(EMBEDDING + ".w2_") for n in model.state_dict())
    else:
        assert type(embedding) is w2.GridEmbedding and sorted(tables) == [HEAD, EMBEDDING]
        assert w2.table_scale_names(model) == ("lm_head.w2_rho", "model.embed_tokens.w2_rho")
        assert w2.table_latent_names(model) == ("lm_head.weight", "model.embed_tokens.weight")
        assert embedding.weight is not head.weight
    assert set(w2.table_scale_names(model)) <= set(names) and set(w2.scale_names(model)) <= set(names)
    assert not set(w2.scale_names(model)) & set(w2.table_scale_names(model))
    kp.assert_realized(model, PRECISION)
    onboard.require(model, PRECISION)
    for wrong, message in (("w2-h32-fp32", "keeps the vocabulary tables in fp32"), ("fp32", "has no two-bit weights")):
        with pytest.raises(ValueError, match=message):
            kp.assert_two_bit(model, wrong)
    plain = copy.deepcopy(pretrained)
    w2.install(plain, onboard.w2_linears(plain, PRECISION), w2.H32)
    with pytest.raises(ValueError, match="holds the vocabulary tables on the 'w4' grid; the model's are plain"):
        kp.assert_two_bit(plain, PRECISION)
    with pytest.raises(onboard.NotOnboarded, match="was gated with its vocabulary tables"):
        onboard.require(plain, PRECISION)
    with pytest.raises(KeyError, match="already replaced"):
        w2.install_tables(model, EMBEDDING, HEAD)
    with pytest.raises(ValueError, match="no transform"):
        w2.install_tables(plain, EMBEDDING, HEAD, w2.Scheme("w4", "signed-fwht32"))


@pytest.mark.parametrize("frozen", [False, True])
def test_a_lookup_is_the_tables_hard_rows_in_value_and_gradient(pretrained, frozen):
    """The embedding makes only the rows it is asked for. They are the rows of the table's hard weight to the bit,
    and the gradients that reach the master and the scales are those of indexing the whole hard weight — repeated
    tokens included."""
    model = copy.deepcopy(pretrained)
    onboard.install(model, PRECISION)
    embedding = model.get_submodule(EMBEDDING)
    table = embedding._head if _tied(model) else embedding
    with torch.no_grad():
        table.w2_rho.add_(0.2 * torch.randn(table.w2_rho.shape, generator=torch.Generator().manual_seed(1)))
    if frozen:
        table.freeze()
    ids = torch.tensor([[3, 7, 7, 250], [0, 3, 3, 3]])
    out = embedding(ids)
    whole = table.hard_weight()[ids]
    assert out.shape == (2, 4, 32) and torch.equal(out, whole)
    assert not torch.equal(out, pretrained.get_submodule(EMBEDDING)(ids))  # and not the fp32 rows
    target = torch.randn(out.shape, generator=torch.Generator().manual_seed(2))
    leaves = [table.w2_rho] + ([] if frozen else [table.weight])
    got = torch.autograd.grad(((out - target) ** 2).sum(), leaves)
    want = torch.autograd.grad(((whole - target) ** 2).sum(), leaves)
    for a, b in zip(got, want):
        torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-7)
        assert float(a[3].abs().sum()) > 0 and float(a[5].abs().sum()) == 0  # rows looked up, and a row that was not
    if frozen:
        assert not table.weight.requires_grad or torch.autograd.grad(embedding(ids).sum(), table.weight, allow_unused=True)[0] is None


def test_the_padding_row_is_looked_up_and_not_trained():
    base = nn.Embedding(40, 64, padding_idx=3)
    with torch.no_grad():  # a padding row with values in it, as a trained table's can be: an all-zero row has no
        base.weight[3] = torch.randn(64, generator=torch.Generator().manual_seed(0))  # scale and trains anyway not
    module = w2.GridEmbedding(base, w2.V4)
    assert float(module.w2_init_scale[3].min()) > 0
    assert (module.num_embeddings, module.embedding_dim, module.padding_idx) == (40, 64, 3) and module.weight is base.weight
    ids = torch.tensor([3, 5, 3])
    module(ids).sum().backward()
    assert float(module.weight.grad[3].abs().sum()) == 0 and float(module.weight.grad[5].abs().sum()) > 0
    assert float(module.w2_rho.grad[3].abs().sum()) == 0 and float(module.w2_rho.grad[5].abs().sum()) > 0
    with pytest.raises(TypeError, match="replaces an nn.Embedding"):
        w2.GridEmbedding(nn.Linear(4, 4), w2.V4)


def test_a_table_whose_width_is_not_a_multiple_of_32_is_padded_and_looked_up_at_its_own_width():
    torch.manual_seed(0)
    module = w2.GridEmbedding(nn.Embedding(10, 40), w2.V4)
    assert module.width == 64 and module.weight.shape == (10, 64) and module.w2_rho.shape == (10, 2)
    ids = torch.tensor([1, 9])
    assert module(ids).shape == (2, 40) and torch.equal(module(ids), module.hard_weight()[ids, :40])


# --- through the loop, a checkpoint, the exports ----------------------------------------------------------------


def _trained(pretrained, precision=PRECISION, steps=6, lr=1e-3):
    model = copy.deepcopy(pretrained)
    names = onboard.install(model, precision)
    chosen = names + w2.latent_names(model) + w2.table_latent_names(model)
    params = kp.Subset(chosen)
    params.apply(model)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    losses = [m.loss["ce"] for m in loop.train(model, params, iter(_batch, None), CE, precision, optimizer=optimizer, steps=steps)]
    return model, losses


@pytest.mark.parametrize("precision", [PRECISION, "w2-h32-v4-bf16", "w2-h4096s-v4-fp32", "t128-h1024s-v4-bf16"])
def test_the_tables_train_with_the_linears_and_cost_little(pretrained, precision):
    """Putting the two tables on sixteen levels moves the two-bit model's loss on a batch by less than 0.01
    (measured: −0.003 to +0.008 on 2.3, where the two-bit linears had moved it by 0.06 to 0.22); latents and
    scales of tables and linears then train together and the loss falls."""
    batch = _batch()
    mean = lambda m, p: float(-loop.token_logprobs(m, batch, precision=p).mean())
    two_bit, with_tables, without = copy.deepcopy(pretrained), copy.deepcopy(pretrained), precision.replace("-v4", "")
    onboard.install(two_bit, without)
    onboard.install(with_tables, precision)
    with torch.no_grad():
        plain, linears_only, both = mean(pretrained, "fp32"), mean(two_bit, without), mean(with_tables, precision)
    model, losses = _trained(pretrained, precision)
    assert abs(both - linears_only) < 0.02 < abs(linears_only - plain) and both != linears_only
    assert losses[-1] < losses[0]
    table_latents = [model.get_parameter(n) for n in w2.table_latent_names(model)]
    start = [pretrained.get_parameter(n) for n in w2.table_latent_names(model)]
    assert all(not torch.equal(a, b) for a, b in zip(table_latents, start))  # the tables moved
    assert all(bool(model.get_parameter(n).abs().sum() > 0) for n in w2.table_scale_names(model))


def test_a_checkpoint_with_tables_comes_back_latent_or_frozen(pretrained, tmp_path):
    model, _ = _trained(pretrained)
    batch = _batch()
    for stage in ("latent", "frozen"):
        if stage == "frozen":
            for module in w2.tables(model).values():
                module.freeze()
        manifest = ck.save(model, tmp_path / stage, precision=PRECISION)
        loaded, read = ck.load(tmp_path / stage)
        assert read["digest"] == manifest["digest"] and sorted(w2.tables(loaded)) == sorted(w2.tables(model))
        assert all(m.frozen is (stage == "frozen") for m in w2.tables(loaded).values())
        assert type(loaded.get_submodule(EMBEDDING)) is type(model.get_submodule(EMBEDDING))
        with torch.no_grad():
            assert torch.equal(loop.token_logprobs(loaded, batch, precision=PRECISION),
                               loop.token_logprobs(model, batch, precision=PRECISION))
    stored = km.stored_state(model)
    assert ("model.embed_tokens.w2_rho" in stored) is (not _tied(model)) and "lm_head.w2_rho" in stored
    assert ("lm_head.weight" in stored) is (not _tied(model))  # tied: one master, under the embedding's name


def test_a_student_with_tables_goes_out_plain_and_packed(pretrained, tmp_path):
    """Plain: the head and the embedding become nn.Linear and nn.Embedding holding the hard rows — exactly, there
    is no rotation to undo — and stay tied where they were. Packed: four bits a weight for the tables, the tied
    table stored once, and the model that comes back scores to the bit."""
    model, _ = _trained(pretrained)
    manifest = ck.save(model, tmp_path / "student", precision=PRECISION)
    batch = _batch()
    with torch.no_grad():
        before = loop.token_logprobs(model, batch, precision=PRECISION)
    hard = {name: module.hard_weight().detach().clone() for name, module in w2.tables(model).items()}

    report = export.plain(tmp_path / "student", tmp_path / "plain")
    plain, _ = ck.load(tmp_path / "plain")
    head, embedding = plain.get_submodule(HEAD), plain.get_submodule(EMBEDDING)
    assert type(head) is nn.Linear and type(embedding) is nn.Embedding and (head.weight is embedding.weight) is _tied(model)
    assert torch.equal(head.weight, hard[HEAD]) and torch.equal(embedding.weight, hard[HEAD if _tied(model) else EMBEDDING])
    assert report["plain_gap"] < 1e-5 and set(km.stored_state(plain)) == set(km.stored_state(pretrained))

    packed = export.packed(tmp_path / "student", tmp_path / "packed")
    assert packed["reloaded"] and packed["linears"] == 25 and packed["two_bit_weights"] == 40960
    assert packed["table_weights"] == 256 * 32 * (1 if _tied(model) else 2)
    written = kpk.read_manifest(tmp_path / "packed")
    stored = __import__("safetensors.torch", fromlist=["load_file"]).load_file(str(tmp_path / "packed" / kpk.WEIGHTS_FILE))
    assert written["table_codec"] == kpk.codec(w2.V4) and written["table_codec"]["bits"] == 4
    assert written["table_codec"]["levels"] == list(range(-15, 16, 2)) and "8 codes a word" in written["table_codec"]["codes"]
    assert written["tied_embedding"] == ({"embedding": EMBEDDING, "head": HEAD} if _tied(model) else None)
    assert stored["lm_head.weight.w2_codes"].shape == (256, 4) and stored["lm_head.weight.w2_scales"].shape == (256, 1)
    assert ("model.embed_tokens.weight.w2_codes" in stored) is (not _tied(model))
    assert "model.embed_tokens.weight" not in stored and "lm_head.weight" not in stored  # no fp32 master beside the codes
    # A word by hand: the first eight codes of the head's first row, four bits each, the earliest lowest.
    codes = model.get_submodule(HEAD).codes()[0, :8].tolist()
    assert int(stored["lm_head.weight.w2_codes"][0, 0]) == sum(c << (4 * i) for i, c in enumerate(codes))
    loaded, _ = kpk.load(tmp_path / "packed")
    assert type(loaded.get_submodule(EMBEDDING)) is type(model.get_submodule(EMBEDDING))
    with torch.no_grad():
        assert torch.equal(loop.token_logprobs(loaded, batch, precision=PRECISION), before)
    for name, module in w2.tables(loaded).items():
        assert module.frozen and torch.equal(module.hard_weight(), hard[name])
    assert manifest["precision"] == PRECISION
    # A manifest whose tables are written another way, or tied another way, is refused.
    import json

    from kilearn import manifest as mf

    def resealed(name, change):
        import shutil
        shutil.copytree(tmp_path / "packed", tmp_path / name)
        path = tmp_path / name / kpk.MANIFEST_FILE
        changed = json.loads(path.read_text(encoding="utf-8"))
        change(changed)
        changed.pop("digest")
        path.write_text(json.dumps({**changed, "digest": mf.digest(changed)}), encoding="utf-8")
        return tmp_path / name

    with pytest.raises(ValueError, match="codec is not the one"):
        kpk.load(resealed("levels", lambda m: m["table_codec"].update(levels=list(range(-8, 8)))))
    with pytest.raises(ValueError, match="codec is not the one"):
        kpk.load(resealed("none", lambda m: m.update(table_codec=None)))
    other = None if _tied(model) else {"embedding": EMBEDDING, "head": HEAD}
    with pytest.raises(km.StrictLoadError, match="linears"):
        kpk.load(resealed("tie", lambda m: m.update(tied_embedding=other)))


def test_a_tied_model_built_without_initialisation_is_still_tied(tmp_path):
    """`model.build(init=False)` is what every load uses. Hugging Face ties the tables during the initialisation it
    skips, so the tie is made again: without it a tied checkpoint — one table in the file — is refused by its own
    load as missing `lm_head.weight`."""
    for tied in (True, False):
        built = km.build(_config(tied), init=False)
        assert (built.lm_head.weight is built.model.embed_tokens.weight) is tied
    model = km.build(_config(True), seed=0)
    ck.save(model, tmp_path / "tied", precision="fp32")
    loaded, _ = ck.load(tmp_path / "tied")
    assert loaded.lm_head.weight is loaded.model.embed_tokens.weight
    assert torch.equal(loaded.lm_head.weight, model.lm_head.weight)
