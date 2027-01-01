"""A two-bit student written out as the plain model that computes the same thing."""

import copy

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn

from kilearn import checkpoint as ck
from kilearn import data as kd
from kilearn import loop, onboard, w2
from kilearn import manifest as mf
from kilearn.w2 import packed as kpk
from kilearn.w2 import vq
from kilearn import model as km
from kilearn import params as kp
from kilearn import signals as ks
from kilearn.cli import w2_export as export
from kilearn.testing import patched, sequences, tiny_config

# The study shapes (conftest.py), and those whose support records its admissions read.
pytestmark = [pytest.mark.t0, pytest.mark.usefixtures("two_bit_shapes"),
              pytest.mark.shape_records("t128-h1024s-fp32", "w2-h4096s-fp32")]

CE = [ks.CrossEntropy()]
WIDE = w2.Scheme("w2", "signed-fwht64", True)


def _batch():
    return next(kd.TokenStream(sequences(64), seq_len=16, batch_size=8, seed=0))


@pytest.fixture(scope="module")
def pretrained():
    model = km.build(tiny_config(), seed=0)
    loop.train(model, kp.Full(), iter(_batch, None), CE, "fp32", steps=60,
               optimizer=torch.optim.AdamW(model.parameters(), lr=3e-3))
    model.zero_grad(set_to_none=True)
    return model


def _student(pretrained, precision, steps=4):
    """A student on `precision`, its latent weights and scales trained a few steps so that neither is its start."""
    model = copy.deepcopy(pretrained)
    names = w2.install(model, onboard.w2_linears(model, precision), kp.contract(precision).w2)
    params = kp.Subset(names + w2.latent_names(model))
    params.apply(model)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=0.0)
    loop.train(model, params, iter(_batch, None), CE, precision, optimizer=optimizer, steps=steps)
    return model


@pytest.mark.parametrize("scheme, in_features, width, block", [
    (w2.IDENTITY, 40, 64, None),  # no transform: the hard weight, cut to the input
    (w2.H32, 40, 64, 32),  # two blocks, the second mostly padding
    (WIDE, 192, 192, 64),  # three whole blocks, shared signs
    (w2.Scheme("w2", "signed-fwht4096", True), 100, 128, 128),  # narrower than the block: one block of its own width
    (w2.Scheme("t128", "signed-fwht4096", True), 300, 512, 512),  # the ternary grid
])
@pytest.mark.parametrize("frozen", [False, True])
def test_the_dense_weight_is_the_plain_linear_that_computes_the_modules_forward(scheme, in_features, width, block, frozen):
    torch.manual_seed(0)
    base = nn.Linear(in_features, 5)
    signs = None if block is None else w2.seeded_signs(width, 3)
    module = w2.W2Linear(base, scheme, signs)
    with torch.no_grad():
        module.w2_rho.add_(0.1 * torch.randn(module.w2_rho.shape, generator=torch.Generator().manual_seed(1)))
    if frozen:
        module.freeze()
    assert (module.width, module.block) == (width, block)
    dense = w2.dense_weight(module)
    assert dense.shape == (5, in_features) and dense.dtype == torch.float32
    x = torch.randn(7, in_features, generator=torch.Generator().manual_seed(2))
    out, plain = module(x), F.linear(x, dense, module.bias)
    hard = module.hard_weight().detach()
    assert float((out - plain).abs().max()) < 2e-6  # 4e-7 at most, on outputs of order 1: fp32 rounding
    if block is None:
        assert torch.equal(dense, hard[:, :in_features])
    else:
        assert float((out - F.linear(x, hard[:, :in_features], module.bias)).abs().max()) > 0.1  # left rotated: another function


@pytest.mark.parametrize("precision", ["w2-fp32", "w2-h32-fp32", "w2-h4096s-fp32", "t128-h1024s-fp32"])
def test_a_student_made_plain_is_the_plain_model_that_scores_the_same(pretrained, precision):
    """Every two-bit linear replaced by its dense weight: what is left has the plain model's tensors and no other,
    scores under `fp32` what the student scored under its contract — within 1e-6 of a token's log-probability,
    measured, and exactly without a transform — and is no longer a two-bit model."""
    student = _student(pretrained, precision)
    batch = _batch()
    with torch.no_grad():
        before = loop.token_logprobs(student, batch, precision=precision)
    sites = w2.to_plain(student)
    assert len(sites) == 25 and not w2.linears(student)
    reference = km.stored_state(km.build(tiny_config(), seed=1))
    assert {n: t.shape for n, t in km.stored_state(student).items()} == {n: t.shape for n, t in reference.items()}
    with torch.no_grad():
        after = loop.token_logprobs(student, batch, precision="fp32")
        gap = float((after - before).abs().max())
        away = float((after - loop.token_logprobs(pretrained, batch, precision="fp32")).abs().max())
    assert gap < 1e-5 < 0.1 < away  # and it is not the 16-bit model it started from, which is 0.5 away or more
    assert gap == 0 or precision != "w2-fp32"
    with pytest.raises(ValueError, match="the model carries none"):
        loop.token_logprobs(student, batch, precision=precision)


@pytest.fixture()
def saved(pretrained, tmp_path):
    student = _student(pretrained, "w2-h32-bf16")
    manifest = ck.save(student, tmp_path / "student", precision="w2-h32-bf16", step=4)
    return student, manifest, tmp_path


def test_the_export_command_writes_a_plain_checkpoint_of_bf16_values_that_hugging_face_loads(saved):
    """A student trained under bf16 compute is read under the fp32 contract of its basis — the exact weight — and
    written as a kilearn checkpoint under `fp32`; with `round_to="bf16"` its every weight is a bf16 value. Measured
    on the probe rows: the plain model is 2e-6 from the student on a token's log-probability; rounded to bf16 it
    is 0.016 away at most and 0.003 on average — the cost of 16-bit storage, which the report states and does not
    refuse. Hugging Face loads the directory and computes the same numbers."""
    from transformers import AutoModelForCausalLM

    student, manifest, root = saved
    report = export.plain(root / "student", root / "plain", round_to="bf16")
    print("REPORT", {k: v for k, v in report.items() if "gap" in k or "changed" in k})
    assert report["read_under"] == "w2-h32-fp32" and report["linears"] == 25 and report["rounded_to"] == "bf16"
    assert report["student_digest"] == manifest["digest"]
    model, written = ck.load(root / "plain")
    assert written["precision"] == "fp32" and written["digest"] == report["digest"]
    assert written["lineage"]["parent"] == manifest["digest"] and written["lineage"]["step"] == 4
    tensors = load_file(str(root / "plain" / "model.safetensors"))
    assert not any("w2_" in name for name in tensors) and set(tensors) == set(km.stored_state(km.build(tiny_config(), seed=1)))
    assert all(t.dtype == torch.float32 and torch.equal(t, t.to(torch.bfloat16).float()) for t in tensors.values())
    probe = export.probes(model.config.vocab_size, "cpu")
    with torch.no_grad():
        exact = loop.token_logprobs(student, probe, precision="w2-h32-fp32")
        got = loop.token_logprobs(model, probe, precision="fp32")
        assert float((got - exact).abs().max()) == report["rounded_gap"]
        hf = AutoModelForCausalLM.from_pretrained(root / "plain").eval()
        logits = hf(input_ids=probe.input_ids).logits.log_softmax(-1).gather(-1, probe.labels[..., None])[..., 0]
        assert torch.equal(logits, got)
    assert 0 < report["plain_mean_gap"] < report["plain_gap"] < 1e-5
    assert 1e-3 < report["rounded_mean_gap"] < report["rounded_gap"] < 5e-2


def test_a_plain_linear_keeps_the_bias_and_the_mode():
    torch.manual_seed(0)
    holder = nn.Sequential(nn.Linear(40, 5), nn.Linear(5, 3, bias=False)).eval()
    x = torch.randn(4, 40)
    w2.install(holder, ["0", "1"], w2.H32)
    with torch.no_grad():
        holder[0].bias.add_(1.0)
        before = holder(x)
    bias = holder[0].bias
    assert w2.to_plain(holder) == ("0", "1")
    assert type(holder[0]) is nn.Linear and holder[0].bias is bias and holder[1].bias is None and not holder[0].training
    assert float((holder(x) - before).abs().max()) < 2e-6


def test_the_weights_are_written_unrounded_unless_a_rounding_is_asked_for(saved):
    """The default is the student itself in fp32. FP16 keeps three more bits than bf16 and costs an eighth: 0.0019 at
    most and 0.0004 on average against bf16's 0.016 and 0.003 (measured); a weight FP16 cannot hold is refused, not written as infinity."""
    _, _, root = saved
    report = export.plain(root / "student", root / "plain")
    assert report["rounded_to"] is None and report["rounded_gap"] is None
    tensors = load_file(str(root / "plain" / "model.safetensors"))
    dense = tensors["model.layers.0.mlp.down_proj.weight"]
    assert not torch.equal(dense, dense.to(torch.bfloat16).float()) and not torch.equal(dense, dense.to(torch.float16).float())
    fp16 = export.plain(root / "student", root / "fp16", round_to="fp16")
    bf16 = export.plain(root / "student", root / "bf16", round_to="bf16")
    tensors = load_file(str(root / "fp16" / "model.safetensors"))
    assert fp16["rounded_to"] == "fp16" and all(torch.equal(t, t.to(torch.float16).float()) for t in tensors.values())
    assert not torch.equal(tensors["model.layers.0.mlp.down_proj.weight"],
                           tensors["model.layers.0.mlp.down_proj.weight"].to(torch.bfloat16).float())
    assert 0 < fp16["rounded_mean_gap"] < bf16["rounded_mean_gap"] / 4 and fp16["rounded_gap"] < bf16["rounded_gap"] / 4
    with pytest.raises(ValueError, match="unknown rounding 'f8'"):
        export.plain(root / "student", root / "x", round_to="f8")
    student, _ = ck.load(root / "student")
    with torch.no_grad():
        student.get_parameter("model.norm.weight")[0] = 1e6  # beyond FP16's 65504, and harmless to the check before it
    ck.save(student, root / "large", precision="w2-h32-bf16")
    with pytest.raises(ValueError, match="model.norm.weight holds a weight beyond the range of fp16"):
        export.plain(root / "large", root / "x", round_to="fp16", tolerance=float("inf"))
    assert not (root / "x").exists()


def test_an_export_that_is_not_the_students_function_is_refused(saved, pretrained):
    _, _, root = saved
    with pytest.raises(ValueError, match="tolerance 0"):
        export.plain(root / "student", root / "refused", tolerance=0.0)
    with patched(w2, signed_fwht_inverse=lambda y, signs, block: y):  # the weight left in the rotated basis
        with pytest.raises(ValueError, match="did not give back the student's function"):
            export.plain(root / "student", root / "refused")
    assert not (root / "refused").exists()
    ck.save(copy.deepcopy(pretrained), root / "teacher", precision="fp32")
    with pytest.raises(ValueError, match="not a two-bit contract"):
        export.plain(root / "teacher", root / "refused")


def test_the_command_line_prints_the_report_and_takes_a_rounding(saved, monkeypatch, capsys):
    import json
    import sys

    _, manifest, root = saved
    monkeypatch.setattr(sys, "argv", ["w2_export", "plain", "--student", str(root / "student"), "--out",
                                      str(root / "plain"), "--keep-fp32"])
    assert export.main() == 0
    report = json.loads(capsys.readouterr().out)
    assert report["student_digest"] == manifest["digest"] and report["rounded_to"] is None
    assert report["digest"] == ck.verify(root / "plain")["digest"]
    monkeypatch.setattr(sys, "argv", ["w2_export", "plain", "--student", str(root / "student"), "--out",
                                      str(root / "fp16"), "--round", "fp16"])
    assert export.main() == 0 and json.loads(capsys.readouterr().out)["rounded_to"] == "fp16"
    monkeypatch.setattr(sys, "argv", ["w2_export", "plain", "--student", str(root / "student"), "--out",
                                      str(root / "both"), "--round", "fp16", "--keep-fp32"])
    with pytest.raises(SystemExit):
        export.main()


def test_a_student_is_read_under_the_fp32_contract_of_its_own_basis():
    assert export.fp32_contract("w2-h32-bf16") == "w2-h32-fp32"
    for name, contract in kp.CONTRACTS.items():
        if contract.w2 is not None and contract.compute is None:
            assert export.fp32_contract(name) == name


# --- the packed export ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("precision", ["w2-fp32", "w2-h32-fp32", "w2-h4096s-fp32", "t128-h1024s-fp32"])
@pytest.mark.parametrize("frozen", [False, True])
def test_a_packed_export_comes_back_as_the_students_weights_to_the_bit(pretrained, tmp_path, precision, frozen):
    """Codes, FP16 scales and signs out, and in again: every hard weight is the student's bit for bit, every other
    tensor too, and the model scores exactly what the student scored. Negative control: the 16-bit model the
    student started from scores something else."""
    student = _student(pretrained, precision)
    if frozen:
        for module in w2.linears(student).values():
            module.freeze()
    scheme, batch = kp.contract(precision).w2, _batch()
    manifest = kpk.save(student, tmp_path / "packed", precision=precision)
    loaded, read = kpk.load(tmp_path / "packed")
    assert read == manifest and manifest["schema"] == "kiln.w2-packed/1" and manifest["codec"] == kpk.codec(scheme)
    sites, back = w2.linears(student), w2.linears(loaded)
    assert set(back) == set(sites) == set(manifest["linears"]) and len(sites) == 25
    for name, module in sites.items():
        assert back[name].frozen and torch.equal(back[name].fast_weight(), module.fast_weight())
        assert torch.equal(back[name].hard_weight(), module.hard_weight())
        assert module.block is None or torch.equal(back[name].w2_signs, module.w2_signs)
        assert torch.equal(back[name].weight, back[name].hard_weight()) and not back[name].w2_rho.any()
    for name, value in km.stored_state(student).items():
        if ".w2_" not in name and name.rsplit(".", 1)[0] not in sites:
            assert torch.equal(km.stored_state(loaded)[name], value)
    with torch.no_grad():
        got = loop.token_logprobs(loaded, batch, precision=precision)
        assert torch.equal(got, loop.token_logprobs(student, batch, precision=precision))
        assert float((got - loop.token_logprobs(pretrained, batch)).abs().max()) > 0.1
    # The stored master is the weight itself and the scale at the freeze is the stored one: after the scales have
    # moved (here by e^0.9, past every threshold), a thaw carries the master along and decides the same codes.
    held = {name: module.codes().clone() for name, module in back.items()}
    for name, module in back.items():
        with torch.no_grad():
            module.w2_rho.add_(0.9)
        module.thaw()
        assert torch.equal(module.codes(), held[name])
    # What is stored: two bits a weight in uint32 words, an FP16 scale a group, sign bits once per shared width.
    stored = load_file(str(tmp_path / "packed" / kpk.WEIGHTS_FILE))
    grid = w2.GRIDS[scheme.grid]
    for name, entry in manifest["linears"].items():
        module = sites[name]
        assert stored[entry["codes"]].dtype == torch.uint32 and stored[entry["codes"]].shape == (module.out_features, module.width // 16)
        assert stored[entry["scales"]].dtype == torch.float16 and stored[entry["scales"]].shape == (module.out_features, module.width // grid.group)
        assert (entry["signs"] is None) == (scheme.block is None)
    signs = {e["signs"] for e in manifest["linears"].values()} - {None}
    assert len(signs) == (0 if scheme.block is None else len({m.width for m in sites.values()}) if scheme.shared_signs else 25)
    assert not any(".w2_rho" in n or ".w2_init_scale" in n for n in stored)


def test_the_four_level_payload_is_the_reference_ten_bytes_a_group(pretrained, tmp_path):
    """The stored words and scales of a linear, laid out group by group, are `w2.to_bytes(w2.export(module))`: the
    portable reference format, which the plain-Python codec reads."""
    student = _student(pretrained, "w2-h32-fp32")
    manifest = kpk.save(student, tmp_path / "packed", precision="w2-h32-fp32")
    stored = load_file(str(tmp_path / "packed" / kpk.WEIGHTS_FILE))
    name = "model.layers.0.mlp.down_proj"
    entry, module = manifest["linears"][name], student.get_submodule(name)
    packed = w2.Packed(stored[entry["codes"]], stored[entry["scales"]], module.in_features)
    assert w2.to_bytes(packed) == w2.to_bytes(w2.export(module))
    first = w2.unpack_group(w2.to_bytes(packed)[:10])
    assert first == module.hard_weight()[0, :32].tolist()
    assert bytes(stored[entry["signs"]].tolist()) == w2.pack_signs(module.w2_signs)


def test_tensors_that_are_16_bit_values_are_stored_in_16_bits_and_the_others_as_they_are(pretrained, tmp_path):
    student = _student(pretrained, "w2-h32-fp32")
    with torch.no_grad():
        table = student.get_parameter("model.embed_tokens.weight")
        table.copy_(table.to(torch.bfloat16).float())  # as a 16-bit release's table is
    manifest = kpk.save(student, tmp_path / "packed", precision="w2-h32-fp32")
    stored = load_file(str(tmp_path / "packed" / kpk.WEIGHTS_FILE))
    assert manifest["exceptions"]["model.embed_tokens.weight"] == {"stored": "bfloat16", "loads_as": "float32"}
    assert stored["model.embed_tokens.weight"].dtype == torch.bfloat16
    assert manifest["exceptions"]["model.norm.weight"]["stored"] == "float32"  # trained in fp32: not a 16-bit value
    loaded, _ = kpk.load(tmp_path / "packed")
    assert loaded.get_parameter("model.embed_tokens.weight").dtype == torch.float32
    assert torch.equal(loaded.get_parameter("model.embed_tokens.weight"), table)


def _rewrite(directory, change):
    """Change the manifest and seal it again, as a writer of another version would."""
    path = directory / kpk.MANIFEST_FILE
    manifest = json_load(path)
    change(manifest)
    manifest.pop("digest")
    manifest["digest"] = mf.digest(manifest)
    path.write_text(__import__("json").dumps(manifest), encoding="utf-8")


def json_load(path):
    import json
    return json.loads(path.read_text(encoding="utf-8"))


def test_a_packed_export_that_is_not_what_its_manifest_says_is_refused(pretrained, tmp_path):
    student = _student(pretrained, "w2-h32-fp32")
    with pytest.raises(ValueError, match="read under an fp32 two-bit contract"):
        kpk.save(student, tmp_path / "x", precision="w2-h32-bf16")
    with pytest.raises(ValueError, match="holds two-bit linears"):
        kpk.save(student, tmp_path / "x", precision="w2-fp32")
    with pytest.raises(ValueError, match="carries none"):
        kpk.save(copy.deepcopy(pretrained), tmp_path / "x", precision="w2-h32-fp32")
    assert not (tmp_path / "x").exists()

    def fresh(name):
        kpk.save(student, tmp_path / name, precision="w2-h32-fp32")
        return tmp_path / name

    with pytest.raises(FileExistsError):
        kpk.save(student, fresh("twice"), precision="w2-h32-fp32")
    directory = fresh("schema")
    _rewrite(directory, lambda m: m.update(schema="kiln.w2-packed/2"))
    with pytest.raises(ValueError, match="unknown packed export schema"):
        kpk.load(directory)
    directory = fresh("edited")
    path = directory / kpk.MANIFEST_FILE
    path.write_text(path.read_text(encoding="utf-8").replace("to the upper level", "to the lower level"), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match its own digest"):
        kpk.load(directory)
    for name, change in (("transform", lambda m: m["codec"].update(transform="signed-fwht64", block=64)),
                         ("levels", lambda m: m["codec"].update(levels=[-1, 0, 1])),
                         ("order", lambda m: m["codec"].update(codes="uint32 big-endian")),
                         ("contract", lambda m: m.update(precision="w2-fp32"))):
        directory = fresh(name)
        _rewrite(directory, change)
        with pytest.raises(ValueError, match="codec is not the one"):
            kpk.load(directory)
    directory = fresh("payload")  # one byte of the payload changed
    blob = bytearray((directory / kpk.WEIGHTS_FILE).read_bytes())
    blob[-1] ^= 1
    (directory / kpk.WEIGHTS_FILE).write_bytes(bytes(blob))
    with pytest.raises(km.StrictLoadError, match="content"):
        kpk.load(directory)
    directory = fresh("config")
    (directory / "config.json").write_text((directory / "config.json").read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(Exception, match="config.json"):
        kpk.load(directory)
    directory = fresh("shape")
    _rewrite(directory, lambda m: m["linears"]["model.layers.0.mlp.down_proj"].update(in_features=31))
    with pytest.raises(km.StrictLoadError, match="model.layers.0.mlp.down_proj"):
        kpk.load(directory)
    directory = fresh("missing")
    _rewrite(directory, lambda m: m["linears"].pop("model.layers.0.mlp.down_proj"))
    with pytest.raises(km.StrictLoadError):
        kpk.load(directory)


def test_a_write_that_would_not_read_back_is_not_published(pretrained, tmp_path, monkeypatch):
    """The reload check inside `save`, shown to bite: with the packer writing the lanes of a word in the other
    order, the bytes on disk decode to another weight and no directory appears."""
    student = _student(pretrained, "w2-h32-fp32")
    original = kpk._words
    monkeypatch.setattr(kpk, "_words", lambda ids, bits: original(ids.unflatten(1, (-1, 32 // bits)).flip(-1).flatten(1), bits))
    with pytest.raises(ValueError, match="do not decode to the model's hard weight"):
        kpk.save(student, tmp_path / "packed", precision="w2-h32-fp32")
    assert not (tmp_path / "packed").exists() and not list(tmp_path.glob(".kilearn-*"))


def test_the_packed_command_reloads_and_scores_before_it_reports(saved, monkeypatch, capsys):
    """A student trained under bf16 compute is exported under the fp32 contract of its basis, then loaded as a
    model and scored on the probe rows: the same numbers, or no report. The tiny model has 40,960 two-bit weights
    among its 60,512 parameters."""
    import json
    import sys

    student, manifest, root = saved
    report = export.packed(root / "student", root / "packed")
    assert report["read_under"] == "w2-h32-fp32" and report["reloaded"] and report["linears"] == 25
    assert report["two_bit_weights"] == 40960 and sum(p.numel() for p in student.parameters() if p.ndim) >= 60512
    assert kpk.read_manifest(root / "packed")["student"] == {"digest": manifest["digest"], "precision": "w2-h32-bf16"}
    monkeypatch.setattr(sys, "argv", ["w2_export", "packed", "--student", str(root / "student"), "--out",
                                      str(root / "again"), "--no-reload"])
    assert export.main() == 0
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["reloaded"] is False
    with monkeypatch.context() as patch:  # a reload that scores something else is reported, not passed over
        real = kpk.load

        def other(directory):
            model, read = real(directory)
            next(iter(w2.linears(model).values())).w2_codes.fill_(0)
            return model, read

        patch.setattr(kpk, "load", other)
        with pytest.raises(ValueError, match="does not score the probe rows as the student does"):
            export.packed(root / "student", root / "third")


def test_a_student_with_its_head_on_a_frozen_code_grid_is_exported_with_the_head_s_decoded_weight(pretrained, tmp_path):
    """Two-bit linears, and the output head on a frozen-code grid beside them: the plain export holds the head's decoded
    weight under its own name, as a kilearn checkpoint and as the folder an engine loads, which transformers reads
    whole and scores as the student to the rounding the report gives. Before, the engine's folder held the grid's
    parts and no head, the report said it was the student, and transformers filled the head in at random. The
    packed format has no place for such a grid: the student is refused and nothing is written."""
    from transformers import AutoModelForCausalLM

    sites = vq.SiteMap({r"lm_head\.weight": vq.Site(vq.Affine(bits=3, group=16), vq.Rotation(32))})
    student = _student(pretrained, "w2-h32-fp32")
    dense = student.lm_head.weight.detach().clone()
    assert vq.install(student, sites, signs={"lm_head.weight": w2.seeded_signs(dense.shape[1], 2)}) == ("lm_head.weight",)
    ck.save(student, tmp_path / "student", precision="w2-h32-fp32", step=4, frozen_codes=sites.to_record())
    probe = export.probes(student.config.vocab_size, "cpu")
    with torch.no_grad():
        head = vq.frozen(student)["lm_head.weight"]()
        exact = loop.token_logprobs(student, probe, precision="w2-h32-fp32")
    assert float((head - dense).abs().max()) > 1e-3  # the grid's weight, not the one it was fitted from

    report = export.plain(tmp_path / "student", tmp_path / "plain")
    assert report["linears"] == 25 and report["frozen_code_parameters"] == 1 and report["plain_gap"] < 1e-5
    tensors = load_file(str(tmp_path / "plain" / "model.safetensors"))
    assert set(tensors) == set(km.stored_state(km.build(tiny_config(), seed=1))) and torch.equal(tensors["lm_head.weight"], head)

    report = export.plain(tmp_path / "student", tmp_path / "engine", round_to="bf16", serve="bf16")
    engine, read = AutoModelForCausalLM.from_pretrained(tmp_path / "engine", torch_dtype=torch.float32, output_loading_info=True)
    assert not read["missing_keys"] and not read["unexpected_keys"]
    assert torch.equal(engine.lm_head.weight, head.to(torch.bfloat16).float())
    with torch.no_grad():
        gap = float((loop.token_logprobs(engine.eval(), probe, precision="fp32") - exact).abs().max())
    assert gap == pytest.approx(report["rounded_gap"], rel=1e-3, abs=1e-5) and gap < 0.1

    for reload in (True, False):
        with pytest.raises(ValueError, match="no place for a frozen-code grid, and 1 parameters are on one .first: lm_head.weight"):
            export.packed(tmp_path / "student", tmp_path / "packed", reload=reload)
    assert not (tmp_path / "packed").exists()


@pytest.mark.parametrize("device", ["mps", "cuda"])
def test_two_bit_weights_reach_the_host_in_float64_from_a_device_as_from_the_cpu(device):
    """What the two-bit code takes to the host in float64 comes from a device as it comes from the CPU: moved, then
    cast (codec._host_float64), since one move and cast to float64 of a tensor on MPS gives wrong values in torch
    2.14, some of them 0. So a two-bit linear built on the device fits the CPU's scales and offsets (to the bit
    where its master is the CPU's), its dense weight is the CPU's to the bit, with the Hadamard rotation and with
    turned angles (each way the export takes them back), and the rotation's distance from the Hadamard matrix is
    the CPU's. An example's paired gate decides the same from losses on the device."""
    if not (torch.backends.mps.is_available() if device == "mps" else torch.cuda.is_available()):
        pytest.skip(f"no {device} here")
    from kilearn.examples.paired_gate import gate
    from kilearn.w2.codec import _host_float64

    x = torch.randn(5, 64, generator=torch.Generator().manual_seed(0))
    assert torch.equal(_host_float64(x.to(device)), x.double())
    torch.manual_seed(0)
    base = nn.Linear(40, 6)
    for scheme, offsets in ((w2.IDENTITY, "zero"), (w2.H32, "zero"), (WIDE, "zero"),
                            (w2.Scheme("w2", "signed-fwht32", offset_bits=4), "fit")):
        signs = None if scheme.transform == "identity" else w2.seeded_signs(scheme.layout(40)[0], 3)
        here = w2.W2Linear(copy.deepcopy(base), scheme, signs, offsets=offsets)
        there = w2.W2Linear(copy.deepcopy(base).to(device), scheme, None if signs is None else signs.to(device),
                            offsets=offsets)
        want, got = here.state_dict(), {k: v.cpu() for k, v in there.state_dict().items()}
        assert want.keys() == got.keys()
        if torch.equal(got["weight"], want["weight"]):
            assert all(torch.equal(got[k], want[k]) for k in want), scheme
        else:  # a transform taken on the device rounds otherwise: one FP16 step
            torch.testing.assert_close(got["w2_init_scale"], want["w2_init_scale"], rtol=2.0 ** -10, atol=0.0)
        with torch.no_grad():
            assert torch.equal(w2.dense_weight(there).cpu(), w2.dense_weight(here)), scheme
    for scheme in (w2.H32, WIDE):  # angles of one linear (its products in one matrix), and shared ones (in stages)
        model = nn.Sequential(w2.W2Linear(copy.deepcopy(base), scheme, w2.seeded_signs(scheme.layout(40)[0], 3)))
        with torch.no_grad():
            for name in w2.train_rotation(model):
                angles = model.get_parameter(name)
                angles.copy_(0.3 * torch.randn(angles.shape, generator=torch.Generator().manual_seed(5)))
        moved = copy.deepcopy(model).to(device)
        with torch.no_grad():
            assert torch.equal(w2.dense_weight(moved[0]).cpu(), w2.dense_weight(model[0])), scheme
        assert w2.rotation_moved(moved) == w2.rotation_moved(model) != (0.0, 0.0)
    losses = torch.rand(2, 64, generator=torch.Generator().manual_seed(7))
    assert gate(losses[0].to(device), losses[1].to(device), effect=0.1) == gate(losses[0], losses[1], effect=0.1)
