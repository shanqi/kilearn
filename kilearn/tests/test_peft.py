"""T0: PEFT folders (kilearn.peft): the safetensors writer and digest, the folder swap, and adapters out to a server's
names and back."""

import json
import os
import struct
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

from kilearn import adapters as ka
from kilearn import checkpoint as ck
from kilearn import model as km
from kilearn import peft
from kilearn.testing import tiny_config

pytestmark = pytest.mark.t0

TARGETS = ("q_proj", "v_proj", "in_proj_qkv")
NAMES = peft.Names("model.layers.", "model.language_model.layers.")


def tensors(seed=0):
    g = torch.Generator().manual_seed(seed)
    return {f"base_model.model.model.layers.{i}.self_attn.q_proj.lora_{ab}.weight": torch.randn(4, 6, generator=g)
            for i in range(2) for ab in "AB"}


def test_write_rounds_once_to_nearest_even_in_name_order(tmp_path):
    t = tensors()
    t["base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"][0, :3] = torch.tensor(
        [1 + 2 ** -8, 1 + 3 * 2 ** -8, -(1 + 2 ** -8)])  # ties: to the even neighbour
    info = peft.write(t, tmp_path / "w.safetensors", metadata={"note": 1})
    back = load_file(str(tmp_path / "w.safetensors"))
    assert all(back[n].dtype == torch.bfloat16 and torch.equal(back[n], t[n].bfloat16()) for n in t)
    assert back["base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"][0, :3].tolist() == [1.0, 1.015625,
                                                                                                       -1.0]
    head, start = peft.header(tmp_path / "w.safetensors")
    assert head["__metadata__"] == {"format": "pt", "note": "1"}
    assert start == 8 + struct.unpack("<Q", (tmp_path / "w.safetensors").read_bytes()[:8])[0]
    assert info["tensor_count"] == 4 and 0 < info["max_abs_delta_from_fp32"] < 0.01
    assert peft.write(t, tmp_path / "f.safetensors", dtype="fp32")["max_abs_delta_from_fp32"] == 0.0
    with pytest.raises(ValueError, match="dtype"):
        peft.write(t, tmp_path / "x.safetensors", dtype="int8")
    bad = dict(t)
    bad[next(iter(bad))] = torch.tensor([[float("inf")]])
    with pytest.raises(ValueError, match="not finite"):
        peft.write(bad, tmp_path / "x.safetensors")
    assert not (tmp_path / "x.safetensors").exists()


def test_the_digest_is_the_tensors_not_the_metadata(tmp_path):
    a = peft.write(tensors(), tmp_path / "a.safetensors", metadata={"step": 1})
    b = peft.write(tensors(), tmp_path / "b.safetensors", metadata={"step": 2})
    assert a["tensor_sha256"] == b["tensor_sha256"] and a["sha256"] != b["sha256"]
    moved = tensors()
    moved[next(iter(moved))][0, 0] += 0.5
    assert peft.write(moved, tmp_path / "c.safetensors")["tensor_sha256"] != a["tensor_sha256"]
    assert peft.write(tensors(), tmp_path / "d.safetensors", dtype="fp32")["tensor_sha256"] != a["tensor_sha256"]
    # The digest, step by step: each tensor's tag (name, dtype, shape) length first, then its bytes, in name order.
    import hashlib
    head, start = peft.header(tmp_path / "a.safetensors")
    raw = (tmp_path / "a.safetensors").read_bytes()
    h = hashlib.sha256()
    for name in sorted(n for n in head if n != "__metadata__"):
        tag = json.dumps([name, "BF16", head[name]["shape"]], separators=(",", ":")).encode()
        lo, hi = head[name]["data_offsets"]
        h.update(struct.pack("<I", len(tag)) + tag + raw[start + lo:start + hi])
    assert h.hexdigest() == a["tensor_sha256"] == peft.digest(tmp_path / "a.safetensors")
    # Another writer may order its header otherwise (and its data with it): the digest is by name all the same.
    names = sorted(n for n in head if n != "__metadata__")[::-1]
    blobs, offset, order = [], 0, {}
    for name in names:
        lo, hi = head[name]["data_offsets"]
        blobs.append(raw[start + lo:start + hi])
        order[name] = {**head[name], "data_offsets": [offset, offset + hi - lo]}
        offset += hi - lo
    text = json.dumps(order).encode()
    (tmp_path / "r.safetensors").write_bytes(struct.pack("<Q", len(text)) + text + b"".join(blobs))
    assert list(peft.header(tmp_path / "r.safetensors")[0]) == names
    assert peft.digest(tmp_path / "r.safetensors") == a["tensor_sha256"]


def test_save_swaps_the_folder_whole_or_leaves_the_old_one(tmp_path):
    out = tmp_path / "peft"
    first = peft.save(tensors(0), {"r": 4, "peft_type": "LORA"}, out, expected_tensors=4)
    assert sorted(first) == ["dtypes", "max_abs_delta_from_fp32", "out_dir", "safetensors_path", "sha256",
                             "size_bytes", "tensor_count", "tensor_sha256"]
    assert first["dtypes"] == {"BF16": 4}
    assert (out / peft.CONFIG_FILE).read_text(encoding="utf-8") == '{\n  "peft_type": "LORA",\n  "r": 4\n}\n'
    with pytest.raises(ValueError, match="4 tensors, 6 expected"):
        peft.save(tensors(1), {"r": 4}, out, expected_tensors=6)
    assert peft.digest(out / peft.WEIGHTS_FILE) == first["tensor_sha256"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["peft"]  # nothing left beside it
    second = peft.save(tensors(1), {"r": 4}, out)
    assert second["tensor_sha256"] != first["tensor_sha256"] and sorted(p.name for p in tmp_path.iterdir()) == ["peft"]


def test_save_over_a_folder_exchanges_it_in_one_step_where_it_can_and_else_by_two_renames(tmp_path, monkeypatch):
    """Over a folder already there, the new one goes in by one exchange on Linux and macOS, so a reader of `out_dir`
    always finds a whole folder: the old one is never renamed away on its own. Where no exchange is possible, two
    renames leave the same result, and nothing beside it either way."""
    if not sys.platform.startswith(("linux", "darwin")):
        pytest.skip("an exchange of two paths in one step is a Linux or macOS call")
    out = tmp_path / "peft"
    peft.save(tensors(0), {"r": 4}, out)
    moved, replace = [], os.replace
    monkeypatch.setattr(os, "replace", lambda a, b: (moved.append(Path(a)), replace(a, b))[1])
    second = peft.save(tensors(1), {"r": 4}, out)
    assert out not in moved and peft.digest(out / peft.WEIGHTS_FILE) == second["tensor_sha256"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["peft"]
    monkeypatch.setattr(peft, "_exchange", lambda a, b: False)  # a file system without the call
    third = peft.save(tensors(2), {"r": 4}, out)
    assert out in moved and peft.digest(out / peft.WEIGHTS_FILE) == third["tensor_sha256"] != second["tensor_sha256"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["peft"]


def test_names_swap_a_prefix_and_refuse_a_name_outside_it():
    name = "base_model.model.model.layers.3.self_attn.q_proj.lora_A.weight"
    served = NAMES.served(name)
    assert served == "base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_A.weight"
    assert NAMES.trained(served) == name and peft.Names().served(name) == name
    with pytest.raises(ValueError, match="no counterpart"):
        NAMES.served("base_model.model.lm_head.lora_A.weight")
    with pytest.raises(ValueError, match="no counterpart"):
        NAMES.trained(name)


@pytest.fixture
def adapter(tmp_path):
    ck.save(km.build(tiny_config(), seed=0), tmp_path / "base", precision="fp32")
    model, manifest = ck.load(tmp_path / "base")
    torch.manual_seed(1)
    ka.LoRA(TARGETS, rank=4, alpha=8.0).apply(model)
    with torch.no_grad():
        for module in ka.adapted_modules(model).values():
            module.lora_B.weight.normal_(0, 0.2)
    ka.save(model, tmp_path / "adapter", base_manifest=manifest, precision="fp32", step=7)
    return tmp_path / "adapter"


def fresh(tmp_path, rank=4, alpha=8.0):  # the tiny model: 3 linear-attention layers and 1 full: 5 modules
    model, _ = ck.load(tmp_path / "base")
    ka.LoRA(TARGETS, rank=rank, alpha=alpha).apply(model)
    return model


def test_an_adapter_goes_out_under_the_servers_names_and_comes_back(adapter, tmp_path):
    template = {"peft_type": "LORA", "r": 64, "lora_alpha": 128, "target_modules": "the server's pattern"}
    out = peft.export(adapter, tmp_path / "served", names=NAMES, template=template, dtype="fp32",
                      targets=r"model\.language_model\.layers\.\d+\.(self_attn\.(q|v)_proj|linear_attn\.in_proj_qkv)",
                      metadata={"run": "x"})
    assert out["modules"] == 5 and (out["rank"], out["alpha"]) == (4, 8.0) and out["dtypes"] == {"F32": 5 * 2}
    config = json.loads((tmp_path / "served" / peft.CONFIG_FILE).read_text(encoding="utf-8"))
    assert config == {**template, "r": 4, "lora_alpha": 8.0}
    assert peft.header(tmp_path / "served" / peft.WEIGHTS_FILE)[0]["__metadata__"] == {
        "format": "pt", "adapter_step": "7", "run": "x"}
    assert peft.same(tmp_path / "served", adapter, names=NAMES)["exact"]
    model = fresh(tmp_path)
    record = peft.load(model, tmp_path / "served", names=NAMES)
    assert record == {"peft": str(tmp_path / "served"), "tensors": 10, "rank": 4, "alpha": 8.0, "dtypes": ["float32"]}
    _, stored = ka.verify(adapter)
    live = ka.adapter_state(model)
    assert all(torch.equal(live[n.removeprefix(ka.PEFT_PREFIX)], t) for n, t in stored.items())


def test_a_bf16_folder_is_the_adapter_rounded_once(adapter, tmp_path):
    peft.export(adapter, tmp_path / "served")
    assert not peft.same(tmp_path / "served", adapter)["exact"]  # fp32 adapter, bf16 folder: rounded
    stored = load_file(str(tmp_path / "served" / peft.WEIGHTS_FILE))
    _, ours = ka.verify(adapter)
    assert all(torch.equal(stored[n], t.bfloat16()) for n, t in ours.items())
    assert json.loads((tmp_path / "served" / peft.CONFIG_FILE).read_text(encoding="utf-8")) == json.loads(
        (adapter / ka.CONFIG_FILE).read_text(encoding="utf-8"))  # no template: the adapter's own config


def test_what_does_not_fit_is_refused_before_anything_is_copied(adapter, tmp_path):
    peft.export(adapter, tmp_path / "served", names=NAMES)
    with pytest.raises(ValueError, match="outside the target pattern"):
        peft.export(adapter, tmp_path / "x", names=NAMES, targets=r".*q_proj")
    with pytest.raises(ValueError, match="names differ from those expected"):
        peft.export(adapter, tmp_path / "x", expected={"nothing"})
    assert not (tmp_path / "x").exists()
    model = fresh(tmp_path, rank=8, alpha=16.0)
    before = {n: t.clone() for n, t in ka.adapter_state(model).items()}
    with pytest.raises(ValueError, match="rank/alpha"):
        peft.load(model, tmp_path / "served", names=NAMES)
    model = fresh(tmp_path)
    before = {n: t.clone() for n, t in ka.adapter_state(model).items()}
    with pytest.raises(ValueError, match="tensors differ from the live adapter's"):
        peft.load(model, tmp_path / "served")  # the server's names, read as kilearn's
    from safetensors.torch import load_file, save_file
    whole = load_file(str(tmp_path / "served" / peft.WEIGHTS_FILE))
    dropped = sorted(whole)[0].rsplit(".lora_", 1)[0]  # one module, both its A and B
    (tmp_path / "short").mkdir()
    config_text = (tmp_path / "served" / peft.CONFIG_FILE).read_text(encoding="utf-8")
    (tmp_path / "short" / peft.CONFIG_FILE).write_text(config_text, encoding="utf-8")
    save_file({n: t for n, t in whole.items() if not n.startswith(dropped + ".")},
              str(tmp_path / "short" / peft.WEIGHTS_FILE))
    with pytest.raises(ValueError, match="tensors differ from the live adapter's: missing"):
        peft.load(model, tmp_path / "short", names=NAMES)
    config = json.loads((tmp_path / "served" / peft.CONFIG_FILE).read_text(encoding="utf-8"))
    for change, match in (({"use_dora": True}, "plain LoRA"), ({"rank_pattern": {"q": 8}}, "per-module")):
        (tmp_path / "served" / peft.CONFIG_FILE).write_text(json.dumps({**config, **change}), encoding="utf-8")
        with pytest.raises(ValueError, match=match):
            peft.load(model, tmp_path / "served", names=NAMES)
    assert all(torch.equal(t, before[n]) for n, t in ka.adapter_state(model).items())
    (tmp_path / "served" / peft.CONFIG_FILE).write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="no adapter"):
        peft.load(ck.load(tmp_path / "base")[0], tmp_path / "served", names=NAMES)


def test_load_refuses_a_folder_whose_tensors_are_narrower_than_its_config_says(adapter, tmp_path):
    """A folder whose config says r=4 and whose tensors are rank 1 is refused before anything is copied: copy_ would
    broadcast the one row (or column) into all four, and the live adapter would load a different adapter silently."""
    from safetensors.torch import save_file

    peft.export(adapter, tmp_path / "served", names=NAMES)
    model = fresh(tmp_path)
    before = {n: t.clone() for n, t in ka.adapter_state(model).items()}
    whole = load_file(str(tmp_path / "served" / peft.WEIGHTS_FILE))
    (tmp_path / "rank1").mkdir()
    config_text = (tmp_path / "served" / peft.CONFIG_FILE).read_text(encoding="utf-8")
    (tmp_path / "rank1" / peft.CONFIG_FILE).write_text(config_text, encoding="utf-8")
    save_file({n: (t[:1] if ".lora_A." in n else t[:, :1]).contiguous() for n, t in whole.items()},
              str(tmp_path / "rank1" / peft.WEIGHTS_FILE))
    with pytest.raises(ValueError, match="shape"):
        peft.load(model, tmp_path / "rank1", names=NAMES)
    assert all(torch.equal(t, before[n]) for n, t in ka.adapter_state(model).items())
    peft.load(model, tmp_path / "served", names=NAMES)  # negative control: the folder at its own rank loads


def test_export_refuses_an_adapter_with_per_module_ranks(tmp_path):
    """One `r` in the config cannot describe tensors of several ranks: a PEFT loader would read them at the wrong
    scale, or refuse them, so export refuses first and writes nothing."""
    ck.save(km.build(tiny_config(), seed=0), tmp_path / "base", precision="fp32")
    model, manifest = ck.load(tmp_path / "base")
    ka.LoRA(TARGETS, rank=4, alpha=8.0, overrides=(ka.Override("layers.0.*", 8, 16.0),)).apply(model)
    ka.save(model, tmp_path / "mixed", base_manifest=manifest, precision="fp32")
    with pytest.raises(ValueError, match="per-module ranks"):
        peft.export(tmp_path / "mixed", tmp_path / "served")
    assert not (tmp_path / "served").exists()
    model, _ = ck.load(tmp_path / "base")  # negative control: the same adapter at one rank goes out
    ka.LoRA(TARGETS, rank=4, alpha=8.0).apply(model)
    ka.save(model, tmp_path / "plain", base_manifest=manifest, precision="fp32")
    assert peft.export(tmp_path / "plain", tmp_path / "served")["rank"] == 4


def peft_folders(tmp_path, n=3, near=1e-2):
    """`n` PEFT folders of one run: each the last moved a little."""
    out, state = [], tensors(0)
    g = torch.Generator().manual_seed(9)
    for i in range(n):
        state = {k: v + near * torch.randn(v.shape, generator=g) for k, v in state.items()}
        peft.save(state, {"peft_type": "LORA", "r": 4, "lora_alpha": 8, "target_modules": ["q_proj"]},
                  tmp_path / f"p{i}")
        out.append(tmp_path / f"p{i}")
    return out


def test_a_soup_of_folders_averages_each_factor_in_fp32_and_rounds_once(tmp_path):
    folders = peft_folders(tmp_path)
    got = peft.soup(folders, (0.5, 0.35, 0.15), tmp_path / "soup", metadata={"run": "r"})
    parts = [load_file(str(f / peft.WEIGHTS_FILE)) for f in folders]
    stored = load_file(str(tmp_path / "soup" / peft.WEIGHTS_FILE))
    for n, t in stored.items():
        want = parts[0][n].float() * 0.5
        want.add_(parts[1][n].float(), alpha=0.35)
        want.add_(parts[2][n].float(), alpha=0.15)
        assert torch.equal(t, want.bfloat16())
    record = json.loads((tmp_path / "soup" / peft.SOUP_FILE).read_text(encoding="utf-8"))
    assert record["weights"] == [0.5, 0.35, 0.15] and record["tensor_sha256"] == got["tensor_sha256"]
    assert [s["tensor_sha256"] for s in record["sources"]] == [peft.digest(f / peft.WEIGHTS_FILE) for f in folders]
    assert json.loads((tmp_path / "soup" / peft.CONFIG_FILE).read_text(encoding="utf-8"))["r"] == 4


def test_what_cannot_be_souped_is_refused(tmp_path):
    folders = peft_folders(tmp_path)
    for weights, match in (((0.5, 0.5), "one weight each"), ((0.5, 0.3, 0.1), "sum to 1"),
                           ((0.5, 0.6, -0.1), "positive")):
        with pytest.raises(ValueError, match=match):
            peft.soup(folders, weights, tmp_path / "x")
    with pytest.raises(ValueError, match="appears twice"):
        peft.soup([folders[0], folders[0]], (0.5, 0.5), tmp_path / "x")
    config = json.loads((folders[1] / peft.CONFIG_FILE).read_text(encoding="utf-8"))
    (folders[1] / peft.CONFIG_FILE).write_text(json.dumps({**config, "r": 8}), encoding="utf-8")
    with pytest.raises(ValueError, match=r"\['r'\] differ"):
        peft.soup(folders, (0.5, 0.35, 0.15), tmp_path / "x")
    assert not (tmp_path / "x").exists()
