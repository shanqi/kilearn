"""The packed export of a two-bit model: for each two-bit linear its codes, its FP16 scales and its signs, every
other tensor as it is, and a manifest that says how to read them (schema `kiln.w2-packed/1`).

    <directory>/
      config.json            the Hugging Face configuration
      packed.safetensors     <linear>.weight.w2_codes   uint32  [out, width/16], or width/8 at four bits
                             <linear>.weight.w2_scales  float16 [out, width/group]
                             <linear>.w2_signs, or w2_signs.<width> when the basis shares them: uint8 [width/8]
                             every other tensor under its Hugging Face name
      kiln_w2_packed.json    written last: the codec, each linear's shapes and tensor names, hashes

A weight is `scale × level`, taken in fp32: exact, an FP16 number times a small integer. That is the weight the
training forward multiplied by (`W2Linear.hard_weight`), so nothing is decided at export: the codes and scales are
the forward's own. The weight is stored in the basis it was trained in. Under a transform the input of the linear
is rotated before the product — multiplied by the signs, then by a normalized Hadamard matrix block by block — and
the signs are part of the export.

Under a contract that holds the vocabulary tables on the sixteen-level grid they are packed the same way, four
bits a weight, unrotated: the output head as a linear, the input embedding as a table of rows. Where the model ties
them there is one table, stored once under the head's name, and the manifest names the embedding that reads it.

`save` reads back what it wrote before the directory exists under its name: every linear decoded from the file must
be the model's hard weight to the bit, and every other tensor the model's. `load` builds the model with its codes
held, to score or to check; it is not a state a run resumes from (the latent weights are not in it).
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Mapping

import torch
from safetensors.torch import load_file, save_file
from torch import nn

from kilearn import checkpoint as ck
from kilearn import manifest as mf
from kilearn import model as km
from kilearn import onboard
from kilearn import params as kp
from kilearn import w2
from kilearn.w2 import vq

__all__ = ["load", "save"]


SCHEMA = "kiln.w2-packed/1"
MANIFEST_FILE, WEIGHTS_FILE = "kiln_w2_packed.json", "packed.safetensors"


def codec(scheme: w2.Scheme) -> dict:
    """How the payloads of a scheme are read. `load` accepts a manifest only if this is exactly what it states."""
    grid = w2.GRIDS[scheme.grid]
    return {
        "grid": grid.name, "bits": grid.bits, "levels": [int(v) for v in w2._value(torch.arange(grid.codes), grid)],
        "group": grid.group, "group_axis": "input",
        "weight_layout": "[out, padded input]; the columns past the input width multiply zero padding",
        "codes": f"uint32 little-endian, {32 // grid.bits} codes a word, the earliest weight in the lowest bits",
        "scales": "float16, one a group; a weight is scale × level in fp32; a group with scale 0 is all zero",
        "ties": "to the upper level",
        "transform": scheme.transform, "block": scheme.block,
        "rotation": None if scheme.block is None else
        "the padded input times the signs, then times a normalized natural-order Hadamard matrix, block by block",
        "signs": None if scheme.block is None else "one bit a coordinate, low bit first, 0 plus and 1 minus",
        "shared_signs": scheme.shared_signs,
    }


def _words(ids: torch.Tensor, bits: int) -> torch.Tensor:
    """[out, width] codes → [out, width·bits/32] uint32: 32/bits codes a word, the earliest in the lowest bits. At
    two bits these are `w2.pack_codes`'s words."""
    per = 32 // bits
    return (ids.to(torch.int64).unflatten(1, (-1, per)) << (bits * torch.arange(per))).sum(-1).to(torch.uint32).contiguous()


def _ids(words: torch.Tensor, bits: int) -> torch.Tensor:
    """`_words` read back: [out, width] codes, uint8."""
    per = 32 // bits
    return ((words.to(torch.int64)[..., None] >> (bits * torch.arange(per))) & ((1 << bits) - 1)).flatten(1).to(torch.uint8)


def _pack(module: w2.W2Linear) -> tuple[torch.Tensor, torch.Tensor]:
    codes = _words(module.codes().detach().cpu(), module.grid.bits)
    return codes, module.scales().detach().cpu().to(torch.float16).contiguous()


def _decode(codes: torch.Tensor, scales: torch.Tensor, grid: w2.Grid) -> torch.Tensor:
    """[out, width] fp32 from the stored words and scales."""
    return w2.dequantize(_ids(codes, grid.bits).unflatten(1, (-1, grid.group)), scales, grid).flatten(1)


def _sign_name(site: str, module: w2.W2Linear) -> str | None:
    if module.block is None:
        return None
    return f"w2_signs.{module.width}" if module.scheme.shared_signs else f"{site}.w2_signs"


_LEAVES = ("w2_rho", "w2_init_scale", "w2_signs", "w2_codes", "w2_frozen_scale")


def _on_grid(model: nn.Module) -> dict[str, w2.W2Linear]:
    return {**w2.linears(model), **w2.tables(model)}


def _rest(model: nn.Module, sites: Mapping[str, w2.W2Linear]) -> dict[str, torch.Tensor]:
    """The stored tensors that belong to nothing on a grid. A tied table's master is stored under the embedding's
    name, so a master is recognised by being one, not by what it is called."""
    masters = {module.weight.data_ptr() for module in sites.values()}
    leaves = {f"{site}.{leaf}" for site in sites for leaf in _LEAVES}
    return {n: t for n, t in km.stored_state(model).items() if n not in leaves and t.data_ptr() not in masters}


def _tied(model: nn.Module) -> dict | None:
    for name, module in model.named_modules():
        if isinstance(module, w2.TiedEmbedding):
            return {"embedding": name, "head": next(n for n, m in w2.tables(model).items() if m is module._head)}
    return None


@torch.no_grad()
def save(model: nn.Module, out_dir: str | Path, *, precision: str, student: Mapping | None = None) -> dict:
    """Write `model`, a two-bit model on `precision`'s scheme, as a packed export; return its manifest.
    `student` is the manifest of the checkpoint it was loaded from, recorded as where the export came from."""
    contract = kp.contract(precision)
    if contract.w2 is None or contract.compute is not None:
        raise ValueError(f"a packed export is read under an fp32 two-bit contract, the exact weight; got {precision!r}")
    kp.assert_realized(model, precision)
    if w2.sign_latent_names(model):
        raise ValueError("the model's signs are training: a packed export stores signs, not latents (w2.fix_signs)")
    if w2.offset_names(model):
        raise ValueError(f"a packed export has no place for a group's offset, and {precision!r} is a grid with them: "
                         "the format is not decided")
    turned = sorted(site for site, module in w2.linears(model).items() if module.angles() is not None)
    if turned:
        raise ValueError(f"a packed export's rotation is the Hadamard matrix, and {len(turned)} linears rotate by "
                         f"trained or stored angles (first: {turned[0]}): the format has no place for them")
    held = sorted(vq.frozen(model))
    if held:
        raise ValueError(f"a packed export has no place for a frozen-code grid, and {len(held)} parameters are on one "
                         f"(first: {held[0]}): the format is not decided")
    sites = _on_grid(model)
    tensors, linears, exceptions = {}, {}, {}
    for site, module in sites.items():
        codes, scales = _pack(module)
        names = {"codes": f"{site}.weight.w2_codes", "scales": f"{site}.weight.w2_scales",
                 "signs": _sign_name(site, module), "bias": None if module.bias is None else f"{site}.bias"}
        tensors[names["codes"]], tensors[names["scales"]] = codes, scales
        if names["signs"] is not None:
            packed = torch.tensor(list(w2.pack_signs(module.w2_signs.cpu())), dtype=torch.uint8)
            if not torch.equal(tensors.setdefault(names["signs"], packed), packed):
                raise ValueError(f"{site} reads an input of width {module.width} with other signs than its siblings")
        linears[site] = {"out_features": module.out_features, "in_features": module.in_features,
                         "width": module.width, "block": module.block, "table": module.table, **names}
    for name, value in _rest(model, sites).items():
        value = value.detach().cpu().contiguous()
        if value.is_floating_point():  # 16 bits where that loses nothing, as a 16-bit release's own tensors
            narrow = value.to(torch.bfloat16)
            lossless = torch.equal(narrow.to(value.dtype), value)
            exceptions[name] = {"stored": "bfloat16" if lossless else str(value.dtype).removeprefix("torch."),
                                "loads_as": str(value.dtype).removeprefix("torch.")}
            value = narrow if lossless else value
        tensors[name] = value

    def write(tmp: Path) -> dict:
        save_file(tensors, str(tmp / WEIGHTS_FILE))
        saved_config = copy.deepcopy(model.config)
        saved_config.architectures = [type(model).__name__]
        saved_config.save_pretrained(tmp)
        written, held = load_file(str(tmp / WEIGHTS_FILE)), km.stored_state(model)
        for site, entry in linears.items():  # the reload check, on the bytes that were written
            if not torch.equal(_decode(written[entry["codes"]], written[entry["scales"]], sites[site].grid),
                               sites[site].fast_weight().cpu()):
                raise ValueError(f"{site}: the written codes and scales do not decode to the model's hard weight")
        for name, how in exceptions.items():
            if not torch.equal(written[name].to(getattr(torch, how["loads_as"])), held[name].cpu()):
                raise ValueError(f"{name}: the written tensor is not the model's")
        manifest = {
            "schema": SCHEMA, "architecture": type(model).__name__, "precision": precision,
            "model_config_sha256": km.config_sha256(model.config), "codec": codec(contract.w2),
            "table_codec": None if contract.tables is None else codec(contract.tables), "tied_embedding": _tied(model),
            "student": None if student is None else {"digest": student["digest"], "precision": student["precision"]},
            "linears": linears, "exceptions": exceptions, "tensors": mf.tensor_entries(written),
            "files": {name: mf.file_entry(tmp / name) for name in ("config.json", WEIGHTS_FILE)},
            "code_sha256": mf.code_sha256(),
        }
        return {**manifest, "digest": mf.digest(manifest)}

    return ck.write_atomically(out_dir, write, manifest_file=MANIFEST_FILE)


def read_manifest(directory: str | Path) -> dict:
    manifest = json.loads((Path(directory) / MANIFEST_FILE).read_text(encoding="utf-8"))
    if manifest.get("schema") != SCHEMA:
        raise ValueError(f"unknown packed export schema {manifest.get('schema')!r}; this reads {SCHEMA}")
    if mf.digest(manifest) != manifest.get("digest"):
        raise ValueError("the packed manifest does not match its own digest")
    return manifest


@torch.no_grad()
def load(directory: str | Path) -> tuple[nn.Module, dict]:
    """The model a packed export holds, its codes held (frozen two-bit linears and tables), and the manifest. The
    payload is checked tensor by tensor against the manifest, and the manifest's codecs against this code's for
    the contract it names: an unknown transform, grid or layout is refused, not guessed."""
    directory = Path(directory)
    manifest = read_manifest(directory)
    mf.verify_files(directory, {"config.json": manifest["files"]["config.json"]})  # the payload: tensor by tensor, below
    precision = manifest["precision"]
    contract = kp.contract(precision)
    table_codec = None if contract.tables is None else codec(contract.tables)
    if (contract.w2 is None or contract.compute is not None or manifest["table_codec"] != table_codec
            or manifest["codec"] != codec(contract.w2)):
        raise ValueError(f"the packed export's codec is not the one {precision!r} reads: "
                         f"{manifest['codec']!r}, tables {manifest['table_codec']!r}")
    tensors = load_file(str(directory / WEIGHTS_FILE))
    mismatches = mf.diff_tensors(manifest["tensors"], mf.tensor_entries(tensors))
    if mismatches:
        raise km.StrictLoadError(mismatches)
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    model = km.build(config, init=False)
    if type(model).__name__ != manifest["architecture"] or km.config_sha256(model.config) != manifest["model_config_sha256"]:
        raise km.StrictLoadError([mf.Mismatch("field", "model")])
    linears = manifest["linears"]
    if contract.tables is not None:
        embedding, head = onboard.tables(model, precision)
        w2.rebuild_tables(model, embedding, head, contract.tables, frozen=(embedding, head))
    w2.rebuild(model, sorted(n for n, e in linears.items() if not e["table"]), contract.w2,
               frozen=sorted(n for n, e in linears.items() if not e["table"]))
    sites, used = _on_grid(model), set()
    if (set(sites) != set(linears) or manifest["tied_embedding"] != _tied(model)
            or any(sites[n].table != e["table"] for n, e in linears.items())):
        raise km.StrictLoadError([mf.Mismatch("field", "linears")])
    for site, entry in linears.items():
        module, grid = sites[site], sites[site].grid
        shape = (module.out_features, module.in_features, module.width, module.block)
        codes, scales = tensors[entry["codes"]], tensors[entry["scales"]]
        if (shape != tuple(entry[k] for k in ("out_features", "in_features", "width", "block"))
                or tuple(codes.shape) != (module.out_features, module.width * grid.bits // 32) or codes.dtype != torch.uint32
                or tuple(scales.shape) != (module.out_features, module.width // grid.group)
                or scales.dtype != torch.float16 or (entry["signs"] is None) != (module.block is None)
                or (entry["bias"] is None) != (module.bias is None)):
            raise km.StrictLoadError([mf.Mismatch("shape", site)])
        if not bool((torch.isfinite(scales) & (scales >= 0)).all()):
            raise ValueError(f"{site}: expected finite, nonnegative scales")
        ids, scale = _ids(codes, grid.bits), scales.to(torch.float32)
        if bool((ids >= grid.codes).any()):
            raise ValueError(f"{site}: a code outside the grid's {grid.codes} levels")
        module.w2_codes.copy_(ids)
        module.w2_init_scale.copy_(scale)
        module.w2_frozen_scale.copy_(scale)
        module.weight.copy_(w2.dequantize(ids.unflatten(1, (-1, grid.group)), scales, grid).flatten(1))
        if entry["signs"] is not None:
            module.w2_signs.copy_(w2.unpack_signs(bytes(tensors[entry["signs"]].tolist()), module.width))
        used.update(n for n in (entry["codes"], entry["scales"], entry["signs"]) if n is not None)
    rest = _rest(model, sites)
    stored = {n: t for n, t in tensors.items() if n not in used}
    if set(rest) != set(stored) or set(rest) != set(manifest["exceptions"]) | {n for n in rest if not rest[n].is_floating_point()}:
        raise km.StrictLoadError([mf.Mismatch("missing" if n in rest else "unexpected", n)
                                  for n in sorted(set(rest) ^ set(stored))] or [mf.Mismatch("field", "exceptions")])
    for name, target in rest.items():
        if target.shape != stored[name].shape:
            raise km.StrictLoadError([mf.Mismatch("shape", name)])
        target.copy_(stored[name].to(target.dtype))
    kp.assert_realized(model, precision)
    return model, manifest
