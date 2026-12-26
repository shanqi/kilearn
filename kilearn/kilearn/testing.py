"""Deterministic tiny-model helpers shared by tests and the onboarding CLI, and the seams through which tests change
kilearn's hooks and registries."""

import contextlib
import struct
import sys
import threading
from pathlib import Path

import torch
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

from kilearn import loop
from kilearn import model as km
from kilearn import onboard
from kilearn import params as kp
from kilearn import w2

__all__ = ["WORD_LEVEL_WORDS", "finish_shared", "isolated_contracts", "isolated_onboarding", "kilearn_records",
           "patched", "restored", "tiny_config", "two_bit_start", "word_level_tokenizer", "write_ternary_gguf"]


VOCAB = 256


def tiny_config() -> Qwen3_5TextConfig:
    return Qwen3_5TextConfig(
        vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=4,
    )


def sequences(n: int = 64, seed: int = 1, lo: int = 8, hi: int = 17) -> list[list[int]]:
    g = torch.Generator().manual_seed(seed)
    lengths = torch.randint(lo, hi, (n,), generator=g)
    return [torch.randint(0, VOCAB, (int(k),), generator=g).tolist() for k in lengths]


WORD_LEVEL_WORDS = "hello there friend how are you today fine thanks <s> </s> <eot> user assistant system : what is known".split()
# Separators that are tokens of their own under whitespace splitting: an end of turn must end on a token edge. The
# generation prompt opens an assistant turn exactly as a rendered one opens, so serving sends what training trained after.
WORD_LEVEL_TEMPLATE = ("{% for m in messages %}{% if not loop.first %} {% endif %}<s> {{ m['role'] }} {{ m['content'] }} <eot>"
                       "{% endfor %}{% if add_generation_prompt %} <s> assistant{% endif %}")


def word_level_tokenizer(out_dir, template: str | None = WORD_LEVEL_TEMPLATE, words=WORD_LEVEL_WORDS):
    """A deliberately worse tokenizer for negative controls: whitespace words, an unknown token, no byte fallback.
    Writes a tokenizer directory in the HF layout and returns it. The real tokenizers are test fixtures
    (kilearn/tests/fixtures/tokenizers), not package data."""
    import json
    from pathlib import Path

    from tokenizers import Tokenizer, models, pre_tokenizers

    tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate([*words, "[UNK]"])}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tok.save(str(out / "tokenizer.json"))
    config = {"tokenizer_class": "PreTrainedTokenizerFast", "unk_token": "[UNK]", "eos_token": "</s>", "model_max_length": 4096}
    if template is not None:
        config["chat_template"] = template
    (out / "tokenizer_config.json").write_text(json.dumps(config), encoding="utf-8")
    return out


# --- a published ternary GGUF, written the way its converter documents (tests of kilearn/gguf/ternary.py and the pilot) ----

Q2_0, PQ2_0, F32 = 42, 142, 0  # ggml tensor types
TO_GGUF = {
    "input_layernorm.weight": "attn_norm.weight", "post_attention_layernorm.weight": "post_attention_norm.weight",
    "mlp.gate_proj.weight": "ffn_gate.weight", "mlp.up_proj.weight": "ffn_up.weight", "mlp.down_proj.weight": "ffn_down.weight",
    "self_attn.q_proj.weight": "attn_q.weight", "self_attn.k_proj.weight": "attn_k.weight",
    "self_attn.v_proj.weight": "attn_v.weight", "self_attn.o_proj.weight": "attn_output.weight",
    "self_attn.q_norm.weight": "attn_q_norm.weight", "self_attn.k_norm.weight": "attn_k_norm.weight",
    "linear_attn.in_proj_qkv.weight": "attn_qkv.weight", "linear_attn.in_proj_z.weight": "attn_gate.weight",
    "linear_attn.in_proj_b.weight": "ssm_beta.weight", "linear_attn.in_proj_a.weight": "ssm_alpha.weight",
    "linear_attn.out_proj.weight": "ssm_out.weight", "linear_attn.conv1d.weight": "ssm_conv1d.weight",
    "linear_attn.norm.weight": "ssm_norm.weight", "linear_attn.dt_bias": "ssm_dt.bias", "linear_attn.A_log": "ssm_a",
}
FOLDED = ("gate_proj", "up_proj", "down_proj", "q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z",
          "out_proj", "lm_head")




def _tile(tensor, dim, keys, per_key, head):
    """llama.cpp's _reorder_v_heads: value heads from grouped [keys, per_key, head] to tiled, along `dim`."""
    shape = list(tensor.shape)
    grouped = tensor.reshape(*shape[:dim], keys, per_key, head, *shape[dim + 1:])
    order = list(range(grouped.ndim))
    order[dim], order[dim + 1] = order[dim + 1], order[dim]
    return grouped.permute(*order).contiguous().reshape(shape)


def _as_llama_cpp(name, value, config, *, tile=True):
    """The converter's change to one Hugging Face tensor's values, before any fold."""
    keys, values = config.linear_num_key_heads, config.linear_num_value_heads
    per_key, fixed = values // keys, 2 * keys * config.linear_key_head_dim
    if name.endswith(".A_log"):
        value = -torch.exp(value)
    elif "conv1d" in name:
        value = value.squeeze()
    elif name.endswith("norm.weight") and not name.endswith("linear_attn.norm.weight"):
        value = value + 1
    if "linear_attn." in name and tile:
        if ".in_proj_qkv." in name or "conv1d" in name:
            value = torch.cat([value[:fixed], _tile(value[fixed:], 0, keys, per_key, config.linear_value_head_dim)])
        elif ".in_proj_z." in name:
            value = _tile(value, 0, keys, per_key, config.linear_value_head_dim)
        elif ".in_proj_b." in name or ".in_proj_a." in name:
            value = _tile(value, 0, keys, per_key, 1)
        elif name.endswith((".A_log", ".dt_bias")):
            value = _tile(value[:, None], 0, keys, per_key, 1)[:, 0]
    return value  # a folded out_proj keeps its value heads grouped (gdn_v_grouped)


def _ternary_blocks(codes, scales, kind, scale_first=True, low_first=True):
    """Ternary codes [out, in] and scales [out, in/128] as the bytes of type 42 (64 per block) or 142 (128)."""
    out, width = codes.shape
    shifts = torch.tensor([0, 2, 4, 6] if low_first else [6, 4, 2, 0])
    packed = (codes.long().reshape(out, width // 4, 4) << shifts).sum(-1).to(torch.uint8)
    per = 64 if kind == Q2_0 else 128
    packed = packed.reshape(out, width // per, per // 4)
    halves = scales.repeat_interleave(128 // per, dim=1).contiguous().view(torch.uint8).reshape(out, width // per, 2)
    return torch.cat([halves, packed] if scale_first else [packed, halves], dim=-1).contiguous().numpy().tobytes()


def _string(text):
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def write_ternary_gguf(path, source, *, block=128, kind=Q2_0, scale_first=True, low_first=True, tile=True, flip_signs=False,
           with_head=True, extra=None, bad_code=False, grouped=True):
    """A GGUF file of `source` — a Qwen3.5 model whose large matrices have input widths that are multiples of
    128 — as llama.cpp's converter and the Hadamard fold would write it: ternary, folded in blocks of `block`.
    Returns the signs by width. The keyword arguments write a file that is wrong in one way, for negative controls."""
    config = source.config
    signs = {128: w2.seeded_signs(128, 1), 256: w2.seeded_signs(256, 2)}
    tensors, folded = {}, []
    for hf, value in km.stored_state(source).items():
        value = value.detach().clone()
        if hf == "lm_head.weight" and not with_head:
            continue
        name = {"model.embed_tokens.weight": "token_embd.weight", "model.norm.weight": "output_norm.weight",
                "lm_head.weight": "output.weight"}.get(hf)
        if name is None:
            _, _, index, leaf = hf.split(".", 3)
            name = f"blk.{index}.{TO_GGUF[leaf]}"
        value = _as_llama_cpp(hf, value, config, tile=tile)
        is_folded = any(f"{part}.weight" in hf for part in FOLDED)
        if is_folded or name == "token_embd.weight":
            width = value.shape[1]
            rotated = w2.signed_fwht(value, signs.setdefault(width, w2.seeded_signs(width, width)), block)
            groups = rotated.unflatten(1, (-1, 128))
            scales = w2.fit_scales(groups.flatten(0, 1), grid=w2.T128).unflatten(0, (value.shape[0], -1))
            codes = w2.quantize(groups, scales, w2.T128).flatten(1)
            if bad_code and name == "blk.0.ffn_up.weight":
                codes[0, 0] = 3
            tensors[name] = (list(value.shape), kind, _ternary_blocks(codes, scales, kind, scale_first, low_first))
            if is_folded:
                folded.append(name)
        else:
            tensors[name] = (list(value.shape), F32, value.float().contiguous().numpy().tobytes())
    tensors.update(extra or {})
    written = {w: (-s if flip_signs else s) for w, s in signs.items()}
    array = lambda element, items, pack: struct.pack("<IIQ", 9, element, len(items)) + b"".join(pack(i) for i in items)
    meta = {
        "general.architecture": struct.pack("<I", 8) + _string("qwen35"),
        "general.alignment": struct.pack("<II", 4, 32),
        "tokenizer.ggml.tokens": array(8, ["a", "bb", "ccc"], _string),
        "prism.hadamard.version": struct.pack("<II", 4, 1),
        "prism.hadamard.block_size": struct.pack("<II", 4, block),
        "prism.hadamard.transform": struct.pack("<I", 8) + _string("normalized-sylvester-walsh-hadamard"),
        "prism.hadamard.axis": struct.pack("<I", 8) + _string("input-last-dimension"),
        "prism.hadamard.sign_mode": struct.pack("<I", 8) + _string("explicit"),
        "prism.hadamard.sign_widths": array(5, sorted(written), lambda v: struct.pack("<i", v)),
        "prism.hadamard.sign_values": array(5, torch.cat([written[w] for w in sorted(written)]).tolist(), lambda v: struct.pack("<i", v)),
        "prism.hadamard.weight_names": array(8, folded, _string),
        "prism.hadamard.inverse_weight_names": array(8, ["token_embd.weight"], _string),
        "prism.hadamard.gdn_v_grouped": struct.pack("<I?", 7, grouped),
    }
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta)) + b"".join(_string(k) + v for k, v in meta.items())
    infos, data = b"", b""
    for name, (shape, kind_, payload) in tensors.items():
        infos += _string(name) + struct.pack("<I", len(shape)) + struct.pack(f"<{len(shape)}Q", *reversed(shape))
        infos += struct.pack("<IQ", kind_, len(data))
        data += payload + b"\0" * (-len(payload) % 32)
    head += infos
    path.write_bytes(head + b"\0" * (-len(head) % 32) + data)
    return signs


def ranks(command, ranks: int = 2, timeout: float = 600, tries: int = 3) -> list[tuple[int, str, str]]:
    """Start `command` (an argv list, the same for every rank) once per rank of a mesh on this machine, as a launcher
    would, and wait for all of them: (return code, stdout, stderr) a rank. Each rank writes to its own files, so
    none waits on a full pipe. A rank that fails alone leaves the others waiting for it: they get a little time, not
    the whole timeout. The port is free when it is picked and can be taken before rank 0 listens on it: a run that
    failed on that is started again on another."""
    import os
    import socket
    import subprocess
    import tempfile
    import time
    from pathlib import Path

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    with tempfile.TemporaryDirectory() as said:
        files = [(open(Path(said) / f"{r}.out", "w+", encoding="utf-8"), open(Path(said) / f"{r}.err", "w+", encoding="utf-8"))
                 for r in range(ranks)]
        processes = [subprocess.Popen([str(part) for part in command],
                                      env={**os.environ, "RANK": str(r), "WORLD_SIZE": str(ranks),
                                           "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port)},
                                      stdout=files[r][0], stderr=files[r][1], text=True) for r in range(ranks)]
        try:
            deadline = time.monotonic() + timeout
            while any(p.poll() is None for p in processes) and time.monotonic() < deadline:
                if any(p.poll() not in (None, 0) for p in processes):
                    deadline = min(deadline, time.monotonic() + 20)
                time.sleep(0.2)
        finally:
            for p in processes:
                p.kill()
                p.wait()
        results = []
        for p, (out, err) in zip(processes, files):
            out.seek(0), err.seek(0)
            results.append((p.returncode, out.read(), err.read()))
            out.close(), err.close()
    for rank, (code, _, err) in enumerate(results):  # an assertion on the codes cuts this short; printed, it is whole
        if code != 0:
            print(f"rank {rank} ended with {code}; the end of what it wrote to stderr:\n" + "\n".join(err.splitlines()[-40:]))
    if tries > 1 and any("address already in use" in err.lower() for _, _, err in results):
        return globals()["ranks"](command, ranks, timeout, tries - 1)
    return results


def two_bit_start(teacher_dir, out, *, tables: bool = False, offset_bits: int = 0, offset_start: str = "zero",
                  seed: int = 0) -> dict:
    """A start for a two-bit stage: the 16-bit teacher's own weights installed on the four-level grid in Hadamard
    blocks of 32 with each linear's own signs (`onboard.install`), and saved as a checkpoint whose parent is the
    teacher's digest. With `tables` the two vocabulary tables are on the sixteen-level grid too (the `-v4-`
    contracts); with `offset_bits` the grid has a group offset of that width (`w2m<b>`), at zero or fitted to the
    weights (`offset_start`). The precision is the fp32 contract of those grids."""
    from kilearn import checkpoint as ck
    from kilearn import onboard

    teacher, manifest = ck.load(teacher_dir)
    grid = f"w2m{offset_bits}" if offset_bits else "w2"
    precision = f"{grid}-h32-{'v4-' if tables else ''}fp32"
    onboard.install(teacher, precision, seed=seed, offsets=offset_start)
    saved = ck.save(teacher, out, precision=precision, parent=manifest["digest"], step=0)
    return {"teacher_digest": manifest["digest"], "precision": precision, "artifact": str(out), "digest": saved["digest"]}



def policy_command(values, *switches) -> list[str]:
    """The `w2_policy` command line for a stage's settings (`values`, its argparse names with "stage"): each set value
    as its option, True as a bare switch, a list as its items, None and False left out; `switches` after the stage.
    A writer or a trainer in a process of its own: two in one process (threads) would build models at once, and
    a model built in a dtype sets the process's default dtype while it is built, so one may leave the other's. An
    option the stage's parser takes once an item (`--lr-vq KIND=RATE`) is given once for each item of its list."""
    import argparse

    from kilearn.w2 import policy

    stages = next(a for a in policy.parser()._actions if isinstance(a, argparse._SubParsersAction))
    repeated = {a.dest for a in stages.choices[values["stage"]]._actions if isinstance(a, argparse._AppendAction)}
    out = [sys.executable, "-m", "kilearn.cli.w2_policy", values["stage"], *switches]
    for name, value in values.items():
        if name == "stage" or value is None or value is False:
            continue
        flag = f"--{name.replace('_', '-')}"
        if name in repeated:
            out += [part for v in value for part in (flag, str(v))]
        else:
            out += [flag] + ([] if value is True else [str(v) for v in value] if isinstance(value, list) else [str(value)])
    return out


def frozen_code_sites():
    """A site map for the tiny model (`tiny_config`): the MLP's projections on four-bit codebooks of pairs along the
    output, the down projection's input rotated in blocks of 64, and the full attention's projections on 3-bit affine
    groups of 16. Everything else stays as it is."""
    from kilearn.w2 import vq

    pairs = vq.Codebook(dim=2, bits=4, axis=0)
    return vq.SiteMap({r".*\.mlp\.(gate|up)_proj\.weight": vq.Site(pairs),
                       r".*\.mlp\.down_proj\.weight": vq.Site(pairs, vq.Rotation(64)),
                       r".*\.self_attn\.[qkvo]_proj\.weight": vq.Site(vq.Affine(bits=3, group=16))})


def frozen_code_start(teacher_dir, out, *, sites=None, seed: int = 0) -> dict:
    """A start for a stage on frozen-code grids: the 16-bit teacher's own weights fitted onto the grids of `sites`
    (default `frozen_code_sites`, `vq.install`) and saved with the site map as a checkpoint whose parent is the
    teacher's digest, in the teacher's own precision: what a downstream tool that quantized the teacher hands over."""
    from kilearn import checkpoint as ck
    from kilearn.w2 import vq

    sites = frozen_code_sites() if sites is None else sites
    teacher, manifest = ck.load(teacher_dir)
    vq.install(teacher, sites, seed=seed)
    saved = ck.save(teacher, out, precision=manifest["precision"], parent=manifest["digest"], step=0,
                    frozen_codes=sites.to_record())
    return {"teacher_digest": manifest["digest"], "precision": manifest["precision"], "artifact": str(out),
            "digest": saved["digest"], "held": sorted(vq.frozen(teacher))}


def finish_shared(steps, *, only: int | None = None, timeout: float = 120.0) -> list:
    """`loop.finish(reduce=)` for in-process stand-ins of processes that share one step: `steps` is a list of
    (model, run, partial, optimizer), one a process, each finished in a thread of its own with a reduce that sums every
    one's tensors in place, the same sum (in rank order) on each, as an all-reduce does. Returns what each finish
    returned or raised. `only` (a negative control) sums the first `only` tensors and leaves the rest each one's own."""
    n = len(steps)
    slots: list = [None] * n
    barrier = threading.Barrier(n, timeout=timeout)

    def reduce_for(rank):
        def summed(tensors):
            slots[rank] = [t.clone() for t in tensors]
            barrier.wait()
            for i, t in enumerate(tensors):
                if only is None or i < only:
                    total = slots[0][i].clone()
                    for other in slots[1:]:
                        total += other[i]
                    t.copy_(total)
            barrier.wait()
        return summed

    out: list = [None] * n

    def finish(rank):
        model, run, partial, optimizer = steps[rank]
        try:
            out[rank] = loop.finish(model, run, partial, optimizer, reduce=reduce_for(rank))
        except BaseException as error:  # noqa: BLE001 - what each process raised is its result
            out[rank] = error

    threads = [threading.Thread(target=finish, args=(rank,), daemon=True) for rank in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout)
    return out


# --- seams: what a test changes, changed where the code that reads it lives ---------------------------------------
# A test that rebinds a module's global (`monkeypatch.setattr(onboard, "RECORDS", ...)`) reaches only the code that reads
# it in that module: once that code moves, the patch reaches nothing, and the test fails, sleeps, or passes without
# checking anything. These change a hook or a registry wherever its readers are.

@contextlib.contextmanager
def patched(package, /, **values):
    """Each name in `values` set to its value inside the block, on `package` and on every loaded module under it that
    binds the same object, and put back after. A module that imports a name holds a binding of its own (`kilearn.w2`'s
    `_fwht` is in four), so a patch of the package alone reaches none of the code that reads it, and a test that breaks
    a hook or counts its calls checks nothing. A module binding another object under the name is left as it is. Refused:
    a name no module binds; one the package does not bind that its modules bind to two objects; and an object the
    package defines that a module outside it, under the same top package, binds too. Yields {name: modules patched}."""
    found = {}
    for name, value in values.items():
        modules = [m for m in _package_modules(package) if name in vars(m)]
        if not modules:
            raise LookupError(f"no module of {package.__name__} binds {name!r}")
        held = vars(modules[0])[name]  # the package's own, when it binds the name
        if name not in vars(package) and any(vars(m)[name] is not held for m in modules):
            raise LookupError(f"the modules of {package.__name__} bind {name!r} to different objects: patch one module")
        mine, top = _package_modules(package), _package_modules(sys.modules[package.__name__.split(".")[0]])
        copies = [m.__name__ for m in top if m not in mine and any(v is held for v in vars(m).values())]
        if copies and f"{getattr(held, '__module__', '')}.".startswith(f"{package.__name__}."):  # the package's own
            raise LookupError(f"{', '.join(copies)} bind {package.__name__}.{name} themselves: a patch would miss them")
        found[name] = (held, value, [m for m in modules if vars(m)[name] is held])
    try:
        for name, (_, value, modules) in found.items():
            for module in modules:
                setattr(module, name, value)
        yield {name: [m.__name__ for m in modules] for name, (_, _, modules) in found.items()}
    finally:
        for name, (held, _, modules) in found.items():
            for module in modules:
                setattr(module, name, held)


def _package_modules(package) -> list:
    """`package`, then the modules under it that are loaded, by name."""
    prefix = package.__name__ + "."
    return [package, *(m for k, m in sorted(sys.modules.copy().items()) if k.startswith(prefix) and m is not None)]


@contextlib.contextmanager
def restored(*tables: dict):
    """Each table as it is now, put back in place after the block, so what the block registers into it lasts for the
    block. In place: every module that binds a table, wherever it lives, reads the same object throughout. Nested dicts
    are copied, since a registration writes into them; every other value is kept as itself."""
    kept = [_copied(table) for table in tables]
    try:
        yield
    finally:
        for table, before in zip(tables, kept):
            table.clear()
            table.update(before)


def _copied(value):
    return {k: _copied(v) for k, v in value.items()} if type(value) is dict else value


def kilearn_records(folder):
    """kilearn's own support records (`onboard.RECORDS`) are the ones in `folder` inside the block."""
    return patched(onboard, RECORDS=Path(folder))


def isolated_onboarding():
    """onboard's tables, `DECLARATIONS`, `RELEASES` and who registered or extended which (`REGISTERED`), as they are
    now, back after the block: what the block registers or extends lasts for the block."""
    return restored(onboard.DECLARATIONS, onboard.RELEASES, onboard.REGISTERED)


def isolated_contracts():
    """The precision contracts (`params.CONTRACTS`) and who registered which (`REGISTERED_CONTRACTS`), as they are now,
    back after the block: a contract the block registers or defines anew lasts for the block."""
    return restored(kp.CONTRACTS, kp.REGISTERED_CONTRACTS)
