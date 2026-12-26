"""Test helpers: what kilearn-run's tests share across their files (run/tests), as `kilearn.testing` is kilearn's. A project's
tests may use them too; nothing at run time does.

- `VALID` and `variant`: a valid recipe and its variants, `variant(steps=4, batch__rows=8)` (a double underscore
  goes one level down).
- `copy_task`: conversations in which the assistant repeats the user's words, learnable by kilearn's tiny model in a
  few dozen steps.
- `bf16_base`: the tiny model stored in bf16 with its fp32 islands in fp32, as a release import writes it.
- `adapter_recipe`: a LoRA recipe on that base, over a copy task compiled next to it.
- `recorded_ranks`: each module's rank and alpha as an adapter's manifest records them.
- `admit` and `admitter`: admission through kilearn's `onboard.require` and a folder of support records, under a
  recipe's policy; what a site's `admission` gives a backend (a partial of a module-level function, which pickles
  for replicas).
- `isolated_signal_kinds` and `isolated_environments`: the signal kinds a recipe may name, and the environments a run
  may name, as they are, back after the block (the seams beside `kilearn.testing.patched`). `isolated_site`: the
  process's site, back after a block that starts with none.

`kilearn_run.testing.rl` holds the RL tests' harness. `WordsRun` runs both sides of a whole run on the tiny model
(kilearn's trainer on the CPU, a device or replicas; a vLLM stand-in; the toy `words_env`). Fakes of a run's parts
(`FakeTrainer`, `FakeServer`, `both_sides` on a scripted environment) let a test run the rounds without a model.
"""

from __future__ import annotations

import contextlib
import copy
import functools
import sys
from pathlib import Path

import torch

__all__ = ["VALID", "adapter_recipe", "admit", "admitter", "bf16_base", "copy_task", "isolated_environments",
           "isolated_signal_kinds", "isolated_site", "recorded_ranks", "variant"]


VALID = {
    "name": "tiny-copy",
    "base": "base/artifact",
    "data": "data/compiled",
    "backend": "torch:cpu",
    "precision": "fp32",
    "base_dtype": "fp32",
    "admission": "strict",
    "params": {"kind": "full", "targets": None, "rank": None, "alpha": None},
    "signals": [{"kind": "ce"}],
    "optimizer": {"kind": "adamw", "lr": 1.0e-2, "betas": [0.9, 0.95], "weight_decay": 0.0, "eps": 1.0e-8},
    "schedule": {"kind": "cosine", "warmup_steps": 5, "min_lr_ratio": 0.1},
    "steps": 60,
    "batch": {"rows": 8, "micro_batches": 2, "seq_len": 32, "positions": None},
    "max_grad_norm": 1.0,
    "seed": 0,
    "eval": {"every": 20, "split": "test", "rows": 16},
    "checkpoint": {"every": 30, "keep": 1},
    "controls": ["shuffled_labels"],
    "activation_checkpointing": False,
    "deterministic": False,
    "tf32": False,
    "length_grouping": False,
}


def variant(**changes) -> dict:
    """`VALID` with `changes`: `field=value`, or `field__key=value` one level down."""
    data = copy.deepcopy(VALID)
    for dotted, value in changes.items():
        cursor = data
        parts = dotted.split("__")
        for p in parts[:-1]:
            cursor = cursor[p]
        cursor[parts[-1]] = value
    return data


def copy_task(n: int, split: str, seed: int):
    """The assistant repeats the user's words: learnable by a tiny model in a few dozen steps."""
    from kilearn_run.data import chat

    words = ("hello", "there", "friend", "how", "are", "you", "today", "fine", "thanks")
    g = torch.Generator().manual_seed(seed)
    out = []
    for i in range(n):
        k = int(torch.randint(1, 5, (1,), generator=g))
        idx = torch.randint(0, len(words), (k,), generator=g).tolist()
        text = " ".join(words[j] for j in idx)
        messages = ({"role": "user", "content": text}, {"role": "assistant", "content": text})
        out.append(chat.Conversation(id=f"{split}-{i:04d}", split=split, messages=messages))
    return out


def bf16_base(tmp_path, word_tokenizer) -> Path:
    """A tiny base stored in bf16 with its fp32 islands in fp32, as a release import writes it, under tmp/bf16."""
    from kilearn import checkpoint as ck
    from kilearn import model as km
    from kilearn import onboard
    from kilearn import params as kp
    from kilearn.codec import Codec
    from kilearn.testing import tiny_config

    from kilearn_run.device.precision import realize_islands

    codec = Codec.load(word_tokenizer)
    model = km.build(tiny_config(), dtype=torch.bfloat16, seed=0)
    islands = realize_islands(model, onboard.fp32_modules(model, "bf16"))
    assert islands, "the tiny Qwen3.5 has linear-attention islands"
    model.requires_grad_(False)
    kp.hold_base(model, torch.bfloat16)  # kilearn's fingerprint refuses bf16 masters; a frozen base held in bf16 passes
    (tmp_path / "bf16").mkdir()
    ck.save(model, tmp_path / "bf16" / "artifact", precision="bf16", codec=codec.identity)
    return tmp_path / "bf16" / "artifact"


def adapter_recipe(tmp_path, word_tokenizer, **changes):
    """A LoRA recipe on `bf16_base` over a copy task compiled under tmp/compiled: four steps with activation
    checkpointing, an evaluation and a checkpoint every two; `changes` as `variant` takes them. A `base` among them is
    the recipe's, and no `bf16_base` is made (it is saved from the CPU, which a device check may not run)."""
    from kilearn.codec import Codec

    from kilearn_run import recipe as rc
    from kilearn_run.data import chat

    codec = Codec.load(word_tokenizer)
    data = tmp_path / "compiled"
    chat.compile(copy_task(64, "train", 1) + copy_task(8, "test", 2), codec,
                 chat.ChatSpec(seq_len=32, max_drop_rate=0.0), data, source={"kind": "copy-task"})
    base = changes["base"] if "base" in changes else str(bf16_base(tmp_path, word_tokenizer))
    settings = dict(base=base, data=str(data), precision="bf16", base_dtype="bf16", steps=4, controls=[],
                    activation_checkpointing=True,
                    params={"kind": "lora", "targets": ["q_proj", "v_proj", "in_proj_qkv"], "rank": 4, "alpha": 8.0},
                    batch={"rows": 4, "micro_batches": 2, "seq_len": 32, "positions": None},
                    schedule={"kind": "cosine", "warmup_steps": 1, "min_lr_ratio": 0.1},
                    eval={"every": 2, "split": "test", "rows": 8}, checkpoint={"every": 2, "keep": 1})
    return rc.from_dict(variant(**{**settings, **changes}))


def recorded_ranks(info, names):
    """Each module's rank and alpha as an adapter's manifest gives them: the rank most modules hold (of two as
    common, the smaller), and the others by their whole names. Not the recipe's wording: the model's."""
    named = {o["pattern"].removeprefix("model."): (o["rank"], o["alpha"]) for o in info.get("overrides", ())}
    assert set(named) < set(names) and (info["rank"], info["alpha"]) not in named.values()
    return {n: named.get(n, (info["rank"], info["alpha"])) for n in names}


def admit(model, precision: str, *, policy: str, records: Path) -> dict:
    """kilearn's `onboard.require` through the support records in `records`. Under `strict` a refusal raises; under
    `experimental` it is recorded instead. The record says what admitted the run."""
    from kilearn import onboard

    if policy not in ("strict", "experimental"):
        raise ValueError(f"admission policy must be strict or experimental, got {policy!r}")
    try:
        record = onboard.require(model, precision, records=Path(records))
    except onboard.NotOnboarded as error:
        if policy == "strict":
            raise
        return {"policy": policy, "admitted": False, "architecture": type(model).__name__, "precision": precision,
                "refused": str(error)}
    return {"policy": policy, "admitted": True, "records": str(records), "architecture": record["architecture"],
            "precision": precision, "evidence": sorted(record["evidence"])}


def admitter(policy: str, records: Path) -> functools.partial:
    """`admit` under a policy and a records folder, as a backend's `prepare(admit=)` takes it: a partial of this
    module's function, so that a replicated backend can send it to its replicas."""
    if policy not in ("strict", "experimental"):
        raise ValueError(f"admission policy must be strict or experimental, got {policy!r}")
    return functools.partial(admit, policy=policy, records=Path(records))


@contextlib.contextmanager
def isolated_signal_kinds():
    """The signal kinds a recipe may name (`recipe.register_signal_kind`), and what each trains on, as they are now,
    back after the block: a kind the block registers lasts for the block, not for the process."""
    from kilearn.testing import restored

    from kilearn_run import recipe as rc

    # register_signal_kind writes its two tables in place and binds SIGNAL_KINDS anew in its own module. Each module of
    # kilearn-run that binds SIGNAL_KINDS gets back the tuple it held, whichever one the block rebound. After a split
    # the package's re-export is a binding apart, and `patched(rc, SIGNAL_KINDS=...)` would put back only the modules
    # holding the package's tuple, leaving the module that rebinds it with the block's kinds.
    held = {m: vars(m)["SIGNAL_KINDS"] for k, m in sys.modules.copy().items()
            if k.split(".")[0] == "kilearn_run" and m is not None and "SIGNAL_KINDS" in vars(m)}
    try:
        with restored(rc._SIGNAL_KINDS, rc._TRAINS_ON):
            yield
    finally:
        for module, kinds in held.items():
            module.SIGNAL_KINDS = kinds


def isolated_environments():
    """The environments a run may name (`envs.register`), and who added which, as they are now, back in place after
    the block: an environment the block registers lasts for the block, not for the process."""
    from kilearn.testing import restored

    from kilearn_run import envs

    return restored(envs.ENVIRONMENTS, envs._BY)


@contextlib.contextmanager
def isolated_site():
    """The process's site (`site.register`), as it is now, back in place after the block, which starts with none: a
    site the block registers, another project's too, lasts for the block, not for the process."""
    from kilearn_run import site

    # register fills its list in place and refuses another project's site. The block starts with the list empty, so it
    # may register any project's, and the list gets back what it held, in place: every module that binds the list (a
    # split of the site, say) reads the block's site in the block and the one before after it, where a test that bound
    # `site._SITE` to a list of its own would reach only the module it named.
    registry = site._SITE
    held = list(registry)
    registry.clear()
    try:
        yield
    finally:
        registry[:] = held
