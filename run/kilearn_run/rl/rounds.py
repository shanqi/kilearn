"""RL rounds over a rounds folder: the sampling side and the training side of one run, each its own process.

The sampling side serves the policy (a LoRA adapter on an OpenAI-compatible server such as vLLM), collects each step's
groups (`kilearn_run.rl.groups`) and writes their rows; the training side makes one update a round from those rows
(or a few, `train_rounds(updates=)`) and saves the adapter the sampling side serves next. They share nothing but the folder (one run's, started empty), so
the trainer can run on its own devices while the sampling side stays one process, and either can be stopped by a STOP
file.

The two sides overlap within a round, and the update stays the one made on all of the round's rows: each group that
trains is written as a part of the round as soon as it settles (in draw order, `GroupSampler.collect`'s `on_group`),
and the training side runs the forward and backward passes of each part as it lands (`RoundParts`, `RLTrainer.begin`)
while the sampler is still drawing, then makes the update once the round is rolled. A round so takes about the longer
of its sampling and its training instead of their sum; the next round still samples the adapter its predecessor made,
so the run is as on-policy as it was. `train_rounds(overlap=False)` waits for the whole round first: the same bytes,
later. Nor does the sampling side wait for the rest of a round to be saved: it serves the round's adapter once it is
SAVED, while the trainer's state and the round's record are written (TRAINED, which a resume reads).

    init/run.json                                 both: the run's settings, plain data ("training", then "sampling"),
                                                  and what each side ran on: its software ("environment", by side),
                                                  the trainer's facts ("backend"), the server's ("server")
    init/adapter, init/load.json, init/TRAINED   training: round 0's adapter (the start adapter, untrained)
    init/served.json, init/probe.json             sampling: what it served as round 0's policy; the server's probe
    NNN/served.json                               sampling: the policy round NNN sampled from (name, version, digest)
    NNN/parts/PPP.jsonl, NNN/parts/PPP.npz        sampling: the training rows, checked against that policy: part PPP is
                                                  the PPP-th group that trains, in draw order, written whole (its
                                                  routing first, then its rows) as soon as the group settles
    NNN/groups.jsonl                              sampling: every group drawn (task, family, status, passes, rewards)
    NNN/tasks.jsonl                               sampling: each task the curriculum added this round (id, the group
                                                  it came from, the step, the task as the environment's task_to_json
                                                  writes it; `read_tasks`); only for an environment with that hook
    NNN/curriculum.json                           sampling: the curriculum's state after the round (`state()`: each
                                                  task's, the round-robin cursor, its generator's), where it has one
    NNN/episodes.jsonl                            sampling: every kept try's calls (the last `keep_episodes` rounds)
    NNN/rollout.json, NNN/ROLLED                  sampling: the round's counts and parts; its rows are complete
    NNN/adapter, NNN/SAVED                        training: the adapter after the round's update(s), marked as soon
                                                  as it is saved: the sampling side serves it then, while the rest of
                                                  the round is saved
    NNN/step.json, NNN/TRAINED                    training: the round's record; once TRAINED is there, all a resume
                                                  needs of the round is on disk (its train_state.pt too)
    NNN/next.json                                 sampling: what it served after round NNN, from NNN/adapter
    init/train_state.pt, NNN/train_state.pt       training: what resumes the trainer beside the adapter (its
                                                  optimizer's state, its step counts, its masters, KL reference and
                                                  gate: RLTrainer.save_state), saved with it after the round's last
                                                  update, where the trainer keeps one, hashed in load.json and
                                                  step.json ("train_state"); the latest round's only, unless
                                                  train_rounds(keep_train_states=True)
    NNN/REFUSED, STOP                             either: the round was refused, the run ends
    FAILED, STOP                                  either: that side died (which side, its error, its traceback); the
                                                  other stops at once rather than wait out the folder's timeout
    ALIVE.training, ALIVE.sampling                each its own: that side's heartbeat while it runs (its process:
                                                  token, pid, host, start; its last beat), beaten from a thread every
                                                  Folder.beat seconds, taken away once the side has ended
    ENDED.training, ENDED.sampling                each its own: that side has ended, and how (Folder.mark_ended); or
                                                  either, with STOP: the other side's heartbeat went stale, "lost"
    ENDED.<side> "rounds", STOP                   each its own: that side ended after all its rounds, and STOPs the
                                                  run, so the other side, asked for more, stops at once
    soup/adapter or soup/peft, soup/soup.json     training: the late/mid/early soup, when asked, after its last
                                                  round and before its ENDED.training (Folder.wait_soup)
    done.json                                     sampling: how the run ended
    resumes/NNN/resume.json, resumes/NNN/set_aside/   training: a resume (where, from what, what it runs on now) and
                                                  what it set aside
    resumes/NNN/sampling.json                     sampling: it took that resume up (and what it runs on now)

Each side starts in a rounds folder that holds none of its own records (an earlier run's rounds): either refuses
one that does with FileExistsError, before it writes anything, unless it is told to resume the run there
(resume=True).

One process runs each side, and each keeps a heartbeat while it runs (Folder). Before it writes anything, a side
holds ALIVE.<side>; a second process for the same side of one folder is refused (RuntimeError) while the first
beats. The heartbeat is beaten from a thread of the side's own, so a side blocked in a long step (a server's load, a
probe, a long update) keeps beating. The same thread looks at the other side's heartbeat. A side killed without a
word (kill -9, a lost machine) writes no FAILED, but its heartbeat stops changing. Once it has not changed for the
folder's `stale` seconds (120 s by default), counted by the looking process's own clock, the side is lost. The other
side marks it ended, "lost" (ENDED.<side>), and STOPs the run, so it stops waiting at once rather than wait out the
folder's timeout.

A side that ends after all its rounds STOPs the run too, once it has written ENDED.<side>. The other side, asked
for more rounds than this one makes, then stops at once rather than wait out the folder's timeout for a round that
never comes: a sampling side so stopped ends with done.json "training ended", a training side "stopped". A STOP after
done.json so marks a normal end as well. The training side's STOP may show on another host before the last TRAINED it
wrote does (a round's folder and the rounds folder are refreshed apart on a shared file system), so the sampling side
waits on for a round that ENDED.training counts among those it trained.
The training side soups, when asked, only once its last round is trained, so its soup may come after the sampling
side's STOP: whoever wants it waits with `Folder.wait_soup`, which a STOP does not end, rather than `Folder.wait`.

A side that sees STOP or FAILED stops at once, the sampling side in the middle of a round too. While it rolls a
round, a thread looks for them at every poll, and for its own heartbeat taken by another process. The round then
ends where it is (`GroupSampler.collect`'s `stop`): no try starts and no group settles after it, and the tries already
running end first. The round is not rolled (no records, no ROLLED); a resume sets it aside and rolls it again.

A run that ended before its last round (a side died, or was stopped) resumes in its folder, each side started again
with resume=True and built as it was (the same settings, refused otherwise). The training side waits for both sides
of the earlier run to have ended: ENDED.<side> written and the side's heartbeat gone, or its heartbeat stale (a side
killed without a word: it is marked lost then, with no marking by hand; only a run from before heartbeats needs
Folder.mark_ended). A side of the earlier run that still beats in a run not stopped is running: the resume is
refused. The training side then takes back its last trained round's adapter and state (`RLTrainer.resume`: the run's
optimizer state, step counts, masters, KL reference and gate, checked against the round's record), sets aside what
the run left after that round (resumes/NNN/set_aside: how it ended, what of the next round was saved or served, and that
round itself unless it was rolled whole), and records the resume, which the sampling side waits for. The sampling side
takes back the curriculum after the last round rolled (its curriculum.json and the tasks it had added, tasks.jsonl,
`Curriculum.restore`), serves the last trained adapter under the name the run served it, and goes on: a round rolled
whole before the resume trains as it is, any other is rolled again. Every step is then the step the run would have
made: the same seeds (a function of the step), the same draws, the same trainer to the bit, so a resumed run gives the
bytes of one that never stopped, where the server samples the same for the same request.

Round r is step r + 1 of the sampler (its task seeds and draws). A round the sampler finds corrupt (a try whose calls
are not exact) is refused before it is rolled, and the training side drops what it had added of it; one the trainer's
gate refuses moves nothing. Either way the round is marked REFUSED and the run STOPs. A round with nothing to learn
from saves the same adapter; the sampling side sees the same tensors and keeps serving them under the name they have.

The sampling side imports no torch, and serving each round's adapter with the default publish (a copy, its digest
read by kilearn.tensorfile) loads none either; `peft_publisher` exports with kilearn.peft, which does.

Each part is a module of its own: `kilearn_run.rl.folder`, the folder's paths, markers and heartbeats, which both sides
share; `kilearn_run.rl.resume`, the run's settings (init/run.json) and what a resume reads; `kilearn_run.rl.parts`, a
round's rows; `kilearn_run.rl.sampling`, the sampling side (`Rollouts`); and `kilearn_run.rl.training`, the training
side (`train_rounds`, and what it asks of a trainer: `RoundTrainer`). This module gives out their names as before.
It keeps the publish step itself (`tensor_digest`, `peft_publisher` and the default copy): init/run.json records a
publish by its module and name, and a resume refuses a record that differs, so a run recorded before the split
resumes after it.
"""

from __future__ import annotations

import hashlib
import importlib
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping

from kilearn_run.rl.folder import Folder
from kilearn_run.rl.parts import RoundParts, read_part, read_rows, read_tasks, write_part, write_rows

# Kept importable from this module as before the split: its other constants, and the private names the tests reach.
from kilearn_run.rl.folder import STALE, _Live, _write_json  # noqa: F401
from kilearn_run.rl.parts import ROW_FIELDS  # noqa: F401
from kilearn_run.rl.resume import RUN_SCHEMA, _last_trained, _wait_ended, _wait_trained  # noqa: F401

if TYPE_CHECKING:  # given out by __getattr__ below
    from kilearn_run.rl.sampling import Rollouts
    from kilearn_run.rl.training import (SOUP_WEIGHTS, RoundTrainer, StatefulTrainer, TrainerDetails, TrainerUpdate,
                                         checkpoint_rounds, cosine_lr, soup_picks, train_rounds)

__all__ = ["Folder", "RoundParts", "RoundTrainer", "Rollouts", "SOUP_WEIGHTS", "StatefulTrainer", "TrainerDetails",
           "TrainerUpdate", "checkpoint_rounds", "cosine_lr", "peft_publisher", "read_part", "read_rows", "read_tasks",
           "soup_picks", "tensor_digest", "train_rounds", "write_part", "write_rows"]


def tensor_digest(adapter_dir: str | Path) -> str:
    """The digest of an adapter folder's tensors: kilearn.tensorfile.digest, kilearn.peft's (names, dtypes, shapes,
    bytes; not the header's notes), of each *.safetensors file, by name. The same for the same weights, whatever the
    step that wrote them. Read without torch."""
    from kilearn import tensorfile

    files = sorted(Path(adapter_dir).rglob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"{adapter_dir} holds no .safetensors")
    if len(files) == 1:
        return tensorfile.digest(files[0])
    h = hashlib.sha256()
    for p in files:
        h.update(p.relative_to(adapter_dir).as_posix().encode() + b"\0" + tensorfile.digest(p).encode())
    return h.hexdigest()


def peft_publisher(*, names=None, template: Mapping[str, Any] | None = None, targets: str | None = None,
                   dtype: str = "bf16", metadata: Mapping[str, str] | None = None,
                   expected: set[str] | None = None) -> Callable[[Path, Path], dict[str, Any]]:
    """A `publish` for Rollouts that writes each round's adapter as a PEFT folder a server loads (kilearn.peft.export:
    verified in full, under the server's `names`, in `dtype`, with `template` as its config); its digest the folder's
    tensors'."""
    from kilearn import peft

    def publish(adapter_dir: Path, out_dir: Path) -> dict[str, Any]:
        info = peft.export(adapter_dir, out_dir, names=names or peft.Names(), template=template, targets=targets,
                           dtype=dtype, metadata=metadata, expected=expected)
        return {**info, "dir": info["out_dir"], "digest": info["tensor_sha256"]}

    return publish


def _copy_published(adapter_dir: Path, out_dir: Path) -> dict[str, Any]:
    shutil.rmtree(out_dir, ignore_errors=True)
    shutil.copytree(adapter_dir, out_dir)
    return {"dir": str(out_dir), "digest": tensor_digest(out_dir)}


# The two sides' names, imported from their modules when first asked for here: those modules import the publish step
# from this one, so it cannot import them as it loads.
_SIDES = {"Rollouts": "sampling", "SOUP_WEIGHTS": "training", "checkpoint_rounds": "training",
          "cosine_lr": "training", "soup_picks": "training", "train_rounds": "training", "RoundTrainer": "training",
          "StatefulTrainer": "training", "TrainerDetails": "training", "TrainerUpdate": "training"}


def __getattr__(name: str) -> Any:
    if name not in _SIDES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(f"kilearn_run.rl.{_SIDES[name]}"), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_SIDES})
