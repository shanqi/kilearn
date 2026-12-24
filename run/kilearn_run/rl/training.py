"""The training side of an RL run (`kilearn_run.rl.rounds`): `train_rounds` makes each round's update from the rows
the sampling side writes and saves the adapter it serves next, on a schedule (`cosine_lr`), and soups the run's
late, mid and early checkpoints when asked (`checkpoint_rounds`, `soup_picks`). A resumed run's training side takes
the trainer's state back and sets aside what the run left after its last trained round.

What it asks of a trainer is `RoundTrainer` (each round's update a `TrainerUpdate`); what it reads of one only where
the trainer has it is `StatefulTrainer` and `TrainerDetails`.
"""

from __future__ import annotations

import math
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping, Protocol, Sequence

from kilearn_run.hashing import sha256_file
from kilearn_run.rl.folder import Folder, _held, _Live, _now, _read_json, _starts_empty, _write_json
from kilearn_run.rl.groups import described
from kilearn_run.rl.parts import RoundParts
from kilearn_run.rl.resume import (RUN_SCHEMA, _differ, _environment, _last_trained, _plain, _record_run, _resume_dir,
                                   _settings, _wait_ended)
from kilearn_run.rl.rounds import peft_publisher
from kilearn_run.rl.rows import RoundRows, Row

if TYPE_CHECKING:  # hints only: both import torch, which this side's module does not
    from kilearn.signals import PolicyGradient
    from kilearn_run.recipe import Recipe

__all__ = ["SOUP_WEIGHTS", "RoundTrainer", "StatefulTrainer", "TrainerDetails", "TrainerUpdate", "checkpoint_rounds",
           "cosine_lr", "soup_picks", "train_rounds"]


SOUP_WEIGHTS = (0.50, 0.35, 0.15)  # late, mid, early


class TrainerUpdate(Protocol):
    """One round's update as a trainer's `begin` makes it (kilearn_run.rl.trainer's RoundUpdate and WholeRound):
    `train_rounds` adds each part's rows as it comes, then finishes the update at the round's rate, or discards it
    when the round is not rolled (refused, stopped)."""

    rows: int  # the rows added so far: step.json's "rows"

    def add(self, rows: Sequence[Row], /) -> Any: ...

    def finish(self, *, lr: float, counts: Mapping[str, Any] | None = None) -> Mapping[str, Any]:
        """The update, once the last part is in: its record, which step.json holds ("skipped" in it when nothing
        moved). Raises one of the trainer's refusals when it refuses the round, before anything moves."""
        ...

    def discard(self) -> None: ...


class RoundTrainer(Protocol):
    """What `train_rounds` calls on every trainer: kilearn_run.rl.trainer.RLTrainer is one, and
    kilearn_run.testing.rl.FakeTrainer another. It passes what comes before a `/` by position and what follows a `*`
    by name. The members it reads only where a trainer has them are `StatefulTrainer`'s and `TrainerDetails`'."""

    def begin(self, *, drop_zero: bool, gated: bool = True) -> TrainerUpdate:
        """A round's update, made a part at a time. `drop_zero` False (a null run) keeps the rows whose advantage is
        zero; `gated` False (a round's later updates) makes it without the trainer's gate."""
        ...

    def gap(self, rows: RoundRows, /) -> Mapping[str, Any]:
        """The trainer against the server on the round's sampled tokens, before its update: step.json's "gap" (round
        0's, and every round's in a null run)."""
        ...

    def save(self, out_dir: Path, /) -> Any:
        """The adapter as it is now, into `out_dir`: the one the sampling side serves next."""
        ...

    def soup(self, sources: Sequence[Path], weights: Sequence[float], out_dir: Path, /, *,
             form: str) -> Mapping[str, Any]:
        """One adapter from the `sources` (`soup_form` "exact" or "factors"): soup.json takes its record's "digest"
        and its "adapter"'s "rank"."""
        ...


class StatefulTrainer(Protocol):
    """A trainer that keeps its state beside each adapter and takes it back (RLTrainer). `train_rounds` reads each
    member by name, where the trainer has it. With `save_state`, train_state.pt is written beside each adapter and
    recorded, and a resume needs it, unchanged. Without `resume`, a run cannot be resumed (TypeError)."""

    def save_state(self, path: Path, /, *, run: Path) -> Mapping[str, Any]:
        """The trainer's state at `path`, for the run in `run`: its record's "sha256" and "bytes"."""
        ...

    def resume(self, adapter_dir: Path, state_path: Path | None, /) -> Mapping[str, Any]:
        """The last trained round's adapter taken back, and its state (None from a trainer without `save_state`:
        the adapter only). Its record is resume.json's "trainer"."""
        ...


class TrainerDetails(Protocol):
    """What `train_rounds` reads of a trainer where it has it, each member on its own, by name (RLTrainer has all):
    - `settings()`: what it was built with, as plain data: init/run.json's "trainer", which a resume must match;
    - `facts()`: what it runs on (its backend's device, memory, dtype support and library versions, as
      `Backend.facts`), as plain data: init/run.json's "backend", and each resume's (resumes/NNN/resume.json), which
      may differ;
    - `seconds` and `init`: what loading it took, and the adapter it started from: init/load.json's;
    - `refusals`: the exceptions with which it refuses a round (`train_rounds(refused=None)`; none without it);
    - `signal`: its policy gradient, whose `form` "tis" refuses `updates` > 1;
    - `recipe`: its recipe, whose `optimizer.weight_decay` other than 0 refuses a null run.
    Without `signal` or `recipe`, that check is not made."""

    refusals: tuple[type[BaseException], ...]
    seconds: Mapping[str, float]
    init: Mapping[str, Any] | None
    signal: PolicyGradient
    recipe: Recipe

    def settings(self) -> Any: ...

    def facts(self) -> Mapping[str, Any]: ...


def cosine_lr(step: int, steps: int, lr: float, *, warmup: int = 0, floor: float = 0.0) -> float:
    """The rate at `step` (from 0) of `steps`: a linear warm-up over `warmup` steps to `lr`, then a cosine down to
    `floor` x `lr` at the last step's end, held there after it."""
    if not 0 <= floor <= 1 or warmup < 0:
        raise ValueError("a cosine's floor is in [0, 1] and its warm-up is a nonnegative number of steps")
    if steps <= 0:
        return lr
    if step < warmup:
        return lr * (step + 1) / warmup
    progress = min(1.0, max(0.0, (step - warmup) / max(1, steps - warmup)))
    return lr * (floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress)))


def checkpoint_rounds(applied: Sequence[bool], every: int) -> list[int]:
    """The rounds that made the `every`-th, 2·`every`-th, ... update, and the last round if it made one. A round that
    moved nothing is never a checkpoint and does not count."""
    if isinstance(every, bool) or not isinstance(every, int) or every < 1:
        raise ValueError("a soup's checkpoint interval is a positive whole number of rounds")
    out, made = [], 0
    for r, a in enumerate(applied):
        made += bool(a)
        if a and (made % every == 0 or r == len(applied) - 1):
            out.append(r)
    return out


def soup_picks(saved: Sequence) -> tuple:
    """(late, mid, early) of a run's checkpoints in order: the last, about two thirds of the way, about one third,
    all different. [5, 10, 15, 20] gives (20, 15, 10)."""
    n = len(saved)
    if n < 3:
        raise ValueError(f"a soup of late, mid and early checkpoints needs three saved, not {n}")
    mid = min(n - 2, max(1, (2 * n) // 3))
    early = min(mid - 1, max(0, n // 3))
    return saved[n - 1], saved[mid], saved[early]


def train_rounds(folder: Folder, trainer: RoundTrainer, *, rounds: int, lr: float,
                 schedule: Mapping[str, Any] | None = None, null: bool = False, soup_every: int | None = None,
                 soup_form: str = "exact", publish: Callable[[Path, Path], Mapping] | None = None,
                 refused: tuple[type[BaseException], ...] | None = None, overlap: bool = True, updates: int = 1,
                 resume: bool = False, keep_train_states: bool = False,
                 log: Callable[[str], None] = print) -> list[dict]:
    """The training side (`rl.rounds`). `trainer` is a `RoundTrainer`, such as kilearn_run.rl.trainer.RLTrainer;
    what is read of it only where it has it is `StatefulTrainer`'s and `TrainerDetails`'. Each round's update is made
    a part at a time (`RoundTrainer.begin`, a `TrainerUpdate`; RLTrainer's is RoundUpdate): with `overlap`, each
    part's forward and backward passes as soon as it is written, while the round is still sampled; without, once the
    round is rolled. The two give the same bytes. Each round's step.json adds "parts", "waited"
    (seconds spent waiting for the sampler) and "after_rolled" (seconds from seeing the round rolled to its adapter
    saved: what the overlap leaves of training). `schedule` ({"warmup", "floor", "rounds"}): round n trains at
    cosine_lr(made, rounds, lr, ...), `made` the updates before it, over the schedule's "rounds" when given, else the
    run's; None: one rate.
    `null` zeroes every advantage (the adapter must not move): a trainer whose recipe has weight decay is refused, as
    AdamW's decay moves the adapter with every gradient zero. `refused` are the exceptions with which the trainer
    refuses a round: the round is marked REFUSED, the run stops, and it is raised. None, the default, takes the
    trainer's own (`trainer.refusals`: an RLTrainer's are kilearn.loop.MismatchRefused, its mismatch gate's); () none.
    Any other error that ends this side writes FAILED and STOP (Folder.fail) before it goes on, so the sampling side
    stops at once; when the sampling side stops or dies first, this side returns the rounds it trained. However it
    ends, it writes ENDED.training (Folder.mark_ended), then takes its heartbeat away. After all its rounds it STOPs
    the run too, so a sampling side asked for more stops at once. One asked for fewer ends first, and STOPs: this side
    then returns the rounds it trained, and ends "stopped".
    Before it writes anything this side holds its heartbeat, ALIVE.training, beaten from a thread, so a long step
    keeps it beating (Folder). A second process for the training side of one folder is refused (RuntimeError) while
    the first beats. The same thread looks at the sampling side's heartbeat. When the sampler this side runs with is
    lost (killed without a word: its heartbeat has not changed for the folder's `stale` seconds), it is marked ended,
    "lost", and the run STOPs: this side stops waiting at once and returns the rounds it trained.
    A folder that holds training records already is refused, unless `resume`: then the run in it resumes after its
    last trained round (`rl.rounds`), with the trainer's `resume`, and this returns the rounds trained since.
    The resume waits for both sides of the earlier run to have ended, and counts a side whose heartbeat went stale as
    ended, "lost", with no marking by hand. A side of it that still beats in a run that is not stopped is running:
    refused (RuntimeError). The training settings (these and the trainer's `settings()`) go into init/run.json before
    round 0's adapter is saved; a resumed run's must equal them. What this side runs on goes there too, never compared:
    its software (`kilearn_run.site.environment()`, under "environment", "training") and the trainer's `facts()`
    ("backend": its device, memory and library versions; None for a trainer without them). A resume records its own,
    which may differ, in resumes/NNN/resume.json.
    Where the trainer keeps its optimizer's state (`save_state`), train_state.pt is written beside each adapter and
    its hash recorded in that round's step.json (init's in load.json); once it is, the one before it is removed, so
    the folder holds the latest only (each is about twice the adapter, in fp32, and nothing reads the older ones).
    `keep_train_states` keeps every round's.
    `soup_every`: once the last round is trained, the late, mid and early checkpoints (checkpoint_rounds,
    soup_picks) are souped 0.50 / 0.35 / 0.15 in `soup_form`: "exact" or "factors" into soup/adapter
    (kilearn.adapters.soup: the mean of their updates at three times the rank, or of their A and B at their rank), or
    "served": each published as the server takes it (`publish`, by default a bf16 PEFT folder, peft_publisher) into
    soup/served/NNN, and those folders' A and B averaged into soup/peft (kilearn.peft.soup). "served" averages what
    was served, rounded as it was; "factors" averages the trainer's own tensors (fp32 where the model keeps a layer in
    fp32) and rounds once, so the two may differ by a 16-bit step there.
    `updates` (default 1) is how many updates a round makes on its rows. Each after the first runs all of the round's
    rows again, part by part in the order they came, at the round's rate, once the first is made: so the overlap
    hides the first only. Those later updates are made without the trainer's gate (`RLTrainer.begin(gated=False)`):
    the trainer has moved from the sampler on purpose, and the policy gradient's ratio to the sampler's
    log-probabilities measures that move, which its band bounds (the "ppo" clip, the "masked" band). The "tis" form
    takes its ratio against each step's own forward, 1 at every step, so a later update would be bounded by nothing:
    refused. step.json keeps the first update's record as it was and adds "again", the later updates' records (their
    "masked_share" is the share of tokens the band took out). "updates" still counts the rounds that moved: the
    schedule's rate and the soup's checkpoints count rounds, whatever a round made."""
    if soup_form not in ("exact", "factors", "served"):
        raise ValueError(f"a soup's form is exact, factors or served, not {soup_form!r}")
    if isinstance(updates, bool) or not isinstance(updates, int) or updates < 1:
        raise ValueError(f"updates is how many updates a round makes, a whole number >= 1, not {updates!r}")
    if updates > 1 and getattr(getattr(trainer, "signal", None), "form", None) == "tis":
        raise ValueError("more than one update a round needs a ratio the later updates can leave: the tis form's is "
                         "against each step's own forward, 1 at every step, so nothing would bound them. Use the "
                         "ppo form (its clip) or the masked form (its band)")
    if soup_every is not None:
        checkpoint_rounds([], soup_every)  # a bad interval is refused before anything runs
    if getattr(getattr(getattr(trainer, "recipe", None), "batch", None), "positions", 0) is None:
        raise ValueError("a round's rows are packed into forward passes of at most the recipe's batch.positions "
                         "padded positions, and this trainer's recipe has it null: give batch.positions a number")
    decay = getattr(getattr(getattr(trainer, "recipe", None), "optimizer", None), "weight_decay", 0.0)
    if null and decay:
        raise ValueError(f"a null run must not move the adapter, and AdamW's decoupled weight decay ({decay}) moves "
                         "it with every advantage zero: give the null run's recipe optimizer.weight_decay 0")
    refusals = tuple(getattr(trainer, "refusals", ())) if refused is None else tuple(refused)
    settings = {"rounds": rounds, "lr": lr, "schedule": None if schedule is None else dict(schedule), "null": null,
                "soup_every": soup_every, "soup_form": soup_form, "overlap": overlap, "updates": updates,
                "publish": None if publish is None else described(publish), "refused": [described(t) for t in refusals],
                "keep_train_states": keep_train_states, "trainer": _settings(trainer)}
    ran = {"environment": _environment(), "backend": _facts(trainer)}  # what it runs on: recorded, never compared
    live = _Live(folder, "training", log)
    try:
        resumed = None
        if resume and _held(folder, "training"):
            resumed = _resume_training(folder, trainer, settings, ran, live=live, log=log)
        else:
            _starts_empty(folder, "training")
            live.claim()
        live.watch("sampling")
        marked: list[BaseException] = []  # a refusal this side marked REFUSED: the run ended, nothing died
        ended = "failed"
        try:
            out = _train_rounds(folder, trainer, settings, rounds=rounds, lr=lr, schedule=schedule, null=null,
                                soup_every=soup_every, soup_form=soup_form, publish=publish, refusals=refusals,
                                marked=marked, overlap=overlap, updates=updates, keep_train_states=keep_train_states,
                                resumed=resumed, ran=ran, live=live, log=log)
            ended = "rounds" if _last_trained(folder) >= rounds - 1 else "stopped"
            return out
        except BaseException as error:
            if any(error is m for m in marked):
                ended = "refused"
            elif live.holds():  # a side another process holds now writes nothing more
                folder.fail("training", error)
            raise
        finally:
            if live.holds():
                folder.mark_ended("training", ended, trained=_last_trained(folder) + 1, **live.identity(),
                                  **({"resume": resumed["resume"]} if resumed else {}))
                live.ended = True
                if ended == "rounds":  # a normal end STOPs the run: a sampling side asked for more stops at once
                    folder.stop()
    finally:
        live.close()


def _facts(trainer: RoundTrainer) -> dict | None:
    """What the trainer runs on (`TrainerDetails.facts`), where it says; else None."""
    facts = getattr(trainer, "facts", None)
    return dict(facts()) if callable(facts) else None


def _save_state(trainer: RoundTrainer, d: Path, folder: Folder) -> dict | None:
    """The trainer's optimizer state beside the adapter it just saved in `d` (d/train_state.pt), where it keeps one
    (`save_state`); its record: the file's name in `d`, sha256 and bytes."""
    save = getattr(trainer, "save_state", None)
    if not callable(save):
        return None
    info = save(d / "train_state.pt", run=folder.root)
    return {"file": "train_state.pt", "sha256": info["sha256"], "bytes": info["bytes"]}


def _drop_state(earlier: Path | None, keep: bool) -> None:
    """The optimizer state saved beside an earlier adapter, removed once a later one is written and recorded, unless
    every round's is kept (`keep`)."""
    if earlier is not None and not keep:
        (earlier / "train_state.pt").unlink(missing_ok=True)


def _train_rounds(folder: Folder, trainer: RoundTrainer, settings: Mapping[str, Any], *, rounds: int, lr: float,
                  schedule: Mapping[str, Any] | None, null: bool, soup_every: int | None, soup_form: str,
                  publish: Callable[[Path, Path], Mapping] | None, refusals: tuple[type[BaseException], ...],
                  marked: list[BaseException], overlap: bool, updates: int, keep_train_states: bool,
                  resumed: Mapping[str, Any] | None, ran: Mapping[str, Any], live: _Live,
                  log: Callable[[str], None]) -> list[dict]:
    init = folder.init
    if resumed is None:
        init.mkdir(parents=True, exist_ok=True)
        _record_run(folder, "training", settings, ran)
        trainer.save(init / "adapter")
        kept = _save_state(trainer, init, folder)
        _write_json(init / "load.json", {**getattr(trainer, "seconds", {}), "init": getattr(trainer, "init", None),
                                         **({"train_state": kept} if kept else {})})
        (init / "TRAINED").touch()
        last_state = init if kept else None  # where the latest optimizer state was saved
        start = 0
    else:  # the rounds trained before, as their records say: what the schedule and the soup count
        start = int(resumed["round"])
        d = init if start == 0 else folder.round(start - 1)
        last_state = d if (d / "train_state.pt").exists() else None
    applied: list[bool] = ["skipped" not in _read_json(folder.round(n) / "step.json") for n in range(start)]
    out: list[dict] = []
    for r in range(start, rounds):
        live.check()
        d = folder.round(r)
        made = sum(applied)
        rate = lr if schedule is None else cosine_lr(made, int(schedule.get("rounds") or rounds), lr,
                                                     warmup=int(schedule.get("warmup", 0)),
                                                     floor=float(schedule.get("floor", 0.0)))
        update = trainer.begin(drop_zero=not null)
        parts = RoundParts(folder, r, overlap=overlap)
        gapped: list[Row] = []  # the rows the trainer's gap reads, kept where it is read
        held: list[list[Row]] = []  # the round's parts as they came, for its later updates
        for rows in parts:
            if null:
                for row in rows:
                    row.advantage = 0.0
            if r == 0 or null:
                gapped.extend(rows)
            if updates > 1:
                held.append(rows)
            update.add(rows)
        if parts.rollout is None:  # refused by the sampler, or stopped: nothing moves
            update.discard()
            if folder.failed is not None:
                log(f"round {r:03d}: not trained, {folder.failed.splitlines()[0]}")
            elif (folder.ended("sampling") or {}).get("ended") == "lost":
                log(f"round {r:03d}: not trained, the sampling side is lost (no heartbeat)")
            elif (folder.ended("sampling") or {}).get("ended") == "rounds":
                log(f"round {r:03d}: not trained, the sampling side ended after its rounds (done.json)")
            return out
        rollout = parts.rollout
        counts = dict(rollout.get("row_counts") or {})
        if null:
            counts["null"] = True
        rec: dict = {"round": r, "policy": rollout.get("policy"), "rows": update.rows}
        if r == 0 or null:
            rec["gap"] = trainer.gap(RoundRows(rows=gapped, counts=counts))
        try:
            rec.update(update.finish(lr=rate, counts=counts))
        except refusals as why:
            rec.update(lr=rate, refused=list(getattr(why, "failures", [str(why)])),
                       mismatch=getattr(why, "mismatch", None))
            _write_json(d / "step.json", rec)
            folder.refuse(d)
            marked.append(why)
            raise
        if updates > 1 and "skipped" not in rec:
            again = []
            for _ in range(updates - 1):
                more = trainer.begin(drop_zero=not null, gated=False)
                for rows in held:
                    more.add(rows)
                again.append(more.finish(lr=rate))
            rec["again"] = again
        applied.append("skipped" not in rec)
        rec["updates"] = sum(applied)
        trainer.save(d / "adapter")  # the same adapter when the round moved nothing
        (d / "SAVED").touch()  # the sampling side serves it now, while the state is saved and the round recorded
        # (not "ADAPTER": a file system that ignores case, as macOS's does by default, takes that for the folder)
        kept = _save_state(trainer, d, folder)
        if kept:
            rec["train_state"] = kept
        rec.update(waited=round(parts.waited, 3), after_rolled=round(time.monotonic() - parts.rolled_at, 3))
        _write_json(d / "step.json", rec)
        (d / "TRAINED").touch()
        if kept:  # this round's state is written, recorded and trained: the one before it goes (`keep_train_states`)
            _drop_state(last_state, keep_train_states)  # after TRAINED, so a resume always finds the latest's
            last_state = d
        more = f", then loss {[a.get('loss') for a in rec['again']]}" if rec.get("again") else ""
        log(f"round {r:03d}: {update.rows} rows, lr {rate:.3g}, loss {rec.get('loss')}{more}, updates {rec['updates']}")
        out.append(rec)
    if soup_every is not None:
        picked_from = checkpoint_rounds(applied, soup_every)
        soup = folder.root / "soup"
        soup.mkdir(parents=True, exist_ok=True)
        if len(picked_from) < 3:
            info: dict = {"skipped": f"{len(picked_from)} rounds to pick from, fewer than three",
                          "rounds": picked_from}
        else:
            picks = soup_picks(picked_from)
            adapters = [folder.round(p) / "adapter" for p in picks]
            if soup_form == "served":
                from kilearn import peft

                published = [dict((publish or peft_publisher())(a, soup / "served" / f"{p:03d}"))
                             for a, p in zip(adapters, picks)]
                made = peft.soup([d["dir"] for d in published], SOUP_WEIGHTS, soup / "peft")
                written = {"digest": made["tensor_sha256"], "adapter": {"rank": published[0].get("rank")}}
            else:
                written = trainer.soup(adapters, SOUP_WEIGHTS, soup / "adapter", form=soup_form)
            info = {"rounds": list(picks), "steps": [sum(applied[: p + 1]) for p in picks],
                    "weights": list(SOUP_WEIGHTS), "form": soup_form, "digest": written.get("digest"),
                    "rank": (written.get("adapter") or {}).get("rank")}
        _write_json(soup / "soup.json", info)
    return out


# ------------------------------------------------------------------------------------------------------------ resume


def _set_aside(folder: Folder, r: int, to: Path) -> tuple[list[str], bool]:
    """Move what the run left after its last trained round `r` into `to` (their paths kept): how it ended (STOP,
    FAILED, done.json, ENDED.<side>), a soup, the training side's records of round r + 1 (it never finished it), and
    round r + 1 itself unless it was rolled whole (ROLLED, not REFUSED: its rows were sampled from round r's adapter
    and train as they are). The sampling side may have served round r + 1's adapter already (it is SAVED before its
    state is): the record of serving it (next.json) goes with it, and so does round r + 2, which may have started
    from it. Rounds after that cannot have started; any that did go too. Returns the paths moved and whether round
    r + 1 was kept."""
    moved: list[str] = []

    def move(path: Path) -> None:
        if path.exists():
            rel = path.relative_to(folder.root)
            (to / rel).parent.mkdir(parents=True, exist_ok=True)
            os.replace(path, to / rel)
            moved.append(rel.as_posix())

    for name in ("STOP", "FAILED", "done.json", "soup"):
        move(folder.root / name)
    nxt = folder.round(r + 1)
    kept = (nxt / "ROLLED").exists() and not (nxt / "REFUSED").exists()
    if kept:
        for name in ("SAVED", "next.json", "adapter", "step.json", "train_state.pt", "train_state.pt.tmp",
                     "TRAINED"):  # the marker first: it never stands without what it marks
            move(nxt / name)
    later = sorted(int(p.name) for p in folder.root.iterdir() if p.is_dir() and p.name.isdigit())
    for n in later:
        if n > r + 1 or (n == r + 1 and not kept):
            move(folder.round(n))
    for name in ("ENDED.training", "ENDED.sampling"):  # last: a resume that dies before here can be started again
        move(folder.root / name)
    return moved, kept


def _resume_training(folder: Folder, trainer: RoundTrainer, settings: Mapping[str, Any], ran: Mapping[str, Any], *,
                     live: _Live, log: Callable[[str], None]) -> dict:
    """Resume the training side of the run in `folder` (`train_rounds(resume=True)`): checked first, nothing written
    until every check passed but this side's heartbeat, which it holds once both sides of the earlier run have ended
    (`live`); then the trainer takes back its last trained round's adapter and state, what the run left after that
    round is set aside, and the resume is recorded (resumes/NNN/resume.json, with what this side runs on now: `ran`),
    which the sampling side waits for. Returns that record."""
    try:
        run = _read_json(folder.init / "run.json")
    except FileNotFoundError:
        raise ValueError(f"{folder.root} holds training records but no init/run.json: not a run this side can "
                         "resume") from None
    held = run.get("training")
    if run.get("schema") != RUN_SCHEMA or held is None:
        raise ValueError(f"{folder.root}/init/run.json is not a {RUN_SCHEMA} record with training settings")
    want = _plain(settings)
    differ = _differ(held, want, "training")
    if differ:
        raise ValueError(f"a resumed run is the run it was: these training settings differ from init/run.json's: "
                         f"{differ}")
    if not (folder.init / "TRAINED").exists():
        raise ValueError(f"nothing to resume in {folder.root}: round 0's adapter was never saved (no init/TRAINED); "
                         "start a new rounds folder")
    rounds, soup_every = int(want["rounds"]), want.get("soup_every")

    def last_trained() -> int:
        r = _last_trained(folder)
        if r >= rounds - 1 and (soup_every is None or (folder.root / "soup" / "soup.json").exists()):
            raise ValueError(f"nothing to resume in {folder.root}: all {rounds} rounds are trained"
                             + ("" if soup_every is None else ", and souped"))
        return r

    last_trained()  # a run that finished is refused at once
    _wait_ended(folder, log)
    live.claim(resuming=True)  # one process resumes the training side: a second one is refused here
    r = last_trained()  # read again: a side still ending may train a round, and drop the state before it, meanwhile
    d = folder.init if r < 0 else folder.round(r)
    record = _read_json(d / ("load.json" if r < 0 else "step.json")).get("train_state")
    state_path: Path | None = None
    if callable(getattr(trainer, "save_state", None)):
        if record is None:
            raise ValueError(f"{d.name} was saved without the trainer's state (its record holds no train_state): "
                             "this run cannot be resumed to the bit")
        state_path = d / record["file"]
        if not state_path.exists():
            raise ValueError(f"{state_path} is not there: the state of the last round trained is needed to resume")
        found = sha256_file(state_path)
        if found["sha256"] != record["sha256"]:
            raise ValueError(f"{state_path} is not the state that round recorded: sha256 {found['sha256'][:12]}, "
                             f"recorded {record['sha256'][:12]}")
    resume = getattr(trainer, "resume", None)
    if not callable(resume):
        raise TypeError(f"{type(trainer).__name__} cannot take back a saved adapter and state (no `resume`)")
    taken = resume(d / "adapter", state_path)
    live.check()  # still this side's, before anything moves
    made = folder.root / "resumes"
    k = max((int(p.name) for p in made.iterdir() if p.name.isdigit()), default=0) + 1 if made.is_dir() else 1
    to = _resume_dir(folder, k)
    to.mkdir(parents=True)  # before anything moves: a sampling side told to resume sees a resume under way
    moved, kept = _set_aside(folder, r, to / "set_aside")
    out = {"resume": k, "round": r + 1, "from": d.name, "rolled": kept, "set_aside": moved, "time": _now(),
           "trainer": taken, **ran}
    try:
        _write_json(to / "resume.json", out)  # last: the sampling side waits for it
    except BaseException:
        for name in ("ENDED.training", "ENDED.sampling"):  # the sides ended as they had: the run resumes again
            if (to / "set_aside" / name).exists():
                os.replace(to / "set_aside" / name, folder.root / name)
        raise
    live.resumed()
    log(f"resumed at round {r + 1:03d} from {d.name}'s adapter and state" + (", its rows kept" if kept else "")
        + (f"; set aside {len(moved)} paths in {to}" if moved else ""))
    return out
