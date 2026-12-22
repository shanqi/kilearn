"""The runner: one recipe, one backend, one run folder (run/README.md, "The runner").

The manifest is written before step 0; every optimizer step writes one metrics line; evaluations and checkpoints
are events; the verdict is the summary. A negative control named in the recipe runs after the main run as its own
folder, with the labels shuffled, and the main run's summary links to it. The main run's session is released before
the control loads the base again, and a run whose training finished can be concluded from its folder if the control
or the verdict failed. Nothing here knows which workload runs: that is kilearn's loop; the runner owns schedule,
cadence, records and refusals.
"""

from __future__ import annotations

import json
import os
import shutil
import time
import traceback
from pathlib import Path
from typing import Any, Mapping

import torch
from kilearn import adapters as ka
from kilearn import checkpoint as ck
from kilearn import signals as ks
from kilearn import spec
from kilearn.data import DataExhausted
from kilearn_run import signals as ls
from kilearn_run import site
from kilearn_run.data import compiled
from kilearn_run.data.stream import PAIR_ROLE, PairStream, SoftStream, Stream, shuffled_labels
from kilearn_run.device import Backend, Session, backend_for
from kilearn_run.hashing import sha256_file, sha256_json
from kilearn_run.recipe import Recipe
from kilearn_run.recipe import from_record as recipe_from_record
from kilearn_run.run import convergence
from kilearn_run.run.folder import RunFolder, run_id
from kilearn_run.run.schedule import lr_at

__all__ = ["Runner", "adapter_masters", "build_signal", "build_signals", "judged", "load_train_state", "rejudge",
           "save_train_state", "stream_class", "take_back_full", "train_state"]


SIGNALS = {"ce": lambda spec: ks.CrossEntropy(),
           "pair": lambda spec: ls.PairPreference(beta=float(spec.beta), ce=float(spec.ce)),
           "soft": lambda spec: ls.SoftTargets(),
           "closed_set": lambda spec: ks.ClosedSet(smoothing=float(spec.smoothing), avoid=float(spec.avoid),
                                                    avoid_floor=float(spec.avoid_floor or 0.0))}
OWN_LOOP = ("closed_set",)  # built here for a project's loop; a compiled set has no candidates to train them on


def build_signal(spec) -> object:
    """One recipe signal as kilearn's: its kind, times its coefficient when it has one (`Weighted`)."""
    signal = SIGNALS[spec.kind](spec)
    return signal if spec.coefficient is None else ks.Weighted(signal, float(spec.coefficient))


def build_signals(recipe: Recipe) -> list:
    return [build_signal(s) for s in recipe.signals]


def stream_class(recipe: Recipe, dataset: Mapping):
    """A pair set is read two rows at a time and trains only with the pair signal; any other set only without it.
    Which signal trains on which stream is kilearn's signal registry (kilearn_run.signals registers the pair and soft
    signals); the refusal says it in a recipe's terms. A signal kind a project registered for its own loop
    (`recipe.register_signal_kind`) is not trained here."""
    from kilearn_run import recipe as rc

    kinds = [s.kind for s in recipe.signals]
    theirs = [k for k in kinds if k not in SIGNALS or k in OWN_LOOP]
    if theirs:
        kind = theirs[0]
        said = rc.trains_on(kind) or f"{rc.signal_kinds().get(kind)}'s own loop"
        raise ValueError(f"the {kind} signal trains on {said}, not on a compiled set")
    pairs, soft = bool(dataset["source"].get("pairs")), bool(dataset["source"].get("soft"))
    signals = build_signals(recipe)
    for stream in [name for name, is_one in (("pairs", pairs), ("soft", soft)) if is_one] or ["rows"]:
        try:
            spec.check_stream(signals, stream)
        except ValueError as refused:  # said as before: the pair rule first, then the soft one
            alone = lambda kind: kinds == [kind]  # noqa: E731
            what = ("pair" if pairs != alone("pair") else "soft" if soft != alone("soft")
                    else "pair" if "pair" in kinds else "soft")
            made, is_set = ("kilearn_run.data.pairs", pairs) if what == "pair" else ("kilearn_run.data.soft", soft)
            raise ValueError(f"the {what} signal trains on a {what} set ({made}), alone, and a {what} set trains "
                             f"with nothing else: this set is {'a' if is_set else 'not a'} {what} set and the "
                             f"recipe's signals are {kinds}") from refused
    if pairs and recipe.controls:
        raise ValueError("a pair set has no shuffled-labels control: its loss compares two replies")
    if soft and recipe.controls:
        raise ValueError("a soft set has no shuffled-labels control: its labels carry the teacher's probabilities")
    return PairStream if pairs else SoftStream if soft else Stream


def expected_lrs(recipe: Recipe) -> dict[int, float]:
    return {s: lr_at(s, recipe.schedule, lr=recipe.optimizer.lr, total_steps=recipe.steps) for s in range(recipe.steps)}


def judged(folder: RunFolder, *, control: RunFolder | None = None) -> dict:
    """A run's verdict from its folder, as the run judges it: against `control`, else the control its summary
    records (found beside the run when its runs folder was copied), and with C3's LR check against its recipe's
    schedule (the recipe its manifest records). Nothing is written."""
    previous = folder.summary or {}
    if control is None and previous.get("control_run"):
        named = Path(previous["control_run"])
        control = RunFolder(named if named.is_dir() else folder.path.parent / named.name)  # a copied runs folder
    recipe = recipe_from_record(folder.manifest["recipe"])
    return convergence.verdict(folder, control=control, expected_lr=expected_lrs(recipe))


def rejudge(run_dir: str | Path, *, reason: str, control: str | Path | None = None) -> RunFolder:
    """The verdict of a concluded main run computed again from its folder (`judged`, against `control` when given)
    and recorded: a `verdict` event that names the one it follows, and a summary that carries the one it replaces.
    Nothing is loaded, trained or deleted."""
    folder = RunFolder(run_dir)
    manifest, previous = folder.manifest, folder.summary
    if manifest.get("control"):
        raise ValueError(f"{folder.path} is a control run; judge its main run")
    if previous is None:
        raise ValueError(f"{folder.path} has no summary; conclude it first")
    if not reason.strip():
        raise ValueError("a verdict recorded again says why")
    result = judged(folder, control=None if control is None else RunFolder(control))
    kept = {k: previous[k] for k in ("final_step", "final_checkpoint", "control_run", "last_metrics")}
    if control is not None:  # the summary names the control it was judged against
        kept["control_run"] = str(control)
    # the summary first: a folder it cannot be written into gets no event of a verdict it does not hold
    folder.amend_summary({**kept, "verdict": result, "text": convergence.summarize(result)}, reason=reason)
    folder.event("verdict", step=previous["final_step"], verdict=result["verdict"], reasons=result["reasons"],
                 rejudged=True, previous=previous["verdict"]["verdict"], reason=reason)
    return folder


class Runner:
    def __init__(self, recipe: Recipe, out_root: str | Path, *, backend: Backend | None = None,
                 records_dir: Path | None = None, name: str | None = None, control_of: str | None = None,
                 control: str | None = None):
        self.recipe = recipe
        self.out_root = Path(out_root)
        if name is not None and (not name or "/" in name or name in (".", "..")):  # one folder under out_root
            raise ValueError(f"a run's name is one folder under {self.out_root}: nonempty, without '/', not '.' or "
                             f"'..'; got {name!r}")
        self.backend = backend or backend_for(recipe.backend, run_options=recipe.run_options)
        self.records_dir = None if records_dir is None else Path(records_dir)  # None: the site's own
        self.name = name or run_id(recipe.name + (f"-control-{control}" if control else ""))
        self.control = control  # the control this run is: "shuffled_labels", or None for a main run
        self.control_of = control_of  # the main run's folder, when this is a control
        self.folder: RunFolder | None = None
        self._dataset: dict | None = None  # the compiled set's manifest, once `_ready` has read and verified it
        # how the process's global generators were seeded, by a command that owns the process (`kilearn-run train`);
        # None: as the caller left them, which a runner never changes
        self._global_rng: dict | None = None

    # --- setup -------------------------------------------------------------------------------------------------------

    def _ready(self) -> tuple[Path, dict]:
        """The run's folder and its compiled set, or the refusals that come before anything loads or is written: the
        folder there already, the set missing, edited or corrupted. `kilearn-run train` takes them before it says
        where the run is written; the set is read and verified once."""
        folder_path = self.out_root / self.name
        if folder_path.exists():
            raise FileExistsError(f"{folder_path} exists; runs are immutable")
        if self._dataset is None:
            self._dataset = compiled.read(self.recipe.data)
        return folder_path, self._dataset

    def _manifest(self, session: Session, dataset: Mapping, plan: Mapping) -> dict:
        seeded = {"global_rng": self._global_rng} if self._global_rng is not None else {}  # absent: left as found
        return {
            "schema": "kiln.run/1", "name": self.name, "recipe": self.recipe.to_dict(),
            "recipe_digest": self.recipe.digest,
            "base": {"path": str(session.loaded.artifact_dir), "digest": session.loaded.manifest["digest"],
                     "architecture": session.loaded.manifest["model"]["architecture"],
                     "precision": session.loaded.manifest["precision"], "base_dtype": session.loaded.base_dtype},
            "data": {"path": self.recipe.data, "digest": dataset["digest"],
                     "codec": {k: dataset["codec"][k] for k in ("tokenizer_sha256", "chat_codec_sha256")},
                     "splits": {k: v["examples"] for k, v in dataset["splits"].items()}},
            "backend": self.backend.facts(), "environment": site.environment(), "admission": session.admission,
            "trainable_parameters": sum(p.numel() for p in session.loaded.model.parameters() if p.requires_grad),
            "total_parameters": sum(p.numel() for p in session.loaded.model.parameters()),
            "plan": dict(plan), "control": self.control, "control_of": self.control_of, **seeded,
        }

    def _plan(self, dataset: Mapping) -> dict:
        split = dataset["splits"]["train"]
        avg = split["tokens"] / max(split["examples"], 1)
        rows = self.recipe.batch.rows
        return {"steps": self.recipe.steps, "rows_per_step": rows, "micro_batches": self.recipe.batch.micro_batches,
                "positions": self.recipe.batch.positions, "examples_seen": self.recipe.steps * rows,
                "epochs": self.recipe.steps * rows / max(split["examples"], 1),
                "tokens_estimate": int(self.recipe.steps * rows * avg), "avg_example_tokens": avg,
                "evaluations": (self.recipe.steps // self.recipe.eval.every + 1) if self.recipe.eval.every else 1,
                "checkpoints": (self.recipe.steps // self.recipe.checkpoint.every) if self.recipe.checkpoint.every
                else 0}

    # --- the run -----------------------------------------------------------------------------------------------------

    def _session(self) -> tuple[Session, Any, dict]:
        """The base loaded and the session prepared from the recipe, and what that cost (seconds by phase)."""
        recipe = self.recipe
        t0 = time.perf_counter()
        loaded = self.backend.load(recipe.base, base_dtype=recipe.base_dtype)
        t1 = time.perf_counter()
        session = self.backend.prepare(
            loaded, params=recipe.params, precision=recipe.precision, optimizer=recipe.optimizer,
            admit=site.admit_for(recipe.admission, self.records_dir), seed=recipe.seed,
            activation_checkpointing=recipe.activation_checkpointing, deterministic=recipe.deterministic,
            tf32=recipe.tf32, run_options=recipe.run_options)
        # what a run costs before its first step, in its events: on a node the 27B's epoch is shorter than its load
        before = {"load": t1 - t0, "prepare": time.perf_counter() - t1, "load_phases": dict(loaded.seconds),
                  "prepare_phases": dict(session.seconds)}
        return session, loaded, before

    def _streams(self, kind, loaded, dataset: Mapping, *, start: int = 0) -> tuple[Stream, list]:
        """The training stream from `start` (a data position: the order is a pure function of seed and position, so a
        resumed run reads what the run would have read) and the fixed held-out batches."""
        recipe = self.recipe
        micro = recipe.batch.rows // recipe.batch.micro_batches
        # a length-grouped block is 16 steps of rows: wide enough to sort well, and handed out in a seeded order
        train = kind(recipe.data, split="train", batch_size=micro, seed=recipe.seed, seq_len=recipe.batch.seq_len,
                     model_manifest=loaded.manifest, manifest=dataset, length_grouping=recipe.length_grouping,
                     grouping_batches=16 * recipe.batch.micro_batches, start=start)
        heldout = kind(recipe.data, split=recipe.eval.split, batch_size=micro, seed=recipe.seed,
                       seq_len=recipe.batch.seq_len, model_manifest=loaded.manifest, manifest=dataset)
        # under a positions budget the evaluation is packed to it too; its losses go back to the items' order
        eval_batches = heldout.fixed(recipe.eval.rows, positions=recipe.batch.positions)
        self._eval_order = heldout.fixed_order(recipe.eval.rows, positions=recipe.batch.positions)
        return train, eval_batches

    def run(self) -> RunFolder:
        recipe = self.recipe
        folder_path, dataset = self._ready()
        # which stream the set is read through, and so a recipe whose signals it cannot train refused, before the
        # model loads: on a node that load is minutes of a 27B
        Stream = stream_class(recipe, dataset)  # noqa: N806  for a pair set, rows and positions count pairs
        session, loaded, before = self._session()
        train, eval_batches = self._streams(Stream, loaded, dataset)
        signals = build_signals(recipe)
        codec = {k: dataset["codec"][k] for k in ("tokenizer_sha256", "chat_codec_sha256")}
        plan = self._plan(dataset)
        # the backend facts in the manifest are taken after prepare: they show the settings the run used
        folder = self.folder = RunFolder.create(folder_path, self._manifest(session, dataset, plan))
        folder.event("start", step=0, plan=plan, seconds=before)
        try:
            self._preflight_save(session, folder, data_sha256=dataset["digest"], codec=codec)
            self._evaluate(session, folder, eval_batches, step=0, split=recipe.eval.split)
            final_step, final = self._train(session, folder, train, eval_batches, signals, start=0, checkpoints=[],
                                            data_sha256=dataset["digest"], codec=codec)
        except BaseException as error:
            self._fail(folder, session.run.next_step, error)
            raise
        # Nothing of this run stays on the device past its final checkpoint: a control builds the base again, and two
        # copies of a 27B do not fit one H200, so a run that kept its own would end there, after its adapter is
        # saved.
        del session, loaded
        self.backend.release()
        return self._conclude(folder, final_step=final_step, final=final)

    def _train(self, session: Session, folder: RunFolder, train: Stream, eval_batches, signals, *, start: int,
               checkpoints: list[Path], data_sha256: str, codec: Mapping) -> tuple[int, Path]:
        """The steps from `start` to the recipe's last, then the final evaluation and checkpoint: the step, and the
        final checkpoint's folder. `checkpoints` are the run's kept checkpoints, oldest first, which it prunes."""
        recipe = self.recipe
        for step in range(start, recipe.steps):
            lr = lr_at(step, recipe.schedule, lr=recipe.optimizer.lr, total_steps=recipe.steps)
            try:
                batches = train.step(recipe.batch.micro_batches, positions=recipe.batch.positions,
                                     passes=self.backend.replicas)
            except DataExhausted as error:
                folder.event("data_exhausted", step=step, detail=str(error))
                break
            if self.control == "shuffled_labels":
                batches = [shuffled_labels(b, seed=recipe.seed, step=step * 1000 + i)
                           for i, b in enumerate(batches)]
            self.backend.synchronize()
            t0 = time.perf_counter()
            metrics = self.backend.step(session, batches, signals, max_grad_norm=recipe.max_grad_norm, lr=lr)
            self.backend.synchronize()
            seconds = time.perf_counter() - t0
            tokens = sum(int(b.input_ids.numel()) for b in batches)
            supervised = sum(int(b.loss_mask.sum()) for b in batches)
            folder.metric(step=step, loss=metrics.loss, weight=metrics.weight, grad_norm=metrics.grad_norm, lr=lr,
                          tokens=tokens, supervised_tokens=supervised, seconds=seconds,
                          forward_passes=len(batches), positions=max(int(b.input_ids.numel()) for b in batches),
                          tokens_per_second=tokens / seconds if seconds > 0 else None, memory=self.backend.memory(),
                          quarantined=list(metrics.quarantined), data_position=train.position, epoch=train.epoch)
            for name in metrics.quarantined:
                folder.event("quarantine", step=step, partition=name)
            done = step + 1
            if recipe.eval.every and done % recipe.eval.every == 0 and done < recipe.steps:
                self._evaluate(session, folder, eval_batches, step=done, split=recipe.eval.split)
            if recipe.checkpoint.every and done % recipe.checkpoint.every == 0 and done < recipe.steps:
                checkpoints.append(self._checkpoint(session, folder, train, step=done, data_sha256=data_sha256,
                                                    codec=codec))
                self._prune(checkpoints, keep=recipe.checkpoint.keep, folder=folder)
            folder.heartbeat(done)
        final_step = session.run.next_step
        self._evaluate(session, folder, eval_batches, step=final_step, split=recipe.eval.split)
        final = self._checkpoint(session, folder, train, step=final_step, data_sha256=data_sha256, codec=codec,
                                 final=True)
        return final_step, final

    def _conclude(self, folder: RunFolder, *, final_step: int, final: Path) -> RunFolder:
        """The controls, the verdict and the summary of a run whose training is complete and whose session is gone."""
        recipe = self.recipe
        try:
            control_folder = None
            if self.control is None and "shuffled_labels" in recipe.controls:
                control_folder = self._run_control("shuffled_labels", folder)
            result = judged(folder, control=control_folder)
            folder.event("verdict", step=final_step, **{"verdict": result["verdict"], "reasons": result["reasons"]})
            folder.write_summary({"verdict": result, "text": convergence.summarize(result), "final_step": final_step,
                                  "final_checkpoint": str(final),
                                  "control_run": str(control_folder.path) if control_folder else None,
                                  "last_metrics": folder.metrics()[-1] if folder.metrics() else None})
            folder.set_status("finished", step=final_step)
            return folder
        except BaseException as error:
            self._fail(folder, final_step, error)
            raise

    @classmethod
    def conclude(cls, run_dir: str | Path, *, backend: Backend | None = None,
                 records_dir: Path | None = None) -> RunFolder:
        """Finish a main run whose training completed and whose conclusion did not: the final checkpoint is on disk
        and a control or the verdict failed after it. The recipe is the one in the run's manifest; the controls run
        again under a new name (the failed control's folder stays, runs are immutable); nothing is trained twice."""
        return cls._concluding(run_dir, backend=backend, records_dir=records_dir)

    @classmethod
    def _concluding(cls, run_dir: str | Path, *, backend: Backend | None = None, records_dir: Path | None = None,
                    global_rng: dict | None = None) -> RunFolder:
        """`conclude`, with how a command that owns its process seeded the global generators (`global_rng`), which a
        control it trains records in its manifest; None: as the caller left them."""
        folder = RunFolder(run_dir)
        manifest = folder.manifest
        if manifest.get("control"):
            raise ValueError(f"{folder.path} is a control run; conclude its main run")
        if folder.summary is not None:
            raise ValueError(f"{folder.path} has a summary; it is already concluded")
        finals = [e for e in folder.events() if e["kind"] == "checkpoint" and e.get("final")]
        final = folder.path / "checkpoints" / "final"
        if not finals or not (final / "artifact").is_dir():
            raise ValueError(f"{folder.path} has no final checkpoint; its training did not complete, so there is "
                             "nothing to conclude: run the recipe again")
        recipe = recipe_from_record(manifest["recipe"])
        if sha256_json(manifest["recipe"]) != manifest["recipe_digest"]:
            raise ValueError(f"the recipe in {folder.path}'s manifest no longer has the digest recorded beside it")
        runner = cls(recipe, folder.path.parent, backend=backend, records_dir=records_dir, name=folder.path.name)
        runner.folder, runner._global_rng = folder, global_rng
        final_step = finals[-1]["step"]
        failures = [e for e in folder.events() if e["kind"] == "failure"]
        folder.event("conclude_resumed", step=final_step, after=failures[-1]["error"][:300] if failures else None)
        folder.set_status("running", step=final_step)
        return runner._conclude(folder, final_step=final_step, final=final)

    @classmethod
    def resume(cls, run_dir: str | Path, *, backend: Backend | None = None, records_dir: Path | None = None,
               gone: bool = False) -> RunFolder:
        """Continue a main run whose training stopped before its final checkpoint (it failed, or its process is gone),
        in its own folder, from its latest checkpoint: the recipe is the one in its manifest, on the same base and
        compiled set; the weights, the optimizer's state, the step counts, the data position and the global
        generators are taken back, so on the same backend the steps from there are the ones the run would have made,
        to the bit. What the stopped attempt wrote after that checkpoint (its metrics, its events, a checkpoint it did
        not finish) is set aside under resumes/NNN/, a `resumed` event records the resume, and the run goes on to its
        final checkpoint, controls and verdict as `run` does. Refused, before anything is loaded or written: a control
        (it is trained again by concluding its main run), a run that has its final checkpoint (`conclude` it), one
        without a checkpoint, one whose recorded recipe no longer has its digest, and one whose status says it is
        running unless `gone` says its process is gone."""
        return cls._resuming(run_dir, backend=backend, records_dir=records_dir, gone=gone)

    @classmethod
    def _resuming(cls, run_dir: str | Path, *, backend: Backend | None = None, records_dir: Path | None = None,
                  gone: bool = False, global_rng: dict | None = None) -> RunFolder:
        """`resume`, with how a command that owns its process seeded the global generators (`global_rng`), which a
        control it trains records in its manifest."""
        folder = RunFolder(run_dir)
        manifest, events, status = folder.manifest, folder.events(), folder.status
        if manifest.get("control"):
            raise ValueError(f"{folder.path} is a control run: a control is trained again by concluding its main run")
        if folder.summary is not None:
            raise ValueError(f"{folder.path} has a summary; it is already concluded")
        if any(e["kind"] == "checkpoint" and e.get("final") for e in events):
            raise ValueError(f"{folder.path} has its final checkpoint: its training completed, so nothing is trained "
                             "again; conclude it")
        if status["state"] == "running" and not gone:
            raise ValueError(f"{folder.path}'s status says it is running (step {status['step']}, heartbeat "
                             f"{status['heartbeat']}): resume it once its process is gone, and say so (gone)")
        if sha256_json(manifest["recipe"]) != manifest["recipe_digest"]:
            raise ValueError(f"the recipe in {folder.path}'s manifest no longer has the digest recorded beside it")
        made = [e for e in events if e["kind"] == "checkpoint" and _checkpoint_dir(folder, e["step"]).is_dir()]
        if not made:
            raise ValueError(f"{folder.path} has no checkpoint to resume from: run the recipe again")
        recipe = recipe_from_record(manifest["recipe"])
        runner = cls(recipe, folder.path.parent, backend=backend, records_dir=records_dir, name=folder.path.name)
        runner.folder, runner._global_rng = folder, global_rng
        return runner._resume(folder, made[-1])

    def _resume(self, folder: RunFolder, checkpoint: Mapping) -> RunFolder:
        recipe, manifest = self.recipe, folder.manifest
        step = int(checkpoint["step"])
        target = _checkpoint_dir(folder, step)
        if checkpoint.get("train_state") is not None:  # an adapter's, beside it: the bytes its event recorded
            found = sha256_file(target / "train_state.pt")
            if {k: found[k] for k in ("sha256", "bytes")} != {k: checkpoint["train_state"][k] for k in ("sha256",
                                                                                                       "bytes")}:
                raise ValueError(f"{target / 'train_state.pt'} is not the state its checkpoint event recorded")
        state = load_train_state(target)  # a full checkpoint's is verified with its artifact
        if state.get("step") != step or state.get("data_position") is None:
            raise ValueError(f"{target}'s train state is not step {step}'s with a data position")
        dataset = self._dataset = compiled.read(recipe.data)
        if dataset["digest"] != manifest["data"]["digest"]:
            raise ValueError(f"{recipe.data} is not the compiled set the run trained on: digest "
                             f"{dataset['digest'][:12]}, recorded {manifest['data']['digest'][:12]}")
        kind = stream_class(recipe, dataset)
        session, loaded, before = self._session()
        if loaded.manifest["digest"] != manifest["base"]["digest"]:
            raise ValueError(f"{recipe.base} is not the base the run trained: digest {loaded.manifest['digest'][:12]}, "
                             f"recorded {manifest['base']['digest'][:12]}")
        model = loaded.model
        if isinstance(session.params, ka.LoRA):
            masters = state.get("masters")
            if masters is None and adapter_masters(model):
                raise ValueError(f"{target}'s train state keeps no masters (an earlier kilearn-run saved it): on a "
                                 "base held in bf16 the run cannot be resumed to the bit")
            from kilearn_run.stages.rollout import load_init_adapter

            load_init_adapter(model, target / "artifact", loaded.manifest, recipe.params)
            live = ka.adapter_state(model)
            if not set(masters or {}) <= set(live):
                raise ValueError(f"{target}'s masters are not this session's adapter tensors")
            with torch.no_grad():
                for name, t in (masters or {}).items():
                    if t.shape != live[name].shape or t.dtype != live[name].dtype:
                        raise ValueError(f"{target}: master {name} is {t.dtype} {tuple(t.shape)}, the session's "
                                         f"{live[name].dtype} {tuple(live[name].shape)}")
                    live[name].copy_(t.to(live[name].device))
        else:
            take_back_full(model, target / "artifact", parent=loaded.manifest["digest"])
        self.backend.restore(session, {"optimizer": state["optimizer"], "quarantined": state.get("quarantined"),
                                       "next_step": state.get("next_step", step)})
        self.backend.share(session)
        train, eval_batches = self._streams(kind, loaded, dataset, start=int(state["data_position"]))
        signals = build_signals(recipe)
        codec = {k: dataset["codec"][k] for k in ("tokenizer_sha256", "chat_codec_sha256")}
        # everything is taken back: now the stopped attempt's records after the checkpoint are set aside
        k, aside, failure = _set_aside(folder, step)
        folder.event("resumed", step=step, resume=k, checkpoint=str(target), set_aside=aside,
                     after=None if failure is None else failure.get("error", "")[:300], rng="rng" in state,
                     backend=self.backend.facts(), environment=site.environment(), seconds=before)
        folder.set_status("running", step=step)
        checkpoints = sorted(p for p in (folder.path / "checkpoints").iterdir() if _step_of(p) is not None)
        if "rng" in state:  # last: the next step finds the generators as the run's next step found them
            ck.restore_rng_state(state["rng"])
        try:
            final_step, final = self._train(session, folder, train, eval_batches, signals, start=step,
                                            checkpoints=checkpoints, data_sha256=dataset["digest"], codec=codec)
        except BaseException as error:
            self._fail(folder, session.run.next_step, error)
            raise
        del session, loaded, model
        self.backend.release()
        return self._conclude(folder, final_step=final_step, final=final)

    @staticmethod
    def _fail(folder: RunFolder, step: int, error: BaseException) -> None:
        folder.event("failure", step=step, error=repr(error)[:2000], traceback=traceback.format_exc()[-4000:])
        folder.set_status("failed", step=step, detail=repr(error)[:500])

    # --- pieces ------------------------------------------------------------------------------------------------------

    def _evaluate(self, session: Session, folder: RunFolder, batches, *, step: int, split: str) -> None:
        if not batches:
            return
        self.backend.synchronize()
        t0 = time.perf_counter()
        losses = self.backend.evaluate(session, batches)
        self.backend.synchronize()
        extra = {}
        if PAIR_ROLE in batches[0].fields:
            # A pair set's rows come two by two. The item is the pair, its loss the chosen reply's, as in a plain
            # set; beside it, how often the model gives the chosen reply more probability than the rejected one.
            tokens = [int(n) for b in batches for n in b.loss_mask.sum(1).tolist()]
            total = [-loss * n for loss, n in zip(losses, tokens)]
            margins = [c - r for c, r in zip(total[0::2], total[1::2])]
            extra = {"pair_accuracy": sum(m > 0 for m in margins) / len(margins),
                     "pair_margin": sum(margins) / len(margins)}
            losses = losses[0::2]
        losses = [loss for _, loss in sorted(zip(self._eval_order, losses))]
        mean = sum(losses) / len(losses)
        folder.event("eval", step=step, split=split, mean=mean, losses=losses, items=len(losses),
                     seconds=time.perf_counter() - t0, **extra)

    def _preflight_save(self, session: Session, folder: RunFolder, *, data_sha256: str, codec: Mapping) -> None:
        """Save the adapter once before step 0 and discard it. An adapter save proves the base against its manifest
        (every tensor's hash and the realized config) and writes the adapter in its storage dtype; a run that fails
        in that path would otherwise fail only at its first checkpoint, after its first steps. The save takes about
        147 s on a 27B and the adapter is megabytes, so it runs first. A full checkpoint has no such proof and writes the whole model,
        so it is not rehearsed; a control run repeats a path its main run has already taken."""
        if not isinstance(session.params, ka.LoRA) or self.control is not None:
            return
        target = folder.path / "checkpoints" / "preflight"
        target.mkdir(parents=True)
        rng = ck.capture_rng_state()
        self.backend.synchronize()
        t0 = time.perf_counter()
        try:
            manifest = self.backend.save(session, target / "artifact", step=0, data_sha256=data_sha256,
                                         train_state=None, codec=codec)
        finally:
            ck.restore_rng_state(rng)
        shutil.rmtree(target)
        folder.event("checkpoint_preflight", step=0, artifact_kind=manifest["kind"],
                     seconds=time.perf_counter() - t0)

    def _checkpoint(self, session: Session, folder: RunFolder, train: Stream, *, step: int, data_sha256: str,
                    codec: Mapping, final: bool = False) -> Path:
        name = "final" if final else f"step-{step:07d}"
        target = folder.path / "checkpoints" / name
        target.mkdir(parents=True)
        state = {**train_state(session, step=step, run=folder.path, data_position=train.position),
                 "next_step": session.run.next_step}
        is_adapter = isinstance(session.params, ka.LoRA)
        manifest = self.backend.save(session, target / "artifact", step=step, data_sha256=data_sha256,
                                     train_state=None if is_adapter else state, codec=codec)
        record: dict[str, Any] = {"step": step, "path": str(target / "artifact"), "digest": manifest["digest"],
                                  "artifact_kind": manifest["kind"], "final": final}
        if is_adapter:
            # What resumes the run lives beside the adapter, hashed here (`resume`): the adapter is written as it
            # serves, so the A and B that train wider than that (fp32 masters on a base held in bf16) go here too, and
            # the global generators as the next step finds them, after the save (a full checkpoint's save keeps both).
            state.update(masters=adapter_masters(session.loaded.model), rng=ck.capture_rng_state())
            record["train_state"] = save_train_state(state, target / "train_state.pt")
        folder.event("checkpoint", **record)
        return target

    def _prune(self, checkpoints: list[Path], *, keep: int, folder: RunFolder) -> None:
        while len(checkpoints) > keep:
            old = checkpoints.pop(0)
            shutil.rmtree(old)
            folder.event("checkpoint_removed", path=str(old))

    def _run_control(self, control: str, main: RunFolder) -> RunFolder:
        base = main.path.name + f"-control-{control}"
        name, attempt = base, 1
        while (self.out_root / name).exists():  # a control that failed keeps its folder; the next one is numbered
            attempt += 1
            name = f"{base}-{attempt}"
        runner = Runner(self.recipe, self.out_root, backend=self.backend, records_dir=self.records_dir,
                        name=name, control=control, control_of=str(main.path))
        runner._global_rng = self._global_rng  # the same process, seeded once
        main.event("control_start", control=control, run=runner.name)
        folder = runner.run()
        main.event("control_done", control=control, run=str(folder.path),
                   verdict=(folder.summary or {}).get("verdict", {}).get("verdict"))
        return folder


def _checkpoint_dir(folder: RunFolder, step: int) -> Path:
    return folder.path / "checkpoints" / f"step-{step:07d}"


def _step_of(path: Path) -> int | None:
    """The step of a mid-run checkpoint's folder (step-NNNNNNN), or None for any other name."""
    name = path.name
    return int(name[5:]) if name.startswith("step-") and name[5:].isdigit() else None


def _set_aside(folder: RunFolder, step: int) -> tuple[int, list[str], dict | None]:
    """Move what a stopped attempt wrote after its checkpoint at `step` into resumes/NNN/ (the next number): its
    metrics lines from `step` on, its events after that checkpoint's event and the removals that followed it, and any
    checkpoint folder after it (one it did not finish, or its final). The metrics and events files are rewritten
    whole, so a reader sees one or the other. Returns the number, what was set aside and the last failure event in
    it."""
    from kilearn_run.files import write_text

    root = folder.path / "resumes"
    k = max((int(p.name) for p in root.iterdir() if p.name.isdigit()), default=0) + 1 if root.is_dir() else 1
    to = root / f"{k:03d}"
    to.mkdir(parents=True)
    aside: list[str] = []

    def split(name: str, keeps) -> list[dict]:
        path = folder.path / name
        if not path.exists():
            return []
        kept, moved, records = [], [], []
        cut = False
        for line in path.read_text(encoding="utf-8").splitlines(keepends=True):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:  # a line the attempt was writing when it stopped
                moved.append(line if line.endswith("\n") else line + "\n")
                continue
            cut = cut or not keeps(record)
            (moved if cut else kept).append(line)
            if cut:
                records.append(record)
        if moved:
            write_text(to / name, "".join(moved))
            write_text(path, "".join(kept))
            aside.append(f"{name}: {len(moved)} lines")
        return records

    split("metrics.jsonl", lambda m: m.get("step", 0) < step)
    seen = {"checkpoint": False}

    def before_cut(e: dict) -> bool:
        if seen["checkpoint"]:
            return e.get("kind") == "checkpoint_removed"
        if e.get("kind") == "checkpoint" and e.get("step") == step and not e.get("final"):
            seen["checkpoint"] = True
        return True

    events = split("events.jsonl", before_cut)
    for path in sorted((folder.path / "checkpoints").iterdir()):
        at = _step_of(path)
        if at is None or at > step:  # final, preflight, or one after the checkpoint resumed from
            (to / "checkpoints").mkdir(exist_ok=True)
            os.replace(path, to / "checkpoints" / path.name)
            aside.append(f"checkpoints/{path.name}")
    failures = [e for e in events if e.get("kind") == "failure"]
    return k, aside, failures[-1] if failures else None


def adapter_masters(model) -> dict:
    """Each LoRA A and B that trains in a wider dtype than the adapter is written in (on a base held in bf16, its fp32
    master), by its name in `kilearn.adapters.adapter_state`, on the CPU: what a saved adapter alone does not hold to
    resume from exactly. Empty on an fp32 base."""
    return {f"{name}.{ab}.weight": getattr(m, ab).weight.detach().cpu().clone()
            for name, m in ka.adapted_modules(model).items() for ab in ("lora_A", "lora_B")
            if getattr(m, ab).weight.dtype != m.weight.dtype}


def take_back_full(model, artifact_dir: str | Path, *, parent: str) -> dict:
    """A full checkpoint's weights copied into `model` in place, so its optimizer keeps its parameters: the artifact
    verified as kilearn loads one (its header, then every tensor as read), a checkpoint of base `parent`, with
    exactly the model's tensors, names, shapes and dtypes (nothing is cast). Returns its manifest."""
    from kilearn import manifest as mf
    from kilearn import model as km
    from safetensors.torch import load_file

    artifact_dir = Path(artifact_dir)
    manifest = ck.verify(artifact_dir, mode="header")
    if manifest["kind"] != "checkpoint" or manifest["lineage"].get("parent") != parent:
        raise ValueError(f"{artifact_dir} is not a checkpoint of base {parent[:12]}")
    tensors = load_file(str(artifact_dir / ck.WEIGHTS_FILE))
    mismatches = mf.diff_tensors(manifest["tensors"], mf.tensor_entries(tensors))
    if mismatches:
        raise km.StrictLoadError(mismatches)
    live = km.stored_state(model)
    if set(tensors) != set(live):
        missing, extra = sorted(set(live) - set(tensors))[:3], sorted(set(tensors) - set(live))[:3]
        raise ValueError(f"{artifact_dir}'s tensors are not the model's: missing {missing}, unexpected {extra}")
    with torch.no_grad():
        for name, t in tensors.items():
            if t.shape != live[name].shape or t.dtype != live[name].dtype:
                raise ValueError(f"{artifact_dir}: {name} is {t.dtype} {tuple(t.shape)}, the model's "
                                 f"{live[name].dtype} {tuple(live[name].shape)}")
            live[name].copy_(t.to(live[name].device))
    return manifest


def train_state(session: Session, *, step: int, run: str | Path, data_position: Any = None) -> dict:
    """What resumes a session's training beside its weights: the optimizer's state, where its data had got to, the
    step, the partitions quarantined, and the run's folder. A full checkpoint's save takes it; an adapter's does not
    (kilearn's adapters.save), so it is written beside the adapter (`save_train_state`), by the runner and by the RL
    trainer (kilearn_run.stages.rollout.RLTrainer.save_state) alike."""
    return {"optimizer": session.optimizer.state_dict(), "data_position": data_position, "step": step,
            "quarantined": sorted(session.run.quarantined), "run": str(run)}


def save_train_state(state: Mapping, path: str | Path) -> dict:
    """`state` (`train_state`) written to `path` (torch.save, the sidecar `load_train_state` reads); its file, sha256
    and byte count. Written beside `path` and renamed into place, so a process that dies while writing leaves the
    state it had there before, not half of the new one."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)
    return {"file": str(path), **sha256_file(path)}


def load_train_state(checkpoint_dir: str | Path) -> dict:
    """The resume state of a checkpoint folder written by the runner: inside the artifact for a full checkpoint,
    beside it for an adapter (its hash is in the run's events)."""
    checkpoint_dir = Path(checkpoint_dir)
    sidecar = checkpoint_dir / "train_state.pt"
    if sidecar.exists():
        return torch.load(sidecar, map_location="cpu", weights_only=True)
    return ck.load_train_state(checkpoint_dir / "artifact")
