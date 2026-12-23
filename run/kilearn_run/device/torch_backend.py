"""The reference backend: kilearn's loop on one PyTorch device — cpu, mps or cuda:N (run/README.md, "Backends").

`prepare` ends in kilearn's `loop.start` (kilearn/loop.py, `start`), with admission through the caller's `admit`: the
policy and the support records that admit an architecture are the project's. A base stored in bf16 is loaded in its
stored dtypes and held in them by kilearn (`checkpoint.load(stored_dtypes=True)`), so kilearn's own master check covers
what trains in fp32 and lets the frozen base stay bf16. Everything after that is kilearn's `loop.step`.

How the run uses its device (which layers recompute, attention kernels, compiled classes, TF32, the MPS allocator,
rotary angles and pool) is `RunOptions`, built from the recipe over the project's defaults for the device
(`kilearn_run.device.defaults`).
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import gc
import math
import os
import platform
import subprocess
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch
from kilearn import adapters as ka
from kilearn import checkpoint as ck
from kilearn import loop, onboard
from kilearn import manifest as mf
from kilearn import model as km
from kilearn import params as kp
from kilearn import routing
from kilearn.loop import StepMetrics
from kilearn.signals import Batch, Signal, Teacher
from torch import nn

from kilearn_run.device import defaults as dd
from kilearn_run.device.base import Loaded, Session
from kilearn_run.device.options import ALLOC_ENV, RunOptions, rotary_angles_in_fp32
from kilearn_run.device.precision import assert_base_dtype
from kilearn_run.recipe import OptimizerSpec, ParamsSpec

__all__ = ["TorchBackend", "build_params", "cool", "drop_from_cache", "read_through", "restore_state", "seed_adapter",
           "shares_host_memory", "warm"]


DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}


class TorchBackend:
    streams = True  # a step's micro-batches may come a few at a time (begin, accumulate, finish)

    def __init__(self, device: str, *, run_options: Mapping | None = None):
        """`run_options` is the recipe's record (`RunOptions` fields), when the backend is built for a recipe. Its CUDA
        allocator setting is applied here: CUDA reads it once, when it starts, which is at `load` at the latest. The
        rest of a recipe's options are applied at `prepare`. On CUDA, with no allocator from the recipe, the project
        or the job's environment, kilearn-run's default is applied here (`defaults.CUDA_ALLOCATOR`)."""
        head = device.split(":")
        if head[0] not in ("cpu", "mps", "cuda"):
            raise ValueError(f"torch device must be cpu, mps or cuda[:N], got {device!r}")
        before = {name: os.environ.get(name) for name in ALLOC_ENV}  # put back if this backend is not built
        try:
            self._on_device(device, head[0], run_options)
        except BaseException:
            for name, value in before.items():  # a refused backend leaves no allocator setting for the next one
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
            raise
        self.device = torch.device(device)
        self.name = f"torch:{device}"
        self.replicas = 1
        self.options = self.device_options  # a recipe's, from `prepare` on
        self.run_options: dict = {}  # what the recipe gave, for the facts
        self.applied: dict = {}  # what the options did at `prepare`

    def _on_device(self, device: str, kind: str, run_options: Mapping | None) -> None:
        """What a backend does on its device before anything loads: the allocator setting CUDA reads when it starts
        (the recipe's, else the project's for the device, else on CUDA kilearn-run's default unless the job's
        environment sets one), then the project's other options there."""
        # the recipe's allocator first, before anything (the project's options included) can touch CUDA
        self.start_allocator = RunOptions.from_record({k: v for k, v in (run_options or {}).items()
                                                       if k == "allocator"}).allocator
        self.start_applied: dict = {}
        self.allocator_from: str | None = None  # where the allocator setting CUDA reads came from, for the facts
        if self.start_allocator is not None:
            self.start_applied = RunOptions(allocator=self.start_allocator).apply_process(device)
            self.allocator_from = "recipe"
        # the project's options on this device before any recipe (kilearn_run.device.defaults; its provider may refuse
        # here): on MPS the allocator's watermarks are set before anything touches the device, the rotary angles
        # wrapped at load, the pool trimmed around a step
        self.device_options = RunOptions(**dd.for_device(kind))
        if self.start_allocator is None and self.device_options.allocator is not None:
            # the project's allocator, when the recipe gives none: CUDA reads it once too, so it is set now, not at
            # prepare, after the load has started CUDA (where it could only be refused)
            self.start_allocator = self.device_options.allocator
            self.start_applied = RunOptions(allocator=self.device_options.allocator).apply_process(device)
            self.allocator_from = "project"
        if self.start_allocator is None and kind == "cuda":
            if any(name in os.environ for name in ALLOC_ENV):
                self.allocator_from = "environment"  # the job's own setting: CUDA reads it as it is
            else:
                # kilearn-run's default, when neither the recipe nor the project gives one: set now for the same reason
                self.start_applied = RunOptions(allocator=dd.CUDA_ALLOCATOR).apply_process(device)
                self.start_allocator, self.allocator_from = dd.CUDA_ALLOCATOR, "kilearn-run"
        self.mps_memory = None
        if kind == "mps":
            self.device_options.apply_process(device)
            self.mps_memory = {"high_watermark_ratio": self.device_options.mps_high_watermark,
                               "low_watermark_ratio": self.device_options.mps_low_watermark}
        if kind == "mps" and not torch.backends.mps.is_available():
            raise ValueError("torch:mps was asked for and MPS is not available on this machine")
        self._mps_peak, self._mps_early_trims = 0, 0
        self.mps_fp32_rotary: list[str] = []
        if kind == "cuda" and not torch.cuda.is_available():
            raise ValueError("torch:cuda was asked for and CUDA is not available on this machine")

    # --- facts -------------------------------------------------------------------------------------------------------

    def facts(self) -> dict:
        kind = self.device.type
        facts = {"backend": self.name, "device_type": kind, "torch": torch.__version__,
                 "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                 "tf32_matmul": torch.backends.cuda.matmul.allow_tf32, "threads": torch.get_num_threads()}
        if self.run_options:  # a recipe without run_options keeps the facts it had
            facts["run_options"] = dict(self.run_options)
            facts["run_options_applied"] = dict(self.applied)
        if kind == "cuda":
            props = torch.cuda.get_device_properties(self.device)
            facts |= {"device_name": props.name, "total_memory_bytes": props.total_memory,
                      "compute_capability": f"{props.major}.{props.minor}", "cuda": torch.version.cuda,
                      "bf16": torch.cuda.is_bf16_supported(), "shares_host_memory": shares_host_memory(self.device),
                      # the allocator setting CUDA read when it started, and where it came from: the recipe, the
                      # project, the job's environment, or kilearn-run's default
                      "allocator": {"settings": next((os.environ[n] for n in ALLOC_ENV if n in os.environ), None),
                                    "from": self.allocator_from}}
            # the card this process asks for when it asks no tensor's (`_make_current`)
            facts["current_device"] = torch.cuda.current_device()
        elif kind == "mps":
            facts |= {"device_name": _cpu_name(), "total_memory_bytes": _host_memory(),
                      "recommended_max_memory_bytes": torch.mps.recommended_max_memory(), "bf16": True,
                      "mps_memory": dict(self.mps_memory), "mps_fp32_rotary": list(self.mps_fp32_rotary)}
        else:
            facts |= {"device_name": _cpu_name(), "total_memory_bytes": _host_memory(), "bf16": True}
        return facts

    # --- load --------------------------------------------------------------------------------------------------------

    def load(self, artifact_dir: str | Path, *, base_dtype: str, cached: bool = False) -> Loaded:
        if base_dtype not in DTYPES:
            raise ValueError(f"base_dtype must be fp32 or bf16, got {base_dtype!r}")
        _make_current(self.device)  # before anything reaches the card
        seconds: dict = {}
        t0 = time.perf_counter()
        if not cached:  # `cached`: the caller has just read the weights file through, so replicas share one read
            warm(artifact_dir)
        t1 = time.perf_counter()
        # kilearn's strict load in the stored dtypes: names, shapes, dtypes and every tensor's hash, built without its
        # random fill, the realized config checked against the manifest. A bf16-stored base (fp32 islands in fp32)
        # comes back held in bf16 and frozen; with a device other than the CPU each tensor goes straight there.
        model, manifest = ck.load(artifact_dir, stored_dtypes=True,
                                  device=None if self.device.type == "cpu" else self.device)
        seconds.update(read=t1 - t0, load=time.perf_counter() - t1)
        model.requires_grad_(False)
        islands = onboard.fp32_modules(model, "bf16") if base_dtype == "bf16" else ()
        try:
            assert_base_dtype(model, base_dtype, islands)
        except ValueError as error:
            raise ValueError(f"{error}; the recipe declares base_dtype {base_dtype!r}: import the release in the "
                             "declared dtype, nothing is cast here") from None
        t0 = time.perf_counter()
        km.place(model, self.device, host=onboard.host_resident(model))  # a declared table stays in host memory
        self.synchronize()
        seconds["to_device"] = time.perf_counter() - t0
        if shares_host_memory(self.device):
            # The read-through above left the whole weights file in the page cache, and on a GPU that shares the
            # host's memory that cache competes with the run's own allocations. On a DGX Spark (GB10, 128 GB) a Qwen
            # 3.8 27B load left 45-48 GB cached and about 10 GB free, and twice the adapter save that follows stalled
            # copying a few small tensors off the card; once it sat for 17 minutes, and dropping the cache got it
            # going within a minute (2026-12-10). The model is on the card now, so the file's pages go.
            t0 = time.perf_counter()
            if cool(artifact_dir):
                seconds["drop_cache"] = time.perf_counter() - t0
        if self.device.type == "mps" and self.device_options.mps_fp32_rotary:
            self.mps_fp32_rotary = rotary_angles_in_fp32(model)
        return Loaded(model=model, manifest=manifest, artifact_dir=Path(artifact_dir), base_dtype=base_dtype,
                      seconds=seconds)

    # --- prepare -----------------------------------------------------------------------------------------------------

    def prepare(self, loaded: Loaded, *, params: ParamsSpec, precision: str, optimizer: OptimizerSpec,
                admit: Callable[[Any, str], dict], seed: int = 0, start_step: int = 0,
                quarantined: Sequence[str] = (), activation_checkpointing: bool = False,
                deterministic: bool = False, tf32: bool = False, run_options: Mapping | None = None) -> Session:
        model = loaded.model
        options = dd.run_options(self.device.type, run_options, activation_checkpointing=activation_checkpointing,
                                 deterministic=deterministic, tf32=tf32)
        if options.allocator is None and self.allocator_from == "kilearn-run":
            # kilearn-run's default, applied as the backend was built: a recipe that gives no allocator runs with it
            options = dataclasses.replace(options, allocator=self.start_allocator)
        started = {name: getattr(self.device_options, name) for name in dd.AT_START}
        if self.device.type == "mps" and any(getattr(options, n) != v for n, v in started.items()):
            raise ValueError(f"run_options {sorted(n for n, v in started.items() if getattr(options, n) != v)} are set "
                             f"when the backend starts on MPS and loads, before a recipe is known ({started}); a "
                             "recipe may restate them, not change them")
        if self.start_allocator is not None and options.allocator != self.start_allocator:
            raise ValueError(f"run_options allocator {options.allocator!r} differs from {self.start_allocator!r}, which "
                             "this backend applied when it was built (CUDA reads it once, when it starts); build the "
                             "backend for this recipe: backend_for(name, run_options=recipe.run_options)")
        # TensorFloat-32 changes what an fp32 matmul computes (10-bit mantissa inputs); it is a recipe decision,
        # recorded in the facts, and a parity check measures its effect against the reference fingerprint.
        RunOptions(tf32=options.tf32).apply_process(self.device)
        choice = build_params(params)
        trainable = choice.apply(model)
        if not trainable:
            raise ValueError("no parameters to train")
        seed_adapter(model, seed)
        if params.init is not None:
            # Warm start (2026-11-19): the trained adapter's values replace the fresh draw in place. kilearn checks that
            # it was trained on this base and binds the same modules at the same ranks; the fresh B was zero, so
            # from here the model is exactly the one that adapter served.
            ka.attach(model, params.init, base_manifest=loaded.manifest)
        if loaded.base_dtype == "bf16":
            # kilearn's LoRALinear draws its A and B in the base layer's dtype; the masters that train are fp32.
            # An exact upcast: the adapter is saved back in the layer's dtype, which is what serves.
            for p in model.parameters():
                if p.requires_grad and p.is_floating_point() and p.dtype != torch.float32:
                    p.data = p.data.float()
        # The rest of the run options, once for this model: the attention kernels, TF32 again, deterministic
        # algorithms, the CUDA allocator, which layers recompute their activations, and the compiled classes. The MPS
        # ones were applied when the backend started and loaded. The config is identity: kilearn's `verify_base` hashes
        # the realized config at every adapter save, so recomputation never edits it (setting use_cache on it makes
        # the next adapter save's check refuse the base); transformers turns the cache off for a checkpointed forward
        # on its own.
        unset = dd.at_start_unset()
        if self.start_allocator is not None:  # applied when the backend was built, not a second time
            unset["allocator"] = None
        self.applied = dataclasses.replace(options, **unset).apply(model, self.device)
        for kind in ("applied", "skipped"):
            self.applied[kind] = [*self.applied.get(kind, ()), *self.start_applied.get(kind, ())]
        self.options, self.run_options = options, dict(run_options or {})
        if self.start_allocator is None and options.allocator is not None and self.device.type == "cuda":
            self.allocator_from = "recipe"  # applied just now, at prepare (the job's environment held the same)
        if optimizer.kind != "adamw":
            raise ValueError(f"unknown optimizer {optimizer.kind!r}")
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=optimizer.lr,
                                betas=optimizer.betas, weight_decay=optimizer.weight_decay, eps=optimizer.eps)
        if loaded.base_dtype == "bf16" and params.kind != "lora":
            raise ValueError("a bf16-stored base trains adapters only (run/README.md, \"Backends\")")
        islands = onboard.fp32_modules(model, precision) if precision != "fp32" else ()
        assert_base_dtype(model, loaded.base_dtype, islands)  # before start(): it freezes quarantined partitions
        # kilearn's loop.start: the precision contract (a base held in bf16 by kilearn's held rule), admission through the
        # caller's policy and support records, quarantine, and an optimizer holding every trainable parameter.
        # Rows are never packed here (packing=False), whatever the record certifies. The chunked head is the recipe's
        # run option, and start() takes it only where the record certifies it (G9).
        run = loop.start(model, choice, precision, opt, start_step=start_step, quarantined=quarantined,
                         admit=admit, packing=False, head_chunk=options.head_chunk)
        assert_config_identity(model, loaded.manifest)  # nothing above may edit the config (use_cache once did)
        return Session(loaded=loaded, params=choice, precision=precision, optimizer=opt, run=run,
                       trainable=sorted(trainable), admission=run.admission)

    # --- step, evaluate ----------------------------------------------------------------------------------------------

    def _to_device(self, batch: Batch) -> Batch:
        teacher = batch.teacher
        if teacher is not None:  # a distillation or closed-set signal's targets go to the card with the rest
            teacher = Teacher(teacher.ids.to(self.device), teacher.logprobs.to(self.device),
                                 teacher.tail.to(self.device), teacher.temperature)
        return Batch(batch.input_ids.to(self.device), batch.labels.to(self.device), batch.loss_mask.to(self.device),
                     {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in batch.fields.items()},
                     teacher)

    def begin(self, session: Session, signals: Sequence[Signal], *, max_grad_norm: float | None,
              gate=None) -> loop.Partial:
        return loop.begin(session.optimizer, signals, gate=gate, max_grad_norm=max_grad_norm)

    def accumulate(self, session: Session, partial: loop.Partial, micro_batches: Sequence[Batch]) -> None:
        batches = [self._to_device(b) for b in micro_batches]
        with self._around_step(session.loaded.model):
            loop.accumulate(session.loaded.model, session.run, partial, batches)

    def finish(self, session: Session, partial: loop.Partial, *, lr: float, reduce=None) -> StepMetrics:
        """`reduce`: kilearn's `loop.finish(reduce=)`, for a replica of a step several processes share."""
        for group in session.optimizer.param_groups:
            group["lr"] = lr
        with self._around_step(session.loaded.model):
            return loop.finish(session.loaded.model, session.run, partial, session.optimizer, reduce=reduce)

    def discard(self, session: Session, partial: loop.Partial) -> None:
        partial.finished = True
        session.optimizer.zero_grad(set_to_none=True)

    def share(self, session: Session) -> None:
        """One process holds the only copy of what a caller set: nothing to share."""

    def restore(self, session: Session, state: Mapping) -> None:
        """A saved train state taken back into `session`, to resume its run (`restore_state`). The adapter's tensors
        are the caller's to load first."""
        restore_state(session, state)

    def step(self, session: Session, micro_batches: Sequence[Batch], signals: Sequence[Signal], *,
             max_grad_norm: float | None, lr: float, gate=None) -> StepMetrics:
        loop.check_gate(gate, signals)  # before the rate is set: a refused argument changes nothing
        for group in session.optimizer.param_groups:
            group["lr"] = lr
        batches = [self._to_device(b) for b in micro_batches]
        with self._around_step(session.loaded.model):
            return loop.step(session.loaded.model, session.run, batches, signals, session.optimizer,
                             max_grad_norm=max_grad_norm, gate=gate)

    @torch.no_grad()
    def evaluate(self, session: Session, batches: Sequence[Batch]) -> list[float]:
        model = session.loaded.model
        was_training = model.training
        model.eval()
        try:
            losses: list[float] = []
            with self._around_step(model):
                for batch in batches:
                    b = self._to_device(batch)
                    routing.check(model, b)  # a batch's sampler routing is replayed here as in a step
                    with routing.replay(model, b.fields.get(routing.ROUTED)):
                        tlp = loop.token_logprobs(model, b, params=session.params, precision=session.precision)
                    mask = b.loss_mask.float()
                    per_row = -(tlp.float() * mask).sum(1) / mask.sum(1).clamp(min=1)
                    losses.extend(per_row.cpu().tolist())
            return losses
        finally:
            model.train(was_training)

    # --- save --------------------------------------------------------------------------------------------------------

    def save(self, session: Session, out_dir: str | Path, *, step: int, data_sha256: str | None,
             train_state: Mapping | None, codec: Mapping | None) -> dict:
        model, base = session.loaded.model, session.loaded.manifest
        if isinstance(session.params, ka.LoRA):
            if train_state is not None:  # dropped, a resume would find nothing; refused, its caller writes it beside
                raise ValueError("an adapter is saved without its train state: write that beside it "
                                 "(kilearn_run.run.state.save_train_state, as the runner and the RL trainer do)")
            # on a base held in bf16, kilearn writes A and B in the adapted layer's dtype, the adapter that serves
            return ka.save(model, out_dir, base_manifest=base, precision=session.precision, step=step,
                           data_sha256=data_sha256, codec=codec)
        return ck.save(model, out_dir, precision=session.precision, parent=base["digest"], step=step,
                       trainable=session.trainable, data_sha256=data_sha256, train_state=train_state, codec=codec)

    # --- device ------------------------------------------------------------------------------------------------------

    def synchronize(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elif self.device.type == "mps":
            torch.mps.synchronize()

    def release(self) -> None:
        gc.collect()  # a model and its optimizer sit in reference cycles; the allocator cannot free what Python holds
        if self.device.type == "cuda" and torch.cuda.is_initialized():  # a process that has not used its device yet
            torch.cuda.empty_cache()                                     # has nothing to release, and the reset
            torch.cuda.reset_peak_memory_stats(self.device)              # refuses a device that is not initialised
        elif self.device.type == "mps":
            torch.mps.empty_cache()

    @contextlib.contextmanager
    def _around_step(self, model: nn.Module):
        """The run options around a step or an evaluation: on MPS the allocator's unused buffers go back to the
        system after the block always, and before a forward pass inside it if the pool is over the low watermark
        (kilearn_run's `around_step`). Elsewhere this does nothing.

        The pool keeps a buffer for every shape it has served. Real rows give every pass a different shape, so the
        pool only grows: a Gemma 4 31B adapter run on real rows went from 76 to 96 GB in 12 steps with 59.8 GB of
        live tensors throughout, and died at the cap (2026-11-25). With this the pool stood at 74 GB after every
        step and peaked at 78-85 GB inside one, at the same speed and with the same losses to four places. Only
        unused buffers are released, so a step computes what it did before. The peak and the early trims are kept
        for `memory()`."""
        with self.options.around_step(model, self.device) as stats:
            yield
        self._mps_peak = max(self._mps_peak, stats["peak_driver_allocated_bytes"])
        self._mps_early_trims += stats["early_trims"]

    def memory(self) -> dict:
        if self.device.type == "cuda":
            return {"allocated_bytes": torch.cuda.memory_allocated(self.device),
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(self.device),
                    "reserved_bytes": torch.cuda.memory_reserved(self.device)}
        if self.device.type == "mps":
            held = torch.mps.driver_allocated_memory()
            out = {"allocated_bytes": torch.mps.current_allocated_memory(), "driver_allocated_bytes": held,
                   "peak_driver_allocated_bytes": max(self._mps_peak, held),
                   "early_trims": self._mps_early_trims}                # the pool's peak since the last reading
            self._mps_peak = 0
            return out
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return {"peak_rss_bytes": rss if platform.system() == "Darwin" else rss * 1024}


def read_through(path: str | Path, *, chunk: int = 32 << 20, workers: int = 8) -> int:
    """Read a file once, in large reads, so the page cache holds it before it is memory-mapped; returns its bytes.

    safetensors maps the weights file and copies it tensor by tensor, which reads a file the node has not cached
    through page faults. On a cluster's NFS volume that measured about 20 MB/s: four runs waited 30 minutes for
    the 27B's 65 GB, where one pass of large reads takes 24 s at 2.7 GB/s. Over a file the cache already holds
    this is a copy of a few seconds."""
    path = Path(path)
    size = path.stat().st_size
    fd = os.open(path, os.O_RDONLY)

    def take(worker: int) -> int:
        got = 0
        for offset in range(worker * chunk, size, workers * chunk):
            got += len(os.pread(fd, chunk, offset))
        return got

    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return sum(pool.map(take, range(workers)))
    finally:
        os.close(fd)


def warm(artifact_dir: str | Path) -> int:
    """Read an artifact's weights file through, so a load that follows finds it in the page cache."""
    return read_through(Path(artifact_dir) / ck.WEIGHTS_FILE)


def drop_from_cache(path: str | Path) -> bool:
    """Ask the kernel to drop a file's pages from the page cache (`posix_fadvise` with `POSIX_FADV_DONTNEED`). It is
    advice: pages still mapped or dirty stay, and nothing about the file changes. False where the platform has no
    such call (macOS)."""
    advise = getattr(os, "posix_fadvise", None)
    if advise is None:
        return False
    fd = os.open(path, os.O_RDONLY)
    try:
        advise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)
    return True


def cool(artifact_dir: str | Path) -> bool:
    """Drop an artifact's weights file from the page cache once its model is loaded: `warm`'s counterpart."""
    return drop_from_cache(Path(artifact_dir) / ck.WEIGHTS_FILE)


def _make_current(device: torch.device) -> None:
    """A backend on one CUDA card makes that card its process's current device. Whatever asks the current device
    rather than a tensor's then asks this card: Adam's check for a graph capture, at every update, asks the current
    stream. With card 0 left current that question starts a CUDA context on card 0, memory taken on a card another
    process may have filled; a replica on card 1, beside replica 0 on a full card 0, ran out of memory that way at its
    first update. On the CPU or MPS, or on "cuda" with no index, the process is left as it is."""
    if device.type == "cuda" and device.index is not None:
        torch.cuda.set_device(device)


def shares_host_memory(device: torch.device) -> bool:
    """Whether a device's memory is the host's own: a CUDA device that reports itself integrated (a DGX Spark's GB10,
    Jetson). The page cache then competes with the run for the same memory."""
    if device.type != "cuda":
        return False
    return bool(getattr(torch.cuda.get_device_properties(device), "is_integrated", False))


def assert_config_identity(model: nn.Module, manifest: Mapping) -> None:
    """The model's realized config is the one its base manifest records. kilearn checks this at every adapter save
    (`verify_base`); checking it at load and after `prepare` turns a refusal at the first checkpoint, 100 steps in,
    into a refusal before step 0."""
    expected = manifest["model"].get("runtime_config_sha256")
    actual = km.config_sha256(model.config)
    if expected != actual:
        raise km.StrictLoadError([mf.Mismatch("field", "model.runtime_config_sha256", expected, actual)])


def restore_state(session: Session, state: Mapping) -> None:
    """What a session's training carries from step to step, as `kilearn_run.run.state.train_state` saved it, put
    back: the optimizer's state, the partitions quarantined (frozen again, as kilearn froze them when their gradient
    went non-finite), and kilearn's step count ("next_step", where the state has it). The optimizer must hold the same
    parameters in the same order as the one that was saved, as a session prepared from the same recipe does."""
    run = session.run
    partitions = session.params.partitions(session.loaded.model)
    quarantined = set(state.get("quarantined") or ())
    unknown = sorted(quarantined - partitions.keys())
    if unknown:
        raise ValueError(f"the saved state quarantined partitions {unknown[:3]} these params do not have")
    # A copy of its own: the optimizer updates its state in place, and the state given may be shared (a replica's
    # arrives in memory the sending process shares, which its own optimizer would then update too).
    session.optimizer.load_state_dict(copy.deepcopy(state["optimizer"]))
    for name in quarantined:
        for p in partitions[name]:
            p.grad = None
            p.requires_grad_(False)
    run.quarantined.clear()
    run.quarantined.update(quarantined)
    if state.get("next_step") is not None:
        run.next_step = int(state["next_step"])


def seed_adapter(model: nn.Module, seed: int) -> int:
    """Draw every LoRA A again from a generator of its own, keyed by the seed and the module's name, as kilearn's
    adapter bank draws its slots (kilearn/adapters.py, `BankLinear`). kilearn's `LoRALinear` draws from the process's global
    generator, so two runs of one recipe started from two different adapters and a sweep compared its points through
    that noise. Drawn on the CPU in the layer's dtype: the same bytes on every device and in every replica. B stays
    zero, so a fresh adapter is still exactly the base. Returns how many modules were drawn."""
    drawn = 0
    for name, module in model.named_modules():
        if isinstance(module, ka.LoRALinear):
            weight = module.lora_A.weight
            a = torch.empty(weight.shape, dtype=weight.dtype)
            generator = torch.Generator().manual_seed(seed * 1_000_003 + zlib.crc32(name.encode()))
            nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=generator)
            with torch.no_grad():
                weight.copy_(a)
            drawn += 1
    return drawn


def build_params(spec: ParamsSpec):
    if spec.kind == "full":
        return kp.Full()
    if spec.kind == "subset":
        return kp.Subset(names=tuple(spec.targets))
    if spec.kind == "lora":
        overrides = rank_overrides(spec)  # passed only when there are some, so an earlier kilearn still trains one rank
        return ka.LoRA(targets=tuple(spec.targets), rank=spec.rank, alpha=float(spec.alpha),
                       **({"overrides": overrides} if overrides else {}))
    raise ValueError(f"unknown params kind {spec.kind!r}")


def rank_overrides(spec: ParamsSpec) -> tuple:
    """`params.ranks` as kilearn's overrides, one glob pattern each. A block is `layers.N` in the name of every module
    under it, in every family this backend loads; kilearn refuses a pattern that selects no targeted module and two
    that select the same one, so a model that names its blocks otherwise, a block it does not have and entries that
    overlap all stop the run before the model changes."""
    if spec.ranks and not hasattr(ka, "Override"):
        raise ValueError("params.ranks needs a kilearn whose adapters hold mixed ranks (kilearn.adapters.Override); "
                         "the installed one has one rank for an adapter")
    overrides = []
    for entry in spec.ranks:
        if entry.match is not None:
            patterns = [entry.match]
        elif entry.layers is None:
            patterns = list(entry.targets)
        elif entry.targets is None:
            patterns = [f"layers.{n}.*" for n in entry.layers]
        else:
            patterns = [f"layers.{n}.*.{t}" for n in entry.layers for t in entry.targets]
        overrides += [ka.Override(p, entry.rank, float(entry.alpha)) for p in patterns]
    return tuple(overrides)


def _host_memory() -> int | None:
    try:
        if platform.system() == "Darwin":
            return int(subprocess.run(["/usr/sbin/sysctl", "-n", "hw.memsize"], capture_output=True, text=True,
                                      check=True, timeout=10).stdout.strip())
        if platform.system() == "Linux":
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) * 1024
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return None


def _cpu_name() -> str | None:
    try:
        if platform.system() == "Darwin":
            return subprocess.run(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                  text=True, check=False, timeout=10).stdout.strip() or None
        if platform.system() == "Linux":
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return platform.processor() or None
