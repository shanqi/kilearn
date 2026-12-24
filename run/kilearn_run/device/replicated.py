"""Data parallel on one machine: a process per device, each holding the base and the same trainable parameters, each
running kilearn's `step_loss` on its share of a step's forward passes (run/README.md, "Backends").

The step this computes is the one-process step, not an approximation of it. kilearn normalises a signal by its total
weight over the whole step (kilearn/loop.py, `step_loss`: "across ranks this is where the totals would be all-reduced"),
so a step's gradient is a sum over its forward passes in any grouping. A replica's `step_loss` normalises by the
weight of its own share, T_r; the step's gradient is Σ_r (T_r / T) g_r and its loss Σ_r (T_r / T) loss_r. That
weighted sum is the one collective a step needs. After it every replica holds the same gradient and applies kilearn's
clipping and the same optimizer update to the same parameters, so the replicas stay equal without ever exchanging
parameters; `fingerprints` checks that they did, before every save.

The identity holds for one signal in one normalisation group, which is every recipe except an adapter bank; anything
else is refused by name. Replica 0 lives in the calling process and is the `TorchBackend` the runner already drives:
evaluation is shared out too, saving is replica 0's alone.

A step is two acknowledged phases, `accumulate` and `apply`. The collective is inside `apply`, which every replica
enters only after all of them have reported a gradient, so a replica that fails in its forward or backward pass
(out of memory, say) is reported with its traceback while the others wait for a command, not for a peer.

A step can also come a few micro-batches at a time (`begin`, `accumulate`, `finish`; kilearn's `loop.Partial`):
each call's passes are shared out as a step's are, every replica adds its share's raw weighted sums to its own
Partial, and `finish` sums the replicas' Partials (`loop.finish(reduce=)`) before the one division. Every replica then
holds the step's sums and makes kilearn's one-process `finish` from them, the gate, clipping and update included, so
this step takes what a step on one process takes: several signals of one weight (a policy gradient and its KL) and a
mismatch gate. Each call is acknowledged by every replica before the next, and `finish`'s collective is entered only
when every call was, as above. What a caller sets in replica 0 outside a step (a start adapter loaded into it, the KL
reference taken from it) reaches the others through `share`.
"""

from __future__ import annotations

import atexit
import datetime
import functools
import gc
import multiprocessing
import socket
from multiprocessing.reduction import ForkingPickler
import threading
import time
import traceback
from typing import Mapping, Sequence

import torch
import torch.distributed as dist
from kilearn import adapters as ka
from kilearn import loop
from kilearn.loop import StepMetrics
from kilearn.signals import Batch, Signal

from kilearn_run import site
from kilearn_run.device import defaults as dd
from kilearn_run.device.base import Loaded, Session
from kilearn_run.device.passes import spread
from kilearn_run.device.torch_backend import TorchBackend, restore_state, warm

__all__ = ["ReplicaError", "ReplicatedBackend"]


JOIN_SECONDS = 600  # for every replica to reach the rendezvous
REPLY_SECONDS = 4 * 3600  # for one phase on one replica; loading and hashing a 27B base is the long one


class ReplicaError(RuntimeError):
    """A replica failed, exited, or no longer holds the parameters the others hold."""


def shares(batches: Sequence[Batch], replicas: int) -> list[list[int]]:
    """Which forward passes each replica runs: the largest pass first, each to the replica with the fewest padded
    positions so far. Indices into `batches`; a replica with nothing to run gets an empty list."""
    return spread([b.input_ids.numel() for b in batches], replicas)


def _trainable(session: Session) -> list[torch.nn.Parameter]:
    return [p for p in session.loaded.model.parameters() if p.requires_grad]


def _one_signal(signals: Sequence[Signal]) -> str:
    if len(signals) != 1:
        raise ValueError("replicated training weights each replica's gradient by its share of one signal's weight; "
                         f"this step has {len(signals)} signals")
    return signals[0].name


def accumulate(backend: TorchBackend, session: Session, batches: Sequence[Batch], signals: Sequence[Signal], *,
               lr: float) -> dict:
    """This replica's part of a step: gradients of its share, normalised by the share's own weight."""
    name = _one_signal(signals)
    for group in session.optimizer.param_groups:
        group["lr"] = lr
    session.optimizer.zero_grad(set_to_none=True)
    if not batches:
        return {"weight": 0.0, "loss": 0.0, "masked": 0.0}
    run = session.run
    out = loop.step_loss(session.loaded.model, [backend._to_device(b) for b in batches], signals, run.params,
                         run.precision, run.packing, head_chunk=run.head_chunk)
    return {"weight": float(out["weight"][name]), "loss": float(out["loss"][name]),
            "masked": float(out["masked"][name])}


def apply(session: Session, share: Mapping, signals: Sequence[Signal], *, max_grad_norm: float | None) -> StepMetrics:
    """The collective and the update, the same on every replica: sum the share-weighted gradients, divide by the
    step's weight, then kilearn's clipping and the optimizer. A parameter no replica had a gradient for keeps none, as
    in the one-process step, so the optimizer leaves it and its state untouched."""
    name = _one_signal(signals)
    params, run = _trainable(session), session.run
    device = params[0].device
    weight = share["weight"]
    flat = torch.cat([p.grad.detach().flatten().float() * weight if p.grad is not None
                      else torch.zeros(p.numel(), dtype=torch.float32, device=device) for p in params])
    held = torch.tensor([float(p.grad is not None) for p in params], dtype=torch.float32, device=device)
    # the masked weight (what the signal itself excluded) is a sum over the step's forward passes,
    # so the replicas' shares add up to the one-process value; until 2026-12-04 it was left out and read 0
    totals = torch.tensor([weight, weight * share["loss"], share["masked"]], dtype=torch.float64, device=device)
    for tensor in (flat, held, totals):
        dist.all_reduce(tensor)
    total = float(totals[0])
    if not total > 0:
        raise ValueError("no replica had a weighted token in this step")
    flat /= total
    offset = 0
    for p, has in zip(params, held.tolist()):
        p.grad = flat[offset:offset + p.numel()].view_as(p).to(p.dtype) if has else None
        offset += p.numel()
    # kilearn's `step` from here on (kilearn/loop.py): clip per partition, quarantine a non-finite one, update, count.
    norm, new = loop.clip_and_quarantine(session.loaded.model, run, max_grad_norm=max_grad_norm)
    session.optimizer.step()
    metrics = StepMetrics(step=run.next_step, loss={name: float(totals[1]) / total}, weight={name: total},
                          grad_norm=norm, quarantined=new, masked={name: float(totals[2])})
    run.next_step += 1
    return metrics


def adopt(session: Session) -> None:
    """Every replica takes replica 0's trainable parameters: an adapter is drawn at random in each process."""
    params = _trainable(session)
    flat = torch.cat([p.detach().flatten() for p in params])
    dist.broadcast(flat, src=0)
    offset = 0
    with torch.no_grad():
        for p in params:
            p.copy_(flat[offset:offset + p.numel()].view_as(p))
            offset += p.numel()


def share(session: Session, names: Sequence[str] | None) -> None:
    """Every replica takes replica 0's trainable parameters and its KL reference (`Run.reference_start`, the tensors
    `names`, or None for none). A replica makes its reference's tensors from its own adapter (the same names and
    shapes) and takes replica 0's values into them."""
    adopt(session)
    run = session.run
    if names is None:
        run.reference_start = None
        return
    if dist.get_rank() == 0:
        reference = run.reference_start
    else:
        reference = ka.snapshot(session.loaded.model)
        if sorted(reference) != list(names):
            raise ReplicaError(f"replica {dist.get_rank()}'s adapter has other tensors than replica 0's reference")
    device = _trainable(session)[0].device
    flat = torch.cat([reference[n].detach().flatten().float().to(device) for n in names])
    dist.broadcast(flat, src=0)
    offset = 0
    with torch.no_grad():
        for n in names:
            t = reference[n]
            t.copy_(flat[offset:offset + t.numel()].view_as(t))
            offset += t.numel()
    run.reference_start = reference


def _summed(tensors: list[torch.Tensor]) -> None:
    """kilearn's `finish(reduce=)` over the replicas: each tensor summed in place, the same sum on every replica."""
    for tensor in tensors:
        dist.all_reduce(tensor)


def fingerprint(session: Session) -> list:
    """What must be equal on every replica: the count, the sum and the sum of squares of the trainable parameters
    in float64, and the next step. The sums are taken where the parameters are, so two numbers cross to the host and
    not the adapter: moved first and summed by the host's threads, the 27B's rank-8 adapter took 5.4 s of a 6.2 s
    prepare on two replicas, each replica's thread pool working in one pod's CPUs."""
    flat = torch.cat([p.detach().flatten() for p in _trainable(session)])
    if flat.device.type == "mps":  # no float64 on that device
        flat = flat.cpu()
    flat = flat.double()
    return [int(flat.numel()), float(flat.sum()), float((flat * flat).sum()), int(session.run.next_step)]


def _collective(device: str) -> str:
    return "nccl" if device.startswith("cuda") else "gloo"


def _join(rank: int, world: int, port: int, device: str) -> None:
    dist.init_process_group(_collective(device), init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world,
                            timeout=datetime.timedelta(seconds=JOIN_SECONDS))


def _given_defaults(given: Mapping, device_type: str) -> dict:
    """A replica's device defaults: what replica 0's process resolved from its site (`ReplicatedBackend._start`)."""
    return dict(given.get(device_type, {}))


def _replica(rank: int, world: int, port: int, device: str, threads: int, conn, run_options=None,
             site_defaults=None) -> None:
    """A replica's process: join the group, then answer one command at a time until told to stop. It computes with
    as many threads as replica 0: a sum taken over another number of threads is another sum in its last bits, and
    the replicas' parameters are compared exactly.

    `site_defaults` is (the project, its options on this kind of device) as replica 0's process resolved them from its
    site, or None without one. A spawned process imports what its parent's main module imports and no more, so a site
    registered later there (in a command's `main`, say) is not here: this replica would start and prepare with other
    run options than replica 0. Unless this process has a site already, the project's options are registered here."""
    torch.set_num_threads(threads)
    if site_defaults is not None and site.current() is None:
        name, given = site_defaults
        site.register(site.Site(name=name, device_defaults=functools.partial(_given_defaults, given)))
    backend = TorchBackend(device, run_options=run_options)
    held: dict = {}

    def load(artifact_dir, base_dtype, cached):
        held.clear()
        backend.release()
        held["loaded"] = backend.load(artifact_dir, base_dtype=base_dtype, cached=cached)

    def prepare(kwargs):
        held["session"] = backend.prepare(held["loaded"], **kwargs)
        return len(_trainable(held["session"]))

    def release():
        held.clear()
        backend.release()

    def applied(share, signals, max_grad_norm):
        apply(held["session"], share, signals, max_grad_norm=max_grad_norm)
        backend.synchronize()
        return backend.memory()

    def begin(signals, gate, max_grad_norm):
        held["partial"] = None
        held["partial"] = backend.begin(held["session"], signals, max_grad_norm=max_grad_norm, gate=gate)

    def add(batches):
        if batches:  # a call with fewer passes than replicas leaves some with none
            backend.accumulate(held["session"], held["partial"], batches)
            backend.synchronize()  # its passes done (or failed) before it answers

    def finished(lr):
        partial = held.pop("partial")
        try:
            backend.finish(held["session"], partial, lr=lr, reduce=_summed)
        finally:
            backend.synchronize()
        return backend.memory()

    def discard():
        partial = held.pop("partial", None)
        if partial is not None:
            backend.discard(held["session"], partial)

    commands = {
        "load": load, "prepare": prepare, "release": release, "apply": applied,
        "begin": begin, "add": add, "finish": finished, "discard": discard,
        "adopt": lambda: adopt(held["session"]), "share": lambda names: share(held["session"], names),
        "restore": lambda state: restore_state(held["session"], state),
        "fingerprint": lambda: fingerprint(held["session"]),
        "accumulate": lambda batches, signals, lr: accumulate(backend, held["session"], batches, signals, lr=lr),
        "evaluate": lambda batches: [backend.evaluate(held["session"], [b]) for b in batches],
        "facts": backend.facts,
    }
    try:
        _join(rank, world, port, device)
        conn.send(("ok", None))
        while True:
            command, args = conn.recv()
            if command == "stop":
                break
            try:
                conn.send(("ok", commands[command](*args)))
            except BaseException as error:  # reported to replica 0, which decides; this process keeps answering
                conn.send(("error", f"{type(error).__name__}: {error}\n{traceback.format_exc()}"))
                gc.collect()
    except (EOFError, KeyboardInterrupt):
        pass
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


class ReplicatedBackend(TorchBackend):
    """`torch:cuda:0,1,2,3`: replica 0 on the first device in this process, one process for each of the others."""

    streams = True  # a step a few micro-batches at a time: every replica holds its share, summed at `finish`

    def __init__(self, devices: Sequence[str], *, run_options=None):
        devices = tuple(devices)
        kinds = {d.split(":")[0] for d in devices}
        if len(devices) < 2 or len(kinds) != 1 or kinds - {"cuda", "cpu"}:
            raise ValueError(f"replicas run on two or more devices of one kind, cuda or cpu; got {list(devices)}")
        if kinds == {"cuda"} and len(set(devices)) != len(devices):
            raise ValueError(f"each replica needs a device of its own; got {list(devices)}")
        super().__init__(devices[0], run_options=run_options)
        self._run_options = dict(run_options or {})  # each replica builds its backend with them
        self.devices = devices
        self.replicas = len(devices)
        self.name = ("torch:cuda:" + ",".join(d.split(":")[1] for d in devices) if kinds == {"cuda"}
                     else "torch:" + ",".join(devices))
        self._workers: list[tuple[int, str, multiprocessing.Process, object]] = []
        self._session: Session | None = None
        self._partial: loop.Partial | None = None  # the step every replica holds a share of (`begin`)
        self._replica_memory: list[dict] = []

    # --- the replicas' processes -------------------------------------------------------------------------------------

    def _start(self) -> None:
        if self._workers:
            return
        if dist.is_initialized():
            raise ReplicaError("this process is already in a torch.distributed group; one replicated backend at a time")
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        context = multiprocessing.get_context("spawn")
        world = len(self.devices)
        project, kind = site.current(), self.devices[0].split(":")[0]  # the replicas' device kind is replica 0's
        site_defaults = None if project is None else (project.name, {kind: dd.for_device(kind)})
        for rank, device in enumerate(self.devices[1:], start=1):
            ours, theirs = context.Pipe()
            process = context.Process(target=_replica, name=f"kilearn-run-replica-{rank}", daemon=True,
                                      args=(rank, world, port, device, torch.get_num_threads(), theirs,
                                            self._run_options, site_defaults))
            process.start()
            theirs.close()
            self._workers.append((rank, device, process, ours))
        atexit.register(self.close)
        try:
            _join(0, world, port, self.devices[0])
            for worker in self._workers:
                self._reply(worker, "join")
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        """Stop the replicas and leave the group. The backend can be used again; it starts them again."""
        for _, _, process, conn in self._workers:
            try:
                conn.send(("stop", ()))
            except (OSError, ValueError):
                pass
        for _, _, process, conn in self._workers:
            process.join(timeout=30)
            if process.is_alive():
                process.terminate()
            conn.close()
        self._workers, self._session, self._partial = [], None, None
        if dist.is_initialized():
            dist.destroy_process_group()

    def _reply(self, worker, what: str):
        rank, device, process, conn = worker
        waited = 0.0
        while not conn.poll(1.0):
            waited += 1.0
            if not process.is_alive():
                raise ReplicaError(f"replica {rank} on {device} exited with code {process.exitcode} during {what}")
            if waited > REPLY_SECONDS:
                raise ReplicaError(f"replica {rank} on {device} did not answer {what} in {REPLY_SECONDS} s")
        try:
            status, value = conn.recv()
        except EOFError:
            raise ReplicaError(f"replica {rank} on {device} closed its connection during {what}") from None
        if status != "ok":
            raise ReplicaError(f"replica {rank} on {device} failed during {what}: {value}")
        return value

    def _everywhere(self, command: str, args: Sequence[tuple], own):
        """Send `command` to every other replica, do replica 0's part here, and collect every answer before raising
        any failure, so no answer is left to be read as the answer to the next command."""
        self._start()
        for (_, _, _, conn), a in zip(self._workers, args):
            conn.send((command, a))
        failure, mine, theirs = None, None, []
        try:
            mine = own()
        except BaseException as error:
            failure = error
        for worker in self._workers:
            try:
                theirs.append(self._reply(worker, command))
            except ReplicaError as error:
                failure = failure or error
                theirs.append(None)
        if failure is not None:
            raise failure
        return mine, theirs

    def _same(self, args: tuple = ()) -> list[tuple]:
        return [args] * (len(self.devices) - 1)

    # --- the backend contract ----------------------------------------------------------------------------------------

    def facts(self) -> dict:
        facts = super().facts() | {"replicas": len(self.devices), "devices": list(self.devices),
                                   "collective": _collective(self.devices[0])}
        if self._workers:
            _, others = self._everywhere("facts", self._same(), lambda: None)
            facts["replica_device_names"] = [facts.get("device_name")] + [o.get("device_name") for o in others]
            if "current_device" in facts:  # on CUDA: each replica's process has its own card current
                facts["replica_current_devices"] = [facts["current_device"]] + [o.get("current_device")
                                                                                  for o in others]
        return facts

    def load(self, artifact_dir, *, base_dtype: str) -> Loaded:
        """Every replica loads the artifact, from one read of its weights file. The file is read through here, once,
        while the other processes start and join the group; each replica then maps what the page cache holds. Left
        to read it through themselves, eight replicas on a node that had not cached the file each waited for the
        volume: 31.8 s for the 9B's 18 GB and 91.2 s for the 27B's 61 GB, where one reader takes 10.8 s and 27.7 s.
        `seconds["read"]` is that one read and `seconds["replicas"]` the start beside it; the two overlap."""
        self._session = None
        read: dict = {}

        def read_once():
            t = time.perf_counter()
            try:
                warm(artifact_dir)
                read["cached"] = True
            except OSError:  # a file that cannot be read is reported by the load itself
                read["cached"] = False
            read["seconds"] = time.perf_counter() - t

        reader = threading.Thread(target=read_once, name="kilearn-run-read", daemon=True)
        t0 = time.perf_counter()
        reader.start()
        try:
            self._start()
            started = time.perf_counter() - t0
        finally:
            reader.join()
        cached = read["cached"]
        loaded, _ = self._everywhere(
            "load", self._same((str(artifact_dir), base_dtype, cached)),
            lambda: super(ReplicatedBackend, self).load(artifact_dir, base_dtype=base_dtype, cached=cached))
        loaded.seconds["read"] = read["seconds"]
        loaded.seconds["replicas"] = started  # the other processes started and joined to the group; 0 once they run
        return loaded

    def prepare(self, loaded: Loaded, **kwargs) -> Session:
        try:  # each replica is sent these, `admit` among them, as the pipe sends anything: pickled
            ForkingPickler.dumps(kwargs)
        except Exception as error:
            raise ValueError("a replicated backend sends prepare's arguments to its replicas, so they must pickle: "
                             "`admit` is a module-level function or a functools.partial of one, not a closure or a "
                             f"lambda ({type(error).__name__}: {error})") from None
        t0 = time.perf_counter()
        session, counts = self._everywhere("prepare", self._same((kwargs,)),
                                           lambda: super(ReplicatedBackend, self).prepare(loaded, **kwargs))
        t1 = time.perf_counter()
        groups = set(session.params.partition_groups(session.loaded.model).values())
        if len(groups) != 1:
            raise ValueError(f"replicated training needs one normalisation group; these params have {len(groups)}")
        if set(counts) != {len(_trainable(session))}:
            raise ReplicaError(f"replicas hold {counts} trainable tensors, replica 0 holds {len(_trainable(session))}")
        self._everywhere("adopt", self._same(), lambda: adopt(session))  # the collective's first use: it connects here
        t2 = time.perf_counter()
        self._session = session
        self.fingerprints(session)
        session.seconds.update(attach=t1 - t0, adopt=t2 - t1, fingerprint=time.perf_counter() - t2)
        return session

    def fingerprints(self, session: Session) -> list:
        """The fingerprint all replicas share; a `ReplicaError` naming the ones that differ if they do not."""
        mine, theirs = self._everywhere("fingerprint", self._same(), lambda: fingerprint(session))
        differ = [rank for (rank, _, _, _), f in zip(self._workers, theirs) if f != mine]
        if differ:
            raise ReplicaError(f"replicas {differ} no longer hold replica 0's parameters at step {mine[3]}: "
                               f"{[mine] + theirs}")
        return mine

    def _held(self, session: Session) -> None:
        if session is not self._session:
            raise ValueError("this session is not the one the replicas were prepared with")

    def step(self, session: Session, micro_batches: Sequence[Batch], signals: Sequence[Signal], *,
             max_grad_norm: float | None, lr: float, gate=None) -> StepMetrics:
        if gate is not None:
            # every replica would have to refuse together, on the mismatch summed over all of them; not built
            raise ValueError("the replicated backend's whole step has no mismatch gate: make the step in parts "
                             "(begin, accumulate, finish), which takes one, or run it on one process")
        self._held(session)
        self._partial = None  # its passes zero the gradients a step begun in parts holds
        signals = list(signals)
        parts = [[micro_batches[i] for i in indices] for indices in shares(micro_batches, len(self.devices))]
        mine, theirs = self._everywhere("accumulate", [(part, signals, lr) for part in parts[1:]],
                                        lambda: accumulate(self, session, parts[0], signals, lr=lr))
        metrics, memory = self._everywhere("apply", [(share, signals, max_grad_norm) for share in theirs],
                                           lambda: apply(session, mine, signals, max_grad_norm=max_grad_norm))
        self._replica_memory = memory
        return metrics

    # --- a step a few micro-batches at a time (module docstring) ---------------------------------------------------

    def begin(self, session: Session, signals: Sequence[Signal], *, max_grad_norm: float | None,
              gate=None) -> loop.Partial:
        """kilearn's `loop.begin` on every replica; replica 0's Partial is the caller's handle to the step."""
        self._held(session)
        signals = list(signals)
        self._partial = None
        partial, _ = self._everywhere(
            "begin", self._same((signals, gate, max_grad_norm)),
            lambda: super(ReplicatedBackend, self).begin(session, signals, max_grad_norm=max_grad_norm, gate=gate))
        self._partial = partial
        return partial

    def _open(self, session: Session, partial: loop.Partial) -> None:
        self._held(session)
        if partial is not self._partial:
            raise ValueError("this step is not the one the replicas hold (finished, discarded, ended by a replica's "
                             "failure, or another begun since): begin another")

    def accumulate(self, session: Session, partial: loop.Partial, micro_batches: Sequence[Batch]) -> None:
        """Some of the step's micro-batches, shared out as `step` shares a step's: each replica adds its share."""
        self._open(session, partial)
        parts = [[micro_batches[i] for i in indices] for indices in shares(micro_batches, len(self.devices))]
        try:
            self._everywhere("add", [(part,) for part in parts[1:]],
                             lambda: super(ReplicatedBackend, self).accumulate(session, partial, parts[0])
                             if parts[0] else None)
        except BaseException:  # some replicas' passes are in their shares, others' not: the step cannot be finished
            partial.finished, self._partial = True, None
            raise

    def finish(self, session: Session, partial: loop.Partial, *, lr: float, reduce=None) -> StepMetrics:
        """The step, every replica's share summed (`loop.finish(reduce=)`): the same refusal or update on each."""
        if reduce is not None:
            raise ValueError("the replicated backend sums its replicas' shares itself: give no reduce")
        self._open(session, partial)
        self._partial = None
        metrics, memory = self._everywhere(
            "finish", self._same((lr,)),
            lambda: super(ReplicatedBackend, self).finish(session, partial, lr=lr, reduce=_summed))
        self._replica_memory = memory
        return metrics

    def discard(self, session: Session, partial: loop.Partial) -> None:
        """Drop the step on every replica: their gradients go, nothing moved."""
        self._held(session)
        if partial is self._partial:
            self._partial = None
            self._everywhere("discard", self._same(), lambda: None)
        super().discard(session, partial)

    def share(self, session: Session) -> None:
        """Replica 0's trainable parameters and KL reference copied to every replica (`share`), then checked."""
        self._held(session)
        reference = session.run.reference_start
        names = None if reference is None else sorted(reference)
        self._everywhere("share", self._same((names,)), lambda: share(session, names))
        self.fingerprints(session)

    def restore(self, session: Session, state: Mapping) -> None:
        """A saved train state (`restore_state`) taken back by every replica: each optimizer holds its own copy of
        the same state. The adapter's tensors are replica 0's to load first and `share`'s to copy; `share` then checks
        the replicas, their step counts included."""
        self._held(session)
        self._everywhere("restore", self._same((dict(state),)), lambda: restore_state(session, state))

    @torch.no_grad()
    def evaluate(self, session: Session, batches: Sequence[Batch]) -> list[float]:
        self._held(session)
        world = len(self.devices)
        order = [list(range(r, len(batches), world)) for r in range(world)]
        mine, theirs = self._everywhere(
            "evaluate", [([batches[i] for i in indices],) for indices in order[1:]],
            lambda: [super(ReplicatedBackend, self).evaluate(session, [batches[i]]) for i in order[0]])
        by_batch = {i: losses for indices, part in zip(order, [mine] + theirs) for i, losses in zip(indices, part)}
        return [loss for i in range(len(batches)) for loss in by_batch[i]]

    def save(self, session: Session, out_dir, **kwargs) -> dict:
        self._held(session)
        self.fingerprints(session)  # what is saved is what every replica holds
        return super().save(session, out_dir, **kwargs)

    def release(self) -> None:
        self._session, self._partial, self._replica_memory = None, None, []
        if self._workers:
            self._everywhere("release", self._same(), lambda: None)
        super().release()

    def memory(self) -> dict:
        """Replica 0's memory, with the peak taken over every replica as of the last step: the number that says
        whether a step fits is the fullest device's."""
        out = super().memory()
        peaks = [m.get("peak_allocated_bytes") for m in [out] + list(self._replica_memory)]
        if len(peaks) == len(self.devices) and all(p is not None for p in peaks):
            out |= {"peak_allocated_bytes": max(peaks), "replica_peak_allocated_bytes": peaks}
        return out
