"""The mesh, `shard` axis (DESIGN §4.3): one model's weights, gradients and optimizer state sharded across the devices
of a process group, by torch's fully_shard.

Across machines (`join(..., nodes=N)`) the mesh has two dimensions: the ranks of a machine shard the model among
themselves as above, and the machines each hold the whole of it (torch's hybrid sharding). A step's gradients are then
reduced within a machine and averaged across them, so only the trained state crosses between machines, once a step;
the rows of a step are still shared by every rank. Rank r is on machine r // (WORLD_SIZE / N): a launcher numbers a
machine's ranks consecutively.

Every rank runs the same program. It holds 1/world of every parameter (rows of dim 0), of its gradient and of the
optimizer's moments; before a block's forward its parameters are gathered whole from the ranks, and after its
backward its gradient is averaged across them and scattered back to the shards. So a model whose trained state is
several devices' worth of memory trains whole, and every device computes on its own rows at the same time.

The step is the loop's, unchanged: `step` below calls `loop.step` on this rank's micro-batches. What the mesh adds
is the one fact the loop cannot see from one rank. A rank normalises each signal by its own tokens, and the ranks'
gradients are averaged; that is the gradient of one batch of all the rows only when every rank weighs its signals
the same. `step` sees to exactly that before the forward: where the ranks' own totals differ it gives every rank the
step's total over the ranks, and it raises when the ranks count different normalisation groups. It then reports the
step's loss over all the ranks.

A sharded model is still its architecture (`model.architecture`): records, declarations and manifests are keyed by
the HF class, not by the subclass fully_shard regroups a module under.
"""

from __future__ import annotations

import os
import sys
import time
from typing import Iterable, Sequence

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.constants import default_pg_nccl_timeout, default_pg_timeout
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.fsdp import FSDPModule, fully_shard, register_fsdp_forward_method
from torch.distributed.tensor import DTensor

from kilearn import loop, onboard, scoring
from kilearn import model as km
from kilearn.signals import Batch, Signal

__all__ = ["full_state", "gather", "join", "leave", "load_optimizer_shards", "local", "optimizer_shards", "rank",
           "reshard", "rows", "shard", "sharded", "share", "step", "total", "total_", "world"]


# Two ranks' weights for one signal are "the same" within float32 summation of their per-token weights: the weights
# are counts of tokens times O(1) factors, summed in fp32 on each rank, so equal totals agree to a few ulps (1e-6
# relative); a rank holding one row more or less differs by at least 1/rows, far above it.
SAME_WEIGHT = 1e-5

# What a launcher gives every rank (torchrun does; so do the tests, which start the ranks themselves).
LAUNCH = ("RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT")
# The key on the run's store under which each rank but its host counts itself out in `leave`.
LEFT = "kilearn.mesh/left"
# How long the store's host waits in `leave` for the other ranks to count themselves out. They do so right after the
# barrier every rank has passed, so this is generous: a rank still missing after it ended badly after the barrier.
LEAVE_SECONDS = 60.0

# The store this process made for its group in `join`, with its rank and the world size; `leave` closes it.
_held: dict = {}


def join(device: str | torch.device, nodes: int = 1) -> DeviceMesh:
    """Join the run's process group and return the mesh of its ranks on `device`'s type: one dimension, every rank a
    shard; or with `nodes` above 1, two (`replicate`, `shard`): `nodes` machines, each holding the whole model sharded
    over its own WORLD_SIZE / `nodes` ranks. The launcher gives each process RANK, WORLD_SIZE, MASTER_ADDR and MASTER_PORT, and on CUDA one visible
    device; a process without them is refused here rather than left to train alone.

    Started without a launcher's agent (as the tests start their ranks, and as any launcher that is not torchrun
    does), rank 0 hosts the run's store. kilearn makes that store itself and gives it to the group, rather than letting
    `init_process_group` make one: torch keeps a store it makes for itself (multi-tenant, for reuse) until the
    interpreter's own teardown, and a sharded run on gloo has ended rank 0 with an abort there ("terminate called
    without an active exception") after its work was done. This one `leave` closes in order, in the run's own code:
    every other rank first, then its host. Under torchrun's agent the agent hosts the store and outlives every rank,
    so the group is made as torch makes it."""
    kind = torch.device(device).type
    if isinstance(nodes, bool) or not isinstance(nodes, int) or nodes < 1:
        raise ValueError(f"a mesh spans a whole number of machines, one or more; got {nodes!r}")
    if kind == "cuda" and torch.cuda.device_count() != 1:
        # A rank's whole model goes to "cuda" before it is sharded: with several cards visible every rank would
        # put it on the first one.
        raise ValueError(f"a rank of a mesh sees one card (the launcher sets CUDA_VISIBLE_DEVICES for each); this "
                         f"process sees {torch.cuda.device_count()}")
    if not dist.is_initialized():
        backend = "nccl" if kind == "cuda" else "gloo"
        missing = [name for name in LAUNCH if not os.environ.get(name)]
        if missing:
            raise ValueError(f"a rank of a mesh is started with {', '.join(LAUNCH)} in its environment (a launcher "
                             f"sets them); this process has no {', '.join(missing)}")
        if os.environ.get("TORCHELASTIC_USE_AGENT_STORE") == "True":
            dist.init_process_group(backend)
        else:
            # torch's own default for the backend (distributed_c10d._get_default_timeout), for the store as for the
            # group, as its env:// rendezvous uses it; NCCL's is unset in a build without NCCL
            nccl = backend == "nccl" and default_pg_nccl_timeout is not None
            timeout = default_pg_nccl_timeout if nccl else default_pg_timeout
            rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
            store = dist.TCPStore(os.environ["MASTER_ADDR"], int(os.environ["MASTER_PORT"]), world_size=world,
                                  is_master=rank == 0, timeout=timeout)
            dist.init_process_group(backend, store=store, rank=rank, world_size=world, timeout=timeout)
            _held.update(store=store, rank=rank, world=world)
    size = dist.get_world_size()
    if nodes == 1:
        return init_device_mesh(kind, (size,))
    if size % nodes:
        raise ValueError(f"{size} ranks cannot be shared equally by {nodes} machines")
    return init_device_mesh(kind, (nodes, size // nodes), mesh_dim_names=("replicate", "shard"))


def _group(mesh: DeviceMesh):
    """The process group of every rank of the mesh: what a step's rows are shared by and its totals reduced over."""
    if mesh.ndim == 1:
        return mesh.get_group()
    if mesh.size() != dist.get_world_size():
        raise ValueError(f"a mesh across machines spans the whole run: {mesh.size()} of {dist.get_world_size()} ranks")
    return dist.group.WORLD


def _shards(mesh: DeviceMesh) -> tuple[int, int]:
    """(this rank's place, the count) among the ranks one parameter is sharded over: every rank of a one-dimensional
    mesh, a machine's own ranks of one across machines."""
    if mesh.ndim == 1:
        return rank(mesh), world(mesh)
    return mesh.get_local_rank("shard"), mesh.size(1)


def rank(mesh: DeviceMesh) -> int:
    return dist.get_rank(_group(mesh))


def world(mesh: DeviceMesh) -> int:
    return dist.get_world_size(_group(mesh))


def shard(model: nn.Module, blocks: Iterable[nn.Module], mesh: DeviceMesh) -> None:
    """Shard every parameter of `model` across the mesh, in place: each of `blocks` (the decoder's layers) is its own
    group, gathered for its own forward and freed after it, and whatever is left (embedding, head, final norm) is
    one group at the root, which the chunked head reaches through the root's own hooks (`_hidden_through_root`).
    Call it after the model is whole on this rank's device, with its two-bit graph installed,
    and before the optimizer is built: the parameters the optimizer must hold are the shards.

    Parameters held on frozen-code grids (kilearn/w2/vq.py) are installed first as well. The trained parts of a held
    parameter (tables, scales, minimums, angles) are parameters of the block that owns it, so they are sharded with
    that block and gathered whole for its forward, where they are decoded. Its codes and signs are buffers: whole
    on every rank, and the same on every rank, since every rank installs the same start."""
    blocks = list(blocks)
    if not blocks:
        raise ValueError("a model is sharded block by block; give its decoder layers")
    inside = {id(m) for m in model.modules()}
    if any(id(b) not in inside for b in blocks) or len({id(b) for b in blocks}) != len(blocks):
        raise ValueError("every block must be a distinct module of the model")
    for block in blocks:
        fully_shard(block, mesh=mesh)
    fully_shard(model, mesh=mesh)
    _hidden_through_root(model)


def _hidden_through_root(model: nn.Module) -> None:
    """Give the root the backbone as a forward method of its own (scoring.HIDDEN), where the architecture declares an
    output-layer split (onboard.HEADS). The chunked head runs the backbone and the output layer apart from the model's
    forward, and only the root's forward hooks gather the root's parameters: called alone, the backbone reads this
    rank's shard of the embedding. Through this method the hooks run (torch's register_fsdp_forward_method), and the
    root, as torch's root, keeps its parameters whole until its backward, so the output layer's chunks, made outside
    any forward and again in the backward pass, read it whole as well; their gradients are reduced and scattered with
    the root's after the backward, as after the model's own forward."""
    if km.architecture(model) not in onboard.HEADS:
        return
    backbone, _, _ = onboard.head_split(model)

    def hidden(input_ids, **kwargs):
        return backbone(input_ids=input_ids, **kwargs).last_hidden_state

    setattr(model, scoring.HIDDEN, hidden)
    register_fsdp_forward_method(model, scoring.HIDDEN)


def share(index: torch.Tensor, mesh: DeviceMesh) -> torch.Tensor:
    """This rank's part of a step's rows: the rank-th of `world` equal consecutive parts of `index`. A count the
    ranks cannot split evenly is refused — unequal parts would be unequal weights."""
    n = world(mesh)
    if index.ndim != 1 or len(index) % n:
        raise ValueError(f"{len(index)} rows cannot be shared equally by {n} ranks")
    part = len(index) // n
    return index[rank(mesh) * part:(rank(mesh) + 1) * part]


def total(values: Sequence[float] | torch.Tensor, mesh: DeviceMesh, op=dist.ReduceOp.SUM) -> torch.Tensor:
    """`values` reduced over every rank, element by element, as float64 on the CPU. A collective: every rank calls
    it at the same point with the same number of values."""
    kind = mesh.device_type
    out = torch.as_tensor(values, dtype=torch.float64).detach().clone().to(kind)
    dist.all_reduce(out, op=op, group=_group(mesh))
    return out.cpu()


def total_(tensor: torch.Tensor, mesh: DeviceMesh, op=dist.ReduceOp.SUM) -> torch.Tensor:
    """`tensor` reduced over every rank in place, in its own dtype on its own device: `total` for what is too large
    to copy (a dense gradient). A collective: every rank calls it at the same point with a tensor of the same shape,
    and every rank is left holding the same values."""
    dist.all_reduce(tensor, op=op, group=_group(mesh))
    return tensor


def step(model: nn.Module, run: loop.Run, micro_batches: Sequence[Batch], signals: Sequence[Signal],
         optimizer: torch.optim.Optimizer, mesh: DeviceMesh, *, max_grad_norm: float | None = None) -> loop.StepMetrics:
    """One optimizer step of a sharded model: `loop.step` on this rank's micro-batches, on every rank at once.

    Each rank divides a signal's loss by a normaliser — one for each normalisation group: the group's weighted
    tokens, or for a constant signal its positions — and the shards' gradients are the ranks' average. So the step is
    the one-process step over all the rows exactly when every rank divides by the same number: the whole step's
    total over the number of ranks. Where every rank's own total is that number already (rows of equal weight,
    shared equally), each uses its own, as one process would. Where the ranks' totals differ (rows whose loss is
    on some of their tokens, text of different lengths), each is given the step's total over the ranks instead,
    counted here from the batches alone, before any forward. The metrics returned are the step's: each loss the
    mean over all ranks' weighted tokens, each weight and masked amount the sum. The gradient norm is already the
    whole gradient's: a norm of sharded gradients is reduced over the ranks by the tensor itself."""
    names = [s.name for s in signals]
    groups = [run.params.groups(b).detach().cpu() for b in micro_batches]
    count = 1 + max(int(g.max()) for g in groups)
    weights = [{s.name: s.weight(b) for s in signals} for b in micro_batches]
    mine = {s.name: loop._normaliser(s, weights, groups, count).tolist() for s in signals}
    told = gather(mine, mesh)
    shared, broken = {}, []
    for name in names:
        each = [rank_s[name] for rank_s in told]
        if len({len(values) for values in each}) != 1:
            broken.append(f"{name}: {sorted({len(values) for values in each})} normalisation groups")
            continue
        for values in zip(*each):
            if max(values) - min(values) > SAME_WEIGHT * max(1.0, max(values)):
                shared[name] = [sum(group) / len(group) for group in zip(*each)]
                break
    if broken:
        raise ValueError(f"the ranks count different normalisation groups ({'; '.join(broken)}): they are not "
                         "running one step")
    totals = {name: shared.get(name, mine[name]) for name in names} if shared else None
    metrics = loop.step(model, run, micro_batches, signals, optimizer, max_grad_norm=max_grad_norm, totals=totals)
    sums = total([metrics.loss[n] * metrics.weight[n] for n in names] + [metrics.weight[n] for n in names]
                 + [metrics.masked[n] for n in names], mesh)
    k = len(names)
    weight = {n: float(sums[k + i]) for i, n in enumerate(names)}
    loss = {n: float(sums[i]) / weight[n] if weight[n] > 0 else 0.0 for i, n in enumerate(names)}
    return loop.StepMetrics(step=metrics.step, loss=loss, weight=weight, grad_norm=metrics.grad_norm,
                            quarantined=metrics.quarantined, masked={n: float(sums[2 * k + i]) for i, n in enumerate(names)})


def sharded(tensor: torch.Tensor) -> bool:
    """Whether this rank holds only its part of the tensor right now. A group's parameters are whole on every rank
    between its forward and the end of its backward, and the root's stay whole after a forward that no backward
    follows."""
    return isinstance(tensor, DTensor)


def local(tensor: torch.Tensor) -> torch.Tensor:
    """This rank's part of a tensor of a sharded model, as a plain tensor; a tensor that is not sharded, itself."""
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


def rows(tensor: torch.Tensor, mesh: DeviceMesh) -> slice:
    """The rows (first dimension) of a parameter of a sharded model that this rank holds: a parameter is cut along
    its first dimension into one consecutive chunk for each rank it is sharded over (every rank; across machines, a
    machine's own ranks), as `torch.chunk` cuts, and the r-th of them holds the r-th. All of
    it for a tensor that is not sharded. For what a rank must do to its own part with a buffer that is whole on
    every rank (the held codes of a frozen-code stage; the codes of a stacked parameter on a frozen-code grid,
    whose tables are cut by expert)."""
    if not isinstance(tensor, DTensor):
        return slice(0, tensor.shape[0])
    place, count = _shards(mesh)
    n, chunk = tensor.shape[0], -(-tensor.shape[0] // count)
    start = min(n, place * chunk)
    stop = min(n, start + chunk)
    if tensor.to_local().shape[0] != stop - start:
        raise RuntimeError(f"rank {rank(mesh)} holds {tensor.to_local().shape[0]} rows of {n}, not rows {start} to {stop}: "
                           "the parameter is not sharded along its first dimension in equal consecutive chunks")
    return slice(start, stop)


def reshard(model: nn.Module) -> None:
    """Give back every whole copy a group still holds, so that each parameter of the model is this rank's part
    again: the root's parameters stay whole after a forward that no backward follows (a held-out reading), and a
    change made to such a copy would be lost. Call it before changing parameters in place between steps."""
    for module in model.modules():
        if isinstance(module, FSDPModule):
            module.reshard()


def gather(value, mesh: DeviceMesh) -> list:
    """`value` from every rank, in rank order, on every rank. A collective, and so also a point every rank waits at
    until all have reached it. Values are pickled: small records, not tensors."""
    out = [None] * world(mesh)
    dist.all_gather_object(out, value, group=_group(mesh))
    return out


@torch.no_grad()
def optimizer_shards(optimizer: torch.optim.Optimizer) -> dict:
    """The optimizer's state as this rank holds it, in plain tensors on the CPU: of each sharded parameter's moments
    this rank's rows, and what is not sharded (step counts, the groups' settings) as it is. With every rank's, the
    optimizer of a sharded run is whole; `load_optimizer_shards` on the same ranks puts it back."""
    state = optimizer.state_dict()

    def plain(value):
        if not torch.is_tensor(value):
            return value
        return (value.to_local() if isinstance(value, DTensor) else value).detach().cpu().clone()

    return {"state": {index: {key: plain(value) for key, value in entry.items()} for index, entry in state["state"].items()},
            "param_groups": state["param_groups"]}


@torch.no_grad()
def load_optimizer_shards(optimizer: torch.optim.Optimizer, state: dict, mesh: DeviceMesh) -> None:
    """Load what `optimizer_shards` took on this rank of a mesh of the same size into an optimizer built over the
    same sharded parameters in the same order. A moment whose shape is not this rank's shard of its parameter is
    refused: the state is another rank's, another mesh's or another model's."""
    params = [p for group in optimizer.param_groups for p in group["params"]]
    if any(type(index) is not int or not 0 <= index < len(params) for index in state["state"]):
        raise ValueError(f"the optimizer state names parameters this optimizer does not hold ({len(params)} of them)")
    whole = {}
    for index, entry in state["state"].items():
        param, whole[index] = params[index], {}
        for key, value in entry.items():
            if torch.is_tensor(value) and value.ndim and isinstance(param, DTensor):
                local = param.to_local()
                if value.shape != local.shape:
                    raise ValueError(f"optimizer state {key!r} of parameter {index} is {list(value.shape)}; this rank's "
                                     f"shard of it is {list(local.shape)}")
                value = DTensor.from_local(value.to(local.device), mesh, param.placements, run_check=False,
                                           shape=param.shape, stride=param.stride())
            whole[index][key] = value
    optimizer.load_state_dict({"state": whole, "param_groups": state["param_groups"]})


@torch.no_grad()
def full_state(model: nn.Module, names: Sequence[str], mesh: DeviceMesh) -> dict[str, torch.Tensor] | None:
    """The named tensors of the model's state whole, on the CPU, on rank 0; None on the others. A collective: every
    rank calls it with the same names in the same order, since a sharded tensor is gathered from all of them.
    `names` is what a checkpoint stores (`model.stored_state` of the model before it was sharded)."""
    state = model.state_dict()
    unknown = sorted(set(names) - state.keys())
    if unknown:
        raise KeyError(f"not in the model's state: {unknown[:3]}")
    out = {}
    for name in names:
        tensor = state[name]
        whole = tensor.full_tensor() if isinstance(tensor, DTensor) else tensor
        if rank(mesh) == 0:
            out[name] = whole.detach().cpu().clone()
        del whole
    return out if rank(mesh) == 0 else None


def leave() -> None:
    """Leave the process group, once every rank has come to leave it. A run that ends without it leaves the other ranks
    waiting on a collective. The ranks wait for each other first because they do not finish together: rank 0 writes
    the gathered model alone after the last collective. A sharded run on gloo once ended rank 0 with an abort at its
    exit ("terminate called without an active exception"), after its work was done; with the wait no rank tears its
    group down while another still holds its own. Only a run's normal end calls this; a rank that failed is not
    waited for.

    Each rank then says on stderr that it left its group, so an abort after it is told apart from one inside it. The
    store `join` made goes last: every other rank counts itself out on it and closes its connection, and the store's
    host (rank 0) closes it only once all of them have, here rather than in the interpreter's teardown. A rank
    missing for LEAVE_SECONDS after the barrier ended badly; the host says which count it saw and fails."""
    if dist.is_initialized():
        me = dist.get_rank()
        dist.barrier()
        dist.destroy_process_group()
        print(f"kilearn.mesh: rank {me} left its group", file=sys.stderr, flush=True)
    held = dict(_held)
    _held.clear()
    if "store" not in held:
        return
    store = held.pop("store")
    if held["rank"] != 0:
        store.add(LEFT, 1)
        return  # this rank's connection to the store closes with the last reference to it, here
    deadline = time.monotonic() + LEAVE_SECONDS
    while (counted := store.add(LEFT, 0)) < held["world"] - 1:
        if time.monotonic() > deadline:
            raise RuntimeError(f"the store's host waited {LEAVE_SECONDS:.0f} s after the barrier for the other "
                               f"{held['world'] - 1} ranks to leave and {counted} did: a rank ended badly after it")
        time.sleep(0.01)
