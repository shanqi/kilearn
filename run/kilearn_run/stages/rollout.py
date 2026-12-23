"""One policy step on rollouts (run/README.md, "Rollouts"): rows of sampled tokens with the sampler's log-probabilities
and a reward each, collated and packed into kilearn batches, and a trainer that keeps the base loaded, one LoRA adapter
and its optimizer state across rounds, and makes one update a round, or a few on the same rows.

A row is a prompt and what a model sampled after it (`sampled` marks the sampled tokens, which carry loss), with the
sampler's log-probability of each sampled token and the advantage of its episode. Rows and how an episode's recorded
calls become them are `kilearn_run.stages.rows` (no torch); this module starts from `Row`s.
"""

from __future__ import annotations

import dataclasses
import math
import random
import time
from pathlib import Path
from typing import Mapping, Sequence

import torch
from kilearn import advantages as kadv
from kilearn import loop as kloop
from kilearn import signals as ks
from kilearn.routing import ROUTED
from kilearn.signals import Batch

from kilearn_run.stages.rows import RoundRows, Row

__all__ = ["ADV", "RLTrainer", "RoundRows", "RoundUpdate", "Row", "SLP", "WholeRound", "collate", "load_init_adapter",
           "pack"]


ADV, SLP = "advantages", "sampler_logprobs"


def collate(rows: Sequence[Row], *, seq_len: int | None = None) -> Batch:
    """Rows -> one kilearn Batch. Position t predicts token t+1, so a sampled token at index t is the loss position t-1,
    where its advantage and the server's log-probability sit too."""
    width = max(len(r.ids) for r in rows)
    if seq_len is not None and width > seq_len:
        raise ValueError(f"a row of {width} tokens exceeds seq_len {seq_len}")
    n = len(rows)
    ids = torch.zeros(n, width, dtype=torch.long)
    mask = torch.zeros(n, width - 1, dtype=torch.bool)
    adv = torch.zeros(n, width - 1, dtype=torch.float32)
    slp = torch.zeros(n, width - 1, dtype=torch.float32)
    for i, r in enumerate(rows):
        if sum(r.sampled) != len(r.sampler_logprobs):
            raise ValueError("a row needs one sampler log-probability per sampled token")
        ids[i, : len(r.ids)] = torch.tensor(r.ids, dtype=torch.long)
        at = [t - 1 for t, s in enumerate(r.sampled) if s]
        if at and at[0] < 0:
            raise ValueError("a row cannot start with a sampled token: nothing predicts it")
        idx = torch.tensor(at, dtype=torch.long)
        mask[i, idx] = True
        adv[i, idx] = r.advantage
        slp[i, idx] = torch.tensor(r.sampler_logprobs, dtype=torch.float32)
    fields = {ADV: adv, SLP: slp}
    routed = _routing(rows, width)
    if routed is not None:
        fields[ROUTED] = routed
    return Batch(input_ids=ids[:, :-1], labels=ids[:, 1:], loss_mask=mask, fields=fields)


def _routing(rows: Sequence[Row], width: int) -> torch.Tensor | None:
    """The rows' sampler routing as kilearn.routing's field [B, width - 1, layers, k]; -1 past a row's end."""
    if all(r.routing is None for r in rows):
        return None
    if any(r.routing is None for r in rows):
        raise ValueError("a step's rows all carry the sampler's routing or none do: it is replayed everywhere or "
                         "nowhere")
    tables = [torch.as_tensor(r.routing) for r in rows]
    for r, t in zip(rows, tables):
        if t.is_floating_point() or t.dtype == torch.bool or t.ndim != 3 or t.shape[0] != len(r.ids) - 1:
            raise ValueError(f"a row's routing is an integer [positions, layers, k] over its {len(r.ids) - 1} "
                             f"forwarded positions (all but its last), got {t.dtype} {list(t.shape)}")
    shapes = sorted({tuple(t.shape[1:]) for t in tables})
    if len(shapes) != 1:
        raise ValueError(f"rows' routing must share one [layers, k], got {shapes}")
    routed = torch.full((len(rows), width - 1, *tables[0].shape[1:]), -1, dtype=torch.int32)
    for i, t in enumerate(tables):
        routed[i, : t.shape[0]] = t.to(torch.int32)
    return routed


def pack(rows: Sequence[Row], *, positions: int, seq_len: int | None = None, drop_zero: bool = True) -> list[Batch]:
    """Rows -> forward passes of at most `positions` tokens (rows x width), longest first. Rows whose advantage is zero
    add no gradient and are dropped unless drop_zero is False (the null step keeps them, to measure the mask)."""
    keep = [r for r in rows if r.advantage != 0.0 or not drop_zero]
    if len({r.routing is None for r in keep}) > 1:
        raise ValueError("a step's rows all carry the sampler's routing or none do: it is replayed everywhere or "
                         "nowhere")
    keep.sort(key=lambda r: -len(r.ids))
    batches, cur = [], []
    for r in keep:
        width = len(cur[0].ids) if cur else len(r.ids)
        if cur and (len(cur) + 1) * width > positions:
            batches.append(collate(cur, seq_len=seq_len))
            cur = []
        cur.append(r)
    if cur:
        batches.append(collate(cur, seq_len=seq_len))
    return batches


def load_init_adapter(model, adapter_dir: str | Path, base_manifest: Mapping, params) -> dict:
    """Start from a saved adapter (a run that continues an earlier adapter): copy its LoRA tensors into the adapter the
    session already made, in place, so the optimizer keeps its parameters. kilearn verifies the artifact (files, config
    hash, every tensor, fingerprint); this refuses a different base, rank, alpha, target set or tensor set, so the
    served round-0 adapter is exactly the given one. Returns a short record of what was loaded."""
    from kilearn import adapters as ka

    manifest, stored = ka.verify(adapter_dir)
    if manifest["kind"] != "adapter":
        raise ValueError(f"{adapter_dir} is a {manifest['kind']}, not an adapter")
    info = manifest["adapter"]
    if info["base_compat_key"] != base_manifest["digest"]:
        raise ValueError(f"adapter was trained on base {info['base_compat_key'][:12]}, not {base_manifest['digest'][:12]}")
    if info.get("overrides"):
        raise ValueError("an adapter with per-module rank overrides cannot start an RL run")
    want = (int(params.rank), float(params.alpha), sorted(params.targets))
    got = (int(info["rank"]), float(info["alpha"]), sorted(info["targets"]))
    if want != got:
        raise ValueError(f"adapter rank/alpha/targets {got} differ from the recipe's {want}")
    live = ka.adapter_state(model)
    tensors = {n.removeprefix(ka.PEFT_PREFIX): t for n, t in stored.items()}
    if set(tensors) != set(live):
        missing, extra = sorted(set(live) - set(tensors))[:3], sorted(set(tensors) - set(live))[:3]
        raise ValueError(f"adapter tensors differ from the session's: missing {missing}, unexpected {extra}")
    for n, t in tensors.items():
        if tuple(t.shape) != tuple(live[n].shape):
            raise ValueError(f"{n}: shape {tuple(t.shape)} != {tuple(live[n].shape)}")
    with torch.no_grad():
        for n, t in tensors.items():
            live[n].copy_(t.to(device=live[n].device, dtype=live[n].dtype))
    return {"adapter": str(adapter_dir), "tensors": len(tensors), "step": manifest.get("step"),
            "base": info["base_compat_key"][:16]}


class RLTrainer:
    """The base loaded once; a LoRA adapter and its AdamW state kept across rounds; one update a round, or a few
    (`kilearn_run.rl.rounds.train_rounds(updates=)`)."""

    refusals = (kloop.MismatchRefused,)  # how it refuses a round (its mismatch gate): rl.rounds.train_rounds' default

    def __init__(self, recipe, backend=None, *, records_dir=None, init_adapter: str | Path | None = None,
                 kl_beta: float = 0.0, kl_form: str = "exact", kl_clip: float | None = None,
                 aggregation: str = "token", pg_form: str = "masked",
                 pg_band: tuple[float, float] | None = None, kl_against: str = "base",
                 pg_cap: float | None = None, gate: ks.MismatchGate | None = None):
        """`kl_beta` > 0 adds a KL penalty to the reference policy at every loss token, at that coefficient, in
        `kl_form` "exact" or "k3" (kilearn.signals.ReferenceKL). 0, the default, is the update it always was. The
        reference is `kl_against`: "base" (the default), the base with the adapter off; or "start", the adapter
        as this trainer began, `init_adapter` when one is given, frozen there for every round.
        `aggregation` is the policy gradient's, the KL's and the warm start's: "token" (the
        default), or "sequence", each sequence's token mean averaged over sequences. `pg_form` is the policy
        gradient's (kilearn.signals.PolicyGradient): "masked" (the default) with `pg_band` as its ratio band
        (None: [0.5, 2]), or "ppo", the clipped surrogate, whose clip range `pg_band` must then give, e.g.
        (0.8, 1.28), or "tis", truncated importance sampling, whose weight bound `pg_cap` must then give, e.g. 2.0.

        `gate` (kilearn.signals.MismatchGate; None, the default, gates nothing) refuses a round whose trainer sits too
        far from the sampler at the policy gradient's tokens, before anything moves: `step` raises
        kilearn.loop.MismatchRefused. After the first round that passes, a gate with a multiple is tightened to that
        round's own measurement (`MismatchGate.calibrated`), once."""
        from kilearn_run import site
        from kilearn_run.device import backend_for

        self.recipe = recipe
        self.backend = backend or backend_for(recipe.backend, run_options=recipe.run_options)
        t0 = time.perf_counter()
        self.loaded = self.backend.load(recipe.base, base_dtype=recipe.base_dtype)
        t1 = time.perf_counter()
        self.session = self.backend.prepare(
            self.loaded, params=recipe.params, precision=recipe.precision, optimizer=recipe.optimizer,
            admit=site.admit_for(recipe.admission, records_dir), seed=recipe.seed,
            activation_checkpointing=recipe.activation_checkpointing, deterministic=recipe.deterministic,
            tf32=recipe.tf32, run_options=recipe.run_options)
        self.seconds = {"load": t1 - t0, "prepare": time.perf_counter() - t1}
        self.init = load_init_adapter(self.loaded.model, init_adapter, self.loaded.manifest, recipe.params) \
            if init_adapter else None
        if pg_form == "ppo" and pg_band is None:
            raise ValueError("pg_form 'ppo' needs pg_band, its clip range (low, high), e.g. (0.8, 1.28): the masked "
                             "form's default band [0.5, 2] is not a ppo range")
        if pg_form == "tis" and pg_cap is None:
            raise ValueError("pg_form 'tis' needs pg_cap, the bound on its weight min(exp(trainer - sampler), cap), "
                             "e.g. 2.0")
        band = {} if pg_band is None else {"low": float(pg_band[0]), "high": float(pg_band[1])}
        cap = {} if pg_cap is None else {"cap": float(pg_cap)}
        self.signal = ks.PolicyGradient(aggregation=aggregation, form=pg_form, **band, **cap)
        if gate is not None and not isinstance(gate, ks.MismatchGate):
            raise ValueError(f"gate is a kilearn.signals.MismatchGate or None, got {type(gate).__name__}")
        self.gate = gate
        self.aggregation = aggregation
        if (isinstance(kl_beta, bool) or not isinstance(kl_beta, (int, float)) or not math.isfinite(kl_beta)
                or kl_beta < 0):
            raise ValueError("kl_beta must be a finite number >= 0")
        self.kl = (ks.Weighted(ks.ReferenceKL(kl_form, clip=kl_clip, aggregation=aggregation, against=kl_against),
                               float(kl_beta)) if kl_beta > 0 else None)
        self.steps = 0
        self._settings = {"kl_beta": float(kl_beta), "kl_form": kl_form, "kl_clip": kl_clip, "kl_against": kl_against,
                          "aggregation": aggregation, "pg_form": pg_form,
                          "pg_band": None if pg_band is None else [float(b) for b in pg_band], "pg_cap": pg_cap,
                          "gate": None if gate is None else dataclasses.asdict(gate),
                          "init_adapter": init_adapter is not None}
        if self.kl is not None and kl_against == "start":
            self.hold_reference_here()
        elif self.init is not None:
            self._shared()

    def settings(self) -> dict:
        """What this trainer was built with, as plain data (a rounds folder's init/run.json): its loss (policy
        gradient, KL, aggregation, gate as given), whether it started from an adapter, the backend's name, and the
        recipe (its name, digest and settings) without the paths it names (base, data, a start adapter)."""
        recipe = self.recipe.to_dict()
        for path in ("base", "data"):
            recipe.pop(path, None)
        if isinstance(recipe.get("params"), dict) and "init" in recipe["params"]:
            recipe["params"]["init"] = True
        return {**self._settings, "backend": getattr(self.backend, "name", None),
                "recipe": {"digest": self.recipe.digest, **recipe}}

    def facts(self) -> dict:
        """What this trainer runs on, as plain data (a rounds folder's init/run.json "backend", and each resume's): its
        backend's facts (device, memory, dtype support, library versions; each replica's device, on several)."""
        return dict(self.backend.facts())

    def _shared(self) -> None:
        """What this trainer set in its session outside a step (its start adapter, its KL reference) made every
        replica's, on a backend that holds several (`share`)."""
        share = getattr(self.backend, "share", None)
        if callable(share):
            share(self.session)

    def hold_reference_here(self) -> None:
        """The adapter as it is now becomes the KL reference (against "start") for every later step. Taken at
        construction, after `init_adapter` is in place; a caller that trains before round 0 (a warm start's `sft`)
        takes it again, so round 0's adapter is the reference. Refused when the KL is not against the start."""
        from kilearn import adapters as ka

        if self.kl is None or self.kl.against != "start":
            raise ValueError("this trainer's KL is not against the start: there is no start reference to hold")
        self.session.run.reference_start = ka.snapshot(self.loaded.model)
        self._shared()

    def step(self, rr: RoundRows, *, lr: float, drop_zero: bool = True, gated: bool = True) -> dict:
        """One update on `rr`'s rows at `lr`. `gated` False makes it without the gate and leaves the gate as it is:
        for a round's later updates (`kilearn_run.rl.rounds.train_rounds(updates=)`), where the trainer has moved
        from the sampler on purpose and the mismatch measures that move, not the sampler."""
        # A row longer than seq_len is left out and counted, so one long episode cannot end the run.
        fits = [r for r in rr.rows if len(r.ids) <= self.recipe.batch.seq_len]
        batches = pack(fits, positions=self.recipe.batch.positions, seq_len=self.recipe.batch.seq_len,
                       drop_zero=drop_zero)
        out: dict = {"step": self.steps, "lr": lr, "forward_passes": len(batches), **rr.counts,
                     "rows_too_long": len(rr.rows) - len(fits), "longest_row": max((len(r.ids) for r in rr.rows),
                                                                                    default=0)}
        if not batches:
            out["skipped"] = "no row with signal"
            return out
        self.backend.synchronize()
        t0 = time.perf_counter()
        signals = [self.signal] + ([self.kl] if self.kl is not None else [])
        # Without a gate the call is the one it always was, so a backend that predates the gate still steps.
        gate = self.gate if gated else None
        given = {"gate": gate} if gate is not None else {}
        if gate is not None:
            out["gate"] = dataclasses.asdict(gate)
        m = self.backend.step(self.session, batches, signals, max_grad_norm=self.recipe.max_grad_norm, lr=lr,
                              **given)
        self.backend.synchronize()
        return self._made(out, m, time.perf_counter() - t0, gated=gated)

    def _made(self, out: dict, m, seconds: float, *, gated: bool = True) -> dict:
        """A step made (m: kilearn's StepMetrics): counted, the gate tightened once (by a gated step only), and `out`
        completed."""
        self.steps += 1
        if gated and self.gate is not None and self.gate.multiple is not None:
            self.gate = self.gate.calibrated(m.mismatch)  # the first round that passed: bounds at its own measure
            out["gate_calibrated"] = dataclasses.asdict(self.gate)
        if self.kl is not None:  # the weighted term's mean is beta × KL; the KL itself is reported
            kl = m.loss.get(self.kl.name)
            out["kl"] = kl / self.kl.coefficient if kl is not None else None
        weight = m.weight.get(self.signal.name, 0.0)
        masked = m.masked.get(self.signal.name, 0.0)
        out.update(loss=m.loss.get(self.signal.name), weight=weight, masked=masked,
                   masked_share=masked / weight if weight else None,  # kilearn's weight counts the masked tokens too
                   mismatch=getattr(m, "mismatch", {}).get(self.signal.name), grad_norm=m.grad_norm,
                   quarantined=list(m.quarantined), seconds=seconds, memory=self.backend.memory())
        if getattr(m, "routing", None):  # the sampler's routing replayed: its positions, and where the trainer differed
            out["routing"] = m.routing
        return out

    def begin(self, *, drop_zero: bool = True, gated: bool = True) -> RoundUpdate | WholeRound:
        """One round's update made a part at a time (RoundUpdate): the forward and backward passes of each part of
        the round's rows as it comes, the update once the last is in. `drop_zero` and `gated` as `step`'s. A trainer
        that cannot (aggregation "constant", whose denominator is not the weight; a backend that makes a step from all
        its micro-batches at once) holds the parts and makes `step` on all of them at the end (WholeRound)."""
        if self.aggregation in ("token", "sequence") and getattr(self.backend, "streams", False):
            return RoundUpdate(self, drop_zero=drop_zero, gated=gated)
        return WholeRound(self, drop_zero=drop_zero, gated=gated)

    def sft(self, rr: RoundRows, *, lr: float, epochs: int, rows_per_step: int = 16, seed: int = 0) -> dict:
        """Cross-entropy on the sampled tokens of `rr`'s rows (the warm start), `epochs` passes in a seeded order,
        one optimizer step per `rows_per_step` rows. Rows over seq_len are left out and counted."""
        fits = [r for r in rr.rows if len(r.ids) <= self.recipe.batch.seq_len]
        out: dict = {"rows": len(fits), "rows_too_long": len(rr.rows) - len(fits), "lr": lr, "epochs": epochs,
                     "steps": [], **rr.counts}
        if not fits:
            out["skipped"] = "no rows"
            return out
        ce = ks.CrossEntropy("token" if self.aggregation == "constant" else self.aggregation)
        rng = random.Random(seed)
        t0 = time.perf_counter()
        for ep in range(epochs):
            order = list(fits)
            rng.shuffle(order)
            for i in range(0, len(order), rows_per_step):
                batches = pack(order[i:i + rows_per_step], positions=self.recipe.batch.positions,
                               seq_len=self.recipe.batch.seq_len, drop_zero=False)
                m = self.backend.step(self.session, batches, [ce], max_grad_norm=self.recipe.max_grad_norm, lr=lr)
                out["steps"].append({"epoch": ep, "loss": m.loss.get(ce.name), "grad_norm": m.grad_norm})
        self.backend.synchronize()
        out.update(seconds=time.perf_counter() - t0, memory=self.backend.memory())
        return out

    def gap(self, rr: RoundRows, *, rows: int = 64) -> dict:
        """Trainer against server on the sampled tokens of up to `rows` rows: the mean negative log-probability each
        gives, per row. No gradient. The two differ by the 4-bit server's numerics and nothing else at step 0."""
        sample = [r for r in rr.rows if len(r.ids) <= self.recipe.batch.seq_len][:rows]
        if not sample:
            return {}
        batches = [collate([r], seq_len=self.recipe.batch.seq_len) for r in sample]
        trainer = self.backend.evaluate(self.session, batches)
        server = [-sum(r.sampler_logprobs) / len(r.sampler_logprobs) for r in sample]
        diffs = [t - s for t, s in zip(trainer, server)]
        return {"rows": len(sample), "trainer_nll": sum(trainer) / len(trainer), "server_nll": sum(server) / len(server),
                "mean_abs_row_gap": sum(abs(d) for d in diffs) / len(diffs)}

    def save(self, out_dir: str | Path, *, codec: Mapping | None = None) -> dict:
        return self.backend.save(self.session, out_dir, step=self.steps, data_sha256=None, train_state=None,
                                 codec=codec)

    def save_state(self, path: str | Path, *, run: str | Path) -> dict:
        """What resumes this trainer beside a saved adapter (`resume`), in the sidecar the runner writes beside an
        adapter checkpoint (kilearn_run.run.state.train_state, save_train_state): the optimizer's state,
        "data_position" None (rows come from rounds, not a stream), "step" the optimizer steps made (`steps`: every
        update, a round's later ones too), the quarantined partitions, and `run`; then what the adapter alone does not
        hold: "next_step" (kilearn's count of steps, a warm start's `sft` steps too), "masters" (each A and B that
        trains in a wider dtype than the adapter is written in: on a base held in bf16, the fp32 masters, exactly;
        none on an fp32 base), "reference_start" (the KL reference against "start", or None) and "gate" (the gate as
        it is now, calibrated or not; None without one). Its file, sha256 and byte count."""
        from kilearn_run.run.state import adapter_masters, save_train_state, train_state

        reference = self.session.run.reference_start
        state = {**train_state(self.session, step=self.steps, run=run), "next_step": self.session.run.next_step,
                 "masters": adapter_masters(self.loaded.model),
                 "reference_start": None if reference is None else {n: t.detach().cpu().clone()
                                                                   for n, t in reference.items()},
                 "gate": None if self.gate is None else dataclasses.asdict(self.gate)}
        return save_train_state(state, path)

    def resume(self, adapter_dir: str | Path, state_path: str | Path | None = None) -> dict:
        """Continue a run where it saved `adapter_dir` and, beside it, the state `save_state` wrote at `state_path`
        (kilearn_run.rl.rounds.train_rounds(resume=True)): the adapter's tensors copied into this trainer's adapter in
        place (`load_init_adapter`: verified, and refused unless it is this trainer's specification on this base), its
        masters over them where the state keeps them, then the optimizer's state, the partitions quarantined and the
        step counts (the backend's `restore`), the KL reference against "start" and the gate. Made every replica's on
        a backend that holds several (`share`). A trainer built as the run's was (the same recipe and arguments)
        then makes the steps the run would have made, to the bit. Without `state_path`, the adapter only, with a
        fresh optimizer. Returns a short record of what was taken back."""
        from kilearn import adapters as ka

        model = self.loaded.model
        live = ka.adapter_state(model)
        state = None
        if state_path is not None:  # checked whole before anything is taken back: a refusal leaves the trainer as is
            state = torch.load(state_path, map_location="cpu", weights_only=True)
            missing = [k for k in ("masters", "gate") if k not in state]
            narrowed = any(getattr(m, ab).weight.dtype != m.weight.dtype
                           for m in ka.adapted_modules(model).values() for ab in ("lora_A", "lora_B"))
            if ("masters" in missing and narrowed) or ("gate" in missing and self.gate is not None):
                raise ValueError(f"{state_path} was saved by an earlier kilearn-run that kept no {missing}: on this "
                                 "trainer it cannot resume the run to the bit")
            masters = state.get("masters") or {}
            unknown = sorted(set(masters) - set(live))
            if unknown:
                raise ValueError(f"{state_path}: masters {unknown[:3]} are not this trainer's adapter tensors")
            for n, t in masters.items():
                if tuple(t.shape) != tuple(live[n].shape) or t.dtype != live[n].dtype:
                    raise ValueError(f"{state_path}: master {n} is {t.dtype} {tuple(t.shape)}, the trainer's "
                                     f"{live[n].dtype} {tuple(live[n].shape)}")
            reference = state.get("reference_start")
            against_start = self.kl is not None and self.kl.against == "start"
            if (reference is not None) != against_start:
                raise ValueError(f"{state_path} holds {'a' if reference is not None else 'no'} KL reference against "
                                 f"the start, and this trainer's KL is {'' if against_start else 'not '}against it")
            gate = state.get("gate")
            if (gate is None) != (self.gate is None):
                raise ValueError(f"{state_path} was saved by a trainer {'without' if gate is None else 'with'} a gate, "
                                 f"and this one has {'one' if gate is None else 'none'}")
        record = load_init_adapter(model, adapter_dir, self.loaded.manifest, self.recipe.params)
        record["state"] = None
        if state is not None:
            live = ka.adapter_state(model)  # the tensors the adapter was just copied into
            with torch.no_grad():
                for n, t in masters.items():
                    live[n].copy_(t.to(live[n].device))
            self.backend.restore(self.session, {k: state.get(k) for k in ("optimizer", "quarantined", "next_step")})
            self.steps = int(state["step"])
            if reference is not None:
                self.session.run.reference_start = {n: t.to(live[n].device) for n, t in reference.items()}
            if gate is not None:
                self.gate = ks.MismatchGate(**{k: tuple(v) if isinstance(v, list) else v for k, v in gate.items()})
            record["state"] = {"step": self.steps, "next_step": self.session.run.next_step,
                               "masters": len(masters), "quarantined": sorted(self.session.run.quarantined)}
        self._shared()
        return record

    def soup(self, sources: Sequence[str | Path], weights: Sequence[float], out_dir: str | Path, *,
             codec: Mapping | None = None, form: str = "exact") -> dict:
        """One adapter whose update is the weighted mean of the `sources`' updates, exactly, or of their A and B at
        their rank (`form`, kilearn.adapters.soup): adapters on this trainer's base of its adapter's specification,
        such as its own rounds. Written from the model this trainer holds, whose adapter, optimizer and what trains go
        on as they were. Returns its manifest."""
        from kilearn import adapters as ka

        return ka.soup(self.loaded.model, sources, weights, out_dir, base_manifest=self.loaded.manifest,
                       precision=self.session.precision, codec=codec, form=form)

    def load_peft(self, peft_dir: str | Path, *, names=None, targets: str | None = None) -> dict:
        """Start from a PEFT folder (a server's adapter, under its `names`): copied into this trainer's adapter in
        place (kilearn.peft.load, refused unless it is exactly that adapter's shape); with a KL against the start,
        it becomes the reference. Returns load's record."""
        from kilearn import peft

        record = peft.load(self.loaded.model, peft_dir, names=names or peft.Names(), targets=targets)
        if self.kl is not None and self.kl.against == "start":
            self.hold_reference_here()
        else:
            self._shared()
        return record



class RoundUpdate:
    """One round's update made from its rows a part at a time (`RLTrainer.begin`): `add(rows)` runs the forward and
    backward passes of a part as soon as it is there (packed as `step` packs, within the part); `finish(lr=)` makes
    the update once the last part is in, and returns what `step` returns, with the number of parts. `discard()` drops
    a round that will not be finished (refused, stopped): nothing moved. `gated` False: without the trainer's gate
    (`RLTrainer.step`).

    The update is `step`'s over all the round's rows: the same loss and normalisation over the whole round, kilearn's
    `loop.Partial` (each signal's raw sum as the parts come, divided by the round's total at the end). It is rounded in
    part order, so it is not `step`'s to the last bit; the same parts in the same order give the same bytes whenever
    each came. A round with nothing to learn from is skipped, as `step` skips it."""

    def __init__(self, trainer: RLTrainer, *, drop_zero: bool = True, gated: bool = True):
        if not callable(getattr(trainer.backend, "begin", None)):
            raise ValueError(f"backend {getattr(trainer.backend, 'name', trainer.backend)!r} cannot make a step a few "
                             "micro-batches at a time")
        self.trainer, self.drop_zero, self.gated = trainer, bool(drop_zero), bool(gated)
        self.signals = [trainer.signal] + ([trainer.kl] if trainer.kl is not None else [])
        self.gate = trainer.gate if self.gated else None
        self.partial = trainer.backend.begin(trainer.session, self.signals, max_grad_norm=trainer.recipe.max_grad_norm,
                                             gate=self.gate)
        self.parts = self.rows = self.too_long = self.longest = self.passes = 0
        self.seconds = 0.0
        self.done = False

    def add(self, rows: Sequence[Row]) -> dict:
        """The forward and backward passes of one part's rows (rows over seq_len left out and counted)."""
        if self.done:
            raise ValueError("this round's update is finished or discarded")
        recipe, backend = self.trainer.recipe, self.trainer.backend
        fits = [r for r in rows if len(r.ids) <= recipe.batch.seq_len]
        batches = pack(fits, positions=recipe.batch.positions, seq_len=recipe.batch.seq_len, drop_zero=self.drop_zero)
        self.parts += 1
        self.rows += len(rows)
        self.too_long += len(rows) - len(fits)
        self.longest = max([self.longest, *(len(r.ids) for r in rows)])
        self.passes += len(batches)
        seconds = 0.0
        if batches:
            backend.synchronize()
            t0 = time.perf_counter()
            backend.accumulate(self.trainer.session, self.partial, batches)
            backend.synchronize()
            seconds = time.perf_counter() - t0
            self.seconds += seconds
        return {"rows": len(rows), "forward_passes": len(batches), "seconds": seconds}

    def finish(self, *, lr: float, counts: Mapping | None = None) -> dict:
        """The update at `lr`, once the round's last part is in: `step`'s record (`counts` in it, as a RoundRows'
        counts are), and "parts". kilearn.loop.MismatchRefused when the gate refuses it: nothing moved."""
        if self.done:
            raise ValueError("this round's update is finished or discarded")
        self.done = True
        trainer = self.trainer
        out: dict = {"step": trainer.steps, "lr": lr, "forward_passes": self.passes, **(counts or {}),
                     "rows_too_long": self.too_long, "longest_row": self.longest, "parts": self.parts,
                     "streamed": True}
        if not self.passes:
            out["skipped"] = "no row with signal"
            return out
        if self.gate is not None:
            out["gate"] = dataclasses.asdict(self.gate)
        trainer.backend.synchronize()
        t0 = time.perf_counter()
        m = trainer.backend.finish(trainer.session, self.partial, lr=lr)
        trainer.backend.synchronize()
        return trainer._made(out, m, self.seconds + time.perf_counter() - t0, gated=self.gated)

    def discard(self) -> None:
        """Drop the round: its gradients go, and nothing moved."""
        if not self.done:
            self.done = True
            self.trainer.backend.discard(self.trainer.session, self.partial)


class WholeRound:
    """A round's update from all its rows at once (`RLTrainer.step`), its parts held as they come: RoundUpdate's
    interface for a trainer that cannot make a step a part at a time. The update `step` makes, without the overlap."""

    def __init__(self, trainer: RLTrainer, *, drop_zero: bool = True, gated: bool = True):
        self.trainer, self.drop_zero, self.gated = trainer, bool(drop_zero), bool(gated)
        self.held: list[Row] = []
        self.parts = self.rows = 0
        self.done = False

    def add(self, rows: Sequence[Row]) -> dict:
        if self.done:
            raise ValueError("this round's update is finished or discarded")
        self.held.extend(rows)
        self.parts += 1
        self.rows += len(rows)
        return {"rows": len(rows), "forward_passes": 0, "seconds": 0.0}

    def finish(self, *, lr: float, counts: Mapping | None = None) -> dict:
        if self.done:
            raise ValueError("this round's update is finished or discarded")
        self.done = True
        out = self.trainer.step(RoundRows(rows=self.held, counts=dict(counts or {})), lr=lr, drop_zero=self.drop_zero,
                                gated=self.gated)
        return {**out, "parts": self.parts, "streamed": False}

    def discard(self) -> None:
        self.done = True
        self.held = []
