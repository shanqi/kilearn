"""t1: RL rounds with kilearn's trainer on the device (kilearn_run.rl.rounds, run by kilearn_run.testing.rl.WordsRun:
both sides of a run on the tiny model, the sampling side's server a copy of the model of its own).

Rounds train with the overlap (each group trained as it lands) on one card, on an fp32 base and on a bf16 base with
fp32 masters: the run ends, every round is made part by part, the trainer scores what the server sampled, and the run
records the device it trained on. The overlap gives each round the adapter that waiting for the round gives. Two
replicas (two cards over NCCL, or two CPU processes over gloo) make the one card's updates, each replica's process has
its own card current, and a replica whose parameters drifted stops the save."""

from __future__ import annotations

import json

import pytest
import torch

pytestmark = pytest.mark.t1

ROUNDS, LR = 3, 0.01

# The accelerator gate's bounds (kilearn/fixtures/accelerator/mps_tiny_fp32.json): a log-probability within 1e-4 of
# the CPU's on average; a gradient within rtol 1e-3, atol 1e-5; a resume on one device within rtol 1e-5, atol 1e-6.
GATE_LOGPROB, GATE_RTOL, GATE_ATOL, SAME_RTOL, SAME_ATOL = 1e-4, 1e-3, 1e-5, 1e-5, 1e-6


def _recipe(root, word_tokenizer, base, *, precision="fp32", replicas=1):
    """`words_recipe` on `base`, admitted under the experimental policy: a kit's other pins are recorded, not
    refused."""
    from kilearn_run import recipe as rc
    from kilearn_run.testing.rl import words_recipe

    return rc.with_overrides(words_recipe(root, word_tokenizer, base=base, replicas=replicas, precision=precision),
                             {"admission": "experimental"})


def _adapters(folder, rounds) -> list[dict]:
    """Each round's adapter tensors, as written."""
    from kilearn import adapters as ka
    from safetensors.torch import load_file

    return [load_file(str(folder.round(r) / "adapter" / ka.WEIGHTS_FILE)) for r in range(rounds)]


def _groups(folder, rounds) -> list[list]:
    """What each round sampled: each group's task, status and rewards, in draw order."""
    out = []
    for r in range(rounds):
        lines = (folder.round(r) / "groups.jsonl").read_text(encoding="utf-8").splitlines()
        out.append([(g["task"], g["status"], g.get("rewards")) for g in map(json.loads, filter(None, lines))])
    return out


def _run(root, recipe, word_tokenizer, devices, server_device, *, overlap=True, slow=0.0, then=None):
    """A WordsRun of ROUNDS rounds on `devices`; the trainer's gap to the server before each round's first update
    (`mean_abs_row_gap`), the training log, and `then(run)` before the run closes."""
    from kilearn_run.rl.rows import RoundRows
    from kilearn_run.testing.rl import WordsRun

    root.mkdir(parents=True, exist_ok=True)
    with WordsRun(root, recipe, word_tokenizer, None, devices=devices, server_device=server_device,
                  slow=slow) as run:
        trainer, gaps = run.trainer, []
        begin = trainer.begin

        def measured(**kw):  # before each round's first update, the trainer on the rows the server sampled
            update = begin(**kw)
            add, finish, held = update.add, update.finish, []

            def adding(rows):
                held.extend(rows)
                return add(rows)

            def finishing(**k):
                gaps.append(trainer.gap(RoundRows(rows=held, counts={})).get("mean_abs_row_gap"))
                return finish(**k)

            update.add, update.finish = adding, finishing
            return update

        trainer.begin = measured
        log = run.train(ROUNDS, lr=LR, overlap=overlap, keep_train_states=True)
        extra = then(run) if then is not None else None
    return run.folder, log, gaps, extra


def _same_device(folder, device: str) -> dict:
    """The facts the training side recorded in init/run.json: they name the device it trained on."""
    run = json.loads((folder.init / "run.json").read_text(encoding="utf-8"))
    facts = run["backend"]
    assert facts["backend"] == f"torch:{device}", facts["backend"]
    return facts


@pytest.mark.parametrize("dtype", ["fp32", "bf16"])
def test_rounds_with_the_overlap_train_on_the_device(pg_kind, device, server_device, tmp_path, word_tokenizer,
                                                     tiny_base, bf16_base, dtype, record_property):
    """Three rounds, each group trained as it lands: the run ends after its rounds, every round that trains is made
    part by part, its adapter is on the device in the trainer's dtype (fp32 masters on the bf16 base), the trainer
    scores what the server sampled (to the gate's log-probability bound where the server serves the fp32 base on the
    CPU; on one device, or in bf16, to ten times it), and the run records the device it trained on."""
    from kilearn import adapters as ka

    base = tiny_base if dtype == "fp32" else bf16_base
    recipe = _recipe(tmp_path, word_tokenizer, base, precision=dtype)
    folder, log, gaps, live = _run(tmp_path / "run", recipe, word_tokenizer, [str(device)], server_device,
                                   then=lambda run: ka.adapter_state(run.trainer.loaded.model))
    done = json.loads((folder.root / "done.json").read_text(encoding="utf-8"))
    assert done["ended"] == "rounds" and done["rounds"] == ROUNDS
    steps = [json.loads((folder.round(r) / "step.json").read_text(encoding="utf-8")) for r in range(ROUNDS)]
    assert any(s.get("updates", 0) >= 1 for s in steps) and gaps
    assert all(s["streamed"] for s in steps if s.get("updates", 0) >= 1)
    assert all(t.device.type == device.type and t.dtype == torch.float32 for t in live.values())
    bound = GATE_LOGPROB if dtype == "fp32" and server_device == "cpu" and device.type != "cpu" else 10 * GATE_LOGPROB
    record_property("max_trainer_server_gap", max(gaps))
    assert all(g is not None and g <= bound for g in gaps), gaps
    _same_device(folder, str(device))


def test_the_overlap_gives_each_round_the_adapter_of_waiting_for_the_round(pg_kind, device, server_device, tmp_path,
                                                                           word_tokenizer, tiny_base, record_property):
    """The same run trained as each group lands (its tries slowed at random, so the parts land at other times) and
    once each round is rolled: the same groups sampled, and each round's adapter the same, to the bit off CUDA (as on
    the CPU, test_rl_rounds.py) and to the gate's resume bound on it."""
    recipe = _recipe(tmp_path, word_tokenizer, tiny_base)
    runs = {}
    for overlap in (True, False):
        folder, log, _, _ = _run(tmp_path / f"overlap-{overlap}", recipe, word_tokenizer, [str(device)], server_device,
                                 overlap=overlap, slow=0.03 if overlap else 0.0)
        runs[overlap] = (_groups(folder, ROUNDS), _adapters(folder, ROUNDS))
    assert runs[True][0] == runs[False][0]
    exact = True
    for r, (a, b) in enumerate(zip(runs[True][1], runs[False][1])):
        assert a.keys() == b.keys() and a, r
        exact &= all(torch.equal(a[n], b[n]) for n in a)
        for n in a:
            torch.testing.assert_close(a[n].float(), b[n].float(), rtol=SAME_RTOL, atol=SAME_ATOL, msg=f"round {r} {n}")
    record_property("overlap_exact", exact)
    if device.type != "cuda":
        assert exact


def test_two_replicas_make_the_one_cards_updates_each_on_its_own_card(pg_kind, replicas, server_device, tmp_path,
                                                                      word_tokenizer, tiny_base, record_property):
    """One run on the first device, and the same run on two replicas (each part's three passes shared out, their sums
    added over NCCL, or gloo on the CPU, at the update): the same groups sampled, and each round's adapter the one
    device's to the gate's bounds. On CUDA each replica's process has its own card current. A replica whose
    parameters are no longer the others' is found before anything is saved."""
    from kilearn_run.device.replicated import ReplicaError

    recipe = _recipe(tmp_path, word_tokenizer, tiny_base, replicas=2)
    one, _, _, _ = _run(tmp_path / "one", recipe, word_tokenizer, [replicas[0]], server_device)

    def drifted(run):
        facts = run.trainer.facts()
        with torch.no_grad():
            next(p for p in run.trainer.loaded.model.parameters() if p.requires_grad).add_(1.0)
        with pytest.raises(ReplicaError, match="no longer hold"):
            run.backend.save(run.trainer.session, tmp_path / "never", step=0, data_sha256=None, train_state=None,
                             codec=None)
        return facts

    two, _, _, facts = _run(tmp_path / "two", recipe, word_tokenizer, list(replicas), server_device, then=drifted)
    assert not (tmp_path / "never").exists()
    assert facts["replicas"] == 2 and facts["devices"] == list(replicas)
    if replicas[0].startswith("cuda"):
        assert facts["collective"] == "nccl"
        assert facts["replica_current_devices"] == [int(d.split(":")[1]) for d in replicas]
    assert _groups(one, ROUNDS) == _groups(two, ROUNDS)
    steps = [json.loads((two.round(r) / "step.json").read_text(encoding="utf-8")) for r in range(ROUNDS)]
    assert all(s["forward_passes"] == 3 * s["parts"] for s in steps if s.get("updates", 0) >= 1)
    worst = 0.0
    for r, (a, b) in enumerate(zip(_adapters(one, ROUNDS), _adapters(two, ROUNDS))):
        assert a.keys() == b.keys() and a, r
        for n in a:
            torch.testing.assert_close(b[n].float(), a[n].float(), rtol=GATE_RTOL, atol=GATE_ATOL, msg=f"round {r} {n}")
            worst = max(worst, float((b[n].float() - a[n].float()).abs().max()))
    record_property("max_adapter_gap", worst)
