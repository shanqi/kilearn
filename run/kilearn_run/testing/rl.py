"""Test helpers for RL runs (`kilearn_run.rl.rounds`): a whole run on kilearn's tiny model, and fakes of its parts.

A whole run, on the CPU or on a device:
- `LocalServer` answers the OpenAI-compatible endpoints a run uses (/v1/models, /v1/chat/completions with token ids
  and log-probabilities, /v1/load_lora_adapter, /v1/unload_lora_adapter, /reset_prefix_cache). It renders a chat with
  the word tokenizer's template, samples with kilearn.rollout.sample (whose log-probabilities come from the trainer's
  own forward pass, so the trainer's ratio is exactly 1 at temperature 1), and serves each loaded adapter by loading
  its weights into its own copy of the model before sampling.
- `words_env` is an environment: each task's prompt is a few words; a try passes when the first token the policy
  samples is one of `passing` (by default the word tokenizer's own words, ids below 20 of the tiny model's 256). The
  random tiny model passes a few of its tries, so some of its groups are mixed, and an adapter can learn to pass more.
- `WordsRun` builds both sides of a run on `words_env` (kilearn's trainer, a `LocalServer` of its own, the passing
  words `reachable_words`), on the recipe `words_recipe` gives, and runs them; the trainer on one device or on
  replicas.

The rounds' parts, faked, with no model and no server:
- `FakeTrainer` (its update a `FakeUpdate`, its refusal `Refused`) is a trainer for `train_rounds`, `FakeServer` a
  server for `Rollouts`, and `fake_adapter` writes the adapter folder they hash and serve.
- `scripted_env` is an environment whose tries are scripted (`ScriptedTask`s), `scripted_rollouts` a sampling side on
  it, and `both_sides` one run of both sides on it, with any trainer.

Nothing at run time uses this module; tests do, and a check of a device can.
"""

from __future__ import annotations

import json
import random
import threading
import time
import types
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch

from kilearn import loop
from kilearn import rollout as kr
from kilearn_run.envs import Episode, Grade
from kilearn_run.rl import rounds as rd
from kilearn_run.rl.curriculum import Curriculum
from kilearn_run.rl.groups import GroupSampler
from kilearn_run.rl.rows import RoundRows
from kilearn_run.rl.trainer import RLTrainer, load_init_adapter
from kilearn_run.serve import Call, chat
from kilearn_run.serve.vllm import Server

__all__ = ["FakeServer", "FakeTrainer", "FakeUpdate", "LocalServer", "Refused", "ScriptedTask", "WordTask",
           "WordsRun", "both_sides", "fake_adapter", "reachable_words", "scripted_env", "scripted_rollouts",
           "words_env", "words_recipe"]


class LocalServer:
    """A vLLM stand-in (module docstring) for `model` (a module with its adapter's parameters in place) on
    `tokenizer_dir`.
    It serves the model as it is under `name`, and each loaded adapter under its own name, computing under the
    `precision` contract the model was loaded for ("bf16" on a base held in bf16), as the trainer does."""

    def __init__(self, loaded, params, tokenizer_dir: Path, *, name: str, precision: str = "fp32"):
        from tokenizers import Tokenizer

        self.loaded, self.params, self.name, self.precision = loaded, params, name, precision
        self.tok = Tokenizer.from_file(str(Path(tokenizer_dir) / "tokenizer.json"))
        self.vocab = self.tok.get_vocab_size()
        config = (Path(tokenizer_dir) / "tokenizer_config.json").read_text(encoding="utf-8")
        self.template = json.loads(config)["chat_template"]
        self.start = {k: v.detach().clone() for k, v in loaded.model.state_dict().items()}
        self.adapters: dict[str, str] = {}
        self.current: str | None = name
        self.lock = threading.Lock()
        self.requests: list[dict] = []
        self.resets = 0
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, payload):
                body = json.dumps(payload).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path == "/v1/models":
                    return self._send(200, {"data": [{"id": n} for n in server.models()]})
                self._send(404, {"error": "no such path"})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                try:
                    if self.path == "/v1/chat/completions":
                        return self._send(200, server.complete(body))
                    if self.path == "/v1/load_lora_adapter":
                        server.adapters[body["lora_name"]] = body["lora_path"]
                        return self._send(200, {"ok": True})
                    if self.path == "/v1/unload_lora_adapter":
                        if server.adapters.pop(body["lora_name"], None) is None and body["lora_name"] != server.name:
                            return self._send(404, {"error": "not loaded"})
                        return self._send(200, {"ok": True})
                    if self.path == "/reset_prefix_cache":
                        server.resets += 1
                        return self._send(200, {"success": True})
                except KeyError as exc:
                    return self._send(404, {"error": f"unknown {exc}"})
                self._send(404, {"error": "no such path"})

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.http.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        self.thread.start()

    @property
    def device(self) -> torch.device:
        """Where the served model is, and so where it samples."""
        return next(self.loaded.model.parameters()).device

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.http.server_address[1]}/v1"

    def models(self) -> list[str]:
        return [self.name, *self.adapters]

    def close(self) -> None:
        self.http.shutdown()
        self.http.server_close()

    def _use(self, name: str) -> None:
        if name == self.current:
            return
        model = self.loaded.model
        if name == self.name:
            model.load_state_dict(self.start)
        elif name in self.adapters and (Path(self.adapters[name]) / "manifest.json").exists():
            load_init_adapter(model, self.adapters[name], self.loaded.manifest, self.params)
        elif name in self.adapters:  # a plain PEFT folder, as a server loads one
            from kilearn import peft

            peft.load(model, self.adapters[name])
        else:
            raise KeyError(name)
        self.current = name

    def last_logits(self, ids: list[int]) -> torch.Tensor:
        """The served model's logits at the last position of `ids`, in fp32 on the CPU, under its precision."""
        from kilearn import model as km
        from kilearn import onboard
        from kilearn import params as kp

        model = self.loaded.model
        with torch.no_grad(), km.in_mode(model, training=False), kp.compute(
                self.precision, model, onboard.fp32_modules(model, self.precision),
                onboard.lowered(model, self.precision)):
            return model(input_ids=torch.tensor([ids], device=self.device)).logits[0, -1].float().cpu()

    def render(self, messages) -> list[int]:
        import jinja2

        text = jinja2.Template(self.template).render(messages=messages, add_generation_prompt=True)
        return self.tok.encode(text).ids

    def complete(self, body: dict) -> dict:
        with self.lock:
            self.requests.append({k: body.get(k) for k in ("model", "seed", "temperature", "max_tokens")})
            self._use(body["model"])
            prompt = self.render(body["messages"])
            n = int(body.get("max_tokens") or 4)
            batch = kr.sample(self.loaded.model, torch.tensor([prompt], device=self.device), n,
                              seed=int(body.get("seed") or 0), temperature=float(body.get("temperature", 1.0)),
                              precision=self.precision)
        seq = batch.input_ids[0].tolist() + [int(batch.labels[0, -1])]
        completion = seq[len(prompt):]
        lps = batch.fields["sampler_logprobs"][0, len(prompt) - 1:].tolist()
        words = [self.tok.id_to_token(i) if i < self.vocab else "[UNK]" for i in completion]
        return {"id": "local", "model": body["model"], "prompt_token_ids": prompt,
                "choices": [{"index": 0, "finish_reason": "length", "token_ids": completion,
                             "message": {"role": "assistant", "content": " ".join(w or "[UNK]" for w in words)},
                             "logprobs": {"content": [{"token": f"token_id:{i}", "logprob": lp}
                                                      for i, lp in zip(completion, lps)]}}],
                "usage": {"prompt_tokens": len(prompt), "completion_tokens": len(completion),
                          "total_tokens": len(prompt) + len(completion)}}


# ------------------------------------------------------------------------------------------------ the words environment

PROMPTS = ("how are you", "what is known", "hello there", "are you fine", "how is today", "you are known",
           "thanks friend", "what are you")


@dataclass(frozen=True)
class WordTask:
    id: str
    prompt: str
    family: str
    behavior: str = "first-word"
    difficulty: str = "easy"


def words_env(max_tokens: int = 1, passing=range(20)) -> types.ModuleType:
    env = types.ModuleType("words")
    env.NAME = "words"
    all_tasks = [WordTask(f"w{i}", p, "ab"[i % 2]) for i, p in enumerate(PROMPTS)]
    env.tasks = lambda split="train": list(all_tasks)
    env.task_key = lambda t: t.id
    env.task_family = lambda t: t.family

    def run(task, policy, *, attempt, seed, work_dir):
        _, call = chat(policy, [{"role": "user", "content": task.prompt}],
                       extra={"seed": seed * 31 + attempt, "max_tokens": max_tokens})
        return Episode(task=task.id, attempt=attempt, seed=seed, calls=[call],
                       record={"first": call.completion_ids[0]})

    def grade(task, episode):
        passed = episode.record["first"] in passing
        return Grade(passed=passed, reward=1.0 if passed else 0.0, failures=[] if passed else ["another word"])

    env.run, env.grade = run, grade
    return env


# ------------------------------------------------------------------------------------------------ a whole run

def words_recipe(root, word_tokenizer, *, base=None, replicas: int = 1, precision: str = "fp32"):
    """The recipe a `WordsRun` trains: `adapter_recipe`'s under `root`, with the `pg` signal (a kind the caller has
    registered: `recipe.register_signal_kind`), a LoRA of rank 8 on every projection, and no activation checkpointing.
    A batch of 8 rows: on one device each pass holds a whole part (64 positions a row, 512 a pass); on `replicas` > 1,
    two of a group's six rows a pass (16 and 18), so a part's three passes are shared out among the replicas. With
    `base` (an fp32 artifact, such as the tests' `tiny_base`), in fp32 on it, or in `precision` "bf16" on a bf16
    artifact; without, on `bf16_base`'s. On a bf16 base A and B train as fp32 masters and are written in bf16."""
    from kilearn_run.testing import adapter_recipe

    lora = {"kind": "lora", "targets": ["q_proj", "v_proj", "in_proj_qkv", "o_proj", "out_proj", "gate_proj",
                                        "up_proj", "down_proj"], "rank": 8, "alpha": 16.0}
    batch = ({"rows": 8, "micro_batches": 1, "seq_len": 16, "positions": 18} if replicas > 1
             else {"rows": 8, "micro_batches": 1, "seq_len": 64, "positions": 512})
    dtype = {} if base is None else {"base": str(base), "precision": precision, "base_dtype": precision}
    return adapter_recipe(root, word_tokenizer, signals=[{"kind": "pg"}], activation_checkpointing=False, params=lora,
                          batch=batch, **dtype)


def reachable_words(model) -> list[int]:
    """The token ids a run on `model` can learn to start with, sorted: the half of the vocabulary on the positive side
    of its output matrix's main direction, which one direction of the last hidden state raises together (a random
    half, such as the even ids, no direction reaches: such a run learns too slowly to test). Read on the CPU, so the
    model on any device gives the same words."""
    w = model.get_output_embeddings().weight.detach().float().cpu()
    w = w - w.mean(0)
    side = w @ torch.linalg.svd(w, full_matrices=False).Vh[0]
    return sorted(i for i in range(w.shape[0]) if side[i] > side.median())


class WordsRun:
    """Both sides of an RL run on `words_env` in `root`/rounds, each built as a process of the run builds it:

    - the training side: kilearn's trainer (RLTrainer) on `recipe` (`words_recipe`), admitted through the support
      records in `records_dir`, with `trainer_kw`; on `devices`, one device (`cpu`, `mps`, `cuda:0`) or a replica on
      each of several (`ReplicatedBackend`: `["cpu"] * 2`, or two cards);
    - the sampling side: `Rollouts` through the real client (`serve.vllm.Server`) to a `LocalServer` on a copy of the
      model of its own, on `server_device` (the CPU by default), under the name "pol", at temperature 1, its prefix
      cache reset at each swap, each served copy made by `publish` (Rollouts' own by default) under `root`/served; its
      `GroupSampler` (6 tries a group, 4 groups, at most 8 drawn, 4 workers, seed 3; `sampler_kw` changes these) over a
      `Curriculum` of the environment's tasks (`curriculum_kw`);
    - the environment: `words_env`, one token a try, passing on `reachable_words` of the trainer's model (`passing`);
      with `slow`, each try first waits a random time of up to that many seconds (its timing only, not what it
      samples);
    - `dies`, "training" or "sampling": round `at` dies, the trainer at its update once the round is rolled, or the
      sampler drawing it.

    `train` runs both sides; `p_pass` says what a served policy passes; `close` (or the end of a `with` block) stops
    the server and the replicas. The parts are attributes (`trainer`, `server`, `folder`, `rollouts`, ...), for a test
    to look into or wrap before `train`."""

    def __init__(self, root, recipe, tokenizer_dir, records_dir, *, devices=("cpu",), trainer_kw=None,
                 curriculum_kw=None, sampler_kw=None, slow: float = 0.0, publish=None, dies: str | None = None,
                 at: int = 2, server_device: str = "cpu"):
        from kilearn_run.device import backend_for

        self.root, self.recipe, self.devices = Path(root), recipe, tuple(devices)
        if len(self.devices) > 1:
            from kilearn_run.device.replicated import ReplicatedBackend

            self.backend = ReplicatedBackend(list(self.devices))
        else:
            self.backend = backend_for(f"torch:{self.devices[0]}")
        self.trainer = RLTrainer(recipe, self.backend, records_dir=records_dir, **(trainer_kw or {}))
        serving = RLTrainer(recipe, backend_for(f"torch:{server_device}"), records_dir=records_dir)  # its own copy
        self.passing = reachable_words(self.trainer.loaded.model)
        self.env = words_env(max_tokens=1, passing=set(self.passing))
        if slow:
            run, timing = self.env.run, random.Random()

            def slowed(*a, **kw):
                time.sleep(timing.uniform(0.0, slow))
                return run(*a, **kw)

            self.env.run = slowed
        self.curriculum = Curriculum(self.env.tasks(), **(curriculum_kw or {}))
        if dies == "sampling":
            draw = self.curriculum.draw

            def drawing(n, *, exclude=frozenset(), step=None):
                if step == at + 1:
                    raise KeyError("the task store went away")
                return draw(n, exclude=exclude, step=step)

            self.curriculum.draw = drawing
        if dies == "training":
            begin, begun = self.trainer.begin, []

            def dying(**kw):
                update = begin(**kw)
                begun.append(kw)
                if len(begun) == at + 1:
                    def finish(**k):
                        raise RuntimeError("the trainer's device went away")

                    update.finish = finish
                return update

            self.trainer.begin = dying
        self.server = LocalServer(serving.loaded, recipe.params, tokenizer_dir, name="pol", precision=recipe.precision)
        try:
            self.folder = rd.Folder(self.root / "rounds", poll=0.02, timeout=120)
            sampler = {"group_size": 6, "groups": 4, "max_draws": 8, "workers": 4, "seed": 3, **(sampler_kw or {})}
            self.sampler = GroupSampler(self.env, self.curriculum, work_dir=self.root, **sampler)
            self.rollouts = rd.Rollouts(self.folder, self.sampler, Server(self.server.base_url), name="pol",
                                        served_dir=self.root / "served", sampling={"temperature": 1.0},
                                        reset_cache=True, publish=publish, log=lambda _: None)
        except BaseException:
            self.close()
            raise
        self.sampling: threading.Thread | None = None

    def train(self, rounds: int, *, lr: float, resume: bool = False, **train) -> list[dict]:
        """Both sides for `rounds` rounds, `resume` each, as two processes run them: the sampling side
        (`Rollouts.run`) on a thread, `sampling`, and the training side (`train_rounds`, which marks the trainer's
        MismatchRefused refused) here; `train` goes to train_rounds. Returns what the training side returned, or
        raises what it raised, once the sampling side has ended or a minute has passed (`sampling.is_alive()` then
        says which)."""
        self.sampling = threading.Thread(target=lambda: self.rollouts.run(rounds, resume=resume), daemon=True)
        self.sampling.start()
        kw = {"refused": (loop.MismatchRefused,), "log": lambda _: None, **train}
        try:
            return rd.train_rounds(self.folder, self.trainer, rounds=rounds, lr=lr, resume=resume, **kw)
        finally:
            self.sampling.join(timeout=60)

    def p_pass(self, name: str) -> float:
        """The probability that the policy served as `name` starts its reply with a passing word, averaged over the
        environment's tasks: what the run is to raise."""
        server = self.server
        with server.lock:
            server._use(name)
            total = 0.0
            for t in self.env.tasks():
                logits = server.last_logits(server.render([{"role": "user", "content": t.prompt}]))
                total += float(torch.softmax(logits, -1)[self.passing].sum())
            return total / len(self.env.tasks())

    def close(self) -> None:
        self.server.close()
        if len(self.devices) > 1:
            self.backend.close()

    def __enter__(self) -> WordsRun:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# ------------------------------------------------------------------------------------------------ the parts, faked

class FakeServer:
    """A server for `Rollouts` (`serve.vllm.Server`'s `swap` and `base_url`): it records each swap, (name, the name
    it replaces, reset_cache), in `swaps`. It has no `unload`, so a resumed sampling side unloads nothing on it."""

    base_url = "http://unused/v1"

    def __init__(self):
        self.swaps = []

    def swap(self, name, path, *, previous=None, reset_cache=True):
        self.swaps.append((name, previous, reset_cache))
        return [name]


def fake_adapter(d: Path, content: bytes, step: int = 0) -> Path:
    """An adapter folder `d` whose adapter.safetensors holds one tensor, `content`'s bytes, and the note `step` in its
    header: what a run serves and hashes (`rounds.tensor_digest` reads the tensors only), with no model."""
    import numpy as np
    from safetensors.numpy import save_file

    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    save_file({"w": np.frombuffer(content, dtype=np.uint8).copy()}, str(d / "adapter.safetensors"),
              metadata={"step": str(step)})
    return d


class Refused(RuntimeError):
    """What `FakeTrainer(refuse_at=)` raises: a refusal of the round, with its failures, as a gate's has. A side that
    fails records the class's name (FAILED: "training: Refused: too far")."""

    failures = ["too far"]


class FakeTrainer:
    """A trainer for `train_rounds` with no model: RLTrainer's `begin`, `step`, `gap`, `save` and `soup`.

    It records each step in `steps` (its rows, its rate to 6 places, its rows' advantages, drop_zero), each round's
    parts as its update got them in `parts`, what train_rounds passed `begin` beyond drop_zero in `begun`, and each
    update discarded in `discarded`. `save` writes a `fake_adapter` of the number of steps made, `soup` one of "soup".
    With `refuse_at`, the step made after that many raises `Refused`."""

    def __init__(self, refuse_at=None):
        self.steps, self.saved, self.souped, self.refuse_at = [], [], None, refuse_at
        self.parts, self.discarded, self.begun = [], 0, []

    def begin(self, *, drop_zero=True, **given):
        self.begun.append(given)  # what train_rounds passed beyond drop_zero
        return FakeUpdate(self, drop_zero)

    def save(self, d):
        fake_adapter(Path(d), f"w{len(self.steps)}".encode())

    def gap(self, rr):
        return {"rows": len(rr.rows)}

    def step(self, rr, *, lr, drop_zero=True):
        if self.refuse_at == len(self.steps):
            raise Refused("too far")
        self.steps.append((len(rr.rows), round(lr, 6), [r.advantage for r in rr.rows], drop_zero))
        return {"loss": 0.1} if rr.rows else {"skipped": "no row with signal"}

    def soup(self, sources, weights, out, *, form="exact"):
        self.souped = ([Path(s).parent.name for s in sources], list(weights), form)
        fake_adapter(Path(out), b"soup")
        return {"digest": "d", "adapter": {"rank": 12}}


class FakeUpdate:
    """RoundUpdate's protocol over FakeTrainer.step: the parts in order, stepped on together at finish."""

    def __init__(self, trainer, drop_zero):
        self.trainer, self.drop_zero, self.got, self.held, self.rows = trainer, drop_zero, [], [], 0

    def add(self, rows):
        self.got.append([r.group for r in rows])
        self.held.extend(rows)
        self.rows += len(rows)

    def finish(self, *, lr, counts=None):
        self.trainer.parts.append(self.got)
        return self.trainer.step(RoundRows(rows=self.held, counts=dict(counts or {})), lr=lr, drop_zero=self.drop_zero)

    def discard(self):
        self.trainer.discarded += 1


class ScriptedTask:
    """Task `i` of a scripted environment: id t<i>, family "f", behavior "b", easy."""

    def __init__(self, i):
        self.id, self.family, self.behavior, self.difficulty = f"t{i}", "f", "b", "easy"


def scripted_env(calls_for) -> types.ModuleType:
    """An environment named "scripted" whose tries are scripted: a try's calls are `calls_for(policy, attempt)`, and
    it passes on an even attempt (so every group is mixed). It lists no tasks: a Curriculum of tasks gives them."""
    env = types.ModuleType("scripted")
    env.NAME, env.tasks, env.task_key, env.task_family = "scripted", (lambda s: []), (lambda t: t.id), (lambda t: "f")
    env.run = lambda task, policy, *, attempt, seed, work_dir: Episode(
        task=task.id, attempt=attempt, seed=seed, calls=calls_for(policy, attempt), record={"p": attempt % 2 == 0})
    env.grade = lambda task, ep: Grade(passed=ep.record["p"], reward=float(ep.record["p"]))
    return env


def scripted_rollouts(root, folder, curriculum=None, *, sampler_kw=None, rollouts_kw=None):
    """both_sides' sampling side: Rollouts in `folder` on the scripted environment (each try one call of one token,
    each group of two mixed, two groups a round, seed 4; `sampler_kw` adds to or changes the GroupSampler's), over
    `curriculum` (by default an adaptive one of five ScriptedTasks, seed 7), serving on a FakeServer from `root`/s,
    with `rollouts_kw` (a publish, a probe) beside."""
    def calls(policy, attempt):
        return [Call(prompt_ids=[1], completion_ids=[2], logprobs=[-0.1], model=policy.model, version=policy.version)]

    curriculum = curriculum or Curriculum([ScriptedTask(i) for i in range(5)], adaptive=True, seed=7)
    sampler = GroupSampler(scripted_env(calls), curriculum, **{"group_size": 2, "groups": 2, "seed": 4,
                                                               **(sampler_kw or {})})
    return rd.Rollouts(folder, sampler, FakeServer(), name="pol", served_dir=root / "s", log=lambda _: None,
                       **(rollouts_kw or {}))


def both_sides(root, trainer, *, rounds, resume=False, die_drawing=None, timeout=20, stale=None, sampler_kw=None,
               rollouts_kw=None, train_kw=None):
    """One run in root/r on the scripted environment (every group mixed) with an adaptive curriculum, so each step's
    draws depend on everything before it: the sampling side on a thread, the training side here, as two processes
    run them. `die_drawing`: the curriculum's draw raises at that step; `stale`: the folder's; `sampler_kw` and
    `rollouts_kw`: the sampling side's (`scripted_rollouts`); `train_kw`: what `train_rounds` is given beside (a
    publish, refusals). Returns the folder, what the training side returned or raised, and what the sampling side
    raised."""
    curriculum = Curriculum([ScriptedTask(i) for i in range(5)], adaptive=True, seed=7)
    if die_drawing is not None:
        real = curriculum.draw

        def draw(n, *, exclude=frozenset(), step=None):
            if step == die_drawing:
                raise KeyError("the task store went away")
            return real(n, exclude=exclude, step=step)

        curriculum.draw = draw
    folder = rd.Folder(root / "r", poll=0.01, timeout=timeout, stale=stale)
    ro = scripted_rollouts(root, folder, curriculum, sampler_kw=sampler_kw, rollouts_kw=rollouts_kw)
    errors = []

    def run():
        try:
            ro.run(rounds, resume=resume)
        except Exception as exc:  # noqa: BLE001 - the caller reads it
            errors.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    try:
        trained = rd.train_rounds(folder, trainer, rounds=rounds, lr=0.1, schedule={"warmup": 1}, resume=resume,
                                  keep_train_states=True, log=lambda _: None, **(train_kw or {}))
    except RuntimeError as exc:
        trained = exc
    thread.join(timeout=timeout)
    if thread.is_alive():
        raise AssertionError(f"the sampling side of {folder.root} did not end within {timeout} s")
    return folder, trained, errors
