"""Test helpers for RL runs on CPU: a vLLM stand-in on kilearn's tiny model, and an environment it can learn.

`LocalServer` answers the OpenAI-compatible endpoints a run uses (/v1/models, /v1/chat/completions with token ids and
log-probabilities, /v1/load_lora_adapter, /v1/unload_lora_adapter, /reset_prefix_cache). It renders a chat with the
word tokenizer's template, samples with kilearn.rollout.sample (whose log-probabilities come from the trainer's own
forward pass, so the trainer's ratio is exactly 1 at temperature 1), and serves each loaded adapter by loading its
weights into its own copy of the model before sampling.

`words_env` is an environment: each task's prompt is a few words; a try passes when the first token the policy samples
is one of `passing` (by default the word tokenizer's own words, ids below 20 of the tiny model's 256). The random tiny
model passes a few of its tries, so some of its groups are mixed, and an adapter can learn to pass more.
"""

from __future__ import annotations

import json
import threading
import types
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch

from kilearn import rollout as kr
from kilearn_run.envs import Episode, Grade
from kilearn_run.serve import chat
from kilearn_run.stages.rollout import load_init_adapter

__all__ = ["LocalServer", "WordTask", "words_env"]


class LocalServer:
    """A vLLM stand-in (module docstring) for `model` (a module with its adapter's parameters in place) on
    `tokenizer_dir`.
    It serves the model as it is under `name`, and each loaded adapter under its own name."""

    def __init__(self, loaded, params, tokenizer_dir: Path, *, name: str):
        from tokenizers import Tokenizer

        self.loaded, self.params, self.name = loaded, params, name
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
            batch = kr.sample(self.loaded.model, torch.tensor([prompt]), n, seed=int(body.get("seed") or 0),
                              temperature=float(body.get("temperature", 1.0)))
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
