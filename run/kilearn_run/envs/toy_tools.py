"""A small built-in environment: arithmetic with a calculator tool.

Each task asks for the value of an integer expression. The policy may call the tool `calc` with an expression; the
episode ends at a reply without a tool call, whose last integer is the answer. It passes when that is the value. It
exists to test environments, their runners and the RL loop on any server that speaks the OpenAI chat API (a tiny model,
or a scripted fake), not to teach anything.
"""

from __future__ import annotations

import ast
import dataclasses
import hashlib
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from kilearn_run.envs import Episode, Grade, sampling_seed
from kilearn_run.serve import Policy, ServeError, chat

__all__ = ["FAMILIES", "MAX_TURNS", "NAME", "SPLITS", "TOOLS", "Task", "cluster", "controls", "evaluate", "evolve", "grade",
           "make", "mutations", "run", "task_family", "task_from_json", "task_key", "task_to_json", "tasks"]

NAME = "toy-tools"
FAMILIES = ("add", "mul", "nested")
SPLITS = {"train": (20260101, 24), "test": (20260102, 12)}
MAX_TURNS = 4
TOOLS = [{"type": "function", "function": {
    "name": "calc", "description": "Evaluate an integer expression with + - * and parentheses.",
    "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}}}]


@dataclass(frozen=True)
class Task:
    id: str
    family: str
    expression: str
    answer: int
    level: int = 1

    @property
    def question(self) -> str:
        return f"Compute {self.expression}."


def _expression(rng: random.Random, family: str, level: int) -> str:
    top = 10 ** (level + 1)
    a, b, c = (rng.randrange(2, top) for _ in range(3))
    return {"add": f"{a} + {b} - {c}", "mul": f"{a} * {b}", "nested": f"({a} + {b}) * {c}"}[family]


def evaluate(expression: str) -> int:
    """The value of an expression of integers, + - * and parentheses; anything else is refused."""
    def value(node: ast.AST) -> int:
        if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)):
            left, right = value(node.left), value(node.right)
            return left + right if isinstance(node.op, ast.Add) else left - right if isinstance(node.op, ast.Sub) \
                else left * right
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -value(node.operand)
        raise ValueError(f"not an integer expression: {expression!r}")
    return value(ast.parse(expression, mode="eval").body)


def make(family: str, index: int, *, seed: int, level: int = 1) -> Task:
    rng = random.Random(f"{seed}:{family}:{index}:{level}")
    expression = _expression(rng, family, level)
    return Task(id=f"{family}-{level}-{index:03d}", family=family, expression=expression,
                answer=evaluate(expression), level=level)


def tasks(split: str) -> list[Task]:
    if split not in SPLITS:
        raise KeyError(f"{NAME} has splits {', '.join(SPLITS)}, not {split!r}")
    seed, count = SPLITS[split]
    return [make(FAMILIES[i % len(FAMILIES)], i, seed=seed) for i in range(count)]


def task_key(task: Task) -> str:
    body = json.dumps({"family": task.family, "expression": task.expression, "level": task.level}, sort_keys=True)
    return hashlib.sha256(body.encode()).hexdigest()[:16]


def task_family(task: Task) -> str:
    return task.family


def cluster(task: Task) -> str:
    return task.family


def task_to_json(task: Task) -> dict[str, Any]:
    """A task as JSON (the environment protocol's optional pair, with task_from_json)."""
    return dataclasses.asdict(task)


def task_from_json(data: dict[str, Any]) -> Task:
    return Task(**data)


def evolve(task: Task, grades: Sequence[Grade], *, seed: int) -> Task | None:
    """One level harder (bigger numbers) once every try passed; None otherwise or past level 3."""
    if not grades or not all(g.passed for g in grades) or task.level >= 3:
        return None
    index = int(task.id.rsplit("-", 1)[1])
    return make(task.family, index, seed=seed, level=task.level + 1)


def _last_int(text: str) -> int | None:
    found = re.findall(r"-?\d+", text or "")
    return int(found[-1]) if found else None


def run(task: Task, policy: Policy, *, attempt: int, seed: int, work_dir: Path) -> Episode:
    messages: list[dict[str, Any]] = [{"role": "user", "content": task.question}]
    episode = Episode(task=task.id, attempt=attempt, seed=seed, record={"tool_calls": 0, "answer": None})
    try:
        for _ in range(MAX_TURNS):
            reply, call = chat(policy, messages, tools=TOOLS, extra={"seed": sampling_seed(seed, attempt)})
            episode.calls.append(call)
            messages.append({k: v for k, v in reply.items() if k in ("role", "content", "tool_calls")})
            tool_calls = reply.get("tool_calls") or []
            if not tool_calls:
                episode.record["answer"] = _last_int(reply.get("content") or "")
                return episode
            for tc in tool_calls:
                episode.record["tool_calls"] += 1
                try:
                    args = json.loads(tc["function"]["arguments"])
                    result = str(evaluate(str(args["expression"])))
                except (ValueError, KeyError, TypeError, SyntaxError) as exc:
                    result = f"error: {exc}"
                messages.append({"role": "tool", "tool_call_id": tc.get("id", ""), "content": result})
    except ServeError as exc:
        episode.error = str(exc)
    return episode


def grade(task: Task, episode: Episode) -> Grade:
    answer = (episode.record or {}).get("answer")
    passed = answer == task.answer
    return Grade(passed=passed, reward=1.0 if passed else 0.0,
                 failures=[] if passed else [f"answer {answer!r}, expected {task.answer}"],
                 details={"tool_calls": (episode.record or {}).get("tool_calls", 0)})


def controls(task: Task) -> dict[str, list[dict[str, Any]]]:
    """Scripts for `kilearn_run.evals.verifier`: the oracle calls the tool and answers with the value; the canary
    answers one off without the tool."""
    return {"oracle": [{"tool_calls": [{"name": "calc", "arguments": {"expression": task.expression}}]},
                       {"content": f"The answer is {task.answer}."}],
            "canary": [{"content": f"The answer is {task.answer + 1}."}]}


def mutations(task: Task, episode: Episode, grade: Grade) -> list[tuple[str, Episode]]:
    """The oracle's episode with the answer changed, or missing: the grader must fail both."""
    out = []
    for name, answer in (("answer off by one", task.answer + 1), ("no answer", None)):
        record = {**(episode.record or {}), "answer": answer}
        out.append((name, Episode(task=episode.task, attempt=episode.attempt, seed=episode.seed,
                                  calls=list(episode.calls), record=record)))
    return out
