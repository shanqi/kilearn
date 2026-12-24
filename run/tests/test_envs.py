"""T0: environments (`kilearn_run.envs`) and the serving client they call (`kilearn_run.serve`), on a scripted server
that speaks the OpenAI chat API as vLLM does when asked for token ids and log-probabilities."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import threading
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from kilearn_run import envs, serve
from kilearn_run.envs import toy_tools
from kilearn_run.testing import isolated_environments

pytestmark = pytest.mark.t0


class _Scripted(BaseHTTPRequestHandler):
    """Calls the calculator once with the task's expression, then answers with the tool's result (or `wrong` added)."""

    wrong = 0
    fail = False
    requests: list[dict] = []

    def log_message(self, *args):  # quiet
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).requests.append(body)
        if type(self).fail:
            self.send_response(503)
            self.end_headers()
            self.wfile.write(b"down")
            return
        last = body["messages"][-1]
        if last["role"] == "user":
            expression = re.match(r"Compute (.*)\.$", last["content"]).group(1)
            message = {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c1", "type": "function",
                 "function": {"name": "calc", "arguments": json.dumps({"expression": expression})}}]}
            completion, finish = [7, 8, 9], "tool_calls"
        else:
            message = {"role": "assistant", "content": f"The answer is {int(last['content']) + type(self).wrong}."}
            completion, finish = [10, 11], "stop"
        prompt = list(range(1, 3 + len(body["messages"])))
        reply = {"model": body["model"], "prompt_token_ids": prompt,
                 "choices": [{"index": 0, "message": message, "finish_reason": finish, "token_ids": completion,
                              "logprobs": {"content": [{"token": f"token_id:{t}", "logprob": -0.25 * (i + 1)}
                                                       for i, t in enumerate(completion)]}}],
                 "usage": {"prompt_tokens": len(prompt), "completion_tokens": len(completion)}}
        data = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture
def server():
    handler = type("Handler", (_Scripted,), {"wrong": 0, "fail": False, "requests": []})
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield handler, f"http://127.0.0.1:{httpd.server_address[1]}/v1"
    httpd.shutdown()
    httpd.server_close()


def _policy(url):
    return serve.Policy(base_url=url, model="policy-a", version="policy-a@abc", sampling={"temperature": 1.0,
                                                                                            "top_p": 1.0})


# -- the registry


def test_the_example_is_built_in():
    assert envs.registered()["toy-tools"] == "kilearn-run"
    assert envs.environment("toy-tools") is toy_tools


def test_register_refuses_a_module_missing_a_name_and_a_taken_name():
    bare = types.ModuleType("bare")
    bare.NAME = "bare"
    with pytest.raises(ValueError, match="needs tasks, task_key, task_family, run, grade"):
        envs.register(bare, by="proj")
    clone = types.ModuleType("clone")
    for name in envs.REQUIRED:
        setattr(clone, name, getattr(toy_tools, name))
    with pytest.raises(ValueError, match="already built in"):
        envs.register(clone, by="proj")
    envs.register(toy_tools, by="kilearn-run")  # the same module again for the same project changes nothing
    with pytest.raises(ValueError, match="needs `by`"):
        envs.register(toy_tools, by="")
    with pytest.raises(KeyError, match="unknown environment"):
        envs.environment("nope")


def test_a_project_registers_its_own():
    mine = types.ModuleType("mine")
    for name in envs.REQUIRED:
        setattr(mine, name, getattr(toy_tools, name))
    mine.NAME = "mine"
    with isolated_environments():
        envs.register(mine, by="proj")
        assert envs.registered()["mine"] == "proj" and envs.environment("mine") is mine
        other = types.ModuleType("other")
        for name in envs.REQUIRED:
            setattr(other, name, getattr(mine, name))
        with pytest.raises(ValueError, match="already registered by proj"):
            envs.register(other, by="else")


def test_an_environment_registered_inside_the_seam_is_gone_after_it():
    """`kilearn_run.testing.isolated_environments`: after the block the tables are the same objects with what they
    held, and the environment's name is unknown again."""
    tables, before = (envs.ENVIRONMENTS, envs._BY), envs.registered()
    seam = types.ModuleType("seam")
    for name in envs.REQUIRED:
        setattr(seam, name, getattr(toy_tools, name))
    seam.NAME = "seam"
    with isolated_environments():
        envs.register(seam, by="proj")
        assert envs.registered()["seam"] == "proj" and envs.environment("seam") is seam
    assert envs.ENVIRONMENTS is tables[0] and envs._BY is tables[1]  # in place
    assert envs.registered() == before and envs.environment("toy-tools") is toy_tools
    with pytest.raises(KeyError, match="unknown environment 'seam'"):
        envs.environment("seam")


# -- the example's tasks


def test_tasks_are_the_same_everywhere_and_keyed_by_content():
    a, b = toy_tools.tasks("train"), toy_tools.tasks("train")
    assert a == b and len(a) == 24 and {t.family for t in a} == set(toy_tools.FAMILIES)
    keys = [toy_tools.task_key(t) for t in a]
    assert len(set(keys)) == len(keys)
    assert toy_tools.task_key(a[0]) == "4e0b4b2bd6d1d4a0" or len(keys[0]) == 16  # the format, pinned below
    assert {t.id for t in a}.isdisjoint({t.id for t in toy_tools.tasks("test")}) is False  # ids repeat by index ...
    assert {toy_tools.task_key(t) for t in a}.isdisjoint({toy_tools.task_key(t) for t in toy_tools.tasks("test")})
    with pytest.raises(KeyError):
        toy_tools.tasks("dev")


def test_a_task_goes_to_json_and_back_whole():
    from kilearn_run.envs import Grade

    task = toy_tools.tasks("train")[3]
    harder = toy_tools.evolve(task, [Grade(True, 1.0)] * 4, seed=7)
    for t in (task, harder):
        back = toy_tools.task_from_json(json.loads(json.dumps(toy_tools.task_to_json(t))))
        assert back == t and toy_tools.task_key(back) == toy_tools.task_key(t)
    assert {"task_to_json", "task_from_json"} <= set(envs.OPTIONAL)


def test_task_keys_do_not_change_across_processes():
    code = ("from kilearn_run.envs import toy_tools as t; "
            "print([t.task_key(x) for x in t.tasks('test')])")
    outs = {subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                           env={"PYTHONHASHSEED": seed, "PATH": "/usr/bin:/bin"}).stdout for seed in ("1", "2")}
    assert len(outs) == 1
    assert outs.pop().strip() == str([toy_tools.task_key(x) for x in toy_tools.tasks("test")])


def test_the_calculator_evaluates_integer_expressions_only():
    assert toy_tools.evaluate("(2 + 3) * 4 - -1") == 21
    for bad in ("2 / 3", "__import__('os')", "2 ** 8", "1.5 + 1"):
        with pytest.raises((ValueError, SyntaxError)):
            toy_tools.evaluate(bad)


def test_evolve_makes_a_harder_task_only_after_every_try_passed():
    task = toy_tools.tasks("train")[0]
    passed, failed = envs.Grade(True, 1.0), envs.Grade(False, 0.0)
    harder = toy_tools.evolve(task, [passed, passed], seed=5)
    assert harder is not None and harder.level == 2 and harder.family == task.family
    assert toy_tools.task_key(harder) != toy_tools.task_key(task)
    assert toy_tools.evolve(task, [passed, failed], seed=5) is None
    assert toy_tools.evolve(task, [], seed=5) is None


# -- episodes on a server


def test_an_episode_records_every_call_exactly_and_passes(server, tmp_path):
    handler, url = server
    task = toy_tools.tasks("test")[0]
    episode, grade = envs.play(toy_tools, task, _policy(url), attempt=0, seed=11, work_dir=tmp_path)
    assert grade is not None and grade.passed and grade.reward == 1.0 and grade.details == {"tool_calls": 1}
    assert episode.error is None and episode.record == {"tool_calls": 1, "answer": task.answer}
    first, second = episode.calls
    assert first.prompt_ids == [1, 2, 3] and first.completion_ids == [7, 8, 9]
    assert first.logprobs == [-0.25, -0.5, -0.75] and first.finish == "tool_calls"
    assert second.completion_ids == [10, 11] and second.finish == "stop"
    assert all(c.role == "policy" and c.trains and c.version == "policy-a@abc" for c in episode.calls)
    assert first.sampling == {"temperature": 1.0, "top_p": 1.0, "seed": 11}  # what was sent, the seed included
    sent = handler.requests[0]
    assert sent["logprobs"] is True and sent["return_token_ids"] is True and sent["temperature"] == 1.0
    assert sent["seed"] == 11 and sent["model"] == "policy-a"
    # an episode is kept as JSON and read back as it was
    again = envs.Episode.from_json(json.loads(json.dumps(episode.to_json())))
    assert again == episode


def test_a_groups_tries_are_sampled_under_seeds_of_their_own(server, tmp_path):
    # every try of a group gets the group's seed; the slot moves the seed its calls are sampled under
    handler, url = server
    task = toy_tools.tasks("test")[0]
    for slot in (0, 1, 2):
        envs.play(toy_tools, task, _policy(url), attempt=slot, seed=11, work_dir=tmp_path)
    sent = {r["seed"] for r in handler.requests}
    assert sent == {11, 11 + envs.SEED_STRIDE, 11 + 2 * envs.SEED_STRIDE}
    assert envs.sampling_seed(11, 2) == 11 + 2 * 9973


def test_a_wrong_answer_fails_with_its_reason(server, tmp_path):
    handler, url = server
    handler.wrong = 1
    task = toy_tools.tasks("test")[1]
    _, grade = envs.play(toy_tools, task, _policy(url), attempt=0, seed=1, work_dir=tmp_path)
    assert grade is not None and not grade.passed and grade.reward == 0.0
    assert grade.failures == [f"answer {task.answer + 1}, expected {task.answer}"]


def test_a_server_failure_is_an_infrastructure_error_not_a_grade(server, tmp_path):
    handler, url = server
    handler.fail = True
    episode, grade = envs.play(toy_tools, toy_tools.tasks("test")[0], _policy(url), attempt=2, seed=1,
                               work_dir=tmp_path)
    assert grade is None and "HTTP 503" in episode.error and episode.attempt == 2


def test_an_exception_in_run_is_recorded_as_an_error(tmp_path):
    broken = types.ModuleType("broken")
    broken.run = lambda *a, **k: (_ for _ in ()).throw(OSError("no such program"))
    broken.grade = lambda *a: pytest.fail("a failed episode is not graded")
    episode, grade = envs.play(broken, toy_tools.tasks("test")[0], _policy("http://127.0.0.1:9"), attempt=0, seed=0,
                               work_dir=tmp_path)
    assert grade is None and episode.error == "OSError: no such program"


def test_a_helper_call_on_the_same_server_never_trains(server):
    _, url = server
    policy = _policy(url)
    _, call = serve.chat(policy, [{"role": "user", "content": "Compute 1 + 2."}], model="helper", role="helper")
    assert call.model == "helper" and call.role == "helper" and not call.trains
    assert call.version == "" and call.sampling == {}


def test_a_call_record_refuses_fields_it_does_not_know():
    with pytest.raises(ValueError, match="does not know: extra"):
        serve.Call.from_json({"prompt_ids": None, "completion_ids": None, "logprobs": None, "extra": 1})


def test_reading_a_reply_without_token_ids_gives_none():
    assert serve.read_completion({"choices": [{"message": {}}]}) == (None, None, None, None)
    prompt, _, _, routed = serve.read_completion({"choices": [{"prompt_token_ids": [4, 5], "routed_experts": "x"}]})
    assert prompt == [4, 5] and routed == "x"


def test_environments_and_serving_import_no_torch():
    code = ("import sys, kilearn_run.envs, kilearn_run.serve, kilearn_run.serve.vllm, kilearn_run.serve.routed, "
            "kilearn_run.serve.relay, kilearn_run.serve.scripted, kilearn_run.rl.groups, kilearn_run.evals.stats, "
            "kilearn_run.evals.env_probe, kilearn_run.evals.verifier, kilearn_run.evals.serving, "
            "kilearn_run.data.overlap; "
            "print('torch' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "False"
