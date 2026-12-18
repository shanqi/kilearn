"""T0: the recording relay (`kilearn_run.serve.relay`) between a program and a fake upstream server."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import kilearn_run.serve as serve
from kilearn_run.serve import Call, Policy
from kilearn_run.serve.relay import Relay, Route, sse

pytestmark = pytest.mark.t0


class _Upstream(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        st = self.server.state
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        st["got"].append((self.path, body))
        if st["fail"] > 0:
            st["fail"] -= 1
            self.send_response(503)
            self.send_header("Content-Length", "4")
            self.end_headers()
            self.wfile.write(b"busy")
            return
        if self.path != "/v1/chat/completions":
            data = b'{"tokens": [1, 2]}'
            self.send_response(201)
        else:
            tool = {"id": "t1", "type": "function", "function": {"name": "delete_all", "arguments": "{}"}}
            message = {"role": "assistant", "content": "ok", **({"tool_calls": [tool]} if st["tool"] else {})}
            data = json.dumps({"model": body["model"], "prompt_token_ids": [5, 6],
                               "choices": [{"message": message, "finish_reason": "stop", "token_ids": [7],
                                            "logprobs": {"content": [{"token": "token_id:7", "logprob": -0.1}]}}],
                               "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3,
                                         "extra": 9}}).encode()
            self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture
def upstream(monkeypatch):
    monkeypatch.setattr(serve, "_sleep", lambda s: None)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Upstream)
    httpd.state = {"got": [], "fail": 0, "tool": False}
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{httpd.server_address[1]}/v1"
    yield httpd.state, Policy(base_url=url, model="policy-s0003", version="v3",
                              sampling={"temperature": 1.0, "top_p": 1.0})
    httpd.shutdown()
    httpd.server_close()


def _post(relay, body, *, token=True, path="/v1/chat/completions"):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {relay.token}"
    req = urllib.request.Request(relay.base_url[:-3] + path, data=json.dumps(body).encode(), headers=headers,
                                 method="POST")
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, resp.headers.get("Content-Type"), resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.headers.get("Content-Type"), exc.read()


def _by_model(policy, helper):
    def route(request):
        if request.get("model") == "helper":
            return Route(role="helper", trains=False, target=helper, meta={"kind": "helper"})
        return Route(target=policy, fields={"seed": 4}, drop=("id_slot",), meta={"kind": "policy"})
    return route


def test_a_policy_call_is_captured_under_the_policys_sampling_and_answered_as_events(upstream):
    st, policy = upstream
    helper = Policy(base_url=policy.base_url, model="helper")
    with Relay(_by_model(policy, helper), models=["task"], stream_default=True) as relay:
        status, ctype, data = _post(relay, {"model": "task", "messages": [{"role": "user", "content": "hi"}],
                                            "temperature": 0.2, "id_slot": 3, "stream_options": {"x": 1}})
        assert status == 200 and ctype == "text/event-stream"
        events = [json.loads(line[6:]) for line in data.decode().split("\n\n") if line.startswith("data: {")]
        assert events[0]["choices"][0]["delta"] == {"role": "assistant", "content": "ok"}
        assert events[1]["usage"] == {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3}
        assert data.decode().endswith("data: [DONE]\n\n")
        sent = st["got"][0][1]
        assert sent["model"] == "task" and sent["temperature"] == 1.0 and sent["seed"] == 4
        assert sent["stream"] is False and "stream_options" not in sent and "id_slot" not in sent
        assert sent["logprobs"] is True and sent["return_token_ids"] is True
        (ex,) = relay.exchanges
        assert ex.call.prompt_ids == [5, 6] and ex.call.completion_ids == [7] and ex.call.logprobs == [-0.1]
        assert ex.call.trains and ex.call.version == "v3" and ex.call.sampling["temperature"] == 1.0
        assert ex.messages == [{"role": "user", "content": "hi"}] and ex.meta == {"kind": "policy"}
        assert ex.delivered is None and relay.calls() == [ex.call]
        json.dumps(ex.to_json())  # an exchange is kept as JSON


def test_a_helper_call_keeps_its_own_sampling_and_never_trains(upstream):
    st, policy = upstream
    helper = Policy(base_url=policy.base_url, model="helper-model")
    with Relay(_by_model(policy, helper)) as relay:
        status, ctype, data = _post(relay, {"model": "helper", "messages": [], "temperature": 0.3})
        assert status == 200 and ctype == "application/json"
        assert json.loads(data)["choices"][0]["message"]["content"] == "ok"
        assert st["got"][0][1]["temperature"] == 0.3
        (ex,) = relay.exchanges
        assert ex.call.role == "helper" and not ex.call.trains and ex.call.version == ""


def test_a_scripted_reply_needs_no_server_and_a_refusal_sends_nothing(upstream):
    st, _ = upstream
    call = Call(prompt_ids=[1], completion_ids=[2], logprobs=[-1.0])
    scripted = {"choices": [{"message": {"role": "assistant", "content": "scripted"}}]}

    def route(request):
        if request.get("background"):
            return Route(refuse="background excluded")
        return Route(reply=lambda body: (scripted, call))

    with Relay(route) as relay:
        assert json.loads(_post(relay, {"messages": []})[2])["choices"][0]["message"]["content"] == "scripted"
        status, _, data = _post(relay, {"messages": [], "background": True})
        assert status == 400 and json.loads(data)["error"]["message"] == "background excluded"
        assert relay.refused == 1 and len(relay.exchanges) == 1 and relay.exchanges[0].call is call
    assert st["got"] == []


def test_deliver_changes_what_the_program_receives_and_both_are_recorded(upstream):
    st, policy = upstream
    st["tool"] = True

    def deliver(message, route):
        if any(tc["function"]["name"] == "delete_all" for tc in message.get("tool_calls") or []):
            return {"role": "assistant", "content": "Refused unsafe tool call."}, "delete_all is not allowed"
        return message, None

    with Relay(lambda r: Route(target=policy), deliver=deliver) as relay:
        body = json.loads(_post(relay, {"messages": [], "stream": False})[2])
        assert body["choices"][0] == {"index": 0, "finish_reason": "stop",
                                      "message": {"role": "assistant", "content": "Refused unsafe tool call."}}
        (ex,) = relay.exchanges
        assert ex.message["tool_calls"][0]["function"]["name"] == "delete_all"
        assert ex.delivered["content"] == "Refused unsafe tool call." and ex.blocked == "delete_all is not allowed"


def test_a_raw_route_passes_the_servers_answer_through_unrecorded(upstream):
    st, policy = upstream
    seen = []
    route = Route(raw=True, target=policy, fields={"model": "scorer"}, after=lambda req, reply: seen.append(reply))
    with Relay(lambda r: route) as relay:
        status, _, data = _post(relay, {"messages": [], "score": {"options": ["a", "b"]}})
        assert status == 200 and json.loads(data)["model"] == "scorer"
        assert relay.exchanges == [] and seen[0]["model"] == "scorer"
        sent = st["got"][0][1]
        assert "logprobs" not in sent and sent["score"] == {"options": ["a", "b"]}


def test_other_paths_go_to_the_upstream_as_they_are(upstream):
    st, policy = upstream
    with Relay(lambda r: Route(target=policy), raw_paths=("/completion",), upstream=policy) as relay:
        status, _, data = _post(relay, {"prompt": "x"}, path="/completion")
        assert status == 201 and json.loads(data) == {"tokens": [1, 2]}
        assert st["got"][0] == ("/completion", {"prompt": "x"})
        assert _post(relay, {}, path="/other")[0] == 404


def test_a_failing_server_is_tried_again_then_answered_502_and_kept(upstream):
    st, policy = upstream
    st["fail"] = 2
    with Relay(lambda r: Route(target=policy), retries=2) as relay:
        assert _post(relay, {"messages": []})[0] == 200 and len(st["got"]) == 3
        st["fail"] = 5
        assert _post(relay, {"messages": []})[0] == 502
        assert len(relay.errors) == 1 and "HTTP 503" in relay.errors[0] and len(relay.exchanges) == 1


def test_the_program_needs_the_token_and_the_relay_lists_its_models(upstream):
    _, policy = upstream
    with Relay(lambda r: Route(target=policy), models=["a", "b"]) as relay:
        assert _post(relay, {"messages": []}, token=False)[0] == 401
        assert not relay.probed.is_set()
        req = urllib.request.Request(relay.base_url + "/models", headers={"Authorization": f"Bearer {relay.token}"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            assert [m["id"] for m in json.loads(resp.read())["data"]] == ["a", "b"]
        assert relay.probed.is_set() and relay.quiet_for() >= 0.0
        assert _post(relay, "not an object")[0] == 400


def test_events_carry_tool_calls_and_reasoning():
    tool = {"id": "c", "type": "function", "function": {"name": "f", "arguments": "{}"}}
    text = sse("m", {"content": None, "reasoning_content": "think", "tool_calls": [tool]}, {}).decode()
    first, second = (json.loads(line[6:]) for line in text.split("\n\n")[:2])
    assert first["choices"][0]["delta"] == {"role": "assistant", "reasoning_content": "think",
                                            "tool_calls": [{"index": 0, **tool}]}
    assert second["choices"][0]["finish_reason"] == "tool_calls"
