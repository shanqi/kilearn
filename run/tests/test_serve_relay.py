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
from kilearn_run.serve.relay import Failure, Relay, Route, sse
from kilearn_run.serve.scripted import Script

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
            self.send_response(st["status"])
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
    httpd.state = {"got": [], "fail": 0, "tool": False, "status": 503}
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
    with Relay(lambda r: Route(target=policy, failure="no model"), retries=2) as relay:
        assert _post(relay, {"messages": []})[0] == 200 and len(st["got"]) == 3
        st["fail"] = 5
        status, _, data = _post(relay, {"messages": []})
        assert status == 502 and json.loads(data) == {"error": {"message": "no model"}}
        assert len(relay.exchanges) == 1 and relay.errors == []
        failure, = relay.failures
        assert failure == Failure(role="policy", kind="http", status=503, message=failure.message, body="busy",
                                  exchanges_before=1, policy_before=1)
        assert "HTTP 503" in failure.message and failure.to_json()["status"] == 503


def test_a_raw_routes_server_error_is_a_kept_failure_as_any_other(upstream):
    st, policy = upstream
    st["fail"], st["status"] = 2, 500
    route = Route(role="scorer", trains=False, raw=True, target=policy, after=lambda req, reply: None)
    with Relay(lambda r: route, raw_paths=("/completion",), upstream=policy) as relay:
        assert _post(relay, {"messages": []})[0] == 502
        assert _post(relay, {"prompt": "x"}, path="/completion")[0] == 502
        assert [(f.role, f.kind, f.status) for f in relay.failures] == [("scorer", "http", 500),
                                                                        ("/completion", "http", 500)]
        assert len(st["got"]) == 2  # a raw request is sent once


def test_an_answer_route_answers_with_its_object_and_sends_nothing(upstream):
    st, _ = upstream
    seen = []
    route = Route(answer=lambda body: {"scores": [body["n"]], "choices": []},
                  after=lambda req, reply: seen.append(reply))
    with Relay(lambda r: route) as relay:
        status, ctype, data = _post(relay, {"n": 3})
        assert (status, ctype, json.loads(data)) == (200, "application/json", {"scores": [3], "choices": []})
        assert seen == [{"scores": [3], "choices": []}] and relay.exchanges == [] and st["got"] == []


def test_a_client_that_hangs_up_first_is_counted_once_and_no_error(capfd, caplog):
    """A program that closes its connection before its answer is written: the write fails (a reset or a broken pipe),
    and the relay counts it with one debug line, records no relay error and prints no traceback."""
    import logging
    import socket
    import struct
    import time

    gone, answered = threading.Event(), threading.Event()

    def answer(body):
        gone.wait(timeout=10)  # answered only once the client has reset its connection
        answered.set()
        return {"choices": [], "pad": "x" * 65536}

    caplog.set_level(logging.DEBUG, logger="kilearn_run.serve.relay")
    with Relay(lambda r: Route(answer=answer)) as relay:
        port = int(relay.base_url.rsplit(":", 1)[1].split("/")[0])
        body = b'{"messages": []}'
        client = socket.create_connection(("127.0.0.1", port), timeout=10)
        client.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                       + f"Authorization: Bearer {relay.token}\r\nContent-Length: {len(body)}\r\n\r\n".encode()
                       + body)
        time.sleep(0.2)  # the relay has read the request and waits in the route
        client.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        client.close()  # a reset, at once
        time.sleep(0.2)
        gone.set()
        deadline = time.monotonic() + 10
        while relay.gone == 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert answered.is_set() and relay.gone == 1 and relay.errors == []
        half = socket.create_connection(("127.0.0.1", port), timeout=10)  # and one gone halfway through its request
        half.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                     + f"Authorization: Bearer {relay.token}\r\nContent-Length: 4096\r\n\r\n".encode() + body)
        time.sleep(0.2)
        half.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        half.close()
        while relay.gone == 1 and time.monotonic() < deadline + 10:
            time.sleep(0.01)
        time.sleep(0.2)  # anything the handler threads would print after it
        assert relay.gone == 2 and relay.errors == [] and relay.exchanges == []
    hung = [r for r in caplog.records if "hung up" in r.getMessage()]
    assert len(hung) == 2 and {r.levelno for r in hung} == {logging.DEBUG}  # one line each
    assert "Traceback" not in capfd.readouterr().err


def test_a_streamed_route_sends_a_stream_and_records_the_call_it_stands_for(upstream):
    st, policy = upstream
    with Relay(lambda r: Route(target=policy, trains=False, capture=False, stream=True), models=["first"]) as relay:
        status, ctype, data = _post(relay, {"messages": [], "stream": False})
        assert status == 200 and json.loads(data)["model"] == "first"  # the request named no model
        sent = st["got"][0][1]
        assert sent["stream"] is True and sent["stream_options"] == {"include_usage": True}
        # the fake answers one reply even when asked for a stream: it is read as it comes
        assert relay.exchanges[0].call.completion_ids == [7]


def test_a_script_answers_in_process_with_only_what_its_step_recorded():
    script = Script([{"tool_calls": [{"name": "f", "arguments": {}}]},
                     {"content": "done", "completion_token_ids": [1, 2], "finish_reason": "length"}])
    first, call = script.call({"model": "m", "messages": [{"role": "user", "content": "hi"}]})
    assert first["choices"][0]["message"]["tool_calls"][0]["id"] == "call_0_0"
    assert (call.completion_ids, call.finish, call.model, call.trains) == (None, None, "m", False)
    asked = len(json.dumps([{"role": "user", "content": "hi"}]))
    said = len(json.dumps(first["choices"][0]["message"]))
    assert call.usage["total_tokens"] == max(2, (asked + said) // 4) == first["usage"]["total_tokens"]
    _, second = script.call({"messages": []})
    third, again = script.call({"messages": []})
    assert (second.completion_ids, second.finish, again.finish) == ([1, 2], "length", "length")
    assert third["id"] == "script-1" and len(script.requests) == 3  # the last step repeats, under its own index
    assert script.played == 3 and script.select({"messages": []}) == (1, script.steps[1]) and script.played == 4


def test_a_script_answers_what_its_hook_takes_without_moving_over_http_and_in_process():
    scored = {"object": "chat.completion", "choices": [], "scores": [0.9, 0.1]}
    script = Script([{"content": "one"}, {"content": "two"}],
                    answer=lambda body: scored if "options" in body else None)
    reply, call = script.call({"messages": [], "options": ["a", "b"]})
    assert reply == scored and call.usage == {} and script.played == 0
    with script:
        req = urllib.request.Request(script.base_url + "/chat/completions", method="POST",
                                     data=json.dumps({"messages": [], "options": ["a"]}).encode())
        with urllib.request.urlopen(req, timeout=5) as resp:
            assert json.loads(resp.read()) == scored
        assert script.reply({"messages": []})["choices"][0]["message"]["content"] == "one"
    assert len(script.requests) == 3 and script.played == 1


def test_a_script_stops_at_once():
    # a verifier starts and stops a script for every control of every task: half a second a stop was 2 s a task
    import time

    stops = []
    for _ in range(3):
        with Script([{"content": "ok"}]) as script:
            req = urllib.request.Request(script.base_url + "/chat/completions", method="POST", data=b"{}")
            urllib.request.urlopen(req, timeout=5).close()
            started = time.monotonic()
        stops.append(time.monotonic() - started)
    assert max(stops) < 0.2, stops


def test_a_routed_script_reads_the_latest_user_turn_that_has_words():
    script = Script([{"match_user": "alpha", "content": "A"}, {"match_user": "beta", "content": "B"}])
    messages = [{"role": "user", "content": "beta"}, {"role": "user", "content": None}]
    assert script.reply({"messages": messages})["choices"][0]["message"]["content"] == "B"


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
