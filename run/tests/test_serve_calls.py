"""T0: one call to a server (`kilearn_run.serve`): what a reply records, streamed or not, and how a call fails."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import kilearn_run.serve as serve
from kilearn_run.serve import Policy, ServeError, complete, read_completion, read_stream

pytestmark = pytest.mark.t0


def _events(*chunks) -> str:
    return "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"


STREAM = _events(
    {"model": "served", "prompt_token_ids": [1, 2, 3],
     "choices": [{"index": 0, "delta": {"role": "assistant", "reasoning_content": "hm"}, "token_ids": [10],
                  "logprobs": {"content": [{"token": "token_id:10", "logprob": -0.5}]}}]},
    {"model": "served",
     "choices": [{"index": 0,
                  "delta": {"tool_calls": [{"index": 0, "function": {"name": "look", "arguments": "{\"q\""}}]},
                  "token_ids": [11, 12],
                  "logprobs": {"content": [{"token": "token_id:11", "logprob": -0.25},
                                           {"token": "token_id:12", "logprob": -0.125}]}}]},
    {"model": "served",
     "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": ": 1}"}}]},
                  "finish_reason": "tool_calls", "routed_experts": "AAEC"}],
     "usage": {"prompt_tokens": 3, "completion_tokens": 3, "total_tokens": 6, "details": {"cached": 0}}},
)


def test_a_stream_is_put_back_together_as_the_reply_it_stands_for():
    reply = read_stream(STREAM)
    message = reply["choices"][0]["message"]
    assert message == {"role": "assistant", "content": None, "reasoning_content": "hm",
                       "tool_calls": [{"id": "call_0", "type": "function",
                                       "function": {"name": "look", "arguments": "{\"q\": 1}"}}]}
    assert reply["choices"][0]["finish_reason"] == "tool_calls" and reply["model"] == "served"
    assert reply["usage"] == {"prompt_tokens": 3, "completion_tokens": 3, "total_tokens": 6}
    assert read_completion(reply) == ([1, 2, 3], [10, 11, 12], [-0.5, -0.25, -0.125], "AAEC")


def test_a_streams_ids_come_from_its_entries_only_when_every_entry_names_its_token():
    named = _events({"choices": [{"delta": {"content": "a"},
                                  "logprobs": {"content": [{"token": "token_id:4", "logprob": -1.0}]}}]},
                    {"choices": [{"delta": {"content": "b"},
                                  "logprobs": {"content": [{"token_id": 5, "logprob": -2.0}]}}]})
    assert read_completion(read_stream(named))[1:3] == ([4, 5], [-1.0, -2.0])
    unnamed = _events({"choices": [{"delta": {"content": "a"},
                                    "logprobs": {"content": [{"token": "token_id:4", "logprob": -1.0}]}}]},
                      {"choices": [{"delta": {"content": "b"},
                                    "logprobs": {"content": [{"token": "b", "logprob": -2.0}]}}]})
    reply = read_stream(unnamed)
    assert reply["choices"][0]["message"] == {"role": "assistant", "content": "ab"}
    assert read_completion(reply)[1:3] == (None, [-1.0, -2.0])


def test_a_reply_without_token_ids_reads_them_from_its_entries():
    reply = {"choices": [{"message": {}, "logprobs": {"content": [{"token": "token_id:7", "logprob": -0.1},
                                                                  {"token": "token_id:-1", "logprob": 0}]}}]}
    assert read_completion(reply) == (None, [7, -1], [-0.1, 0.0], None)
    reply["choices"][0]["logprobs"]["content"].append({"token": "x"})
    assert read_completion(reply) == (None, None, [-0.1, 0.0], None)
    assert read_completion({"choices": [{"token_ids": [], "routed_experts": ""}]}) == (None, [], None, None)


class _Server(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        st = self.server.state
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        st["got"].append((self.path, dict(self.headers), body))
        if self.path.startswith("/moved"):
            self.send_response(302)
            self.send_header("Location", st["elsewhere"] + "/v1/chat/completions")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if st["status"] != 200:
            data = b'{"error": "no"}'
            self.send_response(st["status"])
        elif st["got"][-1][2].get("stream"):
            data = STREAM.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
        else:
            data = json.dumps(st["reply"]).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture
def servers(backoff):
    out = []
    for _ in range(2):
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Server)
        httpd.state = {"got": [], "status": 200, "reply": {"choices": [{"message": {"content": "x"}}]}}
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        out.append(httpd)
    out[0].state["elsewhere"] = f"http://127.0.0.1:{out[1].server_address[1]}"
    yield [(h.state, f"http://127.0.0.1:{h.server_address[1]}") for h in out]
    for h in out:
        h.shutdown()
        h.server_close()


def test_a_streamed_call_asks_for_events_and_records_the_same_call(servers):
    (st, root), _ = servers
    policy = Policy(base_url=root + "/v1", model="p", version="v1", sampling={"temperature": 1.0})
    reply, call = complete(policy, {"messages": [], "stream_options": {"include_usage": False}}, stream=True)
    sent = st["got"][0][2]
    assert sent["stream"] is True and sent["stream_options"] == {"include_usage": False}
    assert (call.prompt_ids, call.completion_ids, call.logprobs) == ([1, 2, 3], [10, 11, 12], [-0.5, -0.25, -0.125])
    assert (call.finish, call.served_model, call.routed_experts, call.version) == ("tool_calls", "served", "AAEC", "v1")
    assert call.usage == {"prompt_tokens": 3, "completion_tokens": 3, "total_tokens": 6}
    complete(policy, {"messages": []}, stream=True)
    assert st["got"][1][2]["stream_options"] == {"include_usage": True}
    complete(policy, {"messages": [], "stream_options": {"include_usage": True}})
    assert st["got"][2][2]["stream"] is False and "stream_options" not in st["got"][2][2]


def test_a_call_says_who_it_is_and_a_failure_says_how_it_failed(servers, backoff):
    (st, root), _ = servers
    policy = Policy(base_url=root + "/v1", model="p", api_key="k")
    complete(policy, {"messages": []}, trains=False, capture=False)
    headers = st["got"][0][1]
    assert headers["User-Agent"] == serve.USER_AGENT and headers["Authorization"] == "Bearer k"
    st["status"] = 400
    with pytest.raises(ServeError) as failed:
        complete(policy, {"messages": []}, trains=False, capture=False, retries=3)
    assert (failed.value.kind, failed.value.status, failed.value.body) == ("http", 400, '{"error": "no"}')
    assert len(st["got"]) == 2  # a refusal is not tried again
    st["status"] = 503
    with pytest.raises(ServeError) as failed:
        complete(policy, {"messages": []}, trains=False, capture=False, retries=2)
    assert failed.value.status == 503 and len(st["got"]) == 5
    assert backoff == [1.5, 3.0]  # before each try again, none before the refusal
    st["status"], st["reply"] = 200, {"choices": []}
    with pytest.raises(ServeError) as failed:
        complete(policy, {"messages": []}, trains=False, capture=False)
    assert failed.value.kind == "reply"
    with pytest.raises(ServeError) as failed:
        complete(Policy(base_url="http://127.0.0.1:9/v1", model="p"), {"messages": []}, trains=False, capture=False)
    assert (failed.value.kind, failed.value.status) == ("connection", None)


def test_a_call_tried_again_waits_twice_as_long_each_time_and_never_more_than_12_s(servers, backoff):
    (st, root), _ = servers
    with pytest.raises(ServeError) as failed:
        complete(Policy(base_url="http://127.0.0.1:9/v1", model="p"), {"messages": []}, trains=False, capture=False,
                 retries=1)
    assert failed.value.kind == "connection" and backoff == [1.5]  # no answer waits as a busy server does
    st["status"] = 503
    with pytest.raises(ServeError):
        complete(Policy(base_url=root + "/v1", model="p"), {"messages": []}, trains=False, capture=False, retries=5)
    assert len(st["got"]) == 6 and backoff[1:] == [1.5, 3.0, 6.0, 12.0, 12.0]


def test_a_redirect_is_not_followed_so_the_key_stays_with_the_server_it_was_meant_for(servers):
    (st, root), (other, _) = servers
    with pytest.raises(ServeError) as failed:
        complete(Policy(base_url=root + "/moved/v1", model="p", api_key="secret"), {"messages": []},
                 trains=False, capture=False, retries=2)
    assert (failed.value.kind, failed.value.status) == ("http", 302)
    assert len(st["got"]) == 1 and other["got"] == []


def test_the_server_client_and_the_timed_chat_do_not_follow_a_redirect_either(servers):
    import urllib.error

    from kilearn_run.evals.serving import stream_timing
    from kilearn_run.serve.vllm import Server

    (st, root), (other, _) = servers
    with pytest.raises(urllib.error.HTTPError) as failed:
        Server(root + "/moved", api_key="secret").request("POST", "/v1/load_lora_adapter", {"lora_name": "a"})
    assert failed.value.code == 302
    with pytest.raises(RuntimeError, match="302"):
        stream_timing(root + "/moved/v1", "m", "hi", api_key="secret")
    assert len(st["got"]) == 2 and other["got"] == []
