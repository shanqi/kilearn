"""T0: the vLLM client (`kilearn_run.serve.vllm`) and the routing codec (`kilearn_run.serve.routed`), on a fake server
that keeps vLLM's adapter list and prefix cache endpoints and answers the probe from a fixed distribution."""

from __future__ import annotations

import base64
import io
import json
import math
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from kilearn_run.serve import routed, vllm

pytestmark = pytest.mark.t0

LOGITS = {11: 2.0, 12: 1.2, 13: 0.4, 14: -0.5, 15: -1.0}  # the model's first-position logits, by token id


def _logprobs(temperature: float, *, top_k: int = -1, raw: bool = False) -> dict[int, float]:
    t = 1.0 if raw else temperature
    scaled = {i: v / t for i, v in LOGITS.items()}
    kept = sorted(scaled, key=scaled.get, reverse=True)[: (top_k if top_k > 0 else len(scaled))]
    norm = math.log(sum(math.exp(scaled[i]) for i in kept))
    return {i: scaled[i] - norm for i in kept}


def _npy(arr) -> str:
    out = io.BytesIO()
    np.save(out, np.asarray(arr), allow_pickle=False)
    return base64.b64encode(out.getvalue()).decode()


class _Fake(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, code, payload, *, text=False):
        data = payload.encode() if text else json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        st = self.server.state
        if self.path == "/v1/models":
            return self._send(200, {"data": [{"id": m} for m in ["base", *st["loras"]]]})
        if self.path == "/version":
            return self._send(200, {"version": "0.11.1.dev3+g0123abcd"})
        return self._send(404, {"error": "no"})

    def do_POST(self):
        st = self.server.state
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"null")
        st["calls"].append((self.path, body))
        if self.path == "/v1/load_lora_adapter":
            st["loras"].append(body["lora_name"])
            return self._send(200, "Success: LoRA adapter loaded", text=True)
        if self.path == "/v1/unload_lora_adapter":
            if body["lora_name"] not in st["loras"]:
                return self._send(404, {"error": "not found"})
            st["loras"].remove(body["lora_name"])
            return self._send(200, "Success", text=True)
        if self.path == "/reset_prefix_cache":
            st["resets"] += 1
            if st["busy"] > 0:
                st["busy"] -= 1
                return self._send(200, {})
            return self._send(200, {"success": True})
        if self.path == "/v1/chat/completions":
            lps = _logprobs(body["temperature"], top_k=body.get("top_k", -1) if not st["ignore_top_k"] else -1,
                            raw=st["raw"])
            if st["cut"]:  # a server that cuts to the top 2 whatever it is asked
                lps = _logprobs(body["temperature"], top_k=2, raw=st["raw"])
            ordered = sorted(lps, key=lps.get, reverse=True)
            choice = {"message": {"role": "assistant", "content": "7"}, "token_ids": [ordered[0]],
                      "logprobs": {"content": [{"token": f"token_id:{ordered[0]}", "logprob": lps[ordered[0]],
                                                "top_logprobs": [{"token": f"token_id:{i}", "logprob": lps[i]}
                                                                 for i in ordered[: body["top_logprobs"]]]}]}}
            if st["routing"] is not None:
                choice["routed_experts"] = st["routing"]
            return self._send(200, {"prompt_token_ids": [1, 2, 3, 4], "choices": [choice]})
        return self._send(404, {"error": "no"})


@pytest.fixture
def fake():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Fake)
    httpd.state = {"loras": [], "calls": [], "resets": 0, "busy": 0, "raw": False, "cut": False,
                   "ignore_top_k": False, "routing": None}
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd.state, vllm.Server(f"http://127.0.0.1:{httpd.server_address[1]}/v1/")
    httpd.shutdown()
    httpd.server_close()


def _trainer(prompt_ids, temperature, **_):
    assert prompt_ids == [1, 2, 3, 4]
    return _logprobs(temperature)


# -- adapters and the cache


def test_the_url_is_read_with_or_without_v1():
    assert vllm.Server("http://h:8000").base_url == vllm.Server("http://h:8000/v1/").base_url == "http://h:8000/v1"


def test_swap_loads_the_new_name_before_the_old_one_goes_and_empties_the_cache(fake, tmp_path):
    st, server = fake
    assert server.wait_ready(timeout=5) == ["base"]
    server.swap("policy-s0000", tmp_path / "a", previous=None)
    server.swap(vllm.step_name("policy", 1), tmp_path / "." / "b", previous="policy-s0000")
    assert server.models() == ["base", "policy-s0001"]
    paths = [p for p, _ in st["calls"]]
    assert paths == ["/v1/unload_lora_adapter", "/v1/load_lora_adapter", "/reset_prefix_cache",
                     "/v1/load_lora_adapter", "/v1/unload_lora_adapter", "/reset_prefix_cache"]
    assert st["calls"][3][1] == {"lora_name": "policy-s0001", "lora_path": str((tmp_path / "b").resolve())}


def test_the_cache_reset_needs_an_explicit_success_and_retries(fake):
    st, server = fake
    st["busy"] = 2
    server.reset_prefix_cache(attempts=3, delay=0.0)
    assert st["resets"] == 3
    st["busy"] = 5
    with pytest.raises(RuntimeError, match="did not empty its prefix cache after 2 tries"):
        server.reset_prefix_cache(attempts=2, delay=0.0)


def test_unloading_a_missing_adapter_is_false_unless_refused(fake):
    _, server = fake
    assert server.unload("nope") is False
    with pytest.raises(Exception):
        server.unload("nope", missing_ok=False)


def test_info_reads_a_development_builds_commit(fake):
    _, server = fake
    assert server.info() == {"version": "0.11.1.dev3+g0123abcd", "git_commit": "0123abcd"}


# -- the log-probability probe


def test_processed_logprobs_pass_with_the_trainers_mass(fake):
    _, server = fake
    got = vllm.probe_logprobs(server, "base", trainer_logprobs=_trainer)
    assert got["ok"] and got["mass_checked"] and abs(got["gap_ratio"] - 0.5) < 1e-6
    assert abs(got["mass_ratio"] - 1.0) < 1e-6 and got["token_ids"] is True


def test_processed_logprobs_pass_with_the_top_k_check_alone(fake):
    st, server = fake
    got = vllm.probe_logprobs(server, "base")
    assert got["cut_checked"] and not got["mass_checked"]
    assert st["calls"][-1][1]["top_k"] == 2


def test_raw_logprobs_are_refused_where_processed_ones_are_needed_and_the_other_way(fake):
    st, server = fake
    st["raw"] = True
    with pytest.raises(vllm.ProbeError, match="scaled by 1.0000"):
        vllm.probe_logprobs(server, "base")
    assert vllm.probe_logprobs(server, "base", mode="raw_logprobs")["gap_ratio"] == 1.0
    st["raw"] = False
    with pytest.raises(vllm.ProbeError, match="scaled by 0.5000"):
        vllm.probe_logprobs(server, "base", mode="raw_logprobs")


def test_a_server_that_cuts_its_distribution_is_caught(fake):
    st, server = fake
    st["cut"] = True
    with pytest.raises(vllm.ProbeError, match="cuts its distribution"):
        vllm.probe_logprobs(server, "base", trainer_logprobs=_trainer)
    with pytest.raises(vllm.ProbeError, match="only 2 top tokens"):
        vllm.probe_logprobs(server, "base")


def test_a_server_that_ignores_top_k_is_caught(fake):
    st, server = fake
    st["ignore_top_k"] = True
    with pytest.raises(vllm.ProbeError, match="did not rise under top_k=2"):
        vllm.probe_logprobs(server, "base")


def test_routing_is_required_written_and_one_row_per_prompt_token(fake):
    st, server = fake
    with pytest.raises(vllm.ProbeError, match="no routed experts"):
        vllm.probe_logprobs(server, "base", routing=True)
    st["routing"] = _npy(np.zeros((4, 2, 2), dtype=np.uint8))  # never written
    with pytest.raises(vllm.ProbeError, match="never written"):
        vllm.probe_logprobs(server, "base", routing=True)
    st["routing"] = _npy(np.tile(np.array([0, 3], dtype=np.uint8), (3, 2, 1)))  # 3 rows, 4 prompt tokens
    with pytest.raises(vllm.ProbeError, match="3 rows for 4 prompt tokens"):
        vllm.probe_logprobs(server, "base", routing=True)
    st["routing"] = _npy(np.tile(np.array([0, 3], dtype=np.uint8), (4, 2, 1)))
    seen = {}

    def trainer(prompt_ids, temperature, routed_experts=None):
        seen["shape"] = routed_experts.shape
        return _logprobs(temperature)

    got = vllm.probe_logprobs(server, "base", routing=True, trainer_logprobs=trainer)
    assert got["routing"] == [4, 2, 2] and seen["shape"] == (4, 2, 2)


def test_the_probe_refuses_bad_settings(fake):
    _, server = fake
    with pytest.raises(ValueError, match="mode is one of"):
        vllm.probe_logprobs(server, "base", mode="logits")
    with pytest.raises(ValueError, match="0 < low < high"):
        vllm.probe_logprobs(server, "base", temps=(2.0, 1.0))


# -- the routing codec


def test_routing_round_trips_in_the_smallest_type():
    arr = np.array([[[0, 7], [3, 255]], [[1, 2], [9, 8]]], dtype=np.int64)
    text = routed.encode(arr)
    back = routed.decode(text)
    assert back.dtype == np.uint8 and np.array_equal(back, arr)
    assert routed.decode(routed.encode(arr + 300)).dtype == np.uint16
    assert np.array_equal(routed.decode(base64.b64decode(text)), arr)
    assert np.array_equal(routed.decode(arr.tolist()), arr)
    assert routed.decode(None) is None


def test_routing_refuses_what_is_not_a_routing():
    for bad in (np.zeros((2, 2)), np.zeros((2, 2, 2), dtype=np.float32), np.zeros((0, 2, 2), dtype=np.int8)):
        with pytest.raises(ValueError):
            routed.decode(bad)
    with pytest.raises(TypeError):
        routed.decode(3.5)
    with pytest.raises(ValueError, match="non-negative"):
        routed.encode(np.array([[[-1, 2]]]))


def test_distinct_finds_unwritten_and_duplicate_rows():
    good = np.array([[[0, 3], [5, 1]]])
    assert routed.distinct(good) and routed.distinct(routed.encode(good))
    assert not routed.distinct(np.array([[[0, 3], [2, 2]]]))
    assert not routed.distinct(np.zeros((2, 2, 2), dtype=np.int32))
    assert not routed.distinct(np.array([[[-1, 3]]]))
    assert routed.distinct(np.array([[[4]]]))  # k = 1: nothing to compare
    assert not routed.distinct("not base64!") and not routed.distinct(None)


# Startup logs as vLLM writes them: the arguments' echo, then the engine's own configuration line.
ECHO = "(APIServer pid=1) INFO [startup.py:96] non-default args: {%s}\n"
ENGINE = "(EngineCore pid=2) INFO [core.py:156] Initializing a V1 LLM engine (v0.1.dev26393+gf247de72b) with config: %s\n"
PLAIN = (ECHO % "'enable_prefix_caching': False, 'generation_config': 'vllm', 'logprobs_mode': 'processed_logprobs'"
         + ENGINE % "model='/m', seed=0, enable_prefix_caching=False, enable_chunked_prefill=True")
ROUTED = (ECHO % "'enable_return_routed_experts': True, 'generation_config': 'vllm', 'logprobs_mode': 'processed_logprobs'"
          + ENGINE % ("aux_output_config=AuxOutputConfig(enable_return_routed_experts=True, max_bytes=None), "
                      "enable_prefix_caching=True, enable_chunked_prefill=True"))


def test_a_server_started_as_asked_is_read_with_its_version():
    assert vllm.check_startup(PLAIN, prefix_caching=False) == {
        "routing": False, "prefix_caching": False, "generation_config": "vllm", "logprobs_mode": "processed_logprobs",
        "version": "0.1.dev26393+gf247de72b", "git_commit": "f247de72b"}
    assert vllm.check_startup(ROUTED, routing=True)["prefix_caching"] is True
    assert vllm.check_startup(PLAIN)["prefix_caching"] is None  # not stated: not checked


@pytest.mark.parametrize("log, problem", [
    # a canary's shape: prefix caching on, a model's generation_config.json over vLLM's sampling, no logprobs mode
    ("(APIServer pid=648) INFO [startup.py:96] non-default args: {'enable_lora': True}\n"
     + ENGINE % "enable_prefix_caching=True, enable_chunked_prefill=True"
     + "(APIServer pid=648) WARNING [model.py:2129] Default vLLM sampling parameters have been overridden by the "
       "model's `generation_config.json`: `{'temperature': 1.0, 'top_k': 20, 'top_p': 0.95}`.\n",
     "enable_prefix_caching=True"),
    (PLAIN.replace("enable_prefix_caching=False", "enable_prefix_caching=True"), "enable_prefix_caching=True"),
    (PLAIN.replace("enable_prefix_caching=False", "chunked=True"), "does not show enable_prefix_caching=False"),
    (PLAIN + "WARNING Default vLLM sampling parameters have been overridden by generation_config.json\n",
     "Default vLLM sampling parameters have been overridden"),
    (PLAIN.replace("'generation_config': 'vllm', ", ""), "generation_config is not 'vllm'"),
    (PLAIN.replace(", 'logprobs_mode': 'processed_logprobs'", ""), "logprobs_mode is not 'processed_logprobs'"),
    (PLAIN.replace("processed_logprobs", "raw_logprobs"), "logprobs_mode is not 'processed_logprobs'"),
])
def test_each_setting_a_policy_needs_is_refused_when_the_log_says_otherwise(log, problem):
    with pytest.raises(vllm.StartupError, match=problem):
        vllm.check_startup(log, prefix_caching=False)


@pytest.mark.parametrize("log, problem", [
    (ROUTED.replace("enable_return_routed_experts=True", "enable_return_routed_experts=False"),
     "enable_return_routed_experts=False"),
    # the arguments' echo alone: the engine's configuration line must show the routing and the cache
    (ECHO % "'enable_return_routed_experts': True, 'generation_config': 'vllm', 'logprobs_mode': 'processed_logprobs'"
     + "(EngineCore pid=2) INFO [core.py:156] Initializing a V1 LLM engine with config: enable_prefix_caching=True\n",
     "AuxOutputConfig"),
    (ROUTED.replace("enable_prefix_caching=True", "enable_prefix_caching=False"), "enable_prefix_caching=False"),
    (ROUTED.replace("enable_prefix_caching=True, ", ""), "does not show enable_prefix_caching=True"),
])
def test_routing_needs_the_engine_to_return_it_through_the_prefix_cache(log, problem):
    with pytest.raises(vllm.StartupError, match=problem):
        vllm.check_startup(log, routing=True)


def test_server_info_counts_where_the_log_is_silent_and_wins_on_the_version():
    echo_only = (ECHO % "'enable_return_routed_experts': True, 'generation_config': 'vllm', "
                        "'logprobs_mode': 'processed_logprobs'")
    info = {"version": "0.1.dev999+gabcdef123",
            "server_info": {"aux_output_config": {"enable_return_routed_experts": True},
                            "cache_config": {"enable_prefix_caching": True}}}
    seen = vllm.check_startup(echo_only, routing=True, info=info)
    assert (seen["version"], seen["git_commit"]) == ("0.1.dev999+gabcdef123", "abcdef123")
    said_no = {"server_info": {"vllm_config": {"enable_return_routed_experts": False}}}
    with pytest.raises(vllm.StartupError, match="enable_return_routed_experts=False"):
        vllm.check_startup(ROUTED, routing=True, info=said_no)


def test_raw_logprobs_may_go_unsaid_but_not_contradicted_and_bad_requests_are_refused():
    raw = PLAIN.replace(", 'logprobs_mode': 'processed_logprobs'", "")
    assert vllm.check_startup(raw, mode="raw_logprobs")["logprobs_mode"] == "raw_logprobs"
    with pytest.raises(vllm.StartupError, match="logprobs_mode is not 'raw_logprobs'"):
        vllm.check_startup(PLAIN, mode="raw_logprobs")
    with pytest.raises(ValueError, match="mode is one of"):
        vllm.check_startup(PLAIN, mode="logits")
    with pytest.raises(ValueError, match="routing needs prefix caching"):
        vllm.check_startup(ROUTED, routing=True, prefix_caching=False)
