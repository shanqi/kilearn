"""T0: the rows of an on-policy stage written by a serving engine (kilearn/w2/served.py) on tiny models. The clients
speak llama-server's and vLLM's protocols (fake servers on this host) and stop a looping reply where the kiln sampler
would; a part's replies are a file; and a whole run goes through the rollouts folder: the engine side writes every
part's replies, scorers write the step files a writer writes, a trainer trains on them and publishes, and the engine
side serves the published version. With the student itself as the engine its text is on-policy (the engine's
log-probabilities are the student's read to rounding); with another model as the engine the scorer says how far off
it is (the negative control)."""

import argparse
import http.server
import json
import math
import threading

import pytest
import torch
from safetensors.torch import save_file

from kilearn import checkpoint as ck
from kilearn import loop
from kilearn import model as km
from kilearn import params as kp
from kilearn import signals as ks
from kilearn import teacher as kt
from kilearn.cli import w2_export
from kilearn.w2 import distill
from kilearn.w2 import policy
from kilearn.w2 import served

from kilearn.testing import tiny_config, two_bit_start

pytestmark = [pytest.mark.t0, pytest.mark.usefixtures("two_bit_shapes")]


# --- the loop stop ---------------------------------------------------------------------------------------------------


def test_a_reply_is_cut_where_the_kiln_samplers_loop_stop_would_halt_it():
    """Ten varied tokens, then one token again and again: `looping` holds from 10 + 257 tokens on, and the kiln
    sampler looks every 8 tokens, so it halts the row at 272. A row that ended before then is never halted, and one
    that ends at the very check is ended, not halted (the sampler marks the end before it looks)."""
    varied = list(range(100, 110))
    looped = varied + [7] * 400
    assert policy.looping(looped[:267]) and not policy.looping(looped[:266])
    assert served.loop_cut(looped) == 272
    assert served.loop_cut(looped[:271]) is None  # never reached a check at which it loops
    assert served.loop_cut(varied + [7] * 100 + [2] + [7] * 300, ends=[2]) is None
    assert served.loop_cut(looped[:271] + [2], ends=[2]) is None
    reply = served._finish(looped, [0.0] * len(looped), [2], 1000, True, 0.0)
    assert (len(reply.tokens), reply.ended, reply.halted, reply.stop) == (272, False, True, "loop")
    reply = served._finish(varied + [2, 5, 5], [-1.0] * 13, [2], 1000, True, 0.0)  # nothing after the first end
    assert (reply.tokens, reply.ended, reply.stop) == (varied + [2], True, "end")
    reply = served._finish(varied, [-1.0] * 5, [2], 10, False, 0.0)  # an engine that gave fewer probabilities: NaN
    assert reply.stop == "limit" and math.isnan(reply.logprobs[-1]) and len(reply.logprobs) == 10


# --- the clients, against fake servers ----------------------------------------------------------------------------


class _Fake(http.server.BaseHTTPRequestHandler):
    """A server that writes `script` (token, log-prob) one event at a time, as llama-server or vLLM stream, and
    records each request's body and how many tokens it wrote before the client went away."""

    script: list = []
    stop: str = "eos"
    bodies: list = []
    sent: list = []
    kind = "llama"

    def log_message(self, *_):
        pass

    def do_GET(self):
        body = json.dumps({"data": [{"id": "kiln-v000006"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).bodies.append(body)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        wrote = 0
        try:
            for i, (token, value) in enumerate(self.script):
                last = i == len(self.script) - 1
                if self.kind == "llama":
                    event = {"tokens": [token], "completion_probabilities": [{"id": token, "logprob": value}],
                             "stop": last, **({"stop_type": self.stop} if last else {})}
                else:
                    event = {"choices": [{"index": 0, "text": "", "token_ids": [token],
                                          "logprobs": {"tokens": [f"token_id:{token}"], "token_logprobs": [value]},
                                          "finish_reason": ("stop" if self.stop == "eos" else "length") if last else None,
                                          "stop_reason": token if last and self.stop == "eos" else None}]}
                self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")
                self.wfile.flush()
                wrote += 1
            if self.kind == "openai":
                self.wfile.write(b"data: [DONE]\n\n")
        except (BrokenPipeError, ConnectionResetError):
            pass
        type(self).sent.append(wrote)


@pytest.fixture
def fake():
    _Fake.bodies, _Fake.sent = [], []
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Fake)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield _Fake, f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


@pytest.mark.parametrize("kind", ["llama", "openai"])
def test_a_client_asks_for_the_models_own_distribution_and_reads_what_was_drawn(fake, kind):
    """Temperature 1 with every other sampler leaving the distribution as it is, the row's seed and limit, the token
    IDs as the prompt; the reply's tokens and the engine's log-probability of each, to the end token."""
    server, url = fake
    server.kind, server.stop = kind, "eos"
    server.script = [(11, -0.5), (12, -0.25), (2, -0.125)]
    engine = served.ENGINES[kind](url, model="kiln-v000006")
    reply = engine.generate([5, 6, 7], 64, 1234, [2], stop_loops=True)
    assert (reply.tokens, reply.logprobs, reply.ended, reply.halted, reply.stop) == ([11, 12, 2], [-0.5, -0.25, -0.125], True, False, "end")
    body = server.bodies[-1]
    assert body["prompt"] == [5, 6, 7] and body["seed"] == 1234 and body["temperature"] == 1.0 and body["stream"] is True
    if kind == "llama":
        assert body["samplers"] == ["temperature"] and body["n_predict"] == 64 and body["top_k"] == 0
        assert body["min_p"] == 0.0 and body["top_p"] == 1.0 and body["repeat_penalty"] == 1.0
        assert body["n_probs"] == 1 and body["post_sampling_probs"] is False and body["cache_prompt"] is False
    else:
        assert body["max_tokens"] == 64 and body["top_k"] == -1 and body["min_p"] == 0.0 and body["top_p"] == 1.0
        assert body["ignore_eos"] is True and body["stop_token_ids"] == [2] and body["logprobs"] == 0
        assert body["model"] == "kiln-v000006" and body["repetition_penalty"] == 1.0
    assert engine.identity() == ["kiln-v000006"]
    server.script, server.stop = [(11, -0.5)] * 3, "limit"  # a reply at its limit has not ended
    reply = engine.generate([5], 3, 1, [2], stop_loops=False)
    assert (reply.ended, reply.stop, len(reply.tokens)) == (False, "limit", 3)


def test_a_llama_server_reply_that_stops_on_another_end_token_has_not_ended(fake):
    server, url = fake
    server.kind, server.stop = "llama", "eos"
    server.script = [(11, -0.5), (12, -0.25), (3, -0.1)]  # 3: an end-of-generation token of the vocabulary, not --eos
    reply = served.LlamaServer(url).generate([5], 64, 1, [2], stop_loops=False)
    assert (reply.tokens, reply.ended, reply.stop) == ([11, 12, 3], False, "other")


@pytest.mark.parametrize("kind", ["llama", "openai"])
def test_a_looping_reply_is_stopped_while_it_is_written_and_the_server_is_left(fake, kind):
    """A reply that loops is cut where the kiln sampler halts it (272 here), the connection is dropped there, and the
    server writes little past it: the rest of a looping reply's tokens are not paid for."""
    server, url = fake
    server.kind, server.stop = kind, "limit"
    server.script = [(100 + i, -1.0) for i in range(10)] + [(7, -0.01)] * 20000
    reply = served.ENGINES[kind](url, model="m").generate([5], 20010, 9, [2], stop_loops=True)
    assert (len(reply.tokens), reply.halted, reply.ended, reply.stop) == (272, True, False, "loop")
    for _ in range(100):
        if server.sent:
            break
        threading.Event().wait(0.05)
    assert server.sent and server.sent[-1] < 20010 - 1000


def test_many_rows_go_to_many_servers_and_a_failed_request_is_sent_again():
    """Every job's reply comes back once whatever server wrote it; a request that fails is sent again."""
    class Flaky:
        def __init__(self, name, fail):
            self.url, self.fail, self.calls = name, fail, 0

        def generate(self, prompt, limit, seed, ends, stop_loops):
            self.calls += 1
            if self.fail and self.calls == 1:
                raise served.EngineError("dropped")
            return served.Reply([seed % 50 + 3, 2], [-1.0, -0.5], True, False, "end")

    jobs = [served.Job((0, -8, ("p",), r), ("p", r), [1, 2], 8, r) for r in range(20)]
    got, said = {}, []
    engines = [Flaky("a", True), Flaky("b", False)]
    served.generate(engines, 3, jobs, [2], False, lambda key, reply: got.__setitem__(key, reply), say=said.append)
    assert sorted(got) == [("p", r) for r in range(20)] and all(got[("p", r)].tokens[0] == r % 50 + 3 for r in range(20))
    assert [s["event"] for s in said] == ["retry"]
    with pytest.raises(served.EngineError, match="beyond 0 retries"):
        served.generate([Flaky("c", True)], 1, jobs[:1], [2], False, lambda *_: None, retries=0)


# --- a whole run through the rollouts folder --------------------------------------------------------------------------


def _prompts(path, n, seed):
    g = torch.Generator().manual_seed(seed)
    save_file({"input_ids": torch.randint(0, 255, (n, 6), generator=g).int(), "length": torch.randint(3, 7, (n,), generator=g).int()},
              str(path))
    return path


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    """A 16-bit teacher trained a little and its two-bit student, prompts and held-out prompts."""
    root = tmp_path_factory.mktemp("served")
    model = km.build(tiny_config(), seed=0)
    rows = torch.randint(0, 256, (16, 17), generator=torch.Generator().manual_seed(7))
    loop.train(model, kp.Full(), iter(lambda: kt.rows_batch(rows), None), [ks.CrossEntropy()], "fp32", steps=30,
               optimizer=torch.optim.AdamW(model.parameters(), lr=3e-3))
    ck.save(model, root / "teacher", precision="fp32")
    two_bit_start(root / "teacher", root / "student")
    return {"root": root, "teacher": root / "teacher", "student": root / "student",
            "prompts": _prompts(root / "prompts.safetensors", 32, 1), "held": _prompts(root / "held.safetensors", 8, 2)}


def _args(files, log, stage, **changes):
    values = dict(stage=stage, student=str(files["student"]), teacher=str(files["teacher"]), prompts=str(files["prompts"]),
                  held_out=str(files["held"]), log=str(log), plain_held_out=None, plain_rows=0, steps=2, eval_every=2,
                  eval_prompts=2, eval_samples=2, prompts_per_step=4, samples=4, pass_rows=64, max_new_tokens=8,
                  max_prompt_tokens=0, eos=None, compute="fp32", lr_floor=0.0, lr_rotation=None, rotation="basis",
                  coef=1.0, anchor=0.0, k=32, temperature=1.0, shuffle_rewards=False, check_update=False, fused=False,
                  lr_latent=1e-3, lr_scale=1e-2, warmup=0.1, max_grad_norm=None, seed=0, device="cpu", teacher_device=None,
                  save=None, stop_loops=False, distil=None, distil_rows=0, distil_weight=1.0, refresh=2, lag=0, writers=4,
                  step_writers=2, wait_minutes=0.02, engine="llama", servers=None, engine_slots=2, serve_order="limit")
    return argparse.Namespace(**{**values, **changes})


class KilnEngine:
    """An engine that is a kilearn model's own sampler, one row a request with the request's seed: the student itself
    (its text is on-policy, so its log-probabilities are the scorer's read to rounding), or any other model."""

    url = "kiln://in-process"

    def __init__(self, net, precision):
        self.net, self.precision, self.model, self.rows = net, precision, "", 0

    def generate(self, prompt, limit, seed, ends, stop_loops):
        self.rows += 1
        batch = policy.sample_groups(self.net, [torch.tensor(prompt)], 1, limit, seed=seed, precision=self.precision,
                                     eos_token_id=list(ends) or None, stop_loops=stop_loops)[0]
        mask = batch.loss_mask[0]
        return served._finish(batch.labels[0][mask].tolist(), batch.fields["sampler_logprobs"][0][mask].tolist(),
                              ends, limit, stop_loops, 0.0)


def _student_engine(path, compute="fp32"):
    if (path / distill.GATHERED_FILE).exists():
        model, meta = distill.read_gathered(path)
        precision = meta["precision"]
    else:
        model, manifest = ck.load(path)
        precision = manifest["precision"]
    return KilnEngine(model.eval(), kp.sibling(precision, compute))


def odd(prompts, index, responses):
    """A toy checker: 1 for a reply of an odd number of tokens."""
    return [float(len(tokens) % 2) for tokens, _ in responses]


def _lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.mark.parametrize("stage", ["opd", "rl"])
def test_a_run_whose_rows_an_engine_writes_trains_on_the_files_a_writer_writes(files, tmp_path, stage):
    """The engine side writes every part's replies and the held-out rows of the versions the first writer reads; the
    scorers write the step files; a trainer that knows nothing of the engine trains on them and publishes; the engine
    side then serves the published version and its held-out rows are read. The student as its own engine: the
    record is the student's read, and the engine's log-probabilities agree with it to rounding (on-policy)."""
    folder = tmp_path / "rollouts"
    extra = {"anchor": 0.1} if stage == "rl" else {}
    run = dict(rollouts=str(folder), **extra)
    student = ck.load(files["student"])[1]["digest"]
    prompts = policy.read_prompts(files["prompts"])
    policy._claim(folder, student, policy._written_under(_args(files, tmp_path / "c.jsonl", stage, **run), prompts), None)
    engine = _student_engine(files["student"])
    loaded = []

    def reload(version, where):
        fresh = _student_engine(where)
        engine.net, engine.precision = fresh.net, fresh.precision
        loaded.append(version)

    side = _args(files, tmp_path / "served.jsonl", stage, serve=True, **run)
    with pytest.raises(TimeoutError, match="student version"):  # the run's end is a version no trainer has published yet
        served.serve(side, engines=[engine, engine], reload=reload)
    assert sorted(p.name for p in (folder / served.SERVED).iterdir()) == [
        "held-v000000.replies.safetensors"] + [f"step-{s:06d}.part-{k:02d}.replies.safetensors" for s in (0, 1) for k in (0, 1)]
    assert engine.rows == 2 * 2 + 2 * 2 * 2 * 4 and loaded == [0]  # held 2 prompts x 2; 2 steps x 2 parts x 2 prompts x 4
    reward = odd if stage == "rl" else None
    for writer in (3, 2, 1, 0):
        args = _args(files, tmp_path / f"writer-{writer}.jsonl", stage, write=True, served=True, writer=writer, **run)
        if writer == 0:
            with pytest.raises(TimeoutError, match="student version"):
                policy.train(args, reward=reward)
        else:
            policy.train(args, reward=reward)
    logs = {w: _lines(tmp_path / f"writer-{w}.jsonl") for w in range(4)}
    written = [r for w in range(4) for r in logs[w] if r["event"] == "written"]
    assert sorted((r["step"], r["part"]) for r in written) == [(0, 0), (0, 1), (1, 0), (1, 1)]
    for r in written:  # the student as its own engine: its text is its own, to rounding
        assert r["engine_tokens"] == r["tokens"] and abs(r["engine_kl"]) < 1e-5 and r["engine_largest_gap"] < 1e-4
    group = policy.read_step(policy.step_file(folder, 0, 0), "cpu")[0][0]
    assert {"sampler_logprobs", "sampler_temperature", "engine_logprobs", "student_logprobs", "advantages"} <= set(group.fields)
    assert torch.allclose(group.fields["sampler_logprobs"], group.fields["engine_logprobs"], atol=1e-4)
    assert (group.teacher is not None) == (stage == "rl")
    records = policy.train(_args(files, tmp_path / "trainer.jsonl", stage, **run))
    ev = [r for r in records if r["event"] == "eval"]
    assert ev[-1]["step"] == 2 and ev[-1]["written_tokens"] == sum(r["tokens"] for r in written)
    assert policy.version_folder(folder, 2).exists()
    served.serve(side, engines=[engine], reload=reload)  # started again: the rounds are written; the end's version is served
    assert loaded == [0, 2] and served.held_file(folder, 2).exists()
    policy.train(_args(files, tmp_path / "writer-0b.jsonl", stage, write=True, served=True, writer=0, **run), reward=reward)
    evals = [r for r in _lines(tmp_path / "writer-0b.jsonl") if r["event"] == "eval"]
    assert [r["step"] for r in evals] == [0, 2] and all(abs(r["engine_kl"]) < 1e-5 for r in evals)


def test_an_engine_that_is_another_model_is_off_policy_and_the_scorer_says_how_far(files, tmp_path):
    """The negative control: the teacher as the engine. The rows are still the scorer's to read, and the step file is
    made, but the engine's log-probabilities are not the student's: the part's line shows the gap."""
    folder = tmp_path / "rollouts"
    student = ck.load(files["student"])[1]["digest"]
    run = dict(rollouts=str(folder), steps=1, refresh=1, writers=2, eval_prompts=1, eval_samples=1, max_new_tokens=16)
    policy._claim(folder, student, policy._written_under(_args(files, tmp_path / "c.jsonl", "opd", **run),
                                                         policy.read_prompts(files["prompts"])), None)
    teacher, manifest = ck.load(files["teacher"])
    with pytest.raises(TimeoutError):
        served.serve(_args(files, tmp_path / "s.jsonl", "opd", serve=True, **run),
                     engines=[KilnEngine(teacher.eval(), manifest["precision"])], reload=lambda *_: None)
    policy.train(_args(files, tmp_path / "w1.jsonl", "opd", write=True, served=True, writer=1, **run))
    line = next(r for r in _lines(tmp_path / "w1.jsonl") if r["event"] == "written")
    assert line["engine_abs_gap"] > 0.05 and line["engine_largest_gap"] > 0.5


def test_a_scorer_refuses_replies_written_for_another_part_or_version(files, tmp_path):
    prompts = policy.read_prompts(files["prompts"])
    replies = [served.Reply([3, 4, 2], [-1.0, -1.0, -0.5], True, False, "end") for _ in range(4)]
    path = served.replies_file(tmp_path, 0, 1)
    served.write_replies(path, [5, 9], 2, replies, {"version": 6, "step": 0, "part": 1})
    picks, back, record = served.read_replies(path)
    assert picks == [5, 9] and [r.tokens for r in back] == [[3, 4, 2]] * 4 and record["samples"] == 2
    batches = served.batches_of(prompts, picks, 2, back, "cpu")
    n = int(prompts.length[5])
    assert batches[0].input_ids.shape == (2, n + 2) and int(batches[0].loss_mask.sum()) == 6
    assert batches[0].labels[0, n - 1:].tolist() == [3, 4, 2]
    sampler = served.ServedSampler(path, expect={"version": 12, "step": 0, "part": 1}, wait_minutes=0.01)
    student = ck.load(files["student"])[0]
    with pytest.raises(ValueError, match="not this part's replies"):
        sampler(student, prompts, [5, 9], 2, 8, None, seed=0, precision="w2-h32-fp32", eos_token_id=[2], stop_loops=False)
    with pytest.raises(TimeoutError, match="served replies"):
        served.ServedSampler(served.replies_file(tmp_path, 1, 0), expect={}, wait_minutes=0.001)(
            student, prompts, [5], 2, 8, None, seed=0, precision="w2-h32-fp32", eos_token_id=[2], stop_loops=False)


def test_a_published_version_is_exported_as_the_folder_an_engine_loads(files, tmp_path):
    """A gathered folder (what the trainers publish) is exported as the engine's folder: Hugging Face's layout in
    bf16, loaded by transformers as an ordinary model whose log-probabilities are the student's to the bf16 rounding the
    report gives. Without --round bf16 a bf16 folder is refused: it would not hold the model checked."""
    from transformers import AutoModelForCausalLM

    model, manifest = ck.load(files["student"])
    state = {name: t.detach().clone() for name, t in model.state_dict().items()}
    gathered = tmp_path / "student-000006"
    distill.write_gathered(gathered, state, {"precision": manifest["precision"], "step": 6, "parent": manifest["lineage"]["parent"],
                                             "trainable": [], "sites": sorted(policy.w2.linears(model)), "config": model.config.to_dict(),
                                             "sign_latents": False, "rotation": None})
    with pytest.raises(ValueError, match="give --round bf16"):
        w2_export.plain(gathered, tmp_path / "x", serve="bf16")
    report = w2_export.plain(gathered, tmp_path / "engine", round_to="bf16", serve="bf16")
    assert report["plain_gap"] <= 1e-3 and report["rounded_gap"] < 0.1 and report["served_dtype"] == "bf16"
    loaded = AutoModelForCausalLM.from_pretrained(tmp_path / "engine", torch_dtype=torch.float32).eval()
    batch = w2_export.probes(model.config.vocab_size, "cpu")
    ours = loop.token_logprobs(model.eval(), batch, precision=w2_export.fp32_contract(manifest["precision"]))
    theirs = loop.token_logprobs(loaded, batch, precision="fp32")
    assert float((ours - theirs).abs().max()) == pytest.approx(report["rounded_gap"], rel=1e-3, abs=1e-5)
