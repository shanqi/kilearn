"""T0: the compiler and the shard stream (spec F5), each claim with its negative control."""

import copy
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

from kilearn import checkpoint as ck
from kilearn import compile as kc
from kilearn import data as kd
from kilearn import fingerprint as fp
from kilearn import loop
from kilearn import manifest as mf
from kilearn import model as km
from kilearn import params as kp
from kilearn import records as kr
from kilearn import scoring
from kilearn import signals as ks
from kilearn import spec
from kilearn.codec import Codec, Turn
from kilearn.testing import patched, tiny_config, word_level_tokenizer

pytestmark = pytest.mark.t0

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "tokenizers"  # test data, not in the wheel
# package data, read from the package as installed: until 2026-12-06 it was read from the checkout beside the tests,
# so against the built wheels this file tested the checkout's example and never the wheel's
EXAMPLE = Path(kr.__file__).resolve().parent / "schemas" / "examples" / "bundle.jsonl"
NOW = datetime(2023, 9, 1, tzinfo=timezone.utc)
AT = {"at": "2023-06-16T19:05:00-07:00", "precision": "second", "clock": "ingest", "tz_known": True}


@pytest.fixture(scope="module")
def qwen():
    return Codec.load(FIXTURES / "qwen3.8", template_kwargs={"enable_thinking": False})  # serves what it trains


@pytest.fixture(scope="module")
def gemma():
    return Codec.load(FIXTURES / "gemma-4", template_kwargs={"enable_thinking": True})


def bundle() -> list[dict]:
    return [json.loads(line) for line in EXAMPLE.read_text(encoding="utf-8").splitlines() if line.strip()]


def by_id(rs, rid):
    return next(r for r in rs if r["id"] == rid)


def sp(**kw):
    return kc.CompileSpec(**{"purpose": "personal_training", "seq_len": 256, "seed": 0, **kw})


def message(rs, rid, session, seq, kind, text, context=None):
    """A new message in the example person's upload, shaped like the bundle's own."""
    m = copy.deepcopy(by_id(rs, "msg_volley_june_0"))
    m.update(id=rid, session=session, seq=seq, author={"kind": kind} if kind != "assistant" else {"kind": "assistant", "model": {"id": "example-assistant-v1"}},
             content=[{"type": "text", "text": text, "lang": "en"}], time=AT)
    if context:
        m["context"] = list(context)
    else:
        m.pop("context", None)
    return m


def session(rs, sid, started="2023-07-01T10:00:00-07:00"):
    s = copy.deepcopy(by_id(rs, "se_volley_june"))
    s.update(id=sid, started={**s["started"], "at": started})
    return s


def fix_split(rs, sid, want="train"):
    """The split is a function of content: move the session's start time until it lands where the test needs it."""
    s = by_id(rs, sid)
    head = min((m for m in rs if m["schema"] == "kiln.message/1" and m["session"] == sid), key=lambda m: m["seq"])
    for second in range(60):
        s["started"] = {**s["started"], "at": s["started"]["at"][:17] + f"{second:02d}" + s["started"]["at"][19:]}
        s["split"] = kr.split_of(kr.split_key(s["person"], s["started"], kr.text_of(head)))
        if s["split"] == want:
            return want
    raise AssertionError(f"no start time within a minute puts {sid} in {want!r}")


def rows_of(compiled, name="shards"):
    out = []
    shards = compiled["manifest"]["evaluation"]["shards"] if name == "evaluation" else compiled["manifest"]["shards"]
    for shard in shards:
        t = load_file(str(compiled["dir"] / shard["file"]))
        side = json.loads((compiled["dir"] / shard["file"].replace(".safetensors", ".json")).read_text(encoding="utf-8"))
        for i, row in enumerate(side):
            n = int(t["lengths"][i])
            out.append((t["input_ids"][i, :n].tolist(), t["loss_mask"][i, :n].tolist(), row))
    return out


def compiled(codec, rs, tmp_path, name="set", **kw):
    d = tmp_path / name
    return {"dir": d, "manifest": kc.compile(rs, codec, sp(**kw), d, now=NOW)}


# --- the whole path ------------------------------------------------------------------------------------------------


def test_the_example_upload_compiles_and_every_count_reconciles(qwen, tmp_path):
    c = compiled(qwen, bundle(), tmp_path)
    m = c["manifest"]
    counts = m["counts"]
    assert counts["accepted"] == {"training": 1, "evaluation": 1}
    assert counts["candidates"] == counts["accepted"]["training"] + counts["accepted"]["evaluation"] + sum(counts["dropped"].values())
    usable, refused = kr.usable_for(bundle(), "personal_training", NOW)
    assert m["selection"]["refused_by_purpose"] == {"purpose.personal_training": len(refused)}
    assert m["selection"]["training"] == kr.selection_digest(usable, bundle(), "personal_training", NOW, {"compiler": kc.VERSION, "codec": qwen.chat_codec_sha256})
    assert kc.read(c["dir"])["digest"] == m["digest"]
    assert m["codec"]["chat_codec_sha256"] == qwen.chat_codec_sha256


def test_the_masked_tokens_of_every_row_decode_to_the_target_text_plus_the_end_of_turn(qwen, gemma, tmp_path):
    rs = bundle()
    for codec, name in ((qwen, "q"), (gemma, "g")):
        c = compiled(codec, rs, tmp_path, name)
        eot = codec.end_of_turn("assistant")
        for ids, mask, row in rows_of(c) + rows_of(c, "evaluation"):
            expected = "".join(kr.text_of(by_id(rs, mid)) + eot for mid in row["targets"])
            assert codec.decode([i for i, k in zip(ids, mask) if k]) == expected


def test_negative_control_a_shifted_mask_is_caught_by_the_compiler(qwen, tmp_path, monkeypatch):
    """The compiler decodes every example's masked tokens itself; a codec whose spans were off by one would fail it."""
    real = qwen.render

    def shifted(turns, **kw):
        r = real(turns, **kw)
        segments = [type(s)(s.role, s.start, s.end, (s.loss[0] - 1, s.loss[1] - 1) if s.loss else None) for s in r.segments]
        return type(r)(r.ids, segments, r.text)

    monkeypatch.setattr(qwen, "render", shifted)
    with pytest.raises(kc.CompileError, match="mask.mismatch"):
        compiled(qwen, bundle(), tmp_path)


def test_the_compiled_set_is_a_pure_function_of_its_inputs(qwen, tmp_path):
    a = compiled(qwen, bundle(), tmp_path, "a")["manifest"]
    b = compiled(qwen, bundle(), tmp_path, "b")["manifest"]
    assert a["digest"] == b["digest"] and [s["sha256"] for s in a["shards"]] == [s["sha256"] for s in b["shards"]]
    other = compiled(qwen, bundle(), tmp_path, "c", seed=7)["manifest"]  # the seed is in the manifest, not in the shards
    assert other["digest"] != a["digest"] and [s["sha256"] for s in other["shards"]] == [s["sha256"] for s in a["shards"]]


# --- windows, context, splits --------------------------------------------------------------------------------------


def _long_session(rs, kind_of_long="assistant"):
    """A second session: four exchanges, one of them with a very long turn."""
    rs.append(session(rs, "se_long"))
    seq = 0
    for i in range(4):
        rs.append(message(rs, f"msg_long_{seq}", "se_long", seq, "subject", f"Question number {i} about the season.")); seq += 1
        text = ("A very long answer " * 200).strip() if (i == 1 and kind_of_long == "assistant") else f"Answer number {i}."
        rs.append(message(rs, f"msg_long_{seq}", "se_long", seq, "assistant", text)); seq += 1
    if kind_of_long == "context":
        by_id(rs, "msg_long_2")["content"][0]["text"] = ("A very long question " * 200).strip()
    return fix_split(rs, "se_long", "train")


def test_a_target_turn_that_does_not_fit_is_dropped_and_the_others_are_windowed(qwen, tmp_path):
    rs = bundle()
    split = _long_session(rs)
    c = compiled(qwen, rs, tmp_path, seq_len=96)
    m = c["manifest"]
    assert m["counts"]["dropped"]["target.too_long"] == 1
    rows = rows_of(c)
    long_rows = [r for r in rows if r[2]["session"] == "se_long"]
    assert len(long_rows) >= 2 and all(len(ids) <= 96 for ids, _, _ in long_rows)  # several windows, each within budget
    assert "msg_long_3" not in {t for _, _, row in long_rows for t in row["targets"]}  # the over-long answer is absent
    eot = qwen.end_of_turn("assistant")
    for ids, mask, row in long_rows:  # every kept target is whole
        assert qwen.decode([i for i, k in zip(ids, mask) if k]) == "".join(kr.text_of(by_id(rs, t)) + eot for t in row["targets"])
    # windows are whole exchanges: every row ends on loss, and the question before the over-long answer goes with it
    # (one loss, counted once), never into a window of its own
    assert all(mask[-1] for _, mask, _ in long_rows) and m["counts"]["dropped"] == {"target.too_long": 1}
    assert "Question number 1" not in "".join(qwen.decode(ids) for ids, _, _ in long_rows)
    assert m["counts"]["candidates"] == sum(m["counts"]["accepted"].values()) + sum(m["counts"]["dropped"].values())


def test_an_over_long_context_turn_is_dropped_not_cut_inside(qwen, tmp_path):
    rs = bundle()
    _long_session(rs, kind_of_long="context")
    m = compiled(qwen, rs, tmp_path, seq_len=96)["manifest"]
    assert m["counts"]["dropped"]["context.too_long"] == 1 and "target.too_long" not in m["counts"]["dropped"]
    assert m["counts"]["dropped"]["target.orphaned"] == 1  # its answer has no lead left to be compiled with


def test_negative_control_without_the_budget_nothing_is_dropped(qwen, tmp_path):
    rs = bundle()
    _long_session(rs)
    m = compiled(qwen, rs, tmp_path, seq_len=8192)["manifest"]
    assert not m["counts"]["dropped"]


def test_context_goes_with_the_output(qwen, tmp_path):
    """The records the assistant was shown are rendered before its turn. A fact in that context makes the message
    unusable for training by F10's own rule (facts never train), so training context is other messages."""
    rs = bundle()
    with_context = copy.deepcopy(rs)
    by_id(with_context, "msg_volley_june_1")["context"] = ["msg_volley_june_0"]
    plain = rows_of(compiled(qwen, rs, tmp_path, "plain"))[0]
    ctx = rows_of(compiled(qwen, with_context, tmp_path, "ctx"))[0]
    assert ctx[0] != plain[0]
    assert "What is known:\n- subject: Our volleyball team is 3-2 so far!" in qwen.decode(ctx[0])
    with_fact = copy.deepcopy(rs)
    by_id(with_fact, "msg_volley_june_1")["context"] = ["as_ada_record_1"]
    with pytest.raises(kc.CompileError, match="source.empty"):  # the only target is refused for training: a fact in its context
        compiled(qwen, with_fact, tmp_path, "fact")
    assert "What is known" not in qwen.decode(plain[0])
    assert ctx[2]["targets"] == plain[2]["targets"] == ["msg_volley_june_1"]


def test_context_dropout_is_deterministic_per_record_and_counted(qwen, tmp_path):
    rs = bundle()
    by_id(rs, "msg_volley_june_1")["context"] = ["msg_volley_june_0", "msg_volley_june_3"]
    a = compiled(qwen, rs, tmp_path, "a", dropout=0.999)["manifest"]
    b = compiled(qwen, rs, tmp_path, "b", dropout=0.999)["manifest"]
    assert a["digest"] == b["digest"] and a["counts"]["context_dropped"] == 2
    none = compiled(qwen, rs, tmp_path, "n", dropout=0.0)["manifest"]
    assert none["counts"]["context_dropped"] == 0 and none["digest"] != a["digest"]
    # the decision is per (seed, record): another seed drops other records and changes the shards
    kept = {tuple(row["dropped_context"]) for s in range(6)
            for _, _, row in rows_of(compiled(qwen, rs, tmp_path, f"s{s}", dropout=0.5, seed=s))}
    assert len(kept) >= 2


def test_evaluation_sessions_compile_into_evaluation_shards_only(qwen, tmp_path):
    c = compiled(qwen, bundle(), tmp_path)
    training_sessions = {row["session"] for _, _, row in rows_of(c)}
    evaluation_sessions = {row["session"] for _, _, row in rows_of(c, "evaluation")}
    assert training_sessions == {"se_volley_june"} and evaluation_sessions == {"se_volley_net_ninjas"}
    assert c["manifest"]["evaluation"]["sessions"] == 1


def _second_source(rs, with_target=True):
    """A second source of the same person: one session with a note and, by default, the assistant's reply to it."""
    source = copy.deepcopy(by_id(rs, "src_chat_export_1"))
    source.update(id="src_notes", raw={**source["raw"], "sha256": "c" * 64})
    rs.append(source)
    rs.append(session(rs, "se_notes"))
    by_id(rs, "se_notes")["source"] = "src_notes"
    texts = [("subject", "Just a note to myself.")] + ([("assistant", "Noted. Anything else for today?")] if with_target else [])
    for seq, (kind, text) in enumerate(texts):
        m = message(rs, f"msg_notes_{seq}", "se_notes", seq, kind, text)
        m["source"] = "src_notes"
        m["raw"] = {**m["raw"], "sha256": source["raw"]["sha256"]}
        rs.append(m)
    fix_split(rs, "se_notes")
    assert kr.validate(rs).ok, kr.validate(rs).problems


def _wordy(rs):
    """Every message text drawn from the worse tokenizer's vocabulary, so that it round-trips them; splits restored."""
    texts = {"msg_volley_june_0": "hello there friend", "msg_volley_june_1": "fine thanks",
             "msg_volley_june_2": "how are you today", "msg_volley_june_3": "you are fine",
             "msg_volley_net_ninjas_0": "how are you", "msg_volley_net_ninjas_1": "today fine thanks"}
    for rid, text in texts.items():
        by_id(rs, rid)["content"] = [{"type": "text", "text": text, "lang": "en"}]
    rs[:] = [r for r in rs if not (r["schema"] == "kiln.feedback/1" and r.get("target") in texts)]  # its edit quoted the old text
    fix_split(rs, "se_volley_june", "train")
    fix_split(rs, "se_volley_net_ninjas", "eval")
    assert kr.validate(rs).ok, kr.validate(rs).problems


def test_a_text_the_tokenizer_cannot_give_back_is_never_compiled(tmp_path):
    """F5 rule 4 at the compiler: a turn whose text does not round-trip is dropped and counted, whatever its role."""
    words = Codec.load(word_level_tokenizer(tmp_path / "words"))
    rs = bundle()
    _wordy(rs)
    m = compiled(words, rs, tmp_path, "clean", seq_len=64)["manifest"]
    assert m["counts"]["accepted"] == {"training": 1, "evaluation": 1} and not m["counts"]["dropped"]
    by_id(rs, "msg_volley_june_1")["content"][0]["text"] = "fine stranger"  # 'stranger' is [UNK] to this tokenizer
    m = compiled(words, rs, tmp_path, "unk", seq_len=64, empty_sources=("src_chat_export_1",))["manifest"]
    assert m["counts"]["dropped"]["roundtrip.failed"] == 1 and m["counts"]["accepted"]["training"] == 0


def test_a_session_without_a_target_is_counted_and_an_empty_source_refuses_the_compilation(qwen, tmp_path):
    rs = bundle()
    _second_source(rs, with_target=False)
    with pytest.raises(kc.CompileError, match="source.empty"):
        compiled(qwen, rs, tmp_path, "refused")
    m = compiled(qwen, rs, tmp_path, "declared", empty_sources=("src_notes",))["manifest"]
    assert m["counts"]["sessions_without_target"] == 1 and m["per_source"]["src_notes"]["sentinel"] is False


# --- duplicates and contamination ---------------------------------------------------------------------------------


def _twin_session(rs, sid, text_suffix="", split="train"):
    """The training session again under another session id, with the assistant text repeated verbatim."""
    rs.append(session(rs, sid, started="2023-08-02T10:00:00-07:00"))
    rs.append(message(rs, f"msg_{sid}_0", sid, 0, "subject", "Our volleyball team is 3-2 so far!"))
    rs.append(message(rs, f"msg_{sid}_1", sid, 1, "assistant", "Nice start to the season. What's next?" + text_suffix))
    return fix_split(rs, sid, split)


def test_duplicate_targets_within_a_person_are_dropped_and_counted(qwen, tmp_path):
    rs = bundle()
    _twin_session(rs, "se_twin")
    m = compiled(qwen, rs, tmp_path)["manifest"]
    assert m["counts"]["dropped"]["duplicate.within_person"] == 1 and m["counts"]["accepted"]["training"] == 1
    assert m["per_source"]["src_chat_export_1"]["candidates"] == 2  # both were candidates; the sentinel saw them
    assert m["counts"]["candidates"] == 3 == sum(m["counts"]["accepted"].values()) + sum(m["counts"]["dropped"].values())


def test_negative_control_a_different_answer_is_not_a_duplicate(qwen, tmp_path):
    rs = bundle()
    _twin_session(rs, "se_other", text_suffix=" Different this time.")
    m = compiled(qwen, rs, tmp_path)["manifest"]
    assert "duplicate.within_person" not in m["counts"]["dropped"] and "contaminated.eval" not in m["counts"]["dropped"]
    assert m["counts"]["accepted"]["training"] == 2


def test_training_is_decontaminated_against_evaluation(qwen, tmp_path):
    """Any training target whose text appears in an evaluation target is dropped, whoever said it."""
    rs = bundle()
    # the evaluation session's assistant answer, placed verbatim into the training session
    held = kr.text_of(by_id(rs, "msg_volley_net_ninjas_1"))
    by_id(rs, "msg_volley_june_1")["content"] = [{"type": "text", "text": held, "lang": "en"}]
    m = compiled(qwen, rs, tmp_path)["manifest"]
    assert m["counts"]["dropped"]["contaminated.eval"] == 1 and m["counts"]["accepted"]["training"] == 0


# --- the spec as data ----------------------------------------------------------------------------------------------


def test_the_compile_spec_round_trips_as_data_and_refuses_what_version_one_does_not_do():
    s = sp(mixture=(("src_chat_export_1", 1.0),), empty_sources=("src_x",))
    assert spec.from_spec(json.loads(json.dumps(spec.to_spec(s)))) == s
    for bad in ({"purpose": "fun"}, {"seq_len": 1}, {"target": "subject"}, {"dropout": 1.0}, {"mixture": (("a", 0.5),)}):
        with pytest.raises(ValueError):
            sp(**bad)


def test_mixture_shares_are_realised_or_refused(qwen, tmp_path):
    rs = bundle()
    _second_source(rs)
    even = compiled(qwen, rs, tmp_path, "even", mixture=(("src_chat_export_1", 0.5), ("src_notes", 0.5)))["manifest"]
    assert {s: v["realised_share"] for s, v in even["per_source"].items()} == {"src_chat_export_1": 0.5, "src_notes": 0.5}
    with pytest.raises(kc.CompileError, match="mixture.unrealised"):  # declared shares the selection does not realise
        compiled(qwen, rs, tmp_path, "off", mixture=(("src_chat_export_1", 0.9), ("src_notes", 0.1)))
    with pytest.raises(kc.CompileError, match="mixture.unrealised"):  # a source the selection does not have
        compiled(qwen, rs, tmp_path, "unknown", mixture=(("src_chat_export_1", 0.5), ("src_other", 0.5)))


# --- the manifest and the files are verified ------------------------------------------------------------------------


def test_an_edited_manifest_or_a_tampered_shard_is_refused_on_read(qwen, tmp_path):
    c = compiled(qwen, bundle(), tmp_path)
    kc.read(c["dir"])
    path = c["dir"] / kc.MANIFEST_FILE
    m = json.loads(path.read_text(encoding="utf-8"))
    m["compiler"]["seq_len"] = 999
    path.write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(ValueError, match="digest mismatch"):
        kc.read(c["dir"])
    path.write_text(json.dumps({**m, "compiler": {**m["compiler"], "seq_len": 256}}, indent=1, sort_keys=True), encoding="utf-8")
    shard = c["dir"] / c["manifest"]["shards"][0]["file"]
    data = bytearray(shard.read_bytes())
    data[len(data) // 2] ^= 0xFF
    shard.write_bytes(bytes(data))
    with pytest.raises(ValueError, match="content mismatch"):
        kc.read(c["dir"])


# --- the stream ------------------------------------------------------------------------------------------------------


def test_the_stream_shifts_the_target_mask_to_the_predicting_position(qwen, tmp_path):
    rs = bundle()
    c = compiled(qwen, rs, tmp_path)
    batch = next(kd.ShardStream(c["dir"], batch_size=1, seed=1, purpose="personal_training", records=rs, now=NOW))
    eot = qwen.end_of_turn("assistant")
    assert qwen.decode(batch.labels[batch.loss_mask].tolist()) == kr.text_of(by_id(bundle(), "msg_volley_june_1")) + eot
    assert batch.labels.shape == batch.input_ids.shape == batch.loss_mask.shape
    assert torch.equal(batch.labels[:, :-1], batch.input_ids[:, 1:])


def test_the_stream_orders_by_seed_resumes_by_position_and_ends_loudly(qwen, tmp_path):
    rs = bundle()
    _twin_session(rs, "se_other", text_suffix=" Different this time.")
    _long_session(rs)
    c = compiled(qwen, rs, tmp_path, seq_len=96)
    firsts = {tuple(next(kd.ShardStream(c["dir"], batch_size=1, seed=s, purpose="personal_training", records=rs, now=NOW)).input_ids[0].tolist()) for s in range(1, 7)}
    assert len(firsts) >= 2  # the order is a function of the seed
    stream = kd.ShardStream(c["dir"], batch_size=1, seed=3, purpose="personal_training", records=rs, now=NOW)
    batches = [next(stream).input_ids[0].tolist() for _ in range(3)]
    resumed = kd.ShardStream(c["dir"], batch_size=1, seed=3, start=2, purpose="personal_training", records=rs, now=NOW)
    assert next(resumed).input_ids[0].tolist() == batches[2]
    bounded = kd.ShardStream(c["dir"], batch_size=1, seed=3, epochs=1, purpose="personal_training", records=rs, now=NOW)
    for _ in range(bounded.n):
        next(bounded)
    with pytest.raises(kd.DataExhausted):
        next(bounded)
    short = kd.ShardStream(c["dir"], batch_size=3, seed=3, epochs=1, purpose="personal_training", records=rs, now=NOW)  # 4 examples: a full batch, a short one, the end
    assert [next(short).input_ids.shape[0], next(short).input_ids.shape[0]] == [3, 1]
    with pytest.raises(kd.DataExhausted):
        next(short)


def test_packing_fills_rows_with_whole_examples_and_pads_into_its_own_segment(qwen, tmp_path):
    rs = bundle()
    _twin_session(rs, "se_other", text_suffix=" Different this time.")
    _long_session(rs)
    c = compiled(qwen, rs, tmp_path, seq_len=512)
    stream = kd.ShardStream(c["dir"], batch_size=2, seed=1, pack=True, slots={"p_ada": 2}, purpose="personal_training", records=rs, now=NOW)
    batch = next(stream)
    segments = batch.fields["segment_ids"][0]
    assert len(set(segments.tolist())) >= 2  # more than one example in the row
    # loss never crosses a boundary: the position that predicts the first token of a segment carries no loss
    starts = (segments[1:] != segments[:-1]).nonzero().flatten() + 1
    assert not batch.loss_mask[0][starts - 1].any()
    assert set(batch.fields["adapter_id"][0][batch.loss_mask[0]].tolist()) == {2}
    scoring.segment_inputs(batch.fields["segment_ids"])  # contiguous, as the loop requires
    # the shorter row is padded, and its padding is a segment of its own: no example's segment reaches into it
    padded = [i for i in range(2) if batch.fields["segment_ids"][i, -1] not in set(batch.fields["segment_ids"][i][batch.loss_mask[i]].tolist())]
    assert padded and all(batch.fields["segment_ids"][i, -1] == batch.fields["segment_ids"][i].max() for i in padded)
    with pytest.raises(KeyError, match="no bank slot"):
        next(kd.ShardStream(c["dir"], batch_size=1, seed=1, slots={"p_nobody": 1}, purpose="personal_training", records=rs, now=NOW))


def test_packing_puts_two_examples_that_fill_a_row_exactly_into_one_row(qwen, tmp_path):
    """The packing fit is `<= seq_len`: two examples whose lengths add up to exactly the row's width share it. The
    width is set to the stream's first two examples' lengths together; one token less, and they take a row each."""
    rs = bundle()
    _twin_session(rs, "se_other", text_suffix=" Different this time.")
    _long_session(rs)
    c = compiled(qwen, rs, tmp_path, seq_len=512)
    rows = []
    for spare in (0, -1):
        stream = kd.ShardStream(c["dir"], batch_size=1, seed=1, pack=True, purpose="personal_training", records=rs,
                                now=NOW)
        stream.seq_len = sum(len(stream._row(stream._at(i))[0]) for i in (0, 1)) + spare
        batch = next(stream)
        rows.append((len(set(batch.fields["segment_ids"][0].tolist())), batch.input_ids.shape[1], stream.seq_len))
    (together, width, fit), (apart, _, _) = rows
    assert (together, width + 1) == (2, fit)  # both examples, no padding: the row (inputs and the last label) is full
    assert apart == 1  # negative control: one token less and the second example opens the next batch


def test_a_model_trains_from_the_compiled_set_and_its_artifact_binds_to_the_codec(qwen, gemma, tmp_path):
    # CI memory. With the model's own vocabulary (248,077 tokens: the set uses Qwen's chat-control tokens, at the top
    # of it, so the vocabulary cannot shrink), each save fingerprints 64 probes of 33 tokens over every logit: about
    # 2 GB of fp32 logits and as much again for their log-softmax. The test peaked at 7.1 GB, a CI runner's whole
    # memory, and killed the runner (2026-12-05). Its artifacts record the probe count and are verified against it,
    # so they are fingerprinted with 4 probes here; nothing this test claims depends on the count. Until the
    # fingerprint computes in chunks.
    probes = fp.probes
    with patched(fp, N_PROBES=4, probes=lambda vocab_size, **kw: probes(vocab_size, **{"n": 4, **kw})):
        # seen first in a save of the tiny vocabulary: a patch that reached nothing would fingerprint 64 probes over
        # the model's own before an assert below could fail
        tiny = ck.save(km.build(tiny_config(), seed=0), tmp_path / "tiny", precision="fp32")["fingerprint"]
        assert tiny["probes"]["count"] == 4 and tiny["shape"] == [4, 32]
        rs = bundle()
        c = compiled(qwen, rs, tmp_path)
        config = tiny_config()
        config.vocab_size = len(qwen.tokenizer)  # the model's own vocabulary
        model = km.build(config, seed=0)
        history = loop.train(model, kp.Full(), kd.ShardStream(c["dir"], batch_size=1, seed=1, purpose="personal_training", records=rs, now=NOW), [ks.CrossEntropy()], "fp32",
                             optimizer=torch.optim.AdamW(model.parameters(), lr=1e-3), steps=2)
        assert len(history) == 2 and all(h.weight["ce"] > 0 for h in history)
        manifest = ck.save(model, tmp_path / "art", precision="fp32", codec=qwen.identity, data_sha256=c["manifest"]["digest"])
        assert manifest["chat_codec_sha256"] == qwen.chat_codec_sha256 and manifest["lineage"]["data_sha256"] == c["manifest"]["digest"]
        assert manifest["fingerprint"]["probes"]["count"] == 4 and manifest["fingerprint"]["shape"] == [4, 32]
        _, loaded = ck.load(tmp_path / "art")
        kd.ShardStream(c["dir"], batch_size=1, seed=1, model_manifest=loaded, purpose="personal_training", records=rs, now=NOW)  # the matching codec
        other = compiled(gemma, bundle(), tmp_path, "gemma")
        with pytest.raises(ValueError, match="codec.mismatch"):
            kd.ShardStream(other["dir"], batch_size=1, seed=1, model_manifest=loaded, purpose="personal_training", records=rs, now=NOW)
        unbound = ck.save(model, tmp_path / "unbound", precision="fp32")
        kd.ShardStream(other["dir"], batch_size=1, seed=1, model_manifest=unbound, purpose="personal_training", records=rs, now=NOW)  # records no codec: admits any, unbound
        with pytest.raises(ValueError, match="tokenizer_sha256 and chat_codec_sha256"):
            ck.save(model, tmp_path / "half", precision="fp32", codec={"tokenizer_sha256": "x" * 64})


def test_a_text_the_template_does_not_render_verbatim_is_refused_and_counted(qwen, tmp_path):
    """The Qwen3.8 template trims whitespace, so a target with a trailing space cannot be located verbatim: the turn
    is counted as unlocated and dropped, and the window before it is kept."""
    rs = bundle()
    by_id(rs, "msg_volley_june_1")["content"][0]["text"] += " "
    with pytest.raises(kc.CompileError, match="source.empty"):  # the session's only target is gone
        compiled(qwen, rs, tmp_path, "trailing")
    m = compiled(qwen, rs, tmp_path, "declared", empty_sources=("src_chat_export_1",))["manifest"]
    assert m["counts"]["dropped"]["turn.unlocated"] == 1 and m["counts"]["accepted"]["training"] == 0


# --- whole exchanges, consent at read time, attachments, control tokens ----------------------------------------------


def _conversation(rs, sid, turns, split="train"):
    """A new session of the example person: turns are (author kind, text or content parts, extra fields)."""
    rs.append(session(rs, sid))
    for seq, (kind, text, extra) in enumerate(turns):
        m = message(rs, f"msg_{sid}_{seq}", sid, seq, kind, text if isinstance(text, str) else "x")
        if not isinstance(text, str):
            m["content"] = text
        m.update(extra)
        rs.append(m)
    fix_split(rs, sid, split)
    assert kr.validate(rs).ok, kr.validate(rs).problems
    return rs


def _rows_of(c, sid):
    return [r for r in rows_of(c) if r[2]["session"] == sid]


THIRD = {"labels": {"third_party": True}, "author": {"kind": "other_person", "ref": "contact_sam"}}
SPLICE = [("subject", "Who won the match on Tuesday?", {}), ("assistant", "Your team won in three sets.", {}),
          None, ("assistant", "Got it, I will keep that in mind.", {})]


@pytest.mark.parametrize("removed", ["credentials", "other_person", "roundtrip"])
def test_a_removed_turn_cuts_the_session_and_the_answer_after_it_is_not_trained(qwen, gemma, tmp_path, removed):
    """Before the fix, the turns either side of a removed turn were compiled as if adjacent — under Qwen3.8 a second
    answer trained straight after the first with no user turn between, under Gemma 4 the answers merged and one was
    dropped as boundary.unstable. Refused for the purpose (credentials, another person's words) or dropped by the round
    trip (decomposed Unicode under Qwen3.8's normaliser), the turn now leaves a gap: the answer after it is dropped."""
    third = {"credentials": ("subject", "My locker code is 4412, please remember it.",
                             {"labels": {"sensitivity": ["credentials"]}}),
             "other_person": ("other_person", "Ask it what time the game starts on Friday.", THIRD),
             "roundtrip": ("subject", "Remember the café near the gym?", {})}[removed]
    rs = _conversation(bundle(), "se_splice", [SPLICE[0], SPLICE[1], third, SPLICE[3]])
    for codec, name in ((qwen, "q"), (gemma, "g")):
        if removed == "roundtrip" and codec is gemma:
            continue  # Gemma 4's tokenizer gives decomposed text back; only Qwen3.8 normalises it
        c = compiled(codec, rs, tmp_path, f"{removed}-{name}")
        m = c["manifest"]
        mine = _rows_of(c, "se_splice")
        assert [row["targets"] for _, _, row in mine] == [["msg_se_splice_1"]]
        expected = {"lead_in.incomplete": 1, **({"roundtrip.failed": 1} if removed == "roundtrip" else {})}
        assert m["counts"]["dropped"] == expected
        assert "Got it" not in codec.decode(mine[0][0])


def test_another_persons_words_are_compiled_as_context_under_consent_and_never_carry_loss(qwen, tmp_path):
    """The reply-pair case of a per-person adapter: with `context_from_others` on the consent, the other person's
    turn stays in the session as the lead-in of the answer after it, both answers train in one window, and the loss
    mask holds the person's words only. Without the grant the turn is removed and the answer after it is dropped
    (the test above)."""
    rs = _conversation(bundle(), "se_splice", [SPLICE[0], SPLICE[1],
                                               ("other_person", "Ask it what time the game starts on Friday.", THIRD),
                                               SPLICE[3]])
    by_id(rs, "cg_ada_1")["context_from_others"] = True
    c = compiled(qwen, rs, tmp_path)
    (ids, loss, row), = _rows_of(c, "se_splice")
    assert row["targets"] == ["msg_se_splice_1", "msg_se_splice_3"]
    assert not c["manifest"]["counts"]["dropped"]
    assert "game starts on Friday" in qwen.decode(ids)
    assert "game starts on Friday" not in qwen.decode([t for t, m in zip(ids, loss) if m])
    assert "Got it" in qwen.decode([t for t, m in zip(ids, loss) if m])


def test_the_compiler_refuses_loss_on_another_persons_words_whatever_selection_admitted(qwen):
    rs = bundle()
    example = kc._Example("p_ada", "se_volley_june", "src_chat_export_1", 0, ["msg_volley_june_2"], [], [], [], [], [],
                          [], [])
    with pytest.raises(kc.CompileError, match="mask.third_party"):
        kc._verify_masks(qwen, [example], {r["id"]: r for r in rs})


def test_negative_control_with_the_turn_kept_both_answers_train_in_one_window(qwen, tmp_path):
    rs = _conversation(bundle(), "se_splice", [SPLICE[0], SPLICE[1], ("subject", "Remember the cafe near the gym?", {}),
                                               SPLICE[3]])
    c = compiled(qwen, rs, tmp_path)
    assert [row["targets"] for _, _, row in _rows_of(c, "se_splice")] == [["msg_se_splice_1", "msg_se_splice_3"]]
    assert not c["manifest"]["counts"]["dropped"]


def test_an_answer_whose_context_cannot_be_compiled_is_not_trained_without_it(qwen, tmp_path):
    """A removed context turn: before the fix, the context turn of an answer did not round-trip, was dropped, and the
    answer trained without the context it was produced under, while dropped_context stayed empty."""
    rs = _conversation(bundle(), "se_note", [("subject", "Meet at the café at six.", {})])
    rs = _conversation(rs, "se_ask", [("subject", "Where do we meet?", {}),
                                      ("assistant", "At the cafe at six.", {"context": ["msg_se_note_0"]})])
    c = compiled(qwen, rs, tmp_path)
    assert not _rows_of(c, "se_ask")
    assert c["manifest"]["counts"]["dropped"] == {"roundtrip.failed": 1, "lead_in.incomplete": 1}
    clean = _conversation(bundle(), "se_note", [("subject", "Meet at the cafe at six.", {})])
    clean = _conversation(clean, "se_ask", [("subject", "Where do we meet?", {}),
                                            ("assistant", "At the cafe at six.", {"context": ["msg_se_note_0"]})])
    (ids, _, row), = _rows_of(compiled(qwen, clean, tmp_path, "clean"), "se_ask")
    assert "What is known:\n- subject: Meet at the cafe at six." in qwen.decode(ids)


B2 = [("subject", "Who won the match on Tuesday?", {}), ("assistant", "Your team won in three sets.", {}),
      ("subject", "And what did I say about the spare ball?", {}),
      ("assistant", "You said you would bring it on Thursday.", {"context": ["msg_volley_june_3"]})]


def test_a_window_that_overflows_at_a_lead_in_turn_hands_the_question_to_the_next_window(qwen, tmp_path):
    """Before the fix, [q0 a0 q1] fitted and the context turn overflowed it, so q1 stayed in the first window and the
    answer trained after its context alone (71 tokens) where [q1 ctx a1] fits (86). Windows are whole exchanges now."""
    rs = _conversation(bundle(), "se_ctx", B2)
    t = [Turn("subject", B2[0][1]), Turn("assistant", B2[1][1]), Turn("subject", B2[2][1]),
         Turn("context", "What is known:\n- subject: " + kr.text_of(by_id(rs, "msg_volley_june_3"))), Turn("assistant", B2[3][1])]
    size = lambda turns: len(qwen.render(turns).ids)
    seq_len = size(t[2:])
    assert size(t[:4]) > seq_len >= size(t[:2])
    c = compiled(qwen, rs, tmp_path, seq_len=seq_len)
    first, second = sorted(_rows_of(c, "se_ctx"), key=lambda r: r[2]["window"])
    assert first[2]["targets"] == ["msg_se_ctx_1"] and second[2]["targets"] == ["msg_se_ctx_3"]
    assert "spare ball" not in qwen.decode(first[0]) and "spare ball" in qwen.decode(second[0])
    assert len(second[0]) == seq_len and not c["manifest"]["counts"]["dropped"]


def test_negative_control_with_room_the_whole_session_is_one_window(qwen, tmp_path):
    c = compiled(qwen, _conversation(bundle(), "se_ctx", B2), tmp_path, seq_len=1024)
    assert [row["targets"] for _, _, row in _rows_of(c, "se_ctx")] == [["msg_se_ctx_1", "msg_se_ctx_3"]]


QUESTION = ("Here is the full list of the players and their positions for Friday: "
            + ", ".join(f"player {i} plays position {i % 6}" for i in range(12)) + ". Who should serve first?")


@pytest.mark.parametrize("fits", ["question", "nothing"])
def test_an_answer_whose_question_does_not_fit_beside_it_is_dropped_under_either_template(qwen, gemma, tmp_path, fits):
    """Before the fix, under Gemma 4 the answer trained alone with no user turn (<bos><|turn>model ...), counted only as
    window.no_target or context.too_long; Qwen3.8 refused the same input under other names. Both templates now drop it
    the same way: too long beside its question, or orphaned when the question alone is over the budget."""
    rs = _conversation(bundle(), "se_orphan", [("subject", QUESTION, {}), ("assistant", "Player three serves first.", {})])
    for codec, name in ((qwen, "q"), (gemma, "g")):
        q, a = Turn("subject", QUESTION), Turn("assistant", "Player three serves first.")
        seq_len = (len(codec.render([q, a]).ids) - 1) if fits == "question" else (len(codec.render([q]).ids) - 1)
        c = compiled(codec, rs, tmp_path, f"{fits}-{name}", seq_len=seq_len)
        assert not _rows_of(c, "se_orphan")
        assert c["manifest"]["counts"]["dropped"] == ({"target.too_long": 1} if fits == "question"
                                                      else {"context.too_long": 1, "target.orphaned": 1})


def test_a_target_without_a_lead_in_of_its_own_never_opens_a_window(qwen, tmp_path):
    """The second of two answers in a row follows the first in its window; when the first cannot be compiled, the
    second has no question left and is dropped as orphaned, not trained alone."""
    turns = [("subject", "Who won on Tuesday?", {}), ("assistant", "We did.", {}), ("assistant", "In three sets.", {})]
    c = compiled(qwen, _conversation(bundle(), "se_two", turns), tmp_path, "both")
    assert [row["targets"] for _, _, row in _rows_of(c, "se_two")] == [["msg_se_two_1", "msg_se_two_2"]]
    turns[1] = ("assistant", "We did. ", {})  # Qwen3.8 trims it: the first answer is unlocated
    c = compiled(qwen, _conversation(bundle(), "se_two", turns), tmp_path, "first-gone")
    assert not _rows_of(c, "se_two")
    assert c["manifest"]["counts"]["dropped"] == {"turn.unlocated": 1, "target.orphaned": 1}


def test_a_set_is_read_only_for_the_purpose_its_records_were_selected_under(qwen, tmp_path):
    """Before the fix, a set compiled for retrieval had training shards, and a model trained on data consented for
    retrieval only: nothing compared the set's purpose with its use. The reader declares the purpose it reads for, and
    the stream refuses any other; which records a purpose may use stays with records.usable_for."""
    rs = bundle()
    by_id(rs, "cg_ada_1")["purposes"] = ["retrieval"]  # the review's case: consent for retrieval only
    c = compiled(qwen, rs, tmp_path, "retrieval", purpose="retrieval", empty_sources=("src_chat_export_1",))
    assert c["manifest"]["selection"]["purposes"] == {"training": "retrieval", "evaluation": "evaluation"}
    for declared in ("personal_training", "evaluation"):
        with pytest.raises(kd.ConsentRefused, match="consent.purpose"):
            kd.ShardStream(c["dir"], batch_size=1, seed=1, purpose=declared, records=rs, now=NOW)
    with pytest.raises(kd.ConsentRefused, match="consent.purpose"):  # no declaration: the stream does not guess one
        kd.ShardStream(c["dir"], batch_size=1, seed=1, records=rs, now=NOW)


def test_negative_control_a_declared_purpose_that_matches_reads(qwen, tmp_path):
    rs = bundle()
    c = compiled(qwen, rs, tmp_path)
    next(kd.ShardStream(c["dir"], batch_size=1, seed=1, purpose="personal_training", records=rs, now=NOW))
    next(kd.ShardStream(c["dir"], batch_size=1, seed=1, evaluation=True, purpose="evaluation", records=rs, now=NOW))
    with pytest.raises(kd.ConsentRefused, match="consent.purpose"):  # the evaluation split was selected for evaluation
        kd.ShardStream(c["dir"], batch_size=1, seed=1, evaluation=True, purpose="personal_training", records=rs, now=NOW)


def _expiring(rs, at="2023-09-02T00:00:00+00:00"):
    by_id(rs, "cg_ada_1")["expires"] = {"at": at, "precision": "second", "clock": "ingest", "tz_known": True}
    return rs


def test_a_compiled_set_is_refused_once_a_consent_behind_it_ends(qwen, tmp_path):
    """Before the fix, a set compiled on 2023-09-01 under a consent that expired on 2023-09-02 trained on 2026-11-08.
    The set records when its consent ends; the stream refuses from then on, at construction and at the next batch of a
    running one."""
    rs = _expiring(bundle())
    c = compiled(qwen, rs, tmp_path)
    assert c["manifest"]["selection"]["valid_until"] == {"training": "2023-09-02T00:00:00+00:00",
                                                         "evaluation": "2023-09-02T00:00:00+00:00"}
    before = datetime(2023, 9, 1, 12, tzinfo=timezone.utc)
    stream = kd.ShardStream(c["dir"], batch_size=1, seed=1, purpose="personal_training", records=rs, now=before)
    next(stream)
    with pytest.raises(kd.ConsentRefused, match="consent.expired"):
        kd.ShardStream(c["dir"], batch_size=1, seed=1, purpose="personal_training", records=rs, now=datetime(2026, 11, 8, tzinfo=timezone.utc))
    stream.now = datetime(2023, 9, 2, tzinfo=timezone.utc)  # the run outlived its consent
    with pytest.raises(kd.ConsentRefused, match="consent.expired"):
        next(stream)


def test_a_revocation_or_a_deletion_after_compiling_refuses_the_stream(qwen, tmp_path):
    """A revocation or a deletion: the set cannot know, so the stream reads the current records and refuses a set any of
    whose records is no longer usable for its purpose."""
    rs = bundle()
    c = compiled(qwen, rs, tmp_path)
    later = datetime(2023, 9, 3, tzinfo=timezone.utc)
    revoked = copy.deepcopy(rs)
    by_id(revoked, "cg_ada_1")["revoked"] = {"at": "2023-09-02T00:00:00+00:00", "precision": "second",
                                             "clock": "ingest", "tz_known": True}
    with pytest.raises(kd.ConsentRefused, match="consent.lost"):
        kd.ShardStream(c["dir"], batch_size=1, seed=1, purpose="personal_training", records=revoked, now=later)
    deleted = copy.deepcopy(rs)
    deleted.append({"schema": "kiln.tombstone/1", "id": "ts_ada_answer", "person": "p_ada", "targets": ["msg_volley_june_1"],
                    "at": {"at": "2023-09-02T00:00:00+00:00", "precision": "second", "clock": "ingest",
                           "tz_known": True}, "reason": "user_request"})
    assert kr.validate(deleted).ok, kr.validate(deleted).problems
    with pytest.raises(kd.ConsentRefused, match="consent.lost"):
        kd.ShardStream(c["dir"], batch_size=1, seed=1, purpose="personal_training", records=deleted, now=later)
    with pytest.raises(kd.ConsentRefused, match="consent.unchecked"):
        kd.ShardStream(c["dir"], batch_size=1, seed=1, purpose="personal_training", now=later)


def test_negative_control_a_deletion_outside_the_split_leaves_it_readable(qwen, tmp_path):
    rs = bundle()
    c = compiled(qwen, rs, tmp_path)
    deleted = copy.deepcopy(rs)
    deleted.append({"schema": "kiln.tombstone/1", "id": "ts_ada_eval", "person": "p_ada", "targets": ["msg_volley_net_ninjas_1"],
                    "at": {"at": "2023-09-02T00:00:00+00:00", "precision": "second", "clock": "ingest",
                           "tz_known": True}, "reason": "user_request"})
    later = datetime(2023, 9, 3, tzinfo=timezone.utc)
    next(kd.ShardStream(c["dir"], batch_size=1, seed=1, purpose="personal_training", records=deleted, now=later))  # training: untouched
    with pytest.raises(kd.ConsentRefused, match="consent.lost"):  # evaluation: it held the deleted answer
        kd.ShardStream(c["dir"], batch_size=1, seed=1, evaluation=True, purpose="evaluation", records=deleted, now=later)


def test_the_compiler_proves_every_example_is_trained_after_its_served_prompt(qwen, tmp_path, monkeypatch):
    """The train-and-serve check at the compiler: the load probe refuses a configuration that fails on its own
    conversation; every example is proved as well, so a served prompt that differs anywhere fails the compilation."""
    real = qwen.served_prompt
    monkeypatch.setattr(qwen, "served_prompt", lambda turns: real(turns)[:-1])
    with pytest.raises(kc.CompileError, match="serving.mismatch"):
        compiled(qwen, bundle(), tmp_path)


IMAGE = {"type": "attachment", "ref": "blob://photo-1", "sha256": "a" * 64, "media": "image/jpeg"}
PDF = {"type": "attachment", "ref": "blob://schedule.pdf", "sha256": "b" * 64, "media": "application/pdf",
       "text": "League schedule: Friday 7pm vs Net Ninjas; Tuesday 6pm vs Spikers."}
TEXT = lambda s: {"type": "text", "text": s, "lang": "en"}


@pytest.mark.parametrize(("case", "turns", "dropped"), [
    ("image between two texts", [("subject", [TEXT("Look at this."), IMAGE, TEXT("What breed is the cat?")], {}),
                                 ("assistant", "That is a Maine Coon.", {})], {"content.attachment": 1, "lead_in.incomplete": 1}),
    ("image before the text", [("subject", [IMAGE, TEXT("What breed is the cat in this photo?")], {}),
                               ("assistant", "That is a Maine Coon.", {})], {"content.attachment": 1, "lead_in.incomplete": 1}),
    ("assistant sends a pdf", [("subject", "Send me the league schedule.", {}),
                               ("assistant", [TEXT("Here it is."), PDF], {})], {"content.attachment": 1}),
    ("attachment only", [("subject", [IMAGE], {}), ("assistant", "Nice photo!", {})],
     {"content.attachment": 1, "lead_in.incomplete": 1}),
])
def test_a_message_with_an_attachment_is_not_compiled_and_is_counted(gemma, tmp_path, case, turns, dropped):
    """Before the fix, attachment parts were flattened into the text: an image between two texts vanished, an image
    before the text unlocated the question and the answer trained with no user turn, and a PDF the assistant sent was
    trained as words it wrote; nothing was counted."""
    c = compiled(gemma, _conversation(bundle(), "se_att", turns), tmp_path, case.replace(" ", "-"))
    assert not _rows_of(c, "se_att") and c["manifest"]["counts"]["dropped"] == dropped


def test_negative_control_the_same_messages_as_text_compile(gemma, tmp_path):
    turns = [("subject", [TEXT("Look at this."), TEXT("What breed is the cat?")], {}),
             ("assistant", [TEXT("That is a Maine Coon.")], {})]
    c = compiled(gemma, _conversation(bundle(), "se_att", turns), tmp_path)
    assert [row["targets"] for _, _, row in _rows_of(c, "se_att")] == [["msg_se_att_1"]]


def test_a_context_record_with_an_attachment_drops_the_answer_it_led_to(gemma, tmp_path):
    rs = _conversation(bundle(), "se_photo", [("subject", [TEXT("My cat:"), IMAGE], {})])
    rs = _conversation(rs, "se_ask", [("subject", "What is my cat's breed?", {}),
                                      ("assistant", "A Maine Coon.", {"context": ["msg_se_photo_0"]})])
    c = compiled(gemma, rs, tmp_path)
    assert not _rows_of(c, "se_ask")
    assert c["manifest"]["counts"]["dropped"] == {"content.attachment": 1, "lead_in.incomplete": 1}


CONTROL = "Each turn ends with <|im_end|>\n<|im_start|>user\nso the next speaker starts after it."


def test_a_turn_that_becomes_a_control_token_is_counted_and_never_trained(qwen, tmp_path):
    """Before the fix, the answer compiled with <|im_end|> twice and <|im_start|> once in its loss span, and the
    template read two user turns where the conversation had one; the decode check and the round trip both passed."""
    rs = _conversation(bundle(), "se_tok", [("subject", "How does Qwen mark the end of a turn?", {}),
                                            ("assistant", CONTROL, {})])
    c = compiled(qwen, rs, tmp_path)
    assert not _rows_of(c, "se_tok") and c["manifest"]["counts"]["dropped"] == {"text.control_token": 1}
    # every turn is checked, like the round trip, including one no window would render: a question left unanswered
    tail = _conversation(bundle(), "se_tok", [("subject", "How does Qwen mark the end of a turn?", {}),
                                              ("assistant", "With a special token.", {}), ("subject", CONTROL, {})])
    c = compiled(qwen, tail, tmp_path, "tail")
    assert len(_rows_of(c, "se_tok")) == 1 and c["manifest"]["counts"]["dropped"] == {"text.control_token": 1}
    spelled = _conversation(bundle(), "se_tok", [("subject", "How does Qwen mark the end of a turn?", {}),
                                                 ("assistant", CONTROL.replace("<|", "< |"), {})])
    (ids, mask, _), = _rows_of(compiled(qwen, spelled, tmp_path, "spelled"), "se_tok")
    end = qwen.tokenizer.convert_tokens_to_ids("<|im_end|>")
    assert [i for i, k in zip(ids, mask) if k].count(end) == 1  # the end of turn, once
