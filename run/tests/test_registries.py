"""T0: what a project plugs into kilearn-run: its site (`kilearn_run.site`), schema aliases (`data.compiled`), read checks
(`data.checks`), tasks and connectors (`sources`), and signal kinds the runner refuses. Each registry refuses a
second meaning for one name, and each hook is shown acting (and, as the negative control, absent)."""

from __future__ import annotations

import functools
import json
import pickle

import pytest

from kilearn_run import site, sources
from kilearn_run import recipe as rc
from kilearn_run.data import checks, compiled
from kilearn_run.data.compiled import DatasetError, Example
from kilearn_run.hashing import sha256_json
from kilearn_run.testing import isolated_signal_kinds, isolated_site

pytestmark = pytest.mark.t0


@pytest.fixture
def no_site():
    with isolated_site():
        yield


def _admit(model, precision, *, policy, records):
    return {"policy": policy, "records": None if records is None else str(records)}


def test_a_site_gives_its_environment_and_admission_and_without_one_kilearn_runs_own(no_site, tmp_path):
    assert site.current() is None
    own = site.admit_for("experimental", tmp_path)  # kilearn-run's own admission, with the policy and folder given
    assert own.func is site._admit and own.keywords == {"policy": "experimental", "records": tmp_path}
    assert pickle.loads(pickle.dumps(own)).keywords == own.keywords  # it reaches replicas
    assert site.admit_for("strict").keywords == {"policy": "strict", "records": None}
    plain = site.environment()
    assert "kilearn_commit" in plain and set(plain["code_from"]) == {"kilearn", "kilearn_run"}  # kilearn's code, no project's
    ours = site.Site(name="a-project", environment=lambda: {"a_project_commit": "abc"},
                     admission=lambda policy, records: functools.partial(_admit, policy=policy, records=records))
    site.register(ours)
    assert site.environment() == {"a_project_commit": "abc"}
    admit = site.admit_for("experimental", tmp_path)
    assert admit.func is _admit  # with a site registered, the site's admission decides
    assert admit(None, "fp32") == {"policy": "experimental", "records": str(tmp_path)}
    assert pickle.loads(pickle.dumps(admit))(None, "bf16")["policy"] == "experimental"  # it reaches replicas
    assert site.admit_for("strict")(None, "fp32")["records"] is None  # the project's own folder
    with pytest.raises(ValueError, match="runs for a-project"):
        site.register(site.Site(name="another"))
    with pytest.raises(TypeError, match="takes a Site"):
        site.register({"name": "a-project"})


def test_a_site_registered_inside_the_seam_is_gone_after_it(site_of_the_tests):
    """`isolated_site()` starts its block with no site, so the block may register another project's, which `register`
    refuses outside it. After the block the registry is the same list, holding what it held, so whatever holds the
    list (a module of a split site, here `registry`) reads the block's site in the block and the one before after it.
    A block entered with none leaves none; a block that raises puts the site back too."""
    registry = site._SITE
    assert registry == [site_of_the_tests] and registry[0] is site.current()
    with pytest.raises(ValueError, match="runs for kilearn-run-tests"):
        site.register(site.Site(name="another"))  # outside the seam, another project's is refused
    with isolated_site():
        assert site.current() is None and site._SITE is registry and registry == []
        with isolated_site():
            site.register(site.Site(name="a-third"))
            assert site.current().name == "a-third"
        assert site.current() is None  # entered with none, left with none
        site.register(site.Site(name="another"))
        assert site.current().name == "another" and registry == [site.current()]
    assert site._SITE is registry and registry == [site_of_the_tests] and registry[0] is site_of_the_tests
    with pytest.raises(RuntimeError, match="the block fails"), isolated_site():
        site.register(site.Site(name="another"))
        raise RuntimeError("the block fails")
    assert site._SITE is registry and registry == [site_of_the_tests] and site.current() is site_of_the_tests


@pytest.fixture
def bundled_hold_none(tmp_path):
    """kilearn's package with no support record for the tiny architecture, as for an architecture it does not ship."""
    from kilearn.testing import kilearn_records

    (tmp_path / "bundled").mkdir()
    with kilearn_records(tmp_path / "bundled"):
        yield


def _tiny_recipe(tmp_path, word_tokenizer, tiny_base, admission: str):
    """Two steps of the copy task on the tiny model, under `admission`."""
    from kilearn.codec import Codec

    from kilearn_run import testing
    from kilearn_run.data import chat

    if not (tmp_path / "set").exists():
        chat.compile(testing.copy_task(16, "train", 1) + testing.copy_task(4, "test", 2), Codec.load(word_tokenizer),
                     chat.ChatSpec(seq_len=32, max_drop_rate=0.0), tmp_path / "set", source={"kind": "copy-task"})
    return rc.from_dict(testing.variant(base=str(tiny_base), data=str(tmp_path / "set"), steps=2, controls=[],
                                        admission=admission, schedule__warmup_steps=1, eval__every=2,
                                        checkpoint__every=2))


def _refusing_site_admission(policy, records):
    return functools.partial(_refuse, policy=policy)


def _refuse(model, precision, *, policy):
    from kilearn import onboard

    raise onboard.NotOnboarded(f"a-project refuses {precision} under {policy}")


def test_without_a_site_a_run_is_admitted_through_its_records_folder_and_under_its_policy(
        no_site, bundled_hold_none, tmp_path, word_tokenizer, tiny_base, tiny_records):
    """With no site, a run admits through kilearn-run's own admission (`kilearn_run.hub.admission.admit`): the records
    folder the runner is given admits a run that kilearn's package refuses, a non-strict policy records the refusal and
    trains, and the run's manifest says which admission applied. Before, both were ignored and kilearn's bundled
    records admitted strictly. With a site registered, the site's admission still decides."""
    from kilearn import onboard

    from kilearn_run.run.runner import Runner

    strict = _tiny_recipe(tmp_path, word_tokenizer, tiny_base, "strict")
    with pytest.raises(onboard.NotOnboarded, match="no support record"):  # the negative control
        Runner(strict, tmp_path / "runs", name="bundled").run()
    given = Runner(strict, tmp_path / "runs", name="given", records_dir=tiny_records).run().manifest["admission"]
    assert given["by"] == "kilearn_run.hub.admission" and given["policy"] == "strict" and given["admitted"] is True
    assert given["records"] == "records_dir" and given["directory"] == str(tiny_records)
    experimental = _tiny_recipe(tmp_path, word_tokenizer, tiny_base, "experimental")
    folder = Runner(experimental, tmp_path / "runs", name="experimental").run()
    recorded = folder.manifest["admission"]
    assert recorded["by"] == "kilearn_run.hub.admission" and recorded["policy"] == "experimental"
    assert recorded["admitted"] is False and "no support record" in recorded["refused"][0]
    assert folder.metrics()[-1]["step"] == 1  # it trained
    site.register(site.Site(name="a-project", admission=_refusing_site_admission))
    with pytest.raises(onboard.NotOnboarded, match="a-project refuses fp32 under strict"):
        Runner(strict, tmp_path / "runs", name="site", records_dir=tiny_records).run()


def _example(n: int, split: str) -> Example:
    return Example(ids=(1, 2, 3 + n), target_mask=(False, True, True), meta={"id": f"{split}-{n}", "split": split})


def _write(tmp_path, name="set"):
    return compiled.write(tmp_path / name, splits={"train": [_example(i, "train") for i in range(3)]},
                          codec={"tokenizer_sha256": "t", "chat_codec_sha256": "c"}, source={"kind": "copy"},
                          compiler={"version": "test/1"}, counts={"kept": 3}, location={"tokenizer": "/tok"})


@pytest.fixture
def aliases():
    held = dict(compiled.ALIASES)
    yield
    compiled.ALIASES.clear()
    compiled.ALIASES.update(held)


def test_a_set_written_under_an_alias_is_read_with_its_own_digest_rule_and_paths(tmp_path, aliases):
    """A set is written as kiln.dataset/1. Rewritten under an old name with its paths in the codec and inside the
    digest, it is refused until that name is registered (the negative control), then read and verified, its paths
    found where it kept them and left out of the codec a set built from it records."""
    native = _write(tmp_path)
    assert native["schema"] == compiled.SCHEMA == "kiln.dataset/1" and compiled.read(tmp_path / "set") == native
    path = tmp_path / "set" / compiled.MANIFEST
    old = json.loads(path.read_text())
    old.pop("digest")
    old["schema"], old["codec"]["directory"] = "old.dataset/1", old.pop(compiled.LOCATION)["tokenizer"]
    old["digest"] = sha256_json(old)  # its paths inside the digest
    path.write_text(json.dumps(old))
    with pytest.raises(DatasetError, match="unsupported schema 'old.dataset/1'"):
        compiled.read(tmp_path / "set")
    compiled.register_alias("old.dataset/1", leaves_out=(),
                            location=lambda m: {"tokenizer": m["codec"]["directory"]}, codec_paths=("directory",),
                            by="a-project")
    assert compiled.read(tmp_path / "set")["digest"] == old["digest"]
    assert compiled.location_of(old) == {"tokenizer": "/tok"} and compiled.location_of(native) == {"tokenizer": "/tok"}
    assert compiled.codec_of(old) == native["codec"]
    old["codec"]["directory"] = "/elsewhere"  # a path in its digest is a change to the set
    path.write_text(json.dumps(old))
    with pytest.raises(DatasetError, match="dataset.digest"):
        compiled.read(tmp_path / "set")
    compiled.register_alias("old.dataset/1", leaves_out=(), location=compiled.ALIASES["old.dataset/1"].location,
                            codec_paths=("directory",), by="a-project")  # the same again
    with pytest.raises(ValueError, match="already registered by a-project"):
        compiled.register_alias("old.dataset/1", by="another")
    with pytest.raises(ValueError, match="another schema name"):
        compiled.register_alias(compiled.SCHEMA, by="a-project")


@pytest.mark.parametrize("schema", [["kiln.dataset/1"], {"name": "kiln.dataset/1"}, 1, None])
def test_a_manifest_whose_schema_is_not_a_name_is_refused_as_a_set_that_is_not_one(tmp_path, aliases, schema):
    """A corrupted manifest is the module's own refusal (a `DatasetError`, which callers catch as a ValueError),
    not a TypeError from the alias table; reading its digest, paths and codec does not fail on the name either."""
    _write(tmp_path)
    path = tmp_path / "set" / compiled.MANIFEST
    manifest = {**json.loads(path.read_text()), "schema": schema}
    path.write_text(json.dumps(manifest))
    with pytest.raises(DatasetError, match="dataset.schema: unsupported schema"):
        compiled.read(tmp_path / "set")
    assert compiled.digest_of(manifest) != manifest["digest"]  # the name is in the digest, and it changed
    assert compiled.location_of(manifest) == {"tokenizer": "/tok"} and compiled.codec_of(manifest) == manifest["codec"]


def test_a_manifest_file_that_holds_no_object_is_refused(tmp_path):
    (tmp_path / "set").mkdir()
    (tmp_path / "set" / compiled.MANIFEST).write_text(json.dumps(["kiln.dataset/1"]))
    with pytest.raises(DatasetError, match="dataset.manifest"):
        compiled.read(tmp_path / "set")


def test_an_alias_given_its_keys_as_a_generator_keeps_them(aliases):
    """Keys read once (a generator) are kept as given, not used up by the check that they are names."""
    compiled.register_alias("gen.dataset/1", leaves_out=(k for k in ("location", "build_host")),
                            codec_paths=(k for k in ("directory",)), by="a-project")
    alias = compiled.ALIASES["gen.dataset/1"]
    assert alias.leaves_out == ("location", "build_host") and alias.codec_paths == ("directory",)


@pytest.mark.parametrize("given, why", [
    ({"leaves_out": "location"}, "not one string"),  # not its letters
    ({"codec_paths": "directory"}, "not one string"),
    ({"leaves_out": ("location", 1)}, "leaves_out is a sequence of manifest keys"),
    ({"location": "codec.directory"}, "location is a function of the manifest"),
])
def test_an_alias_is_refused_when_its_keys_or_location_are_not_what_it_reads(aliases, given, why):
    with pytest.raises(ValueError, match=why):
        compiled.register_alias("old.dataset/1", by="a-project", **given)
    assert "old.dataset/1" not in compiled.ALIASES


@pytest.fixture
def no_checks():
    held = dict(checks.CHECKS)
    checks.CHECKS.clear()
    yield
    checks.CHECKS.clear()
    checks.CHECKS.update(held)


def test_a_read_check_runs_when_a_stream_is_made_and_before_each_batch(tmp_path, no_checks):
    from kilearn_run.data.stream import Stream

    _write(tmp_path)
    seen = []

    def at_start(set_dir, manifest, split, *, records, now):
        seen.append(("start", split, records))
        return "kept"

    def before_batch(kept, now):
        seen.append(("batch", kept))
        if len(seen) > 2:
            raise PermissionError("no longer allowed")

    stream = Stream(tmp_path / "set", split="train", batch_size=1, seed=0)
    next(stream)
    assert seen == []  # the negative control: no check registered, none runs
    checks.register(checks.ReadCheck(name="gate", applies=lambda m: m["source"]["kind"] == "copy", at_start=at_start,
                                     before_batch=before_batch, by="a-project"))
    checks.register(checks.CHECKS["gate"])  # the same again
    checks.register(checks.ReadCheck(name="other", applies=lambda m: False, at_start=None, before_batch=None,
                                     by="a-project"))  # applies to no set: never called
    stream = Stream(tmp_path / "set", split="train", batch_size=1, seed=0, records=["r"])
    next(stream)
    assert seen == [("start", "train", ["r"]), ("batch", "kept")]
    with pytest.raises(PermissionError, match="no longer allowed"):
        next(stream)
    with pytest.raises(ValueError, match="already registered by a-project"):
        checks.register(checks.ReadCheck(name="gate", applies=lambda m: True, at_start=at_start,
                                         before_batch=before_batch, by="another"))


def _write_records_set(tmp_path, name="records-set"):
    """A set as a project compiles one from people's records: `source.kind` is `records`."""
    return compiled.write(tmp_path / name, splits={"train": [_example(i, "train") for i in range(3)],
                                                   "eval": [_example(i, "eval") for i in range(2)]},
                          codec={"tokenizer_sha256": "t", "chat_codec_sha256": "c"},
                          source={"kind": checks.RECORDS, "people": ["p_example"]}, compiler={"version": "test/1"},
                          counts={"kept": 5}, location={"tokenizer": "/tok", "records": "/records.jsonl"})


def test_a_set_compiled_from_records_is_read_only_under_a_check_that_applies_to_it(tmp_path, no_checks):
    from kilearn.data import ConsentRefused
    from kilearn_run.data.stream import Stream

    _write(tmp_path)
    _write_records_set(tmp_path)
    next(Stream(tmp_path / "set", split="train", batch_size=1, seed=0))  # control: a set from no records, no check

    def refused(split: str) -> str:
        with pytest.raises(ConsentRefused) as error:
            Stream(tmp_path / "records-set", split=split, batch_size=1, seed=0)
        return error.value.code

    # No check registered in this process (a project that never imported its consent check): refused, not read.
    assert refused("train") == "consent.unchecked" and refused("eval") == "consent.unchecked"
    # A check that applies to other sets does not cover it.
    checks.register(checks.ReadCheck(name="copies", applies=lambda m: m["source"]["kind"] == "copy",
                                     at_start=lambda *a, **k: None, before_batch=lambda kept, now: None, by="a-project"))
    assert refused("train") == "consent.unchecked"
    next(Stream(tmp_path / "set", split="train", batch_size=1, seed=0))  # and the copy set still reads, under it
    # The project's consent check applies to it: the set is read, under that check, at start and before each batch.
    seen = []
    checks.register(checks.ReadCheck(name="consent", applies=lambda m: m["source"]["kind"] == checks.RECORDS,
                                     at_start=lambda set_dir, manifest, split, *, records, now: seen.append(split),
                                     before_batch=lambda kept, now: seen.append("batch"), by="a-project"))
    next(Stream(tmp_path / "records-set", split="train", batch_size=1, seed=0))
    assert seen == ["train", "batch"]


def _write_mixture(tmp_path, name, *inputs):
    """A set built from other sets, as a project's mixer writes one: their rows, their sources kept in its own."""
    return compiled.write(tmp_path / name, splits={"train": [_example(i, "train") for i in range(3)]},
                          codec={"tokenizer_sha256": "t", "chat_codec_sha256": "c"},
                          source={"kind": "mixture", "first": {"digest": "d1", "source": inputs[0]},
                                  "second": {"digest": "d2", "source": inputs[1]}},
                          compiler={"version": "test/1"}, counts={"kept": 3}, location={"tokenizer": "/tok"})


def test_a_set_holding_rows_of_a_records_set_is_read_only_under_a_check_as_one_is(tmp_path, no_checks):
    from kilearn.data import ConsentRefused
    from kilearn_run.data.stream import Stream

    records = {"kind": checks.RECORDS, "people": ["p_example"]}
    _write_mixture(tmp_path, "public-mix", {"kind": "copy"}, {"kind": "teacher-answers", "of": {"kind": "copy"}})
    _write_mixture(tmp_path, "mix", {"kind": "copy"}, records)  # the records set's rows second
    _write_mixture(tmp_path, "mix-of-mix", {"kind": "mixture", "first": {"source": records}}, {"kind": "copy"})
    next(Stream(tmp_path / "public-mix", split="train", batch_size=1, seed=0))  # control: no records, no check
    assert not checks.from_records({"kind": "mixture", "first": {"source": {"kind": "copy"}}})
    for name in ("mix", "mix-of-mix"):  # however deep the records are named, with no check: refused
        assert checks.from_records(compiled.read(tmp_path / name)["source"])
        with pytest.raises(ConsentRefused) as refused:
            Stream(tmp_path / name, split="train", batch_size=1, seed=0)
        assert refused.value.code == "consent.unchecked"
    # A check that applies only to sets whose own kind is records does not cover a mixture of one.
    top_only = checks.ReadCheck(name="top", applies=lambda m: m["source"]["kind"] == checks.RECORDS,
                                at_start=lambda *a, **k: None, before_batch=lambda kept, now: None, by="a-project")
    checks.register(top_only)
    with pytest.raises(ConsentRefused):
        Stream(tmp_path / "mix", split="train", batch_size=1, seed=0)
    # A check that applies to it: read, under that check.
    seen = []
    checks.register(checks.ReadCheck(name="consent", applies=lambda m: checks.from_records(m["source"]),
                                     at_start=lambda set_dir, manifest, split, *, records, now: seen.append(set_dir.name),
                                     before_batch=lambda kept, now: None, by="a-project"))
    next(Stream(tmp_path / "mix", split="train", batch_size=1, seed=0))
    assert seen == ["mix"]


@pytest.fixture
def tasks():
    held, by, conn = dict(sources.TASKS), dict(sources._BY), dict(sources.CONNECTORS)
    yield
    for d, h in ((sources.TASKS, held), (sources._BY, by), (sources.CONNECTORS, conn)):
        d.clear()
        d.update(h)


def test_a_project_registers_a_task_and_a_connector(tasks):
    import types

    assert list(sources.TASKS) == ["gsm8k", "gsm-plus", "math"]
    with pytest.raises(DatasetError, match="unknown source 'trivia'"):
        sources.task("trivia")  # the negative control: not registered yet
    task = types.ModuleType("trivia")
    task.NAME, task.REPO, task.REVISION, task.FILES, task.ANSWER_LINE, task.APART = (
        "trivia", "a-project/trivia", None, (), None, ())
    for name in ("verify", "source_record", "conversations", "read_answer", "same_answer"):
        setattr(task, name, lambda *a, **k: None)
    sources.register(task, by="a-project")
    sources.register(task, by="a-project")
    assert sources.task("trivia") is task and sources.task_of({"repo": "a-project/trivia"}) is task
    assert sources.registered()["trivia"] == "a-project" and sources.registered()["gsm8k"] == "kilearn-run"
    with pytest.raises(ValueError, match="already built in"):
        sources.register(types.SimpleNamespace(**{**vars(task), "NAME": "gsm8k"}), by="a-project")
    with pytest.raises(ValueError, match="needs read_answer$"):
        sources.register(types.SimpleNamespace(NAME="x", REPO="r", REVISION=None, FILES=(), ANSWER_LINE=None, APART=(),
                                               verify=1, source_record=1, conversations=1, same_answer=1),
                         by="a-project")
    with pytest.raises(ValueError, match="needs REVISION, FILES, ANSWER_LINE, APART$"):  # what the commands read
        sources.register(types.SimpleNamespace(**{k: v for k, v in vars(task).items()
                                                  if k not in ("REVISION", "FILES", "ANSWER_LINE", "APART")}),
                         by="a-project")
    gsm8k = sources.task("gsm8k")
    with pytest.raises(ValueError, match=f"'gsm8k' already reads '{gsm8k.REPO}'"):  # task_of would pick gsm8k
        sources.register(types.SimpleNamespace(**{**vars(task), "NAME": "gsm8k-hard", "REPO": gsm8k.REPO}),
                         by="a-project")
    with pytest.raises(ValueError, match="not ending in -answers"):  # compile would read it as trivia's answers
        sources.register(types.SimpleNamespace(**{**vars(task), "NAME": "trivia-answers", "REPO": "r2"}),
                         by="a-project")
    assert list(sources.TASKS) == ["gsm8k", "gsm-plus", "math", "trivia"]  # nothing refused was added
    with pytest.raises(DatasetError, match="unknown connector 'mail'"):
        sources.connector("mail")
    connect = lambda source, out_dir: {"records": 0}  # noqa: E731
    sources.register_connector("mail", connect, by="a-project")
    assert sources.connector("mail") is connect
    with pytest.raises(ValueError, match="already registered by a-project"):
        sources.register_connector("mail", lambda source, out_dir: {}, by="a-project")


def test_the_runner_refuses_a_kind_a_project_trains_itself_with_what_it_said(tmp_path):
    from kilearn_run.run.runner import stream_class

    with isolated_signal_kinds():
        rc.register_signal_kind("rollout_pg", by="a-project", trains_on="its rounds through its own command")
        rc.register_signal_kind("other_pg", by="a-project")
        data = {"source": {"kind": "copy"}}
        for kind, says in (("rollout_pg", "trains on its rounds through its own command, not on a compiled set"),
                           ("other_pg", "trains on a-project's own loop, not on a compiled set")):
            recipe = rc.from_dict({**_valid(), "signals": [{"kind": kind}],
                                   "controls": []})
            with pytest.raises(ValueError, match=says):
                stream_class(recipe, data)
        assert stream_class(rc.from_dict({**_valid(), "controls": []}), data).__name__ == "Stream"  # ce trains here


def _valid() -> dict:
    return {"name": "r", "base": "base", "data": "data", "backend": "torch:cpu", "precision": "fp32",
            "base_dtype": "fp32", "admission": "strict",
            "params": {"kind": "full", "targets": None, "rank": None, "alpha": None}, "signals": [{"kind": "ce"}],
            "optimizer": {"kind": "adamw", "lr": 1e-3, "betas": [0.9, 0.95], "weight_decay": 0.0, "eps": 1e-8},
            "schedule": {"kind": "constant", "warmup_steps": 0, "min_lr_ratio": 1.0}, "steps": 4,
            "batch": {"rows": 2, "micro_batches": 1, "seq_len": 8, "positions": None}, "max_grad_norm": 1.0,
            "seed": 0, "eval": {"every": 0, "split": "test", "rows": 1}, "checkpoint": {"every": 0, "keep": 0},
            "controls": ["shuffled_labels"], "activation_checkpointing": False, "deterministic": False,
            "tf32": False, "length_grouping": False}
