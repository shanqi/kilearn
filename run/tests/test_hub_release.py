"""Importing a release into a kilearn artifact (kilearn_run.hub.release), on kilearn's tiny model saved as a release with the
word-level tokenizer: what is loaded, how it is stored, what the record says, and what is refused."""

import copy
import hashlib
import json
import shutil
from pathlib import Path

import pytest
import torch
from kilearn import checkpoint as ck
from kilearn import model as km
from kilearn import onboard
from kilearn.codec import Codec
from kilearn.testing import WORD_LEVEL_TEMPLATE, tiny_config, word_level_tokenizer
from safetensors.torch import load_file, save_file

from kilearn_run.hub import release, templates

pytestmark = pytest.mark.t0


def tiny_release(tmp_path: Path, edit=None) -> Path:
    """kilearn's tiny model as a Hugging Face release: config, one safetensors file, the tokenizer, a licence."""
    model = km.build(tiny_config(), dtype=torch.float32, seed=0)
    folder = tmp_path / "release"
    folder.mkdir()
    model.config.architectures = [type(model).__name__]
    model.config.save_pretrained(folder)
    if edit:
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        edit(config)
        (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
    save_file({n: t.contiguous() for n, t in km.stored_state(model).items()}, str(folder / "model.safetensors"))
    for path in word_level_tokenizer(tmp_path / "tok").iterdir():
        shutil.copy2(path, folder / path.name)
    (folder / "LICENSE").write_text("the release's licence\n", encoding="utf-8")
    return folder


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def own_registry(monkeypatch):
    """kilearn's onboarding tables as copies, so a declaration a test registers leaves the process as it was."""
    monkeypatch.setattr(onboard, "DECLARATIONS", dict(onboard.DECLARATIONS))
    monkeypatch.setattr(onboard, "RELEASES", dict(onboard.RELEASES))
    monkeypatch.setattr(onboard, "REGISTERED", copy.deepcopy(onboard.REGISTERED))


def test_an_fp32_import_loads_every_tensor_and_records_what_it_did(tmp_path):
    source = tiny_release(tmp_path)
    out = tmp_path / "imported"
    record = release.import_release(source, out, dtype="fp32", source={"what": "tiny"})
    assert record["schema"] == release.SCHEMA == "kiln.release/1"
    assert record["architecture"] == "Qwen3_5ForCausalLM" and record["dtype"] == record["precision"] == "fp32"
    assert record["source"] == {"what": "tiny"} and record["fp32_islands"] == []
    stored = load_file(str(source / "model.safetensors"))
    assert record["loaded_tensors"] == len(stored) and record["dropped_tensors"]["count"] == 0
    assert record["release_files"] == {p.name: {"sha256": sha256(p), "bytes": p.stat().st_size}
                                       for p in sorted(source.iterdir())}
    assert record["tokenizer_files"] == {p.name: {"sha256": sha256(p), "bytes": p.stat().st_size}
                                         for p in sorted((out / "tokenizer").iterdir())}
    assert set(record["tokenizer_files"]) == {"tokenizer.json", "tokenizer_config.json", "LICENSE"}
    assert record["chat_template"] is None
    codec = Codec.load(out / "tokenizer")
    assert {k: record["codec"][k] for k in codec.identity} == codec.identity
    model, manifest = ck.load(out / "artifact")
    assert manifest["digest"] == record["artifact_digest"]
    assert all(torch.equal(model.state_dict()[n], t) for n, t in stored.items())  # fp32 of an fp32 release: exact
    assert record["declaration_extensions"] == onboard.registered()  # what callers declared, without a project's own
    assert release.read(out) == record
    assert json.loads((out / release.RECORD).read_text(encoding="utf-8")) == record


def test_a_fetched_release_is_verified_against_its_fetch_record_before_it_is_imported(tmp_path):
    """The fetch's record beside a release (release-files.json) proves what arrived: the import re-hashes every file
    it lists first, refuses one that changed since, and records that it verified; without a record, it says none."""
    from kilearn_run.hashing import sha256_file
    from kilearn_run.hub import fetch

    source = tiny_release(tmp_path)
    assert release.import_release(source, tmp_path / "plain", dtype="fp32", source={})["fetch_record"] is None
    files = {p.name: sha256_file(p) for p in sorted(source.iterdir())}
    (source / fetch.RECORD).write_text(json.dumps({"schema": fetch.SCHEMA, "files": files}), encoding="utf-8")
    record = release.import_release(source, tmp_path / "fetched", dtype="fp32", source={})
    assert record["fetch_record"] == "verified" and release.read(tmp_path / "fetched") == record
    (source / "LICENSE").write_text("another revision's licence\n", encoding="utf-8")
    with pytest.raises(ValueError, match="LICENSE differs from the fetch record"):
        release.import_release(source, tmp_path / "changed", dtype="fp32", source={})
    assert not (tmp_path / "changed").exists()


def test_a_bf16_import_holds_the_base_in_bf16_and_its_islands_in_fp32(tmp_path):
    out = tmp_path / "imported"
    record = release.import_release(tiny_release(tmp_path), out, dtype="bf16", source={"what": "tiny"})
    islands = record["fp32_islands"]
    assert record["precision"] == "bf16" and islands  # the tiny model's linear-attention blocks
    saved = load_file(str(out / "artifact" / "model.safetensors"))
    in_island = {n for n in saved if any(n.startswith(i + ".") for i in islands)}
    assert in_island and all(saved[n].dtype == torch.float32 for n in in_island)
    assert all(t.dtype == torch.bfloat16 for n, t in saved.items() if n not in in_island and t.is_floating_point())


def test_an_import_is_never_written_over_and_a_failed_one_leaves_nothing(tmp_path, monkeypatch):
    source = tiny_release(tmp_path)
    release.import_release(source, tmp_path / "once", dtype="fp32", source={"what": "tiny"})
    with pytest.raises(FileExistsError, match="imports are immutable"):
        release.import_release(source, tmp_path / "once", dtype="fp32", source={"what": "tiny"})

    def fails(*args, **kwargs):
        raise RuntimeError("the disk filled")

    monkeypatch.setattr(release.ck, "save", fails)
    with pytest.raises(RuntimeError, match="the disk filled"):
        release.import_release(source, tmp_path / "failed", dtype="fp32", source={"what": "tiny"})
    assert not (tmp_path / "failed").exists()


def test_a_dtype_other_than_fp32_or_bf16_is_refused(tmp_path):
    with pytest.raises(ValueError, match="dtype must be fp32 or bf16, got 'fp16'"):
        release.import_release(tiny_release(tmp_path), tmp_path / "out", dtype="fp16", source={"what": "tiny"})
    assert not (tmp_path / "out").exists()


def test_a_release_missing_a_tensor_is_refused_by_name(tmp_path):
    source = tiny_release(tmp_path)
    stored = load_file(str(source / "model.safetensors"))
    missing = sorted(stored)[0]
    save_file({n: t for n, t in stored.items() if n != missing}, str(source / "model.safetensors"))
    with pytest.raises(Exception, match="missing"):
        release.import_release(source, tmp_path / "out", dtype="fp32", source={"what": "tiny"})
    assert not (tmp_path / "out").exists()


def test_the_projects_declarations_are_applied_before_the_release_is_read_and_recorded(tmp_path, own_registry):
    """A release of an architecture kilearn does not declare is refused; the project's declarations, called first,
    declare it, and the record holds what they returned."""
    source = tiny_release(tmp_path, lambda config: config.__setitem__("architectures", ["ExampleForCausalLM"]))
    with pytest.raises(onboard.NotOnboarded, match="ExampleForCausalLM"):
        release.import_release(source, tmp_path / "refused", dtype="fp32", source={"what": "tiny"})

    def declarations():
        onboard.register("ExampleForCausalLM", onboard.DECLARATIONS["Qwen3_5ForCausalLM"],
                         by="example.declarations/1")
        return {"version": "example.declarations/1"}

    record = release.import_release(source, tmp_path / "out", dtype="fp32", source={"what": "tiny"},
                                    declarations=declarations)
    assert record["architecture"] == "ExampleForCausalLM"
    assert record["declaration_extensions"] == {"version": "example.declarations/1"}


def test_a_folder_without_a_record_or_with_another_schema_is_not_read_as_an_import(tmp_path):
    with pytest.raises(FileNotFoundError, match="not an imported release"):
        release.read(tmp_path)
    (tmp_path / release.RECORD).write_text(json.dumps({"schema": "another/1"}), encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported release record 'another/1'"):
        release.read(tmp_path)


@pytest.mark.parametrize("record", [{"schema": ["kiln.release/1"]}, {"schema": {"name": "kiln.release/1"}},
                                    {"schema": 1}, ["kiln.release/1"]])
def test_a_record_whose_schema_is_not_a_name_is_refused_as_not_an_import(tmp_path, record):
    """A corrupted record is `read`'s own ValueError, not a TypeError from the alias table."""
    (tmp_path / release.RECORD).write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported release record"):
        release.read(tmp_path)


# --- a template variant (kilearn_run.hub.templates) ------------------------------------------------------------------

EDIT = ("{% endfor %}", "{% endfor %}{#- edited -#}")  # renders the same: only the template's hash changes


def own_variant(monkeypatch, template: str) -> str:
    """A variant of the test's own, pinned to `template`, registered for the test only."""
    monkeypatch.setitem(templates.VARIANTS, "example", templates.Variant(
        of_sha256=templates.sha256(template), find=EDIT[0], replace=EDIT[1], why="a test's own edit"))
    return "example"


def test_a_variant_of_the_template_in_tokenizer_config_is_imported_as_chat_template_jinja(tmp_path, monkeypatch):
    source = tiny_release(tmp_path)  # the word-level tokenizer keeps its template in tokenizer_config.json
    out = tmp_path / "imported"
    record = release.import_release(source, out, dtype="fp32", source={"what": "tiny"},
                                    template_variant=own_variant(monkeypatch, WORD_LEVEL_TEMPLATE))
    edited = WORD_LEVEL_TEMPLATE.replace(*EDIT)
    assert (out / "tokenizer" / "chat_template.jinja").read_text(encoding="utf-8") == edited
    assert sha256(out / "tokenizer" / "tokenizer_config.json") == sha256(source / "tokenizer_config.json")  # as shipped
    assert record["chat_template"] == {"variant": "example", "release_sha256": templates.sha256(WORD_LEVEL_TEMPLATE),
                                       "sha256": templates.sha256(edited), "why": "a test's own edit"}
    codec = Codec.load(out / "tokenizer")  # chat_template.jinja is read before tokenizer_config.json's template
    assert codec.template == edited
    assert {k: record["codec"][k] for k in codec.identity} == codec.identity != Codec.load(source).identity
    _, manifest = ck.load(out / "artifact")
    assert {k: manifest[k] for k in codec.identity} == codec.identity
    assert release.read(out) == record


def test_a_variant_edits_the_releases_chat_template_jinja_where_it_ships_one(tmp_path, monkeypatch):
    source = tiny_release(tmp_path)
    shipped = WORD_LEVEL_TEMPLATE + "{#- the release's file -#}"  # the tokenizer reads it, not the config's
    (source / "chat_template.jinja").write_text(shipped, encoding="utf-8")
    out = tmp_path / "imported"
    record = release.import_release(source, out, dtype="fp32", source={"what": "tiny"},
                                    template_variant=own_variant(monkeypatch, shipped))
    assert record["chat_template"]["release_sha256"] == templates.sha256(shipped)
    assert Codec.load(out / "tokenizer").template == shipped.replace(*EDIT)


def test_a_template_variant_needs_the_release_template_it_is_pinned_to(tmp_path):
    source = tiny_release(tmp_path)  # the word-level tokenizer keeps its template in tokenizer_config.json
    with pytest.raises(ValueError, match="edits the template"):  # it is not Gemma 4's
        release.import_release(source, tmp_path / "out", dtype="fp32", source={"what": "tiny"},
                               template_variant="gemma4-thinking-off")
    config = json.loads((source / "tokenizer_config.json").read_text(encoding="utf-8"))
    del config["chat_template"]
    (source / "tokenizer_config.json").write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="neither chat_template.jinja nor a chat_template text"):
        release.import_release(source, tmp_path / "out", dtype="fp32", source={"what": "tiny"},
                               template_variant="gemma4-thinking-off")
    assert not (tmp_path / "out").exists()


# --- names a project wrote its records under --------------------------------------------------------------------

@pytest.fixture
def own_aliases(monkeypatch):
    """The alias table as a copy, so a test's registration leaves the process as it was."""
    monkeypatch.setattr(release, "ALIASES", dict(release.ALIASES))


def test_a_record_under_a_registered_alias_is_read_as_written(tmp_path, own_aliases):
    record = {"schema": "project.release/1", "architecture": "Qwen3_5ForCausalLM", "dtype": "fp32"}
    (tmp_path / release.RECORD).write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported release record 'project.release/1'"):
        release.read(tmp_path)  # negative control: not registered, not read
    release.register_alias("project.release/1", by="project")
    assert release.read(tmp_path) == record  # read as it is: the name stays the project's
    (tmp_path / release.RECORD).write_text(json.dumps({**record, "schema": "another/1"}), encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported release record 'another/1'"):
        release.read(tmp_path)


def test_an_alias_is_registered_once_by_one_project_and_never_as_the_native_name(own_aliases):
    release.register_alias("project.release/1", by="project")
    release.register_alias("project.release/1", by="project")  # the same registration again changes nothing
    assert release.ALIASES["project.release/1"] == release.Alias("project.release/1", "project")
    with pytest.raises(ValueError, match="already registered by project"):
        release.register_alias("project.release/1", by="another project")
    with pytest.raises(ValueError, match="another schema name than 'kiln.release/1'"):
        release.register_alias(release.SCHEMA, by="project")
    with pytest.raises(ValueError, match="needs `by`"):
        release.register_alias("other.release/1", by="")


def test_an_import_writes_the_native_name_whatever_aliases_are_registered(tmp_path, own_aliases):
    release.register_alias("project.release/1", by="project")
    record = release.import_release(tiny_release(tmp_path), tmp_path / "out", dtype="fp32", source={"what": "tiny"})
    assert record["schema"] == release.read(tmp_path / "out")["schema"] == "kiln.release/1"
