"""Import a Hugging Face release into a kilearn artifact.

    <out>/
      artifact/      the kilearn checkpoint: HF config, one model.safetensors under HF names, fingerprint, manifest
      tokenizer/     the release's tokenizer files, the codec's input; their hashes are the artifact's codec identity
      release.json   what was imported: repository, revision, file hashes, dropped tensors, dtype, codec, digest

The release is read as its index declares it (every shard, every key), the declared renames and drops of kilearn's
onboarding declaration are applied (the multimodal wrapper's prefix, the vision tower, the MTP head), and the text
model is strictly loaded: missing = ∅, unexpected = ∅, every shape equal. `dtype` is how the base is stored: fp32 for
a base that will train (kilearn's masters), bf16 for a frozen adapter base. An fp32 import of a bf16 release is
exact; nothing else is cast. A release folder that holds the fetch's record (`release-files.json`, written by
`kilearn_run.hub.fetch.fetch_release`) is verified against it first (`verify_release`: a file it lists that changed is
refused), and the record's `fetch_record` says so: "verified", or null where there was no fetch record.

`template_variant` names an edit of the release's chat template (`kilearn_run.hub.templates`) for a release whose own
template serves a prompt its answers are not trained after, which kilearn's codec refuses. The template it edits is the
release's chat_template.jinja, or tokenizer_config.json's `chat_template` where the release ships no such file. The
artifact's tokenizer folder then holds the edited template as chat_template.jinja, the codec's identity is the edited
template's, and `release.json` records both hashes under `chat_template`.

`declarations` is the project's own onboarding declarations, for a release kilearn does not declare whole: a callable,
called first, that hands them to kilearn's registry (`onboard.register`, `onboard.extend`) and returns what to record of
them, as the record's `declaration_extensions`. Without it, the record holds `onboard.registered()`: what callers
had declared through the registry, and who.

The record's schema is `kiln.release/1`. A project whose imports predate it registers the names it wrote them under
(`register_alias`): `read` reads those records as they are, and refuses a record under any other name. Only
`kiln.release/1` is written. A release record carries no digest of its own, so a name is all an alias holds.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping

import torch
from kilearn import checkpoint as ck
from kilearn import codec as kcodec
from kilearn import model as km
from kilearn import onboard
from kilearn import params as kp

from kilearn_run.device.precision import realize_islands
from kilearn_run.files import write_json
from kilearn_run.hashing import sha256_file
from kilearn_run.hub import fetch, templates
from kilearn_run.run.folder import now_iso

__all__ = ["ALIASES", "DTYPES", "PRECISION_FOR", "PROVENANCE_FILES", "RECORD", "SCHEMA", "import_release", "read",
           "register_alias"]


DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}
PRECISION_FOR = {"fp32": "fp32", "bf16": "bf16"}  # the contract the fingerprint is computed under
PROVENANCE_FILES = ("LICENSE", "LICENSE.md", "NOTICE", "NOTICE.json", "README.md")
RECORD = "release.json"
SCHEMA = "kiln.release/1"


@dataclass(frozen=True)
class Alias:
    """Another name an import's record was written under: read, never written."""

    name: str
    by: str


ALIASES: dict[str, Alias] = {}


def register_alias(name: str, *, by: str) -> None:
    """Read records written as `name` as records of this format. `by` is the project whose records carry the name.
    The same registration again changes nothing; another one for a name already taken, or the native name, is
    refused."""
    if not isinstance(name, str) or not name or name == SCHEMA:
        raise ValueError(f"an alias is another schema name than {SCHEMA!r}, got {name!r}")
    if not isinstance(by, str) or not by:
        raise ValueError("register_alias needs `by`, the project whose records carry the name")
    alias = Alias(name, by)
    held = ALIASES.get(name)
    if held is not None and held != alias:
        raise ValueError(f"schema alias {name!r} is already registered by {held.by}")
    ALIASES[name] = alias


def import_release(release_dir: str | Path, out_dir: str | Path, *, dtype: str, source: Mapping,
                   template_kwargs: Mapping | None = None, template_variant: str | None = None,
                   declarations: Callable[[], Mapping] | None = None) -> dict:
    extensions = declarations() if declarations is not None else onboard.registered()
    release_dir, out_dir = Path(release_dir), Path(out_dir)
    if dtype not in DTYPES:
        raise ValueError(f"dtype must be fp32 or bf16, got {dtype!r}")
    if out_dir.exists():
        raise FileExistsError(f"{out_dir} exists; imports are immutable")
    # a release fetched with fetch_release is what its record proves: every file it lists is re-hashed against it
    # before anything is read, and the import records that it was
    verified = (release_dir / fetch.RECORD).is_file()
    if verified:
        fetch.verify_release(release_dir)
    architecture, _, config, undeclared, conflicts = onboard.resolve(release_dir)
    if undeclared or conflicts:
        raise onboard.NotOnboarded(f"the release wrapper has undeclared keys {undeclared} or conflicts {conflicts}")
    decl = onboard.DECLARATIONS.get(architecture)
    if decl is None:
        raise onboard.NotOnboarded(f"{architecture} has no declaration in kilearn.onboard.DECLARATIONS")
    staged = tempfile.TemporaryDirectory() if template_variant else None
    try:
        tokenizer_source, chat_template = _tokenizer_source(release_dir, template_variant, staged)
        codec = kcodec.Codec.load(tokenizer_source, template_kwargs=template_kwargs)
        return _import(release_dir, out_dir, dtype=dtype, source=source, architecture=architecture, config=config,
                       decl=decl, codec=codec, tokenizer_source=tokenizer_source, chat_template=chat_template,
                       extensions=extensions, fetch_record="verified" if verified else None)
    finally:
        if staged:
            staged.cleanup()


def _tokenizer_source(release_dir: Path, variant: str | None, staged) -> tuple[Path, dict | None]:
    """The folder the codec is loaded from: the release, or a copy of its tokenizer files with the template edited.
    The edited template is written as chat_template.jinja, which a tokenizer reads before tokenizer_config.json's."""
    if not variant:
        return release_dir, None
    edited, record = templates.apply(variant, _release_template(release_dir, variant))
    folder = Path(staged.name)
    for name in kcodec.TOKENIZER_FILES:
        if (release_dir / name).is_file():
            shutil.copy2(release_dir / name, folder / name)
    (folder / "chat_template.jinja").write_text(edited, encoding="utf-8")
    return folder, record


def _release_template(release_dir: Path, variant: str) -> str:
    """The release's chat template: chat_template.jinja where the release ships one (a tokenizer reads it first),
    else the `chat_template` text of tokenizer_config.json (Qwen3.5 keeps it there)."""
    jinja, config = release_dir / "chat_template.jinja", release_dir / "tokenizer_config.json"
    if jinja.is_file():
        return jinja.read_text(encoding="utf-8")
    template = json.loads(config.read_text(encoding="utf-8")).get("chat_template") if config.is_file() else None
    if not isinstance(template, str):
        raise FileNotFoundError(f"template variant {variant!r} edits the release's chat template, and {release_dir} "
                                "has neither chat_template.jinja nor a chat_template text in tokenizer_config.json")
    return template


def _import(release_dir: Path, out_dir: Path, *, dtype: str, source: Mapping, architecture: str, config, decl,
            codec, tokenizer_source: Path, chat_template: dict | None, extensions: dict,
            fetch_record: str | None) -> dict:
    tensors, dropped = onboard.transform(onboard.read_hf(release_dir), decl, config.model_type)
    source_dtypes = sorted({str(t.dtype).removeprefix("torch.") for t in tensors.values() if t.is_floating_point()})
    with torch.device("cpu"):
        model = km.build(config, dtype=DTYPES[dtype])
    # A bf16-stored base keeps its declared fp32 islands in fp32: kilearn's island wrapper casts
    # their inputs to fp32 and turns autocast off, so their weights must be fp32 for the block to compute at all.
    islands = realize_islands(model, onboard.fp32_modules(model, PRECISION_FOR[dtype])) if dtype == "bf16" else []
    state = km.stored_state(model)
    cast = {n: (t.to(state[n].dtype) if t.is_floating_point() and n in state else t) for n, t in tensors.items()}
    km.load_state_strict(model, cast)  # refuses a missing, unexpected or misshaped tensor by name
    del tensors
    for p in model.parameters():  # an imported base is frozen until a run's params choice says what trains
        p.requires_grad_(False)
    if dtype == "bf16":  # held in its stored dtype: kilearn checks a frozen bf16 base, and its islands in fp32
        kp.hold_base(model, torch.bfloat16)
    out_dir.mkdir(parents=True)
    try:
        manifest = ck.save(model, out_dir / "artifact", precision=PRECISION_FOR[dtype], codec=codec.identity)
        tokenizer_dir = out_dir / "tokenizer"
        tokenizer_dir.mkdir()
        copied = {}
        for name in (*kcodec.TOKENIZER_FILES, *PROVENANCE_FILES):
            folder = tokenizer_source if name in kcodec.TOKENIZER_FILES else release_dir
            if (folder / name).is_file():
                shutil.copy2(folder / name, tokenizer_dir / name)
                copied[name] = sha256_file(tokenizer_dir / name)
        release_files = {p.name: sha256_file(p) for p in sorted(release_dir.iterdir())
                         if p.is_file() and not p.name.startswith(".")}
        record = {
            "schema": SCHEMA, "source": dict(source), "release_dir": str(release_dir),
            "release_files": release_files,
            "fetch_record": fetch_record,  # "verified": the fetch's record was there and every file matched it
            "architecture": architecture, "dtype": dtype,
            "source_dtypes": source_dtypes, "precision": PRECISION_FOR[dtype],
            "dropped_tensors": {"count": len(dropped), "prefixes": sorted({d.split(".")[0] + "." for d in dropped}),
                                "declared": dict(decl.drop)},
            "renamed": dict(decl.rename), "loaded_tensors": len(cast), "fp32_islands": islands,
            "codec": {**codec.identity, "options": _plain(codec.options)}, "tokenizer_files": copied,
            "chat_template": chat_template,  # None: the release's own template; else the variant and both hashes
            "artifact_digest": manifest["digest"], "declaration_extensions": extensions, "created": now_iso(),
        }
        write_json(out_dir / RECORD, record, indent=1, sort_keys=True, newline=False)
    except BaseException:
        shutil.rmtree(out_dir, ignore_errors=True)
        raise
    return record


def read(out_dir: str | Path) -> dict:
    """The import's record, as written: under `kiln.release/1`, or a name registered as its alias."""
    out_dir = Path(out_dir)
    path = out_dir / RECORD
    if not path.exists():
        raise FileNotFoundError(f"no release.json in {out_dir}: not an imported release")
    record = json.loads(path.read_text(encoding="utf-8"))
    schema = record.get("schema") if isinstance(record, dict) else None
    if schema != SCHEMA and not (isinstance(schema, str) and schema in ALIASES):
        raise ValueError(f"unsupported release record {schema!r}")
    return record


def _plain(obj):
    if isinstance(obj, dict):
        return {k: _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    return obj
