"""A benchmark source read from a Hugging Face dataset repository: files at a pinned commit, each checked by SHA-256
before a row is read.

`fetch` downloads the files of a task into a folder and writes `pins.json` beside them (repository, commit, each
file's hash and size). `verify` checks a folder against the task's repository and commit and against those hashes.
A task that names its hashes in code (`FILES` with a value per file) is checked against the code as well, so a
folder fetched on another day or copied from another place is the same bytes or is refused. GSM8K was fetched before
hashes were written into code: its `FILES` values are None and its folder is checked against its own pins.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

from kilearn_run.files import write_json
from kilearn_run.hashing import sha256_file

from kilearn_run.data.compiled import DatasetError

__all__ = ["fetch", "local_name", "prompt", "verify"]


def local_name(remote: str) -> str:
    """A repository path as one file name in the data folder."""
    return remote.replace("/", "__")


def prompt(question: str, instruction: str | None) -> str:
    """The user turn: the question, then the instruction (if any) as a paragraph of its own."""
    return question if not instruction else f"{question}\n\n{instruction}"


def fetch(out: str | Path, *, repo: str, revision: str, files: Mapping[str, dict | None]) -> dict:
    """Download every file at the pinned commit into `out` and write `pins.json`. A file whose hash is named in
    code and differs is refused before the pins are written."""
    from huggingface_hub import hf_hub_download

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pins = {"repo": repo, "revision": revision, "files": {}}
    for remote, pinned in files.items():
        path = hf_hub_download(repo, remote, repo_type="dataset", revision=revision, local_dir=str(out / ".hub"))
        target = out / local_name(remote)
        target.write_bytes(Path(path).read_bytes())
        got = sha256_file(target)
        if pinned is not None and got != pinned:
            raise DatasetError("source.hash", f"{remote} at {repo}@{revision[:12]} is not the file this source pins")
        pins["files"][remote] = got
    write_json(out / "pins.json", pins, indent=1, newline=False)
    return pins


def verify(data_dir: str | Path, *, name: str, repo: str, revision: str, files: Mapping[str, dict | None]) -> dict:
    """Check the pinned revision and every file's hash; return the source record a compiled set carries."""
    data_dir = Path(data_dir)
    pins_path = data_dir / "pins.json"
    if not pins_path.exists():
        raise DatasetError("source.pins", f"no pins.json in {data_dir}; fetch {name}'s pinned files first (a CLI's `fetch {name}`)")
    pins = json.loads(pins_path.read_text(encoding="utf-8"))
    if pins.get("repo") != repo or pins.get("revision") != revision:
        raise DatasetError("source.revision", f"{data_dir} holds {pins.get('repo')}@{pins.get('revision')}, "
                                              f"this source pins {repo}@{revision}")
    for remote, pinned in files.items():
        path = data_dir / local_name(remote)
        want = pins["files"].get(remote)
        if want is None or not path.exists():
            raise DatasetError("source.file", f"{remote} is not pinned or not present")
        if pinned is not None and want != pinned:
            raise DatasetError("source.hash", f"{remote} is pinned in {pins_path} to another file than in code")
        if sha256_file(path) != want:
            raise DatasetError("source.hash", f"{remote} differs from its pin")
    return {"kind": "huggingface-dataset", "repo": repo, "revision": revision,
            "files": {remote: pins["files"][remote] for remote in pins["files"]}}
