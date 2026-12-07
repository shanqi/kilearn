"""Fetching a release at a pinned commit and proving what arrived (kilearn_run.hub.fetch), against a stand-in for the
Hub: the suite is offline, so the module's two Hub calls are replaced by ones that serve a folder."""

import hashlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from kilearn_run.hub import fetch

pytestmark = pytest.mark.t0

COMMIT = "0123456789abcdef0123456789abcdef01234567"


class StandIn:
    """`HfApi().model_info` at a revision and `hf_hub_download` of one file, over a folder. `told` makes it misreport
    a file's size or its LFS hash; every revision resolves to COMMIT, as a branch resolves to its head."""

    def __init__(self, folder):
        self.folder = folder
        self.told: dict[str, dict] = {}
        self.downloads: list[str] = []

    def api(self):
        hub = self

        class Api:
            def model_info(self, repo, revision=None, files_metadata=False):
                siblings = []
                for path in sorted(p for p in hub.folder.rglob("*") if p.is_file()):
                    name, data = path.relative_to(hub.folder).as_posix(), path.read_bytes()
                    lie = hub.told.get(name, {})
                    lfs = (SimpleNamespace(sha256=lie.get("lfs", hashlib.sha256(data).hexdigest()), size=len(data))
                           if name.endswith(".safetensors") else None)
                    siblings.append(SimpleNamespace(rfilename=name, lfs=lfs,
                                                    size=lie.get("size", len(data)) if files_metadata else None))
                return SimpleNamespace(sha=COMMIT, siblings=siblings)

        return Api

    def download(self, repo, filename, revision=None, local_dir=None):
        self.downloads.append(filename)
        target = Path(local_dir) / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.folder / filename, target)
        return str(target)


@pytest.fixture
def hub(tmp_path, monkeypatch):
    repo = tmp_path / "repository"
    repo.mkdir()
    (repo / "config.json").write_text(json.dumps({"architectures": ["Example"]}), encoding="utf-8")
    (repo / "model.safetensors").write_bytes(bytes(range(256)) * 4)
    (repo / "README.md").write_text("# a release\n", encoding="utf-8")
    (repo / ".gitattributes").write_text("*.safetensors filter=lfs diff=lfs merge=lfs -text\n", encoding="utf-8")
    (repo / "extra").mkdir()
    (repo / "extra" / "notes.txt").write_text("a file in a folder\n", encoding="utf-8")
    stand_in = StandIn(repo)
    monkeypatch.setattr(fetch, "HfApi", stand_in.api())
    monkeypatch.setattr(fetch, "hf_hub_download", stand_in.download)
    return stand_in


def sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_every_file_is_recorded_with_its_size_and_hash_and_the_record_verifies(hub, tmp_path):
    out = tmp_path / "fetched"
    record = fetch.fetch_release("example/release", COMMIT, out)
    assert record["schema"] == fetch.SCHEMA == "kiln.release-files/1"
    assert record["repo"] == "example/release" and record["revision"] == COMMIT
    assert list(record["files"]) == ["README.md", "config.json", "extra/notes.txt", "model.safetensors"]
    for name, entry in record["files"].items():
        source = hub.folder / name
        assert entry["sha256"] == sha256(source) == sha256(out / name)
        assert entry["bytes"] == entry["hub_bytes"] == source.stat().st_size
        assert entry["lfs_sha256"] == (sha256(source) if name.endswith(".safetensors") else None)
    assert record["total_bytes"] == sum(e["bytes"] for e in record["files"].values())
    assert json.loads((out / fetch.RECORD).read_text(encoding="utf-8")) == record
    assert fetch.verify_release(out) == record


def test_a_branch_is_refused_for_a_commit(hub, tmp_path):
    with pytest.raises(ValueError, match="pin the commit, not a branch"):
        fetch.fetch_release("example/release", "main", tmp_path / "branch")
    assert hub.downloads == []  # refused before anything is downloaded


def test_a_file_whose_size_differs_from_the_hubs_is_refused(hub, tmp_path):
    hub.told["model.safetensors"] = {"size": 1025}
    with pytest.raises(ValueError, match="model.safetensors: 1024 bytes on disk, the Hub says 1025"):
        fetch.fetch_release("example/release", COMMIT, tmp_path / "short")
    assert not (tmp_path / "short" / fetch.RECORD).exists()


def test_a_file_whose_hash_differs_from_the_hubs_lfs_record_is_refused(hub, tmp_path):
    hub.told["model.safetensors"] = {"lfs": "0" * 64}
    with pytest.raises(ValueError, match="SHA-256 differs from the Hub's LFS record"):
        fetch.fetch_release("example/release", COMMIT, tmp_path / "lfs")
    assert not (tmp_path / "lfs" / fetch.RECORD).exists()


def test_prefixes_narrow_the_fetch_and_suffixes_leave_files_out(hub, tmp_path):
    narrowed = fetch.fetch_release("example/release", COMMIT, tmp_path / "narrowed",
                                   include_prefixes=("config", "model"))
    assert list(narrowed["files"]) == ["config.json", "model.safetensors"]
    other = fetch.fetch_release("example/release", COMMIT, tmp_path / "other", exclude_suffixes=(".md",))
    assert list(other["files"]) == [".gitattributes", "config.json", "extra/notes.txt", "model.safetensors"]


def test_a_file_edited_after_the_fetch_fails_verification(hub, tmp_path):
    out = tmp_path / "fetched"
    record = fetch.fetch_release("example/release", COMMIT, out)
    assert fetch.verify_release(out) == record  # negative control: as fetched, it verifies
    (out / "README.md").write_text("# a release, edited\n", encoding="utf-8")
    with pytest.raises(ValueError, match="README.md differs from the fetch record"):
        fetch.verify_release(out)


def test_a_record_written_under_another_schema_name_verifies_the_same(hub, tmp_path):
    out = tmp_path / "fetched"
    record = fetch.fetch_release("example/release", COMMIT, out)
    renamed = {**record, "schema": "project.release-files/1"}  # a project's own name for the same record
    (out / fetch.RECORD).write_text(json.dumps(renamed), encoding="utf-8")
    assert fetch.verify_release(out) == renamed
