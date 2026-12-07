"""Teacher targets read from a folder of sidecar pieces (`teacher.Stored` on a directory)."""

import shutil

import pytest
import torch
from safetensors.torch import save_file

from kilearn import checkpoint as ck
from kilearn import loop
from kilearn import model as km
from kilearn import params as kp
from kilearn import signals as ks
from kilearn import teacher as kt
from kilearn.w2 import distill
from kilearn.testing import tiny_config

pytestmark = pytest.mark.t0

PIECE = 8  # rows a piece; the last piece of 45 rows holds 5


def _rows(path, rows):
    save_file({"input_ids": rows.int()}, str(path))
    return path


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    """A small teacher, 45 training rows with their targets as one sidecar and as six pieces (each taken on its own
    rows file, as a worker takes them), and 8 held-out rows."""
    root = tmp_path_factory.mktemp("pieces")
    config = tiny_config()
    model = km.build(config, seed=0)
    own = torch.randint(0, config.vocab_size, (16, 17), generator=torch.Generator().manual_seed(7))
    loop.train(model, kp.Full(), iter(lambda: kt.rows_batch(own), None), [ks.CrossEntropy()], "fp32", steps=30,
               optimizer=torch.optim.AdamW(model.parameters(), lr=3e-3))
    ck.save(model, root / "teacher", precision="fp32")
    rows = torch.randint(0, 256, (45, 17), generator=torch.Generator().manual_seed(1))
    held = torch.randint(0, 256, (8, 17), generator=torch.Generator().manual_seed(2))
    paths = {"teacher": root / "teacher", "rows": _rows(root / "train.safetensors", rows),
             "held_out": _rows(root / "held.safetensors", held), "whole": root / "train.teacher.safetensors",
             "held_out_targets": root / "held.teacher.safetensors", "pieces": root / "pieces", "tensor": rows}
    distill.take_targets(paths["teacher"], paths["rows"], paths["whole"], k=16)
    distill.take_targets(paths["teacher"], paths["held_out"], paths["held_out_targets"], k=16)
    paths["pieces"].mkdir()
    for number, at in enumerate(range(0, len(rows), PIECE)):
        part = _rows(root / f"part-{number}.safetensors", rows[at:at + PIECE])
        distill.take_targets(paths["teacher"], part, paths["pieces"] / f"shard-{number:05d}.safetensors", k=16)
    (paths["pieces"] / "shard-00003.safetensors.claim").write_bytes(b"")  # what a worker leaves is not read
    paths["digest"] = kt.header(paths["whole"])["teacher_digest"]
    return paths


def test_a_folder_of_pieces_gives_the_targets_of_the_one_sidecar(files):
    """Any rows, in any order, across pieces and inside the short last one: the same targets as the one sidecar's,
    and the same K and temperature. A piece's batches were other batches than the whole file's, so a log-probability
    may differ in its last bits; the IDs do not."""
    rows = files["tensor"].long()
    index = torch.tensor([44, 0, 7, 8, 23, 40, 16, 15, 39])
    with kt.Stored(files["whole"], rows=rows, teacher_digest=files["digest"]) as one, \
            kt.Stored(files["pieces"], rows=rows, teacher_digest=files["digest"]) as many:
        assert (many.k, many.temperature) == (one.k, one.temperature) == (16, 1.0)
        a, b = one.select(index), many.select(index)
        assert torch.equal(a.ids, b.ids) and a.ids.shape == (9, 16, 16)
        assert torch.allclose(a.logprobs, b.logprobs, atol=2e-3) and torch.allclose(a.tail, b.tail, atol=1e-5)
        with pytest.raises(IndexError):
            many.select(torch.tensor([45]))
    # Closed is closed, for pieces as for one sidecar: nothing is held, and nothing is opened again.
    assert not many._open and not one._open
    with pytest.raises(KeyError, match="closed"):
        many.select(index)


def test_only_a_few_pieces_are_held_open(files, monkeypatch):
    """A large set is thousands of pieces and a process may hold far fewer files: with room for two, every piece is
    still read, the piece used longest ago let go for the next."""
    monkeypatch.setattr(kt.Stored, "OPEN", 2)
    rows = files["tensor"].long()
    with kt.Stored(files["pieces"], rows=rows, teacher_digest=files["digest"]) as many, \
            kt.Stored(files["whole"], rows=rows, teacher_digest=files["digest"]) as one:
        for index in (torch.arange(45), torch.arange(44, -1, -1), torch.tensor([0, 44, 0, 20, 44])):
            assert torch.equal(many.select(index).ids, one.select(index).ids)
            assert len(many._open) <= 2
    assert not many._open


def test_pieces_that_are_not_these_rows_targets_are_refused(files, tmp_path):
    """Each piece is checked as a sidecar is, against exactly its rows; and the pieces together against the rows
    file: a piece missing at the end, a piece in another piece's place, a piece of another K."""
    rows = files["tensor"].long()
    short = tmp_path / "short"
    shutil.copytree(files["pieces"], short)
    (short / "shard-00005.safetensors").unlink()
    with pytest.raises(ValueError, match="are for 40 rows; the rows file holds 45"):
        kt.Stored(short, rows=rows, teacher_digest=files["digest"])
    swapped = tmp_path / "swapped"
    shutil.copytree(files["pieces"], swapped)
    shutil.copy(files["pieces"] / "shard-00001.safetensors", swapped / "shard-00002.safetensors")
    with pytest.raises(ValueError, match="taken on other token rows"):
        kt.Stored(swapped, rows=rows, teacher_digest=files["digest"])
    other = tmp_path / "other-k"
    shutil.copytree(files["pieces"], other)
    part = _rows(tmp_path / "part.safetensors", files["tensor"][16:24])
    (other / "shard-00002.safetensors").unlink()
    distill.take_targets(files["teacher"], part, other / "shard-00002.safetensors", k=8)
    with pytest.raises(ValueError, match="the pieces before it"):
        kt.Stored(other, rows=rows, teacher_digest=files["digest"])
    with pytest.raises(ValueError, match="another teacher|is from teacher"):
        kt.Stored(files["pieces"], rows=rows, teacher_digest="0" * 64)
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="holds no teacher sidecar"):
        kt.Stored(empty, rows=rows, teacher_digest=files["digest"])
