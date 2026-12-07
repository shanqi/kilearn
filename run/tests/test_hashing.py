"""T0: content hashes (`kilearn_run.hashing`): kilearn's canonical JSON digest, and a file's hash and size, streamed."""

from __future__ import annotations

import hashlib
import json

import pytest

from kilearn.manifest import canonical_json
from kilearn_run import hashing

pytestmark = pytest.mark.t0


def test_a_json_digest_is_kilearns_canonical_one_whatever_the_key_order():
    doc = {"b": [1, 2.5, "é"], "a": {"y": None, "x": True}}
    assert hashing.sha256_json(doc) == hashlib.sha256(canonical_json(doc)).hexdigest()
    assert hashing.sha256_json(dict(reversed(list(doc.items())))) == hashing.sha256_json(doc)
    plain = hashlib.sha256(json.dumps(doc).encode()).hexdigest()
    assert hashing.sha256_json(doc) != plain  # the negative control: an uncanonical dump differs
    with pytest.raises(ValueError):
        hashing.sha256_json({"x": float("nan")})
    assert hashing.sha256_text("é") == hashlib.sha256("é".encode("utf-8")).hexdigest()


def test_a_file_is_hashed_in_pieces_with_its_size(tmp_path):
    data = bytes(range(256)) * 100_000  # 25.6 MB: four reads of 8 MB
    path = tmp_path / "shard.bin"
    path.write_bytes(data)
    assert hashing.sha256_file(path) == {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
    changed = bytearray(data)
    changed[-1] ^= 1  # the last byte, in the last piece
    path.write_bytes(bytes(changed))
    assert hashing.sha256_file(path)["sha256"] != hashlib.sha256(data).hexdigest()
    (tmp_path / "empty").write_bytes(b"")
    assert hashing.sha256_file(tmp_path / "empty") == {"sha256": hashlib.sha256(b"").hexdigest(), "bytes": 0}
