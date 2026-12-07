"""T0: where the fixtures live. The package ships only what the gates read at run time (the release configs the
onboarding gate builds its tiny models from, the accelerator gate's MPS profile); test data, the official tokenizers
among it, stays in tests/fixtures and out of the wheel, pinned by its notices; and no fixture is kept twice."""

import hashlib
import json
import shutil
from importlib.resources import files
from pathlib import Path

import pytest

pytestmark = pytest.mark.t0

TESTS = Path(__file__).resolve().parent / "fixtures"
RUNTIME = {"accelerator/mps_tiny_fp32.json", "gemma-4-12b/release_config.json", "qwen3.5-0.8b-base/release_config.json",
           "qwen4-35b-a3b/release_config.json"}


def _tree(root) -> dict[str, bytes]:
    """Every file under a fixtures root (a directory or an importlib resource), by path relative to the root."""
    out, stack = {}, [(root, "")]
    while stack:
        node, prefix = stack.pop()
        for child in node.iterdir():
            name = f"{prefix}{child.name}"
            if child.is_dir():
                if child.name != "__pycache__":
                    stack.append((child, name + "/"))
            else:
                out[name] = child.read_bytes()
    return out


def notice_problems(directory: Path) -> list[str]:
    """How a vendored fixture directory departs from its NOTICE.json: a file whose bytes or size differ from the pin,
    a pinned file that is missing, a file the notice does not name."""
    notice = json.loads((directory / "NOTICE.json").read_text(encoding="utf-8"))
    problems = []
    for name, pin in notice["files"].items():
        path = directory / name
        if not path.is_file():
            problems.append(f"{name}: missing")
            continue
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != pin["sha256"] or len(raw) != pin["bytes"]:
            problems.append(f"{name}: not the pinned bytes")
    named = set(notice["files"]) | {"NOTICE.json"}
    problems += [f"{p.name}: not in the notice" for p in sorted(directory.iterdir()) if p.name not in named]
    return problems


@pytest.mark.parametrize("name", ["qwen3.8", "gemma-4", "qwen3.5"])
def test_each_vendored_tokenizer_is_exactly_what_its_notice_pins(name):
    assert notice_problems(TESTS / "tokenizers" / name) == []


def test_negative_control_a_changed_missing_or_unnamed_file_is_found(tmp_path):
    copy = tmp_path / "qwen3.8"
    shutil.copytree(TESTS / "tokenizers" / "qwen3.8", copy)
    with (copy / "tokenizer_config.json").open("ab") as f:
        f.write(b" ")
    (copy / "LICENSE").unlink()
    (copy / "vocab.json").write_text("{}", encoding="utf-8")
    assert notice_problems(copy) == ["tokenizer_config.json: not the pinned bytes", "LICENSE: missing",
                                     "vocab.json: not in the notice"]


def test_the_package_ships_only_what_the_gates_read_at_run_time():
    """From the installed package: the editable checkout in the root suite, the wheel in the built-wheels job."""
    assert set(_tree(files("kilearn") / "fixtures")) == RUNTIME


def test_no_fixture_is_kept_twice():
    package, tests = _tree(files("kilearn") / "fixtures"), _tree(TESTS)
    assert not set(package) & set(tests)
    assert not {hashlib.sha256(b).hexdigest() for b in package.values()} & {
        hashlib.sha256(b).hexdigest() for b in tests.values()}


def test_the_onboarding_gate_reads_its_release_configs_from_the_package():
    from kilearn.cli import onboard as cli

    for name in ("gemma-4-12b", "qwen3.5-0.8b-base", "qwen4-35b-a3b"):
        assert (cli.FIXTURES / name / "release_config.json").is_file()
