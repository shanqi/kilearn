"""Text files are read and written as UTF-8 everywhere, so a config or a history reads the same on every machine
rather than depending on the process's locale."""

import re
from pathlib import Path

import kilearn

ROOT = Path(__file__).resolve().parent.parent  # the kilearn project in the checkout: its tests/
PACKAGE = Path(kilearn.__file__).resolve().parent  # the package as installed: the checkout's in an editable install,
#                                                  the wheel's against the built wheels (until 2026-12-06 always the checkout's)
CALL = re.compile(r"(\.read_text|\.write_text|\.open|(?<![\w.])open)\((?P<args>[^)]*)")
BINARY = re.compile(r"[\"'][rwa]?b\+?[\"']")


def violations(source: str) -> list[str]:
    found = []
    for n, line in enumerate(source.splitlines(), 1):
        for m in CALL.finditer(line):
            if ("encoding=" in line or BINARY.search(m["args"]) or "safe_open" in line or "urlopen" in line
                    or "os.open(" in line):  # a file descriptor for fsync, not text
                continue
            found.append(f"{n}: {line.strip()}")
    return found


def test_every_text_read_and_write_names_its_encoding():
    places = {"kilearn": PACKAGE, "tests": ROOT / "tests"}
    files = {f"{name}/{f.relative_to(base).as_posix()}": f for name, base in places.items() for f in base.rglob("*.py")}
    assert "kilearn/records.py" in files and "tests/test_portability.py" in files  # it reads the package and the tests
    bad = {name: v for name, f in files.items()
           if f.name != "test_portability.py" and (v := violations(f.read_text(encoding="utf-8")))}
    assert not bad, bad


def test_negative_control_the_guard_sees_a_missing_encoding():
    assert violations("x = path.read_text()\ny = open(p)\nz = p.write_text(s)")  # all three flagged
    assert not violations('x = path.read_text(encoding="utf-8")\nwith open(p, "rb") as f: pass\n'
                          'fd = os.open(p, os.O_RDONLY)')
