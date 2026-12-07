"""Run all three suites (kilearn, cloud, run) against installed packages from a neutral working directory.

python tools/verify_installation.py --require-wheels
python tools/verify_installation.py --forbid-root /path/to/unavailable/source
python tools/verify_installation.py --require-wheels --part 1/2
python tools/verify_installation.py --require-wheels --file kilearn/tests/test_loop.py --file run/tests/test_layers.py

The optional blocked roots catch accidental reads/imports from another project. With --require-wheels it also checks
that each installed wheel carries the licence text (licence_problems) and its typing marker (typed_problems), and it
forbids this checkout's own package sources (kilearn/kilearn, cloud/kilearn_cloud, run/kilearn_run; forbidden_roots): a test that
reads a package's file must read the one the wheel installed. The tests themselves and their fixtures are read from the
checkout.
--part N/M runs one part of each suite, split by test file (tools/t0_halves.py); the parts together run every test.
--file PATH (repeated) runs just those test files, each in its own suite, and nothing of a suite none is in: what T0's
`tests` job runs for a pull request that changes test files (tools/what_ships.py).
This is a dependency regression check, not a security sandbox for hostile code.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DISTRIBUTIONS = ("kilearn", "kilearn-cloud", "kilearn-run")  # the three packages, by distribution name
SUITES = ("kilearn", "cloud", "run")
PACKAGE_SOURCES = ("kilearn/kilearn", "cloud/kilearn_cloud", "run/kilearn_run")  # each package's source in this checkout


def forbidden_roots(forbid_root, require_wheels: bool) -> tuple[Path, ...]:
    """The roots no read or import may enter: those given, and with the wheels required this checkout's own package
    sources, so that a test reads a package's files where the wheel installed them. An editable install imports from
    those sources, so without --require-wheels they stay open."""
    roots = [Path(p).resolve() for p in forbid_root]
    if require_wheels:
        roots += [(ROOT / source).resolve() for source in PACKAGE_SOURCES]
    return tuple(dict.fromkeys(roots))


def suite_files(files: list[str]) -> dict[str, list[str]]:
    """The test files to run, by suite: each a path from the repository root to a test file under a suite's tests/
    that exists. Anything else is refused, so a list that names nothing runnable never passes as if it had run."""
    chosen = {}
    for name in files:
        path = Path(name)
        if path.is_absolute() or ".." in path.parts or len(path.parts) < 3 or path.parts[0] not in SUITES \
                or path.parts[1] != "tests" or not path.name.startswith("test_") or path.suffix != ".py":
            raise ValueError(f"{name}: not a test file under kilearn/tests, cloud/tests or run/tests")
        if not (ROOT / path).is_file():
            raise ValueError(f"{name}: no such test file in the checkout")
        chosen.setdefault(path.parts[0], []).append(path.as_posix())
    return chosen


def licence_problems(distribution, text: bytes) -> list[str]:
    """What an installed distribution lacks of the licence: its metadata naming the file (License-File: LICENSE) and
    the file itself in its dist-info (licenses/LICENSE), the repository's text byte for byte. Apache-2.0 4(a) asks
    for a copy with every redistribution; until 2026-12-05 the wheels said Apache-2.0 and held no text."""
    name = distribution.metadata["Name"]
    problems = []
    named = distribution.metadata.get_all("License-File")
    if named != ["LICENSE"]:
        problems.append(f"{name}: License-File is {named!r}, not ['LICENSE']")
    shipped = distribution.read_text("licenses/LICENSE")
    if shipped is None:
        problems.append(f"{name}: no licenses/LICENSE in its dist-info")
    elif shipped.encode("utf-8") != text:
        problems.append(f"{name}: licenses/LICENSE is not the repository's LICENSE")
    return problems


def typed_problems(distribution) -> list[str]:
    """What an installed distribution lacks of its typing marker: `py.typed` in its package (PEP 561), so a type
    checker reads the package's own annotations. It must be one of the distribution's files: listed in its install
    record and on disk (`Distribution.files` leaves out a listed file that is missing), not a stray file beside it.
    The package is the distribution's name with "-" as "_" (kilearn-run is kilearn_run)."""
    name = distribution.metadata["Name"]
    marker = f"{name.replace('-', '_')}/py.typed"
    installed = {str(path) for path in distribution.files or () if Path(distribution.locate_file(path)).is_file()}
    return [] if marker in installed else [f"{name}: {marker} is not among the files it installed"]


def _halves():
    spec = importlib.util.spec_from_file_location("t0_halves", Path(__file__).resolve().with_name("t0_halves.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forbid-root", action="append", default=[], type=Path)
    parser.add_argument("--require-wheels", action="store_true")
    parser.add_argument("--part", metavar="N/M", help="run one part of each suite, split by test file")
    parser.add_argument("--file", action="append", default=[], metavar="PATH",
                        help="run just this test file (from the repository root); repeat for more")
    parser.add_argument("--suite", choices=("kilearn", "cloud", "run"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    blocked = forbidden_roots(args.forbid_root, args.require_wheels)

    if args.part is not None and args.file:
        parser.error("--part and --file choose the tests two ways; give one")
    try:
        chosen = suite_files(args.file)
    except ValueError as error:
        parser.error(str(error))
    if args.suite is None:
        if args.part is not None:
            halves = _halves()
            try:
                halves.parse(args.part)
            except halves.pytest.UsageError as error:  # a part that names nothing is refused before any suite starts
                parser.error(str(error))
        with tempfile.TemporaryDirectory(prefix="kilearn-verify-") as directory:
            for suite in SUITES:
                if args.file and suite not in chosen:
                    print(f"{suite}: none of the chosen test files is in this suite")
                    continue
                command = [sys.executable, "-I", "-B", str(Path(__file__).resolve()), "--suite", suite]
                for name in chosen.get(suite, ()):
                    command += ["--file", name]
                if args.require_wheels:
                    command.append("--require-wheels")
                if args.part is not None:
                    command += ["--part", args.part]
                for path in blocked:
                    command += ["--forbid-root", str(path)]
                result = subprocess.run(command, cwd=directory, check=False)
                if result.returncode:
                    return result.returncode
        return 0

    violations = []

    def guard(event: str, arguments: tuple) -> None:
        path = arguments[0] if arguments and event in {"open", "os.listdir", "os.scandir", "os.chdir"} else None
        if event == "import" and len(arguments) > 1:
            path = arguments[1]
        if isinstance(path, (str, bytes, os.PathLike)):
            candidate = Path(os.fsdecode(path)).resolve()
            if any(candidate.is_relative_to(root) for root in blocked):
                violations.append((event, str(candidate)))
                raise RuntimeError("Access to a forbidden source root during installation verification")

    sys.addaudithook(guard)
    before = tuple(sys.path)
    import kilearn
    import kilearn_cloud
    import kilearn_run

    assert tuple(sys.path) == before, "Package imports must not alter the import path"
    for module in (kilearn, kilearn_cloud, kilearn_run):
        assert module.__file__ is not None, f"{module.__name__} must resolve to an installed package"
        path = Path(module.__file__).resolve()
        assert not any(path.is_relative_to(root) for root in blocked), path
        if args.require_wheels:
            assert path.is_relative_to(Path(sys.prefix).resolve()), "Expected a non-editable installed wheel"
    if args.require_wheels:
        from importlib import metadata

        text = (ROOT / "LICENSE").read_bytes()
        problems = [p for name in DISTRIBUTIONS for p in licence_problems(metadata.distribution(name), text)]
        problems += [p for name in DISTRIBUTIONS for p in typed_problems(metadata.distribution(name))]
        assert not problems, problems

    import pytest

    part = _halves().Part(args.part) if args.part is not None else None
    targets = [str(ROOT / name) for name in chosen.get(args.suite, ())] or [str(ROOT / args.suite / "tests")]
    code = pytest.main(["-q", "-p", "no:cacheprovider", "--import-mode=importlib", *targets],
                       plugins=[part] if part is not None else [])
    for module in tuple(sys.modules.values()):
        path = getattr(module, "__file__", None)
        if path:
            assert not any(Path(path).resolve().is_relative_to(root) for root in blocked), path
    assert not violations, violations
    if part is not None and code == pytest.ExitCode.NO_TESTS_COLLECTED and part.total > 0 and part.kept == 0:
        print(f"{args.suite}: none of its {part.total} tests is in a file of part {args.part}; another part runs them")
        return 0
    if code == pytest.ExitCode.OK:
        print(f"{args.suite}: installed-package isolation verified")
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
