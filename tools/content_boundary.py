#!/usr/bin/env python3
"""The content boundary: no tracked file names a private path, or a term its maintainers list as outside the tree.

    python tools/content_boundary.py                  check every tracked file; exit 1 and list the hits
    python tools/content_boundary.py --root DIR       the same for another checkout
    python tools/content_boundary.py --terms FILE     add the terms in FILE to the generic rules
    python tools/content_boundary.py --worktree       screen the working tree even where it differs from HEAD

kilearn is a general training core. Names from the projects built on it do not belong in it:
not in code, docs, review records, file names or test data. This check reads the path of every tracked file and its
content: as UTF-8 when it is, and otherwise byte for byte (latin-1) and as UTF-16 in both byte orders, so a term in a
file with one bad byte, or in UTF-16, is still found. It reads the tree, not the history: commit messages and
removed files are outside it.

What is pushed is the commit, and what is read is the working tree, so the command refuses (exit 2) a root whose
tracked files differ from HEAD, naming how many, unless `--worktree` asks for the working tree as it is; and it
refuses (exit 2) a root that is not the top folder of a git checkout, whose tracked files it cannot list. Exit 1
means hits, 0 none.

Two sources of rules:
- GENERIC, in this file: regular expressions that name nothing themselves, a home directory and a mount.
- A terms file, outside the tree, for anything specific to the projects that use kilearn: words (names) and regular
  expressions (the shape of a host name, say). `--terms FILE` names it, or the environment variable
  KILEARN_BOUNDARY_TERMS; with neither, the generic rules run alone and the command says so. A terms file that is named
  and cannot be read is an error, never a silent pass. Its form (JSON):

      {"schema": "kiln.content-boundary.terms/1",
       "words": [{"rule": "product name", "match": "substring", "word": "Example"}, ...],
       "patterns": [{"rule": "host name", "regex": "\\\\bhost-[0-9]{3}\\\\b"}, ...]}

A generic hit prints as `path:line: rule: text`. A terms-file hit prints as `path:line:column: words[2]`: the file,
the line (0 for the path itself), the column and the label of the terms file's entry, never the text it matched or
the entry's rule name. Any stretch of a printed path, or of a generic hit's text, that a terms-file rule matches is
written as asterisks, so the output never holds a term.

A word matches case-insensitively, either as a whole token or, for `substring`, anywhere inside a token. A token is
a maximal run of ASCII letters and digits (so `_`, `-`, `'` and `/` separate tokens), and each part of a run split
where a lower-case letter meets an upper-case one or a letter meets a digit (`NameTool`, `name2`). A token word
also matches with one trailing `s` (`names`: a plural, or a possessive written without its apostrophe). A name joined
to other lower-case letters (`nametool`) is not found by a token word; a short name is a token word because, as a
substring, it would match ordinary words.

A third-party file that a NOTICE.json pins by name and sha256 is skipped while its bytes match the pin; a changed
byte puts it back under the check. Only a NOTICE.json in a VENDORED directory counts, and only for a file in its own
directory. Only the Python standard library is used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENV = "KILEARN_BOUNDARY_TERMS"  # names a terms file outside the tree
SCHEMA = "kiln.content-boundary.terms/1"
VENDORED = ("kilearn/tests/fixtures/tokenizers/",)  # where a NOTICE.json may pin third-party files

GENERIC = {
    "home directory": re.compile(r"/Users/[A-Za-z]|/home/(?!runner/)[a-z][a-z0-9_-]*/"),  # runner: GitHub's own
    "mount": re.compile(r"/(?:Volumes)/"),  # grouped so that this line does not match itself
}


class Terms:
    """A terms file's rules, each under the label of its entry (`words[2]`, `patterns[0]`): words by kind of match
    (lower case -> label), and regular expressions (label -> pattern). A hit is reported by that label, never by the
    entry's rule name or the text it matched."""

    def __init__(self, token: dict[str, str] | None = None, substring: dict[str, str] | None = None,
                 patterns: dict[str, re.Pattern] | None = None, source: str | None = None):
        self.token, self.substring = token or {}, substring or {}
        self.patterns, self.source = patterns or {}, source

    def __len__(self) -> int:
        return len(self.token) + len(self.substring) + len(self.patterns)

    @classmethod
    def of(cls, document: dict, source: str | None = None) -> "Terms":
        """Terms from a parsed terms file; a malformed one raises ValueError, naming the entry and never a word."""
        if not isinstance(document, dict) or document.get("schema") != SCHEMA:
            raise ValueError(f"a terms file is a JSON object with \"schema\": \"{SCHEMA}\"")
        unknown = set(document) - {"schema", "words", "patterns"}
        if unknown:
            raise ValueError(f"a terms file has no field {sorted(unknown)[0]!r}")
        token, substring, patterns = {}, {}, {}
        for i, row in enumerate(document.get("words", [])):
            if not isinstance(row, dict) or set(row) != {"rule", "match", "word"}:
                raise ValueError(f"words[{i}]: an entry is {{rule, match, word}}")
            rule, match, word = row["rule"], row["match"], row["word"]
            if not isinstance(rule, str) or not rule.strip():
                raise ValueError(f"words[{i}]: name the rule")
            if not isinstance(word, str) or not re.fullmatch(r"[A-Za-z0-9]+", word):
                raise ValueError(f"words[{i}]: a word is letters and digits only (tokens split on everything else)")
            if match not in ("token", "substring"):
                raise ValueError(f"words[{i}]: match is 'token' or 'substring'")
            table = token if match == "token" else substring
            if word.lower() in table:
                raise ValueError(f"words[{i}]: listed twice")
            table[word.lower()] = f"words[{i}]"
        for i, row in enumerate(document.get("patterns", [])):
            if not isinstance(row, dict) or set(row) != {"rule", "regex"}:
                raise ValueError(f"patterns[{i}]: an entry is {{rule, regex}}")
            rule, regex = row["rule"], row["regex"]
            if not isinstance(rule, str) or not rule.strip():
                raise ValueError(f"patterns[{i}]: name the rule")
            try:
                pattern = re.compile(regex)
            except (re.error, TypeError) as exc:
                raise ValueError(f"patterns[{i}]: not a regular expression") from exc
            if pattern.search(""):
                raise ValueError(f"patterns[{i}]: matches an empty line, so every line")
            patterns[f"patterns[{i}]"] = pattern
        return cls(token, substring, patterns, source)

    @classmethod
    def read(cls, path: str | Path) -> "Terms":
        try:
            document = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"{path}: not a readable JSON terms file ({type(exc).__name__})") from exc
        return cls.of(document, source=str(path))

    @classmethod
    def named(cls, path: str | Path | None = None, environ=os.environ) -> "Terms | None":
        """The terms file `path` names, else the one the environment names, else None (the generic rules alone)."""
        path = path or environ.get(ENV) or None
        return cls.read(path) if path else None


class Scanner:
    """Hits in one line of text. A generic hit is (rule, the text it matched, column); a terms-file hit is (the
    entry's label, None, column), so that nothing downstream can print what a terms-file rule matched."""

    def __init__(self, terms: Terms | None = None, generic=GENERIC):
        self.terms = terms if terms is not None else Terms()
        self.generic = generic
        self._seen = {}

    def _token_hits(self, token: str) -> list[str]:
        if token not in self._seen:  # tokens repeat; each distinct one is looked up once
            hits = []
            label = self.terms.token.get(token) or (self.terms.token.get(token[:-1]) if token.endswith("s") else None)
            if label:
                hits.append(label)
            hits += [label for word, label in self.terms.substring.items() if word in token]
            self._seen[token] = hits
        return self._seen[token]

    def _run_hits(self, run: str) -> list[str]:
        """The labels a run of letters and digits hits, through the run itself or any of its parts."""
        tokens = dict.fromkeys(part.lower() for part in [run, *PARTS.findall(run)])
        return list(dict.fromkeys(label for token in tokens for label in self._token_hits(token)))

    def _terms_spans(self, text: str) -> list[tuple[str, int, int]]:
        spans = [(label, m.start(), m.end()) for label, p in self.terms.patterns.items() for m in p.finditer(text)]
        if self.terms.token or self.terms.substring:
            for m in RUN.finditer(text):
                spans += [(label, m.start(), m.end()) for label in self._run_hits(m.group(0))]
        return spans

    def line(self, text: str) -> list[tuple[str, str | None, int]]:
        found = []
        for name, pattern in self.generic.items():
            found += [(name, self.mask(m.group(0)), m.start() + 1) for m in pattern.finditer(text)]
        found += [(label, None, start + 1) for label, start, _ in self._terms_spans(text)]
        return found

    def mask(self, text: str) -> str:
        """`text` with every stretch a terms-file rule matches written as asterisks: what a path, or a generic hit's
        text, may show."""
        spans = self._terms_spans(text)
        if not spans:
            return text
        chars = list(text)
        for _, start, end in spans:
            chars[start:end] = "*" * (end - start)
        return "".join(chars)


# A run of letters and digits, and its parts: a word in lower case, one starting with a capital, a run of capitals,
# or a number.
RUN = re.compile(r"[A-Za-z0-9]+")
PARTS = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|[0-9]+")


def texts(raw: bytes) -> list[tuple[str, str]]:
    """What a file's content is read as, each with its label for a hit: UTF-8 when it is, and otherwise latin-1
    (every byte one character, so text with a bad byte shows its ASCII as written); and UTF-16 in both byte orders
    when it is not UTF-8 or holds a NUL (UTF-16 of ASCII text without a byte-order mark is valid UTF-8, a NUL between
    letters)."""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        readings = [(" (read as latin-1)", raw.decode("latin-1"))]
    else:
        readings = [("", text)]
        if "\x00" not in text:
            return readings
    # A byte-order mark reads as a character no token holds, so it needs no stripping.
    return readings + [(f" (read as {codec})", raw.decode(codec, errors="replace"))
                       for codec in ("utf-16-le", "utf-16-be")]


def pinned(root: Path, tracked: list[str], vendored=VENDORED) -> set[str]:
    """Tracked files a NOTICE.json in a `vendored` directory pins (third-party) whose bytes still match the pin. A pin
    names a file in the notice's own directory: a path with another directory in it pins nothing."""
    keep, names = set(), set(tracked)
    for notice in (p for p in tracked if Path(p).name == "NOTICE.json" and p.startswith(tuple(vendored))):
        files = json.loads((root / notice).read_text(encoding="utf-8")).get("files", {})
        for name, pin in files.items():
            if not isinstance(name, str) or Path(name).name != name or name in ("", ".", ".."):
                continue
            path = str(Path(notice).parent / name)
            raw = (root / path).read_bytes() if path in names and (root / path).is_file() else None
            if raw is not None and isinstance(pin, dict) and hashlib.sha256(raw).hexdigest() == pin.get("sha256"):
                keep.add(path)
    return keep


def _hit(path: str, number: int, rule: str, text: str | None, column: int, reading: str = "") -> str:
    """A generic hit as `path:line: rule: text`; a terms-file hit as `path:line:column: label`, without its text."""
    if text is None:
        return f"{path}:{number}:{column}: {rule}{reading}"
    return f"{path}:{number}: {rule}: {text}{reading}"


def check(root: Path, terms: Terms | None = None, generic=GENERIC) -> list[str]:
    """Every hit under `root`; line 0 is the path itself. A generic hit reads `path:line: rule: text`. A terms-file
    hit reads `path:line:column: label`, the label naming the terms file's entry (`words[2]`), and never shows the
    text it matched; nor does any path or generic text printed beside it (`mask`). Without `terms`, the generic
    rules alone."""
    root = Path(root).resolve()
    tracked = [p for p in subprocess.run(["git", "ls-files", "-z"], cwd=root, capture_output=True, check=True)
               .stdout.decode("utf-8").split("\0") if p]
    scanner = Scanner(terms, generic)
    skip = pinned(root, tracked)
    hits = []
    for path in tracked:
        shown = scanner.mask(path)
        hits += [_hit(shown, 0, rule, text, column) for rule, text, column in scanner.line(path)]
        if path in skip or not (root / path).is_file():
            continue
        found = []
        for reading, content in texts((root / path).read_bytes()):
            for number, line in enumerate(content.split("\n"), 1):
                found += [_hit(shown, number, rule, text, column, reading)
                          for rule, text, column in scanner.line(line)]
        hits += list(dict.fromkeys(found))
    return hits


def unscreened(root: Path, worktree: bool = False) -> str | None:
    """Why the tracked files under `root` cannot be screened as what would be pushed, or None: `root` is not the top
    folder of a git checkout, or (unless `worktree`) tracked files differ from HEAD, staged or not."""
    def git(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(["git", *args], cwd=root, capture_output=True, check=False)

    try:
        top = git("rev-parse", "--show-toplevel")
    except OSError:  # no such folder, or no git
        top = None
    if top is None or top.returncode != 0:
        return "is not a git checkout"
    if Path(top.stdout.decode("utf-8").strip()).resolve() != Path(root).resolve():
        return "is not a git checkout: it is a folder inside one; give the checkout's top folder"
    if worktree:
        return None
    entries = iter(git("status", "--porcelain=v1", "-z", "--untracked-files=no").stdout.decode("utf-8").split("\0"))
    differ = 0
    for entry in entries:
        if entry:
            differ += 1
            if entry[0] in "RC":  # a rename or copy: its source path follows
                next(entries, None)
    if differ:
        return (f"has {differ} tracked file(s) that differ from HEAD; what is pushed is the commit: commit them, or "
                "pass --worktree to screen the working tree as it is")
    return None


def main(argv: list[str] | None = None, environ=os.environ) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--terms", type=Path, help=f"a terms file (default: the file ${ENV} names, if set)")
    parser.add_argument("--worktree", action="store_true",
                        help="screen the working tree as it is, where tracked files differ from HEAD too")
    args = parser.parse_args(argv)
    try:
        terms = Terms.named(args.terms, environ)
    except ValueError as exc:
        print(f"content boundary: {exc}", file=sys.stderr)
        return 2
    why = unscreened(args.root, args.worktree)
    if why is not None:
        print(f"content boundary: {Scanner(terms).mask(str(args.root))} {why}", file=sys.stderr)
        return 2
    hits = check(args.root, terms)
    for hit in hits:
        print(hit)
    rules = (f"the generic rules and {len(terms)} term(s) from a terms file" if terms is not None
             else f"the generic rules alone (no --terms, and ${ENV} is not set)")
    print(f"content boundary: {len(hits)} hit(s) in the tracked files of {args.root.resolve().name}, under {rules}",
          file=sys.stderr)
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main())
