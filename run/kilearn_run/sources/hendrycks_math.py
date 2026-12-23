r"""MATH (Hendrycks et al. 2021) as chat SFT and as a benchmark: 7,500 train and 5,000 test problems of competition
mathematics in seven subjects and five levels, each with a worked solution in LaTeX whose answer is in `\boxed{}`.
Two train problems have an empty box and are left out, so the train split is 7,498 problems.

The files are read from `EleutherAI/hendrycks_math` (MIT), a copy of the dataset: the authors' own repository on
the hub, `hendrycks/competition_math`, was disabled after a copyright takedown notice from Art of Problem Solving
dated 2025-01-02.

A problem's gold answer is the content of the last `\boxed{}` of its solution. The question is asked with an answer
line, as GSM8K's is, and the gold conversation is the solution followed by that line, so a model trained on the
dataset's own solutions learns the format the probe reads. A row's group is its level (`Level 1` to `Level 5`), and
its `subject` the stratum a probe's items are drawn by (`STRATUM`): its ids sort by subject, so the first problems of
a split are algebra's.

Answers are compared as text after a normalisation, the rules of the dataset's own repository
(`hendrycks/math`, `math_equivalence.py`, MIT) written again here with a few more: `\dfrac` and `\tfrac` are
`\frac`, `\frac12` is `\frac{1}{2}`, `1/2` and `0.5` are `\frac{1}{2}`, `\left`, `\right`, spaces, degrees, dollar
and percent signs and a trailing unit in `\text{}` are dropped, `x = 3` is `3`, `1,000` is `1000`. Two answers that
are both plain numbers or fractions of integers are compared as numbers.

The base models' wrong rows were read by hand (a sample of 60 of the 9B's: about a third were right answers
in another writing), and the rules that follow come from that reading. `a/b` is a fraction wherever it stands, so
inside a tuple, an interval or a matrix too; `bmatrix` is `pmatrix`; `(D)` is `D`; `<answer>5</answer>`, which a
model writes when it takes the answer line's `<answer>` literally, is `5`; the signs for infinity, union, pi and
minus are their LaTeX commands. Two tuples or intervals are the same when their brackets are and their parts are,
in order; two lists without brackets (`8, -112`) when their parts are, in any order. A base written on one side
only (`4343_6` for `4343`) and a unit on one side only (`12 cm` for `12`) do not make an answer wrong.

This is still a lower bound: an answer that is right in another form (`2^{-1}` for `\frac{1}{2}`,
`2000(\sqrt{2}-1)` for `2000\sqrt{2}-2000`) is scored wrong, by the same rule for every model.
"""

from __future__ import annotations

import re
from fractions import Fraction
from pathlib import Path
from typing import Iterator

import pyarrow.parquet as pq

from kilearn_run.data.chat import Conversation
from kilearn_run.data.compiled import DatasetError
from kilearn_run.sources import hub

__all__ = ["NAME", "REPO", "conversations", "read_answer", "same_answer", "source_record", "verify"]


NAME = "math"
REPO = "EleutherAI/hendrycks_math"
REVISION = "21a5633873b6a120296cce3e2df9d5550074f4a3"  # the repository commit, pinned 2026-11-10
FILES = {
    "algebra/train-00000-of-00001.parquet": {
        "sha256": "73347f5b55869f21ff094361025dbd12d291e971aa4d72142eacee10438e449f", "bytes": 505186},
    "algebra/test-00000-of-00001.parquet": {
        "sha256": "0e04a850dac9cfc758eac0c80afd2d0cc65e29ea72f916c8ac1045b12af937f5", "bytes": 353114},
    "counting_and_probability/train-00000-of-00001.parquet": {
        "sha256": "d37ae017930df41678edee50dcde18c17fb06afaff9eb505c1b95f1002bfcb31", "bytes": 329354},
    "counting_and_probability/test-00000-of-00001.parquet": {
        "sha256": "c324818949c75a6227c0328a8499d58023cbbf6757cfc1736f5ab24cc8d87966", "bytes": 175032},
    "geometry/train-00000-of-00001.parquet": {
        "sha256": "9dbf5e5b55499e696e0ba72da9d85d4f0be3acbf7eaa6cb014b0fc78bb63784f", "bytes": 549388},
    "geometry/test-00000-of-00001.parquet": {
        "sha256": "98720f3a8134ad9784fd8951195245264495df03ffc5c9485a9a54ff5ae2431a", "bytes": 263835},
    "intermediate_algebra/train-00000-of-00001.parquet": {
        "sha256": "0c87f3798ebdfb915b1f9b6fc13c1a8d064c3cb91631ccbe85b83ed5d71150f6", "bytes": 575154},
    "intermediate_algebra/test-00000-of-00001.parquet": {
        "sha256": "e859f72486c951c2017da880541ca729940eaa986b0364eb23e238983df9bfeb", "bytes": 394797},
    "number_theory/train-00000-of-00001.parquet": {
        "sha256": "81c08649149b39811f2d1d7ddf5dfccf6c4c8044a2e169cfb24db09160c941f4", "bytes": 308653},
    "number_theory/test-00000-of-00001.parquet": {
        "sha256": "ba156c9c9fa2040836ba12135fd964e6e67d6bccd8c469ec4a3ad941f8f6fbe9", "bytes": 182003},
    "prealgebra/train-00000-of-00001.parquet": {
        "sha256": "765b526fb5c0b8385cb7be2c16bf4f6f28cf71f2bc15c826abfbb5fa7f8616cc", "bytes": 383626},
    "prealgebra/test-00000-of-00001.parquet": {
        "sha256": "301e5d8ade5c7b5038032532e498bdc9dca799e7f1061a63f2e7d980803240cc", "bytes": 267729},
    "precalculus/train-00000-of-00001.parquet": {
        "sha256": "28bb1ff95525c8d32521509bef91de76339659f5467a381e6e8deea204538f0e", "bytes": 353745},
    "precalculus/test-00000-of-00001.parquet": {
        "sha256": "da37474ba3761ae5727af3844a7ba963a735bd6a14c65e6137593669a4fe3b9c", "bytes": 242241},
}
ANSWER_LINE = "Finish with the final answer alone on the last line, in the form: #### <answer>"
APART: tuple[str, ...] = ()
STRATUM = "subject"  # the meta key a probe's items are drawn stratified by (`kilearn_run.data.compiled.draw`)
WRAPPERS = ("\\text", "\\textbf", "\\textit", "\\mbox", "\\mathrm", "\\mathbf", "\\boxed", "\\fbox")
THOUSANDS = re.compile(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?")
PLAIN = re.compile(r"-?\d+(?:\.\d+)?")
FRACTION = re.compile(r"(-?)\\frac\{(-?\d+)\}\{(\d+)\}")
INLINE = re.compile(r"(?<![\d.])(\d+)/(\d+)(?![\d.{])")
TAGGED = re.compile(r"<(\w+)>(.*)</\1>|<([^<>]+)>")
CHOICE = re.compile(r"\(([A-Za-z])\)")
BASE = re.compile(r"_\{?\w+\}?$")
UNIT = re.compile(r"(?<=[\d})])[A-Za-z]{2,}(?:\^\{?[23]\}?)?$")
SIGNS = (("\u221e", "\\infty"), ("\u222a", "\\cup"), ("\u2229", "\\cap"), ("\u03c0", "\\pi"), ("\u2212", "-"),
         ("\u00b0", ""), ("\u221a", "\\sqrt"), ("bmatrix", "pmatrix"), ("{,}", ","))


def braced(text: str, start: int) -> tuple[str, int] | None:
    """The content of the brace group that opens at `start`, and the position after it."""
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1:i], i + 1
    return None


def boxed(text: str) -> str | None:
    r"""The content of the last `\boxed{...}` (or `\fbox{...}`, or `\boxed 5`) in the text."""
    at = max(text.rfind("\\boxed"), text.rfind("\\fbox"))
    if at < 0:
        return None
    rest = at + (len("\\boxed") if text.startswith("\\boxed", at) else len("\\fbox"))
    stripped = text[rest:].lstrip()
    if stripped.startswith("{"):
        found = braced(stripped, 0)
        return found[0].strip() if found else None
    word = re.match(r"[^\s$]+", stripped)
    return word.group(0) if word else None


def unwrapped(s: str) -> str:
    r"""`\text{x}`, `\boxed{x}` and the like around the whole answer or inside it become `x`."""
    for wrapper in WRAPPERS:
        while (at := s.find(wrapper + "{")) >= 0:
            found = braced(s, at + len(wrapper))
            if found is None:
                break
            s = s[:at] + found[0] + s[found[1]:]
    return s


def fixed_fractions(s: str) -> str:
    r"""`\frac12` and `\frac1{2}` written with both braces."""
    parts = s.split("\\frac")
    out = parts[0]
    for part in parts[1:]:
        out += "\\frac"
        if part.startswith("{"):  # `\frac{a}b` too
            first = braced(part, 0)
            rest = part[first[1]:] if first else ""
            if rest and rest[0] not in "{ ":
                part = part[:first[1]] + "{" + rest[0] + "}" + rest[1:]
            out += part
        elif len(part) < 2:
            out += part
        elif part[1] == "{":
            out += "{" + part[0] + "}" + part[1:]
        else:
            out += "{" + part[0] + "}{" + part[1] + "}" + part[2:]
    return out


def fixed_roots(s: str) -> str:
    r"""`\sqrt3` written `\sqrt{3}`."""
    return re.sub(r"\\sqrt([^{\[])", r"\\sqrt{\1}", s)


def normal(answer: str) -> str:
    """An answer in the form two equal answers share (the module's docstring lists the rules)."""
    s = answer.strip().strip("*`").strip()
    tagged = TAGGED.fullmatch(s)
    if tagged:
        s = (tagged[2] if tagged[3] is None else tagged[3]).strip()
    for sign, command in SIGNS:
        s = s.replace(sign, command)
    for opening, closing in (("\\(", "\\)"), ("\\[", "\\]"), ("$$", "$$"), ("$", "$")):
        if s.startswith(opening) and s.endswith(closing) and len(s) >= len(opening) + len(closing):
            s = s[len(opening):len(s) - len(closing)].strip()
    s = s.replace("\n", "").replace("\\!", "").replace("\\,", "").replace("\\;", "").replace("\\ ", "")
    s = s.replace("\\\\", "\\").replace("tfrac", "frac").replace("dfrac", "frac")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("^{\\circ}", "").replace("^\\circ", "").replace("\\$", "").replace("$", "")
    if "\\text{ " in s:  # a unit after the answer
        s = s.split("\\text{ ")[0]
    s = unwrapped(s).replace("\\%", "").replace("%", "")
    s = s.replace(" .", " 0.").replace("{.", "{0.")
    if s.startswith("."):
        s = "0" + s
    sides = s.split("=")
    if len(sides) == 2 and len(sides[0].strip()) <= 2:  # `x = 3` answers `3`
        s = sides[1]
    s = fixed_roots(s).replace(" ", "")
    s = fixed_fractions(s)
    if THOUSANDS.fullmatch(s):
        s = s.replace(",", "")
    if s.endswith(".") and not s.endswith(".."):
        s = s[:-1]
    s = INLINE.sub(r"\\frac{\1}{\2}", s)
    choice = CHOICE.fullmatch(s)
    return choice[1] if choice else s


def number(normalised: str) -> Fraction | None:
    """A normalised answer that is a plain number or a fraction of integers, as a number."""
    try:
        if PLAIN.fullmatch(normalised):
            return Fraction(normalised)
        found = FRACTION.fullmatch(normalised)
        if found:
            value = Fraction(int(found[2]), int(found[3]))
            return -value if found[1] else value
    except ZeroDivisionError:
        pass
    return None


def read_answer(text: str) -> str | None:
    r"""The answer a reply gives: what follows its last `####` on that line, else its last `\boxed{}`."""
    if "####" in text:
        tail = text.rsplit("####", 1)[1].strip()
        if tail:
            return tail.splitlines()[0].strip()
    return boxed(text)


def parts(s: str) -> list[str]:
    """A normalised answer cut at its commas outside every bracket."""
    out, depth, start = [], 0, 0
    for i, ch in enumerate(s):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == "," and depth == 0:
            out.append(s[start:i])
            start = i + 1
    return [*out, s[start:]]


def enclosed(s: str) -> bool:
    """True for `(1,2)` and `[0,1)`, whose first bracket closes at the end; false for `(1,2)+(3,4)`."""
    if len(s) < 2 or s[0] not in "([" or s[-1] not in ")]":
        return False
    depth = 0
    for i, ch in enumerate(s):
        depth += (ch in "([{") - (ch in ")]}")
        if depth == 0:
            return i == len(s) - 1
    return False


def same_form(a: str, b: str) -> bool:
    """Two normalised answers that are one text, one number, one tuple part by part, or one list in any order."""
    if a == b:
        return True
    x, y = number(a), number(b)
    if x is not None or y is not None:
        return x == y
    if enclosed(a) and enclosed(b):
        inner_a, inner_b = parts(a[1:-1]), parts(b[1:-1])
        return (a[0], a[-1]) == (b[0], b[-1]) and len(inner_a) == len(inner_b) > 1 and all(
            same_form(p, q) for p, q in zip(inner_a, inner_b))
    left, right = parts(a), parts(b)
    if len(left) != len(right) or len(left) < 2:
        return False
    for p in left:  # a list in any order: every part of one is a part of the other, each used once
        match = next((i for i, q in enumerate(right) if same_form(p, q)), None)
        if match is None:
            return False
        del right[match]
    return True


def same_answer(got: str | None, gold: str | None) -> bool:
    if got is None or gold is None:
        return False
    a, b = normal(got), normal(gold)
    if same_form(a, b):
        return True
    if (BASE.search(a) is None) != (BASE.search(b) is None):  # the base written on one side only
        a, b = BASE.sub("", a), BASE.sub("", b)
    if (UNIT.search(a) is None) != (UNIT.search(b) is None):  # `12cm` answers `12`, and `25` answers `25km`
        a, b = UNIT.sub("", a), UNIT.sub("", b)
    return same_form(a, b)


def verify(data_dir: str | Path) -> dict:
    return hub.verify(data_dir, name=NAME, repo=REPO, revision=REVISION, files=FILES)


def source_record(data_dir: str | Path, *, instruction: str | None = None) -> dict:
    record = verify(data_dir)
    return record if not instruction else record | {"instruction": instruction}


def conversations(data_dir: str | Path, *, limit_per_split: int | None = None,
                  instruction: str | None = None) -> Iterator[Conversation]:
    """Every problem, subject by subject: the problem is the user turn, the solution with the answer line the
    assistant turn. `limit_per_split` is per subject and split."""
    data_dir = Path(data_dir)
    verify(data_dir)
    for remote in FILES:
        subject, split = remote.split("/")[0], remote.split("/")[1].split("-")[0]
        rows = pq.read_table(data_dir / hub.local_name(remote),
                             columns=["problem", "level", "solution"]).to_pylist()
        for i, row in enumerate(rows):
            if limit_per_split is not None and i >= limit_per_split:
                break
            problem, solution = row["problem"], row["solution"]
            if not isinstance(problem, str) or not problem.strip() or not isinstance(solution, str):
                raise DatasetError("source.row", f"{subject} {split} row {i} has no problem or solution")
            gold = boxed(solution)
            if gold is None:
                raise DatasetError("source.answer", f"{subject} {split} row {i}: the solution has no \\boxed answer")
            if not gold:  # two train problems of number theory (rows 661 and 663) have an empty box: no gold answer
                continue
            yield Conversation(id=f"math-{split}-{subject}-{i:05d}", split=split,
                               messages=({"role": "user", "content": hub.prompt(problem.strip(), instruction)},
                                         {"role": "assistant", "content": f"{solution.strip()}\n#### {gold}"}),
                               meta={"source": NAME, "row": i, "final_answer": gold, "group": row["level"],
                                     "subject": subject})
