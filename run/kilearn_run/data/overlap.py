"""Overlap: whether a training text repeats an evaluation's, and how varied a set of texts is.

A `Screen` indexes evaluation records ({"source", "case_id", "texts", "entities", "skeletons"}) and checks a text by
five screens, in this order, reporting the first that hits:

  reserved_entity      a reserved name (the evaluation's own fixtures: people, places) anywhere in the text
  exact_short_prompt   the text's words exactly an evaluation text's words
  13_word_run          a run of `word_run` words (13) in common
  8_gram               a run of `gram` words (8) in common
  masked_skeleton      the same skeleton: names, quotes, links, codes, dates, times, sums and numbers masked
                       (`skeleton`), at least three real words left

The word runs are over `tokenize` (lower-case words, apostrophes kept, by default); pass a model's tokenizer to screen
in its tokens instead. Diversity: `distinct_n` (unique n-grams over all), and two mean pairwise distances over a
sample of pairs, `tfidf_spread` (unigram and bigram TF-IDF cosine) and `bigram_jaccard_spread`.

What is reserved and which words are never masked as names (`protected`) belong to the caller: kilearn ships a
generic list of function words, weekdays and months, and a project adds its own.
"""

from __future__ import annotations

import math
import random
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from statistics import mean
from typing import Any

__all__ = ["Hit", "PROTECTED", "Screen", "bigram_jaccard_spread", "distinct_n", "meaningful", "ngrams", "skeleton",
           "tfidf_spread", "words"]

WORD = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?")
_PLACEHOLDER = re.compile(r"<[a-z]+>")
_URL = re.compile(r"https?://\S+", re.I)
_EMAIL = re.compile(r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b")
_PHONE = re.compile(r"\+?\d[\d\-\s]{6,}\d")
_CODE = re.compile(r"\b[A-Z]{2,10}-\d{2,6}\b")
_FLIGHT = re.compile(r"\b(?:UA|DL|AA|AS|B6|WN|LH|BA|AF|AC|QF|NH|EK)\s?\d{2,4}\b")
_ISO_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_MONTH_DAY = re.compile(
    r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?\s+\d{1,2}(?:st|nd|rd|th)?\b", re.I)
_CURRENCY = re.compile(r"\$\d[\d,]*(?:\.\d+)?\b")
_TIME = re.compile(r"\b\d{1,2}(?::\d{2})?\s*(?:am|pm)\b", re.I)
# A quoted span: a backslash in it always starts an escape (`\\.`), never a character of its own. When it could be
# either, a quote followed by a run of backslashes and no closing quote was tried every way the run splits:
# exponential in the run's length (about 1.6 times longer per backslash).
_QUOTED = re.compile(r"(['\"])(?:\\.|(?!\1)[^\\\n]){1,120}\1")
_NUM = re.compile(r"\b\d+(?::\d+)?(?:\.\d+)?\b")
# Title-case spans of two words or more not at a sentence's start ("Wren Halloway", "San Francisco"), and single ones.
_PROPER_SPAN = re.compile(r"(?<=[a-z0-9,(\s—–-])([A-Z][a-zA-Z0-9'&-]+(?:\s+(?:&\s+)?[A-Z][a-zA-Z0-9'&-]+)+)")
_SINGLE_PROPER = re.compile(r"(?<![.!?\n:])(?<=[a-z0-9,(—–-])(\s+)([A-Z][a-z]{1,24})(?:'s)?\b")

PROTECTED = frozenset({
    "i", "me", "my", "we", "our", "you", "your", "the", "a", "an", "to", "for", "of", "in", "on", "at", "by", "with",
    "from", "and", "or", "not", "all", "any", "new", "old", "yes", "no", "ok", "okay", "hey", "hi", "hello", "thanks",
    "please", "today", "tomorrow", "yesterday", "tonight", "morning", "afternoon", "evening",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "mon", "tue", "tues", "wed", "thu", "thur", "thurs", "fri", "sat", "sun",
    "january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november",
    "december", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
    "am", "pm", "id", "url",
})


def _quotes(text: str) -> str:
    return (text or "").replace("’", "'").replace("‘", "'")


def words(text: str) -> list[str]:
    """Lower-case words (letters and digits, an inner apostrophe kept), curly apostrophes read as straight."""
    return WORD.findall(_quotes(text).lower())


def ngrams(tokens: Sequence[str], n: int) -> set[tuple[str, ...]]:
    return {tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)} if len(tokens) >= n else set()


def skeleton(text: str, entities: Iterable[str] | None = None, *, protected: frozenset[str] | None = None,
             proper_nouns: bool = True) -> str:
    """The text with what varies between two fillings of one template masked: links, emails, phone numbers, codes,
    flight numbers, dates, sums, times, then each of `entities` (longest first; a possessive with it), quoted
    strings, title-case names not at a sentence's start (unless every word is `protected`, by default PROTECTED), and
    numbers. Lower case, single spaces."""
    protected = PROTECTED if protected is None else protected
    t = _quotes(text).replace("“", '"').replace("”", '"')
    for pattern, mark in ((_URL, "<URL>"), (_EMAIL, "<EMAIL>"), (_PHONE, "<PHONE>"), (_CODE, "<CODE>"),
                          (_FLIGHT, "<FLIGHT>"), (_ISO_DATE, "<DATE>"), (_MONTH_DAY, "<DATE>"),
                          (_CURRENCY, "<CURRENCY>"), (_TIME, "<TIME>")):
        t = pattern.sub(mark, t)
    for name in sorted(set(entities or ()), key=len, reverse=True):
        clean = str(name).strip()
        if len(clean) < 2 or clean.lower() in protected:
            continue
        t = re.sub(r"(?i)(?<!\w)" + re.escape(clean) + r"(?:'s)?(?!\w)", "<ENTITY>", t)
    t = _QUOTED.sub("<QUOTE>", t)
    if proper_nouns:
        def span(m: re.Match[str]) -> str:
            s = m.group(1)
            parts = [w.strip("'&") for w in s.split() if w != "&"]
            return s if s.lower() in protected or (parts and all(w.lower() in protected for w in parts)) \
                else "<ENTITY>"

        t = _PROPER_SPAN.sub(span, t)
        t = _SINGLE_PROPER.sub(lambda m: m.group(0) if m.group(2).lower() in protected else f"{m.group(1)}<ENTITY>",
                               t)
    t = _NUM.sub("<NUM>", t)
    t = re.sub(r"<ENTITY>'s\b", "<ENTITY>", t, flags=re.I)
    t = re.sub(r"(?:<ENTITY>\s*){2,}", "<ENTITY> ", t)
    return " ".join(t.lower().split())


def meaningful(skel: str) -> bool:
    """At least three real words once the masks are out: "Yes." and "<entity>?" say nothing of a template. Screen
    indexes and checks only these; a caller that stores skeletons with its records filters them the same way."""
    return len(WORD.findall(_PLACEHOLDER.sub(" ", skel))) >= 3


@dataclass(frozen=True)
class Hit:
    screen: str
    eval_source: str
    eval_case_id: str
    matched_phrase: str


class Screen:
    """The five screens (module docstring) over evaluation `records`. `reserved` are names that may never appear
    (reported as from `reserved_source`); `protected`, the words `skeleton` never masks (by default PROTECTED)."""

    def __init__(self, records: Iterable[Mapping[str, Any]], *, reserved: Sequence[str] = (),
                 reserved_source: str = "reserved", word_run: int = 13, gram: int = 8,
                 tokenize: Callable[[str], list[str]] = words, protected: frozenset[str] | None = None):
        self.reserved, self.reserved_source = tuple(reserved), reserved_source
        self.word_run, self.gram, self.tokenize = word_run, gram, tokenize
        self.protected = PROTECTED if protected is None else protected
        self.names = {"run": f"{word_run}_word_run", "gram": f"{gram}_gram"}
        self.runs: dict[tuple[str, ...], tuple[str, str]] = {}
        self.grams: dict[tuple[str, ...], tuple[str, str]] = {}
        self.exact: dict[tuple[str, ...], tuple[str, str]] = {}
        self.skeletons: dict[str, tuple[str, str]] = {}
        for rec in records:
            where = (str(rec.get("source") or ""), str(rec.get("case_id") or ""))
            entities = rec.get("entities") or None
            for text in rec.get("texts") or []:
                toks = tokenize(text)
                if not toks:
                    continue
                self.exact.setdefault(tuple(toks), where)
                for g in ngrams(toks, word_run):
                    self.runs.setdefault(g, where)
                for g in ngrams(toks, gram):
                    self.grams.setdefault(g, where)
                skel = skeleton(text, entities, protected=self.protected)
                if meaningful(skel):
                    self.skeletons.setdefault(skel, where)
            for skel in rec.get("skeletons") or []:
                if isinstance(skel, str) and meaningful(skel):
                    self.skeletons.setdefault(skel, where)

    def check(self, text: str, *, exact: bool = True, masked: bool = True,
              entities: Sequence[str] | None = None) -> Hit | None:
        """The first screen `text` hits, or None. `exact` and `masked` turn the exact-prompt and skeleton screens on
        (off for short texts that are not prompts, such as a name); `entities` are the names `skeleton` masks."""
        lower = (text or "").lower()
        for name in self.reserved:
            if name in lower:
                return Hit("reserved_entity", self.reserved_source, "reserved_entity", name)
        toks = self.tokenize(text)
        if not toks:
            return None
        if exact and tuple(toks) in self.exact:
            return Hit("exact_short_prompt", *self.exact[tuple(toks)], " ".join(toks))
        for size, index, name in ((self.word_run, self.runs, self.names["run"]),
                                  (self.gram, self.grams, self.names["gram"])):
            for g in ngrams(toks, size):
                if g in index:
                    return Hit(name, *index[g], " ".join(g))
        if masked:
            skel = skeleton(text, entities, protected=self.protected)
            if meaningful(skel) and skel in self.skeletons:
                return Hit("masked_skeleton", *self.skeletons[skel], skel)
        return None


# ---------------------------------------------------------------------------------------------------------- diversity


def distinct_n(token_lists: Iterable[Sequence[str]], n: int) -> float:
    """Unique n-grams over all n-grams, across the lists; 0 when there are none."""
    total, unique = 0, set()
    for toks in token_lists:
        for i in range(len(toks) - n + 1):
            total += 1
            unique.add(tuple(toks[i:i + n]))
    return len(unique) / total if total else 0.0


def _pairs(n: int, max_pairs: int, seed: int) -> list[tuple[int, int]]:
    """Every pair when there are at most `max_pairs`, else `max_pairs` distinct ones drawn at random."""
    if n * (n - 1) // 2 <= max_pairs:
        return [(i, j) for i in range(n) for j in range(i + 1, n)]
    rng, seen, out = random.Random(seed), set(), []
    while len(out) < max_pairs:
        i, j = rng.randrange(n), rng.randrange(n)
        if i == j:
            continue
        pair = (i, j) if i < j else (j, i)
        if pair not in seen:
            seen.add(pair)
            out.append(pair)
    return out


def tfidf_spread(token_lists: Sequence[Sequence[str]], *, max_pairs: int = 2000, seed: int = 17) -> float:
    """The mean of 1 - cosine over pairs of the lists' unigram-and-bigram TF-IDF vectors (smoothed idf)."""
    n = len(token_lists)
    if n < 2:
        return 0.0
    counts, df = [], Counter()
    for toks in token_lists:
        c = Counter(list(toks) + [f"{toks[i]}_{toks[i + 1]}" for i in range(len(toks) - 1)])
        counts.append(c)
        df.update(c.keys())
    idf = {term: math.log((1.0 + n) / (1.0 + f)) + 1.0 for term, f in df.items()}
    vectors = [{t: tf * idf[t] for t, tf in c.items()} for c in counts]
    norms = [math.sqrt(sum(v * v for v in vec.values())) or 1.0 for vec in vectors]
    dists = []
    for i, j in _pairs(n, max_pairs, seed):
        a, b = (vectors[i], vectors[j]) if len(vectors[i]) <= len(vectors[j]) else (vectors[j], vectors[i])
        cos = sum(v * b.get(k, 0.0) for k, v in a.items()) / (norms[i] * norms[j])
        dists.append(max(0.0, min(1.0, 1.0 - cos)))
    return mean(dists) if dists else 0.0


def bigram_jaccard_spread(token_lists: Sequence[Sequence[str]], *, max_pairs: int = 2000, seed: int = 23) -> float:
    """The mean of 1 - Jaccard over pairs of the lists' bigram sets (a one-word list: its word)."""
    n = len(token_lists)
    if n < 2:
        return 0.0
    sets = [{tuple(t[i:i + 2]) for i in range(len(t) - 1)} if len(t) >= 2 else set(t) for t in token_lists]
    dists = []
    for i, j in _pairs(n, max_pairs, seed):
        union = len(sets[i] | sets[j])
        dists.append(0.0 if union == 0 else 1.0 - len(sets[i] & sets[j]) / union)
    return mean(dists) if dists else 0.0
