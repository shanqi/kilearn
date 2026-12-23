"""T0: overlap screens and diversity (kilearn_run.data.overlap) on made-up evaluation records."""

import random
import re
import time

import pytest

from kilearn_run.data import overlap as ko

pytestmark = pytest.mark.t0

RECORDS = [
    {"source": "suite-a", "case_id": "a1", "entities": ["Wren Halloway"],
     "texts": ["Please move my dentist appointment with Wren Halloway from Tuesday to the following Thursday at 3pm "
               "and tell her why"]},
    {"source": "suite-b", "case_id": "b1", "texts": ["what is on my list"],
     "skeletons": ["remind <entity> to water the plants at <time>"]},
]


@pytest.fixture
def screen():
    return ko.Screen(RECORDS, reserved=("ostrid fenn",), reserved_source="fixtures")


def test_each_screen_in_order(screen):
    assert screen.check("Ask Ostrid Fenn.") == ko.Hit("reserved_entity", "fixtures", "reserved_entity", "ostrid fenn")
    assert screen.check("What is on my LIST?") == ko.Hit("exact_short_prompt", "suite-b", "b1", "what is on my list")
    hit = screen.check("ok so move my dentist appointment with wren halloway from tuesday to the following thursday at "
                       "3pm please")
    assert hit.screen == "13_word_run" and hit.eval_case_id == "a1"
    hit = screen.check("can you move my dentist appointment with wren halloway from monday")
    assert hit.screen == "8_gram" and hit.matched_phrase == "move my dentist appointment with wren halloway from"
    hit = screen.check("Remind Jonah to water the plants at 7pm")
    assert hit == ko.Hit("masked_skeleton", "suite-b", "b1", "remind <entity> to water the plants at <time>")
    assert screen.check("Remind Jonah to water the plants at 7pm", masked=False) is None
    assert screen.check("what is on my list", exact=False).screen == "masked_skeleton"  # the same text, masked
    assert screen.check("what is on my list", exact=False, masked=False) is None
    assert screen.check("something else entirely, nothing shared") is None and screen.check("") is None
    short = ko.Screen([{"source": "s", "case_id": "c", "texts": ["Yes, Wren."]}])
    assert short.check("Yes, Wren.", exact=False) is None  # "yes, <entity>.": one real word, no template
    assert not ko.meaningful(ko.skeleton("Yes, Wren.")) and ko.meaningful("call <entity> about the <num> forms")


def test_skeleton_masks_what_varies_and_keeps_protected_words():
    s = ko.skeleton("Email sam@example.com the $1,200 invoice INV-2041 by Jan 5, 9:30 am, call +1 415 555 0101, "
                    "see https://a.b/c and \"the deck\" with Juniper Hall", entities=["Sam"])
    assert s == ("email <email> the <currency> invoice <code> by <date>, <time>, call <phone>, see <url> and <quote> "
                 "with <entity>")
    assert ko.skeleton("due 2026-01-05") == "due <phone>"  # the phone pattern runs first and takes an ISO date
    assert ko.skeleton("Lunch with Mirelle on Monday", entities=["Mirelle"]) == "lunch with <entity> on monday"
    assert ko.skeleton("Meet in Seattle") == "meet in <entity>"
    assert ko.skeleton("Meet in Seattle", protected=ko.PROTECTED | {"seattle"}) == "meet in seattle"
    assert ko.skeleton("Book UA 512 for Dec 3rd") == "book <flight> for <date>"


def test_a_quoted_span_is_masked_in_linear_time():
    # A quote, then a run of backslashes, never closed. When a backslash could be an escape or a character of its own,
    # the mask tried every way the run splits: seconds at 36 backslashes, minutes at 50.
    text = 'Say "' + "\\" * 36 + " and go"
    start = time.perf_counter()
    assert ko.skeleton(text) == 'say "' + "\\" * 36 + " and go"
    assert time.perf_counter() - start < 0.5
    # Escapes are data inside a span, which still closes at its first unescaped quote.
    assert ko.skeleton('He said "a \\"deal\\"" twice') == ko.skeleton('He said "a deal" twice') == "he said <quote> twice"
    # A quote whose only closing quote is escaped is no span: the backslash escapes it.
    assert ko.skeleton('Path "C:\\temp\\" here') == 'path "c:\\temp\\" here'


def test_the_quote_mask_is_unchanged_on_text_without_a_backslash():
    # Without a backslash the escape branch never applies, so the mask is a quote, up to 120 other characters on one
    # line, and the same quote: what it was before backslashes were made escapes only.
    plain = re.compile(r"(['\"])(?:(?!\1).){1,120}\1")
    rng = random.Random(7)
    for _ in range(2000):
        text = "".join(rng.choice("ab cd'\"\n.,é—") for _ in range(rng.randint(0, 60)))
        assert ko._QUOTED.sub("<QUOTE>", text) == plain.sub("<QUOTE>", text), text
    long = '"' + "x" * 130 + '"'
    assert ko._QUOTED.sub("<QUOTE>", long) == long  # longer than 120: not a span


def test_a_tokenizer_can_be_passed_in():
    chars = ko.Screen([{"source": "s", "case_id": "c", "texts": ["abcdefgh"]}], tokenize=list, word_run=13, gram=8)
    assert chars.check("xxabcdefghyy").screen == "8_gram"


def test_diversity():
    same = [["a", "b", "c"]] * 3
    assert ko.distinct_n(same, 2) == 2 / 6 and ko.distinct_n([["a"]], 2) == 0.0
    assert ko.tfidf_spread(same) == pytest.approx(0.0, abs=1e-12) and ko.bigram_jaccard_spread(same) == 0.0
    apart = [["a", "b"], ["c", "d"], ["e", "f"]]
    assert ko.tfidf_spread(apart) == 1.0 and ko.bigram_jaccard_spread(apart) == 1.0
    many = [[f"w{i}", f"w{i + 1}"] for i in range(100)]
    assert ko.bigram_jaccard_spread(many, max_pairs=50) == 1.0  # a sample of 50 pairs of the 4,950
    assert ko.tfidf_spread([["x"]]) == 0.0
