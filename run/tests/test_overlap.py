"""T0: overlap screens and diversity (kilearn_run.data.overlap) on made-up evaluation records."""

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
