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


# Every verdict the fixture screen gave before text was read in any script and case (main at 2151af9), for each text
# the tests above check in its own case, lower, UPPER and Title case: with (exact, masked) on and on, off and on, on
# and off, off and off. E exact_short_prompt, R 13_word_run, G 8_gram, S masked_skeleton, N reserved_entity, - none;
# then the case it names.
ASCII_VERDICTS = {
    'Please move my dentist appointment with Wren Halloway from Tuesday to the following Thursday at 3pm and tell her why': 'E:a1 R:a1 E:a1 R:a1',
    'please move my dentist appointment with wren halloway from tuesday to the following thursday at 3pm and tell her why': 'E:a1 R:a1 E:a1 R:a1',
    'PLEASE MOVE MY DENTIST APPOINTMENT WITH WREN HALLOWAY FROM TUESDAY TO THE FOLLOWING THURSDAY AT 3PM AND TELL HER WHY': 'E:a1 R:a1 E:a1 R:a1',
    'Please Move My Dentist Appointment With Wren Halloway From Tuesday To The Following Thursday At 3Pm And Tell Her Why': 'E:a1 R:a1 E:a1 R:a1',
    'what is on my list': 'E:b1 S:b1 E:b1 -',
    'WHAT IS ON MY LIST': 'E:b1 - E:b1 -',
    'What Is On My List': 'E:b1 - E:b1 -',
    'Ask Ostrid Fenn.': 'N:reserved_entity N:reserved_entity N:reserved_entity N:reserved_entity',
    'ask ostrid fenn.': 'N:reserved_entity N:reserved_entity N:reserved_entity N:reserved_entity',
    'ASK OSTRID FENN.': 'N:reserved_entity N:reserved_entity N:reserved_entity N:reserved_entity',
    'What is on my LIST?': 'E:b1 - E:b1 -',
    'what is on my list?': 'E:b1 - E:b1 -',
    'WHAT IS ON MY LIST?': 'E:b1 - E:b1 -',
    'What Is On My List?': 'E:b1 - E:b1 -',
    'ok so move my dentist appointment with wren halloway from tuesday to the following thursday at 3pm please': 'R:a1 R:a1 R:a1 R:a1',
    'OK SO MOVE MY DENTIST APPOINTMENT WITH WREN HALLOWAY FROM TUESDAY TO THE FOLLOWING THURSDAY AT 3PM PLEASE': 'R:a1 R:a1 R:a1 R:a1',
    'Ok So Move My Dentist Appointment With Wren Halloway From Tuesday To The Following Thursday At 3Pm Please': 'R:a1 R:a1 R:a1 R:a1',
    'can you move my dentist appointment with wren halloway from monday': 'G:a1 G:a1 G:a1 G:a1',
    'CAN YOU MOVE MY DENTIST APPOINTMENT WITH WREN HALLOWAY FROM MONDAY': 'G:a1 G:a1 G:a1 G:a1',
    'Can You Move My Dentist Appointment With Wren Halloway From Monday': 'G:a1 G:a1 G:a1 G:a1',
    'Remind Jonah to water the plants at 7pm': 'S:b1 S:b1 - -',
    'remind jonah to water the plants at 7pm': '- - - -',
    'REMIND JONAH TO WATER THE PLANTS AT 7PM': '- - - -',
    'Remind Jonah To Water The Plants At 7Pm': '- - - -',
    'something else entirely, nothing shared': '- - - -',
    'SOMETHING ELSE ENTIRELY, NOTHING SHARED': '- - - -',
    'Something Else Entirely, Nothing Shared': '- - - -',
    '': '- - - -',
    'Yes, Wren.': '- - - -',
    'yes, wren.': '- - - -',
    'YES, WREN.': '- - - -',
}


def test_every_verdict_on_the_ascii_fixtures_is_the_one_it_was(screen):
    code = {"exact_short_prompt": "E", "13_word_run": "R", "8_gram": "G", "masked_skeleton": "S",
            "reserved_entity": "N"}
    for text, want in ASCII_VERDICTS.items():
        got = []
        for kw in ({}, {"exact": False}, {"masked": False}, {"exact": False, "masked": False}):
            hit = screen.check(text, **kw)
            got.append("-" if hit is None else f"{code[hit.screen]}:{hit.eval_case_id}")
        assert " ".join(got) == want, text


def test_ascii_text_is_read_in_the_words_it_always_was():
    """On ASCII the word rule is the one the screens had: lower-case letters and digits, an inner apostrophe kept."""
    rule = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?")
    assert ko.WORD.pattern == rule.pattern  # the name an importer may hold still means what it meant
    rng = random.Random(3)
    texts = [t for record in RECORDS for t in record["texts"]] + list(ASCII_VERDICTS)
    texts += ["".join(chr(rng.randrange(128)) for _ in range(rng.randrange(60))) for _ in range(2000)]
    texts += ["".join(rng.choice("aZ09'’ _-.") for _ in range(rng.randrange(30))) for _ in range(2000)]
    for text in texts:
        assert ko.words(text) == rule.findall(text.replace("’", "'").lower()), text
    assert ko.words("Don’t ROCK'n'roll, snake_case 3PM") == ["don't", "rock'n", "roll", "snake", "case", "3pm"]


def test_a_reserved_name_is_found_in_any_case_and_unicode_form():
    found = ko.Screen([], reserved=("Ostrid Fenn",)).check("Ask Ostrid Fenn.")  # None before: the name kept its case
    assert found == ko.Hit("reserved_entity", "reserved", "reserved_entity", "Ostrid Fenn")  # reported as given
    lower = ko.Screen([], reserved=("ostrid fenn",))
    for text in ("ASK OSTRID FENN", "ask ｏｓｔｒｉｄ ｆｅｎｎ", "Ostrid Fenn’s notes"):  # full-width letters: NFKC
        assert lower.check(text).screen == "reserved_entity", text
    assert ko.Screen([], reserved=("Straße",)).check("STRASSE 4") is not None  # case folding, not lower case
    assert ko.Screen([], reserved=("Ölund",)).check("ölund") is not None
    assert lower.check("Ostrid Fennimore").matched_phrase == "ostrid fenn"  # anywhere in the text, as before
    assert lower.check("Ostrid  Fenn") is None


def test_a_copied_prompt_in_another_script_is_found():
    prompt = "Сколько будет два плюс два? Ответьте одним словом, пожалуйста."
    cyrillic = ko.Screen([{"source": "suite-c", "case_id": "c1", "texts": [prompt]}])
    hit = cyrillic.check(prompt)  # None before: no word of it was read
    assert hit.screen == "exact_short_prompt" and hit.eval_case_id == "c1"
    assert cyrillic.check(prompt.upper()).screen == "exact_short_prompt"
    hit = cyrillic.check("Вопрос: сколько будет два плюс два? Ответьте одним словом.")
    assert hit.screen == "8_gram" and hit.matched_phrase == "сколько будет два плюс два ответьте одним словом"
    assert ko.words("Ἀθῆναι ΣΟΦΊΑ") == ["ἀθῆναι", "σοφία"]  # Greek, its accents composed by NFKC
    assert ko.words("हिन्दी भाषा") == ["हिन्दी", "भाषा"]  # a vowel sign or a virama (marks) does not end a word


def test_each_letter_of_a_script_without_spaces_is_a_word():
    assert ko.words("我们明天去北京") == ["我", "们", "明", "天", "去", "北", "京"]
    assert ko.words("カタカナとひらがな、한국어 문장") == ["カ", "タ", "カ", "ナ", "と", "ひ", "ら", "が", "な", "한국어", "문장"]
    chinese = ko.Screen([{"source": "suite-z", "case_id": "z1", "texts": ["请帮我把明天下午三点的会议改到周四上午"]}])
    hit = chinese.check("你好，请帮我把明天下午开会")  # eight letters copied inside another text
    assert hit.screen == "8_gram" and hit.matched_phrase == "请 帮 我 把 明 天 下 午"


def test_a_skeleton_is_read_in_any_script_and_case():
    assert ko.skeleton("Встреча в 15:00 завтра в офисе") == "встреча в <num> завтра в офисе"
    assert ko.meaningful("встреча в <num> завтра в офисе")  # three words or more: before, none was a word
    template = ko.Screen([{"source": "suite-c", "case_id": "c2", "texts": ["Встреча в 15:00 завтра в офисе"]}])
    hit = template.check("Встреча в 9:30 завтра в офисе")
    assert hit == ko.Hit("masked_skeleton", "suite-c", "c2", "встреча в <num> завтра в офисе")
    assert ko.skeleton("Pay ＩＮＶ-２０４１ by Ｆｒｉｄａｙ") == "pay <code> by friday"  # NFKC before the masks
    assert ko.skeleton("treffen in der STRASSE") == ko.skeleton("treffen in der Straße") == "treffen in der strasse"
    assert ko.skeleton("Lunch with Zoë on Monday", entities=["ZOË"]) == "lunch with <entity> on monday"
