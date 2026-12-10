"""Text -> signs and fingerspelling."""

from dino.dictionary import SignDictionary
from dino.spelling import fingerspell, how_to_sign, lookup_url, plan_sentence, words_of


def test_lookup_url_uses_hyphens():
    assert lookup_url("Thank  you") == "https://www.signasl.org/sign/thank-you"
    assert lookup_url("shush") == "https://www.signasl.org/sign/shush"


def test_unknown_word_is_fingerspelled(tmp_path):
    d = SignDictionary(tmp_path)
    assert [s.word for s in fingerspell("shush!", d)] == ["S", "H", "U", "S", "H"]
    text = how_to_sign("shush", d)
    assert text.startswith("Fingerspell it: S-H-U-S-H.")
    assert text.count("\nS:") == 1  # each letter explained once
    assert how_to_sign("hello", d) == d.get("hello").how


def test_sentence_plan_prefers_phrases_and_spells_the_rest(tmp_path):
    d = SignDictionary(tmp_path)
    assert words_of("Hello, Dino! I'm 5.") == ["hello", "dino", "i'm", "5"]
    steps = plan_sentence("Thank you, shush", d)
    assert steps[0].sign.word == "thank you" and not steps[0].spelled
    spelled = steps[1:]
    assert [s.sign.word for s in spelled] == ["S", "H", "U", "S", "H"]
    assert all(s.spelled and s.word == "shush" for s in spelled)
    assert spelled[2].index == 2 and spelled[0].letters == ["S", "H", "U", "S", "H"]


def test_single_letters_and_numbers(tmp_path):
    d = SignDictionary(tmp_path)
    steps = plan_sentence("I love you 2", d)
    assert [s.sign.word for s in steps] == ["I love you", "2"]
    assert [s.sign.word for s in plan_sentence("a", d)] == ["A"]
