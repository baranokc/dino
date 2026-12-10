"""Text -> signs: which sign to show for each word, and fingerspelling for unknown words.

dino has no AI and no internet knowledge, so a word that is not in the dictionary is
shown the way signers do it: letter by letter (fingerspelling). A link to an online
sign dictionary lets you look up the real sign.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from urllib.parse import quote

from .dictionary import Sign, SignDictionary, clean_word

LOOKUP_URL = "https://www.signasl.org/sign/{}"
MAX_PHRASE = 3  # longest dictionary entry in words ("I love you")


def lookup_url(word: str) -> str:
    """Online sign dictionary page for `word` (spaces become hyphens: thank-you)."""
    slug = re.sub(r"[^a-z0-9]+", "-", clean_word(word).lower()).strip("-")
    return LOOKUP_URL.format(quote(slug))


def fingerspell(word: str, dictionary: SignDictionary) -> list[Sign]:
    """The letter and number signs that spell `word` (other characters are skipped)."""
    out = []
    for ch in word:
        sign = dictionary.get(ch) if ch.isalnum() else None
        if sign is not None:
            out.append(sign)
    return out


def spelling_text(word: str, dictionary: SignDictionary) -> str:
    """'Fingerspell it: S-H-U-S-H.' plus how each letter is made."""
    letters = fingerspell(word, dictionary)
    if not letters:
        return ""
    lines = [f"Fingerspell it: {'-'.join(s.word for s in letters)}."]
    seen = set()
    for s in letters:
        if s.word not in seen:
            seen.add(s.word)
            lines.append(f"{s.word}: {s.how}")
    return "\n".join(lines)


def how_to_sign(word: str, dictionary: SignDictionary) -> str:
    """What Dino tells you about a word: its description, or how to fingerspell it."""
    sign = dictionary.get(word)
    if sign is not None and sign.how:
        return sign.how
    return spelling_text(word, dictionary)


@dataclass
class Step:
    """One thing to show: a known sign, or one letter of a fingerspelled word."""

    word: str  # the word (or phrase) from the text
    sign: Sign | None  # the sign to show; None if the character has no sign
    spelled: bool = False  # True: this is one letter of a fingerspelled word
    index: int = 0  # letter position when spelled
    letters: list[str] = field(default_factory=list)  # all letters of the spelled word


def words_of(text: str) -> list[str]:
    """Words of a sentence, without punctuation ("Hello, world!" -> ["hello", "world"])."""
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower())


def plan_sentence(text: str, dictionary: SignDictionary) -> list[Step]:
    """Signs for a typed sentence. Longer dictionary phrases win ("thank you" is one sign);
    unknown words are fingerspelled letter by letter."""
    words = words_of(text)
    steps: list[Step] = []
    i = 0
    while i < len(words):
        for n in range(min(MAX_PHRASE, len(words) - i), 0, -1):
            phrase = " ".join(words[i:i + n])
            sign = dictionary.get(phrase)
            # A single letter typed as a word ("a") is a word to spell, not the letter sign.
            if sign is not None and (sign.category == "word" or n == 1 and len(phrase) == 1):
                steps.append(Step(sign.word, sign))
                i += n
                break
        else:
            word = words[i].replace("'", "")
            letters = fingerspell(word, dictionary)
            names = [s.word for s in letters]
            for k, s in enumerate(letters):
                steps.append(Step(word, s, spelled=True, index=k, letters=names))
            i += 1
    return steps
