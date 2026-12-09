"""Dino's speech bubble, moods and the sentence card."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from dino.ui.dino_panel import DinoPanel, SentenceCard  # noqa: E402
from dino.ui.mascot import STATES, DinoMascot, mascot_pixmap  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def test_dino_talks_while_typing_then_shows_mood(app):
    panel = DinoPanel()
    panel.say("hello", kind="translation", mood="happy")
    assert panel.bubble.typing
    assert panel.mascot.state == "talking"
    panel.bubble.finish()
    assert panel.bubble.text == "hello"
    assert panel.mascot.state == "happy"


def test_dino_returns_to_base_state_without_mood(app):
    panel = DinoPanel()
    panel.base_state = "listening"
    panel.say("I can see you!")
    panel.bubble.finish()
    assert panel.mascot.state == "listening"


def test_sentence_card_builds_and_edits_sentence(app):
    card = SentenceCard()
    assert not card.speak_btn.isEnabled()
    for w in ("I", "love", "you"):
        card.add_word(w)
    assert card.text() == "I love you"
    assert card.speak_btn.isEnabled()
    card.remove_last()
    assert card.text() == "I love"
    card.clear()
    assert card.text() == "" and card.label.text() == SentenceCard.PLACEHOLDER


def test_every_mascot_state_draws(app):
    m = DinoMascot(animated=False)
    for s in STATES:
        m.set_state(s)
        assert m.state == s
    assert not mascot_pixmap(64).isNull()
