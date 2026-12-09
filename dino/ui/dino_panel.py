"""Dino talks here: a speech bubble above the mascot, and the sentence card below."""

from __future__ import annotations

import time

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from .. import config
from ..speech import speak
from .mascot import DinoMascot
from .widgets import Card, speaker_icon

MOOD_SECONDS = 2.5


class SpeechBubble(QWidget):
    """Rounded bubble with a tail pointing down at Dino. Text appears letter by letter."""

    typingChanged = Signal(bool)

    TAIL_H = 18

    def __init__(self, parent=None):
        super().__init__(parent)
        self._full = ""
        self._shown = 0
        self._kind = "info"  # info | translation
        self.setMinimumHeight(140)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._timer = QTimer(self)
        self._timer.setInterval(22)
        self._timer.timeout.connect(self._type_next)

    @property
    def text(self) -> str:
        return self._full

    @property
    def typing(self) -> bool:
        return self._timer.isActive()

    def set_message(self, text: str, kind: str = "info") -> None:
        if text == self._full and kind == self._kind:
            return
        self._full, self._kind, self._shown = text, kind, 0
        if not self._timer.isActive():
            self._timer.start()
            self.typingChanged.emit(True)
        self.update()

    def finish(self) -> None:
        """Show the whole text at once (used by tests and when a new state needs it now)."""
        self._shown = len(self._full)
        if self._timer.isActive():
            self._timer.stop()
            self.typingChanged.emit(False)
        self.update()

    def _type_next(self) -> None:
        self._shown += 1
        if self._shown >= len(self._full):
            self.finish()
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(self.rect()).adjusted(2, 2, -2, -self.TAIL_H - 2)

        path = QPainterPath()
        path.addRoundedRect(r, 18, 18)
        tail_x = r.left() + r.width() * 0.26
        tail = QPainterPath(QPointF(tail_x - 14, r.bottom() - 1))
        tail.lineTo(QPointF(tail_x - 22, r.bottom() + self.TAIL_H))
        tail.lineTo(QPointF(tail_x + 14, r.bottom() - 1))
        tail.closeSubpath()
        path = path.united(tail)

        p.setPen(QPen(QColor(0, 229, 255, 170), 1.6))
        p.setBrush(QColor(16, 38, 64, 240))
        p.drawPath(path)

        label = QFont("Helvetica Neue", 9)
        label.setBold(True)
        label.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 2)
        p.setFont(label)
        p.setPen(QColor(config.COLOR_MUTED))
        title = "DINO TRANSLATES" if self._kind == "translation" else "DINO"
        p.drawText(r.adjusted(18, 12, -18, 0), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop, title)

        body = r.adjusted(18, 32, -18, -12)
        if self._kind == "translation":
            f = QFont("Helvetica Neue", 30)
            f.setBold(True)
            p.setPen(QColor(config.COLOR_CYAN))
        else:
            f = QFont("Helvetica Neue", 15)
            p.setPen(QColor(config.COLOR_TEXT))
        p.setFont(f)
        flags = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter | Qt.TextFlag.TextWordWrap
        p.drawText(body, flags, self._full[: self._shown])


class DinoPanel(QWidget):
    """Speech bubble + mascot. Decides which face Dino makes."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.base_state = "idle"  # idle | listening (set from the camera)
        self._mood = None
        self._pending_mood = None
        self._mood_until = 0.0

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        self.bubble = SpeechBubble()
        self.mascot = DinoMascot()
        self.mascot.setMinimumHeight(170)
        lay.addWidget(self.bubble)
        lay.addWidget(self.mascot, 1)

        self.bubble.typingChanged.connect(self._typing_changed)
        self._timer = QTimer(self)
        self._timer.setInterval(100)
        self._timer.timeout.connect(self._refresh)
        self._timer.start()

    def say(self, text: str, kind: str = "info", mood: str | None = None) -> None:
        """Dino says `text`. After talking it shows `mood` for a moment (happy/confused)."""
        self._pending_mood = mood
        self.bubble.set_message(text, kind)
        self._refresh()

    def _typing_changed(self, typing: bool) -> None:
        if not typing and self._pending_mood:
            self._mood = self._pending_mood
            self._mood_until = time.monotonic() + MOOD_SECONDS
            self._pending_mood = None
        self._refresh()

    def _refresh(self) -> None:
        if self.bubble.typing:
            state = "talking"
        elif self._mood and time.monotonic() < self._mood_until:
            state = self._mood
        else:
            self._mood = None
            state = self.base_state
        self.mascot.set_state(state)


class SentenceCard(Card):
    """The sentence built from translated signs, with read-aloud and edit buttons."""

    PLACEHOLDER = "Translated words will build a sentence here."

    def __init__(self, parent=None):
        super().__init__("Sentence", parent)
        self.words: list[str] = []
        self.label = QLabel(self.PLACEHOLDER)
        self.label.setObjectName("sentence")
        self.label.setWordWrap(True)
        self.label.setMinimumHeight(58)
        self.label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.body.addWidget(self.label)

        row = QHBoxLayout()
        row.setSpacing(8)
        self.speak_btn = QPushButton("  Read aloud")
        self.speak_btn.setObjectName("primary")
        self.speak_btn.setIcon(speaker_icon())
        self.undo_btn = QPushButton("Undo")
        self.undo_btn.setToolTip("Delete the last word")
        self.clear_btn = QPushButton("Clear")
        self.speak_btn.clicked.connect(lambda: speak(self.text()))
        self.undo_btn.clicked.connect(self.remove_last)
        self.clear_btn.clicked.connect(self.clear)
        row.addWidget(self.speak_btn, 1)
        row.addWidget(self.undo_btn)
        row.addWidget(self.clear_btn)
        self.body.addLayout(row)
        self._refresh()

    def text(self) -> str:
        return " ".join(self.words)

    def add_word(self, word: str) -> None:
        self.words.append(word)
        self._refresh()

    def remove_last(self) -> None:
        if self.words:
            self.words.pop()
        self._refresh()

    def clear(self) -> None:
        self.words.clear()
        self._refresh()

    def _refresh(self) -> None:
        has = bool(self.words)
        self.label.setText(self.text() if has else self.PLACEHOLDER)
        self.label.setProperty("empty", not has)
        self.label.style().unpolish(self.label)
        self.label.style().polish(self.label)
        for b in (self.speak_btn, self.undo_btn, self.clear_btn):
            b.setEnabled(has)
