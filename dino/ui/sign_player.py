"""Text -> sign: shows the signs of a typed sentence one by one (GIF + how to make it)."""

from __future__ import annotations

from PySide6.QtCore import QRectF, Qt, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QFont, QPainter, QPixmap
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from .. import config
from ..dictionary import Sign, SignDictionary
from ..spelling import Step, lookup_url, spelling_text
from .gif_view import GifView
from .mascot import mascot_pixmap


def symbol_pixmap(text: str, size: int = 240) -> QPixmap:
    """A big cyan letter or digit, used when that letter has not been recorded yet."""
    pm = QPixmap(size, size)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    f = QFont()
    f.setPixelSize(int(size * 0.7))
    f.setBold(True)
    p.setFont(f)
    p.setPen(QColor(config.COLOR_CYAN))
    p.drawText(QRectF(0, 0, size, size), Qt.AlignmentFlag.AlignCenter, text)
    p.end()
    return pm


class SignPlayer(QWidget):
    finished = Signal()
    addWordRequested = Signal(str)  # an unknown (fingerspelled) word

    def __init__(self, dictionary: SignDictionary, parent=None):
        super().__init__(parent)
        self.dictionary = dictionary
        self.steps: list[Step] = []
        self.pos = 0
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)

        head = QHBoxLayout()
        tag = QLabel("TEXT → SIGN")
        tag.setObjectName("cardTitle")
        self.counter = QLabel()
        self.counter.setObjectName("chip")
        head.addWidget(tag)
        head.addStretch(1)
        head.addWidget(self.counter)
        lay.addLayout(head)

        self.word = QLabel()
        self.word.setObjectName("dialogWord")
        self.word.setWordWrap(True)
        self.word.setTextFormat(Qt.TextFormat.RichText)
        lay.addWidget(self.word)

        self.gif = GifView()
        self.gif.setMinimumHeight(150)
        lay.addWidget(self.gif, 1)

        self.how = QLabel()
        self.how.setObjectName("howText")
        self.how.setWordWrap(True)
        self.how.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        lay.addWidget(self.how)

        links = QHBoxLayout()
        self.lookup_btn = QPushButton("Look it up online ↗")
        self.lookup_btn.setObjectName("link")
        self.lookup_btn.clicked.connect(self._lookup)
        self.add_btn = QPushButton()
        self.add_btn.setObjectName("link")
        self.add_btn.clicked.connect(lambda: self.addWordRequested.emit(self.current.word))
        links.addWidget(self.lookup_btn)
        links.addStretch(1)
        links.addWidget(self.add_btn)
        lay.addLayout(links)

        row = QHBoxLayout()
        self.prev_btn = QPushButton("◀  Back")
        self.next_btn = QPushButton("Next  ▶")
        self.next_btn.setObjectName("primary")
        self.done_btn = QPushButton("Done")
        self.prev_btn.clicked.connect(self.prev)
        self.next_btn.clicked.connect(self.next)
        self.done_btn.clicked.connect(self.finished.emit)
        row.addWidget(self.prev_btn)
        row.addWidget(self.next_btn, 1)
        row.addWidget(self.done_btn)
        lay.addLayout(row)

    @property
    def current(self) -> Step:
        return self.steps[self.pos]

    def play(self, steps: list[Step]) -> None:
        self.steps = steps
        self.pos = 0
        self._show()
        self.setFocus()

    def next(self) -> None:
        if self.pos < len(self.steps) - 1:
            self.pos += 1
            self._show()
        else:
            self.finished.emit()

    def prev(self) -> None:
        if self.pos > 0:
            self.pos -= 1
            self._show()

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() in (Qt.Key.Key_Right, Qt.Key.Key_Space, Qt.Key.Key_Return):
            self.next()
        elif event.key() == Qt.Key.Key_Left:
            self.prev()
        elif event.key() == Qt.Key.Key_Escape:
            self.finished.emit()
        else:
            super().keyPressEvent(event)

    def _lookup(self) -> None:
        QDesktopServices.openUrl(QUrl(lookup_url(self.current.word)))

    def _show(self) -> None:
        step = self.current
        sign: Sign = step.sign
        self.counter.setText(f"{self.pos + 1} / {len(self.steps)}")
        if step.spelled:
            # "shush" -> S H U S H with the current letter highlighted
            parts = [f"<span style='color:{config.COLOR_CYAN}'>{ch}</span>" if k == step.index
                     else f"<span style='color:{config.COLOR_MUTED}'>{ch}</span>"
                     for k, ch in enumerate(step.letters)]
            self.word.setText(f"<span style='color:{config.COLOR_TEXT}'>{step.word}</span>"
                              f"&nbsp;&nbsp;{'&nbsp;'.join(parts)}")
            self.how.setText(f"I don't know a sign for “{step.word}”, so we fingerspell it. "
                             f"{sign.word}: {sign.how}")
            self.add_btn.setText(f"Add “{step.word}” to the dictionary")
            self.add_btn.setVisible(self.dictionary.get(step.word) is None)
        else:
            self.word.setText(sign.word)
            self.how.setText(sign.how or "No description yet. " + spelling_text(sign.word, self.dictionary))
            self.add_btn.hide()

        gif = self.dictionary.guide_gif(sign)
        if gif is not None:
            self.gif.set_file(gif)
        elif sign.category in ("letter", "number"):
            self.gif.clear("Not recorded yet", symbol_pixmap(sign.word))
        else:
            self.gif.clear("Not recorded yet: read how to make it below.", mascot_pixmap(240, "happy"))

        self.prev_btn.setEnabled(self.pos > 0)
        self.next_btn.setText("Next  ▶" if self.pos < len(self.steps) - 1 else "Finish")
