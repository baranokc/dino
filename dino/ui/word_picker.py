"""Teach Dino, step 1: which sign is it? Pick the word from the dictionary (or add a new one)."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QDialog, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem,
                               QPushButton, QVBoxLayout)

from ..dictionary import Sign, SignDictionary, clean_word
from ..spelling import spelling_text
from .mascot import DinoMascot
from .record_dialog import sample_count_text

NEW_WORD = "__new__"


class WordPickerDialog(QDialog):
    def __init__(self, dictionary: SignDictionary, parent=None):
        super().__init__(parent)
        self.dictionary = dictionary
        self.sign: Sign | None = None
        self.setWindowTitle("Teach Dino")
        self.resize(480, 560)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 18, 20, 18)
        lay.setSpacing(10)

        head = QHBoxLayout()
        mascot = DinoMascot()
        mascot.setFixedSize(76, 68)
        mascot.set_state("listening")
        line = QLabel("Which sign do you want to teach me? Pick its word, then show it to the camera.")
        line.setObjectName("dinoLine")
        line.setWordWrap(True)
        head.addWidget(mascot)
        head.addWidget(line, 1)
        lay.addLayout(head)

        self.search = QLineEdit()
        self.search.setPlaceholderText("Search: hello, thank you, A, 5…")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self.refresh)
        lay.addWidget(self.search)

        self.list = QListWidget()
        self.list.setObjectName("wordList")
        self.list.itemDoubleClicked.connect(lambda _: self._accept())
        self.list.currentItemChanged.connect(lambda *_: self._update_button())
        lay.addWidget(self.list, 1)

        self.error = QLabel()
        self.error.setObjectName("hint")
        self.error.hide()
        lay.addWidget(self.error)

        row = QHBoxLayout()
        row.addStretch(1)
        cancel = QPushButton("Cancel")
        self.next_btn = QPushButton("Next: record it")
        self.next_btn.setObjectName("primary")
        self.next_btn.setDefault(True)
        cancel.clicked.connect(self.reject)
        self.next_btn.clicked.connect(self._accept)
        row.addWidget(cancel)
        row.addWidget(self.next_btn)
        lay.addLayout(row)

        self.refresh()
        self.search.setFocus()

    def refresh(self) -> None:
        text = clean_word(self.search.text())
        self.list.clear()
        for sign in self.dictionary.search(text):
            item = QListWidgetItem(f"{sign.word}   ·   {sign.category}, {sample_count_text(len(sign.samples))}")
            item.setData(Qt.ItemDataRole.UserRole, sign.slug)
            self.list.addItem(item)
        # Adding a new word is the last option, so Enter never adds a half-typed word.
        if text and self.dictionary.get(text) is None:
            item = QListWidgetItem(f"＋  Add “{text}” as a new word")
            item.setData(Qt.ItemDataRole.UserRole, NEW_WORD)
            self.list.addItem(item)
        if self.list.count():
            self.list.setCurrentRow(0)
        self._update_button()

    def _update_button(self) -> None:
        self.next_btn.setEnabled(self.list.currentItem() is not None)

    def _accept(self) -> None:
        item = self.list.currentItem()
        if item is None:
            return
        key = item.data(Qt.ItemDataRole.UserRole)
        if key == NEW_WORD:
            try:
                word = self.search.text()
                self.sign = self.dictionary.add_sign(word, spelling_text(word, self.dictionary))
            except ValueError as exc:
                self.error.setText(str(exc))
                self.error.show()
                return
        else:
            self.sign = self.dictionary.signs.get(key)
        self.accept()
