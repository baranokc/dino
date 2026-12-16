"""Dictionary tab: every sign dino knows, its GIF and how to make it. Add words, record samples.

The samples of the chosen sign are shown one by one: click one to play it, delete the bad ones.
"""

from __future__ import annotations

from PySide6.QtCore import QRectF, QSize, Qt, QUrl, Signal
from PySide6.QtGui import (QColor, QDesktopServices, QFont, QIcon, QImageReader, QPainter, QPainterPath, QPen,
                           QPixmap)
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QDialog, QHBoxLayout, QLabel, QLineEdit, QListView,
                               QListWidget, QListWidgetItem, QMessageBox, QPlainTextEdit, QPushButton,
                               QScrollArea, QVBoxLayout, QWidget)

from .. import config
from ..dictionary import Sign, SignDictionary, clean_word, slugify
from ..spelling import lookup_url, spelling_text
from .gif_view import GifView
from .mascot import mascot_pixmap
from .record_dialog import sample_count_text
from .widgets import Card

THUMB = QSize(132, 104)
GRID = QSize(152, 146)
SAMPLE_THUMB = QSize(50, 40)
SAMPLE_GRID = QSize(56, 60)  # 6 tiles fit in one row of the detail card


def sign_thumbnail(sign: Sign, gif_path) -> QIcon:
    """First frame of the sign's GIF, or a placeholder if it was never recorded."""
    w, h = THUMB.width(), THUMB.height()
    pm = QPixmap(w * 2, h * 2)  # 2x for Retina screens
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
    p.scale(2, 2)
    area = QRectF(1, 1, w - 2, h - 2)
    clip = QPainterPath()
    clip.addRoundedRect(area, 9, 9)

    image = QImageReader(str(gif_path)).read() if gif_path is not None else None
    if image is not None and not image.isNull():
        # Cover the tile (crop the longer side), like a photo thumbnail.
        scale = max(area.width() / image.width(), area.height() / image.height())
        iw, ih = image.width() * scale, image.height() * scale
        p.setClipPath(clip)
        p.drawImage(QRectF(area.center().x() - iw / 2, area.center().y() - ih / 2, iw, ih), image)
        p.setClipping(False)
        p.setPen(QPen(QColor(0, 229, 255, 120), 1))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(clip)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(config.COLOR_OK))
        p.drawEllipse(QRectF(w - 16, 8, 8, 8))
    else:
        p.setPen(QPen(QColor(config.COLOR_BORDER), 1, Qt.PenStyle.DashLine))
        p.setBrush(QColor(config.COLOR_PANEL))
        p.drawPath(clip)
        if sign.category in ("letter", "number"):
            f = QFont()
            f.setPixelSize(46)
            f.setBold(True)
            p.setFont(f)
            p.setPen(QColor(config.COLOR_CYAN))
            p.drawText(QRectF(0, 4, w, h - 26), Qt.AlignmentFlag.AlignCenter, sign.word)
        else:
            dino = mascot_pixmap(120, "confused")
            p.drawPixmap(QRectF(w / 2 - 30, 10, 60, 60), dino, QRectF(dino.rect()))
        f = QFont()
        f.setPixelSize(10)
        p.setFont(f)
        p.setPen(QColor(config.COLOR_MUTED))
        p.drawText(QRectF(0, h - 26, w, 20), Qt.AlignmentFlag.AlignCenter, "not recorded")
    p.end()
    pm.setDevicePixelRatio(2)
    return QIcon(pm)


class AddWordDialog(QDialog):
    """Add a word: Dino tells how to sign it (fingerspelling if he doesn't know the sign)."""

    def __init__(self, dictionary: SignDictionary, word: str = "", parent=None):
        super().__init__(parent)
        self.dictionary = dictionary
        self.sign: Sign | None = None
        self.record = False
        self.setWindowTitle("Add a word")
        self.resize(520, 560)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 18, 20, 18)
        lay.setSpacing(10)
        title = QLabel("NEW WORD")
        title.setObjectName("cardTitle")
        lay.addWidget(title)
        self.word = QLineEdit(word)
        self.word.setPlaceholderText("Type a word, e.g. shush")
        self.word.textChanged.connect(self._update)
        lay.addWidget(self.word)

        how_title = QLabel("HOW TO SIGN IT")
        how_title.setObjectName("cardTitle")
        lay.addWidget(how_title)
        self.how = QLabel()
        self.how.setObjectName("howText")
        self.how.setWordWrap(True)
        self.how.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.how.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.how)
        lay.addWidget(scroll, 1)
        self.lookup = QPushButton("Look it up online ↗")
        self.lookup.setObjectName("link")
        self.lookup.setToolTip("Opens an online ASL dictionary with a video of the real sign.")
        self.lookup.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(lookup_url(self.word.text()))))
        lay.addWidget(self.lookup, 0, Qt.AlignmentFlag.AlignLeft)

        self.own = QPlainTextEdit()
        self.own.setPlaceholderText("Watched the real sign? Describe it here (optional). "
                                    "Empty: the fingerspelling above is saved.")
        self.own.setFixedHeight(76)
        lay.addWidget(self.own)
        self.moving = QCheckBox("The hand moves during this sign")
        self.moving.setChecked(True)
        lay.addWidget(self.moving)

        row = QHBoxLayout()
        row.addStretch(1)
        cancel = QPushButton("Cancel")
        self.add_btn = QPushButton("Add word")
        self.record_btn = QPushButton("Add and record")
        self.record_btn.setObjectName("primary")
        cancel.clicked.connect(self.reject)
        self.add_btn.clicked.connect(lambda: self._add(record=False))
        self.record_btn.clicked.connect(lambda: self._add(record=True))
        for b in (cancel, self.add_btn, self.record_btn):
            row.addWidget(b)
        lay.addLayout(row)
        self._update()

    def _update(self) -> None:
        word = clean_word(self.word.text())
        existing = self.dictionary.get(word) if word else None
        can_add = bool(word) and existing is None and bool(slugify(word))
        if not word:
            self.how.setText("Type a word and I'll tell you how to sign it.")
        elif existing is not None:
            how = existing.how or "It has no description yet. " + spelling_text(existing.word, self.dictionary)
            self.how.setText(f"“{existing.word}” is already in the dictionary.\n\n{how}")
        else:
            self.how.setText(f"I don't have a sign for “{word}” in my list, so here is how to "
                             f"fingerspell it. For the real sign, look it up online.\n\n"
                             + spelling_text(word, self.dictionary))
        self.lookup.setEnabled(bool(word))
        self.add_btn.setEnabled(can_add)
        self.record_btn.setEnabled(can_add)

    def _add(self, record: bool) -> None:
        word = self.word.text()
        how = self.own.toPlainText().strip() or spelling_text(word, self.dictionary)
        try:
            self.sign = self.dictionary.add_sign(word, how, self.moving.isChecked())
        except ValueError as exc:
            self.how.setText(str(exc))
            return
        self.record = record
        self.accept()


class DictionaryTab(QWidget):
    recordRequested = Signal(object)  # Sign

    def __init__(self, dictionary: SignDictionary, parent=None):
        super().__init__(parent)
        self.dictionary = dictionary
        self.category: str | None = None
        self.current: Sign | None = None
        self._thumbs: dict[tuple[str, str], QIcon] = {}  # (slug, gif path) -> icon
        self._gif_shown: str | None = None  # do not restart the GIF if it is already playing

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 10, 0, 0)
        root.setSpacing(12)

        # ---------------- top bar: search, filter, count, add
        bar = QHBoxLayout()
        bar.setSpacing(8)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search signs…")
        self.search.setClearButtonEnabled(True)
        self.search.setFixedWidth(260)
        self.search.textChanged.connect(lambda _: self.refresh())
        bar.addWidget(self.search)
        bar.addSpacing(6)
        self._filters = QButtonGroup(self)
        for label, cat in (("All", None), ("Words", "word"), ("Letters", "letter"), ("Numbers", "number")):
            b = QPushButton(label)
            b.setObjectName("segment")
            b.setCheckable(True)
            b.setChecked(cat is None)
            b.clicked.connect(lambda _=False, c=cat: self._set_category(c))
            self._filters.addButton(b)
            bar.addWidget(b)
        bar.addStretch(1)
        self.count = QLabel()
        self.count.setObjectName("chip")
        bar.addWidget(self.count)
        bar.addSpacing(6)
        add = QPushButton("+  Add word")
        add.setObjectName("primary")
        add.clicked.connect(lambda: self.add_word())
        bar.addWidget(add)
        root.addLayout(bar)

        # ---------------- body: grid of signs + details
        body = QHBoxLayout()
        body.setSpacing(14)

        self.grid = QListWidget()
        self.grid.setObjectName("signGrid")
        self.grid.setViewMode(QListView.ViewMode.IconMode)
        self.grid.setResizeMode(QListView.ResizeMode.Adjust)
        self.grid.setMovement(QListView.Movement.Static)
        self.grid.setIconSize(THUMB)
        self.grid.setGridSize(GRID)
        self.grid.setSpacing(8)
        self.grid.setUniformItemSizes(True)
        self.grid.setWordWrap(True)
        self.grid.currentItemChanged.connect(self._item_changed)
        body.addWidget(self.grid, 1)

        detail = Card("Sign")
        detail.setFixedWidth(380)
        self.word = QLabel()
        self.word.setObjectName("dialogWord")
        self.word.setWordWrap(True)
        detail.body.addWidget(self.word)
        chips = QHBoxLayout()
        chips.setSpacing(6)
        self.chips = [QLabel() for _ in range(3)]
        for chip in self.chips:
            chip.setObjectName("chip")
            chips.addWidget(chip)
        chips.addStretch(1)
        detail.body.addLayout(chips)
        self.gif = GifView()
        self.gif.setMinimumHeight(200)
        detail.body.addWidget(self.gif, 1)
        self.samples_title = QLabel("SAMPLES · click one to play it · #1 is the guide")
        self.samples_title.setObjectName("cardTitle")
        detail.body.addWidget(self.samples_title)
        self.samples = QListWidget()
        self.samples.setObjectName("sampleStrip")
        self.samples.setViewMode(QListView.ViewMode.IconMode)
        self.samples.setFlow(QListView.Flow.LeftToRight)
        self.samples.setWrapping(True)
        self.samples.setResizeMode(QListView.ResizeMode.Adjust)
        self.samples.setMovement(QListView.Movement.Static)
        self.samples.setIconSize(SAMPLE_THUMB)
        self.samples.setGridSize(SAMPLE_GRID)
        self.samples.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.samples.currentItemChanged.connect(self._sample_changed)
        detail.body.addWidget(self.samples)
        how_title = QLabel("HOW TO SIGN IT")
        how_title.setObjectName("cardTitle")
        detail.body.addWidget(how_title)
        self.how = QLabel()
        self.how.setObjectName("howText")
        self.how.setWordWrap(True)
        detail.body.addWidget(self.how)
        self.record_btn = QPushButton("Record a sample")
        self.record_btn.setObjectName("primary")
        self.record_btn.clicked.connect(lambda: self.current and self.recordRequested.emit(self.current))
        detail.body.addWidget(self.record_btn)
        row = QHBoxLayout()
        self.del_sample_btn = QPushButton("Delete this sample")
        self.del_sign_btn = QPushButton("Delete sign")
        self.del_sample_btn.clicked.connect(self.delete_sample)
        self.del_sign_btn.clicked.connect(self.delete_sign)
        row.addWidget(self.del_sample_btn)
        row.addWidget(self.del_sign_btn)
        detail.body.addLayout(row)
        body.addWidget(detail)
        root.addLayout(body, 1)

        self.refresh()

    # ------------------------------------------------------------ list
    def _set_category(self, category: str | None) -> None:
        self.category = category
        self.refresh()

    def refresh(self, select: Sign | None = None) -> None:
        """Rebuild the grid (after a search, a filter change or a new recording)."""
        keep = select or self.current
        signs = self.dictionary.search(self.search.text(), self.category)
        self.grid.blockSignals(True)
        self.grid.clear()
        chosen = None
        for sign in signs:
            item = QListWidgetItem(self._thumbnail(sign), sign.word)
            item.setData(Qt.ItemDataRole.UserRole, sign.slug)
            item.setTextAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop)
            self.grid.addItem(item)
            if keep is not None and sign.slug == keep.slug:
                chosen = item
        self.grid.blockSignals(False)
        if chosen is None and self.grid.count():
            chosen = self.grid.item(0)
        if chosen is not None:
            self.grid.setCurrentItem(chosen)
            self._show(self.dictionary.signs.get(chosen.data(Qt.ItemDataRole.UserRole)))
        else:
            self._show(None)
        total, recorded = self.dictionary.counts()
        self.count.setText(f"{total} signs  ·  {recorded} recorded")

    def _thumbnail(self, sign: Sign) -> QIcon:
        return self._thumbnail_for(sign, self.dictionary.guide_gif(sign))

    def _thumbnail_for(self, sign: Sign, gif) -> QIcon:
        key = (sign.slug, str(gif))
        if key not in self._thumbs:
            self._thumbs[key] = sign_thumbnail(sign, gif)
        return self._thumbs[key]

    def _item_changed(self, item: QListWidgetItem | None, _prev=None) -> None:
        self._show(self.dictionary.signs.get(item.data(Qt.ItemDataRole.UserRole)) if item else None)

    def _show(self, sign: Sign | None) -> None:
        self.current = sign
        has = sign is not None
        for b in (self.record_btn, self.del_sign_btn):
            b.setEnabled(has)
        if not has:
            self.word.setText("No sign found")
            self.how.setText("Not in the dictionary. Press “+ Add word” and I'll tell you how to sign it.")
            for chip in self.chips:
                chip.hide()
            self.gif.clear("", None)
            self._gif_shown = None
            self._fill_samples(None)
            return
        self.word.setText(sign.word)
        texts = (sign.category, "moving" if sign.moving else "still", sample_count_text(len(sign.samples)))
        for chip, text in zip(self.chips, texts):
            chip.setText(text)
            chip.show()
        self.how.setText(sign.how or "No description yet. " + spelling_text(sign.word, self.dictionary))
        self.record_btn.setText("Record another sample" if sign.samples else "Record a sample")
        self._fill_samples(sign)
        if not sign.samples:
            self._gif_shown = None
            self.gif.clear("Not recorded yet.\nRecord a sample to teach Dino.", mascot_pixmap(240, "confused"))

    def _fill_samples(self, sign: Sign | None, select: int = 0) -> None:
        """One small tile per recorded sample; the chosen one plays in the big view."""
        self.samples.blockSignals(True)
        self.samples.clear()
        ids = sign.samples if sign is not None else []
        for k, sample_id in enumerate(ids):
            item = QListWidgetItem(self._sample_thumbnail(sign, sample_id), f"#{k + 1}")
            item.setData(Qt.ItemDataRole.UserRole, sample_id)
            item.setTextAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop)
            item.setToolTip(f"Sample #{k + 1} of “{sign.word}” (file {sample_id})"
                            + (" (the first one is the “how to do it” GIF)" if k == 0 else ""))
            self.samples.addItem(item)
        self.samples.blockSignals(False)
        rows = max(1, -(-len(ids) // 6))  # as many rows as needed, no scroll bar
        self.samples.setFixedHeight(rows * SAMPLE_GRID.height() + 10)
        self.samples_title.setVisible(bool(ids))
        self.samples.setVisible(bool(ids))
        self.del_sample_btn.setEnabled(bool(ids))
        if ids:
            self.samples.setCurrentRow(min(select, len(ids) - 1))  # plays it

    def _sample_thumbnail(self, sign: Sign, sample_id: str) -> QIcon:
        path = self.dictionary.gif_path(sign, sample_id)
        return self._thumbnail_for(sign, path if path.exists() else None)

    @property
    def current_sample(self) -> str | None:
        item = self.samples.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item is not None else None

    def _sample_changed(self, item: QListWidgetItem | None, _prev=None) -> None:
        sign = self.current
        if sign is None or item is None:
            return
        path = self.dictionary.gif_path(sign, item.data(Qt.ItemDataRole.UserRole))
        shown = f"{sign.slug}:{path}"
        if shown == self._gif_shown:
            return  # already playing: do not restart it
        self._gif_shown = shown
        if path.exists():
            self.gif.set_file(path)
        else:
            self.gif.clear("This sample has no GIF.", mascot_pixmap(240, "confused"))

    # ------------------------------------------------------------ actions
    def on_saved(self, sign: Sign) -> None:
        """A sample was recorded: update its thumbnail, GIF and counts, and show the new take."""
        self.refresh(select=sign)
        if self.current is sign:
            self._fill_samples(sign, select=len(sign.samples) - 1)

    def add_word(self, word: str = "") -> None:
        dlg = AddWordDialog(self.dictionary, word or self.search.text(), self)
        if dlg.exec() and dlg.sign is not None:
            self.search.clear()
            self.refresh(select=dlg.sign)
            if dlg.record:
                self.recordRequested.emit(dlg.sign)

    def _confirm(self, text: str) -> bool:
        answer = QMessageBox.question(self, "dino", text,
                                      QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                      QMessageBox.StandardButton.No)
        return answer == QMessageBox.StandardButton.Yes

    def delete_sample(self) -> None:
        """Delete the sample that is playing (picked in the strip)."""
        sign, sample_id = self.current, self.current_sample
        if sign is None or sample_id is None:
            return
        number = self.samples.currentRow() + 1
        if self._confirm(f"Delete sample #{number} of \"{sign.word}\"? It cannot be undone."):
            row = self.samples.currentRow()
            self.dictionary.remove_sample(sign, sample_id)
            self._gif_shown = None
            self.refresh(select=sign)
            self._fill_samples(sign, select=row)  # stay near the deleted one

    def delete_sign(self) -> None:
        sign = self.current
        if sign is None:
            return
        if self._confirm(f"Delete \"{sign.word}\" and all its recordings from the dictionary?"):
            self.dictionary.remove_sign(sign)
            self.current = None
            self.refresh()
