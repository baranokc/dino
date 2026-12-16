"""Plays a GIF scaled to fit, with rounded corners, or shows a placeholder."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QBuffer, QByteArray, QIODevice, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QMovie, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QSizePolicy, QWidget

from .. import config


class GifView(QWidget):
    ended = Signal()  # the GIF reached its last frame (once per loop)

    def __init__(self, placeholder: str = "", radius: int = 12, parent=None):
        super().__init__(parent)
        self._movie: QMovie | None = None
        self._buffer: QBuffer | None = None  # keeps in-memory GIF data alive while playing
        self._placeholder = placeholder
        self._placeholder_pixmap: QPixmap | None = None
        self._radius = radius
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(120, 110)

    @property
    def has_gif(self) -> bool:
        return self._movie is not None

    def set_file(self, path: str | Path) -> None:
        self._play(QMovie(str(path)))

    def set_data(self, data: bytes) -> None:
        buf = QBuffer()
        buf.setData(QByteArray(data))
        buf.open(QIODevice.OpenModeFlag.ReadOnly)
        self._play(QMovie(buf, QByteArray(b"gif")), buf)

    def clear(self, placeholder: str | None = None, pixmap: QPixmap | None = None) -> None:
        self._stop()
        if placeholder is not None:
            self._placeholder = placeholder
        self._placeholder_pixmap = pixmap
        self.update()

    def _play(self, movie: QMovie, buffer: QBuffer | None = None) -> None:
        self._stop()
        if not movie.isValid():
            self.update()
            return
        self._movie, self._buffer = movie, buffer
        movie.frameChanged.connect(self._frame_changed)
        movie.start()

    def _frame_changed(self, n: int) -> None:
        self.update()
        if self._movie is not None and n == self._movie.frameCount() - 1:
            self.ended.emit()

    def hold(self) -> None:
        """Stop on the frame shown now (e.g. the last one, before the next sign)."""
        if self._movie is not None:
            self._movie.setPaused(True)

    def _stop(self) -> None:
        if self._movie is not None:
            self._movie.stop()
            self._movie.deleteLater()
        self._movie = None
        if self._buffer is not None:
            self._buffer.close()
        self._buffer = None

    # A GIF in a hidden tab does not need to keep playing.
    def showEvent(self, event) -> None:  # noqa: N802
        if self._movie is not None:
            self._movie.setPaused(False)
        super().showEvent(event)

    def hideEvent(self, event) -> None:  # noqa: N802
        if self._movie is not None:
            self._movie.setPaused(True)
        super().hideEvent(event)

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        area = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        image = self._movie.currentImage() if self._movie else None

        if image is None or image.isNull():
            p.setPen(QPen(QColor(config.COLOR_BORDER), 1, Qt.PenStyle.DashLine))
            p.setBrush(QColor(config.COLOR_PANEL))
            p.drawRoundedRect(area, self._radius, self._radius)
            text_area = area.adjusted(12, 12, -12, -12)
            align = Qt.AlignmentFlag.AlignCenter
            if self._placeholder_pixmap is not None:
                # Picture in the middle, text under it.
                pm = self._placeholder_pixmap
                side = min(area.width() * 0.55, area.height() * 0.55)
                top = area.center().y() - side * 0.75
                p.drawPixmap(QRectF(area.center().x() - side / 2, top, side, side), pm, QRectF(pm.rect()))
                text_area = QRectF(area.left() + 12, top + side + 8, area.width() - 24,
                                   area.bottom() - top - side - 16)
                align = Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop
            p.setPen(QColor(config.COLOR_MUTED))
            p.drawText(text_area, align | Qt.TextFlag.TextWordWrap, self._placeholder)
            return

        iw, ih = image.width(), image.height()
        scale = min(area.width() / iw, area.height() / ih)
        w, h = iw * scale, ih * scale
        target = QRectF(area.x() + (area.width() - w) / 2, area.y() + (area.height() - h) / 2, w, h)
        path = QPainterPath()
        path.addRoundedRect(target, self._radius, self._radius)
        p.setClipPath(path)
        p.drawImage(target, image)
        p.setClipping(False)
        p.setPen(QPen(QColor(0, 229, 255, 110), 1))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(target, self._radius, self._radius)
