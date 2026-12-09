"""Small reusable widgets."""

from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (QColor, QIcon, QImage, QLinearGradient, QPainter, QPainterPath, QPen,
                           QPixmap, QRadialGradient)
from PySide6.QtWidgets import (QFrame, QGraphicsDropShadowEffect, QHBoxLayout, QLabel, QSizePolicy,
                               QSlider, QVBoxLayout, QWidget)

from .. import config


def bgr_to_qimage(img: np.ndarray) -> QImage:
    """OpenCV image (BGR or gray, uint8) -> QImage that owns its memory."""
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    else:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = np.ascontiguousarray(img)
    h, w = img.shape[:2]
    return QImage(img.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()


class VideoView(QWidget):
    """Shows an image scaled to fit, keeping the aspect ratio, with rounded corners."""

    def __init__(self, placeholder: str = "", radius: int = 10, parent=None):
        super().__init__(parent)
        self._image: QImage | None = None
        self._placeholder = placeholder
        self._radius = radius
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(120, 90)

    def set_image(self, img: np.ndarray | None) -> None:
        self._image = None if img is None else bgr_to_qimage(img)
        self.update()

    def set_placeholder(self, text: str) -> None:
        self._placeholder = text
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        area = QRectF(self.rect()).adjusted(1, 1, -1, -1)

        if self._image is None:
            p.setPen(QPen(QColor(config.COLOR_BORDER), 1))
            p.setBrush(QColor(config.COLOR_PANEL))
            p.drawRoundedRect(area, self._radius, self._radius)
            p.setPen(QColor(config.COLOR_MUTED))
            p.drawText(area, Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self._placeholder)
            return

        iw, ih = self._image.width(), self._image.height()
        scale = min(area.width() / iw, area.height() / ih)
        w, h = iw * scale, ih * scale
        target = QRectF(area.x() + (area.width() - w) / 2, area.y() + (area.height() - h) / 2, w, h)

        path = QPainterPath()
        path.addRoundedRect(target, self._radius, self._radius)
        p.setClipPath(path)
        p.drawImage(target, self._image)
        p.setClipping(False)
        p.setPen(QPen(QColor(0, 229, 255, 90), 1))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(target, self._radius, self._radius)


class Card(QFrame):
    """Rounded panel with an optional small uppercase title."""

    def __init__(self, title: str = "", parent=None):
        super().__init__(parent)
        self.setObjectName("card")
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(14, 12, 14, 14)
        self.body.setSpacing(8)
        if title:
            t = QLabel(title.upper())
            t.setObjectName("cardTitle")
            self.body.addWidget(t)


class StageTile(QFrame):
    """One step of the pipeline: a title and its image."""

    def __init__(self, title: str = "", parent=None):
        super().__init__(parent)
        self.setObjectName("card")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 6, 8, 8)
        lay.setSpacing(0)
        self.title = QLabel(title)
        self.title.setObjectName("tileTitle")
        self.view = VideoView("—", radius=6)
        lay.addWidget(self.title)
        lay.addWidget(self.view, 1)

    def show_stage(self, title: str, img: np.ndarray) -> None:
        if self.title.text() != title:
            self.title.setText(title)
        self.view.set_image(img)


class LabeledSlider(QWidget):
    """Name + slider + current value on one row."""

    valueChanged = Signal(int)

    def __init__(self, name: str, lo: int, hi: int, value: int, step: int = 1, parent=None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        self.name = QLabel(name)
        self.name.setFixedWidth(92)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(lo, hi)
        self.slider.setSingleStep(step)
        self.slider.setPageStep(step)
        self.slider.setValue(value)
        self.value = QLabel(str(value))
        self.value.setObjectName("mono")
        self.value.setFixedWidth(32)
        self.value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        lay.addWidget(self.name)
        lay.addWidget(self.slider, 1)
        lay.addWidget(self.value)
        self.slider.valueChanged.connect(self._changed)

    def _changed(self, v: int) -> None:
        self.value.setText(str(v))
        self.valueChanged.emit(v)

    def set_silently(self, v: int) -> None:
        """Update the value without emitting valueChanged (used when syncing from calibration)."""
        self.slider.blockSignals(True)
        self.slider.setValue(v)
        self.slider.blockSignals(False)
        self.value.setText(str(v))


class RootBackground(QWidget):
    """Window background: deep blue gradient, two soft glows and a faint dot grid."""

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        w, h = self.width(), self.height()
        base = QLinearGradient(0, 0, w, h)
        base.setColorAt(0, QColor("#040A15"))
        base.setColorAt(1, QColor("#08172D"))
        p.fillRect(self.rect(), base)

        for cx, cy, radius, color in ((w * 0.86, h * 0.30, w * 0.45, QColor(0, 229, 255, 34)),
                                      (w * 0.05, 0, w * 0.40, QColor(45, 140, 255, 30))):
            g = QRadialGradient(QPointF(cx, cy), radius)
            g.setColorAt(0, color)
            g.setColorAt(1, QColor(color.red(), color.green(), color.blue(), 0))
            p.fillRect(self.rect(), g)

        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(120, 200, 255, 16))
        step = 26
        for y in range(step // 2, h, step):
            for x in range(step // 2, w, step):
                p.drawEllipse(QPointF(x, y), 1.1, 1.1)


def add_glow(widget: QWidget, color: str = config.COLOR_CYAN, blur: int = 26, alpha: int = 150) -> None:
    """Soft neon glow around a widget."""
    effect = QGraphicsDropShadowEffect(widget)
    c = QColor(color)
    c.setAlpha(alpha)
    effect.setColor(c)
    effect.setBlurRadius(blur)
    effect.setOffset(0, 0)
    widget.setGraphicsEffect(effect)


def speaker_icon(size: int = 18, color: str = "#021220") -> QIcon:
    """A small speaker drawn with QPainter (emoji fonts render unevenly)."""
    pm = QPixmap(size * 2, size * 2)  # 2x for sharp edges on Retina screens
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.scale(2, 2)
    s = size / 18.0
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(color))
    body = QPainterPath(QPointF(2 * s, 7 * s))
    for x, y in ((5 * s, 7 * s), (9.5 * s, 3 * s), (9.5 * s, 15 * s), (5 * s, 11 * s), (2 * s, 11 * s)):
        body.lineTo(QPointF(x, y))
    body.closeSubpath()
    p.drawPath(body)
    p.setPen(QPen(QColor(color), 1.6 * s, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawArc(QRectF(8 * s, 5.5 * s, 5 * s, 7 * s), -50 * 16, 100 * 16)
    p.drawArc(QRectF(8 * s, 3 * s, 8.5 * s, 12 * s), -50 * 16, 100 * 16)
    p.end()
    pm.setDevicePixelRatio(2)
    return QIcon(pm)


class VideoStage(QWidget):
    """Lays out the camera view, the control bar and the mini pipeline strip.

    The video keeps the frame's aspect ratio (no empty bands around it), the bar sits
    right under it, and the strip takes whatever height is left (hidden if too small).
    """

    GAP = 10
    MIN_STRIP = 140

    def __init__(self, video: QWidget, bar: QWidget, strip: QWidget, parent=None):
        super().__init__(parent)
        self.video, self.bar, self.strip = video, bar, strip
        for wdg in (video, bar, strip):
            wdg.setParent(self)
        self.aspect = 16 / 9
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_aspect(self, aspect: float) -> None:
        if abs(aspect - self.aspect) > 0.01:
            self.aspect = aspect
            self._relayout()

    def minimumSizeHint(self):  # noqa: N802
        return QSize(480, 360)

    def resizeEvent(self, event) -> None:  # noqa: N802
        self._relayout()

    def _relayout(self) -> None:
        w, h, gap = self.width(), self.height(), self.GAP
        bar_h = self.bar.sizeHint().height()
        vw = float(w)
        vh = vw / self.aspect
        strip_h = h - vh - bar_h - 2 * gap
        if strip_h < self.MIN_STRIP:
            # Not enough height: shrink the video a little so the strip always fits.
            strip_h = self.MIN_STRIP
            vh = max(120.0, h - bar_h - 2 * gap - strip_h)
            vw = min(float(w), vh * self.aspect)
            vh = vw / self.aspect
            strip_h = max(0, h - vh - bar_h - 2 * gap)
        # Never make the column narrower than the control bar needs.
        bar_min = min(float(w), float(self.bar.minimumSizeHint().width()))
        if vw < bar_min:
            vw = bar_min
            vh = vw / self.aspect
            strip_h = max(0, h - vh - bar_h - 2 * gap)
        self.strip.setVisible(strip_h >= 80)
        x = int((w - vw) / 2)
        self.video.setGeometry(x, 0, int(vw), int(vh))
        self.bar.setGeometry(x, int(vh) + gap, int(vw), bar_h)
        if strip_h:
            self.strip.setGeometry(x, int(vh) + bar_h + 2 * gap, int(vw), int(strip_h))
