"""Dino, the blue dinosaur mascot. Drawn with QPainter (vector), animated with a timer.

States:
    idle       breathing, blinking
    listening  hand in view: looks toward the camera, eyes a bit wider
    talking    mouth moves, little arms wave (used while the speech bubble types)
    happy      bounces with closed happy eyes (a sign was translated / learned)
    confused   tilts and shows a question mark (unknown sign)
"""

from __future__ import annotations

import math
import time

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import (QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPen,
                           QPixmap, QRadialGradient)
from PySide6.QtWidgets import QSizePolicy, QWidget

# Design canvas: the dino is drawn in a 240 x 220 box and scaled to the widget.
CANVAS_W, CANVAS_H = 240.0, 220.0

BODY_LIGHT = QColor("#46B3FF")
BODY_DARK = QColor("#1C6BDB")
BODY_BACK = QColor("#1757B8")  # limbs on the far side
BELLY = QColor("#C4F6FF")
SPIKE = QColor("#00E5FF")
OUTLINE = QColor("#08295E")
PUPIL = QColor("#061325")
BLUSH = QColor(255, 140, 180, 110)
GLOW = QColor(0, 229, 255, 55)

STATES = ("idle", "listening", "talking", "happy", "confused")


def _point_on_ellipse(cx, cy, rx, ry, deg):
    a = math.radians(deg)
    return cx + rx * math.cos(a), cy + ry * math.sin(a), a


class DinoMascot(QWidget):
    def __init__(self, animated: bool = True, parent=None):
        super().__init__(parent)
        self.state = "idle"
        self._t0 = time.perf_counter()
        self._next_blink = 2.5
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(60, 55)
        self._timer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self.update)
        if animated:
            self._timer.start()

    def set_state(self, state: str) -> None:
        if state in STATES and state != self.state:
            self.state = state
            self.update()

    # ------------------------------------------------------------------ paint
    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        scale = min(self.width() / CANVAS_W, self.height() / CANVAS_H)
        p.translate((self.width() - CANVAS_W * scale) / 2, (self.height() - CANVAS_H * scale) / 2)
        p.scale(scale, scale)
        self.draw(p, time.perf_counter() - self._t0 if self._timer.isActive() else 0.0)

    def draw(self, p: QPainter, t: float) -> None:
        s = self.state
        talking = s == "talking"
        bob = math.sin(t * 2.2) * 2.0
        if s == "happy":
            bob = -abs(math.sin(t * 7)) * 8
        tilt = math.sin(t * 3) * 4 - 6 if s == "confused" else 0.0

        blink = False
        if self._timer.isActive() and s not in ("happy",):
            if t > self._next_blink + 0.14:
                self._next_blink = t + 2.5 + (hash(int(t)) % 20) / 10
            blink = self._next_blink <= t <= self._next_blink + 0.14

        # Ground glow / shadow (does not bob)
        g = QRadialGradient(QPointF(130, 206), 80)
        g.setColorAt(0, GLOW)
        g.setColorAt(1, QColor(0, 229, 255, 0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(g)
        p.drawEllipse(QPointF(130, 206), 85 - bob, 10)

        p.save()
        p.translate(0, bob)
        p.translate(120, 150)
        p.rotate(tilt)
        p.translate(-120, -150)

        outline = QPen(OUTLINE, 3.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap,
                       Qt.PenJoinStyle.RoundJoin)
        body_grad = QLinearGradient(60, 30, 170, 200)
        body_grad.setColorAt(0, BODY_LIGHT)
        body_grad.setColorAt(1, BODY_DARK)

        # --- far-side leg and arm (darker, drawn first)
        p.setPen(outline)
        p.setBrush(BODY_BACK)
        p.drawRoundedRect(QRectF(146, 168, 24, 30), 11, 11)
        self._arm(p, 112, 140, -25 + (math.sin(t * 9 + 1) * 22 if talking else 0), BODY_BACK, outline)

        # --- spikes along the back (behind the body)
        p.setBrush(SPIKE)
        p.setPen(QPen(OUTLINE, 2.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap,
                      Qt.PenJoinStyle.RoundJoin))
        for deg, size in ((-128, 16), (-100, 19), (-72, 19), (-45, 16)):
            self._spike(p, *_point_on_ellipse(84, 74, 46, 46, deg), size)
        for deg, size in ((-115, 18), (-88, 19), (-62, 18), (-38, 15)):
            self._spike(p, *_point_on_ellipse(132, 146, 56, 46, deg), size)
        self._spike(p, 196, 116, math.radians(-60), 14)

        # --- tail + body + neck + head as one outlined shape
        tail = QPainterPath()
        tail.moveTo(150, 118)
        tail.cubicTo(185, 116, 214, 108, 236, 88)
        tail.cubicTo(230, 124, 200, 165, 150, 176)
        tail.closeSubpath()
        body = QPainterPath()
        body.addEllipse(QPointF(132, 146), 56, 46)
        neck = QPainterPath()
        neck.addEllipse(QPointF(102, 112), 32, 30)
        head = QPainterPath()
        head.addEllipse(QPointF(84, 74), 46, 46)
        snout = QPainterPath()
        snout.addRoundedRect(QRectF(14, 62, 80, 52), 26, 26)
        shape = tail.united(body).united(neck).united(head).united(snout)
        p.setPen(outline)
        p.setBrush(body_grad)
        p.drawPath(shape)

        # --- belly
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(BELLY)
        p.drawEllipse(QPointF(118, 156), 30, 30)
        p.setPen(QPen(QColor(8, 41, 94, 60), 1.6))
        for y in (140, 152, 164):
            p.drawLine(QPointF(98, y), QPointF(138, y))

        # --- near-side leg
        p.setPen(outline)
        p.setBrush(body_grad)
        p.drawRoundedRect(QRectF(104, 170, 28, 32), 12, 12)
        p.setPen(QPen(OUTLINE, 2))
        for x in (111, 118, 125):
            p.drawLine(QPointF(x, 197), QPointF(x, 201))

        # --- near-side arm (waves while talking: it "signs")
        wave = math.sin(t * 9) * 28 if talking else (math.sin(t * 2.2) * 4)
        if s == "happy":
            wave = -40 + math.sin(t * 14) * 15
        self._arm(p, 98, 144, -20 + wave, body_grad, outline)

        # --- face
        self._face(p, t, blink, talking)

        p.restore()

        if s == "confused":
            p.setPen(QColor(SPIKE))
            f = QFont("Helvetica Neue", 30)
            f.setBold(True)
            p.setFont(f)
            p.drawText(QPointF(118, 40 + math.sin(t * 4) * 3), "?")

    def _spike(self, p: QPainter, x: float, y: float, angle: float, size: float) -> None:
        """Rounded triangle pointing outward along `angle` from (x, y)."""
        nx, ny = math.cos(angle), math.sin(angle)
        tx, ty = -ny, nx
        base = size * 0.65
        tip = QPointF(x + nx * size, y + ny * size)
        a = QPointF(x + tx * base - nx * 4, y + ty * base - ny * 4)
        b = QPointF(x - tx * base - nx * 4, y - ty * base - ny * 4)
        path = QPainterPath(a)
        path.quadTo(QPointF(x + nx * size * 0.4 + tx * base * 0.5, y + ny * size * 0.4 + ty * base * 0.5), tip)
        path.quadTo(QPointF(x + nx * size * 0.4 - tx * base * 0.5, y + ny * size * 0.4 - ty * base * 0.5), b)
        path.closeSubpath()
        p.drawPath(path)

    def _arm(self, p: QPainter, x: float, y: float, angle_deg: float, brush, pen) -> None:
        p.save()
        p.translate(x, y)
        p.rotate(angle_deg)
        p.setPen(pen)
        p.setBrush(brush)
        p.drawRoundedRect(QRectF(-26, -6, 30, 13), 6.5, 6.5)
        p.drawEllipse(QPointF(-26, 0), 6.5, 6.5)  # little hand
        p.restore()

    def _face(self, p: QPainter, t: float, blink: bool, talking: bool) -> None:
        s = self.state
        ex, ey = 68, 66  # eye center

        # Eye
        if s == "happy":
            p.setPen(QPen(PUPIL, 3.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.setBrush(Qt.BrushStyle.NoBrush)
            path = QPainterPath(QPointF(ex - 11, ey + 4))
            path.quadTo(QPointF(ex, ey - 12), QPointF(ex + 11, ey + 4))
            p.drawPath(path)
        elif blink:
            p.setPen(QPen(PUPIL, 3.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawLine(QPointF(ex - 11, ey + 2), QPointF(ex + 11, ey + 2))
        else:
            big = 1.12 if s == "listening" else 1.0
            p.setPen(QPen(OUTLINE, 2.4))
            p.setBrush(QColor("white"))
            p.drawEllipse(QPointF(ex, ey), 14 * big, 16 * big)
            look_x = -5 if s == "listening" else -2 + math.sin(t * 0.7) * 2
            look_y = -3 if s == "confused" else 1
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(PUPIL)
            p.drawEllipse(QPointF(ex + look_x, ey + look_y + 1), 8 * big, 9 * big)
            p.setBrush(QColor("white"))
            p.drawEllipse(QPointF(ex + look_x - 3, ey + look_y - 3), 3, 3)
            p.drawEllipse(QPointF(ex + look_x + 3, ey + look_y + 4), 1.4, 1.4)

        # Brow when confused
        if s == "confused":
            p.setPen(QPen(OUTLINE, 3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawLine(QPointF(ex - 12, ey - 24), QPointF(ex + 10, ey - 19))

        # Nostril
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(OUTLINE)
        p.drawEllipse(QPointF(26, 80), 2.6, 2.0)

        # Blush
        p.setBrush(BLUSH)
        p.drawEllipse(QPointF(86, 94), 9, 5.5)

        # Mouth
        if talking:
            open_ = 3 + abs(math.sin(t * 13)) * 9
            p.setPen(QPen(OUTLINE, 2.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap,
                          Qt.PenJoinStyle.RoundJoin))
            p.setBrush(QColor("#0B1F45"))
            mouth = QPainterPath(QPointF(24, 99))
            mouth.quadTo(QPointF(44, 101), QPointF(64, 97))
            mouth.quadTo(QPointF(46, 100 + open_ * 1.6), QPointF(24, 99))
            p.drawPath(mouth)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor("#FF7FA8"))
            p.drawEllipse(QPointF(44, 100 + open_ * 0.7), 7, open_ * 0.35)
        else:
            p.setPen(QPen(OUTLINE, 2.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.setBrush(Qt.BrushStyle.NoBrush)
            mouth = QPainterPath(QPointF(24, 99))
            if s == "confused":
                mouth.quadTo(QPointF(40, 94), QPointF(58, 100))
            elif s == "happy":
                mouth.quadTo(QPointF(42, 112), QPointF(64, 97))
            else:
                mouth.quadTo(QPointF(42, 106), QPointF(62, 97))
            p.drawPath(mouth)
            # tiny tooth for charm
            p.setPen(QPen(OUTLINE, 1.4))
            p.setBrush(QColor("white"))
            tooth = QPainterPath(QPointF(48, 101.5))
            tooth.lineTo(QPointF(52, 100.5))
            tooth.lineTo(QPointF(50.5, 105.5))
            tooth.closeSubpath()
            p.drawPath(tooth)


def mascot_pixmap(size: int, state: str = "idle") -> QPixmap:
    """Static picture of Dino, e.g. for the window icon or the header."""
    pm = QPixmap(size, size)
    pm.fill(Qt.GlobalColor.transparent)
    w = DinoMascot(animated=False)
    w.state = state
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    scale = size / CANVAS_W
    p.translate(0, (size - CANVAS_H * scale) / 2)
    p.scale(scale, scale)
    w.draw(p, 0.0)
    p.end()
    w.deleteLater()
    return pm
