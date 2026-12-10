"""Teach Dino a sign: watch how it is done, then record a short sample from the camera.

Steps: ready -> countdown (3, 2, 1) -> recording (2 s) -> review (keep it or try again).
The main window forwards every camera frame here with update_packet().
"""

from __future__ import annotations

import cv2
from PySide6.QtCore import QTimer, Signal
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QPushButton, QStackedWidget, QVBoxLayout

from .. import config
from ..camera import FramePacket
from ..dictionary import Sign, SignDictionary, gif_bytes
from ..recorder import Recording, SignRecorder
from ..segmentation import draw_hand
from .gif_view import GifView
from .mascot import DinoMascot, mascot_pixmap
from .widgets import Card, RootBackground, VideoView

CYAN = config.hex_to_bgr(config.COLOR_CYAN)
WARN = config.hex_to_bgr(config.COLOR_WARN)
REC_RED = (70, 60, 255)

MSG_READY_GIF = "Watch the GIF on the left, then press Record. Keep your hand inside the frame."
MSG_READY_TEXT = "Nobody has recorded this one yet. Read how it is made, then press Record."
MSG_COUNTDOWN = "Get ready… {n}"
MSG_RECORDING = "Recording! Do the sign now."
MSG_GOOD = "Nice! Shall I keep this one?"
MSG_BAD = "I saw your hand in only {pct}% of the take. Let's try again."
MSG_SAVED = "Saved! I have {n} sample{s} of \"{word}\" now. One more makes me smarter."
MSG_NO_CAMERA = "I can't see the camera. Check the Translate tab."


def sample_count_text(n: int) -> str:
    return "no samples yet" if n == 0 else f"{n} sample{'s' if n != 1 else ''}"


class RecordDialog(QDialog):
    saved = Signal(object)  # the Sign, after a sample was added

    def __init__(self, dictionary: SignDictionary, sign: Sign, parent=None):
        super().__init__(parent)
        self.dictionary = dictionary
        self.sign = sign
        self.recorder = SignRecorder()
        self.state = "ready"  # ready | countdown | recording | review
        self.take: Recording | None = None
        self._countdown_left = 0
        self._seen_frame = False
        self._timer = QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self._tick)

        self.setWindowTitle(f"Teach Dino · {sign.word}")
        self.resize(1040, 640)
        self.setMinimumSize(900, 560)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        root = RootBackground()
        outer.addWidget(root)
        lay = QVBoxLayout(root)
        lay.setContentsMargins(22, 18, 22, 18)
        lay.setSpacing(14)

        head = QHBoxLayout()
        tag = QLabel("TEACH DINO")
        tag.setObjectName("cardTitle")
        self.word_label = QLabel(sign.word)
        self.word_label.setObjectName("dialogWord")
        head.addWidget(tag)
        head.addSpacing(12)
        head.addWidget(self.word_label)
        head.addStretch(1)
        self.count_chip = QLabel()
        self.count_chip.setObjectName("chip")
        head.addWidget(self.count_chip)
        lay.addLayout(head)

        body = QHBoxLayout()
        body.setSpacing(14)

        guide_card = Card("How to sign it")
        guide_card.setFixedWidth(340)
        self.guide = GifView()
        guide_card.body.addWidget(self.guide, 1)
        self.how = QLabel(sign.how or "No description yet.")
        self.how.setObjectName("howText")
        self.how.setWordWrap(True)
        guide_card.body.addWidget(self.how)
        kind = QLabel(("moving sign" if sign.moving else "still sign") + "  ·  " + sign.category)
        kind.setObjectName("hint")
        guide_card.body.addWidget(kind)
        body.addWidget(guide_card)

        take_card = Card("Your take")
        self.views = QStackedWidget()
        self.live = VideoView("Waiting for the camera…", radius=12)
        self.preview = GifView()
        self.views.addWidget(self.live)
        self.views.addWidget(self.preview)
        take_card.body.addWidget(self.views, 1)
        body.addWidget(take_card, 1)
        lay.addLayout(body, 1)

        bottom = QHBoxLayout()
        bottom.setSpacing(10)
        self.mascot = DinoMascot()
        self.mascot.setFixedSize(84, 76)
        self.message = QLabel()
        self.message.setObjectName("dinoLine")
        self.message.setWordWrap(True)
        bottom.addWidget(self.mascot)
        bottom.addWidget(self.message, 1)
        self.retry_btn = QPushButton("Try again")
        self.save_btn = QPushButton("Save sample")
        self.save_btn.setObjectName("primary")
        self.record_btn = QPushButton("Record")
        self.record_btn.setObjectName("primary")
        self.done_btn = QPushButton("Done")
        for b in (self.retry_btn, self.save_btn, self.record_btn, self.done_btn):
            b.setMinimumWidth(110)
            bottom.addWidget(b)
        self.record_btn.clicked.connect(self.start_countdown)
        self.retry_btn.clicked.connect(self._to_ready)
        self.save_btn.clicked.connect(self.save_take)
        self.done_btn.clicked.connect(self.close)
        lay.addLayout(bottom)

        self._load_guide()
        self._to_ready()

    # ------------------------------------------------------------ helpers
    def _load_guide(self) -> None:
        gif = self.dictionary.guide_gif(self.sign)
        if gif is not None:
            self.guide.set_file(gif)
        else:
            self.guide.clear("No recording yet:\nyou'll make the first one!", mascot_pixmap(240, "confused"))
        self.count_chip.setText(sample_count_text(len(self.sign.samples)))

    def _say(self, text: str, mood: str = "idle") -> None:
        self.message.setText(text)
        self.mascot.set_state(mood)

    def _set_buttons(self) -> None:
        review = self.state == "review"
        busy = self.state in ("countdown", "recording")
        self.retry_btn.setVisible(review)
        self.save_btn.setVisible(review)
        self.save_btn.setEnabled(review and self.take is not None and self.take.good)
        self.record_btn.setVisible(not review)
        self.record_btn.setEnabled(not busy)
        self.record_btn.setText("Record another" if self.sign.samples else "Record")
        self.done_btn.setEnabled(not busy)

    def _to_ready(self) -> None:
        self.state = "ready"
        self.take = None
        self.preview.clear()
        self.views.setCurrentWidget(self.live)
        self._say(MSG_READY_GIF if self.guide.has_gif else MSG_READY_TEXT)
        self._set_buttons()

    # ------------------------------------------------------------ recording
    def start_countdown(self) -> None:
        if not self._seen_frame:
            self._say(MSG_NO_CAMERA, "confused")
            return
        self.state = "countdown"
        self._countdown_left = config.RECORD_COUNTDOWN
        self._say(MSG_COUNTDOWN.format(n=self._countdown_left), "listening")
        self._set_buttons()
        self._timer.start()

    def _tick(self) -> None:
        self._countdown_left -= 1
        if self._countdown_left > 0:
            self._say(MSG_COUNTDOWN.format(n=self._countdown_left), "listening")
            return
        self._timer.stop()
        self.state = "recording"
        self.recorder.start()
        self._say(MSG_RECORDING, "talking")
        self._set_buttons()

    def _finish_recording(self) -> None:
        self.take = self.recorder.finish()
        self.state = "review"
        if self.take.frames:
            self.preview.set_data(gif_bytes(self.take.frames, self.take.fps))
            self.views.setCurrentWidget(self.preview)
        if self.take.good:
            self._say(MSG_GOOD, "happy")
        else:
            self._say(MSG_BAD.format(pct=round(self.take.seen_ratio * 100)), "confused")
        self._set_buttons()

    def save_take(self) -> None:
        if self.take is None or not self.take.good:
            return
        self.dictionary.add_sample(self.sign, self.take)
        n = len(self.sign.samples)
        if n == 1:
            self._load_guide()  # the first sample becomes the guide GIF
        self.count_chip.setText(sample_count_text(n))
        self.saved.emit(self.sign)
        self._to_ready()
        self._say(MSG_SAVED.format(n=n, s="" if n == 1 else "s", word=self.sign.word), "happy")

    # ------------------------------------------------------------ frames
    def update_packet(self, pkt: FramePacket) -> None:
        self._seen_frame = True
        x, y, w, h = pkt.roi_rect
        roi = pkt.frame[y:y + h, x:x + w]

        if self.state == "recording" and self.recorder.add(roi, pkt.seg):
            self._finish_recording()
            return
        if self.state == "review":
            return

        view = roi.copy()
        seg = pkt.seg
        if seg.found:
            draw_hand(view, seg.contour, seg.hull, seg.centroid)
        color = CYAN if seg.found else WARN
        cv2.rectangle(view, (1, 1), (w - 2, h - 2), color, 2, cv2.LINE_AA)

        if self.state == "countdown":
            text = str(self._countdown_left)
            font = cv2.FONT_HERSHEY_DUPLEX
            (tw, th), _ = cv2.getTextSize(text, font, 3, 5)
            cv2.putText(view, text, ((w - tw) // 2, (h + th) // 2), font, 3, CYAN, 5, cv2.LINE_AA)
        elif self.state == "recording":
            cv2.circle(view, (22, 24), 9, REC_RED, -1, cv2.LINE_AA)
            cv2.putText(view, "REC", (38, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.65, REC_RED, 2, cv2.LINE_AA)
            bar_w = int((w - 24) * self.recorder.progress())
            cv2.rectangle(view, (12, h - 18), (w - 12, h - 10), (60, 40, 20), -1)
            cv2.rectangle(view, (12, h - 18), (12 + bar_w, h - 10), CYAN, -1)
        else:
            label = "HAND DETECTED" if seg.found else "SHOW YOUR HAND"
            cv2.putText(view, label, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)

        self.live.set_image(view)

    def closeEvent(self, event) -> None:  # noqa: N802
        self._timer.stop()
        if self.recorder.active:
            self.recorder.finish()
        self.guide.clear()
        self.preview.clear()
        super().closeEvent(event)
