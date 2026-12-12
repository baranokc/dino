"""Translate tab: camera on the left, Dino and the sentence on the right."""

from __future__ import annotations

import time

import cv2
import numpy as np
from PySide6.QtCore import QTimer, Signal
from PySide6.QtWidgets import (QButtonGroup, QComboBox, QFrame, QHBoxLayout, QLabel, QLineEdit, QPushButton,
                               QStackedWidget,
                               QVBoxLayout, QWidget)

from .. import config
from ..camera import CameraWorker, FramePacket
from ..dictionary import SignDictionary
from ..features import lowpass_outline, shape_features
from ..motion import MotionRecognizer, MotionTracker
from ..recognizer import MIN_CONFIDENCE, Match, StaticRecognizer, Stabilizer
from ..recorder import normalize_mask
from ..segmentation import draw_hand, sample_box
from ..spelling import plan_sentence
from .dino_panel import DinoPanel, SentenceCard
from .sign_player import SignPlayer
from .widgets import Card, StageTile, VideoStage, VideoView

CYAN = config.hex_to_bgr(config.COLOR_CYAN)
WARN = config.hex_to_bgr(config.COLOR_WARN)

# Frames needed before Dino reacts, so a flickering mask does not make him chatter.
FOUND_FRAMES = 5
LOST_FRAMES = 20
HOLD_SECONDS = 3.5  # calibration messages stay at least this long

# Pipeline stages shown in the mini strip under the camera: (stage index, short title)
STRIP_STAGES = [(4, "Color mask"), (5, "Background diff"), (7, "Cleaned mask"), (8, "Hand + hull")]

MSG_HELLO = "Hi, I'm Dino! Put your hand in the box on the right and I'll translate your signs."
MSG_SEE_YOU = "I can see you! Go ahead and sign."
MSG_WAITING = "Put your hand in the box, I'm waiting."
MSG_BG_COUNTDOWN = "Take your hand out of the box, I'll memorize the background…"
MSG_BG_LEARNING = "Memorizing the background, stay out of the box!"
MSG_BG_DONE = "Got the background! Now show me your color."
MSG_COLOR_COUNTDOWN = "Cover the small square with your hand so I can learn your color…"
MSG_COLOR_DONE = "Color learned! Now I can see you much better."
MSG_RESET = "I forgot everything. Let's calibrate again."
MSG_NOTHING_TO_SIGN = "Type an English word or sentence first, then press “Sign it”."
MSG_YOUR_TURN = "Your turn! Try those signs in front of the camera."
MSG_UNKNOWN = "I don't know this sign yet. Will you teach me? Press “Teach Dino” below."
MSG_NO_SIGNS = ("I don't know any signs yet. Record a few in the Dictionary (2 or more takes "
                "each), then show them to me.")
WHITE = (255, 255, 255)


def draw_brackets(img: np.ndarray, rect, color, length: int = 26, thickness: int = 3) -> None:
    """HUD-style corner brackets around a rectangle."""
    x, y, w, h = rect
    for cx, cy, dx, dy in ((x, y, 1, 1), (x + w, y, -1, 1), (x, y + h, 1, -1), (x + w, y + h, -1, -1)):
        cv2.line(img, (cx, cy), (cx + dx * length, cy), color, thickness, cv2.LINE_AA)
        cv2.line(img, (cx, cy), (cx, cy + dy * length), color, thickness, cv2.LINE_AA)


class LiveTab(QWidget):
    openPipeline = Signal()
    teachRequested = Signal()
    addWordRequested = Signal(str)

    def __init__(self, worker: CameraWorker, dictionary: SignDictionary, parent=None):
        super().__init__(parent)
        self.worker = worker
        self.dictionary = dictionary
        self.recognizer = StaticRecognizer(dictionary)
        self.stabilizer = Stabilizer()
        self.motion = MotionRecognizer(dictionary)
        self.tracker = MotionTracker(self.motion)
        self.guess: Match | None = None  # Dino's guess for the current frame
        self._countdown_kind: str | None = None  # "color" | "background"
        self._countdown_left = 0
        self._timer = QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self._tick)
        self._hold_until = 0.0
        self._hand_visible = False
        self._found_streak = 0
        self._lost_streak = 0
        self._was_learning = False

        root = QHBoxLayout(self)
        root.setContentsMargins(0, 10, 0, 0)
        root.setSpacing(14)

        # ---------------- left: camera, control bar, mini pipeline strip
        self.video = VideoView("Starting camera…", radius=14)

        bar = QFrame()
        bar.setObjectName("card")
        bar_lay = QHBoxLayout(bar)
        bar_lay.setContentsMargins(12, 10, 12, 10)
        bar_lay.setSpacing(8)

        self.camera_box = QComboBox()
        self.camera_box.setToolTip("Camera to use. Your choice is remembered.")
        self.camera_box.setMinimumWidth(150)
        self.camera_box.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.camera_box.setMinimumContentsLength(14)
        bar_lay.addWidget(self.camera_box)
        bar_lay.addSpacing(6)

        self.skin_btn = QPushButton("Skin")
        self.glove_btn = QPushButton("Glove")
        self._mode_group = QButtonGroup(self)
        for b in (self.skin_btn, self.glove_btn):
            b.setObjectName("segment")
            b.setCheckable(True)
            self._mode_group.addButton(b)
            bar_lay.addWidget(b)
        self.skin_btn.setChecked(True)
        self.skin_btn.setToolTip("Skin color is thresholded in YCrCb space.")
        self.glove_btn.setToolTip("A plain-colored glove is thresholded in HSV space. Most robust in bad light.")
        self.skin_btn.clicked.connect(lambda: self.worker.set_params(mode="skin"))
        self.glove_btn.clicked.connect(lambda: self.worker.set_params(mode="glove"))

        sep = QFrame()
        sep.setFixedWidth(1)
        sep.setStyleSheet(f"background: {config.COLOR_BORDER};")
        bar_lay.addSpacing(6)
        bar_lay.addWidget(sep)
        bar_lay.addSpacing(6)

        self.bg_btn = QPushButton("Learn background")
        self.color_btn = QPushButton("Sample color")
        self.reset_btn = QPushButton("Reset")
        self.bg_btn.setToolTip("Keep your hand out of the box; the empty background is averaged over 30 frames.")
        self.color_btn.setToolTip("Cover the small square in the box with your hand (or glove).")
        self.bg_btn.clicked.connect(lambda: self._start_countdown("background"))
        self.color_btn.clicked.connect(lambda: self._start_countdown("color"))
        self.reset_btn.clicked.connect(self._reset)
        for b in (self.bg_btn, self.color_btn, self.reset_btn):
            bar_lay.addWidget(b)

        bar_lay.addStretch(1)

        strip = QFrame()
        strip.setObjectName("card")
        strip_lay = QVBoxLayout(strip)
        strip_lay.setContentsMargins(12, 8, 12, 10)
        strip_lay.setSpacing(6)
        head = QHBoxLayout()
        title = QLabel("LIVE PIPELINE")
        title.setObjectName("cardTitle")
        head.addWidget(title)
        head.addSpacing(8)
        self.chips = [QLabel() for _ in range(3)]
        for chip in self.chips:
            chip.setObjectName("chip")
            head.addWidget(chip)
        self.status = self.chips[1]  # "background ..." chip, also read by tests
        head.addStretch(1)
        more = QPushButton("Full pipeline →")
        more.setObjectName("link")
        more.clicked.connect(self.openPipeline.emit)
        head.addWidget(more)
        strip_lay.addLayout(head)
        tiles = QHBoxLayout()
        tiles.setSpacing(8)
        self.strip_tiles = [StageTile(name) for _, name in STRIP_STAGES]
        for tile in self.strip_tiles:
            tile.view.setMinimumSize(40, 30)  # let the thumbnails shrink in small windows
            tiles.addWidget(tile)
        strip_lay.addLayout(tiles, 1)

        self.stage = VideoStage(self.video, bar, strip)
        root.addWidget(self.stage, 1)

        # ---------------- right: Dino + sentence
        right_w = QWidget()
        right_w.setFixedWidth(380)
        right = QVBoxLayout(right_w)
        right.setContentsMargins(0, 0, 0, 0)
        right.setSpacing(12)

        dino_card = Card("Translation")
        self.dino = DinoPanel()
        self.player = SignPlayer(dictionary)
        self.player.finished.connect(self.stop_signing)
        self.player.addWordRequested.connect(self.addWordRequested.emit)
        self.dino_stack = QStackedWidget()
        self.dino_stack.addWidget(self.dino)
        self.dino_stack.addWidget(self.player)
        dino_card.body.addWidget(self.dino_stack, 1)

        # Text -> sign: type English, Dino shows how to sign it.
        text_row = QHBoxLayout()
        text_row.setSpacing(6)
        self.text_input = QLineEdit()
        self.text_input.setPlaceholderText("Type English, e.g. thank you shush")
        self.text_input.setClearButtonEnabled(True)
        self.text_input.returnPressed.connect(self.sign_text)
        self.sign_btn = QPushButton("Sign it")
        self.sign_btn.setObjectName("primary")
        self.sign_btn.clicked.connect(self.sign_text)
        text_row.addWidget(self.text_input, 1)
        text_row.addWidget(self.sign_btn)
        dino_card.body.addLayout(text_row)

        self.teach_btn = QPushButton("Teach Dino a sign")
        self.teach_btn.setToolTip("Dino doesn't know a sign? Pick its word and record it.")
        self.teach_btn.clicked.connect(self.teachRequested.emit)
        dino_card.body.addWidget(self.teach_btn)
        right.addWidget(dino_card, 1)

        self.sentence = SentenceCard()
        right.addWidget(self.sentence)
        root.addWidget(right_w)

        self.dino.say(MSG_HELLO)

    # ------------------------------------------------------------ Dino helpers
    def _say_held(self, text: str, mood: str | None = None) -> None:
        """A calibration message: hand-tracking chatter will not overwrite it for a while."""
        self.dino.say(text, mood=mood)
        self._hold_until = time.monotonic() + HOLD_SECONDS

    def show_translation(self, word: str) -> None:
        """Called by the recognizer: Dino says the word, it joins the sentence."""
        self.dino.say(word, kind="translation", mood="happy")
        self.sentence.add_word(word)
        self._hold_until = time.monotonic() + HOLD_SECONDS

    # ------------------------------------------------------------ text -> sign
    def sign_text(self) -> None:
        """Show the signs for the typed text, one by one."""
        steps = plan_sentence(self.text_input.text(), self.dictionary)
        if not steps:
            self.stop_signing()
            self.dino.say(MSG_NOTHING_TO_SIGN, mood="confused")
            return
        self.dino_stack.setCurrentWidget(self.player)
        self.player.play(steps)

    def stop_signing(self) -> None:
        if self.dino_stack.currentWidget() is self.player:
            self.dino_stack.setCurrentWidget(self.dino)
            self.dino.say(MSG_YOUR_TURN, mood="happy")

    def show_unknown(self) -> None:
        known = self.recognizer.words or self.motion.words
        self._say_held(MSG_UNKNOWN if known else MSG_NO_SIGNS, mood="confused")

    # ------------------------------------------------------------ recognition
    def recognize(self, pkt: FramePacket) -> None:
        """Still signs: guess every frame, Dino speaks once the guess is steady.
        Moving signs: the last seconds are compared with recorded ones (DTW)."""
        seg = pkt.seg
        busy = (self._countdown_kind or pkt.learning_background
                or self.dino_stack.currentWidget() is not self.dino)
        if busy:
            self.guess = None
            self.stabilizer.reset()
            self.tracker.reset()
            return
        self.recognizer.refresh()  # cheap unless the dictionary changed
        self.motion.refresh()
        self.guess = None
        centroid, features = None, None
        if seg.found:
            features = shape_features(normalize_mask(seg.mask, seg.contour))
            self.guess = self.recognizer.classify_features(features)
            _, _, w, h = pkt.roi_rect
            centroid = (seg.centroid[0] / w, seg.centroid[1] / h)
        moving = self.tracker.update(seg.found, centroid, features.fd if features else None, pkt.fps)
        if moving:
            self.stabilizer.quiet()
            self.show_translation(moving.word)
            return
        event = self.stabilizer.update(seg.found, centroid, self.guess)
        if event == ("unknown", None):
            self.show_unknown()
        elif event:
            self.show_translation(event[1])

    # ------------------------------------------------------------ calibration
    def _start_countdown(self, kind: str) -> None:
        self._countdown_kind = kind
        self._countdown_left = config.CALIBRATION_COUNTDOWN
        self.bg_btn.setEnabled(False)
        self.color_btn.setEnabled(False)
        self._say_held(MSG_BG_COUNTDOWN if kind == "background" else MSG_COLOR_COUNTDOWN)
        self._timer.start()

    def _tick(self) -> None:
        self._countdown_left -= 1
        if self._countdown_left > 0:
            return
        self._timer.stop()
        if self._countdown_kind == "background":
            self.worker.learn_background()
            self._say_held(MSG_BG_LEARNING)
        else:
            self.worker.sample_color()
            self._say_held(MSG_COLOR_DONE, mood="happy")
        self._countdown_kind = None
        self.bg_btn.setEnabled(True)
        self.color_btn.setEnabled(True)

    def _reset(self) -> None:
        self._timer.stop()
        self._countdown_kind = None
        self.bg_btn.setEnabled(True)
        self.color_btn.setEnabled(True)
        self.worker.reset()
        self._say_held(MSG_RESET)

    # ------------------------------------------------------------ frames
    def show_error(self, text: str) -> None:
        self.video.set_image(None)
        self.video.set_placeholder(text)
        self.dino.say("I couldn't open the camera… Check the note on the left.", mood="confused")

    def _update_hand_state(self, found: bool) -> None:
        if found:
            self._found_streak += 1
            self._lost_streak = 0
        else:
            self._lost_streak += 1
            self._found_streak = 0

        changed = None
        if not self._hand_visible and self._found_streak >= FOUND_FRAMES:
            self._hand_visible, changed = True, MSG_SEE_YOU
        elif self._hand_visible and self._lost_streak >= LOST_FRAMES:
            self._hand_visible, changed = False, MSG_WAITING

        self.dino.base_state = "listening" if self._hand_visible else "idle"
        if changed and time.monotonic() > self._hold_until and not self._countdown_kind:
            self.dino.say(changed)

    def update_packet(self, pkt: FramePacket) -> None:
        frame = pkt.frame.copy()
        x, y, w, h = pkt.roi_rect
        seg = pkt.seg

        # Dim everything outside the ROI so the search area is obvious.
        dim = (frame * 0.45).astype(np.uint8)
        dim[y:y + h, x:x + w] = frame[y:y + h, x:x + w]
        frame = dim

        color = CYAN if seg.found else WARN
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 1, cv2.LINE_AA)
        draw_brackets(frame, (x, y, w, h), color)
        label = "SIGN AREA  -  HAND DETECTED" if seg.found else "SIGN AREA  -  WAITING FOR HAND"
        cv2.putText(frame, label, (x + 2, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
        self.recognize(pkt)
        if seg.found:
            draw_hand(frame, seg.contour, seg.hull, seg.centroid, offset=(x, y))
            # What the recognizer compares: the outline after the Fourier lowpass.
            outline = lowpass_outline(seg.contour) + np.array([x, y], np.int32)
            cv2.polylines(frame, [outline], True, WHITE, 1, cv2.LINE_AA)
            if self.recognizer.words:
                sure = self.guess is not None and self.guess.confidence >= MIN_CONFIDENCE
                if self.guess:
                    text = f"DINO SEES: {self.guess.word.upper()}  {self.guess.confidence * 100:3.0f}%"
                else:
                    text = "DINO SEES: ?"
                cv2.putText(frame, text, (x + 10, y + h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            CYAN if sure else WARN, 2, cv2.LINE_AA)

        if self._countdown_kind == "color":
            sx, sy, sw, sh = sample_box((h, w))
            cv2.rectangle(frame, (x + sx, y + sy), (x + sx + sw, y + sy + sh), CYAN, 2, cv2.LINE_AA)
        if self._countdown_kind:
            text = str(self._countdown_left)
            font = cv2.FONT_HERSHEY_DUPLEX
            (tw, th), _ = cv2.getTextSize(text, font, 3, 4)
            cv2.putText(frame, text, (x + (w - tw) // 2, y + th + 20), font, 3, CYAN, 4, cv2.LINE_AA)

        self.video.set_image(frame)

        # Background learning finished -> Dino tells you
        if self._was_learning and not pkt.learning_background and pkt.has_background:
            self._say_held(MSG_BG_DONE, mood="happy")
        self._was_learning = pkt.learning_background

        self._update_hand_state(seg.found)

        bg = "learned" if pkt.has_background else ("learning" if pkt.learning_background else "none")
        self.chips[0].setText(f"area {seg.area_ratio * 100:4.1f}%")
        self.chips[1].setText(f"background {bg}")
        self.chips[2].setText(f"{pkt.fps:4.1f} fps")

        if self.stage.strip.isVisible():
            stages = list(seg.stages.values())
            for tile, (i, name) in zip(self.strip_tiles, STRIP_STAGES):
                tile.show_stage(name, stages[i])

        fh, fw = pkt.frame.shape[:2]
        self.stage.set_aspect(fw / fh)

        want_glove = pkt.params.mode == "glove"
        if self.glove_btn.isChecked() != want_glove:
            (self.glove_btn if want_glove else self.skin_btn).setChecked(True)
