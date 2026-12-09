"""Camera / video reading and per-frame processing on a background thread."""

from __future__ import annotations

import queue
import sys
import time
from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal

from . import config
from .segmentation import HandSegmenter, SegParams, SegResult


@dataclass
class FramePacket:
    """Everything the UI needs to draw one frame."""

    frame: np.ndarray  # full mirrored frame (BGR)
    roi_rect: tuple[int, int, int, int]  # (x, y, w, h) in frame pixels
    seg: SegResult
    params: SegParams
    params_version: int
    has_background: bool
    learning_background: bool
    fps: float


def roi_from_frame(frame_shape: tuple[int, ...]) -> tuple[int, int, int, int]:
    h, w = frame_shape[:2]
    fx, fy, fw, fh = config.ROI_RECT
    return int(fx * w), int(fy * h), int(fw * w), int(fh * h)


# Cameras we do not want by default: an iPhone used as a webcam (macOS Continuity
# Camera) can show up as camera 0 when the phone is nearby. Turkish words cover
# the device names macOS uses when the system language is Turkish.
PHONE_CAMERA_WORDS = ("iphone", "ipad", "continuity", "süreklilik", "desk view", "masaüstü görünümü")


def list_cameras() -> list[str]:
    """Camera names, in the order the system lists them (normally the same order
    as OpenCV's camera indices on macOS and Windows)."""
    try:
        from PySide6.QtMultimedia import QMediaDevices
    except ImportError:
        return []
    return [d.description() for d in QMediaDevices.videoInputs()]


def preferred_camera(names: list[str], saved: int | None = None) -> int:
    """The saved choice if it still exists, else the first camera that is not a phone."""
    if saved is not None and 0 <= saved < max(1, len(names)):
        return saved
    for i, name in enumerate(names):
        if not any(w in name.lower() for w in PHONE_CAMERA_WORDS):
            return i
    return 0


def open_source(source: int | str) -> cv2.VideoCapture:
    if isinstance(source, int) and sys.platform == "darwin":
        cap = cv2.VideoCapture(source, cv2.CAP_AVFOUNDATION)
    else:
        cap = cv2.VideoCapture(source)
    if isinstance(source, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return cap


class CameraWorker(QThread):
    """Reads frames, runs the segmentation, emits FramePacket objects.

    The UI never touches the segmenter directly: it sends commands with
    submit(), and they run here between two frames, so there are no races.
    """

    packet_ready = Signal(object)
    error = Signal(str)

    def __init__(self, source: int | str = 0, segmenter: HandSegmenter | None = None, parent=None):
        super().__init__(parent)
        self.source = source
        self.is_camera = isinstance(source, int)
        self.segmenter = segmenter or HandSegmenter()
        self._commands: queue.SimpleQueue[Callable[[HandSegmenter, np.ndarray], None]] = queue.SimpleQueue()
        self._running = False
        self._cap: cv2.VideoCapture | None = None

    # -------------------------------------------------------------- commands
    def submit(self, command: Callable[[HandSegmenter, np.ndarray], None]) -> None:
        """Run command(segmenter, roi_bgr) on the worker thread before the next frame."""
        self._commands.put(command)

    def set_params(self, **changes) -> None:
        self.submit(lambda seg, roi: seg.set_params(**changes))

    def sample_color(self) -> None:
        self.submit(lambda seg, roi: seg.calibrate_color(roi))

    def learn_background(self) -> None:
        self.submit(lambda seg, roi: seg.start_background_learning())

    def reset(self) -> None:
        self.submit(lambda seg, roi: seg.reset())

    # -------------------------------------------------------------- thread
    def open_and_start(self) -> bool:
        """Open the source on the CALLING (main) thread, then start reading on the worker.

        macOS asks for camera permission only from the main thread; opening the
        camera inside run() fails with "can not spin main run loop from other thread".
        """
        cap = open_source(self.source)
        if not cap.isOpened() and self.is_camera:
            cap.release()
            cap = open_source(self.source)  # retry once, right after the permission dialog
        if not cap.isOpened():
            cap.release()
            if self.is_camera:
                self.error.emit(
                    "Could not open the camera. In System Settings → Privacy & Security → Camera, "
                    "allow the program you run the app from (Terminal, Claude, VS Code…), "
                    "then restart the app."
                )
            else:
                self.error.emit(f"Could not open video: {self.source}")
            return False
        self._cap = cap
        self._running = True  # set before start(), so an early stop() is not lost
        self.start()
        return True

    def switch_source(self, source: int | str) -> bool:
        """Stop reading, then open another camera/video (on the calling thread)."""
        self.stop()
        self.source = source
        self.is_camera = isinstance(source, int)
        self._cap = None
        return self.open_and_start()

    def stop(self) -> None:
        self._running = False
        self.wait(2000)

    def run(self) -> None:
        cap = self._cap
        if cap is None:
            return

        video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_interval = 0.0 if self.is_camera else 1.0 / max(1.0, video_fps)
        fps = 0.0
        last = time.perf_counter()

        while self._running:
            ok, frame = cap.read()
            if not ok:
                if not self.is_camera:  # loop video files (handy as a demo backup)
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                self.error.emit("The camera stopped sending frames.")
                break

            if self.is_camera:
                frame = cv2.flip(frame, 1)  # mirror, so it feels like a mirror
            scale = config.FRAME_WIDTH / frame.shape[1]
            frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

            x, y, w, h = roi_from_frame(frame.shape)
            roi = frame[y:y + h, x:x + w]

            while not self._commands.empty():
                self._commands.get()(self.segmenter, roi)

            seg = self.segmenter.process(roi)

            now = time.perf_counter()
            dt = now - last
            last = now
            fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps else 1.0 / max(dt, 1e-6)

            self.packet_ready.emit(FramePacket(
                frame=frame,
                roi_rect=(x, y, w, h),
                seg=seg,
                params=self.segmenter.params,
                params_version=self.segmenter.params_version,
                has_background=self.segmenter.has_background,
                learning_background=self.segmenter.learning_background,
                fps=fps,
            ))

            if frame_interval:
                spare = frame_interval - (time.perf_counter() - now)
                if spare > 0:
                    time.sleep(spare)

        cap.release()
