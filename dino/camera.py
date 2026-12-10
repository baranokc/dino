"""Camera / video reading and per-frame processing on a background thread.

Cameras are opened through Qt Multimedia by their device, not by a number: OpenCV
numbers cameras in its own order, which on a Mac with an iPhone nearby (Continuity
Camera) does not always match the names in the camera list. Video files are read
with OpenCV.
"""

from __future__ import annotations

import queue
import sys
import threading
import time
from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np
from PySide6.QtCore import QObject, Qt, QThread, Signal
from PySide6.QtGui import QImage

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


# ---------------------------------------------------------------- choosing a camera

# Cameras we do not want by default: an iPhone used as a webcam (macOS Continuity
# Camera). Turkish words cover the names macOS uses when the system language is Turkish.
PHONE_CAMERA_WORDS = ("iphone", "ipad", "continuity", "süreklilik", "desk view", "masaüstü görünümü")


def _video_inputs() -> list:
    try:
        from PySide6.QtMultimedia import QMediaDevices
    except ImportError:
        return []
    return list(QMediaDevices.videoInputs())


def list_cameras() -> list[str]:
    """Camera names, in the system's order."""
    return [d.description() for d in _video_inputs()]


def camera_id(index: int) -> str | None:
    """Unique id of camera `index` (stays the same when other cameras come and go)."""
    devices = _video_inputs()
    return bytes(devices[index].id()).decode(errors="replace") if 0 <= index < len(devices) else None


def camera_index(cam_id: str | None) -> int | None:
    for i, d in enumerate(_video_inputs()):
        if cam_id and bytes(d.id()).decode(errors="replace") == cam_id:
            return i
    return None


def default_camera() -> int | None:
    """Index of the system's default camera (the built-in one on a Mac)."""
    for i, d in enumerate(_video_inputs()):
        if d.isDefault():
            return i
    return None


def is_phone(name: str) -> bool:
    return any(w in name.lower() for w in PHONE_CAMERA_WORDS)


def preferred_camera(names: list[str], saved: int | None = None, default: int | None = None) -> int:
    """The saved choice if it still exists, else the system default camera, else the first
    camera that is not a phone. (A renamed iPhone, e.g. "Baran Kamerası", has no telltale
    word in its name, so the system default is the more reliable hint.)"""
    if saved is not None and 0 <= saved < max(1, len(names)):
        return saved
    if default is not None and 0 <= default < len(names) and not is_phone(names[default]):
        return default
    for i, name in enumerate(names):
        if not is_phone(name):
            return i
    return 0


# ---------------------------------------------------------------- frame readers

def qimage_to_bgr(image: QImage) -> np.ndarray:
    """QImage (any format) -> OpenCV BGR image that owns its memory."""
    image = image.convertToFormat(QImage.Format.Format_BGR888)
    w, h, stride = image.width(), image.height(), image.bytesPerLine()
    buf = np.frombuffer(image.constBits(), np.uint8, count=stride * h).reshape(h, stride)
    return buf[:, :w * 3].reshape(h, w, 3).copy()


def best_format(formats, want_w: int = 1280, want_h: int = 720):
    """Camera format closest to want_w x want_h that runs at 24 fps or more."""
    def score(f):
        r = f.resolution()
        return (f.maxFrameRate() < 24, abs(r.width() - want_w) + abs(r.height() - want_h))
    usable = [f for f in formats if not f.isNull()]
    return min(usable, key=score) if usable else None


class QtCameraReader(QObject):
    """Frames from one camera device through Qt Multimedia.

    Created, started and released on the main thread; read() is called from the
    worker thread. Frames arrive on a Qt multimedia thread and are handed over
    through a condition variable.
    """

    def __init__(self, device, parent=None):
        super().__init__(parent)
        from PySide6.QtMultimedia import QCamera, QMediaCaptureSession, QVideoSink

        self.camera = QCamera(device)
        fmt = best_format(device.videoFormats())
        if fmt is not None:
            self.camera.setCameraFormat(fmt)
        self.session = QMediaCaptureSession()
        self.session.setCamera(self.camera)
        self.sink = QVideoSink()
        self.session.setVideoSink(self.sink)
        self.sink.videoFrameChanged.connect(self._on_frame, Qt.ConnectionType.DirectConnection)
        self.camera.errorOccurred.connect(self._on_error)

        self._cond = threading.Condition()
        self._frame: np.ndarray | None = None
        self._seq = 0
        self._read_seq = 0
        self.error_text: str | None = None

    def start(self) -> None:
        self.camera.start()

    def _on_frame(self, frame) -> None:
        if not frame.isValid():
            return
        image = frame.toImage()  # applies the frame's rotation / mirroring
        if image.isNull():
            return
        bgr = qimage_to_bgr(image)
        with self._cond:
            self._frame = bgr
            self._seq += 1
            self._cond.notify_all()

    def _on_error(self, error, text: str) -> None:
        with self._cond:
            self.error_text = text or "camera error"
            self._cond.notify_all()

    def read(self, timeout: float = 5.0) -> tuple[bool, np.ndarray | None]:
        """Wait for a frame newer than the last one returned."""
        with self._cond:
            ok = self._cond.wait_for(lambda: self._seq != self._read_seq or self.error_text, timeout)
            if not ok or self.error_text or self._frame is None:
                return False, None
            self._read_seq = self._seq
            return True, self._frame

    def release(self) -> None:
        self.camera.stop()
        with self._cond:
            self.error_text = self.error_text or "stopped"
            self._cond.notify_all()


class CvReader:
    """OpenCV VideoCapture (video files, or a camera if Qt cannot open it)."""

    def __init__(self, cap: cv2.VideoCapture, loop: bool):
        self.cap = cap
        self.loop = loop
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    def read(self, timeout: float = 5.0) -> tuple[bool, np.ndarray | None]:
        ok, frame = self.cap.read()
        if not ok and self.loop:  # loop video files (handy as a demo backup)
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.cap.read()
        return ok, frame

    def release(self) -> None:
        self.cap.release()


def open_cv_source(source: int | str) -> cv2.VideoCapture:
    if isinstance(source, int) and sys.platform == "darwin":
        cap = cv2.VideoCapture(source, cv2.CAP_AVFOUNDATION)
    else:
        cap = cv2.VideoCapture(source)
    if isinstance(source, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return cap


def camera_permission_granted() -> bool:
    """True if Qt may use the camera (on macOS the terminal / app you run from decides)."""
    try:
        from PySide6.QtCore import QCameraPermission, QCoreApplication
    except ImportError:
        return False
    app = QCoreApplication.instance()
    return app is not None and app.checkPermission(QCameraPermission()) == Qt.PermissionStatus.Granted


# ---------------------------------------------------------------- worker

MSG_NO_CAMERA = ("Could not open the camera. In System Settings → Privacy & Security → Camera, "
                 "allow the program you run the app from (Terminal, Claude, VS Code…), "
                 "then restart the app.")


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
        self._reader: QtCameraReader | CvReader | None = None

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
    def _open_reader(self) -> QtCameraReader | CvReader | None:
        if self.is_camera:
            devices = _video_inputs()
            if 0 <= self.source < len(devices) and camera_permission_granted():
                reader = QtCameraReader(devices[self.source])
                reader.start()
                return reader
            # Fallback: OpenCV asks macOS for the permission itself (retry once, right
            # after the permission dialog).
            for _ in range(2):
                cap = open_cv_source(self.source)
                if cap.isOpened():
                    return CvReader(cap, loop=False)
                cap.release()
            return None
        cap = open_cv_source(self.source)
        if cap.isOpened():
            return CvReader(cap, loop=True)
        cap.release()
        return None

    def open_and_start(self) -> bool:
        """Open the source on the CALLING (main) thread, then start reading on the worker.

        macOS asks for camera permission only from the main thread, and Qt camera
        objects must be created there.
        """
        reader = self._open_reader()
        if reader is None:
            self.error.emit(MSG_NO_CAMERA if self.is_camera else f"Could not open video: {self.source}")
            return False
        self._reader = reader
        self._running = True  # set before start(), so an early stop() is not lost
        self.start()
        return True

    def switch_source(self, source: int | str) -> bool:
        """Stop reading, then open another camera/video (on the calling thread)."""
        self.stop()
        self.source = source
        self.is_camera = isinstance(source, int)
        return self.open_and_start()

    def stop(self) -> None:
        """Stop the thread and release the camera (call from the main thread)."""
        self._running = False
        reader, self._reader = self._reader, None
        if isinstance(reader, QtCameraReader):
            reader.release()  # also wakes up a read() that is waiting
        self.wait(3000)
        if reader is not None and not isinstance(reader, QtCameraReader):
            reader.release()

    def run(self) -> None:
        reader = self._reader
        if reader is None:
            return

        frame_interval = 1.0 / max(1.0, reader.fps) if isinstance(reader, CvReader) and reader.loop else 0.0
        fps = 0.0
        last = time.perf_counter()

        while self._running:
            ok, frame = reader.read()
            if not self._running:
                break
            if not ok:
                if isinstance(reader, QtCameraReader) and reader.error_text and reader.error_text != "stopped":
                    self.error.emit(f"Camera error: {reader.error_text}")
                else:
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
