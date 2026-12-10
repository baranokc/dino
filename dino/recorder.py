"""Records one sample of a sign: a short burst of frames from the sign area.

For every frame we keep
  - the color image of the sign area (for the GIF),
  - the hand mask, cropped to the hand's bounding box and scaled to a fixed size,
    so the shape does not depend on where the hand is or how big it looks,
  - the centroid and area, normalized by the size of the sign area (the movement).

These are the raw material for the shape and motion features of the later phases.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np

from . import config
from .segmentation import SegResult


def normalize_mask(mask: np.ndarray, contour: np.ndarray | None, size: int = config.SHAPE_SIZE) -> np.ndarray:
    """Crop the mask to the hand's bounding box, pad it to a square and scale to size x size.

    Translation and scale no longer matter after this: a hand near the camera and the
    same hand further away give (almost) the same small mask.
    """
    out = np.zeros((size, size), np.uint8)
    if contour is None:
        return out
    x, y, w, h = cv2.boundingRect(contour)
    if w == 0 or h == 0:
        return out
    crop = mask[y:y + h, x:x + w]
    side = max(w, h)
    square = np.zeros((side, side), np.uint8)
    ox, oy = (side - w) // 2, (side - h) // 2
    square[oy:oy + h, ox:ox + w] = crop
    small = cv2.resize(square, (size, size), interpolation=cv2.INTER_AREA)
    return np.where(small > 127, 255, 0).astype(np.uint8)


@dataclass
class Recording:
    """One recorded sample of a sign."""

    frames: list[np.ndarray]  # color images of the sign area (BGR)
    masks: np.ndarray  # (T, SHAPE_SIZE, SHAPE_SIZE) uint8, normalized hand masks
    centroids: np.ndarray  # (T, 2) float32, centroid / sign-area size, NaN when no hand
    areas: np.ndarray  # (T,) float32, hand area / sign-area area
    found: np.ndarray  # (T,) bool
    fps: float

    @property
    def seen_ratio(self) -> float:
        """Share of the frames in which the hand was found."""
        return float(self.found.mean()) if len(self.found) else 0.0

    @property
    def good(self) -> bool:
        return len(self.found) > 0 and self.seen_ratio >= config.MIN_SEEN_RATIO


class SignRecorder:
    """Collects frames for RECORD_SECONDS after start(). Feed it with add()."""

    def __init__(self, seconds: float = config.RECORD_SECONDS):
        self.seconds = seconds
        self._t0: float | None = None
        self._clear()

    def _clear(self) -> None:
        self._frames: list[np.ndarray] = []
        self._masks: list[np.ndarray] = []
        self._centroids: list[tuple[float, float]] = []
        self._areas: list[float] = []
        self._found: list[bool] = []
        self._last_t = 0.0

    @property
    def active(self) -> bool:
        return self._t0 is not None

    def start(self, now: float | None = None) -> None:
        self._clear()
        self._t0 = time.monotonic() if now is None else now
        self._last_t = self._t0

    def progress(self, now: float | None = None) -> float:
        if self._t0 is None:
            return 0.0
        now = time.monotonic() if now is None else now
        return min(1.0, (now - self._t0) / self.seconds)

    def add(self, roi_bgr: np.ndarray, seg: SegResult, now: float | None = None) -> bool:
        """Store one frame. Returns True when the recording time is over."""
        if self._t0 is None:
            return False
        now = time.monotonic() if now is None else now
        h, w = roi_bgr.shape[:2]
        self._frames.append(roi_bgr.copy())
        self._masks.append(normalize_mask(seg.mask, seg.contour))
        if seg.centroid is not None:
            self._centroids.append((seg.centroid[0] / w, seg.centroid[1] / h))
        else:
            self._centroids.append((np.nan, np.nan))
        self._areas.append(seg.area_ratio if seg.found else 0.0)
        self._found.append(seg.found)
        self._last_t = now
        return now - self._t0 >= self.seconds

    def finish(self) -> Recording:
        """Stop and return what was recorded."""
        t0 = self._t0 if self._t0 is not None else self._last_t
        elapsed = max(1e-6, self._last_t - t0)
        n = len(self._frames)
        rec = Recording(
            frames=self._frames,
            masks=np.array(self._masks, np.uint8).reshape(n, config.SHAPE_SIZE, config.SHAPE_SIZE),
            centroids=np.array(self._centroids, np.float32).reshape(n, 2),
            areas=np.array(self._areas, np.float32),
            found=np.array(self._found, bool),
            fps=(n - 1) / elapsed if n > 1 else 0.0,
        )
        self._t0 = None
        return rec
