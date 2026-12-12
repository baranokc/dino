"""Shape features of a hand mask, all classical (no learning):

- Fourier descriptors (lectures L5-L7): the hand outline is read as a complex signal
  z(n) = x(n) + i*y(n) and transformed with the DFT. Dropping F(0) removes the position,
  dividing by |F(1)| removes the size, and taking magnitudes removes the rotation and the
  starting point. Keeping only the K lowest frequencies is an ideal lowpass filter on
  the outline: the overall shape stays, the noisy edge goes.
- Silhouette: the normalized mask scaled down to 16 x 16. Unlike the descriptors it keeps
  the orientation (U points up, H points sideways).
- Finger count from convexity defects (display only).

Everything is computed from the normalized SHAPE_SIZE mask (recorder.normalize_mask),
so recorded samples and live frames go through exactly the same steps.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

FD_POINTS = 64  # the outline is resampled to this many equally spaced points
FD_TERMS = 12  # frequencies kept on each side (the lowpass cut-off)
SIL_SIZE = 16


def largest_contour(mask: np.ndarray) -> np.ndarray | None:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    return c if len(c) >= 5 else None


def resample_closed(points: np.ndarray, n: int = FD_POINTS) -> np.ndarray:
    """n points equally spaced along a closed outline (by arc length)."""
    pts = points.reshape(-1, 2).astype(np.float64)
    closed = np.vstack([pts, pts[:1]])
    seg = np.hypot(*np.diff(closed, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    t = np.linspace(0.0, s[-1], n, endpoint=False)
    return np.column_stack([np.interp(t, s, closed[:, 0]), np.interp(t, s, closed[:, 1])])


def _spectrum(contour: np.ndarray) -> np.ndarray:
    pts = resample_closed(contour)
    z = pts[:, 0] + 1j * pts[:, 1]
    spec = np.fft.fft(z)
    if abs(spec[-1]) > abs(spec[1]):  # outline runs the other way round: flip it
        spec = np.fft.fft(z[::-1])
    return spec


def fourier_descriptor(contour: np.ndarray, terms: int = FD_TERMS) -> np.ndarray:
    """|F(k)| / |F(1)| for k = -terms..-1 and 2..terms (2*terms - 1 numbers)."""
    spec = _spectrum(contour)
    mag = np.abs(spec)
    scale = mag[1] if mag[1] > 1e-9 else 1.0
    return (np.concatenate([mag[-terms:], mag[2:terms + 1]]) / scale).astype(np.float32)


def lowpass_outline(contour: np.ndarray, terms: int = FD_TERMS) -> np.ndarray:
    """The outline rebuilt from its `terms` lowest frequencies (to draw what Dino 'sees')."""
    pts = resample_closed(contour)
    spec = np.fft.fft(pts[:, 0] + 1j * pts[:, 1])
    keep = np.zeros_like(spec)
    keep[:terms + 1] = spec[:terms + 1]
    keep[-terms:] = spec[-terms:]
    z = np.fft.ifft(keep)
    return np.column_stack([z.real, z.imag]).round().astype(np.int32).reshape(-1, 1, 2)


def silhouette(mask: np.ndarray, size: int = SIL_SIZE) -> np.ndarray:
    small = cv2.resize(mask, (size, size), interpolation=cv2.INTER_AREA)
    return (small.astype(np.float32) / 255.0).ravel()


def count_fingers(contour: np.ndarray | None) -> int:
    """Raised fingers, from the deep valleys between them (convexity defects).

    A valley counts if it is deep compared with the hand size and its angle is
    sharper than 90 degrees. n valleys -> n + 1 fingers. One raised finger has no
    valley, so a long, thin shape counts as 1.
    """
    if contour is None or len(contour) < 5:
        return 0
    x, y, w, h = cv2.boundingRect(contour)
    size = max(w, h)
    try:
        hull = cv2.convexHull(contour, returnPoints=False)
        defects = cv2.convexityDefects(contour, hull) if hull is not None and len(hull) > 3 else None
    except cv2.error:
        defects = None
    valleys = 0
    if defects is not None:
        for s, e, f, depth in defects.reshape(-1, 4):  # (N,1,4) in OpenCV 4, (N,4) in 5
            if depth / 256.0 < 0.18 * size:
                continue
            a, b, c = contour[s][0], contour[e][0], contour[f][0]
            v1, v2 = a - c, b - c
            cos = float(np.dot(v1, v2)) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
            if math.degrees(math.acos(max(-1.0, min(1.0, cos)))) < 90:
                valleys += 1
    if valleys:
        return min(5, valleys + 1)
    return 1 if max(w, h) > 1.8 * max(1, min(w, h)) else 0


@dataclass
class ShapeFeatures:
    fd: np.ndarray  # Fourier descriptor
    sil: np.ndarray  # silhouette
    fingers: int


def shape_features(mask: np.ndarray) -> ShapeFeatures | None:
    """Features of one normalized hand mask, or None if there is no hand in it."""
    contour = largest_contour(mask)
    if contour is None:
        return None
    return ShapeFeatures(fourier_descriptor(contour), silhouette(mask), count_fingers(contour))
