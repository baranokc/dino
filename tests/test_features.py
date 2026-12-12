"""Fourier descriptors, silhouettes and finger counting on synthetic hands."""

import numpy as np

from dino.features import (count_fingers, fourier_descriptor, largest_contour, lowpass_outline,
                           resample_closed, shape_features)
from dino.recorder import normalize_mask

from .shapes import HANDS, hand_mask


def fd(mask):
    return fourier_descriptor(largest_contour(mask))


def test_resample_is_evenly_spaced():
    square = np.array([[0, 0], [10, 0], [10, 10], [0, 10]])
    pts = resample_closed(square, 8)
    steps = np.hypot(*np.diff(np.vstack([pts, pts[:1]]), axis=0).T)
    assert np.allclose(steps, 5.0)


def test_descriptor_ignores_position_size_and_rotation():
    base = fd(hand_mask(HANDS["V"]))
    moved = fd(hand_mask(HANDS["V"], scale=0.7, angle=35, shift=(-30, 10)))
    other = fd(hand_mask(HANDS["five"]))
    assert np.linalg.norm(base - moved) < 0.3 * np.linalg.norm(base - other)


def test_lowpass_outline_is_smooth_but_close():
    contour = largest_contour(hand_mask(HANDS["five"]))
    outline = lowpass_outline(contour, terms=12)
    assert outline.shape == (64, 1, 2)
    x, y, w, h = __import__("cv2").boundingRect(contour)
    ox, oy, ow, oh = __import__("cv2").boundingRect(outline)
    assert abs(w - ow) < 0.15 * w and abs(h - oh) < 0.15 * h


def test_silhouette_keeps_orientation():
    up = shape_features(normalize_mask(hand_mask(HANDS["V"]), largest_contour(hand_mask(HANDS["V"]))))
    side_mask = hand_mask(HANDS["V"], angle=90)
    side = shape_features(normalize_mask(side_mask, largest_contour(side_mask)))
    assert np.abs(up.sil - side.sil).mean() > 0.1  # silhouettes differ...
    assert np.linalg.norm(up.fd - side.fd) < 0.15  # ...descriptors do not


def test_finger_count():
    for name, expected in (("fist", 0), ("one", 1), ("V", 2), ("W", 3), ("five", 5)):
        assert count_fingers(largest_contour(hand_mask(HANDS[name]))) == expected, name


def test_no_hand_no_features():
    assert shape_features(np.zeros((64, 64), np.uint8)) is None
