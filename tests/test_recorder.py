"""Tests for recording a sign sample."""

import cv2
import numpy as np

from dino import config
from dino.recorder import SignRecorder, normalize_mask
from dino.segmentation import HandSegmenter, SegParams

from .test_segmentation import make_roi


def segment(roi):
    return HandSegmenter(SegParams(use_background=False)).process(roi)


def test_normalized_mask_ignores_position_and_size():
    small_far = make_roi(h=300, w=260)
    res_a = segment(small_far)
    # The same hand, twice as big and shifted: the normalized masks should match closely.
    big = np.full((700, 700, 3), (70, 45, 30), np.uint8)
    big[50:650, 150:670] = cv2.resize(small_far, (520, 600))
    res_b = segment(big)
    a = normalize_mask(res_a.mask, res_a.contour) > 0
    b = normalize_mask(res_b.mask, res_b.contour) > 0
    assert a.shape == (config.SHAPE_SIZE, config.SHAPE_SIZE)
    iou = (a & b).sum() / (a | b).sum()
    assert iou > 0.85


def test_empty_mask_when_no_hand():
    res = segment(make_roi(with_hand=False))
    assert normalize_mask(res.mask, res.contour).sum() == 0


def test_records_for_the_set_time():
    rec = SignRecorder(seconds=1.0)
    hand, empty = make_roi(), make_roi(with_hand=False)
    res_hand, res_empty = segment(hand), segment(empty)
    assert not rec.add(hand, res_hand, now=0.0)  # not started: ignored
    rec.start(now=10.0)
    done = False
    t = 10.0
    for i in range(30):
        t = 10.0 + i * 0.05
        roi, res = (empty, res_empty) if i % 5 == 0 else (hand, res_hand)
        done = rec.add(roi, res, now=t)
        if done:
            break
    assert done and t >= 11.0
    out = rec.finish()
    assert not rec.active
    n = len(out.frames)
    assert out.masks.shape == (n, config.SHAPE_SIZE, config.SHAPE_SIZE)
    assert out.centroids.shape == (n, 2) and out.areas.shape == (n,)
    assert np.isnan(out.centroids[0]).all()  # frame 0 had no hand
    assert 0.0 < out.centroids[1, 0] < 1.0  # normalized by the sign-area size
    assert 0.75 < out.seen_ratio < 0.85 and out.good
    assert abs(out.fps - 20.0) < 0.5


def test_a_take_without_a_hand_is_not_good():
    rec = SignRecorder(seconds=0.5)
    empty = make_roi(with_hand=False)
    res = segment(empty)
    rec.start(now=0.0)
    for i in range(12):
        if rec.add(empty, res, now=i * 0.05):
            break
    assert not rec.finish().good
