"""Tests for the classical hand segmentation, on synthetic images."""

import cv2
import numpy as np

from dino.segmentation import HandSegmenter, SegParams, odd, sample_box

SKIN_BGR = (120, 160, 220)  # YCrCb ≈ (173, 161, 98): inside the default skin range
BACKGROUND_BGR = (70, 45, 30)  # dark blue wall
GLOVE_BGR = (255, 229, 0)  # cyan glove
RED_GLOVE_BGR = (20, 10, 200)  # red glove: hue close to 0/180, tests the wrap


def make_roi(color=SKIN_BGR, with_hand=True, h=300, w=260):
    roi = np.full((h, w, 3), BACKGROUND_BGR, np.uint8)
    if with_hand:
        # Palm + five fingers, roughly hand shaped and centered on the sample box.
        cv2.ellipse(roi, (w // 2, h // 2 + 20), (60, 75), 0, 0, 360, color, -1)
        for i, dx in enumerate((-50, -25, 0, 25, 50)):
            top = h // 2 - 110 + abs(dx)
            cv2.rectangle(roi, (w // 2 + dx - 9, top), (w // 2 + dx + 9, h // 2), color, -1)
    noise = np.random.default_rng(0).normal(0, 4, roi.shape)
    return np.clip(roi + noise, 0, 255).astype(np.uint8)


def test_odd_kernel_sizes():
    assert odd(0) == 1 and odd(4) == 5 and odd(7) == 7


def test_finds_skin_hand():
    seg = HandSegmenter(SegParams(use_background=False))
    res = seg.process(make_roi())
    assert res.found
    assert 0.12 < res.area_ratio < 0.45
    assert res.hull is not None and len(res.hull) >= 5
    cx, cy = res.centroid
    assert 90 < cx < 170 and 110 < cy < 210


def test_empty_roi_has_no_hand():
    seg = HandSegmenter(SegParams(use_background=False))
    res = seg.process(make_roi(with_hand=False))
    assert not res.found
    assert res.mask.sum() == 0


def test_whole_area_matching_is_not_a_hand():
    # After a bad color sample the whole box can match: that is not a hand.
    roi = np.full((300, 260, 3), SKIN_BGR, np.uint8)
    res = HandSegmenter(SegParams(use_background=False)).process(roi)
    assert not res.found
    assert res.area_ratio > 0.9


def test_all_nine_stages_are_produced():
    res = HandSegmenter().process(make_roi())
    assert len(res.stages) == 9
    for img in res.stages.values():
        assert img.dtype == np.uint8 and img.shape[:2] == (300, 260)


def test_background_subtraction_ignores_static_skin_colored_object():
    # A skin-colored box (e.g. a wooden door) is part of the background.
    empty = make_roi(with_hand=False)
    cv2.rectangle(empty, (5, 5), (60, 290), SKIN_BGR, -1)
    seg = HandSegmenter()
    seg.start_background_learning(frames=5)
    for _ in range(5):
        seg.process(empty)
    assert seg.has_background

    # Without the hand, nothing is found even though the box is skin colored.
    assert not seg.process(empty).found

    # With the hand, only the hand is found (the box stays out of the mask).
    frame = make_roi()
    cv2.rectangle(frame, (5, 5), (60, 290), SKIN_BGR, -1)
    res = seg.process(frame)
    assert res.found
    assert res.mask[:, 5:55].sum() == 0


def test_glove_calibration_from_sample_box():
    seg = HandSegmenter(SegParams(mode="glove", use_background=False, h_min=0, h_max=10))
    roi = make_roi(color=GLOVE_BGR)
    assert not seg.process(roi).found  # wrong hue range before calibration

    version = seg.params_version
    p = seg.calibrate_color(roi)
    assert seg.params_version == version + 1
    assert p.h_min <= 90 <= p.h_max  # cyan is around hue 90
    assert seg.process(roi).found


def test_red_glove_calibration_wraps_hue():
    seg = HandSegmenter(SegParams(mode="glove", use_background=False))
    roi = make_roi(color=RED_GLOVE_BGR)
    p = seg.calibrate_color(roi)
    assert p.h_min > p.h_max  # range wraps around 0
    assert seg.process(roi).found


def test_skin_calibration_tightens_range():
    seg = HandSegmenter(SegParams(use_background=False))
    roi = make_roi()
    p = seg.calibrate_color(roi)
    assert p.cr_min > 133 and p.cr_max < 190
    x, y, w, h = sample_box(roi.shape)
    assert w > 0 and h > 0
    assert seg.process(roi).found


def test_reset_restores_defaults_but_keeps_mode():
    seg = HandSegmenter(SegParams(mode="glove"))
    seg.set_params(h_min=5)
    seg.reset()
    assert seg.params.mode == "glove"
    assert seg.params.h_min == SegParams().h_min
    assert not seg.has_background
