"""Moving signs with Dynamic Time Warping, on synthetic takes."""

import numpy as np

from dino.dictionary import SignDictionary
from dino.features import largest_contour, shape_features
from dino.motion import (MotionRecognizer, MotionTracker, active_part, frame_vectors,
                         sample_vectors, subsequence_dtw)
from dino.recorder import Recording, normalize_mask

from .shapes import HANDS, hand_mask
from .test_recognizer import fake_recording


def norm(mask):
    return normalize_mask(mask, largest_contour(mask))


def moving_recording(kind, jitter=0, n=48, still=8):
    """`still` frames of rest, the sign, then rest again.
    snap: open hand closes and opens twice in place (like "no").
    slide: one finger travels right, down-left, right (like "Z")."""
    rng = np.random.default_rng(jitter)
    speed = rng.uniform(0.85, 1.15)
    masks, cents = [], []
    for i in range(n):
        t = np.clip((i - still) / ((n - 2 * still) * speed), 0, 1)
        if kind == "snap":
            fingers = HANDS["five"] if np.cos(t * 4 * np.pi) > 0 else HANDS["fist"]
            pos = (0.5, 0.5)
        else:
            fingers = HANDS["one"]
            if t < 1 / 3:
                pos = (0.3 + 0.4 * 3 * t, 0.3)
            elif t < 2 / 3:
                pos = (0.7 - 0.4 * 3 * (t - 1 / 3), 0.3 + 0.4 * 3 * (t - 1 / 3))
            else:
                pos = (0.3 + 0.4 * 3 * (t - 2 / 3), 0.7)
        masks.append(norm(hand_mask(fingers, scale=rng.uniform(0.95, 1.05))))
        cents.append((pos[0] + rng.normal(0, 0.003), pos[1] + rng.normal(0, 0.003)))
    frames = [np.zeros((40, 40, 3), np.uint8) + i for i in range(n)]
    return Recording(frames, np.array(masks), np.array(cents, np.float32),
                     np.full(n, 0.2, np.float32), np.ones(n, bool), 25.0)


def vectors(rec):
    fds = np.array([shape_features(m).fd for m in rec.masks])
    return frame_vectors(rec.centroids, fds, rec.found, rec.fps)


def trained(tmp_path):
    d = SignDictionary(tmp_path)
    for word, kind in (("no", "snap"), ("Z", "slide")):
        for k in range(3):
            d.add_sample(d.get(word), moving_recording(kind, jitter=k))
    d.add_sample(d.get("V"), fake_recording(HANDS["V"]))  # a still sign: not a template here
    return d


def test_active_part_cuts_the_rest():
    vec = vectors(moving_recording("slide", still=10, n=50))
    part = active_part(vec)
    assert 20 <= len(part) <= 40


def test_dtw_handles_different_speeds():
    a = active_part(vectors(moving_recording("slide", jitter=1)))
    slow = np.repeat(a, 2, axis=0)  # the same sign, twice as slow
    other = active_part(vectors(moving_recording("snap", jitter=1)))
    same_cost, _ = subsequence_dtw(a, slow)
    other_cost, _ = subsequence_dtw(a, other)
    assert same_cost < 0.3 * other_cost


def test_subsequence_finds_the_sign_at_the_end():
    tpl = active_part(vectors(moving_recording("snap", jitter=2)))
    rest = np.repeat(tpl[:1], 15, axis=0)
    cost, start = subsequence_dtw(tpl, np.vstack([rest, tpl]))
    assert cost < 0.05 and abs(start - 15) <= 2


def test_recognizes_moving_signs_and_ignores_still_ones(tmp_path):
    rec = MotionRecognizer(trained(tmp_path))
    assert rec.words == ["Z", "no"]
    for word, kind in (("no", "snap"), ("Z", "slide")):
        live = vectors(moving_recording(kind, jitter=9, still=6))
        hits = [rec.classify(live[:e]) for e in range(12, len(live) + 1, 3)]
        said = {m.word for m in hits if m}
        assert said == {word}, (word, said)
    still = sample_vectors(np.load(__import__("io").BytesIO(_npz(fake_recording(HANDS["V"])))))
    assert all(rec.classify(still[:e]) is None for e in range(12, len(still) + 1, 3))


def _npz(r):
    import io
    buf = io.BytesIO()
    np.savez(buf, masks=r.masks, centroids=r.centroids, found=r.found, fps=r.fps)
    return buf.getvalue()


def test_tracker_says_a_moving_sign_once(tmp_path):
    tracker = MotionTracker(MotionRecognizer(trained(tmp_path)))
    take = moving_recording("slide", jitter=7, n=56)
    said = []
    for m, c in zip(take.masks, take.centroids):
        hit = tracker.update(True, tuple(c), shape_features(m).fd, 25.0)
        if hit:
            said.append(hit.word)
    assert said == ["Z"]
