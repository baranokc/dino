"""Nearest-template recognition and the stabilizer, on synthetic hands."""

import numpy as np

from dino.dictionary import SignDictionary
from dino.features import largest_contour
from dino.recognizer import Match, StaticRecognizer, Stabilizer, pick_frames
from dino.recorder import Recording, normalize_mask

from .shapes import HANDS, hand_mask


def norm(mask):
    return normalize_mask(mask, largest_contour(mask))


def fake_recording(fingers, n=20, jitter=0):
    """A take of a still sign: the same hand, slightly moved and resized in every frame."""
    rng = np.random.default_rng(jitter)
    masks = []
    for _ in range(n):
        m = hand_mask(fingers, scale=rng.uniform(0.85, 1.1), angle=rng.uniform(-6, 6),
                      shift=tuple(rng.integers(-15, 15, 2)))
        masks.append(norm(m))
    frames = [np.zeros((60, 60, 3), np.uint8) + i for i in range(n)]
    return Recording(frames, np.array(masks), np.full((n, 2), 0.5, np.float32),
                     np.full(n, 0.2, np.float32), np.ones(n, bool), 20.0)


def trained(tmp_path):
    d = SignDictionary(tmp_path)
    for word, hand in (("V", "V"), ("W", "W"), ("5", "five"), ("L", "L"), ("1", "one")):
        sign = d.get(word)
        for k in range(3):
            d.add_sample(sign, fake_recording(HANDS[hand], jitter=k))
    return d


def test_pick_frames_skips_the_ends():
    found = np.ones(20, bool)
    picked = pick_frames(found, 6)
    assert len(picked) == 6 and min(picked) >= 3 and max(picked) <= 16
    assert pick_frames(np.zeros(10, bool)) == []


def test_recognizes_trained_shapes(tmp_path):
    rec = StaticRecognizer(trained(tmp_path))
    assert rec.words == ["1", "5", "L", "V", "W"]
    for word, hand in (("V", "V"), ("W", "W"), ("5", "five"), ("L", "L"), ("1", "one")):
        m = rec.classify(norm(hand_mask(HANDS[hand], scale=0.9, angle=4, shift=(10, -5))))
        assert m is not None and m.word == word, (word, m)
        assert m.confidence > 0.2


def test_unknown_shape_is_rejected(tmp_path):
    rec = StaticRecognizer(trained(tmp_path))
    blob = np.zeros((300, 300), np.uint8)
    __import__("cv2").rectangle(blob, (40, 130), (260, 170), 255, -1)  # a long flat bar
    assert rec.classify(norm(blob)) is None


def test_moving_signs_and_empty_dictionary_are_ignored(tmp_path):
    d = SignDictionary(tmp_path)
    d.add_sample(d.get("hello"), fake_recording(HANDS["five"]))  # "hello" is a moving sign
    rec = StaticRecognizer(d)
    assert rec.words == [] and rec.classify(norm(hand_mask(HANDS["five"]))) is None


def test_reloads_when_the_dictionary_changes(tmp_path):
    d = trained(tmp_path)
    rec = StaticRecognizer(d)
    d.add_sample(d.get("A"), fake_recording(HANDS["fist"]))
    rec.refresh()
    assert "A" in rec.words


def test_stabilizer_says_each_word_once():
    st = Stabilizer(window=5, agree=0.8, unknown_frames=8)
    m = Match("C", 0.2, 0.9)
    events = [st.update(True, (0.5, 0.5), m) for _ in range(12)]
    assert events.count(("word", "C")) == 1
    # moving hand: nothing is said
    st.reset()
    moving = [st.update(True, (0.1 * i, 0.5), m) for i in range(10)]
    assert all(e is None for e in moving)


def test_stabilizer_reports_unknown_once_and_allows_repeats():
    st = Stabilizer(window=5, agree=0.8, unknown_frames=8)
    events = [st.update(True, (0.5, 0.5), None) for _ in range(20)]
    assert events.count(("unknown", None)) == 1
    st.reset()
    seq = [Match("C", 0.2, 0.9)] * 6 + [None] * 6 + [Match("C", 0.2, 0.9)] * 6
    events = [st.update(True, (0.5, 0.5), m) for m in seq]
    assert events.count(("word", "C")) == 2  # C, (nothing), C -> said twice


def test_stabilizer_resets_when_the_hand_leaves():
    st = Stabilizer(window=5, agree=0.8, lost_frames=3)
    for _ in range(6):
        st.update(True, (0.5, 0.5), Match("A", 0.1, 0.9))
    for _ in range(3):
        st.update(False, None, None)
    events = [st.update(True, (0.5, 0.5), Match("A", 0.1, 0.9)) for _ in range(6)]
    assert events.count(("word", "A")) == 1


def test_stabilizer_stays_quiet_when_unsure():
    st = Stabilizer(window=5, agree=0.8, min_confidence=0.2)
    events = [st.update(True, (0.5, 0.5), Match("A", 0.9, 0.1)) for _ in range(20)]
    assert all(e is None for e in events)  # always "A", but only 10 % sure
