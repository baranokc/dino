"""Recognizes still signs (letters, numbers, still words) by nearest template.

Templates: a few frames from every recorded sample of a still sign. A live frame is
compared with all of them:

1. Fourier distance (the main test). If the frame's Fourier descriptor is further than
   FD_MAX from every template of a sign, it is not that sign. On real recordings the
   same sign stays under ~0.14 and other hand shapes are mostly over ~0.2.
2. Among the signs that pass, the closest one wins (1-nearest neighbour) by
       d = (2 * d_fourier / FD_MAX + d_silhouette / SIL_SCALE) / 3
   The silhouette breaks ties between shapes that differ only in direction (U / H).
3. If the winner is barely closer than the second-best sign, the answer is unsure.

Confidence = 1 - d_fourier / FD_MAX: 100 % is a perfect match, 0 % is at the limit.

The Stabilizer then waits until the hand is still and the same confident answer wins
most of the recent frames, so Dino says each word once instead of flickering.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass

import numpy as np

from .dictionary import Sign, SignDictionary
from .features import ShapeFeatures, shape_features

FRAMES_PER_SAMPLE = 6  # frames taken from the middle of each recorded sample
FD_MAX = 0.17  # Fourier distance limit: further than this from a sign = not that sign
SIL_SCALE = 0.2  # typical silhouette distance, so both parts weigh about the same
MIN_MARGIN = 0.1  # winner must be at least 10 % closer than the second-best sign
MIN_CONFIDENCE = 0.2  # Dino only speaks when the steady answer is at least this sure


@dataclass
class Match:
    word: str
    distance: float
    confidence: float  # 0..1, how close the frame is to the sign's samples
    second: str | None = None


def pick_frames(found: np.ndarray, count: int = FRAMES_PER_SAMPLE) -> list[int]:
    """Evenly spaced frames with a hand, skipping the start and end of the take
    (the hand is still moving into or out of the sign there)."""
    idx = np.flatnonzero(found)
    if len(idx) == 0:
        return []
    lo, hi = int(len(idx) * 0.15), max(int(len(idx) * 0.85), int(len(idx) * 0.15) + 1)
    core = idx[lo:hi]
    if len(core) <= count:
        return core.tolist()
    return core[np.linspace(0, len(core) - 1, count).round().astype(int)].tolist()


class StaticRecognizer:
    def __init__(self, dictionary: SignDictionary):
        self.dictionary = dictionary
        self._version = -1
        self.labels: list[str] = []
        self.fd = np.zeros((0, 1), np.float32)
        self.sil = np.zeros((0, 1), np.float32)
        self.refresh()

    @staticmethod
    def usable(sign: Sign) -> bool:
        return not sign.moving and bool(sign.samples)

    @property
    def words(self) -> list[str]:
        return sorted(set(self.labels))

    def refresh(self, exclude: tuple[str, str] | None = None) -> None:
        """(Re)load the templates if the dictionary changed. `exclude` = (word, sample_id)
        leaves one sample out (used by the evaluation)."""
        if self.dictionary.version == self._version and exclude is None:
            return
        self._version = self.dictionary.version
        labels, fds, sils = [], [], []
        for sign in self.dictionary.signs.values():
            if not self.usable(sign):
                continue
            for sample_id in sign.samples:
                if exclude == (sign.word, sample_id):
                    continue
                try:
                    data = self.dictionary.load_sample(sign, sample_id)
                except (OSError, KeyError, ValueError):
                    continue
                for i in pick_frames(data["found"]):
                    f = shape_features(data["masks"][i])
                    if f is not None:
                        labels.append(sign.word)
                        fds.append(f.fd)
                        sils.append(f.sil)
        self.labels = labels
        self.fd = np.array(fds, np.float32) if fds else np.zeros((0, 1), np.float32)
        self.sil = np.array(sils, np.float32) if sils else np.zeros((0, 1), np.float32)

    def distances(self, mask: np.ndarray) -> dict[str, tuple[float, float]] | None:
        """For every sign: (closest Fourier distance, closest combined distance).
        None if the mask has no hand or nothing is recorded."""
        return self.feature_distances(shape_features(mask))

    def feature_distances(self, f: ShapeFeatures | None) -> dict[str, tuple[float, float]] | None:
        if f is None or not self.labels:
            return None
        d_fd = np.linalg.norm(self.fd - f.fd, axis=1)
        d_sil = np.abs(self.sil - f.sil).mean(axis=1)
        combined = (2 * d_fd / FD_MAX + d_sil / SIL_SCALE) / 3
        best: dict[str, tuple[float, float]] = {}
        for label, a, b in zip(self.labels, d_fd, combined):
            old = best.get(label, (np.inf, np.inf))
            best[label] = (min(old[0], float(a)), min(old[1], float(b)))
        return best

    def classify(self, mask: np.ndarray) -> Match | None:
        """The closest sign, or None if the shape is unknown or the answer is unsure."""
        return self.classify_features(shape_features(mask))

    def classify_features(self, f: ShapeFeatures | None) -> Match | None:
        best = self.feature_distances(f)
        if not best:
            return None
        passing = [w for w, (fd, _) in best.items() if fd <= FD_MAX]
        if not passing:
            return None
        word = min(passing, key=lambda w: best[w][1])
        fd, d1 = best[word]
        others = sorted((c, w) for w, (_, c) in best.items() if w != word)
        second = None
        if others:
            d2, second = others[0]
            if 1.0 - d1 / max(d2, 1e-9) < MIN_MARGIN:
                return None  # too close to call
        return Match(word, d1, max(0.0, 1.0 - fd / FD_MAX), second)


class Stabilizer:
    """Turns per-frame guesses into events: ("word", w) once per sign, ("unknown", None)
    when the hand holds a shape nobody recorded."""

    def __init__(self, window: int = 10, agree: float = 0.7, still: float = 0.05,
                 unknown_frames: int = 40, lost_frames: int = 6,
                 min_confidence: float = MIN_CONFIDENCE):
        self.window, self.agree, self.still = window, agree, still
        self.min_confidence = min_confidence
        self.unknown_frames, self.lost_frames = unknown_frames, lost_frames
        self.reset()

    def reset(self) -> None:
        self.labels: deque[str | None] = deque(maxlen=self.window)
        self.confidences: deque[float] = deque(maxlen=self.window)
        self.points: deque[tuple[float, float]] = deque(maxlen=self.window)
        self.emitted: str | None = None
        self.unknown_sent = False
        self.still_count = 0
        self.lost = 0

    def quiet(self) -> None:
        """A moving sign was just said: do not call its end pose an unknown sign."""
        self.emitted = None
        self.unknown_sent = True

    @property
    def is_still(self) -> bool:
        if len(self.points) < self.window:
            return False
        pts = np.array(self.points)
        return float(np.ptp(pts, axis=0).max()) < self.still

    def update(self, found: bool, centroid: tuple[float, float] | None,
               match: Match | None) -> tuple[str, str | None] | None:
        if not found or centroid is None:
            self.lost += 1
            if self.lost >= self.lost_frames:
                self.reset()
            return None
        self.lost = 0
        self.labels.append(match.word if match else None)
        self.confidences.append(match.confidence if match else 0.0)
        self.points.append(centroid)
        if not self.is_still:
            self.still_count = 0
            return None
        self.still_count += 1

        winner, votes = Counter(self.labels).most_common(1)[0]
        if votes < self.agree * self.window:
            return None
        if winner is None:  # holding a shape that matches nothing
            self.emitted = None  # (lets the same letter be signed twice: C, ?, C)
            if self.still_count >= self.unknown_frames and not self.unknown_sent:
                self.unknown_sent = True
                return ("unknown", None)
            return None
        sure = np.mean([c for w, c in zip(self.labels, self.confidences) if w == winner])
        if sure < self.min_confidence:
            return None  # it looks a bit like the sign, but not enough to say it
        if winner != self.emitted:
            self.emitted = winner
            self.unknown_sent = False
            return ("word", winner)
        return None
