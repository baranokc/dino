"""Recognizes moving signs (no, Z, J, hello...) with Dynamic Time Warping.

A moving sign is a sequence of frames. Every frame becomes a small vector:
    [ hand velocity (x, y) ,  Fourier descriptor of the hand shape ]
Velocity instead of position, so it does not matter where in the box you sign.
Shape matters as much as path: in "no" the hand hardly travels, the fingers snap shut.

Dynamic Time Warping lines up two sequences that have the same steps at different
speeds (one slow "no", one fast "no") and returns how far apart they are after the
best alignment. The live camera keeps a buffer of the last few seconds; the end of
the buffer is compared with every recorded sample (subsequence DTW: the sign may start
anywhere in the buffer but must end now). The closest sign wins if it is close enough,
clearly closer than the next sign, and the hand really moved.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from .dictionary import Sign, SignDictionary
from .features import FD_TERMS, shape_features

FD_SIZE = 2 * FD_TERMS - 1
VEL_WEIGHT = 0.3  # 1 box-width per second counts like a 0.3 change of shape
SMOOTH = 5  # frames, for velocity and activity
ACTIVE_RATIO = 0.35  # a frame is "active" above this share of the take's peak activity
MIN_ACTIVITY = 0.06  # a matched stretch with less motion than this is not a moving sign
MAX_COST = 0.22  # DTW cost limit. Real takes: same sign <= 0.16, other signs >= 0.3
MIN_MARGIN = 0.12  # winner must be at least 12 % closer than the next moving sign
BUFFER_SECONDS = 3.5
CHECK_EVERY = 3  # run DTW every few frames, not every frame
DTW_STEP = 2  # DTW looks at every 2nd frame: 4x faster, the motion is still clear
COOLDOWN_SECONDS = 1.0  # after a sign is said, wait before looking for the next one


def _smooth(x: np.ndarray, n: int = SMOOTH) -> np.ndarray:
    if len(x) < 2:
        return x
    k = np.ones(min(n, len(x))) / min(n, len(x))
    if x.ndim == 1:
        return np.convolve(x, k, mode="same")
    return np.column_stack([np.convolve(x[:, i], k, mode="same") for i in range(x.shape[1])])


def fill_gaps(values: np.ndarray, found: np.ndarray) -> np.ndarray:
    """Frames without a hand take the value of the nearest frame with one."""
    values = values.astype(np.float32).copy()
    idx = np.flatnonzero(found)
    if len(idx) == 0:
        return values
    for i in np.flatnonzero(~found):
        values[i] = values[idx[np.argmin(np.abs(idx - i))]]
    return values


def frame_vectors(centroids: np.ndarray, fds: np.ndarray, found: np.ndarray, fps: float) -> np.ndarray:
    """One row per frame: [VEL_WEIGHT * velocity (box widths / second), Fourier descriptor]."""
    found = found.astype(bool) & np.isfinite(centroids).all(axis=1)
    c = fill_gaps(np.nan_to_num(centroids), found)
    f = fill_gaps(fds, found)
    vel = np.vstack([np.zeros((1, 2), np.float32), np.diff(c, axis=0)]) * fps
    return np.hstack([VEL_WEIGHT * _smooth(vel), f]).astype(np.float32)


def activity(vectors: np.ndarray) -> np.ndarray:
    """How much is happening in each frame: speed plus change of shape (smoothed)."""
    if len(vectors) < 2:
        return np.zeros(len(vectors), np.float32)
    speed = np.linalg.norm(vectors[:, :2], axis=1)
    shape = np.r_[0.0, np.linalg.norm(np.diff(vectors[:, 2:], axis=0), axis=1)]
    return _smooth(speed + _smooth(shape))


def active_part(vectors: np.ndarray, margin: int = 2) -> np.ndarray:
    """The part of a recording where the sign happens (cuts the still start and end)."""
    act = activity(vectors)
    if len(act) == 0 or act.max() <= 0:
        return vectors
    on = np.flatnonzero(act >= ACTIVE_RATIO * act.max())
    lo, hi = max(0, on[0] - margin), min(len(vectors), on[-1] + margin + 1)
    return vectors[lo:hi]


def subsequence_dtw(template: np.ndarray, window: np.ndarray, end_slack: int = 2) -> tuple[float, int]:
    """DTW cost of `template` against the best stretch of `window` that ends in its last
    `end_slack` frames. Returns (cost per template frame, start index in window)."""
    n, m = len(template), len(window)
    cost = np.linalg.norm(template[:, None, :] - window[None, :, :], axis=2)
    acc = np.full((n, m), np.inf)
    start = np.zeros((n, m), np.int32)
    acc[0] = cost[0]  # the sign may start anywhere in the window
    start[0] = np.arange(m)
    for i in range(1, n):
        row, prev = acc[i], acc[i - 1]
        srow, sprev = start[i], start[i - 1]
        row[0], srow[0] = prev[0] + cost[i, 0], sprev[0]
        for j in range(1, m):
            a, b, c = prev[j - 1], prev[j], row[j - 1]
            if a <= b and a <= c:
                best, s = a, sprev[j - 1]
            elif b <= c:
                best, s = b, sprev[j]
            else:
                best, s = c, srow[j - 1]
            row[j], srow[j] = cost[i, j] + best, s
    tail = acc[-1, max(0, m - end_slack):]
    j = int(np.argmin(tail)) + max(0, m - end_slack)
    return float(acc[-1, j] / (n + j - start[-1, j] + 1) * 2), int(start[-1, j])


def sample_vectors(data: dict) -> np.ndarray:
    """Frame vectors of a recorded sample (an .npz loaded by SignDictionary)."""
    fds = np.zeros((len(data["masks"]), FD_SIZE), np.float32)
    found = data["found"].astype(bool).copy()
    for i, m in enumerate(data["masks"]):
        f = shape_features(m) if found[i] else None
        if f is None:
            found[i] = False
        else:
            fds[i] = f.fd
    return frame_vectors(data["centroids"], fds, found, float(data["fps"]))


@dataclass
class MotionMatch:
    word: str
    cost: float
    confidence: float
    second: str | None = None


class MotionRecognizer:
    def __init__(self, dictionary: SignDictionary):
        self.dictionary = dictionary
        self._version = -1
        self.templates: list[tuple[str, np.ndarray]] = []
        self.refresh()

    @staticmethod
    def usable(sign: Sign) -> bool:
        return sign.moving and bool(sign.samples)

    @property
    def words(self) -> list[str]:
        return sorted({w for w, _ in self.templates})

    @property
    def max_len(self) -> int:
        """Longest template, in DTW steps."""
        return max((len(t) for _, t in self.templates), default=0)

    def refresh(self, exclude: tuple[str, str] | None = None) -> None:
        if self.dictionary.version == self._version and exclude is None:
            return
        self._version = self.dictionary.version
        templates = []
        for sign in self.dictionary.signs.values():
            if not self.usable(sign):
                continue
            for sample_id in sign.samples:
                if exclude == (sign.word, sample_id):
                    continue
                try:
                    vec = sample_vectors(self.dictionary.load_sample(sign, sample_id))
                except (OSError, KeyError, ValueError):
                    continue
                templates.append((sign.word, active_part(vec)[::DTW_STEP]))
        self.templates = templates

    def costs(self, window: np.ndarray) -> dict[str, tuple[float, int]]:
        """Best (DTW cost, start) for every moving sign against the end of `window`."""
        best: dict[str, tuple[float, int]] = {}
        for word, tpl in self.templates:
            c, s = subsequence_dtw(tpl, window)
            if c < best.get(word, (np.inf, 0))[0]:
                best[word] = (c, s)
        return best

    def classify(self, window: np.ndarray) -> MotionMatch | None:
        """The moving sign that just ended in `window`, or None."""
        if not self.templates or len(window) < 6:
            return None
        offset = (len(window) - 1) % DTW_STEP  # keep the newest frame
        best = self.costs(window[offset::DTW_STEP])
        ranked = sorted(best.items(), key=lambda kv: kv[1][0])
        word, (c1, start) = ranked[0]
        if c1 > MAX_COST:
            return None
        part = window[offset + start * DTW_STEP:]
        if activity(part).mean() < MIN_ACTIVITY:
            return None  # the matched stretch is almost still: not a moving sign
        second = None
        if len(ranked) > 1:
            second, c2 = ranked[1][0], ranked[1][1][0]
            if 1.0 - c1 / max(c2, 1e-9) < MIN_MARGIN:
                return None
        return MotionMatch(word, c1, max(0.0, 1.0 - c1 / MAX_COST), second)


class MotionTracker:
    """Keeps the last few seconds of the live hand and asks the recognizer every few
    frames whether a moving sign has just finished."""

    def __init__(self, recognizer: MotionRecognizer):
        self.recognizer = recognizer
        self.reset()

    def reset(self) -> None:
        self.centroids: deque = deque()
        self.fds: deque = deque()
        self.found: deque = deque()
        self.count = 0
        self.cooldown = 0

    def update(self, found: bool, centroid: tuple[float, float] | None, fd: np.ndarray | None,
               fps: float) -> MotionMatch | None:
        fps = fps if fps > 1 else 20.0
        limit = int(BUFFER_SECONDS * fps)
        self.centroids.append(centroid if (found and centroid) else (np.nan, np.nan))
        self.fds.append(fd if (found and fd is not None) else np.zeros(FD_SIZE, np.float32))
        self.found.append(bool(found and centroid and fd is not None))
        while len(self.found) > limit:
            self.centroids.popleft(), self.fds.popleft(), self.found.popleft()
        self.count += 1
        if self.cooldown > 0:
            self.cooldown -= 1
            return None
        if self.count % CHECK_EVERY or not self.recognizer.templates or sum(self.found) < 8:
            return None
        n = min(len(self.found), int(self.recognizer.max_len * DTW_STEP * 2.0) + 4)
        window = frame_vectors(np.array(list(self.centroids)[-n:], np.float32),
                               np.array(list(self.fds)[-n:], np.float32),
                               np.array(list(self.found)[-n:]), fps)
        match = self.recognizer.classify(window)
        if match:
            self.cooldown = int(COOLDOWN_SECONDS * fps)
            for q in (self.centroids, self.fds, self.found):
                q.clear()
        return match
