"""How well does Dino recognize your recorded signs?

Leave-one-sample-out: every recorded sample is hidden in turn and Dino learns from all
the others.
- Still signs: Dino guesses every frame of the hidden sample (counted per frame).
- Moving signs: the hidden take is played as if live; Dino's first answer counts
  (counted per take). Still takes are played too: they must not be called a moving sign.
Prints the accuracy per sign and a confusion table (rows = what you signed, columns =
what Dino said, ? = nothing / unknown).

    python tools/evaluate.py            # uses ./data
    python tools/evaluate.py path/to/data
"""

from __future__ import annotations

import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dino.dictionary import SignDictionary  # noqa: E402
from dino.motion import DTW_STEP, MotionRecognizer, sample_vectors  # noqa: E402
from dino.recognizer import StaticRecognizer, pick_frames  # noqa: E402

UNKNOWN = "?"


def first_moving_answer(rec: MotionRecognizer, vec) -> str:
    """Play a take frame by frame like the live tracker; return Dino's first answer."""
    n = int(rec.max_len * DTW_STEP * 2) + 4
    for end in range(10, len(vec) + 1, 3):
        m = rec.classify(vec[max(0, end - n):end])
        if m:
            return m.word
    return UNKNOWN


def evaluate(dictionary: SignDictionary) -> tuple[dict[str, Counter], int, int]:
    """Still signs, counted per frame."""
    rec = StaticRecognizer(dictionary)
    signs = [s for s in dictionary.signs.values() if rec.usable(s)]
    results: dict[str, Counter] = defaultdict(Counter)
    for sign in signs:
        for sample_id in sign.samples:
            rec.refresh(exclude=(sign.word, sample_id))
            if sign.word not in rec.words:
                continue  # only one sample of this sign: nothing left to learn from
            data = dictionary.load_sample(sign, sample_id)
            for i in pick_frames(data["found"], count=10):
                m = rec.classify(data["masks"][i])
                results[sign.word][m.word if m else UNKNOWN] += 1
    right = sum(c[w] for w, c in results.items())
    total = sum(sum(c.values()) for c in results.values())
    return results, right, total


def evaluate_moving(dictionary: SignDictionary) -> tuple[dict[str, Counter], int, int, int]:
    """Moving signs, counted per take. Also returns how many still takes were wrongly
    called a moving sign."""
    rec = MotionRecognizer(dictionary)
    results: dict[str, Counter] = defaultdict(Counter)
    for sign in dictionary.signs.values():
        if not rec.usable(sign):
            continue
        for sample_id in sign.samples:
            rec.refresh(exclude=(sign.word, sample_id))
            if sign.word not in rec.words:
                continue
            vec = sample_vectors(dictionary.load_sample(sign, sample_id))
            results[sign.word][first_moving_answer(rec, vec)] += 1
    rec.refresh(exclude=("", ""))
    false_alarms = 0
    if rec.templates:
        for sign in dictionary.signs.values():
            if sign.moving:
                continue
            for sample_id in sign.samples:
                vec = sample_vectors(dictionary.load_sample(sign, sample_id))
                false_alarms += first_moving_answer(rec, vec) != UNKNOWN
    right = sum(c[w] for w, c in results.items())
    total = sum(sum(c.values()) for c in results.values())
    return results, right, total, false_alarms


def print_table(title: str, unit: str, results: dict[str, Counter], right: int, total: int) -> None:
    words = sorted(results)
    cols = words + [UNKNOWN]
    width = max(5, *(len(w) for w in cols)) + 1
    print(f"\n{title}")
    print("signed".ljust(width) + "".join(c.rjust(width) for c in cols) + "   correct")
    for w in words:
        row = results[w]
        n = sum(row.values())
        print(w.ljust(width) + "".join(str(row[c] or ".").rjust(width) for c in cols)
              + f"   {100 * row[w] / n:5.1f}%")
    print(f"Overall: {right}/{total} {unit} = {100 * right / total:.1f}%")


def main() -> None:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data")
    dictionary = SignDictionary(root)
    results, right, total = evaluate(dictionary)
    if total:
        print_table("STILL SIGNS (per frame)", "frames", results, right, total)
    moving, m_right, m_total, false_alarms = evaluate_moving(dictionary)
    if m_total:
        print_table("MOVING SIGNS (per take)", "takes", moving, m_right, m_total)
        print(f"Still takes wrongly called a moving sign: {false_alarms}")
    if not total and not m_total:
        print("Record at least 2 samples of 2 or more signs first.")


if __name__ == "__main__":
    main()
