"""The evaluation tool on synthetic recordings."""

from tools.evaluate import evaluate, evaluate_moving

from . import test_motion, test_recognizer


def test_still_signs(tmp_path):
    results, right, total = evaluate(test_recognizer.trained(tmp_path))
    assert total > 0 and right == total


def test_moving_signs(tmp_path):
    results, right, total, false_alarms = evaluate_moving(test_motion.trained(tmp_path))
    assert total == 6 and right == 6 and false_alarms == 0
