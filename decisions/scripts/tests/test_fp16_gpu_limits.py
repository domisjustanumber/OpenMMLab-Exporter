"""The rules of ``fp16_gpu_limits.py`` at their limits (skellyspecs ADR-V59Y)."""
import numpy as np
from fp16_gpu_limits import keypoint_failures, match, verdict

NAN = [np.nan, np.nan]


def boxes(*rows):
    return np.array(rows, float).reshape(-1, 4), np.full(len(rows), 0.8)


def test_keypoints():
    full = np.array([[[0, 0], [0, 0], NAN, NAN, [5, 5]]], float)
    half = np.array([[[3, 4], [3, 4.1], NAN, [1, 1], NAN]], float)
    assert keypoint_failures(full, half, 5.0) == (3, 4)  # 5 px passes; one side only fails; two missing points are no position


def test_rows():
    one = boxes([0, 0, 100, 100], [200, 0, 300, 100])
    assert match(one, boxes([200, 0, 300, 100], [0, 0, 100, 100]))[1:] == (0, 0)  # the largest IoU first, not the row order
    assert match(one, boxes([0, 0, 100, 100]))[1:] == (0, 1)
    assert match(one, boxes([0, 0, 100, 85], [200, 0, 300, 100]))[1:] == (1, 0)
    assert match(boxes([0, 0, 5, 5]), boxes([0, 0, 5, 4]))[1:] == (0, 0)  # IoU 0.8, and no coordinate moves more than 1 px
    assert match(boxes([0, 0, 5, 5]), boxes([5, 5, 9, 9]))[1:] == (0, 2)


def test_verdict():
    ok = {"detections": (1, 10), "keypoints": (0, 0)}
    assert verdict(9, {"row": 0.05}, ok)
    assert not verdict(9, {"row": 0.0501}, ok)
    assert not verdict(9, {"row": 0.0}, {"detections": (2, 19)})
    assert not verdict(9, {"row": float("nan")}, ok)
    assert not verdict(0, {}, {"detections": (0, 0)})
