"""One value that is not finite in one output marks its crop, and no other crop."""
import numpy as np
from fp16_missing_crops import not_finite


def test_not_finite():
    x, y = np.zeros((4, 2, 3)), np.zeros((4, 2, 5))
    x[1, 0, 2], y[3, 1, 4] = np.nan, np.inf
    assert not_finite({"simcc_x": x, "simcc_y": y}).tolist() == [False, True, False, True]
