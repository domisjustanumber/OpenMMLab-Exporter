"""The counts of a known difference, and the NMS copy on boxes that are far from the threshold."""
import numpy as np
from float32_postprocess_effect import mmcv_rows, summary


def test_summary():
    host = np.array([[1.0, 2.0], [3.0, 4.0 + 1e-9]])
    found = summary([(host, np.array([[1.0, 2.5], [3.0, 4.0]], np.float32), np.array([1.0, 2.0])), (host[:1], host[:1].astype(np.float32), np.ones(2))])
    assert (found["values"], found["values_not_0"], found["inputs_not_0"], found["inputs_not_0_as_float32"]) == (6, 2, 1, 1)
    assert (found["max_source_px"], found["max_model_px"]) == (0.5, 1.0)


def test_mmcv_rows():
    boxes, kept = mmcv_rows(np.array([[0, 0, 10, 10], [0, 0, 10, 9], [20, 0, 30, 10]]), np.array([0.5, 0.9, 0.1]), (0.5, 1.0), 0.65)
    assert kept.tolist() == [1, 2] and boxes[0].tolist() == [0, 0, 20, 10]
