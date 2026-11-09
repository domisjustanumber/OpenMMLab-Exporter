"""Tests of the host SimCC decode (``onnx_runtime/simcc.py``, ``post.pose.decode.simcc``)."""

from __future__ import annotations

import numpy as np
import pytest

from onnx_runtime.simcc import decode_simcc, simcc_peaks, simcc_scores

NAN = float("nan")
VECTOR_TOLERANCE = 0.000001
TARGET = [4, 3]

# Copies of the numeric cases of vectors/post.pose.decode.simcc.yaml (skellytracker 0631470), with
# their ids: (id, target_size, simcc_x, simcc_y, bins, keypoints, scores).
SIMCC_CASES = [
    ("score-is-the-y-peak", TARGET, [[[0.1, 0.9, 0.2, 0, 0, 0]]], [[[0, 0, 0.6, 0.1, 0, 0, 0, 0]]],
     [[[1, 2]]], [[[0.5, 1]]], [[0.6]]),
    ("score-is-the-x-peak", TARGET, [[[0, 0, 0, 0, 0.3, 0.1]]], [[[0.8, 0, 0, 0, 0, 0, 0, 0.2]]],
     [[[4, 0]]], [[[2, 0]]], [[0.3]]),
    ("equal-peaks", TARGET, [[[0, 0.5, 0, 0, 0, 0]]], [[[0, 0, 0, 0, 0, 0.5, 0, 0]]],
     [[[1, 5]]], [[[0.5, 2.5]]], [[0.5]]),
    ("raw-values-above-one", TARGET, [[[0, 0, 1.7, 0.4, 0, 0]]], [[[0, 1.9, 0, 0, 0, 0, 0, 0]]],
     [[[2, 1]]], [[[1, 0.5]]], [[1.7]]),
    ("tie-takes-the-lowest-bin", TARGET, [[[0.2, 0.7, 0.7, 0.1, 0, 0]]], [[[0, 0, 0, 0.4, 0, 0, 0.4, 0]]],
     [[[1, 3]]], [[[0.5, 1.5]]], [[0.4]]),
    ("score-zero-gives-bin-minus-one", TARGET, [[[0, 0, 0, 0, 0, 0]]], [[[0, 0, 0.4, 0, 0, 0, 0, 0]]],
     [[[-1, -1]]], [[[-0.5, -0.5]]], [[0]]),
    ("one-negative-peak-marks-both-axes", TARGET, [[[0, 0, 0, 0.5, 0, 0]]],
     [[[-0.3, -0.2, -0.1, -0.4, -0.5, -0.6, -0.7, -0.8]]], [[[-1, -1]]], [[[-0.5, -0.5]]], [[-0.1]]),
    ("small-positive-score-keeps-the-bins", TARGET, [[[0, 0, 0.000002, 0, 0, 0]]],
     [[[0, 0, 0, 0, 0, 0, 0.5, 0]]], [[[2, 6]]], [[[1, 3]]], [[0.000002]]),
    ("bin-scale-of-each-axis", TARGET, [[[0, 0, 0, 0, 0, 0.6], [0.6, 0, 0, 0, 0, 0]]],
     [[[0, 0, 0, 0, 0, 0, 0, 0.6], [0.6, 0, 0, 0, 0, 0, 0, 0]]],
     [[[5, 7], [0, 0]]], [[[2.5, 3.5], [0, 0]]], [[0.6, 0.6]]),
    ("bin-counts-come-from-the-tensors", [2, 3], [[[0, 0, 0.6]]], [[[0, 0.6]]],
     [[[2, 1]]], [[[2, 1]]], [[0.6]]),
    ("two-crops-two-keypoints", TARGET,
     [[[0, 0.8, 0, 0, 0, 0], [0, 0, 0, 0.4, 0, 0]], [[-0.1, -0.2, -0.3, -0.4, -0.5, -0.6], [0, 0, 0, 0, 0, 0.9]]],
     [[[0, 0, 0, 0.7, 0, 0, 0, 0], [0, 0.6, 0, 0, 0, 0, 0, 0]],
      [[0, 0, 0.2, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0.3, 0]]],
     [[[1, 3], [3, 1]], [[-1, -1], [5, 6]]], [[[0.5, 1.5], [1.5, 0.5]], [[-0.5, -0.5], [2.5, 3]]],
     [[0.7, 0.4], [-0.1, 0.3]]),
    ("nan-in-x-gives-a-nan-score", TARGET, [[[-0.1, -0.2, -0.3, NAN, -0.5, -0.6]]],
     [[[0, 0, 0.6, 0.1, 0, 0, 0, 0]]], [[[3, 2]]], [[[1.5, 1]]], [[NAN]]),
    ("nan-in-y-gives-the-x-score", TARGET, [[[0.1, 0.9, 0.2, 0, 0, 0]]], [[[0, 0, 0.6, 0.1, NAN, 0, 0, 0]]],
     [[[1, 4]]], [[[0.5, 2]]], [[0.9]]),
    ("nan-in-y-with-a-negative-x-peak", TARGET, [[[-0.5, -0.2, -0.3, -0.4, -0.6, -0.7]]],
     [[[0, 0, 0.6, NAN, 0, 0, 0, 0]]], [[[-1, -1]]], [[[-0.5, -0.5]]], [[-0.2]]),
    ("nan-in-both-rows-takes-the-first-nan", TARGET,
     [[[0.1, 0.9, NAN, 0, NAN, 0], [NAN] * 6]], [[[NAN, 0, 0.6, 0.1, 0, 0, 0, NAN], [NAN] * 8]],
     [[[2, 0], [0, 0]]], [[[1, 0], [0, 0]]], [[NAN, NAN]]),
]


@pytest.mark.parametrize(("case_id", "target", "simcc_x", "simcc_y", "bins", "keypoints", "scores"), SIMCC_CASES)
def test_decode_simcc_agrees_with_the_spec_vectors(
    case_id: str, target: list, simcc_x: list, simcc_y: list, bins: list, keypoints: list, scores: list
) -> None:
    decoded = decode_simcc(np.asarray(simcc_x, np.float32), np.asarray(simcc_y, np.float32), target)
    np.testing.assert_array_equal(decoded.bins, bins)
    np.testing.assert_allclose(decoded.keypoints, keypoints, rtol=0, atol=VECTOR_TOLERANCE)
    np.testing.assert_allclose(decoded.scores, scores, rtol=0, atol=VECTOR_TOLERANCE, equal_nan=True)
    assert (decoded.bins.dtype, decoded.keypoints.dtype, decoded.scores.dtype) == (np.int64, np.float64, np.float32)


def test_decode_simcc_refuses_shapes_of_x_and_y_that_differ() -> None:
    # shapes-of-x-and-y-differ of the vector file: N = 1 for simcc_x and N = 2 for simcc_y (error: no-rule).
    simcc_x = [[[0, 0.5, 0, 0, 0, 0]]]
    simcc_y = [[[0, 0.5, 0, 0, 0, 0, 0, 0]], [[0, 0.5, 0, 0, 0, 0, 0, 0]]]
    with pytest.raises(ValueError, match="same N and K"):
        decode_simcc(simcc_x, simcc_y, TARGET)


@pytest.mark.parametrize(
    ("simcc_x", "simcc_y", "target", "message"),
    [
        ([[0, 1]], [[0, 1]], TARGET, "simcc_x must have the shape"),
        ([[[0, 1]]], np.zeros((1, 1, 0)), TARGET, "simcc_y must have the shape"),
        ([[[0, 1]]], [[[0, 1]]], [0, 3], "two positive sizes"),
    ],
)
def test_decode_simcc_refuses_bad_inputs(simcc_x: list, simcc_y: list, target: list, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        decode_simcc(simcc_x, simcc_y, target)


def test_simcc_scores_keep_the_strict_comparison_for_a_nan() -> None:
    # A NaN peak_y gives peak_x. np.minimum would give NaN.
    peak_x = np.array([0.9, NAN, 0.3], np.float32)
    peak_y = np.array([NAN, 0.5, 0.8], np.float32)
    np.testing.assert_array_equal(simcc_scores(peak_x, peak_y), np.array([0.9, NAN, 0.3], np.float32))


def test_simcc_peaks_take_the_lowest_bin_and_read_the_raw_values() -> None:
    bins, peaks = simcc_peaks(np.array([[[0.2, 3.5, 3.5, -1.0]]], np.float32))
    assert bins.tolist() == [[1]] and bins.dtype == np.int64
    assert peaks.tolist() == [[3.5]]


def test_decode_simcc_reads_float16_values_without_change() -> None:
    simcc_x = np.array([[[0.1, 0.9, 0.2, 0, 0, 0]]], np.float16)
    simcc_y = np.array([[[0, 0, 0.6, 0.1, 0, 0, 0, 0]]], np.float16)
    decoded = decode_simcc(simcc_x, simcc_y, TARGET)
    assert decoded.bins.tolist() == [[[1, 2]]]
    assert decoded.scores.tolist() == [[float(np.float16(0.6))]]
