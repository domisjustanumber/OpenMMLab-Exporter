"""Tests of the host score map (``onnx_runtime/score_map.py``) and its sidecar check (proposed ``post.keypoint.score_map``)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from onnx_runtime.score_map import map_scores
from pipeline.sidecar import SidecarError, check_sidecar_score_map

NAN = float("nan")
INF = float("inf")


def _logistic(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z))


# The numeric cases of vectors/post.keypoint.score_map.yaml of the proposal bundle
# proposal-simcc-score-map@openmmlab-exporter v1: (id, score_map, point_groups, raw, scores).
SCORE_MAP_CASES = [
    ("size-pair", {"method": "logistic", "a": 8, "b": -4}, None, [[0.5, 1, 0.25]],
     [[0.5, _logistic(4), _logistic(-2)]]),
    ("group-pair", {"method": "logistic", "a": 8, "b": -4, "groups": {"face": {"a": 2, "b": -1}}},
     ["body", "face", "face"], [[0.5, 0.5, 1.5]], [[0.5, 0.5, _logistic(2)]]),
    ("two-groups", {"method": "logistic", "a": 8, "b": -4,
                    "groups": {"feet": {"a": 4, "b": -2}, "face": {"a": 1, "b": 0.5}}},
     ["body", "feet", "face", "left_hand"], [[0.75, 0.75, 0.75, 0.75]],
     [[_logistic(2), _logistic(1), _logistic(1.25), _logistic(2)]]),
    ("raw-zero-is-missing", {"method": "logistic", "a": 8, "b": -4}, None, [[0, 0.000001]],
     [[0, _logistic(8 * float(np.float32(0.000001)) - 4)]]),
    ("negative-raw-is-missing", {"method": "logistic", "a": 1, "b": 3}, None, [[-0.2, -5]], [[0, 0]]),
    ("nan-raw-is-missing", {"method": "logistic", "a": 8, "b": -4}, None, [[NAN, 0.5]], [[0, 0.5]]),
    ("infinite-raw", {"method": "logistic", "a": 8, "b": -4}, None, [[INF, -INF]], [[1, 0]]),
    ("large-z-saturates", {"method": "logistic", "a": 1000, "b": -1000}, None, [[6, 0.001]], [[1, 0]]),
    ("raw-is-float32", {"method": "logistic", "a": 1000000, "b": -100000}, None, [[0.1]],
     [[_logistic(1000000 * float(np.float32(0.1)) - 100000)]]),
    ("two-crops", {"method": "logistic", "a": 1.1, "b": -3.2, "groups": {"face": {"a": 0.9, "b": -4.6}}},
     ["body", "face"], [[2.84, 5.2], [0, 7]],
     [[_logistic(1.1 * float(np.float32(2.84)) - 3.2), _logistic(0.9 * float(np.float32(5.2)) - 4.6)],
      [0, _logistic(0.9 * 7 - 4.6)]]),
]


@pytest.mark.parametrize(("case_id", "score_map", "groups", "raw", "expected"), SCORE_MAP_CASES,
                         ids=[case[0] for case in SCORE_MAP_CASES])
def test_map_scores_vectors(case_id, score_map, groups, raw, expected) -> None:
    scores = map_scores(raw, score_map, groups)
    assert scores.dtype == np.float32
    np.testing.assert_allclose(scores, np.asarray(expected, np.float32), atol=0.000001, rtol=0)


@pytest.mark.parametrize("score_map", [
    {"method": "logistic", "a": 0, "b": 1},
    {"method": "logistic", "a": -2, "b": 1},
    {"method": "logistic", "a": 2, "b": NAN},
    {"method": "linear", "a": 2, "b": 1},
])
def test_map_scores_refuses_a_bad_map(score_map) -> None:
    with pytest.raises(ValueError):
        map_scores([[0.5]], score_map)


def test_map_scores_refuses_a_group_that_is_not_in_the_schema_and_missing_point_groups() -> None:
    score_map = {"method": "logistic", "a": 2, "b": 1, "groups": {"tail": {"a": 1, "b": 0}}}
    with pytest.raises(ValueError, match="not a group"):
        map_scores([[0.5, 0.5]], score_map, ["body", "face"])
    with pytest.raises(ValueError, match="point_groups"):
        map_scores([[0.5, 0.5]], {**score_map, "groups": {"face": {"a": 1, "b": 0}}})


def _document(score_map=None, *, decode="simcc", sizes=("m",)):
    keypoint = {"decode": {"method": decode}} if decode else None
    document = {"sizes": {size: ({} if score_map is None else {"score_map": score_map}) for size in sizes}}
    if keypoint:
        document["keypoint"] = keypoint
    return document


GOOD = {"method": "logistic", "a": 8.12, "b": -4.12, "groups": {"face": {"a": 11.7, "b": -7.6}},
        "fit": {"dataset": "COCO-WholeBody v1.0", "split": "val", "recipe": "score-map-fit-v1"}}


def test_check_sidecar_score_map_accepts_a_valid_map_and_a_detector_without_one() -> None:
    check_sidecar_score_map(_document(GOOD))
    check_sidecar_score_map(_document(None, decode=None))


@pytest.mark.parametrize(("document", "rule"), [
    (_document(None), "-1"),
    (_document({"method": "linear", "a": 2, "b": 1}), "-2"),
    (_document({"method": "logistic", "a": 2, "b": 1, "c": 0}), "-2"),
    (_document({"method": "logistic", "a": 2}), "-2"),
    (_document({"method": "logistic", "a": 0, "b": 1}), "-3"),
    (_document({"method": "logistic", "a": True, "b": 1}), "-3"),
    (_document({"method": "logistic", "a": 2, "b": NAN}), "-3"),
    (_document({"method": "logistic", "a": 2, "b": 1, "groups": {"face": {"a": -1, "b": 0}}}), "-3"),
    (_document({"method": "logistic", "a": 2, "b": 1, "groups": {"face": {"a": 1}}}), "-4"),
    (_document({"method": "logistic", "a": 2, "b": 1, "groups": {}}), "-4"),
    (_document({"method": "logistic", "a": 2, "b": 1, "fit": {"dataset": "x", "split": "val"}}), "-5"),
    (_document({"method": "logistic", "a": 2, "b": 1}, decode=None), "-6"),
])
def test_check_sidecar_score_map_refuses(document, rule) -> None:
    with pytest.raises(SidecarError, match=f"V-post.keypoint.score_map{rule}"):
        check_sidecar_score_map(document)
