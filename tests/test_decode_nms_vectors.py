"""Hermetic vector tests for onnx_runtime.decode_nms (``post.object.selection.nms`` and ``post.object.decode``).

The cases below are literal copies of vectors/post.object.selection.nms.yaml and of the ``min_box_size``
cases of vectors/post.unprojection.yaml in skellytracker/specs/model-sidecar (skellytracker 139d965).
Each entry gives the case id. The tests do not read the skellytracker checkout.

vectors/post.object.decode.yaml has only data-only validator cases (``function: none``). They have no
numeric result, so this file does not copy them.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from onnx_runtime import NmsDecoder
from onnx_runtime import unprojection as up

# The `tolerance` of vectors/post.object.selection.nms.yaml and of vectors/post.unprojection.yaml.
NMS_TOLERANCE = 0.00001
UNPROJECTION_TOLERANCE = 0.0001

_NMS_KEYS = ("iou_threshold", "score_threshold", "class_agnostic", "post_nms_top_k")

# (case id, params, input, expect): the numeric cases of vectors/post.object.selection.nms.yaml, in file
# order. A data-only validator case (function: none) has no numeric result, so it is not copied.
NMS_CASES: list[tuple[str, dict[str, Any], dict[str, Any], dict[str, Any]]] = [
    ('suppress-overlap-and-threshold',
     {'classes': ['person'],
     'iou_threshold': 0.5,
     'score_threshold': 0.05,
     'class_agnostic': False,
     'min_score': 0},
     {'boxes': [[0, 0, 10, 10], [1, 1, 11, 11], [20, 20, 30, 30], [0, 0, 10, 10]], 'scores': [0.9, 0.8, 0.7, 0.04]},
     {'kept_rows': [0, 2],
     'scores': [0.9, 0.7],
     'class_indices': [0, 0],
     'boxes_xyxy': [[0, 0, 10, 10], [20, 20, 30, 30]],
     'boxes_space': 'model_input'}),
    ('iou-equal-to-threshold-is-kept',
     {'classes': ['person'], 'iou_threshold': 0.5, 'score_threshold': 0.05, 'min_score': 0},
     {'boxes': [[0, 0, 12, 10], [4, 0, 16, 10]], 'scores': [0.75, 0.5]},
     {'kept_rows': [0, 1],
     'scores': [0.75, 0.5],
     'class_indices': [0, 0],
     'boxes_xyxy': [[0, 0, 12, 10], [4, 0, 16, 10]],
     'boxes_space': 'model_input'}),
    ('iou-above-threshold-is-suppressed',
     {'classes': ['person'], 'iou_threshold': 0.25, 'score_threshold': 0.05, 'min_score': 0},
     {'boxes': [[0, 0, 12, 10], [4, 0, 16, 10]], 'scores': [0.75, 0.5]},
     {'kept_rows': [0],
     'scores': [0.75],
     'class_indices': [0],
     'boxes_xyxy': [[0, 0, 12, 10]],
     'boxes_space': 'model_input'}),
    ('box-area-adds-nothing',
     {'classes': ['person'], 'iou_threshold': 0.52, 'score_threshold': 0.05, 'min_score': 0},
     {'boxes': [[0, 0, 12, 10], [4, 0, 16, 10]], 'scores': [0.75, 0.5]},
     {'kept_rows': [0, 1],
     'scores': [0.75, 0.5],
     'class_indices': [0, 0],
     'boxes_xyxy': [[0, 0, 12, 10], [4, 0, 16, 10]],
     'boxes_space': 'model_input'}),
    ('score-equal-to-score-threshold-is-dropped',
     {'classes': ['person'], 'iou_threshold': 0.5, 'score_threshold': 0.5, 'min_score': 0},
     {'boxes': [[0, 0, 8, 8], [10, 0, 18, 8], [20, 0, 28, 8]], 'scores': [0.5, 0.75, 0.25]},
     {'kept_rows': [1],
     'scores': [0.75],
     'class_indices': [0],
     'boxes_xyxy': [[10, 0, 18, 8]],
     'boxes_space': 'model_input'}),
    ('confidence-threshold-is-strict',
     {'classes': ['person'], 'iou_threshold': 0.5, 'score_threshold': 0.05, 'min_score': 0.75},
     {'boxes': [[0, 0, 8, 8], [10, 0, 18, 8]], 'scores': [0.75, 0.875]},
     {'kept_rows': [1],
     'scores': [0.875],
     'class_indices': [0],
     'boxes_xyxy': [[10, 0, 18, 8]],
     'boxes_space': 'model_input'}),
    ('default-confidence-threshold',
     {'classes': ['person'], 'iou_threshold': 0.5, 'score_threshold': 0.05},
     {'boxes': [[0, 0, 8, 8], [10, 0, 18, 8], [20, 0, 28, 8]], 'scores': [0.9, 0.75, 0.65]},
     {'kept_rows': [0, 1],
     'scores': [0.9, 0.75],
     'class_indices': [0, 0],
     'boxes_xyxy': [[0, 0, 8, 8], [10, 0, 18, 8]],
     'boxes_space': 'model_input'}),
    ('equal-scores-lower-row-wins',
     {'classes': ['person'], 'iou_threshold': 0.5, 'score_threshold': 0.05, 'min_score': 0},
     {'boxes': [[0, 0, 10, 10], [1, 1, 11, 11], [20, 20, 30, 30]], 'scores': [0.75, 0.75, 0.75]},
     {'kept_rows': [0, 2],
     'scores': [0.75, 0.75],
     'class_indices': [0, 0],
     'boxes_xyxy': [[0, 0, 10, 10], [20, 20, 30, 30]],
     'boxes_space': 'model_input'}),
    ('output-is-sorted-by-score',
     {'classes': ['person'], 'iou_threshold': 0.5, 'score_threshold': 0.05, 'min_score': 0},
     {'boxes': [[0, 0, 8, 8], [10, 0, 18, 8], [20, 0, 28, 8]], 'scores': [0.5, 0.875, 0.75]},
     {'kept_rows': [1, 2, 0],
     'scores': [0.875, 0.75, 0.5],
     'class_indices': [0, 0, 0],
     'boxes_xyxy': [[10, 0, 18, 8], [20, 0, 28, 8], [0, 0, 8, 8]],
     'boxes_space': 'model_input'}),
    ('per-class-nms-keeps-both',
     {'classes': ['person', 'car'],
     'iou_threshold': 0.5,
     'score_threshold': 0.05,
     'score_field': 'score',
     'class_field': 'class_index',
     'class_agnostic': False,
     'min_score': 0},
     {'fields': ['x1', 'y1', 'x2', 'y2', 'score', 'class_index'],
     'rows': [[0, 0, 10, 10, 0.875, 0], [0, 0, 10, 10, 0.75, 1]]},
     {'kept_rows': [0, 1],
     'scores': [0.875, 0.75],
     'class_indices': [0, 1],
     'boxes_xyxy': [[0, 0, 10, 10], [0, 0, 10, 10]],
     'boxes_space': 'model_input'}),
    ('class-agnostic-suppresses-across-classes',
     {'classes': ['person', 'car'],
     'iou_threshold': 0.5,
     'score_threshold': 0.05,
     'score_field': 'score',
     'class_field': 'class_index',
     'class_agnostic': True,
     'min_score': 0},
     {'fields': ['x1', 'y1', 'x2', 'y2', 'score', 'class_index'],
     'rows': [[0, 0, 10, 10, 0.875, 0], [0, 0, 10, 10, 0.75, 1]]},
     {'kept_rows': [0],
     'scores': [0.875],
     'class_indices': [0],
     'boxes_xyxy': [[0, 0, 10, 10]],
     'boxes_space': 'model_input'}),
    ('post-nms-top-k-keeps-the-highest',
     {'classes': ['person'], 'iou_threshold': 0.5, 'score_threshold': 0.05, 'post_nms_top_k': 2, 'min_score': 0},
     {'boxes': [[0, 0, 8, 8], [10, 0, 18, 8], [20, 0, 28, 8], [30, 0, 38, 8]], 'scores': [0.5, 0.875, 0.875, 0.75]},
     {'kept_rows': [1, 2],
     'scores': [0.875, 0.875],
     'class_indices': [0, 0],
     'boxes_xyxy': [[10, 0, 18, 8], [20, 0, 28, 8]],
     'boxes_space': 'model_input'}),
    ('post-nms-top-k-counts-survivors',
     {'classes': ['person'], 'iou_threshold': 0.5, 'score_threshold': 0.05, 'post_nms_top_k': 2, 'min_score': 0},
     {'boxes': [[0, 0, 10, 10], [1, 1, 11, 11], [50, 0, 58, 8], [60, 0, 68, 8]], 'scores': [0.9, 0.85, 0.8, 0.7]},
     {'kept_rows': [0, 2],
     'scores': [0.9, 0.8],
     'class_indices': [0, 0],
     'boxes_xyxy': [[0, 0, 10, 10], [50, 0, 58, 8]],
     'boxes_space': 'model_input'}),
    ('post-nms-top-k-larger-than-the-survivors',
     {'classes': ['person'], 'iou_threshold': 0.5, 'score_threshold': 0.05, 'post_nms_top_k': 10, 'min_score': 0},
     {'boxes': [[0, 0, 8, 8], [10, 0, 18, 8]], 'scores': [0.75, 0.5]},
     {'kept_rows': [0, 1],
     'scores': [0.75, 0.5],
     'class_indices': [0, 0],
     'boxes_xyxy': [[0, 0, 8, 8], [10, 0, 18, 8]],
     'boxes_space': 'model_input'}),
    ('class-filter-comes-before-nms',
     {'classes': ['person', 'car'],
     'iou_threshold': 0.5,
     'score_threshold': 0.05,
     'score_field': 'score',
     'class_field': 'class_index',
     'class_agnostic': True,
     'min_score': 0,
     'keep_classes': ['person']},
     {'fields': ['x1', 'y1', 'x2', 'y2', 'score', 'class_index'],
     'rows': [[0, 0, 10, 10, 0.9, 1], [0, 0, 10, 10, 0.8, 0]]},
     {'kept_rows': [1],
     'scores': [0.8],
     'class_indices': [0],
     'boxes_xyxy': [[0, 0, 10, 10]],
     'boxes_space': 'model_input'}),
    ('no-class-source-gives-class-zero',
     {'classes': ['person'], 'iou_threshold': 0.5, 'score_threshold': 0.05, 'min_score': 0},
     {'boxes': [[0, 0, 8, 8], [10, 0, 18, 8]], 'scores': [0.75, 0.5]},
     {'kept_rows': [0, 1],
     'scores': [0.75, 0.5],
     'class_indices': [0, 0],
     'boxes_xyxy': [[0, 0, 8, 8], [10, 0, 18, 8]],
     'boxes_space': 'model_input'}),
    ('class-is-the-model-class-index',
     {'classes': ['person', 'car', 'bicycle'],
     'iou_threshold': 0.5,
     'score_threshold': 0.05,
     'score_field': 'score',
     'class_field': 'class_index',
     'min_score': 0},
     {'fields': ['x1', 'y1', 'x2', 'y2', 'score', 'class_index'],
     'rows': [[0, 0, 8, 8, 0.75, 0], [10, 0, 18, 8, 0.5, 2]]},
     {'kept_rows': [0, 1],
     'scores': [0.75, 0.5],
     'class_indices': [0, 2],
     'boxes_xyxy': [[0, 0, 8, 8], [10, 0, 18, 8]],
     'boxes_space': 'model_input'}),
    ('box-format-cxcywh',
     {'classes': ['person'], 'iou_threshold': 0.5, 'score_threshold': 0.05, 'box_format': 'cxcywh', 'min_score': 0},
     {'boxes': [[6, 5, 12, 10], [10, 5, 12, 10]], 'scores': [0.75, 0.5]},
     {'kept_rows': [0, 1],
     'scores': [0.75, 0.5],
     'class_indices': [0, 0],
     'boxes_xyxy': [[0, 0, 12, 10], [4, 0, 16, 10]],
     'boxes_space': 'model_input'}),
    ('no-candidate-passes',
     {'classes': ['person'], 'iou_threshold': 0.5, 'score_threshold': 0.9, 'min_score': 0},
     {'boxes': [[0, 0, 8, 8], [10, 0, 18, 8]], 'scores': [0.75, 0.5]},
     {'kept_rows': [], 'scores': [], 'class_indices': [], 'boxes_xyxy': [], 'boxes_space': 'model_input'}),
    ('size-filter-comes-after-nms',
     {'classes': ['person'],
     'iou_threshold': 0.5,
     'score_threshold': 0.05,
     'min_box_size': 10,
     'input_size': [100, 100],
     'resize': {'method': 'none'},
     'min_score': 0},
     {'src_w': 100,
     'src_h': 100,
     'boxes': [[0, 0, 10, 10], [0, 0, 11, 11], [50, 50, 70, 70]],
     'scores': [0.9, 0.8, 0.7]},
     {'kept_rows': [2],
     'scores': [0.7],
     'class_indices': [0],
     'boxes_xyxy': [[50, 50, 70, 70]],
     'boxes_space': 'source'}),
    ('size-filter-comes-after-post-nms-top-k',
     {'classes': ['person'],
     'iou_threshold': 0.5,
     'score_threshold': 0.05,
     'post_nms_top_k': 2,
     'min_box_size': 10,
     'input_size': [100, 100],
     'resize': {'method': 'none'},
     'min_score': 0},
     {'src_w': 100,
     'src_h': 100,
     'boxes': [[0, 0, 10, 10], [50, 50, 70, 70], [20, 0, 40, 20]],
     'scores': [0.9, 0.8, 0.7]},
     {'kept_rows': [1],
     'scores': [0.8],
     'class_indices': [0],
     'boxes_xyxy': [[50, 50, 70, 70]],
     'boxes_space': 'source'}),
    ('nms-comes-before-the-clamp',
     {'classes': ['person'],
     'iou_threshold': 0.5,
     'score_threshold': 0.05,
     'input_size': [100, 100],
     'resize': {'method': 'none'},
     'min_score': 0},
     {'src_w': 100, 'src_h': 100, 'boxes': [[-20, 0, 10, 10], [0, 0, 10, 10]], 'scores': [0.9, 0.8]},
     {'kept_rows': [0, 1],
     'scores': [0.9, 0.8],
     'class_indices': [0, 0],
     'boxes_xyxy': [[0, 0, 10, 10], [0, 0, 10, 10]],
     'boxes_space': 'source'}),
    ('size-filter-uses-source-pixels',
     {'classes': ['person'],
     'iou_threshold': 0.5,
     'score_threshold': 0.05,
     'min_box_size': 100,
     'input_size': [512, 512],
     'resize': {'method': 'letterbox',
                'target_size': [512, 512],
                'pad_position': 'center',
                'rounding': 'half_even'},
     'min_score': 0},
     {'src_w': 1920, 'src_h': 1080, 'boxes': [[100, 150, 200, 250], [300, 150, 330, 200]], 'scores': [0.9, 0.8]},
     {'kept_rows': [0, 1],
     'scores': [0.9, 0.8],
     'class_indices': [0, 0],
     'boxes_xyxy': [[375, 142.5, 750, 517.5], [1125, 142.5, 1237.5, 330]],
     'boxes_space': 'source'}),
]


def run_nms_case(params: dict[str, Any], given: dict[str, Any], dtype: type = np.float32) -> dict[str, Any]:
    """Run one ``post.object.selection.nms`` case with ``NmsDecoder`` (CPU) and return its result.

    ``classes`` is ``object.classes``. The other non-``nms`` keys are ``object.decode`` fields.
    """
    decode: dict[str, Any] = {"selection": "nms", "boxes_output": "out"}
    decode.update({k: v for k, v in params.items() if k not in (*_NMS_KEYS, "classes", "input_size", "resize")})
    classes = params.get("classes")
    decode["nms"] = {k: params[k] for k in _NMS_KEYS if k in params}
    input_hw = params.get("input_size")
    if "fields" in given:
        decoder = NmsDecoder(decode, fields=given["fields"], classes=classes, input_hw=input_hw)
        rows = np.asarray(given["rows"], dtype).reshape(1, -1, len(given["fields"]))
        boxes, scores = rows, None
    else:
        decode["scores_output"] = "scores"
        decoder = NmsDecoder(decode, score_rank=2, classes=classes, input_hw=input_hw)
        boxes = np.asarray(given["boxes"], dtype).reshape(1, -1, 4)
        scores = np.asarray(given["scores"], dtype).reshape(1, -1)
    if "resize" in params:
        geometry = up.resize_geometry(params["resize"], src_wh=(given["src_w"], given["src_h"]), target_hw=input_hw)
        space = "source"
    else:
        geometry, space = None, "model_input"
    (found,) = decoder.decode(boxes, scores, [geometry])
    return {"kept_rows": found.rows.tolist(), "scores": found.scores.tolist(),
            "class_indices": found.class_indices.tolist(),
            "boxes_xyxy": found.boxes.tolist(), "boxes_space": space}


def _assert_agrees(result: dict[str, Any], expect: dict[str, Any], tolerance: float) -> None:
    assert result["boxes_space"] == expect["boxes_space"]
    assert result["kept_rows"] == expect["kept_rows"]
    assert result["class_indices"] == expect["class_indices"]
    np.testing.assert_allclose(result["scores"], expect["scores"], rtol=0, atol=tolerance)
    np.testing.assert_allclose(np.reshape(result["boxes_xyxy"], (-1, 4)), np.reshape(expect["boxes_xyxy"], (-1, 4)),
                               rtol=0, atol=tolerance)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(("case_id", "params", "given", "expect"), NMS_CASES, ids=[case[0] for case in NMS_CASES])
def test_selection_nms_vector_case(case_id, params, given, expect, dtype) -> None:
    # The file notes: every score and threshold gives the same result in float32 and in float64.
    _assert_agrees(run_nms_case(params, given, dtype), expect, NMS_TOLERANCE)


def test_every_selection_nms_case_is_copied() -> None:
    assert len(NMS_CASES) == 23
    assert len({case[0] for case in NMS_CASES}) == 23


_LB_640 = {"method": "letterbox", "target_size": [640, 640], "pad_position": "center", "rounding": "half_even"}

# (case id, params, input, expect): the min_box_size cases of vectors/post.unprojection.yaml, and the
# case before them that pins the zero-area box without min_box_size. output_xyxy None is null.
UNPROJECTION_FILTER_CASES: list[tuple[str, dict[str, Any], dict[str, Any], dict[str, Any]]] = [
    ("box-zero-area-is-kept-without-min-box-size",
     {"scale": "pixel", "input_size": [640, 640], "resize": _LB_640},
     {"src_w": 1920, "src_h": 1080, "decoded_xyxy": [100, 510, 200, 540]},
     {"model_xyxy": [100, 510, 200, 540], "source_xyxy": [300, 1110, 600, 1200], "output_xyxy": [300, 1080, 600, 1080]}),
    ("box-zero-area-is-dropped-at-min-box-size-0",
     {"scale": "pixel", "input_size": [640, 640], "resize": _LB_640, "min_box_size": 0},
     {"src_w": 1920, "src_h": 1080, "decoded_xyxy": [100, 510, 200, 540]},
     {"model_xyxy": [100, 510, 200, 540], "source_xyxy": [300, 1110, 600, 1200], "output_xyxy": None}),
    ("box-width-equal-to-min-box-size-is-dropped",
     {"scale": "pixel", "input_size": [640, 640], "resize": _LB_640, "min_box_size": 30},
     {"src_w": 1920, "src_h": 1080, "decoded_xyxy": [100, 200, 110, 300]},
     {"model_xyxy": [100, 200, 110, 300], "source_xyxy": [300, 180, 330, 480], "output_xyxy": None}),
    ("box-width-above-min-box-size-is-kept",
     {"scale": "pixel", "input_size": [640, 640], "resize": _LB_640, "min_box_size": 29.5},
     {"src_w": 1920, "src_h": 1080, "decoded_xyxy": [100, 200, 110, 300]},
     {"model_xyxy": [100, 200, 110, 300], "source_xyxy": [300, 180, 330, 480], "output_xyxy": [300, 180, 330, 480]}),
    ("box-min-box-size-after-the-clamp",
     {"scale": "pixel", "input_size": [640, 640], "resize": _LB_640, "min_box_size": 20},
     {"src_w": 1920, "src_h": 1080, "decoded_xyxy": [-20, 100, 5, 400]},
     {"model_xyxy": [-20, 100, 5, 400], "source_xyxy": [-60, -120, 15, 780], "output_xyxy": None}),
    ("box-min-box-size-with-clamp-boxes-false",
     {"scale": "pixel", "input_size": [640, 640], "resize": _LB_640, "clamp_boxes": False, "min_box_size": 20},
     {"src_w": 1920, "src_h": 1080, "decoded_xyxy": [-20, 100, 5, 400]},
     {"model_xyxy": [-20, 100, 5, 400], "source_xyxy": [-60, -120, 15, 780], "output_xyxy": [-60, -120, 15, 780]}),
]


def run_unprojection_filter_case(params: dict[str, Any], given: dict[str, Any]) -> list[float] | None:
    """Return ``output_xyxy`` of one box through ``NmsDecoder``: the box is the only candidate (score 1)."""
    decode: dict[str, Any] = {"selection": "nms", "boxes_output": "b", "scores_output": "s",
                              "box_space": params["scale"], "min_score": 0.0,
                              "nms": {"iou_threshold": 0.5, "score_threshold": 0.0}}
    decode.update({key: params[key] for key in ("clamp_boxes", "min_box_size") if key in params})
    decoder = NmsDecoder(decode, input_hw=params["input_size"])
    geometry = up.resize_geometry(params["resize"], src_wh=(given["src_w"], given["src_h"]),
                                  target_hw=params["input_size"])
    boxes = np.asarray(given["decoded_xyxy"], np.float32).reshape(1, 1, 4)
    ((out, _scores, _classes),) = decoder(boxes, np.ones((1, 1), np.float32), [geometry])
    return None if len(out) == 0 else [float(value) for value in out[0]]


@pytest.mark.parametrize(("case_id", "params", "given", "expect"), UNPROJECTION_FILTER_CASES,
                         ids=[case[0] for case in UNPROJECTION_FILTER_CASES])
def test_unprojection_min_box_size_vector_case(case_id, params, given, expect) -> None:
    output = run_unprojection_filter_case(params, given)
    if expect["output_xyxy"] is None:
        assert output is None
    else:
        assert output is not None
        np.testing.assert_allclose(output, expect["output_xyxy"], rtol=0, atol=UNPROJECTION_TOLERANCE)
