"""Hermetic tests for onnx_runtime.unprojection (``post.unprojection`` of the sidecar 2.0.0 spec).

The cases below are literal copies of vectors/post.unprojection.yaml in
skellytracker/specs/model-sidecar (skellytracker 8351b7f). Each entry gives the case id. The tests do
not read the skellytracker checkout.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from onnx_runtime import NmsDecoder, preprocess
from onnx_runtime import unprojection as up

# The `tolerance` of vectors/post.unprojection.yaml.
VECTOR_TOLERANCE = 0.0001

_LB_CENTER = {"method": "letterbox", "target_size": [640, 640], "pad_position": "center", "rounding": "half_even"}
_AFFINE = {"method": "affine_person_crop", "target_size": [256, 192], "expand_ratio": 1, "maintain_aspect_ratio": True}

# (case id, params, input, expect): the point cases of vectors/post.unprojection.yaml.
POINT_CASES: list[tuple[str, dict, dict, dict]] = [
    ("pixel-is-the-model-input-position",
     {"scale": "pixel", "input_size": [640, 640], "resize": _LB_CENTER},
     {"src_w": 1920, "src_h": 1080, "decoded_xy": [320, 320]},
     {"model_xy": [320, 320], "source_xy": [960, 540]}),
    ("normalized-01-centre",
     {"scale": "normalized_01", "input_size": [640, 640], "resize": _LB_CENTER},
     {"src_w": 1920, "src_h": 1080, "decoded_xy": [0.5, 0.5]},
     {"model_xy": [320, 320], "source_xy": [960, 540]}),
    ("normalized-01-top-left-corner",
     {"scale": "normalized_01", "input_size": [640, 640], "resize": _LB_CENTER},
     {"src_w": 1920, "src_h": 1080, "decoded_xy": [0, 0]},
     {"model_xy": [0, 0], "source_xy": [0, -420]}),
    ("normalized-01-bottom-right-corner",
     {"scale": "normalized_01", "input_size": [640, 640], "resize": _LB_CENTER},
     {"src_w": 1920, "src_h": 1080, "decoded_xy": [1, 1]},
     {"model_xy": [640, 640], "source_xy": [1920, 1500]}),
    ("normalized-11-left-edge",
     {"scale": "normalized_11", "input_size": [640, 640], "resize": _LB_CENTER},
     {"src_w": 1920, "src_h": 1080, "decoded_xy": [-1, 0]},
     {"model_xy": [0, 320], "source_xy": [0, 540]}),
    ("normalized-11-right-edge",
     {"scale": "normalized_11", "input_size": [640, 640], "resize": _LB_CENTER},
     {"src_w": 1920, "src_h": 1080, "decoded_xy": [1, 0]},
     {"model_xy": [640, 320], "source_xy": [1920, 540]}),
    ("normalized-11-centre",
     {"scale": "normalized_11", "input_size": [640, 640], "resize": _LB_CENTER},
     {"src_w": 1920, "src_h": 1080, "decoded_xy": [0, 0]},
     {"model_xy": [320, 320], "source_xy": [960, 540]}),
    ("normalized-11-off-centre",
     {"scale": "normalized_11", "input_size": [640, 640], "resize": _LB_CENTER},
     {"src_w": 1920, "src_h": 1080, "decoded_xy": [-0.5, 0.5]},
     {"model_xy": [160, 480], "source_xy": [480, 1020]}),
    ("normalized-01-non-square-input",
     {"scale": "normalized_01", "input_size": [384, 640], "resize": {**_LB_CENTER, "target_size": [384, 640]}},
     {"src_w": 1920, "src_h": 1080, "decoded_xy": [0.5, 0.5]},
     {"model_xy": [320, 192], "source_xy": [960, 540]}),
    ("normalized-11-non-square-input",
     {"scale": "normalized_11", "input_size": [384, 640], "resize": {**_LB_CENTER, "target_size": [384, 640]}},
     {"src_w": 1920, "src_h": 1080, "decoded_xy": [1, -1]},
     {"model_xy": [640, 0], "source_xy": [1920, -36]}),
    ("normalized-01-letterbox-top-left",
     {"scale": "normalized_01", "input_size": [640, 640],
      "resize": {"method": "letterbox", "target_size": [640, 640], "pad_position": "top_left", "rounding": "half_up"}},
     {"src_w": 1920, "src_h": 1080, "decoded_xy": [1, 0.5625]},
     {"model_xy": [640, 360], "source_xy": [1920, 1080]}),
    ("normalized-01-stretch",
     {"scale": "normalized_01", "input_size": [640, 640], "resize": {"method": "stretch", "target_size": [640, 640]}},
     {"src_w": 1920, "src_h": 1080, "decoded_xy": [0.25, 0.75]},
     {"model_xy": [160, 480], "source_xy": [480, 810]}),
    ("normalized-11-stretch",
     {"scale": "normalized_11", "input_size": [640, 640], "resize": {"method": "stretch", "target_size": [640, 640]}},
     {"src_w": 1920, "src_h": 1080, "decoded_xy": [1, 1]},
     {"model_xy": [640, 640], "source_xy": [1920, 1080]}),
    ("normalized-01-fit",
     {"scale": "normalized_01", "input_size": [640, 640], "resize": {"method": "fit", "target_size": [640, 640]}},
     {"src_w": 1280, "src_h": 720, "decoded_xy": [0.25, 0.5]},
     {"model_xy": [160, 320], "source_xy": [320, 360]}),
    ("normalized-01-no-resize",
     {"scale": "normalized_01", "input_size": [480, 640], "resize": {"method": "none"}},
     {"src_w": 640, "src_h": 480, "decoded_xy": [0.5, 0.25]},
     {"model_xy": [320, 120], "source_xy": [320, 120]}),
    ("pixel-affine-person-crop",
     {"scale": "pixel", "input_size": [256, 192], "resize": _AFFINE},
     {"bbox_xyxy": [100, 200, 196, 328], "decoded_xy": [96, 128]},
     {"model_xy": [96, 128], "source_xy": [148, 264]}),
    ("normalized-11-affine-person-crop",
     {"scale": "normalized_11", "input_size": [256, 192], "resize": _AFFINE},
     {"bbox_xyxy": [100, 200, 196, 328], "decoded_xy": [0, 0]},
     {"model_xy": [96, 128], "source_xy": [148, 264]}),
]

_SRC = {"src_w": 1920, "src_h": 1080}

# (case id, params, input, expect): the box cases of vectors/post.unprojection.yaml without min_box_size.
BOX_CASES: list[tuple[str, dict, dict, dict]] = [
    ("box-normalized-01-inside-the-image",
     {"scale": "normalized_01", "input_size": [640, 640], "resize": _LB_CENTER},
     {**_SRC, "decoded_xyxy": [0.25, 0.4375, 0.75, 0.5625]},
     {"model_xyxy": [160, 280, 480, 360], "source_xyxy": [480, 420, 1440, 660],
      "output_xyxy": [480, 420, 1440, 660]}),
    ("box-normalized-11-edge-and-inside",
     {"scale": "normalized_11", "input_size": [640, 640], "resize": _LB_CENTER},
     {**_SRC, "decoded_xyxy": [-1, -0.5, 0, 0.5]},
     {"model_xyxy": [0, 160, 320, 480], "source_xyxy": [0, 60, 960, 1020], "output_xyxy": [0, 60, 960, 1020]}),
    ("box-clamp-default-is-true",
     {"scale": "pixel", "input_size": [640, 640], "resize": _LB_CENTER},
     {**_SRC, "decoded_xyxy": [-20, 100, 200, 400]},
     {"model_xyxy": [-20, 100, 200, 400], "source_xyxy": [-60, -120, 600, 780], "output_xyxy": [0, 0, 600, 780]}),
    ("box-clamp-boxes-true",
     {"scale": "pixel", "input_size": [640, 640], "resize": _LB_CENTER, "clamp_boxes": True},
     {**_SRC, "decoded_xyxy": [-20, 100, 200, 400]},
     {"model_xyxy": [-20, 100, 200, 400], "source_xyxy": [-60, -120, 600, 780], "output_xyxy": [0, 0, 600, 780]}),
    ("box-clamp-boxes-false-keeps-negative-values",
     {"scale": "pixel", "input_size": [640, 640], "resize": _LB_CENTER, "clamp_boxes": False},
     {**_SRC, "decoded_xyxy": [-20, 100, 200, 400]},
     {"model_xyxy": [-20, 100, 200, 400], "source_xyxy": [-60, -120, 600, 780],
      "output_xyxy": [-60, -120, 600, 780]}),
    ("box-clamp-after-the-scale-conversion",
     {"scale": "normalized_01", "input_size": [640, 640], "resize": _LB_CENTER},
     {**_SRC, "decoded_xyxy": [0, 0, 0.5, 0.5]},
     {"model_xyxy": [0, 0, 320, 320], "source_xyxy": [0, -420, 960, 540], "output_xyxy": [0, 0, 960, 540]}),
    ("box-clamp-upper-bound",
     {"scale": "pixel", "input_size": [640, 640], "resize": _LB_CENTER},
     {**_SRC, "decoded_xyxy": [400, 300, 660, 520]},
     {"model_xyxy": [400, 300, 660, 520], "source_xyxy": [1200, 480, 1980, 1140],
      "output_xyxy": [1200, 480, 1920, 1080]}),
    ("box-zero-area-is-kept-without-min-box-size",
     {"scale": "pixel", "input_size": [640, 640], "resize": _LB_CENTER},
     {**_SRC, "decoded_xyxy": [100, 510, 200, 540]},
     {"model_xyxy": [100, 510, 200, 540], "source_xyxy": [300, 1110, 600, 1200],
      "output_xyxy": [300, 1080, 600, 1080]}),
]

# (case id, params, input, model_xyxy, source_xyxy): the min_box_size cases of
# vectors/post.unprojection.yaml. Only their geometry fields are here. Their `output_xyxy` needs the
# min_box_size filter of the detection decode, which this module does not have.
MIN_BOX_SIZE_GEOMETRY: list[tuple[str, dict, dict, list, list]] = [
    ("box-zero-area-is-dropped-at-min-box-size-0", {"clamp_boxes": True}, {"decoded_xyxy": [100, 510, 200, 540]},
     [100, 510, 200, 540], [300, 1110, 600, 1200]),
    ("box-width-equal-to-min-box-size-is-dropped", {}, {"decoded_xyxy": [100, 200, 110, 300]},
     [100, 200, 110, 300], [300, 180, 330, 480]),
    ("box-width-above-min-box-size-is-kept", {}, {"decoded_xyxy": [100, 200, 110, 300]},
     [100, 200, 110, 300], [300, 180, 330, 480]),
    ("box-min-box-size-after-the-clamp", {}, {"decoded_xyxy": [-20, 100, 5, 400]},
     [-20, 100, 5, 400], [-60, -120, 15, 780]),
    ("box-min-box-size-with-clamp-boxes-false", {"clamp_boxes": False}, {"decoded_xyxy": [-20, 100, 5, 400]},
     [-20, 100, 5, 400], [-60, -120, 15, 780]),
]


def _resize_block(resize: dict) -> dict:
    """Return the sidecar ``input.resize`` block of a case ``resize`` (crop_policy keys are flat in the case)."""
    if resize["method"] != "affine_person_crop":
        return resize
    policy = {key: resize[key] for key in ("expand_ratio", "maintain_aspect_ratio") if key in resize}
    return {"method": "affine_person_crop", "target_size": resize["target_size"], "crop_policy": policy}


def _geometry(params: dict, given: dict) -> up.Geometry:
    src = (given["src_w"], given["src_h"]) if "src_w" in given else None
    return up.resize_geometry(_resize_block(params["resize"]), src_wh=src, bbox_xyxy=given.get("bbox_xyxy"))


def _run(params: dict, given: dict) -> dict[str, Any]:
    """Run one case with the host functions. Return the fields of its ``expect``."""
    geometry = _geometry(params, given)
    scale, input_hw = params["scale"], params["input_size"]
    if "decoded_xy" in given:
        return {
            "model_xy": preprocess.to_model_pixels(given["decoded_xy"], scale, tuple(input_hw)).tolist(),
            "source_xy": up.unproject_points(given["decoded_xy"], geometry, scale=scale, input_hw=input_hw).tolist(),
        }
    model = up.boxes_to_model_pixels(given["decoded_xyxy"], scale, input_hw)
    return {
        "model_xyxy": model.tolist(),
        "source_xyxy": up.inverse_boxes(model, geometry).tolist(),
        "output_xyxy": up.unproject_boxes(given["decoded_xyxy"], geometry, scale=scale, input_hw=input_hw,
                                          clamp=params.get("clamp_boxes", True)).tolist(),
    }


def _agrees(expect: dict, computed: dict) -> bool:
    """The comparison of skellytracker tools/vector_form.py ``agrees`` for these float results."""
    return expect.keys() == computed.keys() and all(
        np.allclose(computed[key], expect[key], rtol=0, atol=VECTOR_TOLERANCE) for key in expect
    )


@pytest.mark.parametrize(("case_id", "params", "given", "expect"), POINT_CASES + BOX_CASES,
                         ids=[case[0] for case in POINT_CASES + BOX_CASES])
def test_unprojection_agrees_with_the_spec_vectors(case_id: str, params: dict, given: dict, expect: dict) -> None:
    computed = _run(params, given)
    assert _agrees(expect, computed), (case_id, computed)


@pytest.mark.parametrize(("case_id", "extra", "given", "model_xyxy", "source_xyxy"), MIN_BOX_SIZE_GEOMETRY,
                         ids=[case[0] for case in MIN_BOX_SIZE_GEOMETRY])
def test_min_box_size_cases_have_the_spec_geometry(
    case_id: str, extra: dict, given: dict, model_xyxy: list, source_xyxy: list
) -> None:
    params = {"scale": "pixel", "input_size": [640, 640], "resize": _LB_CENTER, **extra}
    computed = _run(params, {**_SRC, **given})
    assert np.allclose(computed["model_xyxy"], model_xyxy, rtol=0, atol=VECTOR_TOLERANCE), case_id
    assert np.allclose(computed["source_xyxy"], source_xyxy, rtol=0, atol=VECTOR_TOLERANCE), case_id


@pytest.mark.parametrize("position", ["top_left", "center"])
@pytest.mark.parametrize("rounding", ["half_up", "half_even"])
@pytest.mark.parametrize(("src_w", "src_h", "target_hw"), [
    (1920, 1080, (640, 640)), (427, 640, (128, 128)), (501, 333, (640, 640)), (641, 428, (384, 640)),
    (3, 1000, (32, 32)), (5, 3, (8, 8)),
])
def test_letterbox_geometry_equals_the_letterbox_meta(position, rounding, src_w, src_h, target_hw) -> None:
    resize = {"method": "letterbox", "pad_position": position, "rounding": rounding}
    _canvas, meta = preprocess.letterbox(np.zeros((src_h, src_w, 3), np.uint8), target_hw, resize)
    assert up.letterbox_geometry(src_w, src_h, target_hw, resize) == meta


def test_letterbox_geometry_uses_the_default_resize() -> None:
    _canvas, meta = preprocess.letterbox(np.zeros((333, 501, 3), np.uint8), (640, 640))
    assert up.letterbox_geometry(501, 333, (640, 640)) == meta


def _nms_unprojection(boxes: np.ndarray, meta: tuple, clamp: bool) -> np.ndarray:
    """A copy of the unprojection lines of ``NmsDecoder.__call__`` (onnx_runtime/decode_nms.py)."""
    left, top, new_w, new_h, src_w, src_h = meta
    out = boxes.copy()
    out[:, 0::2] = (out[:, 0::2] - left) * (src_w / new_w)
    out[:, 1::2] = (out[:, 1::2] - top) * (src_h / new_h)
    if clamp:
        out[:, 0::2] = out[:, 0::2].clip(0, src_w)
        out[:, 1::2] = out[:, 1::2].clip(0, src_h)
    return out


@pytest.mark.parametrize("clamp", [True, False])
@pytest.mark.parametrize("meta", [(0, 0, 640, 425, 501, 333), (3, 17, 427, 285, 641, 428), (21, 0, 85, 128, 427, 640)])
def test_letterbox_boxes_are_bit_identical_to_the_nms_decoder_arithmetic(meta, clamp) -> None:
    rng = np.random.default_rng(11)
    boxes = rng.uniform(-50, 700, (200, 4)).astype(np.float32)
    out = up.unproject_letterbox_boxes(boxes, meta, clamp=clamp)
    assert out.dtype == np.float32
    assert np.array_equal(out, _nms_unprojection(boxes, meta, clamp))
    assert np.array_equal(up.unproject_letterbox_boxes(boxes, preprocess.LetterboxMeta(*meta), clamp=clamp), out)


@pytest.mark.parametrize("clamp", [True, False])
def test_letterbox_boxes_are_bit_identical_to_nms_decoder(clamp: bool) -> None:
    # Disjoint boxes with falling scores: the NMS keeps each box in input order.
    rows = 12
    x1 = np.arange(rows, dtype=np.float32) * 53.7 - 40.3
    y1 = np.arange(rows, dtype=np.float32) * 31.1 - 20.9
    boxes = np.stack([x1, y1, x1 + 41.9, y1 + 27.3], axis=1).astype(np.float32)
    scores = np.linspace(0.9, 0.3, rows, dtype=np.float32)
    meta = (3, 17, 427, 285, 641, 428)
    decode = {"selection": "nms", "boxes_output": "b", "scores_output": "s", "confidence_threshold_default": 0.0,
              "clamp_boxes": clamp, "nms": {"iou_threshold": 0.5, "score_threshold": 0.05}}
    ((out_boxes, _scores, _classes),) = NmsDecoder(decode)(boxes[None], scores[None], [meta])
    assert len(out_boxes) == rows
    assert np.array_equal(up.unproject_letterbox_boxes(boxes, meta, clamp=clamp), out_boxes)


def test_fit_inverse_undoes_the_warp_matrix() -> None:
    geometry = up.fit_geometry(1279, 721, (512, 640))
    assert geometry.scale == 640 / 1279  # not rounded
    assert geometry.left == pytest.approx(0.0, abs=1e-12)
    assert geometry.top == (512 - 721 * geometry.scale) / 2
    source = np.array([[0.0, 0.0], [1279.0, 721.0], [17.25, 300.5]])
    matrix = np.array([[geometry.scale, 0, geometry.left], [0, geometry.scale, geometry.top]])
    model = source @ matrix[:, :2].T + matrix[:, 2]
    np.testing.assert_allclose(up.inverse_points(model, geometry), source, atol=1e-9)


def test_stretch_and_none_boxes_clamp_to_the_source() -> None:
    stretch = up.resize_geometry({"method": "stretch", "target_size": [320, 320]}, src_wh=(640, 480))
    np.testing.assert_allclose(up.unproject_boxes([[-10, 10, 330, 100]], stretch), [[0, 15, 640, 150]])
    np.testing.assert_allclose(up.unproject_boxes([[-10, 10, 330, 100]], stretch, clamp=False),
                               [[-20, 15, 660, 150]])
    none = up.resize_geometry({"method": "none"}, src_wh=(640, 480))
    np.testing.assert_allclose(up.unproject_boxes([[-1, 2, 700, 500]], none), [[0, 2, 640, 480]])
    assert up.model_input_hw(none) == (480, 640)


def test_affine_boxes_and_points_use_the_inverse_warp() -> None:
    meta = up.resize_geometry(_resize_block(_AFFINE), bbox_xyxy=[100, 200, 196, 328])
    np.testing.assert_allclose(up.unproject_boxes([[0, 0, 192, 256]], meta, clamp=False), [[100, 200, 196, 328]])
    np.testing.assert_allclose(up.unproject_boxes([[0, 0, 192, 256]], meta, source_wh=(150, 300)),
                               [[100, 200, 150, 300]])
    points = np.array([[0.0, 0.0], [12.5, 200.25]])
    np.testing.assert_array_equal(up.inverse_points(points, meta), preprocess.unproject_affine(points, meta))
    with pytest.raises(ValueError, match="source_wh"):
        up.unproject_boxes([[0, 0, 1, 1]], meta)


def test_dtype_rules() -> None:
    meta = up.letterbox_geometry(640, 480, (320, 320))
    assert up.unproject_boxes(np.zeros((2, 4), np.float32), meta).dtype == np.float32
    assert up.unproject_boxes(np.zeros((2, 4), np.int64), meta).dtype == np.float64
    assert up.unproject_points(np.zeros((2, 2), np.float32), meta).dtype == np.float64


def test_refuses_bad_input() -> None:
    meta = up.letterbox_geometry(640, 480, (320, 320))
    with pytest.raises(ValueError, match="input_hw"):
        up.unproject_points([0.5, 0.5], meta, scale="normalized_01")
    with pytest.raises(ValueError, match="resize method"):
        up.resize_geometry({"method": "crop"}, src_wh=(4, 4))
    with pytest.raises(ValueError, match="src_wh"):
        up.resize_geometry({"method": "stretch", "target_size": [4, 4]})
    with pytest.raises(ValueError, match="target_size"):
        up.resize_geometry({"method": "fit"}, src_wh=(4, 4))
    with pytest.raises(ValueError, match="pad_position"):
        up.letterbox_geometry(4, 4, (8, 8), {"method": "letterbox", "pad_position": "bottom"})
    with pytest.raises(ValueError, match="shape"):
        up.unproject_boxes([[0, 0, 1]], meta)
    with pytest.raises(TypeError, match="geometry"):
        up.unproject_points([0, 0], (0, 0, 1, 1, 1, 1))
