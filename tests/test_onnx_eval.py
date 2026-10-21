import numpy as np
import pytest

from exporter import onnx_eval

RESIZE = {"method": "letterbox", "pad_position": "top_left", "rounding": "half_up",
          "pad_value": 114, "interpolation": "linear"}


def test_letterbox_top_left_half_up_matches_mmdet():
    # 501 x 333 into 640: scale 640/501; 333 * 640/501 = 425.38 -> 425 (half_up)
    image = np.full((333, 501, 3), 7, np.uint8)
    canvas, left, top, n_w, n_h = onnx_eval.letterbox(image, (640, 640), RESIZE)
    assert (left, top, n_w, n_h) == (0, 0, 640, 425)
    assert canvas.shape == (640, 640, 3)
    assert (canvas[:425, :640] == 7).all()
    assert (canvas[425:] == 114).all()


def test_letterbox_rounding_modes_differ_on_exact_halves():
    # 4 x 3 into 7 x 7: scale 7/4; 3 * 1.75 = 5.25 -> 5 either way; 2 x 5 into 7: 2 * 1.4 = 2.8
    image = np.zeros((10, 4, 3), np.uint8)  # scale = min(7/4, 5/10) = 0.5 -> n_w = 2, n_h = 5
    half_up = onnx_eval.letterbox(image, (5, 7), {**RESIZE, "rounding": "half_up"})
    assert half_up[3:] == (2, 5)
    image = np.zeros((2, 5, 3), np.uint8)  # scale 1.0 into (2, 5) -> exact
    assert onnx_eval.letterbox(image, (2, 5), RESIZE)[3:] == (5, 2)
    assert onnx_eval._round(2.5, "half_up") == 3 and onnx_eval._round(2.5, "half_even") == 2


def test_letterbox_center_offsets():
    image = np.zeros((100, 200, 3), np.uint8)
    _, left, top, n_w, n_h = onnx_eval.letterbox(image, (64, 64), {**RESIZE, "pad_position": "center"})
    assert (n_w, n_h) == (64, 32) and (left, top) == (0, 16)


def test_normalizer_imagenet_bgr_uses_bgr_ordered_stats():
    normalize = onnx_eval._normalizer({"normalization": "imagenet_bgr"})
    pixel = np.array([[[103.53, 116.28, 123.675]]], np.float32)  # BGR mean -> zero
    np.testing.assert_allclose(normalize(pixel), 0.0, atol=1e-5)
    # sources are always BGR (cv2.imread); imagenet_rgb flips them before applying RGB stats
    rgb = onnx_eval._normalizer({"normalization": "imagenet_rgb"})
    np.testing.assert_allclose(rgb(pixel), 0.0, atol=1e-5)



@pytest.fixture
def needs_torch():
    """torch lives in the optional `evidence` dependency group (D13)."""
    return pytest.importorskip("torch")


@pytest.fixture
def cuda(needs_torch):
    if not needs_torch.cuda.is_available():
        pytest.skip("decoder runs on CUDA")

DECODE = {
    "selection": "nms", "boxes_output": "boxes", "class_logits_output": "class_logits",
    "score_activation": "none", "box_format": "xyxy", "box_scale": "pixel", "clamp_boxes": True,
    "nms": {"iou_threshold": 0.5, "score_threshold": 0.1, "class_agnostic": False, "post_nms_top_k": 10},
}


def test_decoder_class_logits_rows_yield_one_candidate_per_class(cuda):
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], np.float32)
    scores = np.array([[0.9, 0.8], [0.7, 0.05], [0.05, 0.05]], np.float32)
    out_boxes, out_scores, out_classes = onnx_eval.SidecarDecoder(DECODE)(
        boxes, scores, 0, 0, 100, 100, 100, 100)
    # row 0 survives in both classes; row 1 class 0 overlaps row 0 (IoU 0.68 > 0.5); row 2 below threshold
    assert out_classes.tolist() == [0, 1]
    assert out_scores.tolist() == pytest.approx([0.9, 0.8])
    np.testing.assert_allclose(out_boxes, [[0, 0, 10, 10], [0, 0, 10, 10]])  # one box, two classes


def test_decoder_scores_output_top_k_unprojection_and_clamp(cuda):
    decode = {**DECODE, "scores_output": "scores", "nms": {**DECODE["nms"], "post_nms_top_k": 1}}
    del decode["class_logits_output"]
    boxes = np.array([[10, 20, 90, 120], [200, 200, 210, 210]], np.float32)
    scores = np.array([0.6, 0.9], np.float32)
    # n_w x n_h = 320 x 240 resized from a 640 x 480 source: model pixels scale by 2
    out_boxes, out_scores, out_classes = onnx_eval.SidecarDecoder(decode)(
        boxes, scores, 0, 0, 320, 240, 640, 480)
    assert out_scores.tolist() == pytest.approx([0.9])  # top-1 by score
    np.testing.assert_allclose(out_boxes, [[400, 400, 420, 420]])
    decode["nms"]["post_nms_top_k"] = 2
    out_boxes, _, _ = onnx_eval.SidecarDecoder(decode)(
        np.array([[300, 200, 400, 300]], np.float32), np.array([0.9], np.float32), 0, 0, 320, 240, 640, 480)
    np.testing.assert_allclose(out_boxes, [[600, 400, 640, 480]])  # clamped to the source image


def test_decoder_rejects_unsupported_selection(needs_torch):
    with pytest.raises(onnx_eval.OnnxEvalError, match="selection"):
        onnx_eval.SidecarDecoder({**DECODE, "selection": "top_k"})
