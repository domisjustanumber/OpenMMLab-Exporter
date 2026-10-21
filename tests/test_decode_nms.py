"""Hermetic tests for onnx_runtime.decode_nms (ONNX Runtime NonMaxSuppression decode)."""

from __future__ import annotations

import numpy as np
import pytest

from onnx_runtime import NmsDecoder, build_nms_decode_model


def _spec_nms(boxes, scores, iou_thr, score_thr, top_k):
    """Reference `selection: nms` for one image: per-class greedy NMS, IoU > thr suppresses, no +1."""
    scores = scores[:, None] if scores.ndim == 1 else scores
    kept = []
    for cls in range(scores.shape[1]):
        rows = np.flatnonzero(scores[:, cls] > score_thr)
        rows = rows[np.argsort(-scores[rows, cls], kind="stable")]
        while rows.size:
            i, rest = rows[0], rows[1:]
            kept.append((scores[i, cls], cls, i))
            x1 = np.maximum(boxes[i, 0], boxes[rest, 0])
            y1 = np.maximum(boxes[i, 1], boxes[rest, 1])
            x2 = np.minimum(boxes[i, 2], boxes[rest, 2])
            y2 = np.minimum(boxes[i, 3], boxes[rest, 3])
            inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)

            def area(b):
                return (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])

            iou = inter / (area(boxes[i]) + area(boxes[rest]) - inter)
            rows = rest[iou <= iou_thr]
    kept.sort(key=lambda k: -k[0])
    return kept[:top_k] if top_k else kept


def _random_boxes(rng, n, size=100.0):
    xy = rng.uniform(0, size * 0.8, (n, 2))
    wh = rng.uniform(2, size * 0.3, (n, 2))
    return np.concatenate([xy, xy + wh], 1).astype(np.float32)


def _decode(classes, conf=None, top_k=50):
    decode = {
        "selection": "nms",
        "boxes_output": "boxes",
        "confidence_threshold_default": 0.0,
        "nms": {"iou_threshold": 0.5, "score_threshold": 0.2, "post_nms_top_k": top_k},
    }
    decode["class_logits_output" if classes > 1 else "scores_output"] = "s"
    return NmsDecoder(decode, score_rank=3 if classes > 1 else 2, confidence_threshold=conf)


@pytest.mark.parametrize("classes", [1, 3])
def test_matches_spec_reference_per_image(classes):
    rng = np.random.default_rng(classes)
    batch, rows = 2, 60
    boxes = np.stack([_random_boxes(rng, rows) for _ in range(batch)])
    shape = (batch, rows) if classes == 1 else (batch, rows, classes)
    scores = rng.uniform(0, 1, shape).astype(np.float32)
    identity = [(0, 0, 100, 100, 100, 100)] * batch  # no letterbox scaling

    results = _decode(classes)(boxes, scores, identity)
    for b in range(batch):
        ref = _spec_nms(boxes[b], scores[b], 0.5, 0.2, 50)
        out_boxes, out_scores, out_classes = results[b]
        np.testing.assert_allclose(out_scores, [r[0] for r in ref], rtol=1e-6)
        assert out_classes.tolist() == [r[1] for r in ref]
        expected = boxes[b][[r[2] for r in ref]].clip(0, 100)  # clamp_boxes to the 100 x 100 source
        np.testing.assert_allclose(out_boxes, expected, rtol=1e-6)


def test_runtime_threshold_shortcut_is_exact():
    """NMS at max(nms_thr, conf) == NMS at nms_thr followed by the confidence filter."""
    rng = np.random.default_rng(7)
    boxes = _random_boxes(rng, 200)[None]
    scores = rng.uniform(0, 1, (1, 200, 4)).astype(np.float32)
    meta = [(0, 0, 100, 100, 100, 100)]
    for conf in (0.3, 0.7):
        shortcut = _decode(4, conf=conf, top_k=None)(boxes, scores, meta)[0]
        full = _decode(4, conf=0.0, top_k=None)(boxes, scores, meta)[0]
        keep = full[1] > conf
        np.testing.assert_allclose(shortcut[1], full[1][keep])
        assert shortcut[2].tolist() == full[2][keep].tolist()


def test_unprojection_and_clamp():
    # source 640 x 480 letterboxed to 320 x 240 at the top left: model pixels scale by 2
    boxes = np.array([[[10, 20, 90, 120], [300, 200, 400, 300]]], np.float32)
    scores = np.array([[0.9, 0.8]], np.float32)
    out_boxes, _, _ = _decode(1)(boxes, scores, [(0, 0, 320, 240, 640, 480)])[0]
    np.testing.assert_allclose(out_boxes, [[20, 40, 180, 240], [600, 400, 640, 480]])


def test_unprojection_removes_center_padding():
    boxes = np.array([[[10, 26, 30, 46]]], np.float32)
    scores = np.array([[0.9]], np.float32)
    out_boxes, _, _ = _decode(1)(boxes, scores, [(0, 16, 64, 32, 200, 100)])[0]
    np.testing.assert_allclose(out_boxes, [[31.25, 31.25, 93.75, 93.75]])


def test_post_nms_top_k_limits_each_image():
    rng = np.random.default_rng(3)
    boxes = np.stack([_random_boxes(rng, 50, size=1000) for _ in range(3)])
    scores = rng.uniform(0.5, 1, (3, 50)).astype(np.float32)
    results = _decode(1, top_k=5)(boxes, scores, [(0, 0, 1000, 1000, 1000, 1000)] * 3)
    assert [len(r[1]) for r in results] == [5, 5, 5]
    assert all(np.all(np.diff(r[1]) <= 0) for r in results)  # highest score first


def test_default_confidence_threshold_comes_from_the_sidecar():
    decode = {
        "selection": "nms",
        "boxes_output": "boxes",
        "scores_output": "scores",
        "confidence_threshold_default": 0.7,
        "nms": {"iou_threshold": 0.6, "score_threshold": 0.05, "post_nms_top_k": 100},
    }
    decoder = NmsDecoder(decode)
    assert decoder.score_threshold == pytest.approx(0.7)
    assert decoder.output_names == ["boxes", "scores"]
    boxes = np.array([[[0, 0, 10, 10], [50, 50, 60, 60]]], np.float32)
    scores = np.array([[0.69, 0.71]], np.float32)
    out = decoder(boxes, scores, [(0, 0, 100, 100, 100, 100)])[0]
    assert out[1].tolist() == pytest.approx([0.71])


def test_no_detections_returns_empty_arrays():
    boxes = np.array([[[0, 0, 10, 10]]], np.float32)
    scores = np.array([[0.01]], np.float32)
    out_boxes, out_scores, out_classes = _decode(1)(boxes, scores, [(0, 0, 100, 100, 100, 100)])[0]
    assert out_boxes.shape == (0, 4) and out_scores.size == 0 and out_classes.size == 0


def test_graph_has_the_nms_operator_with_runtime_thresholds():
    import onnx

    model = onnx.load_from_string(build_nms_decode_model(2))
    assert any(node.op_type == "NonMaxSuppression" for node in model.graph.node)
    assert {"iou_threshold", "score_threshold", "max_per_class"} <= {i.name for i in model.graph.input}
    with pytest.raises(ValueError, match="rank"):
        build_nms_decode_model(4)


def test_rejects_unsupported_decode_blocks():
    nms = {"iou_threshold": 0.5, "score_threshold": 0.1}
    base = {"selection": "nms", "boxes_output": "b", "scores_output": "s", "nms": nms}
    with pytest.raises(ValueError, match="selection"):
        NmsDecoder({"selection": "top_k", "nms": {}}, score_rank=2)
    with pytest.raises(ValueError, match="class-wise"):
        NmsDecoder({**base, "nms": {**nms, "class_agnostic": True}})
    with pytest.raises(ValueError, match="xyxy"):
        NmsDecoder({**base, "box_format": "xywh"})
    with pytest.raises(ValueError, match="score_activation"):
        NmsDecoder({**base, "score_activation": "sigmoid"})
