"""Hermetic tests for onnx_runtime.decode_nms (ONNX Runtime NonMaxSuppression decode)."""

from __future__ import annotations

import numpy as np
import pytest

from onnx_runtime import NmsDecoder, build_nms_decode_model
from onnx_runtime import unprojection as up
from onnx_runtime.session import create_session
from rtmdet_person.model_report import decode_params as rtmdet_decode_params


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
        "min_score": 0.0,
        "nms": {"iou_threshold": 0.5, "score_threshold": 0.2, "post_nms_top_k": top_k},
    }
    decode["class_logits_output" if classes > 1 else "scores_output"] = "s"
    names = [f"class{index}" for index in range(classes)]
    return NmsDecoder(decode, score_rank=3 if classes > 1 else 2, classes=names, confidence_threshold=conf)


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


def test_default_confidence_threshold_comes_from_the_sidecar_min_score():
    decode = {
        "selection": "nms",
        "boxes_output": "boxes",
        "scores_output": "scores",
        "min_score": 0.7,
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
    with pytest.raises(ValueError, match="box_format"):
        NmsDecoder({**base, "box_format": "yxyx"})
    with pytest.raises(ValueError, match="box_space"):
        NmsDecoder({**base, "box_space": "normalized_02"})
    with pytest.raises(ValueError, match="score_activation"):
        NmsDecoder({**base, "score_activation": "sigmoid"})
    with pytest.raises(ValueError, match="min_box_size"):
        NmsDecoder({**base, "min_box_size": -1})
    with pytest.raises(ValueError, match="\\$ref"):
        NmsDecoder(base, classes={"$ref": "#/classes"})
    with pytest.raises(ValueError, match="at least one"):
        NmsDecoder(base, classes=[])
    with pytest.raises(ValueError, match="not in object.classes"):
        NmsDecoder({**base, "keep_classes": ["car"]}, classes=["person"])
    with pytest.raises(ValueError, match="needs object.classes"):
        NmsDecoder({**base, "keep_classes": ["person"]})
    with pytest.raises(ValueError, match="score_field"):
        NmsDecoder({**base, "score_field": "conf"}, fields=["x1", "y1", "x2", "y2", "score"])
    with pytest.raises(ValueError, match="class_field"):
        NmsDecoder({**base, "score_field": "score", "class_field": "cls"}, fields=["x1", "y1", "x2", "y2", "score"])
    with pytest.raises(ValueError, match="rank"):
        NmsDecoder(base, score_rank=4)


class _DecoderBeforeTheSelectionPipeline:
    """A copy of ``NmsDecoder`` before the class mapping, the box conversion and the size filter.

    It is the reference of the regression test. The lines are those of onnx_runtime/decode_nms.py at
    commit 344fd8f, for a ``boxes [B, A, 4]`` and ``scores [B, A]`` layout.
    """

    def __init__(self, decode, confidence_threshold=None):
        nms = decode["nms"]
        default = decode.get("confidence_threshold_default", 0.7)
        confidence = float(default if confidence_threshold is None else confidence_threshold)
        self.top_k = nms.get("post_nms_top_k")
        self.clamp = bool(decode.get("clamp_boxes", True))
        self._feeds = {
            "iou_threshold": np.array([nms["iou_threshold"]], np.float32),
            "score_threshold": np.array([max(float(nms["score_threshold"]), confidence)], np.float32),
            "max_per_class": np.array([self.top_k or 2**31 - 1], np.int64),
        }
        self.session = create_session(build_nms_decode_model(2), provider="cpu", run_first_inference=False).session

    def __call__(self, boxes, scores, metas):
        selected, det_boxes, det_scores = self.session.run(None, {"boxes": boxes, "scores": scores, **self._feeds})
        results = []
        for index, (left, top, new_w, new_h, src_w, src_h) in enumerate(metas):
            mine = np.flatnonzero(selected[:, 0] == index)
            order = mine[np.argsort(-det_scores[mine], kind="stable")]
            if self.top_k:
                order = order[: self.top_k]
            out = det_boxes[order].copy()
            out[:, 0::2] = (out[:, 0::2] - left) * (src_w / new_w)
            out[:, 1::2] = (out[:, 1::2] - top) * (src_h / new_h)
            if self.clamp:
                out[:, 0::2] = out[:, 0::2].clip(0, src_w)
                out[:, 1::2] = out[:, 1::2].clip(0, src_h)
            results.append((out, det_scores[order], selected[order, 1]))
        return results


@pytest.mark.parametrize("confidence", [0.0, None])  # the accuracy pass and the benchmark
@pytest.mark.parametrize("ties", [False, True])
def test_rtmdet_decode_params_give_the_previous_result_bit_for_bit(confidence, ties):
    """The rtmdet-person decode block (selection nms, clamp true, no min_box_size, scores [B, A])."""
    decode = rtmdet_decode_params()
    rng = np.random.default_rng(2026)
    batch, rows = 3, 2100  # A at 320 x 320
    xy = rng.uniform(-30, 320, (batch, rows, 2))
    wh = rng.uniform(1, 120, (batch, rows, 2))
    boxes = np.concatenate([xy, xy + wh], axis=2).astype(np.float32)
    scores = rng.uniform(0, 1, (batch, rows)).astype(np.float32)
    if ties:  # many equal scores: the tie order must not change
        scores = (np.round(scores * 32) / 32).astype(np.float32)
    metas = [up.letterbox_geometry(640, 427, (320, 320)),
             up.letterbox_geometry(427, 640, (320, 320), {"pad_position": "center", "rounding": "half_even"}),
             (0, 0, 320, 320, 320, 320)]
    previous = _DecoderBeforeTheSelectionPipeline(decode, confidence)(boxes, scores, metas)
    current = NmsDecoder(decode, score_rank=2, confidence_threshold=confidence)(boxes, scores, metas)
    assert sum(len(found[1]) for found in previous) > 3
    for (old_boxes, old_scores, old_classes), (new_boxes, new_scores, new_classes) in zip(previous, current, strict=True):
        assert new_boxes.dtype == old_boxes.dtype == np.float32
        assert new_scores.dtype == old_scores.dtype
        assert new_classes.dtype == old_classes.dtype == np.int64
        assert np.array_equal(new_boxes, old_boxes)
        assert np.array_equal(new_scores, old_scores)
        assert np.array_equal(new_classes, old_classes)
        assert not new_classes.any()  # class index 0: the scorer maps it to COCO category 1


@pytest.mark.parametrize("key", ["box_scale", "confidence_threshold_default", "class_id_base", "class_id_map",
                                 "is_person_only", "person_class_id"])
def test_refuses_each_key_that_the_vocabulary_removed(key):
    # skellytracker ADR-88WQ: one name for each concept, with no alias. An old block must not pass silently.
    base = {"selection": "nms", "boxes_output": "b", "scores_output": "s",
            "nms": {"iou_threshold": 0.5, "score_threshold": 0.1}}
    with pytest.raises(ValueError, match=key):
        NmsDecoder({**base, key: 0})


def _layout_decode(**extra):
    decode = {"selection": "nms", "boxes_output": "b", "scores_output": "s", "min_score": 0.0,
              "nms": {"iou_threshold": 0.5, "score_threshold": 0.05}}
    nms = extra.pop("nms", {})
    decode.update(extra)
    decode["nms"] = {**decode["nms"], **nms}
    return decode


def test_decode_returns_the_input_rows():
    boxes = np.array([[[0, 0, 10, 10], [1, 1, 11, 11], [20, 20, 30, 30]]], np.float32)
    scores = np.array([[0.6, 0.9, 0.7]], np.float32)
    (found,) = NmsDecoder(_layout_decode()).decode(boxes, scores, None)
    assert found.rows.tolist() == [1, 2]
    assert found.boxes.tolist() == [[1, 1, 11, 11], [20, 20, 30, 30]]  # no geometry: model-input pixels


def test_xywh_and_normalized_boxes_become_model_pixels():
    # xywh normalized_01 on a 100 (h) x 200 (w) input: [0.1, 0.2, 0.3, 0.4] is [20, 20, 80, 60].
    decode = _layout_decode(box_format="xywh", box_space="normalized_01")
    boxes = np.array([[[0.1, 0.2, 0.3, 0.4]]], np.float32)
    (found,) = NmsDecoder(decode, input_hw=(100, 200)).decode(boxes, np.ones((1, 1), np.float32), None)
    np.testing.assert_allclose(found.boxes, [[20, 20, 80, 60]], rtol=1e-6)
    # cxcywh normalized_11: the centre (0, 0) is the canvas centre (100, 50).
    decode = _layout_decode(box_format="cxcywh", box_space="normalized_11")
    boxes = np.array([[[0.0, 0.0, 0.5, 0.5]]], np.float32)
    (found,) = NmsDecoder(decode, input_hw=(100, 200)).decode(boxes, np.ones((1, 1), np.float32), None)
    np.testing.assert_allclose(found.boxes, [[75, 37.5, 125, 62.5]], rtol=1e-6)
    with pytest.raises(ValueError, match="input_hw"):
        NmsDecoder(decode).decode(boxes, np.ones((1, 1), np.float32), None)


def test_normalized_boxes_take_the_input_size_of_the_geometry():
    decode = _layout_decode(box_space="normalized_01")
    geometry = up.stretch_geometry(400, 200, (100, 100))  # x scale 4, y scale 2
    boxes = np.array([[[0.1, 0.1, 0.5, 0.5]]], np.float32)
    (found,) = NmsDecoder(decode).decode(boxes, np.ones((1, 1), np.float32), [geometry])
    np.testing.assert_allclose(found.boxes, [[40, 20, 200, 100]], rtol=1e-6)


def test_class_scores_with_a_gap_and_keep_classes():
    # [B, Q, C] class scores. Class 1 is a gap (null) and goes before the NMS. The class is the model index.
    boxes = np.array([[[0, 0, 10, 10], [50, 50, 60, 60]]], np.float32)
    scores = np.array([[[0.2, 0.9, 0.6], [0.8, 0.1, 0.3]]], np.float32)
    classes = ["car", None, "person"]
    (found,) = NmsDecoder(_layout_decode(), score_rank=3, classes=classes).decode(boxes, scores, None)
    assert found.class_indices.tolist() == [0, 2, 2, 0]
    assert found.rows.tolist() == [1, 0, 1, 0]
    np.testing.assert_allclose(found.scores, [0.8, 0.6, 0.3, 0.2])
    decode = _layout_decode(keep_classes=["person"])
    (found,) = NmsDecoder(decode, score_rank=3, classes=classes).decode(boxes, scores, None)
    assert found.class_indices.tolist() == [2, 2]
    with pytest.raises(ValueError, match="object.classes has 2 names"):
        NmsDecoder(_layout_decode(), score_rank=3, classes=["car", "person"]).decode(boxes, scores, None)


def test_class_agnostic_class_scores_suppress_pairs_of_one_row():
    # The two pairs of row 0 have IoU 1: the class-agnostic NMS keeps only the higher one.
    boxes = np.array([[[0, 0, 10, 10], [50, 50, 60, 60]]], np.float32)
    scores = np.array([[[0.7, 0.9], [0.8, 0.8]]], np.float32)
    decoder = NmsDecoder(_layout_decode(nms={"class_agnostic": True}), score_rank=3, classes=["a", "b"])
    (found,) = decoder.decode(boxes, scores, None)
    assert found.rows.tolist() == [0, 1]
    assert found.class_indices.tolist() == [1, 0]  # the tie of row 1 goes to the lower class index
    np.testing.assert_allclose(found.scores, [0.9, 0.8])


def test_detections_layout_with_a_scores_output_and_the_class_column_as_float():
    fields = ["x1", "y1", "x2", "y2", "class_index"]
    rows = np.array([[[0, 0, 10, 10, 1.0], [0, 0, 10, 10, 0.0], [30, 30, 40, 40, 2.0], [50, 50, 60, 60, 3.0]]],
                    np.float32)
    scores = np.array([[0.9, 0.8, 0.7, 0.6]], np.float32)
    decode = _layout_decode(class_field="class_index")
    decoder = NmsDecoder(decode, fields=fields, classes=["a", "b", "c"])
    (found,) = decoder.decode(rows, scores, None)
    assert found.rows.tolist() == [0, 1, 2]  # per-class NMS: rows 0 and 1 have other classes; row 3 is outside C
    assert found.class_indices.tolist() == [1, 0, 2]
    with pytest.raises(ValueError, match="scores"):
        decoder.decode(rows, None, None)


def test_class_field_rounds_a_tie_to_the_even_integer():
    # Shared step 1: 0.5 rounds to 0 and 1.5 rounds to 2.
    fields = ["x1", "y1", "x2", "y2", "class_index"]
    rows = np.array([[[0, 0, 10, 10, 0.5], [30, 30, 40, 40, 1.5]]], np.float32)
    decoder = NmsDecoder(_layout_decode(class_field="class_index"), fields=fields, classes=["a", "b", "c"])
    (found,) = decoder.decode(rows, np.array([[0.9, 0.8]], np.float32), None)
    assert found.class_indices.tolist() == [0, 2]


def test_class_scores_tie_at_the_top_k_limit_keeps_the_lower_row_first():
    # Spec tie order (row, then class). The ONNX output order (class first) would keep (1, 0) in place of (0, 1).
    boxes = np.array([[[0, 0, 10, 10], [50, 50, 60, 60]]], np.float32)
    scores = np.full((1, 2, 2), 0.5, np.float32)
    decoder = NmsDecoder(_layout_decode(nms={"post_nms_top_k": 2}), score_rank=3, classes=["a", "b"])
    (found,) = decoder.decode(boxes, scores, None)
    assert list(zip(found.rows.tolist(), found.class_indices.tolist())) == [(0, 0), (0, 1)]


def test_detections_layout_with_only_the_box_fields_takes_the_score_from_scores_output():
    # V-post.object.decode-3 needs score_field or scores_output. With scores_output, fields[0:4] are enough.
    fields = ["x1", "y1", "x2", "y2"]
    rows = np.array([[[0, 0, 10, 10], [1, 1, 11, 11], [30, 30, 40, 40]]], np.float32)
    scores = np.array([[0.8, 0.9, 0.7]], np.float32)
    (found,) = NmsDecoder(_layout_decode(), fields=fields).decode(rows, scores, None)
    assert found.rows.tolist() == [1, 2]
    assert found.class_indices.tolist() == [0, 0]
    np.testing.assert_allclose(found.scores, [0.9, 0.7])


def test_detections_layout_refuses_too_few_fields():
    with pytest.raises(ValueError, match="fields\\[0:4\\]"):
        NmsDecoder(_layout_decode(), fields=["x1", "y1", "x2"])
    with pytest.raises(ValueError, match="fifth field"):
        NmsDecoder({**_layout_decode(score_field="x2"), "scores_output": None}, fields=["x1", "y1", "x2", "y2"])


def test_every_candidate_dropped_by_the_class_filter_gives_empty_results():
    fields = ["x1", "y1", "x2", "y2", "score", "class_index"]
    rows = np.array([[[0, 0, 10, 10, 0.9, 1]], [[0, 0, 10, 10, 0.9, 1]]], np.float32)
    decode = _layout_decode(score_field="score", class_field="class_index")
    results = NmsDecoder(decode, fields=fields, classes=["person", None])(rows, None, [(0, 0, 10, 10, 10, 10)] * 2)
    assert [len(found[1]) for found in results] == [0, 0]
    assert results[0][0].shape == (0, 4) and results[0][2].dtype == np.int64


@pytest.mark.parametrize("geometry", [up.fit_geometry(200, 100, (64, 64)), up.stretch_geometry(200, 100, (64, 64))])
def test_other_resize_methods_unproject_with_the_unprojection_module(geometry):
    boxes = np.array([[[10, 20, 30, 40], [-10, -10, 70, 70]]], np.float32)
    scores = np.array([[0.9, 0.8]], np.float32)
    (found,) = NmsDecoder(_layout_decode()).decode(boxes, scores, [geometry])
    expected = up.unproject_boxes(boxes[0], geometry, clamp=True)
    np.testing.assert_array_equal(found.boxes, expected)
    assert found.boxes[1].tolist() == [0, 0, 200, 100]  # the clamp to the source


def test_size_filter_drops_the_scores_classes_and_rows_too():
    boxes = np.array([[[0, 0, 5, 50], [20, 20, 60, 60], [70, 0, 99, 4]]], np.float32)
    scores = np.array([[0.9, 0.8, 0.7]], np.float32)
    decode = _layout_decode(min_box_size=5)
    (found,) = NmsDecoder(decode).decode(boxes, scores, [up.NoResizeMeta(100, 100)])
    assert found.rows.tolist() == [1]
    assert found.class_indices.tolist() == [0]
    np.testing.assert_allclose(found.scores, [0.8])
    # No geometry: the decode stops before the unprojection, the clamp and the size filter.
    (found,) = NmsDecoder(decode).decode(boxes, scores, None)
    assert found.rows.tolist() == [0, 1, 2]


def test_a_block_without_a_class_source_gives_class_index_zero():
    # V-post.object.decode-9: a sidecar with no class source has one class, the class index 0.
    boxes = np.array([[[0, 0, 10, 10]]], np.float32)
    (found,) = NmsDecoder(_layout_decode()).decode(boxes, np.ones((1, 1), np.float32), None)
    assert found.class_indices.tolist() == [0]
    (found,) = NmsDecoder(_layout_decode(), classes=["person"]).decode(boxes, np.ones((1, 1), np.float32), None)
    assert found.class_indices.tolist() == [0]
    # A gap at index 0 drops each candidate.
    (found,) = NmsDecoder(_layout_decode(), classes=[None]).decode(boxes, np.ones((1, 1), np.float32), None)
    assert found.class_indices.tolist() == []
