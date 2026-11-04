import hashlib
import os

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import helper, utils

from onnx_convert import argmax_score, nms_cut
from onnx_convert.batch import specialize_batch
from onnx_convert.fp16 import export_fp16
from tests._graphs import make_class_score_cut_model, make_detector_test_model, make_yolox_test_model


def _run(path, x, outputs=None):
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return session.run(outputs, {"input": x})


def _reference(src, x):
    """The original graph's own bboxes/scores tensors, exposed as extra outputs."""
    model = onnx.load(str(src))
    model.graph.output.extend([onnx.ValueInfoProto(name="head_bboxes"), onnx.ValueInfoProto(name="head_scores")])
    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    return session.run(["head_bboxes", "head_scores"], {"input": x})


def test_multi_class_cut_emits_boxes_and_class_logits(tmp_path):
    src = make_detector_test_model(tmp_path / "det.onnx", classes=3)
    dst = tmp_path / "cut.onnx"
    shapes = nms_cut.cut_nms(src, dst)

    assert shapes == {"boxes": ["batch_size", 64, 4], "class_logits": ["batch_size", 64, 3]}
    model = onnx.load(str(dst))
    assert [o.name for o in model.graph.output] == ["boxes", "class_logits"]
    assert not {"TopK", "NonMaxSuppression", "ReduceMax"} & {n.op_type for n in model.graph.node}
    # the batch dim stays dynamic, so the cut can precede batch specialization
    assert model.graph.input[0].type.tensor_type.shape.dim[0].dim_param == "batch_size"

    x = np.random.default_rng(0).standard_normal((2, 3, 8, 8)).astype(np.float32)
    boxes, class_logits = _run(dst, x)
    ref_boxes, ref_scores = _reference(src, x)
    np.testing.assert_array_equal(boxes, ref_boxes)
    np.testing.assert_array_equal(class_logits, ref_scores)


def test_single_class_cut_squeezes_scores(tmp_path):
    src = make_detector_test_model(tmp_path / "det.onnx", classes=1)
    dst = tmp_path / "cut.onnx"
    assert nms_cut.cut_nms(src, dst) == {"boxes": ["batch_size", 64, 4], "scores": ["batch_size", 64]}

    x = np.random.default_rng(1).standard_normal((3, 3, 8, 8)).astype(np.float32)
    boxes, scores = _run(dst, x)
    ref_boxes, ref_scores = _reference(src, x)
    assert scores.shape == (3, 64)
    np.testing.assert_array_equal(boxes, ref_boxes)
    np.testing.assert_array_equal(scores, ref_scores[..., 0])


def test_cut_rejects_graph_without_nms_tail(tmp_path):
    graph = helper.make_graph(
        [helper.make_node("Sigmoid", ["input"], ["out"])], "plain",
        [helper.make_tensor_value_info("input", onnx.TensorProto.FLOAT, [1, 3, 8, 8])],
        [helper.make_tensor_value_info("out", onnx.TensorProto.FLOAT, [1, 3, 8, 8])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    onnx.save(model, str(tmp_path / "plain.onnx"))
    with pytest.raises(nms_cut.NmsCutError, match="no TopK"):
        nms_cut.cut_nms(tmp_path / "plain.onnx", tmp_path / "cut.onnx")


def test_graph_version_is_exposed():
    assert nms_cut.DETECTOR_GRAPH_VERSION == "nmscut1"


# A frozen copy of `_cut_points` and `cut_nms` from before `score_class` (decision 0058). The default
# path of the new code must give the same bytes as this copy. Do not change the copy.
def _legacy_cut_points(model):
    nodes = list(model.graph.node)
    producer = {out: node for node in nodes for out in node.output}
    try:
        topk_index = next(i for i, node in enumerate(nodes) if node.op_type == "TopK")
    except StopIteration:
        raise nms_cut.NmsCutError("no TopK node: not an mmdeploy multiclass_nms graph") from None
    reduce_max = producer.get(nodes[topk_index].input[0])
    if reduce_max is None or reduce_max.op_type != "ReduceMax":
        raise nms_cut.NmsCutError("the first TopK is not fed by ReduceMax (pre_top_k on max class score)")
    scores_name = reduce_max.input[0]

    before = {out for node in nodes[:topk_index] for out in node.output}
    crossing = sorted({name for node in nodes[topk_index + 1:] for name in node.input if name in before})

    probe = onnx.ModelProto()
    probe.CopyFrom(model)
    declared = {output.name for output in probe.graph.output}
    probe.graph.output.extend(onnx.ValueInfoProto(name=name) for name in crossing if name not in declared)
    graph_input = probe.graph.input[0]
    dims = [dim.dim_value or 1 for dim in graph_input.type.tensor_type.shape.dim]
    ort.preload_dlls()
    session = ort.InferenceSession(probe.SerializeToString(), providers=["CPUExecutionProvider"])
    values = dict(zip(crossing, session.run(crossing, {graph_input.name: np.zeros(dims, np.float32)})))

    if scores_name not in values or values[scores_name].ndim != 3:
        raise nms_cut.NmsCutError(f"scores tensor {scores_name!r} is not [N, A, C]")
    boxes = [
        name for name, value in values.items()
        if name != scores_name and value.dtype == np.float32 and value.ndim == 3 and value.shape[-1] == 4
    ]
    if len(boxes) != 1:
        raise nms_cut.NmsCutError(f"expected one [N, A, 4] boxes tensor crossing the cut, found {boxes}")
    anchors, classes = values[scores_name].shape[1:]
    if values[boxes[0]].shape[1] != anchors:
        raise nms_cut.NmsCutError("boxes and scores disagree on the anchor count")
    return boxes[0], scores_name, int(anchors), int(classes)


def _legacy_cut_nms(src, dst):
    model = onnx.load(str(src))
    boxes_name, scores_name, anchors, classes = _legacy_cut_points(model)
    batch_dim = model.graph.input[0].type.tensor_type.shape.dim[0]
    batch = batch_dim.dim_value if batch_dim.HasField("dim_value") else batch_dim.dim_param

    model.graph.value_info.extend([
        helper.make_tensor_value_info(boxes_name, onnx.TensorProto.FLOAT, [batch, anchors, 4]),
        helper.make_tensor_value_info(scores_name, onnx.TensorProto.FLOAT, [batch, anchors, classes]),
    ])
    cut = utils.Extractor(model).extract_model([model.graph.input[0].name], [boxes_name, scores_name])
    taken = {name for node in cut.graph.node for name in (*node.input, *node.output)}
    clashes = sorted(taken & {"boxes", "scores", "class_logits"})
    if clashes:
        raise nms_cut.NmsCutError(f"internal tensors already named {clashes}; cannot add the output names")

    cut.graph.node.append(helper.make_node("Identity", [boxes_name], ["boxes"]))
    shapes = {"boxes": [batch, anchors, 4]}
    if classes == 1:
        flat = helper.make_tensor("scores_flat_shape", onnx.TensorProto.INT64, [2], [0, -1])
        cut.graph.initializer.append(flat)
        cut.graph.node.append(helper.make_node("Reshape", [scores_name, flat.name], ["scores"]))
        shapes["scores"] = [batch, anchors]
    else:
        cut.graph.node.append(helper.make_node("Identity", [scores_name], ["class_logits"]))
        shapes["class_logits"] = [batch, anchors, classes]
    del cut.graph.output[:]
    cut.graph.output.extend(
        helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape) for name, shape in shapes.items()
    )

    remaining = sorted({node.op_type for node in cut.graph.node} & {"TopK", "NonMaxSuppression"})
    if remaining:
        raise nms_cut.NmsCutError(f"cut graph still contains {remaining}")
    onnx.checker.check_model(cut)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    onnx.save(cut, str(tmp))
    os.replace(tmp, dst)
    return shapes


# The sha256 of the default cut of `make_detector_test_model`. The code from before `score_class`
# recorded these values (decision 0058). The bytes depend on the onnx and protobuf versions
# (onnx 1.23.2 and protobuf 7.36.2 in uv.lock). After a lock bump with no nms_cut change, record the
# values again in a separate commit.
_RECORDED_ONNX_VERSION = "1.23.2"
_RECORDED_DEFAULT_SHA256 = {
    1: "8f8129a0050862b42ca1a8717d898227522c5fa6a73e32cb78bac38ddcf54745",
    3: "0ba7add45b475ca61001bd8b4d5731661b42893b392cfe80c6dfaf2c2631c866",
}


@pytest.mark.parametrize("classes", [1, 3])
def test_default_cut_output_is_byte_stable(tmp_path, classes):
    src = make_detector_test_model(tmp_path / "det.onnx", classes=classes)
    new, old = tmp_path / "new.onnx", tmp_path / "old.onnx"
    assert nms_cut.cut_nms(src, new) == _legacy_cut_nms(src, old)
    assert onnx.load(str(new)) == onnx.load(str(old))
    assert new.read_bytes() == old.read_bytes()

    if onnx.__version__ != _RECORDED_ONNX_VERSION:
        pytest.skip(
            f"the recorded sha256 is for onnx {_RECORDED_ONNX_VERSION}, not {onnx.__version__}: "
            "record the values again"
        )
    assert hashlib.sha256(new.read_bytes()).hexdigest() == _RECORDED_DEFAULT_SHA256[classes]


def test_default_cut_of_mul_scores_graph_matches_legacy(tmp_path):
    src = make_yolox_test_model(tmp_path / "yolox.onnx", classes=3)
    new, old = tmp_path / "new.onnx", tmp_path / "old.onnx"
    assert nms_cut.cut_nms(src, new) == _legacy_cut_nms(src, old)
    assert new.read_bytes() == old.read_bytes()


def test_mul_scores_cut_emits_boxes_and_class_logits(tmp_path):
    src = make_yolox_test_model(tmp_path / "yolox.onnx", classes=3)
    dst = tmp_path / "cut.onnx"
    assert nms_cut.cut_nms(src, dst) == {"boxes": ["batch_size", 64, 4], "class_logits": ["batch_size", 64, 3]}
    model = onnx.load(str(dst))
    assert [o.name for o in model.graph.output] == ["boxes", "class_logits"]
    assert "Mul" in {n.op_type for n in model.graph.node}

    x = np.random.default_rng(2).standard_normal((2, 3, 8, 8)).astype(np.float32)
    boxes, class_logits = _run(dst, x)
    ref_boxes, ref_scores = _reference(src, x)
    np.testing.assert_array_equal(boxes, ref_boxes)
    np.testing.assert_array_equal(class_logits, ref_scores)


def test_score_class_gathers_one_class(tmp_path):
    src = make_yolox_test_model(tmp_path / "yolox.onnx", classes=3)
    dst = tmp_path / "cut.onnx"
    shapes = nms_cut.cut_nms(src, dst, score_class=0, head_classes=3)

    assert shapes == {"boxes": ["batch_size", 64, 4], "scores": ["batch_size", 64]}
    model = onnx.load(str(dst))
    assert [o.name for o in model.graph.output] == ["boxes", "scores"]
    assert not {"TopK", "NonMaxSuppression", "ReduceMax"} & {n.op_type for n in model.graph.node}
    (gather,) = [n for n in model.graph.node if n.op_type == "Gather"]
    assert gather.input[1] == "score_class_index"
    assert helper.get_attribute_value(gather.attribute[0]) == 2
    onnx.checker.check_model(model, full_check=True)

    for batch in (1, 2):
        x = np.random.default_rng(batch).standard_normal((batch, 3, 8, 8)).astype(np.float32)
        boxes, scores = _run(dst, x)
        ref_boxes, ref_scores = _reference(src, x)
        assert scores.shape == (batch, 64)
        np.testing.assert_array_equal(boxes, ref_boxes)
        np.testing.assert_array_equal(scores, ref_scores[..., 0])

    fixed = specialize_batch(dst, tmp_path / "cut_b3.onnx", 3)
    x = np.random.default_rng(3).standard_normal((3, 3, 8, 8)).astype(np.float32)
    _, scores = _run(fixed, x)
    np.testing.assert_array_equal(scores, _reference(src, x)[1][..., 0])


def test_score_class_selects_another_class(tmp_path):
    src = make_yolox_test_model(tmp_path / "yolox.onnx", classes=3)
    dst = tmp_path / "cut.onnx"
    nms_cut.cut_nms(src, dst, score_class=2)
    x = np.random.default_rng(4).standard_normal((2, 3, 8, 8)).astype(np.float32)
    np.testing.assert_array_equal(_run(dst, x)[1], _reference(src, x)[1][..., 2])


def test_score_class_on_single_class_graph_matches_default(tmp_path):
    src = make_detector_test_model(tmp_path / "det.onnx", classes=1)
    default, selected = tmp_path / "default.onnx", tmp_path / "selected.onnx"
    assert nms_cut.cut_nms(src, default) == nms_cut.cut_nms(src, selected, score_class=0, head_classes=1)
    assert selected.read_bytes() == default.read_bytes()


@pytest.mark.parametrize("score_class", [3, -1])
def test_score_class_out_of_range_raises(tmp_path, score_class):
    src = make_yolox_test_model(tmp_path / "yolox.onnx", classes=3)
    with pytest.raises(nms_cut.NmsCutError, match="score_class"):
        nms_cut.cut_nms(src, tmp_path / "cut.onnx", score_class=score_class)
    assert not (tmp_path / "cut.onnx").exists()


def test_score_class_on_single_class_graph_rejects_other_index(tmp_path):
    src = make_detector_test_model(tmp_path / "det.onnx", classes=1)
    with pytest.raises(nms_cut.NmsCutError, match="score_class"):
        nms_cut.cut_nms(src, tmp_path / "cut.onnx", score_class=1)


def test_head_classes_mismatch_raises(tmp_path):
    src = make_yolox_test_model(tmp_path / "yolox.onnx", classes=3)
    with pytest.raises(nms_cut.NmsCutError, match="3 classes, expected 80"):
        nms_cut.cut_nms(src, tmp_path / "cut.onnx", score_class=0, head_classes=80)
    with pytest.raises(nms_cut.NmsCutError, match="3 classes, expected 80"):
        nms_cut.cut_nms(src, tmp_path / "cut.onnx", head_classes=80)
    assert not (tmp_path / "cut.onnx").exists()


def test_score_class_index_name_clash_raises(tmp_path):
    src = make_yolox_test_model(tmp_path / "yolox.onnx", classes=3)
    model = onnx.load(str(src))
    rename = {"cls_scores": "score_class_index"}
    for node in model.graph.node:
        node.input[:] = [rename.get(name, name) for name in node.input]
        node.output[:] = [rename.get(name, name) for name in node.output]
    onnx.save(model, str(src))
    with pytest.raises(nms_cut.NmsCutError, match="score_class_index"):
        nms_cut.cut_nms(src, tmp_path / "cut.onnx", score_class=0)
    # the default path adds no initializer, so it accepts the same graph
    assert nms_cut.cut_nms(src, tmp_path / "default.onnx") == {
        "boxes": ["batch_size", 64, 4],
        "class_logits": ["batch_size", 64, 3],
    }


def test_score_class_version_is_exposed():
    assert nms_cut.SCORE_CLASS_VERSION == "class1"


# --------------------------------------------------------------------------- argmax score (decision Y7JK)

# Four anchors with five classes. Columns 0 to 4 are the class scores, column 5 is the objectness.
_ARGMAX_ROWS = np.array(
    [
        [0.2, 0.1, 0.1, 0.9, 0.1, 0.5],  # class 3 on top: score 0
        [0.8, 0.1, 0.1, 0.3, 0.1, 0.5],  # class 0 on top: cls0 * obj
        [0.6, 0.1, 0.1, 0.6, 0.1, 0.25],  # a tie of class 0 and class 3: the first index (0) wins
        [0.05, 0.04, 0.01, 0.0, 0.0, 0.9],  # class 0 on top with a low score
    ],
    np.float32,
)


def _upstream_score(x, score_class=0):
    """NumPy reference of mmdet YOLOXHead.predict_by_feat: the score of the class when it is the argmax."""
    cls, obj = x[..., :-1], x[..., -1]
    return np.where(np.argmax(cls, axis=-1) == score_class, cls[..., score_class] * obj, np.float32(0))


@pytest.mark.parametrize("opset", [11, 17])
@pytest.mark.parametrize("obj_first", [False, True])
def test_argmax_score_zeroes_an_anchor_whose_top_class_is_another_class(tmp_path, opset, obj_first):
    src = make_class_score_cut_model(tmp_path / "cut.onnx", classes=5, anchors=4, opset=opset, obj_first=obj_first)
    dst = tmp_path / "masked.onnx"
    info = argmax_score.fix_argmax_score(src, dst)
    assert info == {"class_tensor": "cls_scores", "score_class": 0, "classes": 5}

    x = np.stack([_ARGMAX_ROWS, _ARGMAX_ROWS[::-1]])
    before_boxes, before = _run(src, x)
    boxes, scores = _run(dst, x)
    np.testing.assert_array_equal(boxes, before_boxes)
    f = np.float32
    expected = np.array([0.0, f(0.8) * f(0.5), f(0.6) * f(0.25), f(0.05) * f(0.9)], np.float32)
    np.testing.assert_array_equal(scores, np.stack([expected, expected[::-1]]))
    np.testing.assert_array_equal(scores, _upstream_score(x))
    assert before[0, 0] == f(0.2) * f(0.5)  # the cut alone keeps the class-3 anchor
    np.testing.assert_array_equal(scores[0, 1:], before[0, 1:])  # bit for bit where class 0 is on top

    model = onnx.load(str(dst))
    onnx.checker.check_model(model, full_check=True)
    assert [o.name for o in model.graph.output] == ["boxes", "scores"]
    added = {n.name: n for n in model.graph.node if n.name.startswith(argmax_score.PREFIX)}
    names = (argmax_score.ARGMAX_NODE, argmax_score.EQUAL_NODE, argmax_score.WHERE_NODE)
    assert sorted(added) == sorted(names)
    assert [added[name].op_type for name in names] == ["ArgMax", "Equal", "Where"]
    attributes = {a.name: helper.get_attribute_value(a) for a in added[argmax_score.ARGMAX_NODE].attribute}
    expected_attributes = {"axis": 2, "keepdims": 0}
    if opset >= 12:
        expected_attributes["select_last_index"] = 0
    assert attributes == expected_attributes
    assert added[argmax_score.EQUAL_NODE].input[1] == "score_class_index"


def test_argmax_score_keeps_another_score_class(tmp_path):
    src = make_class_score_cut_model(tmp_path / "cut.onnx", classes=5, anchors=4, score_class=3)
    dst = tmp_path / "masked.onnx"
    assert argmax_score.fix_argmax_score(src, dst)["score_class"] == 3
    x = _ARGMAX_ROWS[None]
    scores = _run(dst, x)[1]
    np.testing.assert_array_equal(scores, _upstream_score(x, score_class=3))
    # the tie of anchor 2 goes to class 0, the first index, so class 3 gets 0 there
    assert scores[0].tolist() == [np.float32(0.9) * np.float32(0.5), 0.0, 0.0, 0.0]


def test_argmax_score_matches_the_upstream_formula_at_each_batch_and_in_fp16(tmp_path):
    src = make_class_score_cut_model(tmp_path / "cut.onnx", classes=80, anchors=500)
    dst = tmp_path / "masked.onnx"
    argmax_score.fix_argmax_score(src, dst)
    rng = np.random.default_rng(7)
    x = rng.uniform(0, 1, (3, 500, 81)).astype(np.float32)
    x[..., 0] = x[..., 0] ** 0.02  # class 0 is on top of about half of the anchors
    reference = _upstream_score(x)
    assert 0.2 < (reference == 0).mean() < 0.8
    np.testing.assert_array_equal(_run(dst, x)[1], reference)
    for batch in (1, 2, 3):
        fixed = specialize_batch(dst, tmp_path / f"masked_b{batch}.onnx", batch)
        np.testing.assert_array_equal(_run(fixed, x[:batch])[1], reference[:batch])

    half = export_fp16(tmp_path / "masked_b3.onnx", tmp_path / "masked_b3_fp16.onnx", output_names=["boxes", "scores"])
    scores16 = _run(half, x)[1]
    assert scores16.dtype == np.float32
    # fp16 rounding can make a near tie an exact tie, and the tie goes to class 0
    top16 = np.argmax(x[..., :-1].astype(np.float16), axis=-1)
    np.testing.assert_array_equal(scores16 == 0, top16 != 0)
    np.testing.assert_allclose(scores16[top16 == 0], (x[..., 0] * x[..., -1])[top16 == 0], atol=1e-3)
    assert {n.name for n in onnx.load(str(half)).graph.node} >= {argmax_score.ARGMAX_NODE, argmax_score.WHERE_NODE}


def test_argmax_score_after_the_cut_of_a_yolox_graph(tmp_path):
    src = make_yolox_test_model(tmp_path / "yolox.onnx", classes=80)
    cut, dst = tmp_path / "cut.onnx", tmp_path / "masked.onnx"
    nms_cut.cut_nms(src, cut, score_class=0, head_classes=80)
    assert argmax_score.fix_argmax_score(cut, dst) == {"class_tensor": "cls_scores", "score_class": 0, "classes": 80}

    model = onnx.load(str(src))
    model.graph.output.extend([onnx.ValueInfoProto(name="cls_scores"), onnx.ValueInfoProto(name="obj_scores")])
    reference = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    x = np.random.default_rng(5).standard_normal((2, 3, 8, 8)).astype(np.float32) * 4
    cls, obj = reference.run(["cls_scores", "obj_scores"], {"input": x})
    expected = np.where(np.argmax(cls, -1) == 0, cls[..., 0] * obj, np.float32(0))
    assert 0 < (expected == 0).sum() < expected.size
    np.testing.assert_array_equal(_run(dst, x)[1], expected)


def test_argmax_score_rejects_a_graph_without_the_score_class_gather(tmp_path):
    single = make_detector_test_model(tmp_path / "det.onnx", classes=1)
    nms_cut.cut_nms(single, tmp_path / "single.onnx")  # scores is a Reshape, not a Gather
    with pytest.raises(argmax_score.ArgmaxScoreError, match="not made by a Gather"):
        argmax_score.fix_argmax_score(tmp_path / "single.onnx", tmp_path / "out.onnx")
    multi = make_detector_test_model(tmp_path / "det3.onnx", classes=3)
    nms_cut.cut_nms(multi, tmp_path / "rtmdet.onnx", score_class=0)  # a Gather of a Sigmoid, not of a Mul
    with pytest.raises(argmax_score.ArgmaxScoreError, match="not made by a Mul"):
        argmax_score.fix_argmax_score(tmp_path / "rtmdet.onnx", tmp_path / "out.onnx")
    with pytest.raises(argmax_score.ArgmaxScoreError, match="not a graph output"):
        argmax_score.fix_argmax_score(tmp_path / "rtmdet.onnx", tmp_path / "out.onnx", scores="dets")
    assert not (tmp_path / "out.onnx").exists()


def test_argmax_score_rejects_a_mul_without_an_objectness_column(tmp_path):
    src = make_class_score_cut_model(tmp_path / "cut.onnx", classes=5, anchors=4)
    model = onnx.load(str(src))
    for node in model.graph.node:
        if node.op_type == "Mul":
            node.input[:] = ["cls_scores", "cls_scores"]
    onnx.save(model, str(src))
    with pytest.raises(argmax_score.ArgmaxScoreError, match=r"\[N, A, C\] and \[N, A, 1\]"):
        argmax_score.fix_argmax_score(src, tmp_path / "out.onnx")


def test_argmax_score_rejects_a_name_clash(tmp_path):
    src = make_class_score_cut_model(tmp_path / "cut.onnx", classes=5, anchors=4)
    model = onnx.load(str(src))
    for node in model.graph.node:
        node.input[:] = [argmax_score.CLASS_SCORE if name == "head_bboxes" else name for name in node.input]
        node.output[:] = [argmax_score.CLASS_SCORE if name == "head_bboxes" else name for name in node.output]
    onnx.save(model, str(src))
    with pytest.raises(argmax_score.ArgmaxScoreError, match="already has the names"):
        argmax_score.fix_argmax_score(src, tmp_path / "out.onnx")


def test_argmax_score_version_is_exposed():
    assert argmax_score.ARGMAX_SCORE_VERSION == "argmax1"
