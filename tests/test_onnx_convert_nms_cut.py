import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import helper

from onnx_convert import nms_cut
from tests._graphs import make_detector_test_model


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
