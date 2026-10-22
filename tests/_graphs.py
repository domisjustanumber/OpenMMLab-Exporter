"""Synthetic ONNX graphs shared by tests."""

from pathlib import Path

import onnx
from onnx import helper


def make_detector_test_model(path: Path, classes: int, anchors_side: int = 8, batch_dim="batch_size") -> Path:
    """Tiny graph with mmdeploy's RTMDet NMS-tail structure.

    A conv head yields per-anchor ``head_bboxes`` [N, A, 4] and sigmoid ``head_scores`` [N, A, C],
    named apart from the cut's output names as mmdeploy's numbered tensors are; then, as in
    mmdeploy's multiclass_nms: ReduceMax over classes -> TopK (pre_top_k) -> NonMaxSuppression on
    the boxes and transposed scores. Outputs ``dets`` (TopK values) and ``labels`` (NMS indices).
    """
    side = anchors_side
    anchors = side * side
    channels = 4 + classes
    weight = helper.make_tensor(
        "w", onnx.TensorProto.FLOAT, [channels, 3, 1, 1],
        [0.1 * ((i % 5) - 2) for i in range(channels * 3)],
    )
    consts = [
        helper.make_tensor("flat", onnx.TensorProto.INT64, [3], [0, channels, anchors]),
        helper.make_tensor("s0", onnx.TensorProto.INT64, [1], [0]),
        helper.make_tensor("s4", onnx.TensorProto.INT64, [1], [4]),
        helper.make_tensor("send", onnx.TensorProto.INT64, [1], [channels]),
        helper.make_tensor("axis2", onnx.TensorProto.INT64, [1], [2]),
        helper.make_tensor("k", onnx.TensorProto.INT64, [1], [anchors // 2]),
        helper.make_tensor("max_out", onnx.TensorProto.INT64, [1], [200]),
        helper.make_tensor("iou", onnx.TensorProto.FLOAT, [1], [1.0]),
        helper.make_tensor("score_thr", onnx.TensorProto.FLOAT, [1], [0.0]),
    ]
    nodes = [
        helper.make_node("Conv", ["input", "w"], ["feat"]),
        helper.make_node("Reshape", ["feat", "flat"], ["feat_flat"]),
        helper.make_node("Transpose", ["feat_flat"], ["rows"], perm=[0, 2, 1]),
        helper.make_node("Slice", ["rows", "s0", "s4", "axis2"], ["head_bboxes"]),
        helper.make_node("Slice", ["rows", "s4", "send", "axis2"], ["head_logits"]),
        helper.make_node("Sigmoid", ["head_logits"], ["head_scores"]),
        helper.make_node("ReduceMax", ["head_scores"], ["max_scores"], axes=[2], keepdims=0),
        helper.make_node("TopK", ["max_scores", "k"], ["dets", "topk_idx"]),
        helper.make_node("Transpose", ["head_scores"], ["scores_t"], perm=[0, 2, 1]),
        helper.make_node("NonMaxSuppression", ["head_bboxes", "scores_t", "max_out", "iou", "score_thr"], ["labels"]),
    ]
    graph = helper.make_graph(
        nodes, "mmdeploy_like",
        [helper.make_tensor_value_info("input", onnx.TensorProto.FLOAT, [batch_dim, 3, side, side])],
        [
            helper.make_tensor_value_info("dets", onnx.TensorProto.FLOAT, None),
            helper.make_tensor_value_info("labels", onnx.TensorProto.INT64, None),
        ],
        [weight, *consts],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    onnx.save(model, str(path))
    return path


def det_graph(
    path, batch="N", h=320, w=320, classes=80, box_coordinates=4, score_rows=None
):
    """NMS-free detector outputs as onnx_convert.nms_cut writes them."""
    anchors = sum((h // s) * (w // s) for s in (8, 16, 32))
    inputs = [helper.make_tensor_value_info("input", onnx.TensorProto.FLOAT, [batch, 3, h, w])]
    second = "scores" if classes == 1 else "class_logits"
    second_shape = [batch, score_rows or anchors] if classes == 1 else [batch, anchors, classes]
    outputs = [
        helper.make_tensor_value_info("boxes", onnx.TensorProto.FLOAT, [batch, anchors, box_coordinates]),
        helper.make_tensor_value_info(second, onnx.TensorProto.FLOAT, second_shape),
    ]
    nodes = [
        helper.make_node("ConstantOfShape", [], ["boxes"], value=helper.make_tensor("v", onnx.TensorProto.FLOAT, [1], [0.0])),
        helper.make_node("ConstantOfShape", [], [second], value=helper.make_tensor("v", onnx.TensorProto.FLOAT, [1], [0.0])),
    ]
    graph = helper.make_graph(nodes, "det", inputs, outputs)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    onnx.save(model, str(path))
    return path


def bottom_up_pose_graph(path, batch="N", keypoint_count=17, include_keypoints=True):
    """RTMO's in-graph-NMS `dets` + `keypoints` layout."""
    inputs = [helper.make_tensor_value_info("input", onnx.TensorProto.FLOAT, [batch, 3, 640, 640])]
    outputs = [
        helper.make_tensor_value_info("dets", onnx.TensorProto.FLOAT, [batch, "Q", 5]),
    ]
    if include_keypoints:
        outputs.append(
            helper.make_tensor_value_info(
                "keypoints", onnx.TensorProto.FLOAT, [batch, "Q", keypoint_count, 3]
            )
        )
    nodes = [
        helper.make_node("ConstantOfShape", [], [output.name],
                         value=helper.make_tensor("v", onnx.TensorProto.FLOAT, [1], [0.0]))
        for output in outputs
    ]
    graph = helper.make_graph(nodes, "bottom_up_pose", inputs, outputs)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    onnx.save(model, str(path))
    return path
