"""Sidecar `decode.selection: nms` with onnxruntime's standard `NonMaxSuppression` operator.

The decode a sidecar consumer such as skellytracker runs (skellytracker plan
`plans/sidecar-nms-decode-onnxruntime.md`): a small ONNX graph, built from the sidecar's
`decode` block, runs the NMS in onnxruntime on any execution provider; unprojection and clamping
are numpy. The exporter uses it to time detectors end to end (exporter.benchmark).

`NonMaxSuppression` suppresses per class when IoU > `iou_threshold` and drops candidates with
score <= `score_threshold`, with no "+1" pixel area: the spec's `selection: nms` rule.

Run-time threshold: `NmsDecoder` filters at max(nms.score_threshold, confidence threshold)
before NMS. That is exactly equivalent to the spec's order (NMS, then the final confidence
filter): a lower-scoring box can never suppress a higher-scoring one, so dropping candidates
below the final threshold first cannot change which boxes survive above it.
"""

from __future__ import annotations

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper

_OPSET = 13


def build_nms_decode_model(score_rank: int) -> bytes:
    """Decode graph for `boxes [B, Q, 4]` + scores `[B, Q]` (rank 2) or `[B, Q, C]` (rank 3).

    Inputs: boxes, scores, iou_threshold [1], score_threshold [1], max_per_class int64 [1].
    Outputs: selected [K, 3] int64 (batch, class, row), det_boxes [K, 4], det_scores [K].
    """
    if score_rank not in (2, 3):
        raise ValueError(f"scores must be rank 2 or 3, got {score_rank}")
    score_dims = ["B", "Q"] if score_rank == 2 else ["B", "Q", "C"]
    inputs = [
        helper.make_tensor_value_info("boxes", onnx.TensorProto.FLOAT, ["B", "Q", 4]),
        helper.make_tensor_value_info("scores", onnx.TensorProto.FLOAT, score_dims),
        helper.make_tensor_value_info("iou_threshold", onnx.TensorProto.FLOAT, [1]),
        helper.make_tensor_value_info("score_threshold", onnx.TensorProto.FLOAT, [1]),
        helper.make_tensor_value_info("max_per_class", onnx.TensorProto.INT64, [1]),
    ]
    initializers = [
        helper.make_tensor("axis_class", onnx.TensorProto.INT64, [1], [1]),
        helper.make_tensor("cols_batch_row", onnx.TensorProto.INT64, [2], [0, 2]),
    ]
    if score_rank == 2:
        to_bcq = helper.make_node("Unsqueeze", ["scores", "axis_class"], ["scores_bcq"])
    else:
        to_bcq = helper.make_node("Transpose", ["scores"], ["scores_bcq"], perm=[0, 2, 1])
    nodes = [
        to_bcq,
        helper.make_node(
            "NonMaxSuppression",
            ["boxes", "scores_bcq", "max_per_class", "iou_threshold", "score_threshold"],
            ["selected"],
            center_point_box=0,  # xyxy corners
        ),
        helper.make_node("GatherND", ["scores_bcq", "selected"], ["det_scores"]),
        helper.make_node("Gather", ["selected", "cols_batch_row"], ["batch_row"], axis=1),
        helper.make_node("GatherND", ["boxes", "batch_row"], ["det_boxes"]),
    ]
    outputs = [
        helper.make_tensor_value_info("selected", onnx.TensorProto.INT64, ["K", 3]),
        helper.make_tensor_value_info("det_boxes", onnx.TensorProto.FLOAT, ["K", 4]),
        helper.make_tensor_value_info("det_scores", onnx.TensorProto.FLOAT, ["K"]),
    ]
    graph = helper.make_graph(nodes, "sidecar_nms_decode", inputs, outputs, initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", _OPSET)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    return model.SerializeToString()


class NmsDecoder:
    """Run a sidecar's `selection: nms` decode for a batch of letterboxed images."""

    def __init__(self, decode: dict, *, score_rank: int, confidence_threshold: float | None = None,
                 providers: list | None = None):
        if decode.get("selection") != "nms":
            raise ValueError(f"NmsDecoder needs decode.selection: nms, got {decode.get('selection')!r}")
        if decode.get("box_format", "xyxy") != "xyxy" or decode.get("box_scale", "pixel") != "pixel":
            raise ValueError("only xyxy boxes in model-input pixels are supported")
        if decode.get("score_activation", "none") != "none":
            raise ValueError("only score_activation: none is supported")
        if decode["nms"].get("class_agnostic", False):
            raise ValueError("only class-wise NMS is supported")
        nms = decode["nms"]
        conf = decode.get("confidence_threshold_default", 0.7) if confidence_threshold is None else confidence_threshold
        self.confidence_threshold = float(conf)
        self.score_threshold = max(float(nms["score_threshold"]), self.confidence_threshold)
        self.top_k = nms.get("post_nms_top_k")
        self.clamp = decode.get("clamp_boxes", True)
        self.output_names = [
            decode["boxes_output"],
            decode.get("class_logits_output") or decode["scores_output"],
        ]
        self._feeds = {
            "iou_threshold": np.array([nms["iou_threshold"]], np.float32),
            "score_threshold": np.array([self.score_threshold], np.float32),
            "max_per_class": np.array([self.top_k or 2**31 - 1], np.int64),
        }
        self.session = ort.InferenceSession(
            build_nms_decode_model(score_rank), providers=providers or ["CPUExecutionProvider"]
        )

    def __call__(self, boxes: np.ndarray, scores: np.ndarray, metas: list[tuple]) -> list[tuple]:
        """boxes [B, Q, 4], scores [B, Q(, C)]; metas[b] = (left, top, n_w, n_h, src_w, src_h).

        Returns per image (boxes_src [k, 4], scores [k], classes [k]), highest score first.
        """
        selected, det_boxes, det_scores = self.session.run(
            None, {"boxes": boxes, "scores": scores, **self._feeds}
        )
        results = []
        for b, (left, top, n_w, n_h, src_w, src_h) in enumerate(metas):
            mine = np.flatnonzero(selected[:, 0] == b)
            order = mine[np.argsort(-det_scores[mine], kind="stable")]
            if self.top_k:
                order = order[: self.top_k]
            out = det_boxes[order].copy()
            out[:, 0::2] = (out[:, 0::2] - left) * (src_w / n_w)
            out[:, 1::2] = (out[:, 1::2] - top) * (src_h / n_h)
            if self.clamp:
                out[:, 0::2] = out[:, 0::2].clip(0, src_w)
                out[:, 1::2] = out[:, 1::2].clip(0, src_h)
            results.append((out, det_scores[order], selected[order, 1]))
        return results
