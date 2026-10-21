"""Sidecar ``decode.selection: nms`` for a ``boxes`` + ``scores`` layout.

A small ONNX graph runs the NMS with the standard ``NonMaxSuppression`` operator.
The graph runs on the provider of the pass (CPU or CUDA). The thresholds are graph inputs,
so one session serves every run-time threshold. Unprojection and clamping use numpy.

The decode rules (decisions 0009 and 0018):

1. Candidates are the (row, class) pairs with ``score > score_threshold``.
2. Per-class hard NMS suppresses IoU > ``iou_threshold``. The boxes are unclamped and in
   model-input pixels. The IoU has no "+1" pixel area.
3. Keep the top ``post_nms_top_k`` survivors by score.
4. Unproject with the letterbox scale and padding.
5. Clamp to the source image.

Run-time threshold: the decoder filters at ``max(nms.score_threshold, confidence threshold)``
before the NMS. This equals the spec order (NMS, then the final confidence filter).
A lower score can never suppress a higher score. Dropping candidates below the final
threshold first cannot change which boxes survive above it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import onnx
from numpy.typing import NDArray
from onnx import helper

from .session import create_session

_OPSET = 13


def build_nms_decode_model(score_rank: int) -> bytes:
    """Build the decode graph for ``boxes [B, Q, 4]`` and scores of rank 2 or 3.

    Scores are ``[B, Q]`` (rank 2, one class) or ``[B, Q, C]`` (rank 3).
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
    """Run a sidecar's ``selection: nms`` decode for a batch of letterboxed images.

    Args:
        decode: the sidecar ``decode`` block.
        score_rank: 2 for ``scores [B, Q]`` (person-only), 3 for ``[B, Q, C]``.
        confidence_threshold: run-time threshold. ``None`` uses the sidecar default.
        provider: provider key of the pass (``cpu`` or ``cuda``).
        device_id: CUDA device index.
        ort_module: injected onnxruntime module for tests.
    """

    def __init__(
        self,
        decode: Mapping[str, Any],
        *,
        score_rank: int = 2,
        confidence_threshold: float | None = None,
        provider: str = "cpu",
        device_id: int = 0,
        ort_module: Any | None = None,
    ) -> None:
        if decode.get("selection") != "nms":
            raise ValueError(f"NmsDecoder needs decode.selection: nms, got {decode.get('selection')!r}")
        if decode.get("box_format", "xyxy") != "xyxy" or decode.get("box_scale", "pixel") != "pixel":
            raise ValueError("only xyxy boxes in model-input pixels are supported")
        if decode.get("score_activation", "none") != "none":
            raise ValueError("only score_activation: none is supported")
        nms = decode["nms"]
        if nms.get("class_agnostic", False):
            raise ValueError("only class-wise NMS is supported")
        default = decode.get("confidence_threshold_default", 0.7)
        self.confidence_threshold = float(default if confidence_threshold is None else confidence_threshold)
        self.score_threshold = max(float(nms["score_threshold"]), self.confidence_threshold)
        self.top_k = nms.get("post_nms_top_k")
        self.clamp = bool(decode.get("clamp_boxes", True))
        self.output_names = [
            decode["boxes_output"],
            decode.get("class_logits_output") or decode["scores_output"],
        ]
        self._feeds = {
            "iou_threshold": np.array([nms["iou_threshold"]], np.float32),
            "score_threshold": np.array([self.score_threshold], np.float32),
            "max_per_class": np.array([self.top_k or 2**31 - 1], np.int64),
        }
        self.bundle = create_session(
            build_nms_decode_model(score_rank),
            provider=provider,
            device_id=device_id,
            ort_module=ort_module,
            run_first_inference=False,
        )
        self.session = self.bundle.session

    def __call__(
        self,
        boxes: NDArray[np.float32],
        scores: NDArray[np.float32],
        metas: Sequence[Sequence[int]],
    ) -> list[tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.int64]]]:
        """Decode a batch.

        Args:
            boxes: ``[B, Q, 4]`` xyxy in model-input pixels.
            scores: ``[B, Q]`` or ``[B, Q, C]``.
            metas: per image ``(left, top, new_w, new_h, src_w, src_h)``
                (a :class:`~onnx_runtime.preprocess.LetterboxMeta`).

        Returns:
            Per image ``(boxes_src [k, 4], scores [k], classes [k])``, highest score first.
        """
        selected, det_boxes, det_scores = self.session.run(
            None, {"boxes": boxes, "scores": scores, **self._feeds}
        )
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


__all__ = ["NmsDecoder", "build_nms_decode_model"]
