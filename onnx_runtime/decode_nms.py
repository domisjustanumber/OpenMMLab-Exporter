"""Sidecar ``object.decode.selection: nms`` (``post.object.selection.nms`` and ``post.object.decode``).

This module uses ASD-STE100 Simplified Technical English.

A small ONNX graph runs the NMS with the standard ``NonMaxSuppression`` operator.
The graph runs on the provider of the pass (CPU or CUDA). The thresholds are graph inputs,
so one session serves every run-time threshold. The class mapping, the box conversion, the
unprojection, the clamp and the size filter use NumPy.

The decoder reads three input layouts:

- ``boxes [B, Q, 4]`` and ``scores [B, Q]``. There is no class source.
- ``boxes [B, Q, 4]`` and class scores ``[B, Q, C]``. The class axis is the class source. Each
  (row, class) pair is a candidate. The spec gives ``scores`` as ``[B, Q]`` only. This layout is an
  extension of the host.
- A ``detections [B, Q, F]`` tensor with its ``fields``. ``fields[0:4]`` hold the box. The score is
  the column ``score_field`` or a ``scores [B, Q]`` tensor (``scores_output``). The column
  ``class_field``, when present, is the class source.

The decode steps (the order of the spec, ADR-17KN of skellytracker):

1. Candidates have ``score > nms.score_threshold`` (strict).
2. Convert the boxes from ``box_format`` (``xyxy``, ``xywh`` or ``cxcywh``) to ``xyxy``. Apply
   ``box_space`` (``pixel``, ``normalized_01`` or ``normalized_11``) to get model-input pixels.
3. The class of a candidate is its model class index: the ``class_field`` value (rounded to the
   nearest integer, a tie to the even integer), or the class axis of ``[B, Q, C]`` scores. A
   candidate with no class source has the class index 0. Drop each candidate with an index outside
   ``[0, C)``, with a gap (``object.classes[index]`` is ``null``), or with a class name that is not
   in ``keep_classes`` when ``keep_classes`` is present. ``C`` is the length of ``object.classes``.
   These drops come before the NMS.
4. Hard NMS suppresses IoU > ``nms.iou_threshold``, for each class, or over all classes when
   ``nms.class_agnostic`` is true. The boxes are unclamped and in model-input pixels. The IoU has
   no "+1" pixel area.
5. Sort the survivors by descending score. A tie goes to the lower row index, then to the lower
   class index. Keep the first ``nms.post_nms_top_k`` survivors.
6. Unproject the boxes for the resize method of the image (:mod:`onnx_runtime.unprojection`).
   When ``clamp_boxes`` is true (the default), clamp each x to ``[0, src_w]`` and each y to
   ``[0, src_h]``. When ``min_box_size`` is present, keep a box only when
   ``x2 - x1 > min_box_size`` and ``y2 - y1 > min_box_size``, in source pixels, after the clamp.
7. Keep the detections with ``score > min_score`` (the confidence threshold).

Run-time threshold: the decoder filters at ``max(nms.score_threshold, confidence threshold)``
before the NMS. This equals the spec order (step 7 last). A lower score can never suppress a
higher score. ``post_nms_top_k`` keeps the highest scores first, so a candidate below the final
threshold cannot take the place of a candidate above it. The size filter looks at one box only.

The rtmdet-person decode block (``boxes``, ``scores [B, A]``, one class, no ``min_box_size``)
gives the same result as the decoder before these steps were added, bit for bit. Its class index 0
is the class that the scorer maps to COCO category 1.

The decoder refuses the keys that the sidecar vocabulary removed or renamed (skellytracker
ADR-88WQ): ``box_scale``, ``confidence_threshold_default``, ``class_id_base``, ``class_id_map``,
``is_person_only`` and ``person_class_id``.

Behaviour change for class scores ``[B, Q, C]`` only: the tie order of step 5 (row, then class)
replaces the class-first order of the ONNX output. When equal scores meet at the
``post_nms_top_k`` limit, the order changes which detections stay, not only their order
(ADR-H1EF). No family decodes ``[B, Q, C]`` scores.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

import numpy as np
import onnx
from numpy.typing import NDArray
from onnx import helper

from . import unprojection
from .preprocess import AffineCropMeta, LetterboxMeta
from .session import create_session

_OPSET = 13

BOX_FORMATS: tuple[str, ...] = ("xyxy", "xywh", "cxcywh")
BOX_SPACES: tuple[str, ...] = ("pixel", "normalized_01", "normalized_11")
REMOVED_KEYS: tuple[str, ...] = (
    "box_scale", "confidence_threshold_default", "class_id_base", "class_id_map", "is_person_only", "person_class_id",
)
"""The decode keys that skellytracker ADR-88WQ removed or renamed. The decoder refuses each of them."""

_GEOMETRIES = (
    LetterboxMeta,
    unprojection.StretchMeta,
    unprojection.FitMeta,
    unprojection.NoResizeMeta,
    AffineCropMeta,
)
_DROPPED = np.float32(-np.inf)
"""The score of a candidate that the class filter drops. No ``score_threshold`` keeps it."""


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


class NmsDetections(NamedTuple):
    """The detections of one image, highest score first.

    ``boxes`` are xyxy in source pixels, or in model-input pixels for an image without a geometry.
    ``class_indices`` are the model class indexes. ``rows`` are the input row indexes of the detections.
    """

    boxes: NDArray[Any]
    scores: NDArray[np.float32]
    class_indices: NDArray[np.int64]
    rows: NDArray[np.int64]


def convert_boxes(
    boxes: NDArray[Any],
    box_format: str = "xyxy",
    box_space: str = "pixel",
    input_hw: Sequence[int] | None = None,
) -> NDArray[Any]:
    """Convert ``(..., 4)`` boxes from ``box_format`` and ``box_space`` to xyxy model-input pixels.

    This is shared step 2 (box conversion) of the detection decode. ``xywh`` is the top-left corner
    and the size. ``cxcywh`` is the centre and the size. ``input_hw`` is ``[height, width]`` of the
    model input. A normalized space needs it. For ``xyxy`` and ``pixel``, the function returns the
    input array unchanged.
    """
    if box_format not in BOX_FORMATS:
        raise ValueError(f"unsupported box_format: {box_format!r}")
    if box_space not in BOX_SPACES:
        raise ValueError(f"unsupported box_space: {box_space!r}")
    if box_format == "xyxy" and box_space == "pixel":
        return boxes
    out = np.array(boxes, dtype=boxes.dtype if boxes.dtype in (np.float32, np.float64) else np.float64)
    a, b, c, d = (out[..., i].copy() for i in range(4))
    if box_format == "xywh":
        out[..., 2], out[..., 3] = a + c, b + d
    elif box_format == "cxcywh":
        half_w, half_h = c * out.dtype.type(0.5), d * out.dtype.type(0.5)
        out[..., 0], out[..., 1] = a - half_w, b - half_h
        out[..., 2], out[..., 3] = a + half_w, b + half_h
    if box_space != "pixel":
        if input_hw is None:
            raise ValueError(f"box_space {box_space!r} needs input_hw, the model input size")
        out = unprojection.boxes_to_model_pixels(out, box_space, input_hw)
    return out


def _class_filter(classes: Sequence[Any] | None, keep_classes: Sequence[Any] | None) -> NDArray[np.bool_]:
    """Return one flag for each class index: True when the class filter keeps the class (shared step 1).

    ``classes`` is ``object.classes``, resolved. ``None`` gives one class with no name: a host
    decode block of a model with no class source. ``null`` marks a gap. ``keep_classes`` names the
    kept classes. When it is absent, the filter drops only the gaps.
    """
    if classes is None:
        if keep_classes is not None:
            raise ValueError("keep_classes needs object.classes")
        return np.ones(1, np.bool_)
    if isinstance(classes, (str, Mapping)):
        raise ValueError("object.classes must be a resolved list of names, not a $ref")
    names = list(classes)
    if not names:
        raise ValueError("object.classes must have at least one item")
    if keep_classes is None:
        return np.array([name is not None for name in names], np.bool_)
    if isinstance(keep_classes, (str, Mapping)):
        raise ValueError("keep_classes must be a list of class names")
    wanted = set(keep_classes)
    unknown = sorted(str(name) for name in wanted - {name for name in names if name is not None})
    if unknown:
        raise ValueError(f"keep_classes names classes that are not in object.classes: {unknown}")
    return np.array([name is not None and name in wanted for name in names], np.bool_)


class NmsDecoder:
    """Run a sidecar's ``selection: nms`` decode for a batch of images.

    Args:
        decode: the sidecar ``object.decode`` block.
        score_rank: 2 for ``scores [B, Q]``, 3 for class scores ``[B, Q, C]``. A ``fields`` layout
            ignores it.
        fields: the ``fields`` of a ``detections [B, Q, F]`` primary output. ``None`` reads the
            ``boxes [B, Q, 4]`` layout.
        classes: the sidecar ``object.classes``, resolved. ``None`` gives one class with no name.
        input_hw: ``[height, width]`` of the model input. A normalized ``box_space`` needs it
            when the geometry of the image does not give it.
        confidence_threshold: run-time threshold. ``None`` uses the sidecar ``min_score``.
        provider: provider key of the pass (``cpu`` or ``cuda``).
        device_id: CUDA device index.
        ort_module: injected onnxruntime module for tests.
    """

    def __init__(
        self,
        decode: Mapping[str, Any],
        *,
        score_rank: int = 2,
        fields: Sequence[str] | None = None,
        classes: Sequence[Any] | None = None,
        input_hw: Sequence[int] | None = None,
        confidence_threshold: float | None = None,
        provider: str = "cpu",
        device_id: int = 0,
        ort_module: Any | None = None,
    ) -> None:
        if decode.get("selection") != "nms":
            raise ValueError(f"NmsDecoder needs decode.selection: nms, got {decode.get('selection')!r}")
        removed = [key for key in REMOVED_KEYS if key in decode]
        if removed:
            raise ValueError(f"the decode block has keys that the spec removed or renamed (ADR-88WQ): {removed}")
        self.box_format = str(decode.get("box_format", "xyxy"))
        self.box_space = str(decode.get("box_space", "pixel"))
        if self.box_format not in BOX_FORMATS:
            raise ValueError(f"box_format must be one of {BOX_FORMATS}, got {self.box_format!r}")
        if self.box_space not in BOX_SPACES:
            raise ValueError(f"box_space must be one of {BOX_SPACES}, got {self.box_space!r}")
        if decode.get("score_activation", "none") != "none":
            raise ValueError("only score_activation: none is supported")
        nms = decode["nms"]
        self.class_agnostic = bool(nms.get("class_agnostic", False))
        default = decode.get("min_score", 0.7)
        self.confidence_threshold = float(default if confidence_threshold is None else confidence_threshold)
        self.score_threshold = max(float(nms["score_threshold"]), self.confidence_threshold)
        self.top_k = nms.get("post_nms_top_k")
        self.clamp = bool(decode.get("clamp_boxes", True))
        min_box_size = decode.get("min_box_size")
        if min_box_size is not None and not float(min_box_size) >= 0:
            raise ValueError(f"min_box_size must be a non-negative number, got {min_box_size!r}")
        self.min_box_size = None if min_box_size is None else float(min_box_size)
        self.class_kept = _class_filter(classes, decode.get("keep_classes"))
        self.class_count = int(self.class_kept.size)
        self.input_hw = None if input_hw is None else tuple(int(value) for value in input_hw)

        self.fields = None if fields is None else [str(name) for name in fields]
        self.score_column: int | None = None
        self.class_column: int | None = None
        if self.fields is not None:
            if len(self.fields) < 4:
                raise ValueError("a detections layout needs fields[0:4] for the box")
            score_field, class_field = decode.get("score_field"), decode.get("class_field")
            if score_field is not None:
                # fields[0:4] hold the box, so a score column needs a fifth field. A scores_output
                # tensor needs no fifth field (V-post.object.decode-3).
                if len(self.fields) < 5:
                    raise ValueError("score_field needs a fifth field after the box fields[0:4]")
                if score_field not in self.fields:
                    raise ValueError(f"score_field {score_field!r} is not in fields")
                self.score_column = self.fields.index(score_field)
            elif not decode.get("scores_output"):
                raise ValueError("a detections layout needs score_field or scores_output")
            if class_field is not None:
                if class_field not in self.fields:
                    raise ValueError(f"class_field {class_field!r} is not in fields")
                self.class_column = self.fields.index(class_field)
            self.class_axis = False
        else:
            if score_rank not in (2, 3):
                raise ValueError(f"scores must be rank 2 or 3, got {score_rank}")
            self.class_axis = score_rank == 3
        self.has_class_source = self.class_axis or self.class_column is not None
        # A per-class NMS over a class source needs the [B, Q, C] graph. All other cases use [B, Q].
        self.graph_rank = 3 if self.has_class_source and not self.class_agnostic else 2

        names = [decode.get("boxes_output"), decode.get("class_logits_output") or decode.get("scores_output")]
        self.output_names = [str(name) for name in names if name]
        self._feeds = {
            "iou_threshold": np.array([nms["iou_threshold"]], np.float32),
            "score_threshold": np.array([self.score_threshold], np.float32),
            "max_per_class": np.array([self.top_k or 2**31 - 1], np.int64),
        }
        self.bundle = create_session(
            build_nms_decode_model(self.graph_rank),
            provider=provider,
            device_id=device_id,
            ort_module=ort_module,
            run_first_inference=False,
        )
        self.session = self.bundle.session

    # -- class filter (shared step 1) ----------------------------------------------------------

    def map_classes(self, indexes: NDArray[Any]) -> NDArray[np.int64]:
        """Return the class index of each candidate, or ``-1`` for a candidate that the filter drops.

        The filter drops an index outside ``[0, C)``, a gap and a class that ``keep_classes`` does not
        name.
        """
        index = np.asarray(indexes, np.int64)
        inside = (index >= 0) & (index < self.class_count)
        kept = inside & self.class_kept[np.clip(index, 0, self.class_count - 1)]
        return np.where(kept, index, -1).astype(np.int64)

    # -- decode ---------------------------------------------------------------------------------

    def _input_hw(self, metas: Sequence[Any]) -> tuple[int, int] | None:
        if self.input_hw is not None:
            return self.input_hw
        for meta in metas:
            geometry = _geometry(meta)
            if geometry is not None:
                known = unprojection.model_input_hw(geometry)
                if known is not None:
                    return known
        return None

    def _candidates(
        self, boxes: NDArray[Any], scores: NDArray[Any] | None, metas: Sequence[Any]
    ) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.int64] | None, NDArray[np.int64] | None]:
        """Return the graph boxes, the graph scores, the class id of each graph class and of each row.

        The third value maps the class axis of a rank-3 graph to class ids. The fourth value holds
        the class id of each ``[B, Q]`` row (a class-agnostic NMS over a class source).
        """
        if self.fields is not None:
            rows = np.asarray(boxes)
            if rows.ndim != 3 or rows.shape[-1] < len(self.fields):
                raise ValueError(f"detections must be [B, Q, {len(self.fields)}], got {rows.shape}")
            box_part = rows[..., 0:4]
            if self.score_column is not None:
                row_scores = rows[..., self.score_column]
            elif scores is None:
                raise ValueError("the decode block names scores_output: give the scores tensor")
            else:
                row_scores = np.asarray(scores)
            if self.class_column is not None:
                # np.rint rounds a tie to the even integer (shared step 1).
                row_class = self.map_classes(np.rint(rows[..., self.class_column]))
            else:
                row_class = None
        else:
            if scores is None:
                raise ValueError("a boxes layout needs a scores tensor")
            box_part, row_scores, row_class = np.asarray(boxes), np.asarray(scores), None
        box_part = convert_boxes(box_part, self.box_format, self.box_space, self._input_hw(metas))
        box_part = np.ascontiguousarray(box_part, dtype=np.float32)
        row_scores = np.ascontiguousarray(row_scores, dtype=np.float32)

        if self.class_axis:  # [B, Q, C] class scores
            if row_scores.ndim != 3:
                raise ValueError(f"class scores must be [B, Q, C], got {row_scores.shape}")
            classes = row_scores.shape[2]
            if self.class_count != classes:
                raise ValueError(f"object.classes has {self.class_count} names for {classes} score classes")
            column_class = self.map_classes(np.arange(classes))
            if np.any(column_class < 0):
                row_scores = np.where(column_class >= 0, row_scores, _DROPPED).astype(np.float32)
            if not self.class_agnostic:
                return box_part, row_scores, column_class, None
            # Class-agnostic: each (row, class) pair is one candidate row, at index row * C + class.
            batch, rows_count = row_scores.shape[:2]
            pair_boxes = np.repeat(box_part, classes, axis=1)
            pair_scores = np.ascontiguousarray(row_scores.reshape(batch, rows_count * classes))
            return pair_boxes, pair_scores, column_class, None

        if row_scores.ndim != 2:
            raise ValueError(f"scores must be [B, Q], got {row_scores.shape}")
        if row_class is None:  # no class source: the class index 0 (V-post.object.decode-9)
            if not self.class_kept[0]:
                row_scores = np.full_like(row_scores, _DROPPED)
            return box_part, row_scores, np.array([0], np.int64), None
        masked = np.where(row_class >= 0, row_scores, _DROPPED).astype(np.float32)
        if self.class_agnostic:
            return box_part, masked, None, row_class
        kept = np.unique(row_class[row_class >= 0])
        per_class = np.where(row_class[..., None] == kept, masked[..., None], _DROPPED).astype(np.float32)
        return box_part, np.ascontiguousarray(per_class), kept.astype(np.int64), None

    def decode(
        self,
        boxes: NDArray[Any],
        scores: NDArray[Any] | None,
        metas: Sequence[Any] | None,
    ) -> list[NmsDetections]:
        """Decode a batch and return the detections of each image with their input rows.

        Args:
            boxes: ``[B, Q, 4]`` boxes in ``box_format`` and ``box_space``, or the
                ``detections [B, Q, F]`` tensor of a ``fields`` layout.
            scores: ``[B, Q]`` or ``[B, Q, C]``. ``None`` for a ``fields`` layout with
                ``score_field``.
            metas: one geometry for each image: a
                :class:`~onnx_runtime.preprocess.LetterboxMeta` or its 6-tuple
                ``(left, top, new_w, new_h, src_w, src_h)``, or a geometry of
                :mod:`onnx_runtime.unprojection`. ``None`` for an image stops before the
                unprojection, the clamp and the size filter. Its boxes stay in model-input pixels.
                ``None`` for the batch is ``None`` for each image.
        """
        batch = int(np.shape(boxes)[0])
        metas = [None] * batch if metas is None else list(metas)
        graph_boxes, graph_scores, class_of_axis, class_of_row = self._candidates(boxes, scores, metas)
        width = class_of_axis.size if self.class_axis else 1  # C: the pairs of one row in a flat graph
        if graph_scores.size == 0:  # no row, or a per-class graph with no class left
            selected = np.zeros((0, 3), np.int64)
            det_boxes = np.zeros((0, 4), np.float32)
            det_scores = np.zeros((0,), np.float32)
        else:
            selected, det_boxes, det_scores = self.session.run(
                None, {"boxes": graph_boxes, "scores": graph_scores, **self._feeds}
            )
        flat_pairs = self.class_axis and self.class_agnostic
        results = []
        for index, meta in enumerate(metas):
            mine = np.flatnonzero(selected[:, 0] == index)
            found = selected[mine, 2]
            if flat_pairs:
                rows, axis_index = found // width, found % width
            else:
                rows, axis_index = found, selected[mine, 1]
            # Descending score; a tie goes to the lower row, then to the lower class index.
            order = mine[np.lexsort((axis_index, rows, -det_scores[mine]))]
            local = np.searchsorted(mine, order)
            rows, axis_index = rows[local], axis_index[local]
            if self.top_k:
                order, rows, axis_index = order[: self.top_k], rows[: self.top_k], axis_index[: self.top_k]
            # A [B, Q] graph gives class index 0, so a candidate with no class source gets class_of_axis[0].
            class_indices = class_of_row[index, rows] if class_of_row is not None else class_of_axis[axis_index]
            out_boxes = det_boxes[order]
            out_scores = det_scores[order]
            geometry = _geometry(meta)
            if geometry is not None:
                out_boxes = self._unproject(out_boxes, geometry)
                if self.min_box_size is not None:
                    keep = ((out_boxes[:, 2] - out_boxes[:, 0]) > self.min_box_size) & (
                        (out_boxes[:, 3] - out_boxes[:, 1]) > self.min_box_size
                    )
                    out_boxes, out_scores, class_indices, rows = (
                        out_boxes[keep], out_scores[keep], class_indices[keep], rows[keep]
                    )
            results.append(NmsDetections(out_boxes, out_scores, class_indices.astype(np.int64), rows.astype(np.int64)))
        return results

    def _unproject(self, boxes: NDArray[np.float32], geometry: Any) -> NDArray[Any]:
        if isinstance(geometry, LetterboxMeta):
            # The arithmetic order of the decoder before the shared unprojection module (bit-identical).
            return unprojection.unproject_letterbox_boxes(boxes, geometry, clamp=self.clamp)
        return unprojection.unproject_boxes(boxes, geometry, scale="pixel", clamp=self.clamp)

    def __call__(
        self,
        boxes: NDArray[Any],
        scores: NDArray[Any] | None,
        metas: Sequence[Any] | None,
    ) -> list[tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.int64]]]:
        """Decode a batch.

        The arguments are those of :meth:`decode`.

        Returns:
            Per image ``(boxes_src [k, 4], scores [k], class_indices [k])``, highest score first.
        """
        return [(found.boxes, found.scores, found.class_indices) for found in self.decode(boxes, scores, metas)]


def _geometry(meta: Any) -> Any:
    """Return the unprojection geometry of one image meta, or ``None`` for no unprojection."""
    if meta is None or isinstance(meta, _GEOMETRIES):
        return meta
    values = tuple(meta)
    if len(values) != 6:
        raise ValueError(f"a plain meta must be (left, top, new_w, new_h, src_w, src_h), got {values!r}")
    return LetterboxMeta(*values)


__all__ = [
    "BOX_FORMATS", "BOX_SPACES", "REMOVED_KEYS", "NmsDecoder", "NmsDetections", "build_nms_decode_model", "convert_boxes",
]
