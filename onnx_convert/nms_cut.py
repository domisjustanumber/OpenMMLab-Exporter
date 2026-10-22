"""Cut mmdeploy's NMS tail off an exported RTMDet graph, leaving dense decoded outputs.

This module uses ASD-STE100 Simplified Technical English. It is generic graph surgery. It has no
model-family code, but it runs the graph once in onnxruntime to read the dynamic shapes. For that
reason it lives here and not in an adapter.

mmdeploy's RTMDet rewrite decodes every anchor point to ``bboxes`` [N, A, 4] (xyxy, model-input
pixels) and sigmoid ``scores`` [N, A, C], then always appends ``multiclass_nms``: a TopK on the
per-anchor max score, an ONNX NonMaxSuppression, and a post-NMS TopK/sort. With mmdeploy's default
``post_processing`` that tail caps the candidates (pre-NMS top 5000, 200 per class), which cost up
to 0.011 AP against PyTorch, and it is most of the runtime of the small models.

This keeps everything up to those two tensors and drops the rest. The host then decodes the dense
outputs as the sidecar declares (``decode.selection: nms``), matching PyTorch's AP. Outputs:

- ``boxes`` [N, A, 4] float32 — every anchor point's decoded box;
- ``class_logits`` [N, A, C] float32 when C > 1 — per-class scores, already sigmoid-activated;
- ``scores`` [N, A] float32 when C == 1 — the single class's score, squeezed.

Cut points are found structurally, not by tensor name: ``scores`` is the input of the ReduceMax
that feeds the first TopK (multiclass_nms's pre_top_k), and ``boxes`` is the one rank-3 float
tensor ending in 4 that is produced before that TopK and consumed after it. The graph dims are
dynamic, so shapes are read by running it once on a zero input (CPU).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, utils

# Part of the raw-export key of a detector: change it when this graph surgery changes, so that a
# graph made before the change is exported again and not reused.
DETECTOR_GRAPH_VERSION = "nmscut1"

BOXES = "boxes"
SCORES = "scores"
CLASS_LOGITS = "class_logits"
_REMOVED_OPS = ("TopK", "NonMaxSuppression")


class NmsCutError(RuntimeError):
    """The graph does not have the mmdeploy RTMDet NMS-tail structure this cut expects."""


def _cut_points(model: onnx.ModelProto) -> tuple[str, str, int, int]:
    """(boxes tensor, scores tensor, anchor count, class count) at the cut."""
    nodes = list(model.graph.node)
    producer = {out: node for node in nodes for out in node.output}
    try:
        topk_index = next(i for i, node in enumerate(nodes) if node.op_type == "TopK")
    except StopIteration:
        raise NmsCutError("no TopK node: not an mmdeploy multiclass_nms graph") from None
    reduce_max = producer.get(nodes[topk_index].input[0])
    if reduce_max is None or reduce_max.op_type != "ReduceMax":
        raise NmsCutError("the first TopK is not fed by ReduceMax (pre_top_k on max class score)")
    scores_name = reduce_max.input[0]

    before = {out for node in nodes[:topk_index] for out in node.output}
    crossing = sorted({name for node in nodes[topk_index + 1:] for name in node.input if name in before})

    probe = onnx.ModelProto()
    probe.CopyFrom(model)
    declared = {output.name for output in probe.graph.output}
    probe.graph.output.extend(onnx.ValueInfoProto(name=name) for name in crossing if name not in declared)
    graph_input = probe.graph.input[0]
    dims = [dim.dim_value or 1 for dim in graph_input.type.tensor_type.shape.dim]  # dynamic batch -> 1
    ort.preload_dlls()  # D13: every ORT session starts with this call
    session = ort.InferenceSession(probe.SerializeToString(), providers=["CPUExecutionProvider"])
    values = dict(zip(crossing, session.run(crossing, {graph_input.name: np.zeros(dims, np.float32)})))

    if scores_name not in values or values[scores_name].ndim != 3:
        raise NmsCutError(f"scores tensor {scores_name!r} is not [N, A, C]")
    boxes = [
        name for name, value in values.items()
        if name != scores_name and value.dtype == np.float32 and value.ndim == 3 and value.shape[-1] == 4
    ]
    if len(boxes) != 1:
        raise NmsCutError(f"expected one [N, A, 4] boxes tensor crossing the cut, found {boxes}")
    anchors, classes = values[scores_name].shape[1:]
    if values[boxes[0]].shape[1] != anchors:
        raise NmsCutError("boxes and scores disagree on the anchor count")
    return boxes[0], scores_name, int(anchors), int(classes)


def cut_nms(src: Path, dst: Path) -> dict:
    """Write *src* without its NMS tail to *dst*. Return ``{output name: shape}``.

    Raises:
        NmsCutError: When the graph does not have the mmdeploy RTMDet NMS-tail structure.
    """
    model = onnx.load(str(src))
    boxes_name, scores_name, anchors, classes = _cut_points(model)
    batch_dim = model.graph.input[0].type.tensor_type.shape.dim[0]
    batch = batch_dim.dim_value if batch_dim.HasField("dim_value") else batch_dim.dim_param

    # The cut tensors carry no value_info (their dims are dynamic); the Extractor needs it.
    model.graph.value_info.extend([
        helper.make_tensor_value_info(boxes_name, onnx.TensorProto.FLOAT, [batch, anchors, 4]),
        helper.make_tensor_value_info(scores_name, onnx.TensorProto.FLOAT, [batch, anchors, classes]),
    ])
    cut = utils.Extractor(model).extract_model([model.graph.input[0].name], [boxes_name, scores_name])
    taken = {name for node in cut.graph.node for name in (*node.input, *node.output)}
    clashes = sorted(taken & {BOXES, SCORES, CLASS_LOGITS})
    if clashes:
        raise NmsCutError(f"internal tensors already named {clashes}; cannot add the output names")

    cut.graph.node.append(helper.make_node("Identity", [boxes_name], [BOXES]))
    shapes = {BOXES: [batch, anchors, 4]}
    if classes == 1:
        # One class: the spec's per-row `scores` [N, A]. Reshape [0, -1] keeps the batch dim.
        flat = helper.make_tensor("scores_flat_shape", onnx.TensorProto.INT64, [2], [0, -1])
        cut.graph.initializer.append(flat)
        cut.graph.node.append(helper.make_node("Reshape", [scores_name, flat.name], [SCORES]))
        shapes[SCORES] = [batch, anchors]
    else:
        cut.graph.node.append(helper.make_node("Identity", [scores_name], [CLASS_LOGITS]))
        shapes[CLASS_LOGITS] = [batch, anchors, classes]
    del cut.graph.output[:]
    cut.graph.output.extend(
        helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape) for name, shape in shapes.items()
    )

    remaining = sorted({node.op_type for node in cut.graph.node} & set(_REMOVED_OPS))
    if remaining:
        raise NmsCutError(f"cut graph still contains {remaining}")
    onnx.checker.check_model(cut)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    onnx.save(cut, str(tmp))
    os.replace(tmp, dst)
    return shapes
