"""Give each row of an mmdeploy ``multiclass_nms(output_index=True)`` tail its masked score (RTMO).

This module uses ASD-STE100 Simplified Technical English. It is generic graph surgery with the
``onnx`` package only. It has no model-family code, and it does not run the graph.

mmdeploy ``_select_nms_index`` builds the masked rows ``[N, K, 5]`` after the NMS. A row that the NMS
kept for another batch item gets score 0 and index 0. The tail adds one pad row with score 0 and
index -1. A TopK on the masked score column (``keep_top_k``) then gives the row order. With
``output_index=True``, the mmdeploy RTMO head discards the masked rows. It gathers the rows again from
the unmasked candidates with the TopK indices, and it does not use the TopK values. So the output
``dets`` has wrong rows:

- At batch > 1, the rows of the other batch items become copies of anchor 0 with its real score.
- The pad row gets the real score of an anchor. The tail adds the batch offset to the index -1 before
  it gathers from the candidates of all batch items. So at batch 1 the row is the last anchor of the
  image, and at batch > 1 it is the last anchor of the previous batch item (item 0 takes the last).

The surgery keeps every node. It renames the ``dets`` tensor to ``<dets>__rows``, so the keypoint
decode still reads the box columns of those rows. A new ``dets`` is the concatenation of the box
columns of ``<dets>__rows`` and the unused TopK values (the masked score). The masked rows then score
0, and a score threshold above 0 removes them. On the CPU, the rows of one image are the same at
every batch size. On CUDA, small numeric differences can change which of two overlapping boxes the
NMS keeps, also at batch 1 (decision 0060).

The surgery finds the TopK by the graph structure, not by the node name. It is the one TopK that:

- is an ancestor of ``dets`` through its indices (output 1),
- has values (output 0) that no node uses and that are not a graph output,
- has no other TopK between its indices and ``dets``,
- takes the largest values in sorted order on the last axis of rank-2 data.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

from .fp16 import atomic_save

# Part of the raw-export key of each family that uses this surgery. Bump it when the output changes.
MASKED_SCORE_VERSION = "mscore1"

DETS = "dets"
ROWS_SUFFIX = "__rows"
PREFIX = "/masked_score/"
CONCAT_NODE = PREFIX + "Concat"
"""The name of the node that makes the new ``dets``. fp16 conversion keeps the name."""


class MaskedScoreError(RuntimeError):
    """The graph does not have the mmdeploy ``output_index`` tail that this surgery expects."""


def _producers(graph: onnx.GraphProto) -> dict[str, onnx.NodeProto]:
    return {output: node for node in graph.node for output in node.output}


def _consumers(graph: onnx.GraphProto) -> dict[str, list[onnx.NodeProto]]:
    consumers: dict[str, list[onnx.NodeProto]] = {}
    for node in graph.node:
        for name in node.input:
            if name:
                consumers.setdefault(name, []).append(node)
    return consumers


def _walk(starts: Iterable[str], step) -> set[str]:
    """Every tensor name that *step* reaches from *starts*, *starts* included."""
    seen: set[str] = set()
    stack = list(starts)
    while stack:
        name = stack.pop()
        if name in seen:
            continue
        seen.add(name)
        stack.extend(step(name))
    return seen


def _row_topk(graph: onnx.GraphProto, dets: str) -> onnx.NodeProto:
    """The TopK whose unused values are the masked score of the rows of *dets*."""
    producers = _producers(graph)
    consumers = _consumers(graph)
    graph_outputs = {output.name for output in graph.output}

    def inputs_of(name: str) -> list[str]:
        node = producers.get(name)
        return [value for value in node.input if value] if node is not None else []

    def outputs_of(name: str) -> list[str]:
        return [value for node in consumers.get(name, []) for value in node.output]

    ancestors = _walk([dets], inputs_of)
    candidates = []
    for node in graph.node:
        if node.op_type != "TopK" or node.output[1] not in ancestors:
            continue
        if consumers.get(node.output[0]) or node.output[0] in graph_outputs:
            continue
        downstream = _walk([node.output[1]], outputs_of)
        if any(
            other is not node and other.op_type == "TopK" and any(name in downstream for name in other.input)
            for other in graph.node
        ):
            continue
        candidates.append(node)
    if len(candidates) != 1:
        raise MaskedScoreError(
            f"expected one TopK with unused values before {dets!r}, found {[node.name for node in candidates]}"
        )
    topk = candidates[0]
    attributes = {attribute.name: helper.get_attribute_value(attribute) for attribute in topk.attribute}
    if attributes.get("largest", 1) != 1 or attributes.get("sorted", 1) != 1 or attributes.get("axis", -1) not in (1, -1):
        raise MaskedScoreError(f"TopK {topk.name!r} has unexpected attributes {attributes}")
    return topk


def _rank(model: onnx.ModelProto, name: str) -> int | None:
    """The rank of tensor *name* from shape inference, or ``None`` when it is not known."""
    graph = onnx.shape_inference.infer_shapes(model).graph
    for value in (*graph.value_info, *graph.input, *graph.output):
        if value.name == name and value.type.tensor_type.HasField("shape"):
            return len(value.type.tensor_type.shape.dim)
    return None


def _opset(model: onnx.ModelProto) -> int:
    return next(entry.version for entry in model.opset_import if entry.domain in ("", "ai.onnx"))


def apply_masked_score(model: onnx.ModelProto, *, dets: str = DETS) -> str:
    """Change *model* in place. Return the name of the row TopK.

    Raises:
        MaskedScoreError: When *dets* is not a graph output, when the graph does not have one row TopK
            with unused values on rank-2 data, or when a tensor or node already has a name that the
            surgery adds.
        onnx.checker.ValidationError: When the changed graph fails ``full_check``.
    """
    graph = model.graph
    if dets not in {output.name for output in graph.output}:
        raise MaskedScoreError(f"{dets!r} is not a graph output")
    topk = _row_topk(graph, dets)
    rank = _rank(model, topk.input[0])
    if rank not in (None, 2):
        raise MaskedScoreError(f"TopK {topk.name!r} has rank-{rank} data, expected rank 2 [N, K]")
    rows = dets + ROWS_SUFFIX
    taken = {name for node in graph.node for name in (node.name, *node.input, *node.output)}
    taken |= {initializer.name for initializer in graph.initializer}
    clashes = sorted(name for name in taken if name == rows or name.startswith(PREFIX))
    if clashes:
        raise MaskedScoreError(f"the graph already has the names {clashes}")

    producer = _producers(graph)[dets]
    for node in graph.node:
        node.input[:] = [rows if name == dets else name for name in node.input]
    producer.output[:] = [rows if name == dets else name for name in producer.output]

    axis = PREFIX + "axis"
    graph.initializer.extend([
        numpy_helper.from_array(np.array([0], np.int64), PREFIX + "start"),
        numpy_helper.from_array(np.array([4], np.int64), PREFIX + "end"),
        numpy_helper.from_array(np.array([2], np.int64), axis),
    ])
    boxes, score = PREFIX + "boxes", PREFIX + "score"
    if _opset(model) >= 13:
        unsqueeze = helper.make_node("Unsqueeze", [topk.output[0], axis], [score], name=PREFIX + "Unsqueeze")
    else:
        unsqueeze = helper.make_node("Unsqueeze", [topk.output[0]], [score], name=PREFIX + "Unsqueeze", axes=[2])
    nodes = [
        helper.make_node("Slice", [rows, PREFIX + "start", PREFIX + "end", axis], [boxes], name=PREFIX + "Slice"),
        unsqueeze,
        helper.make_node("Concat", [boxes, score], [dets], name=CONCAT_NODE, axis=2),
    ]
    # After the producer of the rows: the TopK comes before it, so the order stays topological.
    position = list(graph.node).index(producer) + 1
    for offset, node in enumerate(nodes):
        graph.node.insert(position + offset, node)
    onnx.checker.check_model(model, full_check=True)
    return topk.name


def fix_masked_score(src: Path, dst: Path, *, dets: str = DETS) -> str:
    """Write *src* with the masked score in *dets* to *dst*. Return the name of the row TopK."""
    model = onnx.load(str(src))
    name = apply_masked_score(model, dets=dets)
    atomic_save(model, dst)
    return name


__all__ = [
    "CONCAT_NODE",
    "DETS",
    "MASKED_SCORE_VERSION",
    "MaskedScoreError",
    "apply_masked_score",
    "fix_masked_score",
]
