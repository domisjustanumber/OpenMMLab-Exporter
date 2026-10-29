"""The artifact contract of RTMO body7 (plan section 7, decisions 0020 and 0060).

This module uses ASD-STE100 Simplified Technical English.

It checks an ``onnx.ModelProto`` with the ``onnx`` package only. It does not run the model. The
contract holds for every fp32 and fp16 artifact, new or reused:

- One input ``input``: float32, ``[B, 3, H, W]``. All dimensions are static. ``H`` and ``W`` are the
  size of the identity. ``B`` is the batch of the artifact.
- Exactly two outputs, in this order: ``dets`` ``[B, Q, 5]`` and ``keypoints`` ``[B, Q, 17, 3]``.
  Both are float32. ``B`` is static.
- ``Q`` is the number of rows that the in-graph NMS keeps. It is dynamic. This family is the only
  one that may have a dynamic row axis. A static ``Q`` is also valid. The last axis of ``dets`` and
  the keypoint axis may be unknown in a graph that comes from the exporter (decision 0020 measured
  ``[1, -1, -1]``). When they are known, they must be 5 and 17. The last axis of ``keypoints``
  must be 3.
- The graph has the ``Concat`` node ``/masked_score/Concat`` of ``onnx_convert.masked_score``. That
  node makes ``dets`` with the masked score of each row (decision 0060). fp16 conversion keeps the
  node name.
- ``onnx.checker`` with ``full_check`` accepts the model. An fp16 artifact keeps float32 input and
  output, so this one check covers it.

The graph keeps its ``NonMaxSuppression`` node (decision 0020). The contract does not forbid it. A
graph from before decision 0060 has no masked-score node. At batch > 1 its rows are wrong. Make it
again with ``--force``.
"""

from __future__ import annotations

from typing import Any

import onnx

from .identity import RtmoIdentity
from .keypoints import KEYPOINT_COUNT

INPUT_NAME = "input"
OUTPUT_NAMES = ["dets", "keypoints"]
DETECTION_FIELDS = ("x1", "y1", "x2", "y2", "score")
MASKED_SCORE_NODE = "/masked_score/Concat"
"""``onnx_convert.masked_score.CONCAT_NODE``. A test compares them; this module does not import it."""


def _dims(value_info: Any) -> list[int | None] | None:
    """Return the dimensions: an integer for a static one, ``None`` for a dynamic one."""
    tensor_type = value_info.type.tensor_type
    if not tensor_type.HasField("shape"):
        return None
    return [int(dim.dim_value) if dim.HasField("dim_value") else None for dim in tensor_type.shape.dim]


def _check_type(problems: list[str], kind: str, value_info: Any) -> None:
    elem_type = value_info.type.tensor_type.elem_type
    if elem_type != onnx.TensorProto.FLOAT:
        problems.append(f"{kind} {value_info.name!r} is {onnx.TensorProto.DataType.Name(elem_type)}, not FLOAT")


def _check_input(problems: list[str], value_info: Any, shape: list[int]) -> None:
    _check_type(problems, "input", value_info)
    dims = _dims(value_info)
    if dims is None or None in dims:
        problems.append(f"input {value_info.name!r} does not have a static shape")
    elif dims != shape:
        problems.append(f"input {value_info.name!r} has shape {dims}, expected {shape}")


def _check_output(
    problems: list[str], value_info: Any, batch: int, rank: int, fixed: dict[int, int], *, optional: tuple[int, ...]
) -> None:
    """Check rank, the static batch and the fixed axes. Axis 1 is the dynamic row axis."""
    name = value_info.name
    _check_type(problems, "output", value_info)
    dims = _dims(value_info)
    if dims is None or len(dims) != rank:
        problems.append(f"output {name!r} has shape {dims}, expected rank {rank}")
        return
    if dims[0] != batch:
        problems.append(f"output {name!r} has batch axis {dims[0]}, expected the static batch {batch}")
    for axis, expected in fixed.items():
        actual = dims[axis]
        if actual is None and axis in optional:
            continue
        if actual != expected:
            problems.append(f"output {name!r} has axis {axis} of {actual}, expected {expected}")


def validate(model: onnx.ModelProto, identity: RtmoIdentity, batch: int) -> list[str]:
    """Return the contract problems of *model*. An empty list means the model is valid."""
    problems: list[str] = []
    graph = model.graph
    initializers = {initializer.name for initializer in graph.initializer}
    inputs = [value for value in graph.input if value.name not in initializers]
    if [value.name for value in inputs] != [INPUT_NAME]:
        problems.append(f"inputs are {[value.name for value in inputs]}, expected {[INPUT_NAME]}")
    else:
        _check_input(problems, inputs[0], [batch, 3, identity.input_height, identity.input_width])

    outputs = list(graph.output)
    if [value.name for value in outputs] != OUTPUT_NAMES:
        problems.append(f"outputs are {[value.name for value in outputs]}, expected {OUTPUT_NAMES}")
    else:
        _check_output(problems, outputs[0], batch, 3, {2: len(DETECTION_FIELDS)}, optional=(2,))
        _check_output(
            problems, outputs[1], batch, 4, {2: identity.keypoint_count, 3: 3}, optional=(2,)
        )

    if not any(node.name == MASKED_SCORE_NODE and node.op_type == "Concat" for node in graph.node):
        problems.append(f"the graph has no {MASKED_SCORE_NODE!r} node; the masked-score step is missing")

    try:
        onnx.checker.check_model(model, full_check=True)
    except Exception as error:  # onnx raises several error types
        problems.append(f"onnx.checker full_check failed: {error}")
    return problems


__all__ = ["DETECTION_FIELDS", "INPUT_NAME", "KEYPOINT_COUNT", "MASKED_SCORE_NODE", "OUTPUT_NAMES", "validate"]
