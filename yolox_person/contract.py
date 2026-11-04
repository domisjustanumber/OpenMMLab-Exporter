"""The artifact contract of YOLOX-person (decision 0058, argmax score: decision Y7JK).

This module uses ASD-STE100 Simplified Technical English.

It checks an ``onnx.ModelProto`` with the ``onnx`` package only. It does not run the model. The
contract holds for every fp32 and fp16 artifact, new or reused. It has the same form as the
RTMDet-person contract:

- One input ``input``: float32, ``[B, 3, H, W]``. All dimensions are static. ``H`` and ``W`` are the
  size of the identity (416 or 640). ``B`` is the batch of the artifact. The input is BGR, 0 to 255,
  with no normalization.
- Exactly two outputs, in this order: ``boxes`` ``[B, A, 4]`` and ``scores`` ``[B, A]``. Both are
  float32. ``A`` is 3549 at 416 and 8400 at 640. ``boxes`` is xyxy in model-input pixels. ``scores``
  is sigmoid(cls_0) x sigmoid(obj) when class 0 is the argmax of the 80 class scores, else 0. It is in
  [0, 1], with no further activation.
- The graph has the ``ArgMax`` node ``/argmax_score/ArgMax`` of ``onnx_convert.argmax_score``. That
  node gives the top class of each anchor for the score mask (decision Y7JK). fp16 conversion keeps
  the node name.
- No ``TopK`` node and no ``NonMaxSuppression`` node. The host decode does the NMS.
- ``onnx.checker`` with ``full_check`` accepts the model. An fp16 artifact keeps float32 input and
  output, so this one check covers it.

A graph from before decision Y7JK has the class-0 slice and no argmax node. It breaks the contract.
Make it again with ``--force``.
"""

from __future__ import annotations

from typing import Any

import onnx

from .identity import YoloxPersonIdentity

INPUT_NAME = "input"
OUTPUT_NAMES = ["boxes", "scores"]
FORBIDDEN_OPS = ("TopK", "NonMaxSuppression")
ARGMAX_NODE = "/argmax_score/ArgMax"
"""``onnx_convert.argmax_score.ARGMAX_NODE``. A test compares them; this module does not import it."""


def _static_shape(value_info: Any) -> list[int] | None:
    """Return the shape as integers, or ``None`` when a dimension is not static."""
    tensor_type = value_info.type.tensor_type
    if not tensor_type.HasField("shape"):
        return None
    shape: list[int] = []
    for dim in tensor_type.shape.dim:
        if not dim.HasField("dim_value"):
            return None
        shape.append(int(dim.dim_value))
    return shape


def _check_tensor(problems: list[str], kind: str, value_info: Any, shape: list[int]) -> None:
    name = value_info.name
    elem_type = value_info.type.tensor_type.elem_type
    if elem_type != onnx.TensorProto.FLOAT:
        problems.append(f"{kind} {name!r} is {onnx.TensorProto.DataType.Name(elem_type)}, not FLOAT")
    actual = _static_shape(value_info)
    if actual is None:
        problems.append(f"{kind} {name!r} does not have a static shape")
    elif actual != shape:
        problems.append(f"{kind} {name!r} has shape {actual}, expected {shape}")


def validate(model: onnx.ModelProto, identity: YoloxPersonIdentity, batch: int) -> list[str]:
    """Return the contract problems of *model*. An empty list means the model is valid."""
    problems: list[str] = []
    graph = model.graph
    initializers = {initializer.name for initializer in graph.initializer}
    inputs = [value for value in graph.input if value.name not in initializers]
    if [value.name for value in inputs] != [INPUT_NAME]:
        problems.append(f"inputs are {[value.name for value in inputs]}, expected {[INPUT_NAME]}")
    else:
        _check_tensor(problems, "input", inputs[0], [batch, 3, identity.input_height, identity.input_width])

    outputs = list(graph.output)
    if [value.name for value in outputs] != OUTPUT_NAMES:
        problems.append(f"outputs are {[value.name for value in outputs]}, expected {OUTPUT_NAMES}")
    else:
        _check_tensor(problems, "output", outputs[0], [batch, identity.anchors, 4])
        _check_tensor(problems, "output", outputs[1], [batch, identity.anchors])

    found = sorted({node.op_type for node in graph.node} & set(FORBIDDEN_OPS))
    if found:
        problems.append(f"the graph has {found} nodes; the NMS cut must remove them")

    if not any(node.name == ARGMAX_NODE and node.op_type == "ArgMax" for node in graph.node):
        problems.append(
            f"the graph has no {ARGMAX_NODE!r} node; the argmax-score step is missing (a class-0-only graph)"
        )

    try:
        onnx.checker.check_model(model, full_check=True)
    except Exception as error:  # onnx raises several error types
        problems.append(f"onnx.checker full_check failed: {error}")
    return problems


__all__ = ["ARGMAX_NODE", "FORBIDDEN_OPS", "INPUT_NAME", "OUTPUT_NAMES", "validate"]
