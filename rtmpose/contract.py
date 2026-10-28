"""The artifact contract of RTMPose Halpe26.

This module uses ASD-STE100 Simplified Technical English.

It checks an ``onnx.ModelProto`` with the ``onnx`` package only. It does not run the model. The
contract holds for every fp32 and fp16 artifact, new or reused. It is the RTMW contract with 26
keypoints:

- One input ``input``: float32, ``[B, 3, H, W]``. All dimensions are static. ``H`` and ``W`` are the
  size of the identity (256x192 or 384x288). ``B`` is the batch of the artifact.
- Exactly two outputs, in this order: ``simcc_x`` and ``simcc_y``. Both are float32, rank 3, with a
  static batch ``B``.
- The keypoint axis (axis 1) can be symbolic, as in the real RTMW export (decision 0019). A static
  keypoint axis must be 26.
- The bin axis (axis 2) is static: ``simcc_x`` has ``SIMCC_SPLIT_RATIO * W`` bins and ``simcc_y`` has
  ``SIMCC_SPLIT_RATIO * H`` bins. The configs set ``simcc_split_ratio=2.0``.
- ``onnx.checker`` with ``full_check`` accepts the model.
"""

from __future__ import annotations

from typing import Any

import onnx

from .identity import KEYPOINT_COUNT, RtmposeIdentity

INPUT_NAME = "input"
OUTPUT_NAMES = ["simcc_x", "simcc_y"]
# codec.simcc_split_ratio of every RTMPose Halpe26 config in mmdeploy-convert/model_cfgs/.
SIMCC_SPLIT_RATIO = 2


def _dims(value_info: Any) -> list[int | None] | None:
    """Return the dimensions as integers, ``None`` for a dynamic one. ``None`` if no shape."""
    tensor_type = value_info.type.tensor_type
    if not tensor_type.HasField("shape"):
        return None
    return [int(dim.dim_value) if dim.HasField("dim_value") else None for dim in tensor_type.shape.dim]


def _check_float(problems: list[str], kind: str, value_info: Any) -> None:
    elem_type = value_info.type.tensor_type.elem_type
    if elem_type != onnx.TensorProto.FLOAT:
        problems.append(f"{kind} {value_info.name!r} is {onnx.TensorProto.DataType.Name(elem_type)}, not FLOAT")


def validate(model: onnx.ModelProto, identity: RtmposeIdentity, batch: int) -> list[str]:
    """Return the contract problems of *model*. An empty list means the model is valid."""
    problems: list[str] = []
    graph = model.graph
    initializers = {initializer.name for initializer in graph.initializer}
    inputs = [value for value in graph.input if value.name not in initializers]
    if [value.name for value in inputs] != [INPUT_NAME]:
        problems.append(f"inputs are {[value.name for value in inputs]}, expected {[INPUT_NAME]}")
    else:
        _check_float(problems, "input", inputs[0])
        expected = [batch, 3, identity.input_height, identity.input_width]
        actual = _dims(inputs[0])
        if actual is None or None in actual:
            problems.append(f"input {INPUT_NAME!r} does not have a static shape")
        elif actual != expected:
            problems.append(f"input {INPUT_NAME!r} has shape {actual}, expected {expected}")

    outputs = list(graph.output)
    if [value.name for value in outputs] != OUTPUT_NAMES:
        problems.append(f"outputs are {[value.name for value in outputs]}, expected {OUTPUT_NAMES}")
    else:
        for value in outputs:
            _check_float(problems, "output", value)
            dims = _dims(value)
            if dims is None or len(dims) != 3:
                problems.append(f"output {value.name!r} has shape {dims}, expected rank 3")
                continue
            if dims[0] != batch:
                problems.append(f"output {value.name!r} has batch {dims[0]}, expected static {batch}")
            if dims[1] is not None and dims[1] != KEYPOINT_COUNT:
                problems.append(f"output {value.name!r} has keypoint axis {dims[1]}, expected {KEYPOINT_COUNT}")
            side = identity.input_width if value.name == "simcc_x" else identity.input_height
            if dims[2] != SIMCC_SPLIT_RATIO * side:
                problems.append(
                    f"output {value.name!r} has {dims[2]} bins, expected {SIMCC_SPLIT_RATIO * side}"
                )

    try:
        onnx.checker.check_model(model, full_check=True)
    except Exception as error:  # onnx raises several error types
        problems.append(f"onnx.checker full_check failed: {error}")
    return problems


__all__ = ["INPUT_NAME", "OUTPUT_NAMES", "SIMCC_SPLIT_RATIO", "validate"]
