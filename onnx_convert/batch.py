"""Fix the batch dimension of an ONNX graph.

An export can have a dynamic batch axis. ``specialize_batch`` pins the first dimension of
every graph input and output to one number. Other dimensions stay as they are.
The write is atomic: the model goes to a temporary file first, and the checker runs on it.
"""

from __future__ import annotations

import os
from pathlib import Path

import onnx


def _set_dim0(value_info: onnx.ValueInfoProto, batch_size: int) -> None:
    tensor_type = value_info.type.tensor_type
    if not tensor_type.HasField("shape"):
        return
    dims = tensor_type.shape.dim
    if len(dims) == 0:
        return
    dims[0].ClearField("dim_value")
    dims[0].ClearField("dim_param")
    dims[0].dim_value = batch_size


def specialize_batch(onnx_path: str | Path, out_path: str | Path, batch_size: int) -> Path:
    """Pin dim 0 of every graph input and output to *batch_size*. Other dims stay unchanged.

    Raises:
        ValueError: When *batch_size* is below 1.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    model = onnx.load(str(onnx_path))
    graph = model.graph
    for value_info in [*graph.input, *graph.output]:
        _set_dim0(value_info, batch_size)
    destination = Path(out_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    try:
        onnx.save(model, str(temporary))
        onnx.checker.check_model(str(temporary))
        os.replace(temporary, destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return destination


__all__ = ["specialize_batch"]
