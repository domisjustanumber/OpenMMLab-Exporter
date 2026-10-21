"""Generic ONNX graph contract inspection.

This module reads input and output names, dtypes and the static batch. It does not run the
graph. The caller passes the expected output names.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import onnx
from onnx import TensorProto
import numpy as np


def load_model(path: str | Path) -> onnx.ModelProto:
    """Load an ONNX model."""
    return onnx.load(os.fspath(path))


def tensor_inputs(graph: onnx.GraphProto) -> list[onnx.ValueInfoProto]:
    """Return graph inputs that are not initializers (the real runtime inputs)."""
    initializer_names = {initializer.name for initializer in graph.initializer}
    return [value_info for value_info in graph.input if value_info.name not in initializer_names]


def dims(value_info: onnx.ValueInfoProto) -> list[int | str]:
    """Return a value info's dimensions, using symbolic names for dynamic axes."""
    return [dim.dim_param or dim.dim_value for dim in value_info.type.tensor_type.shape.dim]


def dtype_name(value_info: onnx.ValueInfoProto) -> str:
    """Return a canonical dtype name such as ``float32``."""
    elem_type = value_info.type.tensor_type.elem_type
    try:
        return np.dtype(onnx.helper.tensor_dtype_to_np_dtype(elem_type)).name
    except (KeyError, TypeError, ValueError):
        try:
            return TensorProto.DataType.Name(elem_type).lower()
        except ValueError:
            return str(elem_type)


def _single_input(model: onnx.ModelProto, source: str | Path) -> onnx.ValueInfoProto:
    inputs = tensor_inputs(model.graph)
    if len(inputs) != 1:
        raise RuntimeError(f"expected exactly 1 graph input in {source}, found {len(inputs)}")
    return inputs[0]


def graph_batch_size(path: str | Path) -> int:
    """Return the static batch size of a single-input graph.

    Raises:
        RuntimeError: When there is not exactly one input or the leading dimension is symbolic.
    """
    model = load_model(path)
    input_info = _single_input(model, path)
    shape = dims(input_info)
    if not shape:
        raise RuntimeError(f"graph input in {path} has no shape")
    batch = shape[0]
    if not isinstance(batch, int):
        raise RuntimeError(f"graph input in {path} has a non-static batch dimension {batch!r}")
    return batch


def graph_input_size(path: str | Path) -> tuple[int, int]:
    """Return ``(height, width)`` from a rank-4 NCHW input."""
    model = load_model(path)
    shape = dims(_single_input(model, path))
    if len(shape) != 4:
        raise RuntimeError(f"expected a rank-4 NCHW input in {path}, got {shape!r}")
    height, width = shape[2], shape[3]
    if not isinstance(height, int) or not isinstance(width, int):
        raise RuntimeError(f"graph input in {path} has a dynamic spatial shape {shape!r}")
    return height, width


def assert_fixed_batch_model(
    model: onnx.ModelProto,
    batch: int,
    *,
    source: str | Path = "<model>",
) -> None:
    """Assert every graph input and output carries the static leading dimension *batch*."""
    offenders: list[str] = []
    for role, value_infos in (("input", tensor_inputs(model.graph)), ("output", model.graph.output)):
        for value_info in value_infos:
            shape = dims(value_info)
            actual = shape[0] if shape else None
            if actual != batch:
                offenders.append(f"{role} {value_info.name!r} batch dim is {actual!r}")
    if offenders:
        raise RuntimeError(f"{source} is not a static batch-{batch} graph: " + "; ".join(offenders))


def assert_fixed_batch(path: str | Path, batch: int) -> None:
    """Assert the on-disk graph has a static batch on every input and output."""
    assert_fixed_batch_model(load_model(path), batch, source=path)


def read_metadata(path: str | Path) -> dict[str, str]:
    """Return custom metadata properties from a model."""
    return {prop.key: prop.value for prop in load_model(path).metadata_props}


def read_metadata_model(model: onnx.ModelProto) -> dict[str, str]:
    """Return custom metadata properties from an in-memory model."""
    return {prop.key: prop.value for prop in model.metadata_props}


def probe_initializer(path: str | Path, name: str) -> bool:
    """Return whether the graph declares an initializer with *name*."""
    model = load_model(path)
    return any(initializer.name == name for initializer in model.graph.initializer)


def input_signature(path: str | Path) -> dict[str, Any]:
    """Describe the single runtime input for report metadata."""
    model = load_model(path)
    input_info = _single_input(model, path)
    shape = dims(input_info)
    batch = shape[0] if shape and isinstance(shape[0], int) else None
    return {
        "batch_size": batch,
        "shapes": [shape],
        "dtype": dtype_name(input_info),
        "layout": "NCHW" if len(shape) == 4 else "unknown",
        "metadata": read_metadata_model(model),
    }


def output_names(path: str | Path) -> list[str]:
    """Return graph output names in order."""
    return [value_info.name for value_info in load_model(path).graph.output]


def describe_model(path: str | Path) -> dict[str, Any]:
    """Return a compact, JSON-safe description of the graph boundary."""
    model = load_model(path)
    inputs = tensor_inputs(model.graph)
    outputs = list(model.graph.output)
    signature = input_signature(path)
    return {
        "inputs": [
            {"name": value_info.name, "dtype": dtype_name(value_info), "shape": dims(value_info)}
            for value_info in inputs
        ],
        "outputs": [
            {"name": value_info.name, "dtype": dtype_name(value_info), "shape": dims(value_info)}
            for value_info in outputs
        ],
        "input_signature": signature,
        "batch_size": graph_batch_size(path),
        "input_size_hw": graph_input_size(path),
        "metadata": signature["metadata"],
        "opset_imports": [
            {"domain": entry.domain, "version": entry.version} for entry in model.opset_import
        ],
    }


def match_output_roles(
    names: Sequence[str],
    hints: Iterable[str],
) -> dict[str, str]:
    """Match each hint to the unique output name containing it (case-insensitive).

    Raises:
        ValueError: When a hint is ambiguous or missing.
    """
    roles: dict[str, str] = {}
    lowered = {name: name.lower() for name in names}
    for hint in hints:
        matches = [name for name in names if hint.lower() in lowered[name]]
        if len(matches) != 1:
            raise ValueError(
                f"expected exactly one output matching {hint!r}, found {matches!r} in {list(names)!r}"
            )
        roles[hint] = matches[0]
    return roles


def check_contract(
    model: onnx.ModelProto,
    *,
    output_names: Sequence[str],
    batch: int | None = None,
    input_dtype: str = "float32",
    output_dtype: str | None = "float32",
) -> list[str]:
    """Return the problems found in a graph boundary. An empty list means it passes.

    The expected output names are a parameter. The caller owns the family contract.

    Args:
        model: The loaded graph.
        output_names: Expected graph output names, in order.
        batch: Expected static batch on every input and output. ``None`` skips the check.
        input_dtype: Expected dtype name of the single runtime input.
        output_dtype: Expected dtype name of every output. ``None`` skips the check.
    """
    problems: list[str] = []
    inputs = tensor_inputs(model.graph)
    if len(inputs) != 1:
        problems.append(f"expected exactly 1 graph input, found {len(inputs)}")
    elif dtype_name(inputs[0]) != input_dtype:
        problems.append(f"input {inputs[0].name!r} dtype is {dtype_name(inputs[0])}, expected {input_dtype}")
    actual = [value_info.name for value_info in model.graph.output]
    if actual != list(output_names):
        problems.append(f"outputs are {actual!r}, expected {list(output_names)!r}")
    if output_dtype is not None:
        for value_info in model.graph.output:
            if dtype_name(value_info) != output_dtype:
                problems.append(
                    f"output {value_info.name!r} dtype is {dtype_name(value_info)}, expected {output_dtype}"
                )
    if batch is not None:
        try:
            assert_fixed_batch_model(model, batch)
        except RuntimeError as exc:
            problems.append(str(exc))
    return problems


def assert_contract(path: str | Path, **kwargs: Any) -> None:
    """Raise ``RuntimeError`` when the graph at *path* breaks :func:`check_contract`."""
    problems = check_contract(load_model(path), **kwargs)
    if problems:
        raise RuntimeError(f"{path} breaks the graph contract: " + "; ".join(problems))


__all__ = [
    "assert_contract",
    "check_contract",
    "assert_fixed_batch",
    "assert_fixed_batch_model",
    "describe_model",
    "dims",
    "dtype_name",
    "graph_batch_size",
    "graph_input_size",
    "input_signature",
    "load_model",
    "match_output_roles",
    "output_names",
    "probe_initializer",
    "read_metadata",
    "read_metadata_model",
    "tensor_inputs",
]
