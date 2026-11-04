"""Generic float16 conversion for ONNX graphs.

The converter keeps float32 graph inputs and outputs (``keep_io_types=True``).
Repair steps then fix the graph problems the converter can leave. The steps are: output
consumers, input consumers, Cast output types and a topological sort of the nodes.
The last step removes every ``value_info`` entry and writes the conversion version
(``FP16_CONVERSION_VERSION``) into the model metadata.
The result must pass ``onnx.checker.check_model(..., full_check=True)``.
The caller can pass the expected output names. The conversion then fails if they differ.
Counts of repairs return as plain data. This module imports no report code.
See ``FP16_CONTRACT.md``.
"""

from __future__ import annotations

import os
import re
import warnings
from collections.abc import Iterable, Sequence
from pathlib import Path

import onnx
from onnx import TensorProto

try:  # pragma: no cover - import failure is reported at call time
    from onnxconverter_common.float16 import convert_float_to_float16 as _convert_float_to_float16
except ImportError:  # pragma: no cover
    _convert_float_to_float16 = None  # type: ignore[assignment]

_CLAMP_WARNING = re.compile(r"the float32 number .* will be truncated to", re.IGNORECASE)


def atomic_save(model: onnx.ModelProto, out_path: str | Path) -> Path:
    """Write *model* through a sibling temporary file so a crash cannot truncate it."""
    destination = Path(out_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    onnx.save(model, str(temporary))
    os.replace(temporary, destination)
    return destination


def _iter_graphs(model: onnx.ModelProto) -> Iterable[onnx.GraphProto]:
    """Yield the top-level graph and every subgraph attached to a node attribute."""

    def walk(graph: onnx.GraphProto) -> Iterable[onnx.GraphProto]:
        yield graph
        for node in graph.node:
            for attribute in node.attribute:
                if attribute.HasField("g"):
                    yield from walk(attribute.g)
                for subgraph in attribute.graphs:
                    yield from walk(subgraph)

    yield from walk(model.graph)


def _declared_elem_types(graph: onnx.GraphProto) -> dict[str, int]:
    types: dict[str, int] = {}
    for value_info in (*graph.input, *graph.value_info, *graph.output):
        if value_info.type.HasField("tensor_type"):
            types[value_info.name] = value_info.type.tensor_type.elem_type
    return types


def _repair_output_consumers(graph: onnx.GraphProto) -> int:
    """Rewire consumers of a retained-float32 graph output onto its fp16 alias.

    ``convert_float_to_float16(keep_io_types=True)`` leaves consumers reading the float32 cast
    result while declaring float16 outputs. Point those consumers at the fp16 alias instead.
    """
    output_names = {value_info.name for value_info in graph.output}
    fp16_alias: dict[str, str] = {}
    for node in graph.node:
        if node.op_type == "Cast" and len(node.input) == 1 and len(node.output) == 1:
            source, target = node.input[0], node.output[0]
            if target in output_names:
                fp16_alias[target] = source
    if not fp16_alias:
        return 0

    repaired = 0
    for node in graph.node:
        if node.op_type == "Cast":
            continue
        for index, name in enumerate(node.input):
            alias = fp16_alias.get(name)
            if alias is not None and alias != name:
                node.input[index] = alias
                repaired += 1
    return repaired


def _align_cast_output_types(graph: onnx.GraphProto) -> int:
    """Retarget ``Cast`` nodes that claim float32 while their declared output is float16."""
    declared = _declared_elem_types(graph)
    realigned = 0
    for node in graph.node:
        if node.op_type != "Cast":
            continue
        to_attribute = next((attribute for attribute in node.attribute if attribute.name == "to"), None)
        if to_attribute is None or to_attribute.i != TensorProto.FLOAT:
            continue
        output_types = {declared[name] for name in node.output if name in declared}
        if output_types == {TensorProto.FLOAT16}:
            to_attribute.i = TensorProto.FLOAT16
            realigned += 1
    return realigned


def _repair_input_consumers(graph: onnx.GraphProto) -> int:
    """Re-cast retained-float32 graph inputs for consumers that now expect float16.

    ``convert_float_to_float16(keep_io_types=True)`` inserts an input ``Cast`` and then its
    ``remove_unnecessary_cast_node`` pass can eliminate it when the source graph already had an
    identity ``Cast(input -> float32)``. The downstream node is then rewired straight to the
    retained-float32 graph input while its weights and declared output are float16, which fails
    shape inference with an inconsistent-type error.
    """
    retained_inputs = {
        value_info.name: value_info
        for value_info in graph.input
        if value_info.type.tensor_type.elem_type == TensorProto.FLOAT
    }
    if not retained_inputs:
        return 0

    declared = _declared_elem_types(graph)
    existing_names = set(declared)
    existing_names.update(initializer.name for initializer in graph.initializer)
    for node in graph.node:
        existing_names.add(node.name)
        existing_names.update(node.output)
    repaired = 0
    added: list[onnx.NodeProto] = []
    for node in list(graph.node):
        if node.op_type == "Cast":
            continue
        output_types = {declared[name] for name in node.output if name in declared}
        if output_types != {TensorProto.FLOAT16}:
            continue
        for index, name in enumerate(node.input):
            graph_input = retained_inputs.get(name)
            if graph_input is None:
                continue
            base = f"{node.name or 'node'}_input_cast_{index}"
            cast_name = base
            suffix = 1
            while cast_name in existing_names:
                cast_name = f"{base}_{suffix}"
                suffix += 1
            existing_names.add(cast_name)

            cast_output = cast_name
            added.append(
                onnx.helper.make_node(
                    "Cast",
                    [name],
                    [cast_output],
                    name=cast_name,
                    to=TensorProto.FLOAT16,
                )
            )
            value_info = graph.value_info.add()
            value_info.CopyFrom(graph_input)
            value_info.name = cast_output
            value_info.type.tensor_type.elem_type = TensorProto.FLOAT16
            node.input[index] = cast_output
            repaired += 1

    graph.node.extend(added)
    return repaired


def _sort_graph_nodes(graph: onnx.GraphProto) -> None:
    """Topologically sort ``graph.node`` in place (Kahn). Repairs can disturb the order.

    Raises:
        ValueError: When the graph has a cycle.
    """
    producers: dict[str, int] = {}
    for index, node in enumerate(graph.node):
        for output in node.output:
            producers[output] = index
    nodes = list(graph.node)
    edges: dict[int, set[int]] = {i: set() for i in range(len(nodes))}
    indegree: dict[int, int] = {i: 0 for i in range(len(nodes))}
    for index, node in enumerate(nodes):
        for input_name in node.input:
            producer = producers.get(input_name)
            if producer is not None and producer != index and index not in edges[producer]:
                edges[producer].add(index)
                indegree[index] += 1
    ready = [i for i in range(len(nodes)) if indegree[i] == 0]
    ordered: list[int] = []
    while ready:
        current = ready.pop(0)
        ordered.append(current)
        for consumer in sorted(edges[current]):
            indegree[consumer] -= 1
            if indegree[consumer] == 0:
                ready.append(consumer)
    if len(ordered) != len(nodes):
        raise ValueError("graph has a cycle; cannot topologically sort")
    del graph.node[:]
    for index in ordered:
        graph.node.add().CopyFrom(nodes[index])


def _convert_without_clamp_noise(model: onnx.ModelProto) -> onnx.ModelProto:
    if _convert_float_to_float16 is None:  # pragma: no cover
        raise RuntimeError("onnxconverter-common is required for fp16 export")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        converted = _convert_float_to_float16(model, keep_io_types=True)
    for entry in caught:
        if _CLAMP_WARNING.search(str(entry.message)):
            continue
        warnings.warn_explicit(
            str(entry.message),
            entry.category,
            entry.filename,
            entry.lineno,
        )
    return converted


def _assert_float32_io(model: onnx.ModelProto) -> None:
    for role, value_infos in (("input", model.graph.input), ("output", model.graph.output)):
        for value_info in value_infos:
            elem_type = value_info.type.tensor_type.elem_type
            if elem_type != TensorProto.FLOAT:
                raise RuntimeError(
                    f"fp16 conversion changed graph {role} {value_info.name!r} to "
                    f"{TensorProto.DataType.Name(elem_type)}; expected FLOAT"
                )


FP16_CONVERSION_VERSION = 2
"""The version of the conversion steps. Increase it when a step changes the fp16 bytes.

Version 1 had no number and kept ``value_info``. Version 2 removes ``value_info``.
A published fp16 with another version is stale: the pipeline converts it again.
"""

FP16_VERSION_METADATA_KEY = "openmmlab_exporter.fp16_conversion_version"
"""The ``metadata_props`` key that holds ``FP16_CONVERSION_VERSION`` in each fp16 artifact."""

FP16_CONVERSION_PARAMS: dict[str, object] = {
    "function": "onnxconverter_common.float16.convert_float_to_float16",
    "keep_io_types": True,
    "value_info": "removed",
    "conversion_version": FP16_CONVERSION_VERSION,
    "checker": "onnx.checker.check_model(full_check=True)",
}
"""The conversion settings, as plain data for a model report."""


def _remove_value_info(model: onnx.ModelProto) -> int:
    """Remove every ``value_info`` entry of each graph. Return the number of removed entries.

    The converter runs shape inference and records the shape of each intermediate tensor. A batch
    conversion of the artifact (skellytracker ``static-batch-v1``) then changes the first dim of a
    1-D shape vector of length 3, and the strict shape check fails. Without ``value_info``, a
    runtime infers the shapes again. The graph inputs and outputs do not change.
    """
    removed = 0
    for graph in _iter_graphs(model):
        removed += len(graph.value_info)
        del graph.value_info[:]
    return removed


def _write_version(model: onnx.ModelProto) -> None:
    for index in reversed(range(len(model.metadata_props))):
        if model.metadata_props[index].key == FP16_VERSION_METADATA_KEY:
            del model.metadata_props[index]
    model.metadata_props.add(key=FP16_VERSION_METADATA_KEY, value=str(FP16_CONVERSION_VERSION))


def read_fp16_conversion_version(model: onnx.ModelProto | str | Path) -> int | None:
    """Return the conversion version of an fp16 artifact, or ``None`` when it has no version.

    An fp16 artifact of version 1 has no version in its metadata. A value that is not an integer
    raises ``ValueError``.
    """
    if not isinstance(model, onnx.ModelProto):
        model = onnx.load(str(model), load_external_data=False)
    for prop in model.metadata_props:
        if prop.key == FP16_VERSION_METADATA_KEY:
            try:
                return int(prop.value)
            except ValueError:
                raise ValueError(f"fp16 conversion version {prop.value!r} is not an integer") from None
    return None


def _assert_output_names(model: onnx.ModelProto, expected: Sequence[str]) -> None:
    actual = [value_info.name for value_info in model.graph.output]
    if actual != list(expected):
        raise RuntimeError(f"fp16 conversion outputs are {actual!r}; expected {list(expected)!r}")


def convert_fp16_model_with_record(
    model: onnx.ModelProto,
    *,
    output_names: Sequence[str] | None = None,
) -> tuple[onnx.ModelProto, dict[str, int]]:
    """Return a float16 copy and the number of nodes each repair pass changed.

    Args:
        model: The fp32 graph.
        output_names: Expected graph output names, in order. ``None`` skips the check.
    """
    if output_names is not None:
        _assert_output_names(model, output_names)
    converted = _convert_without_clamp_noise(model)
    repairs = {"output_consumers": 0, "input_consumers": 0, "cast_output_types": 0}
    for graph in _iter_graphs(converted):
        repairs["output_consumers"] += _repair_output_consumers(graph)
        repairs["input_consumers"] += _repair_input_consumers(graph)
        repairs["cast_output_types"] += _align_cast_output_types(graph)
        _sort_graph_nodes(graph)
    # The repairs read value_info. Remove it only after them, as the last graph change.
    _remove_value_info(converted)
    _write_version(converted)
    onnx.checker.check_model(converted, full_check=True)
    _assert_float32_io(converted)
    if output_names is not None:
        _assert_output_names(converted, output_names)
    return converted, repairs


def convert_fp16_model(
    model: onnx.ModelProto,
    *,
    output_names: Sequence[str] | None = None,
) -> onnx.ModelProto:
    """Return a float16 copy with float32 I/O and a checker-valid graph."""
    return convert_fp16_model_with_record(model, output_names=output_names)[0]


def export_fp16_with_record(
    fp32_path: str | Path,
    out_path: str | Path,
    *,
    output_names: Sequence[str] | None = None,
) -> tuple[Path, dict[str, int]]:
    """Convert *fp32_path* to a float16 artifact and return the repair counts."""
    model = onnx.load(str(fp32_path))
    converted, repairs = convert_fp16_model_with_record(model, output_names=output_names)
    return atomic_save(converted, Path(out_path)), repairs


def export_fp16(
    fp32_path: str | Path,
    out_path: str | Path,
    *,
    output_names: Sequence[str] | None = None,
) -> Path:
    """Convert *fp32_path* to a float16 artifact at *out_path*."""
    return export_fp16_with_record(fp32_path, out_path, output_names=output_names)[0]


__all__ = [
    "FP16_CONVERSION_PARAMS",
    "FP16_CONVERSION_VERSION",
    "FP16_VERSION_METADATA_KEY",
    "atomic_save",
    "convert_fp16_model",
    "convert_fp16_model_with_record",
    "export_fp16",
    "export_fp16_with_record",
    "read_fp16_conversion_version",
]
