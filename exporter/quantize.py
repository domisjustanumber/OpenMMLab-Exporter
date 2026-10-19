"""Precision conversions for exported fp32 ONNX artifacts (host-side).

- fp16: float16 graph conversion keeping fp32 model I/O (like Ultralytics
  ``quantize=16``), with a topological re-sort because fp16 cast nodes can
  serialize after their consumers.
"""

from __future__ import annotations

import os
import re
import warnings
from pathlib import Path

import onnx

try:
    from onnxconverter_common.float16 import convert_float_to_float16
except ImportError:  # pragma: no cover - dependency is declared in pyproject
    convert_float_to_float16 = None


# ---------------------------------------------------------------------------
# fp16
# ---------------------------------------------------------------------------


# onnxconverter-common emits one UserWarning per constant it clamps into the
# fp16-safe range, which floods the export log for models with many tiny
# conv/attention weights. These clamps are expected (values below ~1e-7 would
# otherwise underflow/denormalize), so they are counted and reported once.
_CLAMP_WARNING = re.compile(r"the float32 number .* will be truncated to .*")


def _convert_float_to_float16(model: onnx.ModelProto) -> onnx.ModelProto:
    """``convert_float_to_float16`` with clamp warnings collapsed to one line."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.filterwarnings(
            "always",
            message=_CLAMP_WARNING.pattern,
            category=UserWarning,
            module=r"onnxconverter_common\.float16",
        )
        converted = convert_float_to_float16(model, keep_io_types=True)
    clamped = 0
    for warning in caught:
        if _CLAMP_WARNING.fullmatch(str(warning.message)):
            clamped += 1
        else:  # keep unrelated converter warnings visible
            warnings.warn_explicit(
                warning.message, warning.category, warning.filename, warning.lineno
            )
    if clamped:
        print(
            f"fp16 conversion clamped {clamped} constant value(s) into fp16's "
            "representable range (tiny magnitudes -> +/-1e-7, large -> +/-1e4)"
        )
    return converted


def _iter_graphs(graph: onnx.GraphProto):
    """Yield ``graph`` and every nested subgraph it contains."""
    stack = [graph]
    while stack:
        current = stack.pop()
        yield current
        for node in current.node:
            for attribute in node.attribute:
                if attribute.HasField("g"):
                    stack.append(attribute.g)
                stack.extend(attribute.graphs)


def _align_cast_output_types(graph: onnx.GraphProto) -> int:
    """Retarget pre-existing ``Cast`` nodes whose output value_info is now fp16.

    ``convert_float_to_float16`` rewrites every FLOAT value_info entry to
    FLOAT16, including the output of Cast nodes that the source graph already
    contained (mmdeploy detection graphs cast int64 range tensors to float).
    It does not update those nodes' ``to`` attribute, so shape inference (and
    ONNX Runtime) see a Cast that promises FLOAT while the graph declares its
    output FLOAT16. Trust the rewritten declaration and retarget the Cast.

    Returns the number of Cast attributes changed.
    """
    changed = 0
    for current in _iter_graphs(graph):
        declared = {
            value.name: value.type.tensor_type.elem_type
            for value in (*current.value_info, *current.input, *current.output)
        }
        for node in current.node:
            if node.op_type != "Cast":
                continue
            to = next((attr for attr in node.attribute if attr.name == "to"), None)
            if to is None or to.i != onnx.TensorProto.FLOAT:
                continue
            if any(
                declared.get(output) == onnx.TensorProto.FLOAT16
                for output in node.output
            ):
                to.i = onnx.TensorProto.FLOAT16
                changed += 1
    return changed


def _sort_graph_nodes(graph: onnx.GraphProto) -> None:
    """In-place Kahn topological sort of graph.node (preserves initializer order)."""
    producers: dict[str, int] = {}
    for index, node in enumerate(graph.node):
        for output in node.output:
            producers[output] = index
    initializers = {init.name for init in graph.initializer}
    graph_inputs = {value.name for value in graph.input}
    nodes = list(graph.node)
    edges: dict[int, set[int]] = {i: set() for i in range(len(nodes))}
    indegree: dict[int, int] = {i: 0 for i in range(len(nodes))}
    for index, node in enumerate(nodes):
        for input_name in node.input:
            if input_name in initializers or input_name in graph_inputs:
                continue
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


def export_fp16(fp32_path: Path, out_path: Path) -> Path:
    """Convert an fp32 ONNX graph to fp16, keeping fp32 model I/O boundaries."""
    if convert_float_to_float16 is None:
        raise RuntimeError("onnxconverter-common is required for fp16 export")
    model = onnx.load(str(fp32_path))
    converted = _convert_float_to_float16(model)
    _align_cast_output_types(converted.graph)
    _sort_graph_nodes(converted.graph)
    # full_check runs shape inference, which is what actually catches Cast
    # nodes whose `to` attribute contradicts the declared output type.
    onnx.checker.check_model(converted, full_check=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    onnx.save(converted, str(tmp_path))
    os.replace(tmp_path, out_path)
    print(f"wrote fp16 onnx: {out_path}")
    return out_path
