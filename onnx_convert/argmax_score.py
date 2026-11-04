"""Set the class score of an anchor to 0 when its top class is another class (YOLOX after the NMS cut).

This module uses ASD-STE100 Simplified Technical English. It is generic graph surgery. It has no
model-family code. It runs the graph once in onnxruntime (CPU, zero input) to read the shapes.

The upstream mmdet ``YOLOXHead.predict_by_feat`` (mmdet 3.3.0, ``yolox_head.py`` lines 307 to 313)
takes ``max_scores, labels = torch.max(sigmoid(cls), 1)`` over all classes. The score of the anchor is
``max_scores * sigmoid(obj)``, and its label is the argmax class. The ``score_class`` cut of
``onnx_convert.nms_cut`` gives ``scores = Gather(sigmoid(cls) * sigmoid(obj), score_class, axis=2)``.
That score also keeps an anchor whose top class is another class.

The surgery changes ``scores`` to the upstream score of the class:

``scores = (ArgMax(cls, axis=2) == score_class) ? Gather(cls * obj, score_class) : 0``

- ``cls`` is the input of the ``Mul`` that has the shape ``[N, A, C]`` of the product. The other input
  must have the shape ``[N, A, 1]`` (the objectness). The surgery finds both by the graph structure
  and by the shapes of the probe run, not by the tensor names.
- ``ArgMax`` gives the first index of the largest value. Opset 12 and later get
  ``select_last_index=0``. Opset 11 has no such attribute, and onnxruntime also gives the first index.
  Thus a tie of class ``score_class`` with another class keeps the score. ``torch.max`` does not
  promise the first index of a tie (its documentation). Then the upstream label can be the other
  class. The score value is the same in both cases.
- When the top class is ``score_class``, the score is ``cls[..., score_class] * obj``, bit for bit the
  value of the ``score_class`` cut.

The surgery renames the output of the ``Gather`` to ``/argmax_score/class_score``. It adds three
nodes (``/argmax_score/ArgMax``, ``/argmax_score/Equal`` and ``/argmax_score/Where``) and removes none.
It adds one initializer, the float32 scalar ``/argmax_score/zero``. ``Equal`` uses the index
initializer of the ``Gather``. The outputs keep their names, types and shapes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper

from .fp16 import atomic_save

# Part of the raw-export key of each family that uses this surgery. Bump it when the output changes.
ARGMAX_SCORE_VERSION = "argmax1"

SCORES = "scores"
PREFIX = "/argmax_score/"
ARGMAX_NODE = PREFIX + "ArgMax"
EQUAL_NODE = PREFIX + "Equal"
WHERE_NODE = PREFIX + "Where"
CLASS_SCORE = PREFIX + "class_score"
"""The new name of the ``Gather`` output: the score of the class before the mask."""


class ArgmaxScoreError(RuntimeError):
    """The graph does not have the ``score_class`` cut structure that this surgery expects."""


def _opset(model: onnx.ModelProto) -> int:
    return next(entry.version for entry in model.opset_import if entry.domain in ("", "ai.onnx"))


def _producers(graph: onnx.GraphProto) -> dict[str, onnx.NodeProto]:
    return {output: node for node in graph.node for output in node.output}


def _score_gather(graph: onnx.GraphProto, scores: str) -> tuple[onnx.NodeProto, int]:
    """The ``Gather`` that makes *scores*, and its class index."""
    gather = _producers(graph).get(scores)
    if gather is None or gather.op_type != "Gather":
        raise ArgmaxScoreError(f"{scores!r} is not made by a Gather (the score_class cut of nms_cut)")
    axis = next((helper.get_attribute_value(a) for a in gather.attribute if a.name == "axis"), 0)
    if axis not in (2, -1):
        raise ArgmaxScoreError(f"the Gather of {scores!r} has axis {axis}, expected the class axis 2")
    initializers = {initializer.name: initializer for initializer in graph.initializer}
    index = initializers.get(gather.input[1])
    if index is None or index.data_type != onnx.TensorProto.INT64 or list(index.dims):
        raise ArgmaxScoreError(f"the Gather of {scores!r} does not take an INT64 scalar initializer index")
    return gather, int(numpy_helper.to_array(index))


def _probe_shapes(model: onnx.ModelProto, names: list[str]) -> dict[str, tuple[int, ...]]:
    """Run *model* once on a zero input (CPU). Return the shape of each tensor in *names*."""
    probe = onnx.ModelProto()
    probe.CopyFrom(model)
    declared = {output.name for output in probe.graph.output}
    probe.graph.output.extend(onnx.ValueInfoProto(name=name) for name in names if name not in declared)
    initializers = {initializer.name for initializer in probe.graph.initializer}
    feeds = {}
    for graph_input in probe.graph.input:
        if graph_input.name in initializers:
            continue
        dims = [dim.dim_value or 1 for dim in graph_input.type.tensor_type.shape.dim]  # dynamic -> 1
        feeds[graph_input.name] = np.zeros(dims, np.float32)
    ort.preload_dlls()  # D13: every ORT session starts with this call
    session = ort.InferenceSession(probe.SerializeToString(), providers=["CPUExecutionProvider"])
    return {name: tuple(value.shape) for name, value in zip(names, session.run(names, feeds))}


def _class_tensor(model: onnx.ModelProto, product: str) -> tuple[str, int]:
    """The class-score input of the ``Mul`` that makes *product*, and the class count."""
    mul = _producers(model.graph).get(product)
    if mul is None or mul.op_type != "Mul":
        raise ArgmaxScoreError(f"the Gather data {product!r} is not made by a Mul (class x objectness)")
    shapes = _probe_shapes(model, [product, *mul.input])
    out = shapes[product]
    if len(out) != 3 or out[2] < 2:
        raise ArgmaxScoreError(f"the Mul output {product!r} has shape {list(out)}, expected [N, A, C] with C > 1")
    full = [name for name in mul.input if shapes[name] == out]
    other = [name for name in mul.input if shapes[name] == (*out[:2], 1)]
    if len(full) != 1 or len(other) != 1:
        found = {name: list(shapes[name]) for name in mul.input}
        raise ArgmaxScoreError(f"expected Mul inputs [N, A, C] and [N, A, 1], found {found}")
    return full[0], int(out[2])


def apply_argmax_score(model: onnx.ModelProto, *, scores: str = SCORES) -> dict:
    """Change *model* in place. Return ``{"class_tensor", "score_class", "classes"}`` as plain data.

    Raises:
        ArgmaxScoreError: When *scores* is not a graph output, when it is not a ``Gather`` on the class
            axis of a ``Mul`` of ``[N, A, C]`` class scores and ``[N, A, 1]`` objectness, or when the
            graph already has a name that the surgery adds.
        onnx.checker.ValidationError: When the changed graph fails ``full_check``.
    """
    graph = model.graph
    if scores not in {output.name for output in graph.output}:
        raise ArgmaxScoreError(f"{scores!r} is not a graph output")
    gather, score_class = _score_gather(graph, scores)
    cls, classes = _class_tensor(model, gather.input[0])
    if not 0 <= score_class < classes:
        raise ArgmaxScoreError(f"the Gather index {score_class} is not in [0, {classes})")
    taken = {name for node in graph.node for name in (node.name, *node.input, *node.output)}
    taken |= {initializer.name for initializer in graph.initializer}
    clashes = sorted(name for name in taken if name.startswith(PREFIX))
    if clashes:
        raise ArgmaxScoreError(f"the graph already has the names {clashes}")

    gather.output[0] = CLASS_SCORE
    zero = PREFIX + "zero"
    graph.initializer.append(numpy_helper.from_array(np.array(0.0, np.float32), zero))
    argmax_attributes = {"axis": 2, "keepdims": 0}
    if _opset(model) >= 12:
        argmax_attributes["select_last_index"] = 0
    top_class, is_class = PREFIX + "top_class", PREFIX + "is_class"
    nodes = [
        helper.make_node("ArgMax", [cls], [top_class], name=ARGMAX_NODE, **argmax_attributes),
        helper.make_node("Equal", [top_class, gather.input[1]], [is_class], name=EQUAL_NODE),
        helper.make_node("Where", [is_class, CLASS_SCORE, zero], [scores], name=WHERE_NODE),
    ]
    # After the Gather: cls comes before the Mul and the Gather, so the order stays topological.
    position = list(graph.node).index(gather) + 1
    for offset, node in enumerate(nodes):
        graph.node.insert(position + offset, node)
    onnx.checker.check_model(model, full_check=True)
    return {"class_tensor": cls, "score_class": score_class, "classes": classes}


def fix_argmax_score(src: Path, dst: Path, *, scores: str = SCORES) -> dict:
    """Write *src* with the argmax mask on *scores* to *dst*. Return the data of :func:`apply_argmax_score`."""
    model = onnx.load(str(src))
    info = apply_argmax_score(model, scores=scores)
    atomic_save(model, dst)
    return info


__all__ = [
    "ARGMAX_NODE",
    "ARGMAX_SCORE_VERSION",
    "CLASS_SCORE",
    "EQUAL_NODE",
    "WHERE_NODE",
    "ArgmaxScoreError",
    "apply_argmax_score",
    "fix_argmax_score",
]
