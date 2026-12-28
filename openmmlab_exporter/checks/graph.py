"""Compare the graph facts of each size of one family with a reference size of the same batch and precision.

    uv run python -m openmmlab_exporter.checks.graph <export root> <family> <reference size>

The facts are those of the graph review (exporter guide, features/graph-review.md). For each fp16 file they
have the nodes on the CPU EP for the GPU EPs. The command prints the facts and the op counts that differ, as
JSON. It reads the structure only, not the weights.
"""

from __future__ import annotations

import functools
import json
import sys
from collections import Counter
from pathlib import Path

import onnx
from onnx import TensorProto
from skellytracker.core.eps import build_session

from openmmlab_exporter.export.chain import BATCHES, file_name
from openmmlab_exporter.families import adapter

GPU_EPS = ("cuda", "trt-rtx")
PRE_OPS = {"Sub", "Div", "Mul", "Add"}
TAIL_OPS = {"NonMaxSuppression", "TopK"}


def _io(value) -> dict:
    tensor = value.type.tensor_type
    shape = [d.dim_value if d.HasField("dim_value") else d.dim_param for d in tensor.shape.dim]
    return {"name": value.name, "dtype": TensorProto.DataType.Name(tensor.elem_type), "dims": shape}


def _placement(path: Path) -> dict:
    reports = {ep: build_session(str(path), execution_provider=ep)[1] for ep in GPU_EPS}
    return {ep: {"cpu_nodes": r.cpu_nodes, "cpu_op_types": sorted(r.cpu_op_types)} for ep, r in reports.items()}


@functools.cache  # the reference file is in many pairs
def facts(path: Path) -> tuple[dict, Counter]:
    """The facts, and the count of each op type."""
    model = onnx.load(str(path), load_external_data=False)
    graph, weights = model.graph, {t.name for t in model.graph.initializer}
    first = [n for n in graph.node if set(n.input) & {i.name for i in graph.input}]
    ops = Counter(n.op_type for n in graph.node)
    return {
        "ir_version": model.ir_version, "opset": {o.domain or "ai.onnx": o.version for o in model.opset_import},
        "producer": f"{model.producer_name} {model.producer_version}",
        "inputs": [_io(i) for i in graph.input if i.name not in weights],
        "outputs": [_io(o) for o in graph.output],
        "op_types": sorted(ops),
        "first_nodes": [f"{n.op_type}:{n.name}" for n in first],
        "pre_ops_at_input": sorted({n.op_type for n in first} & PRE_OPS),
        "tail_ops": sorted(ops.keys() & TAIL_OPS),
        "placement": _placement(path) if path.name.endswith("_fp16.onnx") else None,
    }, ops


def compare(path: Path, reference: Path) -> dict:
    (ours, our_ops), (theirs, their_ops) = facts(path), facts(reference)
    return {"pair": [path.name, reference.name], "nodes": [our_ops.total(), their_ops.total()],
            "differences": {k: [ours[k], theirs[k]] for k in ours if ours[k] != theirs[k]},
            "op_count_changes": {k: [our_ops[k], their_ops[k]] for k in sorted(our_ops | their_ops) if our_ops[k] != their_ops[k]}}


if __name__ == "__main__":
    root, family, base = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    values = adapter(family)
    if base not in values.SIZES:
        sys.exit(f"{family} has no size {base}")
    print(json.dumps([
        compare(*(root / values.FOLDER / file_name(family, s, batch, precision) for s in (size, base)))
        for size in values.SIZES if size != base for batch in BATCHES for precision in ("fp32", "fp16")
    ], indent=1))
