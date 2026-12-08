"""Compare the graph facts of each rtmw-wholebody133 m file with the l-256 file of the same batch and precision (ADR-M007 item 11).

    uv run python decisions/scripts/rtmw_m_graph_compare.py <folder of the l-256 files> <folder of the m files>

The facts are the facts of the graph review (exporter guide, features/graph-review.md): IR version,
opset, producer, inputs, outputs, op types, the consumers of the input, normalization ops at the
input, NMS or TopK nodes, and for each fp16 file the nodes on the CPU EP for the GPU EPs. The script
prints the facts that differ, and the op counts that differ. It reads the structure only
(onnx.load with load_external_data=False). It prints JSON.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import onnx
from onnx import TensorProto
from skellytracker.core.eps import build_session

GPU_EPS = ("cuda", "trt-rtx")
PRE_OPS = {"Sub", "Div", "Mul", "Add"}
TAIL_OPS = {"NonMaxSuppression", "TopK"}


def io(value):
    shape = [d.dim_value if d.HasField("dim_value") else d.dim_param for d in value.type.tensor_type.shape.dim]
    return {"name": value.name, "dtype": TensorProto.DataType.Name(value.type.tensor_type.elem_type), "dims": shape}


def facts(path):
    m = onnx.load(str(path), load_external_data=False)
    g = m.graph
    inputs = {i.name for i in g.input}
    first = [n for n in g.node if set(n.input) & inputs]
    out = {
        "ir_version": m.ir_version, "opset": {o.domain or "ai.onnx": o.version for o in m.opset_import},
        "producer": f"{m.producer_name} {m.producer_version}",
        "inputs": [io(i) for i in g.input if i.name not in {t.name for t in g.initializer}],
        "outputs": [io(o) for o in g.output],
        "op_types": sorted({n.op_type for n in g.node}),
        "first_nodes": [f"{n.op_type}:{n.name}" for n in first],
        "pre_ops_at_input": sorted({n.op_type for n in first} & PRE_OPS),
        "tail_ops": sorted({n.op_type for n in g.node} & TAIL_OPS),
    }
    if path.name.endswith("_fp16.onnx"):
        out["placement"] = {}
        for ep in GPU_EPS:
            _, report = build_session(str(path), execution_provider=ep)
            out["placement"][ep] = {"cpu_nodes": report.cpu_nodes, "cpu_op_types": sorted(report.cpu_op_types)}
    return out, Counter(n.op_type for n in g.node), len(g.node)


old, new = Path(sys.argv[1]), Path(sys.argv[2])
report = []
for a in sorted(old.glob("rtmw-wholebody133-l-256_*.onnx")):
    b = new / a.name.replace("-l-256_", "-m_")
    (fa, oa, na), (fb, ob, nb) = facts(a), facts(b)
    report.append({"pair": [a.name, b.name], "nodes": [na, nb],
                   "differences": {k: [fa[k], fb[k]] for k in fa if fa[k] != fb.get(k)},
                   "op_count_changes": {k: [oa[k], ob[k]] for k in sorted(set(oa) | set(ob)) if oa[k] != ob[k]}})
print(json.dumps(report, indent=1))
