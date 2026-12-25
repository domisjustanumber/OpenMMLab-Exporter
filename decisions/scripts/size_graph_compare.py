"""Compare the graph facts of each size of one family with a reference size of the same batch and precision.

    uv run python decisions/scripts/size_graph_compare.py <folder of the ONNX files> <model_id> <reference size>

It uses ``facts`` of the decided script rtmw_m_graph_compare.py (ADR-537T), which does not change.
It prints the facts that differ, and the op counts that differ, as JSON.
"""
import contextlib
import functools
import io
import json
import sys
import tempfile
from pathlib import Path

folder, family, reference = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
with tempfile.TemporaryDirectory() as empty, contextlib.redirect_stdout(io.StringIO()):
    sys.argv[1:] = [empty, empty]  # the decided script compares at import; an empty folder gives no pairs
    import rtmw_m_graph_compare as g

facts = functools.cache(g.facts)  # the reference file is in many pairs
report = []
for a in sorted(folder.glob(f"{family}-*.onnx")):
    size, rest = a.name[len(family) + 1:].split("_", 1)
    if size == reference:
        continue
    b = folder / f"{family}-{reference}_{rest}"
    (fa, oa, na), (fb, ob, nb) = facts(a), facts(b)
    report.append({"pair": [a.name, b.name], "nodes": [na, nb],
                   "differences": {k: [fa[k], fb[k]] for k in fa if fa[k] != fb.get(k)},
                   "op_count_changes": {k: [oa[k], ob[k]] for k in sorted(set(oa) | set(ob)) if oa[k] != ob[k]}})
if not report:
    sys.exit("no pair of files")
print(json.dumps(report, indent=1))
