"""Compare the graph facts of each rtmw-wholebody133 l-256 and l-384 file with the m file of the same batch and precision (ADR-W1Z7 item 13).

    uv run python decisions/scripts/rtmw_l_graph_compare.py <folder of the rtmw files>

It uses ``facts`` of the decided script rtmw_m_graph_compare.py (ADR-537T), which does not change.
It prints the facts that differ, and the op counts that differ, as JSON.
"""
import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

folder = Path(sys.argv[1])
with tempfile.TemporaryDirectory() as empty, contextlib.redirect_stdout(io.StringIO()):
    sys.argv[1:] = [empty, empty]  # the decided script compares at import; an empty folder gives no pairs
    import rtmw_m_graph_compare as g

report = []
for size in ("l-256", "l-384"):
    for a in sorted(folder.glob(f"rtmw-wholebody133-{size}_*.onnx")):
        b = folder / a.name.replace(f"-{size}_", "-m_")
        (fa, oa, na), (fb, ob, nb) = g.facts(a), g.facts(b)
        report.append({"pair": [a.name, b.name], "nodes": [na, nb],
                       "differences": {k: [fa[k], fb[k]] for k in fa if fa[k] != fb.get(k)},
                       "op_count_changes": {k: [oa[k], ob[k]] for k in sorted(set(oa) | set(ob)) if oa[k] != ob[k]}})
print(json.dumps(report, indent=1))
