"""Check the final files against their lineage records, and the fp16 GPU placement (ADR-1MZ7).

    uv run python decisions/scripts/final_files_check.py exports

For each record of each `lineage.json` under the export root, the script compares the SHA-256 and
the size with the bytes on disk. For each fp16 file, it builds a session on the skellytracker EPs
`cuda` and `trt-rtx` and records the nodes on the CPU EP. For each b3 file, it converts the file to
b1, b2 and b6 with the skellytracker `static-batch-v1` conversion, runs each result on the CPU EP
and compares it with the b3 file. It prints JSON.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from skellytracker.core.detectors.generic import model_batch_convert
from skellytracker.core.eps import build_session

result = {}
for lineage in sorted(Path(sys.argv[1]).rglob("lineage.json")):
    for record in json.loads(lineage.read_text(encoding="utf-8"))["files"]:
        path = lineage.parent / record["file"]
        row = {"lineage_matches": hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"]
               and path.stat().st_size == record["size_bytes"]}
        if record["precision"] == "fp16":
            for ep in ("cuda", "trt-rtx"):
                _, report = build_session(str(path), execution_provider=ep)
                row[ep] = {"cpu_nodes": report.cpu_nodes, "cpu_op_types": sorted(report.cpu_op_types)}
        if record["batch"] == 3:
            cpu = lambda model: ort.InferenceSession(model, providers=["CPUExecutionProvider"])
            source = cpu(str(path))
            shape = source.get_inputs()[0].shape[1:]
            x = np.random.default_rng(0).random((6, *shape), np.float32)
            reference = source.run(None, {"input": x[:3]})
            for target in (1, 2, 6):
                try:
                    got = cpu(model_batch_convert(str(path), source_batch=3, target_batch=target)).run(
                        None, {"input": x[:target]})
                    n = min(target, 3)
                    diff = max(float(np.abs(g[:n] - r[:n]).max()) for g, r in zip(got, reference))
                    row[f"to_b{target}"] = {"converts": True, "max_abs_vs_b3": diff}
                except ValueError as error:
                    row[f"to_b{target}"] = {"converts": False, "error": str(error).splitlines()[0][:160]}
        result[record["file"]] = row
print(json.dumps(result, indent=1))
