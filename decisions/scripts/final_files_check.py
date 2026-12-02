"""Check the final files against their lineage records, and the fp16 GPU placement (ADR-1MZ7).

    uv run python decisions/scripts/final_files_check.py exports

For each record of each `lineage.json` under the export root, the script compares the SHA-256 and
the size with the bytes on disk. For each fp16 file, it builds a session on the skellytracker EPs
`cuda` and `trt-rtx` and records the nodes on the CPU EP. It prints JSON.
"""
import hashlib
import json
import sys
from pathlib import Path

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
        result[record["file"]] = row
print(json.dumps(result, indent=1))
