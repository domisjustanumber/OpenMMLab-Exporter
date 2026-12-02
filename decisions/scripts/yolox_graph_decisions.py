"""Measure the YOLOX graph decisions against the raw export of d29fbc1 (ADR-NE8G, ADR-CD9M).

    uv run python decisions/scripts/yolox_graph_decisions.py <raw b3 fp32> <input .npy> <work folder>

The raw file is `yolox-person-m_b3_fp32.onnx` of the export chain at commit d29fbc1. The input is
the 3-image array of trial_export.py (ADR-A6P2). The script exports `m` b3 with the current adapter
in the container, makes the fp16 file, and prints the differences as JSON.
"""
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from skellytracker.core.eps import build_session

from openmmlab_exporter.export.chain import raw_export, to_fp16

raw, x, work = Path(sys.argv[1]), np.load(sys.argv[2]), Path(sys.argv[3])
work.mkdir(parents=True, exist_ok=True)
new32, new16 = work / "yolox-person-m_b3_fp32.onnx", work / "yolox-person-m_b3_fp16.onnx"
raw_export("yolox-person", "m", 3, new32)
to_fp16(new32, new16)

ort.preload_dlls()
cpu = lambda p: ort.InferenceSession(str(p), providers=["CPUExecutionProvider"]).run(None, {"input": x})
raw_boxes, raw_scores = cpu(raw)
# The upstream rule: the score of the best class; the person score where class 0 is the best class.
ref_scores = np.where(raw_scores.argmax(-1) == 0, raw_scores[..., 0], 0.0)
boxes, scores = cpu(new32)
result = {
    "onnxruntime": ort.__version__,
    "nodes": {k: len(onnx.load(str(p), load_external_data=False).graph.node)
              for k, p in (("raw_fp32", raw), ("fp32", new32), ("fp16", new16))},
    "scores_shape": list(scores.shape),
    "fp32_cpu": {"boxes_vs_raw": float(np.abs(boxes - raw_boxes).max()),
                 "scores_vs_upstream_rule": float(np.abs(scores - ref_scores).max()),
                 "boxes_kept_nonzero": int((scores > 0).sum()), "boxes_total": int(scores.size)},
}
for ep in ("cuda", "trt-rtx"):
    session, report = build_session(str(new16), execution_provider=ep)
    b16, s16 = session.run(None, {"input": x})
    result[ep] = {"cpu_nodes": report.cpu_nodes, "cpu_op_types": sorted(report.cpu_op_types),
                  "fp16_vs_fp32_cpu": {"boxes": float(np.abs(b16 - boxes).max()),
                                       "scores": float(np.abs(s16 - scores).max())}}
print(json.dumps(result, indent=1))
