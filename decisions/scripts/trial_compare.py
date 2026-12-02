"""Trial comparison on the host: the ONNX files on the CPU EP of the skellytracker ONNX Runtime (ADR-A6P2).

Run from a copy in temp/trial/ after trial_export.py: uv run python temp/trial/compare.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

OUT = Path(__file__).parent / "out"
GATES = {"simcc_x": 0.01, "simcc_y": 0.01, "boxes": 0.05, "scores": 0.0001}
FILES = {"rtmw": ["simcc_x", "simcc_y"], "yolox": ["boxes", "scores"]}
ort.preload_dlls()
result, ok = {"onnxruntime": ort.__version__}, True
for model, outputs in FILES.items():
    sess = ort.InferenceSession(str(OUT / f"{model}.onnx"), providers=["CPUExecutionProvider"])
    x = np.load(OUT / f"{model}_input.npy")
    ref = {o: np.load(OUT / f"{model}_{o}.npy") for o in outputs}
    got3 = dict(zip(outputs, sess.run(outputs, {"input": x})))
    got1 = {o: np.concatenate([sess.run([o], {"input": x[i:i + 1]})[0] for i in range(len(x))]) for o in outputs}
    for o in outputs:
        for batch, got in (("batch3", got3), ("batch1", got1)):
            diff = float(np.abs(got[o] - ref[o]).max())
            passed = diff <= GATES[o]
            ok &= passed
            result[f"{model}.{o}.{batch}"] = {"max_abs_diff": diff, "gate": GATES[o], "pass": passed}
print(json.dumps(result, indent=2))
sys.exit(0 if ok else 1)
