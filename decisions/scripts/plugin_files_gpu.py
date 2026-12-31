"""Compare the fp32 and fp16 files of the plugin on each GPU EP with the fp32 file on the CPU EP (ADR-B355).

    uv run python decisions/scripts/plugin_files_gpu.py <EP,EP> <..._fp32.onnx> [<..._fp32.onnx> ...]

The fp16 file is beside the fp32 file. The input is one batch of random numbers with seed 1. Each line gives the file, the
EP that ran, the precision, and two numbers for each output: the share of the values that differ by more than 5 % of
(the largest value + 0.01), and the largest difference as a part of the same number. The limit of the share is 0.01.
"""
import json
import sys

import numpy as np
from skellytracker.core.eps import build_session

for full in sys.argv[2:]:
    session = build_session(full, execution_provider="cpu")[0]
    name, shape = session.get_inputs()[0].name, session.get_inputs()[0].shape
    batch = np.random.default_rng(1).uniform(-2, 2, shape).astype(np.float32)
    if session.get_outputs()[0].name == "boxes":
        batch = (batch + 2) * 63.75
    expected = session.run(None, {name: batch})
    for ep in sys.argv[1].split(","):
        for precision in ("fp32", "fp16"):
            other, result = build_session(full.replace("_fp32", f"_{precision}"), execution_provider=ep)
            found = other.run(None, {name: batch})
            shares, largest = [], []
            for a, b in zip(expected, found, strict=True):
                part = np.abs(a - b) / (np.abs(a).max() + 0.01)
                shares.append(float((~(part <= 0.05)).mean()))
                largest.append(float(part.max()))
            print(json.dumps([full.rsplit("/", 1)[-1], result.used_ep, precision, shares, largest]), flush=True)
