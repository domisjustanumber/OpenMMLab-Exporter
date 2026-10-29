"""Time the RTMO graphs with and without the masked-score step on the GPU (decision 0060, 2026-10-29).

This script uses ASD-STE100 Simplified Technical English. It reads the graphs that
``rtmo_masked_score_check.py`` writes to ``--work`` (``<size>_b<batch>_<precision>_{orig,new}.onnx``).
When the graphs of a size are not there, it makes them with the same function. It writes only to
``--work``.

Each graph runs in its own ``CUDAExecutionProvider`` session, one session at a time. The input is the
host ``fit`` of the first 30 COCO val2017 images (sorted by name), in batches. One round is 20 warm-up
runs and 100 timed runs. There are six rounds. Each round times the graphs in the opposite order of
the round before. The result is the median time of one batch. Two rounds are not sufficient: the
rounds of the t batch-1 fp16 graphs go from 5 to 7 ms.

Usage: uv run python notes/decisions/scripts/rtmo_masked_score_bench.py --work <folder>
    --images <val2017 folder> [--sizes t,m,l]
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from rtmo_masked_score_check import fit, make_graphs  # this folder; it also puts the repository on sys.path
from rtmo.identity import BY_SIZE  # after the import above, which sets sys.path

IMAGES = 30
WARM_UP = 20
RUNS = 100
ROUNDS = 6


def time_graph(path: Path, batches: list[np.ndarray]) -> list[float]:
    session = ort.InferenceSession(str(path), providers=["CUDAExecutionProvider"])
    assert session.get_providers()[0] == "CUDAExecutionProvider"
    for i in range(WARM_UP):
        session.run(None, {"input": batches[i % len(batches)]})
    times = []
    for i in range(RUNS):
        start = time.perf_counter()
        session.run(None, {"input": batches[i % len(batches)]})
        times.append((time.perf_counter() - start) * 1e3)
    del session
    gc.collect()
    return times


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--sizes", default="t,m,l")
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    ort.preload_dlls()
    files = sorted(args.images.glob("*.jpg"))[:IMAGES]
    results = {}
    for size in args.sizes.split(","):
        if not (args.work / f"{size}_b3_fp16_new.onnx").is_file():
            make_graphs(size, args.work)
        side = BY_SIZE[size].input_height
        inputs = np.stack([fit(cv2.imread(str(f)), side) for f in files])
        for batch in (1, 3):
            batches = [np.ascontiguousarray(inputs[i:i + batch]) for i in range(0, IMAGES, batch)]
            for precision in ("fp32", "fp16"):
                kinds = ("orig", "new")
                times = {kind: [] for kind in kinds}
                medians = {kind: [] for kind in kinds}
                for round_index in range(ROUNDS):
                    for kind in kinds if round_index % 2 == 0 else kinds[::-1]:
                        measured = time_graph(args.work / f"{size}_b{batch}_{precision}_{kind}.onnx", batches)
                        times[kind] += measured
                        medians[kind].append(float(np.median(measured)))
                key = f"{size}_b{batch}_{precision}"
                results[key] = {kind: {"median_ms": float(np.median(times[kind])), "round_medians_ms": medians[kind]}
                                for kind in kinds}
                print(key, " | ".join(f"{kind} {results[key][kind]['median_ms']:.2f} ms" for kind in kinds), flush=True)
                (args.work / "masked_score_bench.json").write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
