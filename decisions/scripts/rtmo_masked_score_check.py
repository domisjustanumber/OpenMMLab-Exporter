"""Check the RTMO masked-score step on the cached raw exports (decision 0060, 2026-10-29).

This script uses ASD-STE100 Simplified Technical English. It reads ``build/raw/`` and COCO val2017. It
writes only to ``--work``.

For each size it makes the batch axis of ``build/raw/rtmo-body7-<size>_b1_fp32.onnx`` dynamic again
(the form that the container gives). Then it runs the export steps of ``rtmo.export`` on the host:
``onnx_convert.masked_score.fix_masked_score``, ``specialize_batch`` to batch 1, 2 and 3, and
``onnx_convert.fp16`` for each batch. It also makes the same graphs without the masked-score step
("orig"). It checks:

1. ``rtmo.contract.validate`` accepts every new fp32 and fp16 graph and rejects every orig graph.
2. The rows above 0.1 of image ``i`` in the batch-2 and batch-3 graphs are the rows of the batch-1
   graph on image ``i`` alone (count, ``dets`` and ``keypoints`` within 1e-3).
3. The new batch-1 graph gives the orig batch-1 graph, except the score of the pad row. The pad row
   is the last row when its new score is 0. When ``keep_top_k`` clips the rows, there is no pad row.
   It counts the orig pad rows above 0.1.
4. The orig batch-3 graph against the new batch-1 graph: the batch defect.

All sessions use ``CPUExecutionProvider``, so the checks 2 and 3 can be exact. The input is the host
``fit`` of the first ``--count`` val2017 images (sorted by name). fp16 uses the first
``--fp16-count`` images, because fp16 is slow on the CPU.

Usage: uv run python notes/decisions/scripts/rtmo_masked_score_check.py --work <folder>
    --images <val2017 folder> [--sizes t,m] [--count 300] [--fp16-count 36]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort

R = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(R))
from onnx_convert import fp16, masked_score  # noqa: E402
from onnx_convert.batch import specialize_batch  # noqa: E402
from rtmo import contract  # noqa: E402
from rtmo.identity import BY_SIZE  # noqa: E402

THRESHOLD = 0.1
TOLERANCE = 1e-3
BATCHES = (1, 2, 3)


def fit(img: np.ndarray, side: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = min(side / w, side / h)
    m = np.array([[s, 0, (side - w * s) / 2], [0, s, (side - h * s) / 2]])
    out = cv2.warpAffine(img, m, (side, side), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                         borderValue=(114, 114, 114))
    return out.transpose(2, 0, 1).astype(np.float32)


def session(path: Path) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.log_severity_level = 3
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def rows(dets: np.ndarray, keypoints: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The rows above the threshold, sorted by score, then x1, then y1."""
    keep = dets[:, 4] > THRESHOLD
    dets, keypoints = dets[keep], keypoints[keep]
    order = np.lexsort((dets[:, 1], dets[:, 0], -dets[:, 4]))
    return dets[order], keypoints[order]


def same(a, b) -> tuple[bool, float]:
    (dets_a, kpts_a), (dets_b, kpts_b) = a, b
    if len(dets_a) != len(dets_b):
        return False, float("inf")
    if not len(dets_a):
        return True, 0.0
    diff = max(float(np.abs(dets_a - dets_b).max()), float(np.abs(kpts_a - kpts_b).max()))
    return diff <= TOLERANCE, diff


def make_graphs(size: str, work: Path) -> dict[tuple[str, int, str], Path]:
    raw = R / "build" / "raw" / f"rtmo-body7-{size}_b1_fp32.onnx"
    model = onnx.load(str(raw))
    for value in [*model.graph.input, *model.graph.output]:
        dim = value.type.tensor_type.shape.dim[0]
        dim.ClearField("dim_value")
        dim.dim_param = "batch"
    dynamic = {"orig": work / f"{size}_dyn_orig.onnx", "new": work / f"{size}_dyn_new.onnx"}
    onnx.save(model, str(dynamic["orig"]))
    print(size, "row TopK:", masked_score.fix_masked_score(dynamic["orig"], dynamic["new"]))
    graphs = {}
    for kind, source in dynamic.items():
        for batch in BATCHES:
            fp32 = work / f"{size}_b{batch}_fp32_{kind}.onnx"
            specialize_batch(source, fp32, batch)
            half, _ = fp16.export_fp16_with_record(fp32, work / f"{size}_b{batch}_fp16_{kind}.onnx",
                                                   output_names=list(contract.OUTPUT_NAMES))
            graphs[(kind, batch, "fp32")] = fp32
            graphs[(kind, batch, "fp16")] = Path(half)
    return graphs


def check_size(size: str, work: Path, files: list[Path], fp16_count: int) -> dict:
    identity = BY_SIZE[size]
    graphs = make_graphs(size, work)
    result: dict = {"contract": {}}
    for (kind, batch, precision), path in sorted(graphs.items()):
        problems = contract.validate(onnx.load(str(path)), identity, batch)
        result["contract"][f"{kind}_b{batch}_{precision}"] = "ok" if not problems else problems[0][:80]

    side = identity.input_height

    def images(start: int, count: int) -> np.ndarray:
        return np.stack([fit(cv2.imread(str(f)), side) for f in files[start:start + count]])

    for precision in ("fp32", "fp16"):
        count = len(files) if precision == "fp32" else min(fp16_count, len(files))
        new1 = session(graphs[("new", 1, precision)])
        orig1 = session(graphs[("orig", 1, precision)])
        reference, pad_rows, b1_equal = [], 0, 0
        for i in range(count):
            x = images(i, 1)
            dets, kpts = new1.run(None, {"input": x})
            old_dets, old_kpts = orig1.run(None, {"input": x})
            reference.append(rows(dets[0], kpts[0]))
            # A kept row scores 0.1 or more, so a new score of 0 marks the pad row. When keep_top_k
            # clips the rows, there is no pad row and the last row is a real row.
            pad = dets[0, -1, 4] == 0
            scored = slice(None, -1) if pad else slice(None)
            equal = (dets.shape == old_dets.shape and np.array_equal(kpts, old_kpts)
                     and np.array_equal(dets[0, :, :4], old_dets[0, :, :4])
                     and np.array_equal(dets[0, scored, 4], old_dets[0, scored, 4]))
            b1_equal += bool(equal)
            pad_rows += bool(pad and old_dets[0, -1, 4] > THRESHOLD)
        block = {"images": count, "new_b1_equals_orig_b1_except_the_pad_score": f"{b1_equal}/{count}",
                 "orig_b1_pad_rows_above_threshold": pad_rows,
                 "rows_above_threshold": int(sum(len(r[0]) for r in reference))}
        for kind, batch in (("new", 2), ("new", 3), ("orig", 3)):
            graph = session(graphs[(kind, batch, precision)])
            used = count - count % batch
            equal, worst, bad = 0, 0.0, []
            for start in range(0, used, batch):
                dets, kpts = graph.run(None, {"input": images(start, batch)})
                for item in range(batch):
                    ok, diff = same(rows(dets[item], kpts[item]), reference[start + item])
                    equal += ok
                    worst = max(worst, diff) if ok else worst
                    if not ok and len(bad) < 3:
                        bad.append(files[start + item].name)
            block[f"{kind}_b{batch}_equals_new_b1"] = {"equal": f"{equal}/{used}", "max_diff": worst, "first_bad": bad}
        result[precision] = block
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--sizes", default="t,m")
    parser.add_argument("--count", type=int, default=300)
    parser.add_argument("--fp16-count", type=int, default=36)
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    ort.preload_dlls()
    files = sorted(args.images.glob("*.jpg"))[:args.count]
    for size in args.sizes.split(","):
        result = check_size(size, args.work, files, args.fp16_count)
        (args.work / f"masked_score_check_{size}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        print(size, json.dumps(result, indent=1), flush=True)


if __name__ == "__main__":
    main()
