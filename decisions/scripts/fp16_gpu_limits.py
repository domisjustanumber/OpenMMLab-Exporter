"""The comparison of fp16 with fp32 on a GPU EP, with the limits of skellyspecs ADR-V59Y, for the published b3 files.

    PYTHONPATH=. uv run python decisions/scripts/fp16_gpu_limits.py <family> <export root> <coco folder> <eps> <count> [<size> ...]

The inputs are the parity items and ``<count>`` COCO val2017 persons or images. ``<eps>`` is a comma
list of EP keys. The decode is that of the package, in model-input pixels, before the unprojection.
A file passes when the mean difference of each kind of score is 0.05 or smaller, and at most 10% of
the detections and at most 10% of the keypoints fail. The script prints one JSON line for each size
and EP. It exits with 1 when a file does not pass.
"""

import importlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import parity_reference as p
from fp16_gpu_check import run, samples
from skellytracker.core.detectors.processing.post.keypoint_decode_simcc import decode_simcc
from skellytracker.core.detectors.processing.post.keypoint_score_map import map_scores
from skellytracker.core.detectors.processing.post.object_selection_nms import decode_nms
from skellytracker.core.detectors.processing.pre.preprocess import preprocess_image
from skellytracker.core.detectors.processing.pre.resize_affine_crop import roi_from_box
from skellytracker.core.model_spec.loader import load_sidecar

from openmmlab_exporter.families import package_name

MEAN_LIMIT, SHARE_LIMIT = 0.05, 0.10


def verdict(pairs: int, scores: dict[str, float], shares: dict[str, tuple[int, int]]) -> bool:
    """``shares`` holds (failed, positions). A share with no position passes. A file with no pair fails."""
    return pairs > 0 and all(m <= MEAN_LIMIT for m in scores.values()) and all(f <= SHARE_LIMIT * n for f, n in shares.values())


def keypoint_failures(full: np.ndarray, half: np.ndarray, distance: float) -> tuple[int, int]:
    """(failed, positions). A point that is not finite in the two results is not a position."""
    given = [np.isfinite(v).all(-1) for v in (full, half)]
    far = np.hypot(*np.moveaxis(np.where(given[0][..., None] & given[1][..., None], full - half, 0.0), -1, 0)) > distance
    return int(((given[0] != given[1]) | far).sum()), int((given[0] | given[1]).sum())


def match(full: tuple, half: tuple) -> tuple[list[float], int, int]:
    """One input of a one-class detector: the score differences of the pairs, the failed pairs, the one-side rows."""
    (box_a, score_a), (box_b, score_b) = full, half
    order = sorted(((p.iou(a, b), j, k) for j, a in enumerate(box_a) for k, b in enumerate(box_b)), key=lambda t: -t[0])
    used_a, used_b, scores, failed = set(), set(), [], 0
    for overlap, j, k in order:
        if overlap > 0 and j not in used_a and k not in used_b:
            used_a.add(j), used_b.add(k)
            scores.append(abs(float(score_a[j]) - float(score_b[k])))
            failed += bool(overlap < 0.9 and np.abs(box_a[j] - box_b[k]).max() > 1.0)
    return scores, failed, len(box_a) + len(box_b) - 2 * len(scores)


def top_down(sidecar, size: str, full: dict, half: dict, shape) -> dict:
    """Each crop is a pair: the models have no crop score."""
    points, scores = [], []
    for out in (full, half):
        decoded = decode_simcc(out["simcc_x"], out["simcc_y"], shape)
        missing = ~(decoded["scores"] > 0)
        points.append(np.where(missing[..., None], np.nan, decoded["keypoints"]))
        scores.append(map_scores(np.where(missing, 0, decoded["scores"]), sidecar.sizes[size].score_map, sidecar.point_groups))
    crops = len(points[0])
    return {"pairs": crops, "one_side": 0, "score_means": {"keypoint": float(np.abs(scores[0].astype(np.float64) - scores[1]).mean())},
            "shares": {"detections": (0, crops), "keypoints": keypoint_failures(*points, max(1.0, 0.01 * float(np.hypot(*shape))))}}


def rows(sidecar, full: dict, half: dict, shape) -> dict:
    decode, classes = sidecar.object.decode, sidecar.object.classes
    found = [[decode_nms(o["boxes"][i], o["scores"][i], None, decode, classes, shape, None) for i in range(len(o["boxes"]))] for o in (full, half)]
    results = [match(*((r["boxes"].astype(np.float64), r["scores"]) for r in both)) for both in zip(*found, strict=True)]
    scores = [s for r in results for s in r[0]]
    failed, single = (sum(r[i] for r in results) for i in (1, 2))
    return {"pairs": len(scores), "one_side": single, "score_means": {"row": float(np.mean(scores)) if scores else float("nan")},
            "shares": {"detections": (failed + single, len(scores) + single), "keypoints": (0, 0)}}


def main(family: str, root: Path, coco: Path, eps: str, count: str, *sizes: str) -> bool:
    adapter = importlib.import_module(package_name(family))
    sidecar = load_sidecar(root / adapter.FOLDER / f"{family}.yaml", root, root)
    crops = sidecar.keypoint is not None
    if not crops:
        importlib.import_module("parity_yolox_sizes")  # it adds the 17th parity image
    images, by_key, _ = p.frames(coco)
    items = [(by_key[i.key], roi_from_box(box)) for i in images for _, box in i.persons] if crops else [(f, None) for f in by_key.values()]
    items += [(cv2.imread(path), box and roi_from_box(box)) for path, box in samples(coco, int(count), crops)]
    items = items[: len(items) // 3 * 3]
    passed = True
    for size in sizes or adapter.SIZES:
        tensors = np.stack([preprocess_image(frame, sidecar, size, "fp32", roi)[0] for frame, roi in items])
        for ep in eps.split(","):
            (full, _), (half, cpu_nodes) = (run(root / adapter.FOLDER / f"{family}-{size}_b3_{q}.onnx", ep, tensors) for q in ("fp32", "fp16"))
            found = top_down(sidecar, size, full, half, tensors.shape[2:]) if crops else rows(sidecar, full, half, tensors.shape[2:])
            passes = verdict(found["pairs"], found["score_means"], found["shares"])
            passed &= passes
            print(json.dumps({"size": size, "ep": ep, "inputs": len(items), "fp16_cpu_nodes": cpu_nodes, **found, "passes": passes}), flush=True)
    return passed


if __name__ == "__main__":
    sys.exit(not main(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), *sys.argv[4:]))
