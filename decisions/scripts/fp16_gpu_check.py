"""Compare each fp16 file with its fp32 file on GPU EPs, with real inputs.

    PYTHONPATH=. uv run python decisions/scripts/fp16_gpu_check.py <family> <export root> <coco folder> <count> <eps> [<size> ...]

The CPU EP computes fp16 nodes in fp32, so it hides an fp16 overflow. `<eps>` is a comma list of EP
keys, for example `cuda,trt-rtx`. The inputs are COCO val2017: `<count>` labelled persons for a
keypoint family, `<count>` images for `yolox-person`. Each file is the published b3 file. It prints JSON lines.
"""
import importlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from skellytracker.core.detectors.processing.pre.preprocess import preprocess_image
from skellytracker.core.detectors.processing.pre.resize_affine_crop import roi_from_box
from skellytracker.core.eps import build_session
from skellytracker.core.model_spec.loader import load_sidecar

from openmmlab_exporter.families import package_name


def samples(coco: Path, count: int, persons: bool):
    """(image path, box or None) of a fixed random choice."""
    found = json.loads((coco / "annotations/person_keypoints_val2017.json").read_text(encoding="utf-8"))["annotations"]
    found = [a for a in found if a["num_keypoints"] > 0 and not a["iscrowd"]]
    if not persons:
        found = list({a["image_id"]: a for a in found}.values())
    for i in np.random.default_rng(1).permutation(len(found))[:count]:
        x, y, w, h = found[i]["bbox"]
        yield str(coco / "images/val2017" / f"{found[i]['image_id']:012d}.jpg"), (x, y, x + w, y + h) if persons else None


def run(path: Path, ep: str, tensors: np.ndarray) -> tuple[dict, int]:
    session, report = build_session(str(path), execution_provider=ep)
    assert report.used_ep == ep, report
    names, feed = [o.name for o in session.get_outputs()], session.get_inputs()[0].name
    parts = [session.run(None, {feed: tensors[i:i + 3]}) for i in range(0, len(tensors), 3)]
    return {n: np.concatenate([p[k] for p in parts]) for k, n in enumerate(names)}, report.cpu_nodes


def compare(full: dict, half: dict) -> dict:
    """Score and position differences. SimCC: the raw score and whole bins. YOLOX: rows with an fp32 score of 0.3 or more."""
    if "simcc_x" in full:
        score = [np.minimum(o["simcc_x"].max(2), o["simcc_y"].max(2)) for o in (full, half)]
        bins = np.maximum(*(np.abs(full[n].argmax(2) - half[n].argmax(2)) for n in ("simcc_x", "simcc_y")))
        extra = {"points_over_1_bin": float((bins > 1).mean())}
    else:
        name_s, name_b = (next(n for n in full if n.startswith(w)) for w in ("score", "box"))
        score = [o[name_s].reshape(len(o[name_s]), -1) for o in (full, half)]
        rows = score[0] >= 0.3
        extra = {"rows": int(rows.sum()), "box_max_px": float(np.abs(full[name_b] - half[name_b]).reshape(*rows.shape, 4)[rows].max())}
    d = np.abs(score[0] - score[1])
    return {"finite": all(bool(np.isfinite(v).all()) for v in half.values()), "score_mean": [float(s.mean()) for s in score],
            "score_max_diff": float(d.max()), "score_median_diff": float(np.median(d)), "score_p99_diff": float(np.quantile(d, 0.99)),
            "items_over_0.05": float((d.max(1) > 0.05).mean()), **extra}


if __name__ == "__main__":
    family, root, coco, count, eps, *sizes = sys.argv[1:]
    adapter, root = importlib.import_module(package_name(family)), Path(root)
    sidecar = load_sidecar(root / adapter.FOLDER / f"{family}.yaml", root, root)
    items = [(cv2.imread(path), box and roi_from_box(box)) for path, box in samples(Path(coco), int(count), sidecar.keypoint is not None)]
    for size in sizes or adapter.SIZES:
        tensors = np.stack([preprocess_image(frame, sidecar, size, "fp32", roi)[0] for frame, roi in items])
        for ep in eps.split(","):
            (full, _), (half, cpu_nodes) = (run(root / adapter.FOLDER / f"{family}-{size}_b3_{p}.onnx", ep, tensors) for p in ("fp32", "fp16"))
            print(json.dumps({"size": size, "ep": ep, "items": len(tensors), "fp16_cpu_nodes": cpu_nodes, **compare(full, half)}), flush=True)
