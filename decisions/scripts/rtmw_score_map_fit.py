"""Fit the RTMW score map with score-map-fit-v1 and check fp16 (ADR-SW09).

    uv run python decisions/scripts/rtmw_score_map_fit.py <export root> <coco val2017 image folder> <coco_wholebody_val_v1.0.json> <execution provider>

The script runs the fp32 and the fp16 artifact of each size of rtmw-wholebody133 through the
skellytracker package (create_detector with the export root as the user root): the sidecar crop,
normalization, SimCC decode and unprojection, with ground-truth boxes and no flip test. It uses
KeypointDetections.raw_scores, so the score map of the sidecar does not change the fit. It then does
the steps of "Fit procedure" in post.keypoint.score_map and prints the result as JSON.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from skellytracker.core.detectors import create_detector
from skellytracker.core.detectors.processing.pre.resize_affine_crop import roi_from_box

# mmpose configs/_base_/datasets/coco_wholebody.py, sigmas, at 5408bc76f5b848cf925a0d1857899011d8c5b497.
SIGMAS = np.array([0.026, 0.025, 0.025, 0.035, 0.035, 0.079, 0.079, 0.072, 0.072, 0.062, 0.062, 0.107, 0.107, 0.087, 0.087, 0.089, 0.089, 0.068, 0.066, 0.066, 0.092, 0.094, 0.094, 0.042, 0.043, 0.044, 0.043, 0.04, 0.035, 0.031, 0.025, 0.02, 0.023, 0.029, 0.032, 0.037, 0.038, 0.043, 0.041, 0.045, 0.013, 0.012, 0.011, 0.011, 0.012, 0.012, 0.011, 0.011, 0.013, 0.015, 0.009, 0.007, 0.007, 0.007, 0.012, 0.009, 0.008, 0.016, 0.01, 0.017, 0.011, 0.009, 0.011, 0.009, 0.007, 0.013, 0.008, 0.011, 0.012, 0.01, 0.034, 0.008, 0.008, 0.009, 0.008, 0.008, 0.007, 0.01, 0.008, 0.009, 0.009, 0.009, 0.007, 0.007, 0.008, 0.011, 0.008, 0.008, 0.008, 0.01, 0.008, 0.029, 0.022, 0.035, 0.037, 0.047, 0.026, 0.025, 0.024, 0.035, 0.018, 0.024, 0.022, 0.026, 0.017, 0.021, 0.021, 0.032, 0.02, 0.019, 0.022, 0.031, 0.029, 0.022, 0.035, 0.037, 0.047, 0.026, 0.025, 0.024, 0.035, 0.018, 0.024, 0.022, 0.026, 0.017, 0.021, 0.021, 0.032, 0.02, 0.019, 0.022, 0.031])
GROUPS = {"body": (0, 17, None), "feet": (17, 23, "foot_valid"), "face": (23, 91, "face_valid"),
          "left_hand": (91, 112, "lefthand_valid"), "right_hand": (112, 133, "righthand_valid")}
PARTS = ("keypoints", "foot_kpts", "face_kpts", "lefthand_kpts", "righthand_kpts")
SIZES = ("l-256",)


def persons(annotations):
    """Step 1: iscrowd 0, at least one labelled keypoint, a box with width > 1 and height > 1."""
    by_image = {}
    for a in sorted(annotations["annotations"], key=lambda a: a["id"]):
        gt = np.concatenate([np.array(a[p], float).reshape(-1, 3) for p in PARTS])
        if a["iscrowd"] or not (gt[:, 2] > 0).any() or a["bbox"][2] <= 1 or a["bbox"][3] <= 1:
            continue
        by_image.setdefault(a["image_id"], []).append((a, gt))
    return by_image


def run(detector, folder, by_image):
    """Raw scores (N, 133) and keypoints (N, 133, 2) of each person, in the order of by_image."""
    raw, points = [], []
    for image_id, items in by_image.items():
        frame = cv2.imread(str(folder / f"{image_id:012d}.jpg"), cv2.IMREAD_COLOR)
        rois = [roi_from_box([a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]]) for a, _ in items]
        found = detector.detect([frame] * len(items), rois)
        raw.append(found.raw_scores)
        points.append(found.keypoints)
    return np.concatenate(raw).astype(np.float64), np.concatenate(points)


def labels(by_image, raw, points):
    """Steps 3 to 5: the fit-set mask, the target and the split of each point."""
    meta = [(image_id, a, gt) for image_id, items in by_image.items() for a, gt in items]
    in_set, target, fit_split = np.zeros(raw.shape, bool), np.zeros(raw.shape, bool), np.zeros(raw.shape, bool)
    for n, (image_id, a, gt) in enumerate(meta):
        for name, (lo, hi, flag) in GROUPS.items():
            if flag is None or a.get(flag, False):
                in_set[n, lo:hi] = True
        d2 = ((points[n] - gt[:, :2]) ** 2).sum(1)
        term = np.exp(-d2 / (2 * a["area"] * (2 * SIGMAS) ** 2))
        target[n] = (gt[:, 2] > 0) & (term >= 0.5)
        fit_split[n] = image_id % 2 == 0
    in_set &= np.isfinite(raw) & (raw > 0)
    return in_set, target, fit_split


def fit(x, y):
    """Maximum likelihood of p = 1 / (1 + exp(-(a x + b))), no regularisation (Newton), rounded to 4 decimals."""
    w = np.zeros(2)
    X = np.stack([x, np.ones_like(x)], 1)
    for _ in range(100):
        p = 1 / (1 + np.exp(-(X @ w)))
        step = np.linalg.solve(X.T @ (X * (p * (1 - p))[:, None]), X.T @ (y - p))
        w += step
        if np.abs(step).max() < 1e-12:
            break
    return round(float(w[0]), 4), round(float(w[1]), 4)


def prob(x, a, b):
    return 0.5 * (1 + np.tanh((a * x + b) / 2))


def ece(p, y):
    """Step 7: 15 bins of equal width; bin min(floor(15 p), 14)."""
    bins = np.minimum(np.floor(15 * p), 14).astype(int)
    return float(sum((bins == k).sum() / len(p) * abs(y[bins == k].mean() - p[bins == k].mean()) for k in range(15) if (bins == k).any()))


def mapped(raw, pairs):
    p = np.empty_like(raw)
    for name, (lo, hi, _) in GROUPS.items():
        a, b = pairs.get(name, pairs["size"])
        p[:, lo:hi] = prob(raw[:, lo:hi], a, b)
    return p


def main(root, folder, annotation_file, ep):
    by_image = persons(json.loads(Path(annotation_file).read_text(encoding="utf-8")))
    result = {"onnxruntime": ort.__version__, "execution_provider": ep, "persons": sum(len(v) for v in by_image.values()), "sizes": {}}
    for size in SIZES:
        runs = {}
        for precision in ("fp32", "fp16"):
            detector = create_detector("rtmw-wholebody133@openmmlab-exporter", execution_provider=ep, size=size, precision=precision, user_root=root)
            runs[precision] = run(detector, Path(folder), by_image)
            detector.close()
        raw, points = runs["fp32"]
        in_set, target, fit_split = labels(by_image, raw, points)
        fit_mask, check_mask = in_set & fit_split, in_set & ~fit_split
        pairs = {"size": fit(raw[fit_mask], target[fit_mask].astype(float))}
        report = {"fit_points": int(fit_mask.sum()), "check_points": int(check_mask.sum()), "size_pair": pairs["size"], "groups": {}}
        for name, (lo, hi, _) in GROUPS.items():
            g = np.zeros(raw.shape, bool)
            g[:, lo:hi] = True
            group_ece = ece(prob(raw[check_mask & g], *pairs["size"]), target[check_mask & g])
            entry = {"check_ece_size_pair": round(group_ece, 4), "fit_points": int((fit_mask & g).sum())}
            if group_ece > 0.02 and (fit_mask & g).any():
                pairs[name] = fit(raw[fit_mask & g], target[fit_mask & g].astype(float))
                entry["pair"] = pairs[name]
                entry["check_ece_own_pair"] = round(ece(prob(raw[check_mask & g], *pairs[name]), target[check_mask & g]), 4)
            report["groups"][name] = entry
        p32 = mapped(raw, pairs)
        report["check_ece_fp32"] = round(ece(p32[check_mask], target[check_mask]), 4)
        raw16, points16 = runs["fp16"]
        in16, target16, _ = labels(by_image, raw16, points16)
        p16 = mapped(raw16, pairs)
        check16 = in16 & ~fit_split
        report["check_ece_fp16"] = round(ece(p16[check16], target16[check16]), 4)
        both = in_set & in16
        report["p99_abs_dp_fp16"] = round(float(np.percentile(np.abs(p16[both] - p32[both]), 99)), 4)
        report["fp16_pass"] = abs(report["check_ece_fp16"] - report["check_ece_fp32"]) <= 0.005 and report["p99_abs_dp_fp16"] <= 0.02
        report["score_map"] = {"method": "logistic", "a": pairs["size"][0], "b": pairs["size"][1],
                               **({"groups": {k: {"a": v[0], "b": v[1]} for k, v in pairs.items() if k != "size"}} if len(pairs) > 1 else {})}
        result["sizes"][size] = report
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:5])
