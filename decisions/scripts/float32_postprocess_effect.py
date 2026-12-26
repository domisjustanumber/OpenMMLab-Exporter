"""The effect of the arithmetic precision of the upstream postprocessing on the final output, for one family.

    PYTHONPATH=. uv run python decisions/scripts/float32_postprocess_effect.py <family> <export root> <work>

``<work>`` is the work folder of ``parity_format_2.py``: the raw outputs and the final outputs of the upstream
library for each size. The script gives the raw outputs of the upstream to the host decode, so the only
difference is the postprocessing. The host is the package, in float64. It runs no model and needs no GPU. It
prints one JSON line for each size: the inputs, the inputs with a difference that is not 0, the inputs that
differ after the host value is rounded to float32, and the largest difference in source and in model-input
pixels. ``normalize_max`` compares the package normalization of the upstream crop with the upstream tensor.
For a detector, the rows are all rows after the NMS (score above ``nms.score_threshold``), and the rows
above ``min_score``. ``other_rows`` counts the inputs where the two sides do not keep the same rows. The script also
has a copy of three small upstream steps: the warp matrix of mmpose, and the unprojection and the NMS kernel of
mmdet and mmcv. A copy is only for a measurement. ``copy_equal`` counts the inputs where the copy of a step gives the
bytes of the saved upstream output. ``constructed`` gives two boxes with an IoU at the threshold, for the branch
of the NMS that no image reaches.
"""

import importlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from skellytracker.core.detectors.processing.post.keypoint_decode_simcc import decode_simcc
from skellytracker.core.detectors.processing.post.object_selection_nms import decode_nms
from skellytracker.core.detectors.processing.post.unprojection import unproject_points
from skellytracker.core.detectors.processing.pre.normalize import normalize
from skellytracker.core.detectors.processing.pre.preprocess import resize_geometry
from skellytracker.core.detectors.processing.pre.resize_affine_crop import roi_from_box
from skellytracker.core.model_spec.loader import load_sidecar

from openmmlab_exporter.families import package_name


def summary(found: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> dict:
    """``found`` has (host, upstream, model-input pixels for each source pixel) of each input."""
    gaps = [(np.abs(h - u.astype(np.float64)), k) for h, u, k in found]
    return {"values": int(sum(g.size for g, _ in gaps)), "values_not_0": int(sum((g > 0).sum() for g, _ in gaps)),
            "inputs_not_0": sum(bool((g > 0).any()) for g, _ in gaps),
            "inputs_not_0_as_float32": sum(not np.array_equal(h.astype(np.float32), u) for h, u, _ in found),
            "max_source_px": max((float(g.max()) for g, _ in gaps if g.size), default=0.0),
            "max_model_px": max((float((g * k).max()) for g, k in gaps if g.size), default=0.0)}


def mmpose_matrix(box, target) -> np.ndarray:
    """mmpose 1.3.2: bbox_xyxy2cs, _fix_aspect_ratio and get_warp_matrix with the rotation 0."""
    x1, y1, x2, y2 = np.array(box, np.float32)
    centre, scale, aspect = np.array([x1 + x2, y1 + y2]) * 0.5, np.array([x2 - x1, y2 - y1]) * 1.25, target[1] / target[0]
    w, h = scale[:1], scale[1:]
    scale = np.concatenate([w, w / aspect] if w[0] > (h * aspect)[0] else [h * aspect, h])
    src, dst = np.zeros((3, 2), np.float32), np.zeros((3, 2), np.float32)
    src[0], src[1] = centre, centre + np.array([float(scale[0]) * -0.5, 0.0])
    dst[0], dst[1] = [target[1] * 0.5, target[0] * 0.5], [0.0, target[0] * 0.5]
    for points in (src, dst):
        direction = points[0] - points[1]
        points[2] = points[1] + np.array([-direction[1], direction[0]], np.float32)
    return cv2.getAffineTransform(src, dst)


def mmcv_rows(boxes: np.ndarray, scores: np.ndarray, factor, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    """yolox_head.py L388-L394 and nms.cpp of mmcv, in float32: the source boxes, and the kept rows in score order."""
    boxes = (boxes.astype(np.float32) / np.tile(np.asarray(factor, np.float32), 2)).astype(np.float32)
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    order, keep = np.argsort(-scores, kind="stable"), []
    while len(order):
        i, rest = order[0], order[1:]
        keep.append(i)
        size = np.maximum(np.float32(0), np.minimum(boxes[i, 2:], boxes[rest, 2:]) - np.maximum(boxes[i, :2], boxes[rest, :2]))
        inter = size[:, 0] * size[:, 1]
        order = rest[~(inter / (area[i] + area[rest] - inter) > np.float32(threshold))]
    return boxes, np.array(keep, np.int64)


def constructed(sidecar, target) -> dict:
    """Two boxes with an IoU of 0.65 in exact arithmetic, both with a score above ``min_score``, at 100 places in 3 image sizes."""
    decode, count, example, scores = sidecar.object.decode, 0, None, np.array([0.9, 0.8], np.float32)
    for width, height in ((500, 375), (1000, 667), (1920, 1080)):
        geometry = resize_geometry(sidecar.input.resize, target, width, height)
        v = geometry.values
        for x in range(100):
            boxes = np.array([[x, 7, x + 100, 107], [x, 7, x + 65, 107]], np.float32)
            ours = decode_nms(boxes, scores, None, decode, sidecar.object.classes, target, geometry)
            theirs = mmcv_rows(boxes, scores, (v["n_w"] / width, v["n_h"] / height), decode.nms.iou_threshold)[1]
            if len(ours["rows"]) != len(theirs):
                count += 1
                example = example or {"image": [width, height], "boxes_model_px": boxes.tolist(), "rows_host": len(ours["rows"]), "rows_upstream": len(theirs)}
    return {"tried": 300, "row_count_differs": count, "example": example}


def top_down(sidecar, size: str, work: Path) -> dict:
    items, up = json.loads((work / "items.json").read_text(encoding="utf-8"))["rtmw"], np.load(work / "upstream.npz")
    spec, target = sidecar.input, sidecar.size(size).target_size
    found, closed_equal, single_equal, matrix_equal, scores_equal, normalize_max = [], 0, 0, 0, 0, 0.0
    for item in items:
        k = f"r/{item['key']}/"
        height, width = np.load(work / "frames" / f"{item['frame']}.npy", mmap_mode="r").shape[:2]
        geometry = resize_geometry(spec.resize, target, width, height, roi_from_box(item["box"]))
        decoded = decode_simcc(up[k + "raw_simcc_x"][None], up[k + "raw_simcc_y"][None], target)
        given = decoded["scores"][0] > 0
        theirs = up[k + "final_keypoints"]
        host = unproject_points(decoded["keypoints"][0], "pixel", geometry)
        crop = np.array([geometry.values["crop_w"], geometry.values["crop_h"]])
        extent = np.array([target[1], target[0]], np.float64)
        found.append((host[given], theirs[given], extent / crop))
        # The form of mmpose topdown.py L154-L156: float64 inside, and the result goes into a float32 array.
        closed = decoded["keypoints"][0] / extent * crop + np.array(geometry.values["center"]) - 0.5 * crop
        closed_equal += np.array_equal(closed.astype(np.float32)[given], theirs[given])
        single = decoded["keypoints"][0].astype(np.float32) / extent.astype(np.float32) * crop.astype(np.float32)
        single = single + np.array(geometry.values["center"], np.float32) - np.float32(0.5) * crop.astype(np.float32)
        single_equal += np.array_equal(single[given], theirs[given])
        matrix_equal += np.array_equal(mmpose_matrix(item["box"], target), geometry.values["matrix"])
        scores_equal += np.array_equal(decoded["scores"][0], up[k + "final_scores"])
        tensor = normalize(up[k + "crop_upstream"], spec.normalization_for("fp32"), spec.color_format, "float32").transpose(2, 0, 1)
        normalize_max = max(normalize_max, float(np.abs(tensor - up[k + "tensor"]).max()))
    return {"inputs": len(items), **summary(found), "scores_equal": scores_equal,
            "copy_equal": {"float64_inside": closed_equal, "float32_inside": single_equal},
            "warp_matrix_equal": matrix_equal, "normalize_max": normalize_max}


def detector(sidecar, size: str, work: Path) -> dict:
    items, up = json.loads((work / "items.json").read_text(encoding="utf-8"))["yolox"], np.load(work / "upstream.npz")
    spec, target, decode, classes = sidecar.input, sidecar.size(size).target_size, sidecar.object.decode, sidecar.object.classes
    report = {"inputs": len(items), "copy_equal": 0, "candidates": 0, "scores_equal_to_threshold": 0}
    for item in items:
        k, limit = f"y/{item['key']}/", decode.nms.score_threshold
        rows = up[k + "raw_scores"] >= np.float32(limit)
        boxes, kept = mmcv_rows(up[k + "raw_boxes"][rows], up[k + "raw_scores"][rows], up[k + "scale_factor"], decode.nms.iou_threshold)
        report["copy_equal"] += np.array_equal(boxes[kept], up[k + "final_boxes"][up[k + "final_labels"] == 0])
        report["candidates"] += int(rows.sum())
        report["scores_equal_to_threshold"] += int((up[k + "raw_scores"] == np.float32(limit)).sum())
    for name, limit in (("all_rows", decode.nms.score_threshold), ("rows_above_min_score", decode.min_score)):
        found, other = [], 0
        for item in items:
            k = f"y/{item['key']}/"
            height, width = np.load(work / "frames" / f"{item['frame']}.npy", mmap_mode="r").shape[:2]
            geometry = resize_geometry(spec.resize, target, width, height)
            ours = decode_nms(up[k + "raw_boxes"], up[k + "raw_scores"], None, decode, classes, target, geometry, limit)
            keep = (up[k + "final_labels"] == 0) & (up[k + "final_scores"].astype(np.float64) > limit)
            boxes, scores = up[k + "final_boxes"][keep], up[k + "final_scores"][keep]
            if not np.array_equal(ours["scores"], scores.astype(np.float64)):
                other += 1
                continue
            v = geometry.values
            found.append((ours["boxes"], boxes, np.array([v["n_w"] / width, v["n_h"] / height] * 2)))
        report[name] = {"min_score": limit, "rows": sum(len(b) for b, _, _ in found), "other_rows": other, **summary(found)}
    return {**report, "constructed": constructed(sidecar, target)}


if __name__ == "__main__":
    family, root, folder = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    adapter = importlib.import_module(package_name(family))
    loaded = load_sidecar(root / adapter.FOLDER / f"{family}.yaml", root, root)
    for name in adapter.SIZES:
        print(json.dumps({"size": name, **(top_down if loaded.keypoint else detector)(loaded, name, folder / name)}), flush=True)
