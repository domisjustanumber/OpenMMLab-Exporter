"""Build the fixed image and person-box set of the top-down pose parity harness.

This file uses ASD-STE100 Simplified Technical English.

The set serves the part 5 plans of five change proposals (``plans/sidecar-proposal-<slug>.md``):
``affine-crop-arithmetic``, ``normalize-arithmetic``, ``simcc-score-rule``, ``pose-decode-flip-test`` and
``heatmap-decode-refinement``. The parity rule asks that each branch of each section runs on at least
one image, and that the run records the reason for each image (skellytracker
``specs/exporter-guide/sidecars/workflow/parity.md``, step 2). Thus each person of the set has a list of
classes, and the file gives the reason and the sections of each class.

Source data: COCO val2017 ``person_keypoints_val2017.json`` (the non-crowd person annotations with at
least one labelled keypoint: 6352 persons) and COCO-WholeBody val ``coco_wholebody_val_v1.0.json``
(the same annotation IDs and boxes, with the face, hand and foot points). The box of a person is the
COCO ``bbox`` ``[x, y, w, h]``. Its source box is ``(x, y, x + w, y + h)`` in float64.

The facts of each person come from the reference file of ``affine-crop-arithmetic``
(``plans/sidecar-reference-pre_resize_affine_person_crop.py``): the aspect branch of ``direct`` and of
``pixel_std_200``, the crop size, the scale and the part of the crop window outside the image, for
both input sizes (256x192 and 384x288). Two facts need the image pixels: the share of saturated crop
pixels (a channel at 255) and the share of crop pixels outside the image. The builder decodes the
images with ``cv2.imread`` on the host for them.

Sets:

- ``cpu`` (default, about 300 persons): the persons that the proposals name, then a quota of persons
  for each class, then a seeded random sample of ordinary persons, then the synthetic boxes. It is
  small enough for the ViTAE CPU worker. The script writes it to
  ``notes/decisions/scripts/pose_parity_boxes.json`` by default.
- ``full`` (for the GPU families and the AP gates): all 6352 persons and the synthetic boxes, in
  image order. Write it to a scratch folder (it is large).

Synthetic boxes are not GT persons. They test the arithmetic of the crop (exact float32 ties, the
float32 box, the equal aspect, image corners). They have ``synthetic: true``. An AP or OKS gate must
leave them out.

usage::

    uv run python notes/decisions/scripts/pose_parity_boxes.py --set cpu
    uv run python notes/decisions/scripts/pose_parity_boxes.py --set full --out <scratch>/pose-parity-full.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pose_parity_common import (  # noqa: E402
    BOXSET_CPU,
    COCO_ANN_NAME,
    COCO_ROOT_DEFAULT,
    REPO,
    WHOLEBODY_ANN_DEFAULT,
    load_references,
    log,
    read_json,
    references_record,
    repo_record,
    sha256_file,
    to_plain,
    utc_now,
)

FORMAT = "pose-parity-boxes-1"
TARGETS = {"256x192": (256, 192), "384x288": (384, 288)}
EXPAND = 1.25
SEED = 20261025
CPU_TARGET = 300

NAMED = [
    ("named_simcc_low_score", 2205356, 67315),
    ("named_simcc_low_score", 458854, 108026),
    ("named_flip_border", 448609, 311394),
    ("named_flip_portrait", 521392, 173830),
    ("named_flip_wide", 188312, 80932),
    ("named_flip_crowded", 2203726, 413552),
    ("named_flip_crowded", 2203727, 413552),
]
"""(class, annotation ID, image ID) of the persons that the proposals name in part 5."""

CLASSES: dict[str, dict[str, Any]] = {
    "named_simcc_low_score": {
        "reason": "simcc-score-rule part 5 names these two persons: the scratch run found a SimCC score <= 0 "
                  "(the -1 rule) for Halpe26-m. The parity run must confirm it with the upstream crop.",
        "sections": ["post.pose.decode.simcc"]},
    "named_flip_border": {
        "reason": "pose-decode-flip-test part 5: a crop that touches the image border (the mirror pass sees the "
                  "zero border on the other side).",
        "sections": ["post.pose.flip_test", "pre.resize.affine_person_crop"]},
    "named_flip_portrait": {
        "reason": "pose-decode-flip-test part 5: a portrait box (h/w = 1.668), window inside the image.",
        "sections": ["post.pose.flip_test", "pre.resize.affine_person_crop"]},
    "named_flip_wide": {
        "reason": "pose-decode-flip-test part 5: a box wider than 192:256 (h/w = 1.069), window inside the image.",
        "sections": ["post.pose.flip_test", "pre.resize.affine_person_crop"]},
    "named_flip_crowded": {
        "reason": "pose-decode-flip-test part 5: a crowded image with two overlapping person boxes (left/right "
                  "swaps of near persons).",
        "sections": ["post.pose.flip_test"]},
    "wide_box": {
        "reason": "The h branch of the aspect fix (w > h * a after the expansion, direct; bw > a * bh, "
                  "pixel_std_200). A landscape box for normalize-arithmetic, simcc-score-rule and "
                  "heatmap-decode-refinement. The widest boxes first.",
        "sections": ["pre.resize.affine_person_crop", "pre.normalize", "post.pose.decode.simcc",
                     "post.pose.decode.heatmap"], "quota": 12},
    "tall_box": {
        "reason": "The w branch of the aspect fix (direct and pixel_std_200). A portrait box for "
                  "normalize-arithmetic, simcc-score-rule and heatmap-decode-refinement. The tallest boxes first.",
        "sections": ["pre.resize.affine_person_crop", "pre.normalize", "post.pose.decode.simcc",
                     "post.pose.decode.heatmap"], "quota": 12},
    "near_equal_aspect": {
        "reason": "Boxes with w/h near 0.75 (|w/h - 0.75| < 0.005): the aspect branch is near its boundary.",
        "sections": ["pre.resize.affine_person_crop"], "quota": 8},
    "window_left_or_top_outside": {
        "reason": "The crop window (direct, 256x192) is partly left of or above the image: border pixels with the "
                  "pad value 0 (p = 0 for normalize-arithmetic; the zero border for the flip test).",
        "sections": ["pre.resize.affine_person_crop", "pre.normalize", "post.pose.flip_test"], "quota": 12},
    "window_right_or_bottom_outside": {
        "reason": "The crop window is partly right of or below the image (border pixels on the other sides).",
        "sections": ["pre.resize.affine_person_crop", "pre.normalize"], "quota": 8},
    "window_inside": {
        "reason": "The crop window is fully inside the image (no border pixel; a control).",
        "sections": ["pre.resize.affine_person_crop"], "quota": 6},
    "box_at_left_or_top_edge": {
        "reason": "The box starts within 1 px of the left or the top image edge: source coordinates near 0 for "
                  "the pixel_std_200 Inverse gate (affine-crop-arithmetic part 5).",
        "sections": ["post.unprojection", "pre.resize.affine_person_crop"], "quota": 12},
    "upscale": {
        "reason": "The crop window is smaller than the model input at 256x192 (scale T_w / w > 1): an upscale. "
                  "The smallest windows first.",
        "sections": ["pre.resize.affine_person_crop"], "quota": 12},
    "downscale_large": {
        "reason": "The crop window is more than three times the model input width at 256x192: a strong "
                  "downscale. The largest windows first.",
        "sections": ["pre.resize.affine_person_crop"], "quota": 10},
    "portrait_image": {
        "reason": "The image is portrait (H > W).",
        "sections": ["pre.resize.affine_person_crop"], "quota": 10},
    "landscape_image": {
        "reason": "The image is landscape (W > H).",
        "sections": ["pre.resize.affine_person_crop"], "quota": 4},
    "square_image": {
        "reason": "The image is square (W = H).",
        "sections": ["pre.resize.affine_person_crop"], "quota": 2},
    "bright_crop": {
        "reason": "The crop (direct, 256x192) has the largest share of saturated pixels (a channel at 255): "
                  "p = 255 for normalize-arithmetic.",
        "sections": ["pre.normalize"], "quota": 8},
    "body_point_outside_window": {
        "reason": "A labelled body point is outside the crop window (a box that cuts a limb): a peak at or near "
                  "the crop edge (the border band of the heatmap decode; a flat SimCC peak).",
        "sections": ["post.pose.decode.heatmap", "post.pose.decode.simcc"], "quota": 12},
    "wholebody_point_outside_window": {
        "reason": "A valid COCO-WholeBody face, hand or foot point is outside the crop window (133-point "
                  "families: a peak at the crop edge).",
        "sections": ["post.pose.decode.heatmap", "post.pose.decode.simcc"], "quota": 8},
    "few_keypoints": {
        "reason": "1 to 3 labelled body points (occluded or truncated persons): low and flat peaks, candidates "
                  "for the -1 rule and for argmax ties.",
        "sections": ["post.pose.decode.simcc", "post.pose.decode.heatmap"], "quota": 12},
    "small_person": {
        "reason": "COCO area below 48 x 48 (the smallest COCO persons with keypoints have an area just above "
                  "32 x 32): small, blurred crops (low and flat peaks; a strong upscale). The smallest first.",
        "sections": ["post.pose.decode.simcc", "post.pose.decode.heatmap", "pre.resize.affine_person_crop"],
        "quota": 10},
    "crowded_overlap": {
        "reason": "The box overlaps another person box with IoU >= 0.5 (left/right swaps of near persons in the "
                  "flip test).",
        "sections": ["post.pose.flip_test"], "quota": 10},
    "wholebody_all_parts_valid": {
        "reason": "COCO-WholeBody face, both hands and the feet are valid (all 133 points have labels).",
        "sections": ["post.pose.decode.simcc", "post.pose.decode.heatmap"], "quota": 8},
    "random_fill": {
        "reason": "A seeded random sample (seed 20261025) of the other persons, up to the size of the set: "
                  "ordinary persons, where most keypoints run both axes of the decode.",
        "sections": ["post.pose.decode.simcc", "post.pose.decode.heatmap", "post.pose.flip_test", "pre.normalize"]},
    "synthetic_equal_aspect": {
        "reason": "Synthetic box with bw = 0.75 bh exactly: direct takes the w branch with no change, and "
                  "pixel_std_200 takes neither branch (affine-crop-arithmetic part 5).",
        "sections": ["pre.resize.affine_person_crop"]},
    "synthetic_float32_box_decides": {
        "reason": "Synthetic box [50, 60, 125.0075, 160.01]: the float32 box decides the branch "
                  "(vector direct-float32-comparison-decides-the-branch, expand 1.25).",
        "sections": ["pre.resize.affine_person_crop"]},
    "synthetic_tie_strict_greater": {
        "reason": "Synthetic box at the top-left corner, searched for expand 1.25: in float32, w = f32(h * a) "
                  "exactly, so the strict > keeps h, and a >= gives another h (the property of the vector "
                  "direct-tie-strict-greater-keeps-h, which uses expand 1.0).",
        "sections": ["pre.resize.affine_person_crop"]},
    "synthetic_float32_product_decides": {
        "reason": "Synthetic box at the top-left corner, searched for expand 1.25: f32(h * a) rounds up to w, "
                  "but the exact product is below w, so a float64 comparison takes the other branch (the "
                  "property of the vector direct-float32-product-decides-the-branch, which uses expand 1.0).",
        "sections": ["pre.resize.affine_person_crop"]},
    "synthetic_pixel_std_200_float64_box": {
        "reason": "Synthetic box [483.0, 323.18, 647.29, 451.78] (vector pixel-std-200-float64-box): with the "
                  "box rule f64_xyxy, ViTAE reads float64 values that are not float32 values.",
        "sections": ["pre.resize.affine_person_crop"]},
    "synthetic_mmpose029_scale": {
        "reason": "Synthetic box [379.33, 186.57, 502.65, 349.76] (vector pixel-std-200-is-not-the-mmpose-029-scale): "
                  "f32(bh / 200) of ViTAE differs from f32(bh) / 200 of mmpose v0.29.0.",
        "sections": ["pre.resize.affine_person_crop"]},
    "synthetic_corner": {
        "reason": "Synthetic small boxes at the left and the top image edge: an upscale, a window outside two "
                  "edges, and source coordinates near 0 for the pixel_std_200 Inverse gate.",
        "sections": ["pre.resize.affine_person_crop", "post.unprojection"]},
    "synthetic_full_image": {
        "reason": "Synthetic box of the full image: a downscale and a window outside the image on two sides.",
        "sections": ["pre.resize.affine_person_crop"]},
}


# ---------------------------------------------------------------------------
# Facts
# ---------------------------------------------------------------------------


def window_facts(affine: Any, source_xyxy: Sequence[float], image_wh: Sequence[int]) -> dict[str, Any]:
    """The direct crop window (the same for both input sizes: both have the aspect ratio 0.75)."""
    f32 = [float(np.float32(value)) for value in source_xyxy]
    windows = {}
    for label, target_hw in TARGETS.items():
        windows[label] = affine.direct_center_and_size(f32, list(target_hw), EXPAND, True)
    if windows["256x192"] != windows["384x288"]:
        raise SystemExit("the direct crop differs between the two input sizes")
    c_x, c_y, w, h = windows["256x192"]
    box_w = np.float32(f32[2]) - np.float32(f32[0])
    box_h = np.float32(f32[3]) - np.float32(f32[1])
    w_e = box_w * np.float32(EXPAND)
    h_e = box_h * np.float32(EXPAND)
    branch = "h" if w_e > h_e * np.float32(0.75) else "w"
    x0, y0 = float(c_x) - float(w) / 2.0, float(c_y) - float(h) / 2.0
    x1, y1 = float(c_x) + float(w) / 2.0, float(c_y) + float(h) / 2.0
    width, height = image_wh
    outside = [name for name, flag in (("left", x0 < 0), ("top", y0 < 0), ("right", x1 > width),
                                       ("bottom", y1 > height)) if flag]
    return {
        "branch_direct": branch,
        "crop_wh_direct": [round(float(w), 4), round(float(h), 4)],
        "scale_256x192": round(192 / float(w), 6),
        "scale_384x288": round(288 / float(w), 6),
        "window_xyxy": [round(value, 4) for value in (x0, y0, x1, y1)],
        "window_outside": outside,
    }


def pixel_std_branch(source_xyxy: Sequence[float]) -> str:
    x1, y1, x2, y2 = (float(np.float32(value)) for value in source_xyxy)
    box_w, box_h = x2 - x1, y2 - y1
    a = 192 / 256
    if box_w > a * box_h:
        return "h"
    if box_w < a * box_h:
        return "w"
    return "equal"


def points_outside(points: Sequence[float], window: Sequence[float]) -> int:
    values = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    labelled = values[values[:, 2] > 0]
    if labelled.size == 0:
        return 0
    x0, y0, x1, y1 = window
    outside = (labelled[:, 0] < x0) | (labelled[:, 0] > x1) | (labelled[:, 1] < y0) | (labelled[:, 1] > y1)
    return int(outside.sum())


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    w = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    h = max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = w * h
    union = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
    return inter / union if union > 0 else 0.0


def pixel_facts(affine: Any, image: np.ndarray, source_xyxy: Sequence[float]) -> dict[str, float]:
    """The share of saturated crop pixels (inside the image) and of crop pixels outside the image."""
    f32 = [float(np.float32(value)) for value in source_xyxy]
    crop, _ = affine.affine_person_crop(image, f32, [256, 192], {"expand_ratio": EXPAND, "maintain_aspect_ratio": True})
    ones = np.full(image.shape[:2], 255, dtype=np.uint8)
    policy = {"expand_ratio": EXPAND, "maintain_aspect_ratio": True}
    inside, _ = affine.affine_person_crop(ones, f32, [256, 192], policy)
    inside_mask = inside == 255
    saturated = (crop == 255).any(axis=-1) & inside_mask
    return {"saturated_share": round(float(saturated.sum()) / float(inside_mask.size), 4),
            "outside_share": round(1.0 - float(inside_mask.sum()) / float(inside_mask.size), 4)}


# ---------------------------------------------------------------------------
# Synthetic boxes
# ---------------------------------------------------------------------------


def search_direct_boxes() -> dict[str, list[float]]:
    """Find corner boxes [0, 0, w0, h0] (float32) for the tie and the product properties at expand 1.25.

    tie: f32(h_e * a) == w_e, the exact product h_e * a >= w_e, and f32(w_e / a) != h_e.
    product: f32(h_e * a) == w_e, the exact product h_e * a < w_e, and f32(w_e / a) != h_e.
    ``w_e = f32(w0 * 1.25)``, ``h_e = f32(h0 * 1.25)``, ``a = f32(0.75)``. The search draws h0 as float32
    values from 150 px to 420 px (NumPy ``default_rng(20261025)``). A value with few mantissa bits gives
    an exact product, so it has neither property.
    """
    f32 = np.float32
    a = f32(0.75)
    e = f32(EXPAND)
    found: dict[str, list[float]] = {}
    rng = np.random.default_rng(SEED)
    for draw in rng.uniform(150.0, 420.0, size=200000):
        h0 = f32(draw)
        h_e = h0 * e
        p = h_e * a
        candidate = f32(p / e)
        for offset in range(-3, 4):
            direction = f32(np.inf) if offset > 0 else f32(-np.inf)
            w0 = candidate
            for _ in range(abs(offset)):
                w0 = np.nextafter(w0, direction)
            w0 = f32(w0)
            w_e = w0 * e
            if w_e != p:
                continue
            exact = float(h_e) * 0.75
            if "tie" not in found and exact >= float(w_e) and f32(w_e / a) != h_e:
                found["tie"] = [0.0, 0.0, float(w0), float(h0)]
            if "product" not in found and exact < float(w_e) and f32(w_e / a) != h_e:
                found["product"] = [0.0, 0.0, float(w0), float(h0)]
        if len(found) == 2:
            break
    if len(found) != 2:
        raise SystemExit(f"the search found only {sorted(found)}")
    return found


def check_direct_box(affine: Any, box: Sequence[float], kind: str) -> dict[str, Any]:
    """Check the property of a searched box with the float32 steps (the direct arithmetic)."""
    f32 = np.float32
    x1, y1, x2, y2 = (f32(value) for value in box)
    e, a = f32(EXPAND), f32(0.75)
    w_e = (x2 - x1) * e
    h_e = (y2 - y1) * e
    product = h_e * a
    exact = float(h_e) * 0.75
    c_x, c_y, w, h = affine.direct_center_and_size([float(v) for v in box], [256, 192], EXPAND, True)
    record = {"w_e": float(w_e), "h_e": float(h_e), "f32_product": float(product), "exact_product": exact,
              "strict_greater_float32": bool(w_e > product), "float64_greater": bool(float(w_e) > exact),
              "direct_crop_wh": [float(w), float(h)]}
    if kind == "tie":
        record["h_with_greater_equal"] = float(w_e / a)
        record["property"] = bool(w_e == product and exact >= float(w_e) and f32(w_e / a) != h_e)
    else:
        record["h_with_float64_comparison"] = float(w_e / a)
        record["property"] = bool(w_e == product and exact < float(w_e) and f32(w_e / a) != h_e)
    return record


def synthetic_persons(affine: Any, portrait: Mapping[str, Any], landscape: Mapping[str, Any]) -> tuple[list, dict]:
    searched = search_direct_boxes()
    checks = {kind: check_direct_box(affine, box, kind) for kind, box in searched.items()}
    for kind, check in checks.items():
        if not check["property"]:
            raise SystemExit(f"the searched {kind} box does not have its property: {check}")
    specs = []
    for image in (portrait, landscape):
        width, height = image["width"], image["height"]
        tag = "portrait" if height > width else "landscape"
        specs += [
            ("synthetic_equal_aspect", f"s-equal-aspect-{tag}", [100.0, 60.0, 250.0, 260.0], image),
            ("synthetic_equal_aspect", f"s-equal-aspect-small-{tag}", [10.0, 20.0, 34.0, 52.0], image),
            ("synthetic_float32_box_decides", f"s-float32-box-{tag}", [50.0, 60.0, 125.0075, 160.01], image),
            ("synthetic_tie_strict_greater", f"s-tie-strict-greater-{tag}", searched["tie"], image),
            ("synthetic_float32_product_decides", f"s-float32-product-{tag}", searched["product"], image),
            ("synthetic_corner", f"s-corner-small-{tag}", [0.0, 0.0, 24.5, 40.25], image),
            ("synthetic_corner", f"s-corner-left-{tag}", [0.0, 100.0, 60.0, 260.0], image),
            ("synthetic_full_image", f"s-full-image-{tag}", [0.0, 0.0, float(width), float(height)], image),
        ]
    specs += [
        ("synthetic_pixel_std_200_float64_box", "s-pixel-std-200-float64-box-landscape",
         [483.0, 323.18, 647.29, 451.78], landscape),
        ("synthetic_mmpose029_scale", "s-mmpose029-scale-landscape", [379.33, 186.57, 502.65, 349.76], landscape),
    ]
    persons = []
    for class_name, person_id, box, image in specs:
        x1, y1, x2, y2 = box
        persons.append({
            "person_id": person_id, "image_id": image["id"], "file_name": image["file_name"], "annotation_id": None,
            "synthetic": True, "bbox_xywh": None, "source_xyxy": [float(value) for value in box],
            "area": float((x2 - x1) * (y2 - y1)), "num_keypoints": 0, "wholebody": None,
            "classes": [class_name]})
    return persons, {"searched_boxes": searched, "checks": checks}


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------


def gt_persons(coco: Mapping[str, Any], wholebody: Mapping[str, Any] | None) -> tuple[list, dict]:
    images = {image["id"]: image for image in coco["images"]}
    wb = {item["id"]: item for item in wholebody["annotations"]} if wholebody else {}
    persons = []
    for item in coco["annotations"]:
        if item.get("iscrowd") or item.get("num_keypoints", 0) <= 0:
            continue
        x, y, w, h = (float(value) for value in item["bbox"])
        image = images[item["image_id"]]
        record = {
            "person_id": f"a{item['id']}", "image_id": int(item["image_id"]), "file_name": image["file_name"],
            "annotation_id": int(item["id"]), "synthetic": False, "bbox_xywh": [x, y, w, h],
            "source_xyxy": [x, y, x + w, y + h], "area": float(item["area"]),
            "num_keypoints": int(item["num_keypoints"]), "classes": [],
            "_keypoints": item["keypoints"],
        }
        whole = wb.get(item["id"])
        if whole is not None:
            record["wholebody"] = {part: bool(whole.get(f"{part}_valid", False))
                                   for part in ("face", "lefthand", "righthand")}
            record["wholebody"]["foot"] = bool(sum(whole.get("foot_kpts", [])[2::3]) > 0)
            record["_wholebody_points"] = (whole.get("foot_kpts", []) + whole.get("face_kpts", [])
                                           + whole.get("lefthand_kpts", []) + whole.get("righthand_kpts", []))
        else:
            record["wholebody"] = None
        persons.append(record)
    return persons, images


def add_facts(persons: list[dict], images: Mapping[int, Mapping[str, Any]], affine: Any, coco_root: Path,
              pixels: bool) -> None:
    import cv2

    by_image: dict[int, list[dict]] = {}
    for person in persons:
        by_image.setdefault(person["image_id"], []).append(person)
    for count, (image_id, members) in enumerate(sorted(by_image.items())):
        image_info = images[image_id]
        width, height = int(image_info["width"]), int(image_info["height"])
        image = None
        if pixels:
            image = cv2.imread(str(coco_root / "images" / "val2017" / image_info["file_name"]), cv2.IMREAD_COLOR)
            if image is None:
                raise SystemExit(f"cannot read {image_info['file_name']}")
        boxes = [member["source_xyxy"] for member in members]
        for member in members:
            x1, y1, x2, y2 = member["source_xyxy"]
            facts: dict[str, Any] = {
                "image_wh": [width, height],
                "orientation": "portrait" if height > width else ("landscape" if width > height else "square"),
                "box_aspect_wh": round((x2 - x1) / max(1e-9, y2 - y1), 6),
                "branch_pixel_std_200": pixel_std_branch(member["source_xyxy"]),
            }
            facts.update(window_facts(affine, member["source_xyxy"], (width, height)))
            window = facts["window_xyxy"]
            facts["body_points_outside_window"] = points_outside(member.get("_keypoints", []), window)
            facts["wholebody_points_outside_window"] = points_outside(member.get("_wholebody_points", []), window)
            others = [box for box in boxes if box is not member["source_xyxy"]]
            facts["max_iou"] = round(max([iou(member["source_xyxy"], box) for box in others] or [0.0]), 4)
            if image is not None:
                facts.update(pixel_facts(affine, image, member["source_xyxy"]))
            member["facts"] = facts
        if count % 500 == 0:
            log(f"facts: image {count + 1} of {len(by_image)}")


PREDICATES = {
    "wide_box": (lambda p: p["facts"]["branch_direct"] == "h", lambda p: -p["facts"]["box_aspect_wh"]),
    "tall_box": (lambda p: p["facts"]["branch_direct"] == "w", lambda p: p["facts"]["box_aspect_wh"]),
    "near_equal_aspect": (lambda p: abs(p["facts"]["box_aspect_wh"] - 0.75) < 0.005,
                          lambda p: abs(p["facts"]["box_aspect_wh"] - 0.75)),
    "window_left_or_top_outside": (lambda p: bool({"left", "top"} & set(p["facts"]["window_outside"])),
                                   lambda p: -p["facts"].get("outside_share", 0.0)),
    "window_right_or_bottom_outside": (lambda p: bool({"right", "bottom"} & set(p["facts"]["window_outside"])),
                                       lambda p: -p["facts"].get("outside_share", 0.0)),
    "window_inside": (lambda p: not p["facts"]["window_outside"], lambda p: -p["area"]),
    "box_at_left_or_top_edge": (lambda p: p["source_xyxy"][0] <= 1.0 or p["source_xyxy"][1] <= 1.0,
                                lambda p: min(p["source_xyxy"][0], p["source_xyxy"][1])),
    "upscale": (lambda p: p["facts"]["scale_256x192"] > 1.0, lambda p: -p["facts"]["scale_256x192"]),
    "downscale_large": (lambda p: p["facts"]["scale_256x192"] < 1.0 / 3.0, lambda p: p["facts"]["scale_256x192"]),
    "portrait_image": (lambda p: p["facts"]["orientation"] == "portrait", lambda p: -p["area"]),
    "landscape_image": (lambda p: p["facts"]["orientation"] == "landscape", lambda p: -p["area"]),
    "square_image": (lambda p: p["facts"]["orientation"] == "square", lambda p: -p["area"]),
    "bright_crop": (lambda p: p["facts"].get("saturated_share", 0.0) > 0.0,
                    lambda p: -p["facts"].get("saturated_share", 0.0)),
    "body_point_outside_window": (lambda p: p["facts"]["body_points_outside_window"] > 0,
                                  lambda p: -p["facts"]["body_points_outside_window"]),
    "wholebody_point_outside_window": (lambda p: p["facts"]["wholebody_points_outside_window"] > 0,
                                       lambda p: -p["facts"]["wholebody_points_outside_window"]),
    "few_keypoints": (lambda p: 1 <= p["num_keypoints"] <= 3, lambda p: p["num_keypoints"]),
    "small_person": (lambda p: p["area"] < 48 * 48, lambda p: p["area"]),
    "crowded_overlap": (lambda p: p["facts"]["max_iou"] >= 0.5, lambda p: -p["facts"]["max_iou"]),
    "wholebody_all_parts_valid": (lambda p: bool(p.get("wholebody")) and all(p["wholebody"].values()),
                                  lambda p: -p["area"]),
}
"""Each class: (member test, sort key; the first persons of the sort key fill the quota)."""


def assign_classes(persons: list[dict]) -> None:
    for person in persons:
        classes = list(person.get("classes", []))
        for name, (test, _) in PREDICATES.items():
            if test(person):
                classes.append(name)
        person["classes"] = classes


def select_cpu(persons: list[dict], target: int) -> list[dict]:
    by_annotation = {person["annotation_id"]: person for person in persons}
    chosen: list[dict] = []
    chosen_ids: set[str] = set()

    def take(person: dict, reason_class: str | None = None) -> None:
        if person["person_id"] in chosen_ids:
            return
        chosen.append(person)
        chosen_ids.add(person["person_id"])

    for class_name, annotation_id, image_id in NAMED:
        person = by_annotation.get(annotation_id)
        if person is None or person["image_id"] != image_id:
            raise SystemExit(f"named person {annotation_id} (image {image_id}) is not in the COCO persons")
        if class_name not in person["classes"]:
            person["classes"].insert(0, class_name)
        take(person)
    ordered = sorted(persons, key=lambda p: (p["image_id"], p["annotation_id"]))
    for name, (test, key) in PREDICATES.items():
        quota = CLASSES[name].get("quota", 0)
        have = sum(1 for person in chosen if name in person["classes"])
        if have >= quota:
            continue
        candidates = sorted((p for p in ordered if test(p) and p["person_id"] not in chosen_ids),
                            key=lambda p: (key(p), p["image_id"], p["annotation_id"]))
        for person in candidates[: quota - have]:
            take(person)
    rng = np.random.default_rng(SEED)
    rest = [person for person in ordered if person["person_id"] not in chosen_ids]
    need = max(0, target - len(chosen))
    if need:
        picks = rng.choice(len(rest), size=min(need, len(rest)), replace=False)
        for index in sorted(int(value) for value in picks):
            person = rest[index]
            person["classes"].append("random_fill")
            take(person)
    return chosen


def clean(person: Mapping[str, Any]) -> dict[str, Any]:
    record = {key: value for key, value in person.items() if not key.startswith("_")}
    return record


def build(args: argparse.Namespace) -> dict[str, Any]:
    refs = load_references()
    affine = refs["affine"].module
    coco_path = args.coco_root / "annotations" / COCO_ANN_NAME
    coco = read_json(coco_path)
    wholebody = read_json(args.wholebody_ann) if args.wholebody_ann and args.wholebody_ann.is_file() else None
    persons, images = gt_persons(coco, wholebody)
    log(f"{len(persons)} non-crowd persons with keypoints in {len({p['image_id'] for p in persons})} images")
    add_facts(persons, images, affine, args.coco_root, pixels=not args.no_pixels)
    assign_classes(persons)
    if args.set == "cpu":
        selected = select_cpu(persons, args.target)
    else:
        selected = sorted(persons, key=lambda p: (p["image_id"], p["annotation_id"]))
        by_annotation = {person["annotation_id"]: person for person in selected}
        for class_name, annotation_id, _ in NAMED:
            if class_name not in by_annotation[annotation_id]["classes"]:
                by_annotation[annotation_id]["classes"].insert(0, class_name)
    portrait_id = next(p["image_id"] for p in selected if p["facts"]["orientation"] == "portrait")
    landscape_id = 311394 if images[311394]["width"] > images[311394]["height"] else next(
        p["image_id"] for p in selected if p["facts"]["orientation"] == "landscape")
    synthetic, search = synthetic_persons(affine, images[portrait_id], images[landscape_id])
    add_facts(synthetic, images, affine, args.coco_root, pixels=not args.no_pixels)
    for person in synthetic:
        person["facts"]["synthetic"] = True
    all_persons = [clean(person) for person in selected] + [clean(person) for person in synthetic]
    counts: dict[str, int] = {}
    for person in all_persons:
        for name in person["classes"]:
            counts[name] = counts.get(name, 0) + 1
    empty = sorted(name for name in CLASSES if counts.get(name, 0) == 0
                   and not (args.set == "full" and name == "random_fill"))
    if args.wholebody_ann is not None:
        wholebody_record = {"file": args.wholebody_ann.name, "sha256": sha256_file(args.wholebody_ann)}
    else:
        wholebody_record = None
    return {
        "format": FORMAT,
        "set": args.set,
        "created_utc": utc_now(),
        "purpose": "The fixed image and person-box set of the top-down pose parity harness (the part 5 plans of "
                   "affine-crop-arithmetic, normalize-arithmetic, simcc-score-rule, pose-decode-flip-test and "
                   "heatmap-decode-refinement).",
        "builder": "notes/decisions/scripts/pose_parity_boxes.py",
        "repo": repo_record(),
        "references": references_record(refs),
        "sources": {
            "coco": {"file": f"coco/annotations/{COCO_ANN_NAME}", "sha256": sha256_file(coco_path),
                     "images": "coco/images/val2017/<file_name>"},
            "coco_wholebody": wholebody_record,
            "rule": "COCO val2017 person annotations with iscrowd 0 and num_keypoints > 0. COCO-WholeBody val has "
                    "the same annotation IDs and boxes; it adds the face, hand and foot points.",
        },
        "box": {
            "source_xyxy": "GT persons: (x, y, x + w, y + h) of the COCO bbox [x, y, w, h], float64. Synthetic "
                           "persons: the decimal values of the box.",
            "box_rules": "pose_parity_common.box_inputs gives the box of each side for the rules f32_xyxy "
                         "(default), f64_xyxy and coco_xywh.",
            "expand_ratio": EXPAND,
            "targets": {label: list(value) for label, value in TARGETS.items()},
        },
        "selection": {"cpu_target": args.target if args.set == "cpu" else None, "seed": SEED,
                      "named": [{"class": c, "annotation_id": a, "image_id": i} for c, a, i in NAMED],
                      "order": "named persons, then the class quotas in class order, then the random fill, then "
                               "the synthetic boxes" if args.set == "cpu" else "image ID, annotation ID; then the "
                               "synthetic boxes"},
        "synthetic_search": search,
        "classes": CLASSES,
        "class_counts": dict(sorted(counts.items())),
        "classes_without_person": empty,
        "model_dependent_branches": "The argmax ties, the -1 rule and the border-band peaks depend on the model "
                                    "output, so the spec formulas cannot select them before a run. The classes "
                                    "few_keypoints, small_person, body_point_outside_window and "
                                    "wholebody_point_outside_window are candidates. pose_parity.py branches lists "
                                    "the persons that run each branch in a dump (the selection pass).",
        "persons": all_persons,
    }


def write_boxset(path: Path, payload: Mapping[str, Any]) -> None:
    """Write the set with one person on each line (a small, readable file)."""
    head = dict(payload)
    head["persons"] = "@PERSONS@"
    text = json.dumps(to_plain(head), indent=2)
    newline = "\n"
    lines = ("," + newline).join("    " + json.dumps(to_plain(person), separators=(", ", ": "))
                                 for person in payload["persons"])
    text = text.replace('"@PERSONS@"', "[" + newline + lines + newline + "  ]") + newline
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8", newline=newline)
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--set", choices=("cpu", "full"), default="cpu")
    parser.add_argument("--target", type=int, default=CPU_TARGET, help="size of the cpu set (default 300)")
    parser.add_argument("--coco-root", type=Path, default=COCO_ROOT_DEFAULT)
    parser.add_argument("--wholebody-ann", type=Path, default=WHOLEBODY_ANN_DEFAULT)
    parser.add_argument("--out", type=Path, default=None, help="default: the recorded cpu set in this folder")
    parser.add_argument("--no-pixels", action="store_true", help="skip the facts that need the image pixels")
    args = parser.parse_args()
    args.coco_root = args.coco_root.resolve()
    out = args.out or (BOXSET_CPU if args.set == "cpu" else None)
    if out is None:
        raise SystemExit("--set full needs --out (a scratch file; the full set is large)")
    payload = build(args)
    write_boxset(out, payload)
    try:
        shown = out.resolve().relative_to(REPO).as_posix()
    except ValueError:
        shown = out.name
    log(f"wrote {shown}: {len(payload['persons'])} persons; classes without a person: "
        f"{payload['classes_without_person']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
