"""Check the COCO-WholeBody val annotations and write the person subset of the RTMW wrist-gate study.

This script uses ASD-STE100 Simplified Technical English.

It reads ``coco_wholebody_val_v1.0.json`` and the COCO val2017 ``person_keypoints_val2017.json``
with ``json`` only (no pycocotools, AGENTS.md section 4). It runs the data checks 1 to 6 of the
study plan (section 2.4) and writes the persons, boxes, labels and splits (section 2.5).

Command::

    uv run python notes/decisions/scripts/rtmw_wrist_gate_data.py \
        --wholebody-ann <path>/coco_wholebody_val_v1.0.json \
        --coco-root <path>/_datasets/coco_data/coco_val2017 --out <dir>

Inputs:

- ``--wholebody-ann``: the COCO-WholeBody v1.0 val file.
- ``--coco-root``: the COCO val2017 root with ``coco/annotations/person_keypoints_val2017.json``
  and ``coco/images/val2017/``.

Outputs (in ``--out``):

- ``data_checks.json``: the results of the checks. ``stop`` is true when check 2 or 3 fails for more
  than 1 % of the persons. Then the study stops and asks the user.
- ``subset.json``: one row for each person that is not a crowd, with ``num_keypoints > 0`` and a box
  with ``w > 1`` and ``h > 1``. Each row has the box, the COCO ``area``, the area group, the split
  (``fit`` for an even ``image_id``, ``test`` for an odd one), the 17 body points, and for each side
  the labels ``Lh`` (hand valid), ``Lv`` (body wrist ``v = 2``) and ``Ll`` (body wrist ``v >= 1``),
  the hand box and the hand root. ``parity_ann_ids`` are the first 300 persons of the primary set
  (area ``>= 32 * 32``) by annotation id. ``single_person_image_ids`` are the images with exactly one
  person annotation and no crowd annotation.

Decision entry: ``notes/decisions/<NNNN>-rtmw-wrist-gate.md``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

LEFT_WRIST, RIGHT_WRIST = 9, 10
SIDES = {"left": ("lefthand_valid", "lefthand_kpts", "lefthand_box", LEFT_WRIST),
         "right": ("righthand_valid", "righthand_kpts", "righthand_box", RIGHT_WRIST)}
PRIMARY_AREA = 32 * 32
LARGE_AREA = 96 * 96
PARITY_COUNT = 300
STOP_SHARE = 0.01


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def triplets(values: list[float]) -> list[tuple[float, float, float]]:
    return [(values[i], values[i + 1], values[i + 2]) for i in range(0, len(values), 3)]


def v_values(annotations: list[dict], field: str) -> dict[str, int]:
    counts: Counter = Counter()
    for ann in annotations:
        for _, _, v in triplets(ann.get(field) or []):
            counts[repr(v)] += 1
    return dict(sorted(counts.items()))


def area_group(area: float) -> str:
    if area >= LARGE_AREA:
        return "large"
    return "medium" if area >= PRIMARY_AREA else "small"


def side_check(annotations: list[dict]) -> dict[str, dict[str, float]]:
    """Check 5: a valid hand root is nearer its own body wrist than the other body wrist."""
    out = {}
    for side, (valid_key, kpts_key, _, own) in SIDES.items():
        other = RIGHT_WRIST if own == LEFT_WRIST else LEFT_WRIST
        nearer = total = 0
        for ann in annotations:
            if not ann.get(valid_key):
                continue
            body = triplets(ann["keypoints"])
            rx, ry, rv = ann[kpts_key][0:3]
            if body[own][2] <= 0 or body[other][2] <= 0 or rv <= 0:
                continue
            total += 1
            d_own = math.dist((rx, ry), body[own][:2])
            d_other = math.dist((rx, ry), body[other][:2])
            nearer += d_own < d_other
        out[side] = {"checked": total, "nearer_own": nearer, "share": nearer / total if total else float("nan")}
    return out


def box_check(annotations: list[dict]) -> dict[str, dict[str, int]]:
    """Check 6: a valid hand has a non-zero box; an invalid hand has all zeros."""
    out = {}
    for side, (valid_key, kpts_key, box_key, _) in SIDES.items():
        counts = Counter()
        for ann in annotations:
            box_zero = not any(ann.get(box_key) or [])
            kpts_zero = not any(ann.get(kpts_key) or [])
            if ann.get(valid_key):
                counts["valid"] += 1
                counts["valid_box_zero"] += box_zero
            else:
                counts["invalid"] += 1
                counts["invalid_box_nonzero"] += not box_zero
                counts["invalid_kpts_nonzero"] += not kpts_zero
        out[side] = dict(counts)
    return out


def compare_with_coco(wb: dict, coco: dict, images_dir: Path) -> dict:
    """Checks 2 and 3: the images and the body annotations are the COCO val2017 ones."""
    coco_images = {img["id"]: img for img in coco["images"]}
    missing_ids = [img["id"] for img in wb["images"] if img["id"] not in coco_images]
    name_diff = [img["id"] for img in wb["images"]
                 if img["id"] in coco_images and coco_images[img["id"]]["file_name"] != img["file_name"]]
    missing_files = [img["file_name"] for img in wb["images"] if not (images_dir / img["file_name"]).is_file()]

    coco_anns = {ann["id"]: ann for ann in coco["annotations"]}
    field_diffs: Counter = Counter()
    bbox_max_abs = 0.0
    shared = only_wb = differing = 0
    for ann in wb["annotations"]:
        ref = coco_anns.get(ann["id"])
        if ref is None:
            only_wb += 1
            continue
        shared += 1
        bad = False
        for key in ("image_id", "iscrowd", "num_keypoints", "keypoints"):
            if ann.get(key) != ref.get(key):
                field_diffs[key] += 1
                bad = True
        if ann["bbox"] != ref["bbox"]:
            field_diffs["bbox"] += 1
            bbox_max_abs = max(bbox_max_abs, max(abs(a - b) for a, b in zip(ann["bbox"], ref["bbox"])))
            bad = True
        differing += bad
    wb_ids = {ann["id"] for ann in wb["annotations"]}
    only_coco = sum(1 for ann_id in coco_anns if ann_id not in wb_ids)
    return {
        "images": len(wb["images"]),
        "image_ids_not_in_coco": len(missing_ids),
        "file_name_differs": len(name_diff),
        "files_missing_on_disk": len(missing_files),
        "annotations_shared": shared,
        "annotations_only_wholebody": only_wb,
        "annotations_only_coco": only_coco,
        "annotations_differing": differing,
        "field_differences": dict(field_diffs),
        "bbox_max_abs_difference": bbox_max_abs,
    }


def person_rows(wb: dict) -> tuple[list[dict], dict[str, int]]:
    images = {img["id"]: img for img in wb["images"]}
    rows = []
    counts = Counter()
    for ann in sorted(wb["annotations"], key=lambda a: a["id"]):
        counts["persons"] += 1
        if ann.get("iscrowd"):
            continue
        counts["non_crowd"] += 1
        if ann.get("num_keypoints", 0) <= 0:
            continue
        counts["non_crowd_with_keypoints"] += 1
        x, y, w, h = ann["bbox"]
        if w <= 1 or h <= 1:
            continue
        counts["subset"] += 1
        body = triplets(ann["keypoints"])
        img = images[ann["image_id"]]
        row = {
            "ann_id": ann["id"],
            "image_id": ann["image_id"],
            "file_name": img["file_name"],
            "image_size": [img["width"], img["height"]],
            "bbox": [x, y, w, h],
            "area": ann["area"],
            "area_group": area_group(ann["area"]),
            "split": "fit" if ann["image_id"] % 2 == 0 else "test",
            "keypoints": ann["keypoints"],
            "hands": {},
        }
        for side, (valid_key, kpts_key, box_key, wrist) in SIDES.items():
            v = body[wrist][2]
            valid = bool(ann.get(valid_key))
            counts[f"{side}_hand_valid"] += valid
            row["hands"][side] = {
                "Lh": int(valid),
                "Lv": int(v == 2),
                "Ll": int(v >= 1),
                "wrist_v": v,
                "hand_box": ann.get(box_key),
                "hand_root": ann[kpts_key][0:3] if valid else None,
            }
        rows.append(row)
    return rows, dict(counts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--wholebody-ann", type=Path, required=True)
    parser.add_argument("--coco-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    coco_ann = args.coco_root / "coco" / "annotations" / "person_keypoints_val2017.json"
    images_dir = args.coco_root / "coco" / "images" / "val2017"
    wb = json.loads(args.wholebody_ann.read_text(encoding="utf-8"))
    coco = json.loads(coco_ann.read_text(encoding="utf-8"))

    rows, counts = person_rows(wb)
    comparison = compare_with_coco(wb, coco, images_dir)
    persons = counts["persons"]
    check2_bad = comparison["image_ids_not_in_coco"] + comparison["file_name_differs"] + comparison["files_missing_on_disk"]
    check3_bad = comparison["annotations_differing"]
    stop = check2_bad > STOP_SHARE * comparison["images"] or check3_bad > STOP_SHARE * persons

    per_image = defaultdict(list)
    for ann in wb["annotations"]:
        per_image[ann["image_id"]].append(ann)
    single = sorted(image_id for image_id, anns in per_image.items()
                    if len(anns) == 1 and not anns[0].get("iscrowd"))
    primary = [r for r in rows if r["area"] >= PRIMARY_AREA]
    parity = [r["ann_id"] for r in primary[:PARITY_COUNT]]

    checks = {
        "inputs": {
            "wholebody_ann": {"path": str(args.wholebody_ann), "bytes": args.wholebody_ann.stat().st_size,
                              "sha256": sha256(args.wholebody_ann)},
            "coco_ann": {"path": str(coco_ann), "bytes": coco_ann.stat().st_size, "sha256": sha256(coco_ann)},
        },
        "check1_v_values": {field: v_values(wb["annotations"], field)
                            for field in ("keypoints", "lefthand_kpts", "righthand_kpts")},
        "check2_check3_coco": comparison,
        "check4_counts": counts,
        "check5_side": side_check(wb["annotations"]),
        "check6_boxes": box_check(wb["annotations"]),
        "subset": {
            "rows": len(rows),
            "primary_rows": len(primary),
            "area_groups": dict(Counter(r["area_group"] for r in rows)),
            "splits": dict(Counter(r["split"] for r in rows)),
            "single_person_images": len(single),
            "parity_rows": len(parity),
        },
        "stop": stop,
    }

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "data_checks.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    subset = {"source_sha256": checks["inputs"]["wholebody_ann"]["sha256"], "persons": rows,
              "parity_ann_ids": parity, "single_person_image_ids": single}
    (args.out / "subset.json").write_text(json.dumps(subset), encoding="utf-8")
    print(json.dumps({k: v for k, v in checks.items() if k != "inputs"}, indent=2))


if __name__ == "__main__":
    main()
