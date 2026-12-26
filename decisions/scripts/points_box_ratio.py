"""The size of the box around the 133 whole-body points over the box around the points of an RTMPose family.

    uv run python decisions/scripts/points_box_ratio.py <halpe_val_v1.json> <coco_wholebody_val_v1.0.json>

The pipeline yolox-rtmw-wholebody multiplies the box around the 133 points of COCO_WholeBody by 1.21.
A family with fewer points gives a smaller box around the same person. For each person with a label
(v > 0) for each point of the family, the script gives the ratio of the two boxes, for the width and
the height. ``missing`` is the largest number of points of the 133 with no label: only one person of
Halpe val has a label for each point. The value for the family is 1.21 x sqrt(median width ratio x median height ratio). The
interval is the 2.5 and the 97.5 percentile of 2000 bootstrap samples of the persons. It prints JSON.

Halpe has 136 points: 0 to 16 body, 17 to 19 head, neck and hip, 20 to 25 feet, 26 to 93 face, 94 to
135 hands. The points without 17 to 19 are the 133 points. neck and hip have no label in Halpe val.
They are inside the box of the other points, so the script does not use them. COCO-WholeBody has no head point.
"""

import json
import sys

import numpy as np

BUILT_IN = 1.21


def value(ratios: np.ndarray) -> float:
    return BUILT_IN * float(np.sqrt(np.prod(np.median(ratios, axis=0))))


def report(people: np.ndarray, points: list[int], whole: list[int], missing: int) -> dict:
    """`people` is (N, P, 3) with x, y and v. Each point of `points` must have a label."""
    has = people[:, :, 2] > 0
    chosen = has[:, points].all(1) & ((~has[:, whole]).sum(1) <= missing)
    used = np.where(has[chosen][:, :, None], people[chosen][:, :, :2], np.nan)
    size = [np.nanmax(used[:, index], axis=1) - np.nanmin(used[:, index], axis=1) for index in (whole, points)]
    keep = (size[1].min(1) > 0) & (size[0].max(1) >= 40)
    ratios = size[0][keep] / size[1][keep]
    rng = np.random.default_rng(0)
    samples = [value(ratios[rng.integers(0, len(ratios), len(ratios))]) for _ in range(2000)]
    return {"persons": len(ratios), "median_width_ratio": round(float(np.median(ratios[:, 0])), 4),
            "median_height_ratio": round(float(np.median(ratios[:, 1])), 4), "expand_ratio": round(value(ratios), 3),
            "interval": [round(float(v), 3) for v in np.percentile(samples, [2.5, 97.5])]}


if __name__ == "__main__":
    halpe, coco = (json.load(open(path, encoding="utf-8"))["annotations"] for path in sys.argv[1:3])
    halpe = np.array([a["keypoints"] for a in halpe], float).reshape(-1, 136, 3)
    parts = ("keypoints", "foot_kpts", "face_kpts", "lefthand_kpts", "righthand_kpts")
    coco = np.array([sum((a[p] for p in parts), []) for a in coco if not a["iscrowd"]], float).reshape(-1, 133, 3)
    body, whole = list(range(17)), [*range(17), *range(20, 136)]
    halpe26 = [*body, 17, *range(20, 26)]
    print(json.dumps({f"missing <= {m}": {
        "halpe, coco17": report(halpe, body, whole, m), "halpe, halpe26": report(halpe, halpe26, whole, m),
        "coco_wholebody, coco17": report(coco, body, list(range(133)), m)} for m in (0, 10, 20, 40)}, indent=1))
