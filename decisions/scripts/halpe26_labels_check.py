"""Compare the 26 body points of halpe_val_v1.json with the COCO-WholeBody labels of the same persons (ADR-3BPD).

    uv run python decisions/scripts/halpe26_labels_check.py <halpe_val_v1.json> <coco_wholebody_val_v1.0.json>

It prints the labelled count of each point, the agreement of the 17 COCO points, and the median
distance of the 6 foot points as a fraction of the square root of the area.
"""
import json
import sys

import numpy as np

halpe, coco = ({a["id"]: a for a in json.load(open(p, encoding="utf-8"))["annotations"]} for p in sys.argv[1:3])
assert halpe.keys() == coco.keys()
ids = sorted(halpe)
H = np.array([halpe[i]["keypoints"][:78] for i in ids], float).reshape(-1, 26, 3)
C = np.array([coco[i]["keypoints"] + coco[i]["foot_kpts"] for i in ids], float).reshape(-1, 23, 3)
valid = np.array([coco[i]["foot_valid"] for i in ids])
scale = np.sqrt([halpe[i]["area"] for i in ids])
both = (H[:, :17, 2] > 0) & (C[:, :17, 2] > 0)
feet = {}
for h, c in ((20, 17), (21, 20), (22, 18), (23, 21), (24, 19), (25, 22)):  # the mapping coco_halpe26 of mmpose
    use = (H[:, h, 2] > 0) & (C[:, c, 2] > 0) & valid
    feet[h] = round(float(np.median(np.linalg.norm(H[use, h, :2] - C[use, c, :2], axis=1) / scale[use])), 4)
print(json.dumps({
    "persons": len(ids),
    "same_image_box_area": all(halpe[i]["image_id"] == coco[i]["image_id"] and np.allclose(halpe[i]["bbox"], coco[i]["bbox"], atol=0.02)
                               and abs(halpe[i]["area"] - coco[i]["area"]) < 0.01 for i in ids),
    "labelled_per_point": (H[:, :, 2] > 0).sum(0).tolist(),
    "body_points_in_both": int(both.sum()),
    "body_max_distance_px": float(np.abs(H[:, :17, :2] - C[:, :17, :2])[both].max()),
    "body_only_halpe": int(((H[:, :17, 2] > 0) & (C[:, :17, 2] == 0)).sum()),
    "body_only_coco": int(((H[:, :17, 2] == 0) & (C[:, :17, 2] > 0)).sum()),
    "foot_median_distance_per_sqrt_area": feet,
}, indent=1))
