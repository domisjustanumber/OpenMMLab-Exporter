"""Score GT-derived 'perfect' predictions through evaluate_pkl (runs in the container)."""
import json
import sys

import mmengine

sys.path.insert(0, "/repo")
from exporter.worker import _eval_common as common

coco_root = "/repo/coco_cache"
ann = json.load(open(f"{coco_root}/{common.DET_ANN}"))
cat_ids = sorted(c["id"] for c in ann["categories"])
by_img = {}
for a in ann["annotations"]:
    if a.get("iscrowd"):
        continue
    by_img.setdefault(a["image_id"], []).append(a)


def samples(person_only):
    out = []
    for im in ann["images"]:
        anns = [a for a in by_img.get(im["id"], []) if not person_only or a["category_id"] == 1]
        out.append({"img_id": im["id"], "pred_instances": {
            "bboxes": [[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]] for a in anns],
            "labels": [0 if person_only else cat_ids.index(a["category_id"]) for a in anns],
            "scores": [1.0] * len(anns),
        }})
    return out


for person_only in (False, True):
    mmengine.dump(samples(person_only), "/tmp/p.pkl")
    m = common.evaluate_pkl("/tmp/p.pkl", coco_root, 1, False, person_only=person_only)
    print(f"RESULT person_only={person_only} ap={m['ap']:.4f} ar={m['ar']:.4f}")
