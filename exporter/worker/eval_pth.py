"""In-container PyTorch fp32 baseline eval worker (full COCO val2017 by default).

Runs mmdet/mmpose tools/test.py with a derived cfg repointed at the mounted
COCO cache, then evaluates the predictions pkl with pycocotools. Writes
metrics.json for the host side (the source pass of the pipeline).

Optional flags (the container runs Python 3.8; keep this file 3.8-compatible):

- ``--image-ids FILE``: evaluate only these image ids, in this order. The worker writes a
  filtered copy of the annotation file next to ``--out``, points the derived config at it, and
  keeps ``drop_last=True``. Scoring uses only the images that were evaluated.
- ``--predictions-out PATH``: write the raw tools/test.py detections as JSON before scoring.

Without these flags the behaviour is the same as before.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time

sys.path.insert(0, "/repo")

TOOL_DET = "/root/workspace/mmdet/tools/test.py"
TOOL_POSE = "/root/workspace/mmpose/tools/test.py"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-cfg", required=True, help="baseline (NMS) model config, container path")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--coco-root", required=True, help="container path of the COCO cache")
    parser.add_argument("--out", required=True, help="metrics json out (container path)")
    parser.add_argument("--pose", action="store_true")
    parser.add_argument("--person-only", action="store_true")
    parser.add_argument("--device", default=None)
    parser.add_argument("--image-ids", default=None, help="JSON array of image ids to evaluate, in order")
    parser.add_argument("--predictions-out", default=None, help="write the raw detections as JSON")
    args = parser.parse_args()

    from exporter.worker import _eval_common as common

    if args.device is None:
        args.device = common.default_device(require_ort_cuda=False)
    print(f"eval device: {args.device}")

    work_dir = tempfile.mkdtemp(prefix="rtm_eval_pth_")
    derived_cfg = os.path.join(work_dir, "_model_cfg.py")

    image_ids = None
    subset_ann = None
    if args.image_ids:
        image_ids = common.read_image_ids(args.image_ids)
        subset_ann = common.write_subset_annotations(
            args.coco_root,
            args.pose,
            image_ids,
            os.path.join(os.path.dirname(os.path.abspath(args.out)), "annotations_subset.json"),
        )
        print(f"evaluating {len(image_ids)} image ids from {args.image_ids}")

    common.write_derived_cfg(
        args.model_cfg,
        derived_cfg,
        coco_root=args.coco_root,
        batch_size=args.batch,
        pose=args.pose,
        ann_override=subset_ann,
    )

    pkl_path = os.path.join(work_dir, "predictions.pkl")
    tool = TOOL_POSE if args.pose else TOOL_DET
    started = time.time()
    common.run_command(
        [
            "python3", tool,
            derived_cfg,
            args.weights,
            "--out", pkl_path,
            "--cfg-options", f"device={args.device}",
        ]
    )
    test_seconds = time.time() - started
    if args.predictions_out:
        common.dump_predictions(pkl_path, args.predictions_out)
    metrics = common.evaluate_pkl(
        pkl_path, args.coco_root, args.batch, args.pose,
        person_only=args.person_only,
        ann_path=subset_ann,
        image_ids=image_ids,
    )
    metrics["timing"] = {"test_seconds": round(test_seconds, 3)}
    common.write_metrics(args.out, metrics)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
