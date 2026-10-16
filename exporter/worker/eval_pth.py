"""In-container PyTorch fp32 baseline eval worker (full COCO val2017).

Runs mmdet/mmpose tools/test.py with a derived cfg repointed at the mounted
COCO cache, then evaluates the predictions pkl with pycocotools. Writes
metrics.json for the host-side baseline cache (exporter.validation).
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile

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
    args = parser.parse_args()

    from exporter.worker import _eval_common as common

    if args.device is None:
        args.device = common.default_device(require_ort_cuda=False)
    print(f"eval device: {args.device}")

    work_dir = tempfile.mkdtemp(prefix="rtm_eval_pth_")
    derived_cfg = os.path.join(work_dir, "_model_cfg.py")
    common.write_derived_cfg(
        args.model_cfg,
        derived_cfg,
        coco_root=args.coco_root,
        batch_size=args.batch,
        pose=args.pose,
    )

    pkl_path = os.path.join(work_dir, "predictions.pkl")
    tool = TOOL_POSE if args.pose else TOOL_DET
    common.run_command(
        [
            "python3", tool,
            derived_cfg,
            args.weights,
            "--out", pkl_path,
            "--cfg-options", f"device={args.device}",
        ]
    )
    metrics = common.evaluate_pkl(
        pkl_path, args.coco_root, args.batch, args.pose,
        person_only=args.person_only,
    )
    common.write_metrics(args.out, metrics)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
