"""In-container ONNX full-eval worker (full COCO val2017, onnxruntime backend).

Runs the exported ONNX through mmdeploy's task processor with the repo's
standard test pipeline (the exact flow of mmdeploy's tools/test.py, minus
visualization), collecting predictions batch-by-batch with drop_last, then
evaluates them with pycocotools via _eval_common. Writes metrics.json consumed
by exporter.validation.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from copy import deepcopy

sys.path.insert(0, "/repo")

BACKEND_ONNXRUNTIME = "/root/workspace/mmdeploy/configs/_base_/backends/onnxruntime.py"


def _merged_deploy_cfg(deploy_cfg_path: str, work_dir: str) -> str:
    import mmengine

    backend_cfg = mmengine.Config.fromfile(BACKEND_ONNXRUNTIME)
    shape_cfg = mmengine.Config.fromfile(deploy_cfg_path)
    merged = mmengine.Config(backend_cfg.to_dict())
    merged.merge_from_dict(shape_cfg.to_dict())
    merged_path = os.path.join(work_dir, "_deploy_cfg.py")
    merged.dump(merged_path)
    return merged_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-cfg", required=True, help="export (no-nms) model config, container path")
    parser.add_argument("--deploy-cfg", required=True, help="shape config, container path")
    parser.add_argument("--onnx", required=True, help="exported ONNX artifact, container path")
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--coco-root", required=True, help="container path of the COCO cache")
    parser.add_argument("--out", required=True, help="metrics json out (container path)")
    parser.add_argument("--pose", action="store_true")
    parser.add_argument("--person-only", action="store_true")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    from exporter.worker import _eval_common as common

    if args.device is None:
        args.device = common.default_device()
    print(f"eval device: {args.device}")

    import mmengine
    from mmdeploy.apis import build_task_processor
    from mmdeploy.utils.config_utils import load_config

    work_dir = tempfile.mkdtemp(prefix="rtm_eval_onnx_")
    derived_cfg = os.path.join(work_dir, "_model_cfg.py")
    common.write_derived_cfg(
        args.model_cfg,
        derived_cfg,
        coco_root=args.coco_root,
        batch_size=args.batch,
        pose=args.pose,
    )
    deploy_cfg = _merged_deploy_cfg(args.deploy_cfg, work_dir)

    deploy_cfg, model_cfg = load_config(deploy_cfg, derived_cfg)
    task_processor = build_task_processor(model_cfg, deploy_cfg, args.device)

    test_dataloader_cfg = deepcopy(model_cfg["test_dataloader"])
    dataset = task_processor.build_dataset(test_dataloader_cfg["dataset"])
    test_dataloader_cfg["dataset"] = dataset
    common.configure_onnx_eval_dataloader(test_dataloader_cfg, args.batch)
    dataloader = task_processor.build_dataloader(test_dataloader_cfg)
    print(
        f"starting ONNX evaluation: {len(dataset)} images, batch {args.batch}, "
        "dataloader workers 0",
        flush=True,
    )

    model = task_processor.build_backend_model(
        [args.onnx], data_preprocessor_updater=task_processor.update_data_preprocessor
    )
    print("ONNX backend ready; beginning inference", flush=True)

    predictions = []
    for index, data in enumerate(dataloader):
        if index == 0:
            print("first ONNX evaluation batch loaded", flush=True)
        preds = model.test_step(data)
        if not isinstance(preds, (list, tuple)):
            preds = [preds]
        predictions.extend(preds)
        if (index + 1) % 50 == 0:
            print(f"evaluated {(index + 1) * args.batch} images", flush=True)

    pkl_path = os.path.join(work_dir, "predictions.pkl")
    mmengine.dump(predictions, pkl_path)
    print(f"collected {len(predictions)} predictions; running COCO metrics", flush=True)

    metrics = common.evaluate_pkl(
        pkl_path, args.coco_root, args.batch, args.pose,
        person_only=args.person_only,
        apply_nms=True,
    )
    common.write_metrics(args.out, metrics)
    print(f"wrote evaluation metrics: {args.out}", flush=True)
    try:
        model.destroy()
    except AttributeError:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
