"""In-container fp32 ONNX export worker (runs inside the openmmlab-exporter image).

Invoked as:
  python3 /repo/exporter/worker/export_fp32.py \
      --model-cfg /repo/mmdeploy-convert/model_cfgs/<cfg> \
      --deploy-cfg /repo/mmdeploy-convert/deploy_cfgs/<cfg> \
      --weights /repo/mmdeploy-convert/pth/<pth> \
      --out /repo/build/dynamic/<model>_fp32_dynamic.onnx \
      --pipeline-out ... --env-out ... --img-h H --img-w W

Exports a dynamic-batch fp32 ONNX via mmdeploy's deploy.py; batch
specialization happens host-side (exporter.export_onnx.specialize_batch).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/repo")


BACKEND_ONNXRUNTIME = "/root/workspace/mmdeploy/configs/_base_/backends/onnxruntime.py"


def _resolve_sample_img() -> str:
    """deploy.py requires a sample image; prefer the mounted COCO cache."""
    import glob

    candidates = sorted(glob.glob("/repo/coco_cache/coco/images/val2017/*.jpg"))
    if candidates:
        return candidates[0]
    import tempfile

    import numpy as np

    path = os.path.join(tempfile.mkdtemp(prefix="rtm_sample_"), "sample.jpg")
    try:
        import cv2

        cv2.imwrite(path, np.zeros((64, 64, 3), dtype=np.uint8))
    except ImportError:
        from PIL import Image

        Image.fromarray(np.zeros((64, 64, 3), dtype=np.uint8)).save(path)
    return path


def onnx_input_shape(img_h: int, img_w: int) -> tuple[int, int]:
    """mmdeploy's onnx_config.input_shape is (width, height), not (height, width)."""
    return (img_w, img_h)


def _merge_deploy_cfg(deploy_cfg_path: str, img_h: int, img_w: int) -> str:
    from mmengine import Config

    # Merge the onnxruntime backend base config with the repo shape config.
    backend_cfg = Config.fromfile(BACKEND_ONNXRUNTIME)
    shape_cfg = Config.fromfile(deploy_cfg_path)
    cfg = Config(backend_cfg.to_dict())
    cfg.merge_from_dict(shape_cfg.to_dict())
    # Batch stays dynamic (dim_param); pinning to a fixed batch happens
    # host-side in exporter.export_onnx.specialize_batch.
    cfg.onnx_config.input_shape = onnx_input_shape(img_h, img_w)
    merged_path = Path(tempfile.mkstemp(suffix=".py", prefix="rtm_deploy_")[1])
    cfg.dump(str(merged_path))
    return str(merged_path)


def _run_deploy(merged_cfg: str, model_cfg: str, weights: str, work_dir: str) -> None:
    device = "cuda:0" if _cuda_available() else "cpu"
    command = [
        "python3", "/root/workspace/mmdeploy/tools/deploy.py",
        merged_cfg, model_cfg, weights,
        _resolve_sample_img(),
        "--work-dir", work_dir,
        "--device", device,
        "--dump-info",
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        tail = "\n".join((result.stdout + result.stderr).splitlines()[-40:])
        raise RuntimeError(f"mmdeploy deploy.py failed:\n{tail}")
    print(result.stdout[-3000:])


def _cuda_available() -> bool:
    """CUDA export needs both a visible GPU AND an onnxruntime CUDA provider.

    The mmdeploy base image ships a CPU-only onnxruntime; deploy.py validates
    the export by running the ONNX in ORT, which fails when the traced model
    holds CUDA tensors but ORT only has CPU providers.
    """
    try:
        import torch

        if not torch.cuda.is_available():
            return False
        import onnxruntime as ort

        return "CUDAExecutionProvider" in ort.get_available_providers()
    except Exception:
        return False


def export(args: argparse.Namespace) -> None:
    work_dir = tempfile.mkdtemp(prefix="rtm_export_")
    merged_cfg = _merge_deploy_cfg(args.deploy_cfg, args.img_h, args.img_w)
    try:
        _run_deploy(merged_cfg, args.model_cfg, args.weights, work_dir)
        candidates = sorted(glob.glob(os.path.join(work_dir, "*.onnx")))
        if not candidates:
            raise RuntimeError(f"no .onnx produced in work dir {work_dir}")
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_suffix(".tmp")
        shutil.copy2(candidates[0], tmp_path)
        os.replace(tmp_path, out_path)
        print(f"wrote onnx: {out_path}")

        pipeline_candidates = sorted(glob.glob(os.path.join(work_dir, "pipeline.json")))
        if pipeline_candidates:
            shutil.copy2(pipeline_candidates[0], args.pipeline_out)
            print(f"wrote pipeline json: {args.pipeline_out}")
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    from exporter.worker.collect_env import write_env

    write_env(args.env_out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-cfg", required=True)
    parser.add_argument("--deploy-cfg", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--pipeline-out", required=True)
    parser.add_argument("--env-out", required=True)
    parser.add_argument("--img-h", type=int, required=True)
    parser.add_argument("--img-w", type=int, required=True)
    args = parser.parse_args()
    export(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
