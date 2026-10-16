"""Shared helpers for the in-container COCO val2017 eval workers.

Both eval_pth.py and eval_onnx.py: (1) write a derived model config whose
test_dataloader is repointed at the mounted COCO val2017 cache with
batch_size/drop_last set, (2) run the relevant tools/test.py, (3) evaluate the
predictions pkl with pycocotools (COCOeval), remapping RTMW's 133 wholebody
keypoints to the 17 COCO body keypoints for pose, and (4) write metrics.json.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/repo")

# COCO-17 body keypoints are indices 0-16 of the Halpe-133 wholebody layout
# (same order as COCO person keypoints) — see exporter.wholebody_schema.
WHOLEBODY133_TO_COCO17 = list(range(17))

DET_ANN = "coco/annotations/instances_val2017.json"
POSE_ANN = "coco/annotations/person_keypoints_val2017.json"
VAL_IMG_DIR = "coco/images/val2017"


def default_device(*, require_ort_cuda: bool = True) -> str:
    """cuda:0 when torch CUDA is available (and, for ORT-backed eval, an ORT CUDA provider).

    The mmdeploy base image ships a CPU-only onnxruntime, so ONNX-backend eval
    with CUDA tensors fails; PyTorch-only eval can still use the GPU.
    """
    try:
        import torch

        if not torch.cuda.is_available():
            return "cpu"
        if require_ort_cuda:
            import onnxruntime as ort

            return "cuda:0" if "CUDAExecutionProvider" in ort.get_available_providers() else "cpu"
        return "cuda:0"
    except Exception:
        return "cpu"


def ann_file(coco_root: str, pose: bool) -> str:
    return os.path.join(coco_root, POSE_ANN if pose else DET_ANN)


def img_dir(coco_root: str) -> str:
    return os.path.join(coco_root, VAL_IMG_DIR)


def dataset_length(coco_root: str) -> int:
    return sum(1 for _ in Path(img_dir(coco_root)).glob("*.jpg"))


def write_derived_cfg(
    model_cfg: str,
    out_path: str,
    *,
    coco_root: str,
    batch_size: int,
    pose: bool,
    input_h: int | None = None,
    input_w: int | None = None,
) -> str:
    """Derived cfg with the test dataloader repointed at the COCO cache.

    Keeps the base dataset type and pipeline (they already match the model);
    for pose the dataset type is switched to mmpose's COCO 17-keypoint
    CocoDataset so person_keypoints_val2017.json decodes correctly.
    """
    ann = ann_file(coco_root, pose).replace("\\", "/")
    imgs = img_dir(coco_root).replace("\\", "/")
    lines = [
        f"_base_ = ['{model_cfg}']",
        "test_dataloader = dict(",
        f"    batch_size={batch_size},",
        "    drop_last=True,",
        "    dataset=dict(",
    ]
    if pose:
        lines.append("        type='CocoDataset',")
    lines.extend(
        [
            f"        ann_file='{ann}',",
            "        data_prefix=dict(img='" + imgs + "'),",
            "    ),",
            ")",
            "test_evaluator = dict(",
            "    type='CocoMetric',",
            f"    ann_file='{ann}',",
            f"    metric='{'keypoints' if pose else 'bbox'}',",
            ")",
        ]
    )
    Path(out_path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def run_command(command: list[str]) -> None:
    print("Running:", " ".join(command))
    result = subprocess.run(command, capture_output=True, text=True)
    if result.stdout:
        print(result.stdout[-3000:])
    if result.returncode != 0:
        tail = "\n".join((result.stdout + result.stderr).splitlines()[-40:])
        raise RuntimeError(f"command failed ({result.returncode}):\n{tail}")


def _dataset_length_or_default(coco_root: str) -> int:
    try:
        return dataset_length(coco_root)
    except OSError:
        return 0


def _consumer_nms(bboxes, labels, scores, score_thr: float = 0.05, iou_thr: float = 0.6,
                  max_per_img: int = 100):
    """Class-wise NMS decoding for raw-head detection exports (RTMDet test_cfg)."""
    import numpy as np
    import torch
    from torchvision.ops import nms

    bboxes = torch.as_tensor(np.asarray(bboxes), dtype=torch.float32)
    scores_t = torch.as_tensor(np.asarray(scores), dtype=torch.float32)
    labels_t = torch.as_tensor(np.asarray(labels), dtype=torch.long)
    keep = scores_t >= score_thr
    bboxes, scores_t, labels_t = bboxes[keep], scores_t[keep], labels_t[keep]
    keep_indices = []
    for label in labels_t.unique():
        mask = labels_t == label
        keep_indices.append(nms(bboxes[mask], scores_t[mask], iou_thr))
    if not keep_indices:
        return [], [], []
    kept = torch.cat(keep_indices)
    order = scores_t[kept].argsort(descending=True)[:max_per_img]
    kept = kept[order]
    return (bboxes[kept].tolist(), labels_t[kept].tolist(), scores_t[kept].tolist())


def evaluate_pkl(
    pkl_path: str,
    coco_root: str,
    batch_size: int,
    pose: bool,
    person_only: bool = False,
    apply_nms: bool = False,
) -> dict:
    """Evaluate a tools/test.py predictions pkl with pycocotools COCOeval.

    Person-only detection models are headline-reported on the person category:
    standard COCOeval AP averages over every GT category, which would divide a
    person model's AP by ~80. Full-dataset AP/AR are always kept in the detail
    block for transparency.

    ``apply_nms`` runs the consumer-side decoding the sidecar contract declares
    for raw-head exports (score >= 0.05, class-wise NMS IoU 0.6, top 100) so
    that ONNX validation is comparable to the NMS'd PyTorch baseline — this
    mirrors how Ultralytics validates its (un-NMS'd) ONNX exports through its
    predictor postprocess.
    """
    import numpy as np
    import mmengine
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    samples = mmengine.load(pkl_path)
    ann = ann_file(coco_root, pose)
    coco_gt = COCO(ann)

    results: list[dict] = []
    for sample in samples:
        image_id = int(sample["img_id"]) if isinstance(sample, dict) else int(sample.img_id)
        pred = sample["pred_instances"] if isinstance(sample, dict) else sample.pred_instances
        if pose:
            keypoints = pred["keypoints"] if isinstance(pred, dict) else pred.keypoints
            kpt_scores = (
                pred["keypoint_scores"] if isinstance(pred, dict) else pred.keypoint_scores
            )
            import numpy as np

            keypoints = np.asarray(keypoints)
            kpt_scores = np.asarray(kpt_scores)
            for person, scores in zip(keypoints, kpt_scores):
                mapped = person[WHOLEBODY133_TO_COCO17]
                kpts: list[float] = []
                for (x, y), score in zip(mapped, scores[WHOLEBODY133_TO_COCO17]):
                    kpts.extend([float(x), float(y), 2.0 if score > 0 else 1.0])
                results.append(
                    {
                        "image_id": image_id,
                        "category_id": 1,
                        "keypoints": kpts,
                        "score": float(scores[WHOLEBODY133_TO_COCO17].mean()),
                    }
                )
        else:
            bboxes = pred["bboxes"] if isinstance(pred, dict) else pred.bboxes
            labels = pred["labels"] if isinstance(pred, dict) else pred.labels
            scores = pred["scores"] if isinstance(pred, dict) else pred.scores
            if apply_nms:
                bboxes, labels, scores = _consumer_nms(bboxes, labels, scores)
            for box, label, score in zip(bboxes, labels, scores):
                x1, y1, x2, y2 = [float(v) for v in box]
                results.append(
                    {
                        "image_id": image_id,
                        "category_id": int(label) + 1,
                        "bbox": [x1, y1, x2 - x1, y2 - y1],
                        "score": float(score),
                    }
                )

    if not results:
        raise RuntimeError(f"no predictions extracted from {pkl_path}")

    import json as _json
    import tempfile as _tempfile

    dt_path = os.path.join(_tempfile.mkdtemp(prefix="rtm_eval_"), "results.json")
    with open(dt_path, "w") as handle:
        _json.dump(results, handle)
    coco_dt = coco_gt.loadRes(dt_path)

    evaluator = COCOeval(coco_gt, coco_dt, iouType="keypoints" if pose else "bbox")
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    full_ap = float(evaluator.stats[0])
    full_ar = float(evaluator.stats[8])

    ap, ar = full_ap, full_ar
    detail: dict = {"full_dataset_ap": full_ap, "full_dataset_ar": full_ar}
    if pose:
        detail.update({"pose_ap": full_ap, "pose_ar": full_ar})
    elif person_only:
        person_id = coco_gt.getCatIds(catNms=["person"])[0]
        person_index = list(evaluator.params.catIds).index(person_id)
        precision = evaluator.eval["precision"]  # [T, R, K, A, M] (K = axis 2)
        recall = evaluator.eval["recall"]  # [T, K, A, M] (K = axis 1)
        person_ap = float(np.take(precision, person_index, axis=2).mean())
        person_ar = float(np.take(recall, person_index, axis=1).mean())
        detail.update({"person_ap": person_ap, "person_ar": person_ar})
        ap, ar = person_ap, person_ar
    else:
        detail.update({"box_ap": full_ap, "box_ar": full_ar})

    full = _dataset_length_or_default(coco_root)
    evaluated = (full // batch_size) * batch_size if full else None
    dropped = (full - evaluated) if full else None
    return {
        "ap": ap,
        "ar": ar,
        "metrics_detail": detail,
        "full_image_count": full,
        "evaluated_image_count": evaluated,
        "dropped_image_count": dropped,
        "dropped_percent": round(100 * dropped / full, 2) if full else None,
        "batch_size": batch_size,
        "dataset": "coco_val2017",
    }


def write_metrics(out_path: str, metrics: dict) -> None:
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    os.replace(tmp_path, out_path)
    print(f"wrote metrics: {out_path}")
