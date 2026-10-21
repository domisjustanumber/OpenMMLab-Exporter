"""Shared helpers for the in-container COCO val2017 eval workers.

eval_pth.py (the PyTorch baseline; ONNX artifacts are evaluated host-side by
exporter.onnx_eval): (1) write a derived model config whose
test_dataloader is repointed at the mounted COCO val2017 cache with
batch_size/drop_last set, (2) run the relevant tools/test.py, (3) evaluate the
predictions pkl with pycocotools (COCOeval), remapping RTMW's 133 wholebody
keypoints to the 17 COCO body keypoints for pose, and (4) write metrics.json.

The container runs Python 3.8: keep this file 3.8-compatible (no ``match``, no ``X | Y`` outside
annotations, no ``str.removeprefix``, no ``dict[...]`` at runtime).

Optional subset mode (``image_ids``): a filtered copy of the annotation file holds only the given
images, in the given order, so the derived config evaluates only them. Without it the whole
val2017 annotation file is used, as before.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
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
    ann_override: str | None = None,
) -> str:
    """Derived cfg with the test dataloader repointed at the COCO cache.

    Keeps the base dataset type and pipeline (they already match the model);
    for pose the dataset type is switched to mmpose's COCO 17-keypoint
    CocoDataset so person_keypoints_val2017.json decodes correctly.

    Loader workers are disabled: the training configs inherit 10 persistent
    workers, which exhaust the container's default /dev/shm and die with a
    bus error during evaluation. Single-process loading is fast enough here
    because inference, not decoding, dominates the run.
    """
    ann = (ann_override or ann_file(coco_root, pose)).replace("\\", "/")
    imgs = img_dir(coco_root).replace("\\", "/")
    lines = [
        f"_base_ = ['{model_cfg}']",
        "test_dataloader = dict(",
        f"    batch_size={batch_size},",
        "    drop_last=True,",
        "    num_workers=0,",
        "    persistent_workers=False,",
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



def read_image_ids(path: str) -> list:
    """Read an image id list: a JSON array of integers. The order is kept."""
    with open(path, "r", encoding="utf-8") as handle:
        ids = json.load(handle)
    if not isinstance(ids, list) or not all(isinstance(value, int) for value in ids):
        raise ValueError(f"{path}: expected a JSON array of integer image ids")
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: image ids must be unique")
    return [int(value) for value in ids]


def write_subset_annotations(coco_root: str, pose: bool, image_ids: list, out_path: str) -> str:
    """Write a copy of the annotation file with only *image_ids*, in that order.

    Keeps every category and the other top-level keys. Raises when an id is not in the file.
    """
    with open(ann_file(coco_root, pose), "r", encoding="utf-8") as handle:
        data = json.load(handle)
    by_id = {int(image["id"]): image for image in data["images"]}
    missing = [value for value in image_ids if value not in by_id]
    if missing:
        raise ValueError(f"image ids not in the annotation file: {missing[:10]}")
    wanted = set(image_ids)
    subset = dict(data)
    subset["images"] = [by_id[value] for value in image_ids]
    subset["annotations"] = [a for a in data["annotations"] if int(a["image_id"]) in wanted]
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(subset, handle)
    return out_path


def _field(pred, name):
    return pred[name] if isinstance(pred, dict) else getattr(pred, name)


def _to_list(values) -> list:
    if hasattr(values, "detach"):
        values = values.detach().cpu().numpy()
    if hasattr(values, "tolist"):
        return values.tolist()
    return [list(value) if isinstance(value, (tuple, list)) else value for value in values]


def dump_predictions(pkl_path: str, out_path: str) -> int:
    """Write the raw detections of a tools/test.py pkl as JSON; return the detection count.

    Each detection has ``image_id``, ``bbox_xyxy`` (source pixels), ``score`` and ``label`` (the
    model's class index). Images appear in pkl order. This runs before any scoring.
    """
    import mmengine

    detections = []
    images = []
    for sample in mmengine.load(pkl_path):
        image_id = int(sample["img_id"]) if isinstance(sample, dict) else int(sample.img_id)
        pred = sample["pred_instances"] if isinstance(sample, dict) else sample.pred_instances
        images.append(image_id)
        boxes = _to_list(_field(pred, "bboxes"))
        scores = _to_list(_field(pred, "scores"))
        labels = _to_list(_field(pred, "labels"))
        for box, score, label in zip(boxes, scores, labels):
            detections.append(
                {
                    "image_id": image_id,
                    "bbox_xyxy": [float(v) for v in box],
                    "score": float(score),
                    "label": int(label),
                }
            )
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump({"image_ids": images, "detections": detections}, handle)
    os.replace(tmp_path, out_path)
    print(f"wrote predictions: {out_path} ({len(detections)} detections)")
    return len(detections)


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



def label_to_category_id(label: int, cat_ids: list[int]) -> int:
    """mmdet contiguous label -> COCO category id.

    mmdet's CocoDataset numbers classes 0..K-1 in sorted category-id order, and
    COCO's 80 ids are non-contiguous (1..90), so ``label + 1`` is only right for
    a person-only model, whose single label 0 maps to id 1.
    """
    return int(cat_ids[int(label)])


def _single_category_all_stats(coco_gt, coco_dt, cat_id: int, img_ids=None) -> list:
    """All twelve COCOeval stats, restricted to one category (and to *img_ids* when given)."""
    from pycocotools.cocoeval import COCOeval

    evaluator = COCOeval(coco_gt, coco_dt, iouType="bbox")
    evaluator.params.catIds = [cat_id]
    if img_ids is not None:
        evaluator.params.imgIds = list(img_ids)
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    return [float(value) for value in evaluator.stats]


def _single_category_stats(coco_gt, coco_dt, cat_id: int) -> tuple[float, float]:
    """Standard COCOeval AP/AR (area=all, maxDets=100) restricted to one category."""
    stats = _single_category_all_stats(coco_gt, coco_dt, cat_id)
    return stats[0], stats[8]


def evaluate_pkl(
    pkl_path: str,
    coco_root: str,
    batch_size: int,
    pose: bool,
    person_only: bool = False,
    ann_path: str | None = None,
    image_ids: list | None = None,
) -> dict:
    """Evaluate a tools/test.py predictions pkl with pycocotools COCOeval.

    With *ann_path* (a subset annotation file) and *image_ids*, only the images that appear in
    the pkl and in *image_ids* are scored. Without them, behaviour is unchanged.

    The metrics also hold ``stats`` (all values of the run that gives ``ap``; twelve for bbox)
    and ``pycocotools_version``.

    Person-only detection models are headline-reported on the person category:
    standard COCOeval AP averages over every GT category, which would divide a
    person model's AP by ~80. Full-dataset AP/AR are always kept in the detail
    block for transparency.

    """
    import numpy as np
    import mmengine
    import pycocotools
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    samples = mmengine.load(pkl_path)
    ann = ann_path or ann_file(coco_root, pose)
    coco_gt = COCO(ann)
    # Person-only models are trained on classes=('person',), so their label 0 is
    # the person category, not the first entry of the 80-class list.
    cat_ids = (
        coco_gt.getCatIds(catNms=["person"]) if person_only
        else sorted(coco_gt.getCatIds())
    )

    results: list[dict] = []
    candidate_count = 0
    max_candidate_score = None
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
            candidate_count += len(keypoints)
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
            score_values = (
                scores.detach().cpu().numpy() if hasattr(scores, "detach") else np.asarray(scores)
            )
            candidate_count += int(score_values.size)
            if score_values.size:
                sample_max = float(np.max(score_values))
                max_candidate_score = (
                    sample_max if max_candidate_score is None
                    else max(max_candidate_score, sample_max)
                )
            for box, label, score in zip(bboxes, labels, scores):
                x1, y1, x2, y2 = [float(v) for v in box]
                results.append(
                    {
                        "image_id": image_id,
                        "category_id": label_to_category_id(label, cat_ids),
                        "bbox": [x1, y1, x2 - x1, y2 - y1],
                        "score": float(score),
                    }
                )

    if not results:
        if pose:
            diagnostic = f"{candidate_count} pose candidate(s) returned by the model"
        else:
            diagnostic = (
                f"{candidate_count} detection candidate(s) returned by the model, "
                f"max score={max_candidate_score}"
            )
        raise RuntimeError(
            f"evaluation produced no COCO predictions from {len(samples)} image(s); "
            f"{diagnostic}. This indicates invalid model outputs or a "
            "preprocessing/postprocessing mismatch."
        )

    coco_dt = coco_gt.loadRes(results)

    score_img_ids = None
    if image_ids is not None:
        seen = set(
            int(sample["img_id"]) if isinstance(sample, dict) else int(sample.img_id)
            for sample in samples
        )
        score_img_ids = [value for value in image_ids if value in seen]

    evaluator = COCOeval(coco_gt, coco_dt, iouType="keypoints" if pose else "bbox")
    if score_img_ids is not None:
        evaluator.params.imgIds = list(score_img_ids)
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    full_ap = float(evaluator.stats[0])
    full_ar = float(evaluator.stats[8])

    ap, ar = full_ap, full_ar
    stats = [float(value) for value in evaluator.stats]
    detail: dict = {"full_dataset_ap": full_ap, "full_dataset_ar": full_ar}
    if pose:
        detail.update({"pose_ap": full_ap, "pose_ar": full_ar})
    elif person_only:
        # Re-run restricted to the person category so AP/AR are the standard
        # stats[0]/stats[8] (area=all, maxDets=100) — what mmdet's CocoMetric
        # reports for the classes=('person',) configs the model zoo AP comes from.
        stats = _single_category_all_stats(coco_gt, coco_dt, cat_ids[0], score_img_ids)
        person_ap, person_ar = stats[0], stats[8]
        detail.update({"person_ap": person_ap, "person_ar": person_ar})
        ap, ar = person_ap, person_ar
    else:
        detail.update({"box_ap": full_ap, "box_ar": full_ar})

    full = _dataset_length_or_default(coco_root)
    if score_img_ids is not None:
        full = len(image_ids)
        evaluated = len(score_img_ids)
    else:
        evaluated = (full // batch_size) * batch_size if full else None
    dropped = (full - evaluated) if full else None
    return {
        "ap": ap,
        "ar": ar,
        "stats": stats,
        "pycocotools_version": getattr(pycocotools, "__version__", None) or _distribution_version(),
        "metrics_detail": detail,
        "full_image_count": full,
        "evaluated_image_count": evaluated,
        "dropped_image_count": dropped,
        "dropped_percent": round(100 * dropped / full, 2) if full else None,
        "batch_size": batch_size,
        "dataset": "coco_val2017",
    }


def _distribution_version() -> str | None:
    try:
        from importlib import metadata

        return metadata.version("pycocotools")
    except Exception:
        return None


def write_metrics(out_path: str, metrics: dict) -> None:
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    os.replace(tmp_path, out_path)
    print(f"wrote metrics: {out_path}")
