"""Container worker of the ``yolox-person`` sidecar parity check (the upstream side).

This file uses ASD-STE100 Simplified Technical English.

The host script ``decisions/scripts/yolox_person_parity.py`` (subcommand ``container``) starts this
worker in the exporter image ``domscott/openmmlab-exporter:df-dcab32049439`` (Python 3.8, mmdet 3.3.0,
mmcv 2.1.0, mmengine 0.10.3, torch 2.0.0, OpenCV 4.5.4). Keep this file compatible with Python 3.8. Do
not import a host package. The host mounts the repository read-only at ``/repo``, COCO val2017
read-only at ``/coco`` and the output folder at ``/out``. The container has no network. The weights
come from the image (``/data/pth``), not from the checkout.

For each size of the job, the worker loads the model with ``mmdet.apis.init_detector`` from the
upstream config and its weights. For each image of the job, in that order, it does these steps:

1. It runs the test pipeline of the config (``cfg.test_dataloader.dataset.pipeline``:
   ``LoadImageFromFile``, ``Resize``, ``Pad``, ``LoadAnnotations``, ``PackDetInputs``) one transform
   at a time, as ``Compose`` does. The input dict has ``img_path``, ``img_id`` and an empty
   ``instances`` list. It keeps the decoded image (the source image of the sidecar contract), the
   resized size, ``scale_factor`` and the padded uint8 canvas.
2. It runs the ``data_preprocessor`` of the model on the canvas. The YOLOX preprocessor has no mean,
   no std and no channel change, so the float tensor must equal the canvas. The worker records the
   result of this check. The host rebuilds the upstream tensor from the canvas.
3. It runs ``extract_feat`` and ``bbox_head.forward`` under ``torch.no_grad()``. The torch defaults
   stay: cuDNN TF32 on (D14, decision 0012). The worker stops when cuDNN TF32 is off at the start.
4. The full anchor rows (parity step 3). The lines of ``rows_of`` are the lines of mmdet 3.3.0
   ``YOLOXHead.predict_by_feat`` before the per-image loop (``yolox_head.py``, read in this image):
   the levels in head order, ``permute`` and ``reshape``, the sigmoid of the class scores and of the
   objectness, the priors of ``grid_priors(with_stride=True)`` and ``_bbox_decode``. Then
   ``torch.max`` over the classes, as the upstream loop does. The row score of the cut graph is
   ``cls_0 x obj`` when class 0 is the first index of the largest class score, else 0
   (decision Y7JK). The worker computes it with the test ``cls_0 == max``, which is the first-index
   rule of the ONNX ``ArgMax``.
5. It runs ``bbox_head.predict_by_feat(..., rescale=True)`` on the same head outputs. This is the
   code of ``SingleStageDetector.predict`` that ``tools/test.py`` runs. Two wrappers record its inner
   values without a change: ``_bbox_post_process`` (the candidates after the ``score_thr`` filter,
   before the rescale) and ``batched_nms`` of the ``yolox_head`` module (the rescaled boxes that go
   into the NMS and the kept indices). The worker checks that its rows of step 4 give the same
   candidates bit for bit. It keeps the final detections.
6. The TF32-off diagnostic of parity step 3. It sets ``torch.backends.cudnn.allow_tf32`` and
   ``torch.backends.cuda.matmul.allow_tf32`` to False, does steps 3 to 5 again on the same tensor and
   sets the flags back. It keeps these rows and detections separately (``*_off``).
7. On the first image of each size, it also runs ``model.test_step`` on a new pipeline output and
   compares the detections with step 5.

Outputs in ``--out``: ``upstream_<size>.npz`` for each size, ``decoded.npz`` (the decoded image of
each image, from the first size; the other sizes must give the same SHA-256) and ``worker.json``
(versions, torch flags, the SHA-256 of the weights, of the configs and of the upstream source files,
and the results of the checks). The npz keys are ``<image key>__<name>``.

usage (in the container)::

    python3 /repo/decisions/scripts/yolox_person_parity_worker.py --job /out/job.json --out /out/worker
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import platform
import sys
import tempfile
import time

EXPECTED_TRANSFORMS = ["LoadImageFromFile", "Resize", "Pad", "PackDetInputs"]
"""The image transforms of the test pipeline, in order."""
NO_IMAGE_CHANGE = ("LoadAnnotations",)
"""Transforms in the test pipeline that do not change the image."""
UPSTREAM_MODULES = [
    "mmdet.models.dense_heads.yolox_head",
    "mmdet.models.dense_heads.base_dense_head",
    "mmdet.models.detectors.single_stage",
    "mmdet.models.detectors.yolox",
    "mmdet.models.data_preprocessors.data_preprocessor",
    "mmdet.models.task_modules.prior_generators.point_generator",
    "mmdet.datasets.transforms.transforms",
    "mmdet.datasets.transforms.loading",
    "mmdet.datasets.transforms.formatting",
    "mmdet.apis.inference",
    "mmcv.transforms.loading",
    "mmcv.transforms.processing",
    "mmcv.image.io",
    "mmcv.image.geometric",
    "mmcv.ops.nms",
    "mmengine.model.base_model.data_preprocessor",
]


def sha256_file(path):
    """Return the SHA-256 of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def upstream_files():
    """Return ``{package-relative path: SHA-256}`` of the upstream code that this worker uses."""
    result = {}
    for name in UPSTREAM_MODULES:
        module = importlib.import_module(name)
        top = importlib.import_module(name.split(".")[0])
        root = os.path.dirname(os.path.dirname(top.__file__))
        result[os.path.relpath(module.__file__, root).replace(os.sep, "/")] = sha256_file(module.__file__)
    return result


def rows_of(head, cls_scores, bbox_preds, objectnesses, score_thr):
    """Return the full anchor rows of one image (batch 1), as ``predict_by_feat`` computes them."""
    import torch

    num_imgs = 1
    featmap_sizes = [cls_score.shape[2:] for cls_score in cls_scores]
    mlvl_priors = head.prior_generator.grid_priors(
        featmap_sizes, dtype=cls_scores[0].dtype, device=cls_scores[0].device, with_stride=True)
    flatten_cls_scores = [
        cls_score.permute(0, 2, 3, 1).reshape(num_imgs, -1, head.cls_out_channels) for cls_score in cls_scores
    ]
    flatten_bbox_preds = [bbox_pred.permute(0, 2, 3, 1).reshape(num_imgs, -1, 4) for bbox_pred in bbox_preds]
    flatten_objectness = [objectness.permute(0, 2, 3, 1).reshape(num_imgs, -1) for objectness in objectnesses]
    flatten_cls_scores = torch.cat(flatten_cls_scores, dim=1).sigmoid()
    flatten_bbox_preds = torch.cat(flatten_bbox_preds, dim=1)
    flatten_objectness = torch.cat(flatten_objectness, dim=1).sigmoid()
    flatten_priors = torch.cat(mlvl_priors)
    flatten_bboxes = head._bbox_decode(flatten_priors, flatten_bbox_preds)

    cls = flatten_cls_scores[0]
    obj = flatten_objectness[0]
    max_scores, labels = torch.max(cls, 1)
    valid_mask = obj * max_scores >= score_thr
    first_is_person = cls[:, 0] == max_scores
    graph_scores = torch.where(first_is_person, cls[:, 0] * obj, torch.zeros_like(obj))
    ties = int(((cls == max_scores[:, None]).sum(1) > 1).sum())
    person_ties = int((first_is_person & (labels != 0)).sum())
    return {
        "boxes": flatten_bboxes[0],
        "graph_scores": graph_scores,
        "cls0": cls[:, 0],
        "obj": obj,
        "max_scores": max_scores,
        "labels": labels,
        "valid_mask": valid_mask,
        "featmap_sizes": [[int(v) for v in size] for size in featmap_sizes],
        "ties": ties,
        "person_ties": person_ties,
    }


def main():
    parser = argparse.ArgumentParser(description="yolox-person parity worker (container)")
    parser.add_argument("--job", required=True, help="container path of the job JSON")
    parser.add_argument("--out", required=True, help="container output folder")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    import cv2
    import mmcv
    import mmdet
    import mmengine
    import numpy as np
    import torch
    from mmdet.apis import init_detector
    from mmengine.config import Config
    from mmengine.dataset import Compose  # noqa: F401  (the registry import of the pipeline)

    import mmdet.models.dense_heads.yolox_head as yolox_head_module

    started = time.time()
    with open(args.job, "r", encoding="utf-8") as handle:
        job = json.load(handle)
    os.makedirs(args.out, exist_ok=True)
    for name in os.listdir(args.out):
        if name.endswith(".npz") or name == "worker.json":
            os.remove(os.path.join(args.out, name))

    tf32_start = {"cudnn": bool(torch.backends.cudnn.allow_tf32),
                  "matmul": bool(torch.backends.cuda.matmul.allow_tf32)}
    if not tf32_start["cudnn"]:
        raise SystemExit("cuDNN TF32 is off at the start. The TF32-on pass needs the torch default (D14).")

    capture = {}
    original_nms = yolox_head_module.batched_nms

    def nms_wrapper(boxes, scores, idxs, nms_cfg, class_agnostic=False):
        capture["nms_boxes"] = boxes.clone()
        capture["nms_scores"] = scores.clone()
        det, keep = original_nms(boxes, scores, idxs, nms_cfg, class_agnostic)
        capture["keep"] = keep.clone()
        return det, keep

    yolox_head_module.batched_nms = nms_wrapper

    decoded_images = {}
    decoded_sha = {}
    sizes_info = {}
    for size_job in job["sizes"]:
        size = size_job["size"]
        model_cfg = size_job["model_cfg"]
        weights = size_job["weights"]
        cfg = Config.fromfile(model_cfg)
        model = init_detector(cfg, weights, device=args.device)
        model.eval()
        device = torch.device(args.device)
        head = model.bbox_head
        test_cfg = head.test_cfg
        score_thr = float(test_cfg.score_thr)

        original_post = head._bbox_post_process

        def post_wrapper(results, cfg, rescale=False, with_nms=True, img_meta=None, _original=original_post):
            capture["cand_boxes"] = results.bboxes.clone()
            capture["cand_scores"] = results.scores.clone()
            capture["cand_labels"] = results.labels.clone()
            return _original(results=results, cfg=cfg, rescale=rescale, with_nms=with_nms, img_meta=img_meta)

        head._bbox_post_process = post_wrapper

        pipeline_cfg = cfg.test_dataloader.dataset.pipeline
        from mmdet.registry import TRANSFORMS

        transforms = [TRANSFORMS.build(item) for item in pipeline_cfg]
        names = [type(transform).__name__ for transform in transforms]
        if [name for name in names if name not in NO_IMAGE_CHANGE] != EXPECTED_TRANSFORMS:
            raise SystemExit("unexpected test pipeline: {}".format(names))

        def forward(tensor, metas):
            capture.clear()
            feats = model.extract_feat(tensor)
            cls_scores, bbox_preds, objectnesses = head(feats)
            rows = rows_of(head, cls_scores, bbox_preds, objectnesses, score_thr)
            final = head.predict_by_feat(cls_scores, bbox_preds, objectnesses, batch_img_metas=metas,
                                         rescale=True)[0]
            return rows, final, dict(capture)

        def forward_tf32_off(tensor, metas):
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cuda.matmul.allow_tf32 = False
            try:
                return forward(tensor, metas)
            finally:
                torch.backends.cudnn.allow_tf32 = tf32_start["cudnn"]
                torch.backends.cuda.matmul.allow_tf32 = tf32_start["matmul"]

        arrays = {}
        checks = {"tensor_equal": 0, "candidates_equal": 0, "images": 0, "ties": 0, "person_ties": 0,
                  "test_step_equal": None, "featmap_sizes": None}
        for position, item in enumerate(job["images"]):
            key = item["key"]
            results = {"img_path": item["path"], "img_id": position, "instances": []}
            decoded = None
            resized_hw = None
            for transform in transforms:
                results = transform(results)
                if results is None:
                    raise SystemExit("the pipeline dropped image {}".format(key))
                kind = type(transform).__name__
                if kind == "LoadImageFromFile":
                    decoded = np.ascontiguousarray(results["img"])
                elif kind == "Resize":
                    resized_hw = [int(v) for v in results["img"].shape[:2]]
            sha = hashlib.sha256(decoded.tobytes()).hexdigest()
            if key not in decoded_sha:
                decoded_sha[key] = sha
                decoded_images[key] = decoded
            elif decoded_sha[key] != sha:
                raise SystemExit("the decoded image of {} changed between sizes".format(key))
            inputs = results["inputs"]
            sample = results["data_samples"]
            with torch.no_grad():
                data = model.data_preprocessor({"inputs": [inputs], "data_samples": [sample]}, False)
                tensor = data["inputs"]
                metas = [s.metainfo for s in data["data_samples"]]
                equal = bool(torch.equal(tensor[0], inputs.to(device).float()))
                rows, final, cap = forward(tensor, metas)
                rows_off, final_off, cap_off = forward_tf32_off(tensor, metas)
            checks["images"] += 1
            checks["tensor_equal"] += int(equal)
            checks["ties"] += rows["ties"]
            checks["person_ties"] += rows["person_ties"]
            if checks["featmap_sizes"] is None:
                checks["featmap_sizes"] = rows["featmap_sizes"]
            valid = rows["valid_mask"]
            cand_index = torch.nonzero(valid, as_tuple=False).view(-1)
            if "cand_boxes" in cap:
                same = (torch.equal(rows["boxes"][valid], cap["cand_boxes"])
                        and torch.equal(rows["max_scores"][valid] * rows["obj"][valid], cap["cand_scores"])
                        and torch.equal(rows["labels"][valid], cap["cand_labels"]))
            else:
                same = int(valid.sum()) == 0
            checks["candidates_equal"] += int(same)

            def det_arrays(prefix, final_data, cap_data):
                boxes = final_data.bboxes
                boxes = boxes.tensor if hasattr(boxes, "tensor") else boxes
                out = {
                    prefix + "det_boxes": boxes.float().cpu().numpy().reshape(-1, 4),
                    prefix + "det_scores": final_data.scores.float().cpu().numpy().reshape(-1),
                    prefix + "det_labels": final_data.labels.cpu().numpy().reshape(-1).astype(np.int64),
                }
                if "keep" in cap_data:
                    out[prefix + "keep"] = cap_data["keep"].cpu().numpy().astype(np.int64)
                    out[prefix + "nms_boxes"] = cap_data["nms_boxes"].float().cpu().numpy().reshape(-1, 4)
                else:
                    out[prefix + "keep"] = np.zeros(0, np.int64)
                    out[prefix + "nms_boxes"] = np.zeros((0, 4), np.float32)
                return out

            meta = metas[0]
            entry = {
                "canvas": inputs.numpy().transpose(1, 2, 0).copy(),
                "tensor_equal": np.asarray(equal),
                "resized_hw": np.asarray(resized_hw, np.int64),
                "scale_factor": np.asarray([float(v) for v in meta["scale_factor"]], np.float64),
                "ori_shape": np.asarray([int(v) for v in meta["ori_shape"][:2]], np.int64),
                "img_shape": np.asarray([int(v) for v in meta["img_shape"][:2]], np.int64),
                "pad_shape": np.asarray([int(v) for v in tensor.shape[2:]], np.int64),
                "boxes": rows["boxes"].float().cpu().numpy(),
                "scores": rows["graph_scores"].float().cpu().numpy(),
                "cls0": rows["cls0"].float().cpu().numpy(),
                "obj": rows["obj"].float().cpu().numpy(),
                "max_scores": rows["max_scores"].float().cpu().numpy(),
                "labels": rows["labels"].cpu().numpy().astype(np.int64),
                "cand_index": cand_index.cpu().numpy().astype(np.int64),
                "boxes_off": rows_off["boxes"].float().cpu().numpy(),
                "scores_off": rows_off["graph_scores"].float().cpu().numpy(),
                "cand_index_off": torch.nonzero(rows_off["valid_mask"], as_tuple=False).view(-1).cpu().numpy()
                .astype(np.int64),
            }
            entry.update(det_arrays("", final, cap))
            entry.update(det_arrays("off_", final_off, cap_off))
            for name, value in entry.items():
                arrays["{}__{}".format(key, name)] = value

            if position == 0:
                results_again = {"img_path": item["path"], "img_id": position, "instances": []}
                for transform in transforms:
                    results_again = transform(results_again)
                with torch.no_grad():
                    out = model.test_step({"inputs": [results_again["inputs"]],
                                           "data_samples": [results_again["data_samples"]]})[0]
                pred = out.pred_instances
                pred_boxes = pred.bboxes.tensor if hasattr(pred.bboxes, "tensor") else pred.bboxes
                det_boxes = final.bboxes.tensor if hasattr(final.bboxes, "tensor") else final.bboxes
                checks["test_step_equal"] = bool(
                    tuple(pred_boxes.shape) == tuple(det_boxes.shape) and torch.equal(pred_boxes, det_boxes)
                    and torch.equal(pred.scores, final.scores) and torch.equal(pred.labels, final.labels))
        path = os.path.join(args.out, "upstream_{}.npz".format(size))
        with open(path + ".tmp", "wb") as handle:
            np.savez_compressed(handle, **arrays)
        os.replace(path + ".tmp", path)
        sizes_info[size] = {
            "model_cfg": model_cfg,
            "weights": weights,
            "sha256": {"weights": sha256_file(weights), "model_cfg": sha256_file(model_cfg)},
            "transforms": names,
            "test_cfg": json.loads(json.dumps(test_cfg.to_dict() if hasattr(test_cfg, "to_dict")
                                              else dict(test_cfg), default=str)),
            "head_type": type(head).__name__,
            "cls_out_channels": int(head.cls_out_channels),
            "strides": [[float(v) for v in stride] for stride in head.prior_generator.strides],
            "prior_offset": float(head.prior_generator.offset),
            "data_preprocessor": {
                "type": type(model.data_preprocessor).__name__,
                "normalize": bool(getattr(model.data_preprocessor, "_enable_normalize", False)),
                "mean": [float(v) for v in model.data_preprocessor.mean.view(-1).tolist()]
                if getattr(model.data_preprocessor, "_enable_normalize", False) else None,
                "std": [float(v) for v in model.data_preprocessor.std.view(-1).tolist()]
                if getattr(model.data_preprocessor, "_enable_normalize", False) else None,
                "bgr_to_rgb": bool(getattr(model.data_preprocessor, "_channel_conversion", False)),
                "pad_size_divisor": int(getattr(model.data_preprocessor, "pad_size_divisor", 1)),
                "pad_value": float(getattr(model.data_preprocessor, "pad_value", 0)),
            },
            "checks": checks,
        }
        print("{}: {} images, tensor equal {}, candidates equal {}, test_step equal {}, {:.0f} s".format(
            size, checks["images"], checks["tensor_equal"], checks["candidates_equal"], checks["test_step_equal"],
            time.time() - started), flush=True)
        head._bbox_post_process = original_post
        del model
        torch.cuda.empty_cache()

    yolox_head_module.batched_nms = original_nms
    decoded_path = os.path.join(args.out, "decoded.npz")
    with open(decoded_path + ".tmp", "wb") as handle:
        np.savez_compressed(handle, **decoded_images)
    os.replace(decoded_path + ".tmp", decoded_path)

    info = {
        "sizes": sizes_info,
        "decoded_sha256": decoded_sha,
        "upstream_files": upstream_files(),
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "mmdet": mmdet.__version__,
            "mmcv": mmcv.__version__,
            "mmengine": mmengine.__version__,
            "opencv": cv2.__version__,
            "numpy": np.__version__,
        },
        "torch_flags_at_start": {"cudnn_allow_tf32": tf32_start["cudnn"],
                                 "cuda_matmul_allow_tf32": tf32_start["matmul"],
                                 "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
                                 "cudnn_deterministic": bool(torch.backends.cudnn.deterministic)},
        "device_name": torch.cuda.get_device_name(torch.device(args.device)),
        "seconds": round(time.time() - started, 1),
    }
    with open(os.path.join(args.out, "worker.json"), "w", encoding="utf-8") as handle:
        json.dump(info, handle, indent=1)
    print("done in {:.0f} s".format(time.time() - started), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
