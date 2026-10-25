"""Container worker of the nms-clamp-order parity check for ``rtmdet-person`` (parity steps 3 and 4).

This file uses ASD-STE100 Simplified Technical English.

The host script ``notes/decisions/scripts/rtmdet_nms_clamp_parity.py`` (subcommand ``container``)
starts this worker in the exporter image ``domscott/openmmlab-exporter:df-dcab32049439`` (Python 3.8,
mmdet 3.3.0, mmcv 2.1.0, mmengine 0.10.3, mmdeploy 1.3.1, torch 2.0.0). Keep this file compatible
with Python 3.8. The host mounts the repository read-only at ``/repo``, COCO val2017 read-only at
``/coco`` and the output folder at ``/out``. The container has no network. The weights come from the
image (``/data/pth``), not from the checkout.

The worker loads the model with ``mmdet.apis.init_detector`` from the person config and its weights.
It builds the test dataset of the config with ``write_derived_cfg`` of ``exporter/worker/_eval_common.py``
(batch 1, the COCO root of the container), as the source pass does. For each image of
``--image-ids``, in that order, it does these steps:

1. It runs the test pipeline of the config (``LoadImageFromFile``, ``Resize``, ``Pad``,
   ``PackDetInputs``) one transform at a time, as ``Compose`` does. The medium config also has
   ``LoadAnnotations`` before ``PackDetInputs`` (from the mmdet base config). It loads the annotation
   boxes and does not change the image. The worker keeps the SHA-256 and the shape of the decoded
   image, the resized size, ``scale_factor`` and the padded uint8 canvas.
2. It runs the ``data_preprocessor`` of the model on the canvas. It compares the float tensor with
   ``LUT[c, canvas]``. ``LUT`` is the output of the same ``data_preprocessor`` for the values 0 to 255
   in each channel. When the two are equal bit for bit, the canvas and ``LUT`` hold the mmdet tensor
   without loss. The host rebuilds the mmdet tensor from them (parity steps 3 and 4).
3. It runs ``extract_feat`` and ``bbox_head.forward`` of the PyTorch model on that tensor, under
   ``torch.no_grad()``. The torch defaults stay: cuDNN TF32 on, cuDNN benchmark off (D14, decision
   0012). The worker stops when cuDNN TF32 is off at the start.
4. It makes the pre-NMS ``boxes`` ``[A, 4]`` and ``scores`` ``[A]`` exactly as the cut ONNX graph has
   them. ``rewriter_boxes_scores`` is a copy of the mmdeploy rewriter ``rtmdet_head__predict_by_feat``
   (mmdeploy ``bc75c9d``, ``mmdeploy/codebase/mmdet/models/dense_heads/rtmdet_head.py:65-87``), up to
   the ``multiclass_nms`` tail that ``onnx_convert/nms_cut.py`` removes: the levels in head order
   (strides 8, 16, 32), ``permute(0, 2, 3, 1)`` and ``reshape`` for each level, the sigmoid scores,
   the priors of ``MlvlPointGenerator.grid_priors`` (offset 0), then ``prior - d`` and ``prior + d``.
   The cut graph only renames ``boxes`` and reshapes ``scores`` ``[B, A, 1]`` to ``[B, A]``.
5. It runs ``bbox_head.predict_by_feat(..., rescale=True)`` on the same head outputs. This is the
   code of ``BaseDenseHead.predict`` that ``tools/test.py`` runs. It keeps the final detections.
6. The TF32-off diagnostic of parity step 3. It sets ``torch.backends.cudnn.allow_tf32`` and
   ``torch.backends.cuda.matmul.allow_tf32`` to False. It does steps 3 to 5 again on the same tensor.
   Then it sets the two flags back to their values at the start. It keeps these ``boxes``, ``scores``
   and final detections separately (``*_tf32off`` and ``det_off_*``). Only parity step 3 and the
   informative TF32-off comparisons use them. The gated comparisons use the TF32-on data.
7. For image 0 and every 100th image, it also runs ``model.test_step`` on a new pipeline output and
   compares the detections with step 5. On the same images, it does steps 3 and 4 again with TF32 on.
   It compares ``boxes`` and ``scores`` with the first TF32-on result bit for bit. This check shows
   that the TF32-off forward of step 6 does not change the TF32-on results.

Outputs in ``--out``: ``chunk_NNNN.npz`` (the data of the images of each chunk) and ``worker.json``
(versions, torch flags, the SHA-256 of the weights, the config and the upstream source files, and the
results of the checks).

History: the first full run (2026-10-25, worker SHA-256 ``4aa3628b...``, not committed) had steps 1 to
5 and the ``test_step`` check. Steps 6 and 7 came after the review of that run. Steps 1 to 5 did not
change.

usage (in the container)::

    python3 rtmdet_nms_clamp_parity_worker.py --size nano
        --model-cfg /repo/mmdeploy-convert/model_cfgs/<config> --weights /data/pth/<checkpoint>
        --coco-root /coco --image-ids /out/<image id list>.json --out /out/<folder>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import tempfile
import time

sys.path.insert(0, "/repo")

EXPECTED_TRANSFORMS = ["LoadImageFromFile", "Resize", "Pad", "PackDetInputs"]
"""The image transforms of the test pipeline, in order."""
NO_IMAGE_CHANGE = ("LoadAnnotations",)
"""Transforms that can also be in the test pipeline. They do not change the image."""
TEST_STEP_EVERY = 100


def sha256_file(path):
    """Return the SHA-256 of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def rewriter_boxes_scores(head, cls_scores, bbox_preds):
    """Return ``boxes [B, A, 4]``, ``scores [B, A, C]`` and the feature map sizes.

    The lines are a copy of mmdeploy ``rtmdet_head__predict_by_feat`` (``rtmdet_head.py:65-87`` at
    ``bc75c9d``). ``self`` is ``head``. The ``multiclass_nms`` tail is not here: the cut graph ends
    before it.
    """
    import torch

    device = cls_scores[0].device
    batch_size = bbox_preds[0].shape[0]
    featmap_sizes = [cls_score.shape[2:] for cls_score in cls_scores]
    mlvl_priors = head.prior_generator.grid_priors(featmap_sizes, device=device)

    flatten_cls_scores = [
        cls_score.permute(0, 2, 3, 1).reshape(batch_size, -1, head.cls_out_channels)
        for cls_score in cls_scores
    ]
    flatten_bbox_preds = [
        bbox_pred.permute(0, 2, 3, 1).reshape(batch_size, -1, 4)
        for bbox_pred in bbox_preds
    ]
    flatten_cls_scores = torch.cat(flatten_cls_scores, dim=1).sigmoid()
    flatten_bbox_preds = torch.cat(flatten_bbox_preds, dim=1)
    priors = torch.cat(mlvl_priors)
    tl_x = (priors[..., 0] - flatten_bbox_preds[..., 0])
    tl_y = (priors[..., 1] - flatten_bbox_preds[..., 1])
    br_x = (priors[..., 0] + flatten_bbox_preds[..., 2])
    br_y = (priors[..., 1] + flatten_bbox_preds[..., 3])
    bboxes = torch.stack([tl_x, tl_y, br_x, br_y], -1)
    scores = flatten_cls_scores
    return bboxes, scores, [tuple(int(v) for v in size) for size in featmap_sizes]


def upstream_files():
    """Return ``{package-relative path: SHA-256}`` of the upstream code that this worker uses."""
    import importlib

    modules = [
        "mmdet.models.dense_heads.base_dense_head",
        "mmdet.models.dense_heads.rtmdet_head",
        "mmdet.models.utils.misc",
        "mmdet.structures.bbox.transforms",
        "mmdet.models.task_modules.coders.distance_point_bbox_coder",
        "mmdet.models.task_modules.prior_generators.point_generator",
        "mmdet.models.data_preprocessors.data_preprocessor",
        "mmdet.models.detectors.single_stage",
        "mmdet.datasets.transforms.transforms",
        "mmdet.datasets.transforms.formatting",
        "mmdet.datasets.coco",
        "mmdet.apis.inference",
        "mmcv.transforms.loading",
        "mmcv.transforms.processing",
        "mmcv.image.io",
        "mmcv.image.geometric",
        "mmcv.ops.nms",
        "mmengine.model.base_model.data_preprocessor",
    ]
    result = {}
    for name in modules:
        module = importlib.import_module(name)
        path = module.__file__
        top = importlib.import_module(name.split(".")[0])
        root = os.path.dirname(os.path.dirname(top.__file__))
        result[os.path.relpath(path, root).replace(os.sep, "/")] = sha256_file(path)
    import mmdeploy

    rewriter = os.path.join(os.path.dirname(mmdeploy.__file__), "codebase", "mmdet", "models", "dense_heads",
                            "rtmdet_head.py")
    result["mmdeploy/codebase/mmdet/models/dense_heads/rtmdet_head.py"] = sha256_file(rewriter)
    return result


def save_chunk(path, arrays):
    """Write one chunk file. Write a temporary file first, then rename it."""
    import numpy as np

    temporary = path + ".tmp"
    with open(temporary, "wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser(description="nms-clamp-order parity worker (container)")
    parser.add_argument("--size", required=True)
    parser.add_argument("--model-cfg", required=True, help="container path of the person config")
    parser.add_argument("--weights", required=True, help="container path of the checkpoint (/data/pth)")
    parser.add_argument("--coco-root", required=True, help="container path of the COCO root")
    parser.add_argument("--image-ids", required=True, help="JSON array of COCO image ids, in pass order")
    parser.add_argument("--out", required=True, help="container output folder")
    parser.add_argument("--chunk", type=int, default=250)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    import cv2
    import mmcv
    import mmdeploy
    import mmdet
    import mmengine
    import numpy as np
    import torch
    from mmdet.apis import init_detector
    from mmdet.registry import DATASETS
    from mmengine.config import Config

    from exporter.worker import _eval_common as common

    started = time.time()
    os.makedirs(args.out, exist_ok=True)
    for name in os.listdir(args.out):
        if name.startswith("chunk_") or name == "worker.json":
            os.remove(os.path.join(args.out, name))
    with open(args.image_ids, "r", encoding="utf-8") as handle:
        image_ids = [int(value) for value in json.load(handle)]

    work = tempfile.mkdtemp(prefix="nms_parity_")
    derived = os.path.join(work, "_model_cfg.py")
    common.write_derived_cfg(args.model_cfg, derived, coco_root=args.coco_root, batch_size=1, pose=False)
    cfg = Config.fromfile(derived)
    model = init_detector(cfg, args.weights, device=args.device)
    device = torch.device(args.device)
    dataset = DATASETS.build(cfg.test_dataloader.dataset)
    transforms = list(dataset.pipeline.transforms)
    names = [type(transform).__name__ for transform in transforms]
    if [name for name in names if name not in NO_IMAGE_CHANGE] != EXPECTED_TRANSFORMS:
        raise SystemExit("unexpected test pipeline: {}".format(names))
    index_of = {}
    for index in range(len(dataset)):
        index_of[int(dataset.get_data_info(index)["img_id"])] = index
    missing = [image_id for image_id in image_ids if image_id not in index_of]
    if missing:
        raise SystemExit("image ids not in the dataset: {}".format(missing[:5]))

    head = model.bbox_head
    channel = torch.arange(3, device=device).view(3, 1, 1)
    with torch.no_grad():
        ramp = torch.arange(256, dtype=torch.uint8).view(1, 1, 256).repeat(3, 1, 1)
        lut = model.data_preprocessor({"inputs": [ramp], "data_samples": None}, False)["inputs"]
        lut = lut[0, :, 0, :].contiguous()
    if tuple(lut.shape) != (3, 256) or lut.dtype != torch.float32:
        raise SystemExit("unexpected LUT {} {}".format(tuple(lut.shape), lut.dtype))
    lut_numpy = lut.cpu().numpy()
    tf32_on = {"cudnn": bool(torch.backends.cudnn.allow_tf32),
               "matmul": bool(torch.backends.cuda.matmul.allow_tf32)}
    if not tf32_on["cudnn"]:
        raise SystemExit("cuDNN TF32 is off at the start. The TF32-on pass needs the torch default (D14).")

    def forward(tensor, metas):
        """Steps 3 to 5 on one tensor: the rewriter rows, the feature map sizes and the final detections."""
        feats = model.extract_feat(tensor)
        cls_scores, bbox_preds = head(feats)
        boxes, scores, sizes = rewriter_boxes_scores(head, cls_scores, bbox_preds)
        final = head.predict_by_feat(cls_scores, bbox_preds, batch_img_metas=metas, rescale=True)[0]
        return boxes, scores, sizes, final

    def forward_tf32_off(tensor, metas):
        """Step 6: steps 3 to 5 with TF32 off. The flags go back to their start values after the call."""
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            return forward(tensor, metas)
        finally:
            torch.backends.cudnn.allow_tf32 = tf32_on["cudnn"]
            torch.backends.cuda.matmul.allow_tf32 = tf32_on["matmul"]

    chunk_files = []
    tensor_equal_images = 0
    checks = {"images": 0, "equal": 0, "max_box_diff": 0.0, "max_score_diff": 0.0, "count_mismatch": 0}
    restore = {"images": 0, "equal": 0, "tf32_off_rows_equal_tf32_on_rows": 0}
    featmap_sizes = None
    level_rows = None

    def new_buffer():
        return {key: [] for key in ("image_ids", "canvas", "decoded_sha256", "decoded_shape", "resized_hw",
                                    "scale_factor", "ori_shape", "img_shape", "tensor_equal", "boxes", "scores",
                                    "det_counts", "det_boxes", "det_scores", "det_labels", "boxes_tf32off",
                                    "scores_tf32off", "det_off_counts", "det_off_boxes", "det_off_scores",
                                    "det_off_labels")}

    def flush(buffer, number):
        if not buffer["image_ids"]:
            return
        arrays = {
            "image_ids": np.asarray(buffer["image_ids"], np.int64),
            "canvas": np.stack(buffer["canvas"]).astype(np.uint8),
            "decoded_sha256": np.asarray(buffer["decoded_sha256"]),
            "decoded_shape": np.asarray(buffer["decoded_shape"], np.int32),
            "resized_hw": np.asarray(buffer["resized_hw"], np.int32),
            "scale_factor": np.asarray(buffer["scale_factor"], np.float64),
            "ori_shape": np.asarray(buffer["ori_shape"], np.int32),
            "img_shape": np.asarray(buffer["img_shape"], np.int32),
            "tensor_equal": np.asarray(buffer["tensor_equal"], bool),
            "boxes": np.stack(buffer["boxes"]).astype(np.float32),
            "scores": np.stack(buffer["scores"]).astype(np.float32),
            "det_counts": np.asarray(buffer["det_counts"], np.int32),
            "det_boxes": np.concatenate(buffer["det_boxes"]).astype(np.float32).reshape(-1, 4),
            "det_scores": np.concatenate(buffer["det_scores"]).astype(np.float32),
            "det_labels": np.concatenate(buffer["det_labels"]).astype(np.int64),
            "boxes_tf32off": np.stack(buffer["boxes_tf32off"]).astype(np.float32),
            "scores_tf32off": np.stack(buffer["scores_tf32off"]).astype(np.float32),
            "det_off_counts": np.asarray(buffer["det_off_counts"], np.int32),
            "det_off_boxes": np.concatenate(buffer["det_off_boxes"]).astype(np.float32).reshape(-1, 4),
            "det_off_scores": np.concatenate(buffer["det_off_scores"]).astype(np.float32),
            "det_off_labels": np.concatenate(buffer["det_off_labels"]).astype(np.int64),
            "lut": lut_numpy,
        }
        name = "chunk_{:04d}.npz".format(number)
        save_chunk(os.path.join(args.out, name), arrays)
        chunk_files.append(name)

    buffer = new_buffer()
    for position, image_id in enumerate(image_ids):
        index = index_of[image_id]
        results = dataset.get_data_info(index)
        decoded = None
        resized_hw = None
        scale_factor = None
        for transform in transforms:
            results = transform(results)
            if results is None:
                raise SystemExit("the pipeline dropped image {}".format(image_id))
            kind = type(transform).__name__
            if kind == "LoadImageFromFile":
                decoded = np.ascontiguousarray(results["img"])
            elif kind == "Resize":
                resized_hw = tuple(int(v) for v in results["img"].shape[:2])
                scale_factor = tuple(float(v) for v in results["scale_factor"])
        inputs = results["inputs"]
        sample = results["data_samples"]
        with torch.no_grad():
            data = model.data_preprocessor({"inputs": [inputs], "data_samples": [sample]}, False)
            tensor = data["inputs"]
            rebuilt = lut[channel, inputs.to(device).long()]
            equal = bool(torch.equal(rebuilt, tensor[0]))
            metas = [item.metainfo for item in data["data_samples"]]
            boxes, scores, sizes, final = forward(tensor, metas)
            boxes_off, scores_off, _, final_off = forward_tf32_off(tensor, metas)
        restore["tf32_off_rows_equal_tf32_on_rows"] += int(torch.equal(boxes_off, boxes)
                                                           and torch.equal(scores_off, scores))
        if featmap_sizes is None:
            featmap_sizes = sizes
            level_rows = [h * w for h, w in sizes]
        elif sizes != featmap_sizes:
            raise SystemExit("feature map sizes changed: {} {}".format(sizes, featmap_sizes))
        if scores.shape[-1] != 1:
            raise SystemExit("expected one class, found {}".format(scores.shape[-1]))
        tensor_equal_images += int(equal)
        meta = metas[0]
        buffer["image_ids"].append(image_id)
        buffer["canvas"].append(inputs.numpy())
        buffer["decoded_sha256"].append(hashlib.sha256(decoded.tobytes()).hexdigest())
        buffer["decoded_shape"].append(list(decoded.shape) + [1] * (3 - decoded.ndim))
        buffer["resized_hw"].append(list(resized_hw))
        buffer["scale_factor"].append(list(scale_factor))
        buffer["ori_shape"].append([int(v) for v in meta["ori_shape"][:2]])
        buffer["img_shape"].append([int(v) for v in meta["img_shape"][:2]])
        buffer["tensor_equal"].append(equal)
        buffer["boxes"].append(boxes[0].float().cpu().numpy())
        buffer["scores"].append(scores[0, :, 0].float().cpu().numpy())
        det_boxes = final.bboxes
        det_boxes = det_boxes.tensor if hasattr(det_boxes, "tensor") else det_boxes
        buffer["det_counts"].append(int(det_boxes.shape[0]))
        buffer["det_boxes"].append(det_boxes.float().cpu().numpy().reshape(-1, 4))
        buffer["det_scores"].append(final.scores.float().cpu().numpy().reshape(-1))
        buffer["det_labels"].append(final.labels.cpu().numpy().reshape(-1))
        buffer["boxes_tf32off"].append(boxes_off[0].float().cpu().numpy())
        buffer["scores_tf32off"].append(scores_off[0, :, 0].float().cpu().numpy())
        off_boxes = final_off.bboxes
        off_boxes = off_boxes.tensor if hasattr(off_boxes, "tensor") else off_boxes
        buffer["det_off_counts"].append(int(off_boxes.shape[0]))
        buffer["det_off_boxes"].append(off_boxes.float().cpu().numpy().reshape(-1, 4))
        buffer["det_off_scores"].append(final_off.scores.float().cpu().numpy().reshape(-1))
        buffer["det_off_labels"].append(final_off.labels.cpu().numpy().reshape(-1))

        if position % TEST_STEP_EVERY == 0:
            with torch.no_grad():
                boxes_again, scores_again, _, _ = forward(tensor, metas)
            restore["images"] += 1
            restore["equal"] += int(torch.equal(boxes_again, boxes) and torch.equal(scores_again, scores))
            again = dataset.pipeline(dataset.get_data_info(index))
            with torch.no_grad():
                out = model.test_step({"inputs": [again["inputs"]], "data_samples": [again["data_samples"]]})[0]
            pred = out.pred_instances
            pred_boxes = pred.bboxes.tensor if hasattr(pred.bboxes, "tensor") else pred.bboxes
            checks["images"] += 1
            if tuple(pred_boxes.shape) != tuple(det_boxes.shape):
                checks["count_mismatch"] += 1
            else:
                same = (torch.equal(pred_boxes, det_boxes) and torch.equal(pred.scores, final.scores)
                        and torch.equal(pred.labels, final.labels))
                checks["equal"] += int(same)
                if pred_boxes.numel():
                    checks["max_box_diff"] = max(checks["max_box_diff"],
                                                 float((pred_boxes - det_boxes).abs().max()))
                    checks["max_score_diff"] = max(checks["max_score_diff"],
                                                   float((pred.scores - final.scores).abs().max()))

        if len(buffer["image_ids"]) >= args.chunk:
            flush(buffer, len(chunk_files))
            buffer = new_buffer()
        if position % 500 == 0:
            print("{} {}/{} images, {:.0f} s".format(args.size, position + 1, len(image_ids),
                                                     time.time() - started), flush=True)
    flush(buffer, len(chunk_files))

    test_cfg = head.test_cfg.to_dict() if hasattr(head.test_cfg, "to_dict") else dict(head.test_cfg)
    info = {
        "size": args.size,
        "images": len(image_ids),
        "chunks": chunk_files,
        "transforms": names,
        "featmap_sizes": featmap_sizes,
        "strides": [[float(v) for v in stride] for stride in head.prior_generator.strides],
        "prior_offset": float(head.prior_generator.offset),
        "level_rows": level_rows,
        "cls_out_channels": int(head.cls_out_channels),
        "exp_on_reg": bool(getattr(head, "exp_on_reg", False)),
        "head_type": type(head).__name__,
        "test_cfg": json.loads(json.dumps(test_cfg, default=str)),
        "data_preprocessor": {
            "type": type(model.data_preprocessor).__name__,
            "mean": [float(v) for v in model.data_preprocessor.mean.view(-1).tolist()],
            "std": [float(v) for v in model.data_preprocessor.std.view(-1).tolist()],
            "bgr_to_rgb": bool(getattr(model.data_preprocessor, "_channel_conversion", False)),
            "pad_size_divisor": int(getattr(model.data_preprocessor, "pad_size_divisor", 1)),
        },
        "lut": lut_numpy.tolist(),
        "tensor_equal_images": tensor_equal_images,
        "test_step_checks": checks,
        "tf32_off_pass": {"cudnn_allow_tf32": False, "cuda_matmul_allow_tf32": False,
                          "flags_at_start": {"cudnn_allow_tf32": tf32_on["cudnn"],
                                             "cuda_matmul_allow_tf32": tf32_on["matmul"]},
                          "use": "parity step 3 and the informative TF32-off comparisons only"},
        "tf32_restore_checks": restore,
        "sha256": {
            "weights": sha256_file(args.weights),
            "model_cfg": sha256_file(args.model_cfg),
            "upstream_files": upstream_files(),
        },
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "mmdet": mmdet.__version__,
            "mmcv": mmcv.__version__,
            "mmengine": mmengine.__version__,
            "mmdeploy": mmdeploy.__version__,
            "opencv": cv2.__version__,
            "numpy": np.__version__,
        },
        "torch_flags": {
            "cuda_matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
            "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        },
        "device_name": torch.cuda.get_device_name(device),
        "seconds": round(time.time() - started, 1),
    }
    with open(os.path.join(args.out, "worker.json"), "w", encoding="utf-8") as handle:
        json.dump(info, handle, indent=1)
    print("{} done: {} images, tensor equal on {}, test_step checks {}, TF32 restore checks {}, {:.0f} s".format(
        args.size, len(image_ids), tensor_equal_images, checks, restore, time.time() - started), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
