"""Full COCO val2017 box AP for an NMS-free (dense) RTMDet ONNX graph, decoded as mmdet does.

usage: onnx_coco_eval_dense.py <onnx> <coco_root> <score_thr> <iou_thr> <max_per_img>
                               <nms_pre> <person_only:0|1> <out_json>

The graph outputs `boxes` [1, A, 4] (xyxy, input pixels) and sigmoid `scores` [1, A, C],
anchors ordered by feature level (strides 8, 16, 32). This follows mmdet's RTMDet test path
(BaseDenseHead._predict_by_feat_single + _bbox_post_process) step for step:
  per level: boxes clipped to the resized image (bbox coder max_shape), then
  filter_scores_and_topk: (anchor, class) pairs with score > score_thr, top nms_pre by score;
  concat levels -> rescale to the original image -> drop boxes with w or h <= min_bbox_size (0)
  -> class-wise NMS (suppress IoU > iou_thr, mmcv batched_nms) -> top max_per_img.
Preprocessing is the mmdet test pipeline, as in onnx_coco_eval.py.
"""

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
from pycocotools.coco import COCO
from torchvision.ops import batched_nms
from pycocotools.cocoeval import COCOeval

onnx_path, coco_root = sys.argv[1], Path(sys.argv[2])
score_thr, iou_thr, max_per_img = float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5])
nms_pre = int(sys.argv[6])
person_only = sys.argv[7] == "1"
out_json = Path(sys.argv[8])
# mmdet: mmdet's decode (per-level nms_pre, clamp to resized image, rescale, drop empty, NMS).
# spec_multilabel / spec_single: skellytracker sidecar spec `selection: nms` (vNEXT):
# no nms_pre, NMS on unclamped boxes in model-input pixels, top post_nms_top_k, then
# unproject + clamp. multilabel = every (anchor, class) pair is a candidate (needs a
# class_logits+nms spec change); single = each anchor's best class only (max/argmax).
MODE = sys.argv[9] if len(sys.argv) > 9 else "mmdet"
assert MODE in ("mmdet", "spec_multilabel", "spec_single"), MODE
STRIDES = (8, 16, 32)

gt = COCO(str(coco_root / "coco/annotations/instances_val2017.json"))
cat_ids = gt.getCatIds(catNms=["person"]) if person_only else sorted(gt.getCatIds())
image_ids = sorted(gt.getImgIds())

MEAN = np.array([103.53, 116.28, 123.675], np.float32)  # BGR order, bgr_to_rgb=False
STD = np.array([57.375, 57.12, 58.395], np.float32)
if hasattr(ort, "preload_dlls"):
    ort.preload_dlls()
# onnxruntime's default TF32 (on): AP is unaffected, and it is how the model runs in practice.
session = ort.InferenceSession(onnx_path, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
PROVIDER = session.get_providers()[0]
print("provider", PROVIDER, flush=True)
if PROVIDER != "CUDAExecutionProvider":
    sys.exit("CUDAExecutionProvider unavailable; refusing to fall back to CPU")
input_name = session.get_inputs()[0].name
BATCH, _, TH, TW = session.get_inputs()[0].shape
BATCH = BATCH if isinstance(BATCH, int) and BATCH > 0 else 1
LEVEL_SIZES = [(TH // s) * (TW // s) for s in STRIDES]


def letterbox(img):
    h, w = img.shape[:2]
    scale = min(max(TH, TW) / max(h, w), min(TH, TW) / min(h, w))  # mmcv rescale_size
    nw, nh = int(w * scale + 0.5), int(h * scale + 0.5)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((TH, TW, 3), 114, np.uint8)
    canvas[:nh, :nw] = resized
    return canvas, nw, nh, (nw / w, nh / h)


def classwise_nms(boxes, scores, labels):
    """Class-wise NMS (suppress IoU > iou_thr), returning kept indices by descending score.

    torchvision's batched_nms is the compiled kernel mmcv's batched_nms reduces to (same
    per-class handling, same IoU > threshold rule); a Python greedy loop is quadratic in
    the tens of thousands of 80-class candidates a 0.001 threshold lets through.
    """
    if not len(scores):
        return np.zeros(0, np.int64)
    keep = batched_nms(
        torch.from_numpy(np.ascontiguousarray(boxes, np.float32)),
        torch.from_numpy(np.ascontiguousarray(scores, np.float32)),
        torch.from_numpy(labels.astype(np.int64)),
        iou_thr,
    )
    return keep.numpy()


def decode(boxes, scores, nw, nh, scale_factor):
    boxes = boxes.copy()
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, nw)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, nh)
    out_boxes, out_scores, out_labels = [], [], []
    start = 0
    for size in LEVEL_SIZES:
        level_scores = scores[start:start + size]
        anchor_idx, class_idx = np.nonzero(level_scores > score_thr)
        values = level_scores[anchor_idx, class_idx]
        order = np.argsort(-values, kind="stable")[:nms_pre]
        out_boxes.append(boxes[start + anchor_idx[order]])
        out_scores.append(values[order])
        out_labels.append(class_idx[order])
        start += size
    b, s, l = np.concatenate(out_boxes), np.concatenate(out_scores), np.concatenate(out_labels)
    b = b / np.array([*scale_factor, *scale_factor], np.float32)
    valid = (b[:, 2] - b[:, 0] > 0) & (b[:, 3] - b[:, 1] > 0)
    b, s, l = b[valid], s[valid], l[valid]
    keep = classwise_nms(b, s, l)
    keep = keep[np.argsort(-s[keep], kind="stable")][:max_per_img]
    return b[keep], s[keep], l[keep]


def decode_spec(boxes, scores, nw, nh, scale_factor, src_w, src_h):
    if MODE == "spec_single":
        anchor_idx = np.arange(len(scores))
        class_idx = scores.argmax(1)
        values = scores[anchor_idx, class_idx]
        keep = values > score_thr
        anchor_idx, class_idx, values = anchor_idx[keep], class_idx[keep], values[keep]
    else:
        anchor_idx, class_idx = np.nonzero(scores > score_thr)
        values = scores[anchor_idx, class_idx]
    b = boxes[anchor_idx]
    keep = classwise_nms(b, values, class_idx)
    keep = keep[np.argsort(-values[keep], kind="stable")][:max_per_img]
    b, s, l = b[keep], values[keep], class_idx[keep]
    # spec letterbox unprojection (top_left: no offset) using the rounded n_w/n_h, then clamp
    b = b * np.array([src_w / nw, src_h / nh, src_w / nw, src_h / nh], np.float32)
    b[:, [0, 2]] = b[:, [0, 2]].clip(0, src_w)
    b[:, [1, 3]] = b[:, [1, 3]].clip(0, src_h)
    return b, s, l


assert sum(LEVEL_SIZES) == session.get_outputs()[0].shape[1], (LEVEL_SIZES, session.get_outputs()[0].shape)
results = []
infer_s = decode_s = 0.0
start = time.perf_counter()
# drop_last: only full batches, as the exporter's static-batch evaluation does
evaluated_ids = image_ids[: len(image_ids) // BATCH * BATCH]
for first in range(0, len(evaluated_ids), BATCH):
    batch_ids = evaluated_ids[first:first + BATCH]
    tensors, metas = [], []
    for image_id in batch_ids:
        info = gt.loadImgs(image_id)[0]
        img = cv2.imread(str(coco_root / "coco/images/val2017" / info["file_name"]), cv2.IMREAD_COLOR)
        canvas, nw, nh, scale_factor = letterbox(img)
        tensors.append(((canvas.astype(np.float32) - MEAN) / STD).transpose(2, 0, 1))
        metas.append((nw, nh, scale_factor, img.shape[1], img.shape[0]))
    t0 = time.perf_counter()
    boxes, scores = session.run(["boxes", "scores"], {input_name: np.stack(tensors)})
    t1 = time.perf_counter()
    for j, (image_id, (nw, nh, scale_factor, src_w, src_h)) in enumerate(zip(batch_ids, metas)):
        if MODE == "mmdet":
            b, s, l = decode(boxes[j], scores[j], nw, nh, scale_factor)
        else:
            b, s, l = decode_spec(boxes[j], scores[j], nw, nh, scale_factor, src_w, src_h)
        for box, score, label in zip(b, s, l):
            results.append({
                "image_id": image_id,
                "category_id": int(cat_ids[label]),
                "bbox": [float(box[0]), float(box[1]), float(box[2] - box[0]), float(box[3] - box[1])],
                "score": float(score),
            })
    decode_s += time.perf_counter() - t1
    infer_s += t1 - t0
    done = first + len(batch_ids)
    if done % 500 < BATCH:
        print(f"{done}/{len(evaluated_ids)} images, {time.perf_counter() - start:.0f}s", flush=True)

dt = gt.loadRes(results)
ev = COCOeval(gt, dt, "bbox")
if person_only:
    ev.params.catIds = cat_ids
ev.evaluate()
ev.accumulate()
ev.summarize()
n = len(evaluated_ids)
summary = {
    "onnx": Path(onnx_path).name,
    "ap": float(ev.stats[0]),
    "ar": float(ev.stats[8]),
    "images": n,
    "batch": BATCH,
    "input_dtype": session.get_inputs()[0].type,
    "decode": {"mode": MODE, "score_thr": score_thr, "iou_thr": iou_thr, "max_per_img": max_per_img,
               "nms_pre": nms_pre if MODE == "mmdet" else None},
    "ms_per_image": {"inference": round(infer_s / n * 1000, 2), "decode": round(decode_s / n * 1000, 2)},
    "seconds": round(time.perf_counter() - start),
    "provider": PROVIDER,
    "cuda_tf32": session.get_provider_options()["CUDAExecutionProvider"].get("use_tf32"),
    "onnxruntime": ort.__version__,
}
out_json.write_text(json.dumps(summary, indent=2))
print("SUMMARY", json.dumps(summary))
