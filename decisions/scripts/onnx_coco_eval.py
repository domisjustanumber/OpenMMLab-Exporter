"""Full COCO val2017 box AP for an RTMDet ONNX export, decoded the way mmdet's PyTorch test does.

usage: onnx_coco_eval.py <onnx> <coco_root> <score_thr> <iou_thr> <max_per_img> <person_only:0|1> <out_json>

Reproduces mmdet's RTMDet test path as closely as the graph output allows:
- preprocessing: cv2 BGR load, mmcv keep-ratio resize (int(x*scale + 0.5), INTER_LINEAR),
  bottom/right pad to the input size with 114, BGR mean/std normalisation (bgr_to_rgb=False);
- decode: boxes clipped to the resized (unpadded) image extent as the bbox coder does, then
  score > score_thr, zero-size boxes dropped (min_bbox_size=0), class-wise NMS (suppress
  IoU > iou_thr, as mmcv nms), top max_per_img by score, rescaled to the original image.
- not reproducible from the graph output: mmdet's per-level nms_pre top-k (the graph does
  not expose which level a row came from).

Also counts how often the graph's per-class cap (max_output_boxes_per_class=200) is reached.
"""

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

onnx_path, coco_root = sys.argv[1], Path(sys.argv[2])
score_thr, iou_thr, max_per_img = float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5])
person_only = sys.argv[6] == "1"
out_json = Path(sys.argv[7])
GRAPH_CLASS_CAP = 200

ann_file = coco_root / "coco/annotations/instances_val2017.json"
gt = COCO(str(ann_file))
cat_ids = gt.getCatIds(catNms=["person"]) if person_only else sorted(gt.getCatIds())
image_ids = sorted(gt.getImgIds())

MEAN = np.array([103.53, 116.28, 123.675], np.float32)  # BGR order, bgr_to_rgb=False
STD = np.array([57.375, 57.12, 58.395], np.float32)
if hasattr(ort, "preload_dlls"):  # onnxruntime-gpu with the nvidia pip wheels
    ort.preload_dlls()
session = ort.InferenceSession(
    onnx_path, providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
)
PROVIDER = session.get_providers()[0]
print("provider", PROVIDER, flush=True)
if PROVIDER != "CUDAExecutionProvider":
    sys.exit("CUDAExecutionProvider unavailable; refusing to fall back to CPU")
input_name = session.get_inputs()[0].name
_, _, TH, TW = session.get_inputs()[0].shape


def letterbox(img):
    h, w = img.shape[:2]
    scale = min(max(TH, TW) / max(h, w), min(TH, TW) / min(h, w))  # mmcv rescale_size
    nw, nh = int(w * scale + 0.5), int(h * scale + 0.5)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((TH, TW, 3), 114, np.uint8)
    canvas[:nh, :nw] = resized
    return canvas, nw, nh, (nw / w, nh / h)


def classwise_nms(boxes, scores, labels):
    """Greedy NMS per class via the coordinate-offset trick (mmcv batched_nms)."""
    if not len(scores):
        return np.zeros(0, np.int64)
    offset = labels.astype(np.float32)[:, None] * (boxes.max() + 1)
    b = boxes + offset
    x1, y1, x2, y2 = b.T
    area = (x2 - x1) * (y2 - y1)
    order = np.argsort(-scores, kind="stable")
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        iw = np.clip(np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]), 0, None)
        ih = np.clip(np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]), 0, None)
        inter = iw * ih
        iou = inter / (area[i] + area[rest] - inter)
        order = rest[iou <= iou_thr]
    return np.asarray(keep, np.int64)


results = []
capped_images = 0
max_rows = 0
start = time.perf_counter()
for idx, image_id in enumerate(image_ids):
    info = gt.loadImgs(image_id)[0]
    img = cv2.imread(str(coco_root / "coco/images/val2017" / info["file_name"]), cv2.IMREAD_COLOR)
    canvas, nw, nh, (sx, sy) = letterbox(img)
    x = ((canvas.astype(np.float32) - MEAN) / STD).transpose(2, 0, 1)[None]
    dets, labels = session.run(None, {input_name: x})
    dets, labels = dets[0], labels[0].astype(np.int64)
    valid = labels >= 0
    dets, labels = dets[valid], labels[valid]
    max_rows = max(max_rows, len(labels))
    if len(labels) and np.bincount(labels).max() >= GRAPH_CLASS_CAP:
        capped_images += 1

    boxes = dets[:, :4].copy()
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, nw)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, nh)
    scores = dets[:, 4]
    keep = (scores > score_thr) & (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
    kept = classwise_nms(boxes, scores, labels)
    kept = kept[np.argsort(-scores[kept], kind="stable")][:max_per_img]
    boxes = boxes[kept] / np.array([sx, sy, sx, sy], np.float32)
    for box, score, label in zip(boxes, scores[kept], labels[kept]):
        results.append({
            "image_id": image_id,
            "category_id": int(cat_ids[label]),
            "bbox": [float(box[0]), float(box[1]), float(box[2] - box[0]), float(box[3] - box[1])],
            "score": float(score),
        })
    if (idx + 1) % 500 == 0:
        print(f"{idx + 1}/{len(image_ids)} images, {time.perf_counter() - start:.0f}s", flush=True)

dt = gt.loadRes(results)
ev = COCOeval(gt, dt, "bbox")
if person_only:
    ev.params.catIds = cat_ids
ev.evaluate()
ev.accumulate()
ev.summarize()
summary = {
    "onnx": Path(onnx_path).name,
    "ap": float(ev.stats[0]),
    "ar": float(ev.stats[8]),
    "images": len(image_ids),
    "images_hitting_200_per_class_cap": capped_images,
    "max_graph_rows_per_image": int(max_rows),
    "decode": {"score_thr": score_thr, "iou_thr": iou_thr, "max_per_img": max_per_img},
    "seconds": round(time.perf_counter() - start),
    "provider": PROVIDER,
    "onnxruntime": ort.__version__,
}
out_json.write_text(json.dumps(summary, indent=2))
print("SUMMARY", json.dumps(summary))
