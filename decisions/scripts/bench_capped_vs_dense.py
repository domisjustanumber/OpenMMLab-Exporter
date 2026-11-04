"""GPU inference + host decode timing: capped (mmdeploy NMS tail) vs dense (NMS cut) graphs.

usage: bench_capped_vs_dense.py <capped.onnx> <dense.onnx> <coco_root> <iou_thr> <max_per_img> <nms_pre> <out_json>

Inference: median over 200 runs per graph on real preprocessed COCO images (after 20 warm-up runs).
Decode: median per-image host decode over the same images, at the eval threshold (0.001 COCO-80 /
0.05 person) and at a typical runtime threshold (0.3). The capped graph's decode is the consumer
NMS over its rows; the dense graph's decode is the full mmdet-style decode.
"""

import json
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
from torchvision.ops import batched_nms

capped_path, dense_path, coco_root = sys.argv[1], sys.argv[2], Path(sys.argv[3])
iou_thr, max_per_img, nms_pre = float(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
out_json = Path(sys.argv[7])

ort.preload_dlls()
providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
capped = ort.InferenceSession(capped_path, providers=providers)
dense = ort.InferenceSession(dense_path, providers=providers)
assert capped.get_providers()[0] == dense.get_providers()[0] == "CUDAExecutionProvider"
_, _, TH, TW = dense.get_inputs()[0].shape
num_classes = dense.get_outputs()[1].shape[2]
eval_thr = 0.05 if num_classes == 1 else 0.001
LEVEL_SIZES = [(TH // s) * (TW // s) for s in (8, 16, 32)]
MEAN = np.array([103.53, 116.28, 123.675], np.float32)
STD = np.array([57.375, 57.12, 58.395], np.float32)

paths = sorted((coco_root / "coco/images/val2017").glob("*.jpg"))[:200]
inputs = []
for p in paths:
    img = cv2.imread(str(p), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    scale = min(max(TH, TW) / max(h, w), min(TH, TW) / min(h, w))
    nw, nh = int(w * scale + 0.5), int(h * scale + 0.5)
    canvas = np.full((TH, TW, 3), 114, np.uint8)
    canvas[:nh, :nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    inputs.append((((canvas.astype(np.float32) - MEAN) / STD).transpose(2, 0, 1)[None], nw, nh))


def nms(boxes, scores, labels):
    if not len(scores):
        return np.zeros(0, np.int64)
    return batched_nms(torch.from_numpy(boxes), torch.from_numpy(scores),
                       torch.from_numpy(labels), iou_thr).numpy()


def decode_dense(boxes, scores, nw, nh, thr):
    boxes = boxes.copy()
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, nw)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, nh)
    bs, ss, ls, start = [], [], [], 0
    for size in LEVEL_SIZES:
        lvl = scores[start:start + size]
        a, c = np.nonzero(lvl > thr)
        v = lvl[a, c]
        o = np.argsort(-v, kind="stable")[:nms_pre]
        bs.append(boxes[start + a[o]]); ss.append(v[o]); ls.append(c[o])
        start += size
    b, s, l = np.concatenate(bs), np.concatenate(ss), np.concatenate(ls).astype(np.int64)
    keep = nms(b, s, l)[:max_per_img]
    return len(keep)


def decode_capped(dets, labels, nw, nh, thr):
    keep = labels >= 0
    d, l = dets[keep], labels[keep].astype(np.int64)
    b = d[:, :4].copy()
    b[:, [0, 2]] = b[:, [0, 2]].clip(0, nw)
    b[:, [1, 3]] = b[:, [1, 3]].clip(0, nh)
    s = d[:, 4]
    m = s > thr
    k = nms(np.ascontiguousarray(b[m]), np.ascontiguousarray(s[m]), l[m])[:max_per_img]
    return len(k)


def time_inference(session):
    name = session.get_inputs()[0].name
    for x, _, _ in inputs[:20]:
        session.run(None, {name: x})
    samples = []
    for x, _, _ in inputs:
        t = time.perf_counter()
        session.run(None, {name: x})
        samples.append((time.perf_counter() - t) * 1000)
    return round(statistics.median(samples), 2)


def time_decode(session, decoder, thr):
    name = session.get_inputs()[0].name
    samples = []
    for x, nw, nh in inputs:
        a, b = session.run(None, {name: x})
        a, b = a[0], b[0]
        t = time.perf_counter()
        decoder(a, b, nw, nh, thr)
        samples.append((time.perf_counter() - t) * 1000)
    return round(statistics.median(samples), 2)


result = {
    "model": Path(dense_path).name,
    "inference_ms_median": {"capped": time_inference(capped), "dense": time_inference(dense)},
    "decode_ms_median": {
        f"capped@{eval_thr}": time_decode(capped, decode_capped, eval_thr),
        f"dense@{eval_thr}": time_decode(dense, decode_dense, eval_thr),
        "capped@0.3": time_decode(capped, decode_capped, 0.3),
        "dense@0.3": time_decode(dense, decode_dense, 0.3),
    },
    "images": len(inputs),
    "gpu": "CUDAExecutionProvider",
}
out_json.write_text(json.dumps(result, indent=2))
print("BENCH", json.dumps(result))
