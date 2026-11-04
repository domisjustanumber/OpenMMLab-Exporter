"""Per-image output agreement between dense variants on real COCO images (CUDA).

usage: compare_variants.py <variants_dir> <coco_root>
Pairs: batch N vs batch 1 at the same precision (should agree to float noise), and fp16 vs fp32
at batch 1 (expected fp16 drift). Reports max |diff| of scores and boxes over 40 images.
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

vdir, coco_root = Path(sys.argv[1]), Path(sys.argv[2])
ort.preload_dlls()
MEAN = np.array([103.53, 116.28, 123.675], np.float32)
STD = np.array([57.375, 57.12, 58.395], np.float32)
paths = sorted((coco_root / "coco/images/val2017").glob("*.jpg"))[:40]


def tensors(size):
    out = []
    for p in paths:
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        h, w = img.shape[:2]
        s = size / max(h, w)
        nw, nh = int(w * s + 0.5), int(h * s + 0.5)
        c = np.full((size, size, 3), 114, np.uint8)
        c[:nh, :nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        out.append(((c.astype(np.float32) - MEAN) / STD).transpose(2, 0, 1))
    return out


def run(path, xs):
    s = ort.InferenceSession(str(path), providers=["CUDAExecutionProvider"])
    batch = s.get_inputs()[0].shape[0]
    boxes, scores = [], []
    for i in range(0, len(xs), batch):
        b, sc = s.run(["boxes", "scores"], {"input": np.stack(xs[i:i + batch])})
        boxes.extend(b)
        scores.extend(sc)
    return np.stack(boxes), np.stack(scores)


PAIRS = [
    ("rtmdet-tiny", "b2_fp32", "b1_fp32"),
    ("rtmdet-xlarge", "b2_fp16", "b1_fp16"),
    ("rtmdet-person-medium", "b4_fp16", "b1_fp16"),
    ("rtmdet-tiny", "b1_fp16", "b1_fp32"),
    ("rtmdet-xlarge", "b1_fp16", "b1_fp32"),
    ("rtmdet-person-medium", "b1_fp16", "b1_fp32"),
]
xs = tensors(640)
cache = {}
for model, a, b in PAIRS:
    for v in (a, b):
        if (model, v) not in cache:
            cache[(model, v)] = run(vdir / f"{model}_{v}_dense.onnx", xs)
    (ba, sa), (bb, sb) = cache[(model, a)], cache[(model, b)]
    print(f"COMPARE {model:22s} {a} vs {b}: max|dscore|={np.abs(sa - sb).max():.2e} "
          f"max|dbox|={np.abs(ba - bb).max():.3f}px  "
          f"max|dscore| where score>0.3: {np.abs(sa - sb)[np.maximum(sa, sb) > 0.3].max(initial=0):.2e}")
