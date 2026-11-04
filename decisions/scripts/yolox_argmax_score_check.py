"""Check the yolox-person argmax-score step on the raw b1 graphs (decision Y7JK, 2026-11-04).

This script uses ASD-STE100 Simplified Technical English. It reads ``--raw`` and ``--images``. It
writes only to ``--out``.

For each size it reads ``<raw>/yolox-person-<size>_b1_fp32.onnx`` (the graph after the class-0 NMS
cut and the batch fix, before the argmax step). It applies ``onnx_convert.argmax_score`` and converts
the result with ``onnx_convert.fp16``. It runs the old graph, the new fp32 graph and the new fp16
graph on CPU (``CPUExecutionProvider``). The inputs are 3 random tensors (0 to 255, seed 0) and the
first ``--count`` val2017 images by file name, with the top-left letterbox (pad 114, half-up
rounding, BGR). The reference is NumPy ``where(argmax(cls) == 0, cls_0 x obj, 0)`` on the
``sigmoid(cls)`` and ``sigmoid(obj)`` tensors of the old graph.

It counts, for each size: the anchors whose top class is not 0, those of them with a score of 0.01
or more, ties of class 0 with another class, the difference of the new scores against the
reference, the changes against the old graph where class 0 is on top, the box changes, the fp16
side changes of the mask, and the ``yolox_person.contract.validate`` problems of the new graphs.
It prints one JSON line for each size and writes ``<out>/report.json``.

Environment of the Y7JK run: Windows, onnxruntime 1.31.0, onnx 1.23.2, CPU.

Usage: uv run python decisions/scripts/yolox_argmax_score_check.py --raw <build/raw folder>
    --images <val2017 folder> --out <folder> [--count 100]
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort

from onnx_convert import argmax_score, fp16
from yolox_person import contract
from yolox_person.identity import BY_SIZE

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--raw", type=Path, required=True, help="folder with yolox-person-<size>_b1_fp32.onnx")
parser.add_argument("--images", type=Path, required=True, help="COCO val2017 image folder")
parser.add_argument("--out", type=Path, required=True, help="output folder")
parser.add_argument("--count", type=int, default=100, help="number of val2017 images")
args = parser.parse_args()
RAW, IMAGES, OUT, N_IMAGES = args.raw, args.images, args.out, args.count
OUT.mkdir(parents=True, exist_ok=True)


def letterbox(path, h, w):
    image = cv2.imread(str(path))
    ratio = min(h / image.shape[0], w / image.shape[1])
    nh, nw = int(image.shape[0] * ratio + 0.5), int(image.shape[1] * ratio + 0.5)
    canvas = np.full((h, w, 3), 114, np.uint8)
    canvas[:nh, :nw] = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return canvas.transpose(2, 0, 1).astype(np.float32)


def session(model):
    ort.preload_dlls()
    return ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])


files = sorted(IMAGES.glob("*.jpg"))[:N_IMAGES]
report = {}
for size in ("n", "t", "s", "m", "l", "x"):
    identity = BY_SIZE[size]
    started = time.time()
    src = RAW / f"yolox-person-{size}_b1_fp32.onnx"
    old = onnx.load(str(src))
    new = onnx.load(str(src))
    info = argmax_score.apply_argmax_score(new)
    onnx.save(new, str(OUT / f"{size}_b1_argmax.onnx"))
    new16 = fp16.convert_fp16_model(new, output_names=["boxes", "scores"])
    problems = {"fp32": contract.validate(new, identity, 1), "fp16": contract.validate(new16, identity, 1)}

    producers = {o: n for n in old.graph.node for o in n.output}
    gather = producers["scores"]
    mul = producers[gather.input[0]]
    cls_name = info["class_tensor"]
    obj_name = [name for name in mul.input if name != cls_name][0]
    probe = onnx.ModelProto()
    probe.CopyFrom(old)
    probe.graph.output.extend([onnx.ValueInfoProto(name=cls_name), onnx.ValueInfoProto(name=obj_name)])
    s_old, s_new, s_new16 = session(probe), session(new), session(new16)

    rng = np.random.default_rng(0)
    inputs = [("random", rng.uniform(0, 255, (3, identity.input_height, identity.input_width)).astype(np.float32))
              for _ in range(3)]
    inputs += [(f.name, letterbox(f, identity.input_height, identity.input_width)) for f in files]
    stats = {
        "anchors_total": 0, "top_not_0": 0, "top_not_0_upstream_ge_0.01": 0, "top_not_0_old_ge_0.01": 0,
        "max_old_score_top_not_0": 0.0, "max_upstream_score_top_not_0": 0.0, "ties_with_class_0": 0,
        "max_abs_new_vs_reference": 0.0, "new_ne_old_where_top_0": 0, "boxes_ne": 0,
        "fp16_top_not_0_where_fp32_top_0_score_ge_0.01": 0, "fp16_nonzero_where_fp32_masked_ge_0.01": 0,
        "max_abs_fp16_vs_fp32_score": 0.0, "random_top_not_0": 0,
    }
    for name, x in inputs:
        x = x[None]
        boxes_old, scores_old, cls, obj = s_old.run(["boxes", "scores", cls_name, obj_name], {"input": x})
        boxes_new, scores_new = s_new.run(None, {"input": x})
        _, scores16 = s_new16.run(None, {"input": x})
        top = np.argmax(cls, axis=-1)  # numpy: first index of the max
        upstream = cls.max(-1) * obj[..., 0]  # upstream score of the top class
        reference = np.where(top == 0, cls[..., 0] * obj[..., 0], np.float32(0)).astype(np.float32)
        masked = top != 0
        ties = (cls[..., 0] == cls.max(-1)) & ((cls == cls.max(-1, keepdims=True)).sum(-1) > 1)
        stats["anchors_total"] += top.size
        stats["top_not_0"] += int(masked.sum())
        if name == "random":
            stats["random_top_not_0"] += int(masked.sum())
        stats["top_not_0_upstream_ge_0.01"] += int((masked & (upstream >= 0.01)).sum())
        stats["top_not_0_old_ge_0.01"] += int((masked & (scores_old >= 0.01)).sum())
        if masked.any():
            stats["max_old_score_top_not_0"] = max(stats["max_old_score_top_not_0"], float(scores_old[masked].max()))
            stats["max_upstream_score_top_not_0"] = max(stats["max_upstream_score_top_not_0"], float(upstream[masked].max()))
        stats["ties_with_class_0"] += int(ties.sum())
        stats["max_abs_new_vs_reference"] = max(stats["max_abs_new_vs_reference"], float(np.abs(scores_new - reference).max()))
        stats["new_ne_old_where_top_0"] += int((scores_new[~masked] != scores_old[~masked]).sum())
        stats["boxes_ne"] += int((boxes_new != boxes_old).sum())
        stats["fp16_top_not_0_where_fp32_top_0_score_ge_0.01"] += int(((scores16 == 0) & ~masked & (reference >= 0.01)).sum())
        stats["fp16_nonzero_where_fp32_masked_ge_0.01"] += int(((scores16 != 0) & masked & (upstream >= 0.01)).sum())
        stats["max_abs_fp16_vs_fp32_score"] = max(stats["max_abs_fp16_vs_fp32_score"], float(np.abs(scores16 - scores_new).max()))
    stats["images"] = len(files)
    stats["info"] = info
    stats["contract_problems"] = problems
    stats["seconds"] = round(time.time() - started, 1)
    report[size] = stats
    print(size, json.dumps(stats), flush=True)

(OUT / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
