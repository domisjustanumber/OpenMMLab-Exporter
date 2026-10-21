"""In-graph NMS at a fixed threshold vs the dense (NMS-cut) graph + host decode.

usage: bench_ingraph_nms.py <dense.onnx> <coco_root> <iou_thr> <out_json>   (project env, repo root)

Question (decision 0008/0009 follow-up): does putting NMS back in the graph cost much once its
score threshold is a runtime value (0.3-0.7) rather than mmdeploy's 0.0? For each threshold this
appends ONNX NonMaxSuppression to the dense graph (selected boxes/scores/classes, variable length;
batch 1) and times, over 200 real COCO images (median, after 20 warm-up runs):

- in-graph: one session.run of the NMS-appended graph, on CUDA and on CPU;
- dense + host decode: session.run of the dense graph, then the host decode
  (exporter.onnx_eval.SidecarDecoder on CUDA; torchvision batched_nms on CPU for the CPU run).

It also checks both paths keep the same number of detections per image (same work, same result).
"""

import json
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import helper
from torchvision.ops import batched_nms

from exporter.onnx_eval import SidecarDecoder

dense_path, coco_root, iou_thr, out_json = Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]), Path(sys.argv[4])
THRESHOLDS = (0.001, 0.3, 0.7)
MAX_PER_CLASS = 300

ort.preload_dlls()
dense = onnx.load(str(dense_path))
out_names = [o.name for o in dense.graph.output]
scores_name = "class_logits" if "class_logits" in out_names else "scores"
_, _, TH, TW = [d.dim_value for d in dense.graph.input[0].type.tensor_type.shape.dim]
MEAN = np.array([103.53, 116.28, 123.675], np.float32)
STD = np.array([57.375, 57.12, 58.395], np.float32)


def with_ingraph_nms(score_thr: float) -> bytes:
    """dense graph + NonMaxSuppression(score_thr) -> det_boxes [K,4], det_scores [K], det_classes [K]."""
    model = onnx.ModelProto()
    model.CopyFrom(dense)
    g = model.graph
    consts = [
        helper.make_tensor("nms_boxes_shape", onnx.TensorProto.INT64, [3], [1, -1, 4]),
        helper.make_tensor("nms_scores_shape", onnx.TensorProto.INT64, [3], [1, 1, -1]),
        helper.make_tensor("nms_flat_boxes", onnx.TensorProto.INT64, [2], [-1, 4]),
        helper.make_tensor("nms_max", onnx.TensorProto.INT64, [1], [MAX_PER_CLASS]),
        helper.make_tensor("nms_iou", onnx.TensorProto.FLOAT, [1], [iou_thr]),
        helper.make_tensor("nms_thr", onnx.TensorProto.FLOAT, [1], [score_thr]),
        helper.make_tensor("col_class", onnx.TensorProto.INT64, [], [1]),
        helper.make_tensor("col_box", onnx.TensorProto.INT64, [], [2]),
    ]
    g.initializer.extend(consts)
    if scores_name == "class_logits":
        scores_node = helper.make_node("Transpose", ["class_logits"], ["nms_scores"], perm=[0, 2, 1])
    else:
        scores_node = helper.make_node("Reshape", ["scores", "nms_scores_shape"], ["nms_scores"])
    g.node.extend([
        scores_node,
        helper.make_node("NonMaxSuppression", ["boxes", "nms_scores", "nms_max", "nms_iou", "nms_thr"], ["selected"]),
        helper.make_node("GatherND", ["nms_scores", "selected"], ["det_scores"]),
        helper.make_node("Gather", ["selected", "col_class"], ["det_classes"], axis=1),
        helper.make_node("Gather", ["selected", "col_box"], ["box_idx"], axis=1),
        helper.make_node("Reshape", ["boxes", "nms_flat_boxes"], ["flat_boxes"]),
        helper.make_node("Gather", ["flat_boxes", "box_idx"], ["det_boxes"], axis=0),
    ])
    del g.output[:]
    g.output.extend([
        helper.make_tensor_value_info("det_boxes", onnx.TensorProto.FLOAT, ["K", 4]),
        helper.make_tensor_value_info("det_scores", onnx.TensorProto.FLOAT, ["K"]),
        helper.make_tensor_value_info("det_classes", onnx.TensorProto.INT64, ["K"]),
    ])
    onnx.checker.check_model(model)
    return model.SerializeToString()


paths = sorted((coco_root / "coco/images/val2017").glob("*.jpg"))[:200]
inputs = []
for p in paths:
    img = cv2.imread(str(p), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    s = min(TW / w, TH / h)
    nw, nh = int(np.floor(w * s + 0.5)), int(np.floor(h * s + 0.5))
    canvas = np.full((TH, TW, 3), 114, np.uint8)
    canvas[:nh, :nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    inputs.append((((canvas.astype(np.float32) - MEAN) / STD).transpose(2, 0, 1)[None], nw, nh, w, h))


def median_ms(fn):
    for x in inputs[:20]:
        fn(x)
    samples = []
    for x in inputs:
        t = time.perf_counter()
        fn(x)
        samples.append((time.perf_counter() - t) * 1000)
    return round(statistics.median(samples), 2)


def cpu_host_decode(boxes, scores, thr):
    p = torch.from_numpy(scores if scores.ndim == 2 else scores[:, None])
    rows, classes = torch.nonzero(p > thr, as_tuple=True)
    if not len(rows):
        return 0
    keep = batched_nms(torch.from_numpy(boxes)[rows], p[rows, classes], classes, iou_thr)
    return len(keep)


providers = {
    "cuda": ["CUDAExecutionProvider", "CPUExecutionProvider"],
    "cpu": ["CPUExecutionProvider"],
}
result = {"model": dense_path.name, "iou_thr": iou_thr, "images": len(inputs), "runs": []}
for device, prov in providers.items():
    dense_session = ort.InferenceSession(str(dense_path), providers=prov)
    assert dense_session.get_providers()[0] == prov[0]
    for thr in THRESHOLDS:
        if device == "cpu" and thr == 0.001:
            continue  # validation-only threshold; CPU is never used for full evals (decision 0010)
        decoder = SidecarDecoder({
            "selection": "nms", "boxes_output": "boxes",
            ("class_logits_output" if scores_name == "class_logits" else "scores_output"): scores_name,
            "nms": {"iou_threshold": iou_thr, "score_threshold": thr, "post_nms_top_k": None},
        })
        ingraph = ort.InferenceSession(with_ingraph_nms(thr), providers=prov)

        def run_ingraph(x):
            return ingraph.run(None, {"input": x[0]})

        def run_dense_host(x):
            boxes, scores = dense_session.run(["boxes", scores_name], {"input": x[0]})
            if device == "cuda":
                return decoder(boxes[0], scores[0], 0, 0, x[1], x[2], x[3], x[4])
            return cpu_host_decode(boxes[0], scores[0], thr)

        # same detections either way (counts per image)
        mismatches = 0
        for x in inputs[:50]:
            k_graph = len(run_ingraph(x)[1])
            boxes, scores = dense_session.run(["boxes", scores_name], {"input": x[0]})
            k_host = cpu_host_decode(boxes[0], scores[0], thr)
            mismatches += k_graph != k_host
        result["runs"].append({
            "device": device,
            "score_threshold": thr,
            "dense_inference_only_ms": median_ms(lambda x: dense_session.run(None, {"input": x[0]})),
            "dense_plus_host_decode_ms": median_ms(run_dense_host),
            "ingraph_nms_ms": median_ms(run_ingraph),
            "count_mismatch_images_of_50": mismatches,
        })
        print("RUN", json.dumps(result["runs"][-1]), flush=True)

out_json.write_text(json.dumps(result, indent=2))
