"""Host-side COCO val2017 evaluation of an exported detector, driven by its sidecar.

Every ONNX validation runs here, on the GPU (onnxruntime CUDA provider; torchvision NMS on CUDA):
the Docker container only evaluates the PyTorch source model. The artifact is run and decoded
exactly as its family sidecar declares, so the AP measures what a sidecar consumer such as
skellytracker will get:

- preprocessing: `input.resize` (letterbox: pad position, rounding, pad value, OpenCV
  interpolation without antialiasing) and `input.normalization` / `color_format`;
- decode, `selection: nms`: candidates with score > `nms.score_threshold` (every (row, class)
  pair for `class_logits`), per-class hard NMS on unclamped model-input boxes, top
  `nms.post_nms_top_k`, letterbox unprojection, clamp to the source image.

Batches are fixed by the artifact; a final partial batch is dropped (drop_last).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import yaml

from exporter.worker._eval_common import DET_ANN, VAL_IMG_DIR

# Spec normalization modes -> (mean, std) in the order of the pixels they apply to.
_NORMALIZATION = {
    "imagenet_bgr": ((103.53, 116.28, 123.675), (57.375, 57.12, 58.395)),
    "imagenet_rgb": ((123.675, 116.28, 103.53), (58.395, 57.12, 57.375)),
}
_INTERPOLATION = {"linear": "INTER_LINEAR", "area": "INTER_AREA", "cubic": "INTER_CUBIC",
                  "nearest": "INTER_NEAREST"}


class OnnxEvalError(RuntimeError):
    pass


def load_sidecar(path: Path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def cuda_session(artifact: Path) -> ort.InferenceSession:
    """onnxruntime session on CUDA; never falls back to CPU (full evals on CPU are impractical)."""
    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()
    session = ort.InferenceSession(
        str(artifact), providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
    )
    if session.get_providers()[0] != "CUDAExecutionProvider":
        raise OnnxEvalError(
            "onnxruntime's CUDA provider is unavailable; ONNX validation needs an NVIDIA GPU "
            f"(available: {ort.get_available_providers()})"
        )
    return session


def _round(value: float, rounding: str) -> int:
    if rounding == "half_up":
        return int(np.floor(value + 0.5))
    if rounding == "half_even":
        return int(round(value))
    raise OnnxEvalError(f"unsupported letterbox rounding: {rounding!r}")


def letterbox(image, target_hw: tuple[int, int], resize: dict):
    """Spec letterbox. Returns (canvas, left, top, n_w, n_h)."""
    import cv2

    if resize.get("method") != "letterbox":
        raise OnnxEvalError(f"unsupported resize method: {resize.get('method')!r}")
    th, tw = target_hw
    h, w = image.shape[:2]
    scale = min(tw / w, th / h)
    n_w = max(1, _round(w * scale, resize["rounding"]))
    n_h = max(1, _round(h * scale, resize["rounding"]))
    pad = resize.get("pad_value", 114)
    canvas = np.empty((th, tw, 3), np.uint8)
    canvas[...] = pad
    if resize["pad_position"] == "top_left":
        left = top = 0
    elif resize["pad_position"] == "center":
        left, top = (tw - n_w) // 2, (th - n_h) // 2
    else:
        raise OnnxEvalError(f"unsupported pad_position: {resize['pad_position']!r}")
    flag = getattr(cv2, _INTERPOLATION[resize.get("interpolation", "linear")])
    canvas[top:top + n_h, left:left + n_w] = cv2.resize(image, (n_w, n_h), interpolation=flag)
    return canvas, left, top, n_w, n_h


def _normalizer(input_block: dict):
    mode = input_block.get("normalization", "imagenet_bgr")
    if mode not in _NORMALIZATION:
        raise OnnxEvalError(f"unsupported normalization: {mode!r}")
    mean, std = (np.array(v, np.float32) for v in _NORMALIZATION[mode])
    wants_rgb = mode == "imagenet_rgb"

    def normalize(canvas_bgr):
        pixels = canvas_bgr[..., ::-1] if wants_rgb else canvas_bgr
        return ((pixels.astype(np.float32) - mean) / std).transpose(2, 0, 1)

    return normalize


class SidecarDecoder:
    """`decode` with `selection: nms`, per the sidecar spec, on CUDA tensors."""

    def __init__(self, decode: dict):
        import torch

        if decode.get("selection") != "nms":
            raise OnnxEvalError(f"unsupported decode.selection: {decode.get('selection')!r}")
        if decode.get("box_format", "xyxy") != "xyxy" or decode.get("box_scale", "pixel") != "pixel":
            raise OnnxEvalError("only xyxy boxes in model-input pixels are supported")
        if decode.get("score_activation", "none") != "none":
            raise OnnxEvalError("only score_activation: none is supported")
        if decode["nms"].get("class_agnostic", False):
            raise OnnxEvalError("only class-wise NMS is supported")
        self.torch = torch
        self.boxes_output = decode["boxes_output"]
        self.logits_output = decode.get("class_logits_output")
        self.scores_output = decode.get("scores_output")
        self.score_threshold = float(decode["nms"]["score_threshold"])
        self.iou_threshold = float(decode["nms"]["iou_threshold"])
        self.top_k = decode["nms"].get("post_nms_top_k")
        self.clamp = decode.get("clamp_boxes", True)
        self.output_names = [self.boxes_output, self.logits_output or self.scores_output]

    def __call__(self, boxes, scores, left, top, n_w, n_h, src_w, src_h):
        """One image: boxes [Q, 4], scores [Q, C] or [Q] -> (boxes_src, scores, classes) numpy."""
        from torchvision.ops import batched_nms

        torch = self.torch
        b = torch.from_numpy(boxes).cuda()
        p = torch.from_numpy(scores).cuda()
        if p.ndim == 1:
            p = p[:, None]
        rows, classes = torch.nonzero(p > self.score_threshold, as_tuple=True)
        cand_boxes, cand_scores = b[rows], p[rows, classes]
        keep = batched_nms(cand_boxes, cand_scores, classes, self.iou_threshold)  # score-descending
        if self.top_k:
            keep = keep[: self.top_k]
        out = cand_boxes[keep].clone()
        out[:, 0::2] = (out[:, 0::2] - left) * (src_w / n_w)
        out[:, 1::2] = (out[:, 1::2] - top) * (src_h / n_h)
        if self.clamp:
            out[:, 0::2] = out[:, 0::2].clamp(0, src_w)
            out[:, 1::2] = out[:, 1::2].clamp(0, src_h)
        return out.cpu().numpy(), cand_scores[keep].cpu().numpy(), classes[keep].cpu().numpy()


def evaluate_detector(artifact: Path, sidecar_path: Path, size_key: str, coco_cache: Path) -> dict:
    """COCO val2017 box AP/AR of a detector artifact decoded as its sidecar declares."""
    import cv2
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    contract = load_sidecar(sidecar_path)
    size = contract["sizes"][size_key]
    target_hw = tuple(size["input"]["resize"]["target_size"])
    resize = {**contract["input"]["resize"], **size["input"]["resize"]}
    normalize = _normalizer(contract["input"])
    decode = contract["decode"]
    decoder = SidecarDecoder(decode)

    session = cuda_session(artifact)
    input_name = session.get_inputs()[0].name
    batch = session.get_inputs()[0].shape[0]
    if not isinstance(batch, int) or batch < 1:
        raise OnnxEvalError(f"{artifact.name}: expected a static batch, got {batch!r}")

    coco_gt = COCO(str(Path(coco_cache) / DET_ANN))
    person_only = bool(decode.get("is_person_only"))
    # Model class index -> COCO category id (mmdet labels follow sorted category ids).
    cat_ids = coco_gt.getCatIds(catNms=["person"]) if person_only else sorted(coco_gt.getCatIds())
    image_ids = sorted(coco_gt.getImgIds())
    evaluated = image_ids[: len(image_ids) // batch * batch]
    img_dir = Path(coco_cache) / VAL_IMG_DIR

    results: list[dict] = []
    infer_s = decode_s = 0.0
    start = time.perf_counter()
    for first in range(0, len(evaluated), batch):
        ids = evaluated[first:first + batch]
        tensors, metas = [], []
        for image_id in ids:
            info = coco_gt.loadImgs(image_id)[0]
            image = cv2.imread(str(img_dir / info["file_name"]), cv2.IMREAD_COLOR)
            canvas, left, top, n_w, n_h = letterbox(image, target_hw, resize)
            tensors.append(normalize(canvas))
            metas.append((left, top, n_w, n_h, image.shape[1], image.shape[0]))
        t0 = time.perf_counter()
        boxes, scores = session.run(decoder.output_names, {input_name: np.stack(tensors)})
        t1 = time.perf_counter()
        for j, (image_id, meta) in enumerate(zip(ids, metas)):
            out_boxes, out_scores, out_classes = decoder(boxes[j], scores[j], *meta)
            for box, score, cls in zip(out_boxes, out_scores, out_classes):
                results.append({
                    "image_id": image_id,
                    "category_id": int(cat_ids[int(cls)]),
                    "bbox": [float(box[0]), float(box[1]), float(box[2] - box[0]), float(box[3] - box[1])],
                    "score": float(score),
                })
        infer_s += t1 - t0
        decode_s += time.perf_counter() - t1
        done = first + len(ids)
        if done % 1000 < batch:
            print(f"onnx eval {artifact.name}: {done}/{len(evaluated)} images "
                  f"({time.perf_counter() - start:.0f}s)", flush=True)

    if not results:
        raise OnnxEvalError(f"{artifact.name}: no detections above nms.score_threshold on any image")
    evaluator = COCOeval(coco_gt, coco_gt.loadRes(results), iouType="bbox")
    if person_only:
        evaluator.params.catIds = cat_ids
    evaluator.params.imgIds = evaluated
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    ap, ar = float(evaluator.stats[0]), float(evaluator.stats[8])
    full = len(image_ids)
    n = len(evaluated)
    return {
        "ap": ap,
        "ar": ar,
        "metrics_detail": {"person_ap" if person_only else "box_ap": ap,
                           "person_ar" if person_only else "box_ar": ar},
        "full_image_count": full,
        "evaluated_image_count": n,
        "dropped_image_count": full - n,
        "dropped_percent": round(100 * (full - n) / full, 2) if full else None,
        "batch_size": batch,
        "batching_policy": "drop_last",
        "static_batch_size": batch,
        "dataset": "coco_val2017",
        "decode": {"sidecar": Path(sidecar_path).name, **decode["nms"]},
        "ms_per_image": {"inference": round(infer_s / n * 1000, 2), "decode": round(decode_s / n * 1000, 2)},
        "provider": "CUDAExecutionProvider",
        "onnxruntime": ort.__version__,
    }


def write_metrics(path: Path, metrics: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
