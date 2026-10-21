"""Host-side CPU end-to-end throughput benchmark for exported ONNX artifacts.

Timing is per image, split into the stages Ultralytics' validator reports, so FPS is directly
comparable with NMS-free models such as YOLO26 from Ultralytics-Exporter, whose FPS is
1000 / (preprocess + inference + postprocess) from that validator's speed breakdown:

- ``preprocess``: normalize the letterboxed canvas and lay it out as the NCHW input batch.
  Ultralytics' ``preprocess`` likewise covers only the tensor conversion and /255; its letterbox
  runs in the dataloader and is not timed. The letterbox here is timed separately
  (``letterbox_ms_per_image``) and, to match, is excluded from FPS.
- ``inference``: the ONNX session run.
- ``postprocess``: detectors run the sidecar's ``selection: nms`` decode with onnxruntime's
  ``NonMaxSuppression`` (exporter.nms_decode), at the sidecar's runtime default threshold
  (``decode.confidence_threshold_default``), plus unprojection to source pixels. That is the
  work a consumer does to get final detections, which YOLO26 already does inside its graph.
  Pose models have no NMS; their SimCC decode is not timed.

Everything runs on the CPU execution provider, as Ultralytics-Exporter benchmarks on CPU. Full
batches only (drop-last) over a deterministic subset of COCO val2017 when a cache is available,
otherwise over seeded synthetic images.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

from exporter import nms_decode, onnx_eval

PROVIDERS = ["CPUExecutionProvider"]


def compute_drop_last_stats(full_count: int, batch_size: int) -> dict:
    """Batch statistics for fixed-batch evaluation with drop-last remainder handling."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    evaluated = (full_count // batch_size) * batch_size
    dropped = full_count - evaluated
    return {
        "batching_policy": "drop_last",
        "static_batch_size": batch_size,
        "full_image_count": full_count,
        "evaluated_image_count": evaluated,
        "dropped_image_count": dropped,
        "dropped_percent": round(100 * dropped / full_count, 2) if full_count else 0.0,
    }


def _subset_paths(paths: list[Path], count: int) -> list[Path]:
    if len(paths) <= count:
        return paths
    step = (len(paths) - 1) / (count - 1) if count > 1 else 0
    return [paths[round(i * step)] for i in range(count)]


def _load_images(coco_cache: Path | None, image_count: int, seed: int) -> list[np.ndarray]:
    """BGR uint8 source images: a deterministic COCO subset, else seeded synthetic frames."""
    if coco_cache is not None:
        val_dir = Path(coco_cache) / "coco" / "images" / "val2017"
        if val_dir.is_dir():
            import cv2

            paths = _subset_paths(sorted(val_dir.glob("*.jpg")), image_count)
            return [cv2.imread(str(p), cv2.IMREAD_COLOR) for p in paths]
    rng = np.random.default_rng(seed)
    return [rng.integers(0, 256, size=(480, 640, 3), dtype=np.uint8) for _ in range(image_count)]


def _resize_fn(contract: dict, size_key: str):
    """image -> (canvas, letterbox meta) per the sidecar's resize."""
    size = contract["sizes"][size_key]["input"]["resize"]
    target_hw = tuple(size["target_size"])
    resize = {**contract["input"]["resize"], **size}
    if resize.get("method") == "letterbox":
        def letterbox(image):
            canvas, left, top, n_w, n_h = onnx_eval.letterbox(image, target_hw, resize)
            return canvas, (left, top, n_w, n_h, image.shape[1], image.shape[0])
        return letterbox

    import cv2

    # Top-down pose: the real input is an affine person crop; a whole-frame resize to the
    # target size costs the same for timing purposes.
    def stretch(image):
        canvas = cv2.resize(image, (target_hw[1], target_hw[0]), interpolation=cv2.INTER_LINEAR)
        return canvas, None
    return stretch


def benchmark_onnx(
    artifact_path: Path,
    batch_size: int,
    *,
    sidecar_path: Path,
    size_key: str,
    coco_cache: Path | None = None,
    image_count: int = 200,
    warmup_batches: int = 10,
    seed: int = 0,
) -> dict:
    """End-to-end CPU timing of a fixed-batch artifact, decoded as its sidecar declares."""
    contract = onnx_eval.load_sidecar(sidecar_path)
    resize = _resize_fn(contract, size_key)
    normalize = onnx_eval._normalizer(contract["input"])
    images = _load_images(coco_cache, image_count, seed)
    if not images:
        raise ValueError("no benchmark images available")

    session = ort.InferenceSession(str(artifact_path), providers=PROVIDERS)
    input_name = session.get_inputs()[0].name
    decode = contract.get("decode")
    decoder = None
    if decode and decode.get("selection") == "nms":
        score_output = decode.get("class_logits_output") or decode["scores_output"]
        rank = len(next(o for o in contract["outputs"] if o["name"] == score_output)["shape"])
        decoder = nms_decode.NmsDecoder(decode, score_rank=rank, providers=PROVIDERS)
    output_names = decoder.output_names if decoder else None

    full_batches = len(images) // batch_size
    if full_batches == 0:
        raise ValueError(f"image count {len(images)} is smaller than batch size {batch_size}")

    totals = {"letterbox": 0.0, "preprocess": 0.0, "inference": 0.0, "postprocess": 0.0}
    detections = 0

    def run_batch(index: int, timed: bool) -> None:
        nonlocal detections
        batch_images = images[index * batch_size:(index + 1) * batch_size]
        t0 = time.perf_counter()
        resized = [resize(image) for image in batch_images]
        t1 = time.perf_counter()
        batch = np.stack([normalize(canvas) for canvas, _ in resized])
        t2 = time.perf_counter()
        outputs = session.run(output_names, {input_name: batch})
        t3 = time.perf_counter()
        if decoder is not None:
            results = decoder(outputs[0], outputs[1], [meta for _, meta in resized])
            if timed:
                detections += sum(len(scores) for _, scores, _ in results)
        t4 = time.perf_counter()
        if timed:
            totals["letterbox"] += t1 - t0
            totals["preprocess"] += t2 - t1
            totals["inference"] += t3 - t2
            totals["postprocess"] += t4 - t3

    for index in range(min(warmup_batches, full_batches)):
        run_batch(index, timed=False)
    for index in range(full_batches):
        run_batch(index, timed=True)

    evaluated = full_batches * batch_size
    per_image = {stage: totals[stage] * 1000 / evaluated for stage in totals}
    end_to_end_ms = per_image["preprocess"] + per_image["inference"] + per_image["postprocess"]
    stats = compute_drop_last_stats(len(images), batch_size)
    return {
        "fps": round(1000 / end_to_end_ms, 2) if end_to_end_ms > 0 else None,
        "speed_ms_per_image": round(end_to_end_ms, 3),
        "speed_breakdown_ms": {
            stage: round(per_image[stage], 3) for stage in ("preprocess", "inference", "postprocess")
        },
        "letterbox_ms_per_image": round(per_image["letterbox"], 3),
        "postprocess_scope": (
            "onnxruntime NonMaxSuppression decode + unprojection" if decoder
            else "none (pose SimCC decode not timed)"
        ),
        "nms_score_threshold": decoder.score_threshold if decoder else None,
        "detections_per_image": round(detections / evaluated, 2) if decoder else None,
        "device": "cpu",
        **stats,
    }
