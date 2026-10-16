"""Host-side CPU onnxruntime FPS benchmark for exported ONNX artifacts.

Runs full batches only (drop-last) over a deterministic subset of COCO val2017
when a cache is available, otherwise over seeded synthetic images. Records the
drop-last statistics next to the timings so reports can state exactly how many
images were evaluated.
"""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnxruntime as ort

from exporter.preprocess import load_preprocessing, preprocess_array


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


def _load_images(
    coco_cache: Path | None,
    image_count: int,
    input_h: int,
    input_w: int,
    seed: int,
) -> list[np.ndarray]:
    if coco_cache is not None:
        val_dir = Path(coco_cache) / "coco" / "images" / "val2017"
        if val_dir.is_dir():
            from exporter.preprocess import load_image

            paths = _subset_paths(sorted(val_dir.glob("*.jpg")), image_count)
            return [load_image(p) for p in paths]
    rng = np.random.default_rng(seed)
    return [
        rng.integers(0, 256, size=(input_h, input_w, 3), dtype=np.uint8)
        for _ in range(image_count)
    ]


def benchmark_onnx(
    artifact_path: Path,
    batch_size: int,
    *,
    input_h: int,
    input_w: int,
    pipeline_json: Path | None = None,
    coco_cache: Path | None = None,
    image_count: int = 200,
    warmup_batches: int = 10,
    seed: int = 0,
) -> dict:
    """Benchmark a fixed-batch ONNX artifact on CPU; returns timing + drop-last stats."""
    identity_like = SimpleNamespace(input_height=input_h, input_width=input_w)
    prep = load_preprocessing(pipeline_json, identity_like)
    images = _load_images(coco_cache, image_count, input_h, input_w, seed)
    if not images:
        raise ValueError("no benchmark images available")

    session = ort.InferenceSession(str(artifact_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    tensors = [preprocess_array(image, prep) for image in images]
    full_batches = len(tensors) // batch_size
    if full_batches == 0:
        raise ValueError(
            f"image count {len(tensors)} is smaller than batch size {batch_size}"
        )

    def run_batch(index: int) -> None:
        batch = np.stack(tensors[index * batch_size:(index + 1) * batch_size])
        session.run(None, {input_name: batch})

    for index in range(min(warmup_batches, full_batches)):
        run_batch(index)

    start = time.perf_counter()
    for index in range(full_batches):
        run_batch(index)
    elapsed = time.perf_counter() - start

    evaluated = full_batches * batch_size
    stats = compute_drop_last_stats(len(images), batch_size)
    return {
        "fps": round(evaluated / elapsed, 2) if elapsed > 0 else None,
        "speed_ms_per_image": round(elapsed * 1000 / evaluated, 3) if evaluated else None,
        "device": "cpu",
        **stats,
    }
