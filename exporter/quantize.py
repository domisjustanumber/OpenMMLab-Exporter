"""Precision conversions for exported fp32 ONNX artifacts (host-side).

- fp16: float16 graph conversion keeping fp32 model I/O (like Ultralytics
  ``quantize=16``), with a topological re-sort because fp16 cast nodes can
  serialize after their consumers.
- int8: ONNX Runtime QDQ quantization calibrated on COCO val2017 (reused from
  the sibling Ultralytics-Exporter cache — nothing is downloaded).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import onnx

from exporter import models
from exporter.preprocess import load_preprocessing, preprocess_paths

try:
    from onnxconverter_common.float16 import convert_float_to_float16
except ImportError:  # pragma: no cover - dependency is declared in pyproject
    convert_float_to_float16 = None


# ---------------------------------------------------------------------------
# fp16
# ---------------------------------------------------------------------------


def _sort_graph_nodes(graph: onnx.GraphProto) -> None:
    """In-place Kahn topological sort of graph.node (preserves initializer order)."""
    producers: dict[str, int] = {}
    for index, node in enumerate(graph.node):
        for output in node.output:
            producers[output] = index
    initializers = {init.name for init in graph.initializer}
    graph_inputs = {value.name for value in graph.input}
    nodes = list(graph.node)
    edges: dict[int, set[int]] = {i: set() for i in range(len(nodes))}
    indegree: dict[int, int] = {i: 0 for i in range(len(nodes))}
    for index, node in enumerate(nodes):
        for input_name in node.input:
            if input_name in initializers or input_name in graph_inputs:
                continue
            producer = producers.get(input_name)
            if producer is not None and producer != index and index not in edges[producer]:
                edges[producer].add(index)
                indegree[index] += 1
    ready = [i for i in range(len(nodes)) if indegree[i] == 0]
    ordered: list[int] = []
    while ready:
        current = ready.pop(0)
        ordered.append(current)
        for consumer in sorted(edges[current]):
            indegree[consumer] -= 1
            if indegree[consumer] == 0:
                ready.append(consumer)
    if len(ordered) != len(nodes):
        raise ValueError("graph has a cycle; cannot topologically sort")
    del graph.node[:]
    for index in ordered:
        graph.node.add().CopyFrom(nodes[index])


def export_fp16(fp32_path: Path, out_path: Path) -> Path:
    """Convert an fp32 ONNX graph to fp16, keeping fp32 model I/O boundaries."""
    if convert_float_to_float16 is None:
        raise RuntimeError("onnxconverter-common is required for fp16 export")
    model = onnx.load(str(fp32_path))
    converted = convert_float_to_float16(model, keep_io_types=True)
    _sort_graph_nodes(converted.graph)
    onnx.checker.check_model(converted)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    onnx.save(converted, str(tmp_path))
    os.replace(tmp_path, out_path)
    print(f"wrote fp16 onnx: {out_path}")
    return out_path


# ---------------------------------------------------------------------------
# int8 (QDQ, calibrated on COCO val2017)
# ---------------------------------------------------------------------------


def calib_image_paths(coco_cache: Path, count: int) -> list[Path]:
    """Deterministic evenly-strided subset of COCO val2017 images."""
    val_dir = Path(coco_cache) / "coco" / "images" / "val2017"
    if not val_dir.is_dir():
        raise FileNotFoundError(f"COCO val2017 images not found: {val_dir}")
    images = sorted(val_dir.glob("*.jpg"))
    if not images:
        raise FileNotFoundError(f"no .jpg images in {val_dir}")
    if len(images) <= count:
        return images
    step = (len(images) - 1) / (count - 1) if count > 1 else 0
    indices = [round(i * step) for i in range(count)]
    return [images[i] for i in indices]


class CocoCalibDataReader:
    """onnxruntime CalibrationDataReader over preprocessed COCO val2017 images."""

    def __init__(self, stacked: np.ndarray, input_name: str, batch_size: int = 1):
        self._batches = [
            {input_name: stacked[offset:offset + batch_size]}
            for offset in range(0, len(stacked), batch_size)
        ]
        self._index = 0

    def get_next(self):
        if self._index >= len(self._batches):
            return None
        batch = self._batches[self._index]
        self._index += 1
        return batch


def _graph_input_name(fp32_path: Path) -> str:
    model = onnx.load(str(fp32_path))
    initializers = {init.name for init in model.graph.initializer}
    for value in model.graph.input:
        if value.name not in initializers:
            return value.name
    raise ValueError(f"no non-initializer graph input in {fp32_path}")


def export_int8(
    fp32_path: Path,
    out_path: Path,
    *,
    identity: models.RtmModelIdentity,
    coco_cache: Path,
    calib_image_count: int = 500,
) -> Path:
    """QDQ-quantize an fp32 ONNX using COCO val2017 calibration images."""
    from onnxruntime.quantization import (
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )

    input_name = _graph_input_name(fp32_path)
    prep = load_preprocessing(models.pipeline_json_path(fp32_path), identity)
    images = calib_image_paths(coco_cache, calib_image_count)
    print(f"int8 calibration: {len(images)} images from {coco_cache}")
    stacked = preprocess_paths(images, prep)
    reader = CocoCalibDataReader(stacked, input_name)

    # QDQ per-channel quantization emits DequantizeLinear with an `axis`
    # attribute, which requires ONNX opset >= 13 (mmdeploy exports opset 11).
    # Upgrade the graph when needed; fall back to per-tensor weights if the
    # conversion fails.
    quantize_input = str(fp32_path)
    per_channel = True
    tmp_upgrade = out_path.with_suffix(out_path.suffix + ".opset13.tmp")
    try:
        model = onnx.load(str(fp32_path))
        main_opset = next((o.version for o in model.opset_import if o.domain in ("", "ai.onnx")), 11)
        if main_opset < 13:
            from onnx import version_converter

            upgraded = version_converter.convert_version(model, 13)
            onnx.save(upgraded, str(tmp_upgrade))
            quantize_input = str(tmp_upgrade)
            print(f"upgraded model opset {main_opset} -> 13 for QDQ quantization")
    except Exception as exc:
        print(f"opset upgrade failed ({exc}); using per-tensor weight quantization")
        per_channel = False
        quantize_input = str(fp32_path)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    quantize_static(
        quantize_input,
        str(tmp_path),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        per_channel=per_channel,
        calibrate_method=CalibrationMethod.MinMax,
    )
    onnx.checker.check_model(str(tmp_path))
    os.replace(tmp_path, out_path)
    tmp_upgrade.unlink(missing_ok=True)
    print(f"wrote int8 onnx: {out_path}")
    return out_path
