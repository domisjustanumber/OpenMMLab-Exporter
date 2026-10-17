"""Precision conversions for exported fp32 ONNX artifacts (host-side).

- fp16: float16 graph conversion keeping fp32 model I/O (like Ultralytics
  ``quantize=16``), with a topological re-sort because fp16 cast nodes can
  serialize after their consumers.
- int8: ONNX Runtime QDQ quantization calibrated on COCO val2017 (read from the
  shared ``../_coco_data/coco_val2017`` dataset root — nothing is downloaded).
"""

from __future__ import annotations

import json
import os
import re
import warnings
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


# onnxconverter-common emits one UserWarning per constant it clamps into the
# fp16-safe range, which floods the export log for models with many tiny
# conv/attention weights. These clamps are expected (values below ~1e-7 would
# otherwise underflow/denormalize), so they are counted and reported once.
_CLAMP_WARNING = re.compile(r"the float32 number .* will be truncated to .*")


def _convert_float_to_float16(model: onnx.ModelProto) -> onnx.ModelProto:
    """``convert_float_to_float16`` with clamp warnings collapsed to one line."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.filterwarnings(
            "always",
            message=_CLAMP_WARNING.pattern,
            category=UserWarning,
            module=r"onnxconverter_common\.float16",
        )
        converted = convert_float_to_float16(model, keep_io_types=True)
    clamped = 0
    for warning in caught:
        if _CLAMP_WARNING.fullmatch(str(warning.message)):
            clamped += 1
        else:  # keep unrelated converter warnings visible
            warnings.warn_explicit(
                warning.message, warning.category, warning.filename, warning.lineno
            )
    if clamped:
        print(
            f"fp16 conversion clamped {clamped} constant value(s) into fp16's "
            "representable range (tiny magnitudes -> +/-1e-7, large -> +/-1e4)"
        )
    return converted


def _iter_graphs(graph: onnx.GraphProto):
    """Yield ``graph`` and every nested subgraph it contains."""
    stack = [graph]
    while stack:
        current = stack.pop()
        yield current
        for node in current.node:
            for attribute in node.attribute:
                if attribute.HasField("g"):
                    stack.append(attribute.g)
                stack.extend(attribute.graphs)


def _align_cast_output_types(graph: onnx.GraphProto) -> int:
    """Retarget pre-existing ``Cast`` nodes whose output value_info is now fp16.

    ``convert_float_to_float16`` rewrites every FLOAT value_info entry to
    FLOAT16, including the output of Cast nodes that the source graph already
    contained (mmdeploy detection graphs cast int64 range tensors to float).
    It does not update those nodes' ``to`` attribute, so shape inference (and
    ONNX Runtime) see a Cast that promises FLOAT while the graph declares its
    output FLOAT16. Trust the rewritten declaration and retarget the Cast.

    Returns the number of Cast attributes changed.
    """
    changed = 0
    for current in _iter_graphs(graph):
        declared = {
            value.name: value.type.tensor_type.elem_type
            for value in (*current.value_info, *current.input, *current.output)
        }
        for node in current.node:
            if node.op_type != "Cast":
                continue
            to = next((attr for attr in node.attribute if attr.name == "to"), None)
            if to is None or to.i != onnx.TensorProto.FLOAT:
                continue
            if any(
                declared.get(output) == onnx.TensorProto.FLOAT16
                for output in node.output
            ):
                to.i = onnx.TensorProto.FLOAT16
                changed += 1
    return changed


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
    converted = _convert_float_to_float16(model)
    _align_cast_output_types(converted.graph)
    _sort_graph_nodes(converted.graph)
    # full_check runs shape inference, which is what actually catches Cast
    # nodes whose `to` attribute contradicts the declared output type.
    onnx.checker.check_model(converted, full_check=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    onnx.save(converted, str(tmp_path))
    os.replace(tmp_path, out_path)
    print(f"wrote fp16 onnx: {out_path}")
    return out_path


# ---------------------------------------------------------------------------
# int8 (QDQ, calibrated on COCO val2017)
# ---------------------------------------------------------------------------


def _image_id_from_name(name: str) -> int | None:
    """COCO val2017 filenames are zero-padded 12-digit image ids (``000000123456.jpg``)."""
    stem = Path(name).stem
    return int(stem) if stem.isdigit() else None


def person_image_ids(coco_cache: Path) -> set[int]:
    """Image ids in COCO val2017 that contain at least one ``person`` annotation."""
    ann_path = Path(coco_cache) / "coco" / "annotations" / "instances_val2017.json"
    if not ann_path.is_file():
        raise FileNotFoundError(
            f"person-only calibration needs COCO instances annotations: {ann_path}"
        )
    doc = json.loads(ann_path.read_text(encoding="utf-8"))
    person_cat_ids = {
        int(cat["id"]) for cat in doc.get("categories", []) if cat.get("name") == "person"
    }
    if not person_cat_ids:
        raise ValueError(f"no 'person' category in {ann_path}")
    return {
        int(ann["image_id"])
        for ann in doc.get("annotations", [])
        if int(ann.get("category_id", -1)) in person_cat_ids
    }


def calib_image_paths(
    coco_cache: Path, count: int, *, person_only: bool = False
) -> list[Path]:
    """Deterministic evenly-strided subset of COCO val2017 images.

    With ``person_only`` the candidate pool is restricted to images that contain
    at least one ``person`` annotation (filtered via ``instances_val2017.json``),
    biasing the INT8 activation ranges toward person-scene statistics. The stride
    is applied *after* filtering so the subset stays evenly spread.
    """
    val_dir = Path(coco_cache) / "coco" / "images" / "val2017"
    if not val_dir.is_dir():
        raise FileNotFoundError(f"COCO val2017 images not found: {val_dir}")
    images = sorted(val_dir.glob("*.jpg"))
    if not images:
        raise FileNotFoundError(f"no .jpg images in {val_dir}")
    if person_only:
        ids = person_image_ids(coco_cache)
        images = [p for p in images if _image_id_from_name(p.name) in ids]
        if not images:
            raise FileNotFoundError(
                f"person-only calibration matched no images in {val_dir} "
                "(check the COCO instances annotations)"
            )
    if len(images) <= count:
        return images
    step = (len(images) - 1) / (count - 1) if count > 1 else 0
    indices = [round(i * step) for i in range(count)]
    return [images[i] for i in indices]


class CocoCalibDataReader:
    """onnxruntime CalibrationDataReader over preprocessed COCO val2017 images.

    Only complete batches are emitted: the calibrated artifact has a static
    batch dimension, so a trailing partial batch would be rejected by ONNX
    Runtime during calibration.
    """

    def __init__(self, stacked: np.ndarray, input_name: str, batch_size: int = 1):
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        self._batches = [
            {input_name: stacked[offset:offset + batch_size]}
            for offset in range(0, len(stacked) - batch_size + 1, batch_size)
        ]
        if not self._batches:
            raise ValueError(
                f"need at least one full batch: {len(stacked)} image(s) "
                f"for batch size {batch_size}"
            )
        self._index = 0

    def get_next(self):
        if self._index >= len(self._batches):
            return None
        batch = self._batches[self._index]
        self._index += 1
        return batch


def _graph_input(fp32_path: Path) -> tuple[str, int]:
    """Non-initializer graph input name and its static batch size (1 if dynamic)."""
    model = onnx.load(str(fp32_path))
    initializers = {init.name for init in model.graph.initializer}
    for value in model.graph.input:
        if value.name in initializers:
            continue
        dims = value.type.tensor_type.shape.dim
        batch = int(dims[0].dim_value) if dims and dims[0].dim_value > 0 else 1
        return value.name, batch
    raise ValueError(f"no non-initializer graph input in {fp32_path}")


def export_int8(
    fp32_path: Path,
    out_path: Path,
    *,
    identity: models.RtmModelIdentity,
    coco_cache: Path,
    calib_image_count: int = 500,
    calib_person_only: bool = False,
) -> Path:
    """QDQ-quantize an fp32 ONNX using COCO val2017 calibration images."""
    from onnxruntime.quantization import (
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )

    input_name, batch_size = _graph_input(fp32_path)
    prep = load_preprocessing(models.pipeline_json_path(fp32_path), identity)
    images = calib_image_paths(coco_cache, calib_image_count, person_only=calib_person_only)
    scope = "person-only " if calib_person_only else ""
    print(
        f"int8 calibration: {len(images)} {scope}images at batch {batch_size} "
        f"from {coco_cache}"
    )
    if calib_person_only and not getattr(identity, "person_only", False):
        print(
            f"warning: person-only calibration for '{identity.model_id}', which is not a "
            "person-only model; accuracy for other classes may degrade"
        )
    stacked = preprocess_paths(images, prep)
    reader = CocoCalibDataReader(stacked, input_name, batch_size=batch_size)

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
