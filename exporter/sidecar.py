"""Family sidecar generation (skellytracker revised spec).

One YAML sidecar per model family, rewritten after every variant so
interrupted runs converge on a complete catalog:

- exports/detectors/object_detectors/rtmdet/rtmdet.yaml
- exports/detectors/keypoint_detectors/rtmw/wholebody/rtmw-wholebody.yaml

The sidecar declares the shared runtime contract (input, batching, outputs,
decode) plus a sizes map listing every exported size x batch x precision
artifact. Like the revised yolo26 sidecars, batch conversion is NOT part of
the contract: `batching` is just {"batch_axis": 0}.
"""

from __future__ import annotations

import os
from pathlib import Path

import onnx
import yaml

from exporter import models
from exporter.preprocess import load_preprocessing
from exporter.wholebody_schema import WHOLEBODY133_EDGES, WHOLEBODY133_TRACKED_POINTS

SCHEMA_VERSION = "v2024.09.1019"


class SidecarError(Exception):
    pass


# ---------------------------------------------------------------------------
# graph inspection
# ---------------------------------------------------------------------------

_DTYPE_NAMES = {
    onnx.TensorProto.FLOAT: "float32",
    onnx.TensorProto.FLOAT16: "float16",
    onnx.TensorProto.UINT8: "uint8",
    onnx.TensorProto.INT8: "int8",
    onnx.TensorProto.INT32: "int32",
    onnx.TensorProto.INT64: "int64",
    onnx.TensorProto.BOOL: "bool",
    onnx.TensorProto.DOUBLE: "float64",
}


def _dtype_name(elem_type: int) -> str:
    return _DTYPE_NAMES.get(elem_type, f"tensor_type_{elem_type}")


def _shape_list(value_info, batch_wildcard: bool = True) -> list:
    dims = []
    for dim in value_info.type.tensor_type.shape.dim:
        if dim.HasField("dim_value"):
            dims.append(dim.dim_value)
        elif dim.HasField("dim_param"):
            dims.append(-1 if batch_wildcard else str(dim.dim_param))
        else:
            dims.append(-1)
    return dims


def _graph_contract(path: Path) -> dict:
    """{input_name, output_names, input_dtype, input_shape, outputs: {name: {dtype, shape}}}."""
    model = onnx.load(str(path))
    graph = model.graph
    initializers = {init.name for init in graph.initializer}
    inputs = [v for v in graph.input if v.name not in initializers]
    if len(inputs) != 1:
        raise SidecarError(f"{path.name}: expected exactly 1 graph input, found {len(inputs)}")
    outputs = {v.name: v for v in graph.output}
    if not outputs:
        raise SidecarError(f"{path.name}: graph has no outputs")
    return {
        "input_name": inputs[0].name,
        "input_dtype": _dtype_name(inputs[0].type.tensor_type.elem_type),
        "input_shape": _shape_list(inputs[0]),
        "outputs": {
            name: {
                "dtype": _dtype_name(v.type.tensor_type.elem_type),
                "shape": _shape_list(v),
            }
            for name, v in outputs.items()
        },
    }


# ---------------------------------------------------------------------------
# sidecar builders
# ---------------------------------------------------------------------------


def _input_block(contracts: dict, prep, input_h: int, input_w: int) -> dict:
    dtype_map = {
        precision: contract["input_dtype"] for precision, contract in sorted(contracts.items())
    }
    block = {
        "name": next(iter(contracts.values()))["input_name"],
        "dtype": dtype_map,
        "layout": "NCHW",
        "shape": [-1, 3, input_h, input_w],
        "normalization": {
            "type": "mean_std",
            "mean": [round(v, 3) for v in prep.mean],
            "std": [round(v, 3) for v in prep.std],
            "bgr_to_rgb": prep.bgr_to_rgb,
            "scale_to_unit": False,
        },
        "resize": {
            "method": "letterbox",
            "preserve_aspect_ratio": prep.keep_ratio,
            "pad_value": int(prep.pad_value) if float(prep.pad_value).is_integer() else prep.pad_value,
            "interpolation": "linear" if prep.resize_interpolation == "bilinear" else prep.resize_interpolation,
        },
    }
    if any(dtype in ("uint8", "int8") for dtype in dtype_map.values()):
        block["normalization_by_precision"] = {
            precision: "none" for precision, dtype in dtype_map.items() if dtype in ("uint8", "int8")
        }
    return block


def _output_blocks(contracts: dict, role_label: str, input_h: int, input_w: int) -> list:
    output_names = list(next(iter(contracts.values()))["outputs"].keys())
    blocks = []
    for name in output_names:
        dtype_map = {
            precision: c["outputs"][name]["dtype"] for precision, c in sorted(contracts.items())
        }
        shape = list(next(iter(contracts.values()))["outputs"][name]["shape"])
        if shape:
            shape[0] = -1  # batch dim is always reported wild in the contract
        block = {"name": name, "dtype": dtype_map, "shape": shape, "rank": len(shape)}
        if role_label == models.ROLE_LABEL_DETECTION:
            if "label" in name.lower():
                block["semantic"] = "class_ids"
                block["class_id_base"] = 0
            else:
                block["semantic"] = "detections"
                block["fields"] = ["x1", "y1", "x2", "y2", "score"]
                block["box_format"] = "xyxy"
        else:
            block["semantic"] = "keypoint_logits"
            block["keypoint_axis"] = 1 if len(shape) == 3 else 2
            block["keypoint_count"] = models.WHOLEBODY_KEYPOINT_COUNT
            block["axis_semantic"] = "y" if "y" in name.lower() else "x"
        blocks.append(block)
    return blocks


def _sizes_block(
    family: str,
    per_size: dict,
) -> dict:
    sizes: dict = {}
    identity_by_size = {m.size_key: m for m in models.FAMILY_IDENTITIES[family]}
    for size_key, batches in sorted(per_size.items()):
        identity = identity_by_size[size_key]
        batch_artifacts: dict = {}
        output_shapes_by_batch: dict[str, dict] = {}
        for batch, precisions in sorted(batches.items()):
            batch_artifacts[str(batch)] = {
                "precision_artifacts": {
                    precision: {"filename": artifact.name}
                    for precision, artifact in sorted(precisions.items())
                }
            }
            first = next(iter(precisions.values()))
            contract = _graph_contract(first)
            output_shapes_by_batch[str(batch)] = {
                name: info["shape"] for name, info in contract["outputs"].items()
            }
        multi_batch = len(batch_artifacts) > 1
        for batch_key, group in batch_artifacts.items():
            if multi_batch:
                group["output_shapes"] = output_shapes_by_batch[batch_key]
        entry = {
            "input": {
                "shape": [-1, 3, identity.input_height, identity.input_width],
                "resize": {"target_size": [identity.input_height, identity.input_width]},
            },
            "onnx": {"batch_artifacts": batch_artifacts},
        }
        if family == models.FAMILY_RTMDET:
            if identity.person_only:
                entry["classes"] = ["person"]
            else:
                entry["classes_source"] = "coco"
        sizes[size_key] = entry
    return sizes


def _detector_decode(per_size: dict) -> dict:
    max_detections = None
    for batches in per_size.values():
        for precisions in batches.values():
            contract = _graph_contract(next(iter(precisions.values())))
            for info in contract["outputs"].values():
                shape = info["shape"]
                if len(shape) == 3 and shape[2] == 5 and max_detections is None:
                    max_detections = shape[1]
    return {
        "box_format": "xyxy",
        "class_id_base": 0,
        "person_class_id": 0,
        "score_field": "score",
        "class_field": "class_ids",
        "max_detections": max_detections,
        "may_include_non_person_classes": True,
        "requires_nms": True,
        "confidence_threshold_default": 0.7,
    }


def _pose_block() -> dict:
    body_edges = [edge for edge in WHOLEBODY133_EDGES if max(edge) <= 22]
    face_edges = [edge for edge in WHOLEBODY133_EDGES if 23 <= min(edge) and max(edge) <= 90]
    hand_edges = [edge for edge in WHOLEBODY133_EDGES if min(edge) >= 91]
    return {
        "estimator_type": "top_down",
        "requires_object_detector": True,
        "landmark_schema": "HalpeWholeBody133",
        "tracked_points": list(WHOLEBODY133_TRACKED_POINTS),
        "connections": [
            {"name": "body", "edges": body_edges},
            {"name": "face", "edges": face_edges},
            {"name": "hands", "edges": hand_edges},
        ],
        "decode": {"method": "coordinate"},
    }


def _overlay_block() -> dict:
    return {
        "skeleton": "wholebody",
        "keypoint_color": [0, 183, 235],
        "groups": {
            "body": {"connection_color": [0, 200, 83]},
            "face": {"connection_color": [255, 205, 86]},
            "left_hand": {"connection_color": [0, 130, 200]},
            "right_hand": {"connection_color": [255, 82, 82]},
        },
    }


def build_sidecar(family: str, exports_root: Path = models.EXPORTS_ROOT) -> dict:
    artifacts = models.find_family_artifacts(family, exports_root)
    if not artifacts:
        raise SidecarError(f"no artifacts found for family '{family}' under {exports_root}")

    role_label = models.FAMILY_IDENTITIES[family][0].role_label
    identity_by_size = {m.size_key: m for m in models.FAMILY_IDENTITIES[family]}

    per_size: dict[str, dict[int, dict[str, Path]]] = {}
    contracts: dict[str, dict] = {}
    input_names: set[str] = set()
    output_names: set[str] | None = None
    for path, identity, batch, precision in artifacts:
        contract = _graph_contract(path)
        input_names.add(contract["input_name"])
        names = tuple(sorted(contract["outputs"].keys()))
        if output_names is None:
            output_names = set(names)
        elif output_names != set(names):
            raise SidecarError(
                f"{path.name}: output names {names} do not match family contract {sorted(output_names)}"
            )
        per_size.setdefault(identity.size_key, {}).setdefault(batch, {})[precision] = path
        contracts[precision] = contract

    if len(input_names) != 1:
        raise SidecarError(f"family '{family}' artifacts disagree on input name: {sorted(input_names)}")

    first_path, first_identity, _, _ = artifacts[0]
    prep = load_preprocessing(models.pipeline_json_path(first_path), first_identity)

    payload: dict = {
        "schema_version": SCHEMA_VERSION,
        "model_id": "rtmdet" if family == models.FAMILY_RTMDET else "rtmw-wholebody",
        "display_name": "RTMDet" if family == models.FAMILY_RTMDET else "RTMW WholeBody",
        "role": [models.ROLE_OBJECT_DETECTOR] if family == models.FAMILY_RTMDET else [models.ROLE_POSE_ESTIMATOR],
        "input": _input_block(contracts, prep, first_identity.input_height, first_identity.input_width),
        "batching": {"batch_axis": 0},
        "outputs": _output_blocks(contracts, role_label, first_identity.input_height, first_identity.input_width),
        "decode": (
            _detector_decode(per_size)
            if family == models.FAMILY_RTMDET
            else {"method": "simcc", "keypoint_count": models.WHOLEBODY_KEYPOINT_COUNT}
        ),
    }
    if family == models.FAMILY_RTMW:
        payload["pose"] = _pose_block()
        payload["overlay"] = _overlay_block()
    payload["sizes"] = _sizes_block(family, per_size)
    return payload


def write_sidecar(family: str, exports_root: Path = models.EXPORTS_ROOT) -> Path:
    payload = build_sidecar(family, exports_root)
    path = models.sidecar_path(family, exports_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(
        yaml.safe_dump(payload, explicit_start=True, sort_keys=False, width=120),
        encoding="utf-8",
    )
    os.replace(tmp_path, path)
    print(f"wrote sidecar: {path}")
    return path


def write_all_sidecars(exports_root: Path = models.EXPORTS_ROOT) -> list[Path]:
    written = []
    for family in models.FAMILIES:
        if not models.family_dir(family, exports_root).is_dir():
            continue
        try:
            written.append(write_sidecar(family, exports_root))
        except SidecarError as exc:
            print(f"skipping sidecar for {family}: {exc}")
    return written
