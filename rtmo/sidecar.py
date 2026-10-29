"""The ``rtmo-coco17-body7.yaml`` sidecar content (skellytracker vNEXT spec, decision 0020).

This module uses ASD-STE100 Simplified Technical English.

``build_sidecar`` returns plain data. It does not scan a directory and does not write a file. The
caller gives the list of valid artifacts: each entry has ``identity``, ``batch``, ``precision``,
``path`` and ``sha256``. The function reads the graph of each path with ``onnx`` to get the input
name, the data types and the output shapes.

The sidecar declares a bottom-up one-stage model: roles ``object_detector`` and ``pose_estimator``,
the full-frame ``fit`` resize, raw BGR input, the in-graph NMS (``decode.selection: none``) and
the ``dets`` and ``keypoints`` outputs. The row axis ``Q`` is dynamic, so the sidecar declares no
``max_detections`` (decision 0020). A masked row of the NMS tail has score 0 (decision 0060), so the
score threshold of the decode removes it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import onnx

from . import preprocess
from .contract import DETECTION_FIELDS, OUTPUT_NAMES
from .identity import FAMILY, FAMILY_DISPLAY_NAME, SCORE_THRESHOLD, RtmoIdentity
from .keypoints import COCO17_EDGES, COCO17_TRACKED_POINTS, KEYPOINT_COUNT, LANDMARK_SCHEMA

# The skellytracker spec revision this writer targets. "vNEXT" is the placeholder of the spec until
# skellytracker releases the revision. Change it here and in the other family writers together.
SCHEMA_VERSION = "vNEXT"

ROLES = ["object_detector", "pose_estimator"]


class SidecarError(Exception):
    """The artifacts do not make a valid sidecar."""


_DTYPE_NAMES = {
    onnx.TensorProto.FLOAT: "float32",
    onnx.TensorProto.FLOAT16: "float16",
    onnx.TensorProto.UINT8: "uint8",
    onnx.TensorProto.INT32: "int32",
    onnx.TensorProto.INT64: "int64",
    onnx.TensorProto.BOOL: "bool",
    onnx.TensorProto.DOUBLE: "float64",
}


def _dtype_name(elem_type: int) -> str:
    return _DTYPE_NAMES.get(elem_type, f"tensor_type_{elem_type}")


def _shape_list(value_info: Any) -> list[int]:
    """The shape with ``-1`` for a dynamic dimension."""
    return [dim.dim_value if dim.HasField("dim_value") else -1 for dim in value_info.type.tensor_type.shape.dim]


def _graph_contract(path: Path) -> dict[str, Any]:
    """Read ``input_name``, ``input_dtype`` and the dtype and shape of each output."""
    graph = onnx.load(str(path), load_external_data=False).graph
    initializers = {initializer.name for initializer in graph.initializer}
    inputs = [value for value in graph.input if value.name not in initializers]
    if len(inputs) != 1:
        raise SidecarError(f"{path.name}: expected exactly 1 graph input, found {len(inputs)}")
    if not graph.output:
        raise SidecarError(f"{path.name}: graph has no outputs")
    return {
        "input_name": inputs[0].name,
        "input_dtype": _dtype_name(inputs[0].type.tensor_type.elem_type),
        "outputs": {
            value.name: {
                "dtype": _dtype_name(value.type.tensor_type.elem_type),
                "shape": _shape_list(value),
            }
            for value in graph.output
        },
    }


def _check_outputs(path: Path, outputs: Mapping[str, Any]) -> None:
    if set(outputs) != set(OUTPUT_NAMES):
        raise SidecarError(
            f"{path.name}: RTMO outputs {list(outputs)} are not the required "
            "bottom-up layout (dets + keypoints); re-export"
        )
    dets_shape = outputs["dets"]["shape"]
    keypoints_shape = outputs["keypoints"]["shape"]
    if len(dets_shape) != 3 or dets_shape[-1] not in (len(DETECTION_FIELDS), -1):
        raise SidecarError(f"{path.name}: RTMO dets must have shape [batch, rows, 5], found {dets_shape}")
    if len(keypoints_shape) != 4 or keypoints_shape[-2] not in (KEYPOINT_COUNT, -1) or keypoints_shape[-1] != 3:
        raise SidecarError(
            f"{path.name}: RTMO keypoints must have shape [batch, rows, {KEYPOINT_COUNT}, 3], found {keypoints_shape}"
        )


def _input_block(contracts: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    first = next(iter(contracts.values()))
    return {
        "name": first["input_name"],
        "dtype": {precision: contract["input_dtype"] for precision, contract in sorted(contracts.items())},
        "layout": "NCHW",
        "color_format": preprocess.COLOR_FORMAT,
        "normalization": preprocess.NORMALIZATION,
        "resize": dict(preprocess.RESIZE),
    }


def _output_blocks(contracts: Mapping[str, Mapping[str, Any]], names: Sequence[str]) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    for name in names:
        dtype_map = {precision: c["outputs"][name]["dtype"] for precision, c in sorted(contracts.items())}
        if name == "dets":
            blocks.append(
                {
                    "name": name,
                    "dtype": dtype_map,
                    "shape": [-1, -1, len(DETECTION_FIELDS)],
                    "rank": 3,
                    "semantic": "detections",
                    "fields": list(DETECTION_FIELDS),
                }
            )
        elif name == "keypoints":
            blocks.append(
                {
                    "name": name,
                    "dtype": dtype_map,
                    "shape": [-1, -1, KEYPOINT_COUNT, 3],
                    "rank": 4,
                    "semantic": "poses",
                    "keypoint_axis": 2,
                    "keypoint_count": KEYPOINT_COUNT,
                }
            )
        else:
            raise SidecarError(f"unexpected RTMO output {name!r}")
    return blocks


def decode_params() -> dict[str, Any]:
    """The sidecar ``decode`` block. The NMS is in the graph, so the rows are final candidates.

    A masked row (another batch item, the pad row) has score 0 (decision 0060). The default threshold
    removes it.
    """
    return {
        "selection": "none",
        "box_format": "xyxy",
        "box_scale": "pixel",
        "score_field": "score",
        "is_person_only": True,
        "confidence_threshold_default": SCORE_THRESHOLD,
        "clamp_boxes": True,
    }


def pose_block() -> dict[str, Any]:
    return {
        "estimator_type": "bottom_up",
        "requires_object_detector": False,
        "landmark_schema": LANDMARK_SCHEMA,
        "tracked_points": list(COCO17_TRACKED_POINTS),
        "connections": [{"name": "coco", "edges": [list(edge) for edge in COCO17_EDGES]}],
        "decode": {"method": "coordinate", "coordinate_scale": "pixel"},
    }


def overlay_block() -> dict[str, Any]:
    return {"skeleton": "coco", "groups": {"body": {"connection_color": [0, 200, 83]}}}


def _sizes_block(
    per_size: Mapping[str, Mapping[int, Mapping[str, Path]]],
    identities: Mapping[str, RtmoIdentity],
    names: Sequence[str],
) -> dict[str, Any]:
    sizes: dict[str, Any] = {}
    for size_key, batches in sorted(per_size.items()):
        identity = identities[size_key]
        batch_artifacts: dict[str, Any] = {}
        shapes_by_batch: dict[str, list[list[int]]] = {}
        for batch, precisions in sorted(batches.items()):
            batch_artifacts[str(batch)] = {
                "precision_artifacts": {
                    precision: {"filename": artifact.name} for precision, artifact in sorted(precisions.items())
                }
            }
            contract = _graph_contract(precisions[sorted(precisions)[0]])
            shapes_by_batch[str(batch)] = [list(contract["outputs"][name]["shape"]) for name in names]
        if len(batch_artifacts) > 1:
            for batch_key, group in batch_artifacts.items():
                group["output_shapes"] = shapes_by_batch[batch_key]
        sizes[size_key] = {
            "input": {
                "shape": [-1, 3, identity.input_height, identity.input_width],
                "resize": {"target_size": [identity.input_height, identity.input_width]},
            },
            "onnx": {"batch_artifacts": batch_artifacts},
        }
    return sizes


def build_sidecar(artifacts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Build the family sidecar from valid artifacts.

    Each entry of *artifacts* has ``identity``, ``batch``, ``precision``, ``path`` and ``sha256``.
    Raises :class:`SidecarError` when there are no artifacts, or when the graphs disagree.
    """
    if not artifacts:
        raise SidecarError(f"no artifacts for family '{FAMILY}'")
    identity_by_size = {entry["identity"].size_key: entry["identity"] for entry in artifacts}
    per_size: dict[str, dict[int, dict[str, Path]]] = {}
    contracts: dict[str, dict[str, Any]] = {}
    input_names: set[str] = set()
    output_names: set[str] | None = None
    for entry in sorted(artifacts, key=lambda item: (item["identity"].size_key, item["batch"], item["precision"])):
        path = Path(entry["path"])
        contract = _graph_contract(path)
        _check_outputs(path, contract["outputs"])
        input_names.add(contract["input_name"])
        names = set(contract["outputs"])
        if output_names is None:
            output_names = names
        elif output_names != names:
            raise SidecarError(f"{path.name}: output names {sorted(names)} do not match {sorted(output_names)}")
        per_size.setdefault(entry["identity"].size_key, {}).setdefault(int(entry["batch"]), {})[entry["precision"]] = path
        contracts[entry["precision"]] = contract
    if len(input_names) != 1:
        raise SidecarError(f"family '{FAMILY}' artifacts disagree on the input name: {sorted(input_names)}")

    declared = list(next(iter(contracts.values()))["outputs"])
    return {
        "schema_version": SCHEMA_VERSION,
        "model_id": FAMILY,
        "display_name": FAMILY_DISPLAY_NAME,
        "role": list(ROLES),
        "input": _input_block(contracts),
        "batching": {"batch_axis": 0},
        "outputs": _output_blocks(contracts, declared),
        "decode": decode_params(),
        "pose": pose_block(),
        "overlay": overlay_block(),
        "sizes": _sizes_block(per_size, identity_by_size, declared),
    }


__all__ = ["ROLES", "SCHEMA_VERSION", "SidecarError", "build_sidecar", "decode_params", "overlay_block", "pose_block"]
