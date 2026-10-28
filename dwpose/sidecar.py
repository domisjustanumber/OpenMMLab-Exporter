"""The ``dwpose-wholebody133-ubody.yaml`` sidecar content (skellytracker vNEXT spec).

This module uses ASD-STE100 Simplified Technical English.

``build_sidecar`` returns plain data. It does not scan a directory and does not write a file. The
caller gives the list of valid artifacts: each entry has ``identity``, ``batch``, ``precision``,
``path`` and ``sha256``. The function reads the graph of each path with ``onnx`` to get the input
name, the data types and the output shapes.

The sidecar declares the shared contract of the family: input, batching, outputs, the pose block
(133 keypoints, SimCC decode) and the overlay block. It also lists every size, batch and precision
artifact, with the ``sha256`` of the file. The pipeline adds the top-level ``source`` (decision
0042). Pose decode is under ``pose.decode``; the sidecar has no top-level ``decode``. The writer is
the RTMW writer (decisions 0004 and 0019).

The pipeline does not call this writer while the sidecar spec of the family is pending (decision
0050): the adapter sets ``capabilities["sidecar"]`` to False.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import onnx

from . import preprocess
from .contract import OUTPUT_NAMES
from .identity import FAMILY, FAMILY_DISPLAY_NAME, KEYPOINT_COUNT, DwposeIdentity
from .keypoints import (
    WHOLEBODY133_EDGES,
    WHOLEBODY133_TRACKED_POINTS,
    edge_names,
    overlay_groups,
)

# The skellytracker spec revision this writer targets. "vNEXT" is the placeholder of the spec until
# skellytracker releases the revision. Change it here and in the other adapters together.
SCHEMA_VERSION = "vNEXT"

BODY_COLOR = [0, 200, 83]
LEFT_HAND_COLOR = [0, 130, 200]
RIGHT_HAND_COLOR = [255, 82, 82]
KEYPOINT_COLOR = [0, 183, 235]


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
    dims: list[int] = []
    for dim in value_info.type.tensor_type.shape.dim:
        dims.append(dim.dim_value if dim.HasField("dim_value") else -1)
    return dims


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
            f"{path.name}: DWPose outputs {list(outputs)} are not the required SimCC layout "
            f"({' + '.join(OUTPUT_NAMES)}); re-export"
        )


def _input_block(contracts: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    first = next(iter(contracts.values()))
    return {
        "name": first["input_name"],
        "dtype": {precision: contract["input_dtype"] for precision, contract in sorted(contracts.items())},
        "layout": "NCHW",
        "color_format": preprocess.COLOR_FORMAT,
        "normalization": preprocess.NORMALIZATION,
        "resize": preprocess.resize_block(),
    }


def _output_blocks(contracts: Mapping[str, Mapping[str, Any]], names: Sequence[str]) -> list[dict[str, Any]]:
    # The SimCC bin counts scale with the input size, so the family contract has no `shape` and no
    # `rank`. `output_shapes` of a size has the real values.
    return [
        {
            "name": name,
            "dtype": {precision: c["outputs"][name]["dtype"] for precision, c in sorted(contracts.items())},
            "semantic": "simcc_y" if name.lower().endswith("y") else "simcc_x",
            "keypoint_axis": 1,
            "keypoint_count": KEYPOINT_COUNT,
        }
        for name in names
    ]


def _sizes_block(
    per_size: Mapping[str, Mapping[int, Mapping[str, Mapping[str, Any]]]],
    identities: Mapping[str, DwposeIdentity],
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
                    precision: {"filename": Path(entry["path"]).name, "sha256": entry["sha256"]}
                    for precision, entry in sorted(precisions.items())
                }
            }
            contract = _graph_contract(Path(precisions[sorted(precisions)[0]]["path"]))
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


def pose_block() -> dict[str, Any]:
    """The sidecar ``pose`` block: top-down single person, 133 points, SimCC decode."""
    return {
        "estimator_type": "top_down_single_person",
        "requires_object_detector": True,
        "landmark_schema": "COCO_WholeBody",
        "tracked_points": list(WHOLEBODY133_TRACKED_POINTS),
        "connections": [{"name": "wholebody", "edges": edge_names(WHOLEBODY133_EDGES)}],
        "decode": {"method": "simcc"},
    }


def overlay_block() -> dict[str, Any]:
    """The sidecar ``overlay`` block: the skeleton and the colored groups."""
    groups = overlay_groups()
    return {
        "skeleton": "wholebody",
        "keypoint_color": list(KEYPOINT_COLOR),
        "groups": {
            "body": {"connections": groups["body"], "connection_color": list(BODY_COLOR)},
            "left_hand": {"connections": groups["left_hand"], "connection_color": list(LEFT_HAND_COLOR)},
            "right_hand": {"connections": groups["right_hand"], "connection_color": list(RIGHT_HAND_COLOR)},
        },
    }


def build_sidecar(artifacts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Build the family sidecar from valid artifacts.

    Each entry of *artifacts* has ``identity``, ``batch``, ``precision``, ``path`` and ``sha256``.
    Raises :class:`SidecarError` when there are no artifacts, or when the graphs disagree.
    """
    if not artifacts:
        raise SidecarError(f"no artifacts for family '{FAMILY}'")
    identity_by_size = {entry["identity"].size_key: entry["identity"] for entry in artifacts}
    per_size: dict[str, dict[int, dict[str, Mapping[str, Any]]]] = {}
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
        per_size.setdefault(entry["identity"].size_key, {}).setdefault(int(entry["batch"]), {})[entry["precision"]] = entry
        contracts[entry["precision"]] = contract
    if len(input_names) != 1:
        raise SidecarError(f"family '{FAMILY}' artifacts disagree on the input name: {sorted(input_names)}")

    declared = list(next(iter(contracts.values()))["outputs"])
    return {
        "schema_version": SCHEMA_VERSION,
        "model_id": FAMILY,
        "display_name": FAMILY_DISPLAY_NAME,
        "role": ["pose_estimator"],
        "input": _input_block(contracts),
        "batching": {"batch_axis": 0},
        "outputs": _output_blocks(contracts, declared),
        "pose": pose_block(),
        "overlay": overlay_block(),
        "sizes": _sizes_block(per_size, identity_by_size, declared),
    }


__all__ = ["SCHEMA_VERSION", "SidecarError", "build_sidecar"]
