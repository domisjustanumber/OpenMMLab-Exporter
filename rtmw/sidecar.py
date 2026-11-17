"""The ``rtmw-wholebody133.yaml`` sidecar content (sidecar spec 2.0.0).

This module uses ASD-STE100 Simplified Technical English.

The spec is ``specs/model-sidecar/`` of the skellytracker checkout. It is normative.

``build_sidecar`` returns plain data. It does not scan a directory and does not write a file. The
pipeline gives the valid artifacts of the published batch (``pipeline.family.SidecarArtifact``):
each entry has ``identity``, ``batch``, ``precision``, ``path``, ``sha256`` and ``output_shapes``.
The function reads the graph of each path with ``onnx`` to get the input name and the data types.

The function returns the document without ``schema_version``, ``source`` and ``batching``. The
pipeline adds these three keys (``pipeline.sidecar``). The top-level keys are ``model_id``,
``display_name``, ``role``, ``license``, ``input``, ``outputs``, ``keypoint`` and ``sizes``, in this
order. ``license`` is the constant of ``license.py`` (skellytracker ADR-SE3Y, ADR-EC75). The
sidecar has no ``object`` block: the decode is ``keypoint.decode``.

The names follow the sidecar vocabulary of skellytracker ADR-88WQ (role ``keypoint_detector``, the
``keypoint`` block, ``point_names``, ``skeletons`` and ``keypoint.overlay.parts``), ADR-GKD1 (no
``requires_object_detector``: ``estimator_type`` says that the model needs a crop) and ADR-G3FA
(``input.resize.method: affine_crop``).

The ``model_id`` is ``rtmw-wholebody133`` (decision 0039). The values follow the upstream mmpose
v1.3.2 test pipeline (decisions 0004 and 0019):

- ``input``: RGB, ``normalization: imagenet``, ``affine_crop`` with expand ratio 1.25, the aspect
  fix and pad value 0.
- ``outputs``: ``simcc_x`` and ``simcc_y``, 133 keypoints on axis 1. They have no family ``shape``,
  because the bin counts change with the input size.
- ``keypoint``: ``estimator_type: top_down`` (skellytracker ADR-KY2J), ``geometry: 2d``, the 133
  COCO-WholeBody names inline in ``point_names``, one skeleton ``wholebody`` and
  ``decode.method: simcc``. There is no visibility field (decision 0041).
- ``keypoint.overlay``: the skeleton ``wholebody`` and four parts with explicit edge lists: ``body``,
  ``face``, ``left_hand`` and ``right_hand`` (ADR-DQ8A).
- ``sizes.<size>.score_map``: the fitted logistic score map of each size (``score_map.py``; the
  proposed section ``post.keypoint.score_map``, ADR-557Y).

The host normalizer of this package has the name ``imagenet_rgb``. Only this module maps it to the
spec value ``imagenet``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import onnx

from . import preprocess
from .contract import OUTPUT_NAMES
from .identity import FAMILY, FAMILY_DISPLAY_NAME, KEYPOINT_COUNT, SIDECAR_FILENAME
from .keypoints import WHOLEBODY133_EDGES, WHOLEBODY133_TRACKED_POINTS, edge_names, overlay_groups
from .license import license_block
from .score_map import score_map_block

PRECISION_ORDER = ("fp32", "fp16")
"""The order of the precision keys in ``input.dtype``, ``outputs[].dtype`` and ``precision_artifacts``."""

SKELETON_NAME = "wholebody"
"""The name of the one ``keypoint.skeletons`` entry. ``keypoint.overlay.skeleton`` names it."""

CROP_PAD_VALUE = 0
"""``crop_policy.pad_value``. mmpose 1.3.2 ``TopdownAffine`` calls ``cv2.warpAffine`` with the
default border (constant 0): ``mmpose/datasets/transforms/topdown_transforms.py:117-118``."""

# The spec ``imagenet`` statistics in R, G, B order (pre/normalization.md, Behaviour).
_SPEC_IMAGENET_MEAN = (123.675, 116.28, 103.53)
_SPEC_IMAGENET_STD = (58.395, 57.12, 57.375)

BODY_COLOR = [0, 200, 83]
FACE_COLOR = [255, 255, 255]  # the color of the face points in mmpose v1.3.2 coco_wholebody.py keypoint_info
LEFT_HAND_COLOR = [0, 130, 200]
RIGHT_HAND_COLOR = [255, 82, 82]
KEYPOINT_COLOR = [0, 183, 235]


class SidecarError(ValueError):
    """The artifacts do not make a valid sidecar."""


# The element types that the spec allows for input.dtype (V-common.input-2, skellytracker ADR-XH1J).
# int8 is not an input dtype: the pixels 128 to 255 do not fit in int8.
_INPUT_DTYPE_NAMES = {
    onnx.TensorProto.FLOAT: "float32",
    onnx.TensorProto.FLOAT16: "float16",
    onnx.TensorProto.UINT8: "uint8",
}

# The element types that the spec allows for outputs[].dtype (V-common.outputs-2).
_OUTPUT_DTYPE_NAMES = {**_INPUT_DTYPE_NAMES, onnx.TensorProto.INT8: "int8"}


def _dtype_name(path: Path, what: str, elem_type: int, names: Mapping[int, str], rule: str) -> str:
    name = names.get(elem_type)
    if name is None:
        allowed = ", ".join(names.values())
        raise SidecarError(f"{path.name}: {what} has the element type "
                           f"{onnx.TensorProto.DataType.Name(elem_type)}, which the spec does not allow "
                           f"({rule} allows {allowed})")
    return name


def _graph_contract(path: Path) -> dict[str, Any]:
    """Read the input name, the input dtype and the output dtypes of one graph."""
    graph = onnx.load(str(path), load_external_data=False).graph
    initializers = {initializer.name for initializer in graph.initializer}
    inputs = [value for value in graph.input if value.name not in initializers]
    if len(inputs) != 1:
        raise SidecarError(f"{path.name}: expected exactly 1 graph input, found {len(inputs)}")
    names = [value.name for value in graph.output]
    if names != list(OUTPUT_NAMES):
        # The order matters: onnx.output_shapes follows the graph output order.
        raise SidecarError(f"{path.name}: RTMW outputs {names} are not the required SimCC layout "
                           f"({' + '.join(OUTPUT_NAMES)}); re-export")
    return {
        "input_name": inputs[0].name,
        "input_dtype": _dtype_name(path, f"input {inputs[0].name!r}", inputs[0].type.tensor_type.elem_type,
                                   _INPUT_DTYPE_NAMES, "V-common.input-2"),
        "output_dtypes": {
            value.name: _dtype_name(path, f"output {value.name!r}", value.type.tensor_type.elem_type,
                                    _OUTPUT_DTYPE_NAMES, "V-common.outputs-2")
            for value in graph.output
        },
    }


def spec_normalization() -> str:
    """Return the spec ``input.normalization`` value of the host normalizer: ``imagenet``.

    Raise :class:`SidecarError` when the host constants are not the spec ``imagenet`` mode with
    ``color_format: rgb``.
    """
    if (preprocess.NORMALIZATION, preprocess.COLOR_FORMAT) != ("imagenet_rgb", "rgb"):
        raise SidecarError(f"no spec normalization for {preprocess.NORMALIZATION!r} with color format "
                           f"{preprocess.COLOR_FORMAT!r}")
    if (tuple(preprocess.IMAGENET_RGB_MEAN), tuple(preprocess.IMAGENET_RGB_STD)) != (
            _SPEC_IMAGENET_MEAN, _SPEC_IMAGENET_STD):
        raise SidecarError("the host ImageNet statistics are not the spec imagenet statistics")
    return "imagenet"


def resize_block() -> dict[str, Any]:
    """The family ``input.resize`` block. It has no ``target_size``: each size has its own."""
    block = preprocess.resize_block()
    # V-pre.resize.affine_crop-3: no pad_value, pad_position or rounding at the resize level.
    block["crop_policy"] = {**block["crop_policy"], "pad_value": CROP_PAD_VALUE}
    return block


def _input_block(contracts: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    first = contracts[next(iter(contracts))]
    return {
        "name": first["input_name"],
        "dtype": {precision: contract["input_dtype"] for precision, contract in contracts.items()},
        "color_format": preprocess.COLOR_FORMAT,
        "normalization": spec_normalization(),
        "resize": resize_block(),
    }


def _output_blocks(contracts: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    # The SimCC bin counts scale with the input size, so the family contract has no `shape`.
    # `sizes.<size>.onnx.output_shapes` has the real values.
    return [
        {
            "name": name,
            "dtype": {precision: contract["output_dtypes"][name] for precision, contract in contracts.items()},
            "semantic": name,  # the graph output names are the semantics simcc_x and simcc_y
            "keypoint_axis": 1,
            "keypoint_count": KEYPOINT_COUNT,  # V-post.keypoint.schema-8: equals len(keypoint.point_names)
        }
        for name in OUTPUT_NAMES
    ]


def overlay_block() -> dict[str, Any]:
    """The ``keypoint.overlay`` block: the skeleton and four parts with explicit edge lists."""
    parts = overlay_groups()
    return {
        "skeleton": SKELETON_NAME,  # V-post.keypoint.overlay-1: a keypoint.skeletons name
        "keypoint_color": list(KEYPOINT_COLOR),
        "parts": {
            "body": {"edges": parts["body"], "edge_color": list(BODY_COLOR)},
            "face": {"edges": parts["face"], "edge_color": list(FACE_COLOR)},
            "left_hand": {"edges": parts["left_hand"], "edge_color": list(LEFT_HAND_COLOR)},
            "right_hand": {"edges": parts["right_hand"], "edge_color": list(RIGHT_HAND_COLOR)},
        },
    }


def keypoint_block() -> dict[str, Any]:
    """The sidecar ``keypoint`` block: top-down, 2d, 133 points, SimCC decode, overlay."""
    return {
        "estimator_type": "top_down",  # V-post.keypoint.schema-3 (skellytracker ADR-KY2J): a top-down model uses a crop
        "geometry": "2d",  # V-post.keypoint.schema-1 and -9
        "landmark_schema": "COCO_WholeBody",
        "point_names": list(WHOLEBODY133_TRACKED_POINTS),
        "skeletons": [{"name": SKELETON_NAME, "edges": edge_names(WHOLEBODY133_EDGES)}],
        "decode": {"method": "simcc"},
        "overlay": overlay_block(),
    }


def _sizes_block(per_size: Mapping[str, Mapping[str, Mapping[str, Any]]]) -> dict[str, Any]:
    sizes: dict[str, Any] = {}
    for size_key, precisions in per_size.items():
        first = precisions[next(iter(precisions))]
        identity = first["identity"]
        shapes = [list(shape) for shape in first["output_shapes"]]
        for entry in precisions.values():
            # V-common.sizes_and_artifacts-8: all precisions of a size use one output_shapes.
            if [list(shape) for shape in entry["output_shapes"]] != shapes:
                raise SidecarError(f"size {size_key}: {Path(entry['path']).name} has the output shapes "
                                   f"{entry['output_shapes']}, not {shapes}")
        sizes[size_key] = {
            "input": {
                "shape": [-1, 3, identity.input_height, identity.input_width],
                "resize": {"target_size": [identity.input_height, identity.input_width]},
            },
            "onnx": {
                "precision_artifacts": {
                    precision: {"filename": Path(entry["path"]).name, "sha256": entry["sha256"]}
                    for precision, entry in precisions.items()
                },
                "output_shapes": shapes,
            },
            "score_map": score_map_block(size_key),  # proposed post.keypoint.score_map (ADR-557Y)
        }
    return sizes


def build_sidecar(artifacts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Build the family sidecar document from the valid artifacts of one batch.

    Each entry of *artifacts* has ``identity``, ``batch``, ``precision``, ``path``, ``sha256`` and
    ``output_shapes``. The sizes are in the size-rank order. The precisions are fp32, then fp16.
    Raise :class:`SidecarError` when there are no artifacts, when the entries have more than one
    batch or repeat a size and precision, or when the graphs disagree.
    """
    if not artifacts:
        raise SidecarError(f"no artifacts for family '{FAMILY}'")
    batches = sorted({int(entry["batch"]) for entry in artifacts})
    if len(batches) != 1:
        raise SidecarError(f"family '{FAMILY}' artifacts have more than one batch: {batches}; "
                           "a sidecar lists one batch")
    unknown = sorted({str(entry["precision"]) for entry in artifacts} - set(PRECISION_ORDER))
    if unknown:  # V-common.sizes_and_artifacts-6: the precision keys are fp32 and fp16
        raise SidecarError(f"family '{FAMILY}' artifacts have unknown precisions: {unknown}")
    ordered = sorted(artifacts, key=lambda item: (item["identity"].size_rank,
                                                  PRECISION_ORDER.index(item["precision"])))
    per_size: dict[str, dict[str, Mapping[str, Any]]] = {}
    contracts: dict[str, dict[str, Any]] = {}
    for entry in ordered:
        path = Path(entry["path"])
        size_key, precision = entry["identity"].size_key, entry["precision"]
        if precision in per_size.get(size_key, {}):
            raise SidecarError(f"{path.name}: size {size_key} has two {precision} artifacts")
        contract = _graph_contract(path)
        known = contracts.setdefault(precision, contract)
        if contract != known:
            raise SidecarError(f"{path.name}: the input name or the dtypes differ from the other "
                               f"{precision} artifacts of family '{FAMILY}'")
        per_size.setdefault(size_key, {})[precision] = entry
    if len({contract["input_name"] for contract in contracts.values()}) != 1:
        raise SidecarError(f"family '{FAMILY}' artifacts disagree on the input name")
    contracts = {precision: contracts[precision] for precision in PRECISION_ORDER if precision in contracts}

    return {
        "model_id": Path(SIDECAR_FILENAME).stem,  # V-common.identity-1: the sidecar basename
        "display_name": FAMILY_DISPLAY_NAME,
        "role": ["keypoint_detector"],
        "license": license_block(),  # skellytracker ADR-SE3Y: after role, before input (ADR-EC75)
        "input": _input_block(contracts),
        "outputs": _output_blocks(contracts),
        "keypoint": keypoint_block(),
        "sizes": _sizes_block(per_size),
    }


__all__ = [
    "CROP_PAD_VALUE",
    "PRECISION_ORDER",
    "SKELETON_NAME",
    "SidecarError",
    "build_sidecar",
    "keypoint_block",
    "overlay_block",
    "resize_block",
    "spec_normalization",
]
