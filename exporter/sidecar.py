"""Family sidecar generation (skellytracker revised spec).

One YAML sidecar per model family, rewritten after every variant so
interrupted runs converge on a complete catalog:

- exports/detectors/object_detectors/rtmdet-person/rtmdet-person.yaml
- exports/detectors/keypoint_detectors/rtmw/wholebody/rtmw-wholebody.yaml

The sidecar declares the shared runtime contract (input, batching, outputs,
decode) plus a sizes map listing every exported size x batch x precision
artifact. Like the revised yolo26 sidecars, batch conversion is NOT part of
the contract: `batching` is just {"batch_axis": 0}.

Detector sidecars follow the skellytracker spec's vNEXT revision as proposed in
skellytracker plans/sidecar-spec-rtmdet-nms-free.md: NMS-free `boxes` plus
`scores` (person) or `class_logits` (COCO) outputs, decoded host-side with
`selection: nms` and the family's upstream test_cfg (models.FAMILY_NMS). The
host-side validation (exporter.onnx_eval) decodes exactly what this declares.
"""

from __future__ import annotations

import os
from pathlib import Path

import onnx
import yaml

from exporter import models, nms_cut
from exporter.preprocess import load_preprocessing
from exporter.wholebody_schema import WHOLEBODY133_EDGES, WHOLEBODY133_TRACKED_POINTS

# The skellytracker spec revision this writer targets. "vNEXT" is the spec's own placeholder
# until skellytracker releases the revision; replace both together.
SCHEMA_VERSION = "vNEXT"

# mmdet's RTMDet test pipeline: Resize(keep_ratio=True) rounds with int(x + 0.5) and
# Pad(size=...) pads bottom/right with 114 (spec: letterbox, top_left, half_up). mmdeploy's
# pipeline.json describes its own SDK runtime (a stretch) instead, so it is not used here.
DETECTOR_RESIZE = {
    "method": "letterbox",
    "pad_position": "top_left",
    "rounding": "half_up",
    "pad_value": 114,
    "interpolation": "linear",
}


class SidecarError(Exception):
    pass


# ---------------------------------------------------------------------------
# graph inspection
# ---------------------------------------------------------------------------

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


# ImageNet normalization in the two channel orders the spec names.
_IMAGENET_BGR = ((103.53, 116.28, 123.675), (57.375, 57.12, 58.395))
_IMAGENET_RGB = ((123.675, 116.28, 103.53), (58.395, 57.12, 57.375))


def _close(values, reference, tol: float = 1e-2) -> bool:
    return len(values) == len(reference) and all(
        abs(float(a) - float(b)) <= tol for a, b in zip(values, reference)
    )


def _normalization_mode(prep):
    """Named spec mode when the preprocessing matches ImageNet, else a custom object."""
    mean, std = tuple(prep.mean), tuple(prep.std)
    if _close(mean, _IMAGENET_BGR[0]) and _close(std, _IMAGENET_BGR[1]):
        return "imagenet_bgr"
    if _close(mean, _IMAGENET_RGB[0]) and _close(std, _IMAGENET_RGB[1]):
        return "imagenet_rgb"
    return {
        "mode": "custom",
        "color_format": "rgb" if prep.bgr_to_rgb else "bgr",
        "scale": 1.0,
        "mean": [round(float(v), 3) for v in mean],
        "std": [round(float(v), 3) for v in std],
    }


def _check_channel_order(family: str, prep, source: Path) -> None:
    """A sidecar must not declare a channel order its family's models were not trained on."""
    expected = models.FAMILY_CHANNEL_ORDER[family]
    actual = models.CHANNEL_ORDER_RGB if prep.bgr_to_rgb else models.CHANNEL_ORDER_BGR
    if actual != expected:
        raise SidecarError(
            f"{source.name}: preprocessing consumes {actual.upper()} but family '{family}' "
            f"is {expected.upper()}; the model belongs in a different family"
        )


def _input_block(contracts: dict, prep, *, pose: bool, family: str) -> dict:
    dtype_map = {
        precision: contract["input_dtype"] for precision, contract in sorted(contracts.items())
    }
    if pose:
        # Top-down pose: a person box (from the upstream detector) is warped to the
        # input size by an affine transform.
        resize = {
            "method": "affine_person_crop",
            "interpolation": "linear" if prep.resize_interpolation == "bilinear" else prep.resize_interpolation,
            "crop_policy": {"expand_ratio": 1.25, "maintain_aspect_ratio": True},
        }
    else:
        resize = dict(DETECTOR_RESIZE)
    block = {
        "name": next(iter(contracts.values()))["input_name"],
        "dtype": dtype_map,
        "layout": "NCHW",
        "color_format": models.FAMILY_CHANNEL_ORDER[family],
        "normalization": _normalization_mode(prep),
        "resize": resize,
    }
    return block


# NMS-free detector outputs (exporter.nms_cut) -> spec detection semantics.
_DETECTOR_SEMANTICS = {
    nms_cut.BOXES: "boxes",
    nms_cut.SCORES: "scores",
    nms_cut.CLASS_LOGITS: "class_logits",
}


def _declared_output_names(contracts: dict, *, pose: bool) -> list[str]:
    """Output tensor names the sidecar contract declares, in declaration order."""
    names = list(next(iter(contracts.values()))["outputs"])
    if not pose:
        unknown = [name for name in names if name not in _DETECTOR_SEMANTICS]
        if unknown or nms_cut.BOXES not in names:
            raise SidecarError(
                f"detector outputs {names} are not the NMS-free layout "
                f"({nms_cut.BOXES} + {nms_cut.SCORES} or {nms_cut.CLASS_LOGITS}); re-export"
            )
    return names


def _output_blocks(contracts: dict, *, pose: bool, output_names: list[str]) -> list:
    blocks = []
    for name in output_names:
        dtype_map = {
            precision: c["outputs"][name]["dtype"] for precision, c in sorted(contracts.items())
        }
        if pose:
            # SIMCC bin counts scale with the input size, so the family-wide contract
            # omits `shape`/`rank` (per-batch shapes live in `output_shapes`).
            block = {
                "name": name,
                "dtype": dtype_map,
                "semantic": "simcc_y" if name.lower().endswith("y") else "simcc_x",
                "keypoint_axis": 1,
                "keypoint_count": models.WHOLEBODY_KEYPOINT_COUNT,
            }
        else:
            shape = list(next(iter(contracts.values()))["outputs"][name]["shape"])
            # Batch is always wild; the row (anchor-point) count varies with the input size
            # (2100 at 320, 8400 at 640), so the family contract leaves it wild too and
            # per-batch `output_shapes` carry the concrete values.
            shape[0:2] = [-1, -1]
            block = {
                "name": name,
                "dtype": dtype_map,
                "shape": shape,
                "rank": len(shape),
                "semantic": _DETECTOR_SEMANTICS[name],
            }
            if name == nms_cut.CLASS_LOGITS:
                block["class_axis"] = -1
        blocks.append(block)
    return blocks


def _sizes_block(family: str, per_size: dict, output_names: list[str]) -> dict:
    sizes: dict = {}
    identity_by_size = {m.size_key: m for m in models.FAMILY_IDENTITIES[family]}
    for size_key, batches in sorted(per_size.items()):
        identity = identity_by_size[size_key]
        batch_artifacts: dict = {}
        output_shapes_by_batch: dict[str, list] = {}
        for batch, precisions in sorted(batches.items()):
            batch_artifacts[str(batch)] = {
                "precision_artifacts": {
                    precision: {"filename": artifact.name}
                    for precision, artifact in sorted(precisions.items())
                }
            }
            first = next(iter(precisions.values()))
            contract = _graph_contract(first)
            # `output_shapes` is parallel to the declared `outputs` order.
            output_shapes_by_batch[str(batch)] = [
                list(contract["outputs"][name]["shape"]) for name in output_names
            ]
        multi_batch = len(batch_artifacts) > 1
        for batch_key, group in batch_artifacts.items():
            if multi_batch:
                group["output_shapes"] = output_shapes_by_batch[batch_key]
        sizes[size_key] = {
            "input": {
                "shape": [-1, 3, identity.input_height, identity.input_width],
                "resize": {"target_size": [identity.input_height, identity.input_width]},
            },
            "onnx": {"batch_artifacts": batch_artifacts},
        }
    return sizes


def _detector_decode(family: str, output_names: list[str], *, person_only: bool) -> dict:
    """Spec `decode` block for an NMS-free detector: host NMS with the upstream test_cfg."""
    nms = models.FAMILY_NMS[family]
    decode: dict = {"selection": "nms", "boxes_output": nms_cut.BOXES}
    if nms_cut.CLASS_LOGITS in output_names:
        decode["class_logits_output"] = nms_cut.CLASS_LOGITS
        decode["score_activation"] = "none"  # the graph already applies the sigmoid
    else:
        decode["scores_output"] = nms_cut.SCORES
    decode.update({
        "box_format": "xyxy",
        "box_scale": "pixel",
        "class_id_base": 0,
        "person_class_id": 0,
        "is_person_only": person_only,
        "confidence_threshold_default": 0.7,
        "clamp_boxes": True,
        "nms": {
            "iou_threshold": nms.iou_threshold,
            "score_threshold": nms.score_threshold,
            "class_agnostic": False,
            "post_nms_top_k": nms.post_nms_top_k,
        },
    })
    return decode


def _edge_names(edges) -> list:
    """Index edge pairs -> spec name pairs (``array[[name, name]]``)."""
    return [
        [WHOLEBODY133_TRACKED_POINTS[int(a)], WHOLEBODY133_TRACKED_POINTS[int(b)]]
        for a, b in edges
    ]


def _pose_block() -> dict:
    return {
        "estimator_type": "top_down_single_person",
        "requires_object_detector": True,
        "landmark_schema": "COCO_WholeBody",
        "tracked_points": list(WHOLEBODY133_TRACKED_POINTS),
        "connections": [
            {"name": "wholebody", "edges": _edge_names(WHOLEBODY133_EDGES)},
        ],
        "decode": {"method": "simcc"},
    }


def _overlay_block() -> dict:
    body = _edge_names([e for e in WHOLEBODY133_EDGES if max(e) <= 22])
    left_hand = _edge_names([e for e in WHOLEBODY133_EDGES if 91 <= min(e) and max(e) <= 111])
    right_hand = _edge_names([e for e in WHOLEBODY133_EDGES if min(e) >= 112])
    return {
        "skeleton": "wholebody",
        "keypoint_color": [0, 183, 235],
        "groups": {
            "body": {"connections": body, "connection_color": [0, 200, 83]},
            "left_hand": {"connections": left_hand, "connection_color": [0, 130, 200]},
            "right_hand": {"connections": right_hand, "connection_color": [255, 82, 82]},
        },
    }


def build_sidecar(family: str, exports_root: Path = models.EXPORTS_ROOT) -> dict:
    artifacts = models.find_family_artifacts(family, exports_root)
    if not artifacts:
        raise SidecarError(f"no artifacts found for family '{family}' under {exports_root}")

    is_pose = family == models.FAMILY_RTMW
    is_person_detector = family == models.FAMILY_RTMDET_PERSON
    is_detector = family == models.FAMILY_RTMDET_PERSON

    per_size: dict[str, dict[int, dict[str, Path]]] = {}
    contracts: dict[str, dict] = {}
    input_names: set[str] = set()
    graph_output_names: set[str] | None = None
    for path, identity, batch, precision in artifacts:
        contract = _graph_contract(path)
        input_names.add(contract["input_name"])
        names = tuple(sorted(contract["outputs"].keys()))
        if graph_output_names is None:
            graph_output_names = set(names)
        elif graph_output_names != set(names):
            raise SidecarError(
                f"{path.name}: output names {names} do not match family contract {sorted(graph_output_names)}"
            )
        per_size.setdefault(identity.size_key, {}).setdefault(batch, {})[precision] = path
        contracts[precision] = contract

    if len(input_names) != 1:
        raise SidecarError(f"family '{family}' artifacts disagree on input name: {sorted(input_names)}")

    first_path, first_identity, _, _ = artifacts[0]
    prep = load_preprocessing(models.pipeline_json_path(first_path), first_identity)
    for path, identity, _, _ in artifacts:
        _check_channel_order(
            family, load_preprocessing(models.pipeline_json_path(path), identity), path
        )
    declared_outputs = _declared_output_names(contracts, pose=is_pose)

    payload: dict = {
        "schema_version": SCHEMA_VERSION,
        "model_id": (
            "rtmdet-person" if is_detector
            else "rtmw-wholebody"
        ),
        "display_name": (
            "RTMDet Person" if is_detector
            else "RTMW WholeBody"
        ),
        "role": [models.ROLE_OBJECT_DETECTOR] if is_detector else [models.ROLE_POSE_ESTIMATOR],
        "input": _input_block(contracts, prep, pose=is_pose, family=family),
        "batching": {"batch_axis": 0},
        "outputs": _output_blocks(contracts, pose=is_pose, output_names=declared_outputs),
    }
    if is_pose:
        # Pose decode lives under `pose.decode`; top-level `decode` is detection-only.
        payload["pose"] = _pose_block()
        payload["overlay"] = _overlay_block()
    else:
        payload["decode"] = _detector_decode(family, declared_outputs, person_only=is_person_detector)
    payload["sizes"] = _sizes_block(family, per_size, declared_outputs)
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
