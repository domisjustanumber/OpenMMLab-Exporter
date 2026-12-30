"""The files that tell FreeMoCap how to run a converted model: the landmark schema, the sidecar and the pipeline.

The rules of these files are in https://github.com/domisjustanumber/skellyspecs.
"""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

import yaml

from .checkpoint import Checkpoint, CheckpointError
from .convert import BATCH

PLUGIN = "openmmlab"
VERSION = "1.0.0"  # a new import with the same name replaces the old one
SIDECAR_VERSION = "2.0.0-alpha.2"
PIPELINE_VERSION = "2.0.0-alpha.3"
SOURCE = {"name": PLUGIN, "version": VERSION}
VENDOR = json.loads((Path(__file__).parent / "vendor.json").read_text(encoding="utf-8"))
IMAGENET = ((123.675, 116.28, 103.53), (58.395, 57.12, 57.375))  # in the order red, green, blue


def model_id_for(name: str) -> str:
    """The id for a name of the user. 40 characters leave space for `-detector`."""
    words = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:40].strip("-")
    if not words:
        raise CheckpointError("Give a name with a letter from a to z or a number.")
    # Windows refuses a file with the name of a device.
    return words if words[0].isalpha() and not re.fullmatch("con|prn|aux|nul|(com|lpt)[0-9]", words) else f"model-{words}"


def with_names(checkpoint: Checkpoint, names: Any) -> Checkpoint:
    """The checkpoint with names that a pipeline can use. A point name has no space and no `/`."""
    names = tuple(str(n).strip() for n in names)
    if checkpoint.kind == "pose":
        names = tuple(re.sub(r"[\s/]+", "_", n) for n in names)
    if len(names) != checkpoint.count or not all(names):
        raise CheckpointError(f"The model needs {checkpoint.count} names.")
    if checkpoint.kind == "pose" and len(set(names)) != len(names):
        raise CheckpointError("Two points have the same name.")
    return replace(checkpoint, names=names)


def human_schema(checkpoint: Checkpoint) -> str | None:
    """The landmark schema of FreeMoCap with the same points in the same order, or None. Its points go to the human skeleton."""
    return next((name for name, points in VENDOR["schemas"].items() if tuple(points) == checkpoint.names), None)


def nearest_score_map(checkpoint: Checkpoint) -> dict[str, Any]:
    """The score map of the most similar published model. ``fit.recipe`` tells that it is a copy."""
    schema, area = human_schema(checkpoint), checkpoint.height * checkpoint.width
    width, head = checkpoint.model["backbone"].get("widen_factor", 1.0), checkpoint.model["head"]["type"]
    # RTMW has a larger range of scores than RTMPose, so the head comes first. Then the points, the picture size and the network size.
    best = min(VENDOR["score_maps"], key=lambda m: (
        (m["schema"] == "COCO_WholeBody") != (head == "RTMWHead"), m["schema"] != (schema or "COCO17"),
        abs(m["input"][0] * m["input"][1] - area), abs(m["width"] - width)))
    copied = {k: v for k, v in best["map"].items() if k != "groups" or best["schema"] == schema}
    fit = {**best["map"]["fit"], "recipe": f"copy of {best['model']} {best['size']}, not fitted to this model"}
    if best["schema"] != schema:
        fit["unannotated_points"] = []
    return {**copied, "fit": fit}


def _normalization(checkpoint: Checkpoint) -> Any:
    if checkpoint.mean is None or checkpoint.std is None:
        return "none"
    order = 1 if checkpoint.color == "rgb" else -1
    if (checkpoint.mean, checkpoint.std) == tuple(v[::order] for v in IMAGENET):
        return "imagenet"
    return {"mode": "custom", "mean": list(checkpoint.mean), "std": list(checkpoint.std)}


def license_block(license_id: str) -> dict[str, Any]:
    unknown = {"id": "unknown", "unknown_reason": "The user imported this model and did not know its license."}
    return {"model": unknown if license_id == "unknown" else {"id": license_id}, "training_data": "unknown",
            "training_data_unknown_reason": "The user imported this model and did not name the training images."}


def size_name(checkpoint: Checkpoint) -> str:
    return f"{checkpoint.height}x{checkpoint.width}"


def onnx_file(work_folder: Path, model_id: str, checkpoint: Checkpoint) -> Path:
    return work_folder / PLUGIN / model_id / f"{model_id}-{size_name(checkpoint)}_b{BATCH}_fp32.onnx"


def _sidecar(checkpoint: Checkpoint, model_id: str, name: str, license_id: str, file: Path, sha256: str, shapes: dict[str, list[int]],
             resize: dict[str, Any], block: dict[str, Any], **size: Any) -> dict[str, Any]:
    picture = [checkpoint.height, checkpoint.width]
    return {
        "schema_version": SIDECAR_VERSION, "source": SOURCE, "model_id": model_id, "display_name": name,
        "role": ["keypoint_detector" if checkpoint.kind == "pose" else "object_detector"], "license": license_block(license_id),
        "input": {"name": "input", "dtype": {"fp32": "float32"}, "color_format": checkpoint.color,
                  "normalization": _normalization(checkpoint), "resize": resize},
        "batching": {"batch": BATCH, "batch_conversion": {"profile_id": "static-batch-v1"}},
        "outputs": [{"name": n, "dtype": {"fp32": "float32"}, "semantic": n} for n in shapes],
        **block,
        "sizes": {size_name(checkpoint): {
            "input": {"shape": [-1, 3, *picture], "resize": {"target_size": picture}},
            "onnx": {"precision_artifacts": {"fp32": {"filename": file.name, "sha256": sha256}}, "output_shapes": list(shapes.values())},
            **size}},
    }


def write_detector(work_folder: Path, checkpoint: Checkpoint, model_id: str, name: str, license_id: str, sha256: str,
                   shapes: dict[str, list[int]], subject: int, min_score: float) -> Path:
    """Write the sidecar of a detector that finds the class ``subject``."""
    iou, score = checkpoint.nms
    resize = {"method": "letterbox", "pad_position": "top_left", "rounding": "half_up", "pad_value": checkpoint.pad, "interpolation": "linear"}
    block = {"object": {"classes": [checkpoint.names[subject]], "decode": {
        "selection": "nms", "boxes_output": "boxes", "scores_output": "scores", "box_format": "xyxy", "box_space": "pixel",
        "min_score": min_score, "clamp_boxes": False,
        "nms": {"iou_threshold": iou, "score_threshold": score, "class_agnostic": False}}}}
    file = onnx_file(work_folder, model_id, checkpoint)
    return _write(file.parent / f"{model_id}.yaml", _sidecar(checkpoint, model_id, name, license_id, file, sha256, shapes, resize, block))


def write_pose(work_folder: Path, checkpoint: Checkpoint, model_id: str, name: str, license_id: str, sha256: str,
               shapes: dict[str, list[int]], detector: dict[str, str]) -> dict[str, list[Path]]:
    """Write the files of a pose model, and its pipeline with ``detector`` (the ``key`` and the ``size`` of a model)."""
    schema, schemas = human_schema(checkpoint), []
    known = schema is not None
    if not known:
        schema = f"{PLUGIN}_{model_id.replace('-', '_')}"
        schemas = [_write(work_folder / "landmark_schemas" / f"{schema}.yaml", {
            "name": schema, "source": f"The MMPose model of the user: {name}", "groups": [{"name": "points", "points": list(checkpoint.names)}]})]
    resize = {"method": "affine_crop", "interpolation": "linear",
              "crop_policy": {"expand_ratio": checkpoint.expand_ratio, "maintain_aspect_ratio": True, "pad_value": 0}}
    block = {"keypoint": {
        "estimator_type": "top_down", "geometry": "2d", "landmark_schema": schema, "point_names": list(checkpoint.names),
        "skeletons": [{"name": "model", "edges": [[checkpoint.names[a], checkpoint.names[b]] for a, b in checkpoint.links]}],
        "decode": {"method": "simcc"}}}
    file = onnx_file(work_folder, model_id, checkpoint)
    sidecar = _sidecar(checkpoint, model_id, name, license_id, file, sha256, shapes, resize, block, score_map=nearest_score_map(checkpoint))
    # The node id is the group name of a schema with one group, and the output `wholebody` needs the group `body`.
    node, output = ("body", "wholebody") if known else ("points", "keypoints")
    pipeline = {
        "schema_version": PIPELINE_VERSION, "pipeline_id": model_id, "name": name,
        "description": f"A detector finds the subject in each picture, then the MMPose model of the user finds {checkpoint.count} points.",
        "source": SOURCE,
        "nodes": [
            # One subject: only the best box goes to the point model. The detector runs on each frame, because a box around
            # the points of the last frame needs scores that are fitted to this model.
            {"id": "subject", "type": "onnx_model", "inputs": {"image": "frame.image"},
             "params": {**detector, "object_decode": {"nms": {"post_nms_top_k": 1}}}},
            {"id": node, "type": "onnx_model", "inputs": {"image": "frame.image", "boxes": "subject.boxes"},
             "params": {"key": key_of(model_id), "size": size_name(checkpoint)}},
        ],
        "outputs": {output: f"{node}.keypoints", "boxes": "subject.boxes"},
    }
    return {
        "landmark_schemas": schemas,
        "models": [_write(file.parent / f"{model_id}.yaml", sidecar)],
        "pipelines": [_write(work_folder / "pipelines" / f"{model_id}.pipeline.yaml", pipeline)],
    }


def key_of(model_id: str) -> str:
    return f"{model_id}@{PLUGIN}=={VERSION}"


def _write(path: Path, data: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.dump(data, Dumper=_NoAliases, sort_keys=False, allow_unicode=True), encoding="utf-8", newline="\n")
    return path


class _NoAliases(yaml.SafeDumper):
    """A value that is in two places is written two times, not as a YAML alias."""

    def ignore_aliases(self, data: Any) -> bool:
        return True
