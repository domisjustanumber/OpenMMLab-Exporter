"""The content of the files that tell FreeMoCap how to run a converted model: the landmark schema, the sidecar and the pipeline.

The rules of these files are in https://github.com/domisjustanumber/skellyspecs.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable

from freemocap_plugin_kit import converter

from .checkpoint import Checkpoint, DetectorCheckpoint, PoseCheckpoint

if TYPE_CHECKING:
    from .convert import Converted

PLUGIN = "openmmlab"
SIDECAR_VERSION = "2.0.0-alpha.2"
PIPELINE_VERSION = "2.0.0-alpha.3"
VENDOR = json.loads((Path(__file__).parent / "vendor.json").read_text(encoding="utf-8"))
IMAGENET = ((123.675, 116.28, 103.53), (58.395, 57.12, 57.375))  # in the order red, green, blue


def with_names(checkpoint: Checkpoint, names: Iterable[Any]) -> Checkpoint:
    """The checkpoint with names that a sidecar permits. A ValueError has a sentence for the user."""
    names = [str(n).strip() for n in names]
    if len(names) != checkpoint.count or not all(names):
        raise ValueError(f"The model needs {checkpoint.count} names.")
    checked = converter.point_names if isinstance(checkpoint, PoseCheckpoint) else converter.class_names
    return replace(checkpoint, names=tuple(checked(names)))


def human_schema(checkpoint: PoseCheckpoint) -> str | None:
    """The landmark schema of FreeMoCap with the same points in the same order, or None. Its points go to the human skeleton."""
    return next((name for name, points in VENDOR["schemas"].items() if tuple(points) == checkpoint.names), None)


def nearest_score_map(checkpoint: PoseCheckpoint) -> dict[str, Any]:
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


def size_name(checkpoint: Checkpoint) -> str:
    """Height x width, as in the names of the RTMPose configs."""
    return f"{checkpoint.height}x{checkpoint.width}"


def file_stem(checkpoint: Checkpoint, model_id: str) -> str:
    return f"{model_id}-{size_name(checkpoint)}"


def _sidecar(checkpoint: Checkpoint, model_id: str, name: str, license_id: str, converted: Converted,
             resize: dict[str, Any], block: dict[str, Any], **size: Any) -> dict[str, Any]:
    picture, batch = [checkpoint.height, checkpoint.width], len(next(iter(converted.outputs.values())))
    dtype = {precision: "float32" for precision in converted.files}  # the inputs and the outputs of an fp16 file stay float32
    return {
        "schema_version": SIDECAR_VERSION, "source": converter.source(PLUGIN), "model_id": model_id, "display_name": name,
        "role": [checkpoint.role], "license": converter.license_block(license_id),
        "input": {"name": "input", "dtype": dtype, "color_format": checkpoint.color,
                  "normalization": _normalization(checkpoint), "resize": resize},
        "batching": {"batch": batch, "batch_conversion": {"profile_id": "static-batch-v1"}},
        "outputs": [{"name": n, "dtype": dtype, "semantic": n} for n in converted.outputs],
        **block,
        "sizes": {size_name(checkpoint): {
            "input": {"shape": [-1, 3, *picture], "resize": {"target_size": picture}},
            "onnx": {"precision_artifacts": converted.files, "output_shapes": [list(o.shape) for o in converted.outputs.values()]},
            **size}},
    }


def detector(checkpoint: DetectorCheckpoint, model_id: str, name: str, license_id: str, converted: Converted, subject: int, min_score: float) -> dict[str, Any]:
    """The sidecar of a detector that finds the class ``subject``."""
    iou, score = checkpoint.nms
    resize = {"method": "letterbox", "pad_position": "top_left", "rounding": "half_up", "pad_value": checkpoint.pad, "interpolation": "linear"}
    block = {"object": {"classes": [checkpoint.names[subject]], "decode": {
        "selection": "nms", "boxes_output": "boxes", "scores_output": "scores", "box_format": "xyxy", "box_space": "pixel",
        "min_score": min_score, "clamp_boxes": False,
        "nms": {"iou_threshold": iou, "score_threshold": score, "class_agnostic": False}}}}
    return _sidecar(checkpoint, model_id, name, license_id, converted, resize, block)


def pose(checkpoint: PoseCheckpoint, model_id: str, name: str, license_id: str, converted: Converted, finder: dict[str, str]) -> dict[str, list[dict[str, Any]]]:
    """The files of a pose model, and its pipeline with the detector ``finder`` (the ``key`` and the ``size`` of a model)."""
    schema, schemas = human_schema(checkpoint), []
    known = schema is not None
    if not known:
        schema = converter.schema_name(PLUGIN, model_id)
        schemas = [{"name": schema, "source": f"The MMPose model of the user: {name}", "groups": [{"name": "points", "points": list(checkpoint.names)}]}]
    resize = {"method": "affine_crop", "interpolation": "linear",
              "crop_policy": {"expand_ratio": checkpoint.expand_ratio, "maintain_aspect_ratio": True, "pad_value": checkpoint.pad}}
    block = {"keypoint": {
        "estimator_type": "top_down", "geometry": "2d", "landmark_schema": schema, "point_names": list(checkpoint.names),
        "skeletons": [{"name": "model", "edges": [[checkpoint.names[a], checkpoint.names[b]] for a, b in checkpoint.links]}],
        "decode": {"method": "simcc"}}}
    sidecar = _sidecar(checkpoint, model_id, name, license_id, converted, resize, block, score_map=nearest_score_map(checkpoint))
    # The node id is the group name of a schema with one group, and the output `wholebody` needs the group `body`.
    node, output = ("body", "wholebody") if known else ("points", "keypoints")
    pipeline = {
        "schema_version": PIPELINE_VERSION, "pipeline_id": model_id, "name": name,
        "description": f"A detector finds the subject in each picture, then the MMPose model of the user finds {checkpoint.count} points.",
        "source": converter.source(PLUGIN),
        "nodes": [
            # One subject: only the best box goes to the point model. The detector runs on each frame, because a box around
            # the points of the last frame needs scores that are fitted to this model.
            {"id": "subject", "type": "onnx_model", "inputs": {"image": "frame.image"},
             "params": {**finder, "object_decode": {"nms": {"post_nms_top_k": 1}}}},
            {"id": node, "type": "onnx_model", "inputs": {"image": "frame.image", "boxes": "subject.boxes"},
             "params": {"key": converter.model_key(PLUGIN, model_id), "size": size_name(checkpoint)}},
        ],
        "outputs": {output: f"{node}.keypoints", "boxes": "subject.boxes"},
    }
    return {"models": [sidecar], "pipelines": [pipeline], "landmark_schemas": schemas}
