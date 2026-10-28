"""RTMPose Halpe26 data for skellybench reports and for the accuracy methods of the interface.

This module uses ASD-STE100 Simplified Technical English.

The family is export only (D6): the pipeline measures no accuracy and no performance. So the family
has no source pass, no evaluation settings, no category map and no published AP that the pipeline
can compare (the published figures are Body8 PCK@0.1 and AUC of the metafile
``rtmpose_body8-halpe26.yml``, not a COCO AP). This module builds plain
dictionaries for the parts that have a meaning: the family part of the benchmark ``subject``, the
family part of the model report ``model`` block, the ONNX input and decode descriptions, the
thresholds and the notes. It does not import skellybench or ``pipeline``.
"""

from __future__ import annotations

from typing import Any

from . import preprocess
from .contract import OUTPUT_NAMES
from .identity import FAMILY, KEYPOINT_COUNT, RtmposeIdentity

TASK = "pose-estimation"
CHECKPOINT_FORMAT = "pytorch_checkpoint"
ONNX_FORMAT = "onnx"

DECODE_KEY = "simcc"
"""The decoder name of the sidecar ``pose.decode.method``. ``onnx_runtime`` has no decoder for it."""

D6_MESSAGE = FAMILY + " is an export-only family (D6): it has no {what}"

# Comparison thresholds (D5). No pass uses them while the family is export only. They are the values
# of the other families, so that a later accuracy phase starts from the plan.
_THRESHOLDS = {"fp32": 0.005, "fp16": 0.01}


def input_block(identity: RtmposeIdentity) -> dict[str, int]:
    return {"width": identity.input_width, "height": identity.input_height}


def variant_block(identity: RtmposeIdentity, batch: int | None, precision: str | None) -> dict[str, Any]:
    """The ``model.variant`` block that the family overview groups by. ``None`` is the source."""
    return {
        "family": identity.family,
        "size": identity.size_key,
        "size_rank": identity.size_rank,
        "precision": precision or "fp32",
        "batch_size": batch if precision is not None else None,
    }


def subject_block(identity: RtmposeIdentity, batch: int | None, precision: str | None) -> dict[str, Any]:
    """The family part of a benchmark ``subject``. The pipeline adds the ``artifact`` block.

    ``precision=None`` is the source checkpoint. It has no fixed batch size (``batch_agnostic``).
    """
    if precision is None:
        subject_id = f"{identity.model_id}_source"
        return {
            "subject_id": subject_id,
            "model_report_id": subject_id,
            "model_id": identity.model_id,
            "format": CHECKPOINT_FORMAT,
            "precision": "fp32",
            "batch_size": batch,
            "batch_agnostic": True,
            "input": input_block(identity),
        }
    subject_id = f"{identity.model_id}_b{batch}_{precision}"
    return {
        "subject_id": subject_id,
        "model_report_id": subject_id,
        "model_id": identity.model_id,
        "format": ONNX_FORMAT,
        "precision": precision,
        "batch_size": batch,
        "batch_agnostic": False,
        "input": input_block(identity),
    }


def output_blocks(identity: RtmposeIdentity, batch: int | None) -> list[dict[str, Any]]:
    """The graph outputs of an ONNX artifact, as plain data."""
    return [
        {"name": "simcc_x", "dtype": "float32", "shape": [batch, KEYPOINT_COUNT, identity.input_width * 2]},
        {"name": "simcc_y", "dtype": "float32", "shape": [batch, KEYPOINT_COUNT, identity.input_height * 2]},
    ]


def model_block(identity: RtmposeIdentity, batch: int | None, precision: str | None) -> dict[str, Any]:
    """The family part of a model report ``model`` block, with ``variant``."""
    is_source = precision is None
    return {
        "model_id": identity.model_id,
        "display_name": identity.display_name,
        "task": TASK,
        "format": CHECKPOINT_FORMAT if is_source else ONNX_FORMAT,
        "precision": "fp32" if is_source else precision,
        "batch_size": None if is_source else batch,
        "variant": variant_block(identity, batch, precision),
        "input": input_block(identity),
        "outputs": [] if is_source else output_blocks(identity, batch),
        "decode": {"method": DECODE_KEY, "keypoint_count": KEYPOINT_COUNT, "outputs": list(OUTPUT_NAMES)},
    }


def onnx_input(identity: RtmposeIdentity) -> dict[str, Any]:
    """The host preprocessing, as the sidecar declares it: affine person crop, ``imagenet_rgb``, RGB."""
    return {
        "height": identity.input_height,
        "width": identity.input_width,
        "resize": preprocess.resize_block(),
        "normalization": preprocess.NORMALIZATION,
        "color_format": preprocess.COLOR_FORMAT,
    }


def onnx_decode() -> dict[str, Any]:
    """The decoder description: key ``simcc`` and the sidecar ``pose.decode`` block."""
    return {"key": DECODE_KEY, "params": {"method": "simcc"}}


def thresholds(precision: str) -> dict[str, float]:
    """The comparison thresholds of one precision (D5). Warn and fail are equal."""
    value = _THRESHOLDS[precision]
    return {"warn_ap": value, "fail_ap": value}


def reference_ap(identity: RtmposeIdentity) -> None:
    """Return ``None``. The published figures are Body8 PCK@0.1 and AUC, not a COCO-17 AP (0002)."""
    return None


def notes(identity: RtmposeIdentity, precision: str) -> dict[str, str | None]:
    """The model report notes (D23). Nothing is measured, so both are ``None``."""
    return {"accuracy_notes": None, "performance_notes": None}


__all__ = [
    "CHECKPOINT_FORMAT",
    "D6_MESSAGE",
    "DECODE_KEY",
    "ONNX_FORMAT",
    "input_block",
    "model_block",
    "notes",
    "onnx_decode",
    "onnx_input",
    "output_blocks",
    "reference_ap",
    "subject_block",
    "thresholds",
    "variant_block",
]
