"""RTMO body7 data for skellybench reports.

This module uses ASD-STE100 Simplified Technical English.

It builds plain dictionaries: the family part of the benchmark ``subject``, the family part of the
model report ``model`` block, the host preprocessing description, the thresholds and the notes. It
does not import skellybench or ``pipeline``.

The pipeline makes no report for this family (D6). These functions exist so that the adapter
conforms to the interface and so that the full implementation has the data shape ready.
"""

from __future__ import annotations

from typing import Any

from . import preprocess
from .identity import FAMILY, RtmoIdentity
from .sidecar import decode_params

TASK = "pose-estimation"
CHECKPOINT_FORMAT = "pytorch_checkpoint"
ONNX_FORMAT = "onnx"

# Comparison thresholds (D5): an fp32 artifact against the source, an fp16 artifact against its
# fp32 parent. The warn threshold is the fail threshold. No pass uses them while D6 holds.
_THRESHOLDS = {"fp32": 0.005, "fp16": 0.01}


def input_block(identity: RtmoIdentity) -> dict[str, int]:
    return {"width": identity.input_width, "height": identity.input_height}


def variant_block(identity: RtmoIdentity, batch: int | None, precision: str | None) -> dict[str, Any]:
    """The ``model.variant`` block that the family overview groups by. ``None`` is the source."""
    return {
        "family": FAMILY,
        "size": identity.size_key,
        "size_rank": identity.size_rank,
        "precision": precision or "fp32",
        "batch_size": batch if precision is not None else None,
    }


def subject_block(identity: RtmoIdentity, batch: int | None, precision: str | None) -> dict[str, Any]:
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


def output_blocks(identity: RtmoIdentity, batch: int | None) -> list[dict[str, Any]]:
    """The graph outputs of an ONNX artifact, as plain data. The row axis ``Q`` is ``None``."""
    return [
        {"name": "dets", "dtype": "float32", "shape": [batch, None, 5]},
        {"name": "keypoints", "dtype": "float32", "shape": [batch, None, identity.keypoint_count, 3]},
    ]


def model_block(identity: RtmoIdentity, batch: int | None, precision: str | None) -> dict[str, Any]:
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
        "decode": dict(decode_params()),
    }


def onnx_input(identity: RtmoIdentity) -> dict[str, Any]:
    """The host preprocessing of the ONNX passes, as the sidecar declares it."""
    return {
        "height": identity.input_height,
        "width": identity.input_width,
        "resize": dict(preprocess.RESIZE),
        "normalization": preprocess.NORMALIZATION,
        "color_format": preprocess.COLOR_FORMAT,
    }


def category_map() -> dict[int, int]:
    """The model class index to COCO category id: the person label 0 is category 1."""
    return {0: 1}


def thresholds(precision: str) -> dict[str, float]:
    """The comparison thresholds of one precision (D5). Warn and fail are equal."""
    value = _THRESHOLDS[precision]
    return {"warn_ap": value, "fail_ap": value}


def notes(identity: RtmoIdentity, precision: str) -> dict[str, str | None]:
    """The model report notes. There is no measured value yet, so both are ``None`` (D23)."""
    return {"accuracy_notes": None, "performance_notes": None}


__all__ = [
    "CHECKPOINT_FORMAT",
    "ONNX_FORMAT",
    "TASK",
    "category_map",
    "input_block",
    "model_block",
    "notes",
    "onnx_input",
    "output_blocks",
    "subject_block",
    "thresholds",
    "variant_block",
]
