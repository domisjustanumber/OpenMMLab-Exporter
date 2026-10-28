"""YOLOX-person data for skellybench reports and for the accuracy methods of the interface.

This module uses ASD-STE100 Simplified Technical English.

The family is export only (D6, decision 0058): the pipeline measures no accuracy and no performance.
So the family has no source pass, no evaluation settings, no category map and no published AP that
the pipeline can compare. The published AP is on the Human-Art combined validation set, not on COCO
val2017 (decision 0002). This module builds plain dictionaries for the parts that have a meaning: the
family part of the benchmark ``subject``, the family part of the model report ``model`` block, the
ONNX input description, the thresholds and the notes. It does not import skellybench or ``pipeline``.
"""

from __future__ import annotations

from typing import Any

from . import preprocess
from .identity import FAMILY, NUM_HEAD_CLASSES, SCORE_CLASS, TEST_CFG, YoloxPersonIdentity

TASK = "object-detection"
CHECKPOINT_FORMAT = "pytorch_checkpoint"
ONNX_FORMAT = "onnx"

D6_MESSAGE = FAMILY + " is an export-only family (D6, 0058): it has no {what}"

# Comparison thresholds (D5). No pass uses them while the family is export only. They are the values
# of the other families, so that a later accuracy phase starts from the plan.
_THRESHOLDS = {"fp32": 0.005, "fp16": 0.01}


def input_block(identity: YoloxPersonIdentity) -> dict[str, int]:
    return {"width": identity.input_width, "height": identity.input_height}


def variant_block(identity: YoloxPersonIdentity, batch: int | None, precision: str | None) -> dict[str, Any]:
    """The ``model.variant`` block that the family overview groups by. ``None`` is the source."""
    return {
        "family": identity.family,
        "size": identity.size_key,
        "size_rank": identity.size_rank,
        "precision": precision or "fp32",
        "batch_size": batch if precision is not None else None,
    }


def subject_block(identity: YoloxPersonIdentity, batch: int | None, precision: str | None) -> dict[str, Any]:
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


def output_blocks(identity: YoloxPersonIdentity, batch: int | None) -> list[dict[str, Any]]:
    """The graph outputs of an ONNX artifact, as plain data."""
    return [
        {"name": "boxes", "dtype": "float32", "shape": [batch, identity.anchors, 4]},
        {"name": "scores", "dtype": "float32", "shape": [batch, identity.anchors]},
    ]


def model_block(identity: YoloxPersonIdentity, batch: int | None, precision: str | None) -> dict[str, Any]:
    """The family part of a model report ``model`` block, with ``variant``.

    The ``upstream_test_cfg`` block holds the upstream ``test_cfg`` as data. It declares no host decode.
    The sidecar round declares the host decode later (decision 0050).
    """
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
        "upstream_test_cfg": {
            "score_thr": TEST_CFG["score_thr"],
            "nms": dict(TEST_CFG["nms"]),
            "head_classes": NUM_HEAD_CLASSES,
            "score_class": SCORE_CLASS,
        },
    }


def onnx_input(identity: YoloxPersonIdentity) -> dict[str, Any]:
    """The declared host preprocessing: top-left letterbox with 114, no normalization, BGR."""
    return {
        "height": identity.input_height,
        "width": identity.input_width,
        "resize": dict(preprocess.RESIZE),
        "normalization": preprocess.NORMALIZATION,
        "color_format": preprocess.COLOR_FORMAT,
    }


def thresholds(precision: str) -> dict[str, float]:
    """The comparison thresholds of one precision (D5). Warn and fail are equal."""
    value = _THRESHOLDS[precision]
    return {"warn_ap": value, "fail_ap": value}


def reference_ap(identity: YoloxPersonIdentity) -> None:
    """Return ``None``. The published AP is on Human-Art combined val, not COCO val2017 (0002)."""
    return None


def notes(identity: YoloxPersonIdentity, precision: str) -> dict[str, str | None]:
    """The model report notes (D23). Nothing is measured, so both are ``None``."""
    return {"accuracy_notes": None, "performance_notes": None}


__all__ = [
    "CHECKPOINT_FORMAT",
    "D6_MESSAGE",
    "ONNX_FORMAT",
    "TASK",
    "input_block",
    "model_block",
    "notes",
    "onnx_input",
    "output_blocks",
    "reference_ap",
    "subject_block",
    "thresholds",
    "variant_block",
]
