"""RTMDet-person data for skellybench reports.

This module uses ASD-STE100 Simplified Technical English.

It builds plain dictionaries: the family part of the benchmark ``subject``, the family part of the
model report ``model`` block, the evaluation settings, the thresholds, the ONNX input and decode
descriptions, and the notes. It does not import skellybench or ``pipeline``.
"""

from __future__ import annotations

from typing import Any

from . import preprocess
from .identity import FAMILY, NMS, PUBLISHED_AP_TOLERANCE, RtmdetPersonIdentity

TASK = "object-detection"
CHECKPOINT_FORMAT = "pytorch_checkpoint"
ONNX_FORMAT = "onnx"

DECODE_KEY = "nms_boxes_scores"
"""The decoder key in ``onnx_runtime``: NMS on ``boxes`` and ``scores``."""

CONFIDENCE_THRESHOLD_DEFAULT = 0.7
"""The runtime score threshold of the sidecar decode (decision 0009)."""

CLASSES: tuple[str, ...] = ("person",)
"""``object.classes``: the one class of the person-only head, model class index 0."""

# Comparison thresholds (D5). An fp32 artifact is compared with the source checkpoint. An fp16
# artifact is compared with its fp32 parent. The warn threshold is the fail threshold.
_THRESHOLDS = {"fp32": 0.005, "fp16": 0.01}


def input_block(identity: RtmdetPersonIdentity) -> dict[str, int]:
    return {"width": identity.input_width, "height": identity.input_height}


def variant_block(identity: RtmdetPersonIdentity, batch: int | None, precision: str | None) -> dict[str, Any]:
    """The ``model.variant`` block that the family overview groups by. ``None`` is the source."""
    return {
        "family": FAMILY,
        "size": identity.size_key,
        "size_rank": identity.size_rank,
        "precision": precision or "fp32",
        "batch_size": batch if precision is not None else None,
    }


def subject_block(identity: RtmdetPersonIdentity, batch: int | None, precision: str | None) -> dict[str, Any]:
    """The family part of a benchmark ``subject``. The pipeline adds the ``artifact`` block.

    ``precision=None`` is the source checkpoint. It has no fixed batch size (``batch_agnostic``).
    """
    if precision is None:
        subject_id = identity.source_subject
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


def output_blocks(identity: RtmdetPersonIdentity, batch: int | None) -> list[dict[str, Any]]:
    """The graph outputs of an ONNX artifact, as plain data."""
    return [
        {"name": "boxes", "dtype": "float32", "shape": [batch, identity.anchors, 4]},
        {"name": "scores", "dtype": "float32", "shape": [batch, identity.anchors]},
    ]


def model_block(identity: RtmdetPersonIdentity, batch: int | None, precision: str | None) -> dict[str, Any]:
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
        "decode": {
            "selection": "nms",
            "num_classes": 1,
            "iou_threshold": NMS["iou_threshold"],
            "score_threshold": NMS["score_threshold"],
            "post_nms_top_k": NMS["post_nms_top_k"],
        },
    }


ANNOTATION_FILE = "instances_val2017.json"
PERSON_CATEGORY = {"id": 1, "name": "person"}


def evaluation() -> dict[str, Any]:
    """The evaluation settings that the source pass and the ONNX passes share."""
    return {
        "annotation": ANNOTATION_FILE,
        "category_ids": [PERSON_CATEGORY["id"]],
        "iou_type": "bbox",
        "max_dets": 100,
    }


def dataset() -> dict[str, Any]:
    """The dataset of the passes: COCO val2017, scored on the person category only."""
    return {
        "name": "coco-val2017",
        "split": "val2017",
        "annotation_file": ANNOTATION_FILE,
        "categories": [dict(PERSON_CATEGORY)],
    }


def thresholds(precision: str) -> dict[str, float]:
    """The comparison thresholds of one precision (D5). Warn and fail are equal."""
    value = _THRESHOLDS[precision]
    return {"warn_ap": value, "fail_ap": value}


def reference_ap(identity: RtmdetPersonIdentity) -> float:
    """The published model-zoo AP of the source checkpoint (0002)."""
    return identity.published_ap


def category_map() -> dict[int, int]:
    """The model class index to COCO category id (0001): the person label 0 is category 1."""
    return {0: 1}


def onnx_input(identity: RtmdetPersonIdentity) -> dict[str, Any]:
    """The host preprocessing of the ONNX passes, as the sidecar declares it."""
    return {
        "height": identity.input_height,
        "width": identity.input_width,
        "resize": dict(preprocess.RESIZE),
        "normalization": preprocess.NORMALIZATION,
        "color_format": preprocess.COLOR_FORMAT,
    }


def decode_params() -> dict[str, Any]:
    """The ``object.decode`` block of the family (decision 0009; skellytracker ADR-88WQ names).

    The model has no class source, so its one class has the index 0: the class that the scorer maps
    to COCO category 1. :func:`onnx_decode` gives ``object.classes``.
    """
    return {
        "selection": "nms",
        "boxes_output": "boxes",
        "scores_output": "scores",
        "box_format": "xyxy",
        "box_space": "pixel",
        "min_score": CONFIDENCE_THRESHOLD_DEFAULT,
        "clamp_boxes": True,
        "nms": {
            "iou_threshold": NMS["iou_threshold"],
            "score_threshold": NMS["score_threshold"],
            "class_agnostic": False,
            "post_nms_top_k": NMS["post_nms_top_k"],
        },
    }


def onnx_decode() -> dict[str, Any]:
    """The decoder of the ONNX passes: a key for ``onnx_runtime``, the decode block and the classes."""
    return {"key": DECODE_KEY, "params": decode_params(), "classes": list(CLASSES)}


# The notes follow ASD-STE100. Each sentence with a number has a measured value from the decision
# log: the decode difference from decision 0009 and 0018, the decode time from 0017 and 0018.
# The scorer-difference sentence (pycocotools against faster-coco-eval) is not here. P7 measures it.
ACCURACY_NOTES = (
    "The source score uses the mmdet decode. "
    "This decode keeps the top candidates of each feature level and clamps the boxes before NMS. "
    "The ONNX score uses the sidecar decode. "
    "This decode keeps all candidates and clamps the boxes after NMS. "
    "Measured AP difference: 0.0002 or less. "
    "The source score uses pycocotools. The ONNX score uses faster-coco-eval. "
    "On the same detections, the two scorers give the same AP to 6 decimal places."
)
# fp16 is compared with its fp32 parent: same decode, same scorer (decisions 0013, 0017, 0029).
FP16_ACCURACY_NOTES = (
    "The fp16 artifact is compared with its fp32 parent. Both use the same decode and the same scorer. "
    "The conversion keeps float32 inputs and outputs and clamps small constants into the fp16 range. "
    "Measured AP difference to the fp32 parent: 0.0004 or less."
)
PERFORMANCE_NOTES = (
    "The end-to-end time includes the ONNX NonMaxSuppression decode at score threshold 0.7. "
    "Measured decode time: 0.1 ms to 0.3 ms per image on CPU. "
    "At score threshold 0.05, the measured decode time is approximately 0.6 ms per image. "
    "The time does not include the letterbox resize."
)


def notes(identity: RtmdetPersonIdentity, precision: str) -> dict[str, str | None]:
    """The model report notes (D23). Each note explains the comparison with that artifact's parent."""
    accuracy = FP16_ACCURACY_NOTES if precision == "fp16" else ACCURACY_NOTES
    return {"accuracy_notes": accuracy, "performance_notes": PERFORMANCE_NOTES}


__all__ = [
    "ACCURACY_NOTES",
    "FP16_ACCURACY_NOTES",
    "CHECKPOINT_FORMAT",
    "CLASSES",
    "DECODE_KEY",
    "ONNX_FORMAT",
    "PERFORMANCE_NOTES",
    "PUBLISHED_AP_TOLERANCE",
    "ANNOTATION_FILE",
    "PERSON_CATEGORY",
    "category_map",
    "dataset",
    "decode_params",
    "evaluation",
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
