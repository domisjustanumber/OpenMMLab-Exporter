"""The ``yolox-person.yaml`` sidecar document (sidecar spec 2.0.0).

This module uses ASD-STE100 Simplified Technical English.

The spec is ``specs/model-sidecar/`` of the skellytracker checkout. It is normative.
:func:`build_sidecar` returns plain data. It does not scan a directory, read a graph or write a file.
The pipeline gives the valid, unblocked artifacts of the published batch. Each entry has
``identity``, ``batch``, ``precision``, ``path``, ``sha256`` and ``output_shapes``
(``pipeline.family.SidecarArtifact``).

The function returns the document without ``schema_version``, ``source`` and ``batching``. The
pipeline adds these three keys and checks the artifacts against the files.

The values come from the constants of this package:

- ``input``: the input name of ``contract.py`` and the letterbox of ``preprocess.py``. The contract
  checks that every artifact has a float32 input and float32 outputs, also fp16 (``keep_io_types``).
  Thus ``dtype`` is ``float32`` for each precision.
- ``object.classes``: ``[person]``. The graph keeps only head class 0 (decision 0058), so the
  ``scores`` output has one class, with the class index 0.
- ``object.decode.nms``: the upstream ``test_cfg`` (``identity.TEST_CFG``): ``score_thr=0.01`` and
  ``iou_threshold=0.65``.
- ``object.decode.clamp_boxes``, ``object.decode.min_box_size`` and
  ``object.decode.nms.post_nms_top_k``: the upstream YOLOX post-process. See :data:`CLAMP_BOXES`.
- ``object.decode.min_score``: 0.7, the spec default. It is host policy, not an upstream value.
- ``license``: the constant of ``license.py`` (skellytracker ADR-SE3Y, ADR-EC75). It comes directly
  after ``role`` and before ``input``.

The names follow the sidecar vocabulary of skellytracker ADR-88WQ: the ``object`` block holds
``classes`` and ``decode``, with ``box_space`` and ``min_score``.

The adapter sets ``capabilities["sidecar"]`` to False (decision 0050). Thus the run writes no
``yolox-person.yaml`` yet. ``capabilities["sidecar_writer"]`` is True: this writer follows spec 2.0.0.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from . import preprocess
from .contract import INPUT_NAME, OUTPUT_NAMES
from .identity import FAMILY, FAMILY_DISPLAY_NAME, IDENTITIES, TEST_CFG
from .license import license_block

ROLE = ("object_detector",)

GRAPH_DTYPE = "float32"
"""The element type of the input and of both outputs, for each precision (``contract.py``)."""

BOXES_OUTPUT, SCORES_OUTPUT = OUTPUT_NAMES

CLASSES: tuple[str, ...] = ("person",)
"""``object.classes``: the one class that ``scores`` keeps (head class 0, decision 0058). Its index is 0."""

MIN_SCORE = 0.7
"""The spec default of ``object.decode.min_score``. It is host policy, not an upstream value."""

# The upstream post-process: mmdet 3.3.0 in the image domscott/openmmlab-exporter:df-dcab32049439,
# /usr/local/lib/python3.8/dist-packages/mmdet/models/dense_heads/yolox_head.py.
# - YOLOXHead.predict_by_feat (lines 231-324) and YOLOXHead._bbox_post_process (lines 351-397) replace
#   the methods of BaseDenseHead. _bbox_post_process only divides the boxes by scale_factor (lines
#   386-389) and runs batched_nms with cfg.nms (lines 391-396). It does not clip the boxes. It has no
#   min_bbox_size filter and no max_per_img cap. (BaseDenseHead._bbox_post_process has both, at
#   base_dense_head.py lines 476-490. YOLOXHead does not call it.) _bbox_decode (lines 326-349) does
#   not clip. SingleStageDetector.predict adds no clip.
# - The test_cfg of the six configs has no max_per_img and no min_bbox_size (identity.TEST_CFG).
# - mmcv 2.1.0 batched_nms (mmcv/ops/nms.py, lines 216-334) is per class (class_agnostic False). It
#   has no cap (max_num -1).
CLAMP_BOXES = False
"""The upstream does not clip the boxes. The default of the spec is True, so the sidecar writes False."""

CLASS_AGNOSTIC = False
"""mmcv ``batched_nms`` is per class. With one class (no class source), both values are equivalent."""


def _dtype_map(precisions: Sequence[str]) -> dict[str, str]:
    # V-common.input-2 and V-common.outputs-2: the keys cover the precisions of precision_artifacts.
    return {precision: GRAPH_DTYPE for precision in precisions}


def _input_block(precisions: Sequence[str]) -> dict[str, Any]:
    return {
        "name": INPUT_NAME,
        "dtype": _dtype_map(precisions),
        "color_format": preprocess.COLOR_FORMAT,
        "normalization": preprocess.NORMALIZATION,
        "resize": dict(preprocess.RESIZE),
    }


def _output_blocks(precisions: Sequence[str]) -> list[dict[str, Any]]:
    # The row count A depends on the size, so it is -1 at the family level (common.outputs).
    return [
        {"name": BOXES_OUTPUT, "dtype": _dtype_map(precisions), "shape": [-1, -1, 4], "semantic": "boxes"},
        {"name": SCORES_OUTPUT, "dtype": _dtype_map(precisions), "shape": [-1, -1], "semantic": "scores"},
    ]


def _decode_block() -> dict[str, Any]:
    # No post_nms_top_k: the upstream keeps all survivors. No min_box_size: the upstream drops no box
    # for its size. The document omits a field that has no value (format.composition: no null).
    nms = {
        "iou_threshold": float(TEST_CFG["nms"]["iou_threshold"]),
        "score_threshold": float(TEST_CFG["score_thr"]),
        "class_agnostic": CLASS_AGNOSTIC,
    }
    # V-post.object.decode-9: the sidecar has no class source (no class_field, no class_logits_output),
    # so object.classes has one class. No keep_classes: the host keeps each row of that class.
    return {
        "selection": "nms",
        "boxes_output": BOXES_OUTPUT,
        "scores_output": SCORES_OUTPUT,
        "box_format": "xyxy",
        "box_space": "pixel",
        "min_score": MIN_SCORE,
        "clamp_boxes": CLAMP_BOXES,
        "nms": nms,
    }


def _object_block() -> dict[str, Any]:
    """The ``object`` block: ``classes`` and ``decode`` (``post.object.decode``)."""
    return {"classes": list(CLASSES), "decode": _decode_block()}


def build_sidecar(
    artifacts: Sequence[Mapping[str, Any]], precisions: Sequence[str] = ("fp32", "fp16")
) -> dict[str, Any]:
    """Return the sidecar document of the family, without ``schema_version``, ``source`` and ``batching``.

    *artifacts* are the entries of one batch. *precisions* gives the order of the precision keys. The
    sizes follow the size rank of the identities (n, t, s, m, l, x). The first size is the default
    size of a host. A size with no artifact is not in the document.

    Raise ``ValueError`` when *artifacts* is empty, has more than one batch, has an identity of another
    family or a precision that is not in *precisions*, or has two entries for one size and precision.
    """
    if not artifacts:
        raise ValueError(f"{FAMILY}: the sidecar needs at least one artifact (V-common.sizes_and_artifacts-1)")
    batches = sorted({int(entry["batch"]) for entry in artifacts})
    if len(batches) != 1:
        # V-common.sizes_and_artifacts-12: one batch form for the whole sidecar.
        raise ValueError(f"{FAMILY}: the artifacts have more than one batch: {batches}")
    by_size: dict[str, dict[str, Mapping[str, Any]]] = {}
    for entry in artifacts:
        identity, precision = entry["identity"], str(entry["precision"])
        if identity not in IDENTITIES:
            raise ValueError(f"{FAMILY}: {getattr(identity, 'model_id', identity)!r} is not an identity of the family")
        if precision not in precisions:
            raise ValueError(f"{FAMILY}: the precision {precision!r} is not one of {list(precisions)}")
        slot = by_size.setdefault(identity.size_key, {})
        if precision in slot:
            raise ValueError(f"{FAMILY}: two artifacts for size {identity.size_key} {precision}")
        slot[precision] = entry

    present = [precision for precision in precisions if any(precision in slot for slot in by_size.values())]
    sizes: dict[str, Any] = {}
    for identity in sorted(IDENTITIES, key=lambda item: item.size_rank):
        slot = by_size.get(identity.size_key)
        if not slot:
            continue
        ordered = [precision for precision in precisions if precision in slot]
        height, width = identity.input_height, identity.input_width
        sizes[identity.size_key] = {
            # V-common.sizes_and_artifacts-2 and -4: the batch axis is -1, and shape[2:4] == target_size.
            "input": {"shape": [-1, 3, height, width], "resize": {"target_size": [height, width]}},
            "onnx": {
                "precision_artifacts": {
                    precision: {"filename": slot[precision]["path"].name, "sha256": str(slot[precision]["sha256"])}
                    for precision in ordered
                },
                # V-common.sizes_and_artifacts-8: one shape for each output, from the graph. The pipeline
                # checks that every precision of the size has these shapes.
                "output_shapes": [list(shape) for shape in slot[ordered[0]]["output_shapes"]],
            },
        }

    return {
        "model_id": FAMILY,
        "display_name": FAMILY_DISPLAY_NAME,
        "role": list(ROLE),
        "license": license_block(),  # skellytracker ADR-SE3Y: after role, before input (ADR-EC75)
        "input": _input_block(present),
        "outputs": _output_blocks(present),
        "object": _object_block(),
        "sizes": sizes,
    }


__all__ = [
    "BOXES_OUTPUT",
    "CLAMP_BOXES",
    "CLASSES",
    "CLASS_AGNOSTIC",
    "GRAPH_DTYPE",
    "MIN_SCORE",
    "ROLE",
    "SCORES_OUTPUT",
    "build_sidecar",
]
