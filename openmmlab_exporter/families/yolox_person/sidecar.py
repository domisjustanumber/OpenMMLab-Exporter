"""The family fields of the ``yolox-person`` sidecar (ADR-EJF8). The intake gives the upstream evidence of each value.

The writer code (``openmmlab_exporter.sidecar.writer``) adds the fields that come from the ONNX
files and from the lineage: the input name and dtypes, the output dtypes, the batching and the sizes.
"""

from openmmlab_exporter.families.datasets import license_block

DISPLAY_NAME = "YOLOX Person"
ROLE = ["object_detector"]
# mmdet Resize(keep_ratio=True) + Pad(pad_to_square=True, pad_val=114), no mean and no std, BGR.
INPUT = {
    "color_format": "bgr",
    "normalization": "none",
    "resize": {"method": "letterbox", "pad_position": "top_left", "rounding": "half_up", "pad_value": 114,
               "interpolation": "linear"},
}
OUTPUT_SEMANTICS = {"boxes": "boxes", "scores": "scores"}
# The sections of the spec that the fields use, after the common sections of ``sidecar/fields.py``.
SECTIONS = ["pre.resize.letterbox", "pre.resize.interpolation", "pre.normalize", "post.object.outputs", "post.object.decode",
            "post.object.selection.nms", "post.unprojection"]
# test_cfg score_thr=0.01, nms iou_threshold=0.65; no clip and no size filter upstream.
# min_score 0.7 is the host default of post.object.decode, written out; it is not an upstream key.
BLOCKS = {"object": {
    "classes": ["person"],
    "decode": {
        "selection": "nms",
        "boxes_output": "boxes",
        "scores_output": "scores",
        "box_format": "xyxy",
        "box_space": "pixel",
        "min_score": 0.7,
        "clamp_boxes": False,
        "nms": {"iou_threshold": 0.65, "score_threshold": 0.01, "class_agnostic": False},
    },
}}
SCORE_MAPS = {}  # no SimCC output
LICENSE = license_block("COCO 2017 (train2017, person annotations)", "Human-Art")
