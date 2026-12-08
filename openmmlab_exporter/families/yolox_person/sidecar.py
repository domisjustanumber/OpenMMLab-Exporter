"""The family fields of the ``yolox-person`` sidecar (ADR-XG3E). The intake gives the upstream evidence of each value.

The writer code (``openmmlab_exporter.sidecar.writer``) adds the fields that come from the ONNX
files and from the lineage: the input name and dtypes, the output dtypes, the batching and the sizes.
"""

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
# test_cfg score_thr=0.01, nms iou_threshold=0.65; no clip and no size filter upstream.
# min_score 0.7 is the host default of post.object.decode, written out; it is not an upstream key.
OBJECT = {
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
}
# The license pages were read on 2026-11-06 (the intake gives each source).
LICENSE = {'model': {'id': 'Apache-2.0', 'url': 'https://github.com/open-mmlab/mmpose/blob/v1.3.2/LICENSE'},
 'training_data': [{'name': 'COCO 2017 (train2017, person annotations)',
                    'url': 'https://cocodataset.org/',
                    'use': 'training',
                    'license': {'id': 'CC-BY-4.0 AND LicenseRef-COCO-Images',
                                'url': 'https://cocodataset.org/#termsofuse'}},
                   {'name': 'Human-Art',
                    'url': 'https://idea-research.github.io/HumanArt/',
                    'use': 'training',
                    'license': {'id': 'CC-BY-NC-SA-4.0',
                                'url': 'https://docs.google.com/document/d/19j-6GFOCYBDU4CxwRSKgORndse_j5iHGK0RCJ2TvXNQ/edit?usp=sharing'}}]}
