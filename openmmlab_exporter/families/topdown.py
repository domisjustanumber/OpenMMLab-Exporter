"""The sidecar fields that each top-down SimCC family of mmpose shares. The intake gives the upstream evidence of each value."""

ROLE = ["keypoint_detector"]
# GetBBoxCenterScale(padding=1.25) + TopdownAffine(input_size); PoseDataPreprocessor ImageNet mean/std, bgr_to_rgb.
INPUT = {
    "color_format": "rgb",
    "normalization": "imagenet",
    "resize": {"method": "affine_crop", "interpolation": "linear",
               "crop_policy": {"expand_ratio": 1.25, "maintain_aspect_ratio": True, "pad_value": 0}},
}
OUTPUT_SEMANTICS = {"simcc_x": "simcc_x", "simcc_y": "simcc_y"}
# The sections of the spec that the fields use, after the common sections of ``sidecar/fields.py``.
SECTIONS = ["pre.resize.affine_crop", "pre.resize.interpolation", "pre.normalize",
            "post.keypoint.schema", "post.keypoint.landmark_schema", "post.keypoint.canonical_mapping",
            "post.keypoint.decode.simcc", "post.keypoint.score_map", "post.unprojection"]
# The overlay colors of ADR-EJF8 item 5.
KEYPOINT_COLOR = [0, 183, 235]
BODY_COLOR = [0, 200, 83]


def keypoint_blocks(landmark_schema: str, point_names: list, skeleton: str, links: list, parts: dict) -> dict:
    """The ``keypoint`` block with one skeleton of all ``links``, and the overlay ``parts`` of this skeleton."""
    return {"keypoint": {
        "estimator_type": "top_down",
        "geometry": "2d",
        "landmark_schema": landmark_schema,
        "point_names": list(point_names),
        "skeletons": [{"name": skeleton, "edges": [list(e) for e in links]}],
        "decode": {"method": "simcc"},
        "overlay": {"skeleton": skeleton, "keypoint_color": KEYPOINT_COLOR, "parts": parts},
    }}
