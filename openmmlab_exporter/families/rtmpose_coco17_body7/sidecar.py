"""The family fields of the ``rtmpose-coco17-body7`` sidecar.

The points and the links are ``keypoint_info`` and ``skeleton_info`` of mmpose
``configs/_base_/datasets/coco.py`` at 5408bc76. They equal the body part of the RTMW lists.
"""

from openmmlab_exporter.families import rtmpose
from openmmlab_exporter.families.rtmw_wholebody133.sidecar import LINKS, POINT_NAMES
from openmmlab_exporter.families.topdown import INPUT, OUTPUT_SEMANTICS, ROLE, SECTIONS  # noqa: F401

DISPLAY_NAME = "RTMPose Body (COCO 17)"
SCORE_FIT = {"dataset": "COCO 2017", "split": "val", "recipe": "score-map-fit-v1", "unannotated_points": []}
SCORE_MAPS = {
    "t": {"method": "logistic", "a": 7.3339, "b": -3.4629},
    "s": {"method": "logistic", "a": 7.5947, "b": -3.6447},
    "m-256": {"method": "logistic", "a": 7.9953, "b": -3.9471},
    "l-256": {"method": "logistic", "a": 8.1163, "b": -4.1795},
    "m-384": {"method": "logistic", "a": 8.5246, "b": -4.2781},
    "l-384": {"method": "logistic", "a": 8.9822, "b": -4.6977},
    "x": {"method": "logistic", "a": 9.0628, "b": -5.0563},
}
BLOCKS = rtmpose.body_blocks("COCO17", POINT_NAMES[:17], LINKS[:19])
LICENSE = rtmpose.body7_license("COCO 2017 (person keypoints)")
