"""The family fields of the ``rtmpose-coco17-body7`` sidecar.

``POINT_NAMES`` and ``LINKS`` are ``keypoint_info`` and ``skeleton_info`` of mmpose
``configs/_base_/datasets/coco.py`` at 5408bc76. They equal the body part of the RTMW lists.
"""

from openmmlab_exporter.families import rtmpose
from openmmlab_exporter.families.rtmpose import INPUT, OUTPUT_SEMANTICS, ROLE  # noqa: F401
from openmmlab_exporter.families.rtmw_wholebody133 import sidecar as rtmw

DISPLAY_NAME = "RTMPose Body (COCO 17)"
LANDMARK_SCHEMA = "COCO17"
SCORE_FIT = {"dataset": "COCO 2017", "split": "val", "recipe": "score-map-fit-v1", "unannotated_points": []}
SCORE_MAPS = {}
POINT_NAMES = rtmw.POINT_NAMES[:17]
LINKS = rtmw.LINKS[:19]
LICENSE = rtmpose.license_block(rtmpose.COCO_KEYPOINTS)


def keypoint_block() -> dict:
    return rtmpose.keypoint_block(LANDMARK_SCHEMA, POINT_NAMES, LINKS)
