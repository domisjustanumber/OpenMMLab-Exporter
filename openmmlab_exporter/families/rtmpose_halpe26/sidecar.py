"""The family fields of the ``rtmpose-halpe26`` sidecar.

``POINT_NAMES`` and ``LINKS`` are ``keypoint_info`` and ``skeleton_info`` of mmpose
``configs/_base_/datasets/halpe26.py`` at 5408bc76, in index order.
"""

from openmmlab_exporter.families import rtmpose
from openmmlab_exporter.families.rtmpose import INPUT, OUTPUT_SEMANTICS, ROLE  # noqa: F401
from openmmlab_exporter.families.rtmw_wholebody133 import sidecar as rtmw

DISPLAY_NAME = "RTMPose Body (Halpe 26)"
LANDMARK_SCHEMA = "Halpe26"
# neck and hip have no label in halpe_val_v1.json (ADR-3BPD).
SCORE_FIT = {"dataset": "Halpe-FullBody", "split": "val", "recipe": "score-map-fit-v1",
             "unannotated_points": ["neck", "hip"]}
SCORE_MAPS = {}
POINT_NAMES = [*rtmw.POINT_NAMES[:17], "head", "neck", "hip", "left_big_toe", "right_big_toe",
               "left_small_toe", "right_small_toe", "left_heel", "right_heel"]
LINKS = [("left_ankle", "left_knee"), ("left_knee", "left_hip"), ("left_hip", "hip"),
         ("right_ankle", "right_knee"), ("right_knee", "right_hip"), ("right_hip", "hip"),
         ("head", "neck"), ("neck", "hip"), ("neck", "left_shoulder"), ("left_shoulder", "left_elbow"),
         ("left_elbow", "left_wrist"), ("neck", "right_shoulder"), ("right_shoulder", "right_elbow"),
         ("right_elbow", "right_wrist"), ("left_eye", "right_eye"), ("nose", "left_eye"), ("nose", "right_eye"),
         ("left_eye", "left_ear"), ("right_eye", "right_ear"), ("left_ear", "left_shoulder"),
         ("right_ear", "right_shoulder"), ("left_ankle", "left_big_toe"), ("left_ankle", "left_small_toe"),
         ("left_ankle", "left_heel"), ("right_ankle", "right_big_toe"), ("right_ankle", "right_small_toe"),
         ("right_ankle", "right_heel")]
# Each start checkpoint is a body7 checkpoint of the COCO person keypoints.
LICENSE = rtmpose.license_block(rtmpose.COCO_WHOLEBODY, rtmpose.COCO_PRETRAINING)


def keypoint_block() -> dict:
    return rtmpose.keypoint_block(LANDMARK_SCHEMA, POINT_NAMES, LINKS)
