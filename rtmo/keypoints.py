"""The COCO-17 body keypoint schema of RTMO body7.

This module uses ASD-STE100 Simplified Technical English.

The names are the COCO person keypoints in COCO order. It is a port of ``exporter/coco17_schema.py``
that does not import the legacy package.
"""

from __future__ import annotations

KEYPOINT_COUNT = 17
LANDMARK_SCHEMA = "COCO17"

COCO17_TRACKED_POINTS = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)

COCO17_EDGES = (
    ("left_ankle", "left_knee"),
    ("left_knee", "left_hip"),
    ("right_ankle", "right_knee"),
    ("right_knee", "right_hip"),
    ("left_hip", "right_hip"),
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("right_shoulder", "right_elbow"),
    ("left_elbow", "left_wrist"),
    ("right_elbow", "right_wrist"),
    ("left_eye", "right_eye"),
    ("nose", "left_eye"),
    ("nose", "right_eye"),
    ("left_eye", "left_ear"),
    ("right_eye", "right_ear"),
    ("left_ear", "left_shoulder"),
    ("right_ear", "right_shoulder"),
)

__all__ = ["COCO17_EDGES", "COCO17_TRACKED_POINTS", "KEYPOINT_COUNT", "LANDMARK_SCHEMA"]
