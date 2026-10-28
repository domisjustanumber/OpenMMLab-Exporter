"""The 26 Halpe keypoints of RTMPose Halpe26: names, skeleton edges and the overlay group.

This module uses ASD-STE100 Simplified Technical English.

The names and the 27 links come from mmpose v1.3.2 ``configs/_base_/datasets/halpe26.py``
(``keypoint_info`` and ``skeleton_info``, in id order). The test dataset of every Halpe26 config reads
this file (``metainfo=dict(from_file='configs/_base_/datasets/halpe26.py')``). Points 0 to 16 are the
COCO body keypoints in COCO order. Point 17 is ``head``, 18 is ``neck`` and 19 is ``hip`` (between the
two hips). Points 20 to 25 are the feet.
"""

from __future__ import annotations

HALPE26_TRACKED_POINTS = (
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
    "head",
    "neck",
    "hip",
    "left_big_toe",
    "right_big_toe",
    "left_small_toe",
    "right_small_toe",
    "left_heel",
    "right_heel",
)

HALPE26_LINKS = (
    ("left_ankle", "left_knee"),
    ("left_knee", "left_hip"),
    ("left_hip", "hip"),
    ("right_ankle", "right_knee"),
    ("right_knee", "right_hip"),
    ("right_hip", "hip"),
    ("head", "neck"),
    ("neck", "hip"),
    ("neck", "left_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("neck", "right_shoulder"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("left_eye", "right_eye"),
    ("nose", "left_eye"),
    ("nose", "right_eye"),
    ("left_eye", "left_ear"),
    ("right_eye", "right_ear"),
    ("left_ear", "left_shoulder"),
    ("right_ear", "right_shoulder"),
    ("left_ankle", "left_big_toe"),
    ("left_ankle", "left_small_toe"),
    ("left_ankle", "left_heel"),
    ("right_ankle", "right_big_toe"),
    ("right_ankle", "right_small_toe"),
    ("right_ankle", "right_heel"),
)
"""The 27 links of ``skeleton_info``, as name pairs in link-id order."""

HALPE26_EDGES = [
    [HALPE26_TRACKED_POINTS.index(a), HALPE26_TRACKED_POINTS.index(b)] for a, b in HALPE26_LINKS
]
"""The 27 links as index pairs."""

KEYPOINT_COUNT = len(HALPE26_TRACKED_POINTS)
"""The number of keypoints: 26."""


def edge_names(edges) -> list[list[str]]:
    """Return the edges as pairs of keypoint names (the sidecar ``array[[name, name]]``)."""
    return [[HALPE26_TRACKED_POINTS[int(a)], HALPE26_TRACKED_POINTS[int(b)]] for a, b in edges]


def overlay_groups() -> dict[str, list[list[str]]]:
    """Return the overlay edge groups by name: one default group ``body`` with all 27 edges."""
    return {"body": edge_names(HALPE26_EDGES)}
