"""The 133 COCO-WholeBody keypoints of RTMW: names, skeleton edges and overlay groups.

This module uses ASD-STE100 Simplified Technical English.

The names come from rtmlib ``coco133``. The first 17 points
are the COCO body keypoints in COCO order. Points 17 to 22 are the feet, 23 to 90 the face, 91 to 111
the left hand and 112 to 132 the right hand.

The skeleton has the 65 mmpose links and then 65 face edges. The face edges are an exporter choice
(ADR-DQ8A).
"""

from __future__ import annotations

WHOLEBODY133_TRACKED_POINTS = (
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
    "left_big_toe",
    "left_small_toe",
    "left_heel",
    "right_big_toe",
    "right_small_toe",
    "right_heel",
    "face-0",
    "face-1",
    "face-2",
    "face-3",
    "face-4",
    "face-5",
    "face-6",
    "face-7",
    "face-8",
    "face-9",
    "face-10",
    "face-11",
    "face-12",
    "face-13",
    "face-14",
    "face-15",
    "face-16",
    "face-17",
    "face-18",
    "face-19",
    "face-20",
    "face-21",
    "face-22",
    "face-23",
    "face-24",
    "face-25",
    "face-26",
    "face-27",
    "face-28",
    "face-29",
    "face-30",
    "face-31",
    "face-32",
    "face-33",
    "face-34",
    "face-35",
    "face-36",
    "face-37",
    "face-38",
    "face-39",
    "face-40",
    "face-41",
    "face-42",
    "face-43",
    "face-44",
    "face-45",
    "face-46",
    "face-47",
    "face-48",
    "face-49",
    "face-50",
    "face-51",
    "face-52",
    "face-53",
    "face-54",
    "face-55",
    "face-56",
    "face-57",
    "face-58",
    "face-59",
    "face-60",
    "face-61",
    "face-62",
    "face-63",
    "face-64",
    "face-65",
    "face-66",
    "face-67",
    "left_hand_root",
    "left_thumb1",
    "left_thumb2",
    "left_thumb3",
    "left_thumb4",
    "left_forefinger1",
    "left_forefinger2",
    "left_forefinger3",
    "left_forefinger4",
    "left_middle_finger1",
    "left_middle_finger2",
    "left_middle_finger3",
    "left_middle_finger4",
    "left_ring_finger1",
    "left_ring_finger2",
    "left_ring_finger3",
    "left_ring_finger4",
    "left_pinky_finger1",
    "left_pinky_finger2",
    "left_pinky_finger3",
    "left_pinky_finger4",
    "right_hand_root",
    "right_thumb1",
    "right_thumb2",
    "right_thumb3",
    "right_thumb4",
    "right_forefinger1",
    "right_forefinger2",
    "right_forefinger3",
    "right_forefinger4",
    "right_middle_finger1",
    "right_middle_finger2",
    "right_middle_finger3",
    "right_middle_finger4",
    "right_ring_finger1",
    "right_ring_finger2",
    "right_ring_finger3",
    "right_ring_finger4",
    "right_pinky_finger1",
    "right_pinky_finger2",
    "right_pinky_finger3",
    "right_pinky_finger4",
)

WHOLEBODY133_EDGES = [
    [15, 13],
    [13, 11],
    [16, 14],
    [14, 12],
    [11, 12],
    [5, 11],
    [6, 12],
    [5, 6],
    [5, 7],
    [6, 8],
    [7, 9],
    [8, 10],
    [1, 2],
    [0, 1],
    [0, 2],
    [1, 3],
    [2, 4],
    [3, 5],
    [4, 6],
    [15, 17],
    [15, 18],
    [15, 19],
    [16, 20],
    [16, 21],
    [16, 22],
    [91, 92],
    [92, 93],
    [93, 94],
    [94, 95],
    [91, 96],
    [96, 97],
    [97, 98],
    [98, 99],
    [91, 100],
    [100, 101],
    [101, 102],
    [102, 103],
    [91, 104],
    [104, 105],
    [105, 106],
    [106, 107],
    [91, 108],
    [108, 109],
    [109, 110],
    [110, 111],
    [112, 113],
    [113, 114],
    [114, 115],
    [115, 116],
    [112, 117],
    [117, 118],
    [118, 119],
    [119, 120],
    [112, 121],
    [121, 122],
    [122, 123],
    [123, 124],
    [112, 125],
    [125, 126],
    [126, 127],
    [127, 128],
    [112, 129],
    [129, 130],
    [130, 131],
    [131, 132],
]  # the 65 links of mmpose v1.3.2 coco_wholebody.py skeleton_info; no link has a face point

FACE_OFFSET = 23
"""The index of ``face-0``."""

# The iBUG 300-W 68-point polylines of dlib v19.24 render_face_detections.h:38-76 (an exporter choice).
# A closed polyline also joins its last point to its first point.
_FACE_POLYLINES = (
    (range(0, 17), False),  # jaw
    (range(17, 22), False),  # brow
    (range(22, 27), False),  # brow
    (range(27, 31), False),  # nose bridge
    (range(30, 36), True),  # lower nose, from the nose tip
    (range(36, 42), True),  # eye
    (range(42, 48), True),  # eye
    (range(48, 60), True),  # outer lips
    (range(60, 68), True),  # inner lips
)

FACE_EDGES = [
    [FACE_OFFSET + a, FACE_OFFSET + b]
    for points, closed in _FACE_POLYLINES
    for a, b in zip(points, [*points[1:], *([points[0]] if closed else [])])
]
"""The 65 face edges. The face points are ``face-0`` to ``face-67`` (indexes 23 to 90)."""

WHOLEBODY133_EDGES += FACE_EDGES  # the skeleton: the 65 mmpose links, then the 65 face edges

KEYPOINT_COUNT = len(WHOLEBODY133_TRACKED_POINTS)
"""The number of keypoints: 133."""

BODY_MAX_INDEX = 22
LEFT_HAND_RANGE = (91, 111)
RIGHT_HAND_MIN_INDEX = 112


def edge_names(edges) -> list[list[str]]:
    """Return the edges as pairs of keypoint names (the sidecar ``array[[name, name]]``)."""
    return [
        [WHOLEBODY133_TRACKED_POINTS[int(a)], WHOLEBODY133_TRACKED_POINTS[int(b)]]
        for a, b in edges
    ]


def overlay_groups() -> dict[str, list[list[str]]]:
    """Return the overlay edge groups by name: ``body``, ``face``, ``left_hand`` and ``right_hand``."""
    low, high = LEFT_HAND_RANGE
    return {
        "body": edge_names([e for e in WHOLEBODY133_EDGES if max(e) <= BODY_MAX_INDEX]),
        "face": edge_names(FACE_EDGES),
        "left_hand": edge_names([e for e in WHOLEBODY133_EDGES if low <= min(e) and max(e) <= high]),
        "right_hand": edge_names([e for e in WHOLEBODY133_EDGES if min(e) >= RIGHT_HAND_MIN_INDEX]),
    }
