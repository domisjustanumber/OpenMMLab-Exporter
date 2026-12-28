"""The family fields of the ``rtmw-wholebody133`` sidecar (ADR-EJF8). The intake gives the upstream evidence of each value.

``POINT_NAMES`` and ``LINKS`` are ``keypoint_info`` and ``skeleton_info`` of mmpose
``configs/_base_/datasets/coco_wholebody.py`` at 5408bc76, in index order. The writer code
(``openmmlab_exporter.sidecar.writer``) adds the fields that come from the ONNX files, the lineage
and the score-map fit.
"""

from openmmlab_exporter.families import topdown
from openmmlab_exporter.families.datasets import license_block
from openmmlab_exporter.families.topdown import INPUT, OUTPUT_SEMANTICS, ROLE, SECTIONS  # noqa: F401

DISPLAY_NAME = "RTMW WholeBody"
SCORE_FIT = {"dataset": "COCO-WholeBody v1.0", "split": "val", "recipe": "score-map-fit-v1",
             "unannotated_points": []}
# The method of ADR-SW09. m: decisions/scripts/rtmw_score_map_fit_m.py (ADR-CVN8);
# l-256 and l-384: decisions/scripts/rtmw_score_map_fit_l.py (ADR-462N); x-256 and x-384: ADR-XP23.
SCORE_MAPS = {
    "m": {"method": "logistic", "a": 8.1172, "b": -4.1211,
          "groups": {"body": {"a": 8.6143, "b": -4.357}, "feet": {"a": 8.7898, "b": -3.9829}}},
    "l-256": {"method": "logistic", "a": 8.2951, "b": -4.3771,
              "groups": {"body": {"a": 8.6936, "b": -4.56}, "feet": {"a": 9.1717, "b": -4.3069}}},
    "l-384": {"method": "logistic", "a": 1.1106, "b": -3.1592,
              "groups": {"body": {"a": 1.4181, "b": -4.0782}, "feet": {"a": 1.3327, "b": -3.8126},
                         "left_hand": {"a": 1.0719, "b": -2.7589}}},
    "x-256": {"method": "logistic", "a": 8.0622, "b": -4.2114,
              "groups": {"body": {"a": 7.9494, "b": -4.0804}, "feet": {"a": 7.8525, "b": -3.8727},
                         "right_hand": {"a": 8.7301, "b": -4.9361}}},
    "x-384": {"method": "logistic", "a": 0.8945, "b": -4.654,
              "groups": {"body": {"a": 0.863, "b": -4.4286}, "feet": {"a": 1.0681, "b": -5.284},
                         "right_hand": {"a": 0.9732, "b": -5.547}}},
}

POINT_NAMES = ['nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear', 'left_shoulder', 'right_shoulder',
 'left_elbow', 'right_elbow', 'left_wrist', 'right_wrist', 'left_hip', 'right_hip', 'left_knee',
 'right_knee', 'left_ankle', 'right_ankle', 'left_big_toe', 'left_small_toe', 'left_heel',
 'right_big_toe', 'right_small_toe', 'right_heel', 'face-0', 'face-1', 'face-2', 'face-3', 'face-4',
 'face-5', 'face-6', 'face-7', 'face-8', 'face-9', 'face-10', 'face-11', 'face-12', 'face-13',
 'face-14', 'face-15', 'face-16', 'face-17', 'face-18', 'face-19', 'face-20', 'face-21', 'face-22',
 'face-23', 'face-24', 'face-25', 'face-26', 'face-27', 'face-28', 'face-29', 'face-30', 'face-31',
 'face-32', 'face-33', 'face-34', 'face-35', 'face-36', 'face-37', 'face-38', 'face-39', 'face-40',
 'face-41', 'face-42', 'face-43', 'face-44', 'face-45', 'face-46', 'face-47', 'face-48', 'face-49',
 'face-50', 'face-51', 'face-52', 'face-53', 'face-54', 'face-55', 'face-56', 'face-57', 'face-58',
 'face-59', 'face-60', 'face-61', 'face-62', 'face-63', 'face-64', 'face-65', 'face-66', 'face-67',
 'left_hand_root', 'left_thumb1', 'left_thumb2', 'left_thumb3', 'left_thumb4', 'left_forefinger1',
 'left_forefinger2', 'left_forefinger3', 'left_forefinger4', 'left_middle_finger1',
 'left_middle_finger2', 'left_middle_finger3', 'left_middle_finger4', 'left_ring_finger1',
 'left_ring_finger2', 'left_ring_finger3', 'left_ring_finger4', 'left_pinky_finger1',
 'left_pinky_finger2', 'left_pinky_finger3', 'left_pinky_finger4', 'right_hand_root',
 'right_thumb1', 'right_thumb2', 'right_thumb3', 'right_thumb4', 'right_forefinger1',
 'right_forefinger2', 'right_forefinger3', 'right_forefinger4', 'right_middle_finger1',
 'right_middle_finger2', 'right_middle_finger3', 'right_middle_finger4', 'right_ring_finger1',
 'right_ring_finger2', 'right_ring_finger3', 'right_ring_finger4', 'right_pinky_finger1',
 'right_pinky_finger2', 'right_pinky_finger3', 'right_pinky_finger4']

LINKS = [('left_ankle', 'left_knee'), ('left_knee', 'left_hip'), ('right_ankle', 'right_knee'),
 ('right_knee', 'right_hip'), ('left_hip', 'right_hip'), ('left_shoulder', 'left_hip'),
 ('right_shoulder', 'right_hip'), ('left_shoulder', 'right_shoulder'),
 ('left_shoulder', 'left_elbow'), ('right_shoulder', 'right_elbow'), ('left_elbow', 'left_wrist'),
 ('right_elbow', 'right_wrist'), ('left_eye', 'right_eye'), ('nose', 'left_eye'),
 ('nose', 'right_eye'), ('left_eye', 'left_ear'), ('right_eye', 'right_ear'),
 ('left_ear', 'left_shoulder'), ('right_ear', 'right_shoulder'), ('left_ankle', 'left_big_toe'),
 ('left_ankle', 'left_small_toe'), ('left_ankle', 'left_heel'), ('right_ankle', 'right_big_toe'),
 ('right_ankle', 'right_small_toe'), ('right_ankle', 'right_heel'),
 ('left_hand_root', 'left_thumb1'), ('left_thumb1', 'left_thumb2'), ('left_thumb2', 'left_thumb3'),
 ('left_thumb3', 'left_thumb4'), ('left_hand_root', 'left_forefinger1'),
 ('left_forefinger1', 'left_forefinger2'), ('left_forefinger2', 'left_forefinger3'),
 ('left_forefinger3', 'left_forefinger4'), ('left_hand_root', 'left_middle_finger1'),
 ('left_middle_finger1', 'left_middle_finger2'), ('left_middle_finger2', 'left_middle_finger3'),
 ('left_middle_finger3', 'left_middle_finger4'), ('left_hand_root', 'left_ring_finger1'),
 ('left_ring_finger1', 'left_ring_finger2'), ('left_ring_finger2', 'left_ring_finger3'),
 ('left_ring_finger3', 'left_ring_finger4'), ('left_hand_root', 'left_pinky_finger1'),
 ('left_pinky_finger1', 'left_pinky_finger2'), ('left_pinky_finger2', 'left_pinky_finger3'),
 ('left_pinky_finger3', 'left_pinky_finger4'), ('right_hand_root', 'right_thumb1'),
 ('right_thumb1', 'right_thumb2'), ('right_thumb2', 'right_thumb3'),
 ('right_thumb3', 'right_thumb4'), ('right_hand_root', 'right_forefinger1'),
 ('right_forefinger1', 'right_forefinger2'), ('right_forefinger2', 'right_forefinger3'),
 ('right_forefinger3', 'right_forefinger4'), ('right_hand_root', 'right_middle_finger1'),
 ('right_middle_finger1', 'right_middle_finger2'), ('right_middle_finger2', 'right_middle_finger3'),
 ('right_middle_finger3', 'right_middle_finger4'), ('right_hand_root', 'right_ring_finger1'),
 ('right_ring_finger1', 'right_ring_finger2'), ('right_ring_finger2', 'right_ring_finger3'),
 ('right_ring_finger3', 'right_ring_finger4'), ('right_hand_root', 'right_pinky_finger1'),
 ('right_pinky_finger1', 'right_pinky_finger2'), ('right_pinky_finger2', 'right_pinky_finger3'),
 ('right_pinky_finger3', 'right_pinky_finger4')]

LICENSE = license_block(
    "COCO-WholeBody", "AI Challenger (human keypoint)", "CrowdPose", "MPII Human Pose", "sub-JHMDB",
    "Halpe-FullBody", "PoseTrack18", "Human-Art", "UBody", "WFLW", "300W", "COFW", "LaPa", "InterHand2.6M",
    "COCO 2017 (person keypoints)", "ImageNet-1k (ILSVRC 2012)",
    pretraining=("COCO 2017 (person keypoints)", "ImageNet-1k (ILSVRC 2012)"),
)

# The iBUG 300-W 68-point outlines of dlib v19.24 render_face_detections.h:38-76 (secondary), on
# face-0 to face-67: (first, last, closed). Exporter choice of ADR-EJF8 item 5; mmpose has no face link.
FACE_OUTLINES = [(0, 16, False), (17, 21, False), (22, 26, False), (27, 30, False), (30, 35, True),
                 (36, 41, True), (42, 47, True), (48, 59, True), (60, 67, True)]
FACE_EDGES = [edge for first, last, closed in FACE_OUTLINES
              for edge in [(f"face-{i}", f"face-{i + 1}") for i in range(first, last)]
              + ([(f"face-{last}", f"face-{first}")] if closed else [])]
# The overlay parts (ADR-EJF8 item 5): the edges and the edge color. White is the color of the face points in the mmpose metainfo.
PARTS = {name: {"edges": [list(e) for e in edges], "edge_color": color} for name, edges, color in (
    ("body", LINKS[:25], topdown.BODY_COLOR), ("face", FACE_EDGES, [255, 255, 255]),
    ("left_hand", LINKS[25:45], [0, 130, 200]), ("right_hand", LINKS[45:65], [255, 82, 82]))}
BLOCKS = topdown.keypoint_blocks("COCO_WholeBody", POINT_NAMES, "wholebody", LINKS + FACE_EDGES, PARTS)
