"""The sidecar fields that the two RTMPose body families share. The intake gives the upstream evidence of each value."""

from openmmlab_exporter.families.rtmw_wholebody133 import sidecar as rtmw

ROLE = ["keypoint_detector"]
# The same test pipeline and data preprocessor as RTMW: GetBBoxCenterScale, TopdownAffine, ImageNet mean/std, bgr_to_rgb.
INPUT = rtmw.INPUT
OUTPUT_SEMANTICS = rtmw.OUTPUT_SEMANTICS

_RTMW_DATA = {d["name"]: d for d in rtmw.LICENSE["training_data"]}
COCO_PRETRAINING = _RTMW_DATA["COCO 2017 (person keypoints)"]


def license_block(*coco: dict) -> dict:
    """The license block of the "body7" checkpoints: ``coco`` has the COCO records, the other six datasets are the same.

    The license pages were read on 2026-11-06 for RTMW (ADR-9KJ9 item 8). The backbone started from a body7
    CSPNeXt checkpoint, and that one from ImageNet-1k.
    """
    names = ("AI Challenger (human keypoint)", "CrowdPose", "MPII Human Pose", "sub-JHMDB", "Halpe-FullBody", "PoseTrack18")
    return {"model": rtmw.LICENSE["model"],
            "training_data": [*coco, *(_RTMW_DATA[n] for n in names), _RTMW_DATA["ImageNet-1k (ILSVRC 2012)"]]}


COCO_KEYPOINTS = {**COCO_PRETRAINING, "use": "training"}
COCO_WHOLEBODY = _RTMW_DATA["COCO-WholeBody"]


def keypoint_block(landmark_schema: str, point_names: list, links: list) -> dict:
    """The ``keypoint`` block: top-down SimCC, the upstream links, and the RTMW body colors (ADR-9KJ9 item 5)."""
    return {
        "estimator_type": "top_down",
        "geometry": "2d",
        "landmark_schema": landmark_schema,
        "point_names": list(point_names),
        "skeletons": [{"name": "body", "edges": [list(e) for e in links]}],
        "decode": {"method": "simcc"},
        "overlay": {"skeleton": "body", "keypoint_color": rtmw.KEYPOINT_COLOR,
                    "parts": {"body": {"edge_color": rtmw.OVERLAY_PARTS[0][2]}}},
    }
