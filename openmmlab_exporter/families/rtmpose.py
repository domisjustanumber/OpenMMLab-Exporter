"""The values that the two RTMPose body families share. The export container imports this module, so it must stay valid Python 3.8."""

from . import topdown
from .datasets import license_block

# The two ScaleNorm layers sum squares, and the sum passes the fp16 limit in most sizes (ADR-5D61 item 2).
FP16_NODE_BLOCK_LIST = [f"/head/{layer}/{op}" for layer in ("mlp/mlp.0", "gau/ln") for op in ("Pow", "ReduceSum", "Pow_1")]


def body7_license(*coco: str, pretraining: tuple = ()) -> dict:
    """The license block of the "body7" checkpoints: ``coco`` names the COCO records, the other six datasets are the same.

    The backbone started from a body7 CSPNeXt checkpoint, and that one from ImageNet-1k.
    """
    imagenet = "ImageNet-1k (ILSVRC 2012)"
    return license_block(*coco, "AI Challenger (human keypoint)", "CrowdPose", "MPII Human Pose", "sub-JHMDB",
                         "Halpe-FullBody", "PoseTrack18", imagenet, pretraining=(*pretraining, imagenet))


def body_blocks(landmark_schema: str, point_names: list, links: list) -> dict:
    """The ``keypoint`` block with the one skeleton ``body``, in the body color of RTMW."""
    return topdown.keypoint_blocks(landmark_schema, point_names, "body", links, {"body": {"edge_color": topdown.BODY_COLOR}})
