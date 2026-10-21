"""The RTMDet-person identities: sizes, files, published AP and decode settings.

This module uses ASD-STE100 Simplified Technical English.

The family has two models: nano (320x320) and medium (640x640). Each is a person-only detector
from the mmpose RTMPose project. The export reads the upstream configs unchanged (decision 0007).
The values here agree with the download manifest ``mmdeploy-convert/download_files.py`` and with
``mmdeploy-convert/CONFIG_SOURCES.md``.

The weights are in the Docker image under ``/data/pth``. The checkout copy of ``pth/`` is a build
input only. The checkpoint URL is not stored here: ``rtmdet_person.adapter`` reads it from the
download manifest, so that the manifest stays the only source.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from exporter.models import MMDEPLOY_DIR

FAMILY = "rtmdet-person"
FAMILY_DISPLAY_NAME = "RTMDet Person"
SIDECAR_FILENAME = "rtmdet-person.yaml"
FAMILY_BRANCH = Path("detectors/object_detectors/rtmdet-person")
"""The family directory under the exports root."""

MODEL_CFG_DIR = MMDEPLOY_DIR / "model_cfgs"
DEPLOY_CFG_DIR = MMDEPLOY_DIR / "deploy_cfgs"

CHANNEL_ORDER = "bgr"
"""The channel order of the model input (``bgr_to_rgb=False`` in the upstream config)."""

STRIDES = (8, 16, 32)
"""The feature strides of the RTMDet head. They give the anchor count."""

PUBLISHED_AP_TOLERANCE = 0.01
"""A source AP farther than this from ``published_ap`` means the evaluation is wrong (0002)."""

NMS = {"iou_threshold": 0.6, "score_threshold": 0.05, "post_nms_top_k": 100}
"""The host NMS settings: the upstream ``test_cfg`` of the person configs. They go into the sidecar."""

MMDET_TEST_CFG: dict[str, Any] = {
    "nms_pre": 1000,
    "min_bbox_size": 0,
    "score_thr": 0.05,
    "nms": {"type": "nms", "iou_threshold": 0.6},
    "max_per_img": 100,
}
"""The mmdet ``test_cfg`` of the person configs, as the source pass uses it (``decode`` of the source)."""

NUM_CLASSES = 1
"""One class: person. The mmdet label 0 is COCO category 1."""

MMPOSE_CONFIG_BASE = "https://github.com/open-mmlab/mmpose/blob/v1.3.2/projects/rtmpose/rtmdet/person/"


@dataclass(frozen=True)
class RtmdetPersonIdentity:
    """One RTMDet-person model at one input size."""

    size_key: str
    model_id: str
    display_name: str
    input_height: int
    input_width: int
    weights: str
    model_cfg: str
    deploy_cfg: str
    published_ap: float
    size_rank: int
    backbone_weights: tuple[str, ...] = ()
    """Extra checkpoints that the config loads with ``init_cfg`` (the backbone pretraining)."""
    family: str = FAMILY

    @property
    def num_classes(self) -> int:
        return NUM_CLASSES

    @property
    def channel_order(self) -> str:
        return CHANNEL_ORDER

    @property
    def all_weights(self) -> tuple[str, ...]:
        """Every checkpoint that the export or the source pass loads."""
        return (self.weights, *self.backbone_weights)

    @property
    def model_cfg_path(self) -> Path:
        return MODEL_CFG_DIR / self.model_cfg

    @property
    def deploy_cfg_path(self) -> Path:
        return DEPLOY_CFG_DIR / self.deploy_cfg

    @property
    def config_url(self) -> str:
        """The upstream URL of the model config (``CONFIG_SOURCES.md``)."""
        return MMPOSE_CONFIG_BASE + self.model_cfg

    @property
    def anchors(self) -> int:
        """The number of anchor points of the head: the row count of ``boxes`` and ``scores``."""
        return sum((self.input_height // stride) * (self.input_width // stride) for stride in STRIDES)

    @property
    def source_subject(self) -> str:
        """The report id of the source checkpoint."""
        return f"{self.model_id}_source"


IDENTITIES: tuple[RtmdetPersonIdentity, ...] = (
    RtmdetPersonIdentity(
        size_key="nano",
        model_id="rtmdet-person-nano",
        display_name="RTMDet Person Nano",
        input_height=320,
        input_width=320,
        weights="rtmdet_nano_8xb32-100e_coco-obj365-person-05d8511e.pth",
        model_cfg="rtmdet_nano_320-8xb32_coco-person.py",
        deploy_cfg="detection_onnxruntime_dynamic-320x320.py",
        published_ap=0.403,
        size_rank=0,
    ),
    RtmdetPersonIdentity(
        size_key="medium",
        model_id="rtmdet-person-medium",
        display_name="RTMDet Person Medium",
        input_height=640,
        input_width=640,
        weights="rtmdet_m_8xb32-100e_coco-obj365-person-235e8209.pth",
        model_cfg="rtmdet_m_640-8xb32_coco-person.py",
        deploy_cfg="detection_onnxruntime_dynamic-640x640.py",
        published_ap=0.625,
        size_rank=1,
        backbone_weights=("cspnext-m_8xb256-rsb-a1-600e_in1k-ecb3bbd9.pth",),
    ),
)

BY_SIZE = {identity.size_key: identity for identity in IDENTITIES}


def artifact_stem(identity: RtmdetPersonIdentity, batch: int, precision: str) -> str:
    """Return the artifact file stem, for example ``rtmdet-person-nano_b3_fp32``."""
    return f"{identity.model_id}_b{batch}_{precision}"


__all__ = [
    "BY_SIZE",
    "CHANNEL_ORDER",
    "FAMILY",
    "FAMILY_BRANCH",
    "FAMILY_DISPLAY_NAME",
    "IDENTITIES",
    "MMDET_TEST_CFG",
    "NMS",
    "NUM_CLASSES",
    "PUBLISHED_AP_TOLERANCE",
    "SIDECAR_FILENAME",
    "RtmdetPersonIdentity",
    "artifact_stem",
]
