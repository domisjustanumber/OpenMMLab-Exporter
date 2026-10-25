"""The RTMO body7 identities: sizes, files and the published AP.

This module uses ASD-STE100 Simplified Technical English.

The family has four models: t (416x416), s, m and l (640x640). Each is a bottom-up one-stage pose
model of the mmpose RTMO project, trained on body7. The export reads the upstream configs
(decision 0007). Only line 1 of each config differs from upstream: see ``CONFIG_SOURCES.md``.

The values here come from the configs, the model-zoo metafile ``rtmo_body7.yml`` and
``mmdeploy-convert/download_files.py``. A test compares them with the configs. The checkpoint URL
is not stored here: ``rtmo.adapter`` reads it from the download manifest, so that the manifest
stays the only source.

The sidecar ``model_id`` is ``rtmo-coco17-body7`` (decision 0039). The format is
``{family}-{keypoints}`` for the only model or the default model of a keypoint output, and
``{family}-{keypoints}-{training}`` for the other models with the same keypoint output:

- The family is ``rtmo``.
- The keypoint output is ``coco17``: the COCO keypoint set with 17 points.
- The training dataset is ``body7``, from the upstream config folder ``rtmo/body7/``.

Upstream RTMO has more than one model with the COCO-17 output. The model trained only on COCO is the
default model of ``coco17``. It gets the bare id ``rtmo-coco17``. This exporter does not export it. The
body7 models use a different training set, so they need the third token ``body7``. The id of the
CrowdPose model is ``rtmo-crowdpose14``. This exporter does not export it. The sidecar folder is
``rtmo/coco17/``, and the id starts with that folder pair. skellytracker has not accepted this format.
Its gap record 0025 still proposes a suffix after the part (``{family}-{part}``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from exporter.models import MMDEPLOY_DIR

from .keypoints import KEYPOINT_COUNT

FAMILY = "rtmo-coco17-body7"
FAMILY_DISPLAY_NAME = "RTMO Body7"
SIDECAR_FILENAME = "rtmo-coco17-body7.yaml"
FAMILY_BRANCH = Path("detectors/keypoint_detectors/rtmo/coco17")
"""The family directory under the exports root: family ``rtmo``, keypoints ``coco17`` (decision 0039)."""

MODEL_CFG_DIR = MMDEPLOY_DIR / "model_cfgs"
DEPLOY_CFG_DIR = MMDEPLOY_DIR / "deploy_cfgs"

CHANNEL_ORDER = "bgr"
"""The channel order of the model input (``bgr_to_rgb`` is not set in the configs: default False)."""

MEAN = (0.0, 0.0, 0.0)
STD = (1.0, 1.0, 1.0)
"""The ``PoseDataPreprocessor`` mean and standard deviation of every config."""

NUM_CLASSES = 1
"""One class: person."""

SCORE_THRESHOLD = 0.1
"""The default score threshold of the sidecar decode (decision 0020)."""

MMPOSE_CONFIG_BASE = "https://github.com/open-mmlab/mmpose/blob/v1.3.2/configs/body_2d_keypoint/rtmo/body7/"


@dataclass(frozen=True)
class RtmoIdentity:
    """One RTMO body7 model at one input size."""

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
    keypoint_count: int = KEYPOINT_COUNT
    family: str = FAMILY

    @property
    def num_classes(self) -> int:
        return NUM_CLASSES

    @property
    def channel_order(self) -> str:
        return CHANNEL_ORDER

    @property
    def all_weights(self) -> tuple[str, ...]:
        """Every checkpoint that the export loads. RTMO has no separate backbone checkpoint."""
        return (self.weights,)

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


IDENTITIES: tuple[RtmoIdentity, ...] = (
    RtmoIdentity(
        size_key="t",
        model_id="rtmo-coco17-body7-t",
        display_name="RTMO Body7 T",
        input_height=416,
        input_width=416,
        weights="rtmo-t_8xb32-600e_body7-416x416-f48f75cb_20231219.pth",
        model_cfg="rtmo-t_8xb32-600e_body7-416x416.py",
        deploy_cfg="pose-detection_rtmo_onnxruntime_dynamic-416x416.py",
        published_ap=0.574,
        size_rank=0,
    ),
    RtmoIdentity(
        size_key="s",
        model_id="rtmo-coco17-body7-s",
        display_name="RTMO Body7 S",
        input_height=640,
        input_width=640,
        weights="rtmo-s_8xb32-600e_body7-640x640-dac2bf74_20231211.pth",
        model_cfg="rtmo-s_8xb32-600e_body7-640x640.py",
        deploy_cfg="pose-detection_rtmo_onnxruntime_dynamic-640x640.py",
        published_ap=0.686,
        size_rank=1,
    ),
    RtmoIdentity(
        size_key="m",
        model_id="rtmo-coco17-body7-m",
        display_name="RTMO Body7 M",
        input_height=640,
        input_width=640,
        weights="rtmo-m_16xb16-600e_body7-640x640-39e78cc4_20231211.pth",
        model_cfg="rtmo-m_16xb16-600e_body7-640x640.py",
        deploy_cfg="pose-detection_rtmo_onnxruntime_dynamic-640x640.py",
        published_ap=0.726,
        size_rank=2,
    ),
    RtmoIdentity(
        size_key="l",
        model_id="rtmo-coco17-body7-l",
        display_name="RTMO Body7 L",
        input_height=640,
        input_width=640,
        weights="rtmo-l_16xb16-600e_body7-640x640-b37118ce_20231211.pth",
        model_cfg="rtmo-l_16xb16-600e_body7-640x640.py",
        deploy_cfg="pose-detection_rtmo_onnxruntime_dynamic-640x640.py",
        published_ap=0.748,
        size_rank=3,
    ),
)

BY_SIZE = {identity.size_key: identity for identity in IDENTITIES}


def artifact_stem(identity: RtmoIdentity, batch: int, precision: str) -> str:
    """Return the artifact file stem, for example ``rtmo-coco17-body7-m_b3_fp32``."""
    return f"{identity.model_id}_b{batch}_{precision}"


__all__ = [
    "BY_SIZE",
    "CHANNEL_ORDER",
    "FAMILY",
    "FAMILY_BRANCH",
    "FAMILY_DISPLAY_NAME",
    "IDENTITIES",
    "MEAN",
    "NUM_CLASSES",
    "SCORE_THRESHOLD",
    "SIDECAR_FILENAME",
    "STD",
    "RtmoIdentity",
    "artifact_stem",
]
