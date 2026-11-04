"""The YOLOX-person identities: six sizes with their files, input sizes and ``_base_`` chains.

This module uses ASD-STE100 Simplified Technical English.

The family has six models: n and t at 416x416, and s, m, l and x at 640x640. Each is a YOLOX detector
from the mmpose RTMPose project (``projects/rtmpose/yolox/humanart/``), trained on COCO plus Human-Art.
The head has 80 classes. Only class 0 (person) is trained, so the export keeps the class-0 scores
only (decision 0058). The export reads the upstream configs unchanged (decision 0007). The six files
are byte copies with the upstream names, because the configs inherit from each other with relative
``_base_`` paths: t, m, l and x inherit from s, and n inherits from t. The values here agree with the
download manifest ``mmdeploy-convert/download_files.py`` and with ``mmdeploy-convert/CONFIG_SOURCES.md``.

The size keys use the size codes ``n``, ``t``, ``s``, ``m``, ``l`` and ``x`` (decision 0058). The
upstream file names keep ``nano`` and ``tiny``.

The weights are in the Docker image under ``/data/pth``. The checkout copy of ``pth/`` is a build
input only. The checkpoint URL is not stored here: ``yolox_person.adapter`` reads it from the download
manifest, so that the manifest stays the only source.

``published_ap_humanart`` is the upstream AP on the Human-Art combined validation set
(``validation_humanart_coco.json``). It is not a COCO val2017 AP. No gate uses it (decision 0002), so
``reference_ap`` is ``None``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from exporter.models import MMDEPLOY_DIR

FAMILY = "yolox-person"
FAMILY_DISPLAY_NAME = "YOLOX Person"
SIDECAR_FILENAME = "yolox-person.yaml"
"""The sidecar file name. Its stem is the 2.0.0 ``model_id`` (9JQK). The run does not write the file yet (0050)."""
FAMILY_BRANCH = Path("detectors/object_detectors/yolox-person")
"""The family directory under the exports root."""

MODEL_CFG_DIR = MMDEPLOY_DIR / "model_cfgs"
DEPLOY_CFG_DIR = MMDEPLOY_DIR / "deploy_cfgs"

CHANNEL_ORDER = "bgr"
"""The channel order of the model input (``bgr_to_rgb`` is not set; the default is False)."""

STRIDES = (8, 16, 32)
"""The feature strides of the YOLOX head. They give the anchor count."""

NUM_HEAD_CLASSES = 80
"""The class count of the head (``num_classes=80`` in the s config). ``nms_cut`` checks it."""

SCORE_CLASS = 0
"""The class that ``scores`` keeps: person. Only this class is trained (decision 0058)."""

TEST_CFG: dict[str, Any] = {"score_thr": 0.01, "nms": {"type": "nms", "iou_threshold": 0.65}}
"""The upstream mmdet ``test_cfg``. It has no ``nms_pre`` and no ``max_per_img``. Data for the docs only."""

MMPOSE_CONFIG_BASE = "https://github.com/open-mmlab/mmpose/blob/v1.3.2/projects/rtmpose/yolox/humanart/"


@dataclass(frozen=True)
class YoloxPersonIdentity:
    """One YOLOX-person model at one input size."""

    size_key: str
    model_id: str
    display_name: str
    input_height: int
    input_width: int
    weights: str
    model_cfg: str
    base_cfgs: tuple[str, ...]
    """The local ``_base_`` chain of ``model_cfg``, nearest first. The chain stops at ``mmdet::``."""
    deploy_cfg: str
    published_ap_humanart: float
    size_rank: int
    family: str = FAMILY

    @property
    def num_head_classes(self) -> int:
        return NUM_HEAD_CLASSES

    @property
    def score_class(self) -> int:
        return SCORE_CLASS

    @property
    def channel_order(self) -> str:
        return CHANNEL_ORDER

    @property
    def all_weights(self) -> tuple[str, ...]:
        """Every checkpoint that the export loads: the main checkpoint only."""
        return (self.weights,)

    @property
    def model_cfg_path(self) -> Path:
        return MODEL_CFG_DIR / self.model_cfg

    @property
    def base_cfg_paths(self) -> tuple[Path, ...]:
        """The paths of the local ``_base_`` chain, in the order of ``base_cfgs``."""
        return tuple(MODEL_CFG_DIR / name for name in self.base_cfgs)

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


_S_CFG = "yolox_s_8xb8-300e_humanart.py"
_TINY_CFG = "yolox_tiny_8xb8-300e_humanart.py"
_DEPLOY_416 = "detection_onnxruntime_dynamic-416x416.py"
_DEPLOY_640 = "detection_onnxruntime_dynamic-640x640.py"

IDENTITIES: tuple[YoloxPersonIdentity, ...] = (
    YoloxPersonIdentity(
        size_key="n",
        model_id="yolox-person-n",
        display_name="YOLOX Person Nano",
        input_height=416,
        input_width=416,
        weights="yolox_nano_8xb8-300e_humanart-40f6f0d0.pth",
        model_cfg="yolox_nano_8xb8-300e_humanart.py",
        base_cfgs=(_TINY_CFG, _S_CFG),
        deploy_cfg=_DEPLOY_416,
        published_ap_humanart=0.389,
        size_rank=0,
    ),
    YoloxPersonIdentity(
        size_key="t",
        model_id="yolox-person-t",
        display_name="YOLOX Person Tiny",
        input_height=416,
        input_width=416,
        weights="yolox_tiny_8xb8-300e_humanart-6f3252f9.pth",
        model_cfg=_TINY_CFG,
        base_cfgs=(_S_CFG,),
        deploy_cfg=_DEPLOY_416,
        published_ap_humanart=0.477,
        size_rank=1,
    ),
    YoloxPersonIdentity(
        size_key="s",
        model_id="yolox-person-s",
        display_name="YOLOX Person S",
        input_height=640,
        input_width=640,
        weights="yolox_s_8xb8-300e_humanart-3ef259a7.pth",
        model_cfg=_S_CFG,
        base_cfgs=(),
        deploy_cfg=_DEPLOY_640,
        published_ap_humanart=0.546,
        size_rank=2,
    ),
    YoloxPersonIdentity(
        size_key="m",
        model_id="yolox-person-m",
        display_name="YOLOX Person M",
        input_height=640,
        input_width=640,
        weights="yolox_m_8xb8-300e_humanart-c2c7a14a.pth",
        model_cfg="yolox_m_8xb8-300e_humanart.py",
        base_cfgs=(_S_CFG,),
        deploy_cfg=_DEPLOY_640,
        published_ap_humanart=0.591,
        size_rank=3,
    ),
    YoloxPersonIdentity(
        size_key="l",
        model_id="yolox-person-l",
        display_name="YOLOX Person L",
        input_height=640,
        input_width=640,
        weights="yolox_l_8xb8-300e_humanart-ce1d7a62.pth",
        model_cfg="yolox_l_8xb8-300e_humanart.py",
        base_cfgs=(_S_CFG,),
        deploy_cfg=_DEPLOY_640,
        published_ap_humanart=0.602,
        size_rank=4,
    ),
    YoloxPersonIdentity(
        size_key="x",
        model_id="yolox-person-x",
        display_name="YOLOX Person X",
        input_height=640,
        input_width=640,
        weights="yolox_x_8xb8-300e_humanart-a39d44ed.pth",
        model_cfg="yolox_x_8xb8-300e_humanart.py",
        base_cfgs=(_S_CFG,),
        deploy_cfg=_DEPLOY_640,
        published_ap_humanart=0.613,
        size_rank=5,
    ),
)

BY_SIZE = {identity.size_key: identity for identity in IDENTITIES}


def artifact_stem(identity: YoloxPersonIdentity, batch: int, precision: str) -> str:
    """Return the artifact file stem, for example ``yolox-person-m_b3_fp32``."""
    return f"{identity.model_id}_b{batch}_{precision}"


__all__ = [
    "BY_SIZE",
    "CHANNEL_ORDER",
    "FAMILY",
    "FAMILY_BRANCH",
    "FAMILY_DISPLAY_NAME",
    "IDENTITIES",
    "NUM_HEAD_CLASSES",
    "SCORE_CLASS",
    "SIDECAR_FILENAME",
    "STRIDES",
    "TEST_CFG",
    "YoloxPersonIdentity",
    "artifact_stem",
]
