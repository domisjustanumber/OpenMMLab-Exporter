"""The DWPose identities: the five UBody student models with their files and input sizes.

This module uses ASD-STE100 Simplified Technical English.

The family has five models: T, S, M and L at 256x192, and L at 384x288. Each is a top-down whole-body
pose estimator (133 COCO-WholeBody keypoints). DWPose distills RTMPose models in two stages. The
mmpose ``configs/wholebody_2d_keypoint/dwpose/ubody/`` configs train the students on COCO-WholeBody and
UBody. Each student model is the RTMPose config of the student
(``configs/wholebody_2d_keypoint/rtmpose/ubody/``) with the distilled checkpoint. The pairs come from
the "Config" column of ``configs/wholebody_2d_keypoint/dwpose/README.md`` (mmpose v1.3.2). The export
reads the upstream configs (decision 0007). Only line 1 of each config differs from upstream: see
``CONFIG_SOURCES.md``. The values agree with the download manifest ``mmdeploy-convert/download_files.py``.

The input sizes are true height and width (decision 0003). OpenMMLab names a size H x W: ``256x192``
means height 256 and width 192. Its configs write the pair as (w, h). Upstream has two L checkpoints,
so their size keys have the input height: ``l-256`` and ``l-384``, as in RTMW.

The weights are in the Docker image under ``/data/pth``. ``dwpose.adapter`` reads the checkpoint URL
from the download manifest, so that the manifest stays the only source. The backbone checkpoint that
each config names in ``init_cfg`` is not in the manifest. Decision 0032 found that the RTMW export does
not read its ``init_cfg`` files. This family has no such measurement yet.

The sidecar ``model_id`` is ``dwpose-wholebody133-ubody``. The format is ``{family}-{keypoints}-{training}``
(decision 0039): family ``dwpose``, keypoint output ``wholebody133`` (COCO-WholeBody with 133 points),
training dataset ``ubody``. Upstream DWPose has a second config set with this output,
``configs/wholebody_2d_keypoint/dwpose/coco-wholebody/``, trained on COCO-WholeBody only. It has no
published weights, but it counts as the default model of ``wholebody133`` and takes the bare id
``dwpose-wholebody133``. Thus the UBody students take the training token ``ubody``. The sidecar folder
is ``dwpose/wholebody133/``, and the id starts with that folder pair. skellytracker has not accepted
this format.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from exporter.models import MMDEPLOY_DIR

from .keypoints import KEYPOINT_COUNT

FAMILY = "dwpose-wholebody133-ubody"
FAMILY_DISPLAY_NAME = "DWPose WholeBody"
SIDECAR_FILENAME = "dwpose-wholebody133-ubody.yaml"
FAMILY_BRANCH = Path("detectors/keypoint_detectors/dwpose/wholebody133")
"""The family directory under the exports root: family ``dwpose``, keypoints ``wholebody133``."""

MODEL_CFG_DIR = MMDEPLOY_DIR / "model_cfgs"
DEPLOY_CFG_DIR = MMDEPLOY_DIR / "deploy_cfgs"

CHANNEL_ORDER = "rgb"
"""The channel order of the model input (``bgr_to_rgb=True`` in the upstream configs, decision 0004)."""

MMPOSE_CONFIG_BASE = (
    "https://github.com/open-mmlab/mmpose/blob/v1.3.2/configs/wholebody_2d_keypoint/rtmpose/ubody/"
)


@dataclass(frozen=True)
class DwposeIdentity:
    """One DWPose student model at one input size."""

    size_key: str
    model_id: str
    display_name: str
    input_height: int
    input_width: int
    weights: str
    model_cfg: str
    deploy_cfg: str
    size_rank: int
    family: str = FAMILY

    @property
    def keypoint_count(self) -> int:
        return KEYPOINT_COUNT

    @property
    def channel_order(self) -> str:
        return CHANNEL_ORDER

    @property
    def all_weights(self) -> tuple[str, ...]:
        """Every checkpoint that the export loads: the main checkpoint only (see the module text)."""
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


_DEPLOY_256 = "pose-detection_onnxruntime_dynamic-256x192.py"
_DEPLOY_384 = "pose-detection_onnxruntime_dynamic-384x288.py"

IDENTITIES: tuple[DwposeIdentity, ...] = (
    DwposeIdentity(
        size_key="t",
        model_id="dwpose-wholebody133-ubody-t",
        display_name="DWPose WholeBody T",
        input_height=256,
        input_width=192,
        weights="rtmpose-t_simcc-ucoco_dw-ucoco_270e-256x192-dcf277bf_20230728.pth",
        model_cfg="rtmpose-t_8xb64-270e_coco-ubody-wholebody-256x192.py",
        deploy_cfg=_DEPLOY_256,
        size_rank=0,
    ),
    DwposeIdentity(
        size_key="s",
        model_id="dwpose-wholebody133-ubody-s",
        display_name="DWPose WholeBody S",
        input_height=256,
        input_width=192,
        weights="rtmpose-s_simcc-ucoco_dw-ucoco_270e-256x192-3fd922c8_20230728.pth",
        model_cfg="rtmpose-s_8xb64-270e_coco-ubody-wholebody-256x192.py",
        deploy_cfg=_DEPLOY_256,
        size_rank=1,
    ),
    DwposeIdentity(
        size_key="m",
        model_id="dwpose-wholebody133-ubody-m",
        display_name="DWPose WholeBody M",
        input_height=256,
        input_width=192,
        weights="rtmpose-m_simcc-ucoco_dw-ucoco_270e-256x192-c8b76419_20230728.pth",
        model_cfg="rtmpose-m_8xb64-270e_coco-ubody-wholebody-256x192.py",
        deploy_cfg=_DEPLOY_256,
        size_rank=2,
    ),
    DwposeIdentity(
        size_key="l-256",
        model_id="dwpose-wholebody133-ubody-l-256",
        display_name="DWPose WholeBody L 256x192",
        input_height=256,
        input_width=192,
        weights="rtmpose-l_simcc-ucoco_dw-ucoco_270e-256x192-4d6dfc62_20230728.pth",
        model_cfg="rtmpose-l_8xb64-270e_coco-ubody-wholebody-256x192.py",
        deploy_cfg=_DEPLOY_256,
        size_rank=3,
    ),
    DwposeIdentity(
        size_key="l-384",
        model_id="dwpose-wholebody133-ubody-l-384",
        display_name="DWPose WholeBody L 384x288",
        input_height=384,
        input_width=288,
        weights="rtmpose-l_simcc-ucoco_dw-ucoco_270e-384x288-2438fd99_20230728.pth",
        model_cfg="rtmpose-l_8xb32-270e_coco-ubody-wholebody-384x288.py",
        deploy_cfg=_DEPLOY_384,
        size_rank=4,
    ),
)

BY_SIZE = {identity.size_key: identity for identity in IDENTITIES}


def artifact_stem(identity: DwposeIdentity, batch: int, precision: str) -> str:
    """Return the artifact file stem, for example ``dwpose-wholebody133-ubody-m_b3_fp32``."""
    return f"{identity.model_id}_b{batch}_{precision}"


__all__ = [
    "BY_SIZE",
    "CHANNEL_ORDER",
    "FAMILY",
    "FAMILY_BRANCH",
    "FAMILY_DISPLAY_NAME",
    "IDENTITIES",
    "KEYPOINT_COUNT",
    "SIDECAR_FILENAME",
    "DwposeIdentity",
    "artifact_stem",
]
