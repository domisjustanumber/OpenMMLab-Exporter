"""The RTMPose Halpe26 identities: seven sizes with their files and input sizes.

This module uses ASD-STE100 Simplified Technical English.

The family has seven models: T, S, M and L at 256x192, and M, L and X at 384x288. Each is a top-down
body pose estimator with the 26 Halpe points (the 17 COCO points, ``head``, ``neck``, ``hip`` and six
foot points) from the mmpose RTMPose project, trained on body8. The export reads the upstream configs
(decision 0007). Only line 1 of each config differs from upstream: see ``CONFIG_SOURCES.md``. The values
agree with the download manifest ``mmdeploy-convert/download_files.py``.

The input sizes are true height and width (decision 0003). OpenMMLab names a size H x W: ``256x192``
means height 256 and width 192. Its configs write the pair as (w, h).

Each checkpoint uses the config that the upstream metafile ``rtmpose_body8-halpe26.yml`` pairs it with.
Upstream has two M and two L checkpoints, so their size keys have the input height: ``m-256``,
``m-384``, ``l-256`` and ``l-384``, as in RTMW. The weights are in the Docker image under ``/data/pth``.
``rtmpose.adapter`` reads the checkpoint URL from the download manifest, so that the manifest stays the
only source.

The backbone checkpoint that each config names in ``init_cfg`` is not in the manifest. Decision 0032
found that the RTMW export does not read its ``init_cfg`` files. This family has no such measurement yet.

The sidecar ``model_id`` is ``rtmpose-halpe26``. The format is ``{family}-{keypoints}`` (decision 0039):
family ``rtmpose``, keypoint output ``halpe26`` (Halpe with 26 points). Upstream has one RTMPose model
with this output, so the id has no training token. The sidecar folder is ``rtmpose/halpe26/``, and the
id starts with that folder pair. skellytracker has not accepted this format.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from exporter.models import MMDEPLOY_DIR

from .keypoints import KEYPOINT_COUNT

FAMILY = "rtmpose-halpe26"
FAMILY_DISPLAY_NAME = "RTMPose Halpe26"
SIDECAR_FILENAME = "rtmpose-halpe26.yaml"
FAMILY_BRANCH = Path("detectors/keypoint_detectors/rtmpose/halpe26")
"""The family directory under the exports root: family ``rtmpose``, keypoints ``halpe26``."""

MODEL_CFG_DIR = MMDEPLOY_DIR / "model_cfgs"
DEPLOY_CFG_DIR = MMDEPLOY_DIR / "deploy_cfgs"

CHANNEL_ORDER = "rgb"
"""The channel order of the model input (``bgr_to_rgb=True`` in the upstream configs, decision 0004)."""

MMPOSE_CONFIG_BASE = "https://github.com/open-mmlab/mmpose/blob/v1.3.2/configs/body_2d_keypoint/rtmpose/body8/"


@dataclass(frozen=True)
class RtmposeIdentity:
    """One RTMPose Halpe26 model at one input size."""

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

IDENTITIES: tuple[RtmposeIdentity, ...] = (
    RtmposeIdentity(
        size_key="t",
        model_id="rtmpose-halpe26-t",
        display_name="RTMPose Halpe26 T",
        input_height=256,
        input_width=192,
        weights="rtmpose-t_simcc-body7_pt-body7-halpe26_700e-256x192-6020f8a6_20230605.pth",
        model_cfg="rtmpose-t_8xb1024-700e_body8-halpe26-256x192.py",
        deploy_cfg=_DEPLOY_256,
        size_rank=0,
    ),
    RtmposeIdentity(
        size_key="s",
        model_id="rtmpose-halpe26-s",
        display_name="RTMPose Halpe26 S",
        input_height=256,
        input_width=192,
        weights="rtmpose-s_simcc-body7_pt-body7-halpe26_700e-256x192-7f134165_20230605.pth",
        model_cfg="rtmpose-s_8xb1024-700e_body8-halpe26-256x192.py",
        deploy_cfg=_DEPLOY_256,
        size_rank=1,
    ),
    RtmposeIdentity(
        size_key="m-256",
        model_id="rtmpose-halpe26-m-256",
        display_name="RTMPose Halpe26 M 256x192",
        input_height=256,
        input_width=192,
        weights="rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605.pth",
        model_cfg="rtmpose-m_8xb512-700e_body8-halpe26-256x192.py",
        deploy_cfg=_DEPLOY_256,
        size_rank=2,
    ),
    RtmposeIdentity(
        size_key="l-256",
        model_id="rtmpose-halpe26-l-256",
        display_name="RTMPose Halpe26 L 256x192",
        input_height=256,
        input_width=192,
        weights="rtmpose-l_simcc-body7_pt-body7-halpe26_700e-256x192-2abb7558_20230605.pth",
        model_cfg="rtmpose-l_8xb512-700e_body8-halpe26-256x192.py",
        deploy_cfg=_DEPLOY_256,
        size_rank=3,
    ),
    RtmposeIdentity(
        size_key="m-384",
        model_id="rtmpose-halpe26-m-384",
        display_name="RTMPose Halpe26 M 384x288",
        input_height=384,
        input_width=288,
        weights="rtmpose-m_simcc-body7_pt-body7-halpe26_700e-384x288-89e6428b_20230605.pth",
        model_cfg="rtmpose-m_8xb512-700e_body8-halpe26-384x288.py",
        deploy_cfg=_DEPLOY_384,
        size_rank=4,
    ),
    RtmposeIdentity(
        size_key="l-384",
        model_id="rtmpose-halpe26-l-384",
        display_name="RTMPose Halpe26 L 384x288",
        input_height=384,
        input_width=288,
        weights="rtmpose-l_simcc-body7_pt-body7-halpe26_700e-384x288-734182ce_20230605.pth",
        model_cfg="rtmpose-l_8xb512-700e_body8-halpe26-384x288.py",
        deploy_cfg=_DEPLOY_384,
        size_rank=5,
    ),
    RtmposeIdentity(
        size_key="x",
        model_id="rtmpose-halpe26-x",
        display_name="RTMPose Halpe26 X",
        input_height=384,
        input_width=288,
        weights="rtmpose-x_simcc-body7_pt-body7-halpe26_700e-384x288-7fb6e239_20230606.pth",
        model_cfg="rtmpose-x_8xb256-700e_body8-halpe26-384x288.py",
        deploy_cfg=_DEPLOY_384,
        size_rank=6,
    ),
)

BY_SIZE = {identity.size_key: identity for identity in IDENTITIES}


def artifact_stem(identity: RtmposeIdentity, batch: int, precision: str) -> str:
    """Return the artifact file stem, for example ``rtmpose-halpe26-m-256_b3_fp32``."""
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
    "RtmposeIdentity",
    "artifact_stem",
]
