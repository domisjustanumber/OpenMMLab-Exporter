"""The RTMW-wholebody identities: five sizes with their files and input sizes.

This module uses ASD-STE100 Simplified Technical English.

The family has five models: M, L and X at 256x192, and L and X at 384x288. Each is a top-down
whole-body pose estimator (133 keypoints) from the mmpose RTMW project. The export reads the upstream
configs unchanged. The values agree with the download manifest ``mmdeploy-convert/download_files.py`` and
with ``mmdeploy-convert/CONFIG_SOURCES.md``.

The family has its own deploy configs (``pose-detection_rtmw_onnxruntime_dynamic-*.py``). They set
``opset_version=17``. At opset 11, the ONNX Runtime CUDA EP has no fp16 kernel for ``Clip``, and it puts
the three ``Clip`` nodes of each fp16 artifact on the CPU EP (decision 69KK). The pose families
``rtmpose-halpe26`` and ``dwpose-wholebody133-ubody`` keep the shared configs at opset 11.

The input sizes are true height and width (decision 0003). OpenMMLab names a size H x W: ``256x192``
means height 256 and width 192. Its configs write the pair as (w, h).

Each checkpoint uses the config that the upstream metafile pairs it with (``rtmw_cocktail14.yml``).
The legacy registry used the RTMW-X configs for the L checkpoints. That kept part of each L model
randomly initialised (decision 0032). The weights are in the Docker image under ``/data/pth``. ``rtmw.adapter`` reads the checkpoint URL from
the download manifest, so that the manifest stays the only source.

The sidecar ``model_id`` is ``rtmw-wholebody133`` (decision 0039). The format is ``{family}-{keypoints}``:
family ``rtmw``, keypoint output ``wholebody133`` (COCO-WholeBody with 133 points). RTMW has one model line
upstream with this output, so the id has no training token. This is true although RTMW trains on
``cocktail14``, not on COCO-WholeBody only. The sidecar folder is ``rtmw/wholebody133/``, and the id
starts with that folder pair. skellytracker has not accepted this format. Its gap record 0025 still
proposes a suffix after the part (``{family}-{part}``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from exporter.models import MMDEPLOY_DIR

FAMILY = "rtmw-wholebody133"
FAMILY_DISPLAY_NAME = "RTMW WholeBody"
SIDECAR_FILENAME = "rtmw-wholebody133.yaml"
FAMILY_BRANCH = Path("detectors/keypoint_detectors/rtmw/wholebody133")
"""The family directory under the exports root: family ``rtmw``, keypoints ``wholebody133`` (decision 0039)."""

MODEL_CFG_DIR = MMDEPLOY_DIR / "model_cfgs"
DEPLOY_CFG_DIR = MMDEPLOY_DIR / "deploy_cfgs"

CHANNEL_ORDER = "rgb"
"""The channel order of the model input (``bgr_to_rgb=True`` in the upstream config, decision 0004)."""

KEYPOINT_COUNT = 133

MMPOSE_CONFIG_BASE = (
    "https://github.com/open-mmlab/mmpose/blob/v1.3.2/configs/wholebody_2d_keypoint/rtmpose/cocktail14/"
)


@dataclass(frozen=True)
class RtmwIdentity:
    """One RTMW-wholebody model at one input size."""

    size_key: str
    model_id: str
    display_name: str
    input_height: int
    input_width: int
    weights: str
    model_cfg: str
    deploy_cfg: str
    size_rank: int
    """Extra checkpoints that the config loads with ``init_cfg`` (the backbone pretraining)."""
    family: str = FAMILY

    @property
    def keypoint_count(self) -> int:
        return KEYPOINT_COUNT

    @property
    def channel_order(self) -> str:
        return CHANNEL_ORDER

    @property
    def all_weights(self) -> tuple[str, ...]:
        """Every checkpoint that the export loads."""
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


IDENTITIES: tuple[RtmwIdentity, ...] = (
    RtmwIdentity(
        size_key="m",
        model_id="rtmw-wholebody133-m",
        display_name="RTMW WholeBody M",
        input_height=256,
        input_width=192,
        weights="rtmw-dw-l-m_simcc-cocktail14_270e-256x192-20231122.pth",
        model_cfg="rtmw-m_8xb1024-270e_cocktail14-256x192.py",
        deploy_cfg="pose-detection_rtmw_onnxruntime_dynamic-256x192.py",
        size_rank=0,
    ),
    RtmwIdentity(
        size_key="l-256",
        model_id="rtmw-wholebody133-l-256",
        display_name="RTMW WholeBody L 256x192",
        input_height=256,
        input_width=192,
        weights="rtmw-dw-x-l_simcc-cocktail14_270e-256x192-20231122.pth",
        model_cfg="rtmw-l_8xb1024-270e_cocktail14-256x192.py",
        deploy_cfg="pose-detection_rtmw_onnxruntime_dynamic-256x192.py",
        size_rank=1,
    ),
    RtmwIdentity(
        size_key="x-256",
        model_id="rtmw-wholebody133-x-256",
        display_name="RTMW WholeBody X 256x192",
        input_height=256,
        input_width=192,
        weights="rtmw-x_simcc-cocktail14_pt-ucoco_270e-256x192-13a2546d_20231208.pth",
        model_cfg="rtmw-x_8xb704-270e_cocktail14-256x192.py",
        deploy_cfg="pose-detection_rtmw_onnxruntime_dynamic-256x192.py",
        size_rank=2,
    ),
    RtmwIdentity(
        size_key="l-384",
        model_id="rtmw-wholebody133-l-384",
        display_name="RTMW WholeBody L 384x288",
        input_height=384,
        input_width=288,
        weights="rtmw-dw-x-l_simcc-cocktail14_270e-384x288-20231122.pth",
        model_cfg="rtmw-l_8xb320-270e_cocktail14-384x288.py",
        deploy_cfg="pose-detection_rtmw_onnxruntime_dynamic-384x288.py",
        size_rank=3,
    ),
    RtmwIdentity(
        size_key="x-384",
        model_id="rtmw-wholebody133-x-384",
        display_name="RTMW WholeBody X 384x288",
        input_height=384,
        input_width=288,
        weights="rtmw-x_simcc-cocktail14_pt-ucoco_270e-384x288-f840f204_20231122.pth",
        model_cfg="rtmw-x_8xb320-270e_cocktail14-384x288.py",
        deploy_cfg="pose-detection_rtmw_onnxruntime_dynamic-384x288.py",
        size_rank=4,
    ),
)

BY_SIZE = {identity.size_key: identity for identity in IDENTITIES}


def artifact_stem(identity: RtmwIdentity, batch: int, precision: str) -> str:
    """Return the artifact file stem, for example ``rtmw-wholebody133-m_b3_fp32``."""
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
    "RtmwIdentity",
    "artifact_stem",
]
