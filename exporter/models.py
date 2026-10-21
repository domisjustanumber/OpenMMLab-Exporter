"""Model registry, artifact naming, and shared path constants.

Mirrors the role of yolo_sidecar.Yolo26ModelIdentity in Ultralytics-Exporter:
a frozen-dataclass registry that every other exporter module (CLI, reports,
sidecars, validation, quantization) builds on.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

# ---------------------------------------------------------------------------
# Roots and shared constants
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parent.parent
MMDEPLOY_DIR = REPO_ROOT / "mmdeploy-convert"
PTH_DIR = MMDEPLOY_DIR / "pth"
MODEL_CFG_DIR = MMDEPLOY_DIR / "model_cfgs"
DEPLOY_CFG_DIR = MMDEPLOY_DIR / "deploy_cfgs"

# Publishable output: artifacts, reports, sidecars, run overviews.
EXPORTS_ROOT = REPO_ROOT / "exports"
# Disposable intermediates: dynamic-graph cache and per-run eval metrics. Split
# from EXPORTS_ROOT so "clean the scratch" and "publish" are different commands,
# and so a timestamped overview never shares a directory with regenerable graphs.
BUILD_ROOT = REPO_ROOT / "build"
# Cached PyTorch baseline AP/AR, keyed by weights fingerprint. Named for what it
# holds: the sibling UltraLytics project's model_cache/ holds actual .pt weights.
EVAL_CACHE = REPO_ROOT / "eval_cache"

# Published image repository (Docker Hub). The tag is df-<sha of Dockerfile.exporter>; see
# docker_runner.image_ref().
DOCKER_REPOSITORY = "domscott/openmmlab-exporter"
CONTAINER_DATA = "/data"
# Weights are baked into the image (they may not stay downloadable upstream), so
# /data/pth is the only weights root a container process reads; the checkout copy
# under mmdeploy-convert/pth/ is a build input for the image, not a source for
# exports. The COCO dataset is mounted at /repo/coco_cache (docker_runner).
CONTAINER_PTH = f"{CONTAINER_DATA}/pth"

# COCO val2017 lives in a shared root outside every checkout, so this repo and
# Ultralytics-Exporter read the same copy (no re-download). Expected layout:
#   <root>/coco/images/val2017/*.jpg
#   <root>/coco/annotations/{instances,person_keypoints}_val2017.json
# Override with --coco-cache / OPENMMLAB_EXPORTER_COCO_CACHE.
_DEFAULT_COCO_CACHE = (
    REPO_ROOT.parent / "_datasets" / "coco_data" / "coco_val2017"
)

ROLE_OBJECT_DETECTOR = "object_detector"
ROLE_POSE_ESTIMATOR = "pose_estimator"
ROLE_LABEL_DETECTION = "detection"
ROLE_LABEL_POSE = "pose"

FAMILY_RTMDET_PERSON = "rtmdet-person"
FAMILY_RTMW = "rtmw-wholebody"
# Sidecar-only for now: RTMO artifacts are exported ad hoc; its upstream config and
# weights are not registered in this repo and export_all does not select it.
FAMILY_RTMO_BODY7 = "rtmo-body7"

# Channel order each family's models consume (the config's data_preprocessor:
# bgr_to_rgb=False -> BGR, True -> RGB). A family shares one sidecar input
# contract, so every model in it must agree: a model trained on the other order
# needs a family of its own.
CHANNEL_ORDER_BGR = "bgr"
CHANNEL_ORDER_RGB = "rgb"
FAMILY_CHANNEL_ORDER = {
    FAMILY_RTMDET_PERSON: CHANNEL_ORDER_BGR,
    FAMILY_RTMW: CHANNEL_ORDER_RGB,
    FAMILY_RTMO_BODY7: CHANNEL_ORDER_BGR,
}

WHOLEBODY_KEYPOINT_COUNT = 133
COCO17_KEYPOINT_COUNT = 17

PRECISIONS = ("fp32", "fp16")
ARTIFACT_PRECISIONS = (*PRECISIONS, "int8")
DEFAULT_PRECISION = "fp16"
DEFAULT_BATCH_SIZE = 2

_FAMILY_BRANCHES = {
    FAMILY_RTMDET_PERSON: Path("detectors/object_detectors/rtmdet-person"),
    FAMILY_RTMW: Path("detectors/keypoint_detectors/rtmw/wholebody"),
    FAMILY_RTMO_BODY7: Path("detectors/keypoint_detectors/rtmo/body7"),
}

_SIDECAR_FILENAMES = {
    FAMILY_RTMDET_PERSON: "rtmdet-person.yaml",
    FAMILY_RTMW: "rtmw-wholebody.yaml",
    FAMILY_RTMO_BODY7: "rtmo-body7.yaml",
}

DATASET_NAME = "coco_val2017"


@dataclass(frozen=True)
class DetectorNms:
    """A detector family's host-side NMS, copied from the upstream config's ``test_cfg``.

    The exported graph stops before NMS (exporter.nms_cut), so these settings are part of
    the family's decode contract (sidecar ``decode.nms``) and drive host-side validation.
    mmdet's per-level ``nms_pre`` is deliberately absent: the sidecar spec cannot express it
    and dropping it measured no AP difference (rtmdet-tiny 0.4114 vs 0.4113).
    """

    iou_threshold: float
    score_threshold: float
    post_nms_top_k: int  # test_cfg.max_per_img


# Resolved from the upstream config in the exporter image (mmengine Config.fromfile): the
# person configs override mmdet's RTMDet test_cfg (mmpose projects/rtmpose/rtmdet/person).
FAMILY_NMS = {
    FAMILY_RTMDET_PERSON: DetectorNms(iou_threshold=0.6, score_threshold=0.05, post_nms_top_k=100),
}


def default_coco_cache() -> Path | None:
    """Shared dataset root (`../_datasets/coco_data/coco_val2017`), or None if absent."""
    return _DEFAULT_COCO_CACHE if _DEFAULT_COCO_CACHE.is_dir() else None


def resolve_coco_cache(cli_value: str | None = None) -> Path:
    """Resolve the COCO cache directory (explicit CLI value wins, then env, then default)."""
    import os

    candidate = (
        cli_value
        or os.environ.get("OPENMMLAB_EXPORTER_COCO_CACHE")
        # pre-rename name, still honoured so an existing shell profile keeps working
        or os.environ.get("RTM_EXPORTER_COCO_CACHE")
        or (str(_DEFAULT_COCO_CACHE) if _DEFAULT_COCO_CACHE.is_dir() else None)
    )
    if not candidate:
        raise FileNotFoundError(
            "COCO cache not found. Pass --coco-cache or set "
            "OPENMMLAB_EXPORTER_COCO_CACHE "
            f"(expected default: {_DEFAULT_COCO_CACHE})."
        )
    path = Path(candidate)
    if not path.is_dir():
        raise FileNotFoundError(f"COCO cache does not exist: {path}")
    return path


# ---------------------------------------------------------------------------
# Model identities
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RtmModelIdentity:
    family: str
    size_key: str
    model_id: str  # artifact name prefix, e.g. "rtmdet-person-nano"
    display_name: str  # e.g. "RTMDet Nano"
    role: str  # ROLE_OBJECT_DETECTOR | ROLE_POSE_ESTIMATOR
    role_label: str  # ROLE_LABEL_DETECTION | ROLE_LABEL_POSE
    # Model input H x W. OpenMMLab names sizes HxW ("256x192" is H=256, W=192)
    # but writes them as (w, h) in configs: mmpose codec input_size=(192, 256),
    # mmdeploy onnx_config.input_shape=[192, 256].
    input_height: int
    input_width: int
    num_classes: int  # 1 = person-only, 80 = COCO
    weights: str  # filename under PTH_DIR
    model_cfg: str  # filename under MODEL_CFG_DIR: the upstream config, exported and evaluated as-is
    deploy_cfg: str  # shape/backend config filename under DEPLOY_CFG_DIR
    keypoint_count: int = 0  # pose only
    # Extra checkpoints a config pulls in via init_cfg (backbone pretraining),
    # e.g. rtmdet_m_640-8xb32_coco-person.py -> CSPNeXt In1k. These are loaded in
    # addition to `weights`, so they belong in the export/baseline fingerprints.
    backbone_weights: tuple[str, ...] = ()
    # Model-zoo AP the PyTorch baseline must reproduce (0-1 scale), or None when
    # no comparable figure is published. See PUBLISHED_AP_TOLERANCE.
    published_ap: float | None = None
    # Sidecars are supported, but the model is not part of the export matrix
    # (no config/weights are registered in the checkout). Excluded from
    # ALL_MODELS and the download set.
    sidecar_only: bool = False

    @property
    def person_only(self) -> bool:
        return self.num_classes == 1

    @property
    def channel_order(self) -> str:
        """CHANNEL_ORDER_BGR or CHANNEL_ORDER_RGB: the order the model consumes."""
        return FAMILY_CHANNEL_ORDER[self.family]

    @property
    def all_weights(self) -> tuple[str, ...]:
        """Every checkpoint this model's export or baseline eval loads."""
        return (self.weights, *self.backbone_weights)

    @property
    def weights_path(self) -> Path:
        return PTH_DIR / self.weights

    @property
    def model_cfg_path(self) -> Path:
        return MODEL_CFG_DIR / self.model_cfg

    @property
    def deploy_cfg_path(self) -> Path:
        return DEPLOY_CFG_DIR / self.deploy_cfg

    @property
    def input_shape(self) -> tuple[int, int, int, int]:
        return (-1, 3, self.input_height, self.input_width)



# A PyTorch baseline further than this from `published_ap` means the eval itself
# is broken (wrong category mapping, pipeline or dataset), not the model.
PUBLISHED_AP_TOLERANCE = 0.01

# Published AP source: "Model AP (COCO)" in mmpose projects/rtmpose/README.md. The
# configs restrict the dataset to classes=('person',), so it is person bbox AP.
# RTMW: none. Its published figure is COCO-WholeBody AP, which the COCO-17 keypoint
# scorer does not compute.

RTMDET_PERSON_MODELS = (
    RtmModelIdentity(
        family=FAMILY_RTMDET_PERSON, size_key="nano", model_id="rtmdet-person-nano",
        display_name="RTMDet Person Nano", role=ROLE_OBJECT_DETECTOR,
        role_label=ROLE_LABEL_DETECTION, input_height=320, input_width=320,
        num_classes=1, weights="rtmdet_nano_8xb32-100e_coco-obj365-person-05d8511e.pth",
        model_cfg="rtmdet_nano_320-8xb32_coco-person.py",
        deploy_cfg="detection_onnxruntime_dynamic-320x320.py",
        published_ap=0.403,
    ),
    RtmModelIdentity(
        family=FAMILY_RTMDET_PERSON, size_key="medium", model_id="rtmdet-person-medium",
        display_name="RTMDet Person Medium", role=ROLE_OBJECT_DETECTOR,
        role_label=ROLE_LABEL_DETECTION, input_height=640, input_width=640,
        num_classes=1, weights="rtmdet_m_8xb32-100e_coco-obj365-person-235e8209.pth",
        model_cfg="rtmdet_m_640-8xb32_coco-person.py",
        deploy_cfg="detection_onnxruntime_dynamic-640x640.py",
        published_ap=0.625,
        backbone_weights=("cspnext-m_8xb256-rsb-a1-600e_in1k-ecb3bbd9.pth",),
    ),
)

RTMDET_MODELS = RTMDET_PERSON_MODELS

RTMW_MODELS = (
    RtmModelIdentity(
        family=FAMILY_RTMW, size_key="m", model_id="rtmw-wholebody-m",
        display_name="RTMW WholeBody M", role=ROLE_POSE_ESTIMATOR,
        role_label=ROLE_LABEL_POSE, input_height=256, input_width=192,
        num_classes=1, keypoint_count=WHOLEBODY_KEYPOINT_COUNT,
        weights="rtmw-dw-l-m_simcc-cocktail14_270e-256x192-20231122.pth",
        model_cfg="rtmw-m_8xb1024-270e_cocktail14-256x192.py",
        deploy_cfg="pose-detection_onnxruntime_dynamic-256x192.py",
        backbone_weights=("rtmpose-m_simcc-ucoco_dw-ucoco_270e-256x192-c8b76419_20230728.pth",),
    ),
    RtmModelIdentity(
        family=FAMILY_RTMW, size_key="l-256", model_id="rtmw-wholebody-l-256",
        display_name="RTMW WholeBody L 256x192", role=ROLE_POSE_ESTIMATOR,
        role_label=ROLE_LABEL_POSE, input_height=256, input_width=192,
        num_classes=1, keypoint_count=WHOLEBODY_KEYPOINT_COUNT,
        weights="rtmw-dw-x-l_simcc-cocktail14_270e-256x192-20231122.pth",
        model_cfg="rtmw-x_8xb704-270e_cocktail14-256x192.py",
        deploy_cfg="pose-detection_onnxruntime_dynamic-256x192.py",
        backbone_weights=("rtmpose-x_simcc-ucoco_pt-aic-coco_270e-256x192-05f5bcb7_20230822.pth",),
    ),
    RtmModelIdentity(
        family=FAMILY_RTMW, size_key="x-256", model_id="rtmw-wholebody-x-256",
        display_name="RTMW WholeBody X 256x192", role=ROLE_POSE_ESTIMATOR,
        role_label=ROLE_LABEL_POSE, input_height=256, input_width=192,
        num_classes=1, keypoint_count=WHOLEBODY_KEYPOINT_COUNT,
        weights="rtmw-x_simcc-cocktail14_pt-ucoco_270e-256x192-13a2546d_20231208.pth",
        model_cfg="rtmw-x_8xb704-270e_cocktail14-256x192.py",
        deploy_cfg="pose-detection_onnxruntime_dynamic-256x192.py",
        backbone_weights=("rtmpose-x_simcc-ucoco_pt-aic-coco_270e-256x192-05f5bcb7_20230822.pth",),
    ),
    RtmModelIdentity(
        family=FAMILY_RTMW, size_key="l-384", model_id="rtmw-wholebody-l-384",
        display_name="RTMW WholeBody L 384x288", role=ROLE_POSE_ESTIMATOR,
        role_label=ROLE_LABEL_POSE, input_height=384, input_width=288,
        num_classes=1, keypoint_count=WHOLEBODY_KEYPOINT_COUNT,
        weights="rtmw-dw-x-l_simcc-cocktail14_270e-384x288-20231122.pth",
        model_cfg="rtmw-x_8xb320-270e_cocktail14-384x288.py",
        deploy_cfg="pose-detection_onnxruntime_dynamic-384x288.py",
        backbone_weights=("rtmpose-x_simcc-ucoco_pt-aic-coco_270e-384x288-f5b50679_20230822.pth",),
    ),
    RtmModelIdentity(
        family=FAMILY_RTMW, size_key="x-384", model_id="rtmw-wholebody-x-384",
        display_name="RTMW WholeBody X 384x288", role=ROLE_POSE_ESTIMATOR,
        role_label=ROLE_LABEL_POSE, input_height=384, input_width=288,
        num_classes=1, keypoint_count=WHOLEBODY_KEYPOINT_COUNT,
        weights="rtmw-x_simcc-cocktail14_pt-ucoco_270e-384x288-f840f204_20231122.pth",
        model_cfg="rtmw-x_8xb320-270e_cocktail14-384x288.py",
        deploy_cfg="pose-detection_onnxruntime_dynamic-384x288.py",
        backbone_weights=("rtmpose-x_simcc-ucoco_pt-aic-coco_270e-384x288-f5b50679_20230822.pth",),
    ),
)

RTMO_BODY7_MODELS = (
    RtmModelIdentity(
        family=FAMILY_RTMO_BODY7, size_key="m", model_id="rtmo-body7-m",
        display_name="RTMO Body7 M", role=ROLE_POSE_ESTIMATOR,
        role_label=ROLE_LABEL_POSE, input_height=640, input_width=640,
        num_classes=1, keypoint_count=COCO17_KEYPOINT_COUNT,
        weights="rtmo-m_16xb16-600e_body7-640x640-39e78cc4_20231211.pth",
        model_cfg="rtmo-m_16xb16-600e_body7-640x640.py",
        deploy_cfg="pose-detection_rtmo_onnxruntime_dynamic-640x640.py",
        sidecar_only=True,
    ),
)

# Exportable models. Sidecar-only families live in SIDECAR_ONLY_MODELS and are
# deliberately absent here so export_all, baselines and downloads ignore them.
ALL_MODELS = RTMDET_MODELS + RTMW_MODELS
SIDECAR_ONLY_MODELS = RTMO_BODY7_MODELS
REGISTERED_MODELS = ALL_MODELS + SIDECAR_ONLY_MODELS

RTMDET_PERSON_BY_SIZE = {m.size_key: m for m in RTMDET_PERSON_MODELS}
RTMW_BY_SIZE = {m.size_key: m for m in RTMW_MODELS}
RTMO_BODY7_BY_SIZE = {m.size_key: m for m in RTMO_BODY7_MODELS}
MODEL_BY_ID = {m.model_id: m for m in REGISTERED_MODELS}

DETECTOR_SIZE_KEYS = tuple(dict.fromkeys(m.size_key for m in RTMDET_MODELS))
POSE_SIZE_KEYS = tuple(m.size_key for m in RTMW_MODELS)

FAMILIES = (FAMILY_RTMDET_PERSON, FAMILY_RTMW, FAMILY_RTMO_BODY7)
FAMILY_IDENTITIES = {
    FAMILY_RTMDET_PERSON: RTMDET_PERSON_MODELS,
    FAMILY_RTMW: RTMW_MODELS,
    FAMILY_RTMO_BODY7: RTMO_BODY7_MODELS,
}


def selected_identities(
    detectors: bool, pose: bool, sizes: tuple[str, ...] | None
) -> tuple[RtmModelIdentity, ...]:
    """Mirror of export_all._selected_identities: pick role(s) and optional size subset."""
    if not detectors and not pose:
        detectors = pose = True
    chosen: list[RtmModelIdentity] = []
    if detectors:
        pool = RTMDET_MODELS if not sizes else tuple(
            model for model in RTMDET_MODELS if model.size_key in sizes
        )
        chosen.extend(pool)
    if pose:
        pool = RTMW_MODELS if not sizes else tuple(
            RTMW_BY_SIZE[s] for s in sizes if s in RTMW_BY_SIZE
        )
        chosen.extend(pool)
    return tuple(chosen)


# ---------------------------------------------------------------------------
# Artifact naming (mirrors yolo_sidecar.artifact_filename)
# ---------------------------------------------------------------------------


def artifact_filename(identity: RtmModelIdentity, batch_size: int, precision: str) -> str:
    if precision not in ARTIFACT_PRECISIONS:
        raise ValueError(f"unknown precision: {precision}")
    return f"{identity.model_id}_b{batch_size}_{precision}.onnx"


def family_branch(family: str) -> Path:
    return _FAMILY_BRANCHES[family]


def family_dir(family: str, exports_root: Path = EXPORTS_ROOT) -> Path:
    return exports_root / _FAMILY_BRANCHES[family]


def artifact_path(
    identity: RtmModelIdentity,
    batch_size: int,
    precision: str,
    exports_root: Path = EXPORTS_ROOT,
) -> Path:
    return family_dir(identity.family, exports_root) / artifact_filename(
        identity, batch_size, precision
    )


def report_json_path(artifact: Path) -> Path:
    return artifact.with_name(artifact.name + ".report.json")


def report_html_path(artifact: Path) -> Path:
    return artifact.with_name(artifact.name + ".report.html")


def pipeline_json_path(artifact: Path) -> Path:
    return artifact.with_name(artifact.stem + ".pipeline.json")


def env_json_path(artifact: Path) -> Path:
    return artifact.with_name(artifact.stem + ".env.json")


def sidecar_filename(family: str) -> str:
    return _SIDECAR_FILENAMES[family]


def sidecar_path(family: str, exports_root: Path = EXPORTS_ROOT) -> Path:
    return family_dir(family, exports_root) / _SIDECAR_FILENAMES[family]


def variant_display_name(identity: RtmModelIdentity, batch_size: int, precision: str) -> str:
    size_part = identity.model_id.replace("-", " ").title()
    return f"{size_part} B{batch_size} {precision.upper()}"


def artifact_name_re(family: str) -> re.Pattern[str]:
    """Regex matching family artifact names, with batch/precision capture groups."""
    ids = "|".join(re.escape(m.model_id) for m in FAMILY_IDENTITIES[family])
    precisions = "|".join(ARTIFACT_PRECISIONS)
    return re.compile(rf"(?:{ids})_b(\d+)_({precisions})\.onnx$")


def find_family_artifacts(
    family: str, exports_root: Path = EXPORTS_ROOT
) -> list[tuple[Path, RtmModelIdentity, int, str]]:
    """Scan a family dir for well-formed artifacts; returns (path, identity, batch, precision)."""
    root = family_dir(family, exports_root)
    if not root.is_dir():
        return []
    pattern = artifact_name_re(family)
    found: list[tuple[Path, RtmModelIdentity, int, str]] = []
    for path in sorted(root.glob("*.onnx")):
        match = pattern.match(path.name)
        if not match:
            continue
        identity = MODEL_BY_ID[path.name.rsplit("_b", 1)[0]]
        found.append((path, identity, int(match.group(1)), match.group(2)))
    return found
