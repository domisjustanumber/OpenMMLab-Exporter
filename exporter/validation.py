"""Validation orchestration: PyTorch fp32 baselines and full COCO val2017 ONNX eval.

The PyTorch baseline evaluation runs inside the openmmlab-exporter Docker image
(mmdeploy/mmdet/mmpose live there) with the COCO val2017 dataset mounted read-only at
/repo/coco_cache; every ONNX evaluation runs host-side on the GPU (exporter.onnx_eval),
decoding the artifact as its sidecar declares — it is read from the shared ``../_datasets/coco_data/coco_val2017`` root;
nothing is downloaded. PyTorch baselines are cached on disk per
(model, batch) with a weights sha256 fingerprint.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from exporter import models
from exporter.benchmark import compute_drop_last_stats
from exporter.docker_runner import (
    WeightsSource,
    container_weights_path,
    run_worker,
    worker_path,
)

POSE_FLAG = {"object_detector": [], "pose_estimator": ["--pose"]}

# Bumped whenever _eval_common's scoring changes, so cached baselines scored by
# an older (possibly wrong) scorer are re-evaluated instead of reused.
# 2: COCO category-id mapping (was label + 1) and standard person-only AP/AR.
BASELINE_SCORER_VERSION = 2


class BaselineMismatchError(RuntimeError):
    """The PyTorch baseline does not reproduce the model zoo's published AP."""


def check_published_ap(identity: models.RtmModelIdentity, ap: float | None) -> None:
    """Fail when the PyTorch baseline AP is not within tolerance of the model zoo.

    The weights are the published ones, so a large gap means the evaluation is
    wrong (category mapping, preprocessing, dataset), and every AP compared
    against this baseline would be meaningless.
    """
    if identity.published_ap is None:
        return
    if ap is None or abs(ap - identity.published_ap) > models.PUBLISHED_AP_TOLERANCE:
        raise BaselineMismatchError(
            f"{identity.model_id}: PyTorch baseline AP {ap} is not within "
            f"{models.PUBLISHED_AP_TOLERANCE} of the published AP {identity.published_ap}; "
            "the evaluation pipeline is likely broken"
        )


def _role_flags(identity: models.RtmModelIdentity) -> list[str]:
    flags = list(POSE_FLAG[identity.role])
    if identity.person_only:
        flags.append("--person-only")
    return flags


def count_val_images(coco_cache: Path) -> int:
    val_dir = Path(coco_cache) / "coco" / "images" / "val2017"
    if not val_dir.is_dir():
        return 0
    return sum(1 for _ in val_dir.glob("*.jpg"))


def weights_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _weights_sha(identity: models.RtmModelIdentity, weights_source: WeightsSource | None) -> str:
    """sha256 of the model's main checkpoint, preferred from the baked image."""
    if weights_source is not None:
        sha = weights_source.sha256(identity.weights)
        if sha is not None:
            return sha
    return weights_sha256(identity.weights_path)


def weights_fingerprint(
    identity: models.RtmModelIdentity, weights_source: WeightsSource | None = None
) -> str:
    """sha256 over every checkpoint a model loads, main weights and backbone inits.

    Prefers the image's index, because that is what the container actually reads,
    and falls back to hashing the checkout copies. The composite matters because
    the mmdeploy configs pull backbone checkpoints in via ``init_cfg``, so
    fingerprinting ``weights`` alone would miss part of what a run loaded.
    """
    digest = hashlib.sha256()
    for name in identity.all_weights:
        sha = weights_source.sha256(name) if weights_source is not None else None
        if sha is None:
            path = models.PTH_DIR / name
            sha = weights_sha256(path) if path.is_file() else "missing"
        digest.update(f"{name}:{sha}\n".encode("utf-8"))
    return digest.hexdigest()


def baseline_cache_path(
    identity: models.RtmModelIdentity,
    batch_size: int,
    cache_root: Path | None = None,
) -> Path:
    if cache_root is None:
        cache_root = models.EVAL_CACHE
    stem = Path(identity.weights).stem
    return cache_root / f"{stem}.fp32_coco_val2017_b{batch_size}.report.json"


def _read_json(path: Path) -> dict | None:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_path, path)


def _metrics_out(build_root: Path, name: str) -> Path:
    return Path(build_root) / "metrics" / name


def get_or_create_source_baseline(
    identity: models.RtmModelIdentity,
    batch_size: int,
    *,
    coco_cache: Path,
    build_root: Path = models.BUILD_ROOT,
    gpus: bool = True,
    weights_source: WeightsSource | None = None,
) -> dict:
    """PyTorch fp32 COCO val2017 AP/AR for a model, cached per (weights, batch, scorer).

    Raises BaselineMismatchError (after caching, so a re-run does not repeat the
    eval) when the AP is not within tolerance of the published model-zoo AP.
    """
    weights_sha = _weights_sha(identity, weights_source)
    fingerprint = weights_fingerprint(identity, weights_source)
    cache_path = baseline_cache_path(identity, batch_size)
    cached = _read_json(cache_path)
    if (
        cached
        and cached.get("weights_fingerprint") == fingerprint
        and cached.get("scorer_version") == BASELINE_SCORER_VERSION
    ):
        cached["from_cache"] = True
        check_published_ap(identity, cached.get("ap"))
        return cached

    metrics_path = _metrics_out(build_root, f"{identity.model_id}_pth_b{batch_size}_metrics.json")
    run_worker(
        "eval_pth.py",
        [
            "--model-cfg", worker_path(identity.model_cfg_path),
            "--weights", container_weights_path(identity.weights, weights_source),
            "--batch", str(batch_size),
            "--coco-root", "/repo/coco_cache",
            "--out", worker_path(metrics_path),
            *_role_flags(identity),
        ],
        coco_cache=coco_cache,
        gpus=gpus,
    )
    metrics = _read_json(metrics_path)
    if metrics is None:
        raise RuntimeError(f"eval worker did not produce {metrics_path}")

    payload = {
        "cache_key": f"{identity.model_id}:fp32:{models.DATASET_NAME}:b{batch_size}",
        "weights_sha256": weights_sha,
        "weights_fingerprint": fingerprint,
        "scorer_version": BASELINE_SCORER_VERSION,
        "published_ap": identity.published_ap,
        "ap": metrics.get("ap"),
        "ar": metrics.get("ar"),
        "metrics_detail": metrics.get("metrics_detail", {}),
        "from_cache": False,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": models.DATASET_NAME,
        "cache_path": str(cache_path),
    }
    _atomic_write_json(cache_path, payload)
    check_published_ap(identity, payload["ap"])
    return payload


def validate_onnx_artifact(
    identity: models.RtmModelIdentity,
    batch_size: int,
    precision: str,
    artifact_path: Path,
    *,
    coco_cache: Path,
    exports_root: Path = models.EXPORTS_ROOT,
    build_root: Path = models.BUILD_ROOT,
) -> dict:
    """Full COCO val2017 AP/AR for an exported ONNX artifact, evaluated host-side on the GPU.

    The artifact is decoded exactly as its family sidecar declares (exporter.onnx_eval), so
    the sidecar must already list it. Pose models have no host-side eval yet: their ONNX
    metrics are reported as not evaluated rather than run through mmdeploy in the container.
    """
    metrics_path = _metrics_out(
        build_root, f"{identity.model_id}_{precision}_b{batch_size}_metrics.json"
    )
    if identity.role == models.ROLE_POSE_ESTIMATOR:
        full = count_val_images(coco_cache)
        print(f"warning: no host-side ONNX eval for {identity.model_id} yet; AP not measured")
        return {"ap": None, "ar": None, "onnx_eval": "not_implemented_for_pose",
                **compute_drop_last_stats(full, batch_size)}

    from exporter import onnx_eval

    metrics = onnx_eval.evaluate_detector(
        Path(artifact_path),
        models.sidecar_path(identity.family, exports_root),
        identity.size_key,
        Path(coco_cache),
    )
    onnx_eval.write_metrics(metrics_path, metrics)
    return metrics
