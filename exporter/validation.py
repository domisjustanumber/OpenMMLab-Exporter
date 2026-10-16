"""Validation orchestration: PyTorch fp32 baselines and full COCO val2017 ONNX eval.

AP/AR evaluation runs inside the rtm-exporter Docker image (mmdeploy/mmdet/
mmpose live there) with the COCO val2017 cache mounted read-only at
/repo/coco_cache — the cache is reused from the sibling Ultralytics-Exporter
checkout; nothing is downloaded. PyTorch baselines are cached on disk per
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
from exporter.docker_runner import host_to_container, run_worker, worker_path

POSE_FLAG = {"object_detector": [], "pose_estimator": ["--pose"]}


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


def baseline_cache_path(
    identity: models.RtmModelIdentity,
    batch_size: int,
    cache_root: Path | None = None,
) -> Path:
    if cache_root is None:
        cache_root = models.MODEL_CACHE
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


def _metrics_out(exports_root: Path, name: str) -> Path:
    return exports_root / ".cache" / name


def get_or_create_source_baseline(
    identity: models.RtmModelIdentity,
    batch_size: int,
    *,
    coco_cache: Path,
    exports_root: Path = models.EXPORTS_ROOT,
    gpus: bool = True,
) -> dict:
    """PyTorch fp32 COCO val2017 AP/AR for a model, cached per (weights, batch)."""
    sha = weights_sha256(identity.weights_path)
    cache_path = baseline_cache_path(identity, batch_size)
    cached = _read_json(cache_path)
    if cached and cached.get("weights_sha256") == sha:
        cached["from_cache"] = True
        return cached

    metrics_path = _metrics_out(exports_root, f"{identity.model_id}_pth_b{batch_size}_metrics.json")
    run_worker(
        "eval_pth.py",
        [
            "--model-cfg", worker_path(identity.baseline_model_cfg_path),
            "--weights", worker_path(identity.weights_path),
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
        "weights_sha256": sha,
        "ap": metrics.get("ap"),
        "ar": metrics.get("ar"),
        "metrics_detail": metrics.get("metrics_detail", {}),
        "from_cache": False,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": models.DATASET_NAME,
        "cache_path": str(cache_path),
    }
    _atomic_write_json(cache_path, payload)
    return payload


def validate_onnx_artifact(
    identity: models.RtmModelIdentity,
    batch_size: int,
    precision: str,
    artifact_path: Path,
    *,
    coco_cache: Path,
    exports_root: Path = models.EXPORTS_ROOT,
    gpus: bool = True,
) -> dict:
    """Full COCO val2017 AP/AR for an exported ONNX artifact (in-container eval)."""
    metrics_path = _metrics_out(
        exports_root, f"{identity.model_id}_{precision}_b{batch_size}_metrics.json"
    )
    run_worker(
        "eval_onnx.py",
        [
            "--model-cfg", worker_path(identity.model_cfg_path),
            "--deploy-cfg", worker_path(identity.deploy_cfg_path),
            "--onnx", worker_path(Path(artifact_path)),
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

    if "evaluated_image_count" not in metrics:
        full = metrics.get("full_image_count", count_val_images(coco_cache))
        stats = compute_drop_last_stats(full, batch_size)
        metrics.update(stats)
    metrics.setdefault("batching_policy", "drop_last")
    metrics.setdefault("static_batch_size", batch_size)
    return metrics
