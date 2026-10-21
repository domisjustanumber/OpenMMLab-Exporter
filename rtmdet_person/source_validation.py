"""The source pass of RTMDet-person: score the checkpoint with mmdet ``tools/test.py`` (D4, D11, D20).

This module uses ASD-STE100 Simplified Technical English.

The container does the work. :func:`run_source_validation` calls two workers through
``docker_runner.run_worker``:

- ``collect_env.py --all-packages --gpu-uuid`` writes the environment of the container.
- ``eval_pth.py --image-ids ... --predictions-out ...`` runs ``tools/test.py`` on the given images
  and scores the result with pycocotools in the container.

The host reads the JSON files from ``build/source/<model_id>_b<batch>/`` and returns plain data
(a ``SourceResult``). The host does not score the detections again (D21).

The COCO root must have the layout ``<dataset_root>/coco/annotations`` and
``<dataset_root>/coco/images/val2017``. The root is mounted at ``/repo/coco_cache``.
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from exporter import docker_runner, models
from report_core.hashing import sha256_file

from . import benchmark_contract
from .identity import MMDET_TEST_CFG, RtmdetPersonIdentity

CONTAINER_COCO_ROOT = "/repo/coco_cache"
WORKER_DIR = models.REPO_ROOT / "exporter" / "worker"
KEY_WORKERS = ("eval_pth.py", "_eval_common.py")
MMDET_TOOLS_COMMIT = "44ebd17b145c2372c4b700bfb9cb20dbd28ab64a"
"""The commit of the mmdetection clone that gives ``tools/test.py`` (``Dockerfile.exporter``)."""

COCO_STAT_NAMES = (
    "AP", "AP50", "AP75", "APs", "APm", "APl",
    "AR1", "AR10", "AR100", "ARs", "ARm", "ARl",
)
"""The names of the twelve COCOeval ``stats`` values, in order."""

CATEGORY_MAP = {0: 1}
"""The model class index to COCO category id. The person-only label 0 is category 1 (0001)."""


class SourceValidationError(RuntimeError):
    """A worker output is missing or does not have the expected shape."""


def source_key(
    identity: RtmdetPersonIdentity,
    batch: int,
    dataset: Mapping[str, Any],
    *,
    checkpoint_sha256: str,
    evaluation: Mapping[str, Any],
) -> dict[str, Any]:
    """Return every input that changes the source pass (plan section 5.3).

    The pipeline hashes this dictionary. *dataset* holds the annotation hash, the image-list hash
    and ``gpu_uuid``, the physical GPU of the host CUDA device. The pipeline sets them. The
    Dockerfile hash is used and not the image digest, because the digest changes when any
    checkpoint is added.
    """
    return {
        "family": identity.family,
        "model_id": identity.model_id,
        "checkpoint_sha256": checkpoint_sha256,
        "dockerfile_sha256": docker_runner.dockerfile_sha256(),
        "worker_sha256": {name: sha256_file(WORKER_DIR / name) for name in KEY_WORKERS},
        "model_cfg_sha256": sha256_file(identity.model_cfg_path),
        "dataset": dict(dataset),
        "batch": batch,
        "evaluation": dict(evaluation),
        "source_tool": benchmark_contract.SOURCE_TOOL,
        "device": benchmark_contract.DEVICE,
    }


def _read_json(path: Path, what: str) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise SourceValidationError(f"the {what} file {path} is missing or not valid JSON: {error}") from error


def stats_to_metrics(stats: Sequence[float]) -> dict[str, float]:
    """Name the twelve COCOeval stats. Raises when there are not twelve."""
    if len(stats) != len(COCO_STAT_NAMES):
        raise SourceValidationError(f"expected {len(COCO_STAT_NAMES)} COCO stats, found {len(stats)}")
    return {name: float(value) for name, value in zip(COCO_STAT_NAMES, stats)}


def convert_detections(raw: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Convert worker detections to COCO detections: xyxy to xywh, label to category id."""
    detections: list[dict[str, Any]] = []
    for item in raw["detections"]:
        x1, y1, x2, y2 = (float(value) for value in item["bbox_xyxy"])
        detections.append(
            {
                "image_id": int(item["image_id"]),
                "category_id": CATEGORY_MAP[int(item["label"])],
                "bbox_xywh": (x1, y1, x2 - x1, y2 - y1),
                "score": float(item["score"]),
            }
        )
    return detections


def container_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """Reduce ``docker_runner.image_record()`` to the container block of an environment."""
    return {
        "image": record.get("image"),
        "tag": record.get("tag"),
        "digest": record.get("digest"),
        "dockerfile_sha256": record.get("dockerfile_sha256"),
        "published": bool(record.get("published")),
    }


def environment_block(env: Mapping[str, Any], record: Mapping[str, Any]) -> dict[str, Any]:
    """Build the arguments of ``skellybench.blocks.build_external_environment``.

    ``python`` is a mapping with ``version``, as the skellybench environment schema requires. Each
    ``package_sources`` entry has the shape of a PEP 610 record, like the skellybench probes write.
    """
    return {
        "python": {
            "implementation": "CPython",
            "version": env.get("python_version"),
            "platform": env.get("platform"),
        },
        "packages": dict(env.get("all_packages") or env.get("packages") or {}),
        "package_sources": {
            benchmark_contract.SOURCE_LIBRARY: {
                "vcs": "git",
                "url": "https://github.com/open-mmlab/mmdetection.git",
                "commit": MMDET_TOOLS_COMMIT,
                "requested_revision": f"v{benchmark_contract.SUPPORTED_MMDET_VERSION}",
                "role": "tools/test.py clone; the package itself is installed from PyPI",
            },
        },
        "container": container_record(record),
        "collected_by": "exporter:docker",
    }


def run_source_validation(
    identity: RtmdetPersonIdentity,
    batch: int,
    image_ids: Sequence[int],
    dataset_root: Path,
    build_root: Path,
    *,
    weights_index: Mapping[str, str],
) -> dict[str, Any]:
    """Score the source checkpoint with mmdet ``tools/test.py`` on *image_ids*. Return a ``SourceResult``.

    Raises:
        UnsupportedSourceLibraryError: When the container reports another mmdet version.
        SourceValidationError: When a worker output is missing or malformed.
        RuntimeError: When a worker fails.
    """
    work = Path(build_root) / "source" / f"{identity.model_id}_b{batch}"
    work.mkdir(parents=True, exist_ok=True)
    ids_path = work / "image_ids.json"
    metrics_path = work / "metrics.json"
    predictions_path = work / "predictions.json"
    env_path = work / "env.json"
    for stale in (metrics_path, predictions_path, env_path):
        stale.unlink(missing_ok=True)
    ids_path.write_text(json.dumps([int(value) for value in image_ids]), encoding="utf-8")

    docker_runner.run_worker(
        "collect_env.py",
        ["--out", docker_runner.worker_path(env_path), "--all-packages", "--gpu-uuid"],
        gpus=True,
    )
    environment = _read_json(env_path, "environment")
    device = benchmark_contract.check_source_environment(environment)  # fail closed, before the pass

    source = docker_runner.WeightsSource(None, dict(weights_index), {}, False)
    started = time.monotonic()
    docker_runner.run_worker(
        "eval_pth.py",
        [
            "--model-cfg", docker_runner.worker_path(identity.model_cfg_path),
            "--weights", docker_runner.container_weights_path(identity.weights, source),
            "--batch", str(batch),
            "--coco-root", CONTAINER_COCO_ROOT,
            "--out", docker_runner.worker_path(metrics_path),
            "--person-only",
            "--device", device,
            "--image-ids", docker_runner.worker_path(ids_path),
            "--predictions-out", docker_runner.worker_path(predictions_path),
        ],
        coco_cache=Path(dataset_root),
        gpus=True,
    )
    wall_seconds = time.monotonic() - started

    metrics = _read_json(metrics_path, "metrics")
    predictions = _read_json(predictions_path, "predictions")
    timing = dict(metrics.get("timing") or {})
    timing["wall_seconds"] = round(wall_seconds, 3)
    timing["image_count"] = float(metrics.get("evaluated_image_count") or len(predictions.get("image_ids", ())))
    return {
        "metrics": stats_to_metrics(metrics.get("stats") or []),
        "scorer": {"tool": benchmark_contract.SCORER_TOOL, "version": metrics.get("pycocotools_version")},
        "decode": json.loads(json.dumps(MMDET_TEST_CFG)),
        "detections": convert_detections(predictions),
        "timing": timing,
        "environment": environment_block(environment, docker_runner.image_record(weights_index)),
        "gpu_uuid": environment.get("gpu_uuid"),
    }


__all__ = [
    "CATEGORY_MAP",
    "COCO_STAT_NAMES",
    "SourceValidationError",
    "convert_detections",
    "environment_block",
    "run_source_validation",
    "source_key",
    "stats_to_metrics",
]
