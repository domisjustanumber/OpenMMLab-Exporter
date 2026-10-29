"""The raw export of RTMO body7 (D9, D10).

This module uses ASD-STE100 Simplified Technical English.

A raw export has three steps. Each step is a creation step in the report:

1. ``mmdeploy_export``: the container runs ``exporter/worker/export_fp32.py``. It writes the
   dynamic-batch graph from the upstream configs and the checkpoint. The graph keeps the
   ``NonMaxSuppression`` of mmdeploy and has the outputs ``dets`` and ``keypoints`` (decision 0020).
2. ``masked_score``: the host puts the masked score of each row in the score column of ``dets``
   (``onnx_convert.masked_score``). The rows of one image then do not depend on the other batch
   items, and the pad row scores 0 (decision 0060).
3. ``specialize_batch``: the host fixes the batch axis (``onnx_convert.batch``).

There is no NMS cut for this family (decisions 0020 and 0060). The result is
``build/raw/<stem>.onnx``. The two intermediate graphs stay in ``build/raw/work/<stem>/`` only until
the export succeeds.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import onnx

from exporter import docker_runner, models
from report_core.hashing import sha256_file

from .identity import RtmoIdentity, artifact_stem

# Part of the raw-export key. Change it when the export steps after the container change. The
# "mscore1" part is onnx_convert.masked_score.MASKED_SCORE_VERSION; export_raw compares them.
GRAPH_VERSION = "rtmo2-mscore1"

EXPORT_WORKER = models.REPO_ROOT / "exporter" / "worker" / "export_fp32.py"


def raw_dir(build_root: Path) -> Path:
    return Path(build_root) / "raw"


def raw_path(build_root: Path, identity: RtmoIdentity, batch: int) -> Path:
    return raw_dir(build_root) / f"{artifact_stem(identity, batch, 'fp32')}.onnx"


def export_key(identity: RtmoIdentity, batch: int, checkpoint_sha256: str) -> dict[str, Any]:
    """Return every input that changes the raw export (plan section 5.4).

    The pipeline hashes this dictionary. It holds the checkpoint, the two configs, the Dockerfile
    of the image, the export worker, the graph version, the host ``onnx`` version, the size and the
    batch.
    """
    return {
        "family": identity.family,
        "model_id": identity.model_id,
        "checkpoint_sha256": checkpoint_sha256,
        "model_cfg_sha256": sha256_file(identity.model_cfg_path),
        "deploy_cfg_sha256": sha256_file(identity.deploy_cfg_path),
        "dockerfile_sha256": docker_runner.dockerfile_sha256(),
        "export_worker_sha256": sha256_file(EXPORT_WORKER),
        "graph_version": GRAPH_VERSION,
        "onnx_version": onnx.__version__,
        "input_size": [identity.input_height, identity.input_width],
        "batch": batch,
    }


def export_raw(
    identity: RtmoIdentity,
    batch: int,
    build_root: Path,
    *,
    weights_index: Mapping[str, str],
) -> dict[str, Any]:
    """Export the raw fp32 graph for one static batch. Return ``{"path": Path, "steps": [...]}``.

    *weights_index* is the weights label of the image: ``{filename: sha256}``. The container reads
    only the weights of the image. Raises ``RuntimeError`` when the image does not hold the
    checkpoint, when ``GRAPH_VERSION`` does not match ``onnx_convert.masked_score`` or when a step
    fails.
    """
    from onnx_convert import batch as batch_module
    from onnx_convert import masked_score

    if GRAPH_VERSION != f"rtmo2-{masked_score.MASKED_SCORE_VERSION}":
        raise RuntimeError("rtmo.export.GRAPH_VERSION does not match onnx_convert.masked_score")

    checkpoint_sha256 = weights_index.get(identity.weights)
    if checkpoint_sha256 is None:
        raise RuntimeError(f"the image does not hold {identity.weights}; rebuild the image (--rebuild-docker)")

    stem = artifact_stem(identity, batch, "fp32")
    work = raw_dir(build_root) / "work" / stem
    work.mkdir(parents=True, exist_ok=True)
    dynamic = work / "mmdeploy.onnx"
    pipeline_json = work / "pipeline.json"
    env_json = work / "env.json"
    masked = work / "masked_score.onnx"
    destination = raw_path(build_root, identity, batch)

    source = docker_runner.WeightsSource(None, dict(weights_index), {}, False)
    docker_runner.run_worker(
        "export_fp32.py",
        [
            "--model-cfg", docker_runner.host_to_container(identity.model_cfg_path),
            "--deploy-cfg", docker_runner.host_to_container(identity.deploy_cfg_path),
            "--weights", docker_runner.container_weights_path(identity.weights, source),
            "--out", docker_runner.worker_path(dynamic),
            "--pipeline-out", docker_runner.worker_path(pipeline_json),
            "--env-out", docker_runner.worker_path(env_json),
            "--img-h", str(identity.input_height),
            "--img-w", str(identity.input_width),
        ],
    )
    if not dynamic.is_file():
        raise RuntimeError(f"the export worker did not produce {dynamic}")
    environment = json.loads(env_json.read_text(encoding="utf-8")) if env_json.is_file() else {}
    mmdeploy_version = (environment.get("packages") or {}).get("mmdeploy")
    dynamic_sha256 = sha256_file(dynamic)

    row_topk = masked_score.fix_masked_score(dynamic, masked)
    masked_sha256 = sha256_file(masked)

    batch_module.specialize_batch(masked, destination, batch)
    raw_sha256 = sha256_file(destination)

    dynamic.unlink(missing_ok=True)
    masked.unlink(missing_ok=True)

    steps = [
        {
            "step": "mmdeploy_export",
            "tool": "mmdeploy",
            "version": mmdeploy_version,
            "settings": {
                "image": docker_runner.image_ref(),
                "checkpoint": identity.weights,
                "checkpoint_sha256": checkpoint_sha256,
                "model_cfg": identity.model_cfg,
                "model_cfg_sha256": sha256_file(identity.model_cfg_path),
                "deploy_cfg": identity.deploy_cfg,
                "deploy_cfg_sha256": sha256_file(identity.deploy_cfg_path),
                "input_size": [identity.input_height, identity.input_width],
                "export_worker_sha256": sha256_file(EXPORT_WORKER),
                "dynamic_batch": True,
            },
            "input_sha256": checkpoint_sha256,
            "output_sha256": dynamic_sha256,
        },
        {
            "step": "masked_score",
            "tool": "onnx_convert.masked_score",
            "version": masked_score.MASKED_SCORE_VERSION,
            "settings": {"row_topk": row_topk, "onnx_version": onnx.__version__},
            "input_sha256": dynamic_sha256,
            "output_sha256": masked_sha256,
        },
        {
            "step": "specialize_batch",
            "tool": "onnx_convert.batch",
            "version": onnx.__version__,
            "settings": {"batch_size": batch},
            "input_sha256": masked_sha256,
            "output_sha256": raw_sha256,
        },
    ]
    return {"path": destination, "steps": steps}


__all__ = ["EXPORT_WORKER", "GRAPH_VERSION", "export_key", "export_raw", "raw_dir", "raw_path"]
