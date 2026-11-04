"""The raw export of YOLOX-person (D9, D10, decision 0058).

This module uses ASD-STE100 Simplified Technical English.

A raw export has four steps. Each step is a creation step in the report:

1. ``mmdeploy_export``: the container runs ``exporter/worker/export_fp32.py``. It writes the
   dynamic-batch graph from the upstream configs and the checkpoint. The graph ends with the NMS
   tail of mmdeploy.
2. ``nms_cut``: the host removes the NMS tail (``onnx_convert.nms_cut``), the same cut as for
   RTMDet-person. The head has 80 classes, and the cut keeps class 0 only (``score_class=0``). The
   graph then has the outputs ``boxes`` and ``scores``.
3. ``argmax_score``: the host sets ``scores`` to 0 for each anchor whose top class (the argmax over
   the 80 class scores) is not class 0 (``onnx_convert.argmax_score``). ``scores`` is then the
   upstream person score of mmdet ``YOLOXHead.predict_by_feat``.
4. ``specialize_batch``: the host fixes the batch axis (``onnx_convert.batch``).

The result is ``build/raw/<stem>.onnx``. The intermediate files stay in ``build/raw/work/<stem>/``,
except the three large graphs, which are deleted after a successful export.

The model configs inherit from local configs (t, m, l and x from s; n from t and s). The export key
holds the hash of each file of that chain, so that a change to the s config changes the key of every
size that inherits from it (D10).

``onnx_convert.nms_cut`` and ``onnx_convert.argmax_score`` run the graph in onnxruntime. The adapter
does not import onnxruntime, so this module imports them only inside :func:`export_raw`.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import onnx

from exporter import docker_runner, models
from report_core.hashing import sha256_file

from .identity import NUM_HEAD_CLASSES, SCORE_CLASS, YoloxPersonIdentity, artifact_stem

# Part of the raw-export key. It is the version of the host graph surgery: DETECTOR_GRAPH_VERSION and
# SCORE_CLASS_VERSION of onnx_convert.nms_cut, then ARGMAX_SCORE_VERSION of onnx_convert.argmax_score,
# joined with "-". export_raw compares it with those modules; a test does too.
GRAPH_VERSION = "nmscut1-class1-argmax1"

EXPORT_WORKER = models.REPO_ROOT / "exporter" / "worker" / "export_fp32.py"


def raw_dir(build_root: Path) -> Path:
    return Path(build_root) / "raw"


def raw_path(build_root: Path, identity: YoloxPersonIdentity, batch: int) -> Path:
    return raw_dir(build_root) / f"{artifact_stem(identity, batch, 'fp32')}.onnx"


def base_cfg_sha256(identity: YoloxPersonIdentity) -> list[str]:
    """Return the SHA-256 of each file of the local ``_base_`` chain, in the chain order."""
    return [sha256_file(path) for path in identity.base_cfg_paths]


def export_key(identity: YoloxPersonIdentity, batch: int, checkpoint_sha256: str) -> dict[str, Any]:
    """Return every input that changes the raw export (D10).

    The pipeline hashes this dictionary. It holds the checkpoint, the model config and its local
    ``_base_`` chain, the deploy config, the Dockerfile of the image, the export worker, the graph
    version, the score class, the host ``onnx`` version, the size and the batch.
    """
    return {
        "family": identity.family,
        "model_id": identity.model_id,
        "checkpoint_sha256": checkpoint_sha256,
        "model_cfg_sha256": sha256_file(identity.model_cfg_path),
        "base_cfg_sha256": base_cfg_sha256(identity),
        "deploy_cfg_sha256": sha256_file(identity.deploy_cfg_path),
        "dockerfile_sha256": docker_runner.dockerfile_sha256(),
        "export_worker_sha256": sha256_file(EXPORT_WORKER),
        "graph_version": GRAPH_VERSION,
        "score_class": SCORE_CLASS,
        "onnx_version": onnx.__version__,
        "input_size": [identity.input_height, identity.input_width],
        "batch": batch,
    }


def export_raw(
    identity: YoloxPersonIdentity,
    batch: int,
    build_root: Path,
    *,
    weights_index: Mapping[str, str],
) -> dict[str, Any]:
    """Export the raw fp32 graph for one static batch. Return ``{"path": Path, "steps": [...]}``.

    *weights_index* is the weights label of the image: ``{filename: sha256}``. The container reads
    only the weights of the image. Raises ``RuntimeError`` when the image does not hold the
    checkpoint, when ``GRAPH_VERSION`` does not match ``onnx_convert.nms_cut`` and
    ``onnx_convert.argmax_score``, or when a step fails.
    """
    from onnx_convert import argmax_score, nms_cut
    from onnx_convert import batch as batch_module

    expected = f"{nms_cut.DETECTOR_GRAPH_VERSION}-{nms_cut.SCORE_CLASS_VERSION}-{argmax_score.ARGMAX_SCORE_VERSION}"
    if expected != GRAPH_VERSION:
        raise RuntimeError(
            "yolox_person.export.GRAPH_VERSION does not match onnx_convert.nms_cut and onnx_convert.argmax_score"
        )
    checkpoint_sha256 = weights_index.get(identity.weights)
    if checkpoint_sha256 is None:
        raise RuntimeError(f"the image does not hold {identity.weights}; rebuild the image (--rebuild-docker)")

    stem = artifact_stem(identity, batch, "fp32")
    work = raw_dir(build_root) / "work" / stem
    work.mkdir(parents=True, exist_ok=True)
    dynamic = work / "mmdeploy.onnx"
    pipeline_json = work / "pipeline.json"
    env_json = work / "env.json"
    cut = work / "cut.onnx"
    masked = work / "argmax_score.onnx"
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

    outputs = nms_cut.cut_nms(dynamic, cut, score_class=SCORE_CLASS, head_classes=NUM_HEAD_CLASSES)
    cut_sha256 = sha256_file(cut)

    mask = argmax_score.fix_argmax_score(cut, masked)
    masked_sha256 = sha256_file(masked)

    batch_module.specialize_batch(masked, destination, batch)
    raw_sha256 = sha256_file(destination)

    dynamic.unlink(missing_ok=True)
    cut.unlink(missing_ok=True)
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
                "base_cfgs": list(identity.base_cfgs),
                "base_cfg_sha256": base_cfg_sha256(identity),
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
            "step": "nms_cut",
            "tool": "onnx_convert.nms_cut",
            "version": f"{nms_cut.DETECTOR_GRAPH_VERSION}+{nms_cut.SCORE_CLASS_VERSION}",
            "settings": {
                "outputs": {name: list(shape) for name, shape in outputs.items()},
                "onnx_version": onnx.__version__,
                "score_class": SCORE_CLASS,
                "head_classes": NUM_HEAD_CLASSES,
            },
            "input_sha256": dynamic_sha256,
            "output_sha256": cut_sha256,
        },
        {
            "step": "argmax_score",
            "tool": "onnx_convert.argmax_score",
            "version": argmax_score.ARGMAX_SCORE_VERSION,
            "settings": {
                "score_class": mask["score_class"],
                "classes": mask["classes"],
                "class_tensor": mask["class_tensor"],
                "onnx_version": onnx.__version__,
            },
            "input_sha256": cut_sha256,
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


__all__ = [
    "EXPORT_WORKER",
    "GRAPH_VERSION",
    "base_cfg_sha256",
    "export_key",
    "export_raw",
    "raw_dir",
    "raw_path",
]
