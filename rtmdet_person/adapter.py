"""The RTMDet-person family adapter.

This module uses ASD-STE100 Simplified Technical English.

:class:`RtmdetPersonAdapter` satisfies the ``pipeline.family.FamilyAdapter`` interface by structure.
This package does not import ``pipeline``, ``onnx_runtime``, ``onnxruntime`` or ``skellybench``.
Every value that crosses the boundary is plain data.

``capabilities["sidecar"]`` is False: the sidecar spec of the family is pending (decision 0050). The
pipeline writes no sidecar for this family for now. ``sidecar()`` still builds the content.
``sidecar()`` is a draft writer from before sidecar spec 2.0.0. ``capabilities["sidecar_writer"]`` is
False (the default), so the run and the hand-over tool never call it (decision 9JQK).

The checkpoint hashes come from the weights label of the Docker image (D24, D30). The adapter reads
them through ``image_weights``, a function without arguments that returns ``{filename: sha256}``.
The default reads the label of ``docker_runner.image_ref()``. A test, or a pipeline that has the
index already, can pass another function. The adapter reads the index once and keeps it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from exporter import docker_runner
from report_core.hashing import sha256_file

from . import benchmark_contract, contract, export, model_report, source_validation
from .identity import (
    FAMILY,
    FAMILY_BRANCH,
    IDENTITIES,
    SIDECAR_FILENAME,
    RtmdetPersonIdentity,
    artifact_stem,
)
from .sidecar import build_sidecar


class RtmdetPersonAdapter:
    """The adapter of the ``rtmdet-person`` family (nano 320, medium 640)."""

    family = FAMILY
    capabilities = {"accuracy": True, "performance": True, "sidecar": False}
    precisions = ("fp32", "fp16")

    def __init__(self, image_weights: Callable[[], Mapping[str, str]] | None = None) -> None:
        self._image_weights = image_weights or docker_runner.image_weights_index
        self._weights_cache: dict[str, str] | None = None

    def _weights(self) -> Mapping[str, str]:
        if self._weights_cache is None:
            self._weights_cache = dict(self._image_weights())
        return self._weights_cache

    def _checkpoint_sha256(self, identity: RtmdetPersonIdentity) -> str:
        sha256 = self._weights().get(identity.weights)
        if sha256 is None:
            raise RuntimeError(
                f"the image does not hold {identity.weights}; rebuild the image (--rebuild-docker)"
            )
        return sha256

    # --- identity and layout -------------------------------------------------------------------
    def identities(self) -> Sequence[RtmdetPersonIdentity]:
        """Return the nano and medium identities, smallest first."""
        return IDENTITIES

    def size_rank(self, identity: RtmdetPersonIdentity) -> int:
        """Return 0 for nano and 1 for medium."""
        return identity.size_rank

    def family_dir(self, exports_root: Path) -> Path:
        """Return ``<exports_root>/detectors/object_detectors/rtmdet-person``."""
        return Path(exports_root) / FAMILY_BRANCH

    def artifact_stem(self, identity: RtmdetPersonIdentity, batch: int, precision: str) -> str:
        """Return ``rtmdet-person-<size>_b<batch>_<precision>``."""
        return artifact_stem(identity, batch, precision)

    # --- source and export ---------------------------------------------------------------------
    def checkpoint(self, identity: RtmdetPersonIdentity, image_weights: Mapping[str, str]) -> dict[str, Any]:
        """Return the checkpoint record: manifest URL, image SHA-256, no MD5, and the config sidecar."""
        sha256 = image_weights.get(identity.weights)
        if sha256 is None:
            raise RuntimeError(f"the image weights label has no entry for {identity.weights}")
        return {
            "url": docker_runner.manifest_checkpoints()[identity.weights],
            "filename": identity.weights,
            "sha256": sha256,
            "md5": None,
            "config_sidecar": {"url": identity.config_url, "sha256": sha256_file(identity.model_cfg_path)},
        }

    def export_key(self, identity: RtmdetPersonIdentity, batch: int) -> dict[str, Any]:
        """Return the inputs of the raw export (D10). See :func:`rtmdet_person.export.export_key`."""
        return export.export_key(identity, batch, self._checkpoint_sha256(identity))

    def export_raw(self, identity: RtmdetPersonIdentity, batch: int, build_root: Path) -> dict[str, Any]:
        """Export in the container, cut the NMS tail, fix the batch. Write ``build/raw/<stem>.onnx``."""
        return export.export_raw(identity, batch, build_root, weights_index=self._weights())

    def output_names(self, identity: RtmdetPersonIdentity) -> list[str]:
        """Return ``["boxes", "scores"]``."""
        return list(contract.OUTPUT_NAMES)

    def validate_artifact(self, model: Any, identity: RtmdetPersonIdentity, batch: int) -> list[str]:
        """Return the problems against the artifact contract (plan section 7). Empty means valid."""
        return contract.validate(model, identity, batch)

    # --- accuracy ------------------------------------------------------------------------------
    def source_key(self, identity: RtmdetPersonIdentity, batch: int, dataset: Mapping[str, Any]) -> dict[str, Any]:
        """Return the inputs of the source pass (D11). *dataset* also carries the host ``gpu_uuid``."""
        return source_validation.source_key(
            identity,
            batch,
            dataset,
            checkpoint_sha256=self._checkpoint_sha256(identity),
            evaluation=model_report.evaluation(),
        )

    def run_source_validation(
        self,
        identity: RtmdetPersonIdentity,
        batch: int,
        image_ids: Sequence[int],
        dataset_root: Path,
        build_root: Path,
    ) -> dict[str, Any]:
        """Run mmdet ``tools/test.py`` in the container on *image_ids*. Return a ``SourceResult``."""
        return source_validation.run_source_validation(
            identity, batch, image_ids, dataset_root, build_root, weights_index=self._weights()
        )

    def evaluation(self, identity: RtmdetPersonIdentity) -> dict[str, Any]:
        """Return the shared evaluation settings: person category, bbox, 100 detections."""
        return model_report.evaluation()

    def dataset(self, identity: RtmdetPersonIdentity) -> dict[str, Any]:
        """Return COCO val2017, ``instances_val2017.json``, category 1 person."""
        return model_report.dataset()

    def onnx_input(self, identity: RtmdetPersonIdentity) -> dict[str, Any]:
        """Return the host preprocessing: letterbox, ``imagenet_bgr``, BGR."""
        return model_report.onnx_input(identity)

    def onnx_decode(self, identity: RtmdetPersonIdentity) -> dict[str, Any]:
        """Return ``{"key": "nms_boxes_scores", "params": <sidecar decode block>}``."""
        return model_report.onnx_decode()

    def category_map(self) -> dict[int, int]:
        """Return ``{0: 1}``: the person label is COCO category 1."""
        return model_report.category_map()

    def thresholds(self, precision: str) -> dict[str, float]:
        """Return the D5 thresholds: 0.005 for fp32, 0.01 for fp16. Warn equals fail."""
        return model_report.thresholds(precision)

    def reference_ap(self, identity: RtmdetPersonIdentity) -> float | None:
        """Return the published model-zoo AP (0.403 nano, 0.625 medium)."""
        return model_report.reference_ap(identity)

    # --- reports -------------------------------------------------------------------------------
    def subject_block(self, identity: RtmdetPersonIdentity, batch: int | None, precision: str | None) -> dict[str, Any]:
        """Return the family part of a benchmark subject. ``precision=None`` is the source."""
        return model_report.subject_block(identity, batch, precision)

    def model_block(self, identity: RtmdetPersonIdentity, batch: int | None, precision: str | None) -> dict[str, Any]:
        """Return the family part of a model report ``model`` block, with ``variant``."""
        return model_report.model_block(identity, batch, precision)

    def notes(self, identity: RtmdetPersonIdentity, precision: str) -> dict[str, str | None]:
        """Return the accuracy and performance notes (D23)."""
        return model_report.notes(identity, precision)

    # --- sidecar -------------------------------------------------------------------------------
    def sidecar_filename(self) -> str:
        """Return ``rtmdet-person.yaml``."""
        return SIDECAR_FILENAME

    def sidecar(self, artifacts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Build the sidecar content from the valid artifacts. No directory scan."""
        return build_sidecar(artifacts)

    # --- benchmark contract --------------------------------------------------------------------
    def check_source_environment(self, environment: Mapping[str, Any]) -> str:
        """Fail closed when the container reports another mmdet version. Return the device."""
        return benchmark_contract.check_source_environment(environment)


ADAPTER = RtmdetPersonAdapter()

__all__ = ["ADAPTER", "RtmdetPersonAdapter"]
