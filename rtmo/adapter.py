"""The RTMO body7 family adapter (export only).

This module uses ASD-STE100 Simplified Technical English.

:class:`RtmoAdapter` satisfies the ``pipeline.family.FamilyAdapter`` interface by structure. This
package does not import ``pipeline``, ``onnx_runtime``, ``onnxruntime`` or ``skellybench``. Every
value that crosses the boundary is plain data.

D6: the pose families are export only. ``capabilities`` has both flags set to ``False``. These
methods raise ``NotImplementedError``, because no pass can use a value from them yet:
``source_key``, ``run_source_validation``, ``evaluation``, ``dataset`` and ``onnx_decode``. These methods return
plain data: ``onnx_input``, ``category_map``, ``thresholds``, ``reference_ap`` (``None``),
``notes`` (both ``None``), ``subject_block`` and ``model_block``.

``sidecar`` is False (decision 0050). The pipeline writes no sidecar for this family for now.
``sidecar_filename`` and ``sidecar`` stay, because the interface requires them and the later sidecar
round uses them. ``sidecar`` is a draft writer from before sidecar spec 2.0.0.
``capabilities["sidecar_writer"]`` is False (the default), so the run and the hand-over tool never call
it (decision 9JQK).

The checkpoint hashes come from the weights label of the Docker image (D24, D30). The adapter reads
them through ``image_weights``, a function without arguments that returns ``{filename: sha256}``.
The default reads the label of ``docker_runner.image_ref()``. The adapter reads the index once and
keeps it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from exporter import docker_runner
from report_core.hashing import sha256_file

from . import contract, export, model_report
from .identity import (
    FAMILY,
    FAMILY_BRANCH,
    IDENTITIES,
    SIDECAR_FILENAME,
    RtmoIdentity,
    artifact_stem,
)
from .sidecar import build_sidecar

_NOT_IMPLEMENTED = "{what} is not implemented for rtmo-coco17-body7: pose families are export only (D6)"


class RtmoAdapter:
    """The adapter of the ``rtmo-coco17-body7`` family (t 416, s, m and l 640)."""

    family = FAMILY
    capabilities = {"accuracy": False, "performance": False, "sidecar": False}
    precisions = ("fp32", "fp16")

    def __init__(self, image_weights: Callable[[], Mapping[str, str]] | None = None) -> None:
        self._image_weights = image_weights or docker_runner.image_weights_index
        self._weights_cache: dict[str, str] | None = None

    def _weights(self) -> Mapping[str, str]:
        if self._weights_cache is None:
            self._weights_cache = dict(self._image_weights())
        return self._weights_cache

    def _checkpoint_sha256(self, identity: RtmoIdentity) -> str:
        sha256 = self._weights().get(identity.weights)
        if sha256 is None:
            raise RuntimeError(
                f"the image does not hold {identity.weights}; rebuild the image (--rebuild-docker)"
            )
        return sha256

    # --- identity and layout -------------------------------------------------------------------
    def identities(self) -> Sequence[RtmoIdentity]:
        """Return the t, s, m and l identities, smallest first."""
        return IDENTITIES

    def size_rank(self, identity: RtmoIdentity) -> int:
        """Return 0 for t, 1 for s, 2 for m and 3 for l."""
        return identity.size_rank

    def family_dir(self, exports_root: Path) -> Path:
        """Return ``<exports_root>/detectors/keypoint_detectors/rtmo/coco17``."""
        return Path(exports_root) / FAMILY_BRANCH

    def artifact_stem(self, identity: RtmoIdentity, batch: int, precision: str) -> str:
        """Return ``rtmo-coco17-body7-<size>_b<batch>_<precision>``."""
        return artifact_stem(identity, batch, precision)

    # --- source and export ---------------------------------------------------------------------
    def checkpoint(self, identity: RtmoIdentity, image_weights: Mapping[str, str]) -> dict[str, Any]:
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

    def export_key(self, identity: RtmoIdentity, batch: int) -> dict[str, Any]:
        """Return the inputs of the raw export (D10). See :func:`rtmo.export.export_key`."""
        return export.export_key(identity, batch, self._checkpoint_sha256(identity))

    def export_raw(self, identity: RtmoIdentity, batch: int, build_root: Path) -> dict[str, Any]:
        """Export in the container, add the masked score (0060), fix the batch. Write ``build/raw/<stem>.onnx``.

        There is no NMS cut.
        """
        return export.export_raw(identity, batch, build_root, weights_index=self._weights())

    def output_names(self, identity: RtmoIdentity) -> list[str]:
        """Return ``["dets", "keypoints"]``."""
        return list(contract.OUTPUT_NAMES)

    def validate_artifact(self, model: Any, identity: RtmoIdentity, batch: int) -> list[str]:
        """Return the problems against the artifact contract (plan section 7). Empty means valid."""
        return contract.validate(model, identity, batch)

    # --- accuracy (not implemented, D6) --------------------------------------------------------
    def source_key(self, identity: RtmoIdentity, batch: int, dataset: Mapping[str, Any]) -> dict[str, Any]:
        """Raise ``NotImplementedError``: there is no source pass (D6)."""
        raise NotImplementedError(_NOT_IMPLEMENTED.format(what="source_key"))

    def run_source_validation(
        self,
        identity: RtmoIdentity,
        batch: int,
        image_ids: Sequence[int],
        dataset_root: Path,
        build_root: Path,
    ) -> dict[str, Any]:
        """Raise ``NotImplementedError``: the source pass needs OKS scoring in skellybench (D6)."""
        raise NotImplementedError(_NOT_IMPLEMENTED.format(what="run_source_validation"))

    def evaluation(self, identity: RtmoIdentity) -> dict[str, Any]:
        """Raise ``NotImplementedError``: there are no shared evaluation settings (D6)."""
        raise NotImplementedError(_NOT_IMPLEMENTED.format(what="evaluation"))

    def dataset(self, identity: RtmoIdentity) -> dict[str, Any]:
        """Raise ``NotImplementedError``: no pass reads a dataset, and the family writes no reports (D6)."""
        raise NotImplementedError(_NOT_IMPLEMENTED.format(what="dataset"))

    def onnx_input(self, identity: RtmoIdentity) -> dict[str, Any]:
        """Return the host preprocessing: ``fit``, no normalization, BGR."""
        return model_report.onnx_input(identity)

    def onnx_decode(self, identity: RtmoIdentity) -> dict[str, Any]:
        """Raise ``NotImplementedError``: ``onnx_runtime`` has no decoder for this family (D6)."""
        raise NotImplementedError(_NOT_IMPLEMENTED.format(what="onnx_decode"))

    def category_map(self) -> dict[int, int]:
        """Return ``{0: 1}``: the person label is COCO category 1."""
        return model_report.category_map()

    def thresholds(self, precision: str) -> dict[str, float]:
        """Return the D5 thresholds: 0.005 for fp32, 0.01 for fp16. No pass uses them yet."""
        return model_report.thresholds(precision)

    def reference_ap(self, identity: RtmoIdentity) -> float | None:
        """Return ``None``: no gate against the published AP in this phase."""
        return None

    # --- reports -------------------------------------------------------------------------------
    def subject_block(self, identity: RtmoIdentity, batch: int | None, precision: str | None) -> dict[str, Any]:
        """Return the family part of a benchmark subject. ``precision=None`` is the source."""
        return model_report.subject_block(identity, batch, precision)

    def model_block(self, identity: RtmoIdentity, batch: int | None, precision: str | None) -> dict[str, Any]:
        """Return the family part of a model report ``model`` block, with ``variant``."""
        return model_report.model_block(identity, batch, precision)

    def notes(self, identity: RtmoIdentity, precision: str) -> dict[str, str | None]:
        """Return both notes as ``None``."""
        return model_report.notes(identity, precision)

    # --- sidecar -------------------------------------------------------------------------------
    def sidecar_filename(self) -> str:
        """Return ``rtmo-coco17-body7.yaml``."""
        return SIDECAR_FILENAME

    def sidecar(self, artifacts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Build the sidecar content from the valid artifacts. No directory scan.

        The pipeline does not call this method while ``capabilities["sidecar"]`` is False (decision 0050).
        """
        return build_sidecar(artifacts)


ADAPTER = RtmoAdapter()

__all__ = ["ADAPTER", "RtmoAdapter"]
