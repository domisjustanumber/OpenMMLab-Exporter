"""The RTMW-wholebody family adapter.

This module uses ASD-STE100 Simplified Technical English.

:class:`RtmwAdapter` satisfies the ``pipeline.family.FamilyAdapter`` interface by structure. This
package does not import ``pipeline``, ``onnx_runtime``, ``onnxruntime`` or ``skellybench``. Every
value that crosses the boundary is plain data.

The family is export only (D6): ``accuracy`` and ``performance`` are False. ``sidecar`` is False too
(decision 0050), so the run writes no sidecar for the family. ``sidecar_writer`` is True:
:meth:`RtmwAdapter.sidecar` follows sidecar spec 2.0.0 and the interface of
``pipeline.family.FamilyAdapter.sidecar``. The accuracy methods exist because the interface requires them. These raise ``NotImplementedError`` because nothing meaningful
exists for them: ``source_key``, ``run_source_validation``, ``evaluation``, ``dataset`` and
``category_map``.
These return data: ``onnx_input``, ``onnx_decode`` (the sidecar declaration), ``thresholds`` and
``reference_ap`` (``None``).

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
from .identity import FAMILY, FAMILY_BRANCH, IDENTITIES, SIDECAR_FILENAME, RtmwIdentity, artifact_stem
from .sidecar import build_sidecar

SIDECAR_SECTIONS: tuple[str, ...] = (
    "format.file_layout",
    "format.composition",
    "format.versioning",
    "common.identity",
    "common.sizes_and_artifacts",
    "common.batching",
    "common.batch_conversion",
    "common.input",
    "common.outputs",
    "common.license",
    "pre.resize.affine_crop",
    "pre.resize.interpolation",
    "pre.normalize",
    "post.keypoint.schema",
    "post.keypoint.decode.simcc",
    "post.keypoint.score_map",  # proposed section (ADR-557Y), after the SimCC decode in the section map
    "post.keypoint.overlay",
    "post.unprojection",
)
"""The spec sections of ``rtmw-wholebody133.yaml``, in the order of the spec section map (hand-over ``sections``).

``pre.resize.interpolation`` is in the list. One of its selectors is ``input.resize.method=affine_crop``,
and the sidecar writes ``input.resize.interpolation``.
"""


class RtmwAdapter:
    """The adapter of the ``rtmw-wholebody133`` family (M, L and X at 256x192; L and X at 384x288)."""

    family = FAMILY
    capabilities = {"accuracy": False, "performance": False, "sidecar": False, "sidecar_writer": True}
    precisions = ("fp32", "fp16")

    def __init__(self, image_weights: Callable[[], Mapping[str, str]] | None = None) -> None:
        self._image_weights = image_weights or docker_runner.image_weights_index
        self._weights_cache: dict[str, str] | None = None

    def _weights(self) -> Mapping[str, str]:
        if self._weights_cache is None:
            self._weights_cache = dict(self._image_weights())
        return self._weights_cache

    def _checkpoint_sha256(self, identity: RtmwIdentity) -> str:
        sha256 = self._weights().get(identity.weights)
        if sha256 is None:
            raise RuntimeError(
                f"the image does not hold {identity.weights}; rebuild the image (--rebuild-docker)"
            )
        return sha256

    # --- identity and layout -------------------------------------------------------------------
    def identities(self) -> Sequence[RtmwIdentity]:
        """Return the five identities, smallest first: m, l-256, x-256, l-384, x-384."""
        return IDENTITIES

    def size_rank(self, identity: RtmwIdentity) -> int:
        """Return 0 to 4 in the order of :meth:`identities`."""
        return identity.size_rank

    def family_dir(self, exports_root: Path) -> Path:
        """Return ``<exports_root>/detectors/keypoint_detectors/rtmw/wholebody133``."""
        return Path(exports_root) / FAMILY_BRANCH

    def artifact_stem(self, identity: RtmwIdentity, batch: int, precision: str) -> str:
        """Return ``rtmw-wholebody133-<size>_b<batch>_<precision>``."""
        return artifact_stem(identity, batch, precision)

    # --- source and export ---------------------------------------------------------------------
    def checkpoint(self, identity: RtmwIdentity, image_weights: Mapping[str, str]) -> dict[str, Any]:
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

    def export_key(self, identity: RtmwIdentity, batch: int) -> dict[str, Any]:
        """Return the inputs of the raw export (D10). See :func:`rtmw.export.export_key`."""
        return export.export_key(identity, batch, self._checkpoint_sha256(identity))

    def export_raw(self, identity: RtmwIdentity, batch: int, build_root: Path) -> dict[str, Any]:
        """Export in the container, fix the batch. Write ``build/raw/<stem>.onnx``. No NMS cut."""
        return export.export_raw(identity, batch, build_root, weights_index=self._weights())

    def output_names(self, identity: RtmwIdentity) -> list[str]:
        """Return ``["simcc_x", "simcc_y"]``."""
        return list(contract.OUTPUT_NAMES)

    def validate_artifact(self, model: Any, identity: RtmwIdentity, batch: int) -> list[str]:
        """Return the problems against the artifact contract (plan section 7). Empty means valid."""
        return contract.validate(model, identity, batch)

    # --- accuracy (export only, D6) ------------------------------------------------------------
    def source_key(self, identity: RtmwIdentity, batch: int, dataset: Mapping[str, Any]) -> dict[str, Any]:
        """Raise ``NotImplementedError``: the family has no source pass (D6)."""
        raise NotImplementedError(model_report.D6_MESSAGE.format(what="source pass"))

    def run_source_validation(
        self,
        identity: RtmwIdentity,
        batch: int,
        image_ids: Sequence[int],
        dataset_root: Path,
        build_root: Path,
    ) -> dict[str, Any]:
        """Raise ``NotImplementedError``: the family has no source validation (D6)."""
        raise NotImplementedError(model_report.D6_MESSAGE.format(what="source validation"))

    def evaluation(self, identity: RtmwIdentity) -> dict[str, Any]:
        """Raise ``NotImplementedError``: the COCO-17 scorer does not score COCO-WholeBody (D6, 0002)."""
        raise NotImplementedError(model_report.D6_MESSAGE.format(what="evaluation settings"))

    def dataset(self, identity: RtmwIdentity) -> dict[str, Any]:
        """Raise ``NotImplementedError``: no pass reads a dataset, and the family writes no reports (D6)."""
        raise NotImplementedError(model_report.D6_MESSAGE.format(what="dataset"))

    def onnx_input(self, identity: RtmwIdentity) -> dict[str, Any]:
        """Return the host preprocessing: affine person crop, ``imagenet_rgb``, RGB."""
        return model_report.onnx_input(identity)

    def onnx_decode(self, identity: RtmwIdentity) -> dict[str, Any]:
        """Return ``{"key": "simcc", "params": {"method": "simcc"}}``.

        The pipeline has no SimCC decoder for an ONNX pass: ``build_decoder`` refuses the key
        ``simcc``. Only the hand-over vector runs use ``onnx_runtime.simcc.decode_simcc``.
        """
        return model_report.onnx_decode()

    def category_map(self) -> dict[int, int]:
        """Raise ``NotImplementedError``: a pose estimator has no class-to-category map (D6)."""
        raise NotImplementedError(model_report.D6_MESSAGE.format(what="category map"))

    def thresholds(self, precision: str) -> dict[str, float]:
        """Return the D5 thresholds: 0.005 for fp32, 0.01 for fp16. Warn equals fail. No pass uses them."""
        return model_report.thresholds(precision)

    def reference_ap(self, identity: RtmwIdentity) -> float | None:
        """Return ``None``: the published figure is COCO-WholeBody AP (0002)."""
        return model_report.reference_ap(identity)

    # --- reports -------------------------------------------------------------------------------
    def subject_block(self, identity: RtmwIdentity, batch: int | None, precision: str | None) -> dict[str, Any]:
        """Return the family part of a benchmark subject. ``precision=None`` is the source."""
        return model_report.subject_block(identity, batch, precision)

    def model_block(self, identity: RtmwIdentity, batch: int | None, precision: str | None) -> dict[str, Any]:
        """Return the family part of a model report ``model`` block, with ``variant``."""
        return model_report.model_block(identity, batch, precision)

    def notes(self, identity: RtmwIdentity, precision: str) -> dict[str, str | None]:
        """Return ``None`` for both notes: nothing is measured (D23)."""
        return model_report.notes(identity, precision)

    # --- sidecar -------------------------------------------------------------------------------
    def sidecar_filename(self) -> str:
        """Return ``rtmw-wholebody133.yaml``."""
        return SIDECAR_FILENAME

    def sidecar(self, artifacts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Build the 2.0.0 sidecar document from the valid artifacts of one batch. No directory scan.

        The document has no ``schema_version``, ``source`` or ``batching``: the pipeline adds them.
        See :func:`rtmw.sidecar.build_sidecar`.
        """
        return build_sidecar(artifacts)

    def sidecar_sections(self) -> tuple[str, ...]:
        """Return :data:`SIDECAR_SECTIONS` (the hand-over hook ``pipeline.family.HandoverHooks``)."""
        return SIDECAR_SECTIONS


ADAPTER = RtmwAdapter()

__all__ = ["ADAPTER", "RtmwAdapter"]
