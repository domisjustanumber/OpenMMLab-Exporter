"""The RTMPose Halpe26 family adapter.

This module uses ASD-STE100 Simplified Technical English.

:class:`RtmposeAdapter` satisfies the ``pipeline.family.FamilyAdapter`` interface by structure. This
package does not import ``pipeline``, ``onnx_runtime``, ``onnxruntime`` or ``skellybench``. Every
value that crosses the boundary is plain data.

The family is export only (D6): ``accuracy`` and ``performance`` are False. ``sidecar`` is False too:
the sidecar spec of the family is pending, so the pipeline writes no sidecar for it (decision 0050,
item 7). ``sidecar`` is a draft writer from before sidecar spec 2.0.0. ``capabilities["sidecar_writer"]``
is False (the default), so the run and the hand-over tool never call it (decision 9JQK). The accuracy methods exist because the interface requires them. These raise ``NotImplementedError`` because nothing meaningful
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
from .identity import (
    FAMILY,
    FAMILY_BRANCH,
    IDENTITIES,
    SIDECAR_FILENAME,
    RtmposeIdentity,
    artifact_stem,
)
from .sidecar import build_sidecar


class RtmposeAdapter:
    """The adapter of the ``rtmpose-halpe26`` family (T, S, M and L at 256x192; M, L and X at 384x288)."""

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

    def _checkpoint_sha256(self, identity: RtmposeIdentity) -> str:
        sha256 = self._weights().get(identity.weights)
        if sha256 is None:
            raise RuntimeError(
                f"the image does not hold {identity.weights}; rebuild the image (--rebuild-docker)"
            )
        return sha256

    # --- identity and layout -------------------------------------------------------------------
    def identities(self) -> Sequence[RtmposeIdentity]:
        """Return the seven identities, smallest first: t, s, m-256, l-256, m-384, l-384, x."""
        return IDENTITIES

    def size_rank(self, identity: RtmposeIdentity) -> int:
        """Return 0 to 6 in the order of :meth:`identities`."""
        return identity.size_rank

    def family_dir(self, exports_root: Path) -> Path:
        """Return ``<exports_root>/detectors/keypoint_detectors/rtmpose/halpe26``."""
        return Path(exports_root) / FAMILY_BRANCH

    def artifact_stem(self, identity: RtmposeIdentity, batch: int, precision: str) -> str:
        """Return ``rtmpose-halpe26-<size>_b<batch>_<precision>``."""
        return artifact_stem(identity, batch, precision)

    # --- source and export ---------------------------------------------------------------------
    def checkpoint(self, identity: RtmposeIdentity, image_weights: Mapping[str, str]) -> dict[str, Any]:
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

    def export_key(self, identity: RtmposeIdentity, batch: int) -> dict[str, Any]:
        """Return the inputs of the raw export (D10). See :func:`rtmpose.export.export_key`."""
        return export.export_key(identity, batch, self._checkpoint_sha256(identity))

    def export_raw(self, identity: RtmposeIdentity, batch: int, build_root: Path) -> dict[str, Any]:
        """Export in the container, fix the batch. Write ``build/raw/<stem>.onnx``. No NMS cut."""
        return export.export_raw(identity, batch, build_root, weights_index=self._weights())

    def output_names(self, identity: RtmposeIdentity) -> list[str]:
        """Return ``["simcc_x", "simcc_y"]``."""
        return list(contract.OUTPUT_NAMES)

    def validate_artifact(self, model: Any, identity: RtmposeIdentity, batch: int) -> list[str]:
        """Return the problems against the artifact contract (``contract.py``). Empty means valid."""
        return contract.validate(model, identity, batch)

    # --- accuracy (export only, D6) ------------------------------------------------------------
    def source_key(self, identity: RtmposeIdentity, batch: int, dataset: Mapping[str, Any]) -> dict[str, Any]:
        """Raise ``NotImplementedError``: the family has no source pass (D6)."""
        raise NotImplementedError(model_report.D6_MESSAGE.format(what="source pass"))

    def run_source_validation(
        self,
        identity: RtmposeIdentity,
        batch: int,
        image_ids: Sequence[int],
        dataset_root: Path,
        build_root: Path,
    ) -> dict[str, Any]:
        """Raise ``NotImplementedError``: the family has no source validation (D6)."""
        raise NotImplementedError(model_report.D6_MESSAGE.format(what="source validation"))

    def evaluation(self, identity: RtmposeIdentity) -> dict[str, Any]:
        """Raise ``NotImplementedError``: the COCO-17 scorer does not score Halpe26 (D6, 0002)."""
        raise NotImplementedError(model_report.D6_MESSAGE.format(what="evaluation settings"))

    def dataset(self, identity: RtmposeIdentity) -> dict[str, Any]:
        """Raise ``NotImplementedError``: no pass reads a dataset, and the family writes no reports (D6)."""
        raise NotImplementedError(model_report.D6_MESSAGE.format(what="dataset"))

    def onnx_input(self, identity: RtmposeIdentity) -> dict[str, Any]:
        """Return the host preprocessing: affine person crop, ``imagenet_rgb``, RGB."""
        return model_report.onnx_input(identity)

    def onnx_decode(self, identity: RtmposeIdentity) -> dict[str, Any]:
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

    def reference_ap(self, identity: RtmposeIdentity) -> float | None:
        """Return ``None``: the published figures are Body8 PCK@0.1 and AUC (0002)."""
        return model_report.reference_ap(identity)

    # --- reports -------------------------------------------------------------------------------
    def subject_block(self, identity: RtmposeIdentity, batch: int | None, precision: str | None) -> dict[str, Any]:
        """Return the family part of a benchmark subject. ``precision=None`` is the source."""
        return model_report.subject_block(identity, batch, precision)

    def model_block(self, identity: RtmposeIdentity, batch: int | None, precision: str | None) -> dict[str, Any]:
        """Return the family part of a model report ``model`` block, with ``variant``."""
        return model_report.model_block(identity, batch, precision)

    def notes(self, identity: RtmposeIdentity, precision: str) -> dict[str, str | None]:
        """Return ``None`` for both notes: nothing is measured (D23)."""
        return model_report.notes(identity, precision)

    # --- sidecar -------------------------------------------------------------------------------
    def sidecar_filename(self) -> str:
        """Return ``rtmpose-halpe26.yaml``."""
        return SIDECAR_FILENAME

    def sidecar(self, artifacts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Build the sidecar content from the valid artifacts. No directory scan."""
        return build_sidecar(artifacts)


ADAPTER = RtmposeAdapter()

__all__ = ["ADAPTER", "RtmposeAdapter"]
