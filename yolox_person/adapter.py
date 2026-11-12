"""The YOLOX-person family adapter (export only).

This module uses ASD-STE100 Simplified Technical English.

:class:`YoloxPersonAdapter` satisfies the ``pipeline.family.FamilyAdapter`` interface by structure.
This package does not import ``pipeline``, ``onnx_runtime``, ``onnxruntime`` or ``skellybench``.
Every value that crosses the boundary is plain data.

The family is export only (D6, decision 0058): ``accuracy`` and ``performance`` are False. ``sidecar``
is False too: the family has no sidecar intake with the verdict ``describes`` yet, so the run writes no
sidecar for it (decision 0050). ``sidecar_writer`` is True: ``sidecar`` returns a sidecar spec 2.0.0
document (``yolox_person/sidecar.py``). The pipeline uses it for the hand-over draft. The accuracy
methods exist because the interface requires them. These raise ``NotImplementedError`` because nothing
meaningful exists for them yet: ``source_key``, ``run_source_validation``, ``evaluation``, ``dataset``,
``onnx_decode`` and ``category_map``. These return data: ``onnx_input``, ``thresholds``,
``reference_ap`` (``None``) and ``sidecar``.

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
    YoloxPersonIdentity,
    artifact_stem,
)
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
    "pre.resize.letterbox",
    "pre.resize.interpolation",
    "pre.normalize",
    "post.object.outputs",
    "post.object.decode",
    "post.object.selection.nms",
    "post.unprojection",
)
"""The spec sections of ``yolox-person.yaml``, in the order of the spec section map (hand-over ``sections``)."""


class YoloxPersonAdapter:
    """The adapter of the ``yolox-person`` family (n and t at 416; s, m, l and x at 640)."""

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

    def _checkpoint_sha256(self, identity: YoloxPersonIdentity) -> str:
        sha256 = self._weights().get(identity.weights)
        if sha256 is None:
            raise RuntimeError(
                f"the image does not hold {identity.weights}; rebuild the image (--rebuild-docker)"
            )
        return sha256

    # --- identity and layout -------------------------------------------------------------------
    def identities(self) -> Sequence[YoloxPersonIdentity]:
        """Return the six identities, smallest first: n, t, s, m, l, x."""
        return IDENTITIES

    def size_rank(self, identity: YoloxPersonIdentity) -> int:
        """Return 0 to 5 in the order of :meth:`identities`."""
        return identity.size_rank

    def family_dir(self, exports_root: Path) -> Path:
        """Return ``<exports_root>/detectors/object_detectors/yolox-person``."""
        return Path(exports_root) / FAMILY_BRANCH

    def artifact_stem(self, identity: YoloxPersonIdentity, batch: int, precision: str) -> str:
        """Return ``yolox-person-<size>_b<batch>_<precision>``."""
        return artifact_stem(identity, batch, precision)

    # --- source and export ---------------------------------------------------------------------
    def checkpoint(self, identity: YoloxPersonIdentity, image_weights: Mapping[str, str]) -> dict[str, Any]:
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

    def export_key(self, identity: YoloxPersonIdentity, batch: int) -> dict[str, Any]:
        """Return the inputs of the raw export (D10). See :func:`yolox_person.export.export_key`."""
        return export.export_key(identity, batch, self._checkpoint_sha256(identity))

    def export_raw(self, identity: YoloxPersonIdentity, batch: int, build_root: Path) -> dict[str, Any]:
        """Export in the container, cut the NMS tail (class 0), mask the score by the argmax class, fix the batch.

        Write ``build/raw/<stem>.onnx``.
        """
        return export.export_raw(identity, batch, build_root, weights_index=self._weights())

    def output_names(self, identity: YoloxPersonIdentity) -> list[str]:
        """Return ``["boxes", "scores"]``."""
        return list(contract.OUTPUT_NAMES)

    def validate_artifact(self, model: Any, identity: YoloxPersonIdentity, batch: int) -> list[str]:
        """Return the problems against the artifact contract (``contract.py``). Empty means valid."""
        return contract.validate(model, identity, batch)

    # --- accuracy (export only, D6, 0058) ------------------------------------------------------
    def source_key(self, identity: YoloxPersonIdentity, batch: int, dataset: Mapping[str, Any]) -> dict[str, Any]:
        """Raise ``NotImplementedError``: the family has no source pass (D6, 0058)."""
        raise NotImplementedError(model_report.D6_MESSAGE.format(what="source pass"))

    def run_source_validation(
        self,
        identity: YoloxPersonIdentity,
        batch: int,
        image_ids: Sequence[int],
        dataset_root: Path,
        build_root: Path,
    ) -> dict[str, Any]:
        """Raise ``NotImplementedError``: the family has no source validation (D6, 0058)."""
        raise NotImplementedError(model_report.D6_MESSAGE.format(what="source validation"))

    def evaluation(self, identity: YoloxPersonIdentity) -> dict[str, Any]:
        """Raise ``NotImplementedError``: the family has no evaluation settings (D6, 0058)."""
        raise NotImplementedError(model_report.D6_MESSAGE.format(what="evaluation settings"))

    def dataset(self, identity: YoloxPersonIdentity) -> dict[str, Any]:
        """Raise ``NotImplementedError``: no pass reads a dataset, and the family writes no reports (D6)."""
        raise NotImplementedError(model_report.D6_MESSAGE.format(what="dataset"))

    def onnx_input(self, identity: YoloxPersonIdentity) -> dict[str, Any]:
        """Return the declared host preprocessing: top-left letterbox with 114, no normalization, BGR."""
        return model_report.onnx_input(identity)

    def onnx_decode(self, identity: YoloxPersonIdentity) -> dict[str, Any]:
        """Raise ``NotImplementedError``: the decode settings come with the sidecar round (0050)."""
        raise NotImplementedError(model_report.D6_MESSAGE.format(what="ONNX decode"))

    def category_map(self) -> dict[int, int]:
        """Raise ``NotImplementedError``: no pass maps a class to a COCO category (D6, 0058)."""
        raise NotImplementedError(model_report.D6_MESSAGE.format(what="category map"))

    def thresholds(self, precision: str) -> dict[str, float]:
        """Return the D5 thresholds: 0.005 for fp32, 0.01 for fp16. Warn equals fail. No pass uses them."""
        return model_report.thresholds(precision)

    def reference_ap(self, identity: YoloxPersonIdentity) -> float | None:
        """Return ``None``: the published AP is on Human-Art combined val, not COCO val2017 (0002)."""
        return model_report.reference_ap(identity)

    # --- reports -------------------------------------------------------------------------------
    def subject_block(self, identity: YoloxPersonIdentity, batch: int | None, precision: str | None) -> dict[str, Any]:
        """Return the family part of a benchmark subject. ``precision=None`` is the source."""
        return model_report.subject_block(identity, batch, precision)

    def model_block(self, identity: YoloxPersonIdentity, batch: int | None, precision: str | None) -> dict[str, Any]:
        """Return the family part of a model report ``model`` block, with ``variant``."""
        return model_report.model_block(identity, batch, precision)

    def notes(self, identity: YoloxPersonIdentity, precision: str) -> dict[str, str | None]:
        """Return ``None`` for both notes: nothing is measured (D23)."""
        return model_report.notes(identity, precision)

    # --- sidecar -------------------------------------------------------------------------------
    def sidecar_filename(self) -> str:
        """Return ``yolox-person.yaml``."""
        return SIDECAR_FILENAME

    def sidecar(self, artifacts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Return the spec 2.0.0 document without ``schema_version``, ``source`` and ``batching``.

        See :func:`yolox_person.sidecar.build_sidecar`. The run does not call it while ``sidecar`` is False.
        """
        return build_sidecar(artifacts, self.precisions)

    def sidecar_sections(self) -> tuple[str, ...]:
        """Return :data:`SIDECAR_SECTIONS` (the hand-over hook ``pipeline.family.HandoverHooks``)."""
        return SIDECAR_SECTIONS


ADAPTER = YoloxPersonAdapter()

__all__ = ["ADAPTER", "YoloxPersonAdapter"]
