"""The model-family adapter interface.

This module uses ASD-STE100 Simplified Technical English.

The pipeline is generic. It has no model-family branches. Each family (``rtmdet_person``,
``yolox_person``, ``rtmw``, ``rtmo``, ``rtmpose``, ``dwpose``) supplies one adapter object that
satisfies :class:`FamilyAdapter`. ``export_all.py`` makes the adapters and gives them to the pipeline.

Adapters do not import this module. An import of ``pipeline`` would also import ``onnx_runtime`` and
``skellybench``, and the package rules forbid that for an adapter. The interface is structural: an
adapter only has to supply these attributes and methods. Every value that crosses the boundary is
plain data (``dict``, ``list``, ``str``, numbers, :class:`pathlib.Path` for local files that are not
written into reports). The ``TypedDict`` classes below document the shapes.

Use :func:`check_adapter` in tests to confirm that an adapter supplies the interface.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, NotRequired, Protocol, TypedDict, runtime_checkable

Precision = Literal["fp32", "fp16"]


class Capabilities(TypedDict):
    """What the pipeline can measure and write for a family.

    An export-only family has ``accuracy`` and ``performance`` set to False. ``sidecar`` is optional.
    Its default is True (:data:`CAPABILITY_DEFAULTS`). An adapter sets ``sidecar`` to False while the
    sidecar spec of its family is pending (decision 0050). The run then writes no sidecar for the family.
    """

    accuracy: bool
    performance: bool
    sidecar: NotRequired[bool]


CAPABILITY_DEFAULTS: dict[str, bool] = {"accuracy": False, "performance": False, "sidecar": True}
"""The value of each capability that an adapter does not declare. The keys are all known capabilities."""


class ConfigSidecar(TypedDict):
    """The model config that the export reads: its upstream URL and the SHA-256 of the local copy."""

    url: str
    sha256: str


class Checkpoint(TypedDict):
    """The source checkpoint of one identity.

    ``sha256`` comes from the weights label of the image, because the image is the only weights source
    at run time. ``md5`` is ``None`` for OpenMMLab: the upstream registry publishes no MD5.
    """

    url: str
    filename: str
    sha256: str
    md5: str | None
    config_sidecar: ConfigSidecar | None


class CreationStep(TypedDict, total=False):
    """One step of a creation record. ``input_sha256`` and ``output_sha256`` link the steps."""

    step: str
    tool: str
    version: str | None
    settings: dict[str, Any]
    input_sha256: str | None
    output_sha256: str | None


class RawExport(TypedDict):
    """The result of a raw export: the graph file in ``build/raw/`` and the steps that made it."""

    path: Path
    steps: list[CreationStep]


class OnnxDecode(TypedDict):
    """How ``onnx_runtime`` decodes the raw outputs of an ONNX pass.

    ``key`` selects a decoder in ``onnx_runtime`` (for example ``"nms_boxes_scores"``). ``params`` is
    the decode block of the sidecar for that decoder.
    """

    key: str
    params: dict[str, Any]


class OnnxInput(TypedDict):
    """The host preprocessing of an ONNX pass, as the sidecar declares it."""

    height: int
    width: int
    resize: dict[str, Any]
    normalization: str
    color_format: str


class Detection(TypedDict):
    """One decoded COCO detection. ``bbox_xywh`` is in source-image pixels."""

    image_id: int
    category_id: int
    bbox_xywh: tuple[float, float, float, float]
    score: float


class SourceResult(TypedDict):
    """The result of one source pass with the source library's own benchmark tool (D4, D20, D21).

    ``metrics`` holds the twelve COCO values from the tool's own scorer. ``environment`` holds the
    arguments of ``skellybench.blocks.build_external_environment`` (``python``, ``packages``,
    ``package_sources``, ``container``, ``collected_by``). ``gpu_uuid`` is the CUDA device UUID that
    the tool ran on, read in the container through the CUDA driver API.
    """

    metrics: dict[str, float]
    scorer: dict[str, str | None]
    decode: dict[str, Any]
    detections: list[Detection]
    timing: dict[str, float]
    environment: dict[str, Any]
    gpu_uuid: str | None


class Category(TypedDict):
    """One category of a dataset: the dataset id and its name."""

    id: int
    name: str


class DatasetDescription(TypedDict):
    """The dataset that the accuracy passes score against, for the report ``dataset`` blocks.

    ``annotation_file`` is the file name only, never a local path. ``categories`` are the categories
    that the passes score, with the ids of ``evaluation()["category_ids"]``. The pipeline adds the
    image selection and the hashes. A performance pass reads no annotations: its block keeps
    ``name`` and ``split`` and sets the annotation fields to ``None``.
    """

    name: str
    split: str
    annotation_file: str
    categories: list[Category]


class Thresholds(TypedDict):
    """The accuracy comparison thresholds of one precision (D5). There is no warn band: warn == fail."""

    warn_ap: float
    fail_ap: float


class Notes(TypedDict):
    """The optional model report notes (D23). ASD-STE100, each with a measured value."""

    accuracy_notes: str | None
    performance_notes: str | None


@runtime_checkable
class ModelIdentity(Protocol):
    """One model of a family, at one input size. Adapters can add more fields."""

    family: str
    size_key: str
    model_id: str
    display_name: str
    input_height: int
    input_width: int


@runtime_checkable
class FamilyAdapter(Protocol):
    """The interface every family adapter supplies. See the module docstring for the rules."""

    family: str
    capabilities: Capabilities
    precisions: tuple[Precision, ...]

    # --- identity and layout -------------------------------------------------------------------
    def identities(self) -> Sequence[ModelIdentity]:
        """Return every model of the family, in size order."""

    def size_rank(self, identity: ModelIdentity) -> int:
        """Return the rank of the size, smallest first. The family overview sorts by it."""

    def family_dir(self, exports_root: Path) -> Path:
        """Return the family directory under the exports root."""

    def artifact_stem(self, identity: ModelIdentity, batch: int, precision: Precision) -> str:
        """Return the artifact file stem, for example ``rtmdet-person-nano_b3_fp32``. No ``.``."""

    # --- source and export ---------------------------------------------------------------------
    def checkpoint(self, identity: ModelIdentity, image_weights: Mapping[str, str]) -> Checkpoint:
        """Return the checkpoint record. *image_weights* is the weights label of the image."""

    def export_key(self, identity: ModelIdentity, batch: int) -> dict[str, Any]:
        """Return every input that changes the raw export (D10). The pipeline hashes it."""

    def export_raw(self, identity: ModelIdentity, batch: int, build_root: Path) -> RawExport:
        """Export the raw graph for one static batch into ``build/raw/``. Do not publish it."""

    def output_names(self, identity: ModelIdentity) -> list[str]:
        """Return the exact graph output names of the artifact contract."""

    def validate_artifact(self, model: Any, identity: ModelIdentity, batch: int) -> list[str]:
        """Return the contract problems of an ONNX model (an ``onnx.ModelProto``). Empty means valid."""

    # --- accuracy ------------------------------------------------------------------------------
    def source_key(self, identity: ModelIdentity, batch: int, dataset: Mapping[str, Any]) -> dict[str, Any]:
        """Return every input that changes the source pass (D11). The pipeline hashes it."""

    def run_source_validation(
        self,
        identity: ModelIdentity,
        batch: int,
        image_ids: Sequence[int],
        dataset_root: Path,
        build_root: Path,
    ) -> SourceResult:
        """Score the source checkpoint with the source library's benchmark tool, on these images."""

    def evaluation(self, identity: ModelIdentity) -> dict[str, Any]:
        """Return the evaluation settings that the source pass and the ONNX passes share."""

    def dataset(self, identity: ModelIdentity) -> DatasetDescription:
        """Return the dataset of the accuracy and performance passes (name, split, annotation file, categories)."""

    def onnx_input(self, identity: ModelIdentity) -> OnnxInput:
        """Return the host preprocessing of the ONNX passes."""

    def onnx_decode(self, identity: ModelIdentity) -> OnnxDecode:
        """Return the decoder of the ONNX passes."""

    def category_map(self) -> dict[int, int]:
        """Return the map from a model class index to a COCO category id (0001)."""

    def thresholds(self, precision: Precision) -> Thresholds:
        """Return the comparison thresholds of an artifact of this precision against its parent."""

    def reference_ap(self, identity: ModelIdentity) -> float | None:
        """Return the published model-zoo AP of the source checkpoint, or ``None`` (0002)."""

    # --- reports -------------------------------------------------------------------------------
    def subject_block(self, identity: ModelIdentity, batch: int | None, precision: Precision | None) -> dict[str, Any]:
        """Return the family part of a benchmark ``subject`` block. ``precision=None`` is the source."""

    def model_block(self, identity: ModelIdentity, batch: int | None, precision: Precision | None) -> dict[str, Any]:
        """Return the family part of a model report ``model`` block, with ``variant``."""

    def notes(self, identity: ModelIdentity, precision: Precision) -> Notes:
        """Return the model report notes of an artifact (D23)."""

    # --- sidecar -------------------------------------------------------------------------------
    def sidecar_filename(self) -> str:
        """Return the family sidecar file name, for example ``rtmdet-person.yaml``."""

    def sidecar(self, artifacts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Build the family sidecar from the valid, unblocked artifacts.

        Each entry has ``identity``, ``batch``, ``precision``, ``path`` and ``sha256``.
        """


_REQUIRED_ATTRIBUTES = ("family", "capabilities", "precisions")
_REQUIRED_METHODS = tuple(
    name
    for name, value in vars(FamilyAdapter).items()
    if callable(value) and not name.startswith("_")
)


def check_adapter(adapter: object) -> list[str]:
    """Return the problems of *adapter*. An empty list means it conforms.

    A problem is a name that the adapter does not supply, a ``capabilities`` key that is not in
    :data:`CAPABILITY_DEFAULTS` (for example a misspelled ``sidecar``), or a capability value that is
    not a ``bool``.
    """
    missing = [name for name in _REQUIRED_ATTRIBUTES if not hasattr(adapter, name)]
    missing += [name for name in _REQUIRED_METHODS if not callable(getattr(adapter, name, None))]
    capabilities = getattr(adapter, "capabilities", None)
    if isinstance(capabilities, Mapping):
        for key, value in capabilities.items():
            if key not in CAPABILITY_DEFAULTS:
                missing.append(f"capabilities[{key!r}]: unknown capability")
            elif not isinstance(value, bool):
                missing.append(f"capabilities[{key!r}]: the value is not a bool")
    return missing


__all__ = [
    "CAPABILITY_DEFAULTS",
    "Capabilities",
    "Category",
    "Checkpoint",
    "ConfigSidecar",
    "CreationStep",
    "DatasetDescription",
    "Detection",
    "FamilyAdapter",
    "ModelIdentity",
    "Notes",
    "OnnxDecode",
    "OnnxInput",
    "Precision",
    "RawExport",
    "SourceResult",
    "Thresholds",
    "check_adapter",
]
