"""The family sidecar beside the ONNX artifacts (sidecar spec 2.0.0).

This module uses ASD-STE100 Simplified Technical English.

The spec is ``specs/model-sidecar/`` of the skellytracker checkout. It is normative.

The writer looks for the published artifacts of one family in its family directory. It finds them by
the artifact stem of the adapter, for each identity, precision and batch. It checks each graph with
``adapter.validate_artifact`` and lists only the artifacts that pass. It also leaves out the
artifacts in *blocked*: an artifact whose accuracy comparison failed, or whose ancestor's comparison
failed. The sidecar lists only the batch :data:`PUBLISHED_BATCH`. The verification batches stay in the
family directory, but the sidecar does not list them.

The run calls ``adapter.sidecar`` only when the adapter sets ``capabilities["sidecar_writer"]`` to
True. The adapter returns the document without ``schema_version``, ``source`` and ``batching``. This
module adds the three keys. The order of the file is ``schema_version``, ``source``, then the adapter
keys in their order, with ``batching`` directly after ``input``.

A b3 sidecar must have ``batching.batch_conversion``. The pipeline writes it only when the
batch-conversion check gave the verdict ``converts``. Without that verdict, the writer writes no
sidecar and returns the reason. :func:`batch_conversion_verdict` reads the verdict from the output of
the hand-over batch check.

Before it writes the file, the pipeline checks the ``license`` block of the document
(:func:`check_sidecar_license`, rules ``V-common.license-1`` to ``-7`` of skellytracker ADR-SE3Y,
ADR-EC75). Then it checks the artifacts of the document against the files that it found
(:func:`check_sidecar_artifacts`) and the ``score_map`` of each size (:func:`check_sidecar_score_map`,
the proposed section ``post.keypoint.score_map``). It writes the text as UTF-8, with LF line endings
and no byte order mark.
"""

from __future__ import annotations

import importlib.metadata
import json
import logging
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import onnx
import yaml

from report_core import atomic_write_text, sha256_file

from .spdx import SpdxExpressionError, parse_expression

LOGGER = logging.getLogger("openmmlab_exporter")

SCHEMA_VERSION = "2.0.0"
"""The sidecar spec version that the writers follow (``format.versioning``)."""

PUBLISHED_BATCH = 3
"""The batch of each artifact that a sidecar lists (the b3 batch form)."""

BATCH_CONVERSION_PROFILE = "static-batch-v1"
"""The conversion profile of a b3 sidecar (``common.batch_conversion``)."""

SOURCE_NAME = "openmmlab-exporter"

PIPELINE_KEYS = ("schema_version", "source", "batching")
"""The top-level keys that the pipeline writes. An adapter must not write them."""

HANDOVER_ROOT = Path(__file__).resolve().parents[1] / "plans" / "handover"
"""The folder of the local hand-over bundles. ``plans/`` is a local folder that git ignores."""

CONVERTS = "converts"

_BATCH_PROBE = 987654321
_SHA256 = re.compile(r"[0-9a-f]{64}")
_PLACEHOLDER_SHA256 = "0" * 64
_PRECISIONS = ("fp32", "fp16")
_SIZE_KEYS = {"input", "onnx", "score_map"}  # score_map: proposed post.keypoint.score_map
_SCORE_MAP_KEYS = {"method", "a", "b", "groups", "fit"}
_SCORE_MAP_FIT_KEYS = {"dataset", "split", "recipe"}
_SIZE_INPUT_KEYS = {"shape", "resize"}
_SIZE_RESIZE_KEYS = {"target_size"}
_ONNX_KEYS = {"precision_artifacts", "output_shapes"}

UNKNOWN = "unknown"
"""The value of a license ``id`` or of ``training_data`` that research did not find (ADR-SE3Y item 3)."""

DATASET_USES = ("pretraining", "training")
"""The values of ``use`` in a dataset entry (``V-common.license-7``)."""

_LICENSE_KEYS = {"model", "training_data", "training_data_unknown_reason"}
_LICENSE_OBJECT_KEYS = {"id", "url", "unknown_reason"}
_DATASET_KEYS = {"name", "url", "use", "license"}


class SidecarError(ValueError):
    """The document of a family sidecar breaks a rule of the spec or of this pipeline."""


# --- discovery ------------------------------------------------------------------------------------


def _stem_pattern(adapter: Any, identity: Any, precision: str) -> re.Pattern[str]:
    """Return the pattern of ``<stem>.onnx`` for every batch of one identity and precision."""
    template = str(adapter.artifact_stem(identity, _BATCH_PROBE, precision))
    prefix, marker, suffix = template.partition(str(_BATCH_PROBE))
    if not marker:
        raise ValueError(f"the artifact stem of {adapter.family} does not contain the batch: {template}")
    return re.compile(re.escape(prefix) + r"(?P<batch>[1-9][0-9]*)" + re.escape(suffix) + r"\.onnx")


def graph_output_shapes(model: onnx.ModelProto) -> list[list[int]]:
    """Return one shape for each graph output, in the graph output order.

    A dim with a ``dim_value`` keeps its number. A dim with a ``dim_param``, or with no value, is
    ``-1``. An output with no shape gives an empty list.
    """
    shapes: list[list[int]] = []
    for output in model.graph.output:
        tensor = output.type.tensor_type
        dims = tensor.shape.dim if tensor.HasField("shape") else []
        shapes.append([int(dim.dim_value) if dim.HasField("dim_value") else -1 for dim in dims])
    return shapes


def discover_artifacts(
    adapter: Any,
    family_dir: str | Path,
    *,
    blocked: Mapping[str, str] | None = None,
    batch: int | None = None,
) -> list[dict[str, Any]]:
    """Return every valid, unblocked artifact of the family as sidecar entries.

    Each entry has ``identity``, ``batch``, ``precision``, ``path``, ``sha256`` and ``output_shapes``
    (``pipeline.family.SidecarArtifact``). With *batch*, the result has only the artifacts of that batch.
    """
    directory = Path(family_dir)
    if not directory.is_dir():
        return []
    files = sorted(path for path in directory.glob("*.onnx") if path.is_file())
    found: list[dict[str, Any]] = []
    for identity in adapter.identities():
        for precision in adapter.precisions:
            pattern = _stem_pattern(adapter, identity, precision)
            for path in files:
                match = pattern.fullmatch(path.name)
                if match is None or path.stat().st_size == 0:
                    continue
                artifact_batch = int(match["batch"])
                if batch is not None and artifact_batch != batch:
                    continue
                if blocked and path.name in blocked:
                    LOGGER.warning("sidecar leaves out %s: %s", path.name, blocked[path.name])
                    continue
                try:
                    model = onnx.load(str(path))
                    problems = list(adapter.validate_artifact(model, identity, artifact_batch))
                except Exception as exc:  # An unreadable graph is not listed.
                    problems = [f"{type(exc).__name__}: {exc}"]
                if problems:
                    LOGGER.warning("sidecar leaves out %s: %s", path.name, "; ".join(problems))
                    continue
                found.append({"identity": identity, "batch": artifact_batch, "precision": precision,
                              "path": path, "sha256": sha256_file(path),
                              "output_shapes": graph_output_shapes(model)})
    return found


# --- the pipeline keys ----------------------------------------------------------------------------


def sidecar_source() -> dict[str, str]:
    """Return the top-level ``source`` of each sidecar of this exporter (``common.identity``)."""
    return {"name": SOURCE_NAME, "version": importlib.metadata.version(SOURCE_NAME)}


def batching_block(*, batch_conversion: bool) -> dict[str, Any]:
    """Return the ``batching`` block of a b3 sidecar.

    Raise :class:`SidecarError` when *batch_conversion* is False: a b3 sidecar without
    ``batch_conversion`` is invalid.
    """
    if not batch_conversion:
        # V-common.sizes_and_artifacts-12: the value 3 is valid only with batching.batch_conversion.
        raise SidecarError(f"a batch {PUBLISHED_BATCH} sidecar needs the batch-conversion verdict "
                           f"'{CONVERTS}' (V-common.sizes_and_artifacts-12)")
    # V-common.batch_conversion-1 and -2: profile_id only, with a profile that the spec defines.
    return {"batch": PUBLISHED_BATCH, "batch_conversion": {"profile_id": BATCH_CONVERSION_PROFILE}}


def assemble_sidecar(document: Mapping[str, Any], *, batching: Mapping[str, Any]) -> dict[str, Any]:
    """Return the full document: ``schema_version``, ``source``, the adapter keys, ``batching`` after ``input``.

    Raise :class:`SidecarError` when the adapter wrote a key of :data:`PIPELINE_KEYS`, or when the
    document has no ``input``.
    """
    written = [key for key in PIPELINE_KEYS if key in document]
    if written:
        raise SidecarError(f"the adapter must not write {', '.join(written)}: the pipeline writes it")
    if "input" not in document:
        raise SidecarError("the adapter document has no input (V-common.identity-3)")
    result: dict[str, Any] = {"schema_version": SCHEMA_VERSION, "source": sidecar_source()}
    for key, value in document.items():
        result[key] = value
        if key == "input":
            result["batching"] = dict(batching)
    return result


# --- checks ---------------------------------------------------------------------------------------


def reject_nulls(value: Any, where: str = "sidecar") -> None:
    """Raise :class:`SidecarError` for a ``None`` value. No field of the spec has the value ``null``."""
    if value is None:
        raise SidecarError(f"{where} is null: omit an optional field")
    if isinstance(value, Mapping):
        for key, item in value.items():
            reject_nulls(item, f"{where}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            reject_nulls(item, f"{where}[{index}]")


def _is_shape(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(dim, int) and not isinstance(dim, bool) for dim in value)


def _check_output_shapes(where: str, output_shapes: Any, outputs: Any, batch: int) -> None:
    # V-common.sizes_and_artifacts-8: one shape for each output, in the order of outputs, dim 0 = batch.
    if not isinstance(output_shapes, list) or not all(_is_shape(shape) for shape in output_shapes):
        raise SidecarError(f"{where}.onnx.output_shapes is missing or is not a list of shapes "
                           "(V-common.sizes_and_artifacts-8)")
    if isinstance(outputs, list) and len(output_shapes) != len(outputs):
        raise SidecarError(f"{where}.onnx.output_shapes has {len(output_shapes)} entries, but outputs has "
                           f"{len(outputs)} (V-common.sizes_and_artifacts-8)")
    for index, shape in enumerate(output_shapes):
        if not shape or shape[0] != batch:
            raise SidecarError(f"{where}.onnx.output_shapes[{index}] {shape} does not have dim 0 = {batch} "
                               "(V-common.sizes_and_artifacts-8)")
        output = outputs[index] if isinstance(outputs, list) else None
        declared = output.get("shape") if isinstance(output, Mapping) else None
        if declared is None:
            continue
        if len(declared) != len(shape) or any(
                want != -1 and dim not in (want, -1) for want, dim in zip(declared, shape, strict=True)):
            raise SidecarError(f"{where}.onnx.output_shapes[{index}] {shape} does not fit "
                               f"outputs[{index}].shape {declared} (V-common.sizes_and_artifacts-8)")


def _check_size_input(where: str, size_input: Any) -> None:
    """Raise :class:`SidecarError` when ``sizes.<size>.input`` breaks a rule of a size entry."""
    if not isinstance(size_input, Mapping):
        raise SidecarError(f"{where}.input is missing (V-common.sizes_and_artifacts-2)")
    # V-common.sizes_and_artifacts-3: only input.shape and input.resize.target_size in a size entry.
    extra = sorted(set(size_input) - _SIZE_INPUT_KEYS)
    if extra:
        raise SidecarError(f"{where}.input has keys that a size entry must not have: {extra} "
                           "(V-common.sizes_and_artifacts-3)")
    resize = size_input.get("resize")
    if resize is not None:
        if not isinstance(resize, Mapping):
            raise SidecarError(f"{where}.input.resize is not a mapping (V-common.sizes_and_artifacts-3)")
        extra = sorted(set(resize) - _SIZE_RESIZE_KEYS)
        if extra:
            raise SidecarError(f"{where}.input.resize has keys that a size entry must not have: {extra} "
                               "(V-common.sizes_and_artifacts-3)")
    shape = size_input.get("shape")
    # V-common.sizes_and_artifacts-2: input.shape with -1 as the batch axis.
    if not _is_shape(shape) or not shape or shape[0] != -1:
        raise SidecarError(f"{where}.input.shape {shape!r} is not a shape with -1 as its batch axis "
                           "(V-common.sizes_and_artifacts-2)")
    target_size = resize.get("target_size") if isinstance(resize, Mapping) else None
    if target_size is not None and (not _is_shape(target_size) or shape[2:4] != target_size):
        # V-common.sizes_and_artifacts-4: shape[2:4] equals input.resize.target_size.
        raise SidecarError(f"{where}.input.shape[2:4] {shape[2:4]} is not input.resize.target_size "
                           f"{target_size!r} (V-common.sizes_and_artifacts-4)")


def check_sidecar_artifacts(document: Mapping[str, Any], artifacts: Sequence[Mapping[str, Any]], batch: int) -> None:
    """Raise :class:`SidecarError` when the artifacts of *document* do not agree with the found files.

    *artifacts* are the entries of :func:`discover_artifacts`. *batch* is the batch of the sidecar.
    The check walks ``sizes.<size>.input``, ``sizes.<size>.onnx.precision_artifacts.<precision>``
    and ``output_shapes``. All files of a size must have one identity, and two sizes must not share
    an identity.
    """
    found = {Path(entry["path"]).name: entry for entry in artifacts}
    batching = document.get("batching")
    if isinstance(batching, Mapping) and batching.get("batch") != batch:
        raise SidecarError(f"batching.batch is {batching.get('batch')!r}, not {batch}")
    sizes = document.get("sizes")
    if not isinstance(sizes, Mapping) or not sizes:
        raise SidecarError("sizes must have at least one size (V-common.sizes_and_artifacts-1)")
    marker = f"_b{batch}_"
    size_of_identity: list[tuple[Any, str]] = []
    for size_key, size in sizes.items():
        where = f"sizes.{size_key}"
        if not isinstance(size, Mapping):
            raise SidecarError(f"{where} is not a mapping")
        extra = sorted(set(size) - _SIZE_KEYS)
        if extra:
            raise SidecarError(f"{where} has keys that a size entry must not have: {extra} "
                               "(V-common.sizes_and_artifacts-3)")
        _check_size_input(where, size.get("input"))
        size_identity: list[Any] = []
        onnx_block = size.get("onnx")
        if not isinstance(onnx_block, Mapping):
            raise SidecarError(f"{where}.onnx is missing")
        if "batch_artifacts" in onnx_block:  # removed (ADR-JAA4, sizes.<size>.onnx.batch_artifacts)
            raise SidecarError(f"{where}.onnx has the removed key batch_artifacts")
        extra = sorted(set(onnx_block) - _ONNX_KEYS)
        if extra:
            raise SidecarError(f"{where}.onnx has keys that the spec does not define: {extra} "
                               "(V-format.composition-5)")
        precision_artifacts = onnx_block.get("precision_artifacts")
        if not isinstance(precision_artifacts, Mapping) or not precision_artifacts:
            raise SidecarError(f"{where}.onnx.precision_artifacts is empty (V-common.sizes_and_artifacts-5)")
        output_shapes = onnx_block.get("output_shapes")
        _check_output_shapes(where, output_shapes, document.get("outputs"), batch)
        for precision, artifact in precision_artifacts.items():
            spot = f"{where}.onnx.precision_artifacts.{precision}"
            if precision not in _PRECISIONS:
                raise SidecarError(f"{spot}: the precision key is not fp32 or fp16 (V-common.sizes_and_artifacts-6)")
            if not isinstance(artifact, Mapping):
                raise SidecarError(f"{spot} is not a mapping")
            name = artifact.get("filename")
            if not isinstance(name, str) or not name:
                raise SidecarError(f"{spot} has no filename (V-common.sizes_and_artifacts-7)")
            if "url" in artifact and "url_sha256" not in artifact:
                raise SidecarError(f"{spot} has url but no url_sha256 (V-common.sizes_and_artifacts-7)")
            if marker not in name:  # format.file_layout: the file name has the batch of batching.batch
                raise SidecarError(f"{spot}: {name} does not have the batch segment {marker}")
            entry = found.get(name)
            if entry is None:
                raise SidecarError(f"{spot}: {name} is not a valid artifact in the family directory")
            if entry["batch"] != batch or entry["precision"] != precision:
                raise SidecarError(f"{spot}: {name} is batch {entry['batch']} {entry['precision']}, "
                                   f"not batch {batch} {precision}")
            if size_identity and entry["identity"] != size_identity[0]:
                raise SidecarError(f"{spot}: {name} is a file of another model size than the other files of "
                                   f"{where}")
            if not size_identity:
                size_identity.append(entry["identity"])
                other = next((key for identity, key in size_of_identity if identity == entry["identity"]), None)
                if other is not None:
                    raise SidecarError(f"{spot}: {name} is a file of the model size of sizes.{other}")
                size_of_identity.append((entry["identity"], str(size_key)))
            sha = artifact.get("sha256")
            if not isinstance(sha, str) or not _SHA256.fullmatch(sha):
                raise SidecarError(f"{spot}: sha256 is not 64 lowercase hex characters "
                                   "(V-common.sizes_and_artifacts-9)")
            if sha == _PLACEHOLDER_SHA256:
                raise SidecarError(f"{spot}: sha256 is the reserved placeholder (V-common.sizes_and_artifacts-11)")
            if sha != entry["sha256"]:
                raise SidecarError(f"{spot}: sha256 is not the SHA-256 of {name} (V-common.sizes_and_artifacts-10)")
            if entry["output_shapes"] != output_shapes:  # all precisions of a size use these shapes
                raise SidecarError(f"{spot}: the graph of {name} has the output shapes {entry['output_shapes']}, "
                                   f"not {output_shapes} (V-common.sizes_and_artifacts-8)")


# --- the score map (proposed section post.keypoint.score_map) -------------------------------------


def _check_pair(where: str, value: Any) -> None:
    if not isinstance(value, Mapping):
        raise SidecarError(f"{where} is not a mapping (V-post.keypoint.score_map-3)")
    for name in ("a", "b"):
        number = value.get(name)
        if isinstance(number, bool) or not isinstance(number, (int, float)) or not math.isfinite(number):
            raise SidecarError(f"{where}.{name} must be a finite number (V-post.keypoint.score_map-3)")
    if value["a"] <= 0:
        raise SidecarError(f"{where}.a must be > 0 (V-post.keypoint.score_map-3)")


def check_sidecar_score_map(document: Mapping[str, Any]) -> None:
    """Raise :class:`SidecarError` when ``sizes.<size>.score_map`` breaks a rule of the proposed section.

    The rules are ``V-post.keypoint.score_map-1``, ``-2``, ``-3``, ``-5`` and ``-6``. Rule ``-4`` (each
    group is a group of the landmark schema) needs the schema, so the adapter checks it.
    """
    keypoint = document.get("keypoint")
    simcc = isinstance(keypoint, Mapping) and (keypoint.get("decode") or {}).get("method") == "simcc"
    for size_key, size in (document.get("sizes") or {}).items():
        where = f"sizes.{size_key}.score_map"
        block = size.get("score_map")
        if block is None:
            if simcc:
                raise SidecarError(f"{where} is missing: a simcc decode needs a map in each size "
                                   "(V-post.keypoint.score_map-1)")
            continue
        if not simcc:
            raise SidecarError(f"{where}: only keypoint.decode.method simcc has a score map (V-post.keypoint.score_map-6)")
        if not isinstance(block, Mapping) or set(block) - _SCORE_MAP_KEYS or block.get("method") != "logistic" \
                or not {"a", "b"} <= set(block):
            raise SidecarError(f"{where} must have method logistic, a and b, and only groups and fit as other keys "
                               "(V-post.keypoint.score_map-2)")
        _check_pair(where, block)
        groups = block.get("groups", {})
        if not isinstance(groups, Mapping) or ("groups" in block and not groups):
            raise SidecarError(f"{where}.groups must be a non-empty mapping (V-post.keypoint.score_map-4)")
        for name, pair in groups.items():
            if not isinstance(pair, Mapping) or set(pair) != {"a", "b"}:
                raise SidecarError(f"{where}.groups.{name} must have exactly a and b (V-post.keypoint.score_map-4)")
            _check_pair(f"{where}.groups.{name}", pair)
        if "fit" in block:
            fit = block["fit"]
            if not isinstance(fit, Mapping) or set(fit) != _SCORE_MAP_FIT_KEYS \
                    or not all(_non_empty_string(fit[key]) for key in _SCORE_MAP_FIT_KEYS):
                raise SidecarError(f"{where}.fit must have exactly dataset, split and recipe as non-empty "
                                   "strings (V-post.keypoint.score_map-5)")


# --- the license block (skellytracker ADR-SE3Y, section common.license) ---------------------------


def _non_empty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _check_license_object(where: str, value: Any) -> str:
    """Raise :class:`SidecarError` when the license object at *where* breaks a rule. Return its ``id``."""
    if not isinstance(value, Mapping):
        raise SidecarError(f"{where} is not a license object (V-common.license-2)")
    # V-common.license-2: a non-empty string id, and only id, url and unknown_reason.
    extra = sorted(set(value) - _LICENSE_OBJECT_KEYS)
    if extra:
        raise SidecarError(f"{where} has keys that a license object must not have: {extra} (V-common.license-2)")
    license_id = value.get("id")
    if not _non_empty_string(license_id):
        raise SidecarError(f"{where}.id is not a non-empty string (V-common.license-2)")
    if "url" in value and not _non_empty_string(value["url"]):
        raise SidecarError(f"{where}.url is not a non-empty string (V-common.license-2)")
    # V-common.license-4: unknown_reason only with the id unknown, and then a non-empty string.
    if license_id == UNKNOWN:
        if not _non_empty_string(value.get("unknown_reason")):
            raise SidecarError(f"{where}.id is unknown, but unknown_reason is not a non-empty string "
                               "(V-common.license-4)")
        return license_id
    if "unknown_reason" in value:
        raise SidecarError(f"{where} has unknown_reason, but its id is not unknown (V-common.license-4)")
    # V-common.license-3: a valid SPDX expression. A LicenseRef- id needs a url.
    try:
        expression = parse_expression(license_id)
    except SpdxExpressionError as exc:
        raise SidecarError(f"{where}.id: {exc} (V-common.license-3)") from exc
    if expression.license_refs and not _non_empty_string(value.get("url")):
        raise SidecarError(f"{where}.id has {', '.join(expression.license_refs)}, but url is not a non-empty "
                           "string (V-common.license-3)")
    return license_id


def check_sidecar_license(document: Mapping[str, Any]) -> None:
    """Raise :class:`SidecarError` when the ``license`` block of *document* breaks a rule.

    The rules are ``V-common.license-1`` to ``-7`` of skellytracker ADR-SE3Y. The SPDX License List
    of the check is the pinned copy in ``pipeline/spdx/``. Each error names its rule.
    """
    block = document.get("license")
    # V-common.license-1: the license mapping with model and training_data, and
    # training_data_unknown_reason only when training_data is unknown.
    if not isinstance(block, Mapping):
        raise SidecarError("the sidecar has no license mapping (V-common.license-1)")
    missing = [key for key in ("model", "training_data") if key not in block]
    if missing:
        raise SidecarError(f"license has no {', '.join(missing)} (V-common.license-1)")
    extra = sorted(set(block) - _LICENSE_KEYS)
    if extra:
        raise SidecarError(f"license has keys that the section does not define: {extra} (V-common.license-1)")
    training_data = block["training_data"]
    if "training_data_unknown_reason" in block and training_data != UNKNOWN:
        raise SidecarError("license has training_data_unknown_reason, but training_data is not unknown "
                           "(V-common.license-1)")
    # V-common.license-5: the model license is known.
    model_id = _check_license_object("license.model", block["model"])
    if model_id == UNKNOWN:
        raise SidecarError("license.model.id must not be unknown (V-common.license-5)")
    # V-common.license-6: unknown with a reason, or a non-empty array.
    if training_data == UNKNOWN:
        if not _non_empty_string(block.get("training_data_unknown_reason")):
            raise SidecarError("license.training_data is unknown, but training_data_unknown_reason is not a "
                               "non-empty string (V-common.license-6)")
        return
    if not isinstance(training_data, list) or not training_data:
        raise SidecarError("license.training_data is not unknown or a non-empty array (V-common.license-6)")
    for index, entry in enumerate(training_data):
        where = f"license.training_data[{index}]"
        # V-common.license-7: name, use and license; the only other key is url.
        if not isinstance(entry, Mapping):
            raise SidecarError(f"{where} is not a dataset entry (V-common.license-7)")
        extra = sorted(set(entry) - _DATASET_KEYS)
        if extra:
            raise SidecarError(f"{where} has keys that a dataset entry must not have: {extra} (V-common.license-7)")
        if not _non_empty_string(entry.get("name")):
            raise SidecarError(f"{where}.name is not a non-empty string (V-common.license-7)")
        if entry.get("use") not in DATASET_USES:
            raise SidecarError(f"{where}.use {entry.get('use')!r} is not one of {list(DATASET_USES)} "
                               "(V-common.license-7)")
        if "license" not in entry:
            raise SidecarError(f"{where} has no license (V-common.license-7)")
        if "url" in entry and not _non_empty_string(entry["url"]):
            raise SidecarError(f"{where}.url is not a non-empty string (V-common.license-7)")
        _check_license_object(f"{where}.license", entry["license"])


# --- rendering ------------------------------------------------------------------------------------


class _Quoted(str):
    """A string that the dumper writes in double quotes."""


class _SidecarDumper(yaml.SafeDumper):
    """A safe dumper that writes no anchors or aliases."""

    def ignore_aliases(self, data: Any) -> bool:
        return True


_SidecarDumper.add_representer(
    _Quoted, lambda dumper, value: dumper.represent_scalar("tag:yaml.org,2002:str", str(value), style='"'))


def render_sidecar(document: Mapping[str, Any]) -> str:
    """Return the sidecar YAML text. ``schema_version`` is in double quotes (``format.versioning``)."""
    data = dict(document)
    if "schema_version" in data:
        # V-format.versioning-1: a string. Unquoted, YAML can read the value as a number.
        data["schema_version"] = _Quoted(data["schema_version"])
    return yaml.dump(data, Dumper=_SidecarDumper, explicit_start=True, sort_keys=False, width=120,
                     allow_unicode=True)


# --- the family sidecar ---------------------------------------------------------------------------


def build_family_sidecar(
    adapter: Any,
    exports_root: str | Path,
    *,
    blocked: Mapping[str, str] | None = None,
    batch_conversion: bool,
) -> tuple[dict[str, Any] | None, str | None]:
    """Return ``(document, None)``, or ``(None, reason)`` when the family gets no sidecar.

    *batch_conversion* is True only when the batch-conversion verdict is ``converts``. The function
    reads the family directory and writes nothing. It raises :class:`SidecarError` when the adapter
    document breaks a rule (also a license rule), and ``ValueError`` when the adapter is a draft writer.
    """
    if not bool((getattr(adapter, "capabilities", None) or {}).get("sidecar_writer", False)):
        raise ValueError(f"{adapter.family}: capabilities['sidecar_writer'] is False, and the pipeline does "
                         "not call a draft sidecar writer")
    if not batch_conversion:
        return None, (f"the batch-conversion verdict is not '{CONVERTS}', and a batch {PUBLISHED_BATCH} sidecar "
                      "needs it (V-common.sizes_and_artifacts-12)")
    family_dir = Path(adapter.family_dir(Path(exports_root)))
    artifacts = discover_artifacts(adapter, family_dir, blocked=blocked, batch=PUBLISHED_BATCH)
    if not artifacts:
        return None, f"no valid artifacts of batch {PUBLISHED_BATCH}"
    document = assemble_sidecar(adapter.sidecar(artifacts), batching=batching_block(batch_conversion=True))
    reject_nulls(document)
    check_sidecar_license(document)
    model_id = Path(adapter.sidecar_filename()).stem
    if document.get("model_id") != model_id:
        raise SidecarError(f"model_id {document.get('model_id')!r} does not match the file name "
                           f"{adapter.sidecar_filename()} (V-common.identity-1)")
    check_sidecar_artifacts(document, artifacts, PUBLISHED_BATCH)
    check_sidecar_score_map(document)
    return document, None


def render_family_sidecar(
    adapter: Any,
    exports_root: str | Path,
    *,
    blocked: Mapping[str, str] | None = None,
    batch_conversion: bool,
) -> tuple[str | None, str | None]:
    """Return ``(text, None)`` or ``(None, reason)``. Write nothing (for example for a hand-over draft)."""
    document, reason = build_family_sidecar(adapter, exports_root, blocked=blocked,
                                            batch_conversion=batch_conversion)
    return (None, reason) if document is None else (render_sidecar(document), None)


def write_family_sidecar(
    adapter: Any,
    exports_root: str | Path,
    *,
    blocked: Mapping[str, str] | None = None,
    batch_conversion: bool,
) -> tuple[Path | None, str | None]:
    """Write the family sidecar into the family directory. Return ``(path, None)`` or ``(None, reason)``.

    The file is UTF-8 with LF line endings and no byte order mark (V-format.composition-3).
    """
    text, reason = render_family_sidecar(adapter, exports_root, blocked=blocked, batch_conversion=batch_conversion)
    if text is None:
        return None, reason
    family_dir = Path(adapter.family_dir(Path(exports_root)))
    return atomic_write_text(family_dir / adapter.sidecar_filename(), text), None


# --- the batch-conversion verdict -----------------------------------------------------------------


def handover_dir(model_id: str, handover_root: str | Path | None = None) -> Path:
    """Return the hand-over bundle folder ``model-<model_id>@openmmlab-exporter`` of a sidecar model id.

    Without *handover_root*, the root is :data:`HANDOVER_ROOT`, read at call time.
    """
    root = Path(handover_root) if handover_root is not None else HANDOVER_ROOT
    return root / f"model-{model_id}@{SOURCE_NAME}"


def batch_conversion_verdict(model_id: str, *, handover_root: str | Path | None = None) -> tuple[str, str]:
    """Return ``(verdict, detail)`` of the hand-over batch check of *model_id*.

    The batch check (``tools/intake_bundle.py batch`` of skellytracker) writes ``payload/batch/report.json``
    and, only for the verdict ``converts``, ``payload/batch/conversion.yaml``. The verdict is
    :data:`CONVERTS` only when ``conversion.yaml`` holds ``batching.batch_conversion.profile_id`` equal to
    :data:`BATCH_CONVERSION_PROFILE`. Else the verdict is the ``batch_conversion`` value of
    ``report.json``, ``missing`` when the check did not run, or ``unreadable``. *detail* tells why. Its
    paths start at the parent of the ``plans`` folder (``plans/handover/...`` for the default root).
    """
    root = Path(handover_root) if handover_root is not None else HANDOVER_ROOT
    folder = handover_dir(model_id, root) / "payload" / "batch"
    conversion = folder / "conversion.yaml"

    def shown(path: Path) -> str:
        # The detail goes into the run summary: show a path relative to the parent of plans/, not a local path.
        return path.relative_to(root.parent.parent).as_posix()

    if conversion.is_file():
        try:
            fragment = yaml.safe_load(conversion.read_text(encoding="utf-8")) or {}
            profile = ((fragment.get("batching") or {}).get("batch_conversion") or {}).get("profile_id")
        except (yaml.YAMLError, AttributeError) as exc:
            return "unreadable", f"{shown(conversion)} cannot be read: {exc}"
        if profile == BATCH_CONVERSION_PROFILE:
            return CONVERTS, f"{shown(conversion)} names {BATCH_CONVERSION_PROFILE}"
        return "unreadable", f"{shown(conversion)} does not name the profile {BATCH_CONVERSION_PROFILE}"
    report = folder / "report.json"
    if report.is_file():
        try:
            payload = json.loads(report.read_text(encoding="utf-8"))
            verdict = str(payload.get("batch_conversion") or "unknown")
            reason = payload.get("batch_conversion_reason")
        except (ValueError, AttributeError) as exc:
            return "unreadable", f"{shown(report)} cannot be read: {exc}"
        if verdict == CONVERTS:
            return "unreadable", f"{shown(report)} gives '{CONVERTS}', but {conversion.name} is missing"
        return verdict, f"{shown(report)} gives '{verdict}'" + (f" ({reason})" if reason else "")
    return "missing", f"no batch-conversion check output in {shown(folder)}"


__all__ = [
    "BATCH_CONVERSION_PROFILE",
    "CONVERTS",
    "DATASET_USES",
    "HANDOVER_ROOT",
    "PIPELINE_KEYS",
    "PUBLISHED_BATCH",
    "SCHEMA_VERSION",
    "SOURCE_NAME",
    "SidecarError",
    "UNKNOWN",
    "assemble_sidecar",
    "batch_conversion_verdict",
    "batching_block",
    "build_family_sidecar",
    "check_sidecar_artifacts",
    "check_sidecar_license",
    "discover_artifacts",
    "graph_output_shapes",
    "handover_dir",
    "reject_nulls",
    "render_family_sidecar",
    "render_sidecar",
    "sidecar_source",
    "write_family_sidecar",
]
