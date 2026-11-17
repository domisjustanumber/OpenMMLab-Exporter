"""The hand-over tool: the local draft of a skellytracker ``model`` bundle (plan item D5).

This module uses ASD-STE100 Simplified Technical English.

The rules are in ``specs/model-sidecar/model-addition-workflow/hand-over.md`` and
``specs/model-sidecar/model-addition-workflow/batch-conversion-check.md`` of the skellytracker
checkout. The tool ``tools/intake_bundle.py`` of that checkout is the source of the rules that it
checks. This module does not import skellytracker. It runs the ``batch`` sub-command as a subprocess.

``export_all.py --handover`` calls :func:`run_handover`. The tool runs only for a family whose adapter
sets ``capabilities["sidecar_writer"]`` to True. For each such family, it writes the folder
``<root>/model-<model_id>@openmmlab-exporter/`` (``pipeline.sidecar.handover_dir``). The default root
is ``plans/handover/``. Git ignores ``plans/``. The steps are:

1. ``fields.json`` (outside ``payload/``): each manifest key except ``files``, ``version``,
   ``created`` and ``spec_version``. ``external`` lists each valid b1, b2, b3 and b6 file of the
   family directory. Its paths start at the skellytracker root. Only a b3 file has
   ``published: true``. No item has ``sha256``. ``verdict`` is ``pending`` and ``batch_conversion``
   is ``to run``: the intake sets them.
2. ``payload/batch/inputs/<size>.npy``: input B. It holds 6 different COCO val2017 images with a
   person (:func:`select_images`), preprocessed by the host code that ``adapter.onnx_input`` declares.
3. The batch-conversion check: the command of :func:`batch_command`, from the repository root.
   Before step 1, the tool removes the batch-check files and the input B files of an earlier run.
   The tool reads the verdict only when the check of this run exits with code 0. Otherwise the
   verdict is ``missing``.
4. ``payload/vector-runs.yaml``: each numeric vector case of each section that the family uses
   (``adapter.sidecar_sections()``), run through the host functions (:data:`SECTION_RUNNERS`).
   A section has one run for each host function of its cases. A case of a mode that the family
   block does not use (:func:`unused_modes`) does not run. Its value is ``not used``.
5. ``sidecar/<storage layout path>/<sidecar file name>``: the draft sidecar of
   ``pipeline.sidecar.render_family_sidecar``. It has ``batching.batch_conversion`` only when the
   batch check of this run gave ``converts``. Without that verdict, the tool writes no draft and
   gives the reason.

The tool writes ``summary.txt`` in the folder and prints each line. It never runs ``pack``: pack is
a manual stop point.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from numbers import Real
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import yaml

from onnx_runtime.decode_nms import NmsDecoder
from onnx_runtime.preprocess import (
    AFFINE_METHOD,
    affine_crop_geometry,
    affine_crop_roi_geometry,
    affine_person_crop,
    letterbox,
    load_image_bgr,
    make_normalizer,
    resolve_normalization,
    to_model_pixels,
    unproject_affine,
)
from onnx_runtime.score_map import map_scores
from onnx_runtime.simcc import decode_simcc
from onnx_runtime.unprojection import (
    boxes_to_model_pixels,
    inverse_boxes,
    inverse_points,
    resize_geometry,
    unproject_boxes,
    unproject_points,
)
from report_core import atomic_write_text

from . import sidecar as sidecar_module
from .coco_dataset import ensure_validation_dataset

REPO_ROOT = Path(__file__).resolve().parents[1]

SPEC_ROOT_DEFAULT = REPO_ROOT.parent / "freemocap" / "skellytracker"
"""The skellytracker checkout beside this repository (``../freemocap/skellytracker``)."""

VECTORS_RELATIVE = Path("specs") / "model-sidecar" / "vectors"

EXPORTER_REPO = "OpenMMLab-Exporter"
"""The ``exporter`` of ``vector-runs.yaml``: the name of this repository."""

CONTRIBUTOR = sidecar_module.SOURCE_NAME
BUNDLE_FORMAT = 1
NO_GIT = "none (no git repo)"
VERIFICATION_BATCHES = (1, 2, 3, 6)
INPUT_B_ITEMS = 6
BATCH_REASONS = ("host-runtime-cannot-load", "missing-verification-batch", "no-signal")
FIELDS_FILE = "fields.json"
SUMMARY_FILE = "summary.txt"
NO_FUNCTION = "none"
"""The ``function`` of a ``no vectors`` run: no host function ran."""

_SHA40 = re.compile(r"[0-9a-f]{40}")
_PRECISION_ORDER = ("fp32", "fp16")

Runner = Callable[..., subprocess.CompletedProcess]


class HandoverError(RuntimeError):
    """A step of the hand-over tool cannot complete for a family."""


class CannotExpress(Exception):
    """The host functions cannot express a vector case. The case is ``fail``."""


# --- small helpers --------------------------------------------------------------------------------


def _write_json(path: Path, data: Any) -> Path:
    return atomic_write_text(path, json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def _arg_path(path: Path, cwd: Path) -> str:
    """Return *path* for a command that runs in *cwd*: relative with ``/`` when possible."""
    try:
        return Path(os.path.relpath(Path(path).resolve(), Path(cwd).resolve())).as_posix()
    except ValueError:  # another drive on Windows
        return Path(path).resolve().as_posix()


def git_head(path: Path, run: Runner = subprocess.run) -> str | None:
    """Return the 40-hex HEAD commit of the git checkout at *path*, or ``None``."""
    try:
        result = run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    except OSError:
        return None
    text = (result.stdout or "").strip()
    return text if result.returncode == 0 and _SHA40.fullmatch(text) else None


def model_id_of(adapter: Any) -> str:
    """Return the sidecar ``model_id``: the stem of ``adapter.sidecar_filename()``."""
    return Path(adapter.sidecar_filename()).stem


def sidecar_sections(adapter: Any) -> list[str]:
    """Return the section IDs of the family (``pipeline.family.HandoverHooks``).

    Raise :class:`HandoverError` when the adapter has no ``sidecar_sections`` hook.
    """
    hook = getattr(adapter, "sidecar_sections", None)
    if not callable(hook):
        raise HandoverError(f"{adapter.family}: the adapter has no sidecar_sections() hook "
                            "(pipeline.family.HandoverHooks)")
    sections = [str(section) for section in hook()]
    if not sections or len(sections) != len(set(sections)):
        raise HandoverError(f"{adapter.family}: sidecar_sections() must give one or more different section IDs")
    return sections


# --- step 1: the fields file ----------------------------------------------------------------------


def external_path(path: Path, spec_root: Path) -> str:
    """Return the ``external`` path of a file: relative to the skellytracker root, with ``/``.

    Raise :class:`HandoverError` when the path does not start with ``../``: an external file is
    outside the skellytracker repository.
    """
    try:
        relative = Path(os.path.relpath(Path(path).resolve(), Path(spec_root).resolve())).as_posix()
    except ValueError as exc:
        raise HandoverError(f"{Path(path).name} is on another drive than the skellytracker checkout") from exc
    if not relative.startswith("../"):
        raise HandoverError(f"{Path(path).name} is inside the skellytracker checkout")
    return relative


def verification_artifacts(adapter: Any, exports_root: Path) -> list[dict[str, Any]]:
    """Return the valid artifacts of the verification batches 1, 2, 3 and 6, by size rank, precision and batch."""
    family_dir = Path(adapter.family_dir(Path(exports_root)))
    found = [entry for entry in sidecar_module.discover_artifacts(adapter, family_dir)
             if entry["batch"] in VERIFICATION_BATCHES]

    def order(entry: Mapping[str, Any]) -> tuple[int, int, int]:
        precision = entry["precision"]
        rank = _PRECISION_ORDER.index(precision) if precision in _PRECISION_ORDER else len(_PRECISION_ORDER)
        return int(adapter.size_rank(entry["identity"])), rank, int(entry["batch"])

    return sorted(found, key=order)


def external_entries(artifacts: Sequence[Mapping[str, Any]], spec_root: Path) -> list[dict[str, Any]]:
    """Return the ``external`` items of the fields file. Only a batch 3 file is published."""
    return [
        {
            "path": external_path(entry["path"], spec_root),
            "role": "artifact",
            "size": str(entry["identity"].size_key),
            "batch": int(entry["batch"]),
            "precision": str(entry["precision"]),
            "published": int(entry["batch"]) == sidecar_module.PUBLISHED_BATCH,
        }
        for entry in artifacts
    ]


def missing_verification_batches(external: Sequence[Mapping[str, Any]]) -> list[str]:
    """Return ``<size>/<precision>/b<n>`` for each verification batch that a (size, precision) pair lacks."""
    pairs = list(dict.fromkeys((item["size"], item["precision"]) for item in external))
    present = {(item["size"], item["precision"], item["batch"]) for item in external}
    return [f"{size}/{precision}/b{batch}" for size, precision in pairs for batch in VERIFICATION_BATCHES
            if (size, precision, batch) not in present]


def fields_document(
    *,
    model_id: str,
    sections: Sequence[str],
    external: Sequence[Mapping[str, Any]],
    source_commit: str | None,
    spec_commit: str | None,
    batch_conversion_reason: str | None = None,
) -> dict[str, Any]:
    """Return the fields file: each manifest key of a ``model`` bundle except the computed keys.

    The key order follows the Manifest block of ``hand-over.md``. ``verdict`` is ``pending`` and
    ``batch_conversion`` is ``to run``. *batch_conversion_reason* must be one of
    :data:`BATCH_REASONS` before ``pack`` accepts the file. ``None`` means that the reason is not
    known yet: ``pack`` then refuses the file, and the intake sets the value.
    """
    return {
        "bundle_format": BUNDLE_FORMAT,
        "kind": "model",
        "name": model_id,
        "contributor": CONTRIBUTOR,
        "source_commit": source_commit or NO_GIT,
        "spec_commit": spec_commit or "",
        "sections": list(sections),
        "related": [],
        "verdict": "pending",
        "batch_conversion": "to run",
        "batch_conversion_reason": batch_conversion_reason,
        "batch_forced": None,
        "batch_forced_reason": None,
        "no_static_reason": None,
        "external": [dict(item) for item in external],
    }


# --- step 2: input B ------------------------------------------------------------------------------


@dataclass(frozen=True)
class InputImage:
    """One COCO image of input B and its largest non-crowd person box ``[x1, y1, x2, y2]``."""

    image_id: int
    path: Path
    person_xyxy: tuple[float, float, float, float]


def select_images(annotation_file: Path, images_dir: Path, count: int = INPUT_B_ITEMS) -> list[InputImage]:
    """Return the *count* images with the lowest ids that have a non-crowd person with a box.

    The person category is the category with the name ``person``. The box of an image is its largest
    non-crowd person box (by area; the first annotation wins a tie). The selection is deterministic.
    Raise :class:`HandoverError` when fewer than *count* images exist.
    """
    payload = json.loads(Path(annotation_file).read_text(encoding="utf-8"))
    person = {int(item["id"]) for item in payload.get("categories", []) if item.get("name") == "person"}
    files = {int(item["id"]): str(item["file_name"]) for item in payload.get("images", [])}
    boxes: dict[int, tuple[float, tuple[float, float, float, float]]] = {}
    for item in sorted(payload.get("annotations", []), key=lambda value: int(value["id"])):
        if int(item.get("category_id", -1)) not in person or item.get("iscrowd", 0):
            continue
        x, y, width, height = (float(value) for value in item["bbox"])
        if width <= 0 or height <= 0:
            continue
        image_id, area = int(item["image_id"]), width * height
        if image_id not in boxes or area > boxes[image_id][0]:
            boxes[image_id] = (area, (x, y, x + width, y + height))
    chosen: list[InputImage] = []
    for image_id in sorted(boxes):
        path = Path(images_dir) / Path(files.get(image_id, "")).name
        if image_id in files and path.is_file():
            chosen.append(InputImage(image_id, path, boxes[image_id][1]))
        if len(chosen) == count:
            return chosen
    raise HandoverError(f"input B needs {count} images with a non-crowd person, but only {len(chosen)} exist")


_GRAPH_DTYPES = {onnx.TensorProto.FLOAT: np.float32, onnx.TensorProto.FLOAT16: np.float32,
                 onnx.TensorProto.UINT8: np.uint8}
"""The dtype of input B for each graph input type. ``batch`` casts float32 items for a float16 input."""


def graph_input(path: Path) -> tuple[Any, list[int]]:
    """Return the input B dtype and the dims (``-1`` when not a number) of the first graph input."""
    model = onnx.load(str(path), load_external_data=False)
    initializers = {item.name for item in model.graph.initializer}
    first = next((item for item in model.graph.input if item.name not in initializers), None)
    if first is None:
        raise HandoverError(f"{Path(path).name} has no graph input")
    tensor = first.type.tensor_type
    if tensor.elem_type not in _GRAPH_DTYPES:
        raise HandoverError(f"{Path(path).name}: input B takes a float, float16 or uint8 input, not "
                            f"{onnx.TensorProto.DataType.Name(tensor.elem_type)}")
    dims = [int(dim.dim_value) if dim.HasField("dim_value") else -1 for dim in tensor.shape.dim]
    return _GRAPH_DTYPES[tensor.elem_type], dims


def preprocess_image(image: np.ndarray, box_xyxy: Sequence[float], spec: Mapping[str, Any]) -> np.ndarray:
    """Return the CHW float32 tensor of one BGR image, as ``adapter.onnx_input`` declares the host code.

    The method of ``spec["resize"]`` selects the host function: ``letterbox`` or
    ``affine_crop`` (with *box_xyxy*). Then ``make_normalizer(normalization, color_format)``
    makes the tensor, with the ``compute_dtype`` of ``spec["resize"]`` (default ``uint8``). Raise
    :class:`HandoverError` for another method. ``letterbox`` resizes only in ``uint8``. Thus raise
    :class:`HandoverError` for ``letterbox`` with another ``compute_dtype``.
    """
    resize = dict(spec["resize"])
    target = (int(spec["height"]), int(spec["width"]))
    method = resize.get("method")
    compute_dtype = resize.get("compute_dtype", "uint8")
    if method == "letterbox":
        if compute_dtype != "uint8":
            raise HandoverError(f"the host letterbox resizes only in uint8, not compute_dtype {compute_dtype!r}")
        canvas, _meta = letterbox(image, target, resize)
    elif method == AFFINE_METHOD:
        canvas, _meta = affine_person_crop(image, box_xyxy, target, resize, color_format=str(spec["color_format"]))
    else:
        raise HandoverError(f"the host has no preprocessing for input.resize.method {method!r}")
    return make_normalizer(str(spec["normalization"]), str(spec["color_format"]), compute_dtype=compute_dtype)(canvas)


def input_b(spec: Mapping[str, Any], images: Sequence[InputImage], dtype: Any, dims: Sequence[int]) -> np.ndarray:
    """Return input B of one size: shape ``[6] + input.shape[1:]`` in the graph input dtype.

    Raise :class:`HandoverError` when the shape does not fit the graph input, when a uint8 input has a
    normalization or a ``float32`` resize (``V-pre.normalize-3``), or when two items are equal.
    """
    uint8_input = np.dtype(dtype) == np.uint8
    if uint8_input:
        if spec.get("normalization") != "none":
            raise HandoverError(f"a uint8 graph input needs normalization none, not {spec.get('normalization')!r}")
        compute_dtype = dict(spec.get("resize") or {}).get("compute_dtype", "uint8")
        if compute_dtype != "uint8":
            raise HandoverError(f"a uint8 graph input needs an 8-bit resize, not compute_dtype {compute_dtype!r}")
    tensors = [preprocess_image(load_image_bgr(item.path), item.person_xyxy, spec) for item in images]
    batch = np.stack(tensors)
    if uint8_input:
        batch = batch.astype(np.uint8)
    else:
        batch = batch.astype(np.float32)
    rest = list(batch.shape[1:])
    if len(rest) != len(dims) - 1 or any(want not in (-1, got) for want, got in zip(dims[1:], rest, strict=True)):
        raise HandoverError(f"input B items have the shape {rest}, but the graph input is {list(dims)}")
    if len(np.unique(batch.reshape(len(images), -1), axis=0)) != len(images):
        raise HandoverError("input B holds one item more than once")
    return np.ascontiguousarray(batch)


def write_input_b(
    adapter: Any,
    artifacts: Sequence[Mapping[str, Any]],
    inputs_dir: Path,
    images: Sequence[InputImage],
) -> list[Path]:
    """Write ``<inputs_dir>/<size>.npy`` for each size of *artifacts*. Return the written files.

    The graph input of a size comes from its batch 3 file of the first precision, else from its first
    file. The function first removes the ``.npy`` files of an earlier run, so that the payload holds
    only the sizes of this run. If a size fails, the function removes the files that it wrote.
    """
    for old in sorted(Path(inputs_dir).glob("*.npy")):
        old.unlink()
    written: list[Path] = []
    by_size: dict[str, list[Mapping[str, Any]]] = {}
    for entry in artifacts:
        by_size.setdefault(str(entry["identity"].size_key), []).append(entry)
    try:
        for size, entries in by_size.items():
            chosen = next((entry for entry in entries if entry["batch"] == sidecar_module.PUBLISHED_BATCH),
                          entries[0])
            dtype, dims = graph_input(Path(chosen["path"]))
            items = input_b(adapter.onnx_input(chosen["identity"]), images, dtype, dims)
            path = Path(inputs_dir) / f"{size}.npy"
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, items, allow_pickle=False)
            written.append(path)
    except BaseException:
        for path in written:  # An incomplete input B does not stay in the payload.
            path.unlink(missing_ok=True)
        raise
    return written


# --- step 3: the batch-conversion check -----------------------------------------------------------


def batch_command(fields_path: Path, out_dir: Path, *, repo_root: Path, spec_root: Path) -> list[str]:
    """Return the command of the batch check. It runs with the repository root as the current folder.

    The form is the command of ``batch-conversion-check.md``::

        uv run --project ../freemocap/skellytracker --no-sync python -B
            ../freemocap/skellytracker/tools/intake_bundle.py batch --fields <fields> --out <payload>/batch
    """
    project = _arg_path(spec_root, repo_root)
    return ["uv", "run", "--project", project, "--no-sync", "python", "-B", f"{project}/tools/intake_bundle.py",
            "batch", "--fields", _arg_path(fields_path, repo_root), "--out", _arg_path(out_dir, repo_root)]


BATCH_OUTPUTS = ("report.json", "differences.json", "conversion.yaml", "residual-diff.json")
"""The files that the batch check writes in its ``--out`` folder (``batch_check`` of ``intake_bundle.py``)."""

BATCH_NOT_COMPLETE = "missing"
"""The verdict of a run whose batch check did not start, did not complete or exited with an error."""


def clear_batch_outputs(batch_dir: Path, *, inputs: bool = True) -> None:
    """Remove the batch-check files of an earlier run, and with *inputs* also the input B files.

    The tool reads a verdict only from files that the batch check of this run wrote.
    """
    for name in BATCH_OUTPUTS:
        (Path(batch_dir) / name).unlink(missing_ok=True)
    if inputs:
        for old in sorted((Path(batch_dir) / "inputs").glob("*.npy")):
            old.unlink()


def read_batch_report(out_dir: Path) -> dict[str, Any]:
    """Return ``batch_conversion`` and ``batch_conversion_reason`` of ``report.json``, or an empty dict."""
    try:
        report = json.loads((Path(out_dir) / "report.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(report, dict):
        return {}
    return {key: report.get(key) for key in ("batch_conversion", "batch_conversion_reason")}


# --- step 4: the vector runs ----------------------------------------------------------------------


def agrees(given: Any, computed: Any, case: Mapping[str, Any] | None = None, tolerance: float = 0.0) -> bool:
    """Return True when two results of a case are equal within the tolerance of the vector file.

    This is a copy of ``agrees`` of ``tools/vector_form.py`` of skellytracker: ``compare.<field>`` of
    the case replaces *tolerance* for one top-level field (``atol``, and ``period`` for an angle). A
    number that is not an integer on both sides can differ by the tolerance. Integers on both sides
    must be equal. NaN equals NaN.
    """
    compare = (case or {}).get("compare") or {}
    if not (isinstance(given, dict) and isinstance(computed, dict)):
        return _agrees(given, computed, tolerance, None)
    if given.keys() != computed.keys():
        return False
    for key in given:
        rule = compare.get(key)
        atol = rule.get("atol", 0.0) if rule else tolerance
        if not _agrees(given[key], computed[key], atol, rule.get("period") if rule else None):
            return False
    return True


def _is_number(value: Any) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool)


def _agrees(a: Any, b: Any, atol: float, period: float | None) -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_agrees(a[k], b[k], atol, period) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_agrees(x, y, atol, period) for x, y in zip(a, b, strict=True))
    if a == b:
        return True
    if not (_is_number(a) and _is_number(b)) or isinstance(a, int) and isinstance(b, int):
        return False
    a, b = float(a), float(b)
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    if not (math.isfinite(a) and math.isfinite(b)):
        return False
    difference = abs(a - b)
    if period is not None:
        difference %= period
        difference = min(difference, period - difference)
    return difference <= atol


def plain(value: Any) -> Any:
    """Return *value* with NumPy scalars and arrays changed to Python ints, floats and lists."""
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, Mapping):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    return value


def is_host_case(case: Mapping[str, Any]) -> bool:
    """Return True for a numeric case: not ``function: none``, and no ``error`` or ``failed`` result.

    ``hand-over.md`` (Payload): an ``error`` case and a ``failed`` case are not host runs.
    """
    expect = case.get("expect")
    return (case.get("function", "run") != "none" and isinstance(expect, Mapping)
            and "error" not in expect and "failed" not in expect)


class HostFunctions:
    """The host functions of the vector runs, with a cache of NMS decoders (CPU)."""

    def __init__(self) -> None:
        self._decoders: dict[str, NmsDecoder] = {}

    def decoder(
        self,
        decode: Mapping[str, Any],
        *,
        fields: Sequence[str] | None = None,
        classes: Sequence[Any] | None = None,
        input_hw: Sequence[int] | None = None,
    ) -> NmsDecoder:
        """Return the CPU ``NmsDecoder`` of a decode block, a ``fields`` layout, the classes and an input size."""
        key = json.dumps([decode, None if fields is None else list(fields), None if classes is None else list(classes),
                          None if input_hw is None else list(input_hw)], sort_keys=True)
        if key not in self._decoders:
            self._decoders[key] = NmsDecoder(decode, score_rank=2, fields=fields, classes=classes, input_hw=input_hw,
                                             provider="cpu")
        return self._decoders[key]

    @staticmethod
    def letterbox_meta(src_w: int, src_h: int, target_hw: Sequence[int], resize: Mapping[str, Any]) -> Any:
        """Return the ``LetterboxMeta`` of ``letterbox`` for a source of ``src_w`` x ``src_h`` pixels."""
        image = np.zeros((int(src_h), int(src_w), 3), np.uint8)
        _canvas, meta = letterbox(image, (int(target_hw[0]), int(target_hw[1])), resize)
        return meta


def _letterbox_block(values: Mapping[str, Any]) -> dict[str, Any]:
    keys = ("pad_position", "rounding", "pad_value", "interpolation")
    return {"method": "letterbox", **{key: values[key] for key in keys if key in values}}


def _known(params: Mapping[str, Any], known: set[str]) -> None:
    unknown = sorted(set(params) - known)
    if unknown:
        raise CannotExpress(f"the host has no parameter {', '.join(unknown)}")


def letterbox_case(host: HostFunctions, function: str, params: Mapping[str, Any], given: Mapping[str, Any]) -> dict:
    """Run a ``pre.resize.letterbox`` case: ``letterbox`` (run) and ``inverse_points`` (inverse).

    The Inverse uses the ``LetterboxMeta`` that ``letterbox`` gives for the source size.
    """
    _known(params, {"target_size", "pad_position", "rounding", "pad_value", "interpolation"})
    meta = host.letterbox_meta(given["src_w"], given["src_h"], params["target_size"], _letterbox_block(params))
    if function == "run":
        return {"n_w": meta.new_w, "n_h": meta.new_h, "left": meta.left, "top": meta.top}
    if function == "inverse":
        return {"source_xy": inverse_points(given["model_xy"], meta)}
    raise CannotExpress(f"the host has no function {function!r} for a letterbox")


def _affine_block(values: Mapping[str, Any]) -> dict[str, Any]:
    keys = ("expand_ratio", "maintain_aspect_ratio", "pad_value")
    return {"method": AFFINE_METHOD, "crop_policy": {key: values[key] for key in keys if key in values}}


def _affine_meta(given: Mapping[str, Any], target: Sequence[int], resize: Mapping[str, Any]) -> Any:
    """Return the crop of the ``roi`` or the ``bbox_xyxy`` of a case input."""
    if "roi" in given:
        return affine_crop_roi_geometry(given["roi"], target, resize)
    return affine_crop_geometry(given["bbox_xyxy"], target, resize)


def affine_case(host: HostFunctions, function: str, params: Mapping[str, Any], given: Mapping[str, Any]) -> dict:
    """Run a ``pre.resize.affine_crop`` case.

    ``affine_crop_geometry`` (run, box input) or ``affine_crop_roi_geometry`` (run, ROI input),
    ``unproject_affine`` (inverse) and ``affine_person_crop`` (border: the value of crop pixel (0, 0),
    in BGR order).
    """
    _known(params, {"target_size", "expand_ratio", "maintain_aspect_ratio", "pad_value"})
    resize = _affine_block(params)
    if function == "run":
        meta = _affine_meta(given, params["target_size"], resize)
        return {"center": [meta.center_x, meta.center_y], "crop_w": meta.crop_w, "crop_h": meta.crop_h,
                "matrix": meta.matrix}
    if function == "inverse":
        meta = _affine_meta(given, params["target_size"], resize)
        return {"source_xy": unproject_affine(given["model_xy"], meta, scale="pixel")}
    if function == "border":
        image = np.full((int(given["src_h"]), int(given["src_w"]), 3), 7, np.uint8)
        crop, _meta = affine_person_crop(image, given["bbox_xyxy"], params["target_size"], resize)
        return {"border": crop[0, 0]}
    raise CannotExpress(f"the host has no function {function!r} for an affine crop")


def _resize_block(resize: Mapping[str, Any]) -> dict[str, Any]:
    """Return the sidecar ``input.resize`` block of the ``resize`` of a vector case.

    A vector case gives the ``crop_policy`` keys of ``affine_crop`` at the top level of
    ``resize``. The host reads them from ``crop_policy``. The other methods keep their keys.
    """
    if resize.get("method") != AFFINE_METHOD or "crop_policy" in resize:
        return dict(resize)
    block = _affine_block(resize)
    if "target_size" in resize:
        block["target_size"] = resize["target_size"]
    return block


def _case_geometry(params: Mapping[str, Any], given: Mapping[str, Any]) -> Any:
    """Return the geometry of the ``resize`` of a case (``resize_geometry`` of ``onnx_runtime/unprojection.py``).

    The source size is ``src_w`` x ``src_h`` of the input. The target size is ``resize.target_size``,
    else ``input_size``. An ``affine_crop`` uses the box ``bbox_xyxy`` of the input.
    """
    resize = params["resize"]
    src_wh = (given["src_w"], given["src_h"]) if "src_w" in given and "src_h" in given else None
    target = None if "target_size" in resize else params.get("input_size")
    return resize_geometry(_resize_block(resize), src_wh=src_wh, target_hw=target, bbox_xyxy=given.get("bbox_xyxy"))


_NORMALIZE_KEYS = {"normalization", "color_format", "normalization_by_precision", "precision", "dtype", "resize"}
"""The parameters of a ``pre.normalize`` case. Each one is a parameter of ``make_normalizer``. Of ``resize``,
only ``compute_dtype`` is a parameter."""


def normalize_case(host: HostFunctions, function: str, params: Mapping[str, Any], given: Mapping[str, Any]) -> dict:
    """Run a ``pre.normalize`` case with ``make_normalizer``.

    The case gives the parameters of the host function: ``normalization`` (a mode string or a
    ``custom`` object), ``color_format``, ``normalization_by_precision``, ``precision`` (default
    ``fp32``), the graph input ``dtype`` (default ``float32``) and ``resize`` (``input.resize``). The
    ``compute_dtype`` of ``resize`` (default ``uint8``) is the dtype of the pixels. The vector file uses
    no other key of ``resize``. ``resolve_normalization`` gives ``resolved_mode``. The pixels go in as
    a 1 x N BGR canvas. ``make_normalizer`` casts them to the compute dtype. It refuses ``uint8``
    pixels that are not integers from 0 to 255.
    """
    if function != "run":
        raise CannotExpress(f"the host has no function {function!r} for a normalization")
    _known(params, _NORMALIZE_KEYS)
    resize = params.get("resize") or {}
    if not isinstance(resize, Mapping):
        raise CannotExpress(f"the host takes resize as a map, not {resize!r}")
    by_precision = params.get("normalization_by_precision")
    precision = params.get("precision", "fp32")
    resolved = resolve_normalization(params["normalization"], by_precision, precision)
    normalize = make_normalizer(params["normalization"], params["color_format"],
                                normalization_by_precision=by_precision, precision=precision,
                                dtype=params.get("dtype", "float32"),
                                compute_dtype=resize.get("compute_dtype", "uint8"))
    tensor = normalize(np.asarray(given["pixels_bgr"], np.float64).reshape(1, -1, 3))
    mode = resolved.get("mode") if isinstance(resolved, Mapping) else resolved
    return {"resolved_mode": mode, "channel_order": params["color_format"], "values": tensor.reshape(3, -1).T}


_NMS_KEYS = ("iou_threshold", "score_threshold", "class_agnostic", "post_nms_top_k")
_NMS_DECODE_KEYS = ("box_format", "box_space", "score_activation", "min_score", "clamp_boxes", "min_box_size",
                    "keep_classes", "score_field", "class_field")
"""The ``object.decode`` fields of a ``post.object.selection.nms`` case. ``NmsDecoder`` reads each of them."""


def nms_case(host: HostFunctions, function: str, params: Mapping[str, Any], given: Mapping[str, Any]) -> dict:
    """Run a ``post.object.selection.nms`` case with ``NmsDecoder.decode``.

    The decode block holds each decode field of the case, and ``nms`` holds the ``nms`` fields.
    ``classes`` is ``object.classes``. The
    input is a ``boxes`` and ``scores`` layout, or a ``fields`` layout with its ``rows`` (the
    detections tensor). ``kept_rows`` are the input rows that the decoder gives. A case without
    ``resize`` stops before the unprojection, the clamp and the size filter (``model_input``). A
    case with ``resize`` unprojects with the geometry of its resize method (``source``).
    """
    if function != "run":
        raise CannotExpress(f"the host has no function {function!r} for NMS")
    _known(params, {*_NMS_DECODE_KEYS, *_NMS_KEYS, "classes", "input_size", "resize"})
    decode: dict[str, Any] = {"selection": "nms", "boxes_output": "boxes",
                              **{key: params[key] for key in _NMS_DECODE_KEYS if key in params},
                              "nms": {key: params[key] for key in _NMS_KEYS if key in params}}
    scores = None
    if "scores" in given:
        decode["scores_output"] = "scores"
        scores = np.asarray(given["scores"], np.float32).reshape(1, -1)
    if "fields" in given:
        fields: list[str] | None = [str(name) for name in given["fields"]]
        boxes = np.asarray(given["rows"], np.float32).reshape(1, -1, len(fields))
    else:
        fields = None
        boxes = np.asarray(given["boxes"], np.float32).reshape(1, -1, 4)
    geometry = _case_geometry(params, given) if "resize" in params else None
    decoder = host.decoder(decode, fields=fields, classes=params.get("classes"), input_hw=params.get("input_size"))
    (found,) = decoder.decode(boxes, scores, [geometry])
    return {"kept_rows": found.rows, "scores": found.scores, "class_indices": found.class_indices, "boxes_xyxy": found.boxes,
            "boxes_space": "model_input" if geometry is None else "source"}


def _box_filter_case(host: HostFunctions, params: Mapping[str, Any], decoded: Any, geometry: Any) -> dict:
    """Return the fields of a ``post.unprojection`` box case with ``min_box_size``, from ``NmsDecoder``.

    The size filter is a step of the detection decode. The box is the only candidate, with the score
    1, so the NMS keeps it. ``model_xyxy`` stops before the unprojection. ``source_xyxy`` has no clamp
    and no size filter. ``output_xyxy`` has the ``clamp_boxes`` and ``min_box_size`` of the case. It
    is ``None`` (``null``) when the decoder drops the box.
    """
    decode = {"selection": "nms", "boxes_output": "boxes", "scores_output": "scores",
              "box_space": params["scale"], "min_score": 0.0,
              "nms": {"iou_threshold": 0.5, "score_threshold": 0.0}}
    boxes = np.asarray(decoded, np.float32).reshape(1, 1, 4)
    scores = np.ones((1, 1), np.float32)

    def one(block: Mapping[str, Any], meta: Any) -> Any:
        (found,) = host.decoder(block, input_hw=params["input_size"]).decode(boxes, scores, [meta])
        return found.boxes[0] if len(found.boxes) else None

    unfiltered = {**decode, "clamp_boxes": False}
    final = {**decode, **{key: params[key] for key in ("clamp_boxes", "min_box_size") if key in params}}
    return {"model_xyxy": one(unfiltered, None), "source_xyxy": one(unfiltered, geometry),
            "output_xyxy": one(final, geometry)}


def unprojection_case(host: HostFunctions, function: str, params: Mapping[str, Any], given: Mapping[str, Any]) -> dict:
    """Run a ``post.unprojection`` case.

    ``resize_geometry`` gives the geometry of the resize method of the case: ``letterbox``,
    ``stretch``, ``fit``, ``none`` or ``affine_crop``. Then:

    - A point (``decoded_xy``): ``to_model_pixels`` gives ``model_xy``. ``unproject_points`` gives
      ``source_xy``.
    - A box (``decoded_xyxy``) without ``min_box_size``: ``boxes_to_model_pixels`` gives
      ``model_xyxy``. ``inverse_boxes`` gives ``source_xyxy``. ``unproject_boxes`` gives
      ``output_xyxy``, with the clamp of ``clamp_boxes`` (default true).
    - A box with ``min_box_size``: ``NmsDecoder`` gives each field (:func:`_box_filter_case`).
    """
    if function != "run":
        raise CannotExpress(f"the host has no function {function!r} for an unprojection")
    _known(params, {"scale", "input_size", "resize", "clamp_boxes", "min_box_size"})
    scale, input_size = params["scale"], params["input_size"]
    geometry = _case_geometry(params, given)
    if "decoded_xy" in given:
        return {"model_xy": to_model_pixels(given["decoded_xy"], scale, input_size),
                "source_xy": unproject_points(given["decoded_xy"], geometry, scale=scale, input_hw=input_size)}
    decoded = given["decoded_xyxy"]
    if "min_box_size" in params:
        return _box_filter_case(host, params, decoded, geometry)
    source_wh = (given["src_w"], given["src_h"]) if "src_w" in given and "src_h" in given else None
    model = boxes_to_model_pixels(decoded, scale, input_size)
    return {"model_xyxy": model, "source_xyxy": inverse_boxes(model, geometry),
            "output_xyxy": unproject_boxes(decoded, geometry, scale=scale, input_hw=input_size,
                                           clamp=bool(params.get("clamp_boxes", True)), source_wh=source_wh)}


def simcc_case(host: HostFunctions, function: str, params: Mapping[str, Any], given: Mapping[str, Any]) -> dict:
    """Run a ``post.keypoint.decode.simcc`` case with ``decode_simcc``.

    ``target_size`` is ``[height, width]`` of the model input. The input gives the raw ``simcc_x``
    and ``simcc_y`` values, each ``(N, K, bins)``. The host reads them as float32. The result has
    ``bins`` and ``keypoints``, each ``(N, K, 2)``, and ``scores``, ``(N, K)``.
    """
    if function != "run":
        raise CannotExpress(f"the host has no function {function!r} for a SimCC decode")
    _known(params, {"target_size"})
    decoded = decode_simcc(np.asarray(given["simcc_x"], np.float32), np.asarray(given["simcc_y"], np.float32),
                           params["target_size"])
    return {"bins": decoded.bins, "keypoints": decoded.keypoints, "scores": decoded.scores.astype(np.float64)}


def score_map_case(host: HostFunctions, function: str, params: Mapping[str, Any], given: Mapping[str, Any]) -> dict:
    """Run a ``post.keypoint.score_map`` case (the proposed section) with ``map_scores``.

    The params give ``score_map`` and, for a map with ``groups``, ``point_groups``. The input gives the raw
    decode scores ``raw``, ``(N, K)``. The result has ``scores``, ``(N, K)``.
    """
    if function != "run":
        raise CannotExpress(f"the host has no function {function!r} for a score map")
    _known(params, {"score_map", "point_groups"})
    scores = map_scores(given["raw"], params["score_map"], params.get("point_groups"))
    return {"scores": scores.astype(np.float64)}


LETTERBOX_FUNCTION = "onnx_runtime/preprocess.py::letterbox"
AFFINE_GEOMETRY_FUNCTION = "onnx_runtime/preprocess.py::affine_crop_geometry"
AFFINE_ROI_GEOMETRY_FUNCTION = "onnx_runtime/preprocess.py::affine_crop_roi_geometry"
AFFINE_CROP_FUNCTION = "onnx_runtime/preprocess.py::affine_person_crop"
UNPROJECT_AFFINE_FUNCTION = "onnx_runtime/preprocess.py::unproject_affine"
NORMALIZER_FUNCTION = "onnx_runtime/preprocess.py::make_normalizer"
INVERSE_POINTS_FUNCTION = "onnx_runtime/unprojection.py::inverse_points"
UNPROJECT_POINTS_FUNCTION = "onnx_runtime/unprojection.py::unproject_points"
UNPROJECT_BOXES_FUNCTION = "onnx_runtime/unprojection.py::unproject_boxes"
NMS_DECODER_FUNCTION = "onnx_runtime/decode_nms.py::NmsDecoder"
SIMCC_FUNCTION = "onnx_runtime/simcc.py::decode_simcc"
SCORE_MAP_FUNCTION = "onnx_runtime/score_map.py::map_scores"
"""The host functions of the vector runs: the ``function`` of ``vector-runs.yaml``."""

Route = Callable[[str, Mapping[str, Any], Mapping[str, Any]], "str | None"]


def letterbox_route(function: str, params: Mapping[str, Any], given: Mapping[str, Any]) -> str | None:
    """Return the host function of a ``pre.resize.letterbox`` case: ``letterbox`` or ``inverse_points``."""
    return {"run": LETTERBOX_FUNCTION, "inverse": INVERSE_POINTS_FUNCTION}.get(function)


def affine_route(function: str, params: Mapping[str, Any], given: Mapping[str, Any]) -> str | None:
    """Return the host function of a ``pre.resize.affine_crop`` case. A ``roi`` input runs the ROI geometry."""
    if function == "run" and "roi" in given:
        return AFFINE_ROI_GEOMETRY_FUNCTION
    return {"run": AFFINE_GEOMETRY_FUNCTION, "inverse": UNPROJECT_AFFINE_FUNCTION,
            "border": AFFINE_CROP_FUNCTION}.get(function)


def unprojection_route(function: str, params: Mapping[str, Any], given: Mapping[str, Any]) -> str | None:
    """Return the host function of a ``post.unprojection`` case.

    A point goes to ``unproject_points`` and a box to ``unproject_boxes``, for each resize method. A
    box with ``min_box_size`` goes to ``NmsDecoder``: the size filter is a step of the detection decode.
    """
    if function != "run":
        return None
    if "decoded_xyxy" in given:
        return NMS_DECODER_FUNCTION if "min_box_size" in params else UNPROJECT_BOXES_FUNCTION
    return UNPROJECT_POINTS_FUNCTION


@dataclass(frozen=True)
class SectionRunner:
    """The host run of the numeric cases of one section.

    ``functions`` maps the ``input.resize.method`` of the family to the default ``<file>::<function>``
    of ``vector-runs.yaml``. The key ``None`` applies to each method. ``run(host, function, params,
    input)`` returns the result of one case, in the form of its ``expect``. ``route(function, params,
    input)`` returns the host function that runs one case. When ``route`` is ``None`` or returns
    ``None`` (a case that the host cannot express), the case belongs to the default function.
    """

    functions: Mapping[str | None, str]
    run: Callable[[HostFunctions, str, Mapping[str, Any], Mapping[str, Any]], dict]
    route: Route | None = None

    def function_for(self, method: str | None) -> str:
        return self.functions.get(method) or self.functions.get(None) or next(iter(self.functions.values()))

    def function_of(self, case: Mapping[str, Any], method: str | None) -> str:
        """Return the ``<file>::<function>`` that runs *case* for a family with the resize *method*."""
        if self.route is not None:
            chosen = self.route(str(case.get("function", "run")), case.get("params") or {}, case.get("input") or {})
            if chosen:
                return chosen
        return self.function_for(method)


SECTION_RUNNERS: dict[str, SectionRunner] = {
    "pre.resize.letterbox": SectionRunner({None: LETTERBOX_FUNCTION}, letterbox_case, letterbox_route),
    "pre.resize.affine_crop": SectionRunner({None: AFFINE_GEOMETRY_FUNCTION}, affine_case, affine_route),
    "pre.normalize": SectionRunner({None: NORMALIZER_FUNCTION}, normalize_case),
    "post.object.selection.nms": SectionRunner({None: NMS_DECODER_FUNCTION}, nms_case),
    "post.unprojection": SectionRunner({None: UNPROJECT_POINTS_FUNCTION}, unprojection_case, unprojection_route),
    "post.keypoint.decode.simcc": SectionRunner({None: SIMCC_FUNCTION}, simcc_case),
    "post.keypoint.score_map": SectionRunner({None: SCORE_MAP_FUNCTION}, score_map_case),
}
"""The sections that have host code. The key is the section ID (the name of the vector file)."""


# --- the modes that the model uses ----------------------------------------------------------------

NOT_USED = "not used"
"""The case value of ``vector-runs.yaml`` for a case of a mode that the model does not use."""

_MISSING = object()

MODE_SOURCES: dict[str, tuple[str, ...]] = {
    "resize.method": ("input", "resize", "method"),
    "resize.pad_position": ("input", "resize", "pad_position"),
    "resize.rounding": ("input", "resize", "rounding"),
    "resize.maintain_aspect_ratio": ("input", "resize", "crop_policy", "maintain_aspect_ratio"),
    "resize.compute_dtype": ("input", "resize", "compute_dtype"),
    "color_format": ("input", "color_format"),
    "normalization": ("input", "normalization"),
    "normalization_by_precision": ("input", "normalization_by_precision"),
    "dtype": ("input", "dtype"),
    "box_format": ("object", "decode", "box_format"),
    "box_space": ("object", "decode", "box_space"),
    "keep_classes": ("object", "decode", "keep_classes"),
    "clamp_boxes": ("object", "decode", "clamp_boxes"),
    "class_agnostic": ("object", "decode", "nms", "class_agnostic"),
    "score_field": ("object", "decode", "score_field"),
    "class_field": ("object", "decode", "class_field"),
}
"""The sidecar path of each mode key. The tool also reads the same path in each ``sizes.<size>`` block."""

MODE_DEFAULTS: dict[str, Any] = {"resize.compute_dtype": "uint8", "clamp_boxes": True}
"""The spec default of a mode key that the sidecar can omit (``pre/interpolation.md`` and
``post/object/decode.md``, Fields)."""

PRESENCE_MODES = frozenset({"normalization_by_precision", "score_field", "class_field", "keep_classes"})
"""The optional keys whose presence is the mode. A sidecar that omits the key does not use the mode."""

SECTION_MODES: dict[str, dict[str, str]] = {
    "pre.resize.letterbox": {"pad_position": "resize.pad_position", "rounding": "resize.rounding"},
    "pre.resize.affine_crop": {"maintain_aspect_ratio": "resize.maintain_aspect_ratio"},
    "pre.normalize": {
        "normalization": "normalization", "normalization_by_precision": "normalization_by_precision",
        "color_format": "color_format", "dtype": "dtype", "precision": "precision",
        "resize.compute_dtype": "resize.compute_dtype",
    },
    "post.object.selection.nms": {
        "class_agnostic": "class_agnostic", "keep_classes": "keep_classes", "box_format": "box_format",
        "score_field": "score_field", "class_field": "class_field", "resize.method": "resize.method",
        "resize.pad_position": "resize.pad_position", "resize.rounding": "resize.rounding",
    },
    "post.unprojection": {
        "scale": "box_space", "clamp_boxes": "clamp_boxes", "resize.method": "resize.method",
        "resize.pad_position": "resize.pad_position", "resize.rounding": "resize.rounding",
        "resize.maintain_aspect_ratio": "resize.maintain_aspect_ratio",
    },
}
"""The mode parameters of the cases of each section: the case parameter path and its mode key.

``hand-over.md`` (Payload): run each numeric case of each mode that the model uses, for example a
method or a parameter value. A mode parameter has an enum or a bool value. A number, for example a
threshold or a target size, is case data and not a mode."""


def _lookup(block: Any, path: Sequence[str]) -> Any:
    for key in path:
        if not isinstance(block, Mapping) or key not in block:
            return _MISSING
        block = block[key]
    return block


def _mode_values(key: str, value: Any) -> frozenset | None:
    """Return the mode values of one sidecar or case value, or None when the value is not a mode value.

    A presence key gives True. A ``custom`` normalization gives its ``mode``. A mapping of a value
    for each precision (``input.dtype``) gives each value.
    """
    if key in PRESENCE_MODES:
        return frozenset({True})
    if isinstance(value, Mapping):
        items = [value["mode"]] if "mode" in value else list(value.values())
    else:
        items = [value]
    if not all(isinstance(item, (str, bool)) for item in items):
        return None
    return frozenset(items)


def family_modes(document: Mapping[str, Any]) -> dict[str, frozenset]:
    """Return the values of each mode key that the sidecar *document* uses.

    A key with no value in the document gets its spec default (:data:`MODE_DEFAULTS`), or False for a
    presence key (:data:`PRESENCE_MODES`). Each other key with no value is left out: the tool does not
    know it, so each case value of that key counts as used. ``precision`` gives each precision of
    ``sizes.<size>.onnx.precision_artifacts``.
    """
    sizes = [size for size in (document.get("sizes") or {}).values() if isinstance(size, Mapping)]
    modes: dict[str, frozenset] = {}
    for key, path in MODE_SOURCES.items():
        found = [value for value in (_lookup(block, path) for block in (document, *sizes)) if value is not _MISSING]
        values = [_mode_values(key, value) for value in found]
        if found and all(item is not None for item in values):
            modes[key] = frozenset().union(*values)
        elif not found and key in PRESENCE_MODES:
            modes[key] = frozenset({False})
        elif not found and key in MODE_DEFAULTS:
            modes[key] = frozenset({MODE_DEFAULTS[key]})
    precisions = {precision for size in sizes for precision in (size.get("onnx") or {}).get("precision_artifacts") or {}}
    if precisions:
        modes["precision"] = frozenset(precisions)
    return modes


def _show(key: str, value: Any) -> str:
    if key in PRESENCE_MODES:
        return "present" if value else "absent"
    return value if isinstance(value, str) else json.dumps(value)


def unused_modes(section: str, case: Mapping[str, Any], modes: Mapping[str, frozenset] | None) -> list[str]:
    """Return each mode of *case* that the model does not use, as ``<param> <value> (model: <values>)``.

    An empty list means that the model uses the case. Without *modes*, each case counts as used.
    """
    if modes is None:
        return []
    params = case.get("params") or {}
    unused = []
    for param, key in SECTION_MODES.get(section, {}).items():
        value = _lookup(params, param.split("."))
        if value is _MISSING or key not in modes:
            continue
        values = _mode_values(key, value)
        if values is not None and not values <= modes[key]:
            shown = ", ".join(sorted(_show(key, item) for item in modes[key]))
            unused.append(f"{param} {', '.join(sorted(_show(key, item) for item in values))} (model: {shown})")
    return unused


def model_modes(adapter: Any, exports_root: Path) -> tuple[dict[str, frozenset] | None, str | None]:
    """Return ``(modes, None)`` from the family block of the adapter, or ``(None, reason)``.

    The family block is the content of the draft sidecar (``adapter.sidecar`` of the batch 3 artifacts).
    It needs no batch-conversion verdict.
    """
    try:
        family_dir = Path(adapter.family_dir(Path(exports_root)))
        artifacts = sidecar_module.discover_artifacts(adapter, family_dir, batch=sidecar_module.PUBLISHED_BATCH)
        if not artifacts:
            return None, f"no valid artifacts of batch {sidecar_module.PUBLISHED_BATCH}"
        return family_modes(adapter.sidecar(artifacts)), None
    except (ValueError, KeyError, OSError) as exc:
        return None, f"{type(exc).__name__}: {exc}"


def run_case(runner: SectionRunner, host: HostFunctions, case: Mapping[str, Any], tolerance: float) -> tuple[bool, str]:
    """Return ``(passed, detail)`` of one numeric case. A case that the host cannot express fails."""
    try:
        computed = plain(runner.run(host, str(case.get("function", "run")), case.get("params") or {},
                                    case.get("input") or {}))
    except CannotExpress as exc:
        return False, f"cannot express: {exc}"
    except Exception as exc:  # A refusal of the host function is a failed case.
        return False, f"{type(exc).__name__}: {exc}"
    if agrees(case["expect"], computed, case, tolerance):
        return True, "pass"
    return False, f"got {json.dumps(computed)}"


@dataclass
class VectorRuns:
    """The ``runs`` of ``vector-runs.yaml``, the failed cases and the sections that the tool did not run."""

    runs: list[dict[str, Any]] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)
    not_run: list[str] = field(default_factory=list)
    not_used: list[str] = field(default_factory=list)


def run_vectors(
    sections: Sequence[str],
    *,
    spec_root: Path,
    resize_method: str | None,
    runners: Mapping[str, SectionRunner] | None = None,
    host: HostFunctions | None = None,
    modes: Mapping[str, frozenset] | None = None,
    vector_files: Mapping[str, Path] | None = None,
) -> VectorRuns:
    """Run each numeric case of each mode that the model uses through the host functions.

    A section without a vector file gets ``no vectors``. A section with a vector file but with no
    numeric case also gets ``no vectors``, and :attr:`VectorRuns.not_run` tells why. A section with
    numeric cases but with no host runner gets no run: :attr:`VectorRuns.not_run` tells why. Each
    other section gets one run for each host function of its cases
    (:meth:`SectionRunner.function_of`), in the order of the first case of each function. A run has
    only the cases of its function, so ``function`` is the true provenance of each case.

    A case of a mode that the model does not use (:func:`unused_modes` with *modes*) does not run. Its
    value is ``not used``, and :attr:`VectorRuns.not_used` tells why. Without *modes*, each case runs.
    A run is ``pass`` when each other case passes, else ``fail`` (``hand-over.md``, Payload).
    ``vectors_sha256`` is the SHA-256 of the vector file of *spec_root* that ran. It is the same in
    each run of a section. *vector_files* maps a section to a vector file outside *spec_root*, for
    example the vector file of a proposal bundle that is not landed yet. :attr:`VectorRuns.not_run`
    names each such file.
    """
    runners = SECTION_RUNNERS if runners is None else runners
    host = host or HostFunctions()
    result = VectorRuns()
    for section in sections:
        path = Path(spec_root) / VECTORS_RELATIVE / f"{section}.yaml"
        if vector_files and section in vector_files:
            path = Path(vector_files[section])
            result.not_run.append(f"{section}: the vector file is {path.as_posix()}, not the file of the spec "
                                  "checkout")
        if not path.is_file():
            result.runs.append({"section": section, "function": NO_FUNCTION, "vectors_sha256": None,
                                "cases": None, "result": "no vectors"})
            continue
        raw = path.read_bytes()
        data = yaml.safe_load(raw.decode("utf-8")) or {}
        cases = [case for case in data.get("cases") or [] if isinstance(case, Mapping) and is_host_case(case)]
        runner = runners.get(section)
        if not cases:
            # phase-1-intake.md records a result for each section. The skellytracker session asked for
            # this form for a file with validator cases only (2026-11-09).
            result.runs.append({"section": section, "function": NO_FUNCTION, "vectors_sha256": None,
                                "cases": None, "result": "no vectors"})
            result.not_run.append(f"{section}: the vector file has no numeric case (each case is a validator "
                                  "case), so the run is recorded as no vectors")
            continue
        if runner is None:
            result.not_run.append(f"{section}: the vector file has {len(cases)} numeric cases, but no host "
                                  "function runs them, so no run is recorded")
            continue
        tolerance = float(data.get("tolerance", 0.0))
        by_function: dict[str, dict[str, str]] = {}
        for case in cases:
            function = runner.function_of(case, resize_method)
            unused = unused_modes(section, case, modes)
            if unused:
                by_function.setdefault(function, {})[str(case["id"])] = NOT_USED
                result.not_used.append(f"{section} {case['id']}: {'; '.join(unused)}")
                continue
            passed, detail = run_case(runner, host, case, tolerance)
            by_function.setdefault(function, {})[str(case["id"])] = "pass" if passed else "fail"
            if not passed:
                result.failures.append(f"{section} {case['id']}: {detail} (run: {function})")
        digest = hashlib.sha256(raw).hexdigest()
        for function, outcomes in by_function.items():
            result.runs.append({
                "section": section,
                "function": function,
                "vectors_sha256": digest,
                "cases": outcomes,
                "result": "fail" if "fail" in outcomes.values() else "pass",
            })
    return result


def vector_runs_text(runs: Sequence[Mapping[str, Any]], commit: str | None) -> str:
    """Return ``vector-runs.yaml`` in the form of ``hand-over.md`` (Payload)."""
    document = {"exporter": EXPORTER_REPO, "commit": commit or NO_GIT, "runs": [dict(run) for run in runs]}
    return yaml.safe_dump(document, sort_keys=False, allow_unicode=True, width=120)


# --- the family run -------------------------------------------------------------------------------


@dataclass
class FamilyHandover:
    """The result of the tool for one family."""

    model_id: str
    folder: Path
    lines: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    draft: Path | None = None


def _repo_path(path: Path, repo_root: Path) -> str:
    """Return *path* relative to the repository root when it is inside, else the file name only."""
    try:
        return Path(path).resolve().relative_to(Path(repo_root).resolve()).as_posix()
    except ValueError:
        return Path(path).name


def handover_family(
    adapter: Any,
    *,
    exports_root: Path,
    images: Sequence[InputImage] | None,
    images_error: str | None = None,
    handover_root: Path | None = None,
    repo_root: Path = REPO_ROOT,
    spec_root: Path = SPEC_ROOT_DEFAULT,
    run: Runner = subprocess.run,
    vector_files: Mapping[str, Path] | None = None,
) -> FamilyHandover:
    """Do the five steps for one family with a sidecar spec 2.0.0 writer. Never run ``pack``."""
    model_id = model_id_of(adapter)
    root = Path(handover_root) if handover_root is not None else sidecar_module.HANDOVER_ROOT
    folder = sidecar_module.handover_dir(model_id, root)
    result = FamilyHandover(model_id, folder)
    note, fail = result.lines.append, result.errors.append
    payload = folder / "payload"
    batch_dir = payload / "batch"
    fields_path = folder / FIELDS_FILE
    exports_root = Path(exports_root)
    # The evidence of an earlier run does not agree with this run: remove it before each step.
    clear_batch_outputs(batch_dir)

    # Step 1: the fields file.
    sections = sidecar_sections(adapter)
    artifacts = verification_artifacts(adapter, exports_root)
    if not artifacts:
        raise HandoverError(f"{model_id}: no valid artifact of the verification batches 1, 2, 3 and 6 in "
                            f"{_repo_path(adapter.family_dir(exports_root), repo_root)}")
    external = external_entries(artifacts, spec_root)
    missing = missing_verification_batches(external)
    source_commit, spec_commit = git_head(repo_root, run), git_head(spec_root, run)
    reason = "missing-verification-batch" if missing else None
    fields = fields_document(model_id=model_id, sections=sections, external=external, source_commit=source_commit,
                             spec_commit=spec_commit, batch_conversion_reason=reason)
    _write_json(fields_path, fields)
    sizes = list(dict.fromkeys(item["size"] for item in external))
    note(f"fields: {_repo_path(fields_path, repo_root)} ({len(external)} external files, sizes {', '.join(sizes)})")
    if missing:
        note(f"fields: the verification batches are not complete: {', '.join(missing)}")
    absent = [str(identity.size_key) for identity in adapter.identities() if str(identity.size_key) not in sizes]
    if absent:
        note(f"fields: no valid artifact for the sizes {', '.join(absent)}")
    if source_commit is None:
        fail(f"source_commit: the repository has no readable HEAD, so the fields give {NO_GIT!r}")
    if spec_commit is None:
        fail("spec_commit: the skellytracker checkout has no readable HEAD")

    # Step 2: input B.
    inputs_ready = False
    if images is None:
        fail(f"input B: {images_error or 'no COCO images'}")
    else:
        try:
            written = write_input_b(adapter, artifacts, batch_dir / "inputs", images)
            ids = ", ".join(str(item.image_id) for item in images)
            note(f"input B: {len(written)} files in {_repo_path(batch_dir / 'inputs', repo_root)} "
                 f"(COCO image ids {ids})")
            inputs_ready = True
        except (HandoverError, ValueError, OSError) as exc:
            fail(f"input B: {exc}")

    # Step 3: the batch-conversion check.
    batch_complete = False
    if inputs_ready:
        command = batch_command(fields_path, batch_dir, repo_root=repo_root, spec_root=spec_root)
        note("batch: " + " ".join(command))
        try:
            completed = run(command, cwd=str(repo_root), capture_output=True, text=True, check=False)
            output = [line for line in (completed.stdout or "").splitlines() if line.strip()]
            result.lines.extend(f"batch: {line}" for line in output)
            if completed.returncode != 0:
                error = [line for line in (completed.stderr or "").splitlines() if line.strip()][-5:]
                fail(f"batch: exit code {completed.returncode}" + (": " + " | ".join(error) if error else ""))
            else:
                batch_complete = True
        except OSError as exc:
            fail(f"batch: the command did not start: {exc}")
    else:
        note("batch: not run, because input B is not complete")
    if batch_complete:
        report = read_batch_report(batch_dir)
        if report.get("batch_conversion") == "to run" and report.get("batch_conversion_reason") in BATCH_REASONS:
            fields["batch_conversion_reason"] = report["batch_conversion_reason"]
            _write_json(fields_path, fields)
        verdict, detail = sidecar_module.batch_conversion_verdict(model_id, handover_root=root)
    else:
        # A stopped check can leave part of its files. Only a complete check of this run gives a verdict.
        clear_batch_outputs(batch_dir, inputs=False)
        verdict = BATCH_NOT_COMPLETE
        detail = "the batch check of this run did not complete, so the tool reads no verdict"
    note(f"batch: verdict {verdict}: {detail}")
    note("fields: verdict pending and batch_conversion 'to run': set both in the intake before pack")

    # Step 4: the vector runs.
    method = next((adapter.onnx_input(identity)["resize"].get("method") for identity in adapter.identities()), None)
    modes, modes_error = model_modes(adapter, exports_root)
    if modes is None:
        fail(f"vector runs: the tool cannot read the modes of the family block ({modes_error}), so each case "
             "runs and no case is 'not used'")
    vectors = run_vectors(sections, spec_root=spec_root, resize_method=method, modes=modes,
                          vector_files=vector_files)
    runs_path = atomic_write_text(payload / "vector-runs.yaml", vector_runs_text(vectors.runs, source_commit))
    note(f"vector runs: {_repo_path(runs_path, repo_root)}: " + ", ".join(
        f"{run_['section']} {run_['result']}" if run_["function"] == NO_FUNCTION
        else f"{run_['section']} ({run_['function'].rpartition('::')[2]}) {run_['result']}"
        for run_ in vectors.runs))
    result.lines.extend(f"vector runs: fail: {item}" for item in vectors.failures)
    result.lines.extend(f"vector runs: not run: {item}" for item in vectors.not_run)
    result.lines.extend(f"vector runs: not used: {item}" for item in vectors.not_used)

    # Step 5: the draft sidecar.
    layout = Path(adapter.family_dir(exports_root)).resolve().relative_to(exports_root.resolve())
    draft = folder / "sidecar" / layout / adapter.sidecar_filename()
    try:
        text, reason_text = sidecar_module.render_family_sidecar(
            adapter, exports_root, batch_conversion=verdict == sidecar_module.CONVERTS)
    except ValueError as exc:  # SidecarError is a ValueError.
        text, reason_text = None, str(exc)
    if text is None:
        if draft.is_file():
            draft.unlink()  # An old draft does not agree with this run.
        note(f"draft sidecar: not written: {reason_text}")
    else:
        result.draft = atomic_write_text(draft, text)
        note(f"draft sidecar: {_repo_path(draft, repo_root)}")
    note("pack: not run. Pack is a manual stop point (hand-over.md, Pack a version)")
    return result


def run_handover(
    adapters: Sequence[Any],
    *,
    exports_root: Path,
    coco_root: str | Path | None = None,
    handover_root: Path | None = None,
    repo_root: Path = REPO_ROOT,
    spec_root: Path = SPEC_ROOT_DEFAULT,
    run: Runner = subprocess.run,
    out: Callable[[str], None] = print,
    vector_files: Mapping[str, Path] | None = None,
) -> int:
    """Write the hand-over folder of each adapter with ``capabilities["sidecar_writer"]`` True.

    Return 0 when each family completes each step, 1 when a step fails for a family, and 2 when no
    adapter has a 2.0.0 sidecar writer. A draft that the tool cannot render is not a failure: the
    summary gives the reason. The tool prints each summary line and writes it to ``summary.txt``.
    """
    eligible = []
    for adapter in adapters:
        if bool((getattr(adapter, "capabilities", None) or {}).get("sidecar_writer", False)):
            eligible.append(adapter)
        else:
            out(f"{adapter.family}: no hand-over: capabilities['sidecar_writer'] is False (a draft sidecar writer)")
    if not eligible:
        out("error: no selected family has a sidecar spec 2.0.0 writer")
        return 2
    images: list[InputImage] | None = None
    images_error: str | None = None
    try:
        dataset = ensure_validation_dataset(coco_root, require_full_split=False)
        images = select_images(dataset.annotation_file, dataset.images_dir)
    except (RuntimeError, OSError, ValueError) as exc:
        images_error = str(exc).splitlines()[0]
    status = 0
    for adapter in eligible:
        try:
            family = handover_family(adapter, exports_root=Path(exports_root), images=images,
                                     images_error=images_error, handover_root=handover_root, repo_root=repo_root,
                                     spec_root=spec_root, run=run, vector_files=vector_files)
        except (HandoverError, OSError, ValueError) as exc:
            out(f"{adapter.family}: error: {exc}")
            status = 1
            continue
        lines = [f"{family.model_id}: {line}" for line in family.lines]
        lines += [f"{family.model_id}: error: {line}" for line in family.errors]
        for line in lines:
            out(line)
        atomic_write_text(family.folder / SUMMARY_FILE, "\n".join(lines) + "\n")
        if family.errors:
            status = 1
    return status


__all__ = [
    "BATCH_NOT_COMPLETE",
    "BATCH_OUTPUTS",
    "BATCH_REASONS",
    "EXPORTER_REPO",
    "MODE_DEFAULTS",
    "MODE_SOURCES",
    "NOT_USED",
    "PRESENCE_MODES",
    "SECTION_MODES",
    "SECTION_RUNNERS",
    "SPEC_ROOT_DEFAULT",
    "CannotExpress",
    "FamilyHandover",
    "HandoverError",
    "HostFunctions",
    "InputImage",
    "SectionRunner",
    "VectorRuns",
    "agrees",
    "batch_command",
    "clear_batch_outputs",
    "external_entries",
    "external_path",
    "family_modes",
    "fields_document",
    "git_head",
    "graph_input",
    "handover_family",
    "input_b",
    "is_host_case",
    "missing_verification_batches",
    "model_id_of",
    "model_modes",
    "plain",
    "preprocess_image",
    "read_batch_report",
    "run_case",
    "run_handover",
    "run_vectors",
    "select_images",
    "sidecar_sections",
    "unused_modes",
    "vector_runs_text",
    "verification_artifacts",
    "write_input_b",
]
