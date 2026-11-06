"""Reference swap of the ``yolox-person`` parity check (reference implementation step 3).

This file uses ASD-STE100 Simplified Technical English.

Purpose. The skellytracker workflow ``specs/model-sidecar/model-addition-workflow/reference-implementations.md``,
"The step", step 3, says: "Run the functions in place of your host code in your parity check. Record
that the result does not change." This script does that step for the reference modules of the
``model-yolox-person@openmmlab-exporter`` bundle. It does not change the parity check.

The parity check is ``decisions/scripts/yolox_person_parity.py`` (with
``yolox_person_parity_worker.py``). This script imports it unchanged. In memory only, it replaces
the host functions that the parity script calls for the sidecar path:

- ``onnx_runtime.preprocess.letterbox``: an adapter over ``pre_resize_letterbox.letterbox``, with
  the flag of ``pre_resize_interpolation.interpolation_flag`` and the cast of
  ``pre_resize_interpolation.to_compute_dtype``.
- ``onnx_runtime.preprocess.make_normalizer``: an adapter over ``pre_normalize.normalize``.
- ``onnx_runtime.decode_nms.NmsDecoder``: an adapter over ``post_det_selection_nms.decode_image``.
  That function calls ``post_det_decode`` and ``post_unprojection``, and ``post_unprojection`` calls
  ``pre_resize_letterbox``. Thus the adapter also replaces the host unprojection
  (``onnx_runtime/unprojection.py``), which only ``NmsDecoder`` calls in the parity script.

These parts do not change: the ONNX Runtime session of each model file (``create_session`` and the
TF32-off session), the upstream data of the container worker, the host image decode (data only),
``round_size`` in ``letterbox_branches`` (the G2 coverage classes; it is not on the sidecar path),
the gates, the controls and the results file of the parity script. The script does not swap
``onnx_runtime.preprocess.round_size``. The host letterbox of the shadow comparison reads
``round_size`` from the same module, so a swap would also change the shadow. The shadow compares the
letterbox geometry of each call (``meta_equal``), and this geometry includes the result of
``round_size``.

Input. The script does not run the container. It copies the inputs of an earlier parity run
(``--baseline``, default the ``parity-18320f4`` folder of the bundle: ``images/``, ``images.json``,
``job.json`` and ``worker/``) into a new folder (``--out``). It then runs the ``run`` step of the
parity script in that folder. It never writes into the baseline folder. The folder ``--out`` must
be empty or must not exist.

Shadow comparison. Each adapter also calls the saved host function on the same input. The adapter
gives only the reference result to the parity script. The host result is used only for the record.
The script reads the local names of the caller frames (``run_host`` and ``decode_one`` of the parity
script) to label each decode call with its size, precision, image and row source. It does not change
these names.

API conversions. The adapters convert these differences between the host API and the reference API:

- Letterbox. The host gets ``target_hw`` as an argument. The reference reads
  ``params["target_size"]``, so the adapter sets it from ``target_hw``. The host gives defaults for
  missing keys of the resize block. The reference has no default for ``rounding`` and
  ``pad_position``. The adapter adds no default (the sidecar block has all keys). The reference
  returns ``{n_w, n_h, left, top}``. The adapter returns the host tuple
  ``(left, top, new_w, new_h, src_w, src_h)`` with the field names of ``LetterboxMeta``.
- Normalization. The host returns a function from a BGR canvas to a CHW float32 tensor. The
  reference returns the values in HWC order. The adapter transposes to CHW and casts to
  ``float32`` with ``cast_to_input_dtype``. The reference does the arithmetic in float64. The host
  does it in float32. For ``normalization: none`` (the sidecar value) the two are equal. The host
  names ``imagenet_bgr`` and ``imagenet_rgb`` are not spec modes. Only the controls use them. The
  adapter maps them to the mode ``imagenet`` with ``color_format`` ``bgr`` or ``rgb``. For these, the
  values can differ by a few float32 steps.
- Decode. The host decodes a batch. The reference decodes one image, so the adapter loops over the
  batch. The host gets the letterbox geometry as a 6-tuple. The reference gets the ``input.resize``
  block and the source size, and calculates the geometry again. The adapter finds the
  ``target_size`` of a sidecar size and the ``pad_position`` (``top_left`` or ``center``) whose
  geometry is equal to the tuple. It stops with an error when no block gives the tuple. The
  reference computes in float64. The adapter casts the boxes to float32 (round to nearest) and the
  scores to float32 (exact, because the scores are float32 values). The host filters at
  ``max(nms.score_threshold, confidence threshold)`` before the NMS. The reference applies the
  confidence threshold last. The parity script recovers the anchor of each row from
  ``decoder.session.run``. The adapter gives a session object that returns the rows of the
  reference decode in the form of the host decode graph (``selected``, ``det_boxes``,
  ``det_scores``). The provider argument has no effect: the reference is NumPy.
- Thresholds. The host runs ONNX ``NonMaxSuppression`` in float32: ``score > float32(threshold)``
  and a float32 IoU against ``float32(iou_threshold)``. The reference compares the exact values in
  float64. A difference is possible only at a boundary: a score at ``float32(threshold)``, or an IoU
  within float32 noise of ``iou_threshold``. The record counts each such case and gives each row
  that only one side keeps, with its score and its nearest IoU to the threshold. The record does
  not hide a difference.

Comparison with the baseline. The script compares the results file of the swap run with the
results file of the baseline. The boolean leaves of ``summary`` (the gates and the controls) must
have the same values. The gate data (``sizes``, ``G2``, ``G6``, ``summary``, ``host_decode``) must
also be equal, with one exception: a ``max_box_diff_px`` value can change, because the reference
boxes are rounded from float64 and the host boxes come from float32. The gates of the parity script
alone do not find an interpolation fault. G1 accepts a difference in the resized region at equal
sizes as "cv2.resize of two OpenCV builds", and G5a then explains the row differences. Thus the
script also requires the G1 data (``summary/G1_max_abs_diff`` and ``sizes/*/G1``) to be equal, and
each sidecar letterbox call to be equal to the host bit for bit.

Sizes. With ``--sizes``, the comparison uses only the sizes of the run. The aggregate leaves
(``summary/G2``, ``summary/G6``, ``summary/gates_pass``, ``summary/controls_all_fail``,
``summary/all_pass``), the letterbox part of ``G2`` and ``G6/pass`` and ``G6/run_files_ok`` depend on
all sizes. For a subset run, the record gives them as not comparable. A subset run is a check of
the subset only. The record of step 3 must come from a run with all sizes.

Outputs in ``--out``: the inputs copied from the baseline, ``yolox_person_parity_results.json``
(written by the parity script) and ``yolox_person_reference_swap_results.json``. The swap results
hold the SHA-256 of each reference module, the repository commit and the state of each file
(tracked, ignored, changed, and equal or not equal to the file at the baseline commit), the API
conversions, the comparison with the baseline results and the shadow comparison (for each image:
rows, boxes, scores and classes; the maximum absolute difference and the count of rows that differ).
The baseline results file holds only the row count of each image, not the boxes, the scores or the
classes. Thus the shadow compares the boxes, the scores and the classes with the host functions,
which run again in the same process on the copied baseline inputs. The record shows that these host
functions are equal to the baseline commit.
The results hold paths relative to the repository or with a placeholder. They hold no absolute path.

usage::

    uv run python decisions/scripts/yolox_person_reference_swap.py --out <new folder>

A quick check of a subset (not the record of step 3)::

    uv run python decisions/scripts/yolox_person_reference_swap.py --out <new folder> --sizes n t

Use ``--repo`` only to run a copy of this file that is not in ``decisions/scripts/`` of the
repository.
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True  # no __pycache__ in the reference folder or in decisions/scripts

import argparse
import hashlib
import json
import shutil
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
DEFAULT_REPO = Path(__file__).resolve().parents[2]
BUNDLE_PARTS = ("plans", "handover", "model-yolox-person@openmmlab-exporter")
BASELINE_NAME = "parity-18320f4"
REFERENCE_MODULES = (
    "pre_resize_letterbox",
    "pre_resize_interpolation",
    "pre_normalize",
    "post_det_decode",
    "post_det_selection_nms",
    "post_unprojection",
)
COPIED_INPUTS = ("images", "images.json", "job.json", "worker")
SWAP_RESULTS = "yolox_person_reference_swap_results.json"
HOST_FILES = (
    "onnx_runtime/preprocess.py",
    "onnx_runtime/decode_nms.py",
    "onnx_runtime/unprojection.py",
    "onnx_runtime/session.py",
    "onnx_runtime/providers.py",
    "yolox_person/identity.py",
    "uv.lock",
)
SPACING_FACTOR = 4
"""The parity box tolerance (``ULP_FACTOR`` of the parity script), for the record only."""

API_CONVERSIONS: list[dict[str, str]] = [
    {"host": "onnx_runtime.preprocess.letterbox(image, target_hw, resize)",
     "reference": "pre_resize_letterbox.letterbox(image, params, interpolation)",
     "conversion": "params = resize block with target_size = target_hw; interpolation = "
                   "pre_resize_interpolation.interpolation_flag(resize); image cast by "
                   "pre_resize_interpolation.to_compute_dtype(image, resize); geometry {n_w, n_h, left, top} -> "
                   "(left, top, new_w, new_h, src_w, src_h); no default for rounding or pad_position (the "
                   "reference has none; the sidecar block has all keys)"},
    {"host": "onnx_runtime.preprocess.make_normalizer(normalization, color_format) -> f(canvas) CHW float32",
     "reference": "pre_normalize.normalize(pixels_bgr, normalization, color_format, dtype=...) -> (mode, HWC)",
     "conversion": "HWC -> CHW (transpose 2, 0, 1), cast float32 by cast_to_input_dtype; host names "
                   "imagenet_bgr / imagenet_rgb (controls only) -> mode imagenet with color_format bgr / rgb; "
                   "reference arithmetic float64, host float32 (equal for mode none)"},
    {"host": "onnx_runtime.decode_nms.NmsDecoder(decode, score_rank, confidence_threshold, provider)(boxes, "
             "scores, metas)",
     "reference": "post_det_selection_nms.decode_image(boxes, scores, None, decode, input_size, resize, source, "
                  "confidence_threshold)",
     "conversion": "loop over the batch; 6-tuple meta -> resize block (the sidecar target_size and the "
                   "pad_position whose geometry equals the meta) and source {src_w, src_h}; float64 result -> "
                   "boxes float32 (round to nearest), scores float32 (exact), classes int64; the confidence "
                   "threshold is the last step (host: max(score_threshold, confidence) before the NMS); "
                   "decoder.session.run gives the reference rows as (selected, det_boxes, det_scores); "
                   "provider ignored (NumPy)"},
    {"host": "ONNX NonMaxSuppression in float32 (score > float32(t), float32 IoU > float32(iou_threshold))",
     "reference": "float64 comparisons of the exact values",
     "conversion": "none possible; a difference is allowed only at a score or IoU boundary and is reported "
                   "(shadow.boundary and shadow.differences)"},
]
NOT_SWAPPED: list[dict[str, str]] = [
    {"name": "onnx_runtime.session.create_session and tf32_off_session", "reason": "the ONNX Runtime session"},
    {"name": "the container worker output (worker/)", "reason": "the upstream side"},
    {"name": "onnx_runtime.preprocess.load_image_bgr", "reason": "the host image decode is data, not the sidecar path"},
    {"name": "onnx_runtime.preprocess.round_size in letterbox_branches",
     "reason": "the G2 coverage classes; not on the sidecar path. Not swapped, because the host letterbox of "
               "the shadow reads round_size from the same module. shadow.letterbox meta_equal compares the "
               "geometry of each call, which includes the round_size result"},
]
SIZE_KEYED_SUMMARY = ("G1", "G1_max_abs_diff", "G1_controls_fail", "G4", "G4_threshold_equality",
                      "G4_controls_fail", "G5a", "G5c", "controls_fail")
"""The ``summary`` keys whose next path part starts with a size."""
GATE_DATA_TOP_KEYS = ("sizes", "G2", "G6", "summary", "host_decode")
ALLOWED_GATE_DATA_LEAF = "max_box_diff_px"
"""The only gate-data leaf that can change: the boxes of the reference are rounded from float64."""
ALLOWED_OTHER_PREFIXES = ("repo/",)
"""The non-gate leaves that can change in a rerun: the commit and the changes of the repository."""
SIDECAR_PATH_NOTE = (
    "rows_baseline_18320f4 and rows_swap are the row counts of the two parity results files. The baseline results "
    "file holds only the row count and the maximum box difference of each image, not the boxes, the scores or the "
    "classes. Thus rows_equal, scores_equal, classes_equal, rows_box_differ and box_max_* compare the reference "
    "result with the host functions (the host shadow), which ran again in this process on the copied baseline "
    "inputs. files.host_code shows whether these host files are equal to the files at the baseline commit. "
    "comparison.gate_data_differences_not_allowed covers sizes/*/precisions/*/G3 (the ONNX outputs on the upstream "
    "tensor), so an empty list shows that the model outputs are equal to the baseline.")
INTERPOLATION_NOTE = (
    "The parity gates alone do not find an interpolation fault: G1 accepts a difference in the resized region at "
    "equal sizes as 'cv2.resize of two OpenCV builds', and G5a then explains the row differences. Thus the verdict "
    "also requires equal G1 data and gate data (only max_box_diff_px can change) and a bit-equal sidecar letterbox.")


def log(message: str) -> None:
    print(message, flush=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def tree_hashes(root: Path) -> dict[str, str]:
    """The SHA-256 of each file below ``root`` (or of ``root`` itself), by relative POSIX path."""
    if root.is_file():
        return {root.name: sha256_file(root)}
    return {path.relative_to(root.parent).as_posix(): sha256_file(path)
            for path in sorted(root.rglob("*")) if path.is_file()}


# ---------------------------------------------------------------------------
# Adapters over the reference modules
# ---------------------------------------------------------------------------


class SwapMeta(NamedTuple):
    """The letterbox geometry in the field order of the host ``LetterboxMeta``."""

    left: int
    top: int
    new_w: int
    new_h: int
    src_w: int
    src_h: int


class Swap:
    """The reference modules, the saved host functions and the shadow record of one run."""

    def __init__(self, reference_dir: Path, sidecar: Mapping[str, Any], size_resize: Any) -> None:
        if str(reference_dir) not in sys.path:
            sys.path.insert(0, str(reference_dir))
        import importlib

        self.modules = {name: importlib.import_module(name) for name in REFERENCE_MODULES}
        for name, module in self.modules.items():
            if Path(module.__file__).resolve().parent != reference_dir.resolve():
                raise SystemExit(f"the module {name} does not come from the reference folder")
        import onnx_runtime.decode_nms as host_decode
        import onnx_runtime.preprocess as host_pre

        self.host_pre = host_pre
        self.host_decode = host_decode
        self.host_letterbox = host_pre.letterbox
        self.host_make_normalizer = host_pre.make_normalizer
        self.host_nms_decoder = host_decode.NmsDecoder
        self.sidecar = sidecar
        # The candidate resize blocks for the meta -> resize conversion: one for each sidecar size.
        blocks: dict[tuple[int, int], dict[str, Any]] = {}
        for size in sidecar["sizes"]:
            block = dict(size_resize(sidecar, size))
            blocks.setdefault(tuple(int(v) for v in block["target_size"]), block)
        self.resize_blocks = list(blocks.values())
        self.parity_run_host_code = None
        self.letterbox_calls: dict[str, dict[str, Any]] = {}
        self.normalizer_calls: dict[str, dict[str, Any]] = {}
        self.decode_groups: dict[str, dict[str, Any]] = {}
        self.differences: list[dict[str, Any]] = []
        self.boundary = {"score_compare_differs": 0, "score_compare_differs_calls": 0}
        self.meta_conversions = {"calls": 0, "ambiguous_same_geometry": 0, "pad_position": {}}
        self.session_cache = {"hits": 0, "misses": 0}

    # -- install / remove ------------------------------------------------------------------------

    def install(self) -> None:
        self.host_pre.letterbox = self.letterbox
        self.host_pre.make_normalizer = self.make_normalizer
        self.host_decode.NmsDecoder = self.decoder_class()

    def remove(self) -> None:
        self.host_pre.letterbox = self.host_letterbox
        self.host_pre.make_normalizer = self.host_make_normalizer
        self.host_decode.NmsDecoder = self.host_nms_decoder

    # -- letterbox ---------------------------------------------------------------------------------

    def letterbox(self, image: np.ndarray, target_hw: tuple[int, int],
                  resize: Mapping[str, Any] | None = None) -> tuple[np.ndarray, SwapMeta]:
        """Adapter: ``pre_resize_letterbox.letterbox`` with the host signature and result type."""
        lb = self.modules["pre_resize_letterbox"]
        interp = self.modules["pre_resize_interpolation"]
        block = dict(self.host_pre.DEFAULT_RESIZE if resize is None else resize)
        if block.get("method") != "letterbox":
            raise ValueError(f"unsupported resize method: {block.get('method')!r}")
        params = {**block, "target_size": [int(target_hw[0]), int(target_hw[1])]}
        source = interp.to_compute_dtype(image, block)
        canvas, geometry = lb.letterbox(source, params, interp.interpolation_flag(block))
        src_h, src_w = image.shape[:2]
        meta = SwapMeta(int(geometry["left"]), int(geometry["top"]), int(geometry["n_w"]), int(geometry["n_h"]),
                        int(src_w), int(src_h))
        # Shadow: the host letterbox on the same input.
        host_canvas, host_meta = self.host_letterbox(image, target_hw, resize)
        label = self.block_label(block, target_hw)
        record = self.letterbox_calls.setdefault(label, {"calls": 0, "canvas_equal": 0, "meta_equal": 0,
                                                         "max_abs_diff": 0})
        record["calls"] += 1
        record["canvas_equal"] += int(np.array_equal(canvas, host_canvas) and canvas.dtype == host_canvas.dtype)
        record["meta_equal"] += int(tuple(meta) == tuple(int(v) for v in host_meta))
        if canvas.shape == host_canvas.shape:
            diff = int(np.abs(canvas.astype(np.int32) - host_canvas.astype(np.int32)).max())
            record["max_abs_diff"] = max(record["max_abs_diff"], diff)
        return canvas, meta

    def block_label(self, block: Mapping[str, Any], target_hw: Sequence[int]) -> str:
        """``sidecar`` for the sidecar resize block of the target, else the keys that differ."""
        for candidate in self.resize_blocks:
            if [int(v) for v in candidate["target_size"]] == [int(v) for v in target_hw]:
                changed = sorted(k for k in set(candidate) | set(block)
                                 if k != "target_size" and candidate.get(k) != block.get(k))
                if not changed:
                    return "sidecar"
                return "control: " + ", ".join(f"{k}: {block.get(k)}" for k in changed)
        return "control: target_size not in the sidecar"

    # -- normalization -----------------------------------------------------------------------------

    def make_normalizer(self, normalization: Any = "imagenet_bgr", color_format: str = "bgr", *,
                        normalization_by_precision: Mapping[str, str] | None = None,
                        precision: str = "fp32", dtype: str = "float32") -> Any:
        """Adapter: ``pre_normalize.normalize`` with the host signature and a CHW float32 result."""
        norm = self.modules["pre_normalize"]
        mode, color = normalization, color_format
        if isinstance(normalization, str) and normalization in ("imagenet_bgr", "imagenet_rgb"):
            mode, color = "imagenet", normalization.split("_", 1)[1]  # host name -> spec mode
        host = self.host_make_normalizer(normalization, color_format,
                                         normalization_by_precision=normalization_by_precision,
                                         precision=precision, dtype=dtype)
        sidecar_input = self.sidecar["input"]
        label = ("sidecar" if (normalization, color_format) == (sidecar_input["normalization"],
                                                                 sidecar_input["color_format"])
                 else f"control: normalization {normalization}, color_format {color_format}")
        record = self.normalizer_calls.setdefault(label, {"calls": 0, "tensor_equal": 0, "max_abs_diff": 0.0,
                                                          "reference_mode": str(mode),
                                                          "reference_color_format": str(color)})

        def normalize(canvas_bgr: np.ndarray) -> np.ndarray:
            _, values = norm.normalize(canvas_bgr, mode, color,
                                       normalization_by_precision=normalization_by_precision,
                                       precision=precision, dtype=dtype)
            tensor = np.ascontiguousarray(values.transpose(2, 0, 1))
            host_tensor = host(canvas_bgr)
            record["calls"] += 1
            equal = tensor.dtype == host_tensor.dtype and np.array_equal(tensor, host_tensor)
            record["tensor_equal"] += int(equal)
            if tensor.shape == host_tensor.shape:
                diff = float(np.abs(tensor.astype(np.float64) - host_tensor.astype(np.float64)).max())
                record["max_abs_diff"] = max(record["max_abs_diff"], diff)
            return tensor

        return normalize

    # -- decode ------------------------------------------------------------------------------------

    def resize_for_meta(self, meta: Sequence[int]) -> tuple[dict[str, Any], dict[str, int]]:
        """Convert a host 6-tuple meta to the reference ``input.resize`` block and source."""
        lb = self.modules["pre_resize_letterbox"]
        left, top, new_w, new_h, src_w, src_h = (int(v) for v in meta)
        source = {"src_w": src_w, "src_h": src_h}
        matches = []
        for block in self.resize_blocks:
            positions = [block["pad_position"]] + [p for p in lb.PAD_POSITIONS if p != block["pad_position"]]
            for position in positions:
                params = {**block, "pad_position": position}
                geometry = lb.run(params, source)
                if (geometry["left"], geometry["top"], geometry["n_w"], geometry["n_h"]) == (left, top, new_w, new_h):
                    matches.append(params)
        if not matches:
            raise SystemExit(f"no sidecar resize block gives the meta {tuple(meta)}")
        self.meta_conversions["calls"] += 1
        self.meta_conversions["ambiguous_same_geometry"] += int(len(matches) > 1)
        position = matches[0]["pad_position"]
        self.meta_conversions["pad_position"][position] = self.meta_conversions["pad_position"].get(position, 0) + 1
        return matches[0], source

    def decoder_class(self) -> type:
        swap = self

        class ReferenceSession:
            """``decoder.session``: gives the reference rows in the output form of the host decode graph."""

            def __init__(self, decoder: Any) -> None:
                self.decoder = decoder

            def run(self, output_names: Any, feeds: Mapping[str, np.ndarray]) -> list[np.ndarray]:
                boxes, scores = feeds["boxes"], feeds["scores"]
                selected, det_boxes, det_scores = [], [], []
                for index in range(boxes.shape[0]):
                    key = _rows_key(boxes[index], scores[index])
                    found = self.decoder._cache.get(key)
                    if found is None:
                        swap.session_cache["misses"] += 1
                        found = self.decoder._reference(boxes[index], scores[index], None)
                    else:
                        swap.session_cache["hits"] += 1
                    rows = found["rows"]
                    selected.append(np.stack([np.full(rows.size, index, np.int64), np.zeros(rows.size, np.int64),
                                              rows.astype(np.int64)], axis=1))
                    det_boxes.append(np.asarray(found["model_boxes"], np.float32).reshape(-1, 4))
                    det_scores.append(np.asarray(found["scores"], np.float32).reshape(-1))
                return [np.concatenate(selected).reshape(-1, 3), np.concatenate(det_boxes).reshape(-1, 4),
                        np.concatenate(det_scores).reshape(-1)]

        class ReferenceNmsDecoder:
            """Adapter: ``post_det_selection_nms.decode_image`` with the host ``NmsDecoder`` API."""

            def __init__(self, decode: Mapping[str, Any], *, score_rank: int = 2, fields: Sequence[str] | None = None,
                         input_hw: Sequence[int] | None = None, confidence_threshold: float | None = None,
                         provider: str = "cpu", device_id: int = 0, ort_module: Any | None = None) -> None:
                if score_rank != 2 or fields is not None:
                    raise ValueError("the reference decode reads boxes [B, Q, 4] and scores [B, Q] only")
                if decode.get("selection") != "nms":
                    raise ValueError(f"NmsDecoder needs decode.selection: nms, got {decode.get('selection')!r}")
                nms_module = swap.modules["post_det_selection_nms"]
                decode_module = swap.modules["post_det_decode"]
                self.decode_block = dict(decode)
                self.settings = nms_module.nms_settings(decode["nms"])
                self.override = confidence_threshold
                self.confidence_threshold = decode_module.confidence_threshold(decode, confidence_threshold)
                self.top_k = self.settings["post_nms_top_k"]
                self._feeds: dict[str, np.ndarray] = {}
                self._cache: dict[bytes, dict[str, Any]] = {}
                self.session = ReferenceSession(self)
                # Shadow: the host decoder with the same arguments (its result goes only to the record).
                self._host = swap.host_nms_decoder(decode, score_rank=score_rank, fields=fields, input_hw=input_hw,
                                                   confidence_threshold=confidence_threshold, provider=provider,
                                                   device_id=device_id, ort_module=ort_module)
                host_threshold = np.float32(max(float(decode["nms"]["score_threshold"]), self.confidence_threshold))
                self._host_threshold = host_threshold

            def _reference(self, boxes: np.ndarray, scores: np.ndarray, meta: Sequence[int] | None) -> dict[str, Any]:
                nms_module = swap.modules["post_det_selection_nms"]
                if meta is None:
                    resize, source, input_size = None, None, None
                else:
                    resize, source = swap.resize_for_meta(meta)
                    input_size = [int(v) for v in resize["target_size"]]
                found = nms_module.decode_image(boxes, scores, None, self.decode_block, input_size, resize, source,
                                                self.override)
                rows = np.asarray(found["rows"], np.int64)
                model = np.asarray(boxes, np.float64).reshape(-1, 4)[rows]
                return {"rows": rows, "scores": np.asarray(found["scores"], np.float64),
                        "class_ids": np.asarray(found["class_ids"], np.int64),
                        "boxes": np.asarray(found["boxes"], np.float64).reshape(-1, 4), "model_boxes": model,
                        "pad_position": None if resize is None else resize["pad_position"]}

            def __call__(self, boxes: np.ndarray, scores: np.ndarray,
                         metas: Sequence[Any] | None) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
                boxes = np.asarray(boxes)
                scores = np.asarray(scores)
                metas = [None] * boxes.shape[0] if metas is None else list(metas)
                context = swap.call_context(self)
                host = self._host.decode(boxes, scores, metas)
                out = []
                self._cache.clear()
                for index, meta in enumerate(metas):
                    found = self._reference(boxes[index], scores[index], meta)
                    self._cache[_rows_key(boxes[index], scores[index])] = found
                    result = (found["boxes"].astype(np.float32), found["scores"].astype(np.float32),
                              found["class_ids"].astype(np.int64))
                    swap.record_decode(self, context, boxes[index], scores[index], found, result, host[index])
                    out.append(result)
                return out

        return ReferenceNmsDecoder

    # -- shadow record of the decode --------------------------------------------------------------

    def call_context(self, decoder: Any) -> dict[str, Any]:
        """Label one decode call from the local names of the parity frames (read only)."""
        frame = sys._getframe(2)
        boxes = None
        try:
            while frame is not None:
                if frame.f_code.co_name == "decode_one" and boxes is None:
                    boxes = frame.f_locals.get("boxes")
                if frame.f_code is self.parity_run_host_code:
                    return self._label(decoder, boxes, frame.f_locals)
                frame = frame.f_back
        finally:
            del frame
        return {"role": "unknown", "decoder": "unknown", "size": None, "precision": None, "image": None}

    @staticmethod
    def _label(decoder: Any, boxes: Any, local: Mapping[str, Any]) -> dict[str, Any]:
        keys = [entry["key"] for entry in (local.get("entries") or [])]
        role, image, precision = "unknown", None, None
        for key, rows in (local.get("torch_rows") or {}).items():
            if rows[0] is boxes:
                role, image = "upstream rows", key
                break
        else:
            for name, role_name in (("host_rows", "sidecar path"), ("up_rows", "ONNX rows of the upstream tensor"),
                                    ("nc_rows", "ONNX rows of the normalization control")):
                for index, rows in enumerate(local.get(name) or []):
                    if rows[0] is boxes:
                        role, image, precision = role_name, keys[index], local.get("precision")
                        break
                if role != "unknown":
                    break
        label = "unknown"
        if decoder is local.get("decoder_0"):
            label = "confidence 0"
        elif decoder is local.get("decoder_default"):
            label = "confidence default"
        else:
            for name, other in (local.get("nc_decoders") or {}).items():
                if other is decoder:
                    label = f"control: {name}"
        return {"role": role, "decoder": label, "size": local.get("size"), "precision": precision, "image": image}

    def record_decode(self, decoder: Any, context: Mapping[str, Any], boxes: np.ndarray, scores: np.ndarray,
                      found: Mapping[str, Any], result: tuple[np.ndarray, np.ndarray, np.ndarray],
                      host: Any) -> None:
        ref_boxes, ref_scores, ref_classes = result
        ref_rows = found["rows"]
        host_rows = np.asarray(host.rows, np.int64)
        host_boxes = np.asarray(host.boxes, np.float32)
        host_scores = np.asarray(host.scores, np.float32)
        host_classes = np.asarray(host.class_ids, np.int64)
        rows_equal = np.array_equal(ref_rows, host_rows)
        common = np.intersect1d(ref_rows, host_rows)
        r_at = {int(r): i for i, r in enumerate(ref_rows)}
        h_at = {int(r): i for i, r in enumerate(host_rows)}
        ri = np.array([r_at[int(r)] for r in common], np.int64)
        hi = np.array([h_at[int(r)] for r in common], np.int64)
        box_diff = np.abs(ref_boxes[ri].astype(np.float64) - host_boxes[hi].astype(np.float64)) \
            if common.size else np.zeros((0, 4))
        box64_diff = np.abs(found["boxes"][ri] - host_boxes[hi].astype(np.float64)) if common.size else np.zeros((0, 4))
        spacing = np.spacing(np.maximum(np.abs(host_boxes[hi].astype(np.float64)), 1.0).astype(np.float32)) \
            .astype(np.float64) if common.size else np.ones((0, 4))
        scores_equal = bool(np.array_equal(ref_scores[ri], host_scores[hi])) if common.size else True
        classes_equal = bool(np.array_equal(ref_classes[ri], host_classes[hi])) if common.size else True
        rows_box_differ = int(np.count_nonzero((box_diff > 0).any(axis=1))) if common.size else 0
        # Score boundary: the float32 compare of the host against the float64 compares of the reference.
        nms_threshold = float(self.sidecar_nms_threshold(decoder))
        s64 = np.asarray(scores, np.float64)
        host_mask = np.asarray(scores, np.float32) > decoder._host_threshold
        ref_mask = (s64 > nms_threshold) & (s64 > float(decoder.confidence_threshold))
        boundary = int(np.count_nonzero(host_mask != ref_mask))
        self.boundary["score_compare_differs"] += boundary
        self.boundary["score_compare_differs_calls"] += int(boundary > 0)

        key = " | ".join(str(context.get(k)) for k in ("role", "decoder", "size", "precision", "image")) \
            + f" | {found['pad_position']}"
        group = self.decode_groups.setdefault(key, {
            **context, "pad_position": found["pad_position"], "calls": 0, "rows_reference": int(ref_rows.size),
            "rows_host": int(host_rows.size), "rows_equal": True, "scores_equal": True, "classes_equal": True,
            "rows_box_differ": 0, "box_max_abs_diff": 0.0, "box_max_spacings": 0.0, "box64_max_abs_diff": 0.0,
            "score_boundary_rows": 0})
        group["calls"] += 1
        group["rows_equal"] = group["rows_equal"] and rows_equal
        group["scores_equal"] = group["scores_equal"] and scores_equal
        group["classes_equal"] = group["classes_equal"] and classes_equal
        group["rows_box_differ"] = max(group["rows_box_differ"], rows_box_differ)
        if common.size:
            group["box_max_abs_diff"] = max(group["box_max_abs_diff"], float(box_diff.max()))
            group["box_max_spacings"] = max(group["box_max_spacings"], float((box_diff / spacing).max()))
            group["box64_max_abs_diff"] = max(group["box64_max_abs_diff"], float(box64_diff.max()))
        group["score_boundary_rows"] = max(group["score_boundary_rows"], boundary)
        if not (rows_equal and scores_equal and classes_equal):
            self.differences.append({**context, "pad_position": found["pad_position"],
                                     "rows_reference": int(ref_rows.size), "rows_host": int(host_rows.size),
                                     "order_differs_only": bool(not rows_equal and common.size == ref_rows.size
                                                                == host_rows.size),
                                     "only_reference": self.unpaired(sorted(set(r_at) - set(h_at)), boxes, scores,
                                                                     ref_rows, decoder),
                                     "only_host": self.unpaired(sorted(set(h_at) - set(r_at)), boxes, scores,
                                                                host_rows, decoder),
                                     "scores_equal": scores_equal, "classes_equal": classes_equal})

    def sidecar_nms_threshold(self, decoder: Any) -> float:
        return float(decoder.decode_block["nms"]["score_threshold"])

    def unpaired(self, rows: Sequence[int], boxes: np.ndarray, scores: np.ndarray, kept: np.ndarray,
                 decoder: Any) -> list[dict[str, Any]]:
        """The cause data of each row that only one side keeps: its score and its nearest IoU to the threshold."""
        nms_module = self.modules["post_det_selection_nms"]
        iou_threshold = float(decoder.decode_block["nms"]["iou_threshold"])
        out = []
        model = np.asarray(boxes, np.float64).reshape(-1, 4)
        s = np.asarray(scores, np.float32)
        for row in rows:
            others = [int(r) for r in kept if int(r) != row and s[int(r)] >= s[row]]
            iou = nms_module.box_iou(model[row], model[others]) if others else np.zeros(0)
            nearest = float(np.min(np.abs(iou - iou_threshold))) if iou.size else None
            out.append({"row": int(row), "score": float(s[row]),
                        "score_equals_float32_threshold": bool(s[row] == decoder._host_threshold),
                        "max_iou_with_higher_kept": float(iou.max()) if iou.size else None,
                        "nearest_iou_to_threshold": nearest})
        return out


def _rows_key(boxes: np.ndarray, scores: np.ndarray) -> bytes:
    digest = hashlib.blake2b(digest_size=16)
    digest.update(np.ascontiguousarray(boxes, np.float32).tobytes())
    digest.update(np.ascontiguousarray(scores, np.float32).tobytes())
    return digest.digest()


# ---------------------------------------------------------------------------
# Comparison with the baseline results
# ---------------------------------------------------------------------------


def leaf_diff(first: Any, second: Any, path: str, out: list[dict[str, Any]]) -> None:
    """Add each leaf path where ``first`` and ``second`` differ."""
    if isinstance(first, Mapping) and isinstance(second, Mapping):
        for key in sorted(set(first) | set(second), key=str):
            if key not in first or key not in second:
                out.append({"path": f"{path}/{key}", "baseline": first.get(key, "<absent>"),
                            "swap": second.get(key, "<absent>")})
            else:
                leaf_diff(first[key], second[key], f"{path}/{key}", out)
        return
    if isinstance(first, list) and isinstance(second, list) and len(first) == len(second):
        for index, (a, b) in enumerate(zip(first, second)):
            leaf_diff(a, b, f"{path}/{index}", out)
        return
    if first != second:
        out.append({"path": path, "baseline": first, "swap": second})


def pass_fail_leaves(summary: Mapping[str, Any]) -> dict[str, bool]:
    """The boolean leaves of a parity summary (the gates and the controls)."""
    out: dict[str, bool] = {}

    def walk(value: Any, path: str) -> None:
        if isinstance(value, bool):
            out[path] = value
        elif isinstance(value, Mapping):
            for key, item in value.items():
                walk(item, f"{path}/{key}")

    walk(summary, "summary")
    return out


def comparable(path: str, sizes: Sequence[str], full: bool) -> bool:
    """True when ``path`` of the results can be compared in a run of ``sizes`` only."""
    if full:
        return True
    parts = path.split("/")
    top = parts[0]
    if top == "summary":
        if len(parts) > 2 and parts[1] in SIZE_KEYED_SUMMARY:
            return parts[2] in sizes
        return False  # G2, G6, gates_pass, controls_all_fail and all_pass use all sizes
    if top == "sizes":
        return len(parts) > 1 and parts[1] in sizes
    if top == "G2":
        return len(parts) > 2 and parts[1] == "detector" and parts[2] in sizes
    if top == "G6":
        return len(parts) > 1 and parts[1] not in ("pass", "run_files_ok")
    return True


def scoped(data: Mapping[str, Any], sizes: Sequence[str], full: bool) -> dict[str, Any]:
    """A copy of a results file with only the sizes of the run (no change when ``full``)."""
    if full:
        return dict(data)
    out = dict(data)
    out["sizes"] = {s: v for s, v in (data.get("sizes") or {}).items() if s in sizes}
    if isinstance(data.get("G2"), Mapping):
        out["G2"] = {"detector": {s: v for s, v in (data["G2"].get("detector") or {}).items() if s in sizes}}
    if isinstance(data.get("G6"), Mapping):
        out["G6"] = {k: v for k, v in data["G6"].items() if k not in ("pass", "run_files_ok")}
    summary = {}
    for key, value in (data.get("summary") or {}).items():
        if key in SIZE_KEYED_SUMMARY and isinstance(value, Mapping):
            summary[key] = {k: v for k, v in value.items() if str(k).split("/", 1)[0] in sizes}
    out["summary"] = summary
    return out


def compare_results(baseline: Mapping[str, Any], swap: Mapping[str, Any]) -> dict[str, Any]:
    baseline_sizes = list(baseline.get("sizes") or {})
    run_sizes = list(swap.get("sizes") or {})
    full = set(run_sizes) == set(baseline_sizes)
    all_base_leaves = pass_fail_leaves(baseline["summary"])
    all_swap_leaves = pass_fail_leaves(swap["summary"])
    base_leaves = {p: v for p, v in all_base_leaves.items() if comparable(p, run_sizes, full)}
    swap_leaves = {p: v for p, v in all_swap_leaves.items() if comparable(p, run_sizes, full)}
    not_comparable = sorted(p for p in set(all_base_leaves) | set(all_swap_leaves)
                            if not comparable(p, run_sizes, full))
    changed = [{"path": p, "baseline": base_leaves.get(p), "swap": swap_leaves.get(p)}
               for p in sorted(set(base_leaves) | set(swap_leaves)) if base_leaves.get(p) != swap_leaves.get(p)]
    base_scoped, swap_scoped = scoped(baseline, run_sizes, full), scoped(swap, run_sizes, full)
    diffs: list[dict[str, Any]] = []
    for key in sorted(set(base_scoped) | set(swap_scoped)):
        if key in ("run", "seconds"):
            continue
        leaf_diff(base_scoped.get(key), swap_scoped.get(key), key, diffs)
    by_top: dict[str, int] = {}
    for item in diffs:
        top = item["path"].split("/", 1)[0]
        by_top[top] = by_top.get(top, 0) + 1
    gate_paths = [d for d in diffs if d["path"].split("/", 1)[0] in GATE_DATA_TOP_KEYS]
    other_paths = [d for d in diffs if d["path"].split("/", 1)[0] not in GATE_DATA_TOP_KEYS]
    gate_unexpected = [d for d in gate_paths if d["path"].rsplit("/", 1)[-1] != ALLOWED_GATE_DATA_LEAF]
    box_changes = [abs(float(d["swap"]) - float(d["baseline"])) for d in gate_paths
                   if d not in gate_unexpected and isinstance(d["swap"], (int, float))
                   and isinstance(d["baseline"], (int, float))]
    g1_paths = [d for d in diffs if d["path"].startswith("summary/G1_max_abs_diff")
                or (d["path"].startswith("sizes/") and d["path"].split("/")[2:3] == ["G1"])]
    other_unexpected = [d for d in other_paths if not d["path"].startswith(ALLOWED_OTHER_PREFIXES)]
    return {
        "sizes_baseline": baseline_sizes,
        "sizes_run": run_sizes,
        "all_sizes": full,
        "pass_fail_leaves": len(base_leaves),
        "pass_fail_leaves_not_comparable": not_comparable,
        "pass_fail_same": not changed and bool(base_leaves),
        "pass_fail_changed": changed,
        "baseline_gates_pass": baseline["summary"].get("gates_pass"),
        "swap_gates_pass": swap["summary"].get("gates_pass"),
        "baseline_controls_all_fail": baseline["summary"].get("controls_all_fail"),
        "swap_controls_all_fail": swap["summary"].get("controls_all_fail"),
        "gates_and_controls_comparable": full,
        "leaf_differences_by_top_key": by_top,
        "gate_data_leaf_differences": len(gate_paths),
        "gate_data_allowed_leaf": ALLOWED_GATE_DATA_LEAF,
        "gate_data_differences_not_allowed": gate_unexpected,
        "gate_data_max_box_diff_px_change": max(box_changes, default=0.0),
        "g1_data_equal": not g1_paths,
        "g1_data_differences": g1_paths[:50],
        "leaf_differences_in_gate_data": gate_paths,
        "leaf_differences_other": other_paths[:50],
        "leaf_differences_other_count": len(other_paths),
        "environment_differences_not_allowed": other_unexpected[:50],
        "environment_same_as_baseline": not other_unexpected,
        "interpolation_note": INTERPOLATION_NOTE,
    }


def sidecar_path_table(baseline: Mapping[str, Any], swap_results: Mapping[str, Any],
                       groups: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """For each image: the sidecar-path rows of the baseline, of the swap and of the host shadow."""
    table: dict[str, Any] = {"note": SIDECAR_PATH_NOTE}
    for group in groups.values():
        if group["role"] != "sidecar path":
            continue
        size, precision, label, image = group["size"], group["precision"], group["decoder"], group["image"]

        def rows_of(results: Mapping[str, Any]) -> Any:
            try:
                entry = results["sizes"][size]["precisions"][precision]["G5a"][label]["images"][image]
            except KeyError:
                return None
            return entry.get("rows", entry.get("rows_side"))

        table.setdefault(f"{size}/{precision}", {}).setdefault(label, {})[image] = {
            "rows_baseline_18320f4": rows_of(baseline), "rows_swap": rows_of(swap_results),
            "rows_reference": group["rows_reference"], "rows_host_shadow": group["rows_host"],
            "rows_equal": group["rows_equal"], "scores_equal": group["scores_equal"],
            "classes_equal": group["classes_equal"], "rows_box_differ": group["rows_box_differ"],
            "box_max_abs_diff_px": group["box_max_abs_diff"], "box_max_float32_spacings": group["box_max_spacings"],
        }
    return table


def role_totals(groups: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    totals: dict[str, Any] = {}
    for group in groups.values():
        key = f"{group['role']} / {group['decoder']}"
        item = totals.setdefault(key, {"groups": 0, "calls": 0, "groups_rows_differ": 0, "groups_scores_differ": 0,
                                       "groups_classes_differ": 0, "rows_reference": 0, "rows_host": 0,
                                       "groups_with_box_difference": 0, "rows_box_differ_sum": 0,
                                       "box_max_abs_diff_px": 0.0, "box_max_float32_spacings": 0.0,
                                       "groups_with_score_boundary": 0})
        item["groups"] += 1
        item["calls"] += group["calls"]
        item["groups_rows_differ"] += int(not group["rows_equal"])
        item["groups_scores_differ"] += int(not group["scores_equal"])
        item["groups_classes_differ"] += int(not group["classes_equal"])
        item["rows_reference"] += group["rows_reference"]
        item["rows_host"] += group["rows_host"]
        item["groups_with_box_difference"] += int(group["rows_box_differ"] > 0)
        item["rows_box_differ_sum"] += group["rows_box_differ"]
        item["box_max_abs_diff_px"] = max(item["box_max_abs_diff_px"], group["box_max_abs_diff"])
        item["box_max_float32_spacings"] = max(item["box_max_float32_spacings"], group["box_max_spacings"])
        item["groups_with_score_boundary"] += int(group["score_boundary_rows"] > 0)
    return totals


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="yolox-person parity check with the reference modules")
    parser.add_argument("--out", type=Path, required=True, help="a new, empty folder")
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--baseline", type=Path, default=None)
    parser.add_argument("--reference-dir", type=Path, default=None)
    parser.add_argument("--coco-root", type=Path, default=None)
    parser.add_argument("--sidecar", type=Path, default=None)
    parser.add_argument("--batch-report", type=Path, default=None)
    parser.add_argument("--image", default=None)
    parser.add_argument("--sizes", nargs="+", default=None)
    args = parser.parse_args(argv)

    repo = args.repo.resolve()
    scripts = repo / "decisions" / "scripts"
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    import yolox_person_parity as parity

    if Path(parity.__file__).resolve().parent != scripts:
        raise SystemExit("yolox_person_parity does not come from decisions/scripts of the repository")
    bundle = repo.joinpath(*BUNDLE_PARTS)
    baseline_dir = (args.baseline or bundle / BASELINE_NAME).resolve()
    reference_dir = (args.reference_dir or bundle / "payload" / "reference").resolve()
    out_dir = args.out.resolve()
    if out_dir == baseline_dir or baseline_dir in out_dir.parents or out_dir in baseline_dir.parents:
        raise SystemExit("--out must not be the baseline folder, inside it or above it")
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit("--out must be empty or must not exist")
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    reference_before = {name: sha256_file(reference_dir / f"{name}.py") for name in REFERENCE_MODULES}
    cache_before = (reference_dir / "__pycache__").exists()

    # Copy the inputs of the baseline run. Check that each copy is equal.
    copied: dict[str, str] = {}
    for name in COPIED_INPUTS:
        source = baseline_dir / name
        if source.is_dir():
            shutil.copytree(source, out_dir / name)
        else:
            shutil.copy2(source, out_dir / name)
        before, after = tree_hashes(source), tree_hashes(out_dir / name)
        if before != after:
            raise SystemExit(f"the copy of {name} is not equal to the baseline")
        copied.update(after)
    baseline_results_path = baseline_dir / parity.RESULTS_NAME
    baseline = json.loads(baseline_results_path.read_text(encoding="utf-8"))

    sidecar_path = (args.sidecar or parity.DEFAULT_SIDECAR).resolve()
    swap = Swap(reference_dir, parity.load_sidecar(sidecar_path), parity.size_resize)
    swap.parity_run_host_code = parity.run_host.__code__
    parity_argv = ["run", "--out", str(out_dir), "--sidecar", str(sidecar_path)]
    if args.coco_root:
        parity_argv += ["--coco-root", str(args.coco_root)]
    if args.batch_report:
        parity_argv += ["--batch-report", str(args.batch_report)]
    parity_argv += ["--image", args.image or baseline.get("docker_image", {}).get("ref") or parity.DEFAULT_IMAGE]
    if args.sizes:
        parity_argv += ["--sizes", *args.sizes]

    swap.install()
    try:
        log("swap: the parity run step with the reference modules")
        code = parity.main(parity_argv)
    finally:
        swap.remove()

    swap_results_path = out_dir / parity.RESULTS_NAME
    swap_results = json.loads(swap_results_path.read_text(encoding="utf-8"))
    reference_after = {name: sha256_file(reference_dir / f"{name}.py") for name in REFERENCE_MODULES}

    baseline_commit = str((baseline.get("repo") or {}).get("commit") or "")
    baseline_sha256 = {**(baseline.get("host_code") or {}),
                       **{item["path"]: item["sha256"] for item in baseline.get("scripts") or []}}

    def file_state(path: Path) -> dict[str, Any]:
        path = path.resolve()
        try:
            relative = path.relative_to(repo).as_posix()
        except ValueError:
            relative = None
        state = {"path": relative or f"<outside>/{path.name}", "sha256": sha256_file(path),
                 "git_blob": parity.git("hash-object", "--", str(path)).strip()}
        if relative is None:
            state.update({"tracked": False, "ignored": None, "changed_from_head": None, "committed": False,
                          "equal_to_baseline_commit": None})
            return state
        tracked = bool(parity.git("ls-files", "--", relative))
        changed = bool(parity.git("status", "--porcelain", "--", relative)) if tracked else None
        state.update({"tracked": tracked, "ignored": bool(parity.git("check-ignore", "--", relative)),
                      "changed_from_head": changed, "committed": bool(tracked and not changed)})
        # The file at the baseline commit: the blob of the git tree (empty when the file is not in it).
        base_blob = parity.git("rev-parse", "--verify", "--quiet", f"{baseline_commit}:{relative}").strip() \
            if baseline_commit else ""
        state["blob_at_baseline_commit"] = base_blob or None
        state["equal_to_baseline_commit"] = (base_blob == state["git_blob"]) if base_blob else None
        if relative in baseline_sha256:
            state["sha256_equal_to_baseline_results"] = baseline_sha256[relative] == state["sha256"]
        return state

    wrapper_state = file_state(Path(__file__))
    record = {
        "script": wrapper_state["path"],
        "step": "skellytracker specs/model-sidecar/model-addition-workflow/reference-implementations.md, "
                "The step, step 3",
        "run": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seconds": round(time.perf_counter() - started, 1),
        "parity_exit_code": code,
        "repo": {"commit": parity.git("rev-parse", "HEAD").strip(),
                 "tracked_changes": [line[3:] for line in parity.git("status", "--porcelain").splitlines()
                                     if line.strip() and not line.startswith("??")]},
        "files": {
            "baseline_commit": baseline_commit,
            "wrapper": wrapper_state,
            "parity": [file_state(Path(parity.__file__)), file_state(parity.WORKER)],
            "host_code": [file_state(repo / name) for name in HOST_FILES],
            "reference_modules": [file_state(reference_dir / f"{name}.py") for name in REFERENCE_MODULES],
            "sidecar": file_state(sidecar_path),
        },
        "reference_modules": {
            "folder": parity.public(reference_dir),
            "sha256": reference_after,
            "unchanged_during_run": reference_before == reference_after,
            "pycache_created": (reference_dir / "__pycache__").exists() and not cache_before,
            "loaded_from_folder": {name: Path(module.__file__).resolve().parent == reference_dir
                                   for name, module in swap.modules.items()},
        },
        "swapped": {
            "onnx_runtime.preprocess.letterbox": "pre_resize_letterbox.letterbox + pre_resize_interpolation",
            "onnx_runtime.preprocess.make_normalizer": "pre_normalize.normalize",
            "onnx_runtime.decode_nms.NmsDecoder (with onnx_runtime/unprojection.py)":
                "post_det_selection_nms.decode_image + post_det_decode + post_unprojection + pre_resize_letterbox",
        },
        "not_swapped": NOT_SWAPPED,
        "api_conversions": API_CONVERSIONS,
        "baseline": {
            "folder": parity.public(baseline_dir),
            "results_sha256": sha256_file(baseline_results_path),
            "results_repo": baseline.get("repo"),
            "results_scripts": baseline.get("scripts"),
            "copied_inputs": {"files": len(copied), "sha256_equal": True},
        },
        "swap_results": {"path": parity.public(swap_results_path), "sha256": sha256_file(swap_results_path)},
        "comparison": compare_results(baseline, swap_results),
        "shadow": {
            "note": "Each adapter also ran the saved host function on the same input. The parity script got only "
                    "the reference result.",
            "letterbox": swap.letterbox_calls,
            "normalizer": swap.normalizer_calls,
            "meta_to_resize": swap.meta_conversions,
            "session_cache": swap.session_cache,
            "boundary": {**swap.boundary,
                         "note": "input scores where the float32 compare of the host and the float64 compares of "
                                 "the reference give a different candidate set"},
            "decode_totals": role_totals(swap.decode_groups),
            "sidecar_path_per_image": sidecar_path_table(baseline, swap_results, swap.decode_groups),
            "differences": swap.differences,
            "box_tolerance_note": f"the parity box tolerance is {SPACING_FACTOR} float32 spacings",
            "unknown_labels": sum(1 for g in swap.decode_groups.values() if g["role"] == "unknown"
                                  or g["decoder"] == "unknown"),
        },
    }
    sidecar_differences = [d for d in swap.differences if not str(d["decoder"]).startswith("control")]
    control_differences = [d for d in swap.differences if str(d["decoder"]).startswith("control")]
    unequal_sidecar_tensors = sum(r["calls"] - r["tensor_equal"] for k, r in swap.normalizer_calls.items()
                                  if k == "sidecar")
    unequal_sidecar_canvases = sum(r["calls"] - min(r["canvas_equal"], r["meta_equal"])
                                   for k, r in swap.letterbox_calls.items() if k == "sidecar")
    comparison = record["comparison"]
    host_files = record["files"]["host_code"] + record["files"]["parity"]
    host_not_baseline = [f["path"] for f in host_files if f.get("equal_to_baseline_commit") is not True]
    record["verdict"] = {
        "all_sizes": comparison["all_sizes"],
        "pass_fail_same": comparison["pass_fail_same"],
        "parity_exit_code": code,
        "gate_data_differences_not_allowed": len(comparison["gate_data_differences_not_allowed"]),
        "g1_data_equal": comparison["g1_data_equal"],
        "sidecar_letterbox_calls_not_equal": unequal_sidecar_canvases,
        "sidecar_normalizer_calls_not_equal": unequal_sidecar_tensors,
        "sidecar_decoder_calls_with_row_score_or_class_difference": len(sidecar_differences),
        "control_decoder_calls_with_row_score_or_class_difference": len(control_differences),
        "unknown_decode_labels": record["shadow"]["unknown_labels"],
        "host_and_parity_files_not_equal_to_baseline_commit": host_not_baseline,
        "environment_same_as_baseline": comparison["environment_same_as_baseline"],
        "rule": "the result does not change when the gates and the controls have the same pass or fail, the parity "
                "exit code is 0, the gate data is equal to the baseline (only max_box_diff_px can change; this "
                "includes the G1 data), each sidecar letterbox and normalizer call is equal to the host bit for "
                "bit, no sidecar decoder call (confidence 0 or default) has a row, score or class difference, each "
                "decode call has a label, and each host and parity file is equal to the file at the baseline "
                "commit; box differences are reported in float32 spacings; control decoder differences and "
                "environment differences are reported only; a run with a subset of the sizes checks only that "
                "subset",
        "interpolation_note": INTERPOLATION_NOTE,
    }
    same = (comparison["pass_fail_same"] and code == 0 and not comparison["gate_data_differences_not_allowed"]
            and comparison["g1_data_equal"] and not sidecar_differences
            and unequal_sidecar_tensors == 0 and unequal_sidecar_canvases == 0
            and record["shadow"]["unknown_labels"] == 0 and not host_not_baseline)
    record["result_does_not_change"] = bool(same)
    record["result_scope"] = "all sizes" if comparison["all_sizes"] else \
        f"the sizes {' '.join(comparison['sizes_run'])} only (not the record of step 3)"
    path = out_dir / SWAP_RESULTS
    path.write_text(json.dumps(record, indent=1, default=lambda v: v.item() if hasattr(v, "item") else str(v)),
                    encoding="utf-8")
    log(json.dumps({"parity_exit_code": code, "pass_fail_same": record["comparison"]["pass_fail_same"],
                    "verdict": record["verdict"], "decode_differences": len(swap.differences),
                    "decode_totals": record["shadow"]["decode_totals"],
                    "result_does_not_change": record["result_does_not_change"],
                    "result_scope": record["result_scope"]}, indent=1))
    log(f"swap results: {parity.public(path)} ({time.perf_counter() - started:.0f} s)")
    return 0 if same else 1


if __name__ == "__main__":
    raise SystemExit(main())
