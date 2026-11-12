"""Parity check of the ``yolox-person`` sidecar (skellytracker model addition workflow, phase 1 step 5).

This file uses ASD-STE100 Simplified Technical English.

This file is a copy of ``yolox_person_parity.py`` at commit ``b11331b85e5e26007b31ae16eac89afb6cc79602`` (decided in
the intake of model-yolox-person v3). The copy reads the sidecar names of skellytracker ADR-88WQ, ADR-GKD1 and ADR-G3FA (OpenMMLab-Exporter
ADR-V0K7). Only these lines change: the decode block (``object.decode``), ``object.classes`` for ``NmsDecoder``, ``min_score``, the default output folder, and the verification batches of G6 (1, 2 and 6 in place of the batches 1, 2 and 4 of the decided script, which came before OpenMMLab-Exporter ADR-Z6J3; the G6 rule text does not name the batches). The gates, the tolerances, the worker and the steps do
not change. The decided ``GATES`` text is unchanged, so it keeps the old section and key names. The default
output folder is new, so the results of the decided script stay. OpenMMLab-Exporter ADR-P94S records the run.

The script does the steps of the parity rules (skellytracker
``specs/model-sidecar/model-addition-workflow/parity.md``) for the draft sidecar of the
``model-yolox-person@openmmlab-exporter`` bundle. The sidecar path is the host implementation of the
exporter: ``onnx_runtime.preprocess.letterbox`` and ``make_normalizer`` (the ``input`` block), the
published b3 ONNX files on ONNX Runtime CUDA (``onnx_runtime.session.create_session``, which calls
``ort.preload_dlls()`` first; the CUDA TF32 default stays on, D14 and decision 0012) and
``onnx_runtime.decode_nms.NmsDecoder`` (the ``decode`` block). The script reads every sidecar value
from the YAML file (``--sidecar``). It hard-codes no sidecar value. The upstream reference is mmdet
3.3.0 in the exporter image ``domscott/openmmlab-exporter:df-dcab32049439``: the container worker
``yolox_person_parity_worker.py`` gives the decoded image, the upstream preprocessed tensor, the full
anchor rows of ``YOLOXHead.predict_by_feat`` and its final detections (the upstream ``test_cfg``,
rescaled to the source image).

Scope: the six sizes (n, t, s, m, l, x), fp32 and fp16, the published b3 files of
``exports/detectors/object_detectors/yolox-person/``, 18 images (12 COCO val2017 images and 6
synthetic PNG images, ``COCO_IMAGES`` and ``SYNTHETIC``). The images run in the job order, three
images in each batch.

Subcommands. Run them from the repository root with ``uv run python``:

- ``images``: make the synthetic PNG images and the job file in ``--out``.
- ``container``: start the worker in the image. The command is ``docker run --rm --pull never
  --network none --gpus all`` with the repository read-only at ``/repo``, COCO read-only at ``/coco``
  and the output folder at ``/out``.
- ``run``: the host part on the GPU and the gates. It writes ``yolox_person_parity_results.json``.
- ``all``: ``images``, ``container`` and ``run``. Only one step uses the GPU at a time.

Source image. The runtime contract starts at the source image (the decoded pixels). The sidecar path
takes the decoded image of the worker (mmcv ``LoadImageFromFile``, OpenCV 4.5.4), so that a JPEG
decoder difference of two OpenCV builds is not in the comparison (parity step 4: "remove it"). The
host decode (``cv2.imread``, OpenCV 5.0.0) is also measured. It is data, not a gate.

Gates. They were set on 2026-11-06, before the first run of this script. The source of each gate is
in brackets. ``GATES`` holds the same text, and the results file repeats it.

- G1 [parity.md step 4, "Expect 0"; a floor]: the preprocessed input. For each image and each size,
  the sidecar path tensor (``letterbox`` and the normalizer of the sidecar ``input`` block, on the
  decoded image of the worker) against the upstream tensor (the canvas of the mmdet test pipeline;
  the worker checks that the ``data_preprocessor`` output equals it). The maximum absolute difference
  must be 0, and the letterbox size ``(new_h, new_w)`` must equal the upstream resized size. An image
  with a nonzero difference passes only when the cause is outside the model and the upstream code:
  the canvas differs but the decoded image and the sizes are equal (``cv2.resize`` of two OpenCV
  builds). The script gives the maximum of each such image.
- G2 [parity.md step 2]: branch coverage, calculated before the decode from the geometry and from the
  upstream output. For each input size (416 and 640): a scaled short side with a fractional part
  below 0.5, above 0.5 and equal to 0.5 (exact float), an odd pad gap, a portrait, a landscape, a
  downscale and an upscale. For each model size: an image with no upstream person detection, an image
  with 2 or more, an image where the upstream NMS suppresses a person candidate, an image with an
  upstream person box outside the source image (the ``clamp_boxes: false`` branch) and an image with
  an upstream person box that goes into the pad area of the canvas.
- G3 [parity.md step 3]: the export error. Each ONNX file runs on the upstream tensor. The script
  compares its ``boxes`` and ``scores`` with the upstream anchor rows of the same tensor, anchor by
  anchor: the maximum and the p99 of the absolute difference over all anchors, over the anchors with
  an upstream score above 0.01 and above 0.3. Both sides keep TF32 on (D14). The TF32-off values
  (fp32, both sides off) are a diagnostic. This is a measured quantity with no pass gate. It is the
  floor of G5c.
- G4 [parity.md step 5, the decode alone; a floor: the float32 rounding of the upstream rescale, and
  the user ruling that the strict ``>`` of ``nms.score_threshold`` against the upstream ``>=`` is out
  of scope]: ``NmsDecoder`` with the sidecar ``decode`` block runs on the upstream anchor rows of the
  same forward pass as the upstream final detections. For each image and each size, against the
  upstream person detections (label 0):
  (a) the kept anchors are the same. The only allowed difference is an upstream anchor with a score
  equal to ``float32(nms.score_threshold)``. The script lists each such anchor;
  (b) the score of each kept anchor is equal bit for bit;
  (c) each box coordinate (source pixels) is within ``4 * spacing(float32(max(|x|, 1)))``. The upstream
  divides by ``float32(new / src)``; the host multiplies by ``src / new``. Each side rounds about
  2 times;
  (d) each class is 0 (``person_class_id``).
  G4 runs two times: with confidence threshold 0, so that only ``nms.score_threshold`` filters (the
  full upstream output), and with ``confidence_threshold_default`` (the confidence step of the
  sidecar). For the second run, the upstream detections are filtered with the strict
  ``score > confidence_threshold_default`` of the spec. The upstream has no confidence step.
- G5a [parity.md step 5, the sidecar path against the export-error reference; a floor]: the sidecar
  path (the host tensor in the ONNX file, then ``NmsDecoder``) against ``NmsDecoder`` on the ONNX
  outputs of the upstream tensor in the same batch. On each image where G1 is 0, the kept anchors,
  the boxes and the scores must be equal bit for bit. On an image with a nonzero G1 difference, each
  difference must be explained (see G5c) by the row difference of the two ONNX runs.
- G5c [parity.md step 5, "Compare each result with the change that the export error of step 3
  causes"; a floor from the step-3 rows of the same run]: ``NmsDecoder`` on the ONNX outputs of the
  upstream tensor against the upstream person detections, for each image, size and precision.
  (a) For each anchor that both sides keep: the score of each side is the score of its own row (bit
  for bit), and the box difference (source pixels) is at most the row difference of that anchor times
  the larger of ``src_w / n_w`` and ``src_h / n_h``, times 1.000001, plus
  ``4 * spacing(float32(max(|x|, 1)))``.
  (b) Each anchor that only one side keeps must have a cause in the row difference: its score passes
  the threshold on one side only (the upstream compares with ``>=``); or the IoU with another
  candidate is above ``nms.iou_threshold`` on one side only, or within 1e-5 of it (the float32 IoU
  noise of the two NMS kernels); or its score order against an overlapping candidate (IoU above the
  threshold on one side) changes; or it overlaps another anchor that only one side keeps (a cascade).
  G5c runs at confidence threshold 0 and at ``confidence_threshold_default``.
- G6 [parity.md step 8; ``common.batch_conversion`` authoring guidance; no change of tolerance]: the
  batch-conversion check of phase 1 step 1b is the parity check of the generated batches. The
  ``batch/report.json`` of the bundle must have ``batch_conversion: converts``, V3 and V5 ``pass`` on
  each tuple, and the source SHA-256 of each tuple must be the sidecar ``sha256`` of the b3 file. The
  runs of G3 to G5 use the published b3 files, three images in each batch, and each file must have
  the sidecar ``sha256``, the input name, the shape ``[3, 3, T_h, T_w]`` and the ``output_shapes``.

Negative controls. Each control runs in the same run with one wrong value. It must fail its gate in
each size (and each precision for G5a and G5c):

- G1: ``rounding: half_even`` (fails only on the images with a fractional part of exactly 0.5),
  ``pad_position: center``, ``pad_value: 0``, ``interpolation: area``, ``color_format: rgb`` and
  ``normalization: imagenet_bgr`` (the value of ``rtmdet-person``).
- G4: ``nms.iou_threshold: 0.6`` and ``nms.score_threshold: 0.05`` (the ``rtmdet-person`` values),
  ``clamp_boxes: true``, and the unprojection with the pad offsets of ``pad_position: center``.
- G5a: the sidecar path with ``normalization: imagenet_bgr``.
- G5c: the decode of the ONNX rows with ``nms.iou_threshold: 0.6``.

G1, G4, G5a and G5c are floors, not measured gates, so a control is not a condition of the pass. The
controls show that each gate can fail on these images.

Other data (no gate): the host decode against the worker decode; the export error with TF32 off; the
anchors with a score equal to ``float32(nms.score_threshold)`` or ``float32(confidence_threshold_default)``
in each row set; the upstream detections with a label other than 0; the class ties; the NMS pairs
whose IoU is on different sides of ``nms.iou_threshold`` in model-input pixels and in source pixels
(the upstream rescales before the NMS, the spec does the NMS before the unprojection); the step-5
differences (row counts, matched box and score differences) of each size and precision.

Outputs in ``--out`` (default: the ``parity`` folder of the bundle, which git ignores): ``images/``
(the synthetic PNG files), ``job.json``, ``worker/`` (the worker output) and
``yolox_person_parity_results.json``. The results hold paths relative to the repository or with a
placeholder (``<coco_root>``, ``<out_dir>``). For each script, the results give the SHA-256 of the
file and its git blob ID.

usage::

    uv run python decisions/scripts/yolox_person_parity.py all
    uv run python decisions/scripts/yolox_person_parity.py run --sizes n t
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

SCRIPTS = REPO / "decisions" / "scripts"
WORKER = SCRIPTS / "yolox_person_parity_worker.py"
BUNDLE = REPO / "plans" / "handover" / "model-yolox-person@openmmlab-exporter"
DEFAULT_SIDECAR = BUNDLE / "sidecar" / "detectors" / "object_detectors" / "yolox-person" / "yolox-person.yaml"
DEFAULT_BATCH_REPORT = BUNDLE / "payload" / "batch" / "report.json"
DEFAULT_OUT = BUNDLE / "parity-vocabulary"
EXPORTS = REPO / "exports" / "detectors" / "object_detectors" / "yolox-person"
DEFAULT_IMAGE = "domscott/openmmlab-exporter:df-dcab32049439"
DEFAULT_COCO = REPO.parent / "_datasets" / "coco_data" / "coco_val2017"
RESULTS_NAME = "yolox_person_parity_results.json"
SIZES = ("n", "t", "s", "m", "l", "x")
PRECISIONS = ("fp32", "fp16")
BATCH = 3
HOST_CODE = (
    "onnx_runtime/preprocess.py", "onnx_runtime/decode_nms.py", "onnx_runtime/session.py",
    "onnx_runtime/providers.py", "yolox_person/identity.py", "uv.lock",
)
"""The repository files that the run imports or depends on. The results give their SHA-256."""

IOU_NOISE = 1e-5
"""G5c (b): an IoU within this value of ``nms.iou_threshold`` counts as on both sides (float32 IoU noise)."""
ULP_FACTOR = 4
"""G4 (c) and G5c (a): the box tolerance in float32 spacings of the coordinate."""
SCALE_SLACK = 1.000001
"""G5c (a): the factor on the row difference times the unprojection scale."""

COCO_IMAGES: tuple[tuple[str, str], ...] = (
    ("000000087038.jpg", "landscape 640x480, 14 persons: NMS overlaps; 416 integer short side, 640 scale 1"),
    ("000000329323.jpg", "portrait 425x640, 14 persons, 4 at the edge: 416 fraction 0.25 (< 0.5); 640 odd pad gap 215"),
    ("000000412894.jpg", "portrait 427x640, 14 persons, 5 at the edge: 416 fraction 0.55 (> 0.5); 640 odd pad gap 213"),
    ("000000356387.jpg", "landscape 500x335, 14 persons: 640 upscale (fraction 0.8, odd gap 211); 416 odd gap 137"),
    ("000000231508.jpg", "portrait 335x500, 14 persons: 640 upscale; 416 fraction 0.72"),
    ("000000163314.jpg", "landscape 500x331, 14 persons: 416 fraction 0.392 (< 0.5); 640 upscale, fraction 0.68"),
    ("000000233771.jpg", "square 640x640, 10 persons, 4 at the edge: no pad"),
    ("000000000885.jpg", "landscape 640x427, 8 persons, 5 at the edge (an input B image of the batch check)"),
    ("000000000632.jpg", "landscape 640x483, no person: no detection at the confidence default; 640 odd gap 157"),
    ("000000000285.jpg", "portrait 586x640, no person (a bear): 416 fraction 0.9"),
    ("000000205333.jpg", "wide 640x164, 2 persons: a wide image, 416 fraction 0.6"),
    ("000000078915.jpg", "portrait 481x640, 10 persons, 6 at the edge: edge boxes; 416 fraction 0.65"),
)
"""The COCO val2017 images, with the reason for each image."""

SYNTHETIC: tuple[dict[str, Any], ...] = (
    {"key": "syn_half416", "from": ["000000087038.jpg"], "op": "resize", "size": [1664, 938],
     "reason": "landscape 1664x938 (INTER_AREA from 000000087038): 416 scale 0.25 exact, short side 234.5 "
               "(fraction exactly 0.5); 640 downscale"},
    {"key": "syn_half640", "from": ["000000412894.jpg"], "op": "resize", "size": [721, 1280],
     "reason": "portrait 721x1280 (INTER_AREA from 000000412894): 640 scale 0.5 exact, short side 360.5 "
               "(fraction exactly 0.5); 416 downscale"},
    {"key": "syn_wide", "from": ["000000087038.jpg", "000000356387.jpg", "000000163314.jpg"], "op": "hconcat",
     "height": 320, "reason": "very wide (3 images side by side at height 320, about 4.3:1): small short side"},
    {"key": "syn_tall", "from": ["000000329323.jpg", "000000412894.jpg", "000000231508.jpg"], "op": "vconcat",
     "width": 300, "reason": "very tall (3 images stacked at width 300, about 1:4.5): 640 fraction below 0.5"},
    {"key": "syn_edge", "from": ["000000087038.jpg"], "op": "crop", "box": [100, 80, 420, 320],
     "reason": "crop 320x240 of 000000087038 through the persons: upscale for both input sizes, boxes at "
               "and over each image edge"},
    {"key": "syn_flat", "op": "flat", "size": [640, 480], "value": 114,
     "reason": "flat 640x480 image of value 114: an image with no detection"},
)
"""The synthetic images. The script makes them from COCO images with OpenCV and writes PNG files, so
that both sides read the same pixels."""

GATES: dict[str, dict[str, str]] = {
    "G1": {"step": "parity step 4", "kind": "floor",
           "rule": "max |sidecar tensor - upstream tensor| == 0 and (new_h, new_w) == upstream resized size, "
                   "on each image and size; a nonzero image passes only with the cause 'cv2.resize of two "
                   "OpenCV builds' (decoded image and sizes equal)",
           "source": "parity.md step 4 ('Expect 0')"},
    "G2": {"step": "parity step 2", "kind": "coverage",
           "rule": "each letterbox branch for each input size; for each model size an image with 0 and with "
                   ">= 2 upstream person detections, an NMS suppression, a box outside the source image, a box "
                   "in the pad area",
           "source": "parity.md step 2"},
    "G3": {"step": "parity step 3", "kind": "measured, no pass gate",
           "rule": "max and p99 |ONNX - upstream rows| on the upstream tensor (boxes px, scores); all anchors, "
                   "upstream score > 0.01, > 0.3; TF32 on (D14); TF32 off as a diagnostic",
           "source": "parity.md step 3"},
    "G4": {"step": "parity step 5 (decode alone)", "kind": "floor",
           "rule": "NmsDecoder on the upstream rows == upstream person detections: same anchors except an "
                   "upstream score == float32(nms.score_threshold); scores bit-equal; boxes within "
                   f"{ULP_FACTOR} float32 spacings; class 0; at confidence 0 and at confidence_threshold_default",
           "source": "float32 rounding of the upstream rescale; user ruling: strict '>' against upstream '>=' "
                     "is out of scope"},
    "G5a": {"step": "parity step 5 (sidecar path)", "kind": "floor",
            "rule": "sidecar path == NmsDecoder on the ONNX outputs of the upstream tensor, bit for bit, on "
                    "each image with G1 == 0; else each difference explained by the row difference",
            "source": "parity.md step 5 ('The error above that change comes from the sidecar path')"},
    "G5c": {"step": "parity step 5 (export-error change)", "kind": "floor",
            "rule": "NmsDecoder on the ONNX outputs of the upstream tensor against the upstream person "
                    "detections: matched boxes within row difference x unprojection scale x "
                    f"{SCALE_SLACK} + {ULP_FACTOR} spacings, scores equal to their rows; each unpaired anchor "
                    f"has a cause in the row difference (threshold, IoU straddle or within {IOU_NOISE}, "
                    "order flip, cascade)",
            "source": "parity.md step 5 ('Compare each result with the change that the export error of "
                      "step 3 causes')"},
    "G6": {"step": "parity step 8", "kind": "check of the phase-1 batch-conversion report",
           "rule": "batch/report.json: converts, V3 and V5 pass on each tuple, source sha256 == sidecar "
                   "sha256; the runs use the published b3 files with the sidecar sha256, input and output shapes",
           "source": "parity.md step 8; common.batch_conversion authoring guidance (tolerance unchanged)"},
}

_PLACEHOLDERS: list[tuple[Path, str]] = []


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def log(message: str) -> None:
    print(message, flush=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def set_placeholders(coco_root: Path, out_dir: Path) -> None:
    _PLACEHOLDERS.clear()
    _PLACEHOLDERS.extend([(out_dir.resolve(), "<out_dir>"), (coco_root.resolve(), "<coco_root>"), (REPO, "")])


def public(path: Path | str) -> str:
    """Return a path for the results: relative to the repository or with a placeholder."""
    resolved = Path(path).resolve()
    for root, label in _PLACEHOLDERS:
        try:
            relative = resolved.relative_to(root).as_posix()
        except ValueError:
            continue
        return f"{label}/{relative}" if label else relative
    return f"<outside>/{resolved.name}"


def git(*args: str) -> str:
    result = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True)
    return result.stdout.rstrip() if result.returncode == 0 else ""


def script_record(path: Path) -> dict[str, Any]:
    relative = path.resolve().relative_to(REPO).as_posix()
    return {"path": relative, "sha256": sha256_file(path),
            "git_blob": git("hash-object", "--", str(path.resolve())).strip(),
            "committed": bool(git("ls-files", relative))}


def version_of(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def host_versions() -> dict[str, str]:
    import cv2
    import onnx
    import onnxruntime as ort
    import yaml

    return {
        "python": platform.python_version(),
        "os": f"{platform.system()} {platform.release()}",
        "numpy": np.__version__,
        "onnxruntime": ort.__version__,
        "onnxruntime-gpu (distribution)": version_of("onnxruntime-gpu"),
        "onnx": onnx.__version__,
        "opencv": cv2.__version__,
        "pyyaml": yaml.__version__,
    }


def gpu_record() -> dict[str, str]:
    result = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                            capture_output=True, text=True)
    if result.returncode != 0 or not result.stdout.strip():
        return {"name": "unknown", "driver": "unknown"}
    name, driver = (part.strip() for part in result.stdout.strip().splitlines()[0].split(",", 1))
    return {"name": name, "driver": driver}


def image_record(image: str) -> dict[str, Any]:
    result = subprocess.run(["docker", "image", "inspect", "--format", "{{json .Id}} {{json .RepoDigests}}", image],
                            capture_output=True, text=True)
    if result.returncode != 0:
        return {"ref": image, "id": None, "repo_digests": None, "note": "docker image inspect failed"}
    image_id, digests = result.stdout.strip().split(" ", 1)
    return {"ref": image, "id": json.loads(image_id), "repo_digests": json.loads(digests)}


def stats(values: np.ndarray) -> dict[str, Any]:
    flat = np.asarray(values, np.float64).reshape(-1)
    if not flat.size:
        return {"count": 0}
    return {"count": int(flat.size), "max": float(flat.max()), "p99": float(np.percentile(flat, 99)),
            "median": float(np.median(flat))}


def load_sidecar(path: Path) -> dict[str, Any]:
    import yaml

    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def size_resize(sidecar: Mapping[str, Any], size: str) -> dict[str, Any]:
    """Return the ``input.resize`` block of a size: the family block with the size override."""
    family = dict(sidecar["input"]["resize"])
    family.update(sidecar["sizes"][size]["input"].get("resize", {}))
    return family


def target_hw(sidecar: Mapping[str, Any], size: str) -> tuple[int, int]:
    """``target_size`` is ``[T_h, T_w]``."""
    height, width = (int(v) for v in size_resize(sidecar, size)["target_size"])
    return height, width


def iou_one(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """The IoU of one xyxy box with each row of ``boxes``, in float64, with no '+1' area."""
    box = np.asarray(box, np.float64)
    boxes = np.asarray(boxes, np.float64).reshape(-1, 4)
    ix1 = np.maximum(box[0], boxes[:, 0])
    iy1 = np.maximum(box[1], boxes[:, 1])
    ix2 = np.minimum(box[2], boxes[:, 2])
    iy2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area = max(box[2] - box[0], 0) * max(box[3] - box[1], 0)
    areas = np.clip(boxes[:, 2] - boxes[:, 0], 0, None) * np.clip(boxes[:, 3] - boxes[:, 1], 0, None)
    union = area + areas - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(union > 0, inter / union, 0.0)


def ulp_bound(values: np.ndarray) -> np.ndarray:
    magnitude = np.maximum(np.abs(np.asarray(values, np.float64)), 1.0).astype(np.float32)
    return ULP_FACTOR * np.spacing(magnitude).astype(np.float64)


# ---------------------------------------------------------------------------
# Subcommand: images
# ---------------------------------------------------------------------------


def coco_image_path(coco_root: Path, name: str) -> Path:
    return coco_root / "coco" / "images" / "val2017" / name


def make_synthetic(spec: Mapping[str, Any], coco_root: Path) -> np.ndarray:
    import cv2

    from onnx_runtime.preprocess import load_image_bgr

    sources = [load_image_bgr(coco_image_path(coco_root, name)) for name in spec.get("from", [])]
    op = spec["op"]
    if op == "resize":
        width, height = spec["size"]
        return cv2.resize(sources[0], (width, height), interpolation=cv2.INTER_AREA)
    if op == "hconcat":
        height = spec["height"]
        parts = [cv2.resize(image, (int(round(image.shape[1] * height / image.shape[0])), height),
                            interpolation=cv2.INTER_AREA) for image in sources]
        return np.ascontiguousarray(np.concatenate(parts, axis=1))
    if op == "vconcat":
        width = spec["width"]
        parts = [cv2.resize(image, (width, int(round(image.shape[0] * width / image.shape[1]))),
                            interpolation=cv2.INTER_AREA) for image in sources]
        return np.ascontiguousarray(np.concatenate(parts, axis=0))
    if op == "crop":
        x1, y1, x2, y2 = spec["box"]
        return np.ascontiguousarray(sources[0][y1:y2, x1:x2])
    if op == "flat":
        width, height = spec["size"]
        return np.full((height, width, 3), spec["value"], np.uint8)
    raise ValueError(f"unknown synthetic op {op!r}")


def run_images(out_dir: Path, coco_root: Path) -> dict[str, Any]:
    import cv2

    from yolox_person.identity import BY_SIZE

    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for name, reason in COCO_IMAGES:
        path = coco_image_path(coco_root, name)
        entries.append({"key": "coco_" + Path(name).stem, "kind": "coco", "file": name, "reason": reason,
                        "host_path": str(path), "path": f"/coco/coco/images/val2017/{name}",
                        "sha256": sha256_file(path)})
    for spec in SYNTHETIC:
        image = make_synthetic(spec, coco_root)
        path = images_dir / f"{spec['key']}.png"
        if not cv2.imwrite(str(path), image):
            raise SystemExit(f"cannot write {public(path)}")
        entries.append({"key": spec["key"], "kind": "synthetic", "file": path.name, "reason": spec["reason"],
                        "recipe": {k: v for k, v in spec.items() if k not in ("key", "reason")},
                        "host_path": str(path), "path": f"/out/images/{path.name}", "sha256": sha256_file(path),
                        "shape": list(image.shape)})
    if len(entries) % BATCH:
        raise SystemExit(f"the image count {len(entries)} is not a multiple of the batch {BATCH}")
    sizes = []
    for size in SIZES:
        identity = BY_SIZE[size]
        sizes.append({"size": size,
                      "model_cfg": "/repo/" + identity.model_cfg_path.resolve().relative_to(REPO).as_posix(),
                      "weights": f"/data/pth/{identity.weights}"})
    job = {"images": [{"key": e["key"], "path": e["path"]} for e in entries], "sizes": sizes}
    (out_dir / "job.json").write_text(json.dumps(job, indent=1), encoding="utf-8")
    manifest = [{k: v for k, v in e.items() if k != "host_path"} for e in entries]
    (out_dir / "images.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    log(f"images: {len(entries)} images, job {public(out_dir / 'job.json')}")
    return {"entries": entries, "job": job}


def load_entries(out_dir: Path, coco_root: Path) -> list[dict[str, Any]]:
    manifest = json.loads((out_dir / "images.json").read_text(encoding="utf-8"))
    for entry in manifest:
        if entry["kind"] == "coco":
            entry["host_path"] = str(coco_image_path(coco_root, entry["file"]))
        else:
            entry["host_path"] = str(out_dir / "images" / entry["file"])
        if sha256_file(Path(entry["host_path"])) != entry["sha256"]:
            raise SystemExit(f"the image {entry['key']} changed after the images step")
    return manifest


# ---------------------------------------------------------------------------
# Subcommand: container
# ---------------------------------------------------------------------------


def run_container(out_dir: Path, coco_root: Path, image: str) -> None:
    record = image_record(image)
    if record["id"] is None:
        raise SystemExit(f"the image {image} is not available locally. This script does not pull an image.")
    command = [
        "docker", "run", "--rm", "--pull", "never", "--network", "none", "--gpus", "all", "--shm-size", "2g",
        "--entrypoint", "python3",
        "-e", "TZ=UTC", "-e", "PYTHONUNBUFFERED=1", "-e", "PYTHONDONTWRITEBYTECODE=1",
        "-v", f"{REPO}:/repo:ro",
        "-v", f"{coco_root.resolve()}:/coco:ro",
        "-v", f"{out_dir.resolve()}:/out",
        image,
        "/repo/" + WORKER.relative_to(REPO).as_posix(),
        "--job", "/out/job.json",
        "--out", "/out/worker",
    ]
    log(f"container: image {image} ({record['id']})")
    started = time.perf_counter()
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                               encoding="utf-8", errors="replace")
    assert process.stdout is not None
    for line in process.stdout:
        print(line, end="", flush=True)
    code = process.wait()
    if code != 0:
        raise SystemExit(f"the worker failed (exit {code})")
    log(f"container: done in {time.perf_counter() - started:.0f} s")


# ---------------------------------------------------------------------------
# Subcommand: run (host part and gates)
# ---------------------------------------------------------------------------


class Upstream:
    """The worker data of one size."""

    def __init__(self, path: Path) -> None:
        with np.load(path) as data:
            self.data = {key: data[key] for key in data.files}

    def get(self, key: str, name: str) -> np.ndarray:
        return self.data[f"{key}__{name}"]

    def person(self, key: str, prefix: str = "") -> dict[str, np.ndarray]:
        """The upstream final detections with label 0, with their anchor index."""
        labels = self.get(key, prefix + "det_labels")
        keep = self.get(key, prefix + "keep")
        cand = self.get(key, "cand_index" if not prefix else "cand_index_off")
        anchors = cand[keep] if keep.size else np.zeros(0, np.int64)
        mask = labels == 0
        return {"anchors": anchors[mask], "boxes": self.get(key, prefix + "det_boxes")[mask],
                "scores": self.get(key, prefix + "det_scores")[mask], "other_labels": int((~mask).sum()),
                "all_anchors": anchors, "all_labels": labels}


def tf32_off_session(onnx_path: Path) -> Any:
    """A CUDA session of a file with ``use_tf32`` 0, for the step-3 diagnostic only.

    It is made as ``create_session`` makes a CUDA session on device 0: ``preload_dlls`` first,
    ``ORT_ENABLE_ALL`` and the options of ``provider_options("cuda")``. It adds ``use_tf32`` 0.
    """
    import onnxruntime as ort

    from onnx_runtime.providers import provider_options
    from onnx_runtime.session import preload_dlls

    preload_dlls(ort)
    session_options = ort.SessionOptions()
    session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options = {**provider_options("cuda"), "use_tf32": "0"}
    session = ort.InferenceSession(str(onnx_path), sess_options=session_options,
                                   providers=[("CUDAExecutionProvider", options), "CPUExecutionProvider"])
    if session.get_providers()[0] != "CUDAExecutionProvider":
        raise SystemExit("the TF32-off session does not run on CUDA")
    effective = session.get_provider_options().get("CUDAExecutionProvider", {})
    if effective.get("use_tf32") != "0":
        raise SystemExit("the TF32-off session does not have use_tf32 0")
    return session


def run_onnx(session: Any, input_name: str, output_names: Sequence[str],
             tensors: Sequence[np.ndarray]) -> list[tuple[np.ndarray, np.ndarray]]:
    """Run the images in batches of ``BATCH``, in order. Return ``(boxes [A, 4], scores [A])`` per image."""
    rows = []
    for start in range(0, len(tensors), BATCH):
        batch = np.ascontiguousarray(np.stack(tensors[start:start + BATCH]), dtype=np.float32)
        boxes, scores = session.run(list(output_names), {input_name: batch})
        for index in range(batch.shape[0]):
            rows.append((np.asarray(boxes[index], np.float32), np.asarray(scores[index], np.float32)))
    return rows


def decode_one(decoder: Any, boxes: np.ndarray, scores: np.ndarray, meta: Sequence[int]) -> dict[str, np.ndarray]:
    """Decode one image with ``NmsDecoder``. Also recover the anchor index of each kept row.

    The public call gives the boxes, the scores and the classes. A second run of the same decode graph
    gives the selected rows, in the same order as the call (the code of ``NmsDecoder.__call__``). The
    function checks that the two runs agree.
    """
    b = np.ascontiguousarray(boxes[None], np.float32)
    s = np.ascontiguousarray(scores[None], np.float32)
    out_boxes, out_scores, out_classes = decoder(b, s, [tuple(int(v) for v in meta)])[0]
    selected, _, det_scores = decoder.session.run(None, {"boxes": b, "scores": s, **decoder._feeds})
    mine = np.flatnonzero(selected[:, 0] == 0)
    order = mine[np.argsort(-det_scores[mine], kind="stable")]
    if decoder.top_k:
        order = order[: decoder.top_k]
    anchors = selected[order, 2].astype(np.int64)
    if not np.array_equal(det_scores[order], out_scores) or not np.array_equal(scores[anchors], out_scores):
        raise SystemExit("the anchor recovery of NmsDecoder does not agree with its call")
    return {"anchors": anchors, "boxes": np.asarray(out_boxes, np.float32), "scores": np.asarray(out_scores),
            "classes": np.asarray(out_classes)}


def compare_exact(side: Mapping[str, np.ndarray], up: Mapping[str, np.ndarray], equality_score: float | None,
                  ) -> dict[str, Any]:
    """G4: the decode of the upstream rows against the upstream person detections."""
    s_index = {int(a): i for i, a in enumerate(side["anchors"])}
    u_index = {int(a): i for i, a in enumerate(up["anchors"])}
    only_side = sorted(set(s_index) - set(u_index))
    only_up = sorted(set(u_index) - set(s_index))
    allowed = []
    if equality_score is not None:
        allowed = [a for a in only_up if up["scores"][u_index[a]] == np.float32(equality_score)]
    common = sorted(set(s_index) & set(u_index))
    score_bad = 0
    box_bad = 0
    max_box = 0.0
    for a in common:
        si, ui = s_index[a], u_index[a]
        if side["scores"][si] != up["scores"][ui]:
            score_bad += 1
        diff = np.abs(side["boxes"][si].astype(np.float64) - up["boxes"][ui].astype(np.float64))
        max_box = max(max_box, float(diff.max()))
        if np.any(diff > ulp_bound(up["boxes"][ui])):
            box_bad += 1
    classes_bad = int(np.count_nonzero(side["classes"] != 0)) if side["classes"].size else 0
    unexplained_up = [a for a in only_up if a not in allowed]
    passed = not only_side and not unexplained_up and score_bad == 0 and box_bad == 0 and classes_bad == 0
    return {"pass": passed, "rows_side": len(s_index), "rows_upstream": len(u_index), "matched": len(common),
            "only_side": only_side, "only_upstream": only_up, "threshold_equality": allowed,
            "score_not_equal": score_bad, "box_over_tolerance": box_bad, "max_box_diff_px": max_box,
            "class_not_0": classes_bad}


def unpaired_causes(anchor: int, rows_a: tuple[np.ndarray, np.ndarray], rows_b: tuple[np.ndarray, np.ndarray],
                    threshold: float, a_ge: bool, iou_threshold: float, unpaired: set[int]) -> list[str]:
    """G5c (b): the causes in the row difference of an anchor that only one side keeps."""
    boxes_a, scores_a = rows_a
    boxes_b, scores_b = rows_b
    pass_a = scores_a >= np.float32(threshold) if a_ge else scores_a > np.float32(threshold)
    pass_b = scores_b > np.float32(threshold)
    causes = []
    if pass_a[anchor] != pass_b[anchor]:
        causes.append("threshold")
    others = np.flatnonzero(pass_a | pass_b)
    others = others[others != anchor]
    if others.size:
        iou_a = iou_one(boxes_a[anchor], boxes_a[others])
        iou_b = iou_one(boxes_b[anchor], boxes_b[others])
        straddle = ((iou_a > iou_threshold) != (iou_b > iou_threshold)) | (np.abs(iou_a - iou_threshold) < IOU_NOISE) \
            | (np.abs(iou_b - iou_threshold) < IOU_NOISE)
        if straddle.any():
            causes.append("iou")
        overlap = (iou_a > iou_threshold) | (iou_b > iou_threshold)
        order_a = np.sign(scores_a[anchor].astype(np.float64) - scores_a[others].astype(np.float64))
        order_b = np.sign(scores_b[anchor].astype(np.float64) - scores_b[others].astype(np.float64))
        if (overlap & (order_a != order_b)).any():
            causes.append("order")
        if (overlap & np.isin(others, list(unpaired))).any():
            causes.append("cascade")
    return causes


def compare_explained(side: Mapping[str, np.ndarray], side_rows: tuple[np.ndarray, np.ndarray],
                      ref: Mapping[str, np.ndarray], ref_rows: tuple[np.ndarray, np.ndarray], ref_ge: bool,
                      threshold: float, iou_threshold: float, scale: float, equality_score: float | None,
                      ) -> dict[str, Any]:
    """G5a (nonzero G1) and G5c: the differences of two decodes, explained by their row difference."""
    s_index = {int(a): i for i, a in enumerate(side["anchors"])}
    r_index = {int(a): i for i, a in enumerate(ref["anchors"])}
    common = sorted(set(s_index) & set(r_index))
    only_side = sorted(set(s_index) - set(r_index))
    only_ref = sorted(set(r_index) - set(s_index))
    unpaired = set(only_side) | set(only_ref)
    score_bad = 0
    box_bad = 0
    box_diffs = []
    score_diffs = []
    for a in common:
        si, ri = s_index[a], r_index[a]
        if side["scores"][si] != side_rows[1][a] or ref["scores"][ri] != ref_rows[1][a]:
            score_bad += 1
        score_diffs.append(abs(float(side["scores"][si]) - float(ref["scores"][ri])))
        diff = np.abs(side["boxes"][si].astype(np.float64) - ref["boxes"][ri].astype(np.float64))
        row_diff = np.abs(side_rows[0][a].astype(np.float64) - ref_rows[0][a].astype(np.float64))
        bound = row_diff * scale * SCALE_SLACK + ulp_bound(np.maximum(np.abs(side["boxes"][si]),
                                                                      np.abs(ref["boxes"][ri])))
        box_diffs.append(float(diff.max()))
        if np.any(diff > bound):
            box_bad += 1
    causes: dict[str, list[str]] = {}
    equality = []
    unexplained = []
    for a in sorted(unpaired):
        if equality_score is not None and a in r_index and ref_ge \
                and ref["scores"][r_index[a]] == np.float32(equality_score):
            equality.append(a)
            continue
        found = unpaired_causes(a, ref_rows, side_rows, threshold, ref_ge, iou_threshold, unpaired)
        causes[str(a)] = found
        if not found:
            unexplained.append(a)
    classes_bad = int(np.count_nonzero(side["classes"] != 0)) if side["classes"].size else 0
    passed = score_bad == 0 and box_bad == 0 and not unexplained and classes_bad == 0
    return {"pass": passed, "rows_side": len(s_index), "rows_reference": len(r_index), "matched": len(common),
            "only_side": only_side, "only_reference": only_ref, "threshold_equality": equality,
            "causes": causes, "unexplained": unexplained, "score_not_row": score_bad, "box_over_bound": box_bad,
            "max_box_diff_px": max(box_diffs) if box_diffs else 0.0,
            "max_score_diff": max(score_diffs) if score_diffs else 0.0, "class_not_0": classes_bad}


def same_bits(first: Mapping[str, np.ndarray], second: Mapping[str, np.ndarray]) -> bool:
    return (np.array_equal(first["anchors"], second["anchors"]) and np.array_equal(first["boxes"], second["boxes"])
            and np.array_equal(first["scores"], second["scores"]) and np.array_equal(first["classes"], second["classes"]))


def letterbox_branches(width: int, height: int, target: tuple[int, int], rounding: str) -> dict[str, Any]:
    """The letterbox branch of one image, with the formulas of the spec (as the host code computes them)."""
    from onnx_runtime.preprocess import round_size

    target_h, target_w = target
    scale = min(target_w / width, target_h / height)
    exact_w, exact_h = width * scale, height * scale
    short_exact = exact_h if width >= height else exact_w
    fraction = short_exact - np.floor(short_exact)
    new_w = max(1, round_size(exact_w, rounding))
    new_h = max(1, round_size(exact_h, rounding))
    if fraction == 0:
        frac_class = "integer"
    elif fraction == 0.5:
        frac_class = "equal_0.5"
    elif fraction < 0.5:
        frac_class = "below_0.5"
    else:
        frac_class = "above_0.5"
    return {
        "orientation": "landscape" if width > height else "portrait" if height > width else "square",
        "scale": scale, "scale_class": "downscale" if scale < 1 else "upscale" if scale > 1 else "one",
        "short_side_exact": short_exact, "fraction_class": frac_class, "new_w": new_w, "new_h": new_h,
        "pad_gap_w": target_w - new_w, "pad_gap_h": target_h - new_h,
        "odd_pad_gap": bool((target_w - new_w) % 2 or (target_h - new_h) % 2),
    }


def g1_variants(sidecar: Mapping[str, Any], resize: Mapping[str, Any]) -> dict[str, tuple[dict[str, Any], str, str]]:
    """The negative controls of G1: (resize block, normalization, color_format) with one wrong value."""
    normalization = sidecar["input"]["normalization"]
    color = sidecar["input"]["color_format"]
    variants = {
        "rounding: half_even": ({**resize, "rounding": "half_even"}, normalization, color),
        "pad_position: center": ({**resize, "pad_position": "center"}, normalization, color),
        "pad_value: 0": ({**resize, "pad_value": 0}, normalization, color),
        "interpolation: area": ({**resize, "interpolation": "area"}, normalization, color),
        "color_format: rgb": (dict(resize), normalization, "rgb" if color == "bgr" else "bgr"),
        "normalization: imagenet_bgr": (dict(resize), "imagenet_bgr", color),
    }
    return {name: value for name, value in variants.items()
            if not (name.startswith("normalization") and normalization == "imagenet_bgr")}


def center_meta(meta: Sequence[int], target: tuple[int, int]) -> tuple[int, ...]:
    """The meta with the pad offsets of ``pad_position: center`` (a negative control of G4)."""
    left, top, new_w, new_h, src_w, src_h = (int(v) for v in meta)
    target_h, target_w = target
    return ((target_w - new_w) // 2, (target_h - new_h) // 2, new_w, new_h, src_w, src_h)


def run_host(out_dir: Path, coco_root: Path, sidecar_path: Path, batch_report: Path, sizes: Sequence[str],
             image: str) -> int:
    import onnx

    from onnx_runtime.decode_nms import NmsDecoder
    from onnx_runtime.preprocess import letterbox, load_image_bgr, make_normalizer
    from onnx_runtime.session import create_session

    started = time.perf_counter()
    sidecar = load_sidecar(sidecar_path)
    decode = sidecar["object"]["decode"]
    classes = sidecar["object"]["classes"]
    if decode.get("selection") != "nms":
        raise SystemExit("the sidecar decode is not selection: nms")
    nms = decode["nms"]
    score_threshold = float(nms["score_threshold"])
    iou_threshold = float(nms["iou_threshold"])
    confidence_default = float(decode["min_score"])
    input_block = sidecar["input"]
    input_name = input_block["name"]
    output_names = [decode["boxes_output"], decode["scores_output"]]
    batch = int(sidecar["batching"]["batch"])
    if batch != BATCH:
        raise SystemExit(f"the sidecar batch is {batch}; this script runs batches of {BATCH}")
    entries = load_entries(out_dir, coco_root)
    worker_dir = out_dir / "worker"
    worker_info = json.loads((worker_dir / "worker.json").read_text(encoding="utf-8"))
    with np.load(worker_dir / "decoded.npz") as data:
        decoded = {key: data[key] for key in data.files}

    results: dict[str, Any] = {"sizes": {}, "images": [], "host_decode": {}}
    # Host decode against the worker decode (data, no gate).
    for entry in entries:
        host_image = load_image_bgr(entry["host_path"])
        up_image = decoded[entry["key"]]
        same_shape = host_image.shape == up_image.shape
        diff = int(np.abs(host_image.astype(np.int16) - up_image.astype(np.int16)).max()) if same_shape else None
        results["host_decode"][entry["key"]] = {"same_shape": same_shape, "max_abs_diff": diff}

    def decoder_for(block: Mapping[str, Any], confidence: float | None) -> Any:
        return NmsDecoder(block, score_rank=2, classes=classes, confidence_threshold=confidence, provider="cuda")

    nc_blocks = {
        "nms.iou_threshold: 0.6": {**decode, "nms": {**nms, "iou_threshold": 0.6}},
        "nms.score_threshold: 0.05": {**decode, "nms": {**nms, "score_threshold": 0.05}},
        "clamp_boxes: true": {**decode, "clamp_boxes": True},
    }
    decoder_0 = decoder_for(decode, 0.0)
    decoder_default = decoder_for(decode, None)
    if decoder_default.confidence_threshold != confidence_default:
        raise SystemExit("NmsDecoder does not read min_score")
    nc_decoders = {name: decoder_for(block, 0.0) for name, block in nc_blocks.items()}
    threshold_of = {"confidence 0": (decoder_0, score_threshold, score_threshold),
                    "confidence default": (decoder_default, max(score_threshold, confidence_default), None)}

    for size in sizes:
        log(f"size {size}")
        upstream = Upstream(worker_dir / f"upstream_{size}.npz")
        target = target_hw(sidecar, size)
        resize = size_resize(sidecar, size)
        normalize = make_normalizer(input_block["normalization"], input_block["color_format"])
        record: dict[str, Any] = {"target_hw": list(target), "images": {}, "precisions": {}}
        host_tensors, up_tensors, metas = [], [], []
        g1_ok = True
        g1_nonzero: dict[str, Any] = {}
        variant_specs = g1_variants(sidecar, resize)
        variant_tensors: dict[str, list[np.ndarray]] = {name: [] for name in variant_specs}
        variant_fail: dict[str, list[str]] = {name: [] for name in variant_specs}
        for entry in entries:
            key = entry["key"]
            source = decoded[key]
            canvas, meta = letterbox(source, target, resize)
            tensor = normalize(canvas)
            up_canvas = upstream.get(key, "canvas")
            up_tensor = np.ascontiguousarray(up_canvas.astype(np.float32).transpose(2, 0, 1))
            if not bool(upstream.get(key, "tensor_equal")):
                raise SystemExit(f"{size} {key}: the worker tensor is not the canvas")
            diff = float(np.abs(tensor - up_tensor).max())
            resized = [int(v) for v in upstream.get(key, "resized_hw")]
            sizes_equal = resized == [meta.new_h, meta.new_w]
            ok = diff == 0 and sizes_equal
            if not ok:
                # The source image is the worker decode on both sides. With equal sizes, a difference only
                # inside the resized region is a difference of cv2.resize (OpenCV 5.0.0 against 4.5.4).
                outside = np.abs(tensor - up_tensor)
                outside[:, meta.top:meta.top + meta.new_h, meta.left:meta.left + meta.new_w] = 0
                cause_ok = sizes_equal and float(outside.max()) == 0
                g1_nonzero[key] = {"max_abs_diff": diff, "sizes_equal": sizes_equal,
                                   "values_differ": int(np.count_nonzero(tensor != up_tensor)),
                                   "cause": "cv2.resize of two OpenCV builds" if cause_ok else "unexplained"}
                g1_ok = g1_ok and cause_ok
            branches = letterbox_branches(source.shape[1], source.shape[0], target, resize["rounding"])
            record["images"][key] = {"g1_max_abs_diff": diff, "g1_sizes_equal": sizes_equal,
                                     "letterbox": branches,
                                     "meta": [int(v) for v in meta],
                                     "scale_factor_upstream": upstream.get(key, "scale_factor").tolist()}
            host_tensors.append(tensor)
            up_tensors.append(up_tensor)
            metas.append(tuple(int(v) for v in meta))
            for name, (v_resize, v_norm, v_color) in variant_specs.items():
                v_canvas, _ = letterbox(source, target, v_resize)
                v_tensor = make_normalizer(v_norm, v_color)(v_canvas)
                variant_tensors[name].append(v_tensor)
                if float(np.abs(v_tensor - up_tensor).max()) != 0:
                    variant_fail[name].append(key)
        record["G1"] = {"pass": g1_ok, "nonzero": g1_nonzero,
                        "max_abs_diff": max(r["g1_max_abs_diff"] for r in record["images"].values())}
        record["G1_controls"] = {name: {"fails_gate": bool(keys), "images_nonzero": keys}
                                 for name, keys in variant_fail.items()}

        # Upstream rows and detections.
        torch_rows = {e["key"]: (upstream.get(e["key"], "boxes"), upstream.get(e["key"], "scores")) for e in entries}
        torch_rows_off = {e["key"]: (upstream.get(e["key"], "boxes_off"), upstream.get(e["key"], "scores_off"))
                          for e in entries}
        up_person = {e["key"]: upstream.person(e["key"]) for e in entries}

        # G2 detector branches and other upstream data.
        for entry in entries:
            key = entry["key"]
            person = up_person[key]
            img = record["images"][key]
            meta = metas[[e["key"] for e in entries].index(key)]
            left, top, new_w, new_h, src_w, src_h = meta
            boxes = person["boxes"].astype(np.float64)
            outside = int(np.count_nonzero((boxes[:, 0] < 0) | (boxes[:, 1] < 0) | (boxes[:, 2] > src_w)
                                           | (boxes[:, 3] > src_h))) if boxes.size else 0
            model_boxes = torch_rows[key][0][person["anchors"]] if person["anchors"].size else np.zeros((0, 4))
            in_pad = int(np.count_nonzero((model_boxes[:, 2] > left + new_w) | (model_boxes[:, 3] > top + new_h))) \
                if model_boxes.size else 0
            cand = upstream.get(key, "cand_index")
            labels = upstream.get(key, "labels")
            person_cands = cand[labels[cand] == 0] if cand.size else cand
            scores = torch_rows[key][1]
            img["upstream"] = {
                "person_detections": int(person["anchors"].size),
                "person_detections_above_default": int(np.count_nonzero(person["scores"] > np.float32(confidence_default))),
                "other_label_detections": person["other_labels"],
                "person_candidates": int(person_cands.size),
                "suppressed_person_candidates": int(person_cands.size - person["anchors"].size),
                "boxes_outside_source": outside,
                "boxes_in_pad_area": in_pad,
                "candidates_at_score_threshold": int(np.count_nonzero(scores == np.float32(score_threshold))),
                "detections_at_score_threshold": int(np.count_nonzero(person["scores"] == np.float32(score_threshold))),
                "detections_at_confidence_default": int(np.count_nonzero(person["scores"] == np.float32(confidence_default))),
            }
            # NMS space (data): candidate pairs on different sides of the IoU threshold in model and source pixels.
            straddles = 0
            closest = None
            if person_cands.size > 1:
                cand_list = list(cand)
                rows_model = torch_rows[key][0][person_cands]
                nms_boxes = upstream.get(key, "nms_boxes")
                rows_source = nms_boxes[[cand_list.index(a) for a in person_cands]]
                for i in range(len(person_cands) - 1):
                    iou_m = iou_one(rows_model[i], rows_model[i + 1:])
                    iou_s = iou_one(rows_source[i], rows_source[i + 1:])
                    straddles += int(np.count_nonzero((iou_m > iou_threshold) != (iou_s > iou_threshold)))
                    near = float(np.min(np.abs(np.concatenate([iou_m, iou_s]) - iou_threshold)))
                    closest = near if closest is None else min(closest, near)
            img["upstream"]["nms_space_straddles"] = straddles
            img["upstream"]["nms_closest_iou_to_threshold"] = closest

        # G4: the decode alone, on the upstream rows.
        g4: dict[str, Any] = {}
        for label, (decoder, _, equality) in threshold_of.items():
            per_image = {}
            for index, entry in enumerate(entries):
                key = entry["key"]
                side = decode_one(decoder, *torch_rows[key], metas[index])
                up = dict(up_person[key])
                if label == "confidence default":
                    mask = up["scores"] > np.float32(confidence_default)
                    up = {k: (v[mask] if isinstance(v, np.ndarray) and v.shape[:1] == mask.shape else v)
                          for k, v in up.items()}
                per_image[key] = compare_exact(side, up, equality)
            g4[label] = {"pass": all(r["pass"] for r in per_image.values()), "images": per_image}
        record["G4"] = g4
        g4_controls = {}
        for name, decoder in nc_decoders.items():
            fails = [e["key"] for i, e in enumerate(entries)
                     if not compare_exact(decode_one(decoder, *torch_rows[e["key"]], metas[i]), up_person[e["key"]],
                                          score_threshold)["pass"]]
            g4_controls[name] = {"fails_gate": bool(fails), "images_failed": fails}
        fails = [e["key"] for i, e in enumerate(entries)
                 if not compare_exact(decode_one(decoder_0, *torch_rows[e["key"]], center_meta(metas[i], target)),
                                      up_person[e["key"]], score_threshold)["pass"]]
        g4_controls["unprojection with pad_position: center offsets"] = {"fails_gate": bool(fails),
                                                                         "images_failed": fails}
        record["G4_controls"] = g4_controls

        # The ONNX runs: G6 file checks, G3, G5a, G5c.
        for precision in PRECISIONS:
            artifact = sidecar["sizes"][size]["onnx"]["precision_artifacts"][precision]
            path = EXPORTS / artifact["filename"]
            prec: dict[str, Any] = {"file": public(path)}
            file_sha = sha256_file(path)
            model = onnx.load(str(path), load_external_data=False)
            graph_inputs = [i for i in model.graph.input if i.name not in {t.name for t in model.graph.initializer}]
            in_shape = [d.dim_value for d in graph_inputs[0].type.tensor_type.shape.dim]
            out_shapes = {o.name: [d.dim_value for d in o.type.tensor_type.shape.dim] for o in model.graph.output}
            expected_shapes = sidecar["sizes"][size]["onnx"]["output_shapes"]
            prec["G6_file"] = {
                "sha256_equal": file_sha == artifact["sha256"],
                "input_name_equal": graph_inputs[0].name == input_name,
                "input_shape": in_shape,
                "input_shape_ok": in_shape == [batch, 3, target[0], target[1]],
                "output_shapes": [out_shapes.get(name) for name in output_names],
                "output_shapes_ok": [out_shapes.get(name) for name in output_names] == expected_shapes,
            }
            del model
            bundle = create_session(path, provider="cuda", precision=precision, batch_size=batch,
                                    run_first_inference=False)
            prec["providers"] = bundle.providers
            prec["provider_options"] = {k: v for k, v in bundle.provider_options.items() if "path" not in k}
            session = bundle.session
            host_rows = run_onnx(session, input_name, output_names, host_tensors)
            up_rows = run_onnx(session, input_name, output_names, up_tensors)
            nc_rows = run_onnx(session, input_name, output_names, variant_tensors["normalization: imagenet_bgr"]) \
                if "normalization: imagenet_bgr" in variant_tensors else None
            off_rows = None
            if precision == "fp32":
                off_rows = run_onnx(tf32_off_session(path), input_name, output_names, up_tensors)
            del session, bundle

            # G3: the export error.
            box_all, score_all, box_01, score_01, box_03, score_03 = [], [], [], [], [], []
            cross = {"score_threshold": 0, "confidence_default": 0}
            off = {"box_all": [], "score_all": [], "box_01": [], "score_01": [], "torch_on_off_box": [],
                   "torch_on_off_score": [], "onnx_on_off_box": [], "onnx_on_off_score": []}
            for index, entry in enumerate(entries):
                key = entry["key"]
                t_boxes, t_scores = torch_rows[key]
                o_boxes, o_scores = up_rows[index]
                db = np.abs(o_boxes.astype(np.float64) - t_boxes).max(axis=1)
                ds = np.abs(o_scores.astype(np.float64) - t_scores)
                box_all.append(db)
                score_all.append(ds)
                m01 = t_scores > np.float32(score_threshold)
                m03 = t_scores > np.float32(0.3)
                box_01.append(db[m01])
                score_01.append(ds[m01])
                box_03.append(db[m03])
                score_03.append(ds[m03])
                cross["score_threshold"] += int(np.count_nonzero((t_scores >= np.float32(score_threshold))
                                                                 != (o_scores > np.float32(score_threshold))))
                cross["confidence_default"] += int(np.count_nonzero((t_scores > np.float32(confidence_default))
                                                                    != (o_scores > np.float32(confidence_default))))
                if off_rows is not None:
                    tb_off, ts_off = torch_rows_off[key]
                    ob_off, os_off = off_rows[index]
                    off["box_all"].append(np.abs(ob_off.astype(np.float64) - tb_off).max(axis=1))
                    off["score_all"].append(np.abs(os_off.astype(np.float64) - ts_off))
                    m = ts_off > np.float32(score_threshold)
                    off["box_01"].append(off["box_all"][-1][m])
                    off["score_01"].append(off["score_all"][-1][m])
                    off["torch_on_off_box"].append(np.abs(tb_off.astype(np.float64) - t_boxes).max(axis=1)[m01])
                    off["torch_on_off_score"].append(np.abs(ts_off.astype(np.float64) - t_scores)[m01])
                    off["onnx_on_off_box"].append(np.abs(ob_off.astype(np.float64) - o_boxes).max(axis=1)[m01])
                    off["onnx_on_off_score"].append(np.abs(os_off.astype(np.float64) - o_scores)[m01])
            cat = np.concatenate
            prec["G3"] = {
                "tf32_on": {
                    "boxes_px_all": stats(cat(box_all)), "scores_all": stats(cat(score_all)),
                    "boxes_px_score_gt_0.01": stats(cat(box_01)), "scores_score_gt_0.01": stats(cat(score_01)),
                    "boxes_px_score_gt_0.3": stats(cat(box_03)), "scores_score_gt_0.3": stats(cat(score_03)),
                    "anchors_across_score_threshold": cross["score_threshold"],
                    "anchors_across_confidence_default": cross["confidence_default"],
                },
            }
            if off_rows is not None:
                prec["G3"]["tf32_off_diagnostic"] = {name: stats(cat(values)) for name, values in off.items()}

            # Data: row scores at the thresholds.
            prec["onnx_rows_at_score_threshold"] = int(sum(np.count_nonzero(r[1] == np.float32(score_threshold))
                                                           for r in up_rows))
            prec["onnx_rows_at_confidence_default"] = int(sum(np.count_nonzero(r[1] == np.float32(confidence_default))
                                                              for r in up_rows))

            # G5a and G5c.
            for label, (decoder, threshold, equality) in threshold_of.items():
                g5a_images, g5c_images = {}, {}
                for index, entry in enumerate(entries):
                    key = entry["key"]
                    meta = metas[index]
                    left, top, new_w, new_h, src_w, src_h = meta
                    scale = max(src_w / new_w, src_h / new_h)
                    path_side = decode_one(decoder, *host_rows[index], meta)
                    reference = decode_one(decoder, *up_rows[index], meta)
                    if record["images"][key]["g1_max_abs_diff"] == 0 and record["images"][key]["g1_sizes_equal"]:
                        g5a_images[key] = {"pass": same_bits(path_side, reference), "mode": "bit for bit",
                                           "rows": int(path_side["anchors"].size)}
                    else:
                        result = compare_explained(path_side, host_rows[index], reference, up_rows[index], False,
                                                   threshold, iou_threshold, scale, None)
                        g5a_images[key] = {**result, "mode": "explained by the row difference"}
                    up = dict(up_person[key])
                    if label == "confidence default":
                        mask = up["scores"] > np.float32(confidence_default)
                        up = {k: (v[mask] if isinstance(v, np.ndarray) and v.shape[:1] == mask.shape else v)
                              for k, v in up.items()}
                    g5c_images[key] = compare_explained(reference, up_rows[index], up, torch_rows[key],
                                                        label == "confidence 0", threshold, iou_threshold, scale,
                                                        equality)
                prec.setdefault("G5a", {})[label] = {"pass": all(r["pass"] for r in g5a_images.values()),
                                                     "images": g5a_images}
                prec.setdefault("G5c", {})[label] = {"pass": all(r["pass"] for r in g5c_images.values()),
                                                     "images": g5c_images}
            # Negative controls of G5a and G5c (confidence 0).
            controls = {}
            if nc_rows is not None:
                fails = [e["key"] for i, e in enumerate(entries)
                         if not same_bits(decode_one(decoder_0, *nc_rows[i], metas[i]),
                                          decode_one(decoder_0, *up_rows[i], metas[i]))]
                controls["G5a: normalization: imagenet_bgr"] = {"fails_gate": bool(fails), "images_failed": fails}
            fails = []
            for i, e in enumerate(entries):
                left, top, new_w, new_h, src_w, src_h = metas[i]
                result = compare_explained(decode_one(nc_decoders["nms.iou_threshold: 0.6"], *up_rows[i], metas[i]),
                                           up_rows[i], up_person[e["key"]], torch_rows[e["key"]], True,
                                           score_threshold, iou_threshold, max(src_w / new_w, src_h / new_h),
                                           score_threshold)
                if not result["pass"]:
                    fails.append(e["key"])
            controls["G5c: nms.iou_threshold: 0.6"] = {"fails_gate": bool(fails), "images_failed": fails}
            prec["controls"] = controls

            # Step-5 data: the export-error change in the final outputs (confidence 0).
            g5c0 = prec["G5c"]["confidence 0"]["images"]
            prec["step5_summary"] = {
                "images_with_equal_row_count": sum(1 for r in g5c0.values() if r["rows_side"] == r["rows_reference"]),
                "rows_sidecar": sum(r["rows_side"] for r in g5c0.values()),
                "rows_upstream": sum(r["rows_reference"] for r in g5c0.values()),
                "matched": sum(r["matched"] for r in g5c0.values()),
                "only_sidecar": sum(len(r["only_side"]) for r in g5c0.values()),
                "only_upstream": sum(len(r["only_reference"]) for r in g5c0.values()),
                "threshold_equality": sum(len(r["threshold_equality"]) for r in g5c0.values()),
                "max_box_diff_px": max(r["max_box_diff_px"] for r in g5c0.values()),
                "max_score_diff": max(r["max_score_diff"] for r in g5c0.values()),
            }
            record["precisions"][precision] = prec
            log(f"  {size} {precision}: G5a {prec['G5a']['confidence 0']['pass']}/"
                f"{prec['G5a']['confidence default']['pass']}, G5c {prec['G5c']['confidence 0']['pass']}/"
                f"{prec['G5c']['confidence default']['pass']}, step 5 {prec['step5_summary']}")
        log(f"  {size}: G1 {record['G1']['pass']} (max {record['G1']['max_abs_diff']}), "
            f"G4 {g4['confidence 0']['pass']}/{g4['confidence default']['pass']}")
        results["sizes"][size] = record

    results["G2"] = coverage(results, entries, sizes)
    results["G6"] = batch_check(batch_report, sidecar, results, sizes)
    summary = gate_summary(results, sizes)
    document = {
        "script": "decisions/scripts/yolox_person_parity.py",
        "run": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seconds": round(time.perf_counter() - started, 1),
        "gates": GATES,
        "summary": summary,
        "sidecar": {"path": public(sidecar_path), "sha256": sha256_file(sidecar_path)},
        "batch_report": {"path": public(batch_report), "sha256": sha256_file(batch_report)},
        "images": [{k: v for k, v in e.items() if k != "host_path"} for e in entries],
        "scripts": [script_record(Path(__file__)), script_record(WORKER)],
        "host_code": {name: sha256_file(REPO / name) for name in HOST_CODE},
        "repo": {"commit": git("rev-parse", "HEAD").strip(),
                 "tracked_changes": [line[3:] for line in git("status", "--porcelain").splitlines()
                                     if line.strip() and not line.startswith("??")]},
        "host_versions": host_versions(),
        "gpu": gpu_record(),
        "docker_image": image_record(image),
        "worker": {k: v for k, v in worker_info.items() if k != "decoded_sha256"},
        "worker_decoded_sha256": worker_info.get("decoded_sha256"),
        **results,
    }
    path = out_dir / RESULTS_NAME
    path.write_text(json.dumps(document, indent=1, default=lambda v: v.item() if hasattr(v, "item") else str(v)),
                    encoding="utf-8")
    log(json.dumps(summary, indent=1))
    log(f"results: {public(path)} ({time.perf_counter() - started:.0f} s)")
    return 0 if summary["gates_pass"] else 1


def coverage(results: Mapping[str, Any], entries: Sequence[Mapping[str, Any]], sizes: Sequence[str]) -> dict[str, Any]:
    """G2: the branch coverage."""
    letterbox_needed = {"fraction_class": ("below_0.5", "above_0.5", "equal_0.5"),
                        "orientation": ("portrait", "landscape"), "scale_class": ("downscale", "upscale")}
    by_input: dict[str, dict[str, list[str]]] = {}
    detector: dict[str, dict[str, list[str]]] = {}
    passed = True
    for size in sizes:
        record = results["sizes"][size]
        input_key = "x".join(str(v) for v in record["target_hw"])
        branch = by_input.setdefault(input_key, {})
        for key, img in record["images"].items():
            lb = img["letterbox"]
            for field in letterbox_needed:
                branch.setdefault(f"{field}={lb[field]}", [])
                if key not in branch[f"{field}={lb[field]}"]:
                    branch[f"{field}={lb[field]}"].append(key)
            if lb["odd_pad_gap"]:
                branch.setdefault("odd_pad_gap", [])
                if key not in branch["odd_pad_gap"]:
                    branch["odd_pad_gap"].append(key)
        det = {"no_detection": [], "two_or_more": [], "nms_suppression": [], "box_outside_source": [],
               "box_in_pad_area": [], "no_detection_above_confidence_default": []}
        for key, img in record["images"].items():
            up = img["upstream"]
            if up["person_detections"] == 0:
                det["no_detection"].append(key)
            if up["person_detections"] >= 2:
                det["two_or_more"].append(key)
            if up["suppressed_person_candidates"] > 0:
                det["nms_suppression"].append(key)
            if up["boxes_outside_source"] > 0:
                det["box_outside_source"].append(key)
            if up["boxes_in_pad_area"] > 0:
                det["box_in_pad_area"].append(key)
            if up["person_detections_above_default"] == 0:
                det["no_detection_above_confidence_default"].append(key)
        missing = [name for name, keys in det.items() if not keys]
        detector[size] = {"branches": det, "missing": missing}
        passed = passed and not missing
    input_missing = {}
    for input_key, branch in by_input.items():
        missing = [f"{field}={value}" for field, values in letterbox_needed.items() for value in values
                   if not branch.get(f"{field}={value}")]
        if not branch.get("odd_pad_gap"):
            missing.append("odd_pad_gap")
        input_missing[input_key] = missing
        passed = passed and not missing
    return {"pass": passed, "letterbox": by_input, "letterbox_missing": input_missing, "detector": detector}


def batch_check(report_path: Path, sidecar: Mapping[str, Any], results: Mapping[str, Any],
                sizes: Sequence[str]) -> dict[str, Any]:
    """G6: the batch-conversion report of the bundle and the files of this run."""
    report = json.loads(report_path.read_text(encoding="utf-8"))
    expected = {(size, precision): sidecar["sizes"][size]["onnx"]["precision_artifacts"][precision]["sha256"]
                for size in sidecar["sizes"] for precision in sidecar["sizes"][size]["onnx"]["precision_artifacts"]}
    bad_tuples = []
    for item in report.get("tuples", []):
        key = (item["size"], item["precision"])
        ok = (item.get("v3", {}).get("result") == "pass" and item.get("v5", {}).get("result") == "pass"
              and item["source"]["sha256"] == expected.get(key))
        if not ok:
            bad_tuples.append({"size": item["size"], "precision": item["precision"], "target": item.get("target"),
                               "v3": item.get("v3", {}).get("result"), "v5": item.get("v5", {}).get("result"),
                               "source_sha256_equal": item["source"]["sha256"] == expected.get(key)})
    covered = {(item["size"], item["precision"], item.get("target")) for item in report.get("tuples", [])}
    # The verification batches 1, 2 and 6 besides S = 3 (skellytracker ADR-50BW; OpenMMLab-Exporter ADR-Z6J3).
    missing = [f"{s}/{p}/b{t}" for (s, p) in expected for t in (1, 2, 6) if (s, p, t) not in covered]
    files_ok = all(all(prec["G6_file"][k] for k in ("sha256_equal", "input_name_equal", "input_shape_ok",
                                                     "output_shapes_ok"))
                   for size in sizes for prec in results["sizes"][size]["precisions"].values())
    passed = (report.get("batch_conversion") == "converts" and not bad_tuples and not missing and files_ok)
    return {"pass": passed, "verdict": report.get("batch_conversion"), "profile_id": report.get("profile_id"),
            "S": report.get("S"), "skellytracker_commit": report.get("skellytracker_commit"),
            "versions": report.get("versions"), "tuples": len(report.get("tuples", [])), "bad_tuples": bad_tuples,
            "missing_tuples": missing, "run_files_ok": files_ok}


def gate_summary(results: Mapping[str, Any], sizes: Sequence[str]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    sizes_data = results["sizes"]
    summary["G1"] = {s: sizes_data[s]["G1"]["pass"] for s in sizes}
    summary["G1_max_abs_diff"] = {s: sizes_data[s]["G1"]["max_abs_diff"] for s in sizes}
    summary["G1_controls_fail"] = {s: {n: c["fails_gate"] for n, c in sizes_data[s]["G1_controls"].items()}
                                   for s in sizes}
    summary["G2"] = results["G2"]["pass"]
    summary["G4"] = {s: {label: sizes_data[s]["G4"][label]["pass"] for label in sizes_data[s]["G4"]} for s in sizes}
    summary["G4_threshold_equality"] = {
        s: sum(len(r["threshold_equality"]) for r in sizes_data[s]["G4"]["confidence 0"]["images"].values())
        for s in sizes}
    summary["G4_controls_fail"] = {s: {n: c["fails_gate"] for n, c in sizes_data[s]["G4_controls"].items()}
                                   for s in sizes}
    summary["G5a"] = {f"{s}/{p}": {label: d["pass"] for label, d in sizes_data[s]["precisions"][p]["G5a"].items()}
                      for s in sizes for p in sizes_data[s]["precisions"]}
    summary["G5c"] = {f"{s}/{p}": {label: d["pass"] for label, d in sizes_data[s]["precisions"][p]["G5c"].items()}
                      for s in sizes for p in sizes_data[s]["precisions"]}
    summary["controls_fail"] = {f"{s}/{p}": {n: c["fails_gate"] for n, c in
                                             sizes_data[s]["precisions"][p]["controls"].items()}
                                for s in sizes for p in sizes_data[s]["precisions"]}
    summary["G6"] = results["G6"]["pass"]
    gates_pass = (all(summary["G1"].values()) and summary["G2"]
                  and all(all(v.values()) for v in summary["G4"].values())
                  and all(all(v.values()) for v in summary["G5a"].values())
                  and all(all(v.values()) for v in summary["G5c"].values()) and summary["G6"])
    # Each control must fail its gate in each size (and precision) of the run.
    controls_fail = (all(all(v.values()) for v in summary["G1_controls_fail"].values())
                     and all(all(v.values()) for v in summary["G4_controls_fail"].values())
                     and all(all(v.values()) for v in summary["controls_fail"].values()))
    summary["gates_pass"] = gates_pass
    summary["controls_all_fail"] = controls_fail
    summary["all_pass"] = gates_pass and controls_fail
    return summary


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="yolox-person sidecar parity check")
    parser.add_argument("command", choices=("images", "container", "run", "all"))
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--coco-root", type=Path, default=DEFAULT_COCO)
    parser.add_argument("--sidecar", type=Path, default=DEFAULT_SIDECAR)
    parser.add_argument("--batch-report", type=Path, default=DEFAULT_BATCH_REPORT)
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    parser.add_argument("--sizes", nargs="+", default=list(SIZES), choices=SIZES)
    args = parser.parse_args(argv)
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    coco_root = args.coco_root.resolve()
    set_placeholders(coco_root, out_dir)
    if args.command in ("images", "all"):
        run_images(out_dir, coco_root)
    if args.command in ("container", "all"):
        run_container(out_dir, coco_root, args.image)
    if args.command in ("run", "all"):
        return run_host(out_dir, coco_root, args.sidecar.resolve(), args.batch_report.resolve(), args.sizes,
                        args.image)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
