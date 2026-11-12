"""Parity check of the ``rtmw-wholebody133`` sidecar (skellytracker model addition workflow, phase 1 step 5).

This file uses ASD-STE100 Simplified Technical English.

This file is a copy of ``rtmw_parity.py`` at commit ``b11331b85e5e26007b31ae16eac89afb6cc79602`` (decided in
OpenMMLab-Exporter ADR-0053 and the intake of model-rtmw-wholebody133 v2). The copy reads the sidecar names of skellytracker ADR-88WQ, ADR-GKD1 and ADR-G3FA (OpenMMLab-Exporter
ADR-V0K7). Only these lines change: the resize method check (``affine_crop``), the decode block (``keypoint.decode``) and the default output folder. The gates, the tolerances, the worker and the steps do
not change. The decided ``GATES`` text is unchanged, so it keeps the old section and key names. The default
output folder is new, so the results of the decided script stay. OpenMMLab-Exporter ADR-P94S records the run.

The script does the steps of the parity rules (skellytracker
``specs/model-sidecar/model-addition-workflow/parity.md``) for the draft sidecar of the
``model-rtmw-wholebody133@openmmlab-exporter`` bundle. The sidecar path is the host implementation of
the exporter: ``onnx_runtime.unprojection.resize_geometry`` (``affine_crop_geometry``, the float32
``M`` of ADR-HJF1), ``onnx_runtime.preprocess.affine_person_crop`` and ``make_normalizer`` (the
``input`` block), the published b3 ONNX files on ONNX Runtime CUDA
(``onnx_runtime.session.create_session``, which calls ``ort.preload_dlls()`` first; the CUDA TF32
default stays on, decision 0012), ``onnx_runtime.simcc.decode_simcc`` (``pose.decode``) and
``onnx_runtime.unprojection.unproject_points`` (``post.unprojection``, the inverse of ``M``). The
script reads every sidecar value from the YAML file (``--sidecar``). It hard-codes no sidecar value.
The host imports no mmpose, mmcv or torch.

The upstream reference is mmpose 1.3.2 in the exporter image
``domscott/openmmlab-exporter:df-dcab32049439``. The container worker ``rtmw_parity_worker.py`` calls
``mmpose.apis.inference_topdown`` with the given person boxes, the upstream config and checkpoint of
each size unchanged (decision 0007), with the flip test off. The flip test is out of scope (ADR-8QD0
item 4, intake row K4a). The config value ``flip_test=True`` and the run value are in the results.
The worker gives the decoded image, the upstream crop and its ``M``, the upstream preprocessed tensor
(the ``data_preprocessor`` output), the raw ``simcc_x`` and ``simcc_y`` of the upstream model on that
tensor, mmpose's own decode of them, and the final keypoints and scores in source pixels.

Scope: the five sizes (m, l-256, x-256, l-384, x-384), fp32 and fp16, the published b3 files of
``exports/detectors/keypoint_detectors/rtmw/wholebody133/``, 8 COCO val2017 images with their
ground-truth person boxes (``iscrowd`` 0), 4 synthetic boxes on one of these images and 2 synthetic
images (``COCO_IMAGES``, ``SYNTHETIC_BOXES`` and ``SYNTHETIC_IMAGES``). The persons run in the job
order, three persons in each batch. The last batch gets zero tensors as pad rows. The script drops
their outputs.

Subcommands. Run them from the repository root with ``uv run python``:

- ``images``: make the synthetic PNG images, the person list and the job file in ``--out``.
  ``--keys`` selects a subset of the images (for a smoke run).
- ``container``: start the worker in the image. The command is ``docker run --rm --pull never
  --network none --gpus all`` with the repository read-only at ``/repo``, COCO read-only at ``/coco``
  and the output folder at ``/out``.
- ``run``: the host part on the GPU and the gates. It writes ``rtmw_parity_results.json``.
- ``all``: ``images``, ``container`` and ``run``. Only one step uses the GPU at a time.

Source image. The runtime contract starts at the source image (the decoded pixels). The sidecar path
takes the decoded image of the worker (``LoadImage`` of the test pipeline, OpenCV 4.5.4), so that a
JPEG decoder difference of two OpenCV builds is not in the comparison (parity step 4: "remove it").
The host decode (``cv2.imread``, OpenCV 5.0.0) is also measured. It is data, not a gate.

Two sidecar paths. Path A is the full sidecar path: the host crop (``affine_person_crop``, host
OpenCV 5.0.0), the normalizer, the ONNX file, the decode and the unprojection. On the same ``M``, the
host ``cv2.warpAffine`` differs from the container OpenCV 4.5.4 warp by up to 7 grey levels (record R1
of ADR-6A8S). This cause is outside the model and the spec. Path B removes it: it takes the upstream
crop (the ``TopdownAffine`` output) and does the other steps of path A (the normalizer, the ONNX
file, the decode and the unprojection with the host ``M``). G5 gates path B. G7 gates path A.

Gates. They were set on 2026-11-09, before the first full run of this script. The source of each gate
is in brackets. ``GATES`` holds the same text, and the results file repeats it.

- G1a [parity.md step 4, "If the cause is outside both ... give its maximum and its cause"; a
  floor]: the preprocessed input of path A. For each person and each size, the path A tensor against
  the upstream tensor. The maximum absolute difference must be 0, or the person passes only with all
  of these: (1) the host ``M`` equals the upstream ``M`` bit for bit, and the crop centre and size
  equal ``input_center`` and ``input_scale``; (2) the container re-warp of the upstream ``M``
  (OpenCV 4.5.4, ``INTER_LINEAR``, default border) equals the upstream crop; (3) the sidecar
  ``interpolation`` is ``linear`` and the border of ``crop_policy.pad_value`` is the default border
  0 of the upstream call (the worker reads the call in the source of ``TopdownAffine.transform``);
  (4) each crop pixel whose four bilinear source pixels are all outside the image (with a margin of
  1/16 px) has the border value in both crops; (5) the host crop equals, bit for bit, the plain
  upstream call on the host OpenCV: ``cv2.warpAffine(decoded image, upstream M, (T_w, T_h),
  flags=cv2.INTER_LINEAR)`` with the default border; (6) the largest grey-level difference of the
  host crop and the upstream crop is at most 7 (ADR-6A8S record R1). The decoded image is equal by
  construction. (2) and (5) show that each crop is the same call on the same image and the same
  ``M`` in its own OpenCV build. Then the cause is "cv2.warpAffine of two OpenCV builds". The script
  gives the maximum grey-level difference and the maximum tensor difference of each such person.
- G1b [parity.md step 4, "Expect 0"; a floor]: the preprocessed input of path B. For each person and
  each size, the normalizer of the sidecar ``input`` block on the upstream crop against the upstream
  tensor. The maximum absolute difference must be 0.
- G2 [parity.md step 2]: branch coverage, calculated before the decode. The crop branches come from
  the geometry of the spec formulas (the float32 steps of ``pre.resize.affine_person_crop``). For
  each input size (256x192 and 384x288): a tall box (``w > h * a`` false, ``w = h * a``), a wide box
  (``w > h * a`` true, ``h = w / a``), the tie (``w == h * a`` in float32), a crop window that goes
  outside the image with one or more pad pixels of G1a (4) (border fill), an upscale crop
  (``M[0, 0] > 1``), a downscale crop (``M[0, 0] < 1``) and an image with 2 or more persons. These
  are the image branches. Both input sizes must be in the run. The decode branches of
  ``post.pose.decode.simcc`` (Behaviour) are not image branches: a score above, below and equal to
  0, ``peak_x`` above, below and equal to ``peak_y``, an argmax tie, a peak at bin 0 and at the last
  bin, a NaN in ``simcc_x``, a NaN only in ``simcc_y``, and a NaN only in ``simcc_y`` with
  ``peak_x <= 0``. A real image cannot give the branches score ``<= 0``, argmax tie and NaN. Their
  coverage is the landed vector cases of the section (``decode_simcc`` passes 15 of 15) and G4 on
  the crafted rows. Each decode branch must occur in the real or the crafted rows of G4 for each
  input size (the skellytracker session gave this reading on 2026-11-09). The script also records
  the count of upstream scores ``<= 0`` in the real outputs (also 0).
- G3 [parity.md step 3]: the export error. Each ONNX file runs on the upstream tensors. The script
  compares its ``simcc_x`` and ``simcc_y`` with the upstream raw outputs of the same tensors: the
  maximum, the p99 and the median of the absolute difference over all values, and the maximum at the
  upstream peak bins. Both sides keep TF32 on (decision 0012). The TF32-off values (fp32, both sides
  off) are a diagnostic. This is a measured quantity with no pass gate. Its per-keypoint row maximum
  ``r`` is the floor of G5.
- G4 [parity.md step 5, the decode alone; a floor: the decode is exact]: ``decode_simcc`` against
  mmpose's own decode (``SimCCLabel.decode``, model-input pixels) on the same raw rows: the real
  upstream raw outputs of each person, and the crafted rows of the worker (``CRAFTED_CASES``: the
  rows of one person with a score below 0, a score of 0 and -0.0, argmax ties, NaN values and other
  branches, given to the upstream decode in the container). For each keypoint: the score is equal
  bit for bit (or both are NaN), and each coordinate is within ``1 * spacing(float32(max(|x|, 1)))``
  (the host computes ``bin * W / X_bins`` in float64, mmpose computes ``float32(bin) /
  simcc_split_ratio``; for these sizes both are exact).
- G4b [parity.md step 5, the unprojection alone; a floor: the float32 rounding of the mmpose
  unprojection]: ``unproject_points`` with the host ``M`` on mmpose's decoded keypoints against the
  upstream final keypoints. mmpose computes ``k / input_size * input_scale + input_center -
  0.5 * input_scale`` with NumPy from the float32 centre and size, and stores the result in a float32
  array. The host applies the float64 inverse of the float32 ``M``. Each
  coordinate must be within ``B = 16 * spacing(float32(m))``, with ``m`` the largest of ``|cx|``,
  ``|cy|``, the crop width and height and ``max |upstream keypoint|`` of the person. ADR-6A8S
  measured at most 9.6e-5 px on 6370 persons (about 1.6 spacings at 512 to 1024); the factor 16
  covers about 4 roundings of each side and the float32 points of ``M``.
- G5 [parity.md step 5, "Compare each result with the change that the export error of step 3
  causes"; a floor from the step-3 rows of the same run and precision]: the final keypoints and
  scores of path B against the upstream final keypoints and scores, for each size and precision
  (fp32 and fp16 separately). ``r_x`` and ``r_y`` are the maximum absolute G3 difference of the
  ``simcc_x`` and ``simcc_y`` row of the keypoint, ``r = max(r_x, r_y)``. For each keypoint:
  (a) ``|score - upstream score| <= r`` (the score is the smaller of two row maxima; a maximum and a
  minimum change by at most the largest change of their inputs);
  (b) when the sign of ``score <= 0`` differs, ``|upstream score| <= r`` (the bins ``-1`` follow);
  (c) else, on each axis with the same bin as the upstream, the coordinate is within ``B`` of G4b;
  (d) on an axis with another bin, the upstream row values of the two bins differ by at most
  ``2 * r_axis`` (a bin change inside the export error). The script gives the count of these bin
  changes and their distance in source pixels.
  The row count of each image: the rows of the decode of path B equal the ``inference_topdown``
  results that the worker counts. Also: on each person where G1b is 0, the path B raw outputs equal
  the ONNX outputs of G3 bit for bit (G5a). Path B uses the upstream tensor (G1b is 0) and the same
  ONNX run as G3, so (a), (b) and (d) are true by construction. On path B, G5 checks the row count,
  G5a and (c): the decode and the unprojection of the sidecar on the ONNX output. It does not check
  the host crop. G1a and G7 check the host crop.
- G6 [parity.md step 8; ``common.batch_conversion`` authoring guidance; no change of tolerance]: the
  batch-conversion check of phase 1 step 1b is the parity check of the generated batches. The
  ``batch/report.json`` of the bundle must have ``batch_conversion: converts``, the ``profile_id``
  of the sidecar ``batching.batch_conversion``, a tuple for each size, each precision and each
  verification batch 1, 2 and 6, V3 and V5 ``pass`` on each tuple, and the source SHA-256 of each
  tuple must be the sidecar ``sha256`` of the b3 file. The runs of G3, G5 and G7 use the published
  b3 files. Each file must have the sidecar ``sha256``, the input name, the input shape of
  ``sizes.<size>.input.shape`` (``-1`` is the batch 3), the input and output ``dtype`` of the
  precision and the ``output_shapes``.
- G7 [parity.md step 1, "your own gate ... a count of outliers above a fraction of the ROI size",
  and step 5; a measured gate, see below]: the final keypoints of path A (the full sidecar path)
  against the upstream final keypoints, for each size and precision. A keypoint is an outlier when
  a bin of path A differs from the upstream bin by more than 1 on an axis (1 bin is ``1 / X_bins``
  of the crop width and ``1 / Y_bins`` of the crop height, the ROI), or when the bins are ``-1`` on
  one side only. The outlier fraction of a person is its outlier count divided by the keypoint
  count. For each size and precision, the median over the persons of this fraction must be at most
  0.15, and the row count of each image must equal the upstream count. The median keeps the gate
  on the typical person: on very small persons (7281, boxes down to 3.7 x 4.5 px) the model output is
  almost flat, and a difference of a few grey levels moves most keypoints. The script also gives the
  fraction over all keypoints and the distribution over the persons (data). No floor can be
  calculated: the upstream gives no output for the host-build crop, and the warp difference of two
  OpenCV builds goes through the argmax of the decode, so no export-error floor of G3 applies. The value comes
  from the two smoke runs of 2026-11-09 (sizes m and l-384; see "Changes after the smoke run"). The
  medians of path A were 0.041 to 0.075. The medians of the three G7 controls were 0.308 to 0.932.
  The gate 0.15 is about 2 times the largest path A median and half the smallest control median.
  Three negative controls in the same run must fail it (below). The score of path A is data.

Negative controls. Each control runs in the same run with one wrong value. It must fail its gate in
each size (and each precision for G5 and G7):

- G1a: the exact-math ``M`` (float64 centre and size, ``M = [[s, 0, T_w/2 - s cx], [0, s, T_h/2 -
  s cy]]``, the text before ADR-HJF1), ``crop_policy.expand_ratio: 1.0``,
  ``crop_policy.maintain_aspect_ratio: false``, ``crop_policy.pad_value: 114`` (fails conditions 3
  and 4), ``interpolation: nearest`` (fails conditions 3 and 5, on the pixels) and the crop with
  swapped channels (fails condition 5).
- G1b: ``color_format: bgr``, ``normalization: unit_float`` and ``normalization: none``.
- G4: a half-bin offset (``(bin + 0.5) * W / X_bins``), the softmax score (the mean of the two
  softmax peaks, the rule of the old skellytracker host) and no ``-1`` rule (it fails on the
  crafted rows with a score ``<= 0``).
- G4b and G5: a half-bin offset (G5 only), the softmax score (G5 only), a ``+0.5`` px offset before
  the inverse (skellytracker ADR-G79P forbids it) and the inverse of the ``M`` of
  ``crop_policy.expand_ratio: 1.0``.
- G7: the host crop with ``M[:, 2] + 0.5`` (a half-pixel shift of the crop), with ``interpolation:
  nearest`` and with swapped channels.

G1a, G1b, G4, G4b and G5 are floors, not measured gates, so a control is not a condition of the pass
of these gates. The controls show that each gate can fail on these persons. G7 is a measured gate,
so its controls must fail for G7 to be a pass gate (parity.md step 1). The script stops with a
nonzero exit when a gate fails or when a control does not fail.

Changes after the smoke run. The first smoke run of 2026-11-09 (sizes m and l-384, images 67315,
377486, 885 and ``syn_small``, 21 persons), a review and a second smoke run of 2026-11-09 (sizes m
and l-384, images 67315, 7281, 885, ``syn_small`` and ``syn_flat``, 26 persons) came before the first
full run. They changed these items:

- The G4b and G5 control "the inverse of the exact-math ``M``" did not fail (G4b maximum difference
  below ``B`` on each person). mmpose unprojects with the centre and the size, which is the
  exact-math form, so this control cannot show a change in this quantity. It is data now
  (``exact_math_inverse_max_px`` of G4b). The control "the inverse of the ``M`` of
  ``crop_policy.expand_ratio: 1.0``" replaces it.
- G6 changed. The old rule asked for the verification batches 1, 2 and 4 (the value of an earlier
  guidance). With the old rule, G6 fails, because the report has no b4 tuple (it has the targets 1,
  2 and 6). The new rule has 1, 2 and 6, the values of the report and of the current guidance
  (ADR-Z6J3). G6 also checks the ``profile_id``, the input shape of the sidecar and the ``dtype``
  values now.
- G1a got the conditions (5) and (6). Before, no condition read the pixels of the host crop inside
  the image, so a wrong interpolation flag or swapped channels passed G1a with the cause "two
  OpenCV builds". In the first smoke run the host crop equalled the host reference warp on 21 of 21
  persons in both sizes, and the largest grey-level difference was 5. In the second smoke run: 26 of
  26, and 4.
- G4 got the crafted rows, and G2 got the decode branches. In the first smoke run the real outputs
  had no score ``<= 0``, no argmax tie and no NaN, so the "no -1 rule" control was "not applicable".
- G2 counts a window outside the image only with pad pixels.
- G5 counts the rows of each image from the outputs of both sides. Before, both values came from the
  person list.
- G7 is new. Before, the final outputs of path A were data only (0 of 21 persons in the rule of G5).
  After the first smoke run, the G7 rule was: the outlier fraction over all keypoints of each size
  and precision at most 0.25 (the first smoke run gave 0.093 to 0.138 for path A and 0.40 to 0.75
  for the controls). The second smoke run gave 0.150 to 0.185 for path A and 0.348 to 0.735 for the
  controls, because some persons of 7281 had up to 79 outliers in 100 keypoints. The fraction over
  all keypoints follows the share of very small persons in the image set, so the rule changed to the
  median over the persons (above). Both smoke runs pass the old rule and the new rule.

Other data (no gate): the host decode against the worker decode; path A against the upstream with
the rule of G5, in pixels and in score (the OpenCV warp difference is in it); the export error with
TF32 off; the upstream argmax ties; the repeat check of the upstream forward pass; the step-5
differences of each size and precision.

Outputs in ``--out`` (default: the ``parity`` folder of the bundle, which git ignores): ``images/``
(the synthetic PNG files), ``job.json``, ``images.json``, ``worker/`` (the worker output) and
``rtmw_parity_results.json``. The results hold paths relative to the repository or with a placeholder
(``<coco_root>``, ``<out_dir>``). For each script, the results give the SHA-256 of the file, its
git blob ID, the blob ID at ``HEAD`` and ``unchanged_from_head`` (parity step 6: a result counts only
with the committed script, unchanged). The worker writes its own SHA-256 into ``worker.json``. The
``run`` step stops when the worker file changed after the ``container`` step.

usage::

    uv run python decisions/scripts/rtmw_parity.py all
    uv run python decisions/scripts/rtmw_parity.py all --sizes m l-384 --keys coco_000000067315 --out <folder>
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
WORKER = SCRIPTS / "rtmw_parity_worker.py"
BUNDLE = REPO / "plans" / "handover" / "model-rtmw-wholebody133@openmmlab-exporter"
DEFAULT_SIDECAR = BUNDLE / "sidecar" / "detectors" / "keypoint_detectors" / "rtmw" / "wholebody133" / "rtmw-wholebody133.yaml"
DEFAULT_BATCH_REPORT = BUNDLE / "payload" / "batch" / "report.json"
DEFAULT_OUT = BUNDLE / "parity-vocabulary"
EXPORTS = REPO / "exports" / "detectors" / "keypoint_detectors" / "rtmw" / "wholebody133"
DEFAULT_IMAGE = "domscott/openmmlab-exporter:df-dcab32049439"
DEFAULT_COCO = REPO.parent / "_datasets" / "coco_data" / "coco_val2017"
ANNOTATIONS = Path("coco") / "annotations" / "person_keypoints_val2017.json"
RESULTS_NAME = "rtmw_parity_results.json"
SIZES = ("m", "l-256", "x-256", "l-384", "x-384")
PRECISIONS = ("fp32", "fp16")
BATCH = 3
HOST_CODE = (
    "onnx_runtime/preprocess.py", "onnx_runtime/simcc.py", "onnx_runtime/unprojection.py",
    "onnx_runtime/session.py", "onnx_runtime/providers.py", "rtmw/identity.py", "uv.lock",
)
"""The repository files that the run imports or depends on. The results give their SHA-256."""

DECODE_ULPS = 1
"""G4: the coordinate tolerance in float32 spacings of the coordinate."""
UNPROJ_ULPS = 16
"""G4b and G5 (c): the coordinate tolerance ``B`` in float32 spacings of the largest magnitude of the person."""
VERIFICATION_TARGETS = (1, 2, 6)
"""G6: the verification batches other than ``S`` = 3 (``common.batch_conversion`` authoring guidance, ADR-Z6J3)."""
PAD_MARGIN = 1.0 / 16.0
"""G1a (4): a crop pixel is a pad pixel when its source point is more than this outside the bilinear reach."""
GREY_LIMIT = 7
"""G1a (6): the largest grey-level difference of the host crop and the upstream crop (ADR-6A8S record R1)."""
G7_BIN_TOLERANCE = 1
"""G7: a keypoint is an outlier when a bin of path A differs from the upstream bin by more than this."""
G7_MAX_MEDIAN_FRACTION = 0.15
"""G7: the largest median over the persons of the outlier fraction of a person (path A, each size and precision)."""
DECODE_BRANCHES = (
    "score > 0", "score < 0", "score == 0", "peak_x > peak_y", "peak_x < peak_y", "peak_x == peak_y",
    "argmax tie", "peak at bin 0", "peak at the last bin", "NaN in simcc_x", "NaN only in simcc_y",
    "NaN only in simcc_y, peak_x <= 0",
)
"""G2: the branches of ``post.pose.decode.simcc`` (Behaviour) that must run in G4 for each input size."""

COCO_IMAGES: tuple[tuple[str, str], ...] = (
    ("000000067315.jpg", "landscape 640x427, 2 persons: a wide box over most of the image (window outside on "
                         "3 sides, downscale; a score <= 0 candidate of the 0053 box set) and a tall box at the "
                         "right edge; it also holds the 4 synthetic boxes"),
    ("000000108026.jpg", "landscape 640x428, 1 person: a wide box from the right edge (window outside, downscale; "
                         "a score <= 0 candidate of the 0053 box set); a single-person image"),
    ("000000173830.jpg", "portrait 593x640, 1 person: a tall box with the window inside the image"),
    ("000000133244.jpg", "landscape 640x359, 13 persons: small boxes (upscale about 4), tall and wide boxes "
                         "near the aspect 0.75"),
    ("000000377486.jpg", "landscape 640x427, 6 persons: small persons at the top edge and in the top-right "
                         "corner (window outside, upscale) and one large person"),
    ("000000413552.jpg", "portrait 426x640, 2 persons: the full-image box (window outside on all sides, "
                         "downscale) and an overlapped tall box"),
    ("000000000885.jpg", "landscape 640x427, 8 persons: flat wide boxes at the top edge (wide branch, window "
                         "outside, upscale); an input B image of the batch check"),
    ("000000007281.jpg", "landscape 640x361, 10 persons: very small boxes (down to 3.7 x 4.5 px, upscale up to "
                         "about 50) and a box at the left edge"),
)
"""The COCO val2017 images, with the reason for each image. Each image gives all its ground-truth person
boxes with ``iscrowd`` 0, in the order of the annotation id."""

SYNTHETIC_BOXES: dict[str, tuple[tuple[str, list[float], str], ...]] = {
    "000000067315.jpg": (
        ("tie", [100.0, 60.0, 250.0, 260.0],
         "the tie of the aspect step: w == h * a in float32 (187.5 == 250 * 0.75); upscale 1.024"),
        ("tiesmall", [0.0, 2.0, 24.0, 34.0],
         "the tie at a small box (24 == 32 * 0.75): upscale 6.4 (256x192) and 9.6 (384x288), window "
         "[-3, -2, 27, 38] outside at the left and the top (border fill)"),
        ("f32product", [0.0, 0.0, 272.76654052734375, 363.688720703125],
         "the float32 product decides the branch (box s-float32-product of pose_parity_boxes.json): float64 "
         "w > h * a, float32 not; window outside"),
        ("corner", [0.0, 0.0, 24.5, 40.25],
         "a small box in the top-left corner: upscale about 5, window outside at the left and the top"),
    ),
}
"""Synthetic person boxes on COCO images (decimal ``xyxy`` values), with the reason for each box."""

SYNTHETIC_IMAGES: tuple[dict[str, Any], ...] = (
    {"key": "syn_flat", "op": "flat", "size": [192, 256], "value": 0, "boxes": [[48.0, 64.0, 144.0, 192.0]],
     "reason": "flat black 192x256 image with one box: a crop with no person (a candidate for a score <= 0)"},
    {"key": "syn_small", "from": "000000000785.jpg", "op": "resize", "size": [96, 64],
     "boxes": [[42.0, 6.5, 75.0, 59.0]],
     "reason": "000000000785 (one skier) reduced to 96x64 with INTER_AREA: the window goes far outside a small "
               "image (border fill on all sides), upscale"},
)
"""The synthetic images. The script makes them with OpenCV and writes PNG files, so that both sides read
the same pixels. ``size`` is ``[width, height]``."""

GATES: dict[str, dict[str, str]] = {
    "set": {"step": "parity step 1", "kind": "date",
            "rule": "the gates were set on 2026-11-09, before the first full run, after the first smoke run and its "
                    "review (the docstring lists the changes)",
            "source": "parity.md step 1 ('If you replace a gate after a measurement, record the old gate, the "
                      "measurement and the reason')"},
    "G1a": {"step": "parity step 4 (path A, host crop)", "kind": "floor",
            "rule": "max |path A tensor - upstream tensor| == 0, or all of: (1) host M == upstream M bit for bit and "
                    "centre and size == input_center and input_scale; (2) container re-warp of the upstream M == "
                    "upstream crop; (3) interpolation linear and pad_value border == the default border 0 of the "
                    "upstream call; (4) each pad pixel (all 4 bilinear source pixels outside the image, margin "
                    "1/16 px) has the border value in both crops; (5) host crop == cv2.warpAffine(decoded image, "
                    "upstream M, (T_w, T_h), flags=INTER_LINEAR) with the host OpenCV and the default border, bit "
                    f"for bit; (6) max grey-level difference of host crop and upstream crop <= {GREY_LIMIT}. Then "
                    "the cause is 'cv2.warpAffine of two OpenCV builds'; the maximum is given",
            "source": "parity.md step 4 ('If the cause is outside both ... give its maximum and its cause'); "
                      "ADR-6A8S record R1 (7 grey levels)"},
    "G1b": {"step": "parity step 4 (path B, upstream crop)", "kind": "floor",
            "rule": "max |normalizer(upstream crop) - upstream tensor| == 0 on each person and size",
            "source": "parity.md step 4 ('Expect 0')"},
    "G2": {"step": "parity step 2", "kind": "coverage",
           "rule": "image branches, for each input size: tall box, wide box, tie (w == h * a in float32), window "
                   "outside the image with pad pixels, upscale (M[0,0] > 1), downscale (M[0,0] < 1), an image with "
                   ">= 2 persons; both input sizes in the run; upstream scores <= 0 of the real outputs counted. "
                   "Decode coverage, not image branches (a real image cannot give them): each of "
                   + ", ".join(DECODE_BRANCHES) + " in the real or crafted rows of G4, with the landed vector "
                   "cases of post.pose.decode.simcc",
           "source": "parity.md step 2; the float32 steps of pre.resize.affine_person_crop; post.pose.decode.simcc "
                     "Behaviour"},
    "G3": {"step": "parity step 3", "kind": "measured, no pass gate",
           "rule": "max, p99, median |ONNX - upstream raw simcc| on the upstream tensors; max at the upstream peak "
                   "bins; TF32 on (decision 0012); TF32 off (fp32) as a diagnostic; per-keypoint row maximum r is "
                   "the floor of G5",
           "source": "parity.md step 3"},
    "G4": {"step": "parity step 5 (decode alone)", "kind": "floor",
           "rule": "decode_simcc == mmpose SimCCLabel.decode on the same raw rows (the real upstream rows of each "
                   "person and the crafted rows of the worker): scores bit for bit or both NaN, coordinates within "
                   f"{DECODE_ULPS} float32 spacing",
           "source": "the decode is exact (bin * W / X_bins and float32(bin) / simcc_split_ratio are exact here)"},
    "G4b": {"step": "parity step 5 (unprojection alone)", "kind": "floor",
            "rule": "unproject_points (host M) on mmpose decoded keypoints vs upstream final keypoints: each "
                    f"coordinate within B = {UNPROJ_ULPS} * spacing(float32(max(|cx|, |cy|, crop w, crop h, "
                    "max |keypoint|)))",
            "source": "float32 rounding of the mmpose unprojection and of the float32 points of M; ADR-6A8S "
                      "measured <= 9.6e-5 px"},
    "G5": {"step": "parity step 5 (final outputs, path B)", "kind": "floor",
           "rule": "per keypoint, r = max(r_x, r_y) from G3 of the same person, size and precision: (a) |score "
                   "diff| <= r; (b) a sign change of score <= 0 only with |upstream score| <= r; (c) same bin: "
                   "coordinate within B of G4b; (d) other bin: upstream row values of the two bins differ by <= "
                   "2 r_axis; the decoded rows of each image == the inference_topdown rows of the worker; path B "
                   "raw == G3 ONNX raw bit for bit where G1b == 0 (G5a); fp32 and fp16 separately. With G1b == 0 "
                   "and G5a, (a), (b) and (d) are true by construction: on path B, G5 checks the row count, G5a "
                   "and (c), the sidecar decode and unprojection on the ONNX output; not the host crop (G1a, G7)",
           "source": "parity.md step 5 ('Compare each result with the change that the export error of step 3 "
                     "causes')"},
    "G6": {"step": "parity step 8", "kind": "check of the phase-1 batch-conversion report",
           "rule": "batch/report.json: converts, profile_id == sidecar batching.batch_conversion.profile_id, a "
                   "tuple for each size, precision and verification batch 1, 2, 6, V3 and V5 pass on each tuple, "
                   "source sha256 == sidecar sha256; the runs use the published b3 files with the sidecar sha256, "
                   "input name, input shape of sizes.<size>.input.shape (-1 = 3), input and output dtype and "
                   "output_shapes",
           "source": "parity.md step 8; common.batch_conversion authoring guidance (tolerance unchanged)"},
    "G7": {"step": "parity steps 1 and 5 (final outputs, path A, the full sidecar path)", "kind": "measured gate",
           "rule": "outlier: a keypoint whose path A bin differs from the upstream bin by more than "
                   f"{G7_BIN_TOLERANCE} on an axis (1 bin = 1/X_bins of the ROI width, 1/Y_bins of the ROI height), "
                   "or with the bins -1 on one side only; for each size and precision, the median over the "
                   f"persons of the outlier fraction of a person <= {G7_MAX_MEDIAN_FRACTION}; the decoded rows of "
                   "each image == the upstream rows; the controls M[:, 2] + 0.5, interpolation nearest and swapped "
                   "crop channels must fail it",
           "source": "parity.md step 1 ('a count of outliers above a fraction of the ROI size'; measured gate: no "
                     "floor, because the upstream gives no output for the host-build crop); smoke runs 1 and 2 of "
                     "2026-11-09: path A medians 0.041 to 0.075, control medians 0.308 to 0.932; the gate is about "
                     "2 times the largest path A median and half the smallest control median"},
    "scope": {"step": "all", "kind": "scope",
              "rule": "flip test off on the upstream side (config flip_test=True); keypoint visibility not "
                      "compared",
              "source": "ADR-8QD0 item 4 (intake rows K4a and K8a out of scope)"},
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
    """The SHA-256 and the git blob ID of a script, and its state against ``HEAD`` (parity step 6)."""
    relative = path.resolve().relative_to(REPO).as_posix()
    blob = git("hash-object", "--", str(path.resolve())).strip()
    head_blob = git("rev-parse", "--verify", "--quiet", f"HEAD:{relative}").strip()
    return {"path": relative, "sha256": sha256_file(path), "git_blob": blob, "head_blob": head_blob or None,
            "committed": bool(head_blob), "unchanged_from_head": bool(head_blob) and blob == head_blob}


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
    """Return the ``input.resize`` block of a size: the family block with the ``target_size`` of the size."""
    family = dict(sidecar["input"]["resize"])
    family.update(sidecar["sizes"][size]["input"].get("resize", {}))
    return family


def target_hw(sidecar: Mapping[str, Any], size: str) -> tuple[int, int]:
    """``target_size`` is ``[T_h, T_w]``."""
    height, width = (int(v) for v in size_resize(sidecar, size)["target_size"])
    return height, width


def spacing32(values: Any) -> np.ndarray:
    """The float32 spacing of ``max(|values|, 1)``, as float64."""
    magnitude = np.maximum(np.abs(np.asarray(values, np.float64)), 1.0).astype(np.float32)
    return np.spacing(magnitude).astype(np.float64)


# ---------------------------------------------------------------------------
# Subcommand: images
# ---------------------------------------------------------------------------


def coco_image_path(coco_root: Path, name: str) -> Path:
    return coco_root / "coco" / "images" / "val2017" / name


def coco_key(name: str) -> str:
    return "coco_" + Path(name).stem


def make_synthetic(spec: Mapping[str, Any], coco_root: Path) -> np.ndarray:
    import cv2

    from onnx_runtime.preprocess import load_image_bgr

    width, height = spec["size"]
    if spec["op"] == "flat":
        return np.full((height, width, 3), spec["value"], np.uint8)
    if spec["op"] == "resize":
        source = load_image_bgr(coco_image_path(coco_root, spec["from"]))
        return cv2.resize(source, (width, height), interpolation=cv2.INTER_AREA)
    raise ValueError(f"unknown synthetic op {spec['op']!r}")


def person_entry(image_key: str, label: str, source_xyxy: Sequence[float], reason: str,
                 extra: Mapping[str, Any]) -> dict[str, Any]:
    """One person. ``box_f32`` is ``float32(source_xyxy)``: both sides get these float32 values."""
    source = [float(v) for v in source_xyxy]
    return {"key": f"{image_key}_{label}", "image": image_key, "source_xyxy": source,
            "box_f32": [float(np.float32(v)) for v in source], "reason": reason, **extra}


def run_images(out_dir: Path, coco_root: Path, sizes: Sequence[str], keys: Sequence[str] | None) -> None:
    import cv2

    from rtmw.identity import BY_SIZE

    annotations = json.loads((coco_root / ANNOTATIONS).read_text(encoding="utf-8"))
    by_file = {item["file_name"]: item for item in annotations["images"]}
    persons_of: dict[int, list[dict[str, Any]]] = {}
    for item in annotations["annotations"]:
        if item["category_id"] == 1 and not item["iscrowd"]:
            persons_of.setdefault(item["image_id"], []).append(item)
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, Any]] = []
    for name, reason in COCO_IMAGES:
        key = coco_key(name)
        if keys and key not in keys:
            continue
        info = by_file[name]
        path = coco_image_path(coco_root, name)
        persons = []
        for ann in sorted(persons_of.get(info["id"], []), key=lambda a: a["id"]):
            x, y, w, h = (float(v) for v in ann["bbox"])
            if w <= 0 or h <= 0:
                continue
            persons.append(person_entry(key, f"a{ann['id']}", [x, y, x + w, y + h], "ground-truth person box",
                                        {"annotation_id": ann["id"], "bbox_xywh": [x, y, w, h], "synthetic": False}))
        for label, box, box_reason in SYNTHETIC_BOXES.get(name, ()):
            persons.append(person_entry(key, f"s{label}", box, box_reason, {"synthetic": True}))
        entries.append({"key": key, "kind": "coco", "file": name, "reason": reason, "host_path": str(path),
                        "path": f"/coco/coco/images/val2017/{name}", "sha256": sha256_file(path),
                        "image_id": info["id"], "size_wh": [info["width"], info["height"]], "persons": persons})
    for spec in SYNTHETIC_IMAGES:
        if keys and spec["key"] not in keys:
            continue
        image = make_synthetic(spec, coco_root)
        path = images_dir / f"{spec['key']}.png"
        if not cv2.imwrite(str(path), image):
            raise SystemExit(f"cannot write {public(path)}")
        persons = [person_entry(spec["key"], f"s{index}", box, spec["reason"], {"synthetic": True})
                   for index, box in enumerate(spec["boxes"])]
        entries.append({"key": spec["key"], "kind": "synthetic", "file": path.name, "reason": spec["reason"],
                        "recipe": {k: v for k, v in spec.items() if k not in ("key", "reason", "boxes")},
                        "host_path": str(path), "path": f"/out/images/{path.name}", "sha256": sha256_file(path),
                        "size_wh": [int(image.shape[1]), int(image.shape[0])], "persons": persons})
    if not entries:
        raise SystemExit("no image is selected")
    job_sizes = []
    for size in sizes:
        identity = BY_SIZE[size]
        job_sizes.append({"size": size, "input_hw": [identity.input_height, identity.input_width],
                          "model_cfg": "/repo/" + identity.model_cfg_path.resolve().relative_to(REPO).as_posix(),
                          "weights": f"/data/pth/{identity.weights}"})
    job = {"images": [{"key": e["key"], "path": e["path"], "persons": [p["key"] for p in e["persons"]],
                       "boxes": [p["box_f32"] for p in e["persons"]]} for e in entries],
           "sizes": job_sizes}
    (out_dir / "job.json").write_text(json.dumps(job, indent=1), encoding="utf-8")
    manifest = [{k: v for k, v in e.items() if k != "host_path"} for e in entries]
    (out_dir / "images.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    count = sum(len(e["persons"]) for e in entries)
    log(f"images: {len(entries)} images, {count} persons, sizes {list(sizes)}, job {public(out_dir / 'job.json')}")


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
        "--entrypoint", "python3", "-w", "/tmp",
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

    def get(self, person: str, name: str) -> np.ndarray:
        return self.data[f"{person}__{name}"]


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
    """Run the persons in batches of ``BATCH``, in order, with zero pad rows. Return ``(x, y)`` per person."""
    rows = []
    for start in range(0, len(tensors), BATCH):
        part = list(tensors[start:start + BATCH])
        real = len(part)
        while len(part) < BATCH:
            part.append(np.zeros_like(part[0]))
        batch = np.ascontiguousarray(np.stack(part), dtype=np.float32)
        out_x, out_y = session.run(list(output_names), {input_name: batch})
        for index in range(real):
            rows.append((np.asarray(out_x[index], np.float32), np.asarray(out_y[index], np.float32)))
    return rows


def softmax_peak(raw: np.ndarray) -> np.ndarray:
    values = np.asarray(raw, np.float64)
    shifted = np.exp(values - values.max(axis=-1, keepdims=True))
    return (shifted / shifted.sum(axis=-1, keepdims=True)).max(axis=-1)


def exact_math_matrix(source_xyxy: Sequence[float], target: tuple[int, int], expand_ratio: float) -> np.ndarray:
    """The exact-math ``M`` of the text before ADR-HJF1 (a negative control): float64 centre and size."""
    x1, y1, x2, y2 = (float(v) for v in source_xyxy)
    target_h, target_w = target
    center_x, center_y = (x1 + x2) / 2, (y1 + y2) / 2
    width, height = (x2 - x1) * expand_ratio, (y2 - y1) * expand_ratio
    aspect = target_w / target_h
    if width > height * aspect:
        height = width / aspect
    else:
        width = height * aspect
    scale = target_w / width
    return np.array([[scale, 0.0, target_w / 2 - scale * center_x], [0.0, scale, target_h / 2 - scale * center_y]])


def pad_mask(meta: Any, src_w: int, src_h: int) -> np.ndarray:
    """G1a (4): the crop pixels whose 4 bilinear source pixels are all outside the image."""
    inverse = meta.inverse_matrix
    ys, xs = np.mgrid[0:meta.target_h, 0:meta.target_w].astype(np.float64)
    sx = inverse[0, 0] * xs + inverse[0, 1] * ys + inverse[0, 2]
    sy = inverse[1, 0] * xs + inverse[1, 1] * ys + inverse[1, 2]
    return (sx < -1 - PAD_MARGIN) | (sx > src_w + PAD_MARGIN) | (sy < -1 - PAD_MARGIN) | (sy > src_h + PAD_MARGIN)


def geometry_facts(box_f32: Sequence[float], target: tuple[int, int], resize: Mapping[str, Any], meta: Any,
                   src_wh: Sequence[int]) -> dict[str, Any]:
    """G2: the branches of one person, with the float32 steps of the spec text (before the decode)."""
    from onnx_runtime.preprocess import crop_policy

    policy = crop_policy(resize)
    target_h, target_w = target
    x1, y1, x2, y2 = (np.float32(v) for v in box_f32)
    ratio = np.float32(float(policy["expand_ratio"]))
    width, height = (x2 - x1) * ratio, (y2 - y1) * ratio
    aspect = np.float32(target_w / target_h)
    product = height * aspect
    branch = "wide" if width > product else "tie" if width == product else "tall"
    src_w, src_h = (int(v) for v in src_wh)
    window = [meta.center_x - meta.crop_w / 2, meta.center_y - meta.crop_h / 2,
              meta.center_x + meta.crop_w / 2, meta.center_y + meta.crop_h / 2]
    outside = [side for side, flag in (("left", window[0] < 0), ("top", window[1] < 0),
                                       ("right", window[2] > src_w), ("bottom", window[3] > src_h)) if flag]
    scale = meta.scale_x
    return {"branch": branch, "aspect_w": float(width), "aspect_h_times_a": float(product),
            "window_xyxy": [float(v) for v in window], "window_outside": outside,
            "scale": float(scale), "scale_class": "upscale" if scale > 1 else "downscale" if scale < 1 else "one"}


def decode_variant(raw_x: np.ndarray, raw_y: np.ndarray, target: tuple[int, int],
                   variant: str | None = None) -> dict[str, np.ndarray]:
    """The sidecar decode of one person (``decode_simcc``), or a negative-control variant of it."""
    from onnx_runtime.simcc import decode_simcc

    decoded = decode_simcc(raw_x[None], raw_y[None], target)
    bins, model_xy, scores = decoded.bins[0], decoded.keypoints[0].copy(), decoded.scores[0].copy()
    target_h, target_w = target
    steps = np.array([target_w / raw_x.shape[-1], target_h / raw_y.shape[-1]])
    if variant == "half-bin offset":
        valid = bins >= 0
        model_xy = np.where(valid, (bins + 0.5) * steps, model_xy)
    elif variant == "softmax score":
        scores = ((softmax_peak(raw_x) + softmax_peak(raw_y)) / 2).astype(np.float32)
    elif variant == "no -1 rule":
        raw_bins = np.stack([np.argmax(raw_x, -1), np.argmax(raw_y, -1)], -1)
        model_xy = raw_bins * steps
    return {"bins": bins, "model_xy": model_xy, "scores": scores}


def decode_person(raw_x: np.ndarray, raw_y: np.ndarray, target: tuple[int, int], meta: Any,
                  variant: str | None = None) -> dict[str, np.ndarray]:
    """The sidecar decode and unprojection of one person, or a negative-control variant of it.

    ``decode_simcc`` gives model-input pixels (``post.pose.decode.simcc``), so the unprojection scale
    is ``pixel``: no conversion before the inverse of ``M``.
    """
    from onnx_runtime.unprojection import unproject_points

    decoded = decode_variant(raw_x, raw_y, target, None if variant == "+0.5 px offset" else variant)
    bins, model_xy, scores = decoded["bins"], decoded["model_xy"], decoded["scores"]
    if variant == "+0.5 px offset":
        source_xy = unproject_points(model_xy + 0.5, meta, scale="pixel")
    else:
        source_xy = unproject_points(model_xy, meta, scale="pixel")
    return {"bins": bins, "model_xy": model_xy, "scores": scores, "source_xy": source_xy}


def scores_equal(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """G4: the float32 scores are equal bit for bit, or both are NaN (the NaN rule of the spec)."""
    a32, b32 = np.asarray(a, np.float32), np.asarray(b, np.float32)
    return (a32.view(np.uint32) == b32.view(np.uint32)) | (np.isnan(a32) & np.isnan(b32))


def decode_branch_counts(raw_x: np.ndarray, raw_y: np.ndarray) -> dict[str, int]:
    """G2: count the decode branches of the rows ``(K, bins)``, from the raw values (before the decode)."""
    x, y = np.asarray(raw_x, np.float32), np.asarray(raw_y, np.float32)
    nan_x, nan_y = np.isnan(x).any(-1), np.isnan(y).any(-1)
    with np.errstate(invalid="ignore"):
        px, py = x.max(-1), y.max(-1)
        score = np.where(px > py, py, px)
        finite = ~nan_x & ~nan_y
        tie = ((x == px[:, None]).sum(-1) > 1) | ((y == py[:, None]).sum(-1) > 1)
        positive = finite & (score > 0)
        bins_x, bins_y = np.argmax(x, -1), np.argmax(y, -1)
        counts = {
            "score > 0": positive,
            "score < 0": finite & (score < 0),
            "score == 0": finite & (score == 0),
            "peak_x > peak_y": finite & (px > py),
            "peak_x < peak_y": finite & (px < py),
            "peak_x == peak_y": finite & (px == py),
            "argmax tie": finite & tie,
            "peak at bin 0": positive & ((bins_x == 0) | (bins_y == 0)),
            "peak at the last bin": positive & ((bins_x == x.shape[-1] - 1) | (bins_y == y.shape[-1] - 1)),
            "NaN in simcc_x": nan_x,
            "NaN only in simcc_y": ~nan_x & nan_y,
            "NaN only in simcc_y, peak_x <= 0": ~nan_x & nan_y & (px <= 0),
        }
    return {name: int(np.count_nonzero(flags)) for name, flags in counts.items()}


def g7_outliers(side_bins: np.ndarray, up_bins: np.ndarray) -> np.ndarray:
    """G7: the keypoints whose bin differs from the upstream bin by more than ``G7_BIN_TOLERANCE``.

    A keypoint with the bins ``-1`` on one side only is an outlier. A keypoint with ``-1`` on both
    sides is not.
    """
    side_neg, up_neg = side_bins[:, 0] < 0, up_bins[:, 0] < 0
    step = np.abs(side_bins - up_bins).max(axis=1)
    return (side_neg != up_neg) | (~side_neg & ~up_neg & (step > G7_BIN_TOLERANCE))


def compare_final(side: Mapping[str, np.ndarray], up_scores: np.ndarray, up_source: np.ndarray,
                  up_bins: np.ndarray, up_raw: tuple[np.ndarray, np.ndarray], r_xy: np.ndarray,
                  bound: float) -> dict[str, Any]:
    """G5 (and path A data): the final keypoints and scores of one person against the upstream.

    ``r_xy`` is ``(K, 2)``: the G3 row maximum of ``simcc_x`` and ``simcc_y`` of each keypoint.
    """
    s_side = np.asarray(side["scores"], np.float64)
    s_up = np.asarray(up_scores, np.float64)
    r = r_xy.max(axis=1)
    score_diff = np.abs(s_side - s_up)
    finite = np.isfinite(s_side) & np.isfinite(s_up) & np.all(np.isfinite(side["source_xy"]), axis=1)
    score_bad = (score_diff > r) | ~finite
    neg_side, neg_up = s_side <= 0, s_up <= 0
    sign_change = neg_side != neg_up
    sign_bad = sign_change & (np.abs(s_up) > r)
    pos_diff = np.abs(np.asarray(side["source_xy"], np.float64) - np.asarray(up_source, np.float64))
    same_bin = side["bins"] == up_bins
    pos_bad = np.zeros_like(same_bin)
    flip = np.zeros_like(same_bin)
    for axis in range(2):
        compare = ~sign_change
        pos_bad[:, axis] = compare & same_bin[:, axis] & (pos_diff[:, axis] > bound)
        other = compare & ~same_bin[:, axis]
        flip[:, axis] = other
        if other.any():
            raw = np.asarray(up_raw[axis], np.float64)
            idx = np.flatnonzero(other)
            b_up = up_bins[idx, axis]
            b_side = side["bins"][idx, axis]
            gap = raw[idx, b_up] - raw[idx, b_side]
            pos_bad[idx, axis] = (b_side < 0) | (b_up < 0) | (gap > 2 * r_xy[idx, axis])
    bad = score_bad | sign_bad | pos_bad.any(axis=1)
    equal_bins = ~sign_change[:, None] & same_bin
    flipped = flip.any(axis=1)
    return {
        "pass": not bool(bad.any()),
        "keypoints": int(s_side.size),
        "score_over_r": int(score_bad.sum()),
        "sign_change": int(sign_change.sum()),
        "sign_change_over_r": int(sign_bad.sum()),
        "position_over_bound": int(pos_bad[equal_bins].sum()) if equal_bins.any() else 0,
        "bin_change_over_2r": int((pos_bad & flip).sum()),
        "bin_changes": int(flipped.sum()),
        "max_score_diff": float(score_diff[finite].max()) if finite.any() else None,
        "max_r": float(r.max()),
        "max_pos_diff_same_bin_px": float(pos_diff[equal_bins].max()) if equal_bins.any() else 0.0,
        "max_pos_diff_bin_change_px": float(pos_diff[flipped].max()) if flipped.any() else 0.0,
        "bound_px": bound,
        "pos_diff_all": pos_diff.max(axis=1),
    }


def run_host(out_dir: Path, coco_root: Path, sidecar_path: Path, batch_report: Path, sizes: Sequence[str],
             image: str) -> int:
    import cv2

    from onnx_runtime.preprocess import affine_person_crop, border_value, crop_policy, load_image_bgr, make_normalizer
    from onnx_runtime.session import create_session
    from onnx_runtime.simcc import decode_simcc
    from onnx_runtime.unprojection import resize_geometry, unproject_points

    started = time.perf_counter()
    sidecar = load_sidecar(sidecar_path)
    input_block = sidecar["input"]
    if input_block["resize"].get("method") != "affine_crop":
        raise SystemExit("the sidecar resize is not affine_crop")
    if sidecar["keypoint"]["decode"].get("method") != "simcc":
        raise SystemExit("the sidecar pose.decode is not method: simcc")
    semantics = {item["semantic"]: item for item in sidecar["outputs"]}
    output_names = [semantics["simcc_x"]["name"], semantics["simcc_y"]["name"]]
    keypoint_count = int(semantics["simcc_x"]["keypoint_count"])
    for semantic in ("simcc_x", "simcc_y"):
        if int(semantics[semantic]["keypoint_axis"]) != 1:
            raise SystemExit(f"the sidecar {semantic} keypoint_axis is not 1; decode_simcc reads (N, K, bins)")
        if int(semantics[semantic]["keypoint_count"]) != keypoint_count:
            raise SystemExit("the sidecar simcc_x and simcc_y have different keypoint_count values")
    output_dtypes = {p: [semantics[s]["dtype"][p] for s in ("simcc_x", "simcc_y")] for p in PRECISIONS}
    input_name = input_block["name"]
    color = input_block["color_format"]
    batch = int(sidecar["batching"]["batch"])
    if batch != BATCH:
        raise SystemExit(f"the sidecar batch is {batch}; this script runs batches of {BATCH}")
    entries = load_entries(out_dir, coco_root)
    persons = [dict(p, image_entry=e) for e in entries for p in e["persons"]]
    worker_dir = out_dir / "worker"
    worker_info = json.loads((worker_dir / "worker.json").read_text(encoding="utf-8"))
    if worker_info.get("worker_sha256") != sha256_file(WORKER):
        raise SystemExit("the worker file changed after the container step (worker.json has another SHA-256)")
    with np.load(worker_dir / "decoded.npz") as data:
        decoded = {key: data[key] for key in data.files}
    affine_call = worker_info["topdown_affine_call"]

    results: dict[str, Any] = {"sizes": {}, "host_decode": {}}
    for entry in entries:
        host_image = load_image_bgr(entry["host_path"])
        up_image = decoded[entry["key"]]
        same_shape = host_image.shape == up_image.shape
        diff = int(np.abs(host_image.astype(np.int16) - up_image.astype(np.int16)).max()) if same_shape else None
        results["host_decode"][entry["key"]] = {"same_shape": same_shape, "max_abs_diff": diff}

    for size in sizes:
        log(f"size {size}")
        upstream = Upstream(worker_dir / f"upstream_{size}.npz")
        target = target_hw(sidecar, size)
        resize = size_resize(sidecar, size)
        policy = crop_policy(resize)
        border = border_value(policy["pad_value"], color)
        call_ok = (resize.get("interpolation") == "linear" and affine_call["flags_inter_linear"]
                   and not affine_call["border_mode_given"] and not affine_call["border_value_given"]
                   and border == (0.0, 0.0, 0.0))
        normalizers = {p: make_normalizer(input_block["normalization"], color,
                                          normalization_by_precision=input_block.get("normalization_by_precision"),
                                          precision=p, dtype=input_block["dtype"][p],
                                          compute_dtype=resize.get("compute_dtype")) for p in PRECISIONS}
        g1b_variants = {
            "color_format: bgr": make_normalizer(input_block["normalization"], "bgr" if color == "rgb" else "rgb"),
            "normalization: unit_float": make_normalizer("unit_float", color),
            "normalization: none": make_normalizer("none", color),
        }
        g1a_variants = {
            "M: exact-math (float64)": None,
            "crop_policy.expand_ratio: 1.0": {**resize, "crop_policy": {**policy, "expand_ratio": 1.0}},
            "crop_policy.maintain_aspect_ratio: false": {**resize, "crop_policy": {**policy,
                                                                                   "maintain_aspect_ratio": False}},
            "crop_policy.pad_value: 114": {**resize, "crop_policy": {**policy, "pad_value": 114}},
            "interpolation: nearest": {**resize, "interpolation": "nearest"},
            "crop channels swapped (BGR to RGB before the normalizer)": "swap",
        }
        g7_variants = ("M[:, 2] + 0.5 (a half-pixel shift of the crop)", "interpolation: nearest",
                       "crop channels swapped (BGR to RGB before the normalizer)")
        record: dict[str, Any] = {"target_hw": list(target), "persons": {}, "precisions": {}}
        metas: list[Any] = []
        crops_a: list[np.ndarray] = []
        crops_b: list[np.ndarray] = []
        crops_g7: dict[str, list[np.ndarray]] = {name: [] for name in g7_variants}
        tensors_up: list[np.ndarray] = []
        g1a_fail: list[str] = []
        g1b_fail: list[str] = []
        g1a_controls: dict[str, list[str]] = {name: [] for name in g1a_variants}
        g1b_controls: dict[str, list[str]] = {name: [] for name in g1b_variants}
        for person in persons:
            key = person["key"]
            entry = person["image_entry"]
            source = decoded[entry["key"]]
            src_h, src_w = source.shape[:2]
            meta = resize_geometry(resize, bbox_xyxy=person["box_f32"])
            crop_a, crop_meta = affine_person_crop(source, person["box_f32"], target, resize, color_format=color)
            if crop_meta != meta:
                raise SystemExit(f"{size} {key}: affine_person_crop and resize_geometry disagree")
            up_crop = upstream.get(key, "crop")
            up_tensor = upstream.get(key, "tensor").astype(np.float32)
            up_matrix = upstream.get(key, "matrix")
            m_equal = bool(np.array_equal(meta.matrix, up_matrix))
            center_up = upstream.get(key, "input_center").astype(np.float32)
            scale_up = upstream.get(key, "input_scale").astype(np.float32)
            center_size_equal = ([meta.center_x, meta.center_y] == [float(v) for v in center_up]
                                 and [meta.crop_w, meta.crop_h] == [float(v) for v in scale_up])
            rewarp_equal = bool(upstream.get(key, "rewarp_equal"))
            mask = pad_mask(meta, src_w, src_h)
            border_px = np.array(border, np.float64)
            pad_ok = bool(np.all(up_crop[mask] == border_px) and np.all(crop_a[mask] == border_px))
            crop_diff = np.abs(crop_a.astype(np.int16) - up_crop.astype(np.int16))
            # G1a (5): the plain upstream call (TopdownAffine: INTER_LINEAR, default border) with the
            # upstream M on the host OpenCV. The host crop must equal it bit for bit.
            host_ref = cv2.warpAffine(source, up_matrix, (target[1], target[0]), flags=cv2.INTER_LINEAR)
            host_ref_equal = bool(np.array_equal(crop_a, host_ref))
            grey_ok = int(crop_diff.max()) <= GREY_LIMIT
            person_rec: dict[str, Any] = {
                "box_f32": person["box_f32"], "geometry": geometry_facts(person["box_f32"], target, resize, meta,
                                                                          (src_w, src_h)),
                "M_equal": m_equal, "center_size_equal": center_size_equal, "rewarp_equal": rewarp_equal,
                "pad_pixels": int(mask.sum()), "pad_ok": pad_ok, "host_reference_warp_equal": host_ref_equal,
                "crop_max_grey_diff": int(crop_diff.max()), "crop_pixels_differ": int(np.count_nonzero(crop_diff.any(-1))),
                "G1a": {}, "G1b": {},
            }
            cause_ok = (m_equal and center_size_equal and rewarp_equal and pad_ok and call_ok and host_ref_equal
                        and grey_ok)
            for precision in PRECISIONS:
                tensor_a = normalizers[precision](crop_a)
                tensor_b = normalizers[precision](up_crop)
                diff_a = float(np.abs(tensor_a - up_tensor).max())
                diff_b = float(np.abs(tensor_b - up_tensor).max())
                ok_a = diff_a == 0 or cause_ok
                person_rec["G1a"][precision] = {"max_abs_diff": diff_a, "pass": ok_a,
                                                "cause": None if diff_a == 0 else
                                                ("cv2.warpAffine of two OpenCV builds" if cause_ok else "unexplained")}
                person_rec["G1b"][precision] = {"max_abs_diff": diff_b, "pass": diff_b == 0}
                if not ok_a:
                    g1a_fail.append(f"{key}/{precision}")
                if diff_b != 0:
                    g1b_fail.append(f"{key}/{precision}")
            crops_a.append(crop_a)
            crops_b.append(up_crop)
            tensors_up.append(up_tensor)
            metas.append(meta)
            # G1a controls: one wrong value each, with the rule of G1a (fp32 normalizer).
            for name, variant in g1a_variants.items():
                if variant is None:
                    v_meta = meta._replace(warp=tuple(float(v) for v in exact_math_matrix(
                        person["source_xyxy"], target, float(policy["expand_ratio"])).ravel()))
                    v_crop = cv2.warpAffine(source, v_meta.matrix, (target[1], target[0]), flags=cv2.INTER_LINEAR,
                                            borderMode=cv2.BORDER_CONSTANT, borderValue=border)
                    v_call = call_ok
                    v_border = border_px
                elif variant == "swap":
                    v_crop, v_meta = np.ascontiguousarray(crop_a[..., ::-1]), meta
                    v_call = call_ok
                    v_border = border_px
                else:
                    v_crop, v_meta = affine_person_crop(source, person["box_f32"], target, variant, color_format=color)
                    v_policy = crop_policy(variant)
                    v_border = np.array(border_value(v_policy["pad_value"], color), np.float64)
                    v_call = (variant.get("interpolation") == "linear" and affine_call["flags_inter_linear"]
                              and not affine_call["border_mode_given"] and not affine_call["border_value_given"]
                              and tuple(v_border) == (0.0, 0.0, 0.0))
                v_tensor = normalizers["fp32"](v_crop)
                v_mask = pad_mask(v_meta, src_w, src_h)
                v_pad = bool(np.all(up_crop[v_mask] == v_border) and np.all(v_crop[v_mask] == v_border))
                v_center = ([v_meta.center_x, v_meta.center_y] == [float(v) for v in center_up]
                            and [v_meta.crop_w, v_meta.crop_h] == [float(v) for v in scale_up])
                v_grey = int(np.abs(v_crop.astype(np.int16) - up_crop.astype(np.int16)).max())
                v_cause = (bool(np.array_equal(v_meta.matrix, up_matrix)) and v_center and rewarp_equal and v_pad
                           and v_call and bool(np.array_equal(v_crop, host_ref)) and v_grey <= GREY_LIMIT)
                if not (float(np.abs(v_tensor - up_tensor).max()) == 0 or v_cause):
                    g1a_controls[name].append(key)
                if name in crops_g7:
                    crops_g7[name].append(v_crop)
            # G7 control: a half-pixel shift of the crop (the host M with 0.5 added to the translation).
            shifted = meta.matrix.copy()
            shifted[:, 2] += 0.5
            crops_g7["M[:, 2] + 0.5 (a half-pixel shift of the crop)"].append(
                cv2.warpAffine(source, shifted, (target[1], target[0]), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=border))
            for name, normalizer in g1b_variants.items():
                if float(np.abs(normalizer(up_crop) - up_tensor).max()) != 0:
                    g1b_controls[name].append(key)
            record["persons"][key] = person_rec
        record["G1a"] = {"pass": not g1a_fail, "failed": g1a_fail,
                         "max_abs_diff": max(r["G1a"][p]["max_abs_diff"] for r in record["persons"].values()
                                             for p in PRECISIONS),
                         "max_grey_diff": max(r["crop_max_grey_diff"] for r in record["persons"].values()),
                         "persons_nonzero": sum(1 for r in record["persons"].values()
                                                if r["G1a"]["fp32"]["max_abs_diff"] != 0),
                         "host_reference_warp_equal": sum(1 for r in record["persons"].values()
                                                          if r["host_reference_warp_equal"]),
                         "grey_limit": GREY_LIMIT, "call_ok": call_ok}
        record["G1b"] = {"pass": not g1b_fail, "failed": g1b_fail,
                         "max_abs_diff": max(r["G1b"][p]["max_abs_diff"] for r in record["persons"].values()
                                             for p in PRECISIONS)}
        record["G1a_controls"] = {name: {"fails_gate": bool(keys), "persons_failed": keys}
                                  for name, keys in g1a_controls.items()}
        record["G1b_controls"] = {name: {"fails_gate": bool(keys), "persons_failed": keys}
                                  for name, keys in g1b_controls.items()}

        # G4 and G4b: the decode and the unprojection alone, on the upstream outputs.
        up_bins: dict[str, np.ndarray] = {}
        bounds: dict[str, float] = {}
        g4 = {"pass": True, "persons_failed": [], "max_coord_diff": 0.0, "scores_not_equal": 0}
        g4b = {"pass": True, "persons_failed": [], "max_coord_diff_px": 0.0, "max_bound_px": 0.0,
               "min_bound_px": None}
        g4_controls: dict[str, list[str]] = {"half-bin offset": [], "softmax score": [], "no -1 rule": []}
        g4b_controls: dict[str, list[str]] = {"+0.5 px offset": [], "inverse with crop_policy.expand_ratio: 1.0": []}
        ratio_one = {**resize, "crop_policy": {**policy, "expand_ratio": 1.0}}
        ratio_one_meta = {p["key"]: resize_geometry(ratio_one, bbox_xyxy=p["box_f32"]) for p in persons}
        upstream_minus_one = 0
        upstream_ties = 0
        upstream_nan = 0
        branches_real = {name: 0 for name in DECODE_BRANCHES}
        for person, meta in zip(persons, metas):
            key = person["key"]
            raw_x, raw_y = upstream.get(key, "raw_x"), upstream.get(key, "raw_y")
            if raw_x.shape[0] != keypoint_count:
                raise SystemExit(f"{size} {key}: {raw_x.shape[0]} keypoints, the sidecar says {keypoint_count}")
            up_kpt_crop = upstream.get(key, "kpt_crop").astype(np.float64)
            up_score = upstream.get(key, "score")
            up_src = upstream.get(key, "kpt_src").astype(np.float64)
            host = decode_simcc(raw_x[None], raw_y[None], target)
            bins, kpt, scores = host.bins[0], host.keypoints[0], host.scores[0]
            up_bins[key] = bins
            upstream_minus_one += int(np.count_nonzero(bins[:, 0] < 0))
            upstream_nan += int(np.count_nonzero(~np.isfinite(raw_x)) + np.count_nonzero(~np.isfinite(raw_y)))
            upstream_ties += int(np.count_nonzero((raw_x == raw_x.max(-1, keepdims=True)).sum(-1) > 1)
                                 + np.count_nonzero((raw_y == raw_y.max(-1, keepdims=True)).sum(-1) > 1))
            for name, count in decode_branch_counts(raw_x, raw_y).items():
                branches_real[name] += count
            coord_diff = np.abs(kpt - up_kpt_crop)
            coord_ok = bool(np.all(coord_diff <= DECODE_ULPS * spacing32(up_kpt_crop)))
            score_eq = scores_equal(scores, up_score)
            score_equal = bool(score_eq.all())
            g4["max_coord_diff"] = max(g4["max_coord_diff"], float(coord_diff.max()))
            g4["scores_not_equal"] += int(np.count_nonzero(~score_eq))
            if not (coord_ok and score_equal):
                g4["pass"] = False
                g4["persons_failed"].append(key)
            for name in g4_controls:
                variant = decode_variant(raw_x, raw_y, target, name)
                v_ok = (np.all(np.abs(variant["model_xy"] - up_kpt_crop) <= DECODE_ULPS * spacing32(up_kpt_crop))
                        and bool(scores_equal(variant["scores"], up_score).all()))
                if not v_ok:
                    g4_controls[name].append(key)
            magnitude = max(abs(meta.center_x), abs(meta.center_y), meta.crop_w, meta.crop_h,
                            float(np.abs(up_src).max()))
            bound = float(UNPROJ_ULPS * spacing32(magnitude))
            bounds[key] = bound
            mine = unproject_points(up_kpt_crop, meta, scale="pixel")
            src_diff = float(np.abs(mine - up_src).max())
            g4b["max_coord_diff_px"] = max(g4b["max_coord_diff_px"], src_diff)
            g4b["max_bound_px"] = max(g4b["max_bound_px"], bound)
            g4b["min_bound_px"] = bound if g4b["min_bound_px"] is None else min(g4b["min_bound_px"], bound)
            record["persons"][key]["G4b_max_px"] = src_diff
            record["persons"][key]["bound_px"] = bound
            if src_diff > bound:
                g4b["pass"] = False
                g4b["persons_failed"].append(key)
            exact_meta = meta._replace(warp=tuple(float(v) for v in exact_math_matrix(
                person["source_xyxy"], target, float(policy["expand_ratio"])).ravel()))
            exact_diff = float(np.abs(unproject_points(up_kpt_crop, exact_meta, scale="pixel") - up_src).max())
            g4b["exact_math_inverse_max_px"] = max(g4b.get("exact_math_inverse_max_px", 0.0), exact_diff)
            if float(np.abs(unproject_points(up_kpt_crop + 0.5, meta, scale="pixel") - up_src).max()) > bound:
                g4b_controls["+0.5 px offset"].append(key)
            if float(np.abs(unproject_points(up_kpt_crop, ratio_one_meta[key], scale="pixel") - up_src).max()) > bound:
                g4b_controls["inverse with crop_policy.expand_ratio: 1.0"].append(key)
        # G4 on the crafted rows: the upstream decode of the worker on rows with the decode branches
        # that the real outputs do not have (CRAFTED_CASES of the worker).
        crafted_x, crafted_y = upstream.data["crafted__raw_x"], upstream.data["crafted__raw_y"]
        crafted_kpt = upstream.data["crafted__kpt_crop"].astype(np.float64)
        crafted_score = upstream.data["crafted__score"]
        host_crafted = decode_variant(crafted_x, crafted_y, target)
        crafted_coord = np.abs(host_crafted["model_xy"] - crafted_kpt)
        crafted_score_eq = scores_equal(host_crafted["scores"], crafted_score)
        crafted_ok = (bool(np.all(np.isfinite(host_crafted["model_xy"])))
                      and bool(np.all(crafted_coord <= DECODE_ULPS * spacing32(crafted_kpt)))
                      and bool(crafted_score_eq.all()))
        branches_crafted = decode_branch_counts(crafted_x, crafted_y)
        g4["crafted"] = {"pass": crafted_ok, "keypoints": int(crafted_kpt.shape[0]),
                         "max_coord_diff": float(crafted_coord.max()),
                         "scores_not_equal": int(np.count_nonzero(~crafted_score_eq)),
                         "upstream_bins_minus_one": int(np.count_nonzero(crafted_kpt[:, 0] < 0)),
                         "cases": worker_info["sizes"][size].get("crafted")}
        if not crafted_ok:
            g4["pass"] = False
            g4["persons_failed"].append("crafted")
        for name in g4_controls:
            variant = decode_variant(crafted_x, crafted_y, target, name)
            v_ok = (bool(np.all(np.abs(variant["model_xy"] - crafted_kpt) <= DECODE_ULPS * spacing32(crafted_kpt)))
                    and bool(scores_equal(variant["scores"], crafted_score).all()))
            if not v_ok:
                g4_controls[name].append("crafted")
        record["decode_branches"] = {name: {"real": branches_real[name], "crafted": branches_crafted[name]}
                                     for name in DECODE_BRANCHES}
        record["G4"] = g4
        record["G4b"] = g4b
        record["G4_controls"] = {name: {"fails_gate": bool(keys), "persons_failed": keys}
                                 for name, keys in g4_controls.items()}
        record["G4b_controls"] = {name: {"fails_gate": bool(keys), "persons_failed": keys}
                                  for name, keys in g4b_controls.items()}
        record["upstream"] = {"keypoints_score_le_0": upstream_minus_one, "argmax_tie_rows": upstream_ties,
                              "non_finite_values": upstream_nan,
                              "persons": len(persons)}

        # ONNX runs: G3, G5 (path B), G7 (path A), G6 file checks.
        upstream_rows = worker_info["sizes"][size]["rows"]
        image_of = [person["image"] for person in persons]
        for precision in PRECISIONS:
            artifact = sidecar["sizes"][size]["onnx"]["precision_artifacts"][precision]
            onnx_path = EXPORTS / artifact["filename"]
            sha = sha256_file(onnx_path)
            bundle = create_session(onnx_path, provider="cuda", batch_size=BATCH)
            session = bundle.session
            inputs = session.get_inputs()
            outputs = {item.name: item for item in session.get_outputs()}
            expected_shapes = sidecar["sizes"][size]["onnx"]["output_shapes"]
            shapes_ok = all(
                len(outputs[name].shape) == len(shape)
                and all(want == -1 or got == want for got, want in zip(outputs[name].shape, shape))
                for name, shape in zip(output_names, expected_shapes))
            sidecar_shape = [BATCH if int(v) == -1 else int(v) for v in sidecar["sizes"][size]["input"]["shape"]]
            ort_types = {"float32": "tensor(float)", "float16": "tensor(float16)"}
            file_check = {"sha256_equal": sha == artifact["sha256"], "input_name_equal": inputs[0].name == input_name,
                          "input_shape_ok": (list(inputs[0].shape) == sidecar_shape
                                             and sidecar_shape[2:] == [target[0], target[1]]),
                          "input_dtype_ok": inputs[0].type == ort_types.get(input_block["dtype"][precision]),
                          "output_shapes_ok": shapes_ok,
                          "output_dtypes_ok": [outputs[name].type for name in output_names]
                          == [ort_types.get(d) for d in output_dtypes[precision]],
                          "providers": bundle.providers}
            normalize = normalizers[precision]
            rows_up = run_onnx(session, input_name, output_names, tensors_up)
            rows_b = run_onnx(session, input_name, output_names, [normalize(c) for c in crops_b])
            rows_a = run_onnx(session, input_name, output_names, [normalize(c) for c in crops_a])
            rows_g7 = {name: run_onnx(session, input_name, output_names, [normalize(c) for c in crops])
                       for name, crops in crops_g7.items()}
            del bundle, session
            off_rows = None
            if precision == "fp32":
                off_session = tf32_off_session(onnx_path)
                off_rows = run_onnx(off_session, input_name, output_names, tensors_up)
                del off_session
            prec: dict[str, Any] = {"G6_file": file_check, "persons": {}}
            all_diff, peak_diff, off_diff = [], [], []
            g5_fail, g5a_fail = [], []
            path_a_within = 0
            path_a_pos: list[np.ndarray] = []
            path_a_score: list[np.ndarray] = []
            g7_count = 0
            g7_person: list[float] = []
            g7_controls: dict[str, list[float]] = {name: [] for name in g7_variants}
            rows_side = {"B": {}, "A": {}}
            controls: dict[str, list[str]] = {"half-bin offset": [], "softmax score": [], "+0.5 px offset": [],
                                              "inverse with crop_policy.expand_ratio: 1.0": []}
            summary = {"keypoints": 0, "bin_changes": 0, "sign_changes": 0, "max_pos_diff_same_bin_px": 0.0,
                       "max_pos_diff_bin_change_px": 0.0, "max_score_diff": 0.0}
            for index, (person, meta) in enumerate(zip(persons, metas)):
                key = person["key"]
                raw_x, raw_y = upstream.get(key, "raw_x"), upstream.get(key, "raw_y")
                (ox, oy), (bx, by), (ax, ay) = rows_up[index], rows_b[index], rows_a[index]
                dx = np.abs(ox.astype(np.float64) - raw_x)
                dy = np.abs(oy.astype(np.float64) - raw_y)
                all_diff.extend([dx.reshape(-1), dy.reshape(-1)])
                bins = up_bins[key]
                rows = np.arange(bins.shape[0])
                peak_diff.append(np.concatenate([dx[rows, np.argmax(raw_x, -1)], dy[rows, np.argmax(raw_y, -1)]]))
                r_xy = np.stack([dx.max(-1), dy.max(-1)], axis=1)
                if off_rows is not None:
                    fx, fy = off_rows[index]
                    off_diff.extend([np.abs(fx.astype(np.float64) - upstream.get(key, "raw_x_off")).reshape(-1),
                                     np.abs(fy.astype(np.float64) - upstream.get(key, "raw_y_off")).reshape(-1)])
                up_scores = upstream.get(key, "score_src")
                up_source = upstream.get(key, "kpt_src")
                bound = bounds[key]
                side_b = decode_person(bx, by, target, meta)
                cmp_b = compare_final(side_b, up_scores, up_source, bins, (raw_x, raw_y), r_xy, bound)
                g1b_zero = record["persons"][key]["G1b"][precision]["max_abs_diff"] == 0
                same_as_g3 = bool(np.array_equal(bx, ox) and np.array_equal(by, oy))
                if not cmp_b["pass"]:
                    g5_fail.append(key)
                if g1b_zero and not same_as_g3:
                    g5a_fail.append(key)
                side_a = decode_person(ax, ay, target, meta)
                cmp_a = compare_final(side_a, up_scores, up_source, bins, (raw_x, raw_y), r_xy, bound)
                path_a_within += int(cmp_a["pass"])
                path_a_pos.append(cmp_a.pop("pos_diff_all"))
                path_a_score.append(np.abs(side_a["scores"].astype(np.float64) - up_scores.astype(np.float64)))
                cmp_b.pop("pos_diff_all")
                for side_name, side in (("B", side_b), ("A", side_a)):
                    if side["source_xy"].shape == (keypoint_count, 2):
                        rows_side[side_name][image_of[index]] = rows_side[side_name].get(image_of[index], 0) + 1
                outliers_a = g7_outliers(side_a["bins"], bins)
                g7_count += int(outliers_a.sum())
                g7_person.append(float(outliers_a.mean()))
                cmp_a["G7_outliers"] = int(outliers_a.sum())
                cmp_a["G7_outlier_fraction"] = float(outliers_a.mean())
                for name in g7_variants:
                    cx, cy = rows_g7[name][index]
                    g7_controls[name].append(float(g7_outliers(decode_variant(cx, cy, target)["bins"], bins).mean()))
                for name in controls:
                    if name == "inverse with crop_policy.expand_ratio: 1.0":
                        variant = decode_person(bx, by, target, ratio_one_meta[key])
                    else:
                        variant = decode_person(bx, by, target, meta, name)
                    if not compare_final(variant, up_scores, up_source, bins, (raw_x, raw_y), r_xy, bound)["pass"]:
                        controls[name].append(key)
                summary["keypoints"] += cmp_b["keypoints"]
                summary["bin_changes"] += cmp_b["bin_changes"]
                summary["sign_changes"] += cmp_b["sign_change"]
                summary["max_pos_diff_same_bin_px"] = max(summary["max_pos_diff_same_bin_px"],
                                                          cmp_b["max_pos_diff_same_bin_px"])
                summary["max_pos_diff_bin_change_px"] = max(summary["max_pos_diff_bin_change_px"],
                                                            cmp_b["max_pos_diff_bin_change_px"])
                if cmp_b["max_score_diff"] is not None:
                    summary["max_score_diff"] = max(summary["max_score_diff"], cmp_b["max_score_diff"])
                prec["persons"][key] = {"G3_max": float(max(dx.max(), dy.max())), "G5": cmp_b,
                                        "G5a_same_as_G3": same_as_g3, "path_A": cmp_a}
            positions_a = np.concatenate(path_a_pos) if path_a_pos else np.zeros(0)
            prec["G3"] = {"all_values": stats(np.concatenate(all_diff)), "at_upstream_peaks": stats(np.concatenate(peak_diff)),
                          "tf32_off_fp32": stats(np.concatenate(off_diff)) if off_diff else None}
            rows = {e["key"]: {"upstream": int(upstream_rows[e["key"]]), "sidecar_B": rows_side["B"].get(e["key"], 0),
                               "sidecar_A": rows_side["A"].get(e["key"], 0)} for e in entries}
            rows_b_ok = all(r["sidecar_B"] == r["upstream"] for r in rows.values())
            rows_a_ok = all(r["sidecar_A"] == r["upstream"] for r in rows.values())
            prec["G5"] = {"pass": not g5_fail and not g5a_fail and rows_b_ok, "persons_failed": g5_fail,
                          "G5a_failed": g5a_fail, "rows_equal": rows_b_ok, "rows": rows, "summary": summary}
            keypoints_total = len(persons) * keypoint_count
            median = float(np.median(g7_person))
            prec["G7"] = {"pass": median <= G7_MAX_MEDIAN_FRACTION and rows_a_ok,
                          "median_person_outlier_fraction": median, "max_median": G7_MAX_MEDIAN_FRACTION,
                          "bin_tolerance": G7_BIN_TOLERANCE, "rows_equal": rows_a_ok,
                          "person_outlier_fraction": stats(np.array(g7_person)),
                          "outliers_all_keypoints": g7_count, "keypoints": keypoints_total,
                          "outlier_fraction_all_keypoints": g7_count / keypoints_total}
            prec["path_A"] = {"persons_within_G5_rule": path_a_within, "persons": len(persons),
                              "position_diff_px": stats(positions_a),
                              "score_diff": stats(np.concatenate(path_a_score)) if path_a_score else {"count": 0},
                              "note": "data; the gate of path A is G7 (the host crop has the OpenCV warp difference "
                                      "of G1a)"}
            prec["controls"] = {f"G5: {name}": {"fails_gate": bool(keys), "persons_failed": keys}
                                for name, keys in controls.items()}
            for name, values in g7_controls.items():
                control_median = float(np.median(values))
                prec["controls"][f"G7: {name}"] = {"fails_gate": control_median > G7_MAX_MEDIAN_FRACTION,
                                                   "median_person_outlier_fraction": control_median}
            record["precisions"][precision] = prec
            log(f"  {size} {precision}: G3 max {prec['G3']['all_values'].get('max')}, G5 {prec['G5']['pass']}, "
                f"bin changes {summary['bin_changes']}, G7 {prec['G7']['pass']} (median {median:.4f})")
        log(f"  {size}: G1a {record['G1a']['pass']} (max grey {record['G1a']['max_grey_diff']}), "
            f"G1b {record['G1b']['pass']}, G4 {record['G4']['pass']}, G4b {record['G4b']['pass']} "
            f"(max {record['G4b']['max_coord_diff_px']:.3g} px)")
        results["sizes"][size] = record

    results["G2"] = coverage(sidecar, results, persons, entries, sizes)
    results["G6"] = batch_check(batch_report, sidecar, results, sizes)
    summary = gate_summary(results, sizes)
    scripts = [script_record(Path(__file__)), script_record(WORKER)]
    summary["scripts_committed_unchanged"] = all(item["unchanged_from_head"] for item in scripts)
    document = {
        "script": "decisions/scripts/rtmw_parity.py",
        "run": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seconds": round(time.perf_counter() - started, 1),
        "gates": GATES,
        "summary": summary,
        "sizes_run": list(sizes),
        "sidecar": {"path": public(sidecar_path), "sha256": sha256_file(sidecar_path)},
        "batch_report": {"path": public(batch_report), "sha256": sha256_file(batch_report)},
        "images": [{k: v for k, v in e.items() if k != "host_path"} for e in entries],
        "scripts": scripts,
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
    return 0 if summary["all_pass"] else 1


def coverage(sidecar: Mapping[str, Any], results: Mapping[str, Any], persons: Sequence[Mapping[str, Any]],
             entries: Sequence[Mapping[str, Any]], sizes: Sequence[str]) -> dict[str, Any]:
    """G2: the branch coverage."""
    needed = ("tall", "wide", "tie", "window_outside", "upscale", "downscale", "image_with_2_or_more_persons")
    multi = [e["key"] for e in entries if len(e["persons"]) >= 2]
    by_input: dict[str, dict[str, list[str]]] = {}
    decode_by_input: dict[str, dict[str, dict[str, int]]] = {}
    for size in sizes:
        record = results["sizes"][size]
        input_key = "x".join(str(v) for v in record["target_hw"])
        branch = by_input.setdefault(input_key, {name: [] for name in needed})
        branch["image_with_2_or_more_persons"] = multi
        for key, person in record["persons"].items():
            facts = person["geometry"]
            names = [facts["branch"], facts["scale_class"]]
            if facts["window_outside"] and person["pad_pixels"] > 0:
                names.append("window_outside")
            for name in names:
                if name in branch and key not in branch[name]:
                    branch[name].append(key)
        counts = decode_by_input.setdefault(input_key, {name: {"real": 0, "crafted": 0} for name in DECODE_BRANCHES})
        for name, value in record["decode_branches"].items():
            counts[name]["real"] += value["real"]
            counts[name]["crafted"] += value["crafted"]
    all_inputs = sorted({"x".join(str(v) for v in target_hw(sidecar, s)) for s in sidecar["sizes"]})
    missing_inputs = [key for key in all_inputs if key not in by_input]
    missing = {key: [name for name in needed if not branch[name]] for key, branch in by_input.items()}
    decode_missing = {key: [name for name in DECODE_BRANCHES if counts[name]["real"] + counts[name]["crafted"] == 0]
                      for key, counts in decode_by_input.items()}
    score_le_0 = {s: results["sizes"][s]["upstream"]["keypoints_score_le_0"] for s in sizes}
    passed = not missing_inputs and not any(missing.values()) and not any(decode_missing.values())
    return {"pass": passed, "branches": by_input, "missing": missing,
            "decode_coverage": decode_by_input, "decode_coverage_missing": decode_missing,
            "input_sizes_missing": missing_inputs, "upstream_keypoints_score_le_0": score_le_0,
            "note": "'branches' are the image branches; 'window_outside' needs pad pixels. 'decode_coverage' is "
                    "not an image branch: a real image cannot give the decode branches score <= 0, argmax tie and "
                    "NaN. Their coverage is the landed vector cases of post.pose.decode.simcc (decode_simcc passes "
                    "15 of 15) and G4 on the crafted rows from a real person through mmpose SimCCLabel.decode, "
                    "compared bit for bit (skellytracker session reading, 2026-11-09)"}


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
    missing = [f"{s}/{p}/b{t}" for (s, p) in expected for t in VERIFICATION_TARGETS if (s, p, t) not in covered]
    files_ok = all(all(prec["G6_file"][k] for k in ("sha256_equal", "input_name_equal", "input_shape_ok",
                                                     "input_dtype_ok", "output_shapes_ok", "output_dtypes_ok"))
                   for size in sizes for prec in results["sizes"][size]["precisions"].values())
    profile_id = sidecar["batching"]["batch_conversion"]["profile_id"]
    profile_ok = report.get("profile_id") == profile_id
    passed = (report.get("batch_conversion") == "converts" and not bad_tuples and not missing and files_ok
              and profile_ok)
    return {"pass": passed, "verdict": report.get("batch_conversion"), "profile_id": report.get("profile_id"),
            "sidecar_profile_id": profile_id, "profile_id_equal": profile_ok,
            "S": report.get("S"), "skellytracker_commit": report.get("skellytracker_commit"),
            "versions": report.get("versions"), "tuples": len(report.get("tuples", [])), "bad_tuples": bad_tuples,
            "missing_tuples": missing, "run_files_ok": files_ok}


def gate_summary(results: Mapping[str, Any], sizes: Sequence[str]) -> dict[str, Any]:
    data = results["sizes"]
    summary: dict[str, Any] = {
        "G1a": {s: data[s]["G1a"]["pass"] for s in sizes},
        "G1a_max_abs_diff": {s: data[s]["G1a"]["max_abs_diff"] for s in sizes},
        "G1a_max_grey_diff": {s: data[s]["G1a"]["max_grey_diff"] for s in sizes},
        "G1a_persons_nonzero": {s: data[s]["G1a"]["persons_nonzero"] for s in sizes},
        "G1b": {s: data[s]["G1b"]["pass"] for s in sizes},
        "G1b_max_abs_diff": {s: data[s]["G1b"]["max_abs_diff"] for s in sizes},
        "G2": results["G2"]["pass"],
        "G3_max": {f"{s}/{p}": data[s]["precisions"][p]["G3"]["all_values"].get("max")
                   for s in sizes for p in data[s]["precisions"]},
        "G3_p99": {f"{s}/{p}": data[s]["precisions"][p]["G3"]["all_values"].get("p99")
                   for s in sizes for p in data[s]["precisions"]},
        "G4": {s: data[s]["G4"]["pass"] for s in sizes},
        "G4b": {s: data[s]["G4b"]["pass"] for s in sizes},
        "G4b_max_px": {s: data[s]["G4b"]["max_coord_diff_px"] for s in sizes},
        "G5": {f"{s}/{p}": data[s]["precisions"][p]["G5"]["pass"] for s in sizes for p in data[s]["precisions"]},
        "G5_summary": {f"{s}/{p}": data[s]["precisions"][p]["G5"]["summary"]
                       for s in sizes for p in data[s]["precisions"]},
        "path_A_within_G5_rule": {f"{s}/{p}": f"{data[s]['precisions'][p]['path_A']['persons_within_G5_rule']}/"
                                              f"{data[s]['precisions'][p]['path_A']['persons']}"
                                  for s in sizes for p in data[s]["precisions"]},
        "G6": results["G6"]["pass"],
        "G7": {f"{s}/{p}": data[s]["precisions"][p]["G7"]["pass"] for s in sizes for p in data[s]["precisions"]},
        "G7_median_person_outlier_fraction": {f"{s}/{p}": data[s]["precisions"][p]["G7"]
                                              ["median_person_outlier_fraction"]
                                              for s in sizes for p in data[s]["precisions"]},
        "upstream_keypoints_score_le_0": results["G2"]["upstream_keypoints_score_le_0"],
    }
    controls: dict[str, dict[str, bool]] = {}
    for s in sizes:
        controls[s] = {}
        for group in ("G1a_controls", "G1b_controls", "G4b_controls"):
            for name, c in data[s][group].items():
                controls[s][f"{group[:-9]}: {name}"] = c["fails_gate"]
        for name, c in data[s]["G4_controls"].items():
            controls[s][f"G4: {name}"] = c["fails_gate"]
        for p, prec in data[s]["precisions"].items():
            for name, c in prec["controls"].items():
                controls[s][f"{p} {name}"] = c["fails_gate"]
    summary["controls_fail"] = controls
    gates_pass = (all(summary["G1a"].values()) and all(summary["G1b"].values()) and summary["G2"]
                  and all(summary["G4"].values()) and all(summary["G4b"].values())
                  and all(summary["G5"].values()) and summary["G6"] and all(summary["G7"].values()))
    controls_fail = all(all(v.values()) for v in controls.values())
    summary["gates_pass"] = gates_pass
    summary["controls_all_fail"] = controls_fail
    summary["all_pass"] = gates_pass and controls_fail
    return summary


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="rtmw-wholebody133 sidecar parity check")
    parser.add_argument("command", choices=("images", "container", "run", "all"))
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--coco-root", type=Path, default=DEFAULT_COCO)
    parser.add_argument("--sidecar", type=Path, default=DEFAULT_SIDECAR)
    parser.add_argument("--batch-report", type=Path, default=DEFAULT_BATCH_REPORT)
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    parser.add_argument("--sizes", nargs="+", default=list(SIZES), choices=SIZES)
    parser.add_argument("--keys", nargs="+", default=None,
                        help="images step: the image keys to use (coco_<12 digits> or syn_*); default all")
    args = parser.parse_args(argv)
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    coco_root = args.coco_root.resolve()
    set_placeholders(coco_root, out_dir)
    if args.command in ("images", "all"):
        run_images(out_dir, coco_root, args.sizes, args.keys)
    if args.command in ("container", "all"):
        run_container(out_dir, coco_root, args.image)
    if args.command in ("run", "all"):
        job_sizes = [item["size"] for item in json.loads((out_dir / "job.json").read_text(encoding="utf-8"))["sizes"]]
        missing = [size for size in args.sizes if size not in job_sizes]
        if missing:
            raise SystemExit(f"the job of the container step has no sizes {missing}")
        return run_host(out_dir, coco_root, args.sidecar.resolve(), args.batch_report.resolve(), args.sizes,
                        args.image)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
