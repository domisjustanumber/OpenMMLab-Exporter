"""Parity check of the sidecar change proposal ``nms-clamp-order`` for ``rtmdet-person``.

This file uses ASD-STE100 Simplified Technical English.

The script does the parity check of the exporter guide (skellytracker
``specs/exporter-guide/sidecars/workflow/parity.md``) for the sidecar path of ``rtmdet-person``. The
reference file of the proposal (``plans/sidecar-reference-post_det_selection_nms.py``, part 3 of
``plans/sidecar-proposal-nms-clamp-order.md``) replaces the missing spec feature. The upstream
reference is mmdet 3.3.0 in the exporter image ``domscott/openmmlab-exporter:df-dcab32049439``: the
stored source predictions of ``tools/test.py`` (batch 1, run ``20261021T231118Z-<host>``) and, for
parity steps 3 and 4, the container worker ``rtmdet_nms_clamp_parity_worker.py``.

Scope: both sizes (nano 320, medium 640), batch 1, fp32, all 5000 images of COCO val2017 in file-name
order. The option ``--limit N`` takes a stride subset for a trial run. A trial run is not evidence.

Subcommands. Run them from the repository root with ``uv run python``:

- ``container --size S``: start the worker in the image. The command is ``docker run --rm --pull never
  --network none --gpus all`` with the repository read-only at ``/repo``, COCO read-only at ``/coco``
  and the output folder at ``/out``. It is the command of ``exporter.docker_runner.run_worker``, with a
  read-only repository, no network, no pull and a worker outside ``exporter/worker/``.
- ``host --size S``: the host part, on the GPU. For each image: the letterbox and the normalization of
  the committed host code (``onnx_runtime.preprocess.letterbox``, ``make_normalizer`` and
  ``stack_batch``, with the ``input`` block of ``rtmdet_person.model_report.onnx_input``); the ONNX file
  on CUDA through ``onnx_runtime.session.create_session`` (it calls ``ort.preload_dlls()`` first, D13;
  the CUDA TF32 default stays on, D14 and decision 0012); the pre-NMS rows; the control decode with
  ``onnx_runtime.decode_nms.NmsDecoder`` and the sidecar decode block
  ``rtmdet_person.model_report.decode_params()``; step 4 (the host tensor against the mmdet tensor of
  the worker); step 3 (the ONNX file on the mmdet tensor against the PyTorch rows of the worker). For
  the TF32-off diagnostic of step 3, a second CUDA session of the same file runs the mmdet tensor with
  ``use_tf32`` 0 (``tf32_off_session``).
- ``analyze``: the decodes, the comparisons and the gates. It writes the results.
- ``all``: ``container`` and ``host`` for each size, one size after the other, then ``analyze``. Only
  one step uses the GPU at a time.

Decodes. The reference file decodes the pre-NMS rows at confidence threshold 0, as the accuracy pass
does. The current text is the sidecar decode block of ``decode_params()``:

- ``CT``: the current text (``clamp_boxes: true``).
- ``CT+cap+size``: the current text with ``nms.pre_nms_top_k: 1000``, ``nms.level_strides: [8, 16, 32]``
  and ``nms.min_bbox_size: 0``.
- ``CL``: ``nms.clamp_to_input: true`` with ``clamp_boxes: true``.
- ``CO``: the clamp mapping, ``nms.clamp_to_input: true`` with ``clamp_boxes: false``.
- ``CO+cap``, ``CO+size`` and ``FULL``. ``FULL`` is the full mmdet mapping: ``CO`` with the cap and the
  size filter.
- ``MM64``: a literal copy of the mmdet order (gate (d)). ``MM32``: the same copy with the float32
  arithmetic of the secondary source. ``MM32`` has no gate.

The comparison with the mmdet output uses the stored source predictions (b1). It gives the row count
of each image, the AP and the AR100 (skellybench ``score_predictions``, faster-coco-eval, person
category, 100 detections), "no partner" (the mmdet rows that have no sidecar row of the same image at
IoU >= 0.9) and the partner difference. The partner difference is the largest coordinate difference
between a matched mmdet row and its sidecar row with the highest IoU, in source pixels. The script
gives its median, its p99 and its maximum.

Gates. They were set on 2026-10-25, before the first run. The source of each gate is in brackets.

- (a) [OpenMMLab-Exporter D5, ``rtmdet_person/ACCURACY_CONTRACT.md``, "Comparison thresholds"]: for the
  control decode and for each of the seven reference decodes (``CT`` to ``FULL``) of the fp32 ONNX rows
  of the host tensor, ``abs(AP - AP_source) <= 0.005``. ``AP_source`` is the AP of the stored source
  predictions. The script scores them again with skellybench.
- (b) [proposal part 5]: the reference file with the current text (``CT``) gives the same rows as the
  host decoder (the control decode) on the same ONNX rows. On each image the row count is the same.
  On each row the coordinates (``xyxy``, source pixels) agree within 1e-4 px (the host computes in
  float32), and the scores are equal. Rows with equal scores can be in a different order.
- (c) [proposal part 5]: ``CO`` is at least as close to the mmdet output as ``CT``. ``CO`` has no more
  mmdet rows with no partner, and no fewer images with an equal row count.
- (d) [proposal part 5]: ``FULL`` keeps the same rows (row indices) in the same order as ``MM64`` on
  every image. ``MM64`` is a copy of ``decode()`` of the secondary source
  ``notes/decisions/scripts/onnx_coco_eval_dense.py:91-112`` (commit ``c955162``): the clip, the
  per-level filter ``score > score_thr`` and the stable top ``nms_pre``, the concatenation of the
  levels, the rescale, the filter ``w > 0`` and ``h > 0``, the class-wise NMS (it suppresses
  ``IoU > iou_thr``), the stable sort and the top ``max_per_img``. The copy has two changes, as part 5
  of the proposal says. The clip is at the padded input ``[0, W_in] x [0, H_in]``. The rescale
  multiplies by ``src_w / n_w`` and ``src_h / n_h`` in float64, as the reference unprojection does.
  Thus the gate checks the order of the steps and not the float arithmetic. The NMS of the copy is a
  float64 port of the torchvision CPU NMS kernel (the ``batched_nms`` of the secondary source). The
  copy does not use code of the reference file.
- (e) [proposal part 5]: the cap and the size filter do not make the match with the mmdet output worse
  than ``CO``. Each of ``CO+cap``, ``CO+size`` and ``FULL`` has no more mmdet rows with no partner and no
  fewer images with an equal row count than ``CO``.
- (ctl) [the control of the task; the same control as the scratch runs of part 5]: the host decoder on
  the new ONNX rows gives the stored fp32 b1 predictions of the accuracy pass of run
  ``20261021T231118Z-<host>`` exactly. Each image has the same rows, and x, y, w, h, the score and the
  category are equal as float32.
- (step4) [guide step 4]: on each image, the maximum absolute difference between the host tensor and
  the mmdet tensor is 0. For each image with a nonzero maximum, the script finds the cause class:
  (1) the decoded image differs (``cv2.imread`` of OpenCV 5.0.0 on the host against ``cv2.imdecode`` of
  OpenCV 4.5.4 in mmcv); (2) the decoded image is equal and the canvas differs (``cv2.resize`` of the two
  OpenCV builds); (3) the canvas is equal and the tensor differs (the normalization); (0) the resized
  size, the source size or ``scale_factor`` differs. The gate passes when each image with a nonzero
  maximum is in class (1) or (2), because these causes are outside the model and the upstream code. The
  script gives the image count and the maximum of each class. Class (0) or class (3) fails the gate.
  The gate also fails when the worker cannot rebuild the mmdet tensor exactly (``LUT[c, canvas]``) on
  an image.
- (step3) [guide step 3]: the export error. The ONNX file runs on the mmdet tensor. The script compares
  its outputs with the PyTorch rows of the same tensor. It gives the maximum and the p99 of the
  absolute difference of ``boxes`` (px) and ``scores``, over all rows, over the rows with a PyTorch
  score above 0.05 and over the rows with a PyTorch score above 0.3 (the subset of decision 0012). Both
  sides keep TF32 on (D14, decision 0012), so the error holds the TF32 noise of two cuDNN builds. This
  is a measured quantity. It has no gate. Gates (b) to (e) measure the decode error above it.
- (step3, TF32 off) [diagnostic, added after the review of the first full run; no gate]: the same
  comparison with TF32 off on both sides. The ONNX file runs in a second CUDA session with
  ``use_tf32`` 0. Its other provider options and its session options are equal to those of the first
  session. The worker runs the PyTorch model again with ``torch.backends.cudnn.allow_tf32`` False. The
  script also gives the TF32 noise of each side: PyTorch with TF32 on against TF32 off, and ONNX with
  TF32 on against TF32 off. All the step-3 comparisons use the same rows: the subsets come from the
  PyTorch scores with TF32 on. The TF32-off error is the export error of the graph. The TF32-on error
  is the floor for the comparison of the final outputs, because the gated passes keep TF32 on (D14).
  The gates do not use the TF32-off data.

Other measurements have no gate: the mmdet output of the worker against the stored source
predictions; ``FULL`` and ``CT`` on the PyTorch rows of the worker against the mmdet output of the same
forward pass (the decode alone); ``FULL`` on the ONNX rows of the mmdet tensor; ``MM32`` against
``FULL``; the kept-row differences between the decodes; the branch counts of part 5 ("Test images").
Added after the review of the first full run: the TF32-off mmdet output against the stored source
predictions; ``FULL`` on the TF32-off ONNX rows and on the TF32-off PyTorch rows against the TF32-off
mmdet output; and the threshold dtype count. mmdet (``scores > score_thr`` on a float32 tensor), the
host decoder (ONNX ``NonMaxSuppression`` with a float32 ``score_threshold``) and ``MM32`` compare the
score with float32(0.05). The reference file and ``MM64`` compare in float64. The two compares differ
only for a score that is equal to float32(0.05). The script counts these pre-NMS rows in each row set.
For each image where ``FULL`` on the PyTorch rows does not pair with the mmdet output of the same forward
pass, the script also gives the cause (``explain_unpaired``). The reference file runs the NMS in
model-input pixels with a float64 IoU. mmdet runs the NMS of mmcv 2.1.0 on CUDA in source pixels, with
the float32 test ``interS > threshold * (Sa + Sb - interS)`` (``nms_cuda_kernel.cuh``). The two can
differ when the IoU is very near the threshold.

Outputs in ``--out``: ``worker_<size>/`` (the chunks of the worker), ``rtmdet-person-<size>_image_ids.json``,
``rtmdet-person-<size>_raw.npz`` (the pre-NMS rows with a score >= 0.0499 of the five row sets of
``ROW_SETS``, the values of steps 3 and 4 for each image, the control rows and the mmdet rows of the
worker with TF32 on and with TF32 off), ``rtmdet-person-<size>_host.json``,
``rtmdet-person-<size>_decodes.npz`` (the kept rows of each decode) and ``nms_clamp_parity_results.json``.
The results hold paths relative to the repository or with a placeholder (``<coco_root>``,
``<out_dir>``). The host slug of a run ID is ``<host>``. For each script, the results give the SHA-256
of the file and its git blob ID (``git hash-object``, with the line-end filter of the checkout). A
commit of the same script has the same blob ID.

History:

- 2026-10-25, the first full run (host script SHA-256 ``671db3c9...``, worker ``4aa3628b...``, not
  committed). All gates passed.
- After the review of that run: the TF32-off diagnostic of step 3 (both scripts), the informative
  TF32-off comparisons, the threshold dtype count, the "Reference" column and the source-pass row of
  the final-outputs table, more digits for a partner difference below 0.001 px, the git blob IDs, the
  cause of each unpaired image of the decode alone, a second count of the rows past the source image
  (with 0.001 px), and the decision number of TF32 (D14, decision 0012; the first version said D12).
  The gates, their definitions and their inputs did not change.

usage::

    uv run python notes/decisions/scripts/rtmdet_nms_clamp_parity.py all
        --reference plans/sidecar-reference-post_det_selection_nms.py --out <out_dir>
    uv run python notes/decisions/scripts/rtmdet_nms_clamp_parity.py container --size nano --out <out_dir>
    uv run python notes/decisions/scripts/rtmdet_nms_clamp_parity.py host --size nano --out <out_dir>
    uv run python notes/decisions/scripts/rtmdet_nms_clamp_parity.py analyze
        --reference plans/sidecar-reference-post_det_selection_nms.py --out <out_dir>

The exit code of ``analyze`` and ``all`` is 0 when each gate passes, and 1 when a gate fails.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import importlib.util
import json
import platform
import re
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

FAMILY_DIR = REPO / "exports" / "detectors" / "object_detectors" / "rtmdet-person"
BENCHMARKS = FAMILY_DIR / "benchmarks"
SCRIPTS = REPO / "notes" / "decisions" / "scripts"
WORKER = SCRIPTS / "rtmdet_nms_clamp_parity_worker.py"
SECONDARY_SOURCE = SCRIPTS / "onnx_coco_eval_dense.py"
DEFAULT_IMAGE = "domscott/openmmlab-exporter:df-dcab32049439"
DEFAULT_COCO = REPO.parent / "_datasets" / "coco_data" / "coco_val2017"
DEFAULT_REFERENCE = REPO / "plans" / "sidecar-reference-post_det_selection_nms.py"
SIZES = ("nano", "medium")
RESULTS_NAME = "nms_clamp_parity_results.json"
HOST_CODE = (
    "onnx_runtime/decode_nms.py", "onnx_runtime/preprocess.py", "onnx_runtime/session.py",
    "onnx_runtime/providers.py", "onnx_runtime/inference.py", "rtmdet_person/model_report.py",
    "rtmdet_person/identity.py", "rtmdet_person/preprocess.py", "pipeline/coco_dataset.py",
    "onnx_convert/nms_cut.py", "exporter/models.py", "exporter/worker/_eval_common.py", "uv.lock",
)
"""The repository files that the run imports or depends on. The results give their SHA-256."""

AP_GATE = 0.005
"""Gate (a): D5, fp32 against the source pass."""
COORD_GATE = 1e-4
"""Gate (b): the coordinate tolerance in source pixels."""
PARTNER_IOU = 0.9
"""Gates (c) and (e): an mmdet row has a partner when a sidecar row of the image has IoU >= 0.9."""
CANDIDATE_FLOOR = np.float32(0.0499)
"""The raw files keep each pre-NMS row with a score >= this value. Each decode filters at 0.05."""
STEP3_SCORE = 0.05
"""Step 3 also gives the error over the rows with a PyTorch score above this value."""
STEP3_CONFIDENT = 0.3
"""Step 3 also gives the error over the rows above this PyTorch score (the subset of decision 0012)."""
TORCH_PAIR_TOLERANCE = 1e-3
"""Decode alone: a sidecar row and an mmdet row of the same forward pass pair within this value (px)."""
ROW_SETS = ("host", "onnx_mmdet", "torch", "onnx_mmdet_tf32off", "torch_tf32off")
"""The pre-NMS row sets of the raw file: the ONNX rows of the host tensor and of the mmdet tensor, the
PyTorch rows, and the ONNX and PyTorch rows of the mmdet tensor with TF32 off (step-3 diagnostic)."""
STEP3_COMPARISONS = {
    "onnx_vs_pytorch_tf32_on": "ONNX (CUDA, use_tf32 1) against PyTorch (CUDA, cudnn.allow_tf32 True): "
                               "the export error as run (D14)",
    "onnx_vs_pytorch_tf32_off": "ONNX (CUDA, use_tf32 0) against PyTorch (CUDA, cudnn.allow_tf32 False): "
                                "the export error of the graph",
    "pytorch_tf32_on_vs_off": "PyTorch TF32 on against PyTorch TF32 off: the TF32 noise of the upstream side",
    "onnx_tf32_on_vs_off": "ONNX TF32 on against ONNX TF32 off: the TF32 noise of the ONNX side",
}
"""The step-3 comparisons, all on the mmdet tensor. Only the first one has the settings of the gated passes."""
REFERENCE_SOURCE = "stored source b1 (mmdet, TF32 on)"
REFERENCE_TF32_OFF = "worker mmdet output, TF32 off"

DECODE_ORDER = ("CT", "CT+cap+size", "CL", "CO", "CO+cap", "CO+size", "FULL")
DECODE_LABELS = {
    "control": "host decoder NmsDecoder (current text)",
    "CT": "current text (clamp_boxes: true)",
    "CT+cap+size": "current text + cap + size",
    "CL": "clamp, clamp_boxes: true",
    "CO": "clamp, clamp_boxes: false (the clamp mapping)",
    "CO+cap": "clamp mapping + cap",
    "CO+size": "clamp mapping + size",
    "FULL": "clamp mapping + cap + size (the full mmdet mapping)",
    "MM64": "literal copy of the mmdet order (float64, multiply)",
    "MM32": "literal copy of the mmdet order (float32 arithmetic of the secondary source)",
}
INFO_LABELS = {
    "onnx_mmdet FULL": "info: FULL on the ONNX rows of the mmdet tensor",
    "onnx_mmdet CT": "info: CT on the ONNX rows of the mmdet tensor",
    "torch FULL": "info: FULL on the PyTorch rows (the decode alone)",
    "torch CT": "info: CT on the PyTorch rows",
    "worker mmdet output": "info: worker mmdet output (the same forward as the PyTorch rows)",
    "worker mmdet output TF32 off": "info, TF32 off: worker mmdet output",
    "onnx_mmdet_tf32off FULL": "info, TF32 off: FULL on the ONNX rows of the mmdet tensor",
    "torch_tf32off FULL": "info, TF32 off: FULL on the PyTorch rows (the decode alone)",
}
RUN_ID = re.compile(r"(\d{8}T\d{6}Z)-[^./\\\s\"]+")
CHANNEL = np.arange(3)[:, None, None]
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


def mask_run_id(text: str) -> str:
    """Replace the host slug of each run ID with ``<host>``."""
    return RUN_ID.sub(r"\1-<host>", text)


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
        return mask_run_id(f"{label}/{relative}" if label else relative)
    return mask_run_id(f"<outside>/{resolved.name}")


def file_record(path: Path) -> dict[str, str]:
    return {"path": public(path), "sha256": sha256_file(Path(path))}


def script_record(path: Path) -> dict[str, str]:
    """The file record and the git blob ID (``git hash-object`` applies the line-end filter of the checkout)."""
    return {**file_record(path), "git_blob": git("hash-object", "--", str(Path(path).resolve())).strip()}


def digits(value: float | None) -> float | None:
    """Round to 4 decimals. Keep 3 significant digits for a value below 0.001, so that it does not show as 0."""
    if value is None:
        return None
    return round(value, 4) if abs(value) >= 1e-3 else float(f"{value:.3g}")


def one_file(folder: Path, pattern: str) -> Path:
    matches = sorted(folder.glob(pattern))
    if len(matches) != 1:
        raise SystemExit(f"expected one file {pattern} in {public(folder)}, found {len(matches)}")
    return matches[0]


def stats(values: np.ndarray) -> dict[str, Any]:
    flat = np.asarray(values).reshape(-1)
    if not flat.size:
        return {"count": 0}
    return {
        "count": int(flat.size),
        "max": float(flat.max()),
        "p99": float(np.percentile(flat, 99)),
        "median": float(np.median(flat)),
        "mean": float(flat.mean(dtype=np.float64)),
    }


def distribution(values: Sequence[np.ndarray]) -> dict[str, float | None]:
    flat = np.concatenate(values) if values else np.zeros(0)
    if not flat.size:
        return {"median": None, "p99": None, "max": None}
    return {"median": float(np.median(flat)), "p99": float(np.percentile(flat, 99)), "max": float(flat.max())}


def version_of(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def host_versions() -> dict[str, str]:
    import cv2
    import onnx
    import onnxruntime as ort

    return {
        "python": platform.python_version(),
        "os": f"{platform.system()} {platform.release()}",
        "numpy": np.__version__,
        "onnxruntime": ort.__version__,
        "onnxruntime-gpu (distribution)": version_of("onnxruntime-gpu"),
        "onnx": onnx.__version__,
        "opencv": cv2.__version__,
        "skellybench": version_of("skellybench"),
        "faster-coco-eval": version_of("faster-coco-eval"),
    }


def gpu_record() -> dict[str, str]:
    """Name and driver of the NVIDIA GPU (no UUID)."""
    result = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                            capture_output=True, text=True)
    if result.returncode != 0 or not result.stdout.strip():
        return {"name": "unknown", "driver": "unknown"}
    name, driver = (part.strip() for part in result.stdout.strip().splitlines()[0].split(",", 1))
    return {"name": name, "driver": driver}


def git(*args: str) -> str:
    """Return the output of a git command, or an empty string. Leading spaces stay (``status --porcelain``)."""
    result = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True)
    return result.stdout.rstrip() if result.returncode == 0 else ""


def repo_state() -> dict[str, Any]:
    status = [line for line in git("status", "--porcelain").splitlines() if line.strip()]
    tracked = [line[3:] for line in status if not line.startswith("??")]
    committed = {}
    for script in (Path(__file__).resolve(), WORKER):
        relative = script.relative_to(REPO).as_posix()
        committed[relative] = bool(git("ls-files", relative))
    return {"commit": git("rev-parse", "HEAD").strip(), "tracked_changes": tracked, "scripts_committed": committed}


def image_record(image: str) -> dict[str, Any]:
    result = subprocess.run(["docker", "image", "inspect", "--format", "{{json .Id}} {{json .RepoDigests}}", image],
                            capture_output=True, text=True)
    if result.returncode != 0:
        return {"ref": image, "id": None, "repo_digests": None, "note": "docker image inspect failed"}
    image_id, digests = result.stdout.strip().split(" ", 1)
    return {"ref": image, "id": json.loads(image_id), "repo_digests": json.loads(digests)}


def select_images(coco_root: Path, limit: int | None) -> tuple[Any, list[Path], list[int], str]:
    """Return the dataset, the image paths in file-name order, their COCO ids and the list hash."""
    from pipeline.coco_dataset import (
        build_ground_truth,
        ensure_validation_dataset,
        image_list_sha256,
        list_image_paths,
        stride_subset,
    )

    dataset = ensure_validation_dataset(coco_root)
    paths = list_image_paths(dataset)
    if limit:
        paths = stride_subset(paths, limit)
    truth = build_ground_truth(dataset.annotation_file)
    ids = [int(truth[path.name]) for path in paths]
    return dataset, paths, ids, image_list_sha256(paths)


# ---------------------------------------------------------------------------
# Subcommand: container
# ---------------------------------------------------------------------------


def run_container(size: str, out_dir: Path, coco_root: Path, image: str, limit: int | None) -> None:
    from rtmdet_person.identity import BY_SIZE

    identity = BY_SIZE[size]
    _, _, ids, _ = select_images(coco_root, limit)
    ids_file = out_dir / f"{identity.model_id}_image_ids.json"
    ids_file.write_text(json.dumps(ids), encoding="utf-8")
    record = image_record(image)
    if record["id"] is None:
        raise SystemExit(f"the image {image} is not available locally. This script does not pull an image.")
    model_cfg = "/repo/" + identity.model_cfg_path.resolve().relative_to(REPO).as_posix()
    command = [
        "docker", "run", "--rm", "--pull", "never", "--network", "none", "--gpus", "all", "--shm-size", "2g",
        "--entrypoint", "python3",
        "-e", "TZ=UTC", "-e", "PYTHONUNBUFFERED=1", "-e", "PYTHONDONTWRITEBYTECODE=1",
        "-v", f"{REPO}:/repo:ro",
        "-v", f"{coco_root.resolve()}:/coco:ro",
        "-v", f"{out_dir.resolve()}:/out",
        image,
        "/repo/" + WORKER.relative_to(REPO).as_posix(),
        "--size", size,
        "--model-cfg", model_cfg,
        "--weights", f"/data/pth/{identity.weights}",
        "--coco-root", "/coco",
        "--image-ids", f"/out/{ids_file.name}",
        "--out", f"/out/worker_{size}",
    ]
    log(f"container {size}: {len(ids)} images, image {image} ({record['id']})")
    started = time.perf_counter()
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                               encoding="utf-8", errors="replace")
    assert process.stdout is not None
    for line in process.stdout:
        print(line, end="", flush=True)
    code = process.wait()
    if code != 0:
        raise SystemExit(f"the worker failed (exit {code})")
    log(f"container {size}: done in {time.perf_counter() - started:.0f} s")


# ---------------------------------------------------------------------------
# Subcommand: host
# ---------------------------------------------------------------------------


class RowSet:
    """The pre-NMS rows of one row set with a score >= CANDIDATE_FLOOR, for each image."""

    def __init__(self) -> None:
        self.counts: list[int] = []
        self.rows: list[np.ndarray] = []
        self.boxes: list[np.ndarray] = []
        self.scores: list[np.ndarray] = []

    def add(self, boxes: np.ndarray, scores: np.ndarray) -> None:
        keep = np.flatnonzero(scores >= CANDIDATE_FLOOR)
        self.counts.append(len(keep))
        self.rows.append(keep.astype(np.int32))
        self.boxes.append(np.asarray(boxes[keep], np.float32).reshape(-1, 4))
        self.scores.append(np.asarray(scores[keep], np.float32))

    def arrays(self, prefix: str) -> dict[str, np.ndarray]:
        return {
            f"{prefix}_counts": np.asarray(self.counts, np.int64),
            f"{prefix}_rows": np.concatenate(self.rows) if self.rows else np.zeros(0, np.int32),
            f"{prefix}_boxes": np.concatenate(self.boxes) if self.boxes else np.zeros((0, 4), np.float32),
            f"{prefix}_scores": np.concatenate(self.scores) if self.scores else np.zeros(0, np.float32),
        }


def tf32_off_session(onnx_path: Path, reference: Any,
                     reference_options: Mapping[str, str]) -> tuple[Any, dict[str, Any]]:
    """A second CUDA session of the same file with ``use_tf32`` 0, for the step-3 diagnostic only.

    ``create_session`` has no TF32 option, and this script does not change ``onnx_runtime/``. This
    function makes the session as ``create_session`` does for the built-in CUDA provider on device 0:
    ``preload_dlls`` first (D13), graph optimization ``ORT_ENABLE_ALL``, the options of
    ``provider_options("cuda")`` and the CPU provider second. It adds ``use_tf32`` 0. It stops when the
    first session does not have ``use_tf32`` 1, or when any other effective provider option or a session
    option differs from the first session.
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
    providers = list(session.get_providers())
    if providers[0] != "CUDAExecutionProvider":
        raise SystemExit(f"the TF32-off session does not run on CUDA: {providers}")
    effective = dict(session.get_provider_options().get("CUDAExecutionProvider", {}))
    if effective.get("use_tf32") != "0" or reference_options.get("use_tf32") != "1":
        raise SystemExit(f"use_tf32: first session {reference_options.get('use_tf32')!r}, "
                         f"second session {effective.get('use_tf32')!r}")
    differ = sorted(key for key in set(effective) | set(reference_options)
                    if key != "use_tf32" and effective.get(key) != reference_options.get(key))
    first, second = reference.get_session_options(), session.get_session_options()
    for name in ("graph_optimization_level", "intra_op_num_threads", "inter_op_num_threads", "execution_mode"):
        if getattr(first, name) != getattr(second, name):
            differ.append(f"session option {name}")
    if differ:
        raise SystemExit(f"the TF32-off session differs from the first session in more than use_tf32: {differ}")
    return session, {"providers": providers, "cuda_provider_options": effective,
                     "differs_from_the_first_session_only_in": ["use_tf32"]}


def run_host(size: str, out_dir: Path, coco_root: Path, limit: int | None) -> None:
    from onnx_runtime.decode_nms import NmsDecoder
    from onnx_runtime.inference import run_raw
    from onnx_runtime.preprocess import letterbox, load_image_bgr, make_normalizer, preprocess_batch, stack_batch
    from onnx_runtime.session import create_session
    from rtmdet_person import model_report
    from rtmdet_person.identity import BY_SIZE

    started = time.perf_counter()
    identity = BY_SIZE[size]
    height, width = identity.input_height, identity.input_width
    rows_q = identity.anchors
    _, paths, ids, list_sha = select_images(coco_root, limit)
    worker_dir = out_dir / f"worker_{size}"
    info = json.loads((worker_dir / "worker.json").read_text(encoding="utf-8"))
    if int(info["images"]) != len(ids):
        raise SystemExit(f"the worker has {info['images']} images, the selection has {len(ids)}")
    onnx_path = FAMILY_DIR / f"{identity.model_id}_b1_fp32.onnx"
    onnx_input = model_report.onnx_input(identity)
    resize = dict(onnx_input["resize"])
    normalization, color_format = str(onnx_input["normalization"]), str(onnx_input["color_format"])
    normalize = make_normalizer(normalization, color_format)
    decode = model_report.decode_params()

    bundle = create_session(onnx_path, provider="cuda", device_id=0, precision="fp32", batch_size=1,
                            run_first_inference=False)
    providers = list(bundle.session.get_providers())
    if providers[0] != "CUDAExecutionProvider":
        raise SystemExit(f"the session does not run on CUDA: {providers}")
    cuda_options = dict(bundle.session.get_provider_options().get("CUDAExecutionProvider", {}))
    graph_outputs = {output.name: list(output.shape) for output in bundle.session.get_outputs()}
    if graph_outputs.get("boxes") != [1, rows_q, 4] or graph_outputs.get("scores") != [1, rows_q]:
        raise SystemExit(f"unexpected graph outputs {graph_outputs}")
    decoder = NmsDecoder(decode, score_rank=2, confidence_threshold=0.0, provider="cuda", device_id=0)
    session_off, session_off_record = tf32_off_session(onnx_path, bundle.session, cuda_options)

    ramp = np.repeat(np.arange(256, dtype=np.uint8)[None, :, None], 3, axis=2)
    lut_host = np.ascontiguousarray(normalize(ramp)[:, 0, :])
    count = len(ids)
    box_diff = {name: np.empty((count, rows_q * 4), np.float32) for name in STEP3_COMPARISONS}
    score_diff = {name: np.empty((count, rows_q), np.float32) for name in STEP3_COMPARISONS}
    torch_live = np.empty((count, rows_q), bool)
    torch_confident = np.empty((count, rows_q), bool)
    per: dict[str, np.ndarray] = {
        "step4_max_abs": np.zeros(count, np.float32),
        "canvas_values_differ": np.zeros(count, np.int64),
        "canvas_max_abs": np.zeros(count, np.int16),
        "decoded_equal": np.zeros(count, bool),
        "meta_equal": np.zeros(count, bool),
        "rebuild_equal": np.zeros(count, bool),
        "step3_box_max": np.zeros(count, np.float32),
        "step3_score_max": np.zeros(count, np.float32),
        "step3_box_max_candidates": np.zeros(count, np.float32),
        "step3_score_max_candidates": np.zeros(count, np.float32),
        "step3_off_box_max": np.zeros(count, np.float32),
        "step3_off_score_max": np.zeros(count, np.float32),
        "step3_off_box_max_candidates": np.zeros(count, np.float32),
        "step3_off_score_max_candidates": np.zeros(count, np.float32),
        "pytorch_tf32_off_rows_equal_tf32_on": np.zeros(count, bool),
        "onnx_tf32_off_rows_equal_tf32_on": np.zeros(count, bool),
    }
    metas = np.zeros((count, 6), np.int64)
    sets = {name: RowSet() for name in ROW_SETS}
    control: dict[str, list[np.ndarray]] = {"boxes": [], "scores": [], "classes": []}
    mmdet: dict[str, list[np.ndarray]] = {"boxes": [], "scores": [], "labels": []}
    mmdet_off: dict[str, list[np.ndarray]] = {"boxes": [], "scores": [], "labels": []}
    lut_mmdet = None
    lut_equal = None
    position = 0
    for chunk_name in info["chunks"]:
        with np.load(worker_dir / chunk_name) as stored:
            chunk = {key: stored[key] for key in stored.files}
        if lut_mmdet is None:
            lut_mmdet = np.ascontiguousarray(chunk["lut"].astype(np.float32))
            lut_equal = bool(np.array_equal(lut_host.view(np.uint32), lut_mmdet.view(np.uint32)))
        det_offsets = np.concatenate([[0], np.cumsum(chunk["det_counts"])])
        off_offsets = np.concatenate([[0], np.cumsum(chunk["det_off_counts"])])
        for index in range(len(chunk["image_ids"])):
            if int(chunk["image_ids"][index]) != ids[position]:
                raise SystemExit(f"image order differs at {position}")
            image = load_image_bgr(paths[position])
            digest = hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest()
            shape = list(image.shape) + [1] * (3 - image.ndim)
            per["decoded_equal"][position] = (digest == str(chunk["decoded_sha256"][index])
                                              and shape == [int(v) for v in chunk["decoded_shape"][index]])
            canvas, meta = letterbox(image, (height, width), resize)
            tensor_host = stack_batch([normalize(canvas)])
            if position == 0:
                check, _ = preprocess_batch([image], (height, width), resize=resize, normalization=normalization,
                                            color_format=color_format)
                if not np.array_equal(check, tensor_host):
                    raise SystemExit("preprocess_batch and letterbox + normalize + stack_batch differ")
            canvas_mmdet = chunk["canvas"][index]
            tensor_mmdet = np.ascontiguousarray(lut_mmdet[CHANNEL, canvas_mmdet][None])
            per["step4_max_abs"][position] = float(np.abs(tensor_host - tensor_mmdet).max())
            delta = canvas.transpose(2, 0, 1).astype(np.int16) - canvas_mmdet.astype(np.int16)
            per["canvas_values_differ"][position] = int(np.count_nonzero(delta))
            per["canvas_max_abs"][position] = int(np.abs(delta).max())
            new_h, new_w = (int(v) for v in chunk["resized_hw"][index])
            src_h, src_w = (int(v) for v in chunk["ori_shape"][index])
            scale_x, scale_y = (float(v) for v in chunk["scale_factor"][index])
            per["meta_equal"][position] = (
                (meta.left, meta.top, meta.new_w, meta.new_h, meta.src_w, meta.src_h) == (0, 0, new_w, new_h, src_w, src_h)
                and scale_x == meta.new_w / meta.src_w and scale_y == meta.new_h / meta.src_h
                and tuple(int(v) for v in chunk["img_shape"][index]) == (height, width)
            )
            per["rebuild_equal"][position] = bool(chunk["tensor_equal"][index])
            metas[position] = [int(v) for v in meta]

            outputs = run_raw(bundle.session, tensor_host, name=bundle.input_name)
            sets["host"].add(outputs["boxes"][0], outputs["scores"][0])
            (det_boxes, det_scores, det_classes), = decoder(outputs["boxes"], outputs["scores"], [meta])
            control["boxes"].append(np.asarray(det_boxes, np.float32).reshape(-1, 4))
            control["scores"].append(np.asarray(det_scores, np.float32).reshape(-1))
            control["classes"].append(np.asarray(det_classes, np.int64).reshape(-1))

            outputs_mmdet = run_raw(bundle.session, tensor_mmdet, name=bundle.input_name)
            boxes_onnx, scores_onnx = outputs_mmdet["boxes"][0], outputs_mmdet["scores"][0]
            sets["onnx_mmdet"].add(boxes_onnx, scores_onnx)
            boxes_torch, scores_torch = chunk["boxes"][index], chunk["scores"][index]
            sets["torch"].add(boxes_torch, scores_torch)
            outputs_off = run_raw(session_off, tensor_mmdet, name=bundle.input_name)
            boxes_onnx_off, scores_onnx_off = outputs_off["boxes"][0], outputs_off["scores"][0]
            sets["onnx_mmdet_tf32off"].add(boxes_onnx_off, scores_onnx_off)
            boxes_torch_off, scores_torch_off = chunk["boxes_tf32off"][index], chunk["scores_tf32off"][index]
            sets["torch_tf32off"].add(boxes_torch_off, scores_torch_off)
            pairs = {
                "onnx_vs_pytorch_tf32_on": (boxes_onnx, scores_onnx, boxes_torch, scores_torch),
                "onnx_vs_pytorch_tf32_off": (boxes_onnx_off, scores_onnx_off, boxes_torch_off, scores_torch_off),
                "pytorch_tf32_on_vs_off": (boxes_torch, scores_torch, boxes_torch_off, scores_torch_off),
                "onnx_tf32_on_vs_off": (boxes_onnx, scores_onnx, boxes_onnx_off, scores_onnx_off),
            }
            for name, (first_boxes, first_scores, second_boxes, second_scores) in pairs.items():
                box_diff[name][position] = np.abs(first_boxes - second_boxes).reshape(-1)
                score_diff[name][position] = np.abs(first_scores - second_scores)
            box_error = box_diff["onnx_vs_pytorch_tf32_on"][position].reshape(rows_q, 4)
            score_error = score_diff["onnx_vs_pytorch_tf32_on"][position]
            box_error_off = box_diff["onnx_vs_pytorch_tf32_off"][position].reshape(rows_q, 4)
            score_error_off = score_diff["onnx_vs_pytorch_tf32_off"][position]
            live = scores_torch.astype(np.float64) > STEP3_SCORE
            torch_live[position] = live
            torch_confident[position] = scores_torch.astype(np.float64) > STEP3_CONFIDENT
            per["step3_box_max"][position] = float(box_error.max())
            per["step3_score_max"][position] = float(score_error.max())
            per["step3_off_box_max"][position] = float(box_error_off.max())
            per["step3_off_score_max"][position] = float(score_error_off.max())
            if live.any():
                per["step3_box_max_candidates"][position] = float(box_error[live].max())
                per["step3_score_max_candidates"][position] = float(score_error[live].max())
                per["step3_off_box_max_candidates"][position] = float(box_error_off[live].max())
                per["step3_off_score_max_candidates"][position] = float(score_error_off[live].max())
            per["pytorch_tf32_off_rows_equal_tf32_on"][position] = (
                np.array_equal(boxes_torch, boxes_torch_off) and np.array_equal(scores_torch, scores_torch_off))
            per["onnx_tf32_off_rows_equal_tf32_on"][position] = (
                np.array_equal(boxes_onnx, boxes_onnx_off) and np.array_equal(scores_onnx, scores_onnx_off))

            first, last = det_offsets[index], det_offsets[index + 1]
            mmdet["boxes"].append(chunk["det_boxes"][first:last].reshape(-1, 4))
            mmdet["scores"].append(chunk["det_scores"][first:last])
            mmdet["labels"].append(chunk["det_labels"][first:last])
            first, last = off_offsets[index], off_offsets[index + 1]
            mmdet_off["boxes"].append(chunk["det_off_boxes"][first:last].reshape(-1, 4))
            mmdet_off["scores"].append(chunk["det_off_scores"][first:last])
            mmdet_off["labels"].append(chunk["det_off_labels"][first:last])
            position += 1
            if position % 500 == 0:
                log(f"host {size}: {position}/{count} images, {time.perf_counter() - started:.0f} s")
        del chunk
    if position != count:
        raise SystemExit(f"the chunks hold {position} images, expected {count}")
    del decoder, bundle, session_off
    gc.collect()

    step3: dict[str, Any] = {
        "gate": "none (a measured quantity)",
        "row_subsets": {
            "all_rows": "all rows of the image",
            "candidate_rows": f"PyTorch score (TF32 on) > {STEP3_SCORE}",
            "confident_rows": f"PyTorch score (TF32 on) > {STEP3_CONFIDENT} (the subset of decision 0012)",
            "note": "all comparisons use the same rows",
        },
        "comparisons": {},
        "images_pytorch_tf32_off_rows_equal_tf32_on": int(per["pytorch_tf32_off_rows_equal_tf32_on"].sum()),
        "images_onnx_tf32_off_rows_equal_tf32_on": int(per["onnx_tf32_off_rows_equal_tf32_on"].sum()),
        "tf32_off_session": session_off_record,
    }
    for name, text in STEP3_COMPARISONS.items():
        boxes_by_row = box_diff[name].reshape(count, rows_q, 4)
        step3["comparisons"][name] = {
            "what": text,
            "boxes_all_rows_px": stats(box_diff[name]),
            "scores_all_rows": stats(score_diff[name]),
            "boxes_candidate_rows_px": stats(boxes_by_row[torch_live]),
            "scores_candidate_rows": stats(score_diff[name][torch_live]),
            "boxes_confident_rows_px": stats(boxes_by_row[torch_confident]),
            "scores_confident_rows": stats(score_diff[name][torch_confident]),
        }
        del boxes_by_row, box_diff[name], score_diff[name]
        gc.collect()

    arrays: dict[str, np.ndarray] = {
        "image_ids": np.asarray(ids, np.int64),
        "file_names": np.asarray([path.name for path in paths]),
        "metas": metas,
        "input_hw": np.asarray([height, width], np.int64),
        "rows_q": np.asarray(rows_q, np.int64),
        "lut_host": lut_host,
        "lut_mmdet": lut_mmdet if lut_mmdet is not None else np.zeros((3, 256), np.float32),
        "torch_live_count": torch_live.sum(axis=1).astype(np.int64),
        **per,
    }
    for name, rowset in sets.items():
        arrays.update(rowset.arrays(name))
    arrays.update({
        "control_counts": np.asarray([len(v) for v in control["scores"]], np.int64),
        "control_boxes": np.concatenate(control["boxes"]),
        "control_scores": np.concatenate(control["scores"]),
        "control_classes": np.concatenate(control["classes"]),
        "mmdet_counts": np.asarray([len(v) for v in mmdet["scores"]], np.int64),
        "mmdet_boxes": np.concatenate(mmdet["boxes"]),
        "mmdet_scores": np.concatenate(mmdet["scores"]),
        "mmdet_labels": np.concatenate(mmdet["labels"]),
        "mmdet_tf32off_counts": np.asarray([len(v) for v in mmdet_off["scores"]], np.int64),
        "mmdet_tf32off_boxes": np.concatenate(mmdet_off["boxes"]),
        "mmdet_tf32off_scores": np.concatenate(mmdet_off["scores"]),
        "mmdet_tf32off_labels": np.concatenate(mmdet_off["labels"]),
    })
    raw_path = out_dir / f"{identity.model_id}_raw.npz"
    np.savez_compressed(raw_path, **arrays)
    summary = {
        "size": size,
        "images": count,
        "image_list_sha256": list_sha,
        "onnx": file_record(onnx_path),
        "providers": providers,
        "cuda_provider_options": cuda_options,
        "graph_outputs": graph_outputs,
        "input": onnx_input,
        "decode": decode,
        "lut_equal": lut_equal,
        "step3": step3,
        "seconds": round(time.perf_counter() - started, 1),
        "versions": host_versions(),
    }
    (out_dir / f"{identity.model_id}_host.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    log(f"host {size}: wrote {public(raw_path)} in {time.perf_counter() - started:.0f} s")


# ---------------------------------------------------------------------------
# Decodes
# ---------------------------------------------------------------------------


class Candidates:
    """The pre-NMS rows of one row set, read from the raw file."""

    def __init__(self, raw: Mapping[str, np.ndarray], prefix: str, rows_q: int) -> None:
        counts = raw[f"{prefix}_counts"]
        self.offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        self.rows = raw[f"{prefix}_rows"]
        self.boxes = raw[f"{prefix}_boxes"]
        self.scores = raw[f"{prefix}_scores"]
        self.rows_q = rows_q

    def full(self, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Return all ``Q`` rows of image ``k``. A row below CANDIDATE_FLOOR gets the score 0."""
        first, last = self.offsets[k], self.offsets[k + 1]
        boxes = np.zeros((self.rows_q, 4), np.float32)
        scores = np.zeros(self.rows_q, np.float32)
        boxes[self.rows[first:last]] = self.boxes[first:last]
        scores[self.rows[first:last]] = self.scores[first:last]
        return boxes, scores

    def part(self, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        first, last = self.offsets[k], self.offsets[k + 1]
        return self.rows[first:last], self.boxes[first:last], self.scores[first:last]


Decoded = list[tuple[np.ndarray, np.ndarray, np.ndarray]]
"""For each image: kept row indices, final boxes (``xyxy``, source pixels, float64) and scores."""


def load_reference(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("sidecar_reference_post_det_selection_nms", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load {public(path)}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def decode_settings() -> dict[str, dict[str, Any]]:
    """The seven decode blocks. ``CT`` is the sidecar decode block of the family."""
    from rtmdet_person import model_report
    from rtmdet_person.identity import MMDET_TEST_CFG, STRIDES

    base = model_report.decode_params()
    cap = {"pre_nms_top_k": int(MMDET_TEST_CFG["nms_pre"]), "level_strides": [int(s) for s in STRIDES]}
    size = {"min_bbox_size": int(MMDET_TEST_CFG["min_bbox_size"])}
    clamp = {"clamp_to_input": True}

    def make(clamp_boxes: bool, *extras: Mapping[str, Any]) -> dict[str, Any]:
        params = json.loads(json.dumps(base))
        params["clamp_boxes"] = clamp_boxes
        for extra in extras:
            params["nms"].update(extra)
        return params

    return {
        "CT": make(True),
        "CT+cap+size": make(True, cap, size),
        "CL": make(True, clamp),
        "CO": make(False, clamp),
        "CO+cap": make(False, clamp, cap),
        "CO+size": make(False, clamp, size),
        "FULL": make(False, clamp, cap, size),
    }


def unprojector(ref: Any, meta: Sequence[int]) -> Any:
    left, top, new_w, new_h, src_w, src_h = (int(v) for v in meta)
    return ref.axis_affine_unprojector(src_w / new_w, -left * src_w / new_w, src_h / new_h, -top * src_h / new_h)


def reference_decode(ref: Any, params: Mapping[str, Any], cands: Candidates, metas: np.ndarray,
                     input_hw: tuple[int, int]) -> Decoded:
    out: Decoded = []
    for k in range(len(metas)):
        boxes, scores = cands.full(k)
        src_w, src_h = int(metas[k][4]), int(metas[k][5])
        result = ref.decode_nms(boxes, scores, params, input_size=input_hw, source_size=(src_h, src_w),
                                unproject=unprojector(ref, metas[k]), confidence_threshold=0.0)
        out.append((np.asarray(result["kept_rows"], np.int64),
                    np.asarray(result["boxes"], np.float64).reshape(-1, 4),
                    np.asarray(result["scores"], np.float64).reshape(-1)))
    return out


def torchvision_nms_port(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> np.ndarray:
    """A NumPy port of the torchvision CPU ``nms`` kernel, in the dtype of ``boxes``.

    The visit order is a stable sort by descending score (``scores.sort(stable=True, descending=True)``).
    The area is ``(x2 - x1) * (y2 - y1)``. A kept box suppresses a later box when
    ``inter / (area_i + area_j - inter) > iou_threshold``. The comparison is in float64, as the C++
    code compares a float with a double. The result is in visit order.
    """
    count = len(scores)
    if not count:
        return np.zeros(0, np.int64)
    x1, y1, x2, y2 = (boxes[:, k] for k in range(4))
    areas = (x2 - x1) * (y2 - y1)
    order = np.argsort(-scores, kind="stable")
    suppressed = np.zeros(count, bool)
    zero = boxes.dtype.type(0)
    keep: list[int] = []
    with np.errstate(divide="ignore", invalid="ignore"):
        for position in range(count):
            i = order[position]
            if suppressed[i]:
                continue
            keep.append(int(i))
            rest = order[position + 1:]
            rest = rest[~suppressed[rest]]
            if not len(rest):
                continue
            width = np.maximum(zero, np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]))
            height = np.maximum(zero, np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]))
            inter = width * height
            overlap = inter / (areas[i] + areas[rest] - inter)
            suppressed[rest[overlap.astype(np.float64) > iou_threshold]] = True
    return np.asarray(keep, np.int64)


def classwise_nms_port(boxes: np.ndarray, scores: np.ndarray, labels: np.ndarray, iou_threshold: float) -> np.ndarray:
    """``batched_nms`` of the secondary source: the NMS for each class, kept rows by descending score."""
    if not len(scores):
        return np.zeros(0, np.int64)
    kept = []
    for label in np.unique(labels):
        mine = np.flatnonzero(labels == label)
        kept.append(mine[torchvision_nms_port(boxes[mine], scores[mine], iou_threshold)])
    keep = np.concatenate(kept)
    return keep[np.argsort(-scores[keep], kind="stable")]


def mmdet_order_copy(boxes_q: np.ndarray, scores_q: np.ndarray, meta: Sequence[int], input_hw: tuple[int, int],
                     level_sizes: Sequence[int], cfg: Mapping[str, Any], float32: bool) -> tuple[np.ndarray, ...]:
    """A copy of ``decode()`` of ``onnx_coco_eval_dense.py:91-112`` (commit ``c955162``), for one image.

    The changes, set before the run (gate (d)): the clip bounds are the padded input ``[0, W_in] x
    [0, H_in]``, not ``[0, n_w] x [0, n_h]``; the NMS is ``classwise_nms_port``. With ``float32=False``
    the copy computes in float64 and multiplies by ``src / n``. With ``float32=True`` it keeps the
    arithmetic of the secondary source: float32 values and a division by the float32 ``scale_factor``.
    The function also returns the row index of each kept row (``start + anchor_idx``).
    """
    left, top, new_w, new_h, src_w, src_h = (int(v) for v in meta)
    if left or top:
        raise ValueError("the copy supports the top-left letterbox only")
    input_h, input_w = input_hw
    dtype = np.float32 if float32 else np.float64
    score_thr, iou_thr = float(cfg["score_thr"]), float(cfg["nms"]["iou_threshold"])
    nms_pre, max_per_img = int(cfg["nms_pre"]), int(cfg["max_per_img"])
    boxes = np.asarray(boxes_q, dtype).copy()
    scores = np.asarray(scores_q, dtype)[:, None]
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, input_w)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, input_h)
    out_rows, out_boxes, out_scores, out_labels = [], [], [], []
    start = 0
    for size in level_sizes:
        level_scores = scores[start:start + size]
        anchor_idx, class_idx = np.nonzero(level_scores > score_thr)
        values = level_scores[anchor_idx, class_idx]
        order = np.argsort(-values, kind="stable")[:nms_pre]
        out_rows.append(start + anchor_idx[order])
        out_boxes.append(boxes[start + anchor_idx[order]])
        out_scores.append(values[order])
        out_labels.append(class_idx[order])
        start += size
    r = np.concatenate(out_rows)
    b = np.concatenate(out_boxes)
    s = np.concatenate(out_scores)
    labels = np.concatenate(out_labels)
    if float32:
        scale_factor = (new_w / src_w, new_h / src_h)
        b = b / np.array([*scale_factor, *scale_factor], np.float32)
    else:
        b = b * np.array([src_w / new_w, src_h / new_h, src_w / new_w, src_h / new_h], np.float64)
    valid = (b[:, 2] - b[:, 0] > 0) & (b[:, 3] - b[:, 1] > 0)
    r, b, s, labels = r[valid], b[valid], s[valid], labels[valid]
    keep = classwise_nms_port(b, s, labels, iou_thr)
    keep = keep[np.argsort(-s[keep], kind="stable")][:max_per_img]
    return r[keep].astype(np.int64), b[keep].astype(np.float64), s[keep].astype(np.float64)


def literal_decode(cands: Candidates, metas: np.ndarray, input_hw: tuple[int, int], level_sizes: Sequence[int],
                   cfg: Mapping[str, Any], float32: bool) -> Decoded:
    out: Decoded = []
    for k in range(len(metas)):
        boxes, scores = cands.full(k)
        out.append(mmdet_order_copy(boxes, scores, metas[k], input_hw, level_sizes, cfg, float32))
    return out


# ---------------------------------------------------------------------------
# Comparisons
# ---------------------------------------------------------------------------


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU of each row of ``a`` with each row of ``b``. An inverted box has the area 0. A zero union gives 0."""
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = np.clip(a[:, 2] - a[:, 0], 0, None) * np.clip(a[:, 3] - a[:, 1], 0, None)
    area_b = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1.0), 0.0)


def load_predictions(path: Path) -> dict[int, np.ndarray]:
    """Read a stored predictions file. Return ``{image_id: [k, 7]}`` (``image_id, x, y, w, h, score, category``)."""
    from skellybench.predictions import read_predictions_file

    columns = read_predictions_file(path)
    table = columns.to_numpy()
    counts = ([columns.per_image] * len(columns.image_ids) if columns.per_image is not None
              else list(columns.counts or ()))
    out: dict[int, np.ndarray] = {}
    start = 0
    for image_id, number in zip(columns.image_ids, counts, strict=True):
        out[int(image_id)] = table[start:start + number]
        start += number
    return out


def xyxy_of(rows: np.ndarray) -> np.ndarray:
    return np.c_[rows[:, 1], rows[:, 2], rows[:, 1] + rows[:, 3], rows[:, 2] + rows[:, 4]].astype(np.float64)


def score_decoded(decoded: Decoded, ids: Sequence[int], annotation: Path) -> tuple[dict[str, float], int]:
    from skellybench.scoring.coco import score_predictions

    parts = []
    for image_id, (_, boxes, scores) in zip(ids, decoded, strict=True):
        if not len(scores):
            continue
        part = np.empty((len(scores), 7), np.float64)
        part[:, 0] = image_id
        part[:, 1] = boxes[:, 0]
        part[:, 2] = boxes[:, 1]
        part[:, 3] = boxes[:, 2] - boxes[:, 0]
        part[:, 4] = boxes[:, 3] - boxes[:, 1]
        part[:, 5] = scores
        part[:, 6] = 1
        parts.append(part)
    table = np.concatenate(parts) if parts else np.zeros((0, 7), np.float64)
    result = score_predictions(table, annotation, image_ids=[int(i) for i in ids], category_ids=[1])
    return dict(result.metrics), int(len(table))


def match_reference(decoded: Decoded, ids: Sequence[int], reference: Mapping[int, np.ndarray]) -> dict[str, Any]:
    """Compare a decode with reference rows (``{image_id: xyxy [k, 4]}``): counts, partners, differences."""
    equal = no_partner = total = 0
    diffs: list[np.ndarray] = []
    for image_id, (_, boxes, _) in zip(ids, decoded, strict=True):
        source = reference.get(int(image_id), np.zeros((0, 4)))
        equal += int(len(source) == len(boxes))
        total += len(source)
        if not len(source):
            continue
        if not len(boxes):
            no_partner += len(source)
            continue
        iou = iou_matrix(source, boxes)
        best = iou.argmax(axis=1)
        best_iou = iou[np.arange(len(source)), best]
        matched = best_iou >= PARTNER_IOU
        no_partner += int((~matched).sum())
        if matched.any():
            diffs.append(np.abs(source[matched] - boxes[best[matched]]).max(axis=1))
    return {
        "equal_row_count_images": equal,
        "images": len(ids),
        "no_partner": no_partner,
        "reference_rows": total,
        "partner_diff_px": distribution(diffs),
    }


def kept_difference(first: Decoded, second: Decoded) -> dict[str, int]:
    images = rows = 0
    for (a, _, _), (b, _, _) in zip(first, second, strict=True):
        set_a, set_b = set(a.tolist()), set(b.tolist())
        if set_a != set_b:
            images += 1
            rows += len(set_a ^ set_b)
    return {"images_differ": images, "rows_in_symmetric_difference": rows}


def same_rows_in_order(first: Decoded, second: Decoded) -> dict[str, Any]:
    same = 0
    differ: list[int] = []
    box_max = 0.0
    for k, ((a, box_a, _), (b, box_b, _)) in enumerate(zip(first, second, strict=True)):
        if len(a) == len(b) and np.array_equal(a, b):
            same += 1
            if len(a):
                box_max = max(box_max, float(np.abs(box_a - box_b).max()))
        else:
            differ.append(k)
    return {"same_images": same, "images": len(first), "differing_image_positions": differ[:20],
            "max_box_diff_px_on_same_images": box_max}


def split(counts: np.ndarray, *arrays: np.ndarray) -> list[tuple[np.ndarray, ...]]:
    offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    return [tuple(array[offsets[k]:offsets[k + 1]] for array in arrays) for k in range(len(counts))]


def compare_with_control(decoded: Decoded, control: Sequence[tuple[np.ndarray, ...]]) -> dict[str, Any]:
    """Gate (b): the reference rows against the host decoder rows of the same image."""
    count_mismatch = in_order = reordered = failed = 0
    max_diff = np.zeros(4)
    failed_positions: list[int] = []
    rows_reference = rows_control = 0
    for k, ((_, boxes, scores), (control_boxes, control_scores, _)) in enumerate(zip(decoded, control, strict=True)):
        rows_reference += len(scores)
        rows_control += len(control_scores)
        if len(scores) != len(control_scores):
            count_mismatch += 1
            failed_positions.append(k)
            continue
        if not len(scores):
            in_order += 1
            continue
        host = control_boxes.astype(np.float64)
        diff = np.abs(boxes - host)
        if diff.max() <= COORD_GATE and np.array_equal(scores.astype(np.float32), control_scores):
            in_order += 1
            max_diff = np.maximum(max_diff, diff.max(axis=0))
            continue
        first = np.lexsort((boxes[:, 1], boxes[:, 0], -scores))
        second = np.lexsort((host[:, 1], host[:, 0], -control_scores.astype(np.float64)))
        diff = np.abs(boxes[first] - host[second])
        if diff.max() <= COORD_GATE and np.array_equal(scores[first].astype(np.float32), control_scores[second]):
            reordered += 1
            max_diff = np.maximum(max_diff, diff.max(axis=0))
            continue
        failed += 1
        failed_positions.append(k)
    return {
        "images": len(decoded),
        "rows_reference": rows_reference,
        "rows_host_decoder": rows_control,
        "images_count_mismatch": count_mismatch,
        "images_equal_in_order": in_order,
        "images_equal_after_tie_reorder": reordered,
        "images_failed": failed,
        "failed_image_positions": failed_positions[:20],
        "max_coordinate_diff_px_x1_y1_x2_y2": [float(v) for v in max_diff],
    }


def rows_as_stored(boxes: np.ndarray, scores: np.ndarray, categories: np.ndarray) -> np.ndarray:
    """Make the float32 columns ``x, y, w, h, score, category`` as the pipeline stores them."""
    b = boxes.astype(np.float64)
    out = np.empty((len(scores), 6), np.float64)
    out[:, 0] = b[:, 0]
    out[:, 1] = b[:, 1]
    out[:, 2] = b[:, 2] - b[:, 0]
    out[:, 3] = b[:, 3] - b[:, 1]
    out[:, 4] = scores
    out[:, 5] = categories
    return out.astype(np.float32)


def compare_with_stored(rows: Sequence[tuple[np.ndarray, ...]], ids: Sequence[int],
                        stored: Mapping[int, np.ndarray]) -> dict[str, Any]:
    """Rows (``boxes``, ``scores``, model class) against a stored predictions file, as float32 columns."""
    equal = count_mismatch = value_mismatch = 0
    max_abs = np.zeros(6)
    total = 0
    for image_id, (boxes, scores, classes) in zip(ids, rows, strict=True):
        theirs = stored.get(int(image_id), np.zeros((0, 7)))
        total += len(scores)
        if len(theirs) != len(scores):
            count_mismatch += 1
            continue
        categories = np.where(np.asarray(classes) == 0, 1, -1)
        mine = rows_as_stored(boxes, scores, categories)
        other = theirs[:, 1:7].astype(np.float32)
        if np.array_equal(mine, other):
            equal += 1
        else:
            value_mismatch += 1
            max_abs = np.maximum(max_abs, np.abs(mine.astype(np.float64) - other.astype(np.float64)).max(axis=0))
    stored_rows = int(sum(len(stored.get(int(i), ())) for i in ids))
    return {
        "images": len(ids),
        "images_equal": equal,
        "images_count_mismatch": count_mismatch,
        "images_value_mismatch": value_mismatch,
        "rows": total,
        "stored_rows": stored_rows,
        "max_abs_diff_x_y_w_h_score_category": [float(v) for v in max_abs],
    }


def compare_same_forward(decoded: Decoded, mmdet_rows: Sequence[tuple[np.ndarray, ...]]) -> dict[str, Any]:
    """A decode of the PyTorch rows against the mmdet output of the same forward pass (the decode alone)."""
    count_equal = paired = 0
    max_diff = 0.0
    for (_, boxes, scores), (mmdet_boxes, mmdet_scores, _) in zip(decoded, mmdet_rows, strict=True):
        if len(scores) != len(mmdet_scores):
            continue
        count_equal += 1
        if not len(scores):
            paired += 1
            continue
        diff = float(np.abs(boxes - mmdet_boxes.astype(np.float64)).max())
        if diff <= TORCH_PAIR_TOLERANCE and np.array_equal(scores.astype(np.float32), mmdet_scores):
            paired += 1
            max_diff = max(max_diff, diff)
    return {"images": len(decoded), "images_equal_row_count": count_equal,
            "images_all_rows_paired_in_order": paired, "pair_tolerance_px": TORCH_PAIR_TOLERANCE,
            "max_coordinate_diff_px_on_paired_images": max_diff}


def mmcv_suppresses(a: np.ndarray, b: np.ndarray, threshold: float) -> bool:
    """The test of ``devIoU`` in mmcv 2.1.0 ``nms_cuda_kernel.cuh`` (offset 0), in NumPy float32.

    The CUDA build can fuse a multiply and an add (FMA), so this copy is not exact to the last bit.
    """
    f = np.float32
    a, b = np.asarray(a, f), np.asarray(b, f)
    width = max(f(min(a[2], b[2]) - max(a[0], b[0])), f(0))
    height = max(f(min(a[3], b[3]) - max(a[1], b[1])), f(0))
    inter = f(width * height)
    area_a = f(f(a[2] - a[0]) * f(a[3] - a[1]))
    area_b = f(f(b[2] - b[0]) * f(b[3] - b[1]))
    return bool(inter > f(f(threshold) * f(f(area_a + area_b) - inter)))


def explain_unpaired(ref: Any, decoded: Decoded, mmdet_rows: Sequence[tuple[np.ndarray, ...]], cands: Candidates,
                     metas: np.ndarray, ids: Sequence[int], input_hw: tuple[int, int],
                     iou_threshold: float) -> dict[str, Any]:
    """The cause on each image where a decode of the PyTorch rows does not pair with the mmdet output.

    An "mmdet-only" row is an mmdet row with no decode row within ``TORCH_PAIR_TOLERANCE``. For each one,
    the function finds its pre-NMS row (the candidate with the nearest box after the clamp to the input
    and the unprojection) and the kept decode row of a higher score with the highest IoU. It gives the IoU
    in float64 in model-input pixels (the reference file), the IoU in float64 in source pixels, and the
    mmcv float32 test (``mmcv_suppresses``) on the float32 boxes of mmdet (the clip to the input, then a
    multiply by float32(1 / scale_factor)). The class "iou_boundary" is a row that the reference file
    suppresses (float64 IoU above the threshold by less than 1e-6) and the mmcv test keeps.
    """
    f = np.float32
    input_h, input_w = input_hw
    summary = {"images_not_paired": 0, "mmdet_only_rows": 0, "decode_only_rows": 0, "iou_boundary_rows": 0,
               "other_rows": 0, "examples": []}
    for k, ((_, boxes, scores), (mmdet_boxes, mmdet_scores, _)) in enumerate(zip(decoded, mmdet_rows, strict=True)):
        theirs = mmdet_boxes.astype(np.float64)
        if (len(boxes) == len(theirs)
                and (not len(boxes) or (np.abs(boxes - theirs).max() <= TORCH_PAIR_TOLERANCE
                                        and np.array_equal(scores.astype(np.float32), mmdet_scores)))):
            continue
        summary["images_not_paired"] += 1

        def without_partner(first: np.ndarray, second: np.ndarray) -> list[int]:
            if not len(second):
                return list(range(len(first)))
            return [i for i in range(len(first))
                    if np.abs(second - first[i]).max(axis=1).min() > TORCH_PAIR_TOLERANCE]

        mmdet_only = without_partner(theirs, boxes)
        summary["mmdet_only_rows"] += len(mmdet_only)
        summary["decode_only_rows"] += len(without_partner(boxes, theirs))
        model_boxes, model_scores = cands.full(k)
        meta = metas[k]
        new_w, new_h, src_w, src_h = (int(v) for v in meta[2:6])
        unproject = unprojector(ref, meta)
        clamped = ref.clamp_xyxy(model_boxes.astype(np.float64), input_w, input_h)
        source = unproject(clamped)
        bounds = np.array([input_w, input_h, input_w, input_h], f)
        inverse = np.array([1 / (new_w / src_w), 1 / (new_h / src_h)] * 2, f)
        kept_rows = decoded[k][0]
        for i in mmdet_only:
            q = int(np.argmin(np.abs(source - theirs[i]).max(axis=1)))
            best = None
            for position, row in enumerate(kept_rows):
                if float(scores[position]) <= float(model_scores[q]):
                    break
                iou_model = float(ref.iou_one_to_many(clamped[q], clamped[row][None])[0])
                if best is None or iou_model > best[1]:
                    best = (int(row), iou_model)
            entry: dict[str, Any] = {"image_id": int(ids[k]), "mmdet_row_position": i, "pre_nms_row": q,
                                     "score": float(model_scores[q]),
                                     "box_diff_px": float(np.abs(source[q] - theirs[i]).max())}
            cause = "other"
            if best is not None:
                row, iou_model = best
                mmdet_q = np.clip(model_boxes[q].astype(f), f(0), bounds) * inverse
                mmdet_row = np.clip(model_boxes[row].astype(f), f(0), bounds) * inverse
                entry.update({
                    "suppressed_by_row": row,
                    "iou_model_pixels_float64": iou_model,
                    "iou_source_pixels_float64": float(ref.iou_one_to_many(source[q], source[row][None])[0]),
                    "mmcv_float32_test_suppresses": mmcv_suppresses(mmdet_row, mmdet_q, iou_threshold),
                })
                if (iou_threshold < iou_model < iou_threshold + 1e-6 and not entry["mmcv_float32_test_suppresses"]):
                    cause = "iou_boundary"
            entry["cause"] = cause
            summary["iou_boundary_rows" if cause == "iou_boundary" else "other_rows"] += 1
            if len(summary["examples"]) < 20:
                summary["examples"].append(entry)
    return summary


def branch_counts(ref: Any, decodes: Mapping[str, Decoded], cands: Candidates, metas: np.ndarray,
                  ids: Sequence[int], input_hw: tuple[int, int], level_sizes: Sequence[int],
                  cap: int) -> dict[str, Any]:
    """The branches of part 5 ("Test images") on the fp32 ONNX rows of the host tensor.

    A row is past the source image when ``x2 > src_w`` or ``y2 > src_h`` (strict). The second count
    allows 0.001 px (``x2 > src_w + 0.001`` or ``y2 > src_h + 0.001``).
    """
    past_source = past_source_tolerance = zero_area = 0
    for k in range(len(metas)):
        src_w, src_h = int(metas[k][4]), int(metas[k][5])
        boxes = decodes["CO"][k][1]
        if len(boxes):
            past_source += int(((boxes[:, 2] > src_w) | (boxes[:, 3] > src_h)).sum())
            past_source_tolerance += int(((boxes[:, 2] > src_w + 1e-3) | (boxes[:, 3] > src_h + 1e-3)).sum())
        boxes = decodes["CT"][k][1]
        if len(boxes):
            zero_area += int(((boxes[:, 2] - boxes[:, 0] <= 0) | (boxes[:, 3] - boxes[:, 1] <= 0)).sum())
    bounds = np.cumsum(level_sizes)
    level_max = [0] * len(level_sizes)
    cap_images = cap_removed = 0
    size_plain: list[int] = []
    size_clamped: list[int] = []
    size_candidates = {"without_clamp": 0, "with_clamp": 0}
    examples = []
    for k in range(len(metas)):
        rows, boxes, scores = cands.part(k)
        live = scores.astype(np.float64) > 0.05
        rows, boxes, scores = rows[live], boxes[live].astype(np.float64), scores[live]
        levels = np.searchsorted(bounds, rows, side="right")
        per_level = np.bincount(levels, minlength=len(level_sizes))
        level_max = [max(a, int(b)) for a, b in zip(level_max, per_level, strict=True)]
        over = np.clip(per_level - cap, 0, None).sum()
        cap_images += int(over > 0)
        cap_removed += int(over)
        unproject = unprojector(ref, metas[k])
        drop_plain = ~ref.min_size_keep(boxes, unproject, 0.0) if len(boxes) else np.zeros(0, bool)
        drop_clamped = (~ref.min_size_keep(ref.clamp_xyxy(boxes, input_hw[1], input_hw[0]), unproject, 0.0)
                        if len(boxes) else np.zeros(0, bool))
        size_candidates["without_clamp"] += int(drop_plain.sum())
        size_candidates["with_clamp"] += int(drop_clamped.sum())
        if drop_plain.any():
            size_plain.append(int(ids[k]))
        if drop_clamped.any():
            size_clamped.append(int(ids[k]))
            for q in np.flatnonzero(drop_clamped)[:3]:
                examples.append({"image_id": int(ids[k]), "row": int(rows[q]), "score": float(scores[q]),
                                 "model_box": [round(float(v), 2) for v in boxes[q]]})
    full = decodes["FULL"]
    return {
        "images_where_clamp_to_input_changes_kept_rows": kept_difference(decodes["CT"], decodes["CL"])["images_differ"],
        "rows_past_source_image_with_clamp_boxes_false": past_source,
        "rows_past_source_image_by_more_than_0_001_px_with_clamp_boxes_false": past_source_tolerance,
        "zero_area_rows_after_clamp_boxes_current_text": zero_area,
        "largest_level_counts_above_0_05": level_max,
        "images_with_a_level_above_cap": cap_images,
        "candidates_removed_by_cap": cap_removed,
        "size_filter_candidates_removed": size_candidates,
        "size_filter_images_without_clamp": size_plain[:20],
        "size_filter_images_with_clamp": size_clamped[:20],
        "size_filter_examples": examples[:5],
        "images_with_no_detection_full": int(sum(1 for item in full if not len(item[2]))),
        "images_with_100_detections_full": int(sum(1 for item in full if len(item[2]) >= 100)),
    }


# ---------------------------------------------------------------------------
# Subcommand: analyze
# ---------------------------------------------------------------------------


def step4_summary(raw: Mapping[str, np.ndarray]) -> dict[str, Any]:
    nonzero = raw["step4_max_abs"] > 0
    meta_bad = ~raw["meta_equal"]
    decode_bad = ~raw["decoded_equal"]
    canvas_bad = raw["canvas_values_differ"] > 0
    classes = np.full(len(nonzero), -1, np.int64)
    classes[nonzero & meta_bad] = 0
    classes[nonzero & ~meta_bad & decode_bad] = 1
    classes[nonzero & ~meta_bad & ~decode_bad & canvas_bad] = 2
    classes[nonzero & ~meta_bad & ~decode_bad & ~canvas_bad] = 3
    names = {0: "(0) resized size, source size or scale_factor differs",
             1: "(1) the decoded image differs (cv2.imread of OpenCV 5.0.0 against cv2.imdecode of OpenCV 4.5.4)",
             2: "(2) the decoded image is equal and the canvas differs (cv2.resize of the two OpenCV builds)",
             3: "(3) the canvas is equal and the tensor differs (normalization)"}
    by_class = {}
    for value, name in names.items():
        mine = classes == value
        by_class[name] = {
            "images": int(mine.sum()),
            "max_abs_tensor_diff": float(raw["step4_max_abs"][mine].max()) if mine.any() else 0.0,
            "max_abs_canvas_diff_uint8": int(raw["canvas_max_abs"][mine].max()) if mine.any() else 0,
            "max_canvas_values_differ": int(raw["canvas_values_differ"][mine].max()) if mine.any() else 0,
            "example_image_ids": [int(v) for v in raw["image_ids"][mine][:10]],
        }
    rebuild_bad = int((~raw["rebuild_equal"]).sum())
    lut_equal = bool(np.array_equal(raw["lut_host"].view(np.uint32), raw["lut_mmdet"].view(np.uint32)))
    passed = rebuild_bad == 0 and not (classes == 0).any() and not (classes == 3).any()
    return {
        "images": int(len(nonzero)),
        "images_with_zero_max_abs_diff": int((~nonzero).sum()),
        "images_with_nonzero_max_abs_diff": int(nonzero.sum()),
        "max_abs_diff_all_images": float(raw["step4_max_abs"].max()) if len(nonzero) else 0.0,
        "images_decoded_image_differs": int(decode_bad.sum()),
        "images_canvas_differs": int(canvas_bad.sum()),
        "images_meta_differs": int(meta_bad.sum()),
        "images_mmdet_tensor_not_rebuilt_exactly": rebuild_bad,
        "normalization_lut_host_equals_mmdet": lut_equal,
        "cause_classes": by_class,
        "pass": bool(passed),
    }


def table_row(label: str, metrics: Mapping[str, float], rows: int, match: Mapping[str, Any],
              reference: str = REFERENCE_SOURCE) -> dict[str, Any]:
    diff = match["partner_diff_px"]
    return {
        "decode": label,
        "reference": reference,
        "ap": round(float(metrics["ap"]), 6),
        "ar100": round(float(metrics["ar100"]), 6),
        "rows": rows,
        "equal_row_count": f"{match['equal_row_count_images']} / {match['images']}",
        "equal_row_count_images": match["equal_row_count_images"],
        "no_partner": f"{match['no_partner']} / {match['reference_rows']}",
        "no_partner_rows": match["no_partner"],
        "partner_diff_px_median_p99_max": [digits(diff[key]) for key in ("median", "p99", "max")],
    }


def analyze_size(size: str, out_dir: Path, ref: Any, coco_root: Path) -> dict[str, Any]:
    from rtmdet_person.identity import BY_SIZE, MMDET_TEST_CFG, STRIDES

    started = time.perf_counter()
    identity = BY_SIZE[size]
    raw_path = out_dir / f"{identity.model_id}_raw.npz"
    with np.load(raw_path) as stored:
        raw = {key: stored[key] for key in stored.files}
    host_info = json.loads((out_dir / f"{identity.model_id}_host.json").read_text(encoding="utf-8"))
    worker_info = json.loads((out_dir / f"worker_{size}" / "worker.json").read_text(encoding="utf-8"))
    ids = [int(v) for v in raw["image_ids"]]
    metas = raw["metas"]
    input_hw = (int(raw["input_hw"][0]), int(raw["input_hw"][1]))
    rows_q = int(raw["rows_q"])
    level_sizes = [(input_hw[0] // s) * (input_hw[1] // s) for s in STRIDES]
    if sum(level_sizes) != rows_q or level_sizes != list(worker_info["level_rows"]):
        raise SystemExit(f"level layout {level_sizes} does not match {rows_q} rows or {worker_info['level_rows']}")
    if int(MMDET_TEST_CFG["min_bbox_size"]) != 0:
        raise SystemExit("the literal copy hard-codes min_bbox_size 0, as the secondary source does")
    annotation = coco_root / "coco" / "annotations" / "instances_val2017.json"
    source_dir = BENCHMARKS / f"{identity.model_id}_source"
    onnx_dir = BENCHMARKS / f"{identity.model_id}_b1_fp32"
    source_file = one_file(source_dir, "*.accuracy.torch-cuda.b1.*.predictions.json")
    stored_onnx_file = one_file(onnx_dir, "*.accuracy.cuda.*.predictions.json")
    source_report = source_file.with_name(source_file.name.replace(".predictions.json", ".json"))
    onnx_report = stored_onnx_file.with_name(stored_onnx_file.name.replace(".predictions.json", ".json"))
    source_rows = load_predictions(source_file)
    stored_onnx = load_predictions(stored_onnx_file)
    source_xyxy = {image_id: xyxy_of(source_rows.get(image_id, np.zeros((0, 7)))) for image_id in ids}

    from skellybench.scoring.coco import score_predictions

    source_table = np.concatenate([source_rows[i] for i in ids if i in source_rows]) if source_rows else np.zeros((0, 7))
    source_metrics = dict(score_predictions(source_table, annotation, image_ids=ids, category_ids=[1]).metrics)
    ap_source = float(source_metrics["ap"])
    stored_source_ap = json.loads(source_report.read_text(encoding="utf-8"))["accuracy"]["metrics"]["values"]
    stored_onnx_ap = json.loads(onnx_report.read_text(encoding="utf-8"))["accuracy"]["metrics"]["values"]

    control = split(raw["control_counts"], raw["control_boxes"], raw["control_scores"], raw["control_classes"])
    mmdet = split(raw["mmdet_counts"], raw["mmdet_boxes"], raw["mmdet_scores"], raw["mmdet_labels"])
    control_decoded: Decoded = [(np.zeros(0, np.int64), b.astype(np.float64), s.astype(np.float64)) for b, s, _ in control]
    mmdet_decoded: Decoded = [(np.zeros(0, np.int64), b.astype(np.float64), s.astype(np.float64)) for b, s, _ in mmdet]
    mmdet_xyxy = {image_id: item[1] for image_id, item in zip(ids, mmdet_decoded, strict=True)}
    mmdet_off = split(raw["mmdet_tf32off_counts"], raw["mmdet_tf32off_boxes"], raw["mmdet_tf32off_scores"],
                      raw["mmdet_tf32off_labels"])
    mmdet_off_decoded: Decoded = [(np.zeros(0, np.int64), b.astype(np.float64), s.astype(np.float64))
                                  for b, s, _ in mmdet_off]
    mmdet_off_xyxy = {image_id: item[1] for image_id, item in zip(ids, mmdet_off_decoded, strict=True)}

    control_check = compare_with_stored(control, ids, stored_onnx)
    worker_check = compare_with_stored(mmdet, ids, source_rows)

    host_cands = Candidates(raw, "host", rows_q)
    settings = decode_settings()
    decodes: dict[str, Decoded] = {}
    for key in DECODE_ORDER:
        decodes[key] = reference_decode(ref, settings[key], host_cands, metas, input_hw)
        log(f"analyze {size}: {key} decoded, {time.perf_counter() - started:.0f} s")
    decodes["MM64"] = literal_decode(host_cands, metas, input_hw, level_sizes, MMDET_TEST_CFG, float32=False)
    decodes["MM32"] = literal_decode(host_cands, metas, input_hw, level_sizes, MMDET_TEST_CFG, float32=True)
    log(f"analyze {size}: literal copies decoded, {time.perf_counter() - started:.0f} s")

    torch_cands = Candidates(raw, "torch", rows_q)
    onnx_mmdet_cands = Candidates(raw, "onnx_mmdet", rows_q)
    extra = {
        "torch FULL": reference_decode(ref, settings["FULL"], torch_cands, metas, input_hw),
        "torch CT": reference_decode(ref, settings["CT"], torch_cands, metas, input_hw),
        "onnx_mmdet FULL": reference_decode(ref, settings["FULL"], onnx_mmdet_cands, metas, input_hw),
        "onnx_mmdet CT": reference_decode(ref, settings["CT"], onnx_mmdet_cands, metas, input_hw),
    }
    onnx_off_cands = Candidates(raw, "onnx_mmdet_tf32off", rows_q)
    torch_off_cands = Candidates(raw, "torch_tf32off", rows_q)
    tf32_off_extra = {
        "onnx_mmdet_tf32off FULL": reference_decode(ref, settings["FULL"], onnx_off_cands, metas, input_hw),
        "torch_tf32off FULL": reference_decode(ref, settings["FULL"], torch_off_cands, metas, input_hw),
    }
    log(f"analyze {size}: PyTorch and mmdet-tensor rows decoded, {time.perf_counter() - started:.0f} s")

    table: dict[str, dict[str, Any]] = {}
    metrics_of: dict[str, dict[str, float]] = {}
    match_of: dict[str, dict[str, Any]] = {}
    for key, decoded in [("control", control_decoded), *[(k, decodes[k]) for k in (*DECODE_ORDER, "MM64", "MM32")]]:
        metrics, rows = score_decoded(decoded, ids, annotation)
        match = match_reference(decoded, ids, source_xyxy)
        metrics_of[key], match_of[key] = metrics, match
        table[key] = table_row(f"{key}: {DECODE_LABELS[key]}", metrics, rows, match)
    informative: dict[str, Any] = {}
    for key, decoded in extra.items():
        metrics, rows = score_decoded(decoded, ids, annotation)
        informative[key] = {
            "against_source_predictions": table_row(INFO_LABELS[key], metrics, rows,
                                                    match_reference(decoded, ids, source_xyxy)),
            "against_worker_mmdet_output": match_reference(decoded, ids, mmdet_xyxy),
        }
        if key.startswith("torch"):
            informative[key]["same_forward_pairing"] = compare_same_forward(decoded, mmdet)
        if key == "torch FULL":
            informative[key]["unpaired_images_cause"] = explain_unpaired(
                ref, decoded, mmdet, torch_cands, metas, ids, input_hw, float(MMDET_TEST_CFG["nms"]["iou_threshold"]))
    worker_metrics, worker_rows = score_decoded(mmdet_decoded, ids, annotation)
    informative["worker mmdet output"] = table_row(INFO_LABELS["worker mmdet output"], worker_metrics, worker_rows,
                                                   match_reference(mmdet_decoded, ids, source_xyxy))
    off_metrics, off_rows = score_decoded(mmdet_off_decoded, ids, annotation)
    informative["worker mmdet output TF32 off"] = table_row(
        INFO_LABELS["worker mmdet output TF32 off"], off_metrics, off_rows,
        match_reference(mmdet_off_decoded, ids, source_xyxy))
    for key, decoded in tf32_off_extra.items():
        metrics, rows = score_decoded(decoded, ids, annotation)
        informative[key] = {
            "against_worker_mmdet_tf32off_output": table_row(INFO_LABELS[key], metrics, rows,
                                                             match_reference(decoded, ids, mmdet_off_xyxy),
                                                             reference=REFERENCE_TF32_OFF),
            "against_source_predictions": match_reference(decoded, ids, source_xyxy),
        }
        if key.startswith("torch"):
            informative[key]["same_forward_pairing"] = compare_same_forward(decoded, mmdet_off)
            informative[key]["unpaired_images_cause"] = explain_unpaired(
                ref, decoded, mmdet_off, torch_off_cands, metas, ids, input_hw,
                float(MMDET_TEST_CFG["nms"]["iou_threshold"]))
    log(f"analyze {size}: scored, {time.perf_counter() - started:.0f} s")

    gates: list[dict[str, Any]] = []

    def gate(name: str, rule: str, passed: bool, result: Any) -> None:
        gates.append({"id": f"{name}/{size}", "rule": rule, "pass": bool(passed), "result": result})

    ap_rows = {key: round(float(metrics_of[key]["ap"]) - ap_source, 6) for key in ("control", *DECODE_ORDER)}
    gate("a", "abs(AP - AP_source) <= 0.005 for the control decode and CT to FULL (D5)",
         all(abs(value) <= AP_GATE for value in ap_rows.values()),
         {"ap_source": round(ap_source, 6), "delta_ap": ap_rows})
    gate_b = compare_with_control(decodes["CT"], control)
    gate("b", "CT of the reference file equals the host decoder: same row count on each image, coordinates "
              "within 1e-4 px, scores equal (ties can reorder)",
         gate_b["images_count_mismatch"] == 0 and gate_b["images_failed"] == 0, gate_b)
    co, ct = match_of["CO"], match_of["CT"]
    gate("c", "CO against CT: no more mmdet rows with no partner, no fewer images with an equal row count",
         co["no_partner"] <= ct["no_partner"] and co["equal_row_count_images"] >= ct["equal_row_count_images"],
         {"no_partner": {"CT": ct["no_partner"], "CO": co["no_partner"]},
          "equal_row_count_images": {"CT": ct["equal_row_count_images"], "CO": co["equal_row_count_images"]}})
    gate_d = same_rows_in_order(decodes["FULL"], decodes["MM64"])
    gate("d", "FULL keeps the same rows in the same order as the literal mmdet order copy MM64 on every image",
         gate_d["same_images"] == gate_d["images"], gate_d)
    e_result = {}
    e_pass = True
    for key in ("CO+cap", "CO+size", "FULL"):
        other = match_of[key]
        ok = other["no_partner"] <= co["no_partner"] and other["equal_row_count_images"] >= co["equal_row_count_images"]
        e_pass &= ok
        e_result[key] = {"no_partner": other["no_partner"], "equal_row_count_images": other["equal_row_count_images"],
                         "pass": ok}
    e_result["CO"] = {"no_partner": co["no_partner"], "equal_row_count_images": co["equal_row_count_images"]}
    gate("e", "CO+cap, CO+size and FULL against CO: no more mmdet rows with no partner, no fewer images with an "
              "equal row count", e_pass, e_result)
    gate("ctl", "the host decoder on the new ONNX rows equals the stored fp32 b1 predictions (float32, every image)",
         control_check["images_equal"] == control_check["images"], control_check)
    step4 = step4_summary(raw)
    gate("step4", "host tensor against mmdet tensor: 0 on each image, or cause class (1) or (2) with its maximum",
         step4["pass"], step4)

    kept = {
        "CO vs CO+cap": kept_difference(decodes["CO"], decodes["CO+cap"]),
        "CO vs CO+size": kept_difference(decodes["CO"], decodes["CO+size"]),
        "CO vs FULL": kept_difference(decodes["CO"], decodes["FULL"]),
        "CT vs CT+cap+size": kept_difference(decodes["CT"], decodes["CT+cap+size"]),
        "CT vs CL (clamp_to_input)": kept_difference(decodes["CT"], decodes["CL"]),
    }
    mm32 = same_rows_in_order(decodes["FULL"], decodes["MM32"])
    branches = branch_counts(ref, decodes, host_cands, metas, ids, input_hw, level_sizes, int(MMDET_TEST_CFG["nms_pre"]))
    boundary = np.float32(MMDET_TEST_CFG["score_thr"])
    threshold_dtype = {
        "score_threshold": float(MMDET_TEST_CFG["score_thr"]),
        "float32_value": float(boundary),
        "float32_compare": "mmdet (scores > score_thr on a float32 tensor), the host decoder (ONNX NonMaxSuppression "
                           "with a float32 score_threshold), MM32",
        "float64_compare": "the reference file, MM64",
        "rule": "the two compares differ only for a score equal to float32(score_thr)",
        "rows_with_score_equal_to_float32_threshold": {
            name: int(np.count_nonzero(raw[f"{name}_scores"] == boundary)) for name in ROW_SETS},
        "row_sets": "the pre-NMS rows with a score >= 0.0499 of each row set",
    }

    decode_arrays: dict[str, np.ndarray] = {"image_ids": np.asarray(ids, np.int64)}
    for key, decoded in [*decodes.items(), *extra.items(), *tf32_off_extra.items()]:
        name = key.replace(" ", "_").replace("+", "_")
        decode_arrays[f"{name}_counts"] = np.asarray([len(item[0]) for item in decoded], np.int64)
        decode_arrays[f"{name}_rows"] = (np.concatenate([item[0] for item in decoded]) if decoded
                                         else np.zeros(0, np.int64))
        decode_arrays[f"{name}_boxes"] = (np.concatenate([item[1] for item in decoded]) if decoded
                                          else np.zeros((0, 4)))
        decode_arrays[f"{name}_scores"] = (np.concatenate([item[2] for item in decoded]) if decoded
                                           else np.zeros(0))
    decodes_path = out_dir / f"{identity.model_id}_decodes.npz"
    np.savez_compressed(decodes_path, **decode_arrays)

    return {
        "size": size,
        "images": len(ids),
        "trial": len(ids) != 5000,
        "input_hw": list(input_hw),
        "level_rows": level_sizes,
        "inputs": {
            "onnx": host_info["onnx"],
            "source_predictions_b1": file_record(source_file),
            "source_report_b1": file_record(source_report),
            "onnx_fp32_b1_predictions": file_record(stored_onnx_file),
            "onnx_fp32_b1_report": file_record(onnx_report),
            "model_cfg": file_record(identity.model_cfg_path),
            "image_list_sha256": host_info["image_list_sha256"],
            "weights": {"file": identity.weights, "sha256_in_container": worker_info["sha256"]["weights"]},
        },
        "host": {key: host_info[key] for key in ("providers", "cuda_provider_options", "graph_outputs", "input",
                                                  "decode", "lut_equal", "seconds")},
        "worker": {key: worker_info[key] for key in ("transforms", "featmap_sizes", "strides", "prior_offset",
                                                      "level_rows", "cls_out_channels", "exp_on_reg", "head_type",
                                                      "test_cfg", "data_preprocessor", "tensor_equal_images",
                                                      "test_step_checks", "tf32_off_pass", "tf32_restore_checks",
                                                      "torch_flags", "device_name", "seconds")},
        "source_pass": {
            "ap_rescored_skellybench": round(ap_source, 6),
            "ar100_rescored_skellybench": round(float(source_metrics["ar100"]), 6),
            "rows": int(len(source_table)),
            "stored_report_ap": stored_source_ap.get("ap"),
            "stored_report_ar100": stored_source_ap.get("ar100"),
            "stored_report_scorer": "pycocotools (source tool)",
        },
        "stored_onnx_fp32_b1_report": {"ap": stored_onnx_ap.get("ap"), "ar100": stored_onnx_ap.get("ar100")},
        "step3_export_error": host_info["step3"],
        "step4_preprocessed_input": step4,
        "control_host_decoder_vs_stored": control_check,
        "worker_mmdet_vs_stored_source": worker_check,
        "final_outputs": table,
        "informative": informative,
        "mm32_vs_full": mm32,
        "kept_row_differences": kept,
        "branches": branches,
        "threshold_dtype": threshold_dtype,
        "gates": gates,
        "files": {"raw": file_record(raw_path), "decodes": file_record(decodes_path)},
        "seconds": round(time.perf_counter() - started, 1),
    }


def privacy_problems(text: str) -> list[str]:
    problems = []
    lowered = text.lower()
    host = platform.node().strip().lower()
    if host and host in lowered:
        problems.append("the host name")
    home = str(Path.home())
    for form in {home, home.replace("\\", "/"), home.replace("\\", "\\\\")}:
        if form.lower() in lowered:
            problems.append("the home folder")
    if re.search(r"(?<![A-Za-z])[A-Za-z]:(\\\\|/)(?!/)", text):
        problems.append("an absolute Windows path")
    return problems


def markdown_table(sizes: Mapping[str, Mapping[str, Any]]) -> str:
    """The final outputs. Each row names its reference: the mmdet rows that the counts compare with."""
    lines = ["| Size | Decode | Reference | AP | AR100 | Rows | Equal row count | No partner (IoU >= 0.9) | "
             "Partner diff median / p99 / max (px) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for size, result in sizes.items():
        source = result["source_pass"]
        lines.append(f"| {size} | source pass b1 (stored mmdet output, scored again with skellybench) | - | "
                     f"{source['ap_rescored_skellybench']:.6f} | {source['ar100_rescored_skellybench']:.6f} | "
                     f"{source['rows']} | - | - | - |")
        rows = [result["final_outputs"][key] for key in ("control", *DECODE_ORDER, "MM64", "MM32")]
        rows += [result["informative"][key]["against_source_predictions"]
                 for key in ("onnx_mmdet FULL", "torch FULL", "torch CT")]
        rows.append(result["informative"]["worker mmdet output"])
        rows.append(result["informative"]["worker mmdet output TF32 off"])
        rows += [result["informative"][key]["against_worker_mmdet_tf32off_output"]
                 for key in ("onnx_mmdet_tf32off FULL", "torch_tf32off FULL")]
        for row in rows:
            diff = " / ".join("n/a" if v is None else f"{v:g}" for v in row["partner_diff_px_median_p99_max"])
            lines.append(f"| {size} | {row['decode']} | {row['reference']} | {row['ap']:.6f} | {row['ar100']:.6f} | "
                         f"{row['rows']} | {row['equal_row_count']} | {row['no_partner']} | {diff} |")
    return "\n".join(lines)


def step3_table(sizes: Mapping[str, Mapping[str, Any]]) -> str:
    """Step 3 (no gate): max and p99 of the absolute difference for each comparison and row subset."""
    lines = ["| Size | Step-3 comparison (mmdet tensor) | Boxes max / p99, all rows (px) | "
             "Boxes max / p99, score > 0.05 (px) | Boxes max / p99, score > 0.3 (px) | Scores max / p99, all rows | "
             "Scores max / p99, score > 0.3 |",
             "|---|---|---|---|---|---|---|"]
    for size, result in sizes.items():
        for name, values in result["step3_export_error"]["comparisons"].items():
            cells = [f"{values[key]['max']:.4g} / {values[key]['p99']:.4g}"
                     for key in ("boxes_all_rows_px", "boxes_candidate_rows_px", "boxes_confident_rows_px",
                                 "scores_all_rows", "scores_confident_rows")]
            lines.append(f"| {size} | {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def run_analyze(out_dir: Path, coco_root: Path, reference: Path, image: str, sizes: Sequence[str]) -> int:
    started = time.perf_counter()
    ref = load_reference(reference)
    results_sizes = {size: analyze_size(size, out_dir, ref, coco_root) for size in sizes}
    worker_versions = {}
    worker_files = {}
    for size in sizes:
        info = json.loads((out_dir / f"worker_{size}" / "worker.json").read_text(encoding="utf-8"))
        worker_versions = info["versions"]
        worker_files = info["sha256"]["upstream_files"]
    gates = [gate for result in results_sizes.values() for gate in result["gates"]]
    trial = any(result["trial"] for result in results_sizes.values())
    results = {
        "kind": "nms-clamp-order parity results",
        "proposal": "plans/sidecar-proposal-nms-clamp-order.md (part 5)",
        "guide": "skellytracker specs/exporter-guide/sidecars/workflow/parity.md (steps 1 to 5)",
        "trial": trial,
        "scripts": {
            "host": script_record(Path(__file__).resolve()),
            "worker": script_record(WORKER),
            "secondary_source": script_record(SECONDARY_SOURCE),
        },
        "repo": repo_state(),
        "reference_file": file_record(reference),
        "inputs": {
            "annotation": file_record(coco_root / "coco" / "annotations" / "instances_val2017.json"),
            "docker_image": image_record(image),
            "host_code": {name: file_record(REPO / name) for name in HOST_CODE},
            "host_code_with_uncommitted_changes": [name for name in HOST_CODE
                                                   if name in repo_state()["tracked_changes"]],
            "upstream_files_in_container": worker_files,
        },
        "versions": {"host": host_versions(), "host_gpu": gpu_record(), "container": worker_versions},
        "gate_definitions": {
            "a": "abs(AP - AP_source) <= 0.005, the control decode and CT to FULL (D5)",
            "b": "CT of the reference file equals the host decoder (row count, 1e-4 px, scores equal)",
            "c": "CO: no more no-partner mmdet rows and no fewer equal-row-count images than CT",
            "d": "FULL keeps the same rows in the same order as MM64 on every image",
            "e": "CO+cap, CO+size, FULL: no more no-partner rows and no fewer equal-row-count images than CO",
            "ctl": "the host decoder reproduces the stored fp32 b1 predictions exactly",
            "step4": "max abs tensor difference 0 on each image, or cause class (1) or (2)",
        },
        "measurement_definitions": {
            "step3": "no gate: max, p99 and median of |ONNX - PyTorch| on the mmdet tensor, with TF32 on as run "
                     "(D14) and with TF32 off (diagnostic), and the TF32 noise of each side",
            "threshold_dtype": "no gate: the pre-NMS rows with a score equal to float32(0.05) in each row set",
        },
        "sizes": results_sizes,
        "gates": [{"id": gate["id"], "rule": gate["rule"], "pass": gate["pass"]} for gate in gates],
        "all_gates_pass": all(gate["pass"] for gate in gates),
        "final_outputs_markdown": markdown_table(results_sizes),
        "step3_markdown": step3_table(results_sizes),
        "seconds": round(time.perf_counter() - started, 1),
    }
    text = mask_run_id(json.dumps(results, indent=1, default=str))
    problems = privacy_problems(text)
    if problems:
        raise SystemExit(f"the results hold private data ({', '.join(problems)}); nothing written")
    path = out_dir / RESULTS_NAME
    path.write_text(text, encoding="utf-8")
    log(results["final_outputs_markdown"])
    log(results["step3_markdown"])
    for gate in gates:
        log(f"gate {gate['id']}: {'pass' if gate['pass'] else 'FAIL'}")
    log(f"wrote {public(path)} in {time.perf_counter() - started:.0f} s")
    return 0 if results["all_gates_pass"] else 1


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="nms-clamp-order parity check for rtmdet-person")
    parser.add_argument("command", choices=("container", "host", "analyze", "all"))
    parser.add_argument("--out", required=True, type=Path, help="output folder (outside the repository)")
    parser.add_argument("--size", choices=SIZES, help="for container and host")
    parser.add_argument("--sizes", default=",".join(SIZES), help="for analyze and all")
    parser.add_argument("--coco-root", type=Path, default=DEFAULT_COCO)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    parser.add_argument("--limit", type=int, default=None, help="a stride subset of N images (trial run only)")
    args = parser.parse_args(argv)
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    set_placeholders(args.coco_root, out_dir)
    sizes = [size.strip() for size in args.sizes.split(",") if size.strip()]
    if args.command in ("container", "host") and not args.size:
        parser.error("--size is required")
    if args.command == "container":
        run_container(args.size, out_dir, args.coco_root, args.image, args.limit)
        return 0
    if args.command == "host":
        run_host(args.size, out_dir, args.coco_root, args.limit)
        return 0
    if args.command == "all":
        for size in sizes:
            run_container(size, out_dir, args.coco_root, args.image, args.limit)
            run_host(size, out_dir, args.coco_root, args.limit)
    return run_analyze(out_dir, args.coco_root, args.reference.resolve(), args.image, sizes)


if __name__ == "__main__":
    raise SystemExit(main())
