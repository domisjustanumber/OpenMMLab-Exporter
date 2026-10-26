"""Parity of the change proposal simcc-score-rule (part 5): the SimCC decode of mmpose on real crops.

This file uses ASD-STE100 Simplified Technical English.

Proposal: ``plans/sidecar-proposal-simcc-score-rule.md``, part 5. Reference file of part 3:
``plans/sidecar-reference-post_pose_decode_simcc.py``. This script is thin. The top-down pose parity
harness (``pose_parity_common.py`` and ``pose_parity.py``) gives the upstream dumps, the host crop and
normalization, the ONNX Runtime session and the comparison helpers. This script adds the gates of part 5
and the AP of gate 7. The parity steps are those of skellytracker
``specs/exporter-guide/sidecars/workflow/parity.md``.

Steps:

1. ``gates``: write the gates of part 5 to ``<out>/gates.json``. Do this before the run. The other
   subcommands stop when the file is missing, and they record its SHA-256.
2. ``dump``: the upstream dump of the harness (``pose_parity.py dump --family <f> --size <s> --set <full
   box set> --modes noflip --save standard --device cpu --label full-noflip``), with a fixed thread count
   in the container. Part 5 sets ``test_cfg.flip_test = False`` (the mode ``noflip`` of the mmpose worker).
3. ``analyze --run <dump folder>``: the host side for each person of one dump. It measures the export
   error ``E`` (the upstream input tensor into the ONNX file), compares the preprocessed input, decodes
   with the reference file, unprojects, and counts the gates 1 to 6. It also writes COCO results files.
4. ``ap``: the body OKS AP of each COCO results file, in the exporter image on the CPU (pycocotools;
   ``simcc_score_rule_ap_worker.py``).
5. ``summary``: gate 7 and the result of all gates over all runs.

The host paths. Both paths use the proposed values that the other sections need: the crop arithmetic
``direct`` and the closed-form Inverse (reference file of affine-crop-arithmetic), and the host
normalization of this exporter (``onnx_runtime.preprocess.make_normalizer``, ``imagenet_rgb``). The
decode is the reference file of part 3 (vNEXT: the min score and the -1 rule). There is no flip test.

- ``reference_crop`` path: the crop is the reference crop that the worker made with the OpenCV of the
  container. The host OpenCV and the container OpenCV give other ``warpAffine`` pixels on the same ``M``
  (a cause outside the model and outside the spec). This path removes that cause (parity step 4). The
  gates 1 to 6 use this path. ``E`` and the host outputs come from the same ONNX run when the host
  tensor equals the upstream tensor.
- ``host_warp`` path: the host warps with its own OpenCV. This is the full sidecar path on this host.
  The script gives its numbers and its AP (gate 7), and the maximum and the cause of its input
  difference.

Rules (``AGENTS.md``). No torch on the host. The ONNX Runtime session comes from
``onnx_runtime.session.create_session`` (``preload_dlls`` first, D13). The script does not set
``CUDA_DEVICE_ORDER`` and it keeps TF32 on (D14). A CUDA session takes the GPU lock (atomic ``mkdir``,
retried every 20 s, removed at the end). The results hold no host path: paths are relative to the
results folder, or container paths.

usage (from the repository root)::

    uv run python notes/decisions/scripts/simcc_score_rule_parity.py gates --out <results>
    uv run python notes/decisions/scripts/simcc_score_rule_parity.py dump --family rtmpose-halpe26 \
        --size m-256 --set <full box set> --threads 6
    uv run python notes/decisions/scripts/simcc_score_rule_parity.py analyze --out <results> \
        --run <work>/runs/rtmpose-halpe26-m-256-full-noflip
    uv run python notes/decisions/scripts/simcc_score_rule_parity.py ap --out <results>
    uv run python notes/decisions/scripts/simcc_score_rule_parity.py summary --out <results>
"""

from __future__ import annotations

import argparse
import contextlib
import sys
import time
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pose_parity_common as c  # noqa: E402

SLUG = "simcc-score-rule"
PROPOSAL = "plans/sidecar-proposal-simcc-score-rule.md"
THIS_FILE = Path(__file__).resolve()
AP_WORKER = c.SCRIPTS / "simcc_score_rule_ap_worker.py"
WRAPPER_WORKER = c.SCRIPTS / "simcc_score_rule_worker.py"
RESULT_FORMAT = "simcc-score-rule-parity-1"
AP_JOB_FORMAT = "simcc-score-rule-ap-job-1"
MODE = "noflip"
GATE_PX = 1e-3
GATE_AP = 0.005
CONFIDENT = 0.2
LIST_CAP = 400
GATE6_KEYS = ("person_id", "image_id", "annotation_id", "keypoint", "keypoint_name", "score_upstream", "score_host",
              "E", "host_score_le_0", "exempt_abs_score_le_E", "distance_px")
PLANNED_RUNS = (
    ("rtmpose-halpe26", "m-256"),
    ("rtmpose-halpe26", "m-384"),
    ("dwpose-wholebody133-ubody", "m"),
    ("dwpose-wholebody133-ubody", "l-384"),
    ("rtmw-wholebody133", "m"),
    ("rtmw-wholebody133", "x-384"),
)
"""The families and sizes of part 5: one 256x192 and one 384x288 size of each family."""

GATES: dict[str, Any] = {
    "source": "plans/sidecar-proposal-simcc-score-rule.md part 5, row 'Gates, set before the run' (text of "
              "2026-10-25 before the run). The wording of each gate follows part 5. 'evaluation' gives how "
              "this script reads the gate.",
    "gates": {
        "1": {
            "quantity": "preprocessed input",
            "gate": "maximum absolute difference 0 between the host tensor and the upstream tensor (data_preprocessor "
                    "output)",
            "source": "exporter guide, Parity, step 4",
            "evaluation": "Gated on the reference_crop path: each crop must give 0. The host_warp path is reported "
                          "with its maximum and its cause (parity step 4: a cause outside the model and the spec, "
                          "such as two OpenCV versions, is removed or reported with its maximum). The cause is proved "
                          "when "
                          "the container reference crop (same arithmetic, container OpenCV) equals the upstream crop.",
        },
        "2": {
            "quantity": "export error E of each crop",
            "gate": "none (recorded, not gated): the maximum absolute difference of simcc_x and simcc_y between the "
                    "ONNX file and the mmpose head on the same tensor",
            "source": "part 5",
            "evaluation": "E of a crop = max over both outputs of |ONNX(upstream tensor) - upstream raw output|, from "
                          "the same ONNX Runtime session (and the same run) as the host decode. The script reports "
                          "the maximum and the 99th percentile over crops.",
        },
        "3": {
            "quantity": "keypoint score",
            "gate": "abs(score_host - score_upstream) <= E of the crop",
            "source": "part 5: a max over bins and a min of two values change by at most the largest change of "
                      "their inputs",
            "evaluation": "every keypoint of every crop, reference_crop path",
        },
        "4": {
            "quantity": "argmax bins",
            "gate": "where the upstream peak exceeds the second value of its row by more than 2 * E, the host bin "
                    "equals the upstream bin; other bin changes are allowed, counted and listed",
            "source": "part 5",
            "evaluation": "the argmax bin of each simcc_x and simcc_y row before the -1 rule; the margin is the peak "
                          "minus the second-largest value of the upstream row (0 on a tie); reference_crop path",
        },
        "5": {
            "quantity": "keypoints with equal bins, source-image pixels",
            "gate": "per-point difference at most 1e-3 px",
            "source": "part 5: float32 noise of the mmpose unprojection (mmpose/models/pose_estimators/topdown.py:"
                      "154-156); the float32 step of a 640 px coordinate is 6.1e-5 px",
            "evaluation": "keypoints whose x and y bins are equal after the -1 rule (both sides); the host "
                          "unprojects with the closed-form Inverse and the host geometry; reference_crop path",
        },
        "6": {
            "quantity": "the -1 rule",
            "gate": "each keypoint with an upstream score <= 0 has a host score <= 0, unless abs(score_upstream) <= E; "
                    "its location meets gate 5",
            "source": "part 5",
            "evaluation": "the location test applies when the host score is also <= 0 (then both bins are -1). The "
                          "reverse case (host <= 0, upstream > 0) is listed as information; gate 3 bounds it.",
        },
        "7": {
            "quantity": "body OKS AP on the full image set",
            "gate": "abs(AP_host - AP_upstream) <= 0.005",
            "source": "part 5: the fp32 gate of this exporter, OpenMMLab-Exporter D5 "
                      "(notes/decisions/migration-decisions.md:55)",
            "evaluation": "pycocotools COCOeval iouType keypoints on COCO val2017 person_keypoints_val2017.json, the "
                          "images of the 6352 GT persons, the 17 body points, the instance score = mean of the body "
                          "keypoint scores > 0.2 (mmpose CocoMetric score_mode bbox_keypoint, box score 1), no OKS "
                          "NMS, synthetic boxes left out. Gated for both host paths (reference_crop and host_warp) "
                          "of each family and size. xtcocotools (use_area=True) is a check.",
        },
    },
    "extra_quantities": {
        "decode_only": {
            "gate": "the reference decode of the upstream decode input (noflip raw outputs) equals the upstream "
                    "decoded keypoints (model-input pixels) and scores: 0 float32 values differ; with the upstream "
                    "geometry, the source pixels are within 1e-3 px of the upstream final keypoints",
            "source": "set by this script before the run (part 5 gives no gate). The decode does the same "
                      "operations on the same float32 values (np.argmax, np.amax, the min, bin / 2.0, which is exact "
                      "for |bin| < 2^24); the source-pixel gate is the gate 5 floor",
        },
        "row_count": {
            "gate": "one pose for each box on both sides, for each image",
            "source": "part 5, row 'Row count for each image'",
        },
        "geometry": {
            "gate": "none (recorded): the host centre and crop size (direct arithmetic) equal the upstream "
                    "input_center and input_scale; a difference is reported as a cause for gate 5",
            "source": "affine-crop-arithmetic part 5 (exact geometry)",
        },
        "final_outputs": {
            "gate": "none beyond gates 3 to 7 (recorded): per-point pixels and OKS of the host keypoints against the "
                    "upstream keypoints in source-image coordinates, for both host paths",
            "source": "exporter guide, Parity, step 5",
        },
        "context_scores": {
            "gate": "none (context): the AP with the legacy score (the mean of the two softmax peaks, no -1 rule) "
                    "and with the raw mean (rtmlib, with the -1 rule) on the same host outputs",
            "source": "part 1 and part 8 of the proposal",
        },
    },
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def results_folder(value: str) -> Path:
    out = Path(value).resolve()
    c.check_outside_repo(out, "--out")
    out.mkdir(parents=True, exist_ok=True)
    return out


def gates_record(out: Path) -> dict[str, Any]:
    path = out / "gates.json"
    if not path.is_file():
        raise SystemExit("write the gates first: simcc_score_rule_parity.py gates --out <results>")
    return {"file": "gates.json", "sha256": c.sha256_file(path), "created_utc": c.read_json(path)["created_utc"]}


def script_record() -> dict[str, Any]:
    return c.repo_record([THIS_FILE, AP_WORKER, WRAPPER_WORKER])


def relative(path: Path, base: Path) -> str:
    try:
        return Path(path).resolve().relative_to(Path(base).resolve()).as_posix()
    except ValueError:
        return Path(path).name


def person_ref(dump: c.Dump, index: int) -> dict[str, Any]:
    job_person = dump.job["persons"][index]
    return {"index": index, "person_id": job_person["person_id"], "image_id": job_person["image_id"],
            "annotation_id": job_person.get("annotation_id"), "synthetic": job_person["synthetic"]}


def capped(items: list[Any]) -> list[Any]:
    return items[:LIST_CAP]


def ties(values: np.ndarray) -> np.ndarray:
    """True for each row whose maximum value occurs more than one time."""
    maximum = values.max(axis=-1, keepdims=True)
    return np.count_nonzero(values == maximum, axis=-1) > 1


# ---------------------------------------------------------------------------
# gates
# ---------------------------------------------------------------------------


def command_gates(args: argparse.Namespace) -> None:
    out = results_folder(args.out)
    path = out / "gates.json"
    if path.is_file() and not args.force:
        raise SystemExit("gates.json exists: the gates are set one time before the run (use --force to supersede)")
    payload = {"format": "simcc-score-rule-gates-1", "created_utc": c.utc_now(), "proposal": PROPOSAL,
               "planned_runs": [list(item) for item in PLANNED_RUNS], **GATES, "script": script_record()}
    c.write_json(path, payload)
    c.log(f"wrote gates.json (sha256 {c.sha256_file(path)})")


# ---------------------------------------------------------------------------
# dump
# ---------------------------------------------------------------------------


def command_dump(args: argparse.Namespace) -> None:
    """Run the harness dump (``pose_parity.py dump``) with a fixed thread count in the container.

    The dump is the harness dump with the values of part 5: the mode ``noflip``, the save level
    ``standard`` and the box rule ``f32_xyxy``. The container runs ``simcc_score_rule_worker.py``, which
    runs the harness worker unchanged, writes to a ``tmpfs`` and copies the output to the run folder at
    the end. It stores the SHA-256 of the ``input`` and ``crop`` arrays in place of the arrays (the host
    compares its own tensor by SHA-256). The command also sets environment values for the container:
    ``OMP_NUM_THREADS`` and ``MKL_NUM_THREADS`` (the torch thread count) and ``OMP_WAIT_POLICY=PASSIVE``.
    They limit the CPU oversubscription when other containers run on the same host. With ``--device
    cuda`` (torch on the GPU, with the GPU lock of the harness), the script also sets
    ``NVIDIA_TF32_OVERRIDE=0``: cuDNN and cuBLAS then use FP32 math, not TF32, so that the upstream
    outputs stay near the CPU FP32 outputs. These values do not change the model or the upstream code
    path. The worker records the torch thread count in ``dump.json`` (``environment.torch_num_threads``),
    and ``run.json`` records the command.
    """
    import pose_parity as harness

    environment = ["-e", f"OMP_NUM_THREADS={args.threads}", "-e", f"MKL_NUM_THREADS={args.threads}",
                   "-e", "OMP_WAIT_POLICY=PASSIVE"]
    if args.device == "cuda":
        environment += ["-e", "NVIDIA_TF32_OVERRIDE=0"]
    original_command = c.docker_command
    original_record = c.command_record

    tmpfs = ["--tmpfs", f"/fast:rw,size={args.tmpfs}"]
    wrapper = "/repo/" + WRAPPER_WORKER.relative_to(c.REPO).as_posix()

    def docker_command(image: str, mounts: Any, worker: str, arguments: Any, gpus: bool) -> list[str]:
        command = original_command(image, mounts, wrapper, [*arguments, "--fast", "/fast/upstream"], gpus)
        at = command.index(image)
        return command[:at] + tmpfs + environment + command[at:]

    def command_record(image: str, mounts: Any, gpus: bool) -> str:
        text = original_record(image, mounts, gpus)
        text = text.replace(f" {image} ", " " + " ".join(tmpfs + environment) + f" {image} ", 1)
        return text.replace("<worker> --job /job/job.json --out /job/upstream",
                            f"{wrapper} --job /job/job.json --out /job/upstream --fast /fast/upstream")

    c.docker_command = docker_command
    c.command_record = command_record
    namespace = argparse.Namespace(
        work=args.work, interim=args.interim, weights=args.weights, gpu_lock=args.gpu_lock, family=args.family,
        size=args.size, set=args.set, limit=args.limit, persons=args.persons, classes=None, no_synthetic=False,
        box_rule="f32_xyxy", device=args.device, modes=[MODE], save="standard", no_decode_check=False, sweep=False,
        label=args.label, coco_root=Path(args.coco_root).resolve())
    harness.command_dump(namespace)


# ---------------------------------------------------------------------------
# analyze
# ---------------------------------------------------------------------------


def command_analyze(args: argparse.Namespace) -> dict[str, Any]:
    out = results_folder(args.out)
    gates = gates_record(out)
    run_dir = Path(args.run).resolve()
    dump = c.Dump(run_dir)
    family = c.FAMILIES[dump.job["family"]]
    size = dump.job["size_key"]
    if family.decode != "simcc":
        raise SystemExit(f"{family.family} has no SimCC decode")
    if MODE not in dump.modes:
        raise SystemExit(f"the dump has no mode {MODE}")
    for name in ("crop_reference", f"{MODE}.raw_x", f"{MODE}.raw_y", f"{MODE}.kpt_crop", f"{MODE}.score",
                 f"{MODE}.kpt_src", f"{MODE}.score_src"):
        if not dump.has(name):
            raise SystemExit(f"the dump has no array {name}: make it with --save standard or all")
    for name in ("input", "crop"):
        if not dump.has(name) and not dump.has(f"{name}_sha256"):
            raise SystemExit(f"the dump has neither {name} nor {name}_sha256")
    input_digests = not dump.has("input")
    crop_digests = not dump.has("crop")
    interim = c.folder_from(args.interim, c.ENV_INTERIM, "--interim", required=False)
    weights = c.folder_from(args.weights, c.ENV_WEIGHTS, "--weights", required=False)
    lock = c.folder_from(args.gpu_lock, c.ENV_GPU_LOCK, "--gpu-lock", required=False)
    run = c.resolve_run(family.family, size, interim, weights)
    onnx_sha = c.sha256_file(run.onnx_path)
    if run.onnx_sha256 and onnx_sha != run.onnx_sha256:
        raise SystemExit(f"{run.onnx_label}: SHA-256 {onnx_sha} is not the recorded {run.onnx_sha256}")
    refs = c.load_references()
    simcc = refs["simcc"].module
    spec = replace(c.proposed_spec(family), flip_test=False)
    spec_legacy = replace(spec, score_rule="legacy_softmax_mean", low_score_rule=False)
    spec_raw_mean = replace(spec, score_rule="raw_mean", low_score_rule=True)
    target_hw = tuple(int(value) for value in dump.job["run"]["input_hw"])
    work = run_dir.parents[1]
    cache = c.ImageCache(work, Path(args.coco_root))
    names = dump.keypoint_names()
    sigmas = dump.sigmas()
    mask_all = c.sigma_mask(family, names)
    mask_body = c.body_mask(family, names)
    count = len(dump.persons)
    keypoints = family.keypoints
    if args.limit:
        count = min(count, args.limit)
    folder = out / "runs" / f"{family.family}-{size}"
    folder.mkdir(parents=True, exist_ok=True)

    arrays: dict[str, np.ndarray] = {
        "E": np.zeros(count),
        "E_x": np.zeros(count),
        "E_y": np.zeros(count),
        "tensor_ref_max_abs": np.zeros(count),
        "tensor_host_max_abs": np.zeros(count),
        "score_ref": np.zeros((count, keypoints), np.float32),
        "score_host": np.zeros((count, keypoints), np.float32),
        "score_legacy": np.zeros((count, keypoints)),
        "score_raw_mean": np.zeros((count, keypoints), np.float32),
        "kpt_src_ref": np.zeros((count, keypoints, 2)),
        "kpt_src_host": np.zeros((count, keypoints, 2)),
        "kpt_src_legacy": np.zeros((count, keypoints, 2)),
        "kpt_src_raw_mean": np.zeros((count, keypoints, 2)),
        "bins_upstream": np.zeros((count, keypoints, 2), np.int64),
        "bins_ref": np.zeros((count, keypoints, 2), np.int64),
        "bins_host": np.zeros((count, keypoints, 2), np.int64),
        "margin_upstream": np.zeros((count, keypoints, 2)),
        "dist_ref_px": np.zeros((count, keypoints)),
        "dist_host_px": np.zeros((count, keypoints)),
    }
    tally: Counter[str] = Counter()
    maxima: dict[str, float] = {}
    lists: dict[str, list[Any]] = {name: [] for name in (
        "gate1_violations", "gate3_violations", "gate4_violations", "gate4_bin_changes", "gate5_violations",
        "gate6_upstream_low_score", "gate6_violations", "gate6_reverse", "decode_only_differs",
        "ties_upstream", "ties_host_ref", "geometry_differs", "image_differs", "tensor_ref_not_upstream")}
    oks_rows: dict[str, list[float]] = {"ref_all": [], "ref_body": [], "host_all": [], "host_body": []}
    host_warp_crops: list[dict[str, Any]] = []

    def bump(name: str, value: float) -> None:
        maxima[name] = max(maxima[name], float(value)) if name in maxima else float(value)

    started = time.perf_counter()
    context = c.gpu_lock(lock) if args.provider == "cuda" else contextlib.nullcontext()
    with context:
        runner = c.OnnxRunner(run.onnx_path, args.provider)
        session = runner.record()
        for index in range(count):
            job_person = dump.job["persons"][index]
            if dump.persons[index]["person_id"] != job_person["person_id"]:
                raise SystemExit(f"person {index}: the dump order differs from the job")
            ref = person_ref(dump, index)
            image = cache.load(job_person["image_id"])
            if c.sha256_array(image) != job_person["image_sha256"]:
                lists["image_differs"].append(ref)
            geometry = c.crop_geometry(job_person["host_xyxy"], target_hw, spec, refs)
            upstream_geometry = dump.geometry(index)
            geometry_equal = ([float(value) for value in geometry.center] == upstream_geometry["center"]
                              and float(geometry.crop_w) == upstream_geometry["crop_w"]
                              and float(geometry.crop_h) == upstream_geometry["crop_h"])
            matrix_max = float(np.max(np.abs(geometry.matrix - np.asarray(upstream_geometry["matrix"]))))
            bump("matrix_max_abs", matrix_max)
            if not geometry_equal:
                lists["geometry_differs"].append({**ref, "matrix_max_abs": matrix_max})

            # Parity step 4: the preprocessed input. A digest dump stores the SHA-256 of the upstream crop
            # and tensor; equal digests prove bit-equal arrays, so the host arrays stand in for them.
            crop_reference = dump.crop_bgr(index, "crop_reference")
            crop_host = c.warp_crop(image, geometry, target_hw, spec, refs)
            tensor_ref = c.normalize_crop(crop_reference, spec.normalize, refs)
            tensor_host = c.normalize_crop(crop_host, spec.normalize, refs)
            if crop_digests:
                digest = bytes(np.asarray(dump.array("crop_sha256")[index])).hex()
                crop_upstream = crop_reference if digest == c.sha256_array(crop_reference) else None
            else:
                crop_upstream = dump.crop_bgr(index, "crop")
            if input_digests:
                digest = bytes(np.asarray(dump.array("input_sha256")[index])).hex()
                tensor_upstream = tensor_ref if digest == c.sha256_array(tensor_ref) else None
            else:
                tensor_upstream = np.ascontiguousarray(dump.array("input")[index])
            if crop_upstream is None:
                reference_vs_upstream = {"equal": False, "max_abs": float("nan"), "pixels_differ": float("nan"),
                                         "note": "SHA-256 differs; the dump holds no upstream crop"}
                host_vs_upstream = {"equal": False, "max_abs": float("nan"), "pixels_differ": float("nan")}
            else:
                reference_vs_upstream = c.compare_crops(crop_upstream, crop_reference)
                host_vs_upstream = c.compare_crops(crop_upstream, crop_host)
            tally["crop_reference_equal"] += int(reference_vs_upstream["equal"])
            tally["crop_host_equal"] += int(host_vs_upstream["equal"])
            bump("crop_host_max_abs", host_vs_upstream["max_abs"])
            bump("crop_host_pixels_differ", host_vs_upstream["pixels_differ"])
            bump("crop_reference_max_abs", reference_vs_upstream["max_abs"])
            if tensor_upstream is None:
                tensor_ref_max = float("nan")
                tensor_host_max = float("nan")
            else:
                tensor_ref_max = float(np.max(np.abs(tensor_upstream.astype(np.float64)
                                                     - tensor_ref.astype(np.float64))))
                tensor_host_max = float(np.max(np.abs(tensor_upstream.astype(np.float64)
                                                      - tensor_host.astype(np.float64))))
            arrays["tensor_ref_max_abs"][index] = tensor_ref_max
            arrays["tensor_host_max_abs"][index] = tensor_host_max
            tally["tensor_ref_zero"] += int(tensor_ref_max == 0.0)
            tally["tensor_host_zero"] += int(tensor_host_max == 0.0)
            if tensor_ref_max != 0.0:
                lists["gate1_violations"].append({**ref, "tensor_max_abs": tensor_ref_max,
                                                  "crop_reference_vs_upstream": reference_vs_upstream})
            if not host_vs_upstream["equal"]:
                host_warp_crops.append({**ref, "crop": host_vs_upstream, "tensor_max_abs": tensor_host_max})

            # Parity step 3: the export error, in the same session and run as the host decode.
            outputs_ref = runner.run_outputs(tensor_ref[None], "simcc")
            same_tensor = tensor_upstream is not None and bool(np.array_equal(tensor_ref, tensor_upstream))
            if same_tensor:
                outputs_upstream_input = outputs_ref
            elif tensor_upstream is not None:
                lists["tensor_ref_not_upstream"].append(ref)
                outputs_upstream_input = runner.run_outputs(tensor_upstream[None], "simcc")
            else:
                raise SystemExit(f"person {index}: the host tensor SHA-256 differs from the upstream tensor "
                                 "SHA-256, and the dump holds no upstream tensor: make a full dump of this person "
                                 "(pose_parity.py dump --save standard --persons ...)")
            outputs_host = outputs_ref if np.array_equal(tensor_host, tensor_ref) else \
                runner.run_outputs(tensor_host[None], "simcc")
            raw_x, raw_y = (np.asarray(item) for item in dump.outputs(MODE, index, "raw"))
            error_x = float(np.max(np.abs(outputs_upstream_input[0][0].astype(np.float64) - raw_x.astype(np.float64))))
            error_y = float(np.max(np.abs(outputs_upstream_input[1][0].astype(np.float64) - raw_y.astype(np.float64))))
            error = max(error_x, error_y)
            arrays["E"][index], arrays["E_x"][index], arrays["E_y"][index] = error, error_x, error_y

            # Upstream values.
            upstream_kpt_crop = np.asarray(dump.array(f"{MODE}.kpt_crop")[index])
            upstream_score = np.asarray(dump.array(f"{MODE}.score")[index])
            upstream_score_src = np.asarray(dump.array(f"{MODE}.score_src")[index])
            upstream_kpt_src = np.asarray(dump.array(f"{MODE}.kpt_src")[index], dtype=np.float64)
            tally["score_src_equals_score"] += int(np.array_equal(upstream_score, upstream_score_src))
            bin_x_up, peak_x_up = simcc.simcc_peak(raw_x)
            bin_y_up, peak_y_up = simcc.simcc_peak(raw_y)
            tally["score_from_y"] += int(np.count_nonzero(peak_x_up > peak_y_up))
            tally["score_from_x"] += int(np.count_nonzero(~(peak_x_up > peak_y_up)))
            margin = np.stack([c.peak_margin(raw_x, "simcc"), c.peak_margin(raw_y, "simcc")], axis=-1)
            bins_up = np.stack([bin_x_up, bin_y_up], axis=-1)
            arrays["bins_upstream"][index] = bins_up
            arrays["margin_upstream"][index] = margin
            for axis, values in (("x", raw_x), ("y", raw_y)):
                for keypoint in np.flatnonzero(ties(values)):
                    lists["ties_upstream"].append({**ref, "keypoint": int(keypoint), "axis": axis,
                                                   "bin_upstream": int(bins_up[keypoint, 0 if axis == "x" else 1])})

            # Decode-only check: the reference decode of the upstream decode input.
            kpt_crop_d, score_d = c.decode_simcc(raw_x[None], raw_y[None], target_hw, spec, refs)
            differ = int(np.count_nonzero(kpt_crop_d[0].astype(np.float32) != upstream_kpt_crop.astype(np.float32)))
            differ += int(np.count_nonzero(np.asarray(score_d[0]).astype(np.float32)
                                           != upstream_score.astype(np.float32)))
            tally["decode_only_values"] += int(kpt_crop_d[0].size + score_d[0].size)
            tally["decode_only_values_differ"] += differ
            bump("decode_only_crop_px", np.max(np.abs(kpt_crop_d[0] - upstream_kpt_crop.astype(np.float64))))
            bump("decode_only_score", np.max(np.abs(np.asarray(score_d[0], np.float64)
                                                    - upstream_score.astype(np.float64))))
            source_d = c.unproject_points(kpt_crop_d[0], upstream_geometry, target_hw, spec.inverse, refs)
            bump("decode_only_source_px", np.max(c.point_distances(upstream_kpt_src, source_d)))
            if differ:
                lists["decode_only_differs"].append({**ref, "values_differ": differ})

            # Host decode (reference file of part 3) and unprojection: reference_crop path.
            kpt_crop_ref, score_ref = c.decode_simcc(outputs_ref[0], outputs_ref[1], target_hw, spec, refs)
            score_ref = np.asarray(score_ref)[0]
            bin_x_ref, _ = simcc.simcc_peak(outputs_ref[0])
            bin_y_ref, _ = simcc.simcc_peak(outputs_ref[1])
            bins_ref = np.stack([bin_x_ref[0], bin_y_ref[0]], axis=-1)
            kpt_src_ref = c.unproject_points(kpt_crop_ref[0], geometry, target_hw, spec.inverse, refs)
            for axis, values in (("x", outputs_ref[0][0]), ("y", outputs_ref[1][0])):
                for keypoint in np.flatnonzero(ties(values)):
                    lists["ties_host_ref"].append({**ref, "keypoint": int(keypoint), "axis": axis})
            arrays["score_ref"][index] = score_ref
            arrays["bins_ref"][index] = bins_ref
            arrays["kpt_src_ref"][index] = kpt_src_ref

            # Gate 3: the score.
            score_difference = np.abs(score_ref.astype(np.float64) - upstream_score.astype(np.float64))
            tally["gate3_keypoints"] += keypoints
            bump("score_ref_max_abs", score_difference.max())
            bump("score_ref_minus_E", (score_difference - error).max())
            for keypoint in np.flatnonzero(score_difference > error):
                lists["gate3_violations"].append({**ref, "keypoint": int(keypoint),
                                                  "score_difference": float(score_difference[keypoint]), "E": error})

            # Gate 4: the argmax bins before the -1 rule.
            strong = margin > 2.0 * error
            changed = bins_ref != bins_up
            tally["gate4_rows"] += int(bins_up.size)
            tally["gate4_rows_margin_above_2E"] += int(strong.sum())
            tally["gate4_bin_changes"] += int(changed.sum())
            tally["gate4_bin_changes_x"] += int(changed[:, 0].sum())
            tally["gate4_bin_changes_y"] += int(changed[:, 1].sum())
            for keypoint, axis in zip(*np.nonzero(changed)):
                item = {**ref, "keypoint": int(keypoint), "axis": "xy"[axis],
                        "bin_upstream": int(bins_up[keypoint, axis]), "bin_host": int(bins_ref[keypoint, axis]),
                        "margin_upstream": float(margin[keypoint, axis]),
                        "E": error, "margin_above_2E": bool(strong[keypoint, axis])}
                lists["gate4_bin_changes"].append(item)
                if strong[keypoint, axis]:
                    lists["gate4_violations"].append(item)

            # Gate 5: keypoints with equal bins after the -1 rule, in source-image pixels.
            final_up = simcc.mark_low_score(bins_up, upstream_score)
            final_ref = simcc.mark_low_score(bins_ref, score_ref)
            equal_final = np.all(final_up == final_ref, axis=-1)
            distance_ref = c.point_distances(upstream_kpt_src, kpt_src_ref)
            arrays["dist_ref_px"][index] = distance_ref
            tally["gate5_keypoints"] += int(equal_final.sum())
            if equal_final.any():
                bump("gate5_max_px", distance_ref[equal_final].max())
            for keypoint in np.flatnonzero(equal_final & (distance_ref > GATE_PX)):
                lists["gate5_violations"].append({**ref, "keypoint": int(keypoint),
                                                  "distance_px": float(distance_ref[keypoint])})

            # Gate 6: the -1 rule.
            low_up = upstream_score <= 0
            low_ref = score_ref <= 0
            exempt = np.abs(upstream_score.astype(np.float64)) <= error
            for keypoint in np.flatnonzero(low_up):
                item = {**ref, "keypoint": int(keypoint), "keypoint_name": names[keypoint],
                        "score_upstream": float(upstream_score[keypoint]), "score_host": float(score_ref[keypoint]),
                        "E": error, "host_score_le_0": bool(low_ref[keypoint]),
                        "exempt_abs_score_le_E": bool(exempt[keypoint]),
                        "bins_upstream_before_rule": [int(value) for value in bins_up[keypoint]],
                        "kpt_crop_upstream": [float(value) for value in upstream_kpt_crop[keypoint]],
                        "kpt_crop_host": [float(value) for value in kpt_crop_ref[0][keypoint]],
                        "distance_px": float(distance_ref[keypoint])}
                lists["gate6_upstream_low_score"].append(item)
                if not low_ref[keypoint] and not exempt[keypoint]:
                    lists["gate6_violations"].append({**item, "why": "host score > 0"})
                elif low_ref[keypoint] and distance_ref[keypoint] > GATE_PX:
                    lists["gate6_violations"].append({**item, "why": "location fails gate 5"})
            for keypoint in np.flatnonzero(low_ref & ~low_up):
                lists["gate6_reverse"].append({**ref, "keypoint": int(keypoint),
                                               "score_upstream": float(upstream_score[keypoint]),
                                               "score_host": float(score_ref[keypoint]), "E": error})

            # The host_warp path (the full sidecar path on this host): numbers only, and gate 7.
            kpt_crop_host, score_host = c.decode_simcc(outputs_host[0], outputs_host[1], target_hw, spec, refs)
            score_host = np.asarray(score_host)[0]
            bin_x_host, _ = simcc.simcc_peak(outputs_host[0])
            bin_y_host, _ = simcc.simcc_peak(outputs_host[1])
            kpt_src_host = c.unproject_points(kpt_crop_host[0], geometry, target_hw, spec.inverse, refs)
            distance_host = c.point_distances(upstream_kpt_src, kpt_src_host)
            arrays["score_host"][index] = score_host
            arrays["bins_host"][index] = np.stack([bin_x_host[0], bin_y_host[0]], axis=-1)
            arrays["kpt_src_host"][index] = kpt_src_host
            arrays["dist_host_px"][index] = distance_host
            bump("score_host_max_abs",
                 np.max(np.abs(score_host.astype(np.float64) - upstream_score.astype(np.float64))))
            tally["host_bin_changes"] += int(np.count_nonzero(arrays["bins_host"][index] != bins_up))
            tally["host_low_score_flips"] += int(np.count_nonzero((score_host <= 0) != low_up))

            # Context: the legacy score and the raw mean on the same host outputs.
            kpt_crop_legacy, score_legacy = c.decode_simcc(outputs_ref[0], outputs_ref[1], target_hw, spec_legacy,
                                                           refs)
            kpt_crop_raw_mean, score_raw_mean = c.decode_simcc(outputs_ref[0], outputs_ref[1], target_hw,
                                                               spec_raw_mean, refs)
            arrays["score_legacy"][index] = np.asarray(score_legacy)[0]
            arrays["score_raw_mean"][index] = np.asarray(score_raw_mean)[0]
            arrays["kpt_src_legacy"][index] = c.unproject_points(kpt_crop_legacy[0], geometry, target_hw,
                                                                 spec.inverse, refs)
            arrays["kpt_src_raw_mean"][index] = c.unproject_points(kpt_crop_raw_mean[0], geometry, target_hw,
                                                                   spec.inverse, refs)

            # Final outputs: OKS of the GT persons (host against upstream).
            area = float(job_person.get("area") or 0.0)
            if not job_person["synthetic"] and sigmas is not None and area > 0:
                oks_rows["ref_all"].append(c.oks(upstream_kpt_src, kpt_src_ref, area, sigmas, mask_all))
                oks_rows["ref_body"].append(c.oks(upstream_kpt_src, kpt_src_ref, area, sigmas, mask_body))
                oks_rows["host_all"].append(c.oks(upstream_kpt_src, kpt_src_host, area, sigmas, mask_all))
                oks_rows["host_body"].append(c.oks(upstream_kpt_src, kpt_src_host, area, sigmas, mask_body))
            if index % 500 == 0 or index == count - 1:
                c.log(f"analyze {family.family} {size}: person {index + 1} of {count}")
    seconds = round(time.perf_counter() - started, 1)

    for name, values in arrays.items():
        np.save(folder / f"{name}.npy", values)
    gt_rows = [index for index in range(count) if not dump.job["persons"][index]["synthetic"]]
    upstream_kpt_src_all = np.asarray(dump.array(f"{MODE}.kpt_src")[:count], dtype=np.float64)
    upstream_score_all = np.asarray(dump.array(f"{MODE}.score")[:count])
    persons_used = dump.persons[:count]
    job_used = dump.job["persons"][:count]
    coco_files = {
        "upstream": (upstream_kpt_src_all, upstream_score_all),
        "host_reference_crop": (arrays["kpt_src_ref"], arrays["score_ref"]),
        "host_warp": (arrays["kpt_src_host"], arrays["score_host"]),
        "context_legacy_softmax_mean": (arrays["kpt_src_legacy"], arrays["score_legacy"]),
        "context_raw_mean": (arrays["kpt_src_raw_mean"], arrays["score_raw_mean"]),
    }
    coco_record = {}
    for label, (points, scores) in coco_files.items():
        results = c.coco_results(persons_used, job_used, points, scores, family)
        path = folder / f"coco_results_{label}.json"
        c.write_json(path, results)
        coco_record[label] = {"file": relative(path, out), "sha256": c.sha256_file(path), "instances": len(results)}

    images = Counter(int(person["image_id"]) for person in job_used)
    confident = upstream_score_all[gt_rows] > CONFIDENT
    upstream_low = int(np.count_nonzero(upstream_score_all <= 0))
    classes = Counter(cls for person in job_used for cls in person.get("classes", []))
    result = {
        "format": RESULT_FORMAT,
        "created_utc": c.utc_now(),
        "proposal": PROPOSAL,
        "family": family.family,
        "size": size,
        "input_hw": list(target_hw),
        "bins_xy": [int(dump.meta["arrays"][f"{MODE}.raw_x"]["shape"][-1]),
                    int(dump.meta["arrays"][f"{MODE}.raw_y"]["shape"][-1])],
        "keypoints": keypoints,
        "upstream_mode": MODE,
        "spec": asdict(spec),
        "gates": gates,
        "inputs": {
            "dump": {"folder": f"runs/{run_dir.name}", "dump_json_sha256": c.sha256_file(dump.upstream / "dump.json"),
                     "job_json_sha256": c.sha256_file(run_dir / "job.json"),
                     "worker": dump.meta.get("worker"), "worker_sha256": dump.meta.get("worker_sha256"),
                     "box_rule": dump.job["box_rule"], "device": dump.job["device"], "save": dump.job["save"],
                     "boxset": dump.job["boxset"], "run_json": c.read_json(run_dir / "run.json")},
            "config": dump.meta["config"]["path"], "config_sha256": dump.meta["config"]["sha256"],
            "checkpoint": dump.meta["checkpoint"]["path"], "checkpoint_sha256": dump.meta["checkpoint"]["sha256"],
            "onnx": run.onnx_label, "onnx_sha256": onnx_sha, "onnx_recorded_sha256": run.onnx_sha256,
            "image_cache_index_sha256": c.sha256_file(cache.index_path),
            "images_checked_against_job_sha256": count - len(lists["image_differs"]),
            "references": c.references_record(refs),
            "run_notes": run.notes,
        },
        "environment": {"host": c.host_record(), "session": session, "upstream": dump.meta["environment"],
                        "upstream_source": {key: dump.meta["upstream_source"].get(key) for key in (
                            "repo", "commit", "installed_version", "installed_files_equal_clone", "tracked_changes")},
                        "dataset_meta_check": dump.meta["dataset_meta"].get("config_test_metainfo")},
        "dump_self_checks": dump.meta.get("self_checks"),
        "dump_wrapper": dump.meta.get("wrapper"),
        "upstream_arrays": {"input": "SHA-256 only" if input_digests else "array",
                            "crop": "SHA-256 only" if crop_digests else "array"},
        "script": script_record(),
        "seconds": seconds,
        "persons": {"total": count, "gt": len(gt_rows), "synthetic": count - len(gt_rows)},
        "row_count": {"images": len(images), "boxes": count, "host_poses": count, "upstream_poses":
                      int(np.asarray(dump.array(f"{MODE}.score")[:count]).shape[0]),
                      "images_with_equal_counts": len(images),
                      "note": "one pose for each box on both sides (top-down)"},
        "geometry": {"persons_equal": count - len(lists["geometry_differs"]),
                     "matrix_max_abs": maxima["matrix_max_abs"],
                     "differs": capped(lists["geometry_differs"])},
        "step4_preprocessed_input": {
            "reference_crop": {"crops_equal_upstream": tally["crop_reference_equal"],
                               "crop_max_abs": maxima["crop_reference_max_abs"],
                               "tensor_zero": tally["tensor_ref_zero"],
                               "tensor_max_abs": float(arrays["tensor_ref_max_abs"].max()),
                               "tensor_equal_bitwise": count - len(lists["tensor_ref_not_upstream"])},
            "host_warp": {"crops_equal_upstream": tally["crop_host_equal"],
                          "crop_max_abs": maxima["crop_host_max_abs"],
                          "crop_pixels_differ_max": maxima["crop_host_pixels_differ"],
                          "crop_pixels": int(target_hw[0] * target_hw[1]),
                          "tensor_zero": tally["tensor_host_zero"],
                          "tensor_max_abs": float(arrays["tensor_host_max_abs"].max()),
                          "tensor_p99_over_crops": float(np.percentile(arrays["tensor_host_max_abs"], 99)),
                          "cause": "OpenCV warpAffine: host OpenCV {} against container OpenCV {} on the same M; the "
                                   "container reference crop (same arithmetic, container OpenCV) equals the upstream "
                                   "crop in {} of {} crops".format(c.host_record()["opencv"],
                                                              dump.meta["environment"].get("opencv"),
                                                              tally["crop_reference_equal"], count),
                          "examples": capped(host_warp_crops[:20])},
        },
        "step3_export_error": {
            "definition": GATES["gates"]["2"]["evaluation"],
            "E": c.summarize(arrays["E"].tolist()),
            "E_x_max": float(arrays["E_x"].max()), "E_y_max": float(arrays["E_y"].max()),
        },
        "decode_only": {"values": tally["decode_only_values"], "values_differ": tally["decode_only_values_differ"],
                        "crop_px_max_abs": maxima["decode_only_crop_px"], "score_max_abs": maxima["decode_only_score"],
                        "source_px_max": maxima["decode_only_source_px"],
                        "score_src_equals_score": tally["score_src_equals_score"],
                        "differs": capped(lists["decode_only_differs"])},
        "gate1": {"crops": count, "violations": len(lists["gate1_violations"]),
                  "list": capped(lists["gate1_violations"])},
        "gate3": {"keypoints": tally["gate3_keypoints"], "violations": len(lists["gate3_violations"]),
                  "score_max_abs": maxima["score_ref_max_abs"],
                  "max_score_difference_minus_E": maxima["score_ref_minus_E"],
                  "list": capped(lists["gate3_violations"])},
        "gate4": {"rows": tally["gate4_rows"], "rows_margin_above_2E": tally["gate4_rows_margin_above_2E"],
                  "violations": len(lists["gate4_violations"]), "bin_changes": tally["gate4_bin_changes"],
                  "bin_changes_x": tally["gate4_bin_changes_x"], "bin_changes_y": tally["gate4_bin_changes_y"],
                  "violation_list": capped(lists["gate4_violations"]),
                  "bin_change_list": capped(lists["gate4_bin_changes"])},
        "gate5": {"keypoints_equal_bins": tally["gate5_keypoints"], "violations": len(lists["gate5_violations"]),
                  "max_px": maxima.get("gate5_max_px"), "list": capped(lists["gate5_violations"])},
        "gate6": {"upstream_low_score": len(lists["gate6_upstream_low_score"]),
                  "violations": len(lists["gate6_violations"]), "list": lists["gate6_upstream_low_score"],
                  "violation_list": lists["gate6_violations"],
                  "reverse_host_low_upstream_positive": lists["gate6_reverse"]},
        "final_outputs": {
            "reference_crop": {"all_points_gt_px": c.summarize(arrays["dist_ref_px"][gt_rows].ravel().tolist()),
                               "confident_points_gt_px":
                                   c.summarize(arrays["dist_ref_px"][gt_rows][confident].tolist()),
                               "score_max_abs": maxima["score_ref_max_abs"],
                               "oks_all_points_gt": c.summarize(oks_rows["ref_all"]),
                               "oks_body_gt": c.summarize(oks_rows["ref_body"])},
            "host_warp": {"all_points_gt_px": c.summarize(arrays["dist_host_px"][gt_rows].ravel().tolist()),
                          "confident_points_gt_px": c.summarize(arrays["dist_host_px"][gt_rows][confident].tolist()),
                          "score_max_abs": maxima["score_host_max_abs"], "bin_changes": tally["host_bin_changes"],
                          "low_score_flips": tally["host_low_score_flips"],
                          "oks_all_points_gt": c.summarize(oks_rows["host_all"]),
                          "oks_body_gt": c.summarize(oks_rows["host_body"])},
            "oks_note": "OKS of the host keypoints against the upstream keypoints (sigmas of the upstream dataset "
                        "metainfo, GT area); all points leave out the points without a sigma",
        },
        "branches": {
            "score_from_x": tally["score_from_x"], "score_from_y": tally["score_from_y"],
            "upstream_low_score_keypoints": upstream_low,
            "argmax_ties_upstream_rows": len(lists["ties_upstream"]),
            "argmax_ties_upstream": lists["ties_upstream"][:LIST_CAP],
            "argmax_ties_host_reference_crop_rows": len(lists["ties_host_ref"]),
            "argmax_ties_host_reference_crop": lists["ties_host_ref"][:LIST_CAP],
            "box_classes": dict(sorted(classes.items())),
            "input_size": f"{target_hw[0]}x{target_hw[1]}",
        },
        "coco_results": coco_record,
        "arrays": {name: f"runs/{folder.name}/{name}.npy" for name in arrays},
    }
    c.write_json(folder / "result.json", result)
    c.log(f"analyze {family.family} {size}: gate1 {result['gate1']['violations']}, gate3 "
          f"{result['gate3']['violations']}, gate4 {result['gate4']['violations']}, gate5 "
          f"{result['gate5']['violations']}, gate6 {result['gate6']['violations']}; E max "
          f"{result['step3_export_error']['E'].get('max')}; {seconds} s")
    return result


# ---------------------------------------------------------------------------
# ap
# ---------------------------------------------------------------------------


def command_ap(args: argparse.Namespace) -> dict[str, Any]:
    out = results_folder(args.out)
    gates = gates_record(out)
    names = sorted(path.relative_to(out).as_posix() for path in (out / "runs").glob("*/coco_results_*.json"))
    if not names:
        raise SystemExit("no COCO results files: run analyze first")
    coco_root = Path(args.coco_root).resolve()
    annotation_dir = coco_root / "annotations"
    boxset = c.load_boxset(Path(args.boxset)) if args.boxset else None
    expected = None
    if boxset is not None:
        expected = boxset["sources"]["coco"]["sha256"]
    job = {"format": AP_JOB_FORMAT, "created_utc": c.utc_now(), "annotation": c.COCO_ANN_NAME,
           "expected_annotation_sha256": expected, "results": names, "gates": gates}
    c.write_json(out / "ap_job.json", job)
    mounts = [(c.REPO, "/repo", True), (annotation_dir, "/coco_ann", True), (out, "/job", False)]
    worker = "/repo/" + AP_WORKER.relative_to(c.REPO).as_posix()
    command = c.docker_command(c.MMPOSE_IMAGE, mounts, worker, ["--job", "/job/ap_job.json", "--out", "/job/ap.json"],
                               gpus=False)
    result = c.run_container(command, out / "ap_worker.log")
    if result["exit_code"] != 0:
        raise SystemExit(f"the AP worker failed (exit {result['exit_code']}):\n" + "\n".join(result["tail"]))
    record = c.read_json(out / "ap.json")
    record["docker_run"] = ("docker run --rm --pull never --network none --shm-size 2g --entrypoint python3 -w /tmp "
                            "-v <repo>:/repo:ro -v <coco annotations>:/coco_ann:ro -v <results>:/job "
                            f"{c.MMPOSE_IMAGE} -I -u -B /repo/{AP_WORKER.relative_to(c.REPO).as_posix()} "
                            "--job /job/ap_job.json --out /job/ap.json")
    record["image"] = c.image_record(c.MMPOSE_IMAGE)
    record["seconds_container"] = result["seconds"]
    c.write_json(out / "ap.json", record)
    return record


# ---------------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------------


def command_summary(args: argparse.Namespace) -> dict[str, Any]:
    out = results_folder(args.out)
    gates = gates_record(out)
    ap = c.read_json(out / "ap.json") if (out / "ap.json").is_file() else None
    runs = {}
    overall = True
    missing = []
    for family, size in PLANNED_RUNS:
        path = out / "runs" / f"{family}-{size}" / "result.json"
        if not path.is_file():
            missing.append(f"{family}-{size}")
            overall = False
            continue
        result = c.read_json(path)
        entry: dict[str, Any] = {"result_json_sha256": c.sha256_file(path), "persons": result["persons"],
                                 "input_hw": result["input_hw"], "bins_xy": result["bins_xy"]}
        checks = {
            "gate1": result["gate1"]["violations"] == 0,
            "gate3": result["gate3"]["violations"] == 0,
            "gate4": result["gate4"]["violations"] == 0,
            "gate5": result["gate5"]["violations"] == 0,
            "gate6": result["gate6"]["violations"] == 0,
            "decode_only": result["decode_only"]["values_differ"] == 0
            and result["decode_only"]["source_px_max"] <= GATE_PX,
            "row_count": result["row_count"]["host_poses"] == result["row_count"]["upstream_poses"]
            == result["row_count"]["boxes"],
        }
        entry["E"] = result["step3_export_error"]["E"]
        entry["step4"] = result["step4_preprocessed_input"]
        entry["step4"]["host_warp"] = {key: value for key, value in entry["step4"]["host_warp"].items()
                                       if key != "examples"}
        entry["decode_only"] = {key: value for key, value in result["decode_only"].items() if key != "differs"}
        entry["geometry"] = {key: value for key, value in result["geometry"].items() if key != "differs"}
        entry["gate3"] = {key: value for key, value in result["gate3"].items() if key != "list"}
        entry["gate4"] = {key: value for key, value in result["gate4"].items()
                          if key not in ("violation_list", "bin_change_list")}
        entry["gate4"]["bin_changes_margin_le_2E"] = [
            {key: item[key] for key in ("person_id", "image_id", "keypoint", "axis", "bin_upstream", "bin_host",
                                        "margin_upstream", "E")} for item in result["gate4"]["bin_change_list"]][:40]
        entry["gate5"] = {key: value for key, value in result["gate5"].items() if key != "list"}
        entry["gate6"] = {"upstream_low_score": result["gate6"]["upstream_low_score"],
                          "violations": result["gate6"]["violations"],
                          "keypoints": [{key: item[key] for key in GATE6_KEYS} for item in result["gate6"]["list"]],
                          "reverse": result["gate6"]["reverse_host_low_upstream_positive"]}
        entry["final_outputs"] = result["final_outputs"]
        entry["row_count"] = result["row_count"]
        entry["branches"] = {key: value for key, value in result["branches"].items()
                             if key not in ("argmax_ties_upstream", "argmax_ties_host_reference_crop", "box_classes")}
        entry["branches"]["argmax_ties_upstream"] = [
            {key: item[key] for key in ("person_id", "image_id", "keypoint", "axis")}
            for item in result["branches"]["argmax_ties_upstream"]][:40]
        entry["branches"]["wide_box_persons"] = result["branches"]["box_classes"].get("wide_box", 0)
        entry["branches"]["tall_box_persons"] = result["branches"]["box_classes"].get("tall_box", 0)
        if ap is None:
            checks["gate7"] = False
            entry["gate7"] = "to run (no ap.json)"
        else:
            def ap_of(label: str) -> dict[str, float] | None:
                key = f"runs/{family}-{size}/coco_results_{label}.json"
                item = ap["results"].get(key)
                return None if item is None else {"ap": item["pycocotools"]["ap"], "ar": item["pycocotools"]["ar"],
                                                  "ap_xtcocotools": item["xtcocotools"]["ap"],
                                                  "instances": item["instances"], "images": item["images"],
                                                  "sha256": item["sha256"]}

            values = {label: ap_of(label) for label in ("upstream", "host_reference_crop", "host_warp",
                                                         "context_legacy_softmax_mean", "context_raw_mean")}
            upstream_ap = values["upstream"]["ap"] if values["upstream"] else None
            gate7 = {}
            passed = True
            for label in ("host_reference_crop", "host_warp"):
                if upstream_ap is None or values[label] is None:
                    passed = False
                    gate7[label] = "missing"
                    continue
                delta = values[label]["ap"] - upstream_ap
                gate7[label] = {"delta_ap": delta, "pass": abs(delta) <= GATE_AP}
                passed = passed and abs(delta) <= GATE_AP
            checks["gate7"] = passed
            entry["gate7"] = {"ap": values, "deltas": gate7, "gate": GATE_AP}
        entry["checks"] = checks
        entry["pass"] = all(checks.values())
        overall = overall and entry["pass"]
        runs[f"{family}-{size}"] = entry
    summary = {
        "format": "simcc-score-rule-summary-1",
        "created_utc": c.utc_now(),
        "proposal": PROPOSAL,
        "gates": gates,
        "ap": None if ap is None else {"file": "ap.json", "sha256": c.sha256_file(out / "ap.json"),
                                       "environment": ap["environment"], "method": ap["method"],
                                       "annotation_sha256": ap["annotation_sha256"], "image": ap.get("image")},
        "script": script_record(),
        "missing_runs": missing,
        "result": "pass" if overall and not missing else ("fail" if not missing else "to run"),
        "runs": runs,
    }
    c.write_json(out / "summary.json", summary)
    c.log(f"summary: {summary['result']}; " + ", ".join(f"{key} {'pass' if value['pass'] else 'fail'}"
                                                        for key, value in runs.items()))
    return summary


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    gates = sub.add_parser("gates", help="write the gates of part 5 before the run")
    gates.add_argument("--out", required=True, help="results folder (outside the repository)")
    gates.add_argument("--force", action="store_true")

    dump = sub.add_parser("dump", help="the harness dump of part 5 (noflip, standard, cpu), fixed thread count")
    dump.add_argument("--family", required=True, choices=sorted(c.FAMILIES))
    dump.add_argument("--size", required=True)
    dump.add_argument("--set", required=True, help="the box set file (pose_parity_boxes.py --set full)")
    dump.add_argument("--threads", type=int, default=6, help="OMP_NUM_THREADS and MKL_NUM_THREADS in the container")
    dump.add_argument("--label", default="full-noflip")
    dump.add_argument("--tmpfs", default="10g", help="size bound of the tmpfs for the worker output")
    dump.add_argument("--limit", type=int, default=None)
    dump.add_argument("--persons", type=lambda text: [item for item in text.split(",") if item], default=None)
    dump.add_argument("--device", choices=("cpu", "cuda"), default="cpu",
                      help="cuda: torch on the GPU with NVIDIA_TF32_OVERRIDE=0 (FP32 math), with the GPU lock")
    dump.add_argument("--work", default=None)
    dump.add_argument("--interim", default=None)
    dump.add_argument("--weights", default=None)
    dump.add_argument("--gpu-lock", default=None)
    dump.add_argument("--coco-root", default=str(c.COCO_ROOT_DEFAULT))

    analyze = sub.add_parser("analyze", help="the host side and gates 1 to 6 for one dump")
    analyze.add_argument("--out", required=True)
    analyze.add_argument("--run", required=True, help="the dump folder (pose_parity.py dump)")
    analyze.add_argument("--provider", choices=("cuda", "cpu"), default="cuda")
    analyze.add_argument("--limit", type=int, default=None, help="only the first N persons (a test run)")
    analyze.add_argument("--interim", default=None)
    analyze.add_argument("--weights", default=None)
    analyze.add_argument("--gpu-lock", default=None)
    analyze.add_argument("--coco-root", default=str(c.COCO_ROOT_DEFAULT))

    ap = sub.add_parser("ap", help="gate 7: body OKS AP of the COCO results files (container, CPU)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--coco-root", default=str(c.COCO_ROOT_DEFAULT))
    ap.add_argument("--boxset", default=None, help="the box set file (gives the expected annotation SHA-256)")

    summary = sub.add_parser("summary", help="all gates over all runs")
    summary.add_argument("--out", required=True)

    args = parser.parse_args()
    if args.command == "gates":
        command_gates(args)
    elif args.command == "dump":
        command_dump(args)
    elif args.command == "analyze":
        command_analyze(args)
    elif args.command == "ap":
        command_ap(args)
    elif args.command == "summary":
        command_summary(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
