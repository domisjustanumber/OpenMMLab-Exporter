"""Parity of the change proposal pose-decode-flip-test (part 5): the flip test of a top-down pose decode.

This file uses ASD-STE100 Simplified Technical English.

The proposal is ``plans/sidecar-proposal-pose-decode-flip-test.md`` (new section ``post.pose.flip_test``).
Its reference file is ``plans/sidecar-reference-post_pose_flip_test.py``. This script is thin: the
top-down pose parity harness (``pose_parity_common.py``) gives the box set, the family table, the image
cache, the GPU lock, the sidecar path on the host and the comparison helpers. The container worker
``pose_decode_flip_test_parity_worker.py`` runs the harness worker of each upstream unchanged and adds
the flip-test captures (the model input of each pass) and the COCO keypoint AP (pycocotools).

The gates are in ``GATES``. The subcommand ``gates`` writes them to ``<results>/gates.json`` one time,
before the first measurement. The other subcommands record the SHA-256 of that file.

Subcommands (run from the repository root with ``uv run python``):

- ``gates``: write ``<results>/gates.json`` (write-once).
- ``dump``: the upstream dump of one family and size (container, CPU), with the flip-test captures.
- ``evaluate``: the host side of one or more dumps on the host GPU (one hold of the GPU lock for all runs,
  one ONNX Runtime CUDA session for each run): the checks without ONNX, the export error, the host sidecar
  path of each variant and the gates that need no AP. ``--checks-only`` writes only the checks without
  ONNX (no GPU, no lock).
- ``score``: the body OKS AP of the COCO result files of one or more evaluations (container, CPU).
- ``run``: ``dump``, ``evaluate`` and ``score`` for one family, size and image set.
- ``merge``: join the chunk dumps (``dump --chunk i/n``) of one family, size and set into one run folder.
- ``report``: the gate verdicts of all evaluations in ``<results>/results.json``.

The scratch folders come from options or from environment variables (the script holds no host path):
``--results`` or ``POSE_FLIP_PARITY_RESULTS`` (results; dumps go to ``<results>/work``), and the harness
variables ``POSE_PARITY_INTERIM``, ``POSE_PARITY_WEIGHTS`` and ``POSE_PARITY_GPU_LOCK``.

usage::

    uv run python notes/decisions/scripts/pose_decode_flip_test_parity.py gates
    uv run python notes/decisions/scripts/pose_decode_flip_test_parity.py run --family rtmpose-halpe26 --size m-256
    uv run python notes/decisions/scripts/pose_decode_flip_test_parity.py run --family <family> --size <size> --set full
    uv run python notes/decisions/scripts/pose_decode_flip_test_parity.py report
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import subprocess
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pose_parity_common as common  # noqa: E402

SLUG = "pose-decode-flip-test"
PROPOSAL = "plans/sidecar-proposal-pose-decode-flip-test.md"
ENV_RESULTS = "POSE_FLIP_PARITY_RESULTS"
GATES_FORMAT = "pose-decode-flip-test-gates-1"

PART5_FAMILIES = {
    "rtmpose-halpe26": "m-256",
    "dwpose-wholebody133-ubody": "m",
    "vitposepp-wholebody133": "s",
    "vitpose-coco25": "s",
}
"""The four families that part 5 names, with the size of the gated run (part 1 measured these sizes)."""

EXTRA_FAMILIES = {"rtmw-wholebody133": "m"}
"""A family that part 5 does not name (header and part 7 name it). Same gates; recorded, not decisive."""

LOW_SCORE = 0.2
"""Part 5 gate (4): keypoints with an upstream score of 0.2 or less are not in the per-point gate."""

AP_GATE = 0.005
"""Part 5 gate (5): the largest allowed body OKS AP difference (OpenMMLab-Exporter D5, fp32 gate)."""

PRECISION_SOURCE_PX = 1e-3
"""Gate G10: the precision of the upstream final keypoints (float32 storage), in source px. The per-point
comparisons of G2 and G3 map it to crop px for each crop (``T / crop size``) and allow it on each axis."""

GATES: dict[str, Any] = {
    "format": GATES_FORMAT,
    "proposal": PROPOSAL + " (part 5)",
    "guide": "skellytracker specs/exporter-guide/sidecars/workflow/parity.md, step 1",
    "sidecar_path": [
        "The target sidecar of each family under the five pose proposals. The reference files of the "
        "proposals replace the missing spec features (loaded by path, SHA-256 recorded):",
        "pre.resize.affine_person_crop: crop_policy.arithmetic direct (mmpose 1.x) or pixel_std_200 (ViTAE), "
        "expand_ratio 1.25, the closed-form Inverse (affine-crop-arithmetic reference file).",
        "pre.normalize: imagenet_rgb. host_f32 is onnx_runtime.preprocess.make_normalizer; vitae_order_f32 is "
        "(p / 255 - mean) / std in float32. Both conform to the reference value r of normalize-arithmetic 2.3.",
        "post.pose.flip_test: the reference file of this proposal (flip_test). flip_pairs are the name pairs of "
        "the upstream metainfo. shift_heatmap is true for vitposepp-wholebody133 and vitpose-coco25.",
        "post.pose.decode.simcc: the simcc-score-rule reference file (min score, -1 rule). "
        "post.pose.decode.heatmap: the heatmap-decode-refinement reference file (quarter_offset, -1 rule); "
        "that proposal depends on this one.",
        "ONNX: the interim fp32 batch-1 exports of 2026-10-25; the old-id RTMW export of 2026-10-21 for the "
        "extra family. ONNX Runtime CUDA execution provider, TF32 on (D14).",
    ],
    "upstream": [
        "mmpose v1.3.2 mmpose.apis.inference_topdown in domscott/openmmlab-exporter:df-dcab32049439, CPU, "
        "one float32 xyxy box for each call: mode flip (test_cfg flip_test=True, the config value) and mode "
        "noflip (flip_test=False).",
        "ViTAE-Transformer/ViTPose c050ed2 (mmpose 0.24.0) inference_top_down_pose_model in "
        "vitae-keycheck:scratch, CPU, one float64 xywh box for each call, modes flip and noflip.",
        "Box rule f32_xyxy (the harness default): every side gets the float32 values of the source box.",
    ],
    "image_sets": [
        "CPU set: notes/decisions/scripts/pose_parity_boxes.json (318 persons: 300 GT persons in 278 COCO "
        "val2017 images and 18 synthetic boxes). It holds the persons that part 5 names: 448609 (image 311394, "
        "border crop), 521392 (173830, portrait box), 188312 (80932, wide box), 2203726 and 2203727 (413552, "
        "crowded). The dump keeps every array (save all). Gates G2 to G12 use this set.",
        "Full set: pose_parity_boxes.py --set full (6352 non-crowd GT persons with keypoints in 2346 images and "
        "the same 18 synthetic boxes). The dump keeps the keypoints, the scores and the crops (save crops). "
        "Gate G5 also uses this set.",
    ],
    "variants": {
        "P": "Primary. The sidecar path with the causes of other sections removed. mmpose 1.x families: the "
             "crop of the reference arithmetic made with the OpenCV of the container (crop source "
             "container-reference) and host_f32 (bit-equal to the mmengine data preprocessor). ViTAE families: "
             "the host warp (host and container OpenCV are both 5.0.0) and vitae_order_f32.",
        "S": "Secondary. The sidecar path with the host warp and host_f32 for all families.",
        "N": "Control. As P with the flip test off. Against the upstream mode noflip (positive control) and "
             "against the upstream mode flip (negative control: it measures the gap of part 1).",
        "C": "Information. The current spec text of the other sections (current_f64 crop, inverse of M, legacy "
             "SimCC score or legacy heatmap peak) with the flip test of part 3, against the upstream mode flip. "
             "Not gated.",
    },
    "gates": [
        {"id": "G1", "quantity": "unit of the per-point differences",
         "rule": "Crop pixels. The script maps the upstream and the host keypoints from source pixels to crop "
                 "pixels with the upstream geometry of the crop: crop = (source - center + 0.5 * scale) * "
                 "input_size / scale, for each axis (mmpose v1.3.2: input_center and input_scale in pixels; "
                 "ViTAE: center and scale * 200). The per-point gates apply on each axis, because one SimCC bin "
                 "and one heatmap cell are units of one axis. The Euclidean distance is recorded too.",
         "source": "part 5 gate (1)"},
        {"id": "G2", "quantity": "keypoints, SimCC families",
         "rule": "rtmpose-halpe26 m-256 and dwpose-wholebody133-ubody m (and the extra rtmw-wholebody133 m): "
                 "for each keypoint with an upstream score above 0.2, on each axis, |host - upstream| <= E_axis "
                 "+ 1 / simcc_split_ratio crop px. simcc_split_ratio comes from the codec of the dump config "
                 "(2.0 gives 0.5 crop px). E_axis: see G3a.",
         "source": "part 5 gate (2); skellytracker specs/sidecar/post/pose-decode-simcc.md:57"},
        {"id": "G3", "quantity": "keypoints, heatmap families",
         "rule": "vitposepp-wholebody133 s and vitpose-coco25 s: for each keypoint with an upstream score above "
                 "0.2, on each axis, |host - upstream| <= E_axis + one heatmap cell (input_width / heatmap_width "
                 "and input_height / heatmap_height from the dump config; 192 / 48 = 256 / 64 = 4 crop px).",
         "source": "part 5 gate (3)"},
        {"id": "G3a", "quantity": "the Export error term of G2 and G3",
         "rule": "Part 5 adds the Export error row to a pixel tolerance, but the export error of parity step 3 "
                 "is in output units. The script thus gives the export error of each keypoint in crop px: the "
                 "ONNX file, in the same ONNX Runtime session as the host path, runs the upstream input tensor "
                 "(pass 1) and its width-reversed copy (pass 2). The reference flip test and the reference decode "
                 "give keypoints in crop px. E_axis = |that keypoint - the upstream decoded keypoint| on each "
                 "axis: the keypoint change that the export error alone causes. E in output units (the largest "
                 "absolute output difference of each crop over both passes) is recorded for each crop.",
         "source": "parity.md step 5 (the error above the export error comes from the sidecar path); the "
                   "reading of the parity agent, set before the run"},
        {"id": "G4", "quantity": "low-score keypoints",
         "rule": "Keypoints with an upstream score of 0.2 or less are not in G2 and G3. The script counts them and "
                 "records their largest difference.",
         "source": "part 5 gate (4)"},
        {"id": "G5", "quantity": "body OKS AP",
         "rule": "|AP_host - AP_upstream| <= 0.005, the host path against the upstream mode flip, GT boxes. Body "
                 "points: the 17 COCO points with the COCO sigmas (vitpose-coco25: the 17 COCO points of the 25, "
                 "without neck and hip). pycocotools COCOeval (iouType keypoints) in the exporter image. "
                 "Instance score: the mean of the body keypoint scores above 0.2 (box score 1). Synthetic boxes "
                 "are left out. CPU set: the GT holds only its 300 persons. Full set: the unchanged "
                 "person_keypoints_val2017.json. Both sets must pass.",
         "source": "part 5 gate (5); OpenMMLab-Exporter D5"},
        {"id": "G6", "quantity": "row count for each image",
         "rule": "For each image, the host path and the upstream give the same number of poses: one pose for "
                 "each box. Exact.",
         "source": "part 5 row 'Row count for each image' (one pose for each box on both sides)"},
        {"id": "G7", "quantity": "flip-back and average, no ONNX",
         "rule": "For each crop (mode flip), the reference flip_back_simcc or flip_back_heatmap (with the "
                 "shift_heatmap of the family) of the upstream pass-2 outputs equals the upstream flip-back "
                 "output (mmpose flip_vectors; ViTAE inference_model: flip_back, then the shift), and the "
                 "reference flip_average of the upstream pass-1 outputs and that flip-back equals the upstream "
                 "decode input. Exact (0).",
         "source": "part 2.3 (in float32, in this order); the flip-back reorders and reverses the same float32 "
                   "values, and the average is (a + b) * 0.5 on both sides (mmpose v1.3.2 rtmcc_head.py:207-208, "
                   "rtmw_head.py:241-242; ViTAE c050ed2 top_down.py:187-188)"},
        {"id": "G8", "quantity": "mirror input",
         "rule": "The upstream pass-2 model input equals flip_input of the upstream pass-1 input (forward pre-hook "
                 "on the backbone). The host flip_input of the host tensor equals the upstream pass-2 input for "
                 "each crop whose host tensor equals the upstream tensor. Exact (0).",
         "source": "part 5 row 'Preprocessed input' (expect 0 for the mirror input: a reversal of an array)"},
        {"id": "G9", "quantity": "flip permutation",
         "rule": "The reference flip_permutation of the name pairs of the upstream metainfo equals the upstream "
                 "flip indices (mmpose: dataset_meta flip_indices and the flip_indices of each data sample; "
                 "ViTAE: DatasetInfo flip_index), and each ViTAE flip pair (a, b) gives perm[a] = b and "
                 "perm[b] = a. Exact.",
         "source": "part 2.2 and 2.3 (perm from flip_pairs)"},
        {"id": "G10", "quantity": "decode of the averaged outputs, no ONNX",
         "rule": "The reference decode of the upstream decode input (mode flip), with the upstream geometry, "
                 "gives the upstream keypoints: crop px difference 0, score difference 0, source px difference "
                 "at most 1e-3 px (float32 storage of the upstream final keypoints).",
         "source": "part 2.3 (decode out with pose.decode.method; the scores come from the averaged outputs); "
                   "the 1e-3 px bound of heatmap-decode-refinement part 5 gate (3)"},
        {"id": "G11", "quantity": "keypoint scores",
         "rule": "For each crop whose host tensor equals the upstream tensor, for each keypoint: "
                 "|score_host - score_upstream| <= E of the crop (output units, same session) + one float32 "
                 "ulp of the upstream score (the rounding of the average).",
         "source": "the score is a maximum, or the smaller of two maxima, of the averaged outputs; these "
                   "functions and the average change by at most the largest change of their inputs (the bound "
                   "of heatmap-decode-refinement part 5 gate (4))"},
        {"id": "G12", "quantity": "preprocessed input (parity step 4)",
         "rule": "Host tensor against the upstream tensor: the maximum absolute difference for each crop. "
                 "Expect 0. Variant P removes the causes outside the flip test (the OpenCV version of the host "
                 "warp for mmpose 1.x; the float32 order of the ViTAE normalization). Variant S records their "
                 "maximum and cause. Recorded, not a pass or fail gate of this proposal.",
         "source": "parity.md step 4"},
    ],
    "decision_rule": [
        "pass: for each of the four part 5 families, on variant P, G2 or G3, G5 (both sets), G6, G7, G8, G9, G10 "
        "and G11 pass; G5 (both sets) also passes on variant S; and the positive control (variant N against the "
        "upstream mode noflip) passes G2 or G3 (without the flip-test terms) and G5. G4 and G12 are recorded.",
        "fail: a gate of this list fails. The cause is found and recorded. No gate is made larger after the run.",
        "The extra family rtmw-wholebody133 uses the same gates. Its result is recorded. It does not change the "
        "result of part 5.",
    ],
}


WORKER = common.SCRIPTS / "pose_decode_flip_test_parity_worker.py"
WORKER_CONTAINER = "/repo/notes/decisions/scripts/pose_decode_flip_test_parity_worker.py"
FULL_SET_FILE = "pose-parity-full.json"
COCO_ANN_DEFAULT = common.COCO_ROOT_DEFAULT / "annotations" / common.COCO_ANN_NAME
EVAL_DIR = "flip_parity"
EVAL_FORMAT = "pose-decode-flip-test-evaluation-1"
RESULTS_FORMAT = "pose-decode-flip-test-results-1"
VARIANTS_CPU = ("P", "S", "N", "C")
VARIANTS_FULL = ("P", "S", "N")
EXAMPLES = 40
"""The largest number of listed gate failures for each comparison."""


# ---------------------------------------------------------------------------
# Folders, gates and records
# ---------------------------------------------------------------------------


def results_folder(value: str | None) -> Path:
    folder = common.folder_from(value, ENV_RESULTS, "--results")
    common.check_outside_repo(folder, "--results")
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def command_gates(args: argparse.Namespace) -> None:
    folder = results_folder(args.results)
    path = folder / "gates.json"
    if path.exists():
        raise SystemExit(f"{path.name} exists: the gates are written one time, before the first measurement")
    payload = copy.deepcopy(GATES)
    payload["created_utc"] = common.utc_now()
    payload["script"] = {"path": Path(__file__).resolve().relative_to(common.REPO).as_posix(),
                         "sha256": common.sha256_file(Path(__file__))}
    payload["repo"] = {"commit": common.git("rev-parse", "HEAD"), "branch": common.git("rev-parse", "--abbrev-ref",
                                                                                          "HEAD")}
    payload["references"] = common.references_record(common.load_references())
    payload["proposal_sha256"] = common.sha256_file(common.REPO / PROPOSAL)
    common.write_json(path, payload)
    common.log(f"gates written: {path.name} ({payload['created_utc']})")


def gates_record(folder: Path) -> dict[str, Any]:
    """The record of ``gates.json``. Stop when the file is missing or when a gate differs from ``GATES``."""
    path = folder / "gates.json"
    if not path.is_file():
        raise SystemExit("run the subcommand gates first: the gates are set before the first measurement")
    data = common.read_json(path)
    if {key: data.get(key) for key in GATES} != json.loads(json.dumps(GATES)):
        raise SystemExit("gates.json differs from GATES of this script: a gate changed after the first measurement")
    return {"file": "gates.json", "sha256": common.sha256_file(path), "created_utc": data["created_utc"]}


def repo_record() -> dict[str, Any]:
    return common.repo_record([Path(__file__).resolve(), WORKER])


def work_folder(results: Path) -> Path:
    work = results / "work"
    work.mkdir(parents=True, exist_ok=True)
    return work


def run_name(run_dir: Path) -> str:
    return Path(run_dir).resolve().name


def boxset_path(name: str, work: Path) -> Path:
    """``cpu``: the recorded set. ``full``: the large set in ``<work>/boxsets`` (built when missing)."""
    if name == "cpu":
        return common.BOXSET_CPU
    if name == "full":
        path = work / "boxsets" / FULL_SET_FILE
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            common.log("building the full box set")
            subprocess.run([sys.executable, str(common.SCRIPTS / "pose_parity_boxes.py"), "--set", "full", "--out",
                            str(path)], check=True)
        return path
    raise SystemExit("--set must be cpu or full")


def placeholder_command(command: list[str], mounts: list[tuple[Path, str, bool]]) -> str:
    """The docker command with placeholders in place of the host paths."""
    replace_map = {f"{Path(host).resolve()}:{container}" + (":ro" if ro else ""):
                   f"<{container.strip('/')}>:{container}" + (":ro" if ro else "") for host, container, ro in mounts}
    return " ".join(replace_map.get(part, part) for part in command)


def check_onnx(run: common.RunSpec) -> dict[str, Any]:
    actual = common.sha256_file(run.onnx_path)
    if run.onnx_sha256 and actual != run.onnx_sha256:
        raise SystemExit(f"{run.onnx_label}: SHA-256 {actual} is not the recorded {run.onnx_sha256}")
    return {"onnx": run.onnx_label, "sha256": actual, "recorded_sha256": run.onnx_sha256}


def runspec_for(dump: common.Dump, args: argparse.Namespace) -> common.RunSpec:
    interim = common.folder_from(getattr(args, "interim", None), common.ENV_INTERIM, "--interim", required=False)
    weights = common.folder_from(getattr(args, "weights", None), common.ENV_WEIGHTS, "--weights", required=False)
    return common.resolve_run(dump.job["family"], dump.job["size_key"], interim, weights)


# ---------------------------------------------------------------------------
# dump
# ---------------------------------------------------------------------------


def command_dump(args: argparse.Namespace) -> Path:
    results = results_folder(args.results)
    gates = gates_record(results)
    work = work_folder(results)
    interim = common.folder_from(args.interim, common.ENV_INTERIM, "--interim", required=False)
    weights = common.folder_from(args.weights, common.ENV_WEIGHTS, "--weights", required=False)
    run = common.resolve_run(args.family, args.size, interim, weights)
    path = boxset_path(args.set, work)
    boxset = common.load_boxset(path)
    persons = common.select_persons(boxset, limit=args.limit, person_ids=args.persons)
    chunk = parse_chunk(args.chunk)
    if chunk is not None:
        index, count = chunk
        size = -(-len(persons) // count)
        persons = persons[index * size:(index + 1) * size]
    if not persons:
        raise SystemExit("no person selected")
    cache = common.ImageCache(work, args.coco_root)
    images = cache.ensure({int(person["image_id"]): person["file_name"] for person in persons})
    save = args.save or ("all" if args.set == "cpu" else "crops")
    try:
        shown = path.resolve().relative_to(common.REPO).as_posix()
    except ValueError:
        shown = "<work>/boxsets/" + path.name
    boxset_record = {"file": shown, "sha256": common.sha256_file(path), "set": boxset.get("set"),
                     "selection": {"limit": args.limit, "persons": args.persons, "synthetic": True,
                                   "chunk": args.chunk}}
    job = common.build_job(run, persons, images, box_rule="f32_xyxy", device=args.device, modes=args.modes,
                           save="minimal" if save == "crops" else save, decode_check=True, sweep=False,
                           boxset_record=boxset_record)
    job["save"] = save
    for job_person, person in zip(job["persons"], persons):
        job_person["area"] = float(person.get("area") or 0.0)
        job_person["num_keypoints"] = int(person.get("num_keypoints") or 0)
        job_person["classes"] = list(person.get("classes", []))
        job_person["window_outside"] = list((person.get("facts") or {}).get("window_outside", []))
    job["flip_test_parity"] = {"proposal": PROPOSAL, "gates": gates, "set": args.set}
    label = args.label or (args.set if chunk is None else f"{args.set}-c{chunk[0]}of{chunk[1]}")
    folder = common.run_folder(work, run, label)
    common.log(f"dump {run.key}: {len(persons)} persons, set {args.set}, save {save}, device {args.device}, "
               f"modes {args.modes}, folder runs/{folder.name}")
    lock = common.folder_from(args.gpu_lock, common.ENV_GPU_LOCK, "--gpu-lock", required=False)
    run_extension_dump(run, job, folder, coco_root=args.coco_root, work=work, threads=args.threads, gpu_lock=lock)
    return folder


def with_threads(command: list[str], threads: int) -> list[str]:
    """Add the CPU thread limit of the container (torch OpenMP threads, passive wait).

    Other CPU containers can run at the same time. Many active OpenMP threads on a full CPU make each
    forward pass very slow, so the worker uses a small number of threads that sleep when they wait.
    """
    index = command.index("-v")
    extra = ["-e", f"OMP_NUM_THREADS={threads}", "-e", f"MKL_NUM_THREADS={threads}", "-e", "OMP_WAIT_POLICY=PASSIVE"]
    return command[:index] + extra + command[index:]


def run_extension_dump(run: common.RunSpec, job: dict[str, Any], folder: Path, *, coco_root: Path,
                       work: Path, threads: int, gpu_lock: Path | None) -> dict[str, Any]:
    """Write the job and run the flip-test worker. Return the dump record.

    The device ``cuda`` (mmpose 1.x only) gives the container the GPU and holds the GPU lock for the whole
    container run. The device ``cpu`` needs no lock.
    """
    folder.mkdir(parents=True, exist_ok=True)
    common.write_json(folder / "job.json", job)
    upstream = folder / "upstream"
    upstream.mkdir(parents=True, exist_ok=True)
    mounts: list[tuple[Path, str, bool]] = [(common.REPO, "/repo", True), (work / "images", "/images", True),
                                            (folder, "/job", False)]
    if run.weights_dir is not None:
        mounts.append((run.weights_dir, "/weights", True))
    if run.cfg_dir is not None:
        mounts.append((run.cfg_dir, "/cfg", True))
    if job.get("coco_images"):
        mounts.append((Path(coco_root) / "images" / "val2017", "/coco", True))
    gpus = job["device"] == "cuda"
    command = with_threads(common.docker_command(run.family.image, mounts, WORKER_CONTAINER,
                                                 ["dump", "--job", "/job/job.json", "--out", "/job/upstream"],
                                                 gpus=gpus), threads)
    with common.gpu_lock(gpu_lock) if gpus else contextlib.nullcontext():
        result = common.run_container(command, upstream / "worker.log")
    if result["exit_code"] != 0:
        raise SystemExit(f"the worker failed (exit {result['exit_code']}):\n" + "\n".join(result["tail"]))
    dump = common.read_json(upstream / "dump.json")
    common.write_json(folder / "run.json", {
        "created_utc": common.utc_now(),
        "docker_run": placeholder_command(command, mounts),
        "image": common.image_record(run.family.image),
        "seconds": result["seconds"],
        "repo": repo_record(),
        "run": run.record(),
    })
    return dump


def parse_chunk(text: str | None) -> tuple[int, int] | None:
    """``i/n``: the chunk ``i`` (from 0) of ``n`` equal parts of the selected persons, in the order of the set."""
    if not text:
        return None
    index, count = (int(value) for value in text.split("/"))
    if not 0 <= index < count:
        raise SystemExit("--chunk must be i/n with 0 <= i < n")
    return index, count


def command_merge(args: argparse.Namespace) -> Path:
    """Join the chunk dumps of one family, size and set into one run folder (the person order of the set)."""
    from numpy.lib.format import open_memmap

    results = results_folder(args.results)
    gates = gates_record(results)
    work = work_folder(results)
    interim = common.folder_from(args.interim, common.ENV_INTERIM, "--interim", required=False)
    weights = common.folder_from(args.weights, common.ENV_WEIGHTS, "--weights", required=False)
    run = common.resolve_run(args.family, args.size, interim, weights)
    folders = [common.run_folder(work, run, f"{args.set}-c{index}of{args.chunks}") for index in range(args.chunks)]
    target = common.run_folder(work, run, args.label or args.set)
    if target.exists():
        raise SystemExit(f"runs/{target.name} exists")
    jobs = [common.read_json(folder / "job.json") for folder in folders]
    dumps = [common.read_json(folder / "upstream" / "dump.json") for folder in folders]
    for key in ("family", "size_key", "config_sha256", "checkpoint_sha256", "modes", "save", "box_rule"):
        if len({json.dumps(job.get(key)) for job in jobs}) != 1:
            raise SystemExit(f"the chunk jobs differ in {key}")
    if len({job["boxset"]["sha256"] for job in jobs}) != 1:
        raise SystemExit("the chunk jobs use other box sets")
    if len({json.dumps(sorted(dump["arrays"])) for dump in dumps}) != 1:
        raise SystemExit("the chunk dumps have other arrays")
    job = copy.deepcopy(jobs[0])
    job["persons"] = []
    meta = copy.deepcopy(dumps[0])
    meta["persons"] = []
    for chunk_job, chunk_dump in zip(jobs, dumps):
        for job_person, dump_person in zip(chunk_job["persons"], chunk_dump["persons"]):
            if job_person["person_id"] != dump_person["person_id"]:
                raise SystemExit("a chunk dump has another person order than its job")
            index = len(job["persons"])
            job["persons"].append(dict(job_person, index=index))
            meta["persons"].append(dict(dump_person, index=index))
    job["boxset"]["selection"]["chunk"] = None
    job["devices"] = sorted({chunk_job["device"] for chunk_job in jobs})
    job["merged_chunks"] = [{"folder": folder.name, "job_sha256": common.sha256_file(folder / "job.json"),
                             "persons": len(chunk_job["persons"]), "device": chunk_job["device"]}
                            for folder, chunk_job in zip(folders, jobs)]
    (target / "upstream" / "arrays").mkdir(parents=True)
    common.write_json(target / "job.json", job)
    total = len(job["persons"])
    for name, record in dumps[0]["arrays"].items():
        parts = [np.load(folder / "upstream" / dump["arrays"][name]["file"], mmap_mode="r")
                 for folder, dump in zip(folders, dumps)]
        merged = open_memmap(target / "upstream" / record["file"], mode="w+", dtype=parts[0].dtype,
                             shape=(total,) + tuple(parts[0].shape[1:]))
        start = 0
        for part in parts:
            merged[start:start + len(part)] = part
            start += len(part)
        merged.flush()
        del merged
        meta["arrays"][name] = dict(record, shape=[total] + list(parts[0].shape[1:]))
    checks = [dump.get("self_checks") or {} for dump in dumps]

    def summed(key: str, field: str) -> int:
        return sum(int((item.get(key) or {}).get(field) or 0) for item in checks)

    def largest(key: str, field: str) -> Any:
        values = [(item.get(key) or {}).get(field) for item in checks if (item.get(key) or {}).get(field) is not None]
        return max(values) if values else None

    flips = [check.get("noflip_pass_equals_flip_pass_one_max_abs") for check in checks]
    meta["self_checks"] = {
        "noflip_pass_equals_flip_pass_one_max_abs": max([v for v in flips if v is not None], default=None),
        "reference_crop": {"equal": summed("reference_crop", "equal"), "persons": summed("reference_crop", "persons"),
                           "max_abs": largest("reference_crop", "max_abs"),
                           "matrix_max_abs": largest("reference_crop", "matrix_max_abs")},
        "decode_check": {"equal": summed("decode_check", "equal"), "persons": summed("decode_check", "persons")},
    }
    if any("xywh2cs_equal_for_all" in check for check in checks):
        meta["self_checks"]["xywh2cs_equal_for_all"] = all(check.get("xywh2cs_equal_for_all") for check in checks)
    extensions = [dump.get("flip_test_extension") or {} for dump in dumps]
    extension = copy.deepcopy(extensions[0])
    extension["mode_counts"] = {mode: sum(item["mode_counts"].get(mode, 0) for item in extensions)
                                for mode in extensions[0]["mode_counts"]}
    mirrors = [item["mirror_input"] for item in extensions]
    extension["mirror_input"] = dict(mirrors[0], crops=sum(item["crops"] for item in mirrors),
                                     equal=sum(item["equal"] for item in mirrors),
                                     max_abs=max([item["max_abs"] for item in mirrors if item["max_abs"] is not None],
                                                 default=None))
    extension["pass1_equals_input"] = {"calls": sum(item["pass1_equals_input"]["calls"] for item in extensions),
                                       "equal": sum(item["pass1_equals_input"]["equal"] for item in extensions)}
    extension["vectors_all_equal"] = all(item["vectors_all_equal"] for item in extensions)
    offsets = np.cumsum([0] + [len(chunk_job["persons"]) for chunk_job in jobs])
    extension["per_call"] = [dict(call, index=int(call["index"] + offset)) for item, offset in zip(extensions, offsets)
                             for call in item["per_call"]]
    meta["flip_test_extension"] = extension
    meta["seconds"] = round(sum(float(dump["seconds"]) for dump in dumps), 1)
    meta["job_sha256"] = common.sha256_file(target / "job.json")
    meta["environments"] = [dump["environment"] for dump in dumps]
    meta["merged_chunks"] = [{"folder": folder.name, "dump_sha256": common.sha256_file(folder / "upstream" /
                                                                                       "dump.json"),
                              "job_sha256": dump["job_sha256"], "seconds": dump["seconds"],
                              "worker_sha256": dump.get("worker_sha256"), "device": dump["environment"]["device"]}
                             for folder, dump in zip(folders, dumps)]
    common.write_json(target / "upstream" / "dump.json", meta)
    common.write_json(target / "run.json", {
        "created_utc": common.utc_now(), "merged_from": [common.read_json(folder / "run.json") for folder in folders],
        "gates": gates, "repo": repo_record(), "run": run.record()})
    common.log(f"merge: {len(folders)} chunks, {total} persons -> runs/{target.name}")
    return target


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------


def output_names(family: common.FamilyInfo) -> tuple[str, ...]:
    return ("x", "y") if family.decode == "simcc" else ("heatmap",)


def tolerance(dump: common.Dump, family: common.FamilyInfo, target_hw: tuple[int, int]) -> dict[str, Any]:
    """Gates G2 and G3: one SimCC bin or one heatmap cell in crop px, for each axis."""
    t_h, t_w = target_hw
    config = dump.meta["config"]
    if family.decode == "simcc":
        split = float(config["codec"]["simcc_split_ratio"])
        return {"gate": "G2", "x": 1.0 / split, "y": 1.0 / split, "simcc_split_ratio": split,
                "unit": "one SimCC bin (1 / simcc_split_ratio crop px)"}
    heat_w, heat_h = (int(value) for value in config["heatmap_size_wh"])
    return {"gate": "G3", "x": t_w / heat_w, "y": t_h / heat_h, "heatmap_size_wh": [heat_w, heat_h],
            "unit": "one heatmap cell (input size / heatmap size, crop px)"}


def upstream_crop_keypoints(dump: common.Dump, family: common.FamilyInfo, mode: str,
                            target_hw: tuple[int, int]) -> np.ndarray:
    """The upstream decoded keypoints in crop px (N, K, 2): SimCC kpt_crop; heatmap cells times the cell size."""
    if family.decode == "simcc":
        return np.asarray(dump.array(f"{mode}.kpt_crop"), dtype=np.float64)
    cells = np.asarray(dump.array(f"{mode}.cells"), dtype=np.float64)
    heat_w, heat_h = dump.meta["config"]["heatmap_size_wh"]
    return np.stack([cells[..., 0] * target_hw[1] / heat_w, cells[..., 1] * target_hw[0] / heat_h], axis=-1)


def to_crop_px(points_src: np.ndarray, geometry: dict[str, Any], target_hw: tuple[int, int]) -> np.ndarray:
    """Gate G1: source px to crop px with the upstream geometry, for each axis (float64)."""
    t_h, t_w = target_hw
    center = np.asarray(geometry["center"], dtype=np.float64)
    size = np.asarray([geometry["crop_w"], geometry["crop_h"]], dtype=np.float64)
    points = np.asarray(points_src, dtype=np.float64)
    return (points - center + 0.5 * size) * np.asarray([t_w, t_h], dtype=np.float64) / size


def decode_outputs(outputs: tuple[np.ndarray, ...], family: common.FamilyInfo, target_hw: tuple[int, int],
                   spec: common.SidecarSpec, refs: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    batch = tuple(np.asarray(item) for item in outputs)
    if family.decode == "simcc":
        return common.decode_simcc(batch[0], batch[1], target_hw, spec, refs)
    return common.decode_heatmap(batch[0], target_hw, spec, refs)


def stats(values: Any) -> dict[str, Any]:
    data = np.asarray(list(values) if not isinstance(values, np.ndarray) else values, dtype=np.float64).ravel()
    if data.size == 0:
        return {"count": 0}
    return {"count": int(data.size), "max": float(data.max()), "p99": float(np.percentile(data, 99)),
            "p95": float(np.percentile(data, 95)), "median": float(np.median(data)), "mean": float(data.mean())}


def variant_setup(variant: str, family: common.FamilyInfo) -> tuple[common.SidecarSpec, str]:
    """The sidecar spec and the crop source of a variant (``GATES['variants']``)."""
    proposed = common.proposed_spec(family)
    mmpose = family.upstream == "mmpose1"
    if variant == "P":
        return replace(proposed, normalize="host_f32" if mmpose else "vitae_order_f32"), (
            "container-reference" if mmpose else "host")
    if variant == "S":
        return replace(proposed, normalize="host_f32"), "host"
    if variant == "N":
        spec, source = variant_setup("P", family)
        return replace(spec, flip_test=False), source
    if variant == "C":
        return replace(common.current_spec(family), flip_test=True), "host"
    raise SystemExit(f"unknown variant {variant}")


# ---------------------------------------------------------------------------
# Checks without ONNX
# ---------------------------------------------------------------------------


def permutation_check(dump: common.Dump, refs: dict[str, Any]) -> tuple[list[int], dict[str, Any]]:
    """Gate G9. Return the reference permutation and the record."""
    names = dump.keypoint_names()
    pairs = dump.flip_pairs_named()
    perm = list(refs["flip"].module.flip_permutation(names, pairs))
    meta = dump.meta["dataset_meta"]
    indices = [int(value) for value in meta.get("flip_indices") or []]
    record: dict[str, Any] = {"keypoints": len(names), "name_pairs": len(pairs),
                              "paired_keypoints": int(sum(1 for i, j in enumerate(perm) if i != j)),
                              "self_partner_keypoints": [names[i] for i, j in enumerate(perm) if i == j],
                              "perm_equals_upstream_flip_indices": perm == indices}
    if dump.upstream_kind == "vitae":
        from_pairs = list(range(len(names)))
        for a, b in meta.get("flip_pairs") or []:
            from_pairs[int(a)] = int(b)
            from_pairs[int(b)] = int(a)
        record["perm_equals_vitae_flip_pairs"] = perm == from_pairs
        record["pass"] = record["perm_equals_upstream_flip_indices"] and record["perm_equals_vitae_flip_pairs"]
    else:
        sample = [person.get("flip_indices") for person in dump.persons]
        record["data_sample_flip_indices_equal"] = sum(1 for item in sample if [int(v) for v in item] == indices)
        record["data_samples"] = len(sample)
        record["pass"] = record["perm_equals_upstream_flip_indices"] and (
            record["data_sample_flip_indices_equal"] == len(sample))
    record["flip_pairs_named"] = pairs
    return perm, record


def flip_back_check(dump: common.Dump, family: common.FamilyInfo, perm: list[int],
                    refs: dict[str, Any]) -> dict[str, Any]:
    """Gate G7: the reference flip-back and average of the upstream pass outputs, against the upstream arrays."""
    flip = refs["flip"].module
    shift = bool(family.shift_heatmap) if family.decode == "heatmap" else False
    back_equal = average_equal = average_of_upstream_back_equal = 0
    back_max = average_max = 0.0
    counterfactual = []
    n = len(dump.persons)
    for index in range(n):
        raw = dump.outputs("flip", index, "raw")
        raw_flip = dump.outputs("flip", index, "raw_flip")
        back = dump.outputs("flip", index, "back")
        decode_in = dump.outputs("flip", index, "decode")
        if family.decode == "simcc":
            ref_back = flip.flip_back_simcc(raw_flip[0][None], raw_flip[1][None], perm)
        else:
            ref_back = (flip.flip_back_heatmap(raw_flip[0][None], perm, shift),)
            other = flip.flip_back_heatmap(raw_flip[0][None], perm, not shift)
            counterfactual.append(float(np.max(np.abs(other[0].astype(np.float64) - back[0].astype(np.float64)))))
        ref_average = tuple(flip.flip_average(a[None], b) for a, b in zip(raw, ref_back))
        average_upstream_back = tuple(flip.flip_average(a[None], b[None]) for a, b in zip(raw, back))
        equal_b = all(np.array_equal(r[0], u) and r.dtype == np.float32 for r, u in zip(ref_back, back))
        equal_a = all(np.array_equal(r[0], u) and r.dtype == np.float32 for r, u in zip(ref_average, decode_in))
        equal_u = all(np.array_equal(r[0], u) for r, u in zip(average_upstream_back, decode_in))
        back_equal += int(equal_b)
        average_equal += int(equal_a)
        average_of_upstream_back_equal += int(equal_u)
        back_max = max(back_max, max(float(np.max(np.abs(r[0].astype(np.float64) - u.astype(np.float64))))
                                     for r, u in zip(ref_back, back)))
        average_max = max(average_max, max(float(np.max(np.abs(r[0].astype(np.float64) - u.astype(np.float64))))
                                           for r, u in zip(ref_average, decode_in)))
    record = {"crops": n, "back_equal": back_equal, "back_max_abs": back_max, "average_equal": average_equal,
              "average_max_abs": average_max, "average_of_upstream_back_equal": average_of_upstream_back_equal,
              "shift_heatmap": shift if family.decode == "heatmap" else None,
              "pass": back_equal == n and average_equal == n}
    if counterfactual:
        record["other_shift_against_upstream_back_max_abs"] = stats(counterfactual)
        record["other_shift_note"] = ("flip_back_heatmap with the other shift_heatmap value against the upstream "
                                      "flip-back: not 0, so the shift branch runs on these crops")
    return record


def mirror_input_check(dump: common.Dump, refs: dict[str, Any]) -> dict[str, Any]:
    """Gate G8, upstream part: the worker record, and the host flip_input of the upstream input."""
    extension = dump.meta.get("flip_test_extension") or {}
    record: dict[str, Any] = {"worker": extension.get("mirror_input"), "pass1_equals_input":
                              extension.get("pass1_equals_input")}
    if dump.has("flip.input_pass2") and dump.has("input"):
        flip = refs["flip"].module
        inputs = dump.array("input")
        pass2 = dump.array("flip.input_pass2")
        equal = sum(1 for index in range(len(dump.persons))
                    if np.array_equal(flip.flip_input(np.asarray(inputs[index])[None])[0], np.asarray(pass2[index])))
        record["reference_flip_input_of_upstream_input_equal"] = equal
        record["crops"] = len(dump.persons)
    worker = record["worker"] or {}
    record["pass"] = bool(worker.get("crops") and worker.get("equal") == worker.get("crops")
                          and record.get("reference_flip_input_of_upstream_input_equal", worker.get("crops"))
                          == worker.get("crops"))
    return record


def image_set_record(dump: common.Dump, family: common.FamilyInfo) -> dict[str, Any]:
    """Parity step 2: the branches of the flip test that the persons of the set run."""
    persons = dump.job["persons"]
    named = {"448609": "border crop", "521392": "portrait box", "188312": "wide box", "2203726": "crowded",
             "2203727": "crowded"}
    present = {pid: reason for pid, reason in named.items() if any(str(p.get("annotation_id")) == pid
                                                                   for p in persons)}

    def count(name: str) -> int:
        return sum(1 for person in persons if name in person.get("classes", []))

    return {
        "persons": len(persons),
        "gt_persons": sum(1 for person in persons if not person["synthetic"]),
        "synthetic_boxes": sum(1 for person in persons if person["synthetic"]),
        "images": len({person["image_id"] for person in persons}),
        "part5_named_present": present,
        "branches": {
            "crop window outside the image (the mirror pass sees the zero border on the other side)":
                sum(1 for person in persons if person.get("window_outside")),
            "tall_box (portrait box: the w branch of the aspect fix)": count("tall_box"),
            "wide_box (box wider than 192:256: the h branch)": count("wide_box"),
            "crowded_overlap (IoU >= 0.5: left and right of near persons)": count("crowded_overlap"),
            "few_keypoints or small_person (flat peaks)": sum(1 for person in persons if {"few_keypoints",
                                                              "small_person"} & set(person.get("classes", []))),
        },
        "method": family.decode,
        "shift_heatmap": family.shift_heatmap if family.decode == "heatmap" else None,
    }


# ---------------------------------------------------------------------------
# ONNX parts
# ---------------------------------------------------------------------------


def export_error_path(dump: common.Dump, runner: common.OnnxRunner, family: common.FamilyInfo, perm: list[int],
                      refs: dict[str, Any], target_hw: tuple[int, int], spec: common.SidecarSpec) -> dict[str, Any]:
    """Parity step 3 and gate G3a: the upstream input tensors into the ONNX file, with the reference flip test.

    Returns E for each crop (output units; pass 1 and pass 2), the decoded keypoints and scores of the flip
    path and of pass 1 alone (crop px), and the SHA-256 of the decode inputs.
    """
    flip = refs["flip"].module
    shift = bool(family.shift_heatmap) if family.decode == "heatmap" else False
    inputs = dump.array("input")
    names = output_names(family)
    n = len(dump.persons)
    keypoints = len(dump.keypoint_names())
    result: dict[str, Any] = {"kpt_flip": np.zeros((n, keypoints, 2)), "score_flip": np.zeros((n, keypoints)),
                              "kpt_noflip": np.zeros((n, keypoints, 2)), "score_noflip": np.zeros((n, keypoints)),
                              "E": np.zeros(n), "E_pass1": np.zeros(n), "per_crop": [], "decode_sha256": [],
                              "pass1_sha256": []}
    rows = {"rows": 0, "rows_equal": 0}
    largest: dict[str, float] = {}
    for index in range(n):
        batch = np.ascontiguousarray(np.asarray(inputs[index])[None], dtype=np.float32)
        recorded: list[tuple[np.ndarray, ...]] = []

        def run(x: np.ndarray) -> Any:
            outputs = runner.run_outputs(x, family.decode)
            recorded.append(outputs)
            return outputs if family.decode == "simcc" else outputs[0]

        averaged = flip.flip_test(run, batch, family.decode, perm, shift)
        averaged = averaged if family.decode == "simcc" else (averaged,)
        pass1, pass2 = recorded
        record: dict[str, Any] = {"index": index, "person_id": dump.persons[index]["person_id"]}
        e_all = e_one = 0.0
        for label, onnx_outputs, upstream_outputs in (("pass1", pass1, dump.outputs("flip", index, "raw")),
                                                      ("pass2", pass2, dump.outputs("flip", index, "raw_flip"))):
            for name, reference, candidate in zip(names, upstream_outputs, onnx_outputs):
                value = float(np.max(np.abs(reference.astype(np.float64) - candidate[0].astype(np.float64))))
                record[f"{label}_{name}"] = value
                largest[f"{label}_{name}"] = max(largest.get(f"{label}_{name}", 0.0), value)
                e_all = max(e_all, value)
                if label == "pass1":
                    e_one = max(e_one, value)
        upstream_decode = dump.outputs("flip", index, "decode")
        record["decode_input_max_abs"] = max(float(np.max(np.abs(a.astype(np.float64) - b[0].astype(np.float64))))
                                             for a, b in zip(upstream_decode, averaged))
        for a, b in zip(upstream_decode, averaged):
            agreement = common.argmax_agreement(a, b[0], family.decode)
            rows["rows"] += agreement["rows"]
            rows["rows_equal"] += agreement["rows_equal"]
        record["E"] = e_all
        record["E_pass1"] = e_one
        kpt, score = decode_outputs(averaged, family, target_hw, spec, refs)
        kpt1, score1 = decode_outputs(pass1, family, target_hw, spec, refs)
        result["kpt_flip"][index] = kpt[0]
        result["score_flip"][index] = np.asarray(score)[0]
        result["kpt_noflip"][index] = kpt1[0]
        result["score_noflip"][index] = np.asarray(score1)[0]
        result["E"][index] = e_all
        result["E_pass1"][index] = e_one
        result["decode_sha256"].append([common.sha256_array(np.asarray(item)[0]) for item in averaged])
        result["pass1_sha256"].append([common.sha256_array(np.asarray(item)[0]) for item in pass1])
        result["per_crop"].append(record)
    result["summary"] = {
        "definition": "E of a crop: the largest absolute difference between the ONNX outputs on the upstream input "
                      "tensor and the upstream outputs of the same pass (pass 1; pass 2 on the width-reversed "
                      "tensor). Same ONNX Runtime session as the host path.",
        "E": stats(result["E"]), "E_pass1": stats(result["E_pass1"]), "largest_by_output": largest,
        "decode_input_argmax": rows,
        "decode_input_max_abs": stats([item["decode_input_max_abs"] for item in result["per_crop"]]),
    }
    return result


def run_variant(dump: common.Dump, runner: common.OnnxRunner, family: common.FamilyInfo, perm: list[int],
                refs: dict[str, Any], target_hw: tuple[int, int], cache: common.ImageCache, spec: common.SidecarSpec,
                crop_source: str) -> dict[str, Any]:
    """The host sidecar path of one variant for each person of the dump."""
    flip = refs["flip"].module
    crop_name = {"host": None, "container-reference": "crop_reference", "upstream": "crop"}[crop_source]
    if crop_name is not None and not dump.has(crop_name):
        raise SystemExit(f"the dump has no array {crop_name} for the crop source {crop_source}")
    n = len(dump.persons)
    keypoints = len(dump.keypoint_names())
    out: dict[str, Any] = {"kpt_src": np.zeros((n, keypoints, 2)), "kpt_crop": np.zeros((n, keypoints, 2)),
                           "score": np.zeros((n, keypoints)), "tensor_equal": np.zeros(n, dtype=bool),
                           "tensor_max_abs": np.full(n, np.nan), "crop_equal": np.zeros(n, dtype=bool),
                           "crop_max_abs": np.full(n, np.nan), "mirror_equal": np.zeros(n, dtype=bool),
                           "decode_sha256": [], "pass1_sha256": []}
    has_input = dump.has("input")
    has_pass2 = dump.has("flip.input_pass2")
    for index, job_person in enumerate(dump.job["persons"]):
        image = cache.load(job_person["image_id"])
        override = None if crop_name is None else dump.crop_bgr(index, crop_name)
        result = common.run_sidecar(image, job_person["host_xyxy"], target_hw, spec, family, refs, runner, perm,
                                    crop_override=override)
        out["kpt_src"][index] = result["kpt_src"]
        out["kpt_crop"][index] = result["kpt_crop"]
        out["score"][index] = result["score"]
        if dump.has("crop"):
            crop = common.compare_crops(dump.crop_bgr(index), result["crop"])
            out["crop_equal"][index] = crop["equal"]
            out["crop_max_abs"][index] = crop["max_abs"]
        if has_input:
            upstream_tensor = np.asarray(dump.array("input")[index])
            difference = np.abs(upstream_tensor.astype(np.float64) - result["tensor"].astype(np.float64))
            out["tensor_max_abs"][index] = float(difference.max())
            out["tensor_equal"][index] = not difference.any()
        if has_pass2 and spec.flip_test:
            mirror = flip.flip_input(result["tensor"][None])[0]
            out["mirror_equal"][index] = bool(np.array_equal(mirror, np.asarray(dump.array("flip.input_pass2")[index])))
        out["decode_sha256"].append([common.sha256_array(np.asarray(item)) for item in result["decode_input"]])
        out["pass1_sha256"].append([common.sha256_array(np.asarray(item)) for item in result["raw"]])
    return out


# ---------------------------------------------------------------------------
# Comparison of a variant with an upstream mode
# ---------------------------------------------------------------------------


def compare(dump: common.Dump, family: common.FamilyInfo, host: dict[str, Any], mode: str,
            target_hw: tuple[int, int], tol: dict[str, Any], e_axis: np.ndarray | None, e_crop: np.ndarray | None,
            sigmas: np.ndarray | None, mask_all: np.ndarray, mask_body: np.ndarray) -> dict[str, Any]:
    """Gates G1 to G4, G6 and G11 for one variant against one upstream mode."""
    names = dump.keypoint_names()
    persons = dump.job["persons"]
    up_src = np.asarray(dump.array(f"{mode}.kpt_src"), dtype=np.float64)
    up_score = np.asarray(dump.array(f"{mode}.score"), dtype=np.float64)
    n, keypoints = up_score.shape
    difference = np.zeros((n, keypoints, 2))
    margin = np.zeros((n, 1, 2))
    for index in range(n):
        geometry = dump.geometry(index)
        difference[index] = np.abs(to_crop_px(host["kpt_src"][index], geometry, target_hw)
                                   - to_crop_px(up_src[index], geometry, target_hw))
        margin[index, 0] = PRECISION_SOURCE_PX * np.asarray([target_hw[1] / geometry["crop_w"],
                                                             target_hw[0] / geometry["crop_h"]])
    euclid = np.sqrt(np.sum(difference * difference, axis=-1))
    confident = up_score > LOW_SCORE
    tol_xy = np.asarray([tol["x"], tol["y"]])
    strict_ok = np.all(difference <= tol_xy + margin, axis=-1)
    record: dict[str, Any] = {
        "mode": mode, "persons": int(n), "points": int(n * keypoints), "confident_points": int(confident.sum()),
        "confident_axis_max_crop_px": float(difference[confident].max()) if confident.any() else None,
        "confident_euclid_crop_px": stats(euclid[confident]),
        "confident_points_moved": int(np.count_nonzero(euclid[confident] > 1e-3)),
        "strict_without_E": {"rule": "on each axis, |host - upstream| <= tolerance (no export-error term), at the "
                                     "precision of G10",
                             "confident_failures": int(np.count_nonzero(confident & ~strict_ok))},
        "low_score_G4": {"points": int(np.count_nonzero(~confident)),
                         "axis_max_crop_px": float(difference[~confident].max()) if (~confident).any() else None,
                         "points_moved": int(np.count_nonzero(euclid[~confident] > 1e-3))},
    }
    if e_axis is not None:
        allowed = e_axis + tol_xy
        ok = np.all(difference <= allowed + margin, axis=-1)
        failures = confident & ~ok
        failures_zero_margin = confident & ~np.all(difference <= allowed, axis=-1)
        examples = []
        for index, keypoint in zip(*np.nonzero(failures)):
            examples.append({"person_id": persons[index]["person_id"], "image_id": persons[index]["image_id"],
                             "annotation_id": persons[index].get("annotation_id"), "keypoint": int(keypoint),
                             "name": names[keypoint], "upstream_score": float(up_score[index, keypoint]),
                             "d_crop_px": difference[index, keypoint].tolist(),
                             "E_axis_crop_px": e_axis[index, keypoint].tolist()})
            if len(examples) >= EXAMPLES:
                break
        record["gate"] = {"id": tol["gate"], "rule": "on each axis, |host - upstream| <= E_axis + tolerance, at the "
                                                     "precision of the upstream final keypoints (G10: 1e-3 source px, "
                                                     "mapped to crop px for each crop)",
                          "tolerance_crop_px": [tol["x"], tol["y"]],
                          "precision_crop_px_max": float(margin.max()), "confident_failures": int(failures.sum()),
                          "confident_failures_zero_margin": int(failures_zero_margin.sum()),
                          "examples": examples, "pass": bool(failures.sum() == 0)}
        record["E_axis_confident_crop_px"] = stats(np.max(e_axis, axis=-1)[confident])
        record["E_axis_confident_points_moved"] = int(np.count_nonzero(np.max(e_axis, axis=-1)[confident] > 1e-3))
        record["above_E_axis_confident_crop_px"] = float(np.max(difference - e_axis, axis=-1)[confident].max()) \
            if confident.any() else None
    score_difference = np.abs(host["score"] - up_score)
    record["score_max_abs"] = float(score_difference.max())
    if e_crop is not None:
        equal_rows = np.flatnonzero(host["tensor_equal"])
        ulp = np.spacing(np.abs(up_score.astype(np.float32))).astype(np.float64)
        bound = e_crop[:, None] + ulp
        failing = score_difference > bound
        record["score_gate_G11"] = {
            "crops_with_equal_tensor": int(equal_rows.size),
            "points_checked": int(equal_rows.size * keypoints),
            "failures": int(np.count_nonzero(failing[equal_rows])),
            "largest_ratio_to_E": float(np.max(score_difference[equal_rows] / np.maximum(e_crop[equal_rows, None],
                                                                                         1e-30)))
            if equal_rows.size else None,
            "pass": None if equal_rows.size == 0 else bool(not np.any(failing[equal_rows])),
        }
    gt_rows = [index for index, person in enumerate(persons) if not person["synthetic"]]
    if sigmas is not None:
        oks_all = []
        oks_body = []
        for index in gt_rows:
            area = float(persons[index].get("area") or 0.0)
            oks_all.append(common.oks(up_src[index], host["kpt_src"][index], area, sigmas, mask_all))
            oks_body.append(common.oks(up_src[index], host["kpt_src"][index], area, sigmas, mask_body))
        record["oks_against_upstream_all_points"] = stats([v for v in oks_all if v is not None])
        record["oks_against_upstream_all_points"]["min"] = float(np.min([v for v in oks_all if v is not None]))
        record["oks_against_upstream_body"] = stats([v for v in oks_body if v is not None])
        record["oks_against_upstream_body"]["min"] = float(np.min([v for v in oks_body if v is not None]))
    body = list(family.body_indices)
    body_euclid_src = np.sqrt(np.sum((host["kpt_src"][gt_rows][:, body] - up_src[gt_rows][:, body]) ** 2, axis=-1))
    record["body_points_source_px"] = stats(body_euclid_src)
    return record


def row_counts(dump: common.Dump, host_rows: int) -> dict[str, Any]:
    """Gate G6: one pose for each box on both sides, for each image."""
    boxes: dict[int, int] = {}
    for person in dump.job["persons"]:
        boxes[int(person["image_id"])] = boxes.get(int(person["image_id"]), 0) + 1
    upstream: dict[int, int] = {}
    for person in dump.persons:
        upstream[int(person["image_id"])] = upstream.get(int(person["image_id"]), 0) + 1
    order = [person["person_id"] for person in dump.persons] == [person["person_id"] for person in dump.job["persons"]]
    differ = [image for image in boxes if boxes[image] != upstream.get(image, 0)]
    return {"images": len(boxes), "boxes": sum(boxes.values()), "upstream_poses": len(dump.persons),
            "host_poses": host_rows, "images_with_other_count": len(differ), "person_order_equal": order,
            "pass": not differ and order and host_rows == len(dump.persons) == sum(boxes.values())}


def upstream_flip_effect(dump: common.Dump, family: common.FamilyInfo) -> dict[str, Any]:
    """The upstream keypoint change of the flip test (mode flip against mode noflip), GT persons, body points."""
    rows = [index for index, person in enumerate(dump.job["persons"]) if not person["synthetic"]]
    body = list(family.body_indices)
    flip = np.asarray(dump.array("flip.kpt_src"), dtype=np.float64)[rows][:, body]
    noflip = np.asarray(dump.array("noflip.kpt_src"), dtype=np.float64)[rows][:, body]
    return {"definition": "Euclidean distance in source px between the upstream keypoints of the modes flip and "
                          "noflip, GT persons, the 17 body points", "source_px": stats(np.sqrt(np.sum(
                              (flip - noflip) ** 2, axis=-1)))}


# ---------------------------------------------------------------------------
# evaluate
# ---------------------------------------------------------------------------


def command_evaluate(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Evaluate one or more dumps. The GPU parts of all runs share one hold of the GPU lock."""
    results = results_folder(args.results)
    gates = gates_record(results)
    contexts = [evaluate_prepare(Path(run).resolve(), args, gates) for run in args.run]
    if args.checks_only:
        for context in contexts:
            common.write_json(context["out"] / "checks.json", {
                "created_utc": common.utc_now(), "run": run_name(context["run_dir"]), "gates": gates,
                "checks": context["checks"], "repo": repo_record()})
            common.log(f"checks {run_name(context['run_dir'])}: written (no GPU part)")
        return []
    lock = common.folder_from(args.gpu_lock, common.ENV_GPU_LOCK, "--gpu-lock", required=False)
    with common.gpu_lock(lock):
        for context in contexts:
            evaluate_gpu(context)
    return [evaluate_finish(context) for context in contexts]


def evaluate_prepare(run_dir: Path, args: argparse.Namespace, gates: dict[str, Any]) -> dict[str, Any]:
    """The parts of an evaluation without ONNX (gates G7 to G10 and the image set)."""
    dump = common.Dump(run_dir)
    family = common.FAMILIES[dump.job["family"]]
    run = runspec_for(dump, args)
    onnx = check_onnx(run)
    refs = common.load_references()
    target_hw = tuple(int(value) for value in dump.job["run"]["input_hw"])
    names = dump.keypoint_names()
    sigmas = dump.sigmas()
    mask_all = common.sigma_mask(family, names)
    mask_body = common.body_mask(family, names)
    tol = tolerance(dump, family, target_hw)
    full_arrays = dump.has("input") and dump.has("flip.raw_flip" if family.decode == "heatmap" else "flip.raw_x_flip")
    variants = VARIANTS_CPU if full_arrays else VARIANTS_FULL
    cache = common.ImageCache(run_dir.parents[1], COCO_ROOT_FOR_CACHE)
    out = run_dir / EVAL_DIR
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    perm, g9 = permutation_check(dump, refs)
    proposed = variant_setup("P", family)[0]
    checks: dict[str, Any] = {"G9_permutation": g9, "image_set": image_set_record(dump, family),
                              "branches_flip": common.decode_branches(dump, "flip", "decode")["counts"]
                              if full_arrays else None,
                              "branches_noflip": common.decode_branches(dump, "noflip", "decode")["counts"]
                              if full_arrays else None}
    if full_arrays:
        checks["G7_flip_back"] = flip_back_check(dump, family, perm, refs)
        checks["G8_mirror_input_upstream"] = mirror_input_check(dump, refs)
        decode_flip = common.decode_only_check(dump, proposed, refs, "flip")
        decode_noflip = common.decode_only_check(dump, replace(proposed, flip_test=False), refs, "noflip")
        checks["G10_decode_only"] = {
            "flip": decode_flip, "noflip": decode_noflip,
            "pass": bool(decode_flip["crop_px_max_per_person"]["max"] == 0.0 and decode_flip["score_max_abs"] == 0.0
                         and decode_flip["source_px_max_per_person"]["max"] <= 1e-3)}
    checks["upstream_flip_effect"] = upstream_flip_effect(dump, family)
    checks["vectors_through_upstream_code"] = (dump.meta.get("flip_test_extension") or {}).get("vectors")
    return {"run_dir": run_dir, "gates": gates, "dump": dump, "family": family, "run": run, "onnx": onnx,
            "refs": refs, "target_hw": target_hw, "sigmas": sigmas, "mask_all": mask_all, "mask_body": mask_body,
            "tol": tol, "full_arrays": full_arrays, "variants": variants, "cache": cache, "out": out,
            "started": started, "perm": perm, "proposed": proposed, "checks": checks}


def evaluate_gpu(context: dict[str, Any]) -> None:
    """The ONNX parts of an evaluation (the caller holds the GPU lock): the export error path and the variants."""
    dump, family, refs, perm = context["dump"], context["family"], context["refs"], context["perm"]
    target_hw, cache, run_dir = context["target_hw"], context["cache"], context["run_dir"]
    started = time.perf_counter()
    runner = common.OnnxRunner(context["run"].onnx_path, "cuda")
    context["session"] = runner.record()
    context["epath"] = None
    if context["full_arrays"]:
        common.log(f"evaluate {run_name(run_dir)}: export error path")
        context["epath"] = export_error_path(dump, runner, family, perm, refs, target_hw, context["proposed"])
    hosts: dict[str, dict[str, Any]] = {}
    for variant in context["variants"]:
        spec, source = variant_setup(variant, family)
        common.log(f"evaluate {run_name(run_dir)}: variant {variant} ({spec.label()}, crop source {source})")
        hosts[variant] = run_variant(dump, runner, family, perm, refs, target_hw, cache, spec, source)
        hosts[variant]["spec"] = asdict(spec)
        hosts[variant]["crop_source"] = source
    context["hosts"] = hosts
    context["gpu_seconds"] = round(time.perf_counter() - started, 1)


def evaluate_finish(context: dict[str, Any]) -> dict[str, Any]:
    """The comparisons, the COCO results and ``evaluation.json`` of one run."""
    run_dir, gates, dump, family, run = (context[key] for key in ("run_dir", "gates", "dump", "family", "run"))
    onnx, refs, target_hw, sigmas = (context[key] for key in ("onnx", "refs", "target_hw", "sigmas"))
    mask_all, mask_body, tol, cache, out = (context[key] for key in ("mask_all", "mask_body", "tol", "cache", "out"))
    checks, epath, hosts, session = (context[key] for key in ("checks", "epath", "hosts", "session"))
    seconds = round(time.perf_counter() - context["started"], 1)

    e_flip = e_noflip = None
    if epath is not None:
        e_flip = np.abs(epath["kpt_flip"] - upstream_crop_keypoints(dump, family, "flip", target_hw))
        e_noflip = np.abs(epath["kpt_noflip"] - upstream_crop_keypoints(dump, family, "noflip", target_hw))
        np.save(out / "export_error_E.npy", epath["E"])
        np.save(out / "export_error_E_axis_flip.npy", e_flip)
        np.save(out / "export_error_E_axis_noflip.npy", e_noflip)

    comparisons: dict[str, Any] = {}
    variant_records: dict[str, Any] = {}
    for variant, host in hosts.items():
        flip_on = host["spec"]["flip_test"]
        modes = ["flip"] if flip_on else ["noflip", "flip"]
        for mode in modes:
            e_axis = (e_flip if mode == "flip" else e_noflip) if epath is not None else None
            e_crop = (epath["E"] if mode == "flip" else epath["E_pass1"]) if epath is not None else None
            if not flip_on and mode == "flip":
                e_crop = None
            comparisons[f"{variant}_vs_upstream_{mode}"] = compare(dump, family, host, mode, target_hw, tol, e_axis,
                                                                   e_crop, sigmas, mask_all, mask_body)
        record: dict[str, Any] = {"spec": host["spec"], "crop_source": host["crop_source"],
                                  "row_counts_G6": row_counts(dump, len(host["kpt_src"]))}
        if dump.has("crop"):
            record["crop_equal_upstream"] = int(host["crop_equal"].sum())
            record["crop_max_abs"] = float(np.nanmax(host["crop_max_abs"]))
        if dump.has("input"):
            record["tensor_equal_upstream_G12"] = int(host["tensor_equal"].sum())
            record["tensor_max_abs_G12"] = stats(host["tensor_max_abs"])
        if dump.has("flip.input_pass2") and flip_on:
            equal_rows = np.flatnonzero(host["tensor_equal"])
            record["G8_host_mirror"] = {"crops_with_equal_tensor": int(equal_rows.size),
                                        "mirror_equal": int(host["mirror_equal"][equal_rows].sum()),
                                        "mirror_equal_all_crops": int(host["mirror_equal"].sum()),
                                        "pass": None if equal_rows.size == 0 else bool(
                                            host["mirror_equal"][equal_rows].all())}
        if epath is not None:
            reference_sha = epath["decode_sha256"] if flip_on else epath["pass1_sha256"]
            same = sum(1 for index in range(len(reference_sha))
                       if host["tensor_equal"][index] and host["decode_sha256"][index] == reference_sha[index])
            record["decode_input_equals_export_error_path"] = {
                "crops_with_equal_tensor": int(host["tensor_equal"].sum()), "decode_input_equal": same,
                "note": "the host decode input against the decode input of the export-error path (same session, "
                        "the upstream tensor): equal when the host tensor equals the upstream tensor"}
        variant_records[variant] = record
        np.save(out / f"host_{variant}_kpt_src.npy", host["kpt_src"])
        np.save(out / f"host_{variant}_kpt_crop.npy", host["kpt_crop"])
        np.save(out / f"host_{variant}_score.npy", host["score"])

    coco_files = write_coco_results(dump, family, hosts, out)
    gt_ids = [int(person["annotation_id"]) for person in dump.job["persons"] if not person["synthetic"]]
    set_name = dump.job.get("flip_test_parity", {}).get("set", "cpu")
    evaluation = {
        "format": EVAL_FORMAT,
        "created_utc": common.utc_now(),
        "run": run_name(run_dir),
        "family": dump.job["family"],
        "size": dump.job["size_key"],
        "part5_family": dump.job["family"] in PART5_FAMILIES,
        "set": set_name,
        "gates": gates,
        "tolerance": tol,
        "onnx": onnx,
        "session": session,
        "run_spec": run.record(),
        "references": common.references_record(refs),
        "host": common.host_record(),
        "repo": repo_record(),
        "dump": {"format": dump.meta["format"], "upstream": dump.meta["upstream"],
                 "environment": dump.meta["environment"], "upstream_source": summary_source(dump),
                 "config_sha256": dump.meta["config"]["sha256"], "checkpoint_sha256": dump.meta["checkpoint"]["sha256"],
                 "job_sha256": dump.meta["job_sha256"], "boxset": dump.job["boxset"], "save": dump.meta.get("save"),
                 "self_checks": dump.meta.get("self_checks"), "worker_sha256": dump.meta.get("worker_sha256"),
                 "extension": {key: value for key, value in (dump.meta.get("flip_test_extension") or {}).items()
                               if key != "per_call"},
                 "image_cache_index_sha256": common.sha256_file(cache.index_path)},
        "seconds": seconds,
        "gpu_seconds": context["gpu_seconds"],
        "checks": checks,
        "export_error": None if epath is None else epath["summary"],
        "variants": variant_records,
        "comparisons": comparisons,
        "coco_results": coco_files,
        "gt_subset": {"name": set_name, "annotation_ids": gt_ids if set_name == "cpu" else None,
                      "gt_persons": len(gt_ids)},
    }
    if epath is not None and set_name == "cpu":
        evaluation["export_error_per_crop"] = epath["per_crop"]
    common.write_json(out / "evaluation.json", evaluation)
    common.log(f"evaluate {run_name(run_dir)}: done in {seconds} s")
    return evaluation


COCO_ROOT_FOR_CACHE = common.COCO_ROOT_DEFAULT


def summary_source(dump: common.Dump) -> dict[str, Any]:
    source = dict(dump.meta.get("upstream_source") or {})
    source.pop("files", None)
    return source


def write_coco_results(dump: common.Dump, family: common.FamilyInfo, hosts: dict[str, dict[str, Any]],
                       out: Path) -> dict[str, str]:
    """COCO keypoint results (17 body points, synthetic boxes left out) of the host variants and the upstream."""
    folder = out / "coco"
    folder.mkdir(parents=True, exist_ok=True)
    files = {}
    for variant, host in hosts.items():
        mode = "flip" if host["spec"]["flip_test"] else "noflip"
        name = f"host_{variant}_{mode}"
        common.write_json(folder / f"{name}.json", common.coco_results(dump.persons, dump.job["persons"],
                                                                       host["kpt_src"], host["score"], family))
        files[name] = f"coco/{name}.json"
    for mode in ("flip", "noflip"):
        name = f"upstream_{mode}"
        common.write_json(folder / f"{name}.json", common.coco_results(
            dump.persons, dump.job["persons"], np.asarray(dump.array(f"{mode}.kpt_src")),
            np.asarray(dump.array(f"{mode}.score")), family))
        files[name] = f"coco/{name}.json"
    return files


# ---------------------------------------------------------------------------
# score
# ---------------------------------------------------------------------------


AP_PAIRS = (
    ("G5_P", "host_P_flip", "upstream_flip"),
    ("G5_S", "host_S_flip", "upstream_flip"),
    ("control_N_vs_noflip", "host_N_noflip", "upstream_noflip"),
    ("negative_control_N_vs_flip", "host_N_noflip", "upstream_flip"),
    ("information_C", "host_C_flip", "upstream_flip"),
    ("upstream_flip_effect", "upstream_flip", "upstream_noflip"),
)


def command_score(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Score one or more evaluated runs (container, CPU)."""
    results = results_folder(args.results)
    gates = gates_record(results)
    return [score_one(Path(run).resolve(), args, gates) for run in args.run]


def score_one(run_dir: Path, args: argparse.Namespace, gates: dict[str, Any]) -> dict[str, Any]:
    out = run_dir / EVAL_DIR
    evaluation = common.read_json(out / "evaluation.json")
    annotation = Path(args.coco_ann).resolve()
    subset = evaluation["gt_subset"]
    job = {"format": "pose-decode-flip-test-score-job-1", "gt": "/ann/" + annotation.name,
           "gt_sha256": common.sha256_file(annotation),
           "subsets": {subset["name"]: subset["annotation_ids"]},
           "results": [{"name": name, "file": "/job/" + file, "subset": subset["name"]}
                       for name, file in evaluation["coco_results"].items()]}
    common.write_json(out / "score_job.json", job)
    mounts: list[tuple[Path, str, bool]] = [(common.REPO, "/repo", True), (annotation.parent, "/ann", True),
                                            (out, "/job", False)]
    command = with_threads(common.docker_command(common.MMPOSE_IMAGE, mounts, WORKER_CONTAINER,
                                                 ["score", "--job", "/job/score_job.json", "--out", "/job/ap.json"],
                                                 gpus=False), 2)
    result = common.run_container(command, out / "score.log")
    if result["exit_code"] != 0:
        raise SystemExit(f"the scorer failed (exit {result['exit_code']}):\n" + "\n".join(result["tail"]))
    ap = common.read_json(out / "ap.json")
    verdicts: dict[str, Any] = {}
    for label, first, second in AP_PAIRS:
        if first in ap["results"] and second in ap["results"]:
            a = ap["results"][first]["stats"]["AP"]
            b = ap["results"][second]["stats"]["AP"]
            verdicts[label] = {"first": first, "second": second, "AP_first": a, "AP_second": b,
                               "difference": a - b, "abs_difference": abs(a - b),
                               "within_0.005": abs(a - b) <= AP_GATE}
    payload = {"created_utc": common.utc_now(), "gates": gates, "docker_run": placeholder_command(command, mounts),
               "image": common.image_record(common.MMPOSE_IMAGE), "annotation": {"file": annotation.name,
                                                                                 "sha256": job["gt_sha256"]},
               "ap": ap, "verdicts": verdicts, "repo": repo_record()}
    common.write_json(out / "score.json", payload)
    for label, verdict in verdicts.items():
        common.log(f"score {run_name(run_dir)} {label}: AP {verdict['AP_first']:.6f} vs {verdict['AP_second']:.6f} "
                   f"(|d| {verdict['abs_difference']:.6f})")
    return payload


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------


def run_verdicts(evaluation: dict[str, Any], score: dict[str, Any] | None) -> dict[str, Any]:
    """The gate verdicts of one evaluated and scored run."""
    comparisons = evaluation["comparisons"]
    checks = evaluation["checks"]
    variants = evaluation["variants"]
    verdict: dict[str, Any] = {}
    set_name = evaluation["set"]
    if set_name == "cpu":
        p = comparisons["P_vs_upstream_flip"]
        verdict["G2_G3_P"] = p["gate"]["pass"]
        verdict["G11_P"] = p["score_gate_G11"]["pass"]
        verdict["G6_P"] = variants["P"]["row_counts_G6"]["pass"]
        verdict["G7"] = checks["G7_flip_back"]["pass"]
        verdict["G8_upstream"] = checks["G8_mirror_input_upstream"]["pass"]
        verdict["G8_host_P"] = variants["P"]["G8_host_mirror"]["pass"]
        verdict["G9"] = checks["G9_permutation"]["pass"]
        verdict["G10"] = checks["G10_decode_only"]["pass"]
        verdict["control_N_G2_G3"] = comparisons["N_vs_upstream_noflip"]["gate"]["pass"]
    else:
        verdict["G6_P"] = variants["P"]["row_counts_G6"]["pass"]
        verdict["G9"] = checks["G9_permutation"]["pass"]
    if score is not None:
        verdict["G5_P"] = score["verdicts"]["G5_P"]["within_0.005"]
        verdict["G5_S"] = score["verdicts"]["G5_S"]["within_0.005"]
        verdict["control_N_G5"] = score["verdicts"]["control_N_vs_noflip"]["within_0.005"]
    else:
        verdict["G5"] = "not scored"
    verdict["all_pass"] = all(value is True for value in verdict.values())
    return verdict


def command_report(args: argparse.Namespace) -> dict[str, Any]:
    results = results_folder(args.results)
    gates = gates_record(results)
    work = work_folder(results)
    runs: dict[str, Any] = {}
    for evaluation_path in sorted((work / "runs").glob(f"*/{EVAL_DIR}/evaluation.json")):
        evaluation = common.read_json(evaluation_path)
        score_path = evaluation_path.parent / "score.json"
        score = common.read_json(score_path) if score_path.is_file() else None
        name = evaluation["run"]
        runs[name] = {"family": evaluation["family"], "size": evaluation["size"], "set": evaluation["set"],
                      "part5_family": evaluation["part5_family"], "verdicts": run_verdicts(evaluation, score),
                      "evaluation": f"work/runs/{name}/{EVAL_DIR}/evaluation.json",
                      "evaluation_sha256": common.sha256_file(evaluation_path),
                      "score": f"work/runs/{name}/{EVAL_DIR}/score.json" if score else None,
                      "score_sha256": common.sha256_file(score_path) if score else None,
                      "inputs": {"onnx": evaluation["onnx"], "config_sha256": evaluation["dump"]["config_sha256"],
                                 "checkpoint_sha256": evaluation["dump"]["checkpoint_sha256"],
                                 "boxset": evaluation["dump"]["boxset"],
                                 "image_cache_index_sha256": evaluation["dump"]["image_cache_index_sha256"],
                                 "job_sha256": evaluation["dump"]["job_sha256"],
                                 "references": evaluation["references"],
                                 "coco_annotation": score["annotation"] if score else None},
                      "numbers": key_numbers(evaluation, score)}
    families: dict[str, Any] = {}
    for family in PART5_FAMILIES:
        family_runs = {name: item for name, item in runs.items() if item["family"] == family}
        sets = {item["set"]: item["verdicts"]["all_pass"] for item in family_runs.values()}
        families[family] = {"runs": sorted(family_runs), "cpu_pass": sets.get("cpu"), "full_pass": sets.get("full"),
                            "pass": sets.get("cpu") is True and sets.get("full") is True}
    complete = all(item["cpu_pass"] is not None and item["full_pass"] is not None for item in families.values())
    result = "pass" if complete and all(item["pass"] for item in families.values()) else (
        "fail" if complete else "to run")
    payload = {"format": RESULTS_FORMAT, "created_utc": common.utc_now(), "proposal": PROPOSAL,
               "proposal_sha256": common.sha256_file(common.REPO / PROPOSAL), "gates": gates,
               "decision_rule": GATES["decision_rule"], "result": result, "families": families,
               "extra_families": {family: sorted(name for name, item in runs.items() if item["family"] == family)
                                  for family in EXTRA_FAMILIES},
               "runs": runs, "repo": repo_record(), "host": common.host_record(),
               "images": {name: common.image_record(name) for name in (common.MMPOSE_IMAGE, common.VITAE_IMAGE)},
               "commit_of_scripts": "not committed yet (to commit with the user's approval)"}
    common.write_json(results / "results.json", payload)
    common.log(f"report: result {result}")
    return payload


def key_numbers(evaluation: dict[str, Any], score: dict[str, Any] | None) -> dict[str, Any]:
    """The numbers that part 5 quotes, from one evaluation and its score."""
    comparisons = evaluation["comparisons"]
    numbers: dict[str, Any] = {"tolerance_crop_px": [evaluation["tolerance"]["x"], evaluation["tolerance"]["y"]]}
    if evaluation.get("export_error"):
        numbers["E"] = evaluation["export_error"]["E"]
        numbers["E_decode_argmax"] = evaluation["export_error"]["decode_input_argmax"]
    for key, item in comparisons.items():
        entry = {"confident_points": item["confident_points"], "confident_axis_max_crop_px":
                 item["confident_axis_max_crop_px"], "confident_points_moved": item["confident_points_moved"],
                 "strict_failures": item["strict_without_E"]["confident_failures"],
                 "low_score_points": item["low_score_G4"]["points"],
                 "low_score_axis_max_crop_px": item["low_score_G4"]["axis_max_crop_px"],
                 "score_max_abs": item["score_max_abs"],
                 "body_points_source_px": item["body_points_source_px"]}
        if "gate" in item:
            entry["gate_failures"] = item["gate"]["confident_failures"]
            entry["above_E_axis_max_crop_px"] = item.get("above_E_axis_confident_crop_px")
            entry["E_axis_confident_points_moved"] = item.get("E_axis_confident_points_moved")
        if "score_gate_G11" in item:
            entry["G11"] = {key2: item["score_gate_G11"][key2] for key2 in ("crops_with_equal_tensor", "failures",
                                                                             "largest_ratio_to_E", "pass")}
        if "oks_against_upstream_body" in item:
            entry["oks_body_min"] = item["oks_against_upstream_body"]["min"]
            entry["oks_all_min"] = item["oks_against_upstream_all_points"]["min"]
        numbers[key] = entry
    for variant, record in evaluation["variants"].items():
        numbers[f"variant_{variant}"] = {key: record.get(key) for key in (
            "crop_equal_upstream", "crop_max_abs", "tensor_equal_upstream_G12", "tensor_max_abs_G12", "G8_host_mirror",
            "decode_input_equals_export_error_path") if key in record}
    if score is not None:
        numbers["AP"] = {label: {"AP_first": v["AP_first"], "AP_second": v["AP_second"], "difference": v["difference"]}
                         for label, v in score["verdicts"].items()}
    return numbers


# ---------------------------------------------------------------------------
# run and command line
# ---------------------------------------------------------------------------


def command_run(args: argparse.Namespace) -> None:
    folder = command_dump(args)
    evaluate_args = argparse.Namespace(run=[str(folder)], results=args.results, interim=args.interim,
                                       weights=args.weights, gpu_lock=args.gpu_lock, checks_only=False)
    command_evaluate(evaluate_args)
    command_score(argparse.Namespace(run=[str(folder)], results=args.results, coco_ann=args.coco_ann))


def add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--results", default=None, help=f"results folder outside the repository (or {ENV_RESULTS})")
    parser.add_argument("--interim", default=None, help=f"interim export folder (or {common.ENV_INTERIM})")
    parser.add_argument("--weights", default=None, help=f"weights folder (or {common.ENV_WEIGHTS})")
    parser.add_argument("--gpu-lock", dest="gpu_lock", default=None, help=f"GPU lock folder (or {common.ENV_GPU_LOCK})")


def add_dump_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--family", required=True, choices=sorted(set(PART5_FAMILIES) | set(EXTRA_FAMILIES)))
    parser.add_argument("--size", required=True)
    parser.add_argument("--set", choices=("cpu", "full"), default="cpu")
    parser.add_argument("--save", choices=("all", "standard", "minimal", "crops"), default=None,
                        help="default: all for the cpu set, crops for the full set")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--persons", type=lambda text: [item for item in text.split(",") if item], default=None)
    parser.add_argument("--label", default=None)
    parser.add_argument("--coco-root", dest="coco_root", type=Path, default=common.COCO_ROOT_DEFAULT)
    parser.add_argument("--threads", type=int, default=4, help="CPU threads of the worker container (default 4)")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu",
                        help="upstream device: cpu (default) or cuda (mmpose 1.x only; holds the GPU lock)")
    parser.add_argument("--modes", type=lambda text: [item for item in text.split(",") if item],
                        default=["flip", "noflip"], help="upstream modes (default flip,noflip)")
    parser.add_argument("--chunk", default=None, help="i/n: dump only the chunk i (from 0) of n equal parts")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    gates = sub.add_parser("gates", help="write the gates one time, before the first measurement")
    gates.add_argument("--results", default=None, help=f"results folder outside the repository (or {ENV_RESULTS})")
    dump = sub.add_parser("dump", help="upstream dump with the flip-test captures (container, CPU)")
    add_common(dump)
    add_dump_options(dump)
    evaluate = sub.add_parser("evaluate", help="host side of one or more dumps (one GPU lock, ONNX Runtime CUDA)")
    evaluate.add_argument("--run", required=True, action="append", help="a run folder (repeat for several runs)")
    evaluate.add_argument("--checks-only", dest="checks_only", action="store_true",
                          help="write only the checks without ONNX (checks.json); no GPU, no lock")
    add_common(evaluate)
    score = sub.add_parser("score", help="body OKS AP of the COCO results of evaluations (container, CPU)")
    score.add_argument("--run", required=True, action="append", help="a run folder (repeat for several runs)")
    score.add_argument("--results", default=None)
    score.add_argument("--coco-ann", dest="coco_ann", type=Path, default=COCO_ANN_DEFAULT)
    run = sub.add_parser("run", help="dump, evaluate and score")
    add_common(run)
    add_dump_options(run)
    run.add_argument("--coco-ann", dest="coco_ann", type=Path, default=COCO_ANN_DEFAULT)
    merge = sub.add_parser("merge", help="join the chunk dumps of one family, size and set")
    add_common(merge)
    merge.add_argument("--family", required=True, choices=sorted(set(PART5_FAMILIES) | set(EXTRA_FAMILIES)))
    merge.add_argument("--size", required=True)
    merge.add_argument("--set", choices=("cpu", "full"), default="full")
    merge.add_argument("--chunks", type=int, required=True)
    merge.add_argument("--label", default=None)
    report = sub.add_parser("report", help="gate verdicts of all runs in <results>/results.json")
    report.add_argument("--results", default=None)
    args = parser.parse_args()
    if getattr(args, "coco_root", None) is not None:
        args.coco_root = Path(args.coco_root).resolve()
    {"gates": command_gates, "dump": command_dump, "evaluate": command_evaluate, "score": command_score,
     "run": command_run, "merge": command_merge, "report": command_report}[args.command](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
