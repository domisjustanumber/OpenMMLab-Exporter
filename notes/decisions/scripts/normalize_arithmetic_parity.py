"""Parity of the change proposal normalize-arithmetic (part 5 of plans/sidecar-proposal-normalize-arithmetic.md).

This file uses ASD-STE100 Simplified Technical English.

Purpose. The proposal adds the heading "Arithmetic" to the section ``pre.normalize``: the reference value
``r`` (float64, then one rounding to float32), the accuracy rule ``abs(t - r) <= 1e-6 * max(1, abs(r))``
and the cast to ``input.dtype``. Part 5 gives five gates for the ViTPose families
``vitpose-coco25`` and ``vitposepp-wholebody133`` (size ``s``). This script runs them. It is a thin
layer on the top-down pose parity harness (``pose_parity.py``, ``pose_parity_common.py`` and the two
container workers). It adds two container workers: ``normalize_arithmetic_easy_vitpose_worker.py``
(the easy_ViTPose ``pre_img`` on the sweep image) and ``normalize_arithmetic_ap_worker.py`` (the body
OKS AP with pycocotools in the exporter image).

Gates (part 5; the file ``gates.json`` in the results folder records them before the run):

- G1: the upstream arithmetic on the sweep image (ViTAE ``ToTensor`` and ``NormalizeTensor``; the
  easy_ViTPose ``pre_img``) meets the accuracy rule against ``r`` for each of the 768 values.
- G2: for each crop, the host tensor and the upstream tensor each meet the rule against ``r``, so
  ``abs(t_host - t_upstream) <= 2e-6 * max(1, abs(r))``. The maximum for each image is recorded.
- G3: the export error ``E`` (the upstream tensor into the ONNX file, against the ViTAE heatmaps),
  measured with the ONNX Runtime session of each host run. Recorded, not gated.
- G4: the heatmap difference of the host path and the upstream path, compared with ``E``; the argmax
  changes and the sign changes of the ``default`` refinement, each with its two neighbour values; for
  each keypoint with no such change, at most 1e-3 px in source-image pixels.
- G5: ``abs(AP_host - AP_upstream) <= 0.005`` for the body OKS AP on the full set (decision D5).
- G0 (row count), G6 (keypoint scores) and G7 (OKS, recorded) cover the other quantities of parity
  step 5. S1 (the mmengine form of the mmpose 1.x families) and S2 (the ONNX Runtime CPU provider)
  are supplementary.

The host path is the proposed spec of the harness: the ``pixel_std_200`` crop of
``affine-crop-arithmetic``, the closed-form Inverse, the flip test of ``pose-decode-flip-test`` with
``shift_heatmap``, and the ``quarter_offset`` decode of ``heatmap-decode-refinement`` (each from its
reference file in ``plans/``). The normalization is ``host_f32`` (the exporter
``onnx_runtime.preprocess.make_normalizer``) or ``reference_r`` (``reference_values`` of the reference
file of this proposal). Each host run takes its ONNX Runtime session from
``onnx_runtime.session.create_session``. The CUDA runs keep TF32 on (D14) and take the GPU lock.

Folders: the options or the environment variables ``POSE_PARITY_WORK`` (the harness work folder),
``POSE_PARITY_INTERIM``, ``POSE_PARITY_WEIGHTS``, ``POSE_PARITY_GPU_LOCK``, ``NA_RESULTS`` (the results
folder) and ``NA_EASY_VITPOSE`` (a clone of JunkyByte/easy_ViTPose). The script writes no host path, no
host name and no user name into a result file.

Subcommands (from the repository root, ``uv run python notes/decisions/scripts/normalize_arithmetic_parity.py``):

- ``upstream``: the harness dumps of each family: the CPU set (flip mode, ``--save standard``, the
  sweep) and the full set (flip mode, ``--save minimal``). CPU only.
- ``easy-sweep``: the easy_ViTPose ``pre_img`` on the sweep image (``vitae-keycheck:scratch``, CPU).
- ``mmpose``: the supplementary dumps of the mmpose 1.x families (S1; CPU set, flip mode, the sweep).
- ``host``: the harness host runs (CPU set: CUDA and CPU providers, same-session ``E``; full set: CUDA,
  COCO results).
- ``ap``: the body OKS AP of the full-set results (exporter image, CPU).
- ``gates``: the gates; writes ``results-normalize-arithmetic.json`` and one detail file for each family.
- ``all``: the steps above in this order.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pose_parity as cli  # noqa: E402
import pose_parity_common as common  # noqa: E402
from pose_parity_common import Dump, log, read_json, utc_now, write_json  # noqa: E402

ENV_RESULTS = "NA_RESULTS"
ENV_EASY = "NA_EASY_VITPOSE"

FAMILIES = {"vitpose-coco25": "s", "vitposepp-wholebody133": "s"}
"""The families and the size that part 5 names."""

MMPOSE_FAMILIES = {"rtmpose-halpe26": "m-256", "dwpose-wholebody133-ubody": "m", "rtmw-wholebody133": "m"}
"""The mmpose 1.x families of the supplementary check S1 (the sizes of the harness smoke run)."""

LABEL_CPUSET = "na-cpuset"
LABEL_FULL = "na-full"
FULL_SET_NAME = "pose-parity-full.json"

HOST_RUNS_CPUSET = (
    ("na-host_f32-cuda", "host_f32", "cuda"),
    ("na-reference_r-cuda", "reference_r", "cuda"),
    ("na-host_f32-cpu", "host_f32", "cpu"),
    ("na-reference_r-cpu", "reference_r", "cpu"),
    ("na-vitae_order_f32-cpu", "vitae_order_f32", "cpu"),
)
"""Host runs on the CPU set: (label, normalization, provider). The CPU-provider runs are S2."""

HOST_RUNS_FULL = (
    ("na-host_f32-cuda", "host_f32", "cuda"),
    ("na-reference_r-cuda", "reference_r", "cuda"),
)
"""Host runs on the full set (CUDA only: a full evaluation runs on the GPU, AGENTS.md section 6)."""

PRIMARY = "na-host_f32-cuda"

AP_IMAGE = common.MMPOSE_IMAGE
EASY_IMAGE = common.VITAE_IMAGE
EASY_WORKER = common.SCRIPTS / "normalize_arithmetic_easy_vitpose_worker.py"
AP_WORKER = common.SCRIPTS / "normalize_arithmetic_ap_worker.py"

G1_FACTOR = 1.0
G2_FACTOR = 2.0
G4_PX = 1e-3
G5_AP = 0.005
LIST_LIMIT = 60
"""The main results file lists at most this many changes of each kind (the family files list all)."""


# ---------------------------------------------------------------------------
# Folders
# ---------------------------------------------------------------------------


def folders(args: argparse.Namespace) -> dict[str, Path | None]:
    work = common.folder_from(args.work, common.ENV_WORK, "--work")
    results = common.folder_from(args.results, ENV_RESULTS, "--results")
    common.check_outside_repo(work, "--work")
    common.check_outside_repo(results, "--results")
    easy = common.folder_from(args.easy_vitpose, ENV_EASY, "--easy-vitpose", required=False)
    return {"work": work, "results": results, "easy": easy}


def run_dir(work: Path, family: str, size: str, label: str) -> Path:
    return Path(work) / "runs" / f"{family}-{size}-{label}"


def dump_done(folder: Path) -> bool:
    return (folder / "upstream" / "dump.json").is_file() and (folder / "run.json").is_file()


def own_files() -> list[Path]:
    return [Path(__file__), EASY_WORKER, AP_WORKER]


# ---------------------------------------------------------------------------
# upstream, mmpose
# ---------------------------------------------------------------------------


def dump_args(args: argparse.Namespace, work: Path, family: str, size: str, boxset: str, save: str, sweep: bool,
              label: str) -> argparse.Namespace:
    return argparse.Namespace(
        work=str(work), interim=args.interim, weights=args.weights, gpu_lock=args.gpu_lock, family=family, size=size,
        set=boxset, limit=None, persons=None, classes=None, no_synthetic=False, box_rule="f32_xyxy", device="cpu",
        modes=["flip"], save=save, no_decode_check=False, sweep=sweep, label=label, coco_root=args.coco_root)


def thread_env(threads: int | None) -> list[str]:
    """Docker options that limit the CPU threads of torch in the worker (for a shared, loaded host)."""
    if not threads:
        return []
    return ["-e", f"OMP_NUM_THREADS={threads}", "-e", f"MKL_NUM_THREADS={threads}", "-e", "OMP_WAIT_POLICY=PASSIVE"]


def dump_with_threads(args: argparse.Namespace, ns: argparse.Namespace) -> Path:
    """The harness ``dump`` (``pose_parity.command_dump``) with a thread limit for the worker container.

    The job, the image cache, the mounts and the records are those of ``pose_parity_common.run_dump``.
    The only change is the extra ``-e`` options of :func:`thread_env` in the ``docker run`` command. The
    worker records ``torch.get_num_threads()`` in ``dump.json``.
    """
    if not args.threads:
        return cli.command_dump(ns)
    original = common.docker_command

    def limited(image: str, mounts: Any, worker: str, arguments: Any, gpus: bool) -> list[str]:
        command = original(image, mounts, worker, arguments, gpus)
        return command[:2] + thread_env(args.threads) + command[2:]

    common.docker_command = limited
    try:
        folder = cli.command_dump(ns)
    finally:
        common.docker_command = original
    record = read_json(folder / "run.json")
    record["docker_run_extra_env"] = thread_env(args.threads)[1::2]
    write_json(folder / "run.json", record)
    return folder


def command_upstream(args: argparse.Namespace) -> None:
    paths = folders(args)
    work = paths["work"]
    full_set = work / "boxsets" / FULL_SET_NAME
    if not full_set.is_file():
        log(f"build the full set: boxsets/{FULL_SET_NAME}")
        subprocess.run([sys.executable, str(common.SCRIPTS / "pose_parity_boxes.py"), "--set", "full", "--out",
                        str(full_set), "--coco-root", str(args.coco_root)], check=True)
    for family, size in FAMILIES.items():
        if args.only_family and family != args.only_family:
            continue
        for boxset, save, sweep, label in (("cpu", "standard", True, LABEL_CPUSET),
                                           (str(full_set), "minimal", False, LABEL_FULL)):
            if args.only_set and args.only_set != ("full" if label == LABEL_FULL else "cpuset"):
                continue
            folder = run_dir(work, family, size, label)
            if dump_done(folder) and not args.force:
                log(f"upstream {family} {size} {label}: the dump exists")
                continue
            dump_with_threads(args, dump_args(args, work, family, size, boxset, save, sweep, label))


def command_mmpose(args: argparse.Namespace) -> None:
    work = folders(args)["work"]
    for family, size in MMPOSE_FAMILIES.items():
        folder = run_dir(work, family, size, LABEL_CPUSET)
        if dump_done(folder) and not args.force:
            log(f"mmpose {family} {size}: the dump exists")
            continue
        dump_with_threads(args, dump_args(args, work, family, size, "cpu", "standard", True, LABEL_CPUSET))


# ---------------------------------------------------------------------------
# easy-sweep
# ---------------------------------------------------------------------------


def git_of(folder: Path, *arguments: str) -> str:
    result = subprocess.run(["git", "-C", str(folder), *arguments], capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else ""


def command_easy_sweep(args: argparse.Namespace) -> None:
    paths = folders(args)
    easy = paths["easy"]
    if easy is None:
        raise SystemExit(f"give --easy-vitpose or set {ENV_EASY} (a clone of JunkyByte/easy_ViTPose)")
    folder = paths["results"] / "easy_vitpose"
    if (folder / "out" / "easy_vitpose.json").is_file() and not args.force:
        log("easy-sweep: the result exists")
        return
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "sweep.npy", common.sweep_image())
    inference = easy / "easy_ViTPose" / "inference.py"
    config = easy / "easy_ViTPose" / "configs" / "ViTPose_common.py"
    tracked = [line for line in git_of(easy, "status", "--porcelain", "--untracked-files=no").splitlines() if line]
    job = {"sweep": "sweep.npy", "commit": git_of(easy, "rev-parse", "HEAD"), "tracked_changes": tracked,
           "inference_sha256": common.sha256_file(inference), "config_sha256": common.sha256_file(config)}
    write_json(folder / "job.json", job)
    mounts = [(common.REPO, "/repo", True), (easy, "/easy", True), (folder, "/job", False)]
    worker = "/repo/" + EASY_WORKER.relative_to(common.REPO).as_posix()
    command = common.docker_command(EASY_IMAGE, mounts, worker, ["--job", "/job/job.json", "--out", "/job/out"],
                                    False)
    result = common.run_container(command, folder / "worker.log")
    if result["exit_code"] != 0:
        raise SystemExit("the easy_ViTPose worker failed:\n" + "\n".join(result["tail"]))
    write_json(folder / "run.json", {
        "created_utc": utc_now(),
        "docker_run": "docker run --rm --pull never --network none --shm-size 2g --entrypoint python3 -w /tmp "
                      "-v <repo>:/repo:ro -v <easy_ViTPose clone>:/easy:ro -v <run folder>:/job "
                      f"{EASY_IMAGE} -I -u -B <worker> --job /job/job.json --out /job/out",
        "image": common.image_record(EASY_IMAGE), "seconds": result["seconds"],
        "repo": common.repo_record(own_files()), "job": job})
    log("easy-sweep: done")


# ---------------------------------------------------------------------------
# host
# ---------------------------------------------------------------------------


def host_args(args: argparse.Namespace, folder: Path, label: str, normalize: str, provider: str, *,
              full: bool) -> argparse.Namespace:
    return argparse.Namespace(
        run=folder, spec="proposed", crop=None, inverse=None, normalize=normalize, score_rule=None, refinement=None,
        flip_test=None, low_score_rule=None, shift_heatmap=None, label=label, provider=provider,
        save_arrays="standard" if full else "all", crop_source="host", coco_results=full, export_error=not full,
        interim=args.interim, weights=args.weights, gpu_lock=args.gpu_lock)


class CpuLimitedRunner(common.OnnxRunner):
    """The harness ONNX runner with a limit on the ONNX Runtime CPU threads (``create_session(cpu_threads=N)``).

    The CPU provider uses all cores by default. On a shared host that slows the other jobs, so the CPU
    runs of S2 give ``cpu_threads``. The session still comes from ``onnx_runtime.session.create_session``.
    """

    cpu_threads = 0

    def __init__(self, path: Path, provider: str):
        from onnx_runtime.session import create_session

        self.path = Path(path)
        self.provider = provider
        threads = self.cpu_threads if provider == "cpu" else 0
        self.bundle = create_session(self.path, provider=provider, batch_size=1, cpu_threads=threads)
        self.session = self.bundle.session
        self.input_name = self.bundle.input_name
        self.output_names = [item.name for item in self.session.get_outputs()]
        self.input_shape = list(self.session.get_inputs()[0].shape)

    def record(self) -> dict[str, Any]:
        record = super().record()
        record["cpu_threads"] = self.cpu_threads if self.provider == "cpu" else 0
        return record


def command_host(args: argparse.Namespace) -> None:
    if args.cpu_threads:
        CpuLimitedRunner.cpu_threads = int(args.cpu_threads)
        cli.OnnxRunner = CpuLimitedRunner
    work = folders(args)["work"]
    for family, size in FAMILIES.items():
        for label_set, runs, full in ((LABEL_CPUSET, HOST_RUNS_CPUSET, False), (LABEL_FULL, HOST_RUNS_FULL, True)):
            if args.only_set and args.only_set != ("full" if full else "cpuset"):
                continue
            folder = run_dir(work, family, size, label_set)
            if not dump_done(folder):
                raise SystemExit(f"run the subcommand upstream first: runs/{folder.name} is missing")
            for label, normalize, provider in runs:
                if args.only_provider and provider != args.only_provider:
                    continue
                if (folder / "host" / label / "summary.json").is_file() and not args.force:
                    log(f"host {family} {label_set} {label}: the result exists")
                    continue
                cli.command_host(host_args(args, folder, label, normalize, provider, full=full))


# ---------------------------------------------------------------------------
# ap
# ---------------------------------------------------------------------------


def command_ap(args: argparse.Namespace) -> None:
    paths = folders(args)
    annotation_dir = Path(args.coco_root) / "annotations"
    annotation = annotation_dir / common.COCO_ANN_NAME
    for family, size in FAMILIES.items():
        if args.only_family and family != args.only_family:
            continue
        folder = run_dir(paths["work"], family, size, LABEL_FULL)
        out = paths["results"] / "ap" / family
        if (out / "ap.json").is_file() and not args.force:
            log(f"ap {family}: the result exists")
            continue
        out.mkdir(parents=True, exist_ok=True)
        dump = Dump(folder)
        image_ids = sorted({int(person["image_id"]) for person in dump.job["persons"] if not person["synthetic"]})
        files = []
        upstream_sha = set()
        for label, _, _ in HOST_RUNS_FULL:
            host = folder / "host" / label
            shutil.copyfile(host / "coco_results_host.json", out / f"{label}.json")
            files.append({"label": label, "file": f"/job/{label}.json",
                          "sha256": common.sha256_file(out / f"{label}.json")})
            upstream_sha.add(common.sha256_file(host / "coco_results_upstream.json"))
        if len(upstream_sha) != 1:
            raise SystemExit(f"{family}: the upstream result files of the host runs differ")
        shutil.copyfile(folder / "host" / PRIMARY / "coco_results_upstream.json", out / "upstream.json")
        files.append({"label": "upstream", "file": "/job/upstream.json",
                      "sha256": common.sha256_file(out / "upstream.json")})
        job = {"annotation": "/ann/" + common.COCO_ANN_NAME, "annotation_sha256": common.sha256_file(annotation),
               "image_ids": image_ids, "results": files}
        write_json(out / "ap_job.json", job)
        mounts = [(common.REPO, "/repo", True), (annotation_dir, "/ann", True), (out, "/job", False)]
        worker = "/repo/" + AP_WORKER.relative_to(common.REPO).as_posix()
        command = common.docker_command(AP_IMAGE, mounts, worker, ["--job", "/job/ap_job.json", "--out",
                                                                   "/job/ap.json"], False)
        result = common.run_container(command, out / "worker.log")
        if result["exit_code"] != 0:
            raise SystemExit(f"the AP worker failed for {family}:\n" + "\n".join(result["tail"]))
        write_json(out / "run.json", {
            "created_utc": utc_now(),
            "docker_run": "docker run --rm --pull never --network none --shm-size 2g --entrypoint python3 -w /tmp "
                          "-v <repo>:/repo:ro -v <coco annotations>:/ann:ro -v <run folder>:/job "
                          f"{AP_IMAGE} -I -u -B <worker> --job /job/ap_job.json --out /job/ap.json",
            "image": common.image_record(AP_IMAGE), "seconds": result["seconds"],
            "repo": common.repo_record(own_files())})
        log(f"ap {family}: done")


# ---------------------------------------------------------------------------
# gates: helpers
# ---------------------------------------------------------------------------


def reference_tensor(norm: Any, crop_rgb: np.ndarray) -> np.ndarray:
    """r of one RGB uint8 crop (H, W, 3) as a CHW float32 array (imagenet_rgb)."""
    values = norm.reference_values(np.asarray(crop_rgb), "imagenet_rgb", "rgb")
    return np.ascontiguousarray(np.asarray(values, dtype=np.float32).transpose(2, 0, 1))


def against_r(norm: Any, values: np.ndarray, r: np.ndarray) -> dict[str, Any]:
    difference = np.abs(np.asarray(values, np.float64) - np.asarray(r, np.float64))
    bound = norm.accuracy_bound(r)
    return {"max_abs": float(difference.max()), "max_over_bound": float((difference / bound).max()),
            "values_differ": int(np.count_nonzero(difference)), "values": int(difference.size),
            "conforms": bool(norm.conforms(values, r))}


def sweep_gate(norm: Any, upstream: np.ndarray, channel_order: str) -> dict[str, Any]:
    """G1 for one upstream sweep output (3 x 16 x 16 float32, RGB tensor order)."""
    image = common.sweep_image()
    rgb = image[..., ::-1] if channel_order == "bgr" else image
    r = reference_tensor(norm, rgb)
    record = against_r(norm, upstream, r)
    record["pass"] = bool(record["conforms"] and record["max_over_bound"] <= G1_FACTOR)
    worst = np.unravel_index(int(np.argmax(np.abs(upstream.astype(np.float64) - r.astype(np.float64)))), r.shape)
    record["largest_at"] = {"channel": "RGB"[int(worst[0])], "byte": int(rgb[worst[1], worst[2], worst[0]]),
                            "upstream": float(upstream[worst]), "r": float(r[worst])}
    bytes_differ = {}
    for channel in range(3):
        mask = upstream[channel] != r[channel]
        bytes_differ["RGB"[channel]] = int(np.count_nonzero(mask))
    record["bytes_differ_per_channel"] = bytes_differ
    return record


def first_argmax(channel: np.ndarray) -> tuple[int, int]:
    index = int(np.argmax(channel))
    return index % channel.shape[1], index // channel.shape[1]


def sign(value: float) -> int:
    return 1 if value > 0 else (-1 if value < 0 else 0)


def per_image_max(rows: list[dict[str, Any]], key: str) -> dict[str, float]:
    result: dict[int, float] = defaultdict(float)
    for row in rows:
        if row.get(key) is not None:
            result[int(row["image_id"])] = max(result[int(row["image_id"])], float(row[key]))
    return {str(image_id): value for image_id, value in sorted(result.items())}


def histogram(values: Any) -> dict[str, int]:
    """Count of each value (the per-image maxima are a few float32 steps)."""
    counts: dict[str, int] = defaultdict(int)
    for value in values:
        counts[repr(float(value))] += 1
    return dict(sorted(counts.items(), key=lambda item: float(item[0])))


def classes_of(dump: Dump) -> list[list[str]]:
    return [list(person.get("classes", [])) for person in dump.job["persons"]]


# ---------------------------------------------------------------------------
# gates: CPU set
# ---------------------------------------------------------------------------


def g2_crop_rows(dump: Dump, host_dir: Path, normalize: str, refs: dict[str, Any]) -> list[dict[str, Any]]:
    """G2 rows (one for each crop) of one host run. Returns the rows with the crop facts."""
    norm = refs["normalize"].module
    host_crop = np.load(host_dir / "crop.npy", mmap_mode="r")
    host_tensor = np.load(host_dir / "tensor.npy", mmap_mode="r")
    up_crop = dump.array("crop")
    up_tensor = dump.array("input")
    rows = []
    for index, person in enumerate(dump.job["persons"]):
        crop_up_rgb = np.asarray(up_crop[index])
        crop_host_rgb = np.asarray(host_crop[index])[..., ::-1]
        t_up = np.asarray(up_tensor[index])
        t_host = np.asarray(host_tensor[index])
        crop_equal = bool(np.array_equal(crop_up_rgb, crop_host_rgb))
        r_up = reference_tensor(norm, crop_up_rgb)
        row: dict[str, Any] = {"index": index, "person_id": person["person_id"], "image_id": person["image_id"],
                               "synthetic": person["synthetic"], "crop_equal": crop_equal,
                               "zero_pixels": int(np.count_nonzero(np.all(crop_up_rgb == 0, axis=-1))),
                               "saturated_values": int(np.count_nonzero(crop_up_rgb == 255)),
                               "upstream_vs_r": against_r(norm, t_up, r_up)}
        if crop_equal:
            row["host_vs_r"] = against_r(norm, t_host, r_up)
            compared = t_host
        else:
            difference = np.abs(crop_up_rgb.astype(np.int16) - crop_host_rgb.astype(np.int16))
            row["crop_difference"] = {"max_abs": int(difference.max()),
                                      "pixels_differ": int(np.count_nonzero(difference.any(axis=-1)))}
            r_host = reference_tensor(norm, crop_host_rgb)
            row["host_vs_r_of_host_crop"] = against_r(norm, t_host, r_host)
            compared = common.normalize_crop(np.ascontiguousarray(crop_up_rgb[..., ::-1]), normalize, refs)
            row["host_normalization_of_upstream_crop_vs_r"] = against_r(norm, compared, r_up)
        difference = np.abs(compared.astype(np.float64) - t_up.astype(np.float64))
        bound = norm.accuracy_bound(r_up)
        row["host_vs_upstream_max_abs"] = float(difference.max())
        row["host_vs_upstream_values_differ"] = int(np.count_nonzero(difference))
        row["host_vs_upstream_max_over_bound"] = float((difference / bound).max())
        host_conforms = row.get("host_vs_r", row.get("host_normalization_of_upstream_crop_vs_r"))["conforms"]
        row["pass"] = bool(row["upstream_vs_r"]["conforms"] and host_conforms
                           and row["host_vs_upstream_max_over_bound"] <= G2_FACTOR)
        rows.append(row)
    return rows


def g4_rows(dump: Dump, host_dir: Path, summary: dict[str, Any], family: common.FamilyInfo) -> dict[str, Any]:
    """G4 and G6 of one host run on the CPU set (the decode inputs of both sides)."""
    target_h, target_w = (int(value) for value in dump.job["run"]["input_hw"])
    names = dump.keypoint_names()
    host_decode = np.load(host_dir / "decode_input_0.npy", mmap_mode="r")
    host_crop_px = np.load(host_dir / "kpt_crop.npy")
    host_src = np.load(host_dir / "kpt_src.npy")
    host_score = np.load(host_dir / "score.npy")
    up_decode = dump.array("flip.decode_in")
    up_cells = np.asarray(dump.array("flip.cells"), dtype=np.float64)
    up_src = np.asarray(dump.array("flip.kpt_src"), dtype=np.float64)
    up_score = np.asarray(dump.array("flip.score"), dtype=np.float64)
    persons = summary["persons"]
    argmax_changes: list[dict[str, Any]] = []
    sign_changes: list[dict[str, Any]] = []
    low_score: list[dict[str, Any]] = []
    unchanged_px: list[float] = []
    changed_px: list[float] = []
    cells_mismatch_unchanged = 0
    score_rows = []
    d_rows = []
    keypoints = 0
    for index, person in enumerate(dump.job["persons"]):
        upstream = np.asarray(up_decode[index], dtype=np.float32)
        host = np.asarray(host_decode[index], dtype=np.float32)
        k_count, heat_h, heat_w = upstream.shape
        d_decode = float(np.max(np.abs(upstream.astype(np.float64) - host.astype(np.float64))))
        e_crop = float(persons[index].get("E_same_session", float("nan")))
        raw1 = max(item["max_abs"] for item in persons[index]["raw_pass1"].values())
        raw2 = max(item["max_abs"] for item in persons[index]["raw_pass2"].values())
        d_rows.append({"index": index, "person_id": person["person_id"], "image_id": person["image_id"],
                       "E": e_crop, "decode_input_max_abs": d_decode, "raw_pass1_max_abs": raw1,
                       "raw_pass2_max_abs": raw2})
        host_cells = host_crop_px[index] * np.asarray([heat_w / target_w, heat_h / target_h])
        distances = common.point_distances(up_src[index], host_src[index])
        score_difference = np.abs(host_score[index].astype(np.float64) - up_score[index])
        for k in range(k_count):
            keypoints += 1
            ux, uy = first_argmax(upstream[k])
            hx, hy = first_argmax(host[k])
            base = {"person_id": person["person_id"], "image_id": person["image_id"],
                    "annotation_id": person.get("annotation_id"), "synthetic": person["synthetic"], "keypoint": k,
                    "name": names[k], "E": e_crop, "decode_input_max_abs": d_decode,
                    "px_source": float(distances[k]), "upstream_score": float(up_score[index, k]),
                    "host_score": float(host_score[index, k])}
            changed = False
            if float(upstream[k].max()) <= 0 or float(host[k].max()) <= 0:
                low_score.append({**base, "upstream_max": float(upstream[k].max()), "host_max": float(host[k].max())})
                changed = (float(upstream[k].max()) <= 0) != (float(host[k].max()) <= 0)
            if (ux, uy) != (hx, hy):
                changed = True
                argmax_changes.append({
                    **base, "upstream_cell": [ux, uy], "host_cell": [hx, hy],
                    "upstream_values": {"at_upstream_cell": float(upstream[k, uy, ux]),
                                        "at_host_cell": float(upstream[k, hy, hx])},
                    "host_values": {"at_upstream_cell": float(host[k, uy, ux]), "at_host_cell": float(host[k, hy, hx])},
                    "upstream_gap": float(upstream[k, uy, ux] - upstream[k, hy, hx]),
                    "gap_within_2E": bool(abs(float(upstream[k, uy, ux] - upstream[k, hy, hx])) <= 2 * e_crop)})
            elif 1 < ux < heat_w - 1 and 1 < uy < heat_h - 1:
                for axis, (a, b) in (("x", ((uy, ux - 1), (uy, ux + 1))), ("y", ((uy - 1, ux), (uy + 1, ux)))):
                    s_up = sign(float(upstream[k][b]) - float(upstream[k][a]))
                    s_host = sign(float(host[k][b]) - float(host[k][a]))
                    if s_up != s_host:
                        changed = True
                        gap = float(upstream[k][b]) - float(upstream[k][a])
                        sign_changes.append({
                            **base, "cell": [ux, uy], "axis": axis, "upstream_sign": s_up, "host_sign": s_host,
                            "upstream_neighbours": [float(upstream[k][a]), float(upstream[k][b])],
                            "host_neighbours": [float(host[k][a]), float(host[k][b])],
                            "upstream_gap": gap, "gap_within_2E": bool(abs(gap) <= 2 * e_crop)})
            if changed:
                changed_px.append(float(distances[k]))
            else:
                unchanged_px.append(float(distances[k]))
                if not np.array_equal(host_cells[k], up_cells[index, k]):
                    cells_mismatch_unchanged += 1
                score_rows.append(float(score_difference[k]) - d_decode)
    unchanged = np.asarray(unchanged_px) if unchanged_px else np.zeros(0)
    d_values = np.asarray([row["decode_input_max_abs"] for row in d_rows])
    e_values = np.asarray([row["E"] for row in d_rows])
    g4_pass = bool(unchanged.size == 0 or float(unchanged.max()) <= G4_PX) and cells_mismatch_unchanged == 0
    g6_excess = max(score_rows) if score_rows else None
    return {
        "keypoints": keypoints,
        "argmax_changes": len(argmax_changes),
        "refinement_sign_changes": len(sign_changes),
        "low_score_keypoints": len(low_score),
        "unchanged_keypoints": int(unchanged.size),
        "unchanged_px_source": common.summarize(unchanged_px),
        "changed_px_source": common.summarize(changed_px),
        "unchanged_cells_mismatch": cells_mismatch_unchanged,
        "changes_with_gap_above_2E": sum(1 for item in argmax_changes + sign_changes if not item["gap_within_2E"]),
        "decode_input_max_abs": common.summarize(d_values.tolist()),
        "E_same_session": common.summarize(e_values.tolist()),
        "decode_input_minus_E": common.summarize((d_values - e_values).tolist()),
        "persons_decode_input_above_E": int(np.count_nonzero(d_values > e_values)),
        "pass": g4_pass,
        "G6": {"rule": "abs(score_host - score_upstream) - D_crop <= 0 for each keypoint with no change",
               "largest_excess": g6_excess, "pass": bool(g6_excess is None or g6_excess <= 0.0)},
        "argmax_change_list": argmax_changes,
        "refinement_sign_change_list": sign_changes,
        "low_score_list": low_score,
        "per_crop": d_rows,
    }


def evaluate_cpuset(dump: Dump, host_dir: Path, normalize: str, refs: dict[str, Any],
                    family: common.FamilyInfo) -> dict[str, Any]:
    summary = read_json(host_dir / "summary.json")
    rows = g2_crop_rows(dump, host_dir, normalize, refs)
    g4 = g4_rows(dump, host_dir, summary, family)
    classes = classes_of(dump)
    by_class: dict[str, list[float]] = defaultdict(list)
    for row, person_classes in zip(rows, classes):
        for name in person_classes:
            by_class[name].append(row["host_vs_upstream_max_abs"])
    g2 = {
        "crops": len(rows),
        "crops_equal": sum(1 for row in rows if row["crop_equal"]),
        "upstream_conforms": sum(1 for row in rows if row["upstream_vs_r"]["conforms"]),
        "host_conforms": sum(1 for row in rows
                             if row.get("host_vs_r", row.get("host_normalization_of_upstream_crop_vs_r"))["conforms"]),
        "host_vs_upstream_max_abs": max(row["host_vs_upstream_max_abs"] for row in rows),
        "host_vs_upstream_max_over_bound": max(row["host_vs_upstream_max_over_bound"] for row in rows),
        "upstream_vs_r_max_abs": max(row["upstream_vs_r"]["max_abs"] for row in rows),
        "upstream_vs_r_max_over_bound": max(row["upstream_vs_r"]["max_over_bound"] for row in rows),
        "host_vs_r_max_abs": max(row.get("host_vs_r", row.get("host_normalization_of_upstream_crop_vs_r"))["max_abs"]
                                 for row in rows),
        "crops_with_zero_pixels": sum(1 for row in rows if row["zero_pixels"]),
        "crops_with_saturated_values": sum(1 for row in rows if row["saturated_values"]),
        "per_class_max_abs": {name: max(values) for name, values in sorted(by_class.items())},
        "per_image_max_abs": per_image_max(rows, "host_vs_upstream_max_abs"),
        "per_image_max_histogram": histogram(per_image_max(rows, "host_vs_upstream_max_abs").values()),
        "pass": all(row["pass"] for row in rows),
        "failing_crops": [row["person_id"] for row in rows if not row["pass"]],
        "crops_that_differ": [{"person_id": row["person_id"], **row["crop_difference"]}
                              for row in rows if not row["crop_equal"]],
    }
    s = summary["summary"]
    host_kpt = np.load(host_dir / "kpt_src.npy", mmap_mode="r")
    upstream_kpt = dump.array("flip.kpt_src")
    images = {int(person["image_id"]) for person in dump.job["persons"]}
    g0 = {"persons_upstream": int(upstream_kpt.shape[0]), "rows_host": int(host_kpt.shape[0]),
          "keypoints_upstream": int(upstream_kpt.shape[1]), "keypoints_host": int(host_kpt.shape[1]),
          "images": len(images), "pass": bool(host_kpt.shape[:2] == upstream_kpt.shape[:2]
                                              and host_kpt.shape[0] == len(dump.job["persons"]))}
    same = summary.get("export_error_same_session", {})
    return {
        "host_run": f"runs/{dump.folder.name}/host/{host_dir.name}",
        "normalize": normalize,
        "provider": summary["session"]["provider"],
        "session": summary["session"],
        "onnx": summary["onnx"],
        "G0": g0,
        "geometry_all_equal": s["geometry_all_equal"],
        "matrix_max_abs": s["matrix_max_abs"],
        "G2": g2,
        "G3": {"E": same.get("E"), "largest_by_output": same.get("largest_by_output"), "argmax": same.get("argmax"),
               "definition": same.get("definition")},
        "G4": g4,
        "G7": {"kpt_src_all_points_gt_px": s.get("kpt_src_all_points_gt_px"),
               "kpt_src_all_points_gt_confident_px": s.get("kpt_src_all_points_gt_confident_px"),
               "score_max_abs": s.get("score_max_abs"), "oks_all_points_gt": s.get("oks_all_points_gt"),
               "oks_body_gt": s.get("oks_body_gt")},
        "crop_rows": rows,
    }


def s2_effect(dump: Dump, folder: Path, family: common.FamilyInfo) -> dict[str, Any]:
    """S2: the heatmap effect of the normalization form, CPU provider (decode inputs of two host runs)."""
    pairs = (("na-host_f32-cpu", "na-vitae_order_f32-cpu"), ("na-reference_r-cpu", "na-vitae_order_f32-cpu"),
             ("na-host_f32-cpu", "na-reference_r-cpu"))
    result = {}
    for first, second in pairs:
        a_dir, b_dir = folder / "host" / first, folder / "host" / second
        if not (a_dir / "decode_input_0.npy").is_file() or not (b_dir / "decode_input_0.npy").is_file():
            continue
        a = np.load(a_dir / "decode_input_0.npy", mmap_mode="r")
        b = np.load(b_dir / "decode_input_0.npy", mmap_mode="r")
        ta = np.load(a_dir / "tensor.npy", mmap_mode="r")
        tb = np.load(b_dir / "tensor.npy", mmap_mode="r")
        heat = []
        tensor = []
        argmax_changes = 0
        sign_changes = 0
        for index in range(a.shape[0]):
            ha = np.asarray(a[index], dtype=np.float32)
            hb = np.asarray(b[index], dtype=np.float32)
            heat.append(float(np.max(np.abs(ha.astype(np.float64) - hb.astype(np.float64)))))
            tensor.append(float(np.max(np.abs(np.asarray(ta[index], np.float64) - np.asarray(tb[index], np.float64)))))
            for k in range(ha.shape[0]):
                xa, ya = first_argmax(ha[k])
                xb, yb = first_argmax(hb[k])
                if (xa, ya) != (xb, yb):
                    argmax_changes += 1
                    continue
                if 1 < xa < ha.shape[2] - 1 and 1 < ya < ha.shape[1] - 1:
                    for p, q in (((ya, xa - 1), (ya, xa + 1)), ((ya - 1, xa), (ya + 1, xa))):
                        if sign(float(ha[k][q]) - float(ha[k][p])) != sign(float(hb[k][q]) - float(hb[k][p])):
                            sign_changes += 1
        px = common.point_distances(np.load(a_dir / "kpt_src.npy"), np.load(b_dir / "kpt_src.npy")).ravel()
        result[f"{first}__vs__{second}"] = {"tensor_max_abs": common.summarize(tensor),
                                            "decode_input_max_abs": common.summarize(heat),
                                            "argmax_changes": argmax_changes, "refinement_sign_changes": sign_changes,
                                            "kpt_src_px": common.summarize(px.tolist()),
                                            "keypoints_moved": int(np.count_nonzero(px))}
    vitae_dir = folder / "host" / "na-vitae_order_f32-cpu"
    if (vitae_dir / "tensor.npy").is_file():
        host_tensor = np.load(vitae_dir / "tensor.npy", mmap_mode="r")
        up_tensor = dump.array("input")
        equal = sum(1 for index in range(host_tensor.shape[0])
                    if np.array_equal(np.asarray(host_tensor[index]), np.asarray(up_tensor[index])))
        summary = read_json(vitae_dir / "summary.json")
        exact = sum(1 for person in summary["persons"]
                    if max(item["max_abs"] for item in person["raw_pass1"].values()) <= person["E_same_session"]
                    and max(item["max_abs"] for item in person["raw_pass2"].values()) <= person["E_same_session"])
        result["vitae_order_control"] = {
            "tensor_equal_to_upstream": equal, "crops": int(host_tensor.shape[0]),
            "raw_passes_within_same_session_E": exact,
            "note": "The control tensor is the ViTAE order in NumPy float32. When it equals the upstream tensor, "
                    "the CPU provider gives the same raw outputs as in the export-error pass."}
    return result


# ---------------------------------------------------------------------------
# gates: full set
# ---------------------------------------------------------------------------


def evaluate_full(dump: Dump, host_dir: Path, ap: dict[str, Any] | None, label: str) -> dict[str, Any]:
    summary = read_json(host_dir / "summary.json")
    target_h, target_w = (int(value) for value in dump.job["run"]["input_hw"])
    heat_w, heat_h = dump.meta["config"]["heatmap_size_wh"]
    host_crop_px = np.load(host_dir / "kpt_crop.npy")
    host_src = np.load(host_dir / "kpt_src.npy")
    host_score = np.load(host_dir / "score.npy").astype(np.float64)
    up_cells = np.asarray(dump.array("flip.cells"), dtype=np.float64)
    up_src = np.asarray(dump.array("flip.kpt_src"), dtype=np.float64)
    up_score = np.asarray(dump.array("flip.score"), dtype=np.float64)
    host_cells = host_crop_px * np.asarray([heat_w / target_w, heat_h / target_h])
    changed = np.any(host_cells != up_cells, axis=-1)
    distances = common.point_distances(up_src, host_src)
    unchanged_px = distances[~changed]
    score_difference = np.abs(host_score - up_score)
    synthetic = np.asarray([person["synthetic"] for person in dump.job["persons"]])
    g0 = {"persons_upstream": len(dump.persons), "rows_host": int(host_src.shape[0]),
          "keypoints_upstream": int(up_src.shape[1]), "keypoints_host": int(host_src.shape[1]),
          "pass": int(host_src.shape[0]) == len(dump.persons) and int(up_src.shape[1]) == int(host_src.shape[1])}
    g4 = {"rule": "cells-based (the full set has no saved heatmaps): a keypoint whose host cell differs from the "
                  "upstream cell has an argmax, refinement-sign or -1 change",
          "keypoints": int(changed.size), "changed_keypoints": int(changed.sum()),
          "changed_keypoints_gt_persons": int(changed[~synthetic].sum()),
          "persons_with_change": int(np.count_nonzero(changed.any(axis=-1))),
          "unchanged_px_source": common.summarize(unchanged_px.ravel().tolist()),
          "changed_px_source": common.summarize(distances[changed].ravel().tolist()),
          "unchanged_score_max_abs": float(score_difference[~changed].max()) if (~changed).any() else None,
          "pass": bool(unchanged_px.size == 0 or float(unchanged_px.max()) <= G4_PX)}
    s = summary["summary"]
    record: dict[str, Any] = {
        "host_run": f"runs/{dump.folder.name}/host/{host_dir.name}",
        "provider": summary["session"]["provider"], "session": summary["session"], "onnx": summary["onnx"],
        "G0": g0, "geometry_all_equal": s["geometry_all_equal"], "persons": s["persons"], "G4_full": g4,
        "G7": {"kpt_src_all_points_gt_px": s.get("kpt_src_all_points_gt_px"),
               "kpt_src_all_points_gt_confident_px": s.get("kpt_src_all_points_gt_confident_px"),
               "oks_all_points_gt": s.get("oks_all_points_gt"), "oks_body_gt": s.get("oks_body_gt"),
               "score_max_abs": s.get("score_max_abs")},
    }
    if ap is not None:
        host_ap = ap["results"][label]["stats"]
        up_ap = ap["results"]["upstream"]["stats"]
        delta = {name: host_ap[name] - up_ap[name] for name in host_ap}
        record["G5"] = {"AP_host": host_ap["AP"], "AP_upstream": up_ap["AP"], "delta_AP": delta["AP"],
                        "deltas": delta, "host_stats": host_ap, "upstream_stats": up_ap,
                        "records_host": ap["results"][label]["records"],
                        "records_upstream": ap["results"]["upstream"]["records"],
                        "pass": bool(abs(delta["AP"]) <= G5_AP)}
    return record


# ---------------------------------------------------------------------------
# gates: S1 (mmpose 1.x)
# ---------------------------------------------------------------------------


def evaluate_mmpose(dump: Dump, refs: dict[str, Any]) -> dict[str, Any]:
    norm = refs["normalize"].module
    sweep = dump.meta.get("sweep")
    record: dict[str, Any] = {"run": f"runs/{dump.folder.name}", "environment": dump.meta.get("environment")}
    if sweep:
        upstream = np.load(dump.folder / sweep["output"])
        record["sweep_vs_r"] = sweep_gate(norm, upstream, sweep["input_channel_order"])
        image = common.sweep_image()
        host = common.normalize_crop(image if sweep["input_channel_order"] == "bgr" else image[..., ::-1],
                                     "host_f32", refs)
        difference = np.abs(upstream.astype(np.float64) - host.astype(np.float64))
        record["sweep_vs_host_f32"] = {"max_abs": float(difference.max()),
                                       "values_differ": int(np.count_nonzero(difference))}
    crops = dump.array("crop")
    inputs = dump.array("input")
    maxima = []
    for index in range(len(dump.persons)):
        host = common.normalize_crop(np.asarray(crops[index]), "host_f32", refs)
        maxima.append(float(np.max(np.abs(host.astype(np.float64) - np.asarray(inputs[index], np.float64)))))
    record["crops"] = len(maxima)
    record["host_f32_of_upstream_crop_vs_upstream_tensor"] = {"max_abs": max(maxima),
                                                              "crops_equal": sum(1 for v in maxima if v == 0.0)}
    record["pass"] = bool(max(maxima) == 0.0 and record.get("sweep_vs_host_f32", {}).get("max_abs", 0.0) == 0.0
                          and record.get("sweep_vs_r", {}).get("pass", True))
    return record


# ---------------------------------------------------------------------------
# gates: the part 4 host values against the upstream runs
# ---------------------------------------------------------------------------


VECTOR_CASES = {
    "conforms-vitae-float32": "vitae",
    "conforms-easy-vitpose-float64": "easy_vitpose",
    "conforms-exporter-host-float32": "host_f32",
}
"""Part 4 cases whose host values come from an emulation or from the host form, and the run that gives
the same values. The pixels are those of the case ``arith-imagenet-rgb-extremes``."""


def part4_cases() -> tuple[dict[str, Any], str]:
    """The YAML block of part 4 of the proposal (the cases) and the SHA-256 of its text."""
    import hashlib

    import yaml

    text = (common.PLANS / "sidecar-proposal-normalize-arithmetic.md").read_text(encoding="utf-8")
    start = text.index("```yaml\nsection: pre.normalize")
    end = text.index("```", start + 7)
    block = text[start + len("```yaml\n"):end]
    cases = {case["id"]: case for case in yaml.safe_load(block)["cases"]}
    return cases, hashlib.sha256(block.encode("utf-8")).hexdigest()


def sweep_value(sweep_out: np.ndarray, channel: int, byte: int) -> float:
    """The value of one byte of one RGB channel in a sweep output (the sweep image in RGB order)."""
    image = common.sweep_image()
    row, column = np.argwhere(image[..., channel] == byte)[0]
    return float(sweep_out[channel, row, column])


def vector_check(sweeps: dict[str, np.ndarray]) -> dict[str, Any]:
    cases, block_sha = part4_cases()
    pixels_bgr = cases["arith-imagenet-rgb-extremes"]["input"]["pixels_bgr"]
    expected = cases["arith-imagenet-rgb-extremes"]["expect"]["values"]
    record: dict[str, Any] = {"part4_yaml_sha256": block_sha, "pixels_bgr": pixels_bgr, "cases": {}}
    for case_id, source in VECTOR_CASES.items():
        case = cases[case_id]
        if source not in sweeps:
            record["cases"][case_id] = {"result": "not run"}
            continue
        reference_equal = all(np.float32(a) == np.float32(b) for row_a, row_b in
                              zip(case["input"]["reference"], expected) for a, b in zip(row_a, row_b))
        equal = 0
        differ = []
        for pixel, values in zip(pixels_bgr, case["input"]["host_values"]):
            rgb = pixel[::-1]
            for channel in range(3):
                run_value = np.float32(sweep_value(sweeps[source], channel, int(rgb[channel])))
                if np.float32(values[channel]) == run_value:
                    equal += 1
                else:
                    differ.append({"byte": int(rgb[channel]), "channel": "RGB"[channel],
                                   "case_value": float(np.float32(values[channel])), "run_value": float(run_value)})
        record["cases"][case_id] = {"run": source, "values_equal": equal, "values": 12, "differ": differ,
                                    "case_reference_equals_extremes_expect": bool(reference_equal)}
    return record


# ---------------------------------------------------------------------------
# gates: command
# ---------------------------------------------------------------------------


def byte_coverage(dump: Dump) -> dict[str, Any]:
    """Step 2 facts of the CPU set: the byte values that the upstream crops hold in each RGB channel."""
    crops = dump.array("crop")
    seen = np.zeros((3, 256), dtype=bool)
    for index in range(crops.shape[0]):
        crop = np.asarray(crops[index])
        for channel in range(3):
            seen[channel, np.unique(crop[..., channel])] = True
    return {"crops": int(crops.shape[0]),
            "distinct_bytes_per_channel": {"RGB"[channel]: int(seen[channel].sum()) for channel in range(3)},
            "missing_bytes_per_channel": {"RGB"[channel]: [int(v) for v in np.flatnonzero(~seen[channel])]
                                          for channel in range(3)}}


def input_hashes(dump: Dump, work: Path) -> dict[str, Any]:
    run = read_json(dump.folder / "run.json")
    index = work / "images" / "index.json"
    return {
        "boxset": dump.job["boxset"],
        "config": {"path": dump.meta["config"]["path"], "sha256": dump.meta["config"]["sha256"]},
        "base_config": dump.meta.get("base_config"),
        "checkpoint": dump.meta["checkpoint"],
        "image_cache_index_sha256": common.sha256_file(index) if index.is_file() else None,
        "images": len({person["image_id"] for person in dump.job["persons"]}),
        "image_sha256_checked_in_worker": bool(dump.job.get("check_image_sha256")),
        "upstream_image": run["image"],
        "upstream_environment": dump.meta["environment"],
        "upstream_source": dump.meta["upstream_source"],
        "worker_sha256": dump.meta["worker_sha256"],
        "job_sha256": dump.meta["job_sha256"],
        "docker_run": run["docker_run"],
        "self_checks": dump.meta.get("self_checks"),
    }


def harness_versions(work: Path, results_dir: Path) -> dict[str, Any]:
    """The SHA-256 of each harness file as each dump and each host run recorded it (one value expected)."""
    seen: dict[str, set[str]] = defaultdict(set)
    records = [("work", path) for path in list((work / "runs").glob("*/run.json"))
               + list((work / "runs").glob("*/host/*/summary.json"))]
    records += [("results", path) for path in list(results_dir.glob("*/run.json"))
                + list(results_dir.glob("ap/*/run.json"))]
    for _, path in records:
        for name, item in read_json(path).get("repo", {}).get("files", {}).items():
            seen[name].add(item["sha256"])
    return {"records": [f"{root}/{path.relative_to(work if root == 'work' else results_dir).as_posix()}"
                        for root, path in records],
            "files": {name: {"sha256": sorted(values), "one_value": len(values) == 1}
                      for name, values in sorted(seen.items())}}


def command_gates(args: argparse.Namespace) -> dict[str, Any]:
    paths = folders(args)
    work, results_dir = paths["work"], paths["results"]
    refs = common.load_references()
    norm = refs["normalize"].module
    gates_file = results_dir / "gates.json"
    overall: dict[str, Any] = {
        "format": "normalize-arithmetic-parity-1",
        "created_utc": utc_now(),
        "proposal": "plans/sidecar-proposal-normalize-arithmetic.md",
        "gates_file": {"file": "gates.json", "sha256": common.sha256_file(gates_file) if gates_file.is_file() else None,
                       "written_utc": read_json(gates_file)["written_utc"] if gates_file.is_file() else None},
        "references": common.references_record(refs),
        "repo": common.repo_record(own_files()),
        "host": common.host_record(),
        "families": {},
    }
    passes: dict[str, bool] = {}
    sweeps: dict[str, np.ndarray] = {}
    vitae_sweeps = []
    for family, size in FAMILIES.items():
        info = common.FAMILIES[family]
        cpu = Dump(run_dir(work, family, size, LABEL_CPUSET))
        full = Dump(run_dir(work, family, size, LABEL_FULL))
        sweep = cpu.meta["sweep"]
        vitae_sweeps.append(np.load(cpu.folder / sweep["output"]))
        g1 = sweep_gate(norm, np.load(cpu.folder / sweep["output"]), sweep["input_channel_order"])
        g1["function"] = sweep["function"]
        harness_sweep = common.sweep_check(cpu, refs)
        detail: dict[str, Any] = {"family": family, "size": size, "inputs_cpuset": input_hashes(cpu, work),
                                  "inputs_full": input_hashes(full, work), "G1_vitae": g1,
                                  "G1_vitae_host_forms": harness_sweep, "byte_coverage": byte_coverage(cpu),
                                  "cpuset": {}, "full": {}}
        for label, normalize, _ in HOST_RUNS_CPUSET:
            host_dir = cpu.folder / "host" / label
            if not (host_dir / "summary.json").is_file():
                detail["cpuset"][label] = {"result": "not run"}
                continue
            detail["cpuset"][label] = evaluate_cpuset(cpu, host_dir, normalize, refs, info)
        detail["S2"] = s2_effect(cpu, cpu.folder, info)
        ap_file = results_dir / "ap" / family / "ap.json"
        ap = read_json(ap_file) if ap_file.is_file() else None
        detail["ap_file"] = {"file": f"ap/{family}/ap.json", "sha256": common.sha256_file(ap_file)} if ap else None
        for label, _, _ in HOST_RUNS_FULL:
            host_dir = full.folder / "host" / label
            if not (host_dir / "summary.json").is_file():
                detail["full"][label] = {"result": "not run"}
                continue
            detail["full"][label] = evaluate_full(full, host_dir, ap, label)
        write_json(results_dir / f"results-{family}.json", detail)
        compact = compact_family(detail)
        overall["families"][family] = compact
        passes[family] = compact["pass"]
    easy_file = results_dir / "easy_vitpose" / "out" / "easy_vitpose.json"
    if easy_file.is_file():
        easy = read_json(easy_file)
        g1_easy = sweep_gate(norm, np.load(easy_file.parent / "sweep_out.npy"), "rgb")
        g1_easy.update({"upstream": easy["upstream"], "environment": easy["environment"], "checks": easy["checks"],
                        "worker_sha256": easy["worker_sha256"]})
        g1_easy["pass"] = bool(g1_easy["pass"] and easy["checks"]["resize_keeps_pixels"]
                               and easy["checks"]["all_tiles_equal"])
        overall["G1_easy_vitpose"] = g1_easy
        sweeps["easy_vitpose"] = np.load(easy_file.parent / "sweep_out.npy")
    else:
        overall["G1_easy_vitpose"] = {"result": "not run", "pass": False}
    sweeps["vitae"] = vitae_sweeps[0]
    sweeps["host_f32"] = common.normalize_crop(np.ascontiguousarray(common.sweep_image()[..., ::-1]), "host_f32", refs)
    overall["vitae_sweeps_of_the_families_equal"] = bool(all(np.array_equal(vitae_sweeps[0], other)
                                                             for other in vitae_sweeps[1:]))
    overall["part4_host_values_check"] = vector_check(sweeps)
    s1 = {}
    for family, size in MMPOSE_FAMILIES.items():
        folder = run_dir(work, family, size, LABEL_CPUSET)
        if dump_done(folder):
            s1[family] = evaluate_mmpose(Dump(folder), refs)
    overall["S1_mmpose"] = s1
    overall["harness_versions"] = harness_versions(work, results_dir)
    overall["result"] ="pass" if all(passes.values()) and overall["G1_easy_vitpose"]["pass"] else "fail"
    write_json(results_dir / "results-normalize-arithmetic.json", overall)
    log(f"gates: result {overall['result']} ({passes}, easy_ViTPose G1 {overall['G1_easy_vitpose'].get('pass')})")
    return overall


def compact_family(detail: dict[str, Any]) -> dict[str, Any]:
    """The family summary of the main results file (no per-crop lists)."""
    out: dict[str, Any] = {"G1_vitae": {key: detail["G1_vitae"][key] for key in
                                        ("max_abs", "max_over_bound", "values_differ", "values", "conforms", "pass",
                                         "largest_at", "bytes_differ_per_channel")},
                           "byte_coverage": detail["byte_coverage"], "cpuset": {}, "full": {}, "S2": detail["S2"]}
    gate_pass = [detail["G1_vitae"]["pass"]]
    for label, item in detail["cpuset"].items():
        if "G2" not in item:
            out["cpuset"][label] = item
            gate_pass.append(False)
            continue
        g2 = {key: value for key, value in item["G2"].items() if key not in ("per_image_max_abs",)}
        g2["images"] = len(item["G2"]["per_image_max_abs"])
        g4 = {key: value for key, value in item["G4"].items() if key not in ("per_crop", "low_score_list")}
        for key in ("argmax_change_list", "refinement_sign_change_list"):
            g4[key] = item["G4"][key][:LIST_LIMIT]
            g4[key + "_truncated"] = len(item["G4"][key]) > LIST_LIMIT
        out["cpuset"][label] = {"normalize": item["normalize"], "provider": item["provider"], "G0": item["G0"],
                                "geometry_all_equal": item["geometry_all_equal"], "G2": g2, "G3": item["G3"],
                                "G4": g4, "G7": item["G7"]}
        gate_pass += [item["G0"]["pass"], item["G2"]["pass"], item["G4"]["pass"], item["G4"]["G6"]["pass"]]
    for label, item in detail["full"].items():
        out["full"][label] = {key: value for key, value in item.items() if key not in ("session",)}
        gate_pass += [item.get("G0", {}).get("pass", False), item.get("G4_full", {}).get("pass", False),
                      item.get("G5", {}).get("pass", False)]
    out["pass"] = bool(all(gate_pass))
    return out


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def command_all(args: argparse.Namespace) -> None:
    command_upstream(args)
    command_easy_sweep(args)
    command_mmpose(args)
    command_host(args)
    command_ap(args)
    command_gates(args)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    parser.add_argument("command", choices=("upstream", "easy-sweep", "mmpose", "host", "ap", "gates", "all"))
    parser.add_argument("--work", default=None, help=f"harness work folder (or {common.ENV_WORK})")
    parser.add_argument("--results", default=None, help=f"results folder (or {ENV_RESULTS})")
    parser.add_argument("--easy-vitpose", default=None, help=f"easy_ViTPose clone (or {ENV_EASY})")
    parser.add_argument("--interim", default=None, help=f"interim export folder (or {common.ENV_INTERIM})")
    parser.add_argument("--weights", default=None, help=f"weights folder (or {common.ENV_WEIGHTS})")
    parser.add_argument("--gpu-lock", default=None, help=f"GPU lock folder (or {common.ENV_GPU_LOCK})")
    parser.add_argument("--coco-root", type=Path, default=common.COCO_ROOT_DEFAULT)
    parser.add_argument("--only-provider", choices=("cuda", "cpu"), default=None, help="host: run one provider only")
    parser.add_argument("--only-set", choices=("cpuset", "full"), default=None,
                        help="upstream, host: run one person set only")
    parser.add_argument("--only-family", choices=tuple(FAMILIES), default=None,
                        help="upstream, ap: run one family only")
    parser.add_argument("--threads", type=int, default=None,
                        help="upstream, mmpose: limit the torch CPU threads of the worker container")
    parser.add_argument("--cpu-threads", type=int, default=None,
                        help="host: ONNX Runtime threads of the CPU-provider runs (default: all cores)")
    parser.add_argument("--force", action="store_true", help="run a step again when its result exists")
    args = parser.parse_args()
    args.coco_root = Path(args.coco_root).resolve()
    {"upstream": command_upstream, "easy-sweep": command_easy_sweep, "mmpose": command_mmpose,
     "host": command_host, "ap": command_ap, "gates": command_gates, "all": command_all}[args.command](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
