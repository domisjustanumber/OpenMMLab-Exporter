"""Parity check of the proposal ``affine-crop-matrix`` (part 5): the float32 warp matrix ``M`` of
``pre.resize.affine_person_crop`` against mmpose v1.3.2.

This file uses ASD-STE100 Simplified Technical English.

Purpose. The skellytracker proposal bundle ``proposal-affine-crop-matrix@openmmlab-exporter`` changes
the text of ``M``: float32 steps and three float32 point pairs, as mmpose v1.3.2 ``bbox_xyxy2cs``,
``TopdownAffine`` and ``get_warp_matrix`` do. This script measures the gated quantities of part 5 of
that proposal:

- G0 (pass gate): each aspect branch of Behaviour runs (``w > h * a`` and its ``else``) on each run.
- G1 (pass gate): the ``M`` of the bundle reference file equals the upstream ``M`` bit for bit, and its
  centre and crop size equal the upstream ``input_center`` and ``input_scale``, for each person.
- G2 (control): the exact-math ``M`` of the current text differs from the upstream ``M`` by more than
  ``VECTOR_ATOL`` (1e-6, the ``compare`` atol of the new vector cases) for at least one person of
  each run. Float64 noise alone (down to 1.6e-15) does not meet this rule. The script records the
  count and the maximum. The exact-math ``M`` comes from the committed exporter host
  (``onnx_runtime.preprocess.affine_crop_geometry``). If G2 fails, the run cannot see the change.
- G3 (control): on the host OpenCV, the crop with the exact-math ``M`` differs from the crop with the
  upstream ``M`` in at least one crop of each run. The script records the count and the maximum
  grey-level difference.

It also records, with no gate:

- R0: the exporter host crop against the warp with the exact-math ``M`` (expect 0: the same call).
- R1: the host crop with the bundle ``M`` against the container reference crop and the SHA-256 of the
  upstream crop (OpenCV 5.x on the host and 4.5.4 in the container).
- R2: the inverse of each ``M`` on the upstream crop-space keypoints against the upstream source
  keypoints (the Inverse text does not change).
- R3: on the host OpenCV, the crop with the bundle ``M`` against the crop with the upstream ``M``.
  R3 cannot differ when G1 passes, because the same ``M`` goes to the same ``cv2.warpAffine`` call.
  Thus R3 is not a gate.

Each result also has the values for the 318 persons of ``pose_parity_boxes.json``.

Inputs. The script reads existing upstream dumps of ``pose_parity_mmpose_worker.py`` (format
``pose-parity-dump-1``, box rule ``f32_xyxy``): ``job.json``, ``upstream/dump.json`` (the upstream
``M``, centre and scale of each person), the arrays ``crop_reference``, ``crop_sha256``,
``<mode>.kpt_crop`` and ``<mode>.kpt_src``, and the host image cache (``<id:012d>.npy``, BGR uint8,
checked against the ``image_sha256`` of the job). It runs no container and no ONNX file. CPU only.

Commands (Python: ``uv run python``):

1. ``gates --out <folder> --reference <bundle reference file>`` writes ``gates.json`` one time. It
   refuses an existing file. It records the SHA-256 of this script and of the reference file.
2. ``measure --out <folder> --reference <bundle reference file> --images <image folder>
   --runs <run folder> [<run folder> ...] [--boxset <file>] [--limit N]`` checks that ``gates.json``
   holds the gates of this script, the SHA-256 of this script and the SHA-256 of the reference file.
   Then it writes ``<run name>.json`` for each run and ``summary.json``. ``--limit`` takes the first
   N persons of each run (a smoke test; a limited run is not evidence).

An evidence run (no ``--limit``) has more rules. This script and each repository file of the check
must be committed with no change. The output folder must hold only ``gates.json``. A folder with an
evidence ``summary.json`` refuses each later ``measure`` command, also a smoke test.

Rules (``AGENTS.md``). The script imports only committed exporter code (``onnx_runtime.preprocess``,
``decisions/scripts/pose_parity_common.py``) and the bundle reference file by its path. The output
folder must be outside the repository. A result file holds no host path, no host name and no user
name: the run folders appear by their names only. The reference file appears by its path in the
bundle, with the bundle ID and its SHA-256. The upstream source record keeps only the commit, the
version and the file hashes.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import pose_parity_common as ppc  # noqa: E402  (decisions/scripts; it puts the repo root on sys.path)
from onnx_runtime.preprocess import affine_crop_geometry, affine_person_crop  # noqa: E402

FORMAT = "affine-crop-matrix-check-2"
PROPOSAL = "proposal-affine-crop-matrix@openmmlab-exporter"
SECTION = "pre.resize.affine_person_crop"
REFERENCE_BUNDLE_PATH = "payload/reference/pre_resize_affine_person_crop.py"
"""The path of the reference file in the proposal bundle. A result file never names the local path."""
EXPAND_RATIO = 1.25
"""The ``crop_policy.expand_ratio`` of the RTMW, RTMPose Halpe26 and DWPose sidecars (mmpose default)."""
INTERPOLATION = "linear"
PAD_VALUE = 0
VECTOR_ATOL = 1e-6
"""The ``compare`` atol of the new forward vector cases. G2 counts the persons above it."""
EXPORTER_HOST = "OpenMMLab-Exporter onnx_runtime/preprocess.py::affine_crop_geometry"

GATES: dict[str, dict[str, Any]] = {
    "G0": {
        "kind": "pass gate",
        "quantity": "persons of each aspect branch (w > h * a: 'h'; else: 'w') on each run",
        "rule": ">= 1 for each branch",
        "source": "Parity, 'Use more than one test image. Each branch of the changed algorithm must run on at least "
                  "one image' (change-proposal template, part 5). maintain_aspect_ratio false has no upstream "
                  "model; the vectors cover it.",
    },
    "G1": {
        "kind": "pass gate",
        "quantity": "persons whose bundle M equals the upstream M bit for bit, with the centre and the crop size "
                    "equal to input_center and input_scale",
        "rule": "== persons (max abs difference of M is 0)",
        "source": "proposal part 2.3: for a float32 box and maintain_aspect_ratio true, the float32 steps give the M "
                  "of mmpose v1.3.2 bit for bit with cv2.getAffineTransform (bbox_xyxy2cs, "
                  "TopdownAffine._fix_aspect_ratio, get_warp_matrix)",
    },
    "G2": {
        "kind": "control",
        "quantity": "persons whose exact-math M of the current text (" + EXPORTER_HOST + ") differs from the "
                    "upstream M by more than 1e-6 (max abs difference of the 6 values); the maximum is recorded",
        "rule": ">= 1 on each run (else the run cannot see the change; float64 noise alone does not count)",
        "source": "proposal part 1: the current text gives M in exact math; mmpose rounds in float32. 1e-6 is the "
                  "compare atol of the new forward vector cases (part 4).",
    },
    "G3": {
        "kind": "control",
        "quantity": "crops (host OpenCV, cv2.warpAffine linear, constant border 0) with the exact-math M that "
                    "differ from the crop with the upstream M; max grey-level difference",
        "rule": "count >= 1 on each run; the count and the maximum are recorded",
        "source": "proposal part 1: on one OpenCV build the exact-math M changes the crop (secondary measurement: "
                  "1 grey level on 289 of 318 COCO boxes)",
    },
}
RECORDS = {
    "R0": "the exporter host crop (onnx_runtime.preprocess.affine_person_crop) against the reference warp with "
          "the exact-math M: crops that differ (expect 0: the same OpenCV call)",
    "R1": "the host crop with the bundle M against the container reference crop (OpenCV 4.5.4) and the SHA-256 of "
          "the upstream crop: crops equal, max grey-level difference",
    "R2": "the inverse of each M (cv2.invertAffineTransform, float64) on the upstream kpt_crop, against the "
          "upstream kpt_src (float32): max abs difference in source pixels",
    "R3": "the host crop with the bundle M against the host crop with the upstream M: crops that differ. It cannot "
          "differ when G1 passes (the same M goes to the same cv2.warpAffine call), so it is not a gate.",
}
UPSTREAM_SOURCE_KEYS = ("repo", "commit", "tracked_changes", "installed_version", "installed_files_equal_clone")


# ---------------------------------------------------------------------------
# Basics
# ---------------------------------------------------------------------------


def load_reference(path: Path) -> Any:
    """Load the bundle reference file by its path (it imports no other section module).

    The load writes no ``__pycache__`` folder into the bundle.
    """
    spec = importlib.util.spec_from_file_location("affine_crop_matrix_reference", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load the reference file {path.name}")
    module = importlib.util.module_from_spec(spec)
    before = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = before
    return module


def reference_record(path: Path) -> dict[str, Any]:
    """The reference file by its path in the bundle, the bundle ID and the SHA-256. No local path."""
    return {"bundle": PROPOSAL, "path": REFERENCE_BUNDLE_PATH, "sha256": ppc.sha256_file(path), "section": SECTION}


def upstream_source_record(source: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """The upstream source of a dump: the commit, the version and the file hashes only.

    The dump also names the clone folder and the installed package folder of the container. The
    result file leaves them out.
    """
    if source is None:
        return None
    record = {key: source[key] for key in UPSTREAM_SOURCE_KEYS if key in source}
    record["files"] = {name: {"sha256": entry.get("installed_sha256"), "equal": entry.get("equal")}
                       for name, entry in (source.get("files") or {}).items()}
    return record


def host_record() -> dict[str, Any]:
    import platform

    import cv2

    return {"python": platform.python_version(), "numpy": np.__version__, "opencv": cv2.__version__}


def script_files() -> list[Path]:
    """The files of the check that are in the repository (a draft copy outside it is left out)."""
    files = [Path(__file__).resolve(), ppc.REPO / "onnx_runtime" / "preprocess.py"]
    return [path for path in files if ppc.REPO in path.resolve().parents]


def script_record() -> dict[str, Any]:
    """The SHA-256 of this script, also when it runs from outside the repository (a draft)."""
    path = Path(__file__).resolve()
    inside = ppc.REPO in path.parents
    return {"name": path.relative_to(ppc.REPO).as_posix() if inside else path.name,
            "sha256": ppc.sha256_file(path), "in_repo": inside}


# ---------------------------------------------------------------------------
# Gates
# ---------------------------------------------------------------------------


def command_gates(args: argparse.Namespace) -> int:
    out = Path(args.out)
    ppc.check_outside_repo(out, "--out")
    path = out / "gates.json"
    if path.exists():
        raise SystemExit("gates.json exists. The gates are written one time, before the measurement.")
    reference = Path(args.reference)
    payload = {
        "format": FORMAT,
        "created_utc": ppc.utc_now(),
        "proposal": PROPOSAL,
        "section": SECTION,
        "reference": reference_record(reference),
        "gates": GATES,
        "records": RECORDS,
        "settings": {"expand_ratio": EXPAND_RATIO, "maintain_aspect_ratio": True, "interpolation": INTERPOLATION,
                     "pad_value": PAD_VALUE, "box_rule": "f32_xyxy", "vector_atol": VECTOR_ATOL},
        "script": script_record(),
        "repo": ppc.repo_record(script_files()),
    }
    ppc.write_json(path, payload)
    ppc.log(f"wrote gates.json ({payload['created_utc']})")
    return 0


def check_gates(out: Path, reference: Path) -> dict[str, Any]:
    """Refuse a measurement whose gates.json is not the gates.json of this script and this reference file."""
    path = out / "gates.json"
    if not path.is_file():
        raise SystemExit("gates.json is missing. Run the command gates before the measurement.")
    gates = ppc.read_json(path)
    if gates.get("format") != FORMAT or gates.get("gates") != GATES or gates.get("records") != RECORDS:
        raise SystemExit("gates.json does not hold the gates of this script")
    if gates.get("script", {}).get("sha256") != ppc.sha256_file(Path(__file__).resolve()):
        raise SystemExit("this script is not the script that wrote gates.json")
    if gates["reference"]["sha256"] != ppc.sha256_file(reference):
        raise SystemExit("the reference file is not the file of gates.json")
    return gates


def check_output(out: Path, evidence: bool) -> None:
    """Refuse to replace an evidence result. An evidence run needs a folder with only gates.json."""
    summary = out / "summary.json"
    if summary.is_file() and ppc.read_json(summary).get("evidence"):
        raise SystemExit("summary.json of an evidence run exists in --out. Use a new folder.")
    if evidence:
        others = sorted(entry.name for entry in out.iterdir() if entry.name != "gates.json")
        if others:
            raise SystemExit(f"an evidence run needs a folder with only gates.json; found {', '.join(others)}")


def check_committed() -> dict[str, Any]:
    """An evidence run: this script and each repository file of the check are committed with no change."""
    record = ppc.repo_record(script_files())
    if not script_record()["in_repo"]:
        raise SystemExit("an evidence run needs the committed script in decisions/scripts/, not a draft copy")
    states = {name: entry["git"] for name, entry in record["files"].items()}
    changed = sorted(name for name, state in states.items() if state != "committed")
    if changed:
        raise SystemExit(f"an evidence run needs committed files with no change; not committed: {', '.join(changed)}")
    return record


# ---------------------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------------------


class Images:
    """The host image cache: ``<id:012d>.npy`` BGR uint8, checked against the job hash one time."""

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self.checked: dict[int, str] = {}
        self.last: tuple[int, np.ndarray] | None = None

    def get(self, image_id: int, sha256: str) -> np.ndarray:
        if self.last is not None and self.last[0] == image_id:
            return self.last[1]
        image = np.load(self.folder / f"{int(image_id):012d}.npy")
        if image_id not in self.checked:
            found = ppc.sha256_array(image)
            if found != sha256:
                raise SystemExit(f"image {image_id}: the cache does not hold the image of the job")
            self.checked[image_id] = found
        self.last = (image_id, image)
        return image


def aspect_branch(ref: Any, box: Sequence[float], target_hw: Sequence[int]) -> str:
    """'h' when w > h * a (the h branch of Behaviour), else 'w'. Uses the float32 values of the reference."""
    c_x, c_y, w, h = ref.crop_size(box, target_hw, EXPAND_RATIO, False)
    a = np.float32(int(target_hw[1]) / int(target_hw[0]))
    return "h" if w > h * a else "w"


def new_stats() -> dict[str, Any]:
    return {
        "persons": 0,
        "branch": {"h": 0, "w": 0},
        "g1_equal": 0, "g1_matrix_max_abs": 0.0,
        "g2_matrix_max_abs": 0.0, "g2_persons_above_atol": 0, "g2_persons_differ_at_all": 0,
        "g3_crops_differ": 0, "g3_max_abs": 0, "g3_pixels_differ": 0,
        "r0_crops_differ": 0,
        "r1_crops_equal": 0, "r1_max_abs": 0, "r1_compared": 0, "r1_sha_equal": 0, "r1_sha_compared": 0,
        "r2_ref_max_px": 0.0, "r2_exact_max_px": 0.0, "r2_points": 0,
        "r3_crops_differ": 0, "r3_max_abs": 0,
    }


def add(stats: dict[str, Any], row: Mapping[str, Any]) -> None:
    stats["persons"] += 1
    stats["branch"][row["branch"]] += 1
    stats["g1_equal"] += int(row["g1_equal"])
    stats["g1_matrix_max_abs"] = max(stats["g1_matrix_max_abs"], row["g1_matrix_max_abs"])
    stats["g2_matrix_max_abs"] = max(stats["g2_matrix_max_abs"], row["g2_matrix_max_abs"])
    stats["g2_persons_above_atol"] += int(row["g2_matrix_max_abs"] > VECTOR_ATOL)
    stats["g2_persons_differ_at_all"] += int(row["g2_matrix_max_abs"] > 0)
    stats["g3_crops_differ"] += int(row["g3_max_abs"] > 0)
    stats["g3_max_abs"] = max(stats["g3_max_abs"], row["g3_max_abs"])
    stats["g3_pixels_differ"] += row["g3_pixels_differ"]
    stats["r0_crops_differ"] += int(row["r0_max_abs"] > 0)
    if row["r1_max_abs"] is not None:
        stats["r1_compared"] += 1
        stats["r1_crops_equal"] += int(row["r1_max_abs"] == 0)
        stats["r1_max_abs"] = max(stats["r1_max_abs"], row["r1_max_abs"])
    if row["r1_sha_equal"] is not None:
        stats["r1_sha_compared"] += 1
        stats["r1_sha_equal"] += int(row["r1_sha_equal"])
    if row["r2_points"]:
        stats["r2_points"] += row["r2_points"]
        stats["r2_ref_max_px"] = max(stats["r2_ref_max_px"], row["r2_ref_max_px"])
        stats["r2_exact_max_px"] = max(stats["r2_exact_max_px"], row["r2_exact_max_px"])
    stats["r3_crops_differ"] += int(row["r3_max_abs"] > 0)
    stats["r3_max_abs"] = max(stats["r3_max_abs"], row["r3_max_abs"])


def max_abs(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.abs(a.astype(np.int16) - b.astype(np.int16)).max())


def inverse_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    import cv2

    inverse = cv2.invertAffineTransform(np.asarray(matrix, dtype=np.float64))
    return np.asarray(points, dtype=np.float64) @ inverse[:, :2].T + inverse[:, 2]


def keypoint_mode(dump: ppc.Dump) -> str | None:
    for mode in dump.modes:
        if dump.has(f"{mode}.kpt_crop") and dump.has(f"{mode}.kpt_src"):
            return mode
    return None


def measure_run(folder: Path, ref: Any, images: Images, subset: set[str], limit: int | None) -> dict[str, Any]:
    dump = ppc.Dump(folder)
    if dump.upstream_kind != "mmpose1":
        raise SystemExit(f"{folder.name}: the check needs an mmpose 1.x dump")
    if dump.meta.get("box_rule") != "f32_xyxy":
        raise SystemExit(f"{folder.name}: the check needs the box rule f32_xyxy")
    job_persons = dump.job["persons"]
    persons = dump.persons if limit is None else dump.persons[:limit]
    has_reference_crop = dump.has("crop_reference")
    has_sha = dump.has("crop_sha256")
    mode = keypoint_mode(dump)
    stats_all, stats_subset = new_stats(), new_stats()
    worst: dict[str, Any] = {"g2": None, "g3": None}
    aspect_ratios: set[float] = set()
    for index, person in enumerate(persons):
        job = job_persons[index]
        if job["person_id"] != person["person_id"]:
            raise SystemExit(f"{folder.name}: the job and the dump have another person order")
        tw, th = (int(value) for value in person["input_size"])
        target_hw = [th, tw]
        aspect_ratios.add(tw / th)
        box = [float(value) for value in person["bbox_input_xyxy_f32"]]
        upstream_m = np.asarray(person["warp"]["matrix"], dtype=np.float64)

        geometry = ref.crop_geometry(box, target_hw, {"expand_ratio": EXPAND_RATIO, "maintain_aspect_ratio": True})
        ref_m = np.asarray(geometry["matrix"], dtype=np.float64)
        g1_max = float(np.abs(ref_m - upstream_m).max())
        g1_equal = (bool(np.array_equal(ref_m, upstream_m))
                    and geometry["center"] == [float(v) for v in person["input_center"]]
                    and [geometry["crop_w"], geometry["crop_h"]] == [float(v) for v in person["input_scale"]])

        resize = {"method": "affine_person_crop", "interpolation": INTERPOLATION,
                  "crop_policy": {"expand_ratio": EXPAND_RATIO, "maintain_aspect_ratio": True, "pad_value": PAD_VALUE}}
        exact_m = affine_crop_geometry(box, (th, tw), resize).matrix
        g2_max = float(np.abs(exact_m - upstream_m).max())

        image = images.get(int(job["image_id"]), job["image_sha256"])
        crop_ref = ref.warp_image(image, ref_m, target_hw, INTERPOLATION, PAD_VALUE)
        crop_up = ref.warp_image(image, upstream_m, target_hw, INTERPOLATION, PAD_VALUE)
        crop_exact = ref.warp_image(image, exact_m, target_hw, INTERPOLATION, PAD_VALUE)
        crop_host, _meta = affine_person_crop(image, box, (th, tw), resize)

        r1 = None
        if has_reference_crop:
            r1 = max_abs(crop_ref, np.asarray(dump.array("crop_reference")[index]))
        sha_equal = None
        if has_sha:
            sha_equal = ppc.sha256_array(crop_ref) == bytes(np.asarray(dump.array("crop_sha256")[index])).hex()
        r2_points, r2_ref, r2_exact = 0, 0.0, 0.0
        if mode is not None:
            kpt_crop = np.asarray(dump.array(f"{mode}.kpt_crop")[index], dtype=np.float64)
            kpt_src = np.asarray(dump.array(f"{mode}.kpt_src")[index], dtype=np.float64)
            r2_points = int(kpt_crop.shape[0])
            r2_ref = float(np.abs(inverse_points(kpt_crop, ref_m) - kpt_src).max())
            r2_exact = float(np.abs(inverse_points(kpt_crop, exact_m) - kpt_src).max())

        g3_diff = np.abs(crop_exact.astype(np.int16) - crop_up.astype(np.int16))
        row = {
            "branch": aspect_branch(ref, box, target_hw),
            "g1_equal": g1_equal, "g1_matrix_max_abs": g1_max,
            "g2_matrix_max_abs": g2_max,
            "g3_max_abs": int(g3_diff.max()), "g3_pixels_differ": int(np.count_nonzero(g3_diff)),
            "r0_max_abs": max_abs(crop_host, crop_exact),
            "r1_max_abs": r1, "r1_sha_equal": sha_equal,
            "r2_points": r2_points, "r2_ref_max_px": r2_ref, "r2_exact_max_px": r2_exact,
            "r3_max_abs": max_abs(crop_ref, crop_up),
        }
        add(stats_all, row)
        if person["person_id"] in subset:
            add(stats_subset, row)
        for key, value in (("g2", g2_max), ("g3", row["g3_max_abs"])):
            if worst[key] is None or value > worst[key]["value"]:
                worst[key] = {"value": value, "person_id": person["person_id"], "box": box, "target_hw": target_hw}
        if (index + 1) % 1000 == 0:
            ppc.log(f"{folder.name}: {index + 1} of {len(persons)} persons")
    return {
        "run": folder.name,
        "family": dump.meta.get("family"),
        "size_key": dump.meta.get("size_key"),
        "target_hw": dump.job.get("run", {}).get("input_hw"),
        "aspect_ratios_w_over_h": sorted(aspect_ratios),
        "upstream": {"source": upstream_source_record(dump.meta.get("upstream_source")),
                     "environment": dump.meta.get("environment"),
                     "worker_sha256": dump.meta.get("worker_sha256"), "job_sha256": dump.meta.get("job_sha256")},
        "limit": limit,
        "keypoint_mode": mode,
        "all": stats_all,
        "boxset_318": stats_subset,
        "worst": worst,
    }


def evaluate(result: Mapping[str, Any]) -> dict[str, Any]:
    s = result["all"]
    return {
        "G0": s["branch"]["h"] >= 1 and s["branch"]["w"] >= 1,
        "G1": s["g1_equal"] == s["persons"] and s["g1_matrix_max_abs"] == 0.0,
        "G2": s["g2_persons_above_atol"] >= 1,
        "G3": s["g3_crops_differ"] >= 1,
    }


def command_measure(args: argparse.Namespace) -> int:
    out = Path(args.out)
    ppc.check_outside_repo(out, "--out")
    reference = Path(args.reference)
    evidence = args.limit is None
    gates = check_gates(out, reference)
    runs_in = [Path(folder) for folder in args.runs]
    check_output(out, evidence)
    repo = check_committed() if evidence else ppc.repo_record(script_files())
    ref = load_reference(reference)
    boxset = ppc.load_boxset(Path(args.boxset))
    subset = {person["person_id"] for person in boxset["persons"]}
    images = Images(Path(args.images))
    runs = []
    for folder in runs_in:
        ppc.log(f"measure {folder.name}")
        result = measure_run(folder, ref, images, subset, args.limit)
        result["gates"] = evaluate(result)
        ppc.write_json(out / f"{folder.name}.json", result)
        runs.append(result)
    passed = all(all(run["gates"][g] for g in ("G0", "G1")) for run in runs)
    controls = all(all(run["gates"][g] for g in ("G2", "G3")) for run in runs)
    summary = {
        "format": FORMAT,
        "created_utc": ppc.utc_now(),
        "gates_created_utc": gates["created_utc"],
        "gates_sha256": ppc.sha256_file(out / "gates.json"),
        "reference": reference_record(reference),
        "boxset": {"file": Path(args.boxset).name, "sha256": ppc.sha256_file(Path(args.boxset)),
                   "persons": len(subset)},
        "limit": args.limit,
        "evidence": evidence,
        "host": host_record(),
        "script": script_record(),
        "repo": repo,
        "runs": [{"run": run["run"], "persons": run["all"]["persons"], "gates": run["gates"],
                  "aspect_ratios_w_over_h": run["aspect_ratios_w_over_h"],
                  "g2_persons_above_atol": run["all"]["g2_persons_above_atol"],
                  "g2_matrix_max_abs": run["all"]["g2_matrix_max_abs"],
                  "g3_crops_differ": run["all"]["g3_crops_differ"], "g3_max_abs": run["all"]["g3_max_abs"],
                  "r0_crops_differ": run["all"]["r0_crops_differ"],
                  "r1_crops_equal": run["all"]["r1_crops_equal"], "r1_max_abs": run["all"]["r1_max_abs"],
                  "r2_ref_max_px": run["all"]["r2_ref_max_px"], "r2_exact_max_px": run["all"]["r2_exact_max_px"],
                  "r3_crops_differ": run["all"]["r3_crops_differ"]} for run in runs],
        "result": ("pass" if passed and controls else "fail") if evidence else "smoke test (not evidence)",
    }
    ppc.write_json(out / "summary.json", summary)
    ppc.log(f"result: {summary['result']}")
    return 0 if passed and controls else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    gates = commands.add_parser("gates", help="write gates.json one time, before the measurement")
    gates.add_argument("--out", required=True, help="the result folder (outside the repository)")
    gates.add_argument("--reference", required=True, help="the bundle reference file pre_resize_affine_person_crop.py")
    measure = commands.add_parser("measure", help="measure the gated quantities")
    measure.add_argument("--out", required=True, help="the result folder with gates.json")
    measure.add_argument("--reference", required=True, help="the bundle reference file (the file of gates.json)")
    measure.add_argument("--images", required=True, help="the host image cache of the dumps (<id:012d>.npy)")
    measure.add_argument("--runs", nargs="+", required=True, help="the run folders of the upstream dumps")
    measure.add_argument("--boxset", default=str(ppc.BOXSET_CPU), help="the 318-person box set (pose_parity_boxes.json)")
    measure.add_argument("--limit", type=int, default=None, help="the first N persons of each run (smoke test)")
    args = parser.parse_args(argv)
    return command_gates(args) if args.command == "gates" else command_measure(args)


if __name__ == "__main__":
    raise SystemExit(main())
