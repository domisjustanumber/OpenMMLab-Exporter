"""Parity check of the proposal ``affine-crop-rotated-roi`` (part 5): the rotated ROI crop of
``pre.resize.affine_crop`` against mmpose v1.3.2.

This file uses ASD-STE100 Simplified Technical English.

Purpose. The skellytracker proposal bundle ``proposal-affine-crop-rotated-roi@openmmlab-exporter``
lets the affine crop take an ROI ``(c_x, c_y, w, h, rotation)``. The second warp point, and for
``maintain_aspect_ratio: false`` the third, turn with the rotation in float64, with one rounding to
float32 (the form of mmpose ``get_warp_matrix``). skellytracker ADR-G3FA accepts the proposal on one
condition: this check is committed and run, and the pass gates G1, G2 and G3 pass. The gates are
those of part 5 of version 1 of the bundle:

- G1 (pass gate): for rotation 0, the ``M``, the centre and the crop size of the bundle reference
  file equal those of the landed reference file ``pre_resize_affine_person_crop.py`` bit for bit,
  on the boxes of the OpenMMLab-Exporter ADR-6A8S run (the 6352 COCO val2017 persons and the 18
  synthetic boxes of ``pose_parity_boxes.json``), for the targets 256x192 and 384x288 and both values
  of ``maintain_aspect_ratio``. It runs on the host.
- G2 (pass gate): on each box of G1 with 8 rotations (``-π + k π / 4``, k = 0 to 7) and with both
  values of ``maintain_aspect_ratio``, the ``M`` of the bundle reference file equals the ``M`` of
  mmpose v1.3.2 ``get_warp_matrix`` with ``rot = degrees(r)``, bit for bit. The gate compares the two
  in one environment: the container. The host ``M`` against the container ``M`` is a record.
- G3 (pass gate): in the container (one OpenCV build), the crop of the bundle reference file
  (``affine_crop``) equals the crop of mmpose ``TopdownAffine`` with ``bbox_rotation``, max abs diff
  0. Data: the 10 images and the 49 persons of the RTMW parity run (``rtmw_parity.py``), each
  rotation of G2, ``maintain_aspect_ratio: true`` (``TopdownAffine`` always fixes the aspect ratio),
  for the input sizes 256x192 (RTMW m) and 384x288 (RTMW x-384).
- G4 (control): the final RTMW keypoints of the sidecar path on the rotated crops of G3, against the
  upstream, with the rule of gate G5 of the RTMW parity run (OpenMMLab-Exporter ADR-0053; path B):
  the published b3 ONNX file (fp32 and fp16) on the upstream tensor, ``decode_simcc`` of the
  exporter host, and the Inverse of the bundle reference file (the inverse of the bundle ``M``). The
  upstream final keypoints are mmpose's decode in model-input pixels, mapped back with the inverse
  of the upstream ``M``. mmpose ``add_pred_to_datasample`` maps back with the centre and the scale
  only and leaves out the rotation, so its own final keypoints are not a reference for a rotation
  that is not 0. The script records their distance (R2).

Records (no gate): R1, the host bundle ``M`` against the container upstream ``M`` of G2; R2, mmpose's
own final keypoints against the rotation-aware upstream keypoints; R3, the coverage (the aspect
branch of each box, the rotations).

Commands (from the repository root, Python ``uv run python``):

1. ``gates --out <folder> --reference <bundle reference file>`` writes ``gates.json`` one time. It
   refuses an existing file. It records the SHA-256 of this script, of the worker and of the
   reference file. The reference file must have the SHA-256 that the user approved.
2. ``run --out <folder> --reference <bundle reference file> --landed <skellytracker reference folder>
   [--coco <COCO root>] [--image <docker image>] [--smoke]`` does G1 on the host, writes the job,
   runs the worker in the container (G2, G3), runs G4 on the host GPU and writes ``summary.json``.
   ``--smoke`` takes 50 boxes for G1 and G2, one image and one size: a smoke run is not evidence.

An evidence run (no ``--smoke``) needs these rules: this script, the worker and the two imported
decided scripts are committed with no change; the output folder holds only ``gates.json``.

Rules (``AGENTS.md``). The host imports no mmpose and no torch. The ONNX sessions use
``onnx_runtime.session.create_session`` (``ort.preload_dlls()`` first; TF32 on). The output folder
must be outside the repository. The results hold no host path, no host name and no user name.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "decisions" / "scripts"
for _path in (REPO, SCRIPTS):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import rtmw_parity as rp  # noqa: E402  (decided script: the image set of the RTMW parity run)

FORMAT = "affine-crop-rotated-check-1"
PROPOSAL = "proposal-affine-crop-rotated-roi@openmmlab-exporter"
SECTION = "pre.resize.affine_crop"
REFERENCE_BUNDLE_PATH = "reference/pre_resize_affine_crop.py"
APPROVED_REFERENCE_SHA256 = "d6a5dc294908963a1ee7486a50b59c656a851ef1d262f12e3ad77da7a30e686a"
"""The SHA-256 of the bundle reference file of version 1, which the user approved (skellytracker ADR-G3FA)."""
LANDED_MODULE = "pre_resize_affine_person_crop"
WORKER = SCRIPTS / "affine_crop_rotated_worker.py"
IMPORTED = (SCRIPTS / "rtmw_parity.py", SCRIPTS / "rtmw_parity_worker.py")
HOST_CODE = ("onnx_runtime/simcc.py", "onnx_runtime/session.py", "onnx_runtime/providers.py", "uv.lock")
DEFAULT_IMAGE = rp.DEFAULT_IMAGE
DEFAULT_COCO = rp.DEFAULT_COCO
EXPORTS = rp.EXPORTS
EXPAND_RATIO = 1.25
TARGETS = ((256, 192), (384, 288))
ROTATIONS = tuple(-math.pi + k * math.pi / 4 for k in range(8))
"""The 8 rotations of G2, in radians. k = 4 gives 0.0 exactly."""
ROTATIONS_DEG = tuple(math.degrees(r) for r in ROTATIONS)
SIZES = ("m", "x-384")
PRECISIONS = ("fp32", "fp16")
BATCH = 3
UNPROJ_ULPS = 16
"""G4 (c): the coordinate tolerance ``B`` in float32 spacings, as gate G5 of the RTMW parity run."""
SMOKE_BOXES = 50

GATES: dict[str, dict[str, Any]] = {
    "G1": {"kind": "pass gate",
           "quantity": "ROIs (box x target x maintain_aspect_ratio, rotation 0) whose bundle M, centre and crop size "
                       "equal those of the landed reference file bit for bit",
           "rule": "== ROIs",
           "source": "proposal part 2.3, the note 'For rotation 0'; part 5 of version 1"},
    "G2": {"kind": "pass gate",
           "quantity": "ROIs (box x target x maintain_aspect_ratio x 8 rotations) whose bundle M equals the mmpose "
                       "v1.3.2 get_warp_matrix M with rot = degrees(r) bit for bit, in the container",
           "rule": "== ROIs",
           "source": "proposal part 2.3, the last paragraph of Behaviour; part 5 of version 1"},
    "G3": {"kind": "pass gate",
           "quantity": "crops (person x rotation x input size) whose bundle crop equals the TopdownAffine crop with "
                       "bbox_rotation, in the container",
           "rule": "== crops, max abs diff 0",
           "source": "the same M and the same cv2.warpAffine call (INTER_LINEAR, constant border 0); part 5 of "
                     "version 1"},
    "G4": {"kind": "control",
           "quantity": "keypoints of the rotated crops (RTMW m and x-384, fp32 and fp16, path B) that break the G5 rule "
                       "of the RTMW parity run",
           "rule": "per keypoint, r = max(r_x, r_y), the largest |ONNX - upstream| of its raw rows: (a) |score diff| "
                   "<= r; (b) a sign change of score <= 0 only with |upstream score| <= r; (c) same bin: coordinate "
                   "within B = 16 * spacing(float32(m)); (d) other bin: upstream row values of the two bins differ by "
                   "<= 2 r_axis. Expect 0 keypoints",
           "source": "OpenMMLab-Exporter ADR-0053, gate G5 of rtmw_parity.py; part 5 of version 1"},
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def log(message: str) -> None:
    print(message, flush=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git(*args: str, cwd: Path = REPO) -> str:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()


def committed(paths: Sequence[Path]) -> dict[str, bool]:
    """True for each file that git tracks with no change in the work tree."""
    result = {}
    for path in paths:
        rel = path.resolve().relative_to(REPO).as_posix()
        tracked = bool(git("ls-files", rel))
        result[rel] = tracked and not git("status", "--porcelain", "--", rel)
    return result


def load_module(name: str, path: Path, extra: Sequence[Path] = ()) -> Any:
    for folder in extra:
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load {path.name}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def check_out_dir(out_dir: Path) -> None:
    resolved = out_dir.resolve()
    if resolved == REPO or REPO in resolved.parents:
        raise SystemExit("the output folder must be outside the repository")


def reference_check(reference: Path) -> str:
    sha = sha256_file(reference)
    if sha != APPROVED_REFERENCE_SHA256:
        raise SystemExit(f"the reference file has the SHA-256 {sha[:12]}..., not the approved file")
    return sha


def gates_payload(reference_sha: str) -> dict[str, Any]:
    return {"format": FORMAT, "proposal": PROPOSAL, "section": SECTION, "gates": GATES,
            "script_sha256": sha256_file(Path(__file__)), "worker_sha256": sha256_file(WORKER),
            "reference": {"bundle_path": REFERENCE_BUNDLE_PATH, "sha256": reference_sha},
            "rotations": list(ROTATIONS), "rotations_deg": list(ROTATIONS_DEG), "targets": [list(t) for t in TARGETS],
            "sizes": list(SIZES), "expand_ratio": EXPAND_RATIO}


# ---------------------------------------------------------------------------
# The boxes of G1 and G2
# ---------------------------------------------------------------------------


def box_set(coco_root: Path) -> list[dict[str, Any]]:
    """The 6352 COCO val2017 persons (non-crowd, at least one keypoint) and the 18 synthetic boxes.

    The box is ``float32`` of ``(x, y, x + w, y + h)`` (the ``f32_xyxy`` rule of ADR-6A8S).
    """
    annotations = json.loads((coco_root / rp.ANNOTATIONS).read_text(encoding="utf-8"))
    persons = []
    for item in annotations["annotations"]:
        if item["category_id"] == 1 and not item["iscrowd"] and item["num_keypoints"] > 0:
            x, y, w, h = (float(v) for v in item["bbox"])
            persons.append({"id": f"a{item['id']}", "synthetic": False, "source_xyxy": [x, y, x + w, y + h]})
    boxset = json.loads((SCRIPTS / "pose_parity_boxes.json").read_text(encoding="utf-8"))
    for person in boxset["persons"]:
        if person.get("synthetic"):
            persons.append({"id": person["person_id"], "synthetic": True,
                            "source_xyxy": [float(v) for v in person["source_xyxy"]]})
    for person in persons:
        person["box_f32"] = [float(np.float32(v)) for v in person["source_xyxy"]]
    return persons


def run_g1(bundle: Any, landed: Any, persons: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """G1: rotation 0, the bundle file against the landed file, with a box input and with an ROI input."""
    rois = equal = equal_roi = 0
    branches = {"h": 0, "w": 0}
    first_fail = None
    for t_h, t_w in TARGETS:
        a = np.float32(t_w / t_h)
        for maintain in (True, False):
            params = {"target_size": [t_h, t_w], "expand_ratio": EXPAND_RATIO, "maintain_aspect_ratio": maintain}
            for person in persons:
                box = person["box_f32"]
                want = landed.run(params, {"bbox_xyxy": box})
                got = bundle.run(params, {"bbox_xyxy": box})
                c_x, c_y, w, h, _ = bundle.roi_from_box(box)
                got_roi = bundle.run(params, {"roi": [float(c_x), float(c_y), float(w), float(h), 0.0]})
                rois += 1
                equal += int(got == want)
                equal_roi += int(got_roi == want)
                if got != want and first_fail is None:
                    first_fail = person["id"]
                if maintain and (t_h, t_w) == TARGETS[0]:
                    e = np.float32(EXPAND_RATIO)
                    branches["h" if w * e > h * e * a else "w"] += 1
    return {"rois": rois, "equal": equal, "equal_roi_input": equal_roi, "first_fail": first_fail,
            "pass": equal == rois and equal_roi == rois, "aspect_branch_256x192": branches}


def host_g2(bundle: Any, boxes: np.ndarray) -> np.ndarray:
    """R1: the bundle M of each G2 ROI on the host, in the order of the worker arrays."""
    out = np.zeros((len(TARGETS), 2, len(ROTATIONS), boxes.shape[0], 2, 3), np.float64)
    for t, (t_h, t_w) in enumerate(TARGETS):
        for a, maintain in enumerate((True, False)):
            policy = {"expand_ratio": EXPAND_RATIO, "maintain_aspect_ratio": maintain}
            for k, r in enumerate(ROTATIONS):
                for n in range(boxes.shape[0]):
                    c_x, c_y, w, h, _ = bundle.roi_from_box(boxes[n])
                    out[t, a, k, n] = bundle.crop_geometry((c_x, c_y, w, h, r), (t_h, t_w), policy)["matrix"]
    return out


# ---------------------------------------------------------------------------
# Container
# ---------------------------------------------------------------------------


def run_container(out_dir: Path, coco_root: Path, image: str, reference: Path, landed_dir: Path) -> dict[str, Any]:
    record = rp.image_record(image)
    if record["id"] is None:
        raise SystemExit(f"the image {image} is not available locally. This script does not pull an image.")
    command = [
        "docker", "run", "--rm", "--pull", "never", "--network", "none", "--gpus", "all", "--shm-size", "2g",
        "--entrypoint", "python3", "-w", "/tmp",
        "-e", "TZ=UTC", "-e", "PYTHONUNBUFFERED=1", "-e", "PYTHONDONTWRITEBYTECODE=1",
        "-v", f"{REPO}:/repo:ro",
        "-v", f"{coco_root.resolve()}:/coco:ro",
        "-v", f"{out_dir.resolve()}:/out",
        "-v", f"{reference.resolve().parent}:/bundle:ro",
        "-v", f"{landed_dir.resolve()}:/landed:ro",
        image,
        "/repo/" + WORKER.relative_to(REPO).as_posix(),
        "--job", "/out/rotated_job.json",
        "--out", "/out/worker",
    ]
    log(f"container: image {image} ({record['id']})")
    started = time.perf_counter()
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                               encoding="utf-8", errors="replace")
    assert process.stdout is not None
    for line in process.stdout:
        print(line, end="", flush=True)
    if process.wait() != 0:
        raise SystemExit("the worker failed")
    log(f"container: done in {time.perf_counter() - started:.0f} s")
    return record


# ---------------------------------------------------------------------------
# G4 on the host GPU
# ---------------------------------------------------------------------------


def spacing32(value: float) -> float:
    return float(np.spacing(np.float32(abs(value))))


def run_g4(out_dir: Path, bundle: Any, persons: Sequence[str], sizes: Sequence[str]) -> dict[str, Any]:
    from onnx_runtime.session import create_session
    from onnx_runtime.simcc import decode_simcc
    from rtmw.identity import BY_SIZE

    import cv2

    result: dict[str, Any] = {}
    for size in sizes:
        identity = BY_SIZE[size]
        target = (identity.input_height, identity.input_width)
        with np.load(out_dir / "worker" / f"upstream_{size}.npz") as data:
            up = {key: data[key] for key in data.files}
        keys = [(p, k) for p in persons for k in range(len(ROTATIONS))]
        result[size] = {}
        for precision in PRECISIONS:
            path = EXPORTS / f"rtmw-wholebody133-{size}_b{BATCH}_{precision}.onnx"
            bundle_session = create_session(path, provider="cuda", batch_size=BATCH)
            session = bundle_session.session
            input_meta = session.get_inputs()[0]
            in_dtype = np.float16 if input_meta.type == "tensor(float16)" else np.float32
            names = [item.name for item in session.get_outputs()]
            raws: list[tuple[np.ndarray, np.ndarray]] = []
            tensors = [up[f"{p}__r{k}__tensor"] for p, k in keys]
            for start in range(0, len(tensors), BATCH):
                part = list(tensors[start:start + BATCH])
                real = len(part)
                part += [np.zeros_like(part[0])] * (BATCH - real)
                out = session.run(names, {input_meta.name: np.stack(part).astype(in_dtype)})
                raws += [(np.asarray(out[0][i], np.float32), np.asarray(out[1][i], np.float32)) for i in range(real)]
            fails = {"a": 0, "b": 0, "c": 0, "d": 0}
            keypoints = bin_changes = 0
            max_pos_same_bin = 0.0
            r2 = {"rotation_0_max_px": 0.0, "rotation_not_0_max_px": 0.0}
            for (p, k), (raw_x, raw_y) in zip(keys, raws):
                prefix = f"{p}__r{k}__"
                ux, uy = up[prefix + "raw_x"], up[prefix + "raw_y"]
                r_x = np.abs(raw_x - ux).max(axis=-1)
                r_y = np.abs(raw_y - uy).max(axis=-1)
                r = np.maximum(r_x, r_y)
                side = decode_simcc(raw_x[None], raw_y[None], target)
                up_dec = decode_simcc(ux[None], uy[None], target)
                bins, model_xy, scores = side.bins[0], side.keypoints[0], side.scores[0]
                up_bins = up_dec.bins[0]
                up_scores = up[prefix + "score"].astype(np.float32)
                bundle_m = up[prefix + "bundle_matrix"]
                upstream_m = up[prefix + "upstream_matrix"]
                side_src = np.array([bundle.unproject(xy, bundle_m) for xy in model_xy])
                inv_up = cv2.invertAffineTransform(upstream_m)
                kc = up[prefix + "kpt_crop"].astype(np.float64)
                up_src = kc @ inv_up[:, :2].T + inv_up[:, 2]
                mm_src = up[prefix + "kpt_src_mmpose"].astype(np.float64)
                cs = up[prefix + "bundle_center_size"]
                m = max(abs(cs[0]), abs(cs[1]), cs[2], cs[3], float(np.abs(up_src).max()))
                tol = UNPROJ_ULPS * spacing32(m)
                for j in range(len(scores)):
                    keypoints += 1
                    if abs(float(scores[j]) - float(up_scores[j])) > r[j]:
                        fails["a"] += 1
                    side_missing, up_missing = scores[j] <= 0, up_scores[j] <= 0
                    if side_missing != up_missing:
                        if abs(float(up_scores[j])) > r[j]:
                            fails["b"] += 1
                        continue
                    if side_missing:
                        continue
                    # A rotation mixes the two model axes in each source coordinate. Thus (c) needs the same
                    # bin on both axes, and (d) checks each axis with another bin.
                    same = bins[j] == up_bins[j]
                    if same.all():
                        diff = float(np.abs(side_src[j] - up_src[j]).max())
                        max_pos_same_bin = max(max_pos_same_bin, diff)
                        if diff > tol:
                            fails["c"] += 1
                    for axis, (row, r_axis) in enumerate(((ux[j], r_x[j]), (uy[j], r_y[j]))):
                        if not same[axis]:
                            bin_changes += 1
                            if abs(float(row[bins[j, axis]]) - float(row[up_bins[j, axis]])) > 2 * r_axis:
                                fails["d"] += 1
                    dist = float(np.hypot(*(mm_src[j] - up_src[j])))
                    slot = "rotation_0_max_px" if ROTATIONS[k] == 0.0 else "rotation_not_0_max_px"
                    r2[slot] = max(r2[slot], dist)
            result[size][precision] = {
                "onnx_file": path.name, "onnx_sha256": sha256_file(path), "providers": bundle_session.providers,
                "crops": len(keys), "keypoints": keypoints, "fails": fails, "failed_keypoints": sum(fails.values()),
                "bin_changes": bin_changes, "max_position_diff_same_bin_px": max_pos_same_bin,
                "R2_mmpose_final_vs_rotation_aware_px": r2,
            }
            log(f"G4 {size} {precision}: {sum(fails.values())} failed of {keypoints} keypoints, "
                f"{bin_changes} bin changes, same-bin max {max_pos_same_bin:.3g} px")
    return result


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def command_gates(args: argparse.Namespace) -> int:
    out_dir = Path(args.out)
    check_out_dir(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "gates.json"
    if path.exists():
        raise SystemExit("gates.json exists. The gates are written one time.")
    payload = gates_payload(reference_check(Path(args.reference)))
    payload["written_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    path.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    log(f"gates written at {payload['written_utc']}")
    return 0


def command_run(args: argparse.Namespace) -> int:
    started = time.perf_counter()
    out_dir, reference, landed_dir = Path(args.out), Path(args.reference), Path(args.landed)
    coco_root = Path(args.coco)
    check_out_dir(out_dir)
    gates = json.loads((out_dir / "gates.json").read_text(encoding="utf-8"))
    reference_sha = reference_check(reference)
    expected = gates_payload(reference_sha)
    if {k: v for k, v in gates.items() if k != "written_utc"} != expected:
        raise SystemExit("gates.json does not hold the gates, the hashes and the values of this run")
    files = [Path(__file__), WORKER, *IMPORTED]
    repo_files = committed(files)
    evidence = not args.smoke
    if evidence:
        if not all(repo_files.values()):
            raise SystemExit(f"an evidence run needs committed files with no change: {repo_files}")
        if sorted(p.name for p in out_dir.iterdir()) != ["gates.json"]:
            raise SystemExit("an evidence run needs an output folder that holds only gates.json")
    rp.set_placeholders(coco_root, out_dir)

    landed = load_module(LANDED_MODULE, landed_dir / f"{LANDED_MODULE}.py", [landed_dir])
    bundle = load_module("pre_resize_affine_crop", reference, [landed_dir])
    persons = box_set(coco_root)
    if evidence and (len(persons) != 6370 or sum(p["synthetic"] for p in persons) != 18):
        raise SystemExit(f"the box set has {len(persons)} boxes, not 6352 + 18")
    if args.smoke:
        persons = persons[:SMOKE_BOXES - 5] + [p for p in persons if p["synthetic"]][:5]
    g1 = run_g1(bundle, landed, persons)
    log(f"G1: {g1['equal']} of {g1['rois']} equal (ROI input {g1['equal_roi_input']})")
    boxes = np.array([p["box_f32"] for p in persons], dtype=np.float32)
    np.save(out_dir / "g2_boxes.npy", boxes)

    sizes = SIZES[:1] if args.smoke else SIZES
    rp.run_images(out_dir, coco_root, sizes, None)
    rtmw_job = json.loads((out_dir / "job.json").read_text(encoding="utf-8"))
    images = rtmw_job["images"][:1] if args.smoke else rtmw_job["images"]
    job = {"format": FORMAT, "reference_sha256": reference_sha, "expand_ratio": EXPAND_RATIO,
           "targets": [list(t) for t in TARGETS], "rotations": list(ROTATIONS), "rotations_deg": list(ROTATIONS_DEG),
           "images": images, "sizes": rtmw_job["sizes"]}
    (out_dir / "rotated_job.json").write_text(json.dumps(job, indent=1), encoding="utf-8")
    image_record = run_container(out_dir, coco_root, args.image, reference, landed_dir)
    worker = json.loads((out_dir / "worker" / "worker.json").read_text(encoding="utf-8"))
    if worker["worker_sha256"] != sha256_file(WORKER) or worker["reference_sha256"] != reference_sha:
        raise SystemExit("the worker or the reference file changed during the run")

    with np.load(out_dir / "worker" / "g2.npz") as data:
        upstream_m = data["upstream_matrix"]
        bundle_m_container = data["bundle_matrix"]
        up_cs = data["upstream_center_scale"]
        bu_cs = data["bundle_center_size"]
    g2_equal = int(np.count_nonzero(np.all(upstream_m == bundle_m_container, axis=(-2, -1))))
    g2_rois = int(np.prod(upstream_m.shape[:4]))
    centre_size_equal = int(np.count_nonzero(np.all(bu_cs == up_cs[:, :, None], axis=-1)))
    host_m = host_g2(bundle, boxes)
    r1_equal = int(np.count_nonzero(np.all(host_m == upstream_m, axis=(-2, -1))))
    g2 = {"rois": g2_rois, "equal": g2_equal, "max_abs_diff": float(np.abs(upstream_m - bundle_m_container).max()),
          "pass": g2_equal == g2_rois, "centre_size_equal": centre_size_equal,
          "R1_host_bundle_vs_container_upstream": {"equal": r1_equal,
                                                   "max_abs_diff": float(np.abs(host_m - upstream_m).max())}}
    log(f"G2: {g2_equal} of {g2_rois} equal; R1 host: {r1_equal} equal")

    g3_sizes = {size: info["G3"] for size, info in worker["sizes"].items()}
    g3_crops = sum(v["crops"] for v in g3_sizes.values())
    g3_equal = sum(v["crops_equal"] for v in g3_sizes.values())
    g3 = {"crops": g3_crops, "equal": g3_equal, "max_abs_diff": max(v["max_abs_diff"] for v in g3_sizes.values()),
          "pass": g3_crops > 0 and g3_equal == g3_crops, "sizes": g3_sizes}
    log(f"G3: {g3_equal} of {g3_crops} crops equal")

    person_keys = [p for item in images for p in item["persons"]]
    g4 = run_g4(out_dir, bundle, person_keys, sizes)
    g4_failed = sum(v["failed_keypoints"] for s in g4.values() for v in s.values())

    host_versions = rp.host_versions()
    summary = {
        "format": FORMAT, "proposal": PROPOSAL, "section": SECTION, "evidence": evidence,
        "gates_written_utc": gates["written_utc"], "gates": GATES,
        "result": {"G1": g1, "G2": g2, "G3": g3, "G4": {"failed_keypoints": g4_failed, "control_ok": g4_failed == 0,
                                                       "sizes": g4}},
        "pass": g1["pass"] and g2["pass"] and g3["pass"],
        "coverage": {"boxes": len(persons), "synthetic_boxes": sum(p["synthetic"] for p in persons),
                     "rotations": list(ROTATIONS), "targets": [list(t) for t in TARGETS],
                     "images": len(images), "persons": len(person_keys), "sizes": list(sizes)},
        "reference": {"bundle_path": REFERENCE_BUNDLE_PATH, "sha256": reference_sha},
        "landed": {"file": f"specs/model-sidecar/reference/{LANDED_MODULE}.py",
                   "sha256": sha256_file(landed_dir / f"{LANDED_MODULE}.py"),
                   "interpolation_sha256": sha256_file(landed_dir / "pre_resize_interpolation.py"),
                   "skellytracker_commit": git("rev-parse", "HEAD", cwd=landed_dir)},
        "repo": {"commit": git("rev-parse", "HEAD"), "files_committed": repo_files,
                 "sha256": {p.resolve().relative_to(REPO).as_posix(): sha256_file(p) for p in files},
                 "host_code_sha256": {f: sha256_file(REPO / f) for f in HOST_CODE}},
        "docker_image": image_record,
        "worker": {k: v for k, v in worker.items() if k not in ("decoded_sha256",)},
        "host_versions": host_versions,
        "seconds": round(time.perf_counter() - started, 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    log(f"result: {'pass' if summary['pass'] else 'FAIL'} (G1 {g1['pass']}, G2 {g2['pass']}, G3 {g3['pass']}); "
        f"G4 control failed keypoints {g4_failed}; evidence {evidence}")
    return 0 if summary["pass"] else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = parser.add_subparsers(dest="command", required=True)
    gates = sub.add_parser("gates")
    gates.add_argument("--out", required=True)
    gates.add_argument("--reference", required=True)
    run = sub.add_parser("run")
    run.add_argument("--out", required=True)
    run.add_argument("--reference", required=True)
    run.add_argument("--landed", required=True, help="the reference folder of the skellytracker checkout")
    run.add_argument("--coco", default=str(DEFAULT_COCO))
    run.add_argument("--image", default=DEFAULT_IMAGE)
    run.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    return command_gates(args) if args.command == "gates" else command_run(args)


if __name__ == "__main__":
    sys.exit(main())
