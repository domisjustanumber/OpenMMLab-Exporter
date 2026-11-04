"""Check H3 on COCO-WholeBody: does the hand landmark label ``Right`` name the person's right hand?

This script uses ASD-STE100 Simplified Technical English.

The images are the single-person val images (one annotation, not a crowd) whose person has
``num_keypoints >= 12`` and at least one valid hand, at most 1000, the largest persons first. The
ground truth is the COCO-WholeBody hand root of each valid hand. Each image runs as is and mirrored
left to right (the control).

The script has two parts, because the MediaPipe environment has the CPU build of ONNX Runtime:

- ``pose`` runs in the isolated environment with ``mediapipe`` 1.1.1. ``HolisticLandmarker`` (IMAGE
  mode, a new landmarker for each image) gives the BlazePose pose of the full image. It imports no
  ONNX Runtime. It writes ``handedness_rois.npz``.
- ``hands`` runs in this repo's environment. For each pose side whose wrist visibility is ``> 0.1``:
  the loose ROI from the BlazePose wrist, pinky and index, ``hand_roi_refinement.onnx``, the refined
  ROI, ``hand_landmark_full.onnx``. The output ``Identity_2`` is ``q_right``. The ONNX models run on
  CUDA with ``onnx_runtime.session.create_session`` (which calls ``ort.preload_dlls()`` first). It
  writes ``handedness.json``.

The chain is the path A chain of MediaPipe-Exporter 0006 and 0020. The script loads these files by
path, read only: ``notes/decisions/scripts/hand_roi_reference.py``,
``plans/sidecar-reference-pre_resize_rotated_roi_crop.py``, ``plans/sidecar-reference-post_roi_refiner.py``,
``model_cache/onnx/hand_roi_refinement.onnx`` and ``model_cache/onnx/hand_landmark_full.onnx``. It
records the SHA-256 and the modification time of each file.

A landmark hand matches the nearer GT hand root when the distance is ``< 0.35 *`` the ROI size and
the other root (when it exists) is ``> 2 *`` that distance. H3 is confirmed when, in the images that
are not mirrored, ``share(q_right > 0.5 | GT right) - share(q_right > 0.5 | GT left) >= 0.6``, and in the
mirrored control the same difference is ``<= -0.6``.

Commands::

    <venv>/Scripts/python.exe -I notes/decisions/scripts/rtmw_wrist_gate_handedness.py pose \
        --subset <dir>/subset.json --coco-root <path>/coco_val2017 --mpx <MediaPipe-Exporter> --out <dir>/handedness
    uv run python notes/decisions/scripts/rtmw_wrist_gate_handedness.py hands \
        --rois <dir>/handedness/handedness_rois.npz --coco-root <path>/coco_val2017 --mpx <MediaPipe-Exporter> \
        --out <dir>/handedness

Decision entry: ``notes/decisions/<NNNN>-rtmw-wrist-gate.md``.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np

MAX_IMAGES = 1000
MIN_KEYPOINTS = 12
HAND_DECODE = {
    "point_count": 2, "coordinate_scale": "pixel", "rect": "alignment_points",
    "rotation": {"start_point": 0, "end_point": 1, "target_angle_deg": -90.0},
    "transform": {"shift_y": -0.1, "square_long": True, "scale": 1.0},
}
MPX_FILES = ("notes/decisions/scripts/hand_roi_reference.py", "plans/sidecar-reference-pre_resize_rotated_roi_crop.py",
             "plans/sidecar-reference-post_roi_refiner.py", "model_cache/onnx/hand_roi_refinement.onnx",
             "model_cache/onnx/hand_landmark_full.onnx", "model_cache/assets/holistic_landmarker.task")


def file_record(path: Path) -> dict:
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "mtime": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(path.stat().st_mtime))}


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_rgb(images_dir: Path, name: str, mirrored: bool) -> np.ndarray:
    rgb = cv2.cvtColor(cv2.imread(str(images_dir / name), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(rgb[:, ::-1]) if mirrored else rgb


# ------------------------------------------------------------------------------------------- pose
def pose(args: argparse.Namespace) -> None:
    import mediapipe as mp
    from mediapipe.tasks.python.core import base_options
    from mediapipe.tasks.python.vision import holistic_landmarker
    from mediapipe.tasks.python.vision.core import vision_task_running_mode

    subset = json.loads(args.subset.read_text(encoding="utf-8"))
    single = set(subset["single_person_image_ids"])
    picks = []
    for p in subset["persons"]:
        labelled = sum(1 for i in range(2, 51, 3) if p["keypoints"][i] > 0)
        valid = [s for s in ("left", "right") if p["hands"][s]["Lh"]]
        if p["image_id"] in single and labelled >= MIN_KEYPOINTS and valid:
            picks.append(p)
    picks = sorted(picks, key=lambda p: -p["area"])[:MAX_IMAGES]
    images_dir = args.coco_root / "coco" / "images" / "val2017"
    options = holistic_landmarker.HolisticLandmarkerOptions(
        base_options=base_options.BaseOptions(model_asset_path=str(args.mpx / "model_cache/assets/holistic_landmarker.task")),
        running_mode=vision_task_running_mode.VisionTaskRunningMode.IMAGE)

    rows = {"image_id": [], "mirrored": [], "found": [], "pose": [], "vis": [], "roots": [], "size": []}
    started = time.time()
    for mirrored in (False, True):
        for p in picks:
            rgb = read_rgb(images_dir, p["file_name"], mirrored)
            H, W = rgb.shape[:2]
            with holistic_landmarker.HolisticLandmarker.create_from_options(options) as landmarker:
                result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            found = bool(result.pose_landmarks)
            px = np.full((33, 2), np.nan)
            vis = np.full(33, np.nan)
            if found:
                px = np.array([[q.x * W, q.y * H] for q in result.pose_landmarks])
                vis = np.array([q.visibility for q in result.pose_landmarks])
            roots = np.full((2, 2), np.nan)
            for k, side in enumerate(("left", "right")):
                root = p["hands"][side]["hand_root"]
                if p["hands"][side]["Lh"] and root and root[2] > 0:
                    roots[k] = [W - root[0] if mirrored else root[0], root[1]]
            for key, value in (("image_id", p["image_id"]), ("mirrored", mirrored), ("found", found), ("pose", px),
                               ("vis", vis), ("roots", roots), ("size", (W, H))):
                rows[key].append(value)
    out = {k: np.asarray(v) for k, v in rows.items()}
    out["file_name"] = np.array([p["file_name"] for p in picks] * 2)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "handedness_rois.npz", **out)
    import importlib.metadata as md

    meta = {"images": len(picks), "pose_s": time.time() - started, "found": int(out["found"].sum()),
            "versions": {"python": platform.python_version(), "mediapipe": md.version("mediapipe"),
                         "opencv": cv2.__version__, "numpy": np.__version__},
            "mpx_files": [file_record(args.mpx / f) for f in MPX_FILES]}
    (args.out / "handedness_pose_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in meta.items() if k != "mpx_files"}))


# ------------------------------------------------------------------------------------------ hands
def hands(args: argparse.Namespace) -> None:
    root = Path(__file__).resolve().parents[3]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from onnx_runtime.session import create_session

    rc = load("pre_resize_rotated_roi_crop", args.mpx / "plans/sidecar-reference-pre_resize_rotated_roi_crop.py")
    rr = load("post_roi_refiner", args.mpx / "plans/sidecar-reference-post_roi_refiner.py")
    ref = load("hand_roi_reference", args.mpx / "notes/decisions/scripts/hand_roi_reference.py")
    refiner = create_session(args.mpx / "model_cache/onnx/hand_roi_refinement.onnx", provider="cuda")
    landmark = create_session(args.mpx / "model_cache/onnx/hand_landmark_full.onnx", provider="cuda")
    lm_outputs = [o.name for o in landmark.session.get_outputs()]

    def warp(img: np.ndarray, roi: tuple, keep: bool, n: int) -> tuple[np.ndarray, tuple]:
        crop = rc.crop_roi(roi, {"maintain_aspect_ratio": keep, "border_mode": "replicate"}, (n, n))
        m = rc.crop_matrix(crop, (n, n))
        return cv2.warpAffine(img, m, (n, n), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), crop

    def loose_raw(wrist: np.ndarray, pinky: np.ndarray, index: np.ndarray) -> tuple:
        middle = (2 * index + pinky) / 3
        d = middle - wrist
        rot = ref._wrap(np.pi / 2 - np.arctan2(-d[1], d[0]))
        size = 2 * np.hypot(*d)
        return (float(middle[0]), float(middle[1]), float(size), float(size), float(rot))

    data = np.load(args.rois)
    images_dir = args.coco_root / "coco" / "images" / "val2017"
    rows = []
    started = time.time()
    for i in range(len(data["image_id"])):
        if not data["found"][i]:
            continue
        mirrored = bool(data["mirrored"][i])
        rgb = read_rgb(images_dir, str(data["file_name"][i]), mirrored)
        px, vis, roots = data["pose"][i], data["vis"][i], data["roots"][i]
        for pose_side, idx in (("left", ref.LEFT), ("right", ref.RIGHT)):
            if not vis[idx["wrist"]] > ref.VISIBILITY_GATE:
                continue
            raw = loose_raw(px[idx["wrist"]], px[idx["pinky"]], px[idx["index"]])
            loose = rc.transform_roi(raw, 0.0, -0.1, True, 2.7)
            patch, crop_l = warp(rgb, loose, True, 256)
            vals = refiner.session.run(None, {refiner.input_name: ref.to_nchw(patch)})[0].ravel()
            refined = rr.decode_roi(np.asarray(vals, np.float64), HAND_DECODE, crop_l, (256, 256))
            patch, crop_r = warp(rgb, refined, False, 224)
            out = dict(zip(lm_outputs, landmark.session.run(None, {landmark.input_name: ref.to_nchw(patch)})))
            flag = float(np.ravel(out["Identity_1"])[0])
            if not flag > ref.PRESENCE_THRESHOLD:
                continue
            lm = np.ravel(out["Identity"]).reshape(21, 3)
            w0 = rc.unproject_points(lm[:1, :2].astype(np.float64), crop_r, (224, 224))[0]
            size = float(crop_r[2])
            d = {s: float(np.hypot(*(w0 - roots[k]))) for k, s in enumerate(("left", "right")) if not np.isnan(roots[k]).any()}
            if not d:
                continue
            near = min(d, key=d.get)
            other = [v for s, v in d.items() if s != near]
            ok = d[near] < 0.35 * size and (not other or other[0] > 2 * d[near])
            rows.append({"image_id": int(data["image_id"][i]), "mirrored": mirrored, "pose_side": pose_side,
                         "gt_side": near if ok else None, "q_right": float(np.ravel(out["Identity_2"])[0]),
                         "flag": flag, "d_px": d[near], "size_px": size})

    def share(sel: list[dict]) -> dict:
        q = np.array([r["q_right"] for r in sel])
        return {"n": int(q.size), "q_gt_0.5": int(np.sum(q > 0.5)), "share": float(np.mean(q > 0.5)) if q.size else None}

    result: dict = {"hands_s": time.time() - started}
    for mirrored, key in ((False, "not_mirrored"), (True, "mirrored")):
        sel = [r for r in rows if r["mirrored"] == mirrored]
        by = {s: share([r for r in sel if r["gt_side"] == s]) for s in ("left", "right")}
        diff = by["right"]["share"] - by["left"]["share"] if by["right"]["n"] and by["left"]["n"] else None
        result[key] = {"present_hands": len(sel), "unmatched": sum(r["gt_side"] is None for r in sel),
                       "by_gt_side": by, "difference": diff,
                       "pose_side_equals_gt_side": sum(r["gt_side"] == r["pose_side"] for r in sel if r["gt_side"])}
    nm, mi = result["not_mirrored"]["difference"], result["mirrored"]["difference"]
    result["H3_confirmed"] = nm is not None and mi is not None and nm >= 0.6 and mi <= -0.6
    result["images"] = int(len(data["image_id"]) // 2)
    result["poses_found"] = int(data["found"].sum())
    result["sessions"] = {name: {"ep_name": b.ep_name, "providers": b.providers, "create_ms": b.create_ms}
                          for name, b in (("refiner", refiner), ("landmark", landmark))}
    result["mpx_files"] = [file_record(args.mpx / f) for f in MPX_FILES]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "handedness.json").write_text(json.dumps({**result, "rows": rows}, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "mpx_files"}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("part", choices=("pose", "hands"))
    parser.add_argument("--subset", type=Path)
    parser.add_argument("--rois", type=Path)
    parser.add_argument("--coco-root", type=Path, required=True)
    parser.add_argument("--mpx", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    pose(args) if args.part == "pose" else hands(args)


if __name__ == "__main__":
    main()
