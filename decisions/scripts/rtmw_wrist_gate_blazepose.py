"""Measure the BlazePose wrist visibility of MediaPipe HolisticLandmarker for the wrist-gate persons.

This script uses ASD-STE100 Simplified Technical English.

Holistic opens a hand branch only when the BlazePose wrist visibility is ``> 0.1``. This script gives
that reference value for each person of ``subset.json`` (``rtmw_wrist_gate_data.py``):

1. Crop a square with the side ``pad * max(w, h)`` around the centre of the GT box. Pad with zeros
   outside the image.
2. Run ``HolisticLandmarker`` in IMAGE mode, with a new landmarker for each crop.
3. Map the 33 BlazePose landmarks to image pixels. Compute the COCO OKS of the 17 mapped points
   against the GT body points. The pose is matched when the OKS is ``>= 0.5``.

The control (``--control``) runs Holistic also on the full image of each single-person image.

This script runs in an isolated environment with ``mediapipe`` 1.1.1 (not a dependency of this
repo). It imports no ONNX Runtime. Command::

    <venv>/Scripts/python.exe -I notes/decisions/scripts/rtmw_wrist_gate_blazepose.py \
        --subset <dir>/subset.json --coco-root <path>/_datasets/coco_data/coco_val2017 \
        --task <MediaPipe-Exporter>/model_cache/assets/holistic_landmarker.task --pad 1.5 \
        [--persons parity] [--limit N] [--control] --out <dir>/blazepose

Outputs (in ``--out``): ``values_blazepose.npz`` with ``ann_ids``, ``found`` (a pose came back),
``oks``, ``matched``, ``landmarks`` ``[N, 33, 4]`` (x and y in image pixels, visibility, presence),
and with ``--control`` the same fields with the prefix ``full_`` for the persons of the
single-person images (``full_ann_ids``). ``meta.json`` gives the task file SHA-256, the versions and
the timings.

Decision entry: ``notes/decisions/<NNNN>-rtmw-wrist-gate.md``.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import time
from pathlib import Path

import cv2
import numpy as np

# BlazePose index of each COCO body point (pose_topology.h:22-50).
COCO_FROM_BLAZEPOSE = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
COCO_SIGMAS = np.array([0.26, 0.25, 0.25, 0.35, 0.35, 0.79, 0.79, 0.72, 0.72, 0.62, 0.62,
                        1.07, 1.07, 0.87, 0.87, 0.89, 0.89]) / 10.0
OKS_MATCH = 0.5


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def oks(pred_xy: np.ndarray, gt: np.ndarray, area: float) -> float:
    """COCO OKS of 17 predicted points against the labelled GT points."""
    labelled = gt[:, 2] > 0
    if not labelled.any():
        return float("nan")
    d2 = ((pred_xy - gt[:, :2]) ** 2).sum(-1)
    variances = (2 * COCO_SIGMAS) ** 2
    e = d2 / variances / (area + np.spacing(1)) / 2
    return float(np.exp(-e[labelled]).mean())


def square_crop(rgb: np.ndarray, box: list[float], pad: float) -> tuple[np.ndarray, float, float, int]:
    """Return the zero-padded square crop and its top-left corner and side in image pixels."""
    x, y, w, h = box
    side = int(round(pad * max(w, h)))
    x0 = int(round(x + w / 2 - side / 2))
    y0 = int(round(y + h / 2 - side / 2))
    out = np.zeros((side, side, 3), np.uint8)
    H, W = rgb.shape[:2]
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x0 + side, W), min(y0 + side, H)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = rgb[sy0:sy1, sx0:sx1]
    return out, float(x0), float(y0), side


class Holistic:
    def __init__(self, task: Path) -> None:
        import mediapipe as mp
        from mediapipe.tasks.python.core import base_options
        from mediapipe.tasks.python.vision import holistic_landmarker
        from mediapipe.tasks.python.vision.core import vision_task_running_mode

        self.mp = mp
        self.options = holistic_landmarker.HolisticLandmarkerOptions(
            base_options=base_options.BaseOptions(model_asset_path=str(task)),
            running_mode=vision_task_running_mode.VisionTaskRunningMode.IMAGE)
        self.factory = holistic_landmarker.HolisticLandmarker

    def pose(self, rgb: np.ndarray) -> np.ndarray | None:
        """Return the 33 landmarks [33, 4] (normalized x, y, visibility, presence), or None."""
        with self.factory.create_from_options(self.options) as landmarker:
            image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            result = landmarker.detect(image)
        if not result.pose_landmarks:
            return None
        return np.array([[p.x, p.y, p.visibility if p.visibility is not None else np.nan,
                          p.presence if p.presence is not None else np.nan] for p in result.pose_landmarks])


def run(persons: list[dict], images_dir: Path, holistic: Holistic, pad: float | None) -> dict[str, np.ndarray]:
    """Run Holistic on the square crop of each person, or on the full image when pad is None."""
    n = len(persons)
    found = np.zeros(n, bool)
    scores = np.full(n, np.nan)
    landmarks = np.full((n, 33, 4), np.nan, np.float32)
    rgb, name = None, None
    for i, person in enumerate(persons):
        if i % 500 == 0:
            print(i, n, flush=True)
        if person["file_name"] != name:
            name = person["file_name"]
            rgb = cv2.cvtColor(cv2.imread(str(images_dir / name), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        if pad is None:
            crop, x0, y0 = rgb, 0.0, 0.0
            side_w, side_h = rgb.shape[1], rgb.shape[0]
        else:
            crop, x0, y0, side = square_crop(rgb, person["bbox"], pad)
            side_w = side_h = side
        pose = holistic.pose(crop)
        if pose is None:
            continue
        found[i] = True
        xy = pose[:, :2] * np.array([side_w, side_h]) + np.array([x0, y0])
        landmarks[i, :, :2] = xy
        landmarks[i, :, 2:] = pose[:, 2:]
        gt = np.array(person["keypoints"], float).reshape(17, 3)
        scores[i] = oks(xy[COCO_FROM_BLAZEPOSE], gt, person["area"])
    return {"found": found, "oks": scores, "matched": found & (np.nan_to_num(scores) >= OKS_MATCH),
            "landmarks": landmarks}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--subset", type=Path, required=True)
    parser.add_argument("--coco-root", type=Path, required=True)
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--pad", type=float, default=1.5)
    parser.add_argument("--persons", choices=("all", "parity"), default="all")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--control", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    subset = json.loads(args.subset.read_text(encoding="utf-8"))
    persons = subset["persons"]
    if args.persons == "parity":
        keep = set(subset["parity_ann_ids"])
        persons = [p for p in persons if p["ann_id"] in keep]
    if args.limit is not None:
        persons = persons[:args.limit]
    images_dir = args.coco_root / "coco" / "images" / "val2017"
    holistic = Holistic(args.task)

    started = time.time()
    out = {"ann_ids": np.array([p["ann_id"] for p in persons], np.int64)}
    out.update(run(persons, images_dir, holistic, args.pad))
    crop_s = time.time() - started
    meta = {"persons": len(persons), "pad": args.pad, "oks_match": OKS_MATCH, "crop_s": crop_s,
            "task": {"path": str(args.task), "bytes": args.task.stat().st_size, "sha256": sha256(args.task)},
            "subset_source_sha256": subset["source_sha256"],
            "versions": {"python": platform.python_version(), "mediapipe": importlib.metadata.version("mediapipe"),
                         "opencv": cv2.__version__, "numpy": np.__version__}}
    print(f"crops {len(persons)} found {int(out['found'].sum())} matched {int(out['matched'].sum())} {crop_s:.0f}s",
          flush=True)
    if args.control:
        single = set(subset["single_person_image_ids"])
        control = [p for p in persons if p["image_id"] in single]
        started = time.time()
        full = run(control, images_dir, holistic, None)
        out["full_ann_ids"] = np.array([p["ann_id"] for p in control], np.int64)
        out.update({f"full_{k}": v for k, v in full.items()})
        meta["control_persons"] = len(control)
        meta["control_s"] = time.time() - started
        print(f"control {len(control)} matched {int(full['matched'].sum())} {meta['control_s']:.0f}s", flush=True)
    np.savez_compressed(args.out / "values_blazepose.npz", **out)
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
