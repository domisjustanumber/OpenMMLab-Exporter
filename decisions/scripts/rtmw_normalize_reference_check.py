"""RTMW check of the normalize-dtype reference module against the host normalizer.

This script makes the RTMW evidence of part 5 of the skellytracker proposal bundle
``proposal-normalize-input-dtype@openmmlab-exporter`` (skellytracker response r2 of that bundle asks
for a run with ``imagenet`` and ``rgb``, the RTMW branch). It runs on the CPU. It runs no model.

It compares two functions on the same BGR uint8 pixels:

- The host: ``onnx_runtime.preprocess.make_normalizer("imagenet_rgb", "rgb")``, the normalizer
  that ``rtmw.adapter`` declares (``pipeline.handover.preprocess_image``). It computes in float32.
  The spec form ``make_normalizer("imagenet", "rgb")`` runs as a control.
- The reference: ``pre_normalize.normalize(pixels, "imagenet", "rgb", dtype="float32",
  resize=<RTMW resize block>)`` of the bundle. It computes in float64 and casts to float32.

Two input sets:

1. Exhaustive: one image that holds each value 0 to 255 in each channel (768 channel and value
   pairs). The normalization is elementwise for each channel, so this set covers each possible
   uint8 crop.
2. Real crops: each non-synthetic person of ``pose_parity_boxes.json`` (COCO val2017), cropped by
   the host ``affine_person_crop`` with the RTMW resize block at each RTMW input size.

Gate, set before the recorded run: the shapes and dtypes are equal, and each host value differs from
the reference value by at most ``GATE_ABS`` = 5e-7. The bound comes from the float32 roundings of the
host, ``(p - m) / s`` with ``p`` from 0 to 255:

- the mean ``m`` (each mean is from 64 to 128): at most 3.8e-6, half of a float32 spacing;
- the difference ``p - m`` (at most 151.47): at most 7.6e-6;
- divided by the smallest std (57.12): (3.8e-6 + 7.6e-6) / 57.12 = 2.0e-7;
- the std ``s`` (relative 6e-8) on the largest result (2.64): 1.6e-7;
- the result (at most 2.64): at most 1.2e-7.

The sum is 4.8e-7. One 8-bit grey level is 1.7e-2 after the division, so a difference within the
gate does not change a pixel. A gate relative to the result does not apply: near ``p = m`` the
result is small, but the roundings of ``m`` and ``p - m`` stay at the 0-255 scale. The control (the
spec form of the host) is reported only.

The results hold no absolute path.

usage::

    uv run python -B decisions/scripts/rtmw_normalize_reference_check.py --out <new folder> \\
        --reference-dir <folder with pre_normalize.py and pre_resize_interpolation.py>
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True  # no __pycache__ in the reference folder or in decisions/scripts

import argparse
import hashlib
import importlib
import json
import platform
import subprocess
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from onnx_runtime.preprocess import affine_person_crop, make_normalizer  # noqa: E402
from pipeline.coco_dataset import DEFAULT_DATA_ROOT, IMAGES_RELATIVE  # noqa: E402
from rtmw import preprocess as rtmw_preprocess  # noqa: E402
from rtmw.identity import IDENTITIES  # noqa: E402

BOXES = Path(__file__).resolve().parent / "pose_parity_boxes.json"
RESULTS = "rtmw_normalize_reference_check_results.json"
REFERENCE_MODULES = ("pre_normalize", "pre_resize_interpolation")
GATE_ABS = 5e-7


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(REPO), *args], check=True, capture_output=True,
                          text=True).stdout.strip()


def load_reference(folder: Path) -> Any:
    sys.path.insert(0, str(folder))
    return importlib.import_module("pre_normalize")


def compare(host: np.ndarray, ref: np.ndarray) -> dict[str, Any]:
    """Return the counts of one comparison. ``within_gate`` applies ``GATE_ABS`` (module docstring)."""
    same_form = host.shape == ref.shape and host.dtype == ref.dtype
    if not same_form:
        return {"same_shape_and_dtype": False, "host": [list(host.shape), str(host.dtype)],
                "ref": [list(ref.shape), str(ref.dtype)], "within_gate": False}
    diff = np.abs(host.astype(np.float64) - ref.astype(np.float64))
    spacing = np.spacing(np.abs(ref)).astype(np.float64)
    return {
        "same_shape_and_dtype": True,
        "values": int(diff.size),
        "equal": int(np.count_nonzero(diff == 0)),
        "max_abs_diff": float(diff.max()),
        "max_float32_spacings": float((diff / spacing).max()),
        "within_gate": bool(diff.max() <= GATE_ABS),
    }


def merge(total: dict[str, Any], part: dict[str, Any]) -> None:
    if not part["same_shape_and_dtype"]:
        total["form_failures"] += 1
        total["within_gate"] = False
        return
    total["values"] += part["values"]
    total["equal"] += part["equal"]
    total["max_abs_diff"] = max(total["max_abs_diff"], part["max_abs_diff"])
    total["max_float32_spacings"] = max(total["max_float32_spacings"], part["max_float32_spacings"])
    total["within_gate"] = total["within_gate"] and part["within_gate"]


def empty_total() -> dict[str, Any]:
    return {"calls": 0, "values": 0, "equal": 0, "max_abs_diff": 0.0, "max_float32_spacings": 0.0,
            "form_failures": 0, "within_gate": True}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="a new, empty folder")
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--coco-root", type=Path, default=DEFAULT_DATA_ROOT)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("--out must be empty or must not exist")
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    reference = load_reference(args.reference_dir.resolve())
    resize = rtmw_preprocess.resize_block()
    host = make_normalizer("imagenet_rgb", "rgb")
    control = make_normalizer("imagenet", "rgb")

    def ref_tensor(pixels_bgr: np.ndarray) -> np.ndarray:
        _mode, values = reference.normalize(pixels_bgr, "imagenet", "rgb", dtype="float32", resize=resize)
        return np.ascontiguousarray(np.moveaxis(values, -1, 0))  # HWC to CHW, the host layout

    # Set 1: each value 0 to 255 in each channel.
    ramp = np.repeat(np.arange(256, dtype=np.uint8)[None, :, None], 3, axis=2)
    exhaustive = compare(host(ramp), ref_tensor(ramp))
    exhaustive_control = compare(control(ramp), ref_tensor(ramp))

    # Set 2: real RTMW crops.
    boxes = json.loads(BOXES.read_text(encoding="utf-8"))
    persons = [p for p in boxes["persons"] if not p.get("synthetic")]
    sizes = sorted({(i.input_height, i.input_width) for i in IDENTITIES})
    images_dir = args.coco_root / IMAGES_RELATIVE
    crops = {f"{h}x{w}": empty_total() for h, w in sizes}
    crops_control = {f"{h}x{w}": empty_total() for h, w in sizes}
    missing = []
    for person in persons:
        image = cv2.imread(str(images_dir / person["file_name"]), cv2.IMREAD_COLOR)
        if image is None:
            missing.append(person["file_name"])
            continue
        for h, w in sizes:
            crop, _meta = affine_person_crop(image, person["source_xyxy"], (h, w), resize)
            key = f"{h}x{w}"
            ref = ref_tensor(crop)
            for total, fn in ((crops[key], host), (crops_control[key], control)):
                total["calls"] += 1
                merge(total, compare(fn(crop), ref))

    gate = (exhaustive["within_gate"] and not missing and all(t["within_gate"] and t["calls"] > 0
                                                             for t in crops.values()))
    record = {
        "script": "decisions/scripts/rtmw_normalize_reference_check.py",
        "run": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seconds": round(time.perf_counter() - started, 1),
        "repo": {"commit": git("rev-parse", "HEAD"), "tracked_changes": git("status", "--porcelain",
                                                                             "--untracked-files=no").splitlines()},
        "script_git_blob": git("hash-object", "decisions/scripts/rtmw_normalize_reference_check.py"),
        "script_committed_unchanged": git("status", "--porcelain",
                                          "decisions/scripts/rtmw_normalize_reference_check.py") == "",
        "reference_modules": {name: sha256(args.reference_dir / f"{name}.py") for name in REFERENCE_MODULES},
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "opencv": cv2.__version__},
        "host": "onnx_runtime.preprocess.make_normalizer('imagenet_rgb', 'rgb')",
        "control": "onnx_runtime.preprocess.make_normalizer('imagenet', 'rgb')",
        "reference": "pre_normalize.normalize(pixels, 'imagenet', 'rgb', dtype='float32', resize=<RTMW block>)",
        "resize": resize,
        "gate": f"abs(host - ref) <= {GATE_ABS} for each value; equal shape and dtype",
        "exhaustive": {"pairs": 768, "host": exhaustive, "control": exhaustive_control},
        "crops": {"persons": len(persons), "synthetic_skipped": len(boxes["persons"]) - len(persons),
                  "missing_images": missing, "sizes": [list(s) for s in sizes], "host": crops,
                  "control": crops_control},
        "result": "pass" if gate else "fail",
    }
    path = args.out / RESULTS
    path.write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(json.dumps({k: record[k] for k in ("result", "exhaustive", "crops", "seconds")}, indent=1))
    print(f"results: <out_dir>/{RESULTS}")
    return 0 if gate else 1


if __name__ == "__main__":
    raise SystemExit(main())
