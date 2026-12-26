"""The inputs that an fp16 file loses on a GPU EP (skellyspecs ADR-A1C0), for the published b3 files.

    PYTHONPATH=. uv run python decisions/scripts/fp16_lost_inputs.py <family> <export root> <coco folder> <eps> <count> [<size> ...]

The inputs are those of ``fp16_gpu_limits.py``. An input is lost when each output value of the fp32
file on the CPU EP is finite for it, and the fp16 file on the EP gives a value that is not finite.
Thus an fp16 file with only finite values loses no input, and the script runs the fp32 file only for
the other files. It prints one JSON line for each size and EP. It exits with 1 when a file loses an input.
"""

import importlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import parity_reference as p
from fp16_gpu_check import run, samples
from fp16_missing_crops import not_finite
from skellytracker.core.detectors.processing.pre.preprocess import preprocess_image
from skellytracker.core.detectors.processing.pre.resize_affine_crop import roi_from_box
from skellytracker.core.model_spec.loader import load_sidecar

from openmmlab_exporter.families import package_name


def lost(half: dict, reference) -> tuple[int, int]:
    """(inputs with an fp16 value that is not finite, lost inputs). ``reference`` gives the fp32 outputs."""
    bad = not_finite(half)
    return int(bad.sum()), int((bad & ~not_finite(reference())).sum()) if bad.any() else 0


def main(family: str, root: Path, coco: Path, eps: str, count: str, *sizes: str) -> bool:
    adapter = importlib.import_module(package_name(family))
    sidecar = load_sidecar(root / adapter.FOLDER / f"{family}.yaml", root, root)
    crops = sidecar.keypoint is not None
    if not crops:
        importlib.import_module("parity_yolox_sizes")  # it adds the 17th parity image
    images, by_key, _ = p.frames(coco)
    items = [(by_key[i.key], roi_from_box(box)) for i in images for _, box in i.persons] if crops else [(f, None) for f in by_key.values()]
    items += [(cv2.imread(path), box and roi_from_box(box)) for path, box in samples(coco, int(count), crops)]
    items = items[: len(items) // 3 * 3]
    total = 0
    for size in sizes or adapter.SIZES:
        tensors = np.stack([preprocess_image(frame, sidecar, size, "fp32", roi)[0] for frame, roi in items])
        full, half = (root / adapter.FOLDER / f"{family}-{size}_b3_{q}.onnx" for q in ("fp32", "fp16"))
        for ep in eps.split(","):
            bad, count_lost = lost(run(half, ep, tensors)[0], lambda full=full, tensors=tensors: run(full, "cpu", tensors)[0])
            total += count_lost
            print(json.dumps({"size": size, "ep": ep, "inputs": len(items), "not_finite": bad, "lost": count_lost}), flush=True)
    return total == 0


if __name__ == "__main__":
    sys.exit(not main(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), *sys.argv[4:]))
