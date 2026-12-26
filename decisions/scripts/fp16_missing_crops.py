"""The crops that get no usable result from a top-down file on an EP: a SimCC output that is not finite.

    PYTHONPATH=. uv run python decisions/scripts/fp16_missing_crops.py <family> <export root> <coco folder> <eps> <count> [<size> ...]

The inputs are those of ``fp16_gpu_limits.py``: the parity persons and ``<count>`` COCO val2017 persons.
``<eps>`` is a comma list of EP keys. The published b3 files run in fp32 one time and in fp16 two
times. The script prints one JSON line for each size, EP and precision. ``equal_runs`` tells whether
the two fp16 runs give the same bytes.
"""

import importlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import parity_reference as p
from fp16_gpu_check import run, samples
from skellytracker.core.detectors.processing.pre.preprocess import preprocess_image
from skellytracker.core.detectors.processing.pre.resize_affine_crop import roi_from_box
from skellytracker.core.model_spec.loader import load_sidecar

from openmmlab_exporter.families import package_name


def not_finite(out: dict) -> np.ndarray:
    """One flag for each crop: a value of an output is NaN or infinite."""
    return ~np.logical_and.reduce([np.isfinite(v).reshape(len(v), -1).all(1) for v in out.values()])


def main(family: str, root: Path, coco: Path, eps: str, count: str, *sizes: str) -> None:
    adapter = importlib.import_module(package_name(family))
    sidecar = load_sidecar(root / adapter.FOLDER / f"{family}.yaml", root, root)
    images, by_key, _ = p.frames(coco)
    items = [(by_key[i.key], roi_from_box(box)) for i in images for _, box in i.persons]
    items += [(cv2.imread(path), roi_from_box(box)) for path, box in samples(coco, int(count), True)]
    items = items[: len(items) // 3 * 3]
    for size in sizes or adapter.SIZES:
        tensors = np.stack([preprocess_image(frame, sidecar, size, "fp32", roi)[0] for frame, roi in items])
        for ep in eps.split(","):
            for precision, runs in (("fp32", 1), ("fp16", 2)):
                outs = [run(root / adapter.FOLDER / f"{family}-{size}_b3_{precision}.onnx", ep, tensors)[0] for _ in range(runs)]
                line = {"size": size, "ep": ep, "precision": precision, "crops": len(items), "not_finite": int(not_finite(outs[0]).sum())}
                if runs == 2:
                    line["equal_runs"] = all(np.array_equal(v, outs[1][k], equal_nan=True) for k, v in outs[0].items())
                print(json.dumps(line), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), *sys.argv[4:])
