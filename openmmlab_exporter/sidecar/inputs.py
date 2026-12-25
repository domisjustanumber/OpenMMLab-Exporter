"""Write input B of the batch-conversion check: ``<payload>/batch/inputs/<size>.npy`` (ADR-XT22).

    uv run python -m openmmlab_exporter.sidecar.inputs <export root> <coco folder> <handover folder> [<family> ...]

Input B holds 6 different preprocessed images of each size, shape ``[6] + input.shape[1:]``, in the
dtype of the graph input (``common.batch_conversion``, Authoring guidance). The images are the first
6 images of the standard parity set: for an object detector the first 6 images; for a top-down
keypoint detector the first person of the first 6 images with a person. The package preprocessing
of the sidecar makes each tensor (``preprocess_image``), so the sidecar must exist first.

The bundle holds no tensor. ``batch/inputs.yaml`` names this script at the HEAD commit and gives the
SHA-256 of each file (skellyspecs ADR-492R). Commit this script before you run it.
"""

from __future__ import annotations

import hashlib
import importlib
import sys
from pathlib import Path

import numpy as np
import yaml
from skellytracker.core.detectors.processing.pre.preprocess import preprocess_image
from skellytracker.core.detectors.processing.pre.resize_affine_crop import roi_from_box
from skellytracker.core.model_spec.loader import load_sidecar

from openmmlab_exporter.families import FAMILIES, package_name
from openmmlab_exporter.sidecar.fields import head
from openmmlab_exporter.sidecar.images import parity_images

COUNT = 6
SCRIPT = {"repository": "https://github.com/domisjustanumber/OpenMMLab-Exporter", "path": "openmmlab_exporter/sidecar/inputs.py"}


def bundle_folder(handover: Path, model_id: str) -> Path:
    """The payload folder of the ``model`` bundle of a family (ADR-XT22)."""
    return handover / f"model-{model_id}@openmmlab-exporter"


def input_b(sidecar, size: str, images) -> np.ndarray:
    """The 6 preprocessed fp32 tensors of one size."""
    if sidecar.keypoint is not None and sidecar.keypoint.estimator_type == "top_down":
        items = [(image.read(), roi_from_box(image.persons[0][1])) for image in images if image.persons][:COUNT]
    else:
        items = [(image.read(), None) for image in images][:COUNT]
    return np.stack([preprocess_image(frame, sidecar, size, "fp32", roi)[0] for frame, roi in items])


def write(root: Path, coco: Path, handover: Path, families=FAMILIES) -> list[Path]:
    images, paths = parity_images(coco), []
    for name in families:
        adapter = importlib.import_module(package_name(name))
        path = root / adapter.FOLDER / f"{adapter.MODEL_ID}.yaml"
        sidecar = load_sidecar(path, root, root)
        out = bundle_folder(handover, adapter.MODEL_ID) / "batch" / "inputs"
        out.mkdir(parents=True, exist_ok=True)
        hashes = {}
        for size in adapter.SIZES:
            np.save(out / f"{size}.npy", input_b(sidecar, size, images))
            hashes[f"{size}.npy"] = hashlib.sha256((out / f"{size}.npy").read_bytes()).hexdigest()
            paths.append(out / f"{size}.npy")
        manifest = {"script": {**SCRIPT, "commit": head(Path("."))}, "sha256": hashes}
        (out.parent / "inputs.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False, width=200), encoding="utf-8", newline="\n")
    return paths


if __name__ == "__main__":
    for p in write(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4:] or FAMILIES):
        print(p)
