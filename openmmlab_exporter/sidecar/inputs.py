"""Write input B of the batch-conversion check: ``<payload>/batch/inputs/<size>.npy`` (ADR-EJF8).

    uv run python -m openmmlab_exporter.sidecar.inputs <export root> <coco folder> <handover folder> [<family> ...]

Input B holds 6 different preprocessed images of each size, shape ``[6] + input.shape[1:]``, in the
dtype of the graph input (``common.batch_conversion``, Authoring guidance). The images are the first
6 images of the standard parity set: for an object detector the first 6 images; for a top-down
keypoint detector the first person of the first 6 images with a person. The package preprocessing
of the sidecar makes each tensor (``preprocess_image``), so the sidecar must exist first.

The bundle holds no tensor. ``batch/inputs.yaml`` names this script at the HEAD commit and gives the
SHA-256 of each file (skellyspecs ADR-492R). The script refuses to run when the package differs from HEAD.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import yaml
from skellytracker.core.detectors.processing.pre.resize_affine_crop import roi_from_box

from openmmlab_exporter.families import FAMILIES
from openmmlab_exporter.host import HostModel
from openmmlab_exporter.repo import head_of_clean_code, replace_folder, sha256, write_text
from openmmlab_exporter.sidecar.images import parity_images

COUNT = 6
SCRIPT = {"repository": "https://github.com/domisjustanumber/OpenMMLab-Exporter", "path": "openmmlab_exporter/sidecar/inputs.py"}


def bundle_folder(handover: Path, model_id: str) -> Path:
    """The payload folder of the ``model`` bundle of a family (ADR-EJF8)."""
    return handover / f"model-{model_id}@openmmlab-exporter"


def items_b(images, top_down: bool) -> list[tuple]:
    """The ``(frame, roi)`` items of input B, in the order of the parity set."""
    if top_down:
        images = [image for image in images if image.persons]
    if len(images) < COUNT:
        raise ValueError(f"input B needs {COUNT} images, and the parity set gives {len(images)}")
    return [(image.read(), roi_from_box(image.persons[0][1]) if top_down else None) for image in images[:COUNT]]


def write(root: Path, coco: Path, handover: Path, families=FAMILIES) -> list[Path]:
    commit, images, paths = head_of_clean_code(), parity_images(coco), []
    for name in families:
        model = HostModel(root, name)
        out = bundle_folder(handover, name) / "batch" / "inputs"
        items, hashes = items_b(images, model.top_down), {}
        tensors = {size: model.preprocess(size, items)[0] for size in model.adapter.SIZES}
        new = out.with_name("inputs.new")
        shutil.rmtree(new, ignore_errors=True)
        new.mkdir(parents=True)
        for size, tensor in tensors.items():
            np.save(new / f"{size}.npy", tensor)
            hashes[f"{size}.npy"] = sha256(new / f"{size}.npy")
            paths.append(out / f"{size}.npy")
        replace_folder(new, out)
        manifest = {"script": {**SCRIPT, "commit": commit}, "sha256": hashes}
        write_text(out.parent / "inputs.yaml", yaml.safe_dump(manifest, sort_keys=False, width=200))
    return paths


if __name__ == "__main__":
    for p in write(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4:] or FAMILIES):
        print(p)
