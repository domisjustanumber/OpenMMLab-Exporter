"""The parts that the two sides of ``parity.run`` share: the frames, the call of the container and the result."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from openmmlab_exporter.export import container
from openmmlab_exporter.host import HostModel
from openmmlab_exporter.sidecar.images import ParityImage, parity_images

# Letterbox branches that no image of the set reaches (each op is cv2.resize with INTER_AREA).
MADE = [
    {"key": "made_resize_1001x751_from_1000", "op": "resize", "from": ["coco_000000001000"], "size": [1001, 751]},  # downscale to 640, fraction < 0.5
    {"key": "made_resize_1001x669_from_885", "op": "resize", "from": ["coco_000000000885"], "size": [1001, 669]},  # downscale to 640, fraction > 0.5
    {"key": "made_resize_256x101_from_292225", "op": "resize", "from": ["coco_000000292225"], "size": [256, 101]},  # upscale to 640, fraction 0.5
    {"key": "made_resize_256x100_from_292225", "op": "resize", "from": ["coco_000000292225"], "size": [256, 100]},  # upscale to 416, fraction 0.5
]


@dataclass
class Comparison:
    """One size and precision: the arrays of the reference file, its limits, and the result of the gates."""

    arrays: dict[str, np.ndarray]
    raw_limit: dict[str, float]
    final_limit: dict[str, float]
    passed: bool
    report: dict


def array_sha(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def finite(*outputs: dict[str, np.ndarray]) -> bool:
    """Each value of each output is finite. A row filter or an argmax can hide a NaN from the other gates."""
    return all(bool(np.isfinite(v).all()) for out in outputs for v in out.values())


def parity_frames(coco: Path) -> tuple[list[ParityImage], dict[str, np.ndarray], list[dict]]:
    """The dataset images, the frame of each dataset and made image by key, and the image entries of ``parity.yaml``."""
    images = parity_images(coco)
    frames = {image.key: image.read() for image in images}
    entries = [{"key": i.key, "source": "coco-val2017", "id": i.id, "sha256": i.sha256, "stop_gap": True} for i in images]
    for made in MADE:
        pixels = cv2.resize(frames[made["from"][0]], tuple(made["size"]), interpolation=cv2.INTER_AREA)
        frames[made["key"]] = np.ascontiguousarray(pixels)
        entries.append({"key": made["key"], "made": {k: made[k] for k in ("op", "from", "size")}, "pixels_sha256": array_sha(pixels), "stop_gap": True})
    return images, frames, entries


def upstream(mode: str, model: HostModel, size: str, items: list[dict], work: Path) -> dict:
    """Run a mode of the container side that writes ``upstream.npz``, and return its arrays."""
    folder = work / size
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "items.json").write_text(json.dumps({"family": model.adapter.MODEL_ID, "size": size, "items": items}), encoding="utf-8")
    container.run("openmmlab_exporter.parity.upstream", mode, work / "frames", folder)
    return dict(np.load(folder / "upstream.npz"))
