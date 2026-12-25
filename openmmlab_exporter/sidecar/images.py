"""The standard parity image set of skellyspecs (ADR-Z6JT of skellyspecs) and its persons.

The list is ``parity-images.yaml`` of the skellyspecs checkout. The images come from the local copy
of COCO val2017 (``<coco>/images/val2017``, ``<coco>/annotations``). No image goes into git.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml

from openmmlab_exporter.sidecar import SPECS

LIST = SPECS / "model-sidecars/model-addition-workflow/parity-images.yaml"


@dataclass(frozen=True)
class ParityImage:
    key: str
    id: int
    sha256: str
    path: Path
    persons: list[tuple[str, list[float]]]  # (person key, box xyxy in source pixels)

    def read(self) -> np.ndarray:
        """The host frame: uint8, BGR, (H, W, 3). A grey file gives three equal channels."""
        return cv2.imread(str(self.path), cv2.IMREAD_COLOR)


def parity_images(coco: Path) -> list[ParityImage]:
    """Each image of the list, in list order, with the SHA-256 of its file checked.

    A person is each annotation of the list's annotation file with the category ``person``,
    ``iscrowd`` 0 and a box width and height above 1, in the order of the annotation ID
    (Parity, step 2). The key of a person is ``<image key>_<annotation id>``.
    """
    listed = yaml.safe_load(LIST.read_text(encoding="utf-8"))
    annotations = json.loads((coco / "annotations" / listed["annotations"]).read_text(encoding="utf-8"))
    person = next(c["id"] for c in annotations["categories"] if c["name"] == "person")
    by_image: dict[int, list] = {}
    for a in sorted(annotations["annotations"], key=lambda a: a["id"]):
        x, y, w, h = a["bbox"]
        if a["category_id"] == person and not a["iscrowd"] and w > 1 and h > 1:
            by_image.setdefault(a["image_id"], []).append((a["id"], [x, y, x + w, y + h]))
    images = []
    for item in listed["images"]:
        path = coco / "images" / "val2017" / f"{item['id']:012d}.jpg"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != item["sha256"]:
            raise ValueError(f"{path.name}: SHA-256 {digest} is not the listed {item['sha256']}")
        persons = [(f"{item['key']}_{aid}", box) for aid, box in by_image.get(item["id"], [])]
        images.append(ParityImage(item["key"], item["id"], item["sha256"], path, persons))
    return images
