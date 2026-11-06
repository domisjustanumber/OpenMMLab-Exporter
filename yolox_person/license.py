"""The ``license`` block of the ``yolox-person.yaml`` sidecar.

This module uses ASD-STE100 Simplified Technical English.

The fields follow skellytracker ADR-SE3Y (section ``common.license``, draft) item 2. The values come
from the license research of 2026-11-06 and the rulings of the user on that date
(ADR-EC75). ``README.md`` of this package has the dataset table, under "License and training
data". All six sizes share this block.

- ``model``: the weights carry the license of the repository, ``Apache-2.0`` (mmpose v1.3.2
  ``LICENSE``). OpenMMLab gives no separate license for the weights.
- ``training_data``: the six configs train on ``training_humanart_coco.json``, that is COCO
  train2017 (person) and Human-Art. They start from random weights, so there is no pretraining
  dataset.
- COCO 2017 is ``CC-BY-4.0 AND LicenseRef-COCO-Images``: the annotations are CC BY 4.0, and the
  images keep their Flickr terms (user ruling Q1).
- Human-Art is ``CC-BY-NC-SA-4.0``. Thus the training data does not clear the model for commercial
  use, although the weights are ``Apache-2.0``.
"""

from __future__ import annotations

import copy
from typing import Any

MMPOSE_LICENSE_URL = "https://github.com/open-mmlab/mmpose/blob/v1.3.2/LICENSE"

COCO_2017_LICENSE = {"id": "CC-BY-4.0 AND LicenseRef-COCO-Images", "url": "https://cocodataset.org/#termsofuse"}
"""COCO 2017: the annotations are CC BY 4.0. The images keep their Flickr terms (user ruling Q1)."""

HUMAN_ART_LICENSE = {
    "id": "CC-BY-NC-SA-4.0",
    "url": "https://docs.google.com/document/d/19j-6GFOCYBDU4CxwRSKgORndse_j5iHGK0RCJ2TvXNQ/edit?usp=sharing",
}
"""The "Data license" document that the Human-Art download form links."""

LICENSE: dict[str, Any] = {
    "model": {"id": "Apache-2.0", "url": MMPOSE_LICENSE_URL},
    "training_data": [
        {
            "name": "COCO 2017 (train2017, person annotations)",
            "url": "https://cocodataset.org/",
            "use": "training",
            "license": COCO_2017_LICENSE,
        },
        {
            "name": "Human-Art",
            "url": "https://idea-research.github.io/HumanArt/",
            "use": "training",
            "license": HUMAN_ART_LICENSE,
        },
    ],
}
"""The ``license`` block of the family (skellytracker ADR-SE3Y item 2)."""


def license_block() -> dict[str, Any]:
    """Return a copy of :data:`LICENSE`. The writer can change the copy without effect on the constant."""
    return copy.deepcopy(LICENSE)


__all__ = ["COCO_2017_LICENSE", "HUMAN_ART_LICENSE", "LICENSE", "MMPOSE_LICENSE_URL", "license_block"]
