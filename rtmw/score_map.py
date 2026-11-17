"""The ``sizes.<size>.score_map`` blocks of the ``rtmw-wholebody133.yaml`` sidecar.

This module uses ASD-STE100 Simplified Technical English.

The block maps the raw SimCC score of a keypoint to ``[0, 1]``:
``1 / (1 + exp(-(a * raw + b)))`` (the proposed section ``post.keypoint.score_map`` of the
skellytracker proposal ``proposal-simcc-score-map@openmmlab-exporter``). The numbers come from the
fit procedure ``score-map-fit-v1`` on COCO-WholeBody v1.0 val (ADR-Q7GS). A group of the landmark
schema ``COCO_WholeBody`` gets its own pair only when the size pair gives a group ECE ``> 0.02``.
``left_hand`` and ``right_hand`` share one pooled pair. ADR-557Y records the writer change.

The pairs belong to the fp32 weights of each size. They also serve the fp16 artifact of the size
(fit procedure step 9; ADR-Q7GS). The ``license`` block does not change (user decision of
2026-11-16).
"""

from __future__ import annotations

import copy
from typing import Any

LANDMARK_GROUPS = ("body", "feet", "face", "left_hand", "right_hand")
"""The groups of the landmark schema ``COCO_WholeBody``, in output order."""

FIT = {"dataset": "COCO-WholeBody v1.0", "split": "val", "recipe": "score-map-fit-v1"}

SCORE_MAPS: dict[str, dict[str, Any]] = {
    "m": {"a": 8.1176, "b": -4.1208,
          "groups": {"body": {"a": 8.6158, "b": -4.3577}, "feet": {"a": 8.7918, "b": -3.9831}}},
    "l-256": {"a": 8.2948, "b": -4.3772,
              "groups": {"body": {"a": 8.6926, "b": -4.5592}, "feet": {"a": 9.1933, "b": -4.3199}}},
    "x-256": {"a": 8.0613, "b": -4.2109,
              "groups": {"body": {"a": 7.9494, "b": -4.0804}, "feet": {"a": 7.857, "b": -3.8762}}},
    "l-384": {"a": 1.111, "b": -3.161,
              "groups": {"body": {"a": 1.4181, "b": -4.0784}, "feet": {"a": 1.3327, "b": -3.8127}}},
    "x-384": {"a": 0.8944, "b": -4.653,
              "groups": {"body": {"a": 0.8629, "b": -4.4277}, "feet": {"a": 1.0674, "b": -5.2791},
                         "left_hand": {"a": 1.0031, "b": -5.623}, "right_hand": {"a": 1.0031, "b": -5.623}}},
}
"""The fitted pairs of each size (ADR-Q7GS, ``fit.json``)."""


def score_map_block(size_key: str) -> dict[str, Any]:
    """Return a new ``score_map`` block of one size: ``method``, ``a``, ``b``, ``groups`` and ``fit``."""
    if size_key not in SCORE_MAPS:
        raise KeyError(f"size {size_key!r} has no fitted score map")
    entry = copy.deepcopy(SCORE_MAPS[size_key])
    return {"method": "logistic", "a": entry["a"], "b": entry["b"], "groups": entry["groups"], "fit": dict(FIT)}


__all__ = ["FIT", "LANDMARK_GROUPS", "SCORE_MAPS", "score_map_block"]
