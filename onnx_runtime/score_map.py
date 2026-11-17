"""Host keypoint score map (proposed section ``post.keypoint.score_map``).

This module maps the raw decode score of each keypoint to a score in ``[0, 1]`` with the logistic
map of ``sizes.<size>.score_map``. It uses NumPy only.

For each keypoint ``k`` of the landmark-schema group ``g`` with the raw score ``raw``:

```text
(a, b) = score_map.groups[g]   when the map has a pair for g
         (score_map.a, score_map.b)  otherwise
score  = 0                                  when the keypoint is missing (raw is NaN or raw <= 0)
         1 / (1 + exp(-(a * raw + b)))      otherwise
```

The arithmetic is float64. ``raw = +inf`` gives 1. The result is float32. The missing rule runs on
the raw score before the map, so the map does not change which keypoints are missing.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

LOGISTIC = "logistic"


def _pair(value: Mapping[str, Any], where: str) -> tuple[float, float]:
    a, b = value.get("a"), value.get("b")
    for name, number in (("a", a), ("b", b)):
        if isinstance(number, bool) or not isinstance(number, (int, float)) or not math.isfinite(number):
            raise ValueError(f"{where}.{name} must be a finite number, not {number!r}")
    if a <= 0:
        raise ValueError(f"{where}.a must be > 0, not {a!r}")
    return float(a), float(b)


def map_scores(raw_scores: ArrayLike, score_map: Mapping[str, Any],
               point_groups: Sequence[str] | None = None) -> NDArray[np.float32]:
    """Return the mapped score of each keypoint of ``(..., K)`` raw scores.

    ``point_groups`` is the landmark-schema group of each of the ``K`` keypoints. It is needed only
    when ``score_map`` has ``groups``. A group name that is not in ``point_groups`` raises
    ``ValueError``.
    """
    if score_map.get("method") != LOGISTIC:
        raise ValueError(f"score_map.method must be {LOGISTIC!r}, not {score_map.get('method')!r}")
    raw = np.asarray(raw_scores, dtype=np.float32).astype(np.float64)
    count = raw.shape[-1]
    a_k, b_k = (np.full(count, v) for v in _pair(score_map, "score_map"))
    groups = score_map.get("groups") or {}
    if groups:
        if point_groups is None or len(point_groups) != count:
            raise ValueError(f"point_groups must name the group of each of the {count} keypoints")
        names = np.asarray(point_groups, dtype=object)
        for name, pair in groups.items():
            members = names == name
            if not members.any():
                raise ValueError(f"score_map.groups.{name} is not a group of the landmark schema")
            a_k[members], b_k[members] = _pair(pair, f"score_map.groups.{name}")
    present = raw > 0  # False for NaN
    z = a_k * np.where(present, raw, 0.0) + b_k
    mapped = 0.5 * (1.0 + np.tanh(0.5 * z))  # the logistic function without an exp overflow
    return np.where(present, mapped, 0.0).astype(np.float32)


__all__ = ["LOGISTIC", "map_scores"]
