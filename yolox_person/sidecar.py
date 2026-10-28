"""The ``yolox-person.yaml`` sidecar (a stub while the spec is pending).

This module uses ASD-STE100 Simplified Technical English.

The family writes no sidecar: the sidecar spec is pending (decision 0050, items 6 and 7). The adapter
sets ``capabilities["sidecar"]`` to False, so the pipeline does not call :func:`build_sidecar`. The
function raises ``NotImplementedError``. A later sidecar round writes the content. It needs a sidecar
intake with the verdict ``describes`` first (decision 0050).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .identity import FAMILY

NOT_WRITTEN = (
    FAMILY + " writes no sidecar: the sidecar spec is pending (decision 0050). capabilities['sidecar'] is False."
)


def build_sidecar(artifacts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Raise ``NotImplementedError``. The family has no sidecar content yet (decision 0050)."""
    raise NotImplementedError(NOT_WRITTEN)


__all__ = ["NOT_WRITTEN", "build_sidecar"]
