"""The source benchmark contract of RTMDet-person (D4).

This module uses ASD-STE100 Simplified Technical English.

The source model is always scored with the benchmark tool of its own library: ``tools/test.py`` of
mmdetection. The tool runs in the Docker image on CUDA device 0. The image pins mmdet to one
version. If the container reports another version, the contract does not hold, and the source pass
must stop ("fail closed") before it scores anything.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

SOURCE_TOOL = "mmdet tools/test.py"
"""The source benchmark tool."""

SOURCE_LIBRARY = "mmdet"
"""The distribution name that gives the tool version."""

SUPPORTED_MMDET_VERSION = "3.3.0"
"""The mmdet version that the image pins (``Dockerfile.exporter``)."""

DEVICE = "cuda:0"
"""The device of the source pass. It must be the same physical GPU as the host CUDA device."""

SCORER_TOOL = "pycocotools"
"""The scorer that the source pass uses in the container."""


class UnsupportedSourceLibraryError(RuntimeError):
    """The container reports an mmdet version that this contract does not support."""


def check_source_environment(environment: Mapping[str, Any]) -> str:
    """Return the benchmark device when the container environment is supported.

    *environment* is the JSON of ``collect_env.py``: it has ``packages``, a map from name to
    version. Raises :class:`UnsupportedSourceLibraryError` when the mmdet version is missing or is
    not :data:`SUPPORTED_MMDET_VERSION`.
    """
    packages = environment.get("packages") or {}
    version = packages.get(SOURCE_LIBRARY)
    if version != SUPPORTED_MMDET_VERSION:
        raise UnsupportedSourceLibraryError(
            f"the container reports {SOURCE_LIBRARY} {version!r}; "
            f"the benchmark contract supports only {SUPPORTED_MMDET_VERSION}"
        )
    return DEVICE


__all__ = [
    "DEVICE",
    "SCORER_TOOL",
    "SOURCE_LIBRARY",
    "SOURCE_TOOL",
    "SUPPORTED_MMDET_VERSION",
    "UnsupportedSourceLibraryError",
    "check_source_environment",
]
