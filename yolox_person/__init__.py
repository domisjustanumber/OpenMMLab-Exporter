"""The YOLOX-person family adapter for the generic pipeline (export only).

This package uses ASD-STE100 Simplified Technical English.

``ADAPTER`` is the adapter object. The package does not import ``pipeline``, ``onnx_runtime``,
``onnxruntime``, ``skellybench`` or ``torch``. It returns plain data. It reaches the container only
through ``exporter.docker_runner``. The family has no accuracy or performance measurement (D6,
decision 0058). ``yolox_person/sidecar.py`` is a sidecar spec 2.0.0 writer (decision 9JQK). The run
writes no sidecar for the family until a sidecar intake has the verdict ``describes`` (decision 0050).
"""

from __future__ import annotations

from .adapter import ADAPTER, YoloxPersonAdapter

__all__ = ["ADAPTER", "YoloxPersonAdapter"]
