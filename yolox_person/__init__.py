"""The YOLOX-person family adapter for the generic pipeline (export only).

This package uses ASD-STE100 Simplified Technical English.

``ADAPTER`` is the adapter object. The package does not import ``pipeline``, ``onnx_runtime``,
``onnxruntime``, ``skellybench`` or ``torch``. It returns plain data. It reaches the container only
through ``exporter.docker_runner``. The family has no accuracy or performance measurement (D6,
decision 0058), and it writes no sidecar while its sidecar spec is pending (decision 0050).
"""

from __future__ import annotations

from .adapter import ADAPTER, YoloxPersonAdapter

__all__ = ["ADAPTER", "YoloxPersonAdapter"]
