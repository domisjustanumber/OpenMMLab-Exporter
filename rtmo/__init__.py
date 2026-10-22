"""The RTMO body7 family adapter for the generic pipeline (export only).

This package uses ASD-STE100 Simplified Technical English.

``ADAPTER`` is the adapter object. The package does not import ``pipeline``, ``onnx_runtime``,
``onnxruntime``, ``skellybench`` or ``torch``. It returns plain data. It reaches the container only
through ``exporter.docker_runner``. Accuracy and performance are not implemented (D6).
"""

from __future__ import annotations

from .adapter import ADAPTER, RtmoAdapter

__all__ = ["ADAPTER", "RtmoAdapter"]
