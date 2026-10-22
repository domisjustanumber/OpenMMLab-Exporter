"""The RTMDet-person family adapter for the generic pipeline.

This package uses ASD-STE100 Simplified Technical English.

``ADAPTER`` is the adapter object. The package does not import ``pipeline``, ``onnx_runtime``,
``onnxruntime``, ``skellybench`` or ``torch``. It returns plain data. It reaches the container only
through ``exporter.docker_runner``.
"""

from __future__ import annotations

from .adapter import ADAPTER, RtmdetPersonAdapter

__all__ = ["ADAPTER", "RtmdetPersonAdapter"]
