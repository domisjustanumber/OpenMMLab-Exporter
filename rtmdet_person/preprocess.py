"""The adapter reference for RTMDet-person preprocessing.

This module uses ASD-STE100 Simplified Technical English.

It is an independent copy of the host preprocessing. It does not import ``onnx_runtime``. A test
compares it with ``onnx_runtime.preprocess``, so that a change in one place shows in the other.

The steps follow the mmdet test pipeline and the sidecar ``input`` block:

1. Letterbox. ``Resize(keep_ratio=True)`` keeps the aspect ratio. The new size is
   ``int(x + 0.5)`` (``half_up``). The resize uses ``cv2.INTER_LINEAR``. The pad goes at the bottom
   and the right (``top_left``) with value 114.
2. Normalize with ``imagenet_bgr``: BGR order, mean ``(103.53, 116.28, 123.675)`` and standard
   deviation ``(57.375, 57.12, 58.395)``.

Input images are BGR uint8 arrays, as ``cv2.imread`` returns them.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

PAD_VALUE = 114
NORMALIZATION = "imagenet_bgr"
COLOR_FORMAT = "bgr"
IMAGENET_BGR_MEAN = (103.53, 116.28, 123.675)
IMAGENET_BGR_STD = (57.375, 57.12, 58.395)

RESIZE: dict[str, Any] = {
    "method": "letterbox",
    "pad_position": "top_left",
    "rounding": "half_up",
    "pad_value": PAD_VALUE,
    "interpolation": "linear",
}
"""The letterbox as the sidecar ``input.resize`` block."""


def letterbox(image_bgr: NDArray[np.uint8], height: int, width: int) -> tuple[NDArray[np.uint8], tuple[int, int, int, int]]:
    """Resize and pad a BGR image to ``height`` x ``width``.

    Returns the canvas and ``(left, top, new_w, new_h)``. ``left`` and ``top`` are always 0
    because the pad is at the bottom and the right.
    """
    import cv2

    source_h, source_w = image_bgr.shape[:2]
    scale = min(width / source_w, height / source_h)
    new_w = max(1, int(source_w * scale + 0.5))
    new_h = max(1, int(source_h * scale + 0.5))
    canvas = np.full((height, width, 3), PAD_VALUE, np.uint8)
    canvas[:new_h, :new_w] = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    return canvas, (0, 0, new_w, new_h)


def normalize(canvas_bgr: NDArray[np.uint8]) -> NDArray[np.float32]:
    """Normalize a BGR canvas (HWC uint8) to a CHW float32 tensor with ``imagenet_bgr``."""
    mean = np.array(IMAGENET_BGR_MEAN, np.float32)
    std = np.array(IMAGENET_BGR_STD, np.float32)
    pixels = (canvas_bgr.astype(np.float32) - mean) / std
    return np.ascontiguousarray(pixels.transpose(2, 0, 1))


def preprocess(image_bgr: NDArray[np.uint8], height: int, width: int) -> NDArray[np.float32]:
    """Letterbox and normalize one BGR image. Return a CHW float32 tensor."""
    canvas, _ = letterbox(image_bgr, height, width)
    return normalize(canvas)


__all__ = [
    "COLOR_FORMAT",
    "IMAGENET_BGR_MEAN",
    "IMAGENET_BGR_STD",
    "NORMALIZATION",
    "PAD_VALUE",
    "RESIZE",
    "letterbox",
    "normalize",
    "preprocess",
]
