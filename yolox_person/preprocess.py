"""The declared host preprocessing of YOLOX-person.

This module uses ASD-STE100 Simplified Technical English.

The values follow the mmdet test pipeline of the six configs:

- ``Resize(keep_ratio=True)`` to the input size, then ``Pad(pad_to_square=True)`` with value 114. The
  image is at the top-left corner, so the pad is at the bottom and the right (``top_left``). mmdet
  rounds the new size with ``int(x + 0.5)`` (``half_up``). The resize uses ``cv2.INTER_LINEAR``.
- No mean and no standard deviation (``normalization: none``). The input is BGR, 0 to 255.

rtmlib uses the same top-left paste with 114, but it rounds the new size down
(``rtmlib/tools/object_detection/yolox.py``).

This module holds the declared values only. No code here resizes an image, and no pass uses the
values yet: the family is export only (D6, decision 0058). A later accuracy pass needs a letterbox
here and its copy in ``onnx_runtime`` (``AGENTS.md`` section 5).
"""

from __future__ import annotations

from typing import Any

PAD_VALUE = 114
INTERPOLATION = "linear"
NORMALIZATION = "none"
COLOR_FORMAT = "bgr"

RESIZE: dict[str, Any] = {
    "method": "letterbox",
    "pad_position": "top_left",
    "rounding": "half_up",
    "pad_value": PAD_VALUE,
    "interpolation": INTERPOLATION,
}
"""The letterbox as a sidecar ``input.resize`` block."""

__all__ = ["COLOR_FORMAT", "INTERPOLATION", "NORMALIZATION", "PAD_VALUE", "RESIZE"]
