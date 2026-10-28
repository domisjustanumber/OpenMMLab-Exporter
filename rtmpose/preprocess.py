"""The sidecar ``input`` declaration of RTMPose Halpe26.

This module uses ASD-STE100 Simplified Technical English.

RTMPose is a top-down pose estimator. The host crops one person box with an affine transform and
resizes the crop to the input size. The values follow the mmpose test pipeline of the seven configs
(the same values as RTMW, decision 0004):

- Color format ``rgb`` (``bgr_to_rgb=True``).
- Normalization ``imagenet_rgb``: mean ``(123.675, 116.28, 103.53)``, standard deviation
  ``(58.395, 57.12, 57.375)``.
- Resize method ``affine_person_crop``, interpolation ``linear``, box expand ratio 1.25 with the
  aspect ratio kept (``GetBBoxCenterScale`` with its default padding, then ``TopdownAffine``).

This package does not run the preprocessing. The consumer of the sidecar does.
"""

from __future__ import annotations

from typing import Any

NORMALIZATION = "imagenet_rgb"
COLOR_FORMAT = "rgb"
IMAGENET_RGB_MEAN = (123.675, 116.28, 103.53)
IMAGENET_RGB_STD = (58.395, 57.12, 57.375)
EXPAND_RATIO = 1.25


def resize_block() -> dict[str, Any]:
    """The sidecar ``input.resize`` block. It returns a new dictionary at each call."""
    return {
        "method": "affine_person_crop",
        "interpolation": "linear",
        "crop_policy": {"expand_ratio": EXPAND_RATIO, "maintain_aspect_ratio": True},
    }


__all__ = [
    "COLOR_FORMAT",
    "EXPAND_RATIO",
    "IMAGENET_RGB_MEAN",
    "IMAGENET_RGB_STD",
    "NORMALIZATION",
    "resize_block",
]
