"""The host preprocessing of RTMO body7, as the sidecar declares it.

This module uses ASD-STE100 Simplified Technical English.

mmpose ``BottomupResize`` warps the full image to the input size with ``cv2.warpAffine``. The
warp is centered, keeps the aspect ratio and pads with 114. The skellytracker spec names this
method ``fit`` (decision 0020). The model input is raw 0 to 255 BGR: the ``PoseDataPreprocessor``
of the configs has mean 0, standard deviation 1 and the default ``bgr_to_rgb=False``.

This module holds the declared values only. No code here resizes an image.
"""

from __future__ import annotations

PAD_VALUE = 114
INTERPOLATION = "linear"
NORMALIZATION = "none"
COLOR_FORMAT = "bgr"

RESIZE = {"method": "fit", "pad_value": PAD_VALUE, "interpolation": INTERPOLATION}
"""The sidecar ``input.resize`` block. It has no ``pad_position``, ``rounding`` or ``crop_policy``."""

__all__ = ["COLOR_FORMAT", "INTERPOLATION", "NORMALIZATION", "PAD_VALUE", "RESIZE"]
