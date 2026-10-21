"""Host preprocessing for the RTMDet-style sidecar input contract.

This module is an independent runtime copy. It does not import the legacy exporter code.

The steps follow the sidecar ``input`` block:

1. Letterbox. Resize keeps the aspect ratio. The size rounds with ``int(x + 0.5)``
   (``half_up``). The resize uses ``cv2.INTER_LINEAR``. The pad goes at the bottom and right
   (``top_left``) with value 114. This is the mmdet test pipeline.
2. Normalize. The sidecar ``normalization`` mode picks the mean and standard deviation:
   ``imagenet_bgr``, ``imagenet_rgb`` or ``none``.
3. Stack. The tensors become one NCHW float32 batch.

The letterbox returns a :class:`LetterboxMeta`. It holds the scale and the padding that the
decoder needs to unproject boxes to the source image.
Input images are BGR uint8 arrays, as ``cv2.imread`` returns them.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

DEFAULT_RESIZE: dict[str, Any] = {
    "method": "letterbox",
    "pad_position": "top_left",
    "rounding": "half_up",
    "pad_value": 114,
    "interpolation": "linear",
}
"""The mmdet test-pipeline letterbox, as the sidecar ``input.resize`` block."""

# Mean and standard deviation, in the channel order of the pixels they apply to (0-255 scale).
NORMALIZATION: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {
    "imagenet_bgr": ((103.53, 116.28, 123.675), (57.375, 57.12, 58.395)),
    "imagenet_rgb": ((123.675, 116.28, 103.53), (58.395, 57.12, 57.375)),
}
NORMALIZATION_MODES: tuple[str, ...] = (*NORMALIZATION, "none")

_INTERPOLATION = {
    "linear": "INTER_LINEAR",
    "area": "INTER_AREA",
    "cubic": "INTER_CUBIC",
    "nearest": "INTER_NEAREST",
}


class LetterboxMeta(NamedTuple):
    """Where the resized image sits on the canvas, and the source size.

    ``left`` and ``top`` are the padding offsets. ``new_w`` and ``new_h`` are the rounded
    size of the resized image. ``src_w`` and ``src_h`` are the source size.
    """

    left: int
    top: int
    new_w: int
    new_h: int
    src_w: int
    src_h: int

    @property
    def scale_x(self) -> float:
        """Horizontal scale from source pixels to canvas pixels."""
        return self.new_w / self.src_w

    @property
    def scale_y(self) -> float:
        """Vertical scale from source pixels to canvas pixels."""
        return self.new_h / self.src_h


def round_size(value: float, rounding: str) -> int:
    """Round a resized length with the sidecar ``rounding`` rule."""
    if rounding == "half_up":
        return int(np.floor(value + 0.5))
    if rounding == "half_even":
        return int(round(value))
    raise ValueError(f"unsupported letterbox rounding: {rounding!r}")


def letterbox(
    image: NDArray[np.uint8],
    target_hw: tuple[int, int],
    resize: Mapping[str, Any] | None = None,
) -> tuple[NDArray[np.uint8], LetterboxMeta]:
    """Letterbox a BGR image to ``target_hw`` and return the canvas and its metadata."""
    import cv2

    resize = DEFAULT_RESIZE if resize is None else resize
    if resize.get("method") != "letterbox":
        raise ValueError(f"unsupported resize method: {resize.get('method')!r}")
    target_h, target_w = target_hw
    height, width = image.shape[:2]
    scale = min(target_w / width, target_h / height)
    rounding = resize.get("rounding", "half_up")
    new_w = max(1, round_size(width * scale, rounding))
    new_h = max(1, round_size(height * scale, rounding))
    canvas = np.empty((target_h, target_w, 3), np.uint8)
    canvas[...] = resize.get("pad_value", 114)
    position = resize.get("pad_position", "top_left")
    if position == "top_left":
        left = top = 0
    elif position == "center":
        left, top = (target_w - new_w) // 2, (target_h - new_h) // 2
    else:
        raise ValueError(f"unsupported pad_position: {position!r}")
    name = resize.get("interpolation", "linear")
    if name not in _INTERPOLATION:
        raise ValueError(f"unsupported interpolation: {name!r}")
    flag = getattr(cv2, _INTERPOLATION[name])
    canvas[top : top + new_h, left : left + new_w] = cv2.resize(image, (new_w, new_h), interpolation=flag)
    return canvas, LetterboxMeta(left, top, new_w, new_h, width, height)


def make_normalizer(
    normalization: str = "imagenet_bgr",
    color_format: str = "bgr",
) -> Callable[[NDArray[np.uint8]], NDArray[np.float32]]:
    """Return a function from a BGR canvas (HWC uint8) to a CHW float32 tensor.

    Args:
        normalization: ``imagenet_bgr``, ``imagenet_rgb`` or ``none``.
        color_format: channel order of the model input when *normalization* is ``none``
            (``bgr`` or ``rgb``). The ImageNet modes fix the order themselves.
    """
    if normalization not in NORMALIZATION_MODES:
        raise ValueError(f"unsupported normalization: {normalization!r}")
    if normalization == "none":
        if color_format not in ("bgr", "rgb"):
            raise ValueError(f"unsupported color_format: {color_format!r}")
        flip = color_format == "rgb"

        def passthrough(canvas_bgr: NDArray[np.uint8]) -> NDArray[np.float32]:
            pixels = canvas_bgr[..., ::-1] if flip else canvas_bgr
            return np.ascontiguousarray(pixels.astype(np.float32).transpose(2, 0, 1))

        return passthrough

    mean, std = (np.array(values, np.float32) for values in NORMALIZATION[normalization])
    flip = normalization == "imagenet_rgb"

    def normalize(canvas_bgr: NDArray[np.uint8]) -> NDArray[np.float32]:
        pixels = canvas_bgr[..., ::-1] if flip else canvas_bgr
        return np.ascontiguousarray(((pixels.astype(np.float32) - mean) / std).transpose(2, 0, 1))

    return normalize


def stack_batch(tensors: Sequence[NDArray[np.float32]]) -> NDArray[np.float32]:
    """Stack CHW tensors into one NCHW float32 batch."""
    return np.ascontiguousarray(np.stack(list(tensors)), dtype=np.float32)


def preprocess_batch(
    images: Sequence[NDArray[np.uint8]],
    target_hw: tuple[int, int],
    *,
    resize: Mapping[str, Any] | None = None,
    normalization: str = "imagenet_bgr",
    color_format: str = "bgr",
) -> tuple[NDArray[np.float32], list[LetterboxMeta]]:
    """Letterbox, normalize and stack BGR images. Return the batch and one meta per image."""
    normalize = make_normalizer(normalization, color_format)
    tensors: list[NDArray[np.float32]] = []
    metas: list[LetterboxMeta] = []
    for image in images:
        canvas, meta = letterbox(image, target_hw, resize)
        tensors.append(normalize(canvas))
        metas.append(meta)
    return stack_batch(tensors), metas


def load_image_bgr(path: str | Path) -> NDArray[np.uint8]:
    """Read an image file as a BGR uint8 array."""
    import cv2

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"cannot read image: {path}")
    return image


__all__ = [
    "DEFAULT_RESIZE",
    "NORMALIZATION",
    "NORMALIZATION_MODES",
    "LetterboxMeta",
    "letterbox",
    "load_image_bgr",
    "make_normalizer",
    "preprocess_batch",
    "round_size",
    "stack_batch",
]
