"""Host preprocessing for the RTMDet-style sidecar input contract.

This module is an independent runtime copy. It does not import the exporter package.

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

The module also has the top-down person crop of the sidecar 2.0.0 spec
(``pre.resize.affine_person_crop``):

1. :func:`affine_crop_geometry` expands the person box and sets its aspect ratio. It returns an
   :class:`AffineCropMeta` with the warp matrix ``M``.
2. :func:`affine_person_crop` warps the image with ``cv2.warpAffine``. Pixel centres are at
   integer coordinates (spec decision G79P).
3. :func:`to_model_pixels` and :func:`unproject_affine` map decoded keypoints back to source
   pixels (``post.unprojection``). They add no ``0.5`` offset.

The crop follows the spec text. It does not copy the float32 ``cv2.getAffineTransform`` of mmpose.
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


# --------------------------------------------------------------------------- affine person crop

DEFAULT_CROP_POLICY: dict[str, Any] = {
    "expand_ratio": 1.25,
    "maintain_aspect_ratio": True,
    "pad_value": 0,
}
"""The spec defaults of ``input.resize.crop_policy`` for ``affine_person_crop``."""

COMPUTE_DTYPES: dict[str, Any] = {"uint8": np.uint8, "float32": np.float32}
"""The values of ``input.resize.compute_dtype`` (spec decision PHJ3). The default is ``uint8``."""

COORDINATE_SCALES: tuple[str, ...] = ("pixel", "normalized_01", "normalized_11")


class AffineCropMeta(NamedTuple):
    """The crop of one person box, in source pixels, and the target size.

    ``center_x`` and ``center_y`` are the centre of the box. ``crop_w`` and ``crop_h`` are the
    crop size after the expansion and the aspect-ratio step. ``target_w`` and ``target_h`` are
    the model input size. The rotation is always 0.
    """

    center_x: float
    center_y: float
    crop_w: float
    crop_h: float
    target_w: int
    target_h: int

    @property
    def scale_x(self) -> float:
        """Horizontal scale from source pixels to model-input pixels."""
        return self.target_w / self.crop_w

    @property
    def scale_y(self) -> float:
        """Vertical scale from source pixels to model-input pixels."""
        return self.target_h / self.crop_h

    @property
    def matrix(self) -> NDArray[np.float64]:
        """Return the 2x3 warp matrix ``M`` from source pixels to model-input pixels.

        ``M`` takes the crop around the centre onto ``[0, T_w] x [0, T_h]``. The centre of the
        crop goes to ``(T_w / 2, T_h / 2)``.
        """
        sx, sy = self.scale_x, self.scale_y
        return np.array(
            [
                [sx, 0.0, self.target_w / 2 - sx * self.center_x],
                [0.0, sy, self.target_h / 2 - sy * self.center_y],
            ],
            np.float64,
        )

    @property
    def inverse_matrix(self) -> NDArray[np.float64]:
        """Return the 2x3 inverse of ``M``, from model-input pixels to source pixels."""
        (sx, _, tx), (_, sy, ty) = self.matrix
        return np.array([[1 / sx, 0.0, -tx / sx], [0.0, 1 / sy, -ty / sy]], np.float64)


def _affine_resize(resize: Mapping[str, Any] | None) -> Mapping[str, Any]:
    """Return the ``input.resize`` block. Refuse a method other than ``affine_person_crop``."""
    resize = {"method": "affine_person_crop"} if resize is None else resize
    if resize.get("method") != "affine_person_crop":
        raise ValueError(f"unsupported resize method: {resize.get('method')!r}")
    return resize


def crop_policy(resize: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Return the ``crop_policy`` of an ``affine_person_crop`` resize, with the spec defaults."""
    policy = {**DEFAULT_CROP_POLICY, **(_affine_resize(resize).get("crop_policy") or {})}
    unknown = set(policy) - set(DEFAULT_CROP_POLICY)
    if unknown:
        raise ValueError(f"unknown crop_policy keys: {sorted(unknown)}")
    ratio = policy["expand_ratio"]
    # V-pre.resize.affine_person_crop-1: a positive expand_ratio and a boolean maintain_aspect_ratio.
    if isinstance(ratio, bool) or not isinstance(ratio, (int, float)) or not ratio > 0:
        raise ValueError(f"crop_policy.expand_ratio must be a positive number, not {ratio!r}")
    keep = policy["maintain_aspect_ratio"]
    if not isinstance(keep, bool):
        raise ValueError(f"crop_policy.maintain_aspect_ratio must be a boolean, not {keep!r}")
    return policy


def affine_crop_geometry(
    bbox_xyxy: Sequence[float],
    target_hw: tuple[int, int],
    resize: Mapping[str, Any] | None = None,
) -> AffineCropMeta:
    """Return the crop of a person box ``[x1, y1, x2, y2]`` in source pixels.

    This is the normative warp of ``pre.resize.affine_person_crop``:

    - The centre is the box centre.
    - The size is the box size times ``expand_ratio``.
    - If ``maintain_aspect_ratio`` is true, the shorter side grows to the aspect ratio
      ``T_w / T_h``.

    ``target_hw`` is ``[T_h, T_w]`` (``input.resize.target_size``). ``resize`` is the sidecar
    ``input.resize`` block. Missing ``crop_policy`` keys take the spec defaults.
    """
    policy = crop_policy(resize)
    target_h, target_w = (int(value) for value in target_hw)
    if target_h <= 0 or target_w <= 0:
        raise ValueError(f"target size must be positive, not {target_hw!r}")
    x1, y1, x2, y2 = (float(value) for value in bbox_xyxy)
    ratio = float(policy["expand_ratio"])
    center_x, center_y = (x1 + x2) / 2, (y1 + y2) / 2
    width, height = (x2 - x1) * ratio, (y2 - y1) * ratio
    if policy["maintain_aspect_ratio"]:
        if width > height * (target_w / target_h):
            height = width * (target_h / target_w)
        else:
            width = height * (target_w / target_h)
    if not (width > 0 and height > 0):
        raise ValueError(f"the person box {list(bbox_xyxy)!r} gives an empty crop")
    return AffineCropMeta(center_x, center_y, width, height, target_w, target_h)


def border_value(pad_value: Any, color_format: str = "bgr") -> tuple[float, float, float]:
    """Return the BGR border of the warp for ``crop_policy.pad_value``.

    A scalar ``s`` gives ``[s, s, s]`` (spec decision BJF9). An array gives one value for each
    channel in the order of ``input.color_format``. The host image is BGR, so the function
    reverses an ``rgb`` array.
    """
    if color_format not in ("bgr", "rgb"):
        raise ValueError(f"unsupported color_format: {color_format!r}")
    if isinstance(pad_value, bool):
        raise ValueError(f"pad_value must be a number or 3 numbers, not {pad_value!r}")
    if isinstance(pad_value, (int, float)):
        values = [float(pad_value)] * 3
    else:
        values = [float(value) for value in pad_value]
        if len(values) != 3:
            raise ValueError(f"pad_value must be a number or 3 numbers, not {pad_value!r}")
        if color_format == "rgb":
            values.reverse()
    return values[0], values[1], values[2]


def affine_person_crop(
    image: NDArray[np.uint8],
    bbox_xyxy: Sequence[float],
    target_hw: tuple[int, int],
    resize: Mapping[str, Any] | None = None,
    *,
    color_format: str = "bgr",
) -> tuple[NDArray[Any], AffineCropMeta]:
    """Warp the person box of a BGR image to ``target_hw``. Return the crop and its meta.

    ``resize`` is the sidecar ``input.resize`` block with ``method: affine_person_crop``. The
    call is ``cv2.warpAffine(src, M, (T_w, T_h), <interpolation>, BORDER_CONSTANT, border)``.
    The destination pixel ``(x, y)`` samples the source at ``M^-1 (x, y, 1)`` (spec decision
    G79P). ``color_format`` is ``input.color_format``. It sets the channel order of an array
    ``pad_value``. The crop has the ``compute_dtype`` of ``resize``: ``uint8`` (the default) or
    ``float32`` on the 0-255 scale, with no rounding or clamp (spec decision PHJ3).
    """
    import cv2

    resize = _affine_resize(resize)
    meta = affine_crop_geometry(bbox_xyxy, target_hw, resize)
    name = resize.get("interpolation", "linear")
    if name not in _INTERPOLATION:
        raise ValueError(f"unsupported interpolation: {name!r}")
    compute = resize.get("compute_dtype", "uint8")
    if compute not in COMPUTE_DTYPES:
        raise ValueError(f"unsupported compute_dtype: {compute!r}")
    source = np.ascontiguousarray(image, dtype=COMPUTE_DTYPES[compute])
    crop = cv2.warpAffine(
        source,
        meta.matrix,
        (meta.target_w, meta.target_h),
        flags=getattr(cv2, _INTERPOLATION[name]),
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_value(crop_policy(resize)["pad_value"], color_format),
    )
    return crop, meta


def to_model_pixels(
    points_xy: NDArray[Any] | Sequence[Any],
    scale: str,
    input_hw: tuple[int, int],
) -> NDArray[np.float64]:
    """Convert decoded ``(..., 2)`` positions to model-input pixels (``post.unprojection``).

    ``scale`` is ``box_scale`` or ``coordinate_scale``. ``input_hw`` is ``[height, width]`` of
    the model input. ``normalized_01`` multiplies by the width and the height.
    ``normalized_11`` maps ``[-1, 1]`` to ``[0, width]`` and ``[0, height]``.
    """
    points = np.asarray(points_xy, np.float64)
    if points.shape[-1:] != (2,):
        raise ValueError(f"positions must have shape (..., 2), not {points.shape}")
    height, width = input_hw
    size = np.array([width, height], np.float64)
    if scale == "pixel":
        return points.copy()
    if scale == "normalized_01":
        return points * size
    if scale == "normalized_11":
        return (points + 1) / 2 * size
    raise ValueError(f"unsupported coordinate scale: {scale!r}")


def unproject_affine(
    points_xy: NDArray[Any] | Sequence[Any],
    meta: AffineCropMeta,
    *,
    scale: str = "pixel",
) -> NDArray[np.float64]:
    """Map decoded ``(..., 2)`` keypoints of an affine crop back to source pixels.

    The positions first go to model-input pixels (:func:`to_model_pixels`). Then the inverse of
    ``M`` maps them to the source image. The positions are pixel indices of ``cv2.warpAffine``.
    No step adds or removes a ``0.5`` offset (spec decision G79P).
    """
    model = to_model_pixels(points_xy, scale, (meta.target_h, meta.target_w))
    inverse = meta.inverse_matrix
    return model @ inverse[:, :2].T + inverse[:, 2]


__all__ = [
    "COMPUTE_DTYPES",
    "COORDINATE_SCALES",
    "DEFAULT_CROP_POLICY",
    "AffineCropMeta",
    "affine_crop_geometry",
    "affine_person_crop",
    "border_value",
    "crop_policy",
    "to_model_pixels",
    "unproject_affine",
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
