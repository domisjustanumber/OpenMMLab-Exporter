"""Host preprocessing for the RTMDet-style sidecar input contract.

This module is an independent runtime copy. It does not import the exporter package.

The steps follow the sidecar ``input`` block:

1. Letterbox. Resize keeps the aspect ratio. The size rounds with ``int(x + 0.5)``
   (``half_up``). The resize uses ``cv2.INTER_LINEAR``. The pad goes at the bottom and right
   (``top_left``) with value 114. This is the mmdet test pipeline.
2. Normalize. :func:`make_normalizer` implements the spec section ``pre.normalize``: the modes
   ``none``, ``unit_float``, ``imagenet`` and the ``custom`` object, with the channel order of
   ``input.color_format`` and the override ``normalization_by_precision``. The host names
   ``imagenet_bgr`` and ``imagenet_rgb`` also stay valid as the top-level normalization. They are
   not valid overrides. The optional ``compute_dtype`` (``input.resize.compute_dtype``) gives the
   dtype of the canvas pixels: ``uint8`` or ``float32``.
3. Stack. The tensors become one NCHW float32 batch.

The letterbox returns a :class:`LetterboxMeta`. It holds the scale and the padding that the
decoder needs to unproject boxes to the source image.
Input images are BGR uint8 arrays, as ``cv2.imread`` returns them.

The module also has the top-down crop of the sidecar 2.0.0 spec (``pre.resize.affine_crop``,
``input.resize.method: affine_crop``):

1. :func:`affine_crop_geometry` turns a box into its ROI with rotation 0.
   :func:`affine_crop_roi_geometry` expands an ROI ``(c_x, c_y, w, h, rotation)`` along its own
   axes and sets its aspect ratio. Both return an :class:`AffineCropMeta` with the warp matrix
   ``M``.
2. :func:`affine_person_crop` warps the image with ``cv2.warpAffine``. Pixel centres are at
   integer coordinates (spec decision G79P).
3. :func:`to_model_pixels` and :func:`unproject_affine` map decoded keypoints back to source
   pixels (``post.unprojection``). They add no ``0.5`` offset.

The crop follows the float32 steps of the spec text (skellytracker ADR-3S5G and ADR-G3FA). The
centre and the crop size are float32. The turned points use a float64 ``cos`` and ``sin`` and round
once to float32. ``M`` comes from three float32 point pairs with ``cv2.getAffineTransform``. For a
float32 box, this is the ``M`` of mmpose bit for bit. For an ROI with rotation ``r``, it is the
``M`` of mmpose ``get_warp_matrix`` with ``rot = degrees(r)`` (OpenMMLab-Exporter ADR-WRM2).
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
SPEC_NORMALIZATION_MODES: tuple[str, ...] = ("none", "unit_float", "imagenet")
"""The named modes of the spec section ``pre.normalize``. A ``custom`` object is the fourth mode."""
NORMALIZATION_MODES: tuple[str, ...] = (*NORMALIZATION, "none", "unit_float", "imagenet")
"""The mode strings of :func:`make_normalizer`: the spec modes and the two host ImageNet names."""
CUSTOM_NORMALIZATION_KEYS: tuple[str, ...] = ("mode", "scale", "mean", "std")
PRECISION_KEYS: tuple[str, ...] = ("fp32", "fp16")
INPUT_DTYPES: dict[str, Any] = {"float32": np.float32, "float16": np.float16, "uint8": np.uint8}
"""The values of ``input.dtype`` that :func:`make_normalizer` can cast to."""
COMPUTE_DTYPES: dict[str, Any] = {"uint8": np.uint8, "float32": np.float32}
"""The values of ``input.resize.compute_dtype`` (spec decision PHJ3). The default is ``uint8``."""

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


def _check_custom(normalization: Mapping[str, Any]) -> tuple[float, tuple[float, ...], tuple[float, ...]]:
    """Check a ``custom`` normalization object (``V-pre.normalize-1``). Return scale, mean and std.

    The object holds only ``mode``, ``scale``, ``mean`` and ``std``. ``mode`` must be ``custom``.
    ``scale`` must be positive. It defaults to 1. ``mean`` and ``std`` must have length 3. They
    default to ``[0, 0, 0]`` and ``[1, 1, 1]``.
    """
    if normalization.get("mode") != "custom":
        raise ValueError(f"a normalization object must have mode custom, not {normalization.get('mode')!r}")
    unknown = set(normalization) - set(CUSTOM_NORMALIZATION_KEYS)
    if unknown:
        raise ValueError(f"unknown custom normalization keys: {sorted(unknown)}")
    scale = normalization.get("scale", 1.0)
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not scale > 0:
        raise ValueError(f"custom normalization scale must be a positive number, not {scale!r}")
    stats: list[tuple[float, ...]] = []
    for key, default in (("mean", 0.0), ("std", 1.0)):
        values = normalization.get(key, [default] * 3)
        if isinstance(values, (str, bytes)) or not isinstance(values, Sequence) or len(values) != 3:
            raise ValueError(f"custom normalization {key} must have 3 numbers, not {values!r}")
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in values):
            raise ValueError(f"custom normalization {key} must have 3 numbers, not {values!r}")
        stats.append(tuple(float(value) for value in values))
    return float(scale), stats[0], stats[1]


def _check_top_level(normalization: str | Mapping[str, Any] | None) -> None:
    """Check the top-level ``input.normalization`` (``V-pre.normalize-1``).

    The value must be present. It must be a mode of ``NORMALIZATION_MODES`` or a valid ``custom``
    object. The check runs also when an override replaces the value for the selected precision.
    """
    if normalization is None:
        raise ValueError("input.normalization must be present (V-pre.normalize-1)")
    if isinstance(normalization, Mapping):
        _check_custom(normalization)
    elif not isinstance(normalization, str) or normalization not in NORMALIZATION_MODES:
        raise ValueError(f"unsupported normalization: {normalization!r}")


def resolve_normalization(
    normalization: str | Mapping[str, Any] | None,
    normalization_by_precision: Mapping[str, str] | None = None,
    precision: str = "fp32",
) -> str | Mapping[str, Any]:
    """Return the normalization of one precision (``pre.normalize``, Behaviour).

    The order is ``normalization_by_precision[precision]``, then the top-level
    *normalization*. The top-level *normalization* must be present and valid, also when the
    override replaces it (``V-pre.normalize-1``). The keys of the override must be ``fp32`` or
    ``fp16``. Its values must be spec mode strings (``SPEC_NORMALIZATION_MODES``,
    ``V-pre.normalize-2``). A ``custom`` object is not a valid override. The host names
    ``imagenet_bgr`` and ``imagenet_rgb`` are not valid overrides, because they ignore
    ``input.color_format``. They stay valid only as the top-level *normalization*, for the
    existing callers.
    """
    _check_top_level(normalization)
    if precision not in PRECISION_KEYS:
        raise ValueError(f"unsupported precision: {precision!r}")
    overrides = normalization_by_precision or {}
    unknown = set(overrides) - set(PRECISION_KEYS)
    if unknown:
        raise ValueError(f"normalization_by_precision keys must be precision keys, not {sorted(unknown)}")
    for key, value in overrides.items():
        if not isinstance(value, str) or value not in SPEC_NORMALIZATION_MODES:
            raise ValueError(
                f"normalization_by_precision[{key!r}] must be a spec mode string {SPEC_NORMALIZATION_MODES}, "
                f"not {value!r}"
            )
    return overrides.get(precision, normalization)


def make_normalizer(
    normalization: str | Mapping[str, Any] = "imagenet_bgr",
    color_format: str = "bgr",
    *,
    normalization_by_precision: Mapping[str, str] | None = None,
    precision: str = "fp32",
    dtype: str = "float32",
    compute_dtype: str | None = None,
) -> Callable[[NDArray[Any]], NDArray[Any]]:
    """Return a function from a BGR canvas (HWC) to a CHW tensor (``pre.normalize``).

    The modes are these. ``pixel`` is the 0-255 value of one channel. It is the value that the
    resize gives, in *compute_dtype*.

    - ``none``: ``pixel`` unchanged, cast to *dtype*.
    - ``unit_float``: ``pixel / 255``.
    - ``imagenet``: ``(pixel - mean) / std``. Each channel uses the ImageNet statistics of its
      colour (``NORMALIZATION``).
    - a ``custom`` object: ``(pixel * scale - mean) / std``. ``mean`` and ``std`` are in the
      order of *color_format*.
    - ``imagenet_bgr`` and ``imagenet_rgb``: the host names of ``imagenet`` with ``bgr`` and
      ``rgb``. They set the channel order themselves and ignore *color_format*.

    All modes other than the two host names put the channels in the order of *color_format*.
    The tensor is float32, or *dtype* when *dtype* is not ``float32``.

    Args:
        normalization: ``input.normalization``: a mode string or a ``custom`` object.
        color_format: ``input.color_format`` (``bgr`` or ``rgb``).
        normalization_by_precision: ``input.normalization_by_precision``. Its entry for
            *precision* replaces *normalization* (:func:`resolve_normalization`).
        precision: the selected precision, ``fp32`` or ``fp16``.
        dtype: the input dtype of the graph: ``float32``, ``float16`` or ``uint8``. Only
            ``none`` accepts ``uint8``.
        compute_dtype: ``input.resize.compute_dtype``, the dtype of the canvas pixels. ``uint8``
            pixels must be integers from 0 to 255. ``float32`` pixels can be fractional, and they
            can be below 0 or above 255. ``None`` (the default) uses the canvas as it is, with no
            check. For ``V-pre.normalize-3``, ``None`` counts as ``uint8``. A ``uint8`` *dtype*
            needs ``None`` or ``uint8``.
    """
    if compute_dtype is not None and compute_dtype not in COMPUTE_DTYPES:
        raise ValueError(f"unsupported compute_dtype: {compute_dtype!r}")
    normalization = resolve_normalization(normalization, normalization_by_precision, precision)
    host_name = isinstance(normalization, str) and normalization in NORMALIZATION
    if not host_name and color_format not in ("bgr", "rgb"):
        raise ValueError(f"unsupported color_format: {color_format!r}")
    if dtype not in INPUT_DTYPES:
        raise ValueError(f"unsupported input dtype: {dtype!r}")
    out_dtype = INPUT_DTYPES[dtype]
    if isinstance(normalization, Mapping):
        scale, mean_values, std_values = _check_custom(normalization)
        mode = "custom"
    elif isinstance(normalization, str) and normalization in NORMALIZATION_MODES:
        mode = normalization
    else:
        raise ValueError(f"unsupported normalization: {normalization!r}")
    if mode != "none" and dtype == "uint8":
        raise ValueError(f"a uint8 input needs normalization none, not {mode!r}")
    if dtype == "uint8" and compute_dtype not in (None, "uint8"):
        raise ValueError(f"a uint8 input needs input.resize.compute_dtype uint8 or absent, not {compute_dtype!r} "
                         "(V-pre.normalize-3)")
    compute = None if compute_dtype is None else COMPUTE_DTYPES[compute_dtype]

    def from_resize(mode_function: Callable[[NDArray[Any]], NDArray[Any]]) -> Callable[[NDArray[Any]], NDArray[Any]]:
        # Without compute_dtype, the mode function gets the canvas as it is.
        if compute is None:
            return mode_function

        def checked(canvas_bgr: NDArray[Any]) -> NDArray[Any]:
            pixels = np.asarray(canvas_bgr)
            if pixels.dtype != compute:
                # An 8-bit resize gives integers from 0 to 255. The pixels are not a sidecar value,
                # so the error has no rule ID.
                if compute is np.uint8 and not np.all((pixels >= 0) & (pixels <= 255) & (pixels == np.round(pixels))):
                    raise ValueError("the pixels of an 8-bit resize must be integers from 0 to 255")
                pixels = pixels.astype(compute)
            return mode_function(pixels)

        return checked

    def finish(tensor: NDArray[np.float32]) -> NDArray[Any]:
        return tensor if out_dtype is np.float32 else tensor.astype(out_dtype)

    if mode == "none":
        flip = color_format == "rgb"

        def passthrough(canvas_bgr: NDArray[np.uint8]) -> NDArray[Any]:
            pixels = canvas_bgr[..., ::-1] if flip else canvas_bgr
            return finish(np.ascontiguousarray(pixels.astype(np.float32).transpose(2, 0, 1)))

        return from_resize(passthrough)

    if mode == "unit_float":
        flip = color_format == "rgb"

        def unit(canvas_bgr: NDArray[np.uint8]) -> NDArray[Any]:
            pixels = canvas_bgr[..., ::-1] if flip else canvas_bgr
            return finish(np.ascontiguousarray((pixels.astype(np.float32) / np.float32(255.0)).transpose(2, 0, 1)))

        return from_resize(unit)

    if mode == "custom":
        flip = color_format == "rgb"
        factor = np.float32(scale)
        mean, std = np.array(mean_values, np.float32), np.array(std_values, np.float32)

        def custom(canvas_bgr: NDArray[np.uint8]) -> NDArray[Any]:
            pixels = canvas_bgr[..., ::-1] if flip else canvas_bgr
            values = (pixels.astype(np.float32) * factor - mean) / std
            return finish(np.ascontiguousarray(values.transpose(2, 0, 1)))

        return from_resize(custom)

    host_mode = f"imagenet_{color_format}" if mode == "imagenet" else mode
    mean, std = (np.array(values, np.float32) for values in NORMALIZATION[host_mode])
    flip = host_mode == "imagenet_rgb"

    def normalize(canvas_bgr: NDArray[np.uint8]) -> NDArray[Any]:
        pixels = canvas_bgr[..., ::-1] if flip else canvas_bgr
        return finish(np.ascontiguousarray(((pixels.astype(np.float32) - mean) / std).transpose(2, 0, 1)))

    return from_resize(normalize)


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
"""The spec defaults of ``input.resize.crop_policy`` for ``affine_crop``."""

AFFINE_METHOD = "affine_crop"
"""The ``input.resize.method`` of the top-down crop (skellytracker ADR-G3FA)."""

COORDINATE_SCALES: tuple[str, ...] = ("pixel", "normalized_01", "normalized_11")


class AffineCropMeta(NamedTuple):
    """The crop of one ROI, in source pixels, and the target size.

    ``center_x`` and ``center_y`` are the centre of the ROI. ``crop_w`` and ``crop_h`` are the
    crop size along the ROI axes after the expansion and the aspect-ratio step. These four values
    are float32 values, stored as Python floats. ``target_w`` and ``target_h`` are the model input
    size. ``warp`` is ``M`` row by row: the 6 float64 values that ``cv2.getAffineTransform`` gives.
    ``rotation`` is the ROI rotation in radians (0 for a box).
    """

    center_x: float
    center_y: float
    crop_w: float
    crop_h: float
    target_w: int
    target_h: int
    warp: tuple[float, float, float, float, float, float]
    rotation: float = 0.0

    @property
    def scale_x(self) -> float:
        """Horizontal scale from source pixels to model-input pixels: ``M[0, 0]``."""
        return self.warp[0]

    @property
    def scale_y(self) -> float:
        """Vertical scale from source pixels to model-input pixels: ``M[1, 1]``.

        It comes from the float32 points. It can differ from ``scale_x`` and from
        ``target_h / crop_h``.
        """
        return self.warp[4]

    @property
    def matrix(self) -> NDArray[np.float64]:
        """Return the 2x3 warp matrix ``M`` from source pixels to model-input pixels.

        ``M`` takes the float32 points ``P0``, ``P1`` and ``P2`` of the spec onto ``Q0``, ``Q1``
        and ``Q2``. The centre of the crop goes to ``(T_w / 2, T_h / 2)``. ``M`` is not made from
        ``T_w / crop_w`` and ``T_h / crop_h``.
        """
        return np.array(self.warp, np.float64).reshape(2, 3)

    @property
    def inverse_matrix(self) -> NDArray[np.float64]:
        """Return the 2x3 inverse of ``M``, from model-input pixels to source pixels.

        The inverse is in float64. It uses the operations of ``cv2.invertAffineTransform`` in the
        same order, so the two results are equal.
        """
        (a11, a12, b1), (a21, a22, b2) = self.matrix
        det = a11 * a22 - a12 * a21
        det = 1.0 / det if det != 0 else 0.0
        i11, i22, i12, i21 = a22 * det, a11 * det, -a12 * det, -a21 * det
        return np.array(
            [[i11, i12, -i11 * b1 - i12 * b2], [i21, i22, -i21 * b1 - i22 * b2]],
            np.float64,
        )


def _affine_resize(resize: Mapping[str, Any] | None) -> Mapping[str, Any]:
    """Return the ``input.resize`` block. Refuse a method other than ``affine_crop``."""
    resize = {"method": AFFINE_METHOD} if resize is None else resize
    if resize.get("method") != AFFINE_METHOD:
        raise ValueError(f"unsupported resize method: {resize.get('method')!r}")
    return resize


def crop_policy(resize: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Return the ``crop_policy`` of an ``affine_crop`` resize, with the spec defaults."""
    policy = {**DEFAULT_CROP_POLICY, **(_affine_resize(resize).get("crop_policy") or {})}
    unknown = set(policy) - set(DEFAULT_CROP_POLICY)
    if unknown:
        raise ValueError(f"unknown crop_policy keys: {sorted(unknown)}")
    ratio = policy["expand_ratio"]
    # V-pre.resize.affine_crop-1: a positive expand_ratio and a boolean maintain_aspect_ratio.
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
    """Return the crop of a box ``[x1, y1, x2, y2]`` in source pixels.

    The box gives its ROI with rotation 0 (``pre.resize.affine_crop``, Behaviour, float32): the box
    rounds to float32, ``c = (x1 + x2) * 0.5``, ``w = x2 - x1`` and ``h = y2 - y1``. Then
    :func:`affine_crop_roi_geometry` makes the crop. The result equals the box steps of the text
    before skellytracker ADR-G3FA bit for bit.
    """
    half = np.float32(0.5)
    x1, y1, x2, y2 = (np.float32(float(value)) for value in bbox_xyxy)
    roi = ((x1 + x2) * half, (y1 + y2) * half, x2 - x1, y2 - y1, 0.0)
    return affine_crop_roi_geometry(roi, target_hw, resize, label=f"box {list(bbox_xyxy)!r}")


def affine_crop_roi_geometry(
    roi: Sequence[float],
    target_hw: tuple[int, int],
    resize: Mapping[str, Any] | None = None,
    *,
    label: str | None = None,
) -> AffineCropMeta:
    """Return the crop of an ROI ``(c_x, c_y, w, h, rotation)`` in source pixels.

    This is the normative warp of ``pre.resize.affine_crop`` (Behaviour):

    - ``c_x``, ``c_y``, ``w``, ``h`` and ``expand_ratio`` round to float32. Each operation of the
      crop size rounds its result to float32. ``w`` is along the ROI x axis, ``h`` along its y axis.
    - The size is the ROI size times ``expand_ratio``.
    - If ``maintain_aspect_ratio`` is true, ``a = f32(T_w / T_h)``. If ``w > h * a`` (strict),
      then ``h = w / a``. Otherwise ``w = h * a``.
    - ``cs = cos(rotation)`` and ``sn = sin(rotation)`` are float64. ``P1`` is half the crop width
      from the centre, against the ROI x axis ``(cs, sn)``: one float64 expression for each
      coordinate, rounded once to float32. With ``maintain_aspect_ratio`` true, ``P2`` turns
      ``P0 - P1`` by 90 degrees around ``P1``, in float32. Else ``P2`` is half the crop height from
      the centre, against the ROI y axis ``(-sn, cs)``, in float64 and rounded once.
    - ``M`` comes from the three float32 point pairs with ``cv2.getAffineTransform``.

    Each ROI value must be finite, and the crop size must be positive after the aspect step.
    Else the function raises ``ValueError``. ``target_hw`` is ``[T_h, T_w]``
    (``input.resize.target_size``). ``resize`` is the sidecar ``input.resize`` block. Missing
    ``crop_policy`` keys take the spec defaults.
    """
    import math

    import cv2

    policy = crop_policy(resize)
    target_h, target_w = (int(value) for value in target_hw)
    if target_h <= 0 or target_w <= 0:
        raise ValueError(f"target size must be positive, not {target_hw!r}")
    values = [float(value) for value in roi]
    if len(values) != 5:
        raise ValueError(f"an ROI has five values (c_x, c_y, w, h, rotation), not {len(values)}")
    if not all(math.isfinite(value) for value in values):
        raise ValueError(f"each ROI value must be finite: {values!r}")
    half = np.float32(0.5)
    center_x, center_y, width, height = (np.float32(value) for value in values[:4])
    rotation = values[4]
    ratio = np.float32(float(policy["expand_ratio"]))
    width, height = width * ratio, height * ratio
    keep = policy["maintain_aspect_ratio"]
    if keep:
        aspect = np.float32(target_w / target_h)
        if width > height * aspect:
            height = width / aspect
        else:
            width = height * aspect
    if not (width > 0 and height > 0):
        raise ValueError(f"the {label or f'ROI {values!r}'} gives an empty crop")
    cs, sn = math.cos(rotation), math.sin(rotation)
    half_w, half_h = float(width * half), float(height * half)
    # The three point pairs: src holds P0, P1, P2 in source pixels, dst holds Q0, Q1, Q2.
    src = np.zeros((3, 2), np.float32)
    dst = np.zeros((3, 2), np.float32)
    src[0] = (center_x, center_y)
    dst[0] = (target_w * 0.5, target_h * 0.5)
    src[1] = (float(center_x) - half_w * cs, float(center_y) - half_w * sn)
    dst[1] = (0.0, target_h * 0.5)
    if keep:
        d_x = src[0, 0] - src[1, 0]
        d_y = src[0, 1] - src[1, 1]
        src[2] = (src[1, 0] - d_y, src[1, 1] + d_x)
        dst[2] = (0.0, target_h * 0.5 + target_w * 0.5)
    else:
        src[2] = (float(center_x) + half_h * sn, float(center_y) - half_h * cs)
        dst[2] = (target_w * 0.5, 0.0)
    warp = cv2.getAffineTransform(src, dst)
    return AffineCropMeta(
        float(center_x),
        float(center_y),
        float(width),
        float(height),
        target_w,
        target_h,
        tuple(float(value) for value in warp.ravel()),
        rotation,
    )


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
    """Warp the box of a BGR image to ``target_hw``. Return the crop and its meta.

    ``resize`` is the sidecar ``input.resize`` block with ``method: affine_crop``. The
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

    ``scale`` is ``box_space`` or ``coordinate_space``. ``input_hw`` is ``[height, width]`` of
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
    "AFFINE_METHOD",
    "COMPUTE_DTYPES",
    "COORDINATE_SCALES",
    "DEFAULT_CROP_POLICY",
    "AffineCropMeta",
    "affine_crop_geometry",
    "affine_crop_roi_geometry",
    "affine_person_crop",
    "border_value",
    "crop_policy",
    "to_model_pixels",
    "unproject_affine",
    "DEFAULT_RESIZE",
    "CUSTOM_NORMALIZATION_KEYS",
    "INPUT_DTYPES",
    "NORMALIZATION",
    "NORMALIZATION_MODES",
    "PRECISION_KEYS",
    "SPEC_NORMALIZATION_MODES",
    "resolve_normalization",
    "LetterboxMeta",
    "letterbox",
    "load_image_bgr",
    "make_normalizer",
    "preprocess_batch",
    "round_size",
    "stack_batch",
]
