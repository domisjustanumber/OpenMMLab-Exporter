"""Host unprojection of the sidecar 2.0.0 spec (``post.unprojection``).

This module maps decoded points and boxes from the model input back to the source image. It
uses NumPy only. It does not import ``cv2`` or ``onnxruntime``.

The unprojection has two steps:

1. :func:`to_model_pixels` converts the decoded values to model-input pixels. ``scale`` is
   ``decode.box_scale`` or ``pose.decode.coordinate_scale``: ``pixel``, ``normalized_01`` or
   ``normalized_11``.
2. The Inverse of the resize method maps model-input pixels to source pixels:

   - ``letterbox``: ``x_src = (x - left) * (src_w / n_w)``, with the rounded ``n_w`` and ``n_h``
     and the pad offsets of ``pad_position`` (:class:`~onnx_runtime.preprocess.LetterboxMeta`).
   - ``stretch``: ``x_src = x * (src_w / T_w)`` (:class:`StretchMeta`).
   - ``fit``: ``x_src = (x - left) / s``, with the unrounded ``s``, ``left`` and ``top``
     (:class:`FitMeta`).
   - ``none``: the identity (:class:`NoResizeMeta`).
   - ``affine_person_crop``: the inverse of the warp ``M``
     (:class:`~onnx_runtime.preprocess.AffineCropMeta`).

No step adds or removes a ``0.5`` offset (spec decision G79P). The source coordinates keep the
pixel-centre convention of the resize method.

A box can then get the clamp of ``clamp_boxes``: each x goes to ``[0, src_w]`` and each y to
``[0, src_h]``. The clamp comes after the unprojection. The ``min_box_size`` filter is not in this
module. It is a step of the detection decode.

Two dtype rules apply:

- A point result is float64, as :func:`~onnx_runtime.preprocess.unproject_affine` gives it.
- A box result keeps a float32 or float64 input dtype. Another input dtype gives float64. For a
  letterbox with ``scale: pixel``, :func:`unproject_letterbox_boxes` does the arithmetic of the
  ``NmsDecoder`` unprojection in the same order. A float32 decoder can call it and keep
  bit-identical results.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from .preprocess import (
    AffineCropMeta,
    LetterboxMeta,
    affine_crop_geometry,
    round_size,
    to_model_pixels,
    unproject_affine,
)

RESIZE_METHODS: tuple[str, ...] = ("letterbox", "stretch", "fit", "none", "affine_person_crop")
"""The values of ``input.resize.method`` that have an Inverse."""


class StretchMeta(NamedTuple):
    """The ``stretch`` resize of one source image. The x and y scales are independent."""

    target_w: int
    target_h: int
    src_w: int
    src_h: int


class FitMeta(NamedTuple):
    """The ``fit`` warp of one source image.

    ``scale`` is ``s``. ``left`` and ``top`` are the fractional offsets. The values are not
    rounded. ``target_w`` and ``target_h`` are the canvas size.
    """

    scale: float
    left: float
    top: float
    target_w: int
    target_h: int
    src_w: int
    src_h: int


class NoResizeMeta(NamedTuple):
    """The ``none`` resize: the model input is the source image."""

    src_w: int
    src_h: int


Geometry = LetterboxMeta | StretchMeta | FitMeta | NoResizeMeta | AffineCropMeta
"""The geometry of one resize. The Inverse of each method reads one of these types."""


def _target(target_hw: Sequence[int]) -> tuple[int, int]:
    target_h, target_w = (int(value) for value in target_hw)
    if target_h <= 0 or target_w <= 0:
        raise ValueError(f"target size must be positive, not {list(target_hw)!r}")
    return target_h, target_w


def _source(src_w: int, src_h: int) -> tuple[int, int]:
    if int(src_w) <= 0 or int(src_h) <= 0:
        raise ValueError(f"source size must be positive, not {src_w} x {src_h}")
    return int(src_w), int(src_h)


def letterbox_geometry(
    src_w: int,
    src_h: int,
    target_hw: Sequence[int],
    resize: Mapping[str, Any] | None = None,
) -> LetterboxMeta:
    """Return the letterbox geometry of a ``src_w`` x ``src_h`` source, without an image.

    This is the arithmetic of :func:`~onnx_runtime.preprocess.letterbox`:
    ``s = min(T_w / src_w, T_h / src_h)``, ``n = max(1, R(src * s))`` with ``R`` = ``rounding``,
    and the pad offsets of ``pad_position`` (``top_left`` or ``center``). For ``center``, an odd
    remainder goes to the right and the bottom. ``resize`` is the sidecar ``input.resize`` block.
    Missing keys take the values of ``DEFAULT_RESIZE`` (``half_up``, ``top_left``).
    """
    resize = {"method": "letterbox"} if resize is None else resize
    if resize.get("method", "letterbox") != "letterbox":
        raise ValueError(f"unsupported resize method: {resize.get('method')!r}")
    width, height = _source(src_w, src_h)
    target_h, target_w = _target(target_hw)
    scale = min(target_w / width, target_h / height)
    rounding = resize.get("rounding", "half_up")
    new_w = max(1, round_size(width * scale, rounding))
    new_h = max(1, round_size(height * scale, rounding))
    position = resize.get("pad_position", "top_left")
    if position == "top_left":
        left = top = 0
    elif position == "center":
        left, top = (target_w - new_w) // 2, (target_h - new_h) // 2
    else:
        raise ValueError(f"unsupported pad_position: {position!r}")
    return LetterboxMeta(left, top, new_w, new_h, width, height)


def stretch_geometry(src_w: int, src_h: int, target_hw: Sequence[int]) -> StretchMeta:
    """Return the ``stretch`` geometry: the source goes to ``target_hw`` with independent scales."""
    width, height = _source(src_w, src_h)
    target_h, target_w = _target(target_hw)
    return StretchMeta(target_w, target_h, width, height)


def fit_geometry(src_w: int, src_h: int, target_hw: Sequence[int]) -> FitMeta:
    """Return the ``fit`` geometry: ``s = min(T_w / src_w, T_h / src_h)`` and the centre offsets.

    ``left = (T_w - src_w * s) / 2`` and ``top = (T_h - src_h * s) / 2``. The values are not
    rounded. The warp is ``M = [[s, 0, left], [0, s, top]]``.
    """
    width, height = _source(src_w, src_h)
    target_h, target_w = _target(target_hw)
    scale = min(target_w / width, target_h / height)
    left = (target_w - width * scale) / 2
    top = (target_h - height * scale) / 2
    return FitMeta(scale, left, top, target_w, target_h, width, height)


def resize_geometry(
    resize: Mapping[str, Any],
    *,
    src_wh: Sequence[int] | None = None,
    target_hw: Sequence[int] | None = None,
    bbox_xyxy: Sequence[float] | None = None,
) -> Geometry:
    """Return the geometry of the sidecar ``input.resize`` block for one source image or person box.

    ``src_wh`` is ``(src_w, src_h)``. ``letterbox``, ``stretch``, ``fit`` and ``none`` need it.
    ``target_hw`` is ``[T_h, T_w]``. The default is ``resize["target_size"]``. ``none`` does not use
    it. ``bbox_xyxy`` is the person box of an ``affine_person_crop``.
    """
    method = resize.get("method")
    if method not in RESIZE_METHODS:
        raise ValueError(f"unsupported resize method: {method!r}")
    if method == "affine_person_crop":
        if bbox_xyxy is None:
            raise ValueError("affine_person_crop needs the person box bbox_xyxy")
        return affine_crop_geometry(bbox_xyxy, _target_of(resize, target_hw), resize)
    if src_wh is None:
        raise ValueError(f"the resize method {method!r} needs the source size src_wh")
    src_w, src_h = src_wh
    if method == "none":
        width, height = _source(src_w, src_h)
        return NoResizeMeta(width, height)
    target = _target_of(resize, target_hw)
    if method == "letterbox":
        return letterbox_geometry(src_w, src_h, target, resize)
    if method == "stretch":
        return stretch_geometry(src_w, src_h, target)
    return fit_geometry(src_w, src_h, target)


def _target_of(resize: Mapping[str, Any], target_hw: Sequence[int] | None) -> Sequence[int]:
    target = resize.get("target_size") if target_hw is None else target_hw
    if target is None:
        raise ValueError(f"the resize method {resize.get('method')!r} needs target_size")
    return target


def model_input_hw(geometry: Geometry) -> tuple[int, int] | None:
    """Return ``[height, width]`` of the model input that the geometry knows, or ``None``.

    A :class:`~onnx_runtime.preprocess.LetterboxMeta` does not hold the canvas size, so it gives
    ``None``. For ``none``, the model input is the source image.
    """
    if isinstance(geometry, (StretchMeta, FitMeta, AffineCropMeta)):
        return geometry.target_h, geometry.target_w
    if isinstance(geometry, NoResizeMeta):
        return geometry.src_h, geometry.src_w
    return None


def _input_hw(geometry: Geometry, scale: str, input_hw: Sequence[int] | None) -> tuple[int, int]:
    if input_hw is not None:
        height, width = (int(value) for value in input_hw)
        return height, width
    known = model_input_hw(geometry)
    if known is None:
        if scale == "pixel":
            return 1, 1  # pixel values do not use the size
        raise ValueError(f"scale {scale!r} with a letterbox needs input_hw, the model input size")
    return known


def _check_geometry(geometry: Any) -> None:
    if not isinstance(geometry, (LetterboxMeta, StretchMeta, FitMeta, NoResizeMeta, AffineCropMeta)):
        raise TypeError(f"unsupported geometry: {type(geometry).__name__}")


def _inverse_axes(
    x: NDArray[Any], y: NDArray[Any], geometry: Geometry
) -> tuple[NDArray[Any], NDArray[Any]]:
    """Apply the Inverse of the resize method to model-input pixels, one axis at a time."""
    if isinstance(geometry, LetterboxMeta):
        left, top, new_w, new_h, src_w, src_h = geometry
        return (x - left) * (src_w / new_w), (y - top) * (src_h / new_h)
    if isinstance(geometry, StretchMeta):
        return x * (geometry.src_w / geometry.target_w), y * (geometry.src_h / geometry.target_h)
    if isinstance(geometry, FitMeta):
        return (x - geometry.left) / geometry.scale, (y - geometry.top) / geometry.scale
    if isinstance(geometry, NoResizeMeta):
        return x.copy(), y.copy()
    (ix, _, tx), (_, iy, ty) = geometry.inverse_matrix
    return x * ix + tx, y * iy + ty


def inverse_points(model_xy: NDArray[Any] | Sequence[Any], geometry: Geometry) -> NDArray[np.float64]:
    """Map ``(..., 2)`` positions in model-input pixels to source pixels (the Inverse).

    An ``affine_person_crop`` geometry uses :func:`~onnx_runtime.preprocess.unproject_affine`.
    """
    _check_geometry(geometry)
    if isinstance(geometry, AffineCropMeta):
        return unproject_affine(model_xy, geometry)
    points = np.asarray(model_xy, np.float64)
    if points.shape[-1:] != (2,):
        raise ValueError(f"positions must have shape (..., 2), not {points.shape}")
    x, y = _inverse_axes(points[..., 0], points[..., 1], geometry)
    return np.stack([x, y], axis=-1)


def unproject_points(
    points_xy: NDArray[Any] | Sequence[Any],
    geometry: Geometry,
    *,
    scale: str = "pixel",
    input_hw: Sequence[int] | None = None,
) -> NDArray[np.float64]:
    """Map decoded ``(..., 2)`` points to source pixels (``post.unprojection``).

    ``scale`` is ``box_scale`` or ``coordinate_scale``. ``input_hw`` is ``[height, width]`` of the
    model input (``input_size``). The default is the size that the geometry knows
    (:func:`model_input_hw`). A letterbox with a normalized scale needs ``input_hw``.
    """
    _check_geometry(geometry)
    model = to_model_pixels(points_xy, scale, _input_hw(geometry, scale, input_hw))
    return inverse_points(model, geometry)


def boxes_to_model_pixels(
    boxes_xyxy: NDArray[Any] | Sequence[Any],
    scale: str,
    input_hw: Sequence[int],
) -> NDArray[Any]:
    """Convert decoded ``(..., 4)`` xyxy boxes to model-input pixels.

    The two corners convert as points (:func:`~onnx_runtime.preprocess.to_model_pixels`). For
    ``scale: pixel``, the result is a copy with the box dtype rule of this module.
    """
    boxes = _box_array(boxes_xyxy)
    if scale == "pixel":
        return boxes
    height, width = (int(value) for value in input_hw)
    corners = to_model_pixels(boxes.reshape(*boxes.shape[:-1], 2, 2), scale, (height, width))
    return corners.reshape(boxes.shape).astype(boxes.dtype, copy=False)


def _box_array(boxes_xyxy: NDArray[Any] | Sequence[Any]) -> NDArray[Any]:
    boxes = np.asarray(boxes_xyxy)
    dtype = boxes.dtype if boxes.dtype in (np.float32, np.float64) else np.float64
    boxes = np.array(boxes, dtype=dtype, copy=True)
    if boxes.shape[-1:] != (4,):
        raise ValueError(f"boxes must have shape (..., 4), not {boxes.shape}")
    return boxes


def inverse_boxes(model_xyxy: NDArray[Any] | Sequence[Any], geometry: Geometry) -> NDArray[Any]:
    """Map ``(..., 4)`` xyxy boxes in model-input pixels to source pixels (the Inverse). No clamp."""
    _check_geometry(geometry)
    out = _box_array(model_xyxy)
    out[..., 0::2], out[..., 1::2] = _inverse_axes(out[..., 0::2], out[..., 1::2], geometry)
    return out


def clamp_boxes(
    boxes_xyxy: NDArray[Any] | Sequence[Any], src_w: float, src_h: float
) -> NDArray[Any]:
    """Clamp ``(..., 4)`` xyxy source boxes: each x to ``[0, src_w]``, each y to ``[0, src_h]``."""
    out = _box_array(boxes_xyxy)
    out[..., 0::2] = out[..., 0::2].clip(0, src_w)
    out[..., 1::2] = out[..., 1::2].clip(0, src_h)
    return out


def unproject_boxes(
    boxes_xyxy: NDArray[Any] | Sequence[Any],
    geometry: Geometry,
    *,
    scale: str = "pixel",
    input_hw: Sequence[int] | None = None,
    clamp: bool = True,
    source_wh: Sequence[float] | None = None,
) -> NDArray[Any]:
    """Map decoded ``(..., 4)`` xyxy boxes to source pixels, then clamp them (``post.unprojection``).

    ``scale`` is ``decode.box_scale``. ``input_hw`` is as for :func:`unproject_points`. ``clamp`` is
    ``clamp_boxes``. The spec default is true. The clamp bounds are ``source_wh``. The default is the
    source size of the geometry. An ``affine_person_crop`` geometry has no source size, so a clamp
    of its boxes needs ``source_wh``. A box with zero area stays. This function drops no box.
    """
    _check_geometry(geometry)
    model = boxes_to_model_pixels(boxes_xyxy, scale, _input_hw(geometry, scale, input_hw))
    out = inverse_boxes(model, geometry)
    if not clamp:
        return out
    if source_wh is None:
        if isinstance(geometry, AffineCropMeta):
            raise ValueError("a clamp of affine_person_crop boxes needs source_wh")
        source_wh = (geometry.src_w, geometry.src_h)
    return clamp_boxes(out, source_wh[0], source_wh[1])


def unproject_letterbox_boxes(
    boxes_xyxy: NDArray[Any],
    meta: Sequence[int],
    *,
    clamp: bool = True,
) -> NDArray[Any]:
    """Unproject ``(..., 4)`` xyxy letterbox boxes in model-input pixels, then clamp them.

    ``meta`` is ``(left, top, new_w, new_h, src_w, src_h)``: a
    :class:`~onnx_runtime.preprocess.LetterboxMeta` or a plain sequence. This is the step that
    ``NmsDecoder`` does after the NMS. The arithmetic is the same and in the same order:
    ``(x - left) * (src_w / new_w)``, then ``clip(0, src_w)``. A float32 input stays float32, so
    the results are bit-identical.
    """
    return unproject_boxes(boxes_xyxy, LetterboxMeta(*meta), scale="pixel", clamp=clamp)


__all__ = [
    "RESIZE_METHODS",
    "FitMeta",
    "Geometry",
    "NoResizeMeta",
    "StretchMeta",
    "boxes_to_model_pixels",
    "clamp_boxes",
    "fit_geometry",
    "inverse_boxes",
    "inverse_points",
    "letterbox_geometry",
    "model_input_hw",
    "resize_geometry",
    "stretch_geometry",
    "unproject_boxes",
    "unproject_letterbox_boxes",
    "unproject_points",
]
