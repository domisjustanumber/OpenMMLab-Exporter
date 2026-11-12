"""Host SimCC decode of the sidecar 2.0.0 spec (``post.keypoint.decode.simcc``).

This module decodes the ``simcc_x`` and ``simcc_y`` outputs of a top-down pose model into
keypoints in the model-input pixels of the crop. It uses NumPy only. It does not import ``cv2``
or ``onnxruntime``.

The decode is 2D only (skellytracker ADR-9HBB). ``simcc_x`` has the shape ``(N, K, X_bins)`` and
``simcc_y`` has the shape ``(N, K, Y_bins)``. The bin counts come from the tensors. For each crop
``n`` and each keypoint ``k``:

```text
bin_x  = argmax over b of simcc_x[n, k, b]       (on a tie, the lowest b)
bin_y  = argmax over b of simcc_y[n, k, b]       (on a tie, the lowest b)
peak_x = simcc_x[n, k, bin_x]
peak_y = simcc_y[n, k, bin_y]
score  = peak_y   when peak_x > peak_y
         peak_x   otherwise
when score <= 0:
    bin_x = -1, bin_y = -1
x = bin_x * input_width / X_bins
y = bin_y * input_height / Y_bins
```

These rules apply (skellytracker ADR-03PH):

- The decode uses the raw values. It applies no softmax. The score has no fixed range.
- The decode adds no half-bin offset. Bin ``0`` gives the position ``0``.
- In a row that holds a NaN, the bin is the lowest index of a NaN and the peak is NaN. A
  comparison with a NaN is false. Thus a NaN in ``simcc_x`` gives the score NaN. A NaN only in
  ``simcc_y`` gives the score ``peak_x``. A NaN score is not ``<= 0``, so its bins stay. The
  position is never NaN.

The decode reads the raw values as float32. The bins are int64. The keypoints are float64. The
scores are float32. The unprojection to the source image is not in this module
(:mod:`onnx_runtime.unprojection`).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray


class SimccDecode(NamedTuple):
    """The result of :func:`decode_simcc` for one batch of crops.

    ``bins`` has the shape ``(N, K, 2)`` (x, y). ``keypoints`` has the shape ``(N, K, 2)`` (x, y),
    in model-input pixels. ``scores`` has the shape ``(N, K)``.
    """

    bins: NDArray[np.int64]
    keypoints: NDArray[np.float64]
    scores: NDArray[np.float32]


def simcc_peaks(simcc: NDArray[np.float32]) -> tuple[NDArray[np.int64], NDArray[np.float32]]:
    """Return the argmax bin and the peak value of each row of an ``(N, K, bins)`` array.

    On a tie, the bin is the lowest index. In a row that holds a NaN, the bin is the lowest index
    of a NaN and the peak is NaN. ``np.argmax`` and ``np.max`` give these two rules.
    """
    return np.argmax(simcc, axis=-1).astype(np.int64), np.max(simcc, axis=-1)


def simcc_scores(peak_x: NDArray[np.float32], peak_y: NDArray[np.float32]) -> NDArray[np.float32]:
    """Return ``peak_y`` where ``peak_x > peak_y``, else ``peak_x``.

    This is ``min(peak_x, peak_y)`` when no peak is NaN. Do not replace it with ``np.minimum``:
    ``np.minimum`` gives NaN for a NaN ``peak_y``, but the rule gives ``peak_x``.
    """
    return np.where(peak_x > peak_y, peak_y, peak_x)


def _raw(simcc: ArrayLike, name: str) -> NDArray[np.float32]:
    array = np.asarray(simcc, dtype=np.float32)
    if array.ndim != 3 or array.shape[-1] < 1:
        raise ValueError(f"{name} must have the shape (N, K, bins) with one or more bins, not {array.shape}")
    return array


def decode_simcc(simcc_x: ArrayLike, simcc_y: ArrayLike, input_hw: Sequence[int]) -> SimccDecode:
    """Decode one batch of SimCC outputs (``post.keypoint.decode.simcc``, Behaviour).

    ``input_hw`` is ``[height, width]`` of the model input. ``simcc_x`` and ``simcc_y`` must have
    the same N and K. The function raises ``ValueError`` when the shapes do not agree.
    """
    height, width = int(input_hw[0]), int(input_hw[1])
    if height <= 0 or width <= 0:
        raise ValueError(f"input_hw must hold two positive sizes, not {list(input_hw)}")
    raw_x, raw_y = _raw(simcc_x, "simcc_x"), _raw(simcc_y, "simcc_y")
    if raw_x.shape[:2] != raw_y.shape[:2]:
        raise ValueError(f"simcc_x {raw_x.shape} and simcc_y {raw_y.shape} must have the same N and K")
    bin_x, peak_x = simcc_peaks(raw_x)
    bin_y, peak_y = simcc_peaks(raw_y)
    scores = simcc_scores(peak_x, peak_y)
    bins = np.stack([bin_x, bin_y], axis=-1)
    bins[scores <= 0] = -1
    keypoints = np.stack(
        [
            bins[..., 0].astype(np.float64) * width / raw_x.shape[-1],
            bins[..., 1].astype(np.float64) * height / raw_y.shape[-1],
        ],
        axis=-1,
    )
    return SimccDecode(bins=bins, keypoints=keypoints, scores=scores)


__all__ = ["SimccDecode", "decode_simcc", "simcc_peaks", "simcc_scores"]
