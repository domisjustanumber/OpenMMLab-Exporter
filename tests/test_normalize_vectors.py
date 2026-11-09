"""The ``pre.normalize`` vector cases against ``onnx_runtime.preprocess.make_normalizer``.

The cases are copies of ``specs/model-sidecar/vectors/pre.normalize.yaml`` in skellytracker
(0631470). The test does not read that checkout. Each case keeps its ``id``.
The comparison follows ``agrees`` of ``tools/vector_form.py``: the file tolerance is
``0.00001``, and two integers must be equal.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from onnx_runtime.preprocess import make_normalizer, resolve_normalization

TOLERANCE = 0.00001
PIXELS_BGR = [[0, 0, 0], [255, 255, 255], [10, 128, 250], [200, 100, 50]]
NONE_RGB = [[0, 0, 0], [255, 255, 255], [250, 128, 10], [50, 100, 200]]
UNIT_RGB = [[0, 0, 0], [1, 1, 1], [0.980392, 0.501961, 0.039216], [0.196078, 0.392157, 0.784314]]
IMAGENET_BGR = [
    [-1.804444, -2.035714, -2.117904],
    [2.64, 2.428571, 2.248908],
    [-1.630153, 0.205182, 2.163285],
    [1.681394, -0.285014, -1.261666],
]
IMAGENET_RGB = [
    [-2.117904, -2.035714, -1.804444],
    [2.248908, 2.428571, 2.64],
    [2.163285, 0.205182, -1.630153],
    [-1.261666, -0.285014, 1.681394],
]

# (id, params, expect). The input of each case is PIXELS_BGR.
CASES: list[tuple[str, dict[str, Any], dict[str, Any]]] = [
    ("none-rgb", {"normalization": "none", "color_format": "rgb", "dtype": "float32"},
     {"resolved_mode": "none", "channel_order": "rgb", "values": NONE_RGB}),
    ("none-bgr", {"normalization": "none", "color_format": "bgr", "dtype": "float32"},
     {"resolved_mode": "none", "channel_order": "bgr", "values": PIXELS_BGR}),
    ("none-uint8", {"normalization": "none", "color_format": "rgb", "dtype": "uint8"},
     {"resolved_mode": "none", "channel_order": "rgb", "values": NONE_RGB}),
    ("unit-float-rgb", {"normalization": "unit_float", "color_format": "rgb"},
     {"resolved_mode": "unit_float", "channel_order": "rgb", "values": UNIT_RGB}),
    ("unit-float-bgr", {"normalization": "unit_float", "color_format": "bgr"},
     {"resolved_mode": "unit_float", "channel_order": "bgr",
      "values": [[0, 0, 0], [1, 1, 1], [0.039216, 0.501961, 0.980392], [0.784314, 0.392157, 0.196078]]}),
    ("imagenet-bgr", {"normalization": "imagenet", "color_format": "bgr"},
     {"resolved_mode": "imagenet", "channel_order": "bgr", "values": IMAGENET_BGR}),
    ("imagenet-rgb", {"normalization": "imagenet", "color_format": "rgb"},
     {"resolved_mode": "imagenet", "channel_order": "rgb", "values": IMAGENET_RGB}),
    ("custom-rgb",
     {"normalization": {"mode": "custom", "scale": 0.00392156862745098, "mean": [0.485, 0.456, 0.406],
                        "std": [0.229, 0.224, 0.225]}, "color_format": "rgb"},
     {"resolved_mode": "custom", "channel_order": "rgb", "values": IMAGENET_RGB}),
    ("custom-bgr",
     {"normalization": {"mode": "custom", "scale": 0.00392156862745098, "mean": [0.406, 0.456, 0.485],
                        "std": [0.225, 0.224, 0.229]}, "color_format": "bgr"},
     {"resolved_mode": "custom", "channel_order": "bgr", "values": IMAGENET_BGR}),
    ("custom-scale-defaults-to-one",
     {"normalization": {"mode": "custom", "mean": [1, 2, 3], "std": [2, 2, 2]}, "color_format": "bgr"},
     {"resolved_mode": "custom", "channel_order": "bgr",
      "values": [[-0.5, -1, -1.5], [127, 126.5, 126], [4.5, 63, 123.5], [99.5, 49, 23.5]]}),
    ("precision-override",
     {"normalization": "unit_float", "normalization_by_precision": {"fp16": "none"}, "precision": "fp16",
      "color_format": "rgb", "dtype": "uint8"},
     {"resolved_mode": "none", "channel_order": "rgb", "values": NONE_RGB}),
    ("precision-without-override",
     {"normalization": "unit_float", "normalization_by_precision": {"fp16": "none"}, "precision": "fp32",
      "color_format": "rgb"},
     {"resolved_mode": "unit_float", "channel_order": "rgb", "values": UNIT_RGB}),
    # The cast to a float16 input rounds each value to float16.
    ("unit-float-float16", {"normalization": "unit_float", "color_format": "rgb", "dtype": "float16"},
     {"resolved_mode": "unit_float", "channel_order": "rgb",
      "values": [[0, 0, 0], [1, 1, 1], [0.980469, 0.501953, 0.039215], [0.196045, 0.39209, 0.78418]]}),
    ("imagenet-float16", {"normalization": "imagenet", "color_format": "bgr", "dtype": "float16"},
     {"resolved_mode": "imagenet", "channel_order": "bgr",
      "values": [[-1.804688, -2.035156, -2.117188], [2.640625, 2.427734, 2.248047],
                 [-1.629883, 0.2052, 2.164062], [1.681641, -0.284912, -1.261719]]}),
    # An absent custom key has its default value: scale 1, mean [0, 0, 0] or std [1, 1, 1].
    ("custom-mean-and-std-defaults",
     {"normalization": {"mode": "custom", "scale": 0.5}, "color_format": "rgb", "dtype": "float32"},
     {"resolved_mode": "custom", "channel_order": "rgb",
      "values": [[0, 0, 0], [127.5, 127.5, 127.5], [125, 64, 5], [25, 50, 100]]}),
    ("custom-all-defaults", {"normalization": {"mode": "custom"}, "color_format": "bgr", "dtype": "float32"},
     {"resolved_mode": "custom", "channel_order": "bgr", "values": PIXELS_BGR}),
]


def _agrees(a: Any, b: Any, atol: float) -> bool:
    """The comparison of ``tools/vector_form.py::_agrees`` (no period)."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_agrees(a[k], b[k], atol) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_agrees(x, y, atol) for x, y in zip(a, b, strict=True))
    if a == b:
        return True
    if isinstance(a, int) and isinstance(b, int):
        return False
    a, b = float(a), float(b)
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return math.isfinite(a) and math.isfinite(b) and abs(a - b) <= atol


def _run(params: dict[str, Any]) -> dict[str, Any]:
    """Run one case on the host. The pixels go in as a 1 x N BGR canvas."""
    by_precision = params.get("normalization_by_precision")
    precision = params.get("precision", "fp32")
    resolved = resolve_normalization(params["normalization"], by_precision, precision)
    normalize = make_normalizer(
        params["normalization"],
        params["color_format"],
        normalization_by_precision=by_precision,
        precision=precision,
        dtype=params.get("dtype", "float32"),
    )
    canvas = np.asarray(PIXELS_BGR, np.uint8).reshape(1, -1, 3)
    tensor = normalize(canvas)
    return {
        "resolved_mode": resolved["mode"] if isinstance(resolved, dict) else resolved,
        "channel_order": params["color_format"],
        "values": tensor.reshape(3, -1).T.tolist(),
    }


@pytest.mark.parametrize(("case_id", "params", "expect"), CASES, ids=[case[0] for case in CASES])
def test_pre_normalize_vector_case(case_id: str, params: dict[str, Any], expect: dict[str, Any]) -> None:
    computed = _run(params)
    assert _agrees(expect, computed, TOLERANCE), (case_id, computed)


def test_none_casts_to_the_input_dtype() -> None:
    canvas = np.asarray(PIXELS_BGR, np.uint8).reshape(1, -1, 3)
    assert make_normalizer("none", "rgb", dtype="uint8")(canvas).dtype == np.uint8
    assert make_normalizer("unit_float", "rgb", dtype="float16")(canvas).dtype == np.float16
    assert make_normalizer("imagenet", "bgr")(canvas).dtype == np.float32


@pytest.mark.parametrize("color_format", ["bgr", "rgb"])
def test_imagenet_is_bit_identical_to_the_host_name(color_format: str) -> None:
    rng = np.random.default_rng(0)
    canvas = rng.integers(0, 256, (7, 5, 3), dtype=np.uint8)
    host = make_normalizer(f"imagenet_{color_format}", "bgr")(canvas)
    spec = make_normalizer("imagenet", color_format)(canvas)
    assert host.dtype == spec.dtype == np.float32
    assert host.tobytes() == spec.tobytes()


def test_host_names_keep_their_old_computation() -> None:
    """``imagenet_bgr`` and ``imagenet_rgb`` ignore ``color_format``, as before."""
    rng = np.random.default_rng(1)
    canvas = rng.integers(0, 256, (4, 6, 3), dtype=np.uint8)
    mean = np.array((103.53, 116.28, 123.675), np.float32)
    std = np.array((57.375, 57.12, 58.395), np.float32)
    expected = np.ascontiguousarray(((canvas.astype(np.float32) - mean) / std).transpose(2, 0, 1))
    assert make_normalizer("imagenet_bgr", "None")(canvas).tobytes() == expected.tobytes()
    assert make_normalizer()(canvas).tobytes() == expected.tobytes()


@pytest.mark.parametrize(
    ("normalization", "kwargs", "match"),
    [
        # custom-has-no-color-format: a custom object holds only mode, scale, mean and std.
        ({"mode": "custom", "color_format": "bgr", "mean": [0, 0, 0], "std": [1, 1, 1]}, {}, "unknown custom"),
        ({"mode": "imagenet"}, {}, "mode custom"),
        ({"mode": "custom", "scale": 0}, {}, "positive"),
        ({"mode": "custom", "mean": [0, 0]}, {}, "3 numbers"),
        ({"mode": "custom", "std": [1, 1, "1"]}, {}, "3 numbers"),
        ("imagenet", {"normalization_by_precision": {"fp16": {"mode": "custom"}}}, "mode string"),
        # V-pre.normalize-2: an override is a spec mode. A host name would ignore input.color_format.
        ("imagenet", {"normalization_by_precision": {"fp16": "imagenet_bgr"}, "precision": "fp16"}, "spec mode"),
        ("imagenet", {"normalization_by_precision": {"fp32": "imagenet_rgb"}}, "spec mode"),
        ("imagenet", {"normalization_by_precision": {"int8": "none"}}, "precision keys"),
        ("imagenet", {"precision": "int8"}, "precision"),
        ("unit_float", {"dtype": "uint8"}, "uint8"),
        ("imagenet", {"dtype": "int64"}, "dtype"),
        ("bogus", {}, "unsupported normalization"),
        # V-pre.normalize-1: the top-level value is required and checked, also when an override applies.
        (None, {}, "must be present"),
        (None, {"normalization_by_precision": {"fp32": "none"}}, "must be present"),
        ("bogus", {"normalization_by_precision": {"fp32": "none"}}, "unsupported normalization"),
        ({"mode": "custom", "scale": -1}, {"normalization_by_precision": {"fp32": "none"}}, "positive"),
    ],
)
def test_invalid_normalization_is_refused(normalization: Any, kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        make_normalizer(normalization, "rgb", **kwargs)


@pytest.mark.parametrize("normalization", ["none", "unit_float", "imagenet", {"mode": "custom"}])
def test_spec_modes_need_a_color_format(normalization: Any) -> None:
    with pytest.raises(ValueError, match="color_format"):
        make_normalizer(normalization, "None")


def test_custom_mean_and_std_default_to_identity() -> None:
    canvas = np.asarray(PIXELS_BGR, np.uint8).reshape(1, -1, 3)
    np.testing.assert_array_equal(
        make_normalizer({"mode": "custom"}, "bgr")(canvas), make_normalizer("none", "bgr")(canvas)
    )
