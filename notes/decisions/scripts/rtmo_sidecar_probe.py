"""Probe an exported RTMO ONNX against the skellytracker sidecar contract.

Runs inside the exporter image (needs mmpose for the reference BottomupResize).
Compares the reference preprocessing with the spec's letterbox and `fit`
method, and reports how the inputs change detections/keypoints.

Usage (inside the container, repo mounted at /repo):
    python3 /repo/notes/decisions/scripts/rtmo_sidecar_probe.py \
        --onnx /repo/build/rtmo_probe/rtmo-m_b1_fp32.onnx \
        --image /repo/coco_cache/coco/images/val2017/000000000285.jpg
"""

from __future__ import annotations

import argparse
import json
import math

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import yaml
from mmpose.datasets.transforms import BottomupResize


def mmpose_input(image: np.ndarray, size: int, pad: int) -> np.ndarray:
    """Reference RTMO preprocessing: mmpose BottomupResize (fit mode)."""
    results = {"img": image, "ori_shape": image.shape[:2]}
    transform = BottomupResize(input_size=(size, size), pad_val=(pad, pad, pad))
    return transform.transform(results)["img"]


def spec_letterbox(
    image: np.ndarray, size: int, pad: int, rounding: str, pad_position: str
) -> np.ndarray:
    """The sidecar spec's letterbox: cv2 LINEAR resize to an integer size."""
    height, width = image.shape[:2]
    scale = min(size / width, size / height)
    if rounding == "half_up":
        new_w, new_h = (math.floor(width * scale + 0.5), math.floor(height * scale + 0.5))
    elif rounding == "half_even":
        new_w, new_h = (round(width * scale), round(height * scale))
    else:
        raise ValueError(rounding)
    new_w, new_h = max(1, new_w), max(1, new_h)
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), pad, dtype=image.dtype)
    if pad_position == "top_left":
        left, top = 0, 0
    elif pad_position == "center":
        left, top = (size - new_w) // 2, (size - new_h) // 2
    else:
        raise ValueError(pad_position)
    canvas[top:top + new_h, left:left + new_w] = resized
    return canvas


def fit_resize(image: np.ndarray, size: int, pad: int) -> np.ndarray:
    """Proposed spec `fit`: fractional aspect fit, centered, cv2.warpAffine."""
    src_h, src_w = image.shape[:2]
    scale = min(size / src_w, size / src_h)
    left = (size - src_w * scale) / 2
    top = (size - src_h * scale) / 2
    matrix = np.array([[scale, 0.0, left], [0.0, scale, top]], dtype=np.float64)
    return cv2.warpAffine(
        image, matrix, (size, size), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=(pad, pad, pad),
    )


def run(session: ort.InferenceSession, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tensor = image.transpose(2, 0, 1)[None].astype(np.float32)
    dets, keypoints = session.run(None, {"input": tensor})
    return dets[0], keypoints[0]


def iou(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (area_a + area_b - inter) if area_a + area_b > inter else 0.0


def compare(reference: tuple[np.ndarray, np.ndarray], other: tuple[np.ndarray, np.ndarray]):
    (dets_a, kpts_a), (dets_b, kpts_b) = reference, other
    top_a = int(np.argmax(dets_a[:, 4]))
    top_b = int(np.argmax(dets_b[:, 4]))
    return {
        "rows_a": int(dets_a.shape[0]),
        "rows_b": int(dets_b.shape[0]),
        "top_score_a": float(dets_a[top_a, 4]),
        "top_score_b": float(dets_b[top_b, 4]),
        "top_box_iou": float(iou(dets_a[top_a, :4], dets_b[top_b, :4])),
        "top_keypoint_mean_abs_delta_px": float(
            np.abs(kpts_a[top_a, :, :2] - kpts_b[top_b, :, :2]).mean()
        ),
        "top_keypoint_max_abs_delta_px": float(
            np.abs(kpts_a[top_a, :, :2] - kpts_b[top_b, :, :2]).max()
        ),
    }


def dims(value_info) -> list:
    return [
        dim.dim_value if dim.HasField("dim_value") else -1
        for dim in value_info.type.tensor_type.shape.dim
    ]


def check_sidecar(sidecar_path: str, onnx_path: str) -> dict:
    """Check the candidate YAML against the real graph and the relevant vNEXT rules."""
    sidecar = yaml.safe_load(open(sidecar_path, encoding="utf-8"))
    graph = onnx.load(onnx_path).graph
    outputs = {output.name: output for output in graph.output}
    declared = {output["name"]: output for output in sidecar["outputs"]}
    size = next(iter(sidecar["sizes"].values()))
    dets = declared["dets"]
    poses = declared["keypoints"]
    decode = sidecar["decode"]
    pose = sidecar["pose"]
    checks = {
        "graph_outputs_match": set(outputs) == set(declared),
        "detections_fields_match_width": len(dets["fields"]) == dets["shape"][-1],
        "poses_keypoint_count": poses["keypoint_count"] == len(pose["tracked_points"]),
        "poses_keypoint_axis": poses["keypoint_axis"] == 2,
        "pose_row_axis_matches": poses["shape"][1] == dets["shape"][1] == -1,
        "selection_none": decode["selection"] == "none",
        "no_host_nms": "nms" not in decode and "top_k" not in decode,
        "no_fixed_row_count": "max_detections" not in decode,
        "score_field_declared": decode["score_field"] in dets["fields"],
        "bottom_up": pose["estimator_type"] == "bottom_up",
        "no_upstream_detector": pose["requires_object_detector"] is False,
        "coordinate_pixels": pose["decode"] == {"method": "coordinate", "coordinate_scale": "pixel"},
        "fit_resize": sidecar["input"]["resize"]["method"] == "fit"
        and "pad_position" not in sidecar["input"]["resize"]
        and "rounding" not in sidecar["input"]["resize"]
        and "pad_value" in sidecar["input"]["resize"],
        "no_crop_policy": "crop_policy" not in sidecar["input"]["resize"],
        "color_format_for_none": sidecar["input"]["normalization"] == "none"
        and sidecar["input"].get("color_format") in {"rgb", "bgr"},
        "size_entry_keys": set(size) <= {"input", "onnx"},
        "target_size_matches_shape": list(size["input"]["resize"]["target_size"])
        == size["input"]["shape"][2:],
        "graph_input_matches": sidecar["input"]["name"] in {v.name for v in graph.input},
        "connection_endpoints_tracked": all(
            endpoint in set(pose["tracked_points"])
            for connection in pose["connections"]
            for edge in connection["edges"]
            for endpoint in edge
        ),
    }
    return {
        "checks": checks,
        "all_ok": all(checks.values()),
        "graph_input_shape": dims(next(v for v in graph.input if v.name == sidecar["input"]["name"])),
        "graph_output_shapes": {name: dims(value) for name, value in outputs.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--sidecar")
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--pad", type=int, default=114)
    args = parser.parse_args()

    image = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if image is None:
        raise SystemExit(f"cannot read {args.image}")
    reference_image = mmpose_input(image, args.size, args.pad)
    session = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    reference = run(session, reference_image)

    fit_image = fit_resize(image, args.size, args.pad)
    fit_difference = np.abs(
        fit_image[:, :, 1:].astype(np.int16) - reference_image[:, :, 1:].astype(np.int16)
    )
    fit_candidate = run(session, fit_image)

    report = {
        "image": args.image,
        "source_shape_hw": list(image.shape[:2]),
        "fit": {
            "input_max_abs_diff": int(fit_difference.max()),
            "input_mean_abs_diff": float(fit_difference.mean()),
            "input_changed_fraction": float((fit_difference > 0).mean()),
            **compare(reference, fit_candidate),
        },
        "mmpose": {
            "input_shape_hw": list(reference_image.shape[:2]),
            "dets_shape": list(reference[0].shape),
            "keypoints_shape": list(reference[1].shape),
            "rows_above_0_1": int((reference[0][:, 4] > 0.1).sum()),
            "top_score": float(reference[0][:, 4].max()),
            "keypoint_min_xy": [float(reference[1][..., 0].min()), float(reference[1][..., 1].min())],
            "keypoint_max_xy": [float(reference[1][..., 0].max()), float(reference[1][..., 1].max())],
        },
        "letterbox": {},
    }
    for pad_position, rounding in (
        ("center", "half_up"),
        ("center", "half_even"),
        ("top_left", "half_up"),
    ):
        candidate_image = spec_letterbox(image, args.size, args.pad, rounding, pad_position)
        difference = np.abs(
            candidate_image[:, :, 1:].astype(np.int16) - reference_image[:, :, 1:].astype(np.int16)
        )
        candidate = run(session, candidate_image)
        report["letterbox"][f"{pad_position}_{rounding}"] = {
            "input_max_abs_diff": int(difference.max()),
            "input_mean_abs_diff": float(difference.mean()),
            "input_changed_fraction": float((difference > 0).mean()),
            **compare(reference, candidate),
        }

    if args.sidecar:
        report["sidecar"] = check_sidecar(args.sidecar, args.onnx)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
