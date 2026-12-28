"""The parity of a top-down SimCC model: the mmpose top-down pipeline and ``model.predict`` against the package."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from skellytracker.core.detectors.processing.pre.resize_affine_crop import roi_from_box

from openmmlab_exporter.host import HostModel
from openmmlab_exporter.parity.common import Comparison, finite, upstream

AXES = ("simcc_x", "simcc_y")
RAW_LIMIT = dict.fromkeys(AXES, 0.01)
FINAL_LIMIT = {"bins": 1, "outlier_fraction": 0.15}
ROUNDING = 0.01  # in bins: the two libraries map a bin to a source pixel in other float types, so 1 bin is not exactly 1
SAMPLE = 2048  # the raw values of each output in the reference file


@dataclass
class State:
    """One size: the persons, the package crop of each person, and the upstream arrays."""

    keys: list[str]
    persons: list[tuple[str, list[float]]]  # (frame key, box)
    tensors: np.ndarray
    geometries: list
    up: dict[str, np.ndarray]


def prepare(model: HostModel, size: str, images, frames: dict, work: Path) -> State:
    keys = [key for image in images for key, _ in image.persons]
    persons = [(image.key, box) for image in images for _, box in image.persons]
    tensors, geometries = model.preprocess(size, [(frames[f], roi_from_box(box)) for f, box in persons])
    items = [{"key": k, "frame": f, "box": box, "matrix": np.asarray(g.values["matrix"], float).tolist()}
             for k, (f, box), g in zip(keys, persons, geometries, strict=True)]
    return State(keys, persons, tensors, geometries, upstream("topdown", model, size, items, work))


def bin_distances(ours: np.ndarray, theirs: np.ndarray, geometry, bins: tuple[int, int]) -> np.ndarray:
    """The largest difference of the final source-image keypoints on one axis, in SimCC bins."""
    return (np.abs(ours - theirs) * np.array([bins[0] / geometry.values["crop_w"], bins[1] / geometry.values["crop_h"]])).max(1)


def outliers(distance: np.ndarray, ours: np.ndarray, theirs: np.ndarray) -> np.ndarray:
    """The points beyond the limit, and the points that only one side gives. ``ours`` and ``theirs`` are masks of the given points."""
    return (ours != theirs) | (ours & theirs & (np.nan_to_num(distance, nan=np.inf) > FINAL_LIMIT["bins"] + ROUNDING))


def compare(model: HostModel, size: str, precision: str, state: State, frames: dict, rng) -> Comparison:
    up = state.up
    raw, _ = model.run(size, precision, "cpu", state.tensors)
    exported, _ = model.run(size, precision, "cpu", np.stack([up[f"{k}/tensor"] for k in state.keys]))
    detector = model.detector(size, precision, "cpu")
    found = detector.detect([frames[f] for f, _ in state.persons], [roi_from_box(box) for _, box in state.persons])
    detector.close()
    arrays, persons = {}, {}
    for i, (k, (frame, box), geometry) in enumerate(zip(state.keys, state.persons, state.geometries, strict=True)):
        arrays[f"{k}__box"] = np.asarray(box, np.float32)
        for axis in AXES:
            peak = raw[axis][i].argmax(1)
            arrays[f"{k}__peak_bin_{axis}"] = peak.astype(np.int32)
            arrays[f"{k}__peak_value_{axis}"] = raw[axis][i][np.arange(len(peak)), peak].astype(np.float32)
        points, scores = up[f"{k}/final_keypoints"], up[f"{k}/final_scores"]
        arrays[f"{k}__final_keypoints"], arrays[f"{k}__final_scores"] = points, scores
        distance = bin_distances(found.keypoints[i], points, geometry, tuple(raw[axis].shape[2] for axis in AXES))
        given = found.raw_scores[i] > 0, scores > 0
        height, width = state.tensors.shape[2:]
        # The crop of the package matrix against the upstream crop (one OpenCV), and against the OpenCV of the host.
        crop = up[f"{k}/crop_package_matrix"].astype(int)
        host_crop = cv2.warpAffine(frames[frame], np.asarray(geometry.values["matrix"], float), (width, height), flags=cv2.INTER_LINEAR)
        persons[k] = {
            "outlier_fraction": float(outliers(distance, *given).mean()),
            "max_bins": float(np.max(distance, where=given[0] & given[1], initial=0)),
            "max_score_diff_raw": float(np.abs(found.raw_scores[i] - scores).max()),
            "preprocess_max_abs": float(np.abs(state.tensors[i] - up[f"{k}/tensor"]).max()),
            "matrix_effect_levels": int(np.abs(crop - up[f"{k}/crop_upstream"]).max()),
            "opencv_effect_levels": int(np.abs(crop - host_crop).max()),
        }
    for axis in AXES:
        index = rng.choice(raw[axis].size, size=SAMPLE, replace=False).astype(np.int64)
        arrays[f"sample_index_{axis}"], arrays[f"sample_value_{axis}"] = index, raw[axis].ravel()[index].astype(np.float32)
    median = float(np.median([person["outlier_fraction"] for person in persons.values()]))
    crops_equal = all(person["matrix_effect_levels"] == 0 for person in persons.values())
    error = float(np.max([np.abs(exported[axis][i] - up[f"{k}/raw_{axis}"]).max() for axis in AXES for i, k in enumerate(state.keys)]))
    all_finite = finite(raw, exported, up)
    return Comparison(arrays, RAW_LIMIT, FINAL_LIMIT, all_finite and crops_equal and median <= FINAL_LIMIT["outlier_fraction"],
                      {"finite": all_finite, "median_outlier_fraction": median, "crops_equal": crops_equal, "export_error_simcc": error, "persons": persons})
