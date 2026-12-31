"""The recipe ``score-map-fit-v1`` for the sizes of one top-down family (``post.keypoint.score_map``, ADR-SW09).

    uv run python -m openmmlab_exporter.checks.score_map fit <family> <export root> <image folder> <annotation file> <ep> [<size> ...]
    uv run python -m openmmlab_exporter.checks.score_map check <family> <export root> <image folder> <annotation file> <eps> [<size> ...]

``fit`` does the steps of "Fit procedure" with the fp32 file, and gives the ``score_map`` of each size for
``SCORE_MAPS`` of the family. ``check`` does only step 9 (fp32 against fp16), with the score maps of the
sidecar, on each EP of the comma list ``<eps>``. The files run through the skellytracker detector: the
sidecar crop, normalization, SimCC decode and unprojection, with ground-truth boxes and no flip test. The
fit uses ``KeypointDetections.raw_scores``, so the score map of the sidecar does not change it.

The labelled set of ``rtmpose-coco17-body7`` is ``person_keypoints_val2017.json`` of COCO 2017. That of
``rtmw-wholebody133`` is ``coco_wholebody_val_v1.0.json``, and that of ``rtmpose-halpe26`` is
``halpe_val_v1.json`` (ADR-3BPD). Each command prints one JSON line for each size (and EP). It exits with 1
when a size does not pass step 9.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from skellytracker.core.detectors.processing.pre.resize_affine_crop import roi_from_box

from openmmlab_exporter.host import HostModel

GROUP_ECE_LIMIT = 0.02  # step 8: a group above it gets its own pair
STEP_9_ECE, STEP_9_P99 = 0.005, 0.02

# mmpose configs/_base_/datasets/coco_wholebody.py, sigmas, at 5408bc76f5b848cf925a0d1857899011d8c5b497. The first 17 are those of coco.py.
WHOLEBODY_SIGMAS = np.array([
    0.026, 0.025, 0.025, 0.035, 0.035, 0.079, 0.079, 0.072, 0.072, 0.062, 0.062, 0.107, 0.107, 0.087, 0.087, 0.089,
    0.089, 0.068, 0.066, 0.066, 0.092, 0.094, 0.094, 0.042, 0.043, 0.044, 0.043, 0.04, 0.035, 0.031, 0.025, 0.02,
    0.023, 0.029, 0.032, 0.037, 0.038, 0.043, 0.041, 0.045, 0.013, 0.012, 0.011, 0.011, 0.012, 0.012, 0.011, 0.011,
    0.013, 0.015, 0.009, 0.007, 0.007, 0.007, 0.012, 0.009, 0.008, 0.016, 0.01, 0.017, 0.011, 0.009, 0.011, 0.009,
    0.007, 0.013, 0.008, 0.011, 0.012, 0.01, 0.034, 0.008, 0.008, 0.009, 0.008, 0.008, 0.007, 0.01, 0.008, 0.009,
    0.009, 0.009, 0.007, 0.007, 0.008, 0.011, 0.008, 0.008, 0.008, 0.01, 0.008, 0.029, 0.022, 0.035, 0.037, 0.047,
    0.026, 0.025, 0.024, 0.035, 0.018, 0.024, 0.022, 0.026, 0.017, 0.021, 0.021, 0.032, 0.02, 0.019, 0.022, 0.031,
    0.029, 0.022, 0.035, 0.037, 0.047, 0.026, 0.025, 0.024, 0.035, 0.018, 0.024, 0.022, 0.026, 0.017, 0.021, 0.021,
    0.032, 0.02, 0.019, 0.022, 0.031])
# The first 26 sigmas of the 136 points in halpecocotools/cocoeval.py of the Halpe authors, L245 (ADR-3BPD).
HALPE26_SIGMAS = np.array([.26, .25, .25, .35, .35, .79, .79, .72, .72, .62, .62, 1.07, 1.07, .87, .87, .89, .89,
                           .8, .8, .8, .89, .89, .89, .89, .89, .89]) / 10


@dataclass(frozen=True)
class LabelledSet:
    """The points of a labelled set. ``read`` gives the points (K, 3) of an annotation and the names of its labelled groups."""

    sigmas: np.ndarray
    groups: dict[str, slice]
    read: Callable[[dict], tuple[np.ndarray, set[str]]]


def _points(values: list) -> np.ndarray:
    return np.array(values, float).reshape(-1, 3)


def _wholebody(a: dict) -> tuple[np.ndarray, set[str]]:
    flags = {"feet": "foot_valid", "face": "face_valid", "left_hand": "lefthand_valid", "right_hand": "righthand_valid"}
    parts = ("keypoints", "foot_kpts", "face_kpts", "lefthand_kpts", "righthand_kpts")
    return np.concatenate([_points(a[p]) for p in parts]), {"body"} | {g for g, flag in flags.items() if a.get(flag, False)}


HALPE26_GROUPS = {"body": slice(0, 18), "feet": slice(20, 26)}  # neck (18) and hip (19) have no label, so no group holds them


def _halpe26(a: dict) -> tuple[np.ndarray, set[str]]:
    points = _points(a["keypoints"])[:26]
    return points, {g for g, part in HALPE26_GROUPS.items() if (points[part, 2] > 0).any()}


SETS = {
    "rtmw-wholebody133": LabelledSet(WHOLEBODY_SIGMAS, {"body": slice(0, 17), "feet": slice(17, 23), "face": slice(23, 91),
                                                        "left_hand": slice(91, 112), "right_hand": slice(112, 133)}, _wholebody),
    "rtmpose-coco17-body7": LabelledSet(WHOLEBODY_SIGMAS[:17], {"body": slice(0, 17)}, lambda a: (_points(a["keypoints"]), {"body"})),
    "rtmpose-halpe26": LabelledSet(HALPE26_SIGMAS, HALPE26_GROUPS, _halpe26),
}


@dataclass(frozen=True)
class Person:
    image_id: int
    box: list[float]  # xyxy
    area: float
    points: np.ndarray
    labelled: set[str]


@dataclass(frozen=True)
class Run:
    """One file on the labelled set, each array (N, K): the raw scores, the fit-set mask and the target of each point."""

    raw: np.ndarray
    in_set: np.ndarray
    target: np.ndarray


def persons(annotations: list[dict], labelled_set: LabelledSet) -> list[Person]:
    """Step 1: iscrowd 0, at least one labelled keypoint, a box with width > 1 and height > 1. In the order of the images."""
    found: dict[int, list[Person]] = {}
    for a in sorted(annotations, key=lambda a: a["id"]):
        (x, y, w, h), (points, labelled) = a["bbox"], labelled_set.read(a)
        if not a["iscrowd"] and (points[:, 2] > 0).any() and w > 1 and h > 1:
            found.setdefault(a["image_id"], []).append(Person(a["image_id"], [x, y, x + w, y + h], a["area"], points, labelled))
    return [person for image in found.values() for person in image]


def run(detector, folder: Path, people: list[Person], labelled_set: LabelledSet) -> Run:
    """Steps 2 to 4: the detector on each person, then the fit set and the target of each point."""
    by_image: dict[int, list[Person]] = {}
    for person in people:
        by_image.setdefault(person.image_id, []).append(person)
    found = [detector.detect([cv2.imread(str(folder / f"{image_id:012d}.jpg"), cv2.IMREAD_COLOR)] * len(group), [roi_from_box(p.box) for p in group])
             for image_id, group in by_image.items()]
    raw = np.concatenate([f.raw_scores for f in found]).astype(np.float64)
    in_set, target = np.zeros(raw.shape, bool), np.zeros(raw.shape, bool)
    for n, (person, points) in enumerate(zip(people, np.concatenate([f.keypoints for f in found]), strict=True)):
        for name in person.labelled:
            in_set[n, labelled_set.groups[name]] = True
        d2 = ((points - person.points[:, :2]) ** 2).sum(1)
        target[n] = (person.points[:, 2] > 0) & (np.exp(-d2 / (2 * person.area * (2 * labelled_set.sigmas) ** 2)) >= 0.5)
    return Run(raw, in_set & np.isfinite(raw) & (raw > 0), target)


def fit(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Maximum likelihood of p = 1 / (1 + exp(-(a x + b))), no regularisation (Newton), rounded to 4 decimals."""
    w, X = np.zeros(2), np.stack([x, np.ones_like(x)], 1)
    for _ in range(100):
        p = 1 / (1 + np.exp(-(X @ w)))
        step = np.linalg.solve(X.T @ (X * (p * (1 - p))[:, None]), X.T @ (y - p))
        w += step
        if np.abs(step).max() < 1e-12:
            return round(float(w[0]), 4), round(float(w[1]), 4)
    raise ArithmeticError("the fit did not converge")


def probability(x: np.ndarray, pair: tuple[float, float]) -> np.ndarray:
    return 0.5 * (1 + np.tanh((pair[0] * x + pair[1]) / 2))


def ece(p: np.ndarray, y: np.ndarray) -> float:
    """Step 7: 15 bins of equal width; bin min(floor(15 p), 14)."""
    bins = np.minimum(np.floor(15 * p), 14).astype(int)
    return float(sum((bins == k).mean() * abs(y[bins == k].mean() - p[bins == k].mean()) for k in range(15) if (bins == k).any()))


def mapped(raw: np.ndarray, pairs: dict, groups: dict[str, slice]) -> np.ndarray:
    """The confidence of each point. A group with no pair uses the pair ``size``."""
    p = probability(raw, pairs["size"])
    for name, part in groups.items():
        if name in pairs:
            p[:, part] = probability(raw[:, part], pairs[name])
    return p


def fit_size(full: Run, fit_split: np.ndarray, groups: dict[str, slice]) -> tuple[dict, dict]:
    """Steps 5 to 8. Return the pairs, and the ECE of each group on the check split. ``fit_split`` has one flag for each person."""
    fit_mask, check_mask = full.in_set & fit_split[:, None], full.in_set & ~fit_split[:, None]
    pairs = {"size": fit(full.raw[fit_mask], full.target[fit_mask].astype(float))}
    report = {}
    for name, part in groups.items():
        raw, target, fitted, checked = (v[:, part] for v in (full.raw, full.target, fit_mask, check_mask))
        report[name] = {"fit_points": int(fitted.sum()), "ece_size_pair": round(ece(probability(raw[checked], pairs["size"]), target[checked]), 4)}
        # A group that holds each point of the set has the size pair.
        if len(groups) > 1 and fitted.any() and ece(probability(raw[checked], pairs["size"]), target[checked]) > GROUP_ECE_LIMIT:
            pairs[name] = fit(raw[fitted], target[fitted].astype(float))
            report[name]["ece_own_pair"] = round(ece(probability(raw[checked], pairs[name]), target[checked]), 4)
    return pairs, report


def step_9(full: Run, half: Run, fit_split: np.ndarray, pairs: dict, groups: dict[str, slice]) -> dict:
    """The fp16 file against the fp32 file, with the same pairs. A point is lost when only its fp16 score is not finite: no limit sees it."""
    p32, p16 = (mapped(r.raw, pairs, groups) for r in (full, half))
    ece32, ece16 = (ece(p[m], r.target[m]) for p, r in ((p32, full), (p16, half)) for m in [r.in_set & ~fit_split[:, None]])
    both = full.in_set & half.in_set
    p99 = float(np.percentile(np.abs(p16[both] - p32[both]), 99))
    lost = int((full.in_set & ~np.isfinite(half.raw)).sum())
    return {"points": int(both.sum()), "lost": lost, "ece_fp32": round(ece32, 4), "ece_fp16": round(ece16, 4), "p99": round(p99, 4),
            "passes": bool(abs(ece16 - ece32) <= STEP_9_ECE and p99 <= STEP_9_P99 and lost == 0)}


def published_pairs(score_map) -> dict:
    return {"size": (score_map.a, score_map.b), **{k: (v.a, v.b) for k, v in score_map.groups.items()}}


def score_map_of(pairs: dict) -> dict:
    """The form of ``SCORE_MAPS``."""
    size, *own = ({"a": a, "b": b} for a, b in pairs.values())
    return {"method": "logistic", **size, **({"groups": dict(zip(list(pairs)[1:], own, strict=True))} if own else {})}


def main(mode: str, family: str, root: str, folder: str, annotation_file: str, eps: str, *sizes: str) -> bool:
    model, labelled_set = HostModel(Path(root), family), SETS[family]
    people = persons(json.loads(Path(annotation_file).read_text(encoding="utf-8"))["annotations"], labelled_set)
    fit_split = np.array([person.image_id % 2 == 0 for person in people])
    passed = True
    for size in sizes or model.adapter.SIZES:
        for ep in eps.split(","):
            runs = []
            for precision in ("fp32", "fp16"):
                detector = model.detector(size, precision, ep)
                runs.append(run(detector, Path(folder), people, labelled_set))
                detector.close()
            line = {"family": family, "size": size, "ep": ep, "persons": len(people)}
            if mode == "fit":
                pairs, groups = fit_size(runs[0], fit_split, labelled_set.groups)
                line |= {"score_map": score_map_of(pairs), "groups": groups}
            else:
                pairs = published_pairs(model.sidecar.sizes[size].score_map)
            found = step_9(*runs, fit_split, pairs, labelled_set.groups)
            passed &= found["passes"]
            print(json.dumps({**line, **found}), flush=True)
    return passed


if __name__ == "__main__":
    if sys.argv[1:2] not in (["fit"], ["check"]):
        sys.exit(__doc__)
    sys.exit(not main(*sys.argv[1:]))
