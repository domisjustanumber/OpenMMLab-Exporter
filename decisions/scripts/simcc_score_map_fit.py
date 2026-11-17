"""Fit the logistic score map of each RTMW size and check it (score-map fit, step 2).

This file uses ASD-STE100 Simplified Technical English.

The script reads the output of ``simcc_score_map_measure.py``. It does the fit recipe
``score-map-fit-v1`` of the skellytracker proposal ``proposal-simcc-score-map@openmmlab-exporter``:

1. Fit set. A keypoint of a person is in the fit set when its raw score is finite and ``> 0`` and its
   part is valid. The ``body`` points are always valid. The ``feet``, ``face``, ``left_hand`` and
   ``right_hand`` points are valid when ``foot_valid``, ``face_valid``, ``lefthand_valid`` and
   ``righthand_valid`` are true.
2. Target. A point is positive when its GT ``v > 0`` and its OKS term
   ``exp(-d^2 / (2 * area * (2 * sigma_k)^2)) >= 0.5``. ``d`` is the distance in source pixels
   between the decoded point and the GT point. ``area`` is the annotation ``area``. ``sigma_k`` is
   the mmpose v1.3.2 COCO-WholeBody sigma (``SIGMAS``). Each other point of the fit set is negative.
3. Split. Persons with an even ``image_id`` are the fit split. Persons with an odd ``image_id`` are
   the check split.
4. Fit. ``p = 1 / (1 + exp(-(a * raw + b)))`` by maximum likelihood (Newton steps, no
   regularisation) on the fit split. First on all points (the model pair). Then on each fit group:
   ``body``, ``feet``, ``face`` and ``hands`` (``left_hand`` and ``right_hand`` pooled).
5. Round ``a`` and ``b`` to 4 decimal places. All checks use the rounded values.
6. ECE. 15 equal-width bins on ``[0, 1]``. Bin ``min(floor(15 * p), 14)``.
   ``ECE = sum over bins of n_bin / n * |mean(y) - mean(p)|``. On the check split.
7. Group rule. A fit group gets its own pair when the ECE of the model pair on that group's check
   split is ``> 0.02``. ``hands`` gives the same pair to ``left_hand`` and ``right_hand``. A group
   with no point in the fit split uses the model pair.
8. fp16 check (fp32 pair on the fp16 raw scores): the check-split ECE is within 0.005 of fp32, and
   the p99 of ``|p_fp16 - p_fp32|`` on the points that are in the fit set of both is ``<= 0.02``.

The script also gives a 95 % interval of each published pair (an image-cluster bootstrap of the fit
split, ``BOOTSTRAP`` resamples, seed 0), the precision and the recall at ``p = 0.5``, the log loss,
the raw value at ``p = 0.5`` and the ADR-0041 wrist thresholds as mapped values.

usage (from the repository root)::

    uv run python decisions/scripts/simcc_score_map_fit.py --work <work> --out <work>/fit.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

RECIPE = "score-map-fit-v1"
# mmpose v1.3.2 (commit 5408bc76f5b848cf925a0d1857899011d8c5b497)
# configs/_base_/datasets/coco_wholebody.py:1139-1154
SIGMAS = np.array([
    0.026, 0.025, 0.025, 0.035, 0.035, 0.079, 0.079, 0.072, 0.072, 0.062,
    0.062, 0.107, 0.107, 0.087, 0.087, 0.089, 0.089, 0.068, 0.066, 0.066,
    0.092, 0.094, 0.094, 0.042, 0.043, 0.044, 0.043, 0.040, 0.035, 0.031,
    0.025, 0.020, 0.023, 0.029, 0.032, 0.037, 0.038, 0.043, 0.041, 0.045,
    0.013, 0.012, 0.011, 0.011, 0.012, 0.012, 0.011, 0.011, 0.013, 0.015,
    0.009, 0.007, 0.007, 0.007, 0.012, 0.009, 0.008, 0.016, 0.010, 0.017,
    0.011, 0.009, 0.011, 0.009, 0.007, 0.013, 0.008, 0.011, 0.012, 0.010,
    0.034, 0.008, 0.008, 0.009, 0.008, 0.008, 0.007, 0.010, 0.008, 0.009,
    0.009, 0.009, 0.007, 0.007, 0.008, 0.011, 0.008, 0.008, 0.008, 0.01,
    0.008, 0.029, 0.022, 0.035, 0.037, 0.047, 0.026, 0.025, 0.024, 0.035,
    0.018, 0.024, 0.022, 0.026, 0.017, 0.021, 0.021, 0.032, 0.02, 0.019,
    0.022, 0.031, 0.029, 0.022, 0.035, 0.037, 0.047, 0.026, 0.025, 0.024,
    0.035, 0.018, 0.024, 0.022, 0.026, 0.017, 0.021, 0.021, 0.032, 0.02,
    0.019, 0.022, 0.031,
])
# Landmark schema COCO_WholeBody groups; the flag column of persons.npz (None: always valid).
GROUPS = {"body": (0, 17, None), "feet": (17, 23, 0), "face": (23, 91, 1),
          "left_hand": (91, 112, 2), "right_hand": (112, 133, 3)}
FIT_GROUPS = {"body": ("body",), "feet": ("feet",), "face": ("face",), "hands": ("left_hand", "right_hand")}
OKS_TERM = 0.5
ECE_BINS = 15
GROUP_ECE_LIMIT = 0.02
FP16_ECE_LIMIT = 0.005
FP16_P99_LIMIT = 0.02
DECIMALS = 4
BOOTSTRAP = 500
FEATURES = ("raw", "ln")  # ln: evidence only, the map a * ln(raw) + b (ADR-Q7GS)
WRIST = 9  # left_wrist; the ADR-0041 gate point (body group)
# ADR-0041 "Thresholds" table, raw values: t_recall, t_J, t_agree.
ADR_0041 = {"m": (0.256, 0.686, 0.497), "l-256": (0.290, 0.724, 0.513), "x-256": (0.276, 0.726, 0.414),
            "l-384": (1.912, 3.702, 2.589), "x-384": (2.974, 7.198, 4.732)}


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def log_likelihood(raw: np.ndarray, y: np.ndarray, w: np.ndarray, a: float, b: float) -> float:
    z = a * raw + b
    return float(np.dot(w, y * z - np.logaddexp(0.0, z)))


def fit_logistic(raw: np.ndarray, y: np.ndarray, weight: np.ndarray | None = None) -> tuple[float, float]:
    """Maximum-likelihood ``(a, b)`` by Newton steps on ``a * raw + b``, with step halving.

    A step that lowers the log-likelihood is halved until it does not (a plain Newton step can
    overshoot when the raw values are large, for example at 384x288).
    """
    w = np.ones_like(raw) if weight is None else weight
    a, b = 1.0, 0.0
    current = log_likelihood(raw, y, w, a, b)
    for _ in range(200):
        p = sigmoid(a * raw + b)
        r = w * (y - p)
        s = w * p * (1 - p)
        grad = np.array([np.dot(r, raw), r.sum()])
        hess = np.array([[np.dot(s, raw * raw), np.dot(s, raw)], [np.dot(s, raw), s.sum()]])
        step = np.linalg.lstsq(hess, grad, rcond=None)[0]
        for _ in range(60):
            candidate = log_likelihood(raw, y, w, a + step[0], b + step[1])
            if candidate >= current - 1e-9 * abs(current):
                break
            step = step / 2
        a, b, current = a + step[0], b + step[1], candidate
        if np.abs(step).max() < 1e-10:
            return float(a), float(b)
    raise RuntimeError("logistic fit did not converge")


def ece(p: np.ndarray, y: np.ndarray) -> float:
    if p.size == 0:
        return float("nan")
    bins = np.minimum((p * ECE_BINS).astype(np.int64), ECE_BINS - 1)
    count = np.bincount(bins, minlength=ECE_BINS)
    gap = np.abs(np.bincount(bins, y, ECE_BINS) - np.bincount(bins, p, ECE_BINS))
    return float(gap.sum() / count.sum())


def metrics(p: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    clipped = np.clip(p, 1e-12, 1 - 1e-12)
    predicted = p >= 0.5
    true_pos = float(np.sum(predicted & (y == 1)))
    return {"n": int(p.size), "positive_share": round(float(y.mean()), 4), "ece": round(ece(p, y), 4),
            "log_loss": round(float(-np.mean(y * np.log(clipped) + (1 - y) * np.log(1 - clipped))), 4),
            "precision_at_0_5": round(true_pos / max(predicted.sum(), 1), 4),
            "recall_at_0_5": round(true_pos / max(y.sum(), 1), 4)}


def rounded(pair: tuple[float, float]) -> tuple[float, float]:
    return round(pair[0], DECIMALS), round(pair[1], DECIMALS)


class Data:
    """The fit set of one artifact: raw scores, labels, the group of each point and the split."""

    def __init__(self, persons: dict[str, np.ndarray], score: np.ndarray, xy: np.ndarray, feature: str = "raw") -> None:
        gt, area, flags = persons["gt"], persons["area"], persons["flags"]
        n = gt.shape[0]
        group = np.empty(133, dtype=object)
        valid = np.zeros((n, 133), bool)
        for name, (low, high, flag) in GROUPS.items():
            group[low:high] = name
            valid[:, low:high] = True if flag is None else flags[:, flag][:, None]
        d2 = np.sum((xy - gt[..., :2]) ** 2, axis=-1)
        term = np.exp(-d2 / (2 * area[:, None] * (2 * SIGMAS[None, :]) ** 2))
        self.label_all = ((gt[..., 2] > 0) & (term >= OKS_TERM)).astype(np.float64)
        self.score_all = score.astype(np.float64)
        self.mask = valid & np.isfinite(self.score_all) & (self.score_all > 0)
        self.excluded_missing = int(np.sum(valid & ~(np.isfinite(self.score_all) & (self.score_all > 0))))
        if feature == "ln":  # defined on the fit set, where raw > 0
            self.score_all = np.log(np.where(self.mask, self.score_all, 1.0))
        self.fit_rows = (persons["image_id"] % 2 == 0)
        self.group_all = np.broadcast_to(group, (n, 133))
        self.image_all = np.broadcast_to(persons["image_id"][:, None], (n, 133))

    def select(self, split: str, groups: tuple[str, ...] | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rows = self.fit_rows if split == "fit" else ~self.fit_rows
        mask = self.mask & rows[:, None]
        if groups is not None:
            mask &= np.isin(self.group_all, groups)
        return self.score_all[mask], self.label_all[mask], self.image_all[mask]


def bootstrap(data: Data, groups: tuple[str, ...] | None, rng: np.random.Generator) -> dict[str, list[float]] | None:
    if BOOTSTRAP == 0:
        return None
    raw, y, image = data.select("fit", groups)
    images, index = np.unique(image, return_inverse=True)
    pairs = []
    for _ in range(BOOTSTRAP):
        draw = np.bincount(rng.integers(0, images.size, images.size), minlength=images.size)
        pairs.append(fit_logistic(raw, y, draw[index].astype(np.float64)))
    a, b = np.array(pairs).T
    return {"a": [round(float(v), 4) for v in np.percentile(a, [2.5, 97.5])],
            "b": [round(float(v), 4) for v in np.percentile(b, [2.5, 97.5])]}


def mapped(data: Data, score_map: dict[str, Any]) -> np.ndarray:
    """The mapped score of every point (NaN outside the fit set) with the published map."""
    a = np.full(133, score_map["a"])
    b = np.full(133, score_map["b"])
    for name, pair in score_map.get("groups", {}).items():
        low, high, _ = GROUPS[name]
        a[low:high], b[low:high] = pair["a"], pair["b"]
    out = sigmoid(a[None, :] * data.score_all + b[None, :])
    return np.where(data.mask, out, np.nan)


def check_metrics(data: Data, p_all: np.ndarray, groups: tuple[str, ...] | None = None) -> dict[str, Any]:
    mask = data.mask & ~data.fit_rows[:, None]
    if groups is not None:
        mask &= np.isin(data.group_all, groups)
    return metrics(p_all[mask], data.label_all[mask])


def fit_size(data: Data, rng: np.random.Generator) -> dict[str, Any]:
    model = rounded(fit_logistic(*data.select("fit")[:2]))
    base = {"method": "logistic", "a": model[0], "b": model[1]}
    p_model = mapped(data, base)
    result: dict[str, Any] = {"model_pair": {"a": model[0], "b": model[1], "feature_at_0_5": round(-model[1] / model[0], 4),
                                             "interval": bootstrap(data, None, rng)},
                              "excluded_missing_points": data.excluded_missing, "groups": {}}
    own: dict[str, dict[str, float]] = {}
    for fit_group, members in FIT_GROUPS.items():
        raw, y, _ = data.select("fit", members)
        row: dict[str, Any] = {"fit_n": int(raw.size), "check_model_pair": check_metrics(data, p_model, members)}
        if raw.size == 0:
            row["decision"] = "model pair (no fit point)"
        else:
            pair = rounded(fit_logistic(raw, y))
            p_group = mapped(data, {"a": pair[0], "b": pair[1]})
            row.update(pair={"a": pair[0], "b": pair[1]}, check_group_pair=check_metrics(data, p_group, members))
            if row["check_model_pair"]["ece"] > GROUP_ECE_LIMIT:
                row["decision"] = "own pair"
                row["interval"] = bootstrap(data, members, rng)
                for member in members:
                    own[member] = {"a": pair[0], "b": pair[1]}
            else:
                row["decision"] = "model pair"
        result["groups"][fit_group] = row
    score_map = {**base, **({"groups": own} if own else {})}
    p_final = mapped(data, score_map)
    result["score_map"] = score_map
    result["check_final"] = {"all": check_metrics(data, p_final),
                             **{g: check_metrics(data, p_final, m) for g, m in FIT_GROUPS.items()}}
    result["check_model_only"] = check_metrics(data, p_model)
    return result


def fp16_check(d32: Data, d16: Data, score_map: dict[str, Any]) -> dict[str, Any]:
    p32, p16 = mapped(d32, score_map), mapped(d16, score_map)
    e32 = check_metrics(d32, p32)["ece"]
    e16 = check_metrics(d16, p16)["ece"]
    both = d32.mask & d16.mask
    diff = np.abs(p16[both] - p32[both])
    p99 = float(np.percentile(diff, 99))
    ok = abs(e16 - e32) <= FP16_ECE_LIMIT and p99 <= FP16_P99_LIMIT
    return {"ece_fp32": e32, "ece_fp16": e16, "ece_difference": round(e16 - e32, 4),
            "p99_abs_difference": round(p99, 4), "max_abs_difference": round(float(diff.max()), 4),
            "missing_status_changes": int(np.sum(d32.mask != d16.mask)), "result": "pass" if ok else "fail"}


def wrist_thresholds(size: str, score_map: dict[str, Any], feature: str = "raw") -> dict[str, float]:
    pair = score_map.get("groups", {}).get("body", score_map)
    names = ("t_recall", "t_J", "t_agree")
    convert = np.log if feature == "ln" else float
    return {name: round(float(sigmoid(np.array(pair["a"] * convert(t) + pair["b"]))), 4)
            for name, t in zip(names, ADR_0041[size], strict=True)}


def pooled(kept: dict[str, Data], sizes: tuple[str, ...]) -> dict[str, Any]:
    """One size pair for several sizes: fit on their pooled fit splits, then the check ECE of each size."""
    parts = [kept[size].select("fit")[:2] for size in sizes]
    pair = rounded(fit_logistic(np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])))
    score_map = {"a": pair[0], "b": pair[1]}
    return {"sizes": list(sizes), "pair": score_map,
            "check": {size: check_metrics(kept[size], mapped(kept[size], score_map)) for size in sizes}}


def main(argv: list[str] | None = None) -> int:
    global BOOTSTRAP
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--feature", choices=FEATURES, default="raw")
    parser.add_argument("--bootstrap", type=int, default=BOOTSTRAP)
    args = parser.parse_args(argv)
    BOOTSTRAP = args.bootstrap
    persons = dict(np.load(args.work / "persons.npz"))
    rng = np.random.default_rng(0)
    report: dict[str, Any] = {
        "recipe": RECIPE, "feature": args.feature, "measure": json.loads((args.work / "measure.json").read_text(encoding="utf-8")),
        "constants": {"oks_term": OKS_TERM, "ece_bins": ECE_BINS, "group_ece_limit": GROUP_ECE_LIMIT,
                      "fp16_ece_limit": FP16_ECE_LIMIT, "fp16_p99_limit": FP16_P99_LIMIT, "decimals": DECIMALS,
                      "bootstrap": args.bootstrap, "seed": 0},
        "split": {"fit_persons": int((persons["image_id"] % 2 == 0).sum()),
                  "check_persons": int((persons["image_id"] % 2 == 1).sum())},
        "sizes": {},
    }
    kept: dict[str, Data] = {}
    for size in ADR_0041:
        loaded = {p: np.load(args.work / f"raw_{size}_{p}.npz") for p in ("fp32", "fp16")}
        data = {p: Data(persons, v["score"], v["xy"], args.feature) for p, v in loaded.items()}
        kept[size] = data["fp32"]
        result = fit_size(data["fp32"], rng)
        result["fp16"] = fp16_check(data["fp32"], data["fp16"], result["score_map"])
        result["wrist_thresholds_mapped"] = wrist_thresholds(size, result["score_map"], args.feature)
        report["sizes"][size] = result
        print(size, json.dumps({"score_map": result["score_map"], "check": result["check_final"]["all"],
                                "fp16": result["fp16"]["result"]}), flush=True)
    report["pooled_256"] = pooled(kept, ("m", "l-256", "x-256"))
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
