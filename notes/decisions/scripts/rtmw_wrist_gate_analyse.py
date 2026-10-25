"""Analyse the RTMW wrist-gate values: AUC, gate thresholds, fp16 stability and the verdicts.

This script uses ASD-STE100 Simplified Technical English.

The unit is one hand (one person and one side). The labels come from ``subset.json``
(``rtmw_wrist_gate_data.py``): ``Lh`` (hand valid), ``Lv`` (body wrist ``v = 2``), ``Ll`` (body wrist
``v >= 1``). The values for each RTMW model (``rtmw_wrist_gate_measure.py``) are ``s_w`` (the raw
score at the body wrist, point 9 or 10), ``s_r`` (the score at the hand root, point 91 or 112),
``s_h`` (the mean score of the 21 hand points) and ``vis_w`` (the visibility at the body wrist). The
reference (``rtmw_wrist_gate_blazepose.py``) is ``b_w``, the BlazePose wrist visibility (landmark 15
or 16) of a matched Holistic pose. The Holistic gate is ``G_H = b_w > 0.1``. The common set is the
hands of the persons with a matched pose.

Modes:

- ``parity``: the provider gate of the study plan (section 4.3). The pilot thresholds ``t_recall``
  and ``t_agree`` come from the CUDA values of the parity persons (no split). The gate counts the
  hands whose gate changes between ``--rtmw`` (CUDA) and ``--rtmw-other`` (TensorRT RTX), and the
  median absolute wrist-score difference.
- ``full``: the metrics and the decision rules S1 to S7 of the study plan (section 5). The fit split
  is the even ``image_id`` values and the test split is the odd ones. The 95 % intervals come from
  a cluster bootstrap over images (2000 resamples, seed 0, percentile intervals). A paired
  difference uses the same resamples for both values.

Command::

    uv run python notes/decisions/scripts/rtmw_wrist_gate_analyse.py full \
        --subset <dir>/subset.json --rtmw <dir>/rtmw_trt/values_rtmw.npz <dir>/rtmw_cuda/values_rtmw.npz \
        --blazepose <dir>/blazepose/values_blazepose.npz [--handedness <dir>/handedness.json] --out <dir>/analysis

    uv run python notes/decisions/scripts/rtmw_wrist_gate_analyse.py parity \
        --subset <dir>/subset.json --rtmw <dir>/parity_cuda/values_rtmw.npz \
        --rtmw-other <dir>/parity_trt/values_rtmw.npz --blazepose <dir>/pilot/values_blazepose.npz --out <dir>/parity

Outputs (in ``--out``): ``results.json`` and ``tables.md`` (``full``), or ``parity.json`` (``parity``).
It uses numpy only.

Decision entry: ``notes/decisions/<NNNN>-rtmw-wrist-gate.md``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SIZES = ("m", "l-256", "x-256", "l-384", "x-384")
WRIST = {"left": 9, "right": 10}
HAND_ROOT = {"left": 91, "right": 112}
BLAZEPOSE_WRIST = {"left": 15, "right": 16}
HOLISTIC_GATE = 0.1
BOOTSTRAP = 2000
SEED = 0
LABELS = ("Lh", "Lv", "Ll")
LARGE_AREA = 96 * 96


# ------------------------------------------------------------------------------------------- data
class Hands:
    """The hands of the subset persons in ``ann_ids`` order: person-major, left then right."""

    def __init__(self, subset: dict, ann_ids: np.ndarray) -> None:
        by_id = {p["ann_id"]: p for p in subset["persons"]}
        persons = [by_id[int(a)] for a in ann_ids]
        self.ann_ids = np.repeat(ann_ids, 2)
        self.side = np.tile(np.array(["left", "right"]), len(persons))
        self.image_id = np.repeat([p["image_id"] for p in persons], 2)
        self.fit = self.image_id % 2 == 0
        self.large = np.repeat([p["area"] >= LARGE_AREA for p in persons], 2)
        self.labels = {key: np.array([p["hands"][s][key] for p in persons for s in ("left", "right")], int)
                       for key in LABELS}
        self.wrist_v = np.array([p["hands"][s]["wrist_v"] for p in persons for s in ("left", "right")])
        box = [p["hands"][s]["hand_box"] for p in persons for s in ("left", "right")]
        self.hand_long = np.array([max(b[2], b[3]) if b and any(b) else np.nan for b in box])
        _, self.image_index = np.unique(self.image_id, return_inverse=True)
        self.n_images = int(self.image_index.max()) + 1

    def __len__(self) -> int:
        return len(self.ann_ids)


def load_rtmw(paths: list[Path]) -> dict[str, np.ndarray]:
    """Merge value files of the same persons (for example one per provider). A tag must not repeat."""
    merged: dict[str, np.ndarray] = {}
    for path in paths:
        npz = np.load(path)
        if "ann_ids" in merged and not np.array_equal(merged["ann_ids"], npz["ann_ids"]):
            raise SystemExit(f"{path} has other persons")
        for key in npz.files:
            if key != "ann_ids" and key in merged:
                raise SystemExit(f"{key} is in more than one value file")
            merged[key] = npz[key]
    return merged


def rtmw_values(npz: dict[str, np.ndarray], tag: str) -> dict[str, np.ndarray]:
    score, vis = npz[f"{tag}|score"], npz[f"{tag}|vis"]
    out = {"s_w": [], "s_r": [], "s_h": [], "vis_w": []}
    for i in range(score.shape[0]):
        for side in ("left", "right"):
            root = HAND_ROOT[side]
            out["s_w"].append(score[i, WRIST[side]])
            out["s_r"].append(score[i, root])
            out["s_h"].append(score[i, root:root + 21].mean())
            out["vis_w"].append(vis[i, WRIST[side]])
    return {k: np.asarray(v, np.float64) for k, v in out.items()}


def blazepose_values(npz: np.lib.npyio.NpzFile, ann_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``b_w`` and the matched flag for each hand, in the order of ``ann_ids``."""
    index = {int(a): i for i, a in enumerate(npz["ann_ids"])}
    rows = np.array([index[int(a)] for a in ann_ids])
    matched = np.repeat(npz["matched"][rows], 2)
    vis = npz["landmarks"][rows][:, [BLAZEPOSE_WRIST["left"], BLAZEPOSE_WRIST["right"]], 2].reshape(-1)
    return vis.astype(np.float64), matched.astype(bool)


# ----------------------------------------------------------------------------------- statistics
def bootstrap_weights(hands: Hands, mask: np.ndarray, rng: np.random.Generator, b: int = BOOTSTRAP) -> np.ndarray:
    """Cluster bootstrap: [b, n] weights. Each weight is the draw count of the hand's image."""
    counts = rng.multinomial(hands.n_images, np.full(hands.n_images, 1.0 / hands.n_images), size=b)
    return counts[:, hands.image_index[mask]].astype(np.float64)


def auc(x: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> np.ndarray | float:
    """ROC AUC with ties averaged. With weights [b, n] it returns b weighted values."""
    order = np.argsort(x, kind="mergesort")
    xs, ys = x[order], y[order].astype(bool)
    starts = np.flatnonzero(np.r_[True, xs[1:] != xs[:-1]])
    single = w is None
    ww = np.ones((1, len(x))) if single else w[:, order]
    pos = np.add.reduceat(ww * ys, starts, axis=1)
    neg = np.add.reduceat(ww * ~ys, starts, axis=1)
    below = np.cumsum(neg, axis=1) - neg
    value = (pos * (below + 0.5 * neg)).sum(1) / (pos.sum(1) * neg.sum(1))
    return float(value[0]) if single else value


def interval(samples: np.ndarray) -> list[float]:
    return [float(np.nanpercentile(samples, 2.5)), float(np.nanpercentile(samples, 97.5))]


def kappa(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(bool), b.astype(bool)
    po = np.mean(a == b)
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def gate_stats(open_: np.ndarray, lh: np.ndarray, ref: np.ndarray | None = None) -> dict[str, float]:
    out = {"open_share": float(open_.mean()), "recall": float(open_[lh == 1].mean()),
           "false_open": float(open_[lh == 0].mean())}
    if ref is not None:
        out["agreement"] = float(np.mean(open_ == ref))
        out["kappa"] = kappa(open_, ref)
    return out


def cut_points(x: np.ndarray) -> np.ndarray:
    """Midpoints between the sorted distinct values, plus the next float below and above them."""
    u = np.unique(x)
    mid = (u[1:] + u[:-1]) / 2
    return np.r_[np.nextafter(u[0], -np.inf), mid, np.nextafter(u[-1], np.inf)]


def fit_thresholds(s: np.ndarray, lh: np.ndarray, gh: np.ndarray) -> dict[str, float]:
    """Fit ``t_recall``, ``t_match``, ``t_J`` and ``t_agree`` for a gate ``s > t``."""
    cuts = cut_points(s)
    order = np.argsort(s)
    ss = s[order]
    # The count of hands with s > cut, for each cut, from the sorted values.
    above = len(s) - np.searchsorted(ss, cuts, side="right")
    pos_sorted = np.sort(s[lh == 1])
    neg_sorted = np.sort(s[lh == 0])
    tp = len(pos_sorted) - np.searchsorted(pos_sorted, cuts, side="right")
    fp = len(neg_sorted) - np.searchsorted(neg_sorted, cuts, side="right")
    recall = tp / max(len(pos_sorted), 1)
    fpr = fp / max(len(neg_sorted), 1)
    gh_recall = gh[lh == 1].mean()
    gh_open = gh.mean()
    # Agreement with G_H: the hands with s > cut and G_H open, for each cut.
    gh_sorted = np.sort(s[gh])
    both = len(gh_sorted) - np.searchsorted(gh_sorted, cuts, side="right")
    n = len(s)
    a_open = above / n
    po = (both + (n - above - (gh.sum() - both))) / n
    pe = a_open * gh_open + (1 - a_open) * (1 - gh_open)
    kap = np.where(pe < 1, (po - pe) / np.where(pe < 1, 1 - pe, 1), -np.inf)
    return {
        "t_recall": float(cuts[np.argmin(np.abs(recall - gh_recall))]),
        "t_match": float(cuts[np.argmin(np.abs(a_open - gh_open))]),
        "t_J": float(cuts[np.argmax(recall - fpr)]),
        "t_agree": float(cuts[np.argmax(kap)]),
    }


# ------------------------------------------------------------------------------------------ parity
def parity(args: argparse.Namespace) -> None:
    subset = json.loads(args.subset.read_text(encoding="utf-8"))
    cuda, other = load_rtmw(args.rtmw), load_rtmw([args.rtmw_other])
    if not np.array_equal(cuda["ann_ids"], other["ann_ids"]):
        raise SystemExit("the two value files have different persons")
    hands = Hands(subset, cuda["ann_ids"])
    b_w, matched = blazepose_values(np.load(args.blazepose), cuda["ann_ids"])
    lh = hands.labels["Lh"]
    gh = matched & (b_w > HOLISTIC_GATE)
    out = {"hands": len(hands), "common_hands": int(matched.sum()), "models": {}}
    for size in SIZES:
        for precision in ("fp32", "fp16"):
            tag = f"{size}_{precision}"
            a, b = rtmw_values(cuda, tag)["s_w"], rtmw_values(other, tag)["s_w"]
            t = fit_thresholds(a[matched], lh[matched], gh[matched])
            changes = {k: int(np.sum((a > t[k]) != (b > t[k]))) for k in ("t_recall", "t_agree")}
            diff = float(np.median(np.abs(a - b)))
            rel = diff / float(np.median(a))
            out["models"][tag] = {"thresholds": t, "gate_changes": changes, "median_abs_diff": diff,
                                  "median_abs_diff_share": rel, "max_abs_diff": float(np.max(np.abs(a - b))),
                                  "pass": max(changes.values()) <= 2 and rel <= 0.01}
    out["pass"] = all(m["pass"] for m in out["models"].values())
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "parity.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    for tag, m in out["models"].items():
        print(f"{tag:11s} changes {m['gate_changes']} median diff {100 * m['median_abs_diff_share']:.2f}% pass {m['pass']}")
    print("pass", out["pass"])


# -------------------------------------------------------------------------------------------- full
class Study:
    def __init__(self, args: argparse.Namespace) -> None:
        self.subset = json.loads(args.subset.read_text(encoding="utf-8"))
        self.rtmw = load_rtmw(args.rtmw)
        self.hands = Hands(self.subset, self.rtmw["ann_ids"])
        self.b_w, self.matched = blazepose_values(np.load(args.blazepose), self.rtmw["ann_ids"])
        self.gh = self.matched & (self.b_w > HOLISTIC_GATE)
        self.values = {f"{s}_{p}": rtmw_values(self.rtmw, f"{s}_{p}") for s in SIZES for p in ("fp32", "fp16")}
        self.rng = np.random.default_rng(SEED)
        self.common = self.matched
        self.w_common = bootstrap_weights(self.hands, self.common, self.rng)
        self.w_all = bootstrap_weights(self.hands, np.ones(len(self.hands), bool), np.random.default_rng(SEED))

    def auc_ci(self, x: np.ndarray, label: str, mask: np.ndarray, w: np.ndarray) -> dict:
        y = self.hands.labels[label][mask]
        return {"auc": auc(x[mask], y), "ci": interval(auc(x[mask], y, w))}

    def diff_ci(self, a: np.ndarray, b: np.ndarray, label: str, mask: np.ndarray, w: np.ndarray) -> dict:
        y = self.hands.labels[label][mask]
        return {"diff": auc(a[mask], y) - auc(b[mask], y),
                "ci": interval(auc(a[mask], y, w) - auc(b[mask], y, w))}

    def threshold_ci(self, s: np.ndarray, key: str) -> list[float]:
        """Bootstrap interval of a fitted threshold: refit on resampled fit images."""
        mask = self.common & self.hands.fit
        idx = np.flatnonzero(mask)
        lh, gh = self.hands.labels["Lh"], self.gh
        image_of = self.hands.image_index[idx]
        images = np.unique(image_of)
        groups = {img: idx[image_of == img] for img in images}
        rng = np.random.default_rng(SEED)
        values = []
        for _ in range(BOOTSTRAP):
            pick = np.concatenate([groups[g] for g in rng.choice(images, size=len(images))])
            values.append(fit_thresholds(s[pick], lh[pick], gh[pick])[key])
        return interval(np.array(values))


def full(args: argparse.Namespace) -> None:
    st = Study(args)
    h = st.hands
    lh = h.labels["Lh"]
    common, fit, test = st.common, st.common & h.fit, st.common & ~h.fit
    res: dict = {"counts": {"hands": len(h), "persons": len(h) // 2, "common_hands": int(common.sum()),
                            "common_share": float(common.mean()), "fit_common": int(fit.sum()),
                            "test_common": int(test.sum()), "large_hands": int(h.large.sum()),
                            "Lh_true": int(lh.sum()), "Lh_true_common": int(lh[common].sum())}}

    # Crop check (5.3 item 7).
    res["crop_check"] = {tag: float(np.nanmedian(st.rtmw[f"{tag}|err"])) for tag in st.values if tag.endswith("fp32")}
    res["crop_check_pass"] = all(v <= 0.02 for v in res["crop_check"].values())

    # AUC (5.3 items 1 and 2).
    auc_rows = {}
    for tag, v in st.values.items():
        rows = {}
        for label in LABELS:
            for name in ("s_w", "s_r", "s_h", "vis_w"):
                rows[f"{name}|{label}|common"] = st.auc_ci(v[name], label, common, st.w_common)
            rows[f"s_w|{label}|all"] = st.auc_ci(v["s_w"], label, np.ones(len(h), bool), st.w_all)
            rows[f"s_w|{label}|large_common"] = {"auc": auc(v["s_w"][common & h.large], h.labels[label][common & h.large])}
            for side in ("left", "right"):
                m = common & (h.side == side)
                rows[f"s_w|{label}|common_{side}"] = {"auc": auc(v["s_w"][m], h.labels[label][m])}
            rows[f"d(s_w-b_w)|{label}"] = st.diff_ci(v["s_w"], st.b_w, label, common, st.w_common)
            rows[f"d(vis_w-s_w)|{label}"] = st.diff_ci(v["vis_w"], v["s_w"], label, common, st.w_common)
            rows[f"d(s_r-s_w)|{label}"] = st.diff_ci(v["s_r"], v["s_w"], label, common, st.w_common)
            rows[f"d(s_h-s_w)|{label}"] = st.diff_ci(v["s_h"], v["s_w"], label, common, st.w_common)
        auc_rows[tag] = rows
    res["auc"] = auc_rows
    res["auc_b_w"] = {label: st.auc_ci(st.b_w, label, common, st.w_common) for label in LABELS}

    # The Holistic gate (5.3 item 3).
    res["holistic_gate"] = {"test_common": gate_stats(st.gh[test], lh[test]),
                            "all_hands": gate_stats(st.gh, lh), "fit_common": gate_stats(st.gh[fit], lh[fit])}

    # Thresholds (5.3 item 4) and S2.
    res["thresholds"] = {}
    for tag, v in st.values.items():
        s = v["s_w"]
        t = fit_thresholds(s[fit], lh[fit], st.gh[fit])
        rows = {}
        for key, value in t.items():
            rows[key] = {"t": value, "ci": st.threshold_ci(s, key),
                         "test_common": gate_stats(s[test] > value, lh[test], st.gh[test]),
                         "all_hands": gate_stats(s > value, lh, st.gh)}
        res["thresholds"][tag] = rows

    # Calibration (5.3 item 5), information only.
    def ece(p: np.ndarray, y: np.ndarray) -> float:
        bins = np.clip((p * 10).astype(int), 0, 9)
        return float(sum(np.mean(bins == k) * abs(p[bins == k].mean() - y[bins == k].mean())
                         for k in range(10) if np.any(bins == k)))

    calib = {}
    for name, values in [("b_w", st.b_w)] + [(f"vis_w|{t}", v["vis_w"]) for t, v in st.values.items()]:
        calib[name] = {label: {"ece": ece(values[common], h.labels[label][common]),
                               "brier": float(np.mean((values[common] - h.labels[label][common]) ** 2))}
                       for label in ("Lh", "Lv")}
    deciles = {}
    for tag, v in st.values.items():
        s = v["s_w"][common]
        edges = np.quantile(s, np.linspace(0, 1, 11))
        k = np.clip(np.searchsorted(edges[1:-1], s, side="right"), 0, 9)
        share = [float(lh[common][k == i].mean()) for i in range(10)]
        rank = np.argsort(np.argsort(share))
        spearman = float(np.corrcoef(rank, np.arange(10))[0, 1])
        deciles[tag] = {"edges": edges.tolist(), "Lh_share": share, "spearman": spearman}
    res["calibration"] = calib
    res["score_deciles"] = deciles

    # fp16 against fp32 (5.3 item 6) and S3.
    res["fp16"] = {}
    for size in SIZES:
        a, b = st.values[f"{size}_fp32"], st.values[f"{size}_fp16"]
        t32 = res["thresholds"][f"{size}_fp32"]["t_recall"]
        d = np.abs(b["s_w"] - a["s_w"])
        res["fp16"][size] = {
            "max_abs": float(d.max()), "p99_abs": float(np.percentile(d, 99)),
            "gate_change_share": float(np.mean((a["s_w"] > t32["t"]) != (b["s_w"] > t32["t"]))),
            "t_recall_fp16": res["thresholds"][f"{size}_fp16"]["t_recall"]["t"],
            "t_recall_fp32_ci": t32["ci"],
            "auc_diff_Lh": auc(b["s_w"][common], lh[common]) - auc(a["s_w"][common], lh[common]),
        }

    # Recall by hand-box size (5.3 item 8), information only.
    bins = [(0, 32), (32, 64), (64, 128), (128, np.inf)]
    res["recall_by_hand_size"] = {}
    for tag in st.values:
        s, t = st.values[tag]["s_w"], res["thresholds"][tag]["t_recall"]["t"]
        rows = {}
        for lo, hi in bins:
            m = test & (lh == 1) & (h.hand_long >= lo) & (h.hand_long < hi)
            rows[f"{lo}-{hi}"] = {"n": int(m.sum()), "G_H": float(st.gh[m].mean()) if m.any() else None,
                                  "rtmw": float((s[m] > t).mean()) if m.any() else None}
        res["recall_by_hand_size"][tag] = rows

    # Verdicts S1 to S6 for each size.
    gh_test = res["holistic_gate"]["test_common"]
    verdicts = {}
    for size in SIZES:
        tag32, tag16 = f"{size}_fp32", f"{size}_fp16"
        r = res["auc"][tag32]
        s1 = r["d(s_w-b_w)|Lh"]["ci"][0] >= -0.02
        tr = res["thresholds"][tag32]["t_recall"]["test_common"]
        s2 = abs(tr["recall"] - gh_test["recall"]) <= 0.02 and tr["false_open"] <= gh_test["false_open"] + 0.02
        f16 = res["fp16"][size]
        s3_gate = f16["gate_change_share"] <= 0.01
        s3_auc = f16["auc_diff_Lh"] >= -0.005
        if not (s1 and s2):
            verdict = "not suitable"
        elif s3_gate and s3_auc:
            verdict = "suitable"
        elif s3_auc:
            verdict = "suitable with its own fp16 threshold"
        else:
            verdict = "suitable in fp32 only"
        ta = res["thresholds"][tag32]["t_agree"]["test_common"]
        verdicts[size] = {
            "S1": s1, "S1_ci": r["d(s_w-b_w)|Lh"]["ci"], "S2": s2, "S2_recall": tr["recall"],
            "S2_false_open": tr["false_open"], "S3_gate": s3_gate, "S3_auc": s3_auc,
            "S4_visibility_better": r["d(vis_w-s_w)|Lh"]["ci"][0] > 0,
            "S5_hand_root_better": r["d(s_r-s_w)|Lh"]["ci"][0] > 0.02,
            "S6_kappa": ta["kappa"], "S6_low": ta["kappa"] < 0.4, "verdict": verdict,
        }
    res["verdicts"] = verdicts
    res["family_verdict"] = "suitable" if all(v["S1"] and v["S2"] for v in verdicts.values()) else "not suitable"
    res["S4_value_384"] = {s: ("visibility" if verdicts[s]["S4_visibility_better"] else "score") for s in ("l-384", "x-384")}

    # S7: visibility for all sizes or none.
    pooled_s = np.concatenate([st.values[f"{s}_fp32"]["vis_w"][fit] for s in SIZES])
    pooled_lh = np.tile(lh[fit], len(SIZES))
    pooled_gh = np.tile(st.gh[fit], len(SIZES))
    t_vis = fit_thresholds(pooled_s, pooled_lh, pooled_gh)["t_recall"]
    all_v0 = float(np.mean(h.wrist_v == 0))
    s7 = {"t_vis_pooled": t_vis, "all_wrists_v0_share": all_v0, "sizes": {}}
    for size in SIZES:
        a, b = st.values[f"{size}_fp32"], st.values[f"{size}_fp16"]
        r = res["auc"][f"{size}_fp32"]
        rank = r["d(vis_w-s_w)|Lh"]["ci"][0] >= -0.02 and r["d(vis_w-s_w)|Lv"]["ci"][0] >= -0.02
        g = gate_stats(a["vis_w"][test] > t_vis, lh[test], st.gh[test])
        one = abs(g["recall"] - gh_test["recall"]) <= 0.02 and g["false_open"] <= gh_test["false_open"] + 0.02
        sat_mask = a["vis_w"] >= 0.995
        sat_share = float(np.mean(h.wrist_v[sat_mask] == 0)) if sat_mask.any() else float("nan")
        sat = not sat_mask.any() or sat_share <= all_v0 + 0.05
        change = float(np.mean((a["vis_w"] > t_vis) != (b["vis_w"] > t_vis)))
        auc16 = auc(b["vis_w"][common], lh[common]) - auc(a["vis_w"][common], lh[common])
        fp16_ok = change <= 0.01 and auc16 >= -0.005
        s7["sizes"][size] = {"ranking": rank, "ranking_ci_Lh": r["d(vis_w-s_w)|Lh"]["ci"],
                             "ranking_ci_Lv": r["d(vis_w-s_w)|Lv"]["ci"], "one_threshold": one,
                             "one_threshold_test": g, "saturated_wrists": int(sat_mask.sum()),
                             "saturated_v0_share": sat_share, "no_saturation": sat,
                             "fp16_gate_change_share": change, "fp16_auc_diff": auc16, "fp16": fp16_ok,
                             "pass": rank and one and sat and fp16_ok}
    s7["verdict"] = "enable for all sizes" if all(v["pass"] for v in s7["sizes"].values()) else "drop for all sizes"
    res["S7"] = s7

    # The crop control (study plan 3.2): the crop against the full image, single-person images.
    bp = np.load(args.blazepose)
    if "full_ann_ids" in bp.files:
        index = {int(a): i for i, a in enumerate(bp["ann_ids"])}
        rows = np.array([index[int(a)] for a in bp["full_ann_ids"]])
        both = bp["matched"][rows] & bp["full_matched"]
        wrists = [BLAZEPOSE_WRIST["left"], BLAZEPOSE_WRIST["right"]]
        crop = bp["landmarks"][rows][both][:, wrists, 2].reshape(-1)
        whole = bp["full_landmarks"][both][:, wrists, 2].reshape(-1)
        rank = lambda x: np.argsort(np.argsort(x))  # noqa: E731
        res["crop_control"] = {
            "persons": int(len(rows)), "crop_matched": int(bp["matched"][rows].sum()),
            "full_matched": int(bp["full_matched"].sum()), "both_matched": int(both.sum()),
            "gate_agreement": float(np.mean((crop > HOLISTIC_GATE) == (whole > HOLISTIC_GATE))),
            "spearman": float(np.corrcoef(rank(crop), rank(whole))[0, 1]),
        }

    if args.handedness:
        res["handedness"] = json.loads(args.handedness.read_text(encoding="utf-8"))

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    (args.out / "tables.md").write_text(tables(res), encoding="utf-8")
    print(tables(res))


def tables(res: dict) -> str:
    f3 = lambda x: f"{x:.3f}"  # noqa: E731
    ci = lambda c: f"[{c[0]:.3f}, {c[1]:.3f}]"  # noqa: E731
    lines = ["# RTMW wrist gate: tables", "", "## Counts", ""]
    lines += [f"- {k}: {v}" for k, v in res["counts"].items()]
    lines += ["", "## Crop check (median body point error over the box long side, fp32)", ""]
    lines += [f"- {k}: {v:.4f}" for k, v in res["crop_check"].items()]
    g = res["holistic_gate"]
    lines += ["", "## Holistic gate G_H = b_w > 0.1", "", "| set | open | recall Lh | false open |", "|---|---|---|---|"]
    lines += [f"| {k} | {f3(v['open_share'])} | {f3(v['recall'])} | {f3(v['false_open'])} |" for k, v in g.items()]
    lines += ["", "b_w AUC (common set): " + ", ".join(f"{k} {f3(v['auc'])} {ci(v['ci'])}" for k, v in res["auc_b_w"].items())]
    lines += ["", "## AUC against Lh (common set)", "",
              "| model | s_w | s_r | s_h | vis_w | s_w - b_w | vis_w - s_w | s_r - s_w |", "|---|---|---|---|---|---|---|---|"]
    for tag, r in res["auc"].items():
        lines.append(f"| {tag} | {f3(r['s_w|Lh|common']['auc'])} {ci(r['s_w|Lh|common']['ci'])} | {f3(r['s_r|Lh|common']['auc'])} | "
                     f"{f3(r['s_h|Lh|common']['auc'])} | {f3(r['vis_w|Lh|common']['auc'])} | "
                     f"{f3(r['d(s_w-b_w)|Lh']['diff'])} {ci(r['d(s_w-b_w)|Lh']['ci'])} | "
                     f"{f3(r['d(vis_w-s_w)|Lh']['diff'])} {ci(r['d(vis_w-s_w)|Lh']['ci'])} | "
                     f"{f3(r['d(s_r-s_w)|Lh']['diff'])} {ci(r['d(s_r-s_w)|Lh']['ci'])} |")
    lines += ["", "## AUC of s_w against Lv and Ll", "", "| model | Lv common | Ll common | Lh all | Lv all | Ll all |", "|---|---|---|---|---|---|"]
    for tag, r in res["auc"].items():
        lines.append(f"| {tag} | {f3(r['s_w|Lv|common']['auc'])} | {f3(r['s_w|Ll|common']['auc'])} | "
                     f"{f3(r['s_w|Lh|all']['auc'])} | {f3(r['s_w|Lv|all']['auc'])} | {f3(r['s_w|Ll|all']['auc'])} |")
    lines += ["", "## Thresholds (fit split) and test-split gate (common set)", "",
              "| model | key | t | t 95 % | recall | false open | agreement | kappa |", "|---|---|---|---|---|---|---|---|"]
    for tag, rows in res["thresholds"].items():
        for key, r in rows.items():
            t = r["test_common"]
            lines.append(f"| {tag} | {key} | {r['t']:.4f} | {ci(r['ci'])} | {f3(t['recall'])} | {f3(t['false_open'])} | "
                         f"{f3(t['agreement'])} | {f3(t['kappa'])} |")
    lines += ["", "## fp16 against fp32 (s_w)", "", "| size | max | p99 | gate change | fp16 t_recall | fp32 t_recall 95 % | AUC diff |",
              "|---|---|---|---|---|---|---|"]
    for size, r in res["fp16"].items():
        lines.append(f"| {size} | {r['max_abs']:.4f} | {r['p99_abs']:.4f} | {r['gate_change_share']:.4f} | "
                     f"{r['t_recall_fp16']:.4f} | {ci(r['t_recall_fp32_ci'])} | {r['auc_diff_Lh']:.4f} |")
    lines += ["", "## Verdicts", "", "| size | S1 | S2 | S3 gate | S3 AUC | S4 vis better | S5 root better | S6 kappa | verdict |",
              "|---|---|---|---|---|---|---|---|---|"]
    for size, v in res["verdicts"].items():
        lines.append(f"| {size} | {v['S1']} | {v['S2']} | {v['S3_gate']} | {v['S3_auc']} | {v['S4_visibility_better']} | "
                     f"{v['S5_hand_root_better']} | {v['S6_kappa']:.3f} | {v['verdict']} |")
    lines += ["", f"Family verdict: {res['family_verdict']}. S4 value for 384x288: {res['S4_value_384']}."]
    s7 = res["S7"]
    lines += ["", f"## S7 (visibility for all sizes): {s7['verdict']}", "",
              f"Pooled visibility t_recall {s7['t_vis_pooled']:.4f}; share of v = 0 among all wrists {s7['all_wrists_v0_share']:.3f}.", "",
              "| size | ranking (Lh, Lv 95 %) | one threshold (recall, false open) | saturated n, v0 share | fp16 change, AUC diff | pass |",
              "|---|---|---|---|---|---|"]
    for size, v in s7["sizes"].items():
        lines.append(f"| {size} | {v['ranking']} {ci(v['ranking_ci_Lh'])} {ci(v['ranking_ci_Lv'])} | {v['one_threshold']} "
                     f"({f3(v['one_threshold_test']['recall'])}, {f3(v['one_threshold_test']['false_open'])}) | "
                     f"{v['no_saturation']} ({v['saturated_wrists']}, {f3(v['saturated_v0_share'])}) | "
                     f"{v['fp16']} ({v['fp16_gate_change_share']:.4f}, {v['fp16_auc_diff']:.4f}) | {v['pass']} |")
    lines += ["", "## Recall on valid hands by hand-box long side (test, common set, t_recall)", ""]
    for tag, rows in res["recall_by_hand_size"].items():
        if tag.endswith("fp32"):
            lines.append(f"- {tag}: " + "; ".join(f"{k} n={r['n']} G_H={r['G_H'] if r['G_H'] is None else f3(r['G_H'])} "
                                                  f"RTMW={r['rtmw'] if r['rtmw'] is None else f3(r['rtmw'])}" for k, r in rows.items()))
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=("parity", "full"))
    parser.add_argument("--subset", type=Path, required=True)
    parser.add_argument("--rtmw", type=Path, nargs="+", required=True)
    parser.add_argument("--rtmw-other", type=Path)
    parser.add_argument("--blazepose", type=Path, required=True)
    parser.add_argument("--handedness", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    parity(args) if args.mode == "parity" else full(args)


if __name__ == "__main__":
    main()
