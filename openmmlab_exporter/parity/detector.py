"""The parity of an object detector that ends in an NMS on the host: mmdet ``model.predict`` against the package."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from openmmlab_exporter.host import HostModel, pair_rows
from openmmlab_exporter.parity.common import Comparison, finite, upstream

RAW_LIMIT = {"fp32": {"boxes": 0.05, "scores": 0.0001}, "fp16": {"boxes": 1.0, "scores": 0.002}}
TOP_ROWS, MORE_ROWS = 100, 200  # the raw rows of an image in the reference file: the best ones, and a random choice of the others


@dataclass
class State:
    """One size: the package input of each frame, the upstream arrays, and the ONNX outputs on the upstream tensors."""

    keys: list[str]
    tensors: np.ndarray
    geometries: list
    up: dict[str, np.ndarray]
    exported: dict[str, dict[str, np.ndarray]]


def prepare(model: HostModel, size: str, images, frames: dict, work: Path) -> State:
    keys = list(frames)
    items = [{"key": k, "frame": k} for k in keys]
    up = upstream("detector", model, size, items, work)
    theirs = np.stack([up[f"{k}/tensor"] for k in keys])
    exported = {p: model.run(size, p, "cpu", theirs)[0] for p in ("fp32", "fp16")}
    np.savez(work / size / "onnx.npz", **{f"{p}/{k}/{n}": v[i] for p, out in exported.items() for n, v in out.items() for i, k in enumerate(keys)})
    upstream("decode", model, size, items, work)
    tensors, geometries = model.preprocess(size, [(frames[k], None) for k in keys])
    return State(keys, tensors, geometries, up | dict(np.load(work / size / "decoded.npz")), exported)


def differences(ours: tuple, theirs: tuple) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """``(boxes, scores)`` of each side. The absolute box and score differences of the pairs, and the scores of the rows with no pair."""
    pairs = pair_rows(theirs[0], ours[0])
    b, a = ([p[i] for p in pairs] for i in (0, 1))
    alone = [*np.delete(theirs[1], b), *np.delete(ours[1], a)]
    return np.abs(ours[0][a] - theirs[0][b]), np.abs(ours[1][a].astype(np.float64) - theirs[1][b].astype(np.float64)), [float(s) for s in alone]


def export_error(model: HostModel, precision: str, state: State, upstream_rows: dict) -> tuple[dict[str, float], dict[str, float]]:
    """The ONNX file against the upstream model, on the upstream tensors.

    The first result is the largest raw difference of each output, over the candidates of the NMS. The second is the largest
    difference of the final rows, in model-input pixels: the upstream decode of the ONNX outputs against the upstream finals.
    """
    decode, up = model.sidecar.object.decode, state.up
    raw_error, limit = {"boxes": 0.0, "scores": 0.0}, {"box": 0.0, "score": 0.0}
    for i, (k, geometry) in enumerate(zip(state.keys, state.geometries, strict=True)):
        candidate = up[f"{k}/raw_scores"] > decode.nms.score_threshold
        for name in raw_error:
            gap = np.abs(state.exported[precision][name][i] - up[f"{k}/raw_{name}"])
            raw_error[name] = float(np.maximum(raw_error[name], gap[candidate].max(initial=0)))  # max() of Python drops a NaN
        boxes, scores, _ = differences(final_rows(up, f"{precision}/{k}", decode.min_score), upstream_rows[k])
        to_model = np.array([geometry.values["n_w"] / geometry.src_w, geometry.values["n_h"] / geometry.src_h] * 2)
        limit = {"box": float(np.maximum(limit["box"], (boxes * to_model).max(initial=0))), "score": float(np.maximum(limit["score"], scores.max(initial=0)))}
    return raw_error, limit


def final_rows(up: dict[str, np.ndarray], prefix: str, min_score: float, label: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The upstream rows above ``min_score``. The other labels of the upstream model are not in the export."""
    keep = up[f"{prefix}/final_scores"] > np.float32(min_score)
    if label:
        keep &= up[label] == 0
    return up[f"{prefix}/final_boxes"][keep], up[f"{prefix}/final_scores"][keep]


def compare(model: HostModel, size: str, precision: str, state: State, frames: dict, rng) -> Comparison:
    decode, up, keys = model.sidecar.object.decode, state.up, state.keys
    upstream_rows = {k: final_rows(up, k, decode.min_score, f"{k}/final_labels") for k in keys}
    raw_error, limit = export_error(model, precision, state, upstream_rows)
    # ``limit`` grows with the export error, so it cannot find a wrong export. The fixed raw limit does, for the fp32 file.
    # checks.fp16 compares the fp16 file with the fp32 file.
    exact = precision == "fp16" or all(raw_error[name] <= RAW_LIMIT[precision][name] for name in raw_error)

    raw, _ = model.run(size, precision, "cpu", state.tensors)
    detector = model.detector(size, precision, "cpu")
    all_finite = finite(raw, state.exported[precision], up)
    arrays, report, passed = {}, {}, all_finite and exact
    for i, (k, tensor, geometry) in enumerate(zip(keys, state.tensors, state.geometries, strict=True)):
        order = np.argsort(-raw["scores"][i], kind="stable")
        rest = order[TOP_ROWS:]
        if len(rest) > MORE_ROWS:
            rest = np.sort(rng.choice(rest, size=MORE_ROWS, replace=False))
        rows = np.concatenate([order[:TOP_ROWS], rest]).astype(np.int32)
        boxes, scores = upstream_rows[k]
        arrays |= {f"{k}__raw_rows": rows, f"{k}__raw_boxes": raw["boxes"][i][rows], f"{k}__raw_scores": raw["scores"][i][rows],
                   f"{k}__final_boxes": boxes.astype(np.float32), f"{k}__final_scores": scores.astype(np.float32),
                   f"{k}__final_classes": np.zeros(len(boxes), np.int32)}
        found = detector.detect([frames[k]])[0]
        box_gap, score_gap, alone = differences((found.boxes, found.scores), (boxes, scores))
        box_tolerance = limit["box"] * max(geometry.src_w / geometry.values["n_w"], geometry.src_h / geometry.values["n_h"])
        # A row of one side only is correct when the export error can move its score over a threshold.
        near = all(min(abs(s - decode.min_score), abs(s - decode.nms.score_threshold)) <= limit["score"] for s in alone)
        preprocess = float(np.abs(tensor - up[f"{k}/tensor"]).max())
        ok = preprocess == 0 and box_gap.max(initial=0) <= box_tolerance and score_gap.max(initial=0) <= limit["score"] and near
        passed &= bool(ok)
        report[k] = {"passed": bool(ok), "preprocess_max_abs": preprocess, "rows_upstream": len(boxes), "rows_package": len(found.boxes),
                     "max_box_diff_src_px": float(box_gap.max(initial=0)), "box_tolerance_src_px": box_tolerance,
                     "max_score_diff": float(score_gap.max(initial=0)), "unpaired_scores": alone}
    detector.close()
    return Comparison(arrays, RAW_LIMIT[precision], limit, passed, {"finite": all_finite, "raw_export_error": raw_error, "images": report})
