"""The checks of the fp16 files and of the fp32 files on a GPU before the hand-over, for the published files of one family.

    uv run python -m openmmlab_exporter.checks.fp16 overflow <family> <export root> <coco folder> [<size> ...]
    uv run python -m openmmlab_exporter.checks.fp16 gpu <family> <export root> <coco folder> <eps> <count> [<size> ...]
    uv run python -m openmmlab_exporter.checks.fp16 fp32 <family> <export root> <coco folder> <eps> <count> [<size> ...]

``overflow`` (skellyspecs ADR-D5SZ) runs the fp32 file on the CPU EP, with the graph optimization off, on
the parity items. It gives the largest value of each tensor that is float16 in the fp16 file. The limit is
half of the largest fp16 value. The CPU EP computes fp16 nodes in fp32, so it hides an overflow of the
fp16 file itself.

``gpu`` runs both files on each EP of the comma list ``<eps>``, on the parity items and ``<count>`` COCO
val2017 persons or images. It has two limits. In the comparison (skellyspecs ADR-V59Y), the decode is that
of the package, in model-input pixels, before the unprojection. The mean difference of each kind of score
is 0.05 or smaller, and at most 10% of the detections and at most 10% of the keypoints fail. For the lost
inputs (skellyspecs ADR-A1C0), the count is 0. An input is lost when each fp32 value on the CPU EP is finite
for it, and the fp16 file on the EP gives a value that is not finite.

``fp32`` is the same comparison for the fp32 file on each EP, against the same file on the CPU EP (skellyspecs
ADR-JVH3). The limits are the same. Each batch must hold different inputs, because a fault can be in the later
slots only. Choose ``<count>`` so that the number of inputs is a multiple of the batch size.

Each command prints one JSON line for each size (and EP). It exits with 1 when a file does not pass.
"""

from __future__ import annotations

import json
import sys
from functools import cache
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, shape_inference
from skellytracker.core.detectors.processing.post.keypoint_decode_simcc import decode_simcc
from skellytracker.core.detectors.processing.post.keypoint_score_map import map_scores
from skellytracker.core.detectors.processing.post.object_selection_nms import decode_nms
from skellytracker.core.detectors.processing.pre.resize_affine_crop import roi_from_box

from openmmlab_exporter.host import HostModel, pair_rows
from openmmlab_exporter.parity.common import parity_frames

OVERFLOW_LIMIT = 65504 / 2
MEAN_LIMIT, SHARE_LIMIT = 0.05, 0.10


def parity_items(coco: Path, top_down: bool) -> list[tuple]:
    """The ``(frame, roi)`` items of the parity run."""
    images, frames, _ = parity_frames(coco)
    if top_down:
        return [(frames[i.key], roi_from_box(box)) for i in images for _, box in i.persons]
    return [(frame, None) for frame in frames.values()]


def coco_items(coco: Path, count: int, top_down: bool) -> list[tuple]:
    """A fixed random choice of ``count`` labelled persons, or of images with a labelled person."""
    found = json.loads((coco / "annotations/person_keypoints_val2017.json").read_text(encoding="utf-8"))["annotations"]
    found = [a for a in found if a["num_keypoints"] > 0 and not a["iscrowd"]]
    if not top_down:
        found = list({a["image_id"]: a for a in found}.values())
    items = []
    for i in np.random.default_rng(1).permutation(len(found))[:count]:
        x, y, w, h = found[i]["bbox"]
        frame = cv2.imread(str(coco / "images/val2017" / f"{found[i]['image_id']:012d}.jpg"))
        items.append((frame, roi_from_box((x, y, x + w, y + h)) if top_down else None))
    return items


def twins(full: onnx.ModelProto, half: onnx.ModelProto) -> dict[str, str | None]:
    """The fp32 tensor of each float16 tensor of the fp16 file, or None."""
    typed = shape_inference.infer_shapes(half).graph
    checked = [v.name for v in [*typed.value_info, *typed.output] if v.type.tensor_type.elem_type == TensorProto.FLOAT16]
    checked += [i.name for i in half.graph.initializer if i.data_type == TensorProto.FLOAT16]
    known = {o for n in full.graph.node for o in n.output} | {i.name for i in [*full.graph.initializer, *full.graph.input]}
    casts = [n for n in half.graph.node if n.op_type == "Cast"]
    read = {n.output[0]: n.input[0] for n in casts}
    written = {n.input[0]: n.output[0] for n in casts}
    return {name: next((t for t in (name, read.get(name), written.get(name)) if t in known), None) for name in checked}


def largest(model: onnx.ModelProto, tensors: np.ndarray, wanted: set[str]) -> dict[str, float]:
    """The largest absolute value of each wanted tensor over all inputs."""
    top = {i.name: float(np.abs(onnx.numpy_helper.to_array(i)).max(initial=0)) for i in model.graph.initializer if i.name in wanted}
    feed, batch = model.graph.input[0].name, model.graph.input[0].type.tensor_type.shape.dim[0].dim_value
    if feed in wanted:
        top[feed] = float(np.abs(tensors).max())
    probe, have = onnx.ModelProto(), {o.name for o in model.graph.output}
    probe.CopyFrom(model)
    probe.graph.output.extend(onnx.helper.make_empty_tensor_value_info(o) for o in sorted(wanted - have - set(top)))
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.log_severity_level = 4
    session = ort.InferenceSession(probe.SerializeToString(), options, providers=["CPUExecutionProvider"])
    outputs = [o.name for o in session.get_outputs() if o.name in wanted]
    for i in range(0, len(tensors), batch):
        part = tensors[np.arange(i, i + batch) % len(tensors)]
        for name, value in zip(outputs, session.run(outputs, {feed: part}), strict=True):
            top[name] = float(np.maximum(top.get(name, 0.0), np.abs(value).max(initial=0)))  # max() of Python drops a NaN
    return top


def overflow(model: HostModel, size: str, tensors: np.ndarray) -> dict:
    full, half = (onnx.load(model.file(size, precision)) for precision in ("fp32", "fp16"))
    pairs = twins(full, half)
    top = largest(full, tensors, {t for t in pairs.values() if t})
    name = max(top, key=lambda t: np.nan_to_num(top[t], nan=np.inf))
    no_twin = [n for n, t in pairs.items() if t is None]
    return {"checked": len(pairs), "no_twin": no_twin, "largest": round(top[name], 1), "tensor": name, "passes": top[name] <= OVERFLOW_LIMIT}


def not_finite(out: dict[str, np.ndarray]) -> np.ndarray:
    """One flag for each input: a value of an output is NaN or infinite."""
    return ~np.logical_and.reduce([np.isfinite(v).reshape(len(v), -1).all(1) for v in out.values()])


def lost(half: dict, reference) -> tuple[int, int]:
    """(inputs with an fp16 value that is not finite, lost inputs). ``reference()`` runs the fp32 file, only when it is necessary."""
    bad = not_finite(half)
    return int(bad.sum()), int((bad & ~not_finite(reference())).sum()) if bad.any() else 0


def verdict(pairs: int, score_means: dict[str, float], shares: dict[str, tuple[int, int]]) -> bool:
    """``shares`` holds (failed, positions). A share with no position passes. A file with no pair fails."""
    return pairs > 0 and all(m <= MEAN_LIMIT for m in score_means.values()) and all(f <= SHARE_LIMIT * n for f, n in shares.values())


def keypoint_failures(full: np.ndarray, half: np.ndarray, distance: float) -> tuple[int, int]:
    """(failed, positions). A point that is not finite in the two results is not a position."""
    given = [np.isfinite(v).all(-1) for v in (full, half)]
    far = np.hypot(*np.moveaxis(np.where((given[0] & given[1])[..., None], full - half, 0.0), -1, 0)) > distance
    return int(((given[0] != given[1]) | far).sum()), int((given[0] | given[1]).sum())


def row_failures(full: tuple, half: tuple) -> tuple[list[float], int, int]:
    """One input of a one-class detector: the score differences of the pairs, the failed pairs, the rows of one side."""
    (box_a, score_a), (box_b, score_b) = full, half
    pairs = pair_rows(box_a, box_b)
    failed = sum(bool(overlap < 0.9 and np.abs(box_a[j] - box_b[k]).max() > 1.0) for j, k, overlap in pairs)
    return [abs(float(score_a[j]) - float(score_b[k])) for j, k, _ in pairs], failed, len(box_a) + len(box_b) - 2 * len(pairs)


def compare_keypoints(model: HostModel, size: str, full: dict, half: dict, shape) -> dict:
    """Each crop is a pair: the models have no crop score."""
    points, scores = [], []
    for out in (full, half):
        decoded = decode_simcc(out["simcc_x"], out["simcc_y"], shape)
        missing = ~(decoded["scores"] > 0)
        points.append(np.where(missing[..., None], np.nan, decoded["keypoints"]))
        scores.append(map_scores(np.where(missing, 0, decoded["scores"]), model.sidecar.sizes[size].score_map, model.sidecar.point_groups))
    crops = len(points[0])
    return {"pairs": crops, "one_side": 0, "score_means": {"keypoint": float(np.abs(scores[0].astype(np.float64) - scores[1]).mean())},
            "shares": {"detections": (0, crops), "keypoints": keypoint_failures(*points, max(1.0, 0.01 * float(np.hypot(*shape))))}}


def compare_rows(model: HostModel, full: dict, half: dict, shape) -> dict:
    decode, classes = model.sidecar.object.decode, model.sidecar.object.classes
    found = [[decode_nms(o["boxes"][i], o["scores"][i], None, decode, classes, shape, None) for i in range(len(o["boxes"]))] for o in (full, half)]
    results = [row_failures(*((r["boxes"], r["scores"]) for r in both)) for both in zip(*found, strict=True)]
    scores = [s for r in results for s in r[0]]
    failed, single = (sum(r[i] for r in results) for i in (1, 2))
    return {"pairs": len(scores), "one_side": single, "score_means": {"row": float(np.mean(scores)) if scores else float("nan")},
            "shares": {"detections": (failed + single, len(scores) + single), "keypoints": (0, 0)}}


def gpu(model: HostModel, size: str, tensors: np.ndarray, ep: str, precision: str, on_cpu) -> dict:
    """``on_cpu()`` gives the outputs of the fp32 file on the CPU EP."""
    full = on_cpu() if precision == "fp32" else model.run(size, "fp32", ep, tensors)[0]
    half, cpu_nodes = model.run(size, precision, ep, tensors)
    shape = tensors.shape[2:]
    found = compare_keypoints(model, size, full, half, shape) if model.top_down else compare_rows(model, full, half, shape)
    bad, lost_inputs = lost(half, on_cpu)
    passes = verdict(found["pairs"], found["score_means"], found["shares"]) and lost_inputs == 0
    return {"cpu_nodes": cpu_nodes, **found, "not_finite": bad, "lost": lost_inputs, "passes": passes}


def main(mode: str, family: str, root: str, coco: str, *rest: str) -> bool:
    model = HostModel(Path(root), family)
    items, eps, batch = parity_items(Path(coco), model.top_down), "", model.sidecar.batching.batch
    if mode != "overflow":
        eps, count, *rest = rest
        items += coco_items(Path(coco), int(count), model.top_down)
    if mode == "fp32" and len(items) % batch:
        sys.exit(f"{len(items)} inputs do not fill each batch of {batch}. Choose another count.")
    passed = True
    for size in rest or model.adapter.SIZES:
        tensors, _ = model.preprocess(size, items)
        if mode == "fp32" and any(np.array_equal(a, b) for i in range(0, len(tensors), batch) for a, b in combinations(tensors[i:i + batch], 2)):
            sys.exit(f"{size}: a batch has two equal inputs.")
        on_cpu = cache(lambda size=size, tensors=tensors: model.run(size, "fp32", "cpu", tensors)[0])
        for ep in eps.split(","):
            found = gpu(model, size, tensors, ep, "fp32" if mode == "fp32" else "fp16", on_cpu) if ep else overflow(model, size, tensors)
            passed &= found["passes"]
            print(json.dumps({"size": size, **({"ep": ep} if ep else {}), "inputs": len(items), **found}), flush=True)
    return passed


if __name__ == "__main__":
    if sys.argv[1:2] not in (["overflow"], ["gpu"], ["fp32"]):
        sys.exit(__doc__)
    sys.exit(not main(*sys.argv[1:]))
