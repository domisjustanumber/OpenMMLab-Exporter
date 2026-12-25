"""The two fp16 checks before the hand-over (skellyspecs ADR-D5SZ and ADR-2GS8), for the published b3 files.

    PYTHONPATH=. uv run python decisions/scripts/fp16_handover_check.py overflow <family> <export root> <coco folder> [<size> ...]
    PYTHONPATH=. uv run python decisions/scripts/fp16_handover_check.py compare <family> <export root> <coco folder> <eps> <count> [<size> ...]

``overflow`` runs the fp32 file on the CPU EP, with the graph optimization off, on the inputs of the
parity items. It gives the largest value of each tensor that is float16 in the fp16 file. The limit is 32752.
``compare`` runs both files on each GPU EP of the comma list ``<eps>``, on the parity items and
``<count>`` COCO val2017 persons or images. It compares the raw values and the decoded values in
model-input pixels. It has no limit. Each prints JSON lines.
"""

import importlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import parity_reference as p
import skellytracker
import yaml
from fp16_gpu_check import run, samples
from onnx import TensorProto, shape_inference
from skellytracker.core.detectors.processing.post.keypoint_score_map import map_scores
from skellytracker.core.detectors.processing.post.object_selection_nms import decode_nms
from skellytracker.core.detectors.processing.pre.preprocess import preprocess_image
from skellytracker.core.detectors.processing.pre.resize_affine_crop import roi_from_box
from skellytracker.core.model_spec.loader import load_sidecar

from openmmlab_exporter.families import package_name

LIMIT = 65504 / 2
KEYPOINT_THRESHOLD, RAW_ROWS = 0.4, 0.3


def twins(full: onnx.ModelProto, half: onnx.ModelProto) -> dict[str, str | None]:
    """The fp32 tensor of each float16 tensor of the fp16 file, or None."""
    def names(graph):
        return {o for n in graph.node for o in n.output} | {i.name for i in [*graph.initializer, *graph.input]}

    typed = shape_inference.infer_shapes(half).graph
    checked = [v.name for v in [*typed.value_info, *typed.output] if v.type.tensor_type.elem_type == TensorProto.FLOAT16]
    checked += [i.name for i in half.graph.initializer if i.data_type == TensorProto.FLOAT16]
    known, casts = names(full.graph), [n for n in half.graph.node if n.op_type == "Cast"]
    read = {n.output[0]: n.input[0] for n in casts}
    written = {n.input[0]: n.output[0] for n in casts}

    def twin(name):
        if name in known:
            return name
        return next((t for t in (read.get(name), written.get(name)) if t in known), None)

    return {name: twin(name) for name in checked}


def largest(model: onnx.ModelProto, tensors: np.ndarray, wanted: set[str]) -> dict[str, float]:
    """The largest absolute value of each wanted tensor over all inputs."""
    top = {i.name: float(np.abs(onnx.numpy_helper.to_array(i)).max(initial=0)) for i in model.graph.initializer if i.name in wanted}
    feed = model.graph.input[0].name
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
    for i in range(0, len(tensors), 3):
        batch = tensors[np.arange(i, i + 3) % len(tensors)]
        for name, value in zip(outputs, session.run(outputs, {feed: batch})):
            top[name] = max(top.get(name, 0.0), float(np.abs(value).max(initial=0)))
    return top


def spread(difference: np.ndarray) -> dict:
    d = np.abs(np.asarray(difference, dtype=np.float64))
    return {"largest": float(d.max(initial=0)), "median": float(np.median(d)), "mean": float(d.mean())}


def compare_keypoints(sidecar, size: str, full: dict, half: dict, shape) -> dict:
    schemas = Path(skellytracker.__file__).parent / "core/model_zoo/landmark_schemas"
    schema = yaml.safe_load((schemas / f"{sidecar.keypoint.landmark_schema}.yaml").read_text(encoding="utf-8"))
    group = {point if isinstance(point, str) else point["name"]: g["name"] for g in schema.get("groups", []) for point in g["points"]}
    groups = [group.get(name) for name in sidecar.keypoint.point_names]
    raw = [np.minimum(o["simcc_x"].max(2), o["simcc_y"].max(2)) for o in (full, half)]
    score = [map_scores(r, sidecar.sizes[size].score_map, groups) for r in raw]
    # Each of the two families has 2 bins for each pixel (the x length of the output is 2 x the input width).
    assert full["simcc_x"].shape[2] == 2 * shape[1] and full["simcc_y"].shape[2] == 2 * shape[0]
    at = [np.stack([o["simcc_x"].argmax(2), o["simcc_y"].argmax(2)], -1) / 2 for o in (full, half)]
    move, seen = np.hypot(*np.moveaxis(at[0] - at[1], -1, 0)), score[0] >= KEYPOINT_THRESHOLD
    distance = max(0.01 * float(np.hypot(*shape)), 1.0)
    return {"raw_simcc": spread(np.concatenate([(full[n] - half[n]).ravel() for n in ("simcc_x", "simcc_y")])),
            "confidence": spread(score[1] - score[0]), "position_px": spread(move[seen]), "points": int(seen.sum()),
            "points_beyond_distance": int((move[seen] > distance).sum()), "distance_px": distance}


def compare_rows(sidecar, full: dict, half: dict, geometries) -> dict:
    decode = sidecar.object.decode
    raw_rows = full["scores"] >= RAW_ROWS

    def rows(out, i):
        g = geometries[i]
        kept = decode_nms(out["boxes"][i], out["scores"][i], None, decode, sidecar.object.classes, g.input_size, g, None)["rows"]
        return out["boxes"][i][kept].astype(np.float64), out["scores"][i][kept].astype(np.float64)

    score, move, iou, single = [], [], [], 0
    for i in range(len(geometries)):
        (box_a, score_a), (box_b, score_b) = rows(full, i), rows(half, i)
        pairs = sorted(((p.iou(a, b), j, k) for j, a in enumerate(box_a) for k, b in enumerate(box_b)), reverse=True)
        used_a, used_b = set(), set()
        for overlap, j, k in pairs:
            if overlap > 0 and j not in used_a and k not in used_b:
                used_a.add(j), used_b.add(k)
                score.append(score_b[k] - score_a[j]), move.append(np.abs(box_a[j] - box_b[k]).max()), iou.append(overlap)
        single += len(box_a) + len(box_b) - len(used_a) - len(used_b)
    return {"raw_boxes_px": spread((full["boxes"] - half["boxes"])[raw_rows]), "raw_scores": spread(full["scores"] - half["scores"]),
            "row_score": spread(score), "box_px": spread(move), "smallest_iou": float(min(iou)), "rows": len(iou), "rows_of_one_side": single}


def main(mode: str, family: str, root: Path, coco: Path, *rest: str) -> None:
    adapter = importlib.import_module(package_name(family))
    sidecar = load_sidecar(root / adapter.FOLDER / f"{family}.yaml", root, root)
    images, by_key, _ = p.frames(coco)
    top_down = sidecar.keypoint is not None
    items = [(by_key[i.key], roi_from_box(box)) for i in images for _, box in i.persons] if top_down else [(f, None) for f in by_key.values()]
    if mode == "compare":
        eps, count, *sizes = rest
        items += [(cv2.imread(path), box and roi_from_box(box)) for path, box in samples(coco, int(count), top_down)]
        items = items[: len(items) // 3 * 3]
    else:
        sizes = rest
    for size in sizes or adapter.SIZES:
        made = [preprocess_image(frame, sidecar, size, "fp32", roi) for frame, roi in items]
        tensors = np.stack([t for t, _ in made])
        files = [root / adapter.FOLDER / f"{family}-{size}_b3_{precision}.onnx" for precision in ("fp32", "fp16")]
        if mode == "overflow":
            full, half = (onnx.load(f) for f in files)
            pairs = twins(full, half)
            top = largest(full, tensors, {t for t in pairs.values() if t})
            name = max((t for t in pairs.values() if t), key=top.get)
            print(json.dumps({"size": size, "items": len(items), "checked": len(pairs), "no_twin": [n for n, t in pairs.items() if t is None],
                              "largest": round(top[name], 1), "tensor": name, "passes": top[name] <= LIMIT}), flush=True)
            continue
        for ep in eps.split(","):
            (a, _), (b, cpu_nodes) = (run(f, ep, tensors) for f in files)
            found = compare_keypoints(sidecar, size, a, b, tensors.shape[2:]) if top_down else compare_rows(sidecar, a, b, [g for _, g in made])
            print(json.dumps({"size": size, "ep": ep, "items": len(items), "fp16_cpu_nodes": cpu_nodes, **found}), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]), *sys.argv[5:])
