# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "mediapipe==1.1.1",
#   "tflite==2.18.0",
# ]
# ///
"""Check with the upstream MediaPipe library which physical hand the hand landmark label ``Right`` names.

This script uses ASD-STE100 Simplified Technical English.

OpenMMLab-Exporter 0041 measured the label with the exported ONNX hand chain (the crop code of
MediaPipe-Exporter and ``hand_landmark_full.onnx``). This script removes that exporter path. It runs
the upstream ``HandLandmarker`` of ``mediapipe`` 1.1.1 end to end: the upstream palm detector, the
upstream crop and the upstream TFLite runtime. No exporter code is in the path.

The script has two parts:

- ``models`` compares the hand landmark model of ``hand_landmarker.task`` with the hand landmark model
  of ``holistic_landmarker.task``: the constant tensors (name, shape, type and the SHA-256 of the
  data), the operator codes, the inputs and the outputs. The sidecar proposal describes the model of
  the holistic bundle. If the two models are equal, the ``HandLandmarker`` result applies to it.
- ``run`` runs ``HandLandmarker`` (IMAGE mode, ``num_hands=2``, the default confidence values) on each
  image as is and mirrored left to right (the control). With ``--bundle holistic`` it first builds a
  task file from the palm detector of ``hand_landmarker.task`` and the hand landmark model of
  ``holistic_landmarker.task`` (the exact file of the proposal), and uses it.

The images are those of OpenMMLab-Exporter 0041: the single-person val images (one annotation, not a
crowd) whose person has ``num_keypoints >= 12`` and at least one valid hand, at most 1000, the
largest persons first. The ground truth is the COCO-WholeBody hand root of each valid hand. The hand
root is the wrist point of the hand.

Rules, set before the first run (2026-10-25):

- ``q_right`` is the score of ``Right``: the top handedness score when the top category is
  ``Right``, else 1 minus that score.
- A detected hand matches the nearer GT hand root when the distance from its landmark 0 (the wrist)
  is ``< 0.5 *`` the long side of the box of its 21 landmarks, and the other root (when it exists) is
  ``> 2 *`` that distance. Other hands are ``unmatched``.
- The gate is the gate of OpenMMLab-Exporter 0041. ``share(q_right > 0.5 | GT right) -
  share(q_right > 0.5 | GT left)`` is ``>= 0.6`` in the images that are not mirrored and ``<= -0.6``
  in the mirrored control: then ``Right`` names the right hand of the person in an image that is not
  mirrored. The opposite signs (``<= -0.6``, then ``>= 0.6``) confirm the convention of the legacy
  MediaPipe documentation (``docs/solutions/hands.md``: the model assumes a mirrored input). Any
  other result is inconclusive.

Commands (from the OpenMMLab-Exporter root)::

    uv run --script notes/decisions/scripts/hand_handedness_upstream.py models --mpx <MediaPipe-Exporter> --out <dir>
    uv run --script notes/decisions/scripts/hand_handedness_upstream.py run --bundle hand \
        --subset <dir>/subset.json --coco-root <path>/coco_val2017 --mpx <MediaPipe-Exporter> --out <dir>
    uv run --script notes/decisions/scripts/hand_handedness_upstream.py run --bundle holistic \
        --subset <dir>/subset.json --coco-root <path>/coco_val2017 --mpx <MediaPipe-Exporter> --out <dir>

``subset.json`` is the output of ``rtmw_wrist_gate_data.py`` (OpenMMLab-Exporter 0041).

Decision entry: ``notes/decisions/0052-hand-handedness-upstream.md``.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import platform
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np

MAX_IMAGES = 1000
MIN_KEYPOINTS = 12
MATCH_FRACTION = 0.5
OTHER_FACTOR = 2.0
GATE = 0.6
HAND_TASK = "model_cache/assets/hand_landmarker.task"
HOLISTIC_TASK = "model_cache/assets/holistic_landmarker.task"
LANDMARK_FILE = "hand_landmarks_detector.tflite"
DETECTOR_FILE = "hand_detector.tflite"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_record(path: Path) -> dict:
    return {"path": path.name, "bytes": path.stat().st_size, "sha256": sha256(path.read_bytes())}


def member(task: Path, name: str) -> bytes:
    with zipfile.ZipFile(task) as z:
        return z.read(name)


# ------------------------------------------------------------------------------------------ models
def describe(data: bytes) -> dict:
    import tflite

    model = tflite.Model.GetRootAsModel(data, 0)
    graph = model.Subgraphs(0)
    consts = {}
    for i in range(graph.TensorsLength()):
        tensor = graph.Tensors(i)
        buffer = model.Buffers(tensor.Buffer())
        if buffer is None or buffer.DataLength() == 0:
            continue
        shape = [int(v) for v in tensor.ShapeAsNumpy()] if tensor.ShapeLength() else []
        consts[tensor.Name().decode()] = [shape, int(tensor.Type()), sha256(buffer.DataAsNumpy().tobytes())]
    ops = [int(model.OperatorCodes(graph.Operators(i).OpcodeIndex()).BuiltinCode())
           for i in range(graph.OperatorsLength())]

    def io_list(count, index):
        out = []
        for i in range(count):
            tensor = graph.Tensors(index(i))
            out.append([tensor.Name().decode(), [int(v) for v in tensor.ShapeAsNumpy()], int(tensor.Type())])
        return out

    return {"bytes": len(data), "sha256": sha256(data), "constants": consts, "operators": ops,
            "inputs": io_list(graph.InputsLength(), graph.Inputs),
            "outputs": io_list(graph.OutputsLength(), graph.Outputs),
            "metadata": [model.Metadata(i).Name().decode() for i in range(model.MetadataLength())]}


def models(args: argparse.Namespace) -> None:
    a = describe(member(args.mpx / HAND_TASK, LANDMARK_FILE))
    b = describe(member(args.mpx / HOLISTIC_TASK, LANDMARK_FILE))
    same_consts = sorted(k for k in a["constants"] if b["constants"].get(k) == a["constants"][k])
    result = {
        "hand_task_model": {k: a[k] for k in ("bytes", "sha256", "inputs", "outputs", "metadata")},
        "holistic_task_model": {k: b[k] for k in ("bytes", "sha256", "inputs", "outputs", "metadata")},
        "constants": {"hand_task": len(a["constants"]), "holistic_task": len(b["constants"]),
                      "identical": len(same_consts)},
        "operators_identical": a["operators"] == b["operators"], "operator_count": len(a["operators"]),
        "inputs_identical": a["inputs"] == b["inputs"], "outputs_identical": a["outputs"] == b["outputs"],
    }
    result["weights_and_graph_identical"] = (
        result["constants"]["identical"] == len(a["constants"]) == len(b["constants"])
        and result["operators_identical"] and result["inputs_identical"] and result["outputs_identical"])
    result["task_files"] = [file_record(args.mpx / HAND_TASK), file_record(args.mpx / HOLISTIC_TASK)]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "models.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


# --------------------------------------------------------------------------------------------- run
def build_task(args: argparse.Namespace) -> Path:
    if args.bundle == "hand":
        return args.mpx / HAND_TASK
    path = args.out / "hand_landmarker_holistic_model.task"
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_STORED) as z:
        z.writestr(DETECTOR_FILE, member(args.mpx / HAND_TASK, DETECTOR_FILE))
        z.writestr(LANDMARK_FILE, member(args.mpx / HOLISTIC_TASK, LANDMARK_FILE))
    args.out.mkdir(parents=True, exist_ok=True)
    path.write_bytes(buffer.getvalue())
    return path


def pick_persons(subset: dict) -> list[dict]:
    single = set(subset["single_person_image_ids"])
    picks = []
    for p in subset["persons"]:
        labelled = sum(1 for i in range(2, 51, 3) if p["keypoints"][i] > 0)
        valid = [s for s in ("left", "right") if p["hands"][s]["Lh"]]
        if p["image_id"] in single and labelled >= MIN_KEYPOINTS and valid:
            picks.append(p)
    return sorted(picks, key=lambda p: -p["area"])[:MAX_IMAGES]


def run(args: argparse.Namespace) -> None:
    import importlib.metadata as md

    import mediapipe as mp
    from mediapipe.tasks.python.core import base_options
    from mediapipe.tasks.python.vision import hand_landmarker
    from mediapipe.tasks.python.vision.core import vision_task_running_mode

    args.out.mkdir(parents=True, exist_ok=True)
    task = build_task(args)
    options = hand_landmarker.HandLandmarkerOptions(
        base_options=base_options.BaseOptions(model_asset_path=str(task)),
        running_mode=vision_task_running_mode.VisionTaskRunningMode.IMAGE, num_hands=2)
    picks = pick_persons(json.loads(args.subset.read_text(encoding="utf-8")))
    images_dir = args.coco_root / "coco" / "images" / "val2017"
    rows = []
    started = time.time()
    with hand_landmarker.HandLandmarker.create_from_options(options) as landmarker:
        for mirrored in (False, True):
            for p in picks:
                bgr = cv2.imread(str(images_dir / p["file_name"]), cv2.IMREAD_COLOR)
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                if mirrored:
                    rgb = rgb[:, ::-1]
                rgb = np.ascontiguousarray(rgb)
                H, W = rgb.shape[:2]
                roots = {}
                for side in ("left", "right"):
                    root = p["hands"][side]["hand_root"]
                    if p["hands"][side]["Lh"] and root and root[2] > 0:
                        roots[side] = np.array([W - root[0] if mirrored else root[0], root[1]], float)
                result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                for lms, cats in zip(result.hand_landmarks, result.handedness):
                    pts = np.array([[q.x * W, q.y * H] for q in lms])
                    top = cats[0]
                    q_right = float(top.score) if top.category_name == "Right" else 1.0 - float(top.score)
                    size = float(max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1])))
                    d = {s: float(np.hypot(*(pts[0] - r))) for s, r in roots.items()}
                    near = min(d, key=d.get) if d else None
                    other = [v for s, v in d.items() if s != near]
                    ok = near is not None and d[near] < MATCH_FRACTION * size and (
                        not other or other[0] > OTHER_FACTOR * d[near])
                    rows.append({"image_id": int(p["image_id"]), "mirrored": mirrored,
                                 "category": top.category_name, "index": int(top.index), "score": float(top.score),
                                 "q_right": q_right, "gt_side": near if ok else None,
                                 "d_px": d.get(near) if near else None, "size_px": size})

    def share(sel: list[dict]) -> dict:
        q = np.array([r["q_right"] for r in sel])
        return {"n": int(q.size), "q_gt_0.5": int(np.sum(q > 0.5)), "share": float(np.mean(q > 0.5)) if q.size else None}

    result: dict = {"bundle": args.bundle, "images": len(picks), "run_s": time.time() - started}
    for mirrored, key in ((False, "not_mirrored"), (True, "mirrored")):
        sel = [r for r in rows if r["mirrored"] == mirrored]
        by = {s: share([r for r in sel if r["gt_side"] == s]) for s in ("left", "right")}
        diff = by["right"]["share"] - by["left"]["share"] if by["right"]["n"] and by["left"]["n"] else None
        cats = {}
        for r in sel:
            cats[f'{r["category"]} (index {r["index"]})'] = cats.get(f'{r["category"]} (index {r["index"]})', 0) + 1
        result[key] = {"detected_hands": len(sel), "unmatched": sum(r["gt_side"] is None for r in sel),
                       "by_gt_side": by, "difference": diff, "top_categories": cats}
    nm, mi = result["not_mirrored"]["difference"], result["mirrored"]["difference"]
    if nm is not None and mi is not None and nm >= GATE and mi <= -GATE:
        verdict = "Right names the right hand of the person in an image that is not mirrored"
    elif nm is not None and mi is not None and nm <= -GATE and mi >= GATE:
        verdict = "Right names the left hand of the person in an image that is not mirrored (legacy documentation)"
    else:
        verdict = "inconclusive"
    result["verdict"] = verdict
    result["rules"] = {"match_fraction": MATCH_FRACTION, "other_factor": OTHER_FACTOR, "gate": GATE,
                       "max_images": MAX_IMAGES, "min_keypoints": MIN_KEYPOINTS}
    result["versions"] = {"python": platform.python_version(), "mediapipe": md.version("mediapipe"),
                          "opencv": cv2.__version__, "numpy": np.__version__}
    result["files"] = {"task": file_record(task), "subset": file_record(args.subset)}
    out = args.out / f"handedness_upstream_{args.bundle}.json"
    out.write_text(json.dumps({**result, "rows": rows}, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("part", choices=("models", "run"))
    parser.add_argument("--bundle", choices=("hand", "holistic"), default="hand")
    parser.add_argument("--subset", type=Path)
    parser.add_argument("--coco-root", type=Path)
    parser.add_argument("--mpx", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    models(args) if args.part == "models" else run(args)


if __name__ == "__main__":
    main()
