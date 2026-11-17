"""Measure the raw SimCC scores of the RTMW sidecar path on COCO-WholeBody val (score-map fit, step 1).

This file uses ASD-STE100 Simplified Technical English.

The script is the measurement step of the score-map fit recipe (skellytracker proposal
``proposal-simcc-score-map@openmmlab-exporter``). ``simcc_score_map_fit.py`` reads its output.

Persons: every annotation of ``coco_wholebody_val_v1.0.json`` with ``iscrowd`` 0,
``num_keypoints > 0``, ``bbox`` width ``> 1`` and height ``> 1`` (6352 persons, as ADR-0041), in
``(image_id, id)`` order. The box is the GT box: ``float32`` ``[x, y, x + w, y + h]``.

Sidecar path (the host implementation of the exporter, as ``rtmw_parity_vocabulary.py`` path A):
``onnx_runtime.preprocess.affine_person_crop`` (the ``input.resize`` block of the size),
``make_normalizer`` (the ``input`` block), the published b3 ONNX file on ONNX Runtime CUDA
(``create_session``, which calls ``ort.preload_dlls()`` first; TF32 stays on, decision 0012),
``onnx_runtime.simcc.decode_simcc`` and ``onnx_runtime.unprojection.unproject_points``. The flip
test is off: the sidecar declares no flip. The script reads every sidecar value from ``--sidecar``.
The last batch gets zero pad rows. The script drops their outputs.

Output, one file for each artifact: ``raw_<size>_<precision>.npz`` with ``score`` ``(N, 133)``
float32 (the raw decode score) and ``xy`` ``(N, 133, 2)`` float64 (source pixels). Also
``persons.npz`` (the GT keypoints, ``area``, ``image_id``, the part flags) and ``measure.json`` (the
versions, the provider, the file hashes).

usage (from the repository root)::

    uv run python decisions/scripts/simcc_score_map_measure.py --out <work> \
        --sidecar <bundle>/example/detectors/keypoint_detectors/rtmw/wholebody133/rtmw-wholebody133.yaml \
        --wholebody-ann ../_datasets/coco_wholebody/annotations/coco_wholebody_val_v1.0.json \
        --images ../_datasets/coco_data/coco_val2017/coco/images/val2017
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

ARTIFACTS = ROOT / "exports" / "detectors" / "keypoint_detectors" / "rtmw" / "wholebody133"
PARTS = ("keypoints", "foot_kpts", "face_kpts", "lefthand_kpts", "righthand_kpts")
FLAGS = ("foot_valid", "face_valid", "lefthand_valid", "righthand_valid")
PRECISIONS = ("fp32", "fp16")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def select_persons(wb: dict[str, Any]) -> list[dict[str, Any]]:
    persons = [a for a in wb["annotations"]
               if not a["iscrowd"] and a["num_keypoints"] > 0 and a["bbox"][2] > 1 and a["bbox"][3] > 1]
    return sorted(persons, key=lambda a: (a["image_id"], a["id"]))


def box_xyxy(bbox: list[float]) -> list[float]:
    x, y, w, h = (np.float32(v) for v in bbox)
    return [float(v) for v in (x, y, x + w, y + h)]


def write_persons(persons: list[dict[str, Any]], out: Path) -> None:
    gt = np.stack([np.concatenate([np.asarray(p[k], np.float64).reshape(-1, 3) for k in PARTS]) for p in persons])
    if gt.shape[1:] != (133, 3):
        raise SystemExit(f"unexpected GT shape {gt.shape}")
    np.savez_compressed(out / "persons.npz", gt=gt,
                        ann_id=np.array([p["id"] for p in persons], np.int64),
                        image_id=np.array([p["image_id"] for p in persons], np.int64),
                        area=np.array([p["area"] for p in persons], np.float64),
                        flags=np.array([[bool(p[f]) for f in FLAGS] for p in persons]))


def measure(sidecar: dict[str, Any], size: str, precision: str, persons: list[dict[str, Any]],
            files: dict[int, str], images: Path, out: Path) -> dict[str, Any]:
    from onnx_runtime.inference import run_feeds
    from onnx_runtime.preprocess import affine_person_crop, load_image_bgr, make_normalizer
    from onnx_runtime.session import create_session
    from onnx_runtime.simcc import decode_simcc
    from onnx_runtime.unprojection import unproject_points

    entry = sidecar["sizes"][size]
    resize = {**sidecar["input"]["resize"], **entry["input"].get("resize", {})}
    target = tuple(int(v) for v in resize["target_size"])
    block = sidecar["input"]
    color = block["color_format"]
    normalize = make_normalizer(block["normalization"], color, precision=precision, dtype=block["dtype"][precision],
                                compute_dtype=resize.get("compute_dtype"))
    record = entry["onnx"]["precision_artifacts"][precision]
    path = ARTIFACTS / record["filename"]
    digest = sha256(path)
    if digest != record["sha256"]:
        raise SystemExit(f"{path.name}: SHA-256 {digest} is not the sidecar value {record['sha256']}")
    batch = int(sidecar["batching"]["batch"])
    bundle = create_session(path, provider="cuda", precision=precision, batch_size=batch)
    n = len(persons)
    scores = np.zeros((n, 133), np.float32)
    xy = np.zeros((n, 133, 2), np.float64)
    image, name = None, None
    start_time = time.time()
    for start in range(0, n, batch):
        rows = list(range(start, min(start + batch, n)))
        tensors, metas = [], []
        for i in rows:
            person = persons[i]
            if files[person["image_id"]] != name:
                name = files[person["image_id"]]
                image = load_image_bgr(images / name)
            crop, meta = affine_person_crop(image, box_xyxy(person["bbox"]), target, resize, color_format=color)
            tensors.append(normalize(crop))
            metas.append(meta)
        x = np.stack(tensors + [np.zeros_like(tensors[0])] * (batch - len(rows)))
        raw = run_feeds(bundle.session, {bundle.input_name: x})
        decoded = decode_simcc(raw["simcc_x"][: len(rows)], raw["simcc_y"][: len(rows)], target)
        for j, i in enumerate(rows):
            scores[i] = decoded.scores[j]
            xy[i] = unproject_points(decoded.keypoints[j], metas[j], scale="pixel")
    np.savez_compressed(out / f"raw_{size}_{precision}.npz", score=scores, xy=xy)
    return {"file": path.name, "sha256": digest, "providers": bundle.providers, "seconds": round(time.time() - start_time, 1),
            "nan_scores": int(np.isnan(scores).sum())}


def main(argv: list[str] | None = None) -> int:
    import yaml

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sidecar", type=Path, required=True)
    parser.add_argument("--wholebody-ann", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--sizes", nargs="*")
    parser.add_argument("--precisions", nargs="*", default=list(PRECISIONS))
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    sidecar = yaml.safe_load(args.sidecar.read_text(encoding="utf-8"))
    wb = json.loads(args.wholebody_ann.read_text(encoding="utf-8"))
    persons = select_persons(wb)
    print("persons", len(persons), flush=True)
    write_persons(persons, args.out)
    files = {im["id"]: im["file_name"] for im in wb["images"]}
    report: dict[str, Any] = {
        "annotations": {"file": args.wholebody_ann.name, "sha256": sha256(args.wholebody_ann)},
        "sidecar": {"file": args.sidecar.name, "sha256": sha256(args.sidecar)},
        "persons": len(persons),
        "versions": {name: metadata.version(name) for name in ("onnxruntime-gpu", "numpy", "opencv-python")
                     if _installed(name)},
        "artifacts": {},
    }
    for size in args.sizes or list(sidecar["sizes"]):
        for precision in args.precisions:
            result = measure(sidecar, size, precision, persons, files, args.images, args.out)
            print(size, precision, result, flush=True)
            report["artifacts"][f"{size}_{precision}"] = result
    (args.out / "measure.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


def _installed(name: str) -> bool:
    try:
        metadata.version(name)
    except metadata.PackageNotFoundError:
        return False
    return True


if __name__ == "__main__":
    raise SystemExit(main())
