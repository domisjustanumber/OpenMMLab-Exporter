"""The parity run of yolox-person and rtmw-wholebody133, and the reference files parity/ (ADR-0XHV).

    uv run python decisions/scripts/parity_reference.py <export root> <coco folder> <work folder> <handover folder>

The ONNX host is the skellytracker package (create_detector with the export root as the user root,
CPU EP). The upstream side is decisions/scripts/parity_upstream.py in the export container, on the
same host frames. The images are the standard parity set and three made images (MADE). The script
prints the report as JSON and writes ``<handover>/model-<model_id>@openmmlab-exporter/parity/``.
It refuses to run when the two parity scripts differ from HEAD, so parity.yaml names the commit
of the code that ran. The gates are in ADR-0XHV; this script computes the same checks as "The gate
on the reference files" (parity.md), with the margin for the score thresholds.
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import yaml
from skellytracker.core.detectors import create_detector
from skellytracker.core.detectors.processing.pre.preprocess import preprocess_image
from skellytracker.core.detectors.processing.pre.resize_affine_crop import roi_from_box
from skellytracker.core.model_spec.loader import load_sidecar

from openmmlab_exporter.export.chain import image_ref
from openmmlab_exporter.sidecar.images import parity_images

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = ["decisions/scripts/parity_reference.py", "decisions/scripts/parity_upstream.py"]
SEED = 0
YOLOX, RTMW = "yolox-person", "rtmw-wholebody133"
SIZES = {YOLOX: "m", RTMW: "l-256"}
FOLDERS = {YOLOX: "detectors/object_detectors/yolox-person", RTMW: "detectors/keypoint_detectors/rtmw/wholebody133"}
# Letterbox branches that no image of the set reaches at 640 (each op is cv2.resize with INTER_AREA).
MADE = [
    {"key": "made_resize_1001x751_from_1000", "op": "resize", "from": ["coco_000000001000"], "size": [1001, 751]},  # downscale, fraction < 0.5
    {"key": "made_resize_1001x669_from_885", "op": "resize", "from": ["coco_000000000885"], "size": [1001, 669]},  # downscale, fraction > 0.5
    {"key": "made_resize_256x101_from_292225", "op": "resize", "from": ["coco_000000292225"], "size": [256, 101]},  # upscale, fraction 0.5
]
RAW_LIMIT = {YOLOX: {"fp32": {"boxes": 0.05, "scores": 0.0001}, "fp16": {"boxes": 1.0, "scores": 0.002}},
             RTMW: {"fp32": {"simcc_x": 0.01, "simcc_y": 0.01}, "fp16": {"simcc_x": 0.01, "simcc_y": 0.01}}}
KEYPOINT_LIMIT = {"bins": 1, "outlier_fraction": 0.15}


def sha(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def commit() -> str:
    if subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", *SCRIPTS], capture_output=True, text=True).stdout.strip():
        sys.exit("commit the parity scripts first: parity.yaml names the commit of the code that runs")
    return subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()


def frames(coco: Path):
    """The dataset frames and the made frames, by key, and the image entries of parity.yaml."""
    images = parity_images(coco)
    by_key = {image.key: image.read() for image in images}
    entries = [{"key": i.key, "source": "coco-val2017", "id": i.id, "sha256": i.sha256, "stop_gap": True} for i in images]
    for made in MADE:
        pixels = cv2.resize(by_key[made["from"][0]], tuple(made["size"]), interpolation=cv2.INTER_AREA)
        by_key[made["key"]] = np.ascontiguousarray(pixels)
        entries.append({"key": made["key"], "made": {k: made[k] for k in ("op", "from", "size")}, "pixels_sha256": sha(pixels), "stop_gap": True})
    return images, by_key, entries


def run_upstream(root: Path, work: Path, images, by_key) -> dict:
    (work / "frames").mkdir(parents=True, exist_ok=True)
    for key, pixels in by_key.items():
        np.save(work / "frames" / f"{key}.npy", pixels)
    sidecar = load_sidecar(root / FOLDERS[RTMW] / f"{RTMW}.yaml", root, root)
    persons = [{"key": pkey, "frame": i.key, "box": box,
                "matrix": np.asarray(preprocess_image(by_key[i.key], sidecar, SIZES[RTMW], "fp32", roi_from_box(box))[1].values["matrix"], float).tolist()}
               for i in images for pkey, box in i.persons]
    items = {"yolox_size": SIZES[YOLOX], "rtmw_size": SIZES[RTMW],
             "yolox": [{"key": k, "frame": k} for k in by_key], "rtmw": persons}
    (work / "items.json").write_text(json.dumps(items), encoding="utf-8")
    upstream(work, "infer")
    return dict(np.load(work / "upstream.npz"))


def upstream(work: Path, *args: str) -> None:
    relative = work.resolve().relative_to(REPO).as_posix()
    subprocess.run(["docker", "run", "--rm", "-v", f"{REPO}:/repo", "-v", f"{REPO / 'weights'}:/weights:ro", image_ref(),
                    "python3", "/repo/decisions/scripts/parity_upstream.py", f"/repo/{relative}", *args], check=True)


def yolox_decoded(root: Path, work: Path, by_key, up) -> dict:
    """The upstream decode of the ONNX outputs on the upstream tensors, for each precision."""
    folder = root / FOLDERS[YOLOX]
    sidecar = load_sidecar(folder / f"{YOLOX}.yaml", root, root)
    for precision in ("fp32", "fp16"):
        outputs = onnx_run(folder / sidecar.artifact(SIZES[YOLOX], precision).filename, [up[f"y/{k}/tensor"] for k in by_key])
        np.savez(work / f"onnx_{precision}.npz", **{f"y/{k}/{n}": o[n] for k, o in zip(by_key, outputs) for n in ("boxes", "scores")})
    upstream(work, "decode", "fp32", "fp16")
    return {p: dict(np.load(work / f"decoded_{p}.npz")) for p in ("fp32", "fp16")}


def onnx_run(path: Path, tensors: list) -> list[dict]:
    """The outputs of each tensor on the CPU EP, in batches of the artifact batch (3)."""
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    names = [o.name for o in session.get_outputs()]
    result = []
    for start in range(0, len(tensors), 3):
        chunk = tensors[start:start + 3]
        batch = np.stack(chunk + [chunk[-1]] * (3 - len(chunk)))
        outputs = session.run(None, {session.get_inputs()[0].name: batch})
        result += [{n: o[i] for n, o in zip(names, outputs)} for i in range(len(chunk))]
    return result


def iou(a, b):
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def paired(ref_boxes, ref_scores, boxes, scores):
    """Pair each reference row with the row of the largest IoU. Return the pairs and the scores of the unpaired rows."""
    pairs, used = [], set()
    for b, s in zip(ref_boxes, ref_scores):
        if len(boxes) == 0:
            continue
        j = int(np.argmax([iou(b, x) for x in boxes]))
        used.add(j)
        pairs.append((b, s, boxes[j], scores[j]))
    unpaired = [float(s) for s in ref_scores[len(pairs):]] + [float(scores[j]) for j in range(len(boxes)) if j not in used]
    return pairs, unpaired


def yolox(root, by_key, up, precision, rng, decoded):
    folder = root / FOLDERS[YOLOX]
    sidecar = load_sidecar(folder / f"{YOLOX}.yaml", root, root)
    size, decode = SIZES[YOLOX], sidecar.object.decode
    artifact = folder / sidecar.artifact(size, precision).filename
    keys = list(by_key)
    host = {k: preprocess_image(by_key[k], sidecar, size, precision) for k in keys}
    raw = onnx_run(artifact, [host[k][0] for k in keys])
    export = onnx_run(artifact, [up[f"y/{k}/tensor"] for k in keys])
    detector = create_detector(f"{YOLOX}@openmmlab-exporter", execution_provider="cpu", size=size, precision=precision, user_root=root)
    arrays, inputs, report = {}, {}, {"images": {}}
    raw_box_err = raw_score_err = box_err = score_err = 0.0
    for k, out, (_, geometry) in zip(keys, export, host.values()):
        candidate = up[f"y/{k}/raw_scores"] > decode.nms.score_threshold
        raw_box_err = max(raw_box_err, float(np.abs(out["boxes"] - up[f"y/{k}/raw_boxes"])[candidate].max(initial=0)))
        raw_score_err = max(raw_score_err, float(np.abs(out["scores"] - up[f"y/{k}/raw_scores"])[candidate].max(initial=0)))
        # The export error in the final quantity: the upstream decode of the ONNX outputs against the upstream finals.
        keep = (up[f"y/{k}/final_labels"] == 0) & (up[f"y/{k}/final_scores"] > np.float32(decode.min_score))
        d_keep = decoded[f"y/{k}/final_scores"] > np.float32(decode.min_score)
        pairs, _ = paired(up[f"y/{k}/final_boxes"][keep], up[f"y/{k}/final_scores"][keep],
                          decoded[f"y/{k}/final_boxes"][d_keep], decoded[f"y/{k}/final_scores"][d_keep])
        to_model = np.array([geometry.values["n_w"] / geometry.src_w, geometry.values["n_h"] / geometry.src_h] * 2)
        for b, s, x, t in pairs:
            box_err = max(box_err, float((np.abs(x - b) * to_model).max()))
            score_err = max(score_err, abs(float(t) - float(s)))
    final_limit = {"box": box_err, "score": score_err}
    report["raw_export_error"] = {"box": raw_box_err, "score": raw_score_err}
    passed = True
    for k, (tensor, geometry), out in zip(keys, host.values(), raw):
        inputs[k] = sha(tensor)
        order = np.argsort(-out["scores"], kind="stable")
        rest = np.sort(rng.choice(order[100:], size=min(200, len(order) - 100), replace=False)) if len(order) > 300 else order[100:]
        rows = np.concatenate([order[:100], rest]).astype(np.int32)
        keep = (up[f"y/{k}/final_labels"] == 0) & (up[f"y/{k}/final_scores"] > np.float32(decode.min_score))
        ub, us = up[f"y/{k}/final_boxes"][keep], up[f"y/{k}/final_scores"][keep]
        arrays.update({f"{k}__raw_rows": rows, f"{k}__raw_boxes": out["boxes"][rows], f"{k}__raw_scores": out["scores"][rows],
                       f"{k}__final_boxes": ub.astype(np.float32), f"{k}__final_scores": us.astype(np.float32),
                       f"{k}__final_classes": np.zeros(len(ub), np.int32)})
        found = detector.detect([by_key[k]])[0]
        values = geometry.values
        scale = max(geometry.src_w / values["n_w"], geometry.src_h / values["n_h"])
        box_tol = final_limit["box"] * scale
        pairs, unpaired = paired(ub, us, found.boxes, found.scores)
        worst_box = max([float(np.abs(x - b).max()) for b, s, x, t in pairs], default=0.0)
        worst_score = max([abs(float(t) - float(s)) for b, s, x, t in pairs], default=0.0)
        margin_ok = all(min(abs(s - decode.min_score), abs(s - decode.nms.score_threshold)) <= final_limit["score"] for s in unpaired)
        ok = worst_box <= box_tol and worst_score <= final_limit["score"] and margin_ok
        passed &= ok
        report["images"][k] = {"preprocess_max_abs": float(np.abs(tensor - up[f"y/{k}/tensor"]).max()), "rows_upstream": int(len(ub)),
                               "rows_package": int(len(found.boxes)), "max_box_diff_src_px": worst_box, "box_tolerance_src_px": box_tol,
                               "max_score_diff": worst_score, "unpaired_scores": unpaired, "pass": ok}
    detector.close()
    report.update({"export_error": final_limit, "final_pass": passed})
    return arrays, inputs, final_limit, report


def rtmw(root, images, by_key, up, precision, rng):
    folder = root / FOLDERS[RTMW]
    sidecar = load_sidecar(folder / f"{RTMW}.yaml", root, root)
    size = SIZES[RTMW]
    artifact = folder / sidecar.artifact(size, precision).filename
    persons = [(pkey, i.key, box) for i in images for pkey, box in i.persons]
    host = [preprocess_image(by_key[f], sidecar, size, precision, roi_from_box(box)) for _, f, box in persons]
    raw = onnx_run(artifact, [t for t, _ in host])
    export = onnx_run(artifact, [up[f"r/{p}/tensor"] for p, _, _ in persons])
    detector = create_detector(f"{RTMW}@openmmlab-exporter", execution_provider="cpu", size=size, precision=precision, user_root=root)
    found = detector.detect([by_key[f] for _, f, _ in persons], [roi_from_box(box) for _, _, box in persons])
    detector.close()
    arrays, inputs, fractions, report = {}, {}, [], {"persons": {}}
    export_err = 0.0
    for (pkey, f, box), (tensor, geometry), out, ex, n in zip(persons, host, raw, export, range(len(persons))):
        inputs[pkey] = sha(tensor)
        export_err = max(export_err, *(float(np.abs(ex[o] - up[f"r/{pkey}/raw_{o}"]).max()) for o in ("simcc_x", "simcc_y")))
        arrays[f"{pkey}__box"] = np.asarray(box, np.float32)
        for o in ("simcc_x", "simcc_y"):
            peak = out[o].argmax(1)
            arrays[f"{pkey}__peak_bin_{o}"] = peak.astype(np.int32)
            arrays[f"{pkey}__peak_value_{o}"] = out[o][np.arange(len(peak)), peak].astype(np.float32)
        uk, us = up[f"r/{pkey}/final_keypoints"], up[f"r/{pkey}/final_scores"]
        arrays[f"{pkey}__final_keypoints"], arrays[f"{pkey}__final_scores"] = uk, us
        pk, given = found.keypoints[n], found.raw_scores[n] > 0
        bins = np.abs(pk - uk) * np.array([out["simcc_x"].shape[1] / geometry.values["crop_w"], out["simcc_y"].shape[1] / geometry.values["crop_h"]])
        outlier = (given != (us > 0)) | (given & (us > 0) & (np.nan_to_num(bins, nan=np.inf) > KEYPOINT_LIMIT["bins"]).any(1))
        fractions.append(float(outlier.mean()))
        report["persons"][pkey] = {"preprocess_max_abs": float(np.abs(tensor - up[f"r/{pkey}/tensor"]).max()), "outlier_fraction": fractions[-1],
                                   "max_bins": float(np.nanmax(np.where(given & (us > 0), bins.max(1), np.nan))),
                                   "max_score_diff_raw": float(np.abs(found.raw_scores[n] - us).max()),
                                   # Step 4: the crop of the package matrix against the upstream crop (one OpenCV), and against the host OpenCV.
                                   "matrix_effect_levels": int(np.abs(up[f"r/{pkey}/crop_package_matrix"].astype(int) - up[f"r/{pkey}/crop_upstream"]).max()),
                                   "opencv_effect_levels": int(np.abs(up[f"r/{pkey}/crop_package_matrix"].astype(int) - cv2.warpAffine(
                                       by_key[f], np.asarray(geometry.values["matrix"], float), (tensor.shape[2], tensor.shape[1]), flags=cv2.INTER_LINEAR)).max()),
                                   "wide_roi": bool((box[2] - box[0]) * tensor.shape[1] > (box[3] - box[1]) * tensor.shape[2])}  # the branch w > h * a of affine_crop
    for o in ("simcc_x", "simcc_y"):
        stacked = np.stack([r[o] for r in raw]).ravel()
        index = rng.choice(stacked.size, size=2048, replace=False).astype(np.int64)
        arrays[f"sample_index_{o}"], arrays[f"sample_value_{o}"] = index, stacked[index].astype(np.float32)
    median = float(np.median(fractions))
    report.update({"export_error_simcc": export_err, "median_outlier_fraction": median, "final_pass": median <= KEYPOINT_LIMIT["outlier_fraction"]})
    return arrays, inputs, dict(KEYPOINT_LIMIT), report


def main(root: Path, coco: Path, work: Path, handover: Path) -> None:
    head = commit()
    images, by_key, entries = frames(coco)
    for made in MADE:  # each made image reaches its branch (float64, half_up)
        w, h = made["size"]
        s = min(640 / w, 640 / h)
        print(made["key"], "scaled", w * s, h * s, file=sys.stderr)
    up = run_upstream(root, work, images, by_key)
    decoded = yolox_decoded(root, work, by_key, up)
    report = {"commit": head, "onnxruntime": ort.__version__}
    for family in (YOLOX, RTMW):
        files = []
        out = handover / f"model-{family}@openmmlab-exporter" / "parity"
        out.mkdir(parents=True, exist_ok=True)
        for precision in ("fp32", "fp16"):
            rng = np.random.default_rng(SEED)
            if family == YOLOX:
                arrays, inputs, final_limit, part = yolox(root, by_key, up, precision, rng, decoded[precision])
            else:
                arrays, inputs, final_limit, part = rtmw(root, images, by_key, up, precision, rng)
            path = out / f"{SIZES[family]}.{precision}.npz"
            np.savez_compressed(path, **arrays)
            part["npz_bytes"] = path.stat().st_size
            files.append({"path": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                          "raw_limit": RAW_LIMIT[family][precision], "final_limit": final_limit, "inputs": inputs})
            report[f"{family}/{precision}"] = part
        used = {k for f in files for k in f["inputs"]}
        manifest = {
            "parity_format": 1, "exporter": "OpenMMLab-Exporter", "commit": head, "script": SCRIPTS[0],
            "upstream": {"library": "mmdet" if family == YOLOX else "mmpose", "version": "3.3.0" if family == YOLOX else "1.3.2"},
            "onnx_runtime": ort.__version__, "seed": SEED,
            "images": [e for e in entries if e["key"] in used or any(k.startswith(e["key"] + "_") for k in used)],
            "files": files,
        }
        (out / "parity.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False, width=200), encoding="utf-8", newline="\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main(*(Path(a) for a in sys.argv[1:5]))
