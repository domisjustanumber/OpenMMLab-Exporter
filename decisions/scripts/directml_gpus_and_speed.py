"""The fp16 files on each GPU that ``directml`` can use, and the speed of fp32 and fp16 on ``directml``.

    PYTHONPATH=. uv run python decisions/scripts/directml_gpus_and_speed.py gpus <export root> <coco folder> <count> <device key> ...
    PYTHONPATH=. uv run python decisions/scripts/directml_gpus_and_speed.py speed <export root> <coco folder> <runs>

``gpus`` takes the 654 persons of ``fp16_missing_crops.py``. It keeps each person that the fp16 file of
rtmw ``x-384`` gives no finite output for on the first device, and then the first other persons, until it
has ``<count>``. It runs rtmw ``x-384`` and rtmpose-halpe26 ``m-256`` on each device, two times. The reference
is the fp32 file on the first device. A person is lost when an output is not finite or no point has
a score. A person is wrong when more than half of the keypoints fail the limit of skellyspecs ADR-V59Y.
``speed`` runs the fp32 and the fp16 b3 file of three models in turn, on one real batch, and gives
the quartiles of the time of one ``session.run`` in ms. It prints JSON lines.
"""

import importlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import parity_reference as p
from fp16_gpu_check import samples
from fp16_gpu_limits import top_down
from fp16_missing_crops import not_finite
from skellytracker.core.detectors.processing.post.keypoint_decode_simcc import decode_simcc
from skellytracker.core.detectors.processing.pre.preprocess import preprocess_image
from skellytracker.core.detectors.processing.pre.resize_affine_crop import roi_from_box
from skellytracker.core.eps.session import build_session, load_catalog, probe_host
from skellytracker.core.eps.targets import targets
from skellytracker.core.model_spec.loader import load_sidecar

from openmmlab_exporter.families import package_name

SPEED = (("rtmw-wholebody133", "m"), ("rtmpose-coco17-body7", "m-256"), ("yolox-person", "m"))


def chosen(bad: np.ndarray, count: int) -> np.ndarray:
    """The indexes of each marked item, then of the first other items, until there are ``count``; in the item order."""
    marked, others = np.flatnonzero(bad), np.flatnonzero(~bad)
    if len(marked) > count:
        raise ValueError(f"{len(marked)} marked items do not fit in {count}")
    return np.sort(np.concatenate([marked, others[: count - len(marked)]]))


def session_of(root: Path, family: str, size: str, precision: str, device: str | None = None):
    folder = importlib.import_module(package_name(family)).FOLDER
    session, report = build_session(str(root / folder / f"{family}-{size}_b3_{precision}.onnx"), execution_provider="directml", device_key=device)
    assert report.used_ep == "directml" and report.cpu_nodes == 0 and device in (None, report.device_key), report
    return session, report


def run(session, tensors: np.ndarray) -> dict:
    names, feed = [o.name for o in session.get_outputs()], session.get_inputs()[0].name
    parts = [session.run(None, {feed: tensors[i:i + 3]}) for i in range(0, len(tensors), 3)]
    return {n: np.concatenate([part[k] for part in parts]) for k, n in enumerate(names)}


def prepared(root: Path, family: str, size: str, items: list) -> tuple:
    sidecar = load_sidecar(root / importlib.import_module(package_name(family)).FOLDER / f"{family}.yaml", root, root)
    return sidecar, np.stack([preprocess_image(frame, sidecar, size, "fp32", roi)[0] for frame, roi in items])


def report_driver(device: str) -> str | None:
    return next(t.driver for t in targets(load_catalog(), "directml", probe_host()) if t.device_key == device)


def persons(coco: Path) -> list:
    images, by_key, _ = p.frames(coco)
    items = [(by_key[i.key], roi_from_box(box)) for i in images for _, box in i.persons]
    items += [(cv2.imread(path), roi_from_box(box)) for path, box in samples(coco, 601, True)]
    return items[: len(items) // 3 * 3]


def gpus(root: Path, coco: Path, count: str, *devices: str) -> None:
    items = persons(coco)
    bad = not_finite(run(session_of(root, "rtmw-wholebody133", "x-384", "fp16", devices[0])[0], prepared(root, "rtmw-wholebody133", "x-384", items)[1]))
    items = [items[i] for i in chosen(bad, int(count))]
    for family, size in (("rtmw-wholebody133", "x-384"), ("rtmpose-halpe26", "m-256")):
        sidecar, tensors = prepared(root, family, size, items)
        reference, first = None, {}
        for device in devices:
            for precision in ("fp32", "fp16"):
                session, report = session_of(root, family, size, precision, device)
                out, again = run(session, tensors), run(session, tensors)
                reference = reference or out  # fp32 on the first device
                scores = decode_simcc(out["simcc_x"], out["simcc_y"], tensors.shape[2:])["scores"]
                lost = not_finite(out) | ~(scores > 0).any(1)
                found = top_down(sidecar, size, reference, out, tensors.shape[2:])
                failed = [top_down(sidecar, size, *({k: v[i:i + 1] for k, v in o.items()} for o in (reference, out)), tensors.shape[2:])["shares"]["keypoints"] for i in range(len(items))]
                wrong = np.array([f > 0.5 * n for f, n in failed])
                print(json.dumps({"family": family, "size": size, "gpu": report.device_name, "driver": report_driver(device), "precision": precision, "persons": len(items),
                                  "not_finite": int(not_finite(out).sum()), "lost": int(lost.sum()), "wrong_not_lost": int((wrong & ~lost).sum()),
                                  "lost_also_on_first_device": int((lost & first.setdefault(precision, lost)).sum()),
                                  "score_mean": round(found["score_means"]["keypoint"], 5), "keypoints": found["shares"]["keypoints"],
                                  "equal_runs": all(np.array_equal(v, again[k], equal_nan=True) for k, v in out.items()),
                                  "bad_items": np.flatnonzero(lost | wrong).tolist()}), flush=True)


def speed(root: Path, coco: Path, runs: str) -> None:
    items = persons(coco)[:3]
    for family, size in SPEED:
        tensors = prepared(root, family, size, [(f, None) for f, _ in items] if family == "yolox-person" else items)[1]
        sessions = {q: session_of(root, family, size, q) for q in ("fp32", "fp16")}
        times = {q: [] for q in sessions}
        for i in range(int(runs) + 20):  # 20 warm-up runs
            for q in sorted(sessions, reverse=bool(i % 2)):
                session = sessions[q][0]
                feed = {session.get_inputs()[0].name: tensors}
                start = time.perf_counter()
                session.run(None, feed)
                times[q].append((time.perf_counter() - start) * 1000)
        print(json.dumps({"family": family, "size": size, "gpu": sessions["fp32"][1].device_name, "runs": int(runs),
                          "ms_quartiles": {q: [round(float(v), 2) for v in np.percentile(t[20:], [25, 50, 75])] for q, t in times.items()}}), flush=True)


if __name__ == "__main__":
    {"gpus": gpus, "speed": speed}[sys.argv[1]](Path(sys.argv[2]), Path(sys.argv[3]), *sys.argv[4:])
