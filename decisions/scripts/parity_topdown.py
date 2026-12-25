"""Parity of each size of one top-down family with the decided scripts and gates of ADR-0XHV.

    PYTHONPATH=. uv run python decisions/scripts/parity_topdown.py <family> <export root> <coco folder> <work> <handover>

For each size it runs the upstream side in the export container and ``parity_reference.rtmw`` on the
host. It writes one parity/ folder for the payload, with a file for each size and precision. It
exits with 1 when a size does not pass a gate. The decided scripts do not change.
"""

import hashlib
import importlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import onnxruntime as ort
import parity_reference as p
import yaml
from skellytracker.core.detectors.processing.pre.preprocess import preprocess_image
from skellytracker.core.detectors.processing.pre.resize_affine_crop import roi_from_box
from skellytracker.core.model_spec.loader import load_sidecar

from openmmlab_exporter.export.chain import CONTAINERS
from openmmlab_exporter.families import package_name
from openmmlab_exporter.sidecar.writer import SOURCE

p.SCRIPTS[:0] = ["decisions/scripts/parity_topdown.py", "decisions/scripts/parity_upstream_topdown.py"]  # parity.yaml names the first
_create = p.create_detector
p.create_detector = lambda key, **options: _create(f"{key}=={SOURCE['version']}", **options)


def configure(family: str):
    """Set the decided script to one family. Return the adapter."""
    adapter = importlib.import_module(package_name(family))
    p.RAW_LIMIT[family], p.FOLDERS[family], p.RTMW = p.RAW_LIMIT[p.RTMW], adapter.FOLDER, family
    return adapter


def whole_bin_outliers(arrays: dict, up: dict, key: str) -> np.ndarray:
    """The outliers of one person in whole SimCC bins, or a point that only one side gives.

    The decided script maps both sides to image pixels and back to bins. Float rounding then makes
    a difference of exactly 1 bin larger than 1, and counts it as an outlier.
    """
    far, given = [], []
    for axis in ("simcc_x", "simcc_y"):
        theirs = up[f"r/{key}/raw_{axis}"]
        far.append(np.abs(arrays[f"{key}__peak_bin_{axis}"] - theirs.argmax(1)) > p.KEYPOINT_LIMIT["bins"])
        given.append((arrays[f"{key}__peak_value_{axis}"] > 0, theirs.max(1) > 0))
    ours, upstream_gives = (np.logical_and(*side) for side in zip(*given))
    return (ours != upstream_gives) | (ours & upstream_gives & np.logical_or(*far))


def upstream(root: Path, work: Path, size: str, images, by_key) -> dict:
    """The upstream tensors and outputs of each person for one size."""
    (work / "frames").mkdir(parents=True, exist_ok=True)
    for key, pixels in by_key.items():
        np.save(work / "frames" / f"{key}.npy", pixels)
    sidecar = load_sidecar(root / p.FOLDERS[p.RTMW] / f"{p.RTMW}.yaml", root, root)
    persons = [{"key": pkey, "frame": i.key, "box": box,
                "matrix": np.asarray(preprocess_image(by_key[i.key], sidecar, size, "fp32", roi_from_box(box))[1].values["matrix"], float).tolist()}
               for i in images for pkey, box in i.persons]
    # The decided script also builds yolox-person m; it gets no yolox item.
    items = {"family": p.RTMW, "rtmw_size": size, "yolox_size": "m", "yolox": [], "rtmw": persons}
    (work / "items.json").write_text(json.dumps(items), encoding="utf-8")
    folder = "/repo/" + work.resolve().relative_to(p.REPO).as_posix()
    subprocess.run(["docker", "run", "--rm", "-v", f"{p.REPO}:/repo", "-v", f"{p.REPO / 'weights'}:/weights:ro", p.image_ref(),
                    "python3", "/repo/decisions/scripts/parity_upstream_topdown.py", folder, "infer"], check=True)
    return dict(np.load(work / "upstream.npz"))


def main(family: str, root: Path, coco: Path, work: Path, handover: Path) -> bool:
    adapter, head = configure(family), p.commit()
    images, by_key, entries = p.frames(coco)
    out = handover / f"model-{family}@openmmlab-exporter" / "parity"
    out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(CONTAINERS) as pool:
        ups = dict(zip(adapter.SIZES, pool.map(lambda size: upstream(root, work / size, size, images, by_key), adapter.SIZES)))
    report, files, passed = {"commit": head, "onnxruntime": ort.__version__}, [], True
    for size, up in ups.items():
        p.SIZES[family] = size
        for precision in ("fp32", "fp16"):
            arrays, inputs, final_limit, part = p.rtmw(root, images, by_key, up, precision, np.random.default_rng(p.SEED))
            part["crop_pass"] = all(person["matrix_effect_levels"] == 0 for person in part["persons"].values())
            part["median_outlier_fraction_float"] = part["median_outlier_fraction"]
            for key, person in part["persons"].items():
                person["outlier_fraction"] = float(whole_bin_outliers(arrays, up, key).mean())
            part["median_outlier_fraction"] = float(np.median([person["outlier_fraction"] for person in part["persons"].values()]))
            part["final_pass"] = part["median_outlier_fraction"] <= final_limit["outlier_fraction"]
            passed &= part["crop_pass"] and part["final_pass"]
            path = out / f"{size}.{precision}.npz"
            np.savez_compressed(path, **arrays)
            part["npz_bytes"] = path.stat().st_size
            files.append({"path": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                          "raw_limit": p.RAW_LIMIT[family][precision], "final_limit": final_limit, "inputs": inputs})
            report[f"{size}/{precision}"] = part
    used = {k for f in files for k in f["inputs"]}
    manifest = {
        "parity_format": 1, "exporter": "OpenMMLab-Exporter", "commit": head, "script": p.SCRIPTS[0],
        "upstream": {"library": adapter.LIBRARY["name"], "version": adapter.LIBRARY["version"]},
        "onnx_runtime": ort.__version__, "seed": p.SEED,
        "images": [e for e in entries if e["key"] in used or any(k.startswith(e["key"] + "_") for k in used)],
        "files": files,
    }
    (out / "parity.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False, width=200), encoding="utf-8", newline="\n")
    print(json.dumps({"passed": passed, **report}, indent=1))
    return passed


if __name__ == "__main__":
    sys.exit(not main(sys.argv[1], *(Path(a) for a in sys.argv[2:6])))
