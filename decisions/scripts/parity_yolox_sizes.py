"""Parity of each yolox-person size with the decided scripts and gates of ADR-0XHV.

    PYTHONPATH=. uv run python decisions/scripts/parity_yolox_sizes.py <export root> <coco folder> <work> <handover>

For each size it runs the upstream side in the export container and ``parity_reference.yolox`` on the
host. It writes one parity/ folder for the payload, with a file for each size and precision. It
exits with 1 when a size does not pass a gate. The decided scripts do not change.
"""

import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import onnxruntime as ort
import parity_reference as p
import yaml

from openmmlab_exporter.export.chain import CONTAINERS
from openmmlab_exporter.families import yolox_person as adapter
from openmmlab_exporter.sidecar.writer import SOURCE

p.SCRIPTS.insert(0, "decisions/scripts/parity_yolox_sizes.py")  # parity.yaml names this script
# At 416 (nano, tiny) the height is 162.5 before the rounding. No other image of the set reaches the fraction 0.5 there.
p.MADE.append({"key": "made_resize_256x100_from_292225", "op": "resize", "from": ["coco_000000292225"], "size": [256, 100]})
_create = p.create_detector
p.create_detector = lambda key, **options: _create(f"{key}=={SOURCE['version']}", **options)


def upstream(work: Path, size: str, by_key) -> dict:
    """The upstream tensors, raw outputs and final rows of each image for one size."""
    (work / "frames").mkdir(parents=True, exist_ok=True)
    for key, pixels in by_key.items():
        np.save(work / "frames" / f"{key}.npy", pixels)
    # The decided script also builds rtmw-wholebody133 m; it gets no person.
    items = {"yolox_size": size, "rtmw_size": "m", "yolox": [{"key": k, "frame": k} for k in by_key], "rtmw": []}
    (work / "items.json").write_text(json.dumps(items), encoding="utf-8")
    p.upstream(work, "infer")
    return dict(np.load(work / "upstream.npz"))


def main(root: Path, coco: Path, work: Path, handover: Path) -> bool:
    head = p.commit()
    _, by_key, entries = p.frames(coco)
    out = handover / f"model-{p.YOLOX}@openmmlab-exporter" / "parity"
    out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(CONTAINERS) as pool:
        ups = dict(zip(adapter.SIZES, pool.map(lambda size: upstream(work / size, size, by_key), adapter.SIZES)))
    report, files, passed = {"commit": head, "onnxruntime": ort.__version__}, [], True
    for size, up in ups.items():
        p.SIZES[p.YOLOX] = size
        decoded = p.yolox_decoded(root, work / size, by_key, up)
        for precision in ("fp32", "fp16"):
            arrays, inputs, final_limit, part = p.yolox(root, by_key, up, precision, np.random.default_rng(p.SEED), decoded[precision])
            part["preprocess_pass"] = all(image["preprocess_max_abs"] == 0 for image in part["images"].values())
            passed &= part["preprocess_pass"] and part["final_pass"]
            path = out / f"{size}.{precision}.npz"
            np.savez_compressed(path, **arrays)
            part["npz_bytes"] = path.stat().st_size
            files.append({"path": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                          "raw_limit": p.RAW_LIMIT[p.YOLOX][precision], "final_limit": final_limit, "inputs": inputs})
            report[f"{size}/{precision}"] = part
    manifest = {
        "parity_format": 1, "exporter": "OpenMMLab-Exporter", "commit": head, "script": p.SCRIPTS[0],
        "upstream": {"library": "mmdet", "version": "3.3.0"}, "onnx_runtime": ort.__version__, "seed": p.SEED,
        "images": entries, "files": files,
    }
    (out / "parity.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False, width=200), encoding="utf-8", newline="\n")
    print(json.dumps({"passed": passed, **report}, indent=1))
    return passed


if __name__ == "__main__":
    sys.exit(not main(*(Path(a) for a in sys.argv[1:5])))
