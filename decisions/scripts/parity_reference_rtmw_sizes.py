"""Parity of each rtmw-wholebody133 size with the decided scripts of ADR-0XHV (ADR-W1Z7 item 13).

    PYTHONPATH=. uv run python decisions/scripts/parity_reference_rtmw_sizes.py <export root> <coco folder> <work> <handover>

For each size of the family (m, l-256, l-384) it runs the upstream side and ``parity_reference.rtmw``
with the gates of 0XHV. It writes one parity/ folder for the rtmw payload with a file for each size
and precision. The yolox payload does not change. The decided scripts do not change.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import yaml

import parity_reference as p
from openmmlab_exporter.families.rtmw_wholebody133 import SIZES

p.SCRIPTS.insert(0, "decisions/scripts/parity_reference_rtmw_sizes.py")  # parity.yaml names this script

from openmmlab_exporter.sidecar.writer import SOURCE

# skellytracker c52d91c8 takes a sidecar of the user root (channel `user`) only with a pin.
_create = p.create_detector
p.create_detector = lambda key, **options: _create(f"{key}=={SOURCE['version']}", **options)


def main(root: Path, coco: Path, work: Path, handover: Path) -> None:
    head = p.commit()
    images, by_key, entries = p.frames(coco)
    out = handover / f"model-{p.RTMW}@openmmlab-exporter" / "parity"
    out.mkdir(parents=True, exist_ok=True)
    report, files = {"commit": head, "onnxruntime": ort.__version__}, []
    for size in SIZES:
        p.SIZES[p.RTMW] = size
        up = p.run_upstream(root, work / size, images, by_key)
        for precision in ("fp32", "fp16"):
            arrays, inputs, final_limit, part = p.rtmw(root, images, by_key, up, precision, np.random.default_rng(p.SEED))
            path = out / f"{size}.{precision}.npz"
            np.savez_compressed(path, **arrays)
            part["npz_bytes"] = path.stat().st_size
            files.append({"path": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                          "raw_limit": p.RAW_LIMIT[p.RTMW][precision], "final_limit": final_limit, "inputs": inputs})
            report[f"{size}/{precision}"] = part
    used = {k for f in files for k in f["inputs"]}
    manifest = {
        "parity_format": 1, "exporter": "OpenMMLab-Exporter", "commit": head, "script": p.SCRIPTS[0],
        "upstream": {"library": "mmpose", "version": "1.3.2"}, "onnx_runtime": ort.__version__, "seed": p.SEED,
        "images": [e for e in entries if e["key"] in used or any(k.startswith(e["key"] + "_") for k in used)],
        "files": files,
    }
    (out / "parity.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False, width=200), encoding="utf-8", newline="\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main(*(Path(a) for a in sys.argv[1:5]))
